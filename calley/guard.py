"""Pre-TTS output guard processor.

Sits between the LLM and Sarvam TTS in the pipeline so risky text (such as
unauthorized discounts or forbidden promises) is blocked before audio is
synthesized and spoken to the customer.
"""

import re
import time
from collections.abc import Iterable
from difflib import SequenceMatcher

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    TextFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

DEFAULT_BLOCKED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(free\s+waiver|100%\s+discount|maaf\s+kar\s+denge)\b", re.IGNORECASE),
    re.compile(r"\b(guarantee\s+refund|legal\s+action\s+immediately)\b", re.IGNORECASE),
    re.compile(r"(माफ़?\s*कर\s*देंगे|100%\s*(discount|छूट)|free\s+waiver)", re.IGNORECASE),
)

# Ellipses and dashes make the TTS voice pause or stumble; speak them as commas.
_PAUSE_MARKS = re.compile(r"\s*(?:…|\.{2,}|—|–|\s-\s)\s*")

# Characters of a reply compared against the previous reply before any of it is spoken.
_DEDUPE_PREFIX_CHARS = 60
_DEDUPE_SIMILARITY = 0.85
# Short replies such as "जी, बताइए।" are often right to repeat.
_DEDUPE_MIN_CHARS = 15

# Acknowledgements that open most replies; they say nothing about whether two replies match.
_LEADING_ACKS = re.compile(
    r"^(?:(?:जी|हाँ|हां|अच्छा|ठीक है|समझ गया|बिल्कुल|ji|haan|achha|accha|theek hai|"
    r"samajh gaya|bilkul|ok|okay|sure|right)[\s,।.!]*)+",
    re.IGNORECASE,
)
_NON_WORD = re.compile(r"[^\w\s]|_")

# Caller asks to hear the last reply again, so repeating it is the right answer.
_REPEAT_REQUEST = re.compile(
    r"(फिर से|दोबारा|क्या\s*\?|सुनाई नहीं|समझ नहीं|repeat|again|sorry|pardon|"
    r"phir se|dobara|samajh nahi)",
    re.IGNORECASE,
)


def _normalize(text: str) -> str:
    text = _NON_WORD.sub(" ", text.lower())
    text = " ".join(text.split())
    return _LEADING_ACKS.sub("", text).strip()


class OutputGuardProcessor(FrameProcessor):
    """Filters or replaces risky LLM text frames before they reach TTS."""

    def __init__(
        self,
        *,
        blocked_patterns: Iterable[re.Pattern[str]] = DEFAULT_BLOCKED_PATTERNS,
        fallback_text: str = "ये मैं team से confirm करके आपको बताता हूँ।",
        context: LLMContext | None = None,
        **kwargs,
    ):
        """Initialize the guard processor.

        Args:
            blocked_patterns: Compiled regex patterns that must not be spoken.
            fallback_text: Safe replacement spoken if a blocked pattern matches.
            context: The call's LLM context. When given, a reply that repeats the
                previous spoken reply is dropped, unless the caller asked to hear
                it again.
            **kwargs: Forwarded to ``FrameProcessor``.
        """
        super().__init__(**kwargs)
        self._blocked_patterns = tuple(blocked_patterns)
        self._fallback_text = fallback_text
        self._context = context
        self._last_reply = ""
        self._reset_response()

    def _reset_response(self):
        self._in_response = False
        self._deciding = False
        self._held: list[Frame] = []
        self._held_text = ""
        self._response_text = ""
        self._dropping = False

    def _last_user_text(self) -> str:
        if self._context is None:
            return ""
        for message in reversed(self._context.messages):
            if isinstance(message, dict) and message.get("role") == "user":
                content = message.get("content")
                return content if isinstance(content, str) else str(content)
        return ""

    def _is_repeat(self, text: str) -> bool:
        if not self._last_reply or _REPEAT_REQUEST.search(self._last_user_text()):
            return False
        new = _normalize(text)[:_DEDUPE_PREFIX_CHARS]
        old = _normalize(self._last_reply)[: len(new)]
        if len(new) < _DEDUPE_MIN_CHARS or not old:
            return False
        return SequenceMatcher(None, new, old).ratio() >= _DEDUPE_SIMILARITY

    async def _decide_held(self):
        """Speak or drop the held start of the reply, by whether it repeats the last one."""
        if self._is_repeat(self._held_text):
            logger.warning(f"OutputGuardProcessor dropped repeated reply: {self._held_text!r}")
            self._dropping = True
        else:
            for held in self._held:
                await self.push_frame(held, FrameDirection.DOWNSTREAM)
        self._held = []
        self._deciding = False

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Inspect downstream text frames and block matching risky content."""
        await super().process_frame(frame, direction)

        if isinstance(frame, InterruptionFrame):
            # The reply was cut off, so it doesn't count as the last thing said.
            self._reset_response()
            await self.push_frame(frame, direction)
            return

        if direction != FrameDirection.DOWNSTREAM:
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseStartFrame) and self._context is not None:
            self._reset_response()
            self._in_response = True
            self._deciding = True
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, LLMFullResponseEndFrame) and self._in_response:
            if self._deciding:
                await self._decide_held()
            if not self._dropping and self._response_text.strip():
                self._last_reply = self._response_text
            self._reset_response()
            await self.push_frame(frame, direction)
            return

        if isinstance(frame, (LLMTextFrame, TextFrame)):
            text = frame.text or ""
            cleaned = _PAUSE_MARKS.sub(", ", text)
            if cleaned != text:
                frame.text = text = cleaned
            for pattern in self._blocked_patterns:
                if pattern.search(text):
                    logger.warning(
                        f"OutputGuardProcessor blocked text matching {pattern.pattern!r}"
                    )
                    await self.push_frame(TextFrame(text=self._fallback_text), direction)
                    return

            if self._in_response and isinstance(frame, LLMTextFrame):
                if self._dropping:
                    return
                self._response_text += text
                if self._deciding:
                    # Hold the start of the reply until there is enough to compare.
                    self._held.append(frame)
                    self._held_text += text
                    if len(_normalize(self._held_text)) >= _DEDUPE_PREFIX_CHARS:
                        await self._decide_held()
                    return

        await self.push_frame(frame, direction)


class EchoGateProcessor(FrameProcessor):
    """Mutes incoming mic/phone audio while the bot is speaking to prevent self-echo."""

    def __init__(self, *, tail_secs: float = 0.4, **kwargs):
        """Initialize the echo gate.

        Args:
            tail_secs: Extra seconds to keep input muted after the bot stops speaking
                so phone-line echo decays before listening resumes.
            **kwargs: Forwarded to ``FrameProcessor``.
        """
        super().__init__(**kwargs)
        self._tail_secs = tail_secs
        self._bot_speaking = False
        self._mute_until = 0.0

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Zero out InputAudioRawFrame bytes while the bot is speaking."""
        await super().process_frame(frame, direction)

        if isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = True
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._mute_until = time.monotonic() + self._tail_secs
        elif isinstance(frame, InputAudioRawFrame):
            if self._bot_speaking or time.monotonic() < self._mute_until:
                frame = InputAudioRawFrame(
                    audio=b"\x00" * len(frame.audio),
                    sample_rate=frame.sample_rate,
                    num_channels=frame.num_channels,
                )

        await self.push_frame(frame, direction)
