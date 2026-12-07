"""Pre-TTS output guard processor.

Sits between the LLM and Sarvam TTS in the pipeline so risky text (such as
unauthorized discounts or forbidden promises) is blocked before audio is
synthesized and spoken to the customer.
"""

import re
import time
from collections.abc import Iterable

from loguru import logger

from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    Frame,
    InputAudioRawFrame,
    LLMTextFrame,
    TextFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

DEFAULT_BLOCKED_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(free\s+waiver|100%\s+discount|maaf\s+kar\s+denge)\b", re.IGNORECASE),
    re.compile(r"\b(guarantee\s+refund|legal\s+action\s+immediately)\b", re.IGNORECASE),
    re.compile(r"(माफ़?\s*कर\s*देंगे|100%\s*(discount|छूट)|free\s+waiver)", re.IGNORECASE),
)

# Ellipses and dashes make the TTS voice pause or stumble; speak them as commas.
_PAUSE_MARKS = re.compile(r"\s*(?:…|\.{2,}|—|–|\s-\s)\s*")


class OutputGuardProcessor(FrameProcessor):
    """Filters or replaces risky LLM text frames before they reach TTS."""

    def __init__(
        self,
        *,
        blocked_patterns: Iterable[re.Pattern[str]] = DEFAULT_BLOCKED_PATTERNS,
        fallback_text: str = "एक second, मैं आपको हमारे senior agent से connect कर देता हूँ।",
        **kwargs,
    ):
        """Initialize the guard processor.

        Args:
            blocked_patterns: Compiled regex patterns that must not be spoken.
            fallback_text: Safe replacement spoken if a blocked pattern matches.
            **kwargs: Forwarded to ``FrameProcessor``.
        """
        super().__init__(**kwargs)
        self._blocked_patterns = tuple(blocked_patterns)
        self._fallback_text = fallback_text

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Inspect downstream text frames and block matching risky content."""
        await super().process_frame(frame, direction)

        if direction == FrameDirection.DOWNSTREAM and isinstance(frame, (LLMTextFrame, TextFrame)):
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
