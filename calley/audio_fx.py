"""Natural human-like audio effects: office ambiance mixer and thinking fillers."""

import asyncio
import itertools
from pathlib import Path

import numpy as np
import soundfile as sf

from pipecat.audio.mixers.base_audio_mixer import BaseAudioMixer
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InterruptionFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMTextFrame,
    MixerControlFrame,
    MixerEnableFrame,
    MixerUpdateSettingsFrame,
    TTSSpeakFrame,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


class OfficeAmbienceMixer(BaseAudioMixer):
    """Synthesizes a subtle, continuous office room-tone background loop."""

    AMBIENCE_WAV = Path(__file__).parent / "assets" / "office_ambience.wav"

    def __init__(self, *, volume: float = 0.055, enabled: bool = True):
        """Initialize the office ambiance mixer.

        Args:
            volume: Relative amplitude of the ambient background (0.0 to 1.0).
            enabled: Whether mixing starts enabled.
        """
        self._volume = volume
        self._enabled = enabled
        self._sample_rate = 8000
        self._loop_samples: np.ndarray = np.zeros(0, dtype=np.float32)
        self._cursor = 0

    def _build_ambience_loop(self, sample_rate: int, duration_secs: float = 10.0) -> np.ndarray:
        """Load the distant office crowd-chatter WAV and resample to ``sample_rate``."""
        if self.AMBIENCE_WAV.exists():
            audio, file_sr = sf.read(self.AMBIENCE_WAV, dtype="float32")
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            if file_sr != sample_rate:
                new_len = max(1, int(len(audio) * sample_rate / file_sr))
                idx = np.linspace(0.0, len(audio) - 1, new_len, dtype=np.float32)
                audio = np.interp(idx, np.arange(len(audio), dtype=np.float32), audio).astype(
                    np.float32
                )
            return audio

        # Fallback soft room tone if WAV is missing
        rng = np.random.default_rng(seed=42)
        num_samples = int(sample_rate * duration_secs)
        brown = np.cumsum(rng.standard_normal(num_samples).astype(np.float32))
        brown -= np.mean(brown)
        return (brown / (float(np.max(np.abs(brown))) or 1.0) * 0.25).astype(np.float32)

    async def start(self, sample_rate: int):
        """Initialize the ambient loop at the transport output sample rate."""
        self._sample_rate = sample_rate
        self._loop_samples = self._build_ambience_loop(sample_rate)
        self._cursor = 0

    async def stop(self):
        """Release the ambient buffer."""
        self._loop_samples = np.zeros(0, dtype=np.float32)

    async def process_frame(self, frame: MixerControlFrame):
        """Handle runtime enable/volume updates."""
        if isinstance(frame, MixerEnableFrame):
            self._enabled = frame.enable
        elif isinstance(frame, MixerUpdateSettingsFrame):
            if "volume" in frame.settings:
                self._volume = float(frame.settings["volume"])

    async def mix(self, audio: bytes) -> bytes:
        """Mix subtle office ambiance with outgoing int16 PCM audio."""
        if not self._enabled or not audio or len(self._loop_samples) == 0:
            return audio

        pcm = np.frombuffer(audio, dtype=np.int16).astype(np.float32)
        n = len(pcm)
        loop_len = len(self._loop_samples)

        end = self._cursor + n
        if end <= loop_len:
            amb = self._loop_samples[self._cursor : end]
        else:
            first = self._loop_samples[self._cursor :]
            rem = end - loop_len
            repeats = rem // loop_len
            tail = self._loop_samples[: rem % loop_len]
            parts = [first] + [self._loop_samples] * repeats + ([tail] if len(tail) else [])
            amb = np.concatenate(parts)
        self._cursor = end % loop_len

        # Duck ambiance when the agent is actively speaking so speech stays crisp
        has_speech = float(np.max(np.abs(pcm))) > 300.0
        gain = (self._volume * 0.45 if has_speech else self._volume) * 32767.0
        mixed = np.clip(pcm + amb * gain, -32768.0, 32767.0).astype(np.int16)
        return mixed.tobytes()


class ThinkingFillerProcessor(FrameProcessor):
    """Plays a brief, natural thinking cue when the LLM takes longer than ``delay_secs``."""

    DEFAULT_FILLERS = ("Hmm...", "Haan ji...", "Ek second...", "Achha...")

    def __init__(
        self,
        *,
        delay_secs: float = 0.45,
        fillers: tuple[str, ...] = DEFAULT_FILLERS,
        **kwargs,
    ):
        """Initialize the thinking filler processor.

        Args:
            delay_secs: Time to wait after LLM starts before speaking a filler.
            fillers: Short spoken cues rotated across turns.
            **kwargs: Forwarded to ``FrameProcessor``.
        """
        super().__init__(**kwargs)
        self._delay_secs = delay_secs
        self._fillers = itertools.cycle(fillers)
        self._timer_task: asyncio.Task | None = None
        self._saw_text = False

    def _cancel_timer(self) -> None:
        if self._timer_task and not self._timer_task.done():
            self._timer_task.cancel()
        self._timer_task = None

    async def _speak_after_delay(self) -> None:
        try:
            await asyncio.sleep(self._delay_secs)
            if not self._saw_text:
                filler = next(self._fillers)
                await self.push_frame(TTSSpeakFrame(text=filler))
        except asyncio.CancelledError:
            pass

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        """Schedule a thinking cue on LLM start and cancel once real text arrives."""
        await super().process_frame(frame, direction)

        if isinstance(frame, LLMFullResponseStartFrame):
            self._saw_text = False
            self._cancel_timer()
            self._timer_task = self.create_task(self._speak_after_delay())
        elif isinstance(frame, LLMTextFrame):
            self._saw_text = True
            self._cancel_timer()
        elif isinstance(
            frame, (LLMFullResponseEndFrame, InterruptionFrame, EndFrame, CancelFrame)
        ):
            self._cancel_timer()

        await self.push_frame(frame, direction)
