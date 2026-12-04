"""WebSocket serializer for browser 16 kHz PCM audio and JSON events."""

import json

from pipecat.frames.frames import (
    AudioRawFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    OutputTransportMessageFrame,
    OutputTransportMessageUrgentFrame,
)
from pipecat.serializers.base_serializer import FrameSerializer


class WebAudioFrameSerializer(FrameSerializer):
    """Serializes 16 kHz linear16 PCM audio as binary frames and JSON events as text frames."""

    class InputParams(FrameSerializer.InputParams):
        """Configuration for browser WebSocket audio."""

        audio_in_sample_rate: int = 16000
        audio_out_sample_rate: int = 16000

    def __init__(self, params: InputParams | None = None):
        """Initialize the browser WebSocket serializer."""
        super().__init__(params or WebAudioFrameSerializer.InputParams())

    async def serialize(self, frame: Frame) -> str | bytes | None:
        """Convert outgoing Pipecat frames to WebSocket binary PCM or JSON text."""
        if self.should_ignore_frame(frame):
            return None

        if isinstance(frame, AudioRawFrame):
            return await self._resample_audio_out(frame)

        if isinstance(frame, InterruptionFrame):
            await self._reset_audio_out()
            return json.dumps({"type": "interruption"})

        if isinstance(frame, (OutputTransportMessageFrame, OutputTransportMessageUrgentFrame)):
            return json.dumps(frame.message)

        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        """Convert incoming browser PCM bytes to InputAudioRawFrame."""
        if isinstance(data, bytes) and data:
            audio = await self._resample_audio_in(data)
            return InputAudioRawFrame(audio=audio, sample_rate=self._sample_rate, num_channels=1)
        return None
