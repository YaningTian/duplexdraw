"""Audio adaptation and utterance boundary detection for DuplexDraw."""

from __future__ import annotations

import audioop
import math
import struct
from dataclasses import dataclass

TARGET_RATE = 16_000
FRAME_MS = 20
FRAME_BYTES = TARGET_RATE * FRAME_MS // 1000 * 2


class AudioResampler:
    """Stateful mono s16le resampler.

    The optional soxr backend is preferred. audioop.ratecv is retained as a
    dependency-free compatibility fallback and, unlike the old browser code,
    preserves filter state across websocket frames.
    """

    def __init__(self, source_rate: int = TARGET_RATE) -> None:
        self.source_rate = int(source_rate)
        if not 8_000 <= self.source_rate <= 192_000:
            raise ValueError("sample_rate must be between 8000 and 192000")
        self._state = None
        self._soxr = None
        if self.source_rate != TARGET_RATE:
            try:
                import soxr

                self._soxr = soxr.ResampleStream(
                    self.source_rate, TARGET_RATE, 1, dtype="int16", quality="HQ"
                )
            except (ImportError, AttributeError):
                self._soxr = None

    def process(self, pcm: bytes, final: bool = False) -> bytes:
        if len(pcm) % 2:
            pcm = pcm[:-1]
        if not pcm:
            return b""
        if self.source_rate == TARGET_RATE:
            return pcm
        if self._soxr is not None:
            import numpy as np

            samples = np.frombuffer(pcm, dtype="<i2")
            output = self._soxr.resample_chunk(samples, last=final)
            return output.astype("<i2", copy=False).tobytes()
        output, self._state = audioop.ratecv(
            pcm, 2, 1, self.source_rate, TARGET_RATE, self._state
        )
        return output


class EnergyVAD:
    """Fallback VAD used when the WebRTC extension is unavailable."""

    def __init__(self, threshold: int = 450) -> None:
        self.threshold = threshold

    def is_speech(self, frame: bytes, sample_rate: int) -> bool:
        del sample_rate
        return audioop.rms(frame, 2) >= self.threshold


@dataclass(frozen=True)
class SpeechSignal:
    kind: str  # speech_start | speech_end


class VoiceActivitySegmenter:
    """Turn 20ms PCM frames into debounced speech start/end signals."""

    def __init__(
        self,
        end_ms: int = 600,
        start_frames: int = 3,
        vad=None,
    ) -> None:
        if end_ms < FRAME_MS:
            raise ValueError("end_ms is too small")
        if vad is None:
            try:
                import webrtcvad

                vad = webrtcvad.Vad(2)
            except ImportError:
                vad = EnergyVAD()
        self.vad = vad
        self.start_frames = max(1, start_frames)
        self.end_frames = max(1, math.ceil(end_ms / FRAME_MS))
        self.buffer = bytearray()
        self.active = False
        self.voiced_run = 0
        self.silent_run = 0

    def feed(self, pcm: bytes) -> list[SpeechSignal]:
        self.buffer.extend(pcm)
        signals: list[SpeechSignal] = []
        while len(self.buffer) >= FRAME_BYTES:
            frame = bytes(self.buffer[:FRAME_BYTES])
            del self.buffer[:FRAME_BYTES]
            try:
                voiced = bool(self.vad.is_speech(frame, TARGET_RATE))
            except Exception:  # noqa: BLE001 - optional native VAD must fail open
                voiced = EnergyVAD().is_speech(frame, TARGET_RATE)
            if voiced:
                self.voiced_run += 1
                self.silent_run = 0
                if not self.active and self.voiced_run >= self.start_frames:
                    self.active = True
                    signals.append(SpeechSignal("speech_start"))
            else:
                self.voiced_run = 0
                if self.active:
                    self.silent_run += 1
                    if self.silent_run >= self.end_frames:
                        self.active = False
                        self.silent_run = 0
                        signals.append(SpeechSignal("speech_end"))
        return signals

    def force_end(self) -> list[SpeechSignal]:
        self.buffer.clear()
        if not self.active:
            return []
        self.active = False
        self.voiced_run = 0
        self.silent_run = 0
        return [SpeechSignal("speech_end")]


def pcm_from_float_samples(samples: list[float]) -> bytes:
    """Small test helper; the browser performs the equivalent conversion."""
    values = [max(-32768, min(32767, round(value * 32767))) for value in samples]
    return struct.pack(f"<{len(values)}h", *values)
