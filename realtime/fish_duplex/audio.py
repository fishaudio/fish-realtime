"""Audio formats of the OpenAI Realtime protocol, and the conversion to the 16 kHz that the turn detector listens at."""

from __future__ import annotations

import io
import wave

import av
import numpy as np
import soxr

RATE = 16000                      # the sample rate of the turn detector and the agent model; also the unit of the session clock


def _ulaw_table() -> np.ndarray:
    u = ~np.arange(256, dtype=np.int32) & 0xFF
    magnitude = ((((u & 0x0F) << 3) + 0x84) << ((u >> 4) & 7)) - 0x84
    return np.where(u & 0x80, -magnitude, magnitude).astype(np.int16)


def _alaw_table() -> np.ndarray:
    a = np.arange(256, dtype=np.int32) ^ 0x55
    value, segment = (a & 0x0F) << 4, (a & 0x70) >> 4
    value = np.where(segment == 0, value + 8, value + 0x108)
    value = np.where(segment > 1, value << np.maximum(segment - 1, 0), value)
    return np.where(a & 0x80, value, -value).astype(np.int16)


ULAW, ALAW = _ulaw_table(), _alaw_table()


def ulaw_encode(pcm: np.ndarray) -> bytes:
    """int16 -> G.711 mu-law."""
    v = np.asarray(pcm, dtype=np.int32) >> 2
    mask = np.where(v < 0, 0x7F, 0xFF)
    magnitude = np.minimum(np.abs(v), 8159) + 33
    segment = np.searchsorted([0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF, 0x1FFF], magnitude)
    code = (segment << 4) | ((magnitude >> (np.minimum(segment, 7) + 1)) & 0x0F)
    return (np.where(segment >= 8, 0x7F, code) ^ mask).astype(np.uint8).tobytes()


def alaw_encode(pcm: np.ndarray) -> bytes:
    """int16 -> G.711 A-law."""
    v = np.asarray(pcm, dtype=np.int32) >> 3
    mask = np.where(v < 0, 0x55, 0xD5)
    magnitude = np.where(v < 0, -v - 1, v)
    segment = np.minimum(np.searchsorted([0x1F, 0x3F, 0x7F, 0xFF, 0x1FF, 0x3FF, 0x7FF, 0xFFF], magnitude), 7)
    code = (segment << 4) | ((magnitude >> np.where(segment < 2, 1, segment)) & 0x0F)
    return (code ^ mask).astype(np.uint8).tobytes()


def to_float(pcm: np.ndarray) -> np.ndarray:
    return np.asarray(pcm, dtype=np.float32) / 32768.0


def to_int16(x: np.ndarray) -> np.ndarray:
    return np.clip(np.round(np.asarray(x, dtype=np.float32) * 32768.0), -32768, 32767).astype(np.int16)


def for_model(pcm: np.ndarray, rate: int) -> bytes:
    """A caller's turn as a 16 kHz WAV for the agent model, resampled by FFmpeg as its training audio was. Other resamplers
    leave something else in the upper half of the spectrum, which is empty on a telephone line, and the model hears that."""
    if rate != RATE and len(pcm):
        n = max(len(pcm), 1024)                          # the resampler gives nothing for a handful of samples
        frame = av.AudioFrame.from_ndarray(np.pad(to_float(pcm), (0, n - len(pcm)))[None], format="fltp", layout="mono")
        frame.sample_rate = rate
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=RATE)
        x = np.concatenate([f.to_ndarray()[0] for f in (*resampler.resample(frame), *resampler.resample(None))])
        pcm = to_int16(x[:-(-len(pcm) * RATE // rate)])
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes(np.asarray(pcm, dtype="<i2").tobytes())
    return buffer.getvalue()


class WireFormat:
    """``audio/pcm`` (PCM16, 24 kHz unless a rate is given), ``audio/pcmu`` or ``audio/pcma`` (8 kHz G.711)."""

    NAMES = {"pcm16": "pcm", "audio/pcm": "pcm", "g711_ulaw": "pcmu", "audio/pcmu": "pcmu", "g711_alaw": "pcma",
             "audio/pcma": "pcma"}

    def __init__(self, fmt=None) -> None:
        fmt = {"type": fmt} if isinstance(fmt, str) else (fmt or {"type": "audio/pcm"})
        if fmt.get("type") not in self.NAMES:
            raise ValueError(f"unsupported audio format {fmt.get('type')!r}")
        self.kind = self.NAMES[fmt["type"]]
        self.rate = int(fmt.get("rate") or (24000 if self.kind == "pcm" else 8000))
        if not 8000 <= self.rate <= 48000:
            raise ValueError(f"unsupported audio rate {self.rate}")

    def view(self) -> dict:
        return {"type": f"audio/{self.kind}", **({"rate": self.rate} if self.kind == "pcm" else {})}

    def decode(self, data: bytes) -> np.ndarray:
        if self.kind == "pcm":
            return np.frombuffer(data[: len(data) // 2 * 2], dtype="<i2")
        return (ULAW if self.kind == "pcmu" else ALAW)[np.frombuffer(data, dtype=np.uint8)]

    def encode(self, pcm: np.ndarray) -> bytes:
        return {"pcm": lambda x: x.astype("<i2").tobytes(), "pcmu": ulaw_encode, "pcma": alaw_encode}[self.kind](pcm)


class CallerAudio:
    """The caller's audio of a whole call: at the wire rate for the agent model, and as a 16 kHz stream (one continuous
    resampler, so the edges of the small network packets leave no clicks) for the turn detector."""

    def __init__(self, wire: WireFormat) -> None:
        self.wire, self.samples, self.n16 = wire, np.zeros(wire.rate * 60, dtype=np.int16), 0
        self.n = 0
        self._resampler = None if wire.rate == RATE else soxr.ResampleStream(wire.rate, RATE, 1, dtype="float32",
                                                                              quality="HQ")

    def push(self, data: bytes) -> np.ndarray:
        """Wire bytes in, the new 16 kHz int16 samples out."""
        pcm = self.wire.decode(data)
        if self.n + len(pcm) > len(self.samples):
            self.samples = np.concatenate([self.samples, np.zeros(max(len(self.samples), len(pcm)), dtype=np.int16)])
        self.samples[self.n:self.n + len(pcm)] = pcm
        self.n += len(pcm)
        out = pcm if self._resampler is None else to_int16(self._resampler.resample_chunk(to_float(pcm)))
        self.n16 += len(out)
        return out

    def segment(self, start_ms: int, end_ms: int) -> np.ndarray:
        """Wire-rate samples of [start_ms, end_ms)."""
        return self.samples[max(0, start_ms) * self.wire.rate // 1000:min(end_ms * self.wire.rate // 1000, self.n)].copy()
