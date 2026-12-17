"""Audio loading and 16 kHz mono WAV encoding for OpenAI ``input_audio`` requests."""

from __future__ import annotations

import io
import wave

import numpy as np
import soundfile as sf
import soxr
import torch

SAMPLE_RATE = 16000


def load_audio(path: str) -> torch.Tensor:
    """Any libsndfile-readable file (wav, flac, mp3, ...) -> mono float32 tensor at 16 kHz."""
    data, rate = sf.read(path, dtype="float32", always_2d=True)
    mono = np.ascontiguousarray(data.mean(1), dtype=np.float32)
    if rate != SAMPLE_RATE:
        mono = np.ascontiguousarray(soxr.resample(mono, rate, SAMPLE_RATE, quality="HQ"), dtype=np.float32)
    return torch.from_numpy(mono)


def pcm_to_wav_bytes(samples: np.ndarray, rate: int = SAMPLE_RATE) -> bytes:
    """Encode float32 [-1, 1] or int16 mono samples to a 16 kHz PCM16 WAV byte buffer."""
    arr = np.asarray(samples).reshape(-1)
    if arr.dtype != np.int16:
        pcm = np.clip(np.round(arr.astype(np.float32) * 32768.0), -32768, 32767).astype("<i2")
    else:
        pcm = arr.astype("<i2", copy=False)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()
