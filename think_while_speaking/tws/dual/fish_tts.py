"""Streaming speech synthesis for Think-While-Speaking, aligned with ``realtime/fish_duplex/tts.py``.

Two backends yield float32 16 kHz mono PCM pieces as audio arrives (for ``media.SpeechWorker``):

- ``SpeechServerTTS``: local OpenAI-compatible ``/v1/audio/speech`` (SGLang-Omni / vLLM-Omni
  serving ``fishaudio/s2-pro``) with a reference clip + transcript (defaulting to
  ``../realtime/voices/agent.wav``);
- ``FishStreamTTS``: Fish Audio API (``https://api.fish.audio/v1/tts``) or a self-hosted
  ``fish-speech`` API server, using ``FISH_API_KEY`` (or ``key_file``).

One HTTP client keeps its connection warm across segments. API keys are never logged.
"""

from __future__ import annotations

import base64
import os
from pathlib import Path
from typing import Iterator

import httpx
import numpy as np
import torch
import torchaudio.functional as AF

from tws.dual.media import RATE

FISH_URL = "https://api.fish.audio/v1/tts"
FISH_MODEL = "s2-pro"
FISH_VOICE = ""  # optional Fish Audio reference_id (empty uses API default voice)
SERVER_URL = "http://127.0.0.1:8091/v1"
SERVER_MODEL = "fishaudio/s2-pro"
SERVER_NATIVE_RATE = 44100
DEFAULT_VOICE = Path(__file__).resolve().parents[3] / "realtime" / "voices" / "agent.wav"


def resolve_fish_key(api_key: str = "", key_file: str = "", key_env: str = "FISH_API_KEY") -> str:
    """Resolve a Fish Audio API key from explicit value, ``key_env``, or ``key_file``."""
    key = (api_key or os.environ.get(key_env, "")).strip()
    if not key and key_file:
        key = Path(key_file).expanduser().read_text().strip()
    if not key:
        raise ValueError(f"Fish Audio API key required: set {key_env} or pass --fish-key-file")
    return key


def _resample_chunk(pcm_f32: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate or len(pcm_f32) == 0:
        return pcm_f32
    out = AF.resample(torch.from_numpy(pcm_f32), src_rate, dst_rate)
    return out.numpy().astype(np.float32, copy=False)


class SpeechServerTTS:
    """OpenAI-compatible ``/v1/audio/speech`` streamer (SGLang-Omni / vLLM-Omni ``s2-pro``)."""

    def __init__(self, base_url: str = SERVER_URL, model: str = SERVER_MODEL,
                 voice: str | Path = DEFAULT_VOICE, voice_text: str = "",
                 native_rate: int = SERVER_NATIVE_RATE, timeout: float = 120.0) -> None:
        ref = Path(voice)
        if not voice_text:
            txt = ref.with_suffix(".txt")
            if not txt.is_file():
                raise ValueError(f"What does {ref} say? Pass --voice-text or place a .txt file beside it.")
            voice_text = txt.read_text(encoding="utf-8").strip()
        kind = ref.suffix.lstrip(".").replace("mp3", "mpeg") or "wav"
        ref_b64 = base64.b64encode(ref.read_bytes()).decode("ascii")
        self.url = base_url.rstrip("/") + "/audio/speech"
        self.native_rate = native_rate
        self.options = {
            "model": model, "voice": "default", "response_format": "pcm", "stream": True,
            "ref_audio": f"data:audio/{kind};base64,{ref_b64}", "ref_text": voice_text,
        }
        self.name = f"server:{model}:voice={ref.name}"
        self.client = httpx.Client(timeout=timeout, limits=httpx.Limits(keepalive_expiry=75.0))

    def stream(self, text: str) -> Iterator[np.ndarray]:
        body = {**self.options, "input": text}
        try:
            import soxr
            resampler = None if self.native_rate == RATE else soxr.ResampleStream(
                self.native_rate, RATE, 1, dtype="float32", quality="HQ")
        except ImportError:
            resampler = None
        with self.client.stream("POST", self.url, json=body) as r:
            if r.status_code != 200:
                raise RuntimeError(f"speech server HTTP {r.status_code}: {r.read()[:200]!r}")
            carry = b""
            for chunk in r.iter_bytes():
                chunk = carry + chunk
                cut = len(chunk) & ~1
                carry = chunk[cut:]
                if not cut:
                    continue
                pcm = np.frombuffer(chunk[:cut], dtype="<i2").astype(np.float32) / 32768.0
                if resampler is not None:
                    pcm = resampler.resample_chunk(pcm)
                elif self.native_rate != RATE:
                    pcm = _resample_chunk(pcm, self.native_rate, RATE)
                if len(pcm):
                    yield pcm
            if resampler is not None:
                tail = resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True)
                if len(tail):
                    yield tail

    __call__ = stream

    def close(self) -> None:
        self.client.close()


class FishStreamTTS:
    """Fish Audio ``/v1/tts`` (or self-hosted ``fish-speech`` API) PCM streamer."""

    def __init__(self, key_file: str = "", model: str = FISH_MODEL, voice: str = FISH_VOICE,
                 url: str = FISH_URL, timeout: float = 60.0, api_key: str = "",
                 key_env: str = "FISH_API_KEY") -> None:
        self.key = resolve_fish_key(api_key=api_key, key_file=key_file, key_env=key_env)
        self.url = url if url.rstrip("/").endswith("/v1/tts") else url.rstrip("/") + "/v1/tts"
        self.model, self.voice = model, voice
        self.name = f"fish:{model}:voice={voice or 'default'}"
        self.client = httpx.Client(timeout=timeout, limits=httpx.Limits(keepalive_expiry=75.0))

    def stream(self, text: str) -> Iterator[np.ndarray]:
        body = {"text": text, "format": "pcm", "sample_rate": RATE, "latency": "balanced", "normalize": True}
        if self.voice:
            body["reference_id"] = self.voice
        headers = {"Authorization": f"Bearer {self.key}", "model": self.model}
        with self.client.stream("POST", self.url, json=body, headers=headers) as r:
            if r.status_code != 200:
                raise RuntimeError(f"fish tts HTTP {r.status_code}: {r.read()[:200]!r}")
            carry = b""
            for chunk in r.iter_bytes():
                chunk = carry + chunk
                cut = len(chunk) & ~1  # PCM16: whole samples only
                carry = chunk[cut:]
                if cut:
                    yield np.frombuffer(chunk[:cut], dtype="<i2").astype(np.float32) / 32768.0

    __call__ = stream

    def close(self) -> None:
        self.client.close()


def build_tts(kind: str, tts_url: str = "", tts_model: str = "", voice: str = "",
              voice_text: str = "", key_env: str = "FISH_API_KEY", key_file: str = ""):
    """Create the configured streaming TTS backend (``server`` = local s2-pro, ``fish`` = Fish API)."""
    if kind == "server":
        return SpeechServerTTS(
            base_url=tts_url or SERVER_URL,
            model=tts_model or SERVER_MODEL,
            voice=voice or DEFAULT_VOICE,
            voice_text=voice_text,
        )
    if kind == "fish":
        return FishStreamTTS(
            key_file=key_file,
            model=tts_model or FISH_MODEL,
            voice=voice or FISH_VOICE,
            url=tts_url or FISH_URL,
            key_env=key_env,
        )
    raise ValueError(f"unsupported tts backend: {kind!r}")
