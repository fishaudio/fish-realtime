"""Text to speech for the agent's voice, streamed.

``SpeechServer``  an OpenAI-style ``/v1/audio/speech`` (SGLang-Omni or vLLM-Omni serving fishaudio/s2-pro), the voice
                  given as a reference clip and its transcript;
``FishApi``       api.fish.audio/v1/tts, or a self-hosted fish-speech API server, which takes the same request.
Both yield int16 pieces at ``rate`` as they arrive.
"""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import aiohttp
import numpy as np
import soxr

from .audio import to_float, to_int16


class _Tts:
    native_rate = 44100

    def __init__(self, http: aiohttp.ClientSession, url: str, concurrency: int) -> None:
        self.http, self.url, self.slots = http, url, asyncio.Semaphore(concurrency)
        self.headers: dict = {}

    def body(self, text: str, voice) -> dict:
        raise NotImplementedError

    async def stream(self, text: str, rate: int, voice=None):
        last = None
        for attempt in range(4):                                # a failed request is retried until its first audio
            got = False
            try:
                async with self.slots, self.http.post(self.url, json=self.body(text, voice), headers=self.headers,
                                                      timeout=aiohttp.ClientTimeout(total=120, sock_connect=10)) as r:
                    if r.status != 200:
                        raise aiohttp.ClientError(f"HTTP {r.status}: {(await r.text())[:200]}")
                    resampler = None if rate == self.native_rate else soxr.ResampleStream(
                        self.native_rate, rate, 1, dtype="float32", quality="HQ")
                    carry = b""
                    async for data in r.content.iter_any():
                        data = carry + data
                        cut = len(data) // 2 * 2
                        carry, pcm = data[cut:], np.frombuffer(data[:cut], dtype="<i2")
                        if resampler is not None:
                            pcm = to_int16(resampler.resample_chunk(to_float(pcm)))
                        if len(pcm):
                            got = True
                            yield pcm
                    if resampler is not None:
                        tail = to_int16(resampler.resample_chunk(np.zeros(0, dtype=np.float32), last=True))
                        if len(tail):
                            got = True
                            yield tail
                if got:
                    return
                last = "no audio"
            except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
                if got:
                    raise RuntimeError(f"speech broke off in {text[:40]!r}: {exc}") from exc
                last = exc
            await asyncio.sleep(0.3 * 2 ** attempt)
        raise RuntimeError(f"no speech for {text[:40]!r}: {last}")


class SpeechServer(_Tts):
    def __init__(self, http, base_url: str, model: str, reference: Path, reference_text: str, concurrency: int = 8) -> None:
        super().__init__(http, base_url.rstrip("/") + "/audio/speech", concurrency)
        kind = reference.suffix.lstrip(".").replace("mp3", "mpeg")
        self.options = {"model": model, "voice": "default", "response_format": "pcm", "stream": True,
                        "ref_audio": f"data:audio/{kind};base64," + base64.b64encode(reference.read_bytes()).decode(),
                        "ref_text": reference_text}

    def body(self, text: str, voice) -> dict:
        return {**self.options, "input": text}


class FishApi(_Tts):
    def __init__(self, http, base_url: str, api_key: str, model: str = "s2-pro", voice: str | None = None,
                 concurrency: int = 8) -> None:
        super().__init__(http, base_url.rstrip("/") + "/v1/tts", concurrency)
        self.headers, self.voice = {"Authorization": f"Bearer {api_key}", "model": model}, voice

    def body(self, text: str, voice) -> dict:
        return {"text": text, "reference_id": voice or self.voice, "format": "pcm", "sample_rate": self.native_rate,
                "latency": "balanced", "normalize": True}
