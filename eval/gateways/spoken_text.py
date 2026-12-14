"""Spoken versions of benchmark text, for models whose user side is audio only.

Text in a user turn (the MMAU, MMAR, MMSU question and options, a trigger such as "Please answer the
question.") is synthesized with the Fish Audio API (model s2-pro, one fixed public voice) and cached
as 16 kHz mono 16-bit WAV, so every model and every rerun hears the same audio.

Cache: <cache_dir>/fish-<model>-<voice>/<sha256(rendered text)[:24]>.wav plus a .txt with the text.
The API key comes from FISH_API_KEY, else a file (default ~/.env/fishaudio), and is never logged.

Rendering (render_for_speech) only changes layout, never words: lines that are an option letter with
no option text (MMSU pads two- and three-option items to four slots, "C. ") are dropped, and line
breaks become sentence pauses.
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import threading
import time
from pathlib import Path

SR = 16000
CACHE_DIR = os.path.expanduser(os.environ.get("TTS_CACHE_DIR", "~/.cache/fish-rt-eval/tts"))
VOICE = "bf322df2096a46f18c579d0baa36f41d"  # Fish Audio public voice "Adrian" (steady narrator, en)
MODEL = "s2-pro"
_EMPTY_OPTION = re.compile(r"^\s*[A-Z][.)]\s*$")


def render_for_speech(text: str) -> str:
    lines = [line.strip() for line in text.replace("\r", "").split("\n")]
    kept = [line for line in lines if line and not _EMPTY_OPTION.match(line)]
    out = []
    for line in kept:
        out.append(line if line[-1] in ".?!:;," else line + ".")
    return " ".join(out)


class FishTTS:
    def __init__(self, cache_dir: str = CACHE_DIR, voice: str = VOICE, model: str = MODEL,
                 key_file: str = "~/.env/fishaudio", ffmpeg: str = "ffmpeg", timeout_s: float = 120.0) -> None:
        self.dir = Path(cache_dir) / f"fish-{model}-{voice[:8]}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.voice, self.model, self.ffmpeg, self.timeout_s = voice, model, ffmpeg, timeout_s
        self.key_file = os.path.expanduser(key_file)
        self.lock = threading.Lock()
        readme = Path(cache_dir) / "README.txt"
        if not readme.exists():
            readme.write_text(
                "Spoken benchmark text for audio-only duplex models (spoken_text.py).\n"
                "fish-<model>-<voice8>/<sha256(rendered text)[:24]>.wav: 16 kHz mono PCM16; .txt holds the text.\n"
                f"Voice {VOICE} (Fish Audio public voice 'Adrian'), model {MODEL}.\n")

    def path(self, text: str) -> Path:
        return self.dir / f"{hashlib.sha256(text.encode()).hexdigest()[:24]}.wav"

    def speak(self, text: str):
        """16 kHz float32 audio of ``text`` (already rendered)."""
        import numpy as np
        import soundfile as sf

        path = self.path(text)
        if not path.exists():
            with self.lock:
                if not path.exists():
                    self._synthesize(text, path)
        audio, sr = sf.read(path, dtype="float32")
        assert sr == SR
        return np.asarray(audio, dtype=np.float32)

    def _synthesize(self, text: str, path: Path) -> None:
        import httpx

        key = os.environ.get("FISH_API_KEY", "").strip() or open(self.key_file).read().strip()
        body = {"text": text, "reference_id": self.voice, "format": "wav", "normalize": True, "latency": "normal"}
        last = None
        for attempt in range(5):
            try:
                response = httpx.post("https://api.fish.audio/v1/tts", json=body, timeout=self.timeout_s,
                                      headers={"Authorization": f"Bearer {key}", "model": self.model})
                if response.status_code == 200 and response.content:
                    break
                last = f"HTTP {response.status_code}: {response.text[:200]}"
            except httpx.HTTPError as exc:
                last = f"{type(exc).__name__}: {exc}"
            time.sleep(2 * (attempt + 1))
        else:
            raise RuntimeError(f"Fish TTS failed: {last}")
        tmp = path.with_suffix(".tmp.wav")
        out = subprocess.run([self.ffmpeg, "-nostdin", "-v", "error", "-y", "-i", "pipe:0", "-ac", "1", "-ar", str(SR),
                              "-c:a", "pcm_s16le", str(tmp)], input=response.content, capture_output=True)
        if out.returncode != 0:
            raise RuntimeError(f"ffmpeg could not convert TTS audio: {out.stderr.decode(errors='replace')[:200]}")
        path.with_suffix(".txt").write_text(text)
        os.replace(tmp, path)
