"""Join several audio clips into one WAV with silence between them.

For backends that take a single audio stream (duplex gateways, realtime APIs)
on items that come with several clips. Every clip is decoded by ffmpeg (so mp3,
FLAC-in-WAV and other containers decode the same way), converted to the
highest sample rate and channel count among the clips (a mono clip is copied
to every channel unchanged), and written as 16-bit
PCM with ``gap_s`` seconds of digital silence between consecutive clips. The
result is cached: the file name carries a hash of the sources (path, size,
mtime), the gap and the output format, so a changed source or setting makes a
new file instead of reusing a stale one.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path
from typing import Sequence

import numpy as np

# Part of every cache key; change it when the output format changes.
CONCAT_FORMAT = "wav-pcm16-maxrate-maxchannels-v2"


def _probe(path: str) -> tuple[int, int]:
    """(sample_rate, channels) of the first audio stream, as ffprobe reports it."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=sample_rate,channels",
         "-of", "json", path],
        check=True, capture_output=True, text=True,
    ).stdout
    stream = json.loads(out)["streams"][0]
    return int(stream["sample_rate"]), int(stream["channels"])


def _decode(path: str, rate: int, channels: int) -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-i", path, "-vn", "-ac", str(channels), "-ar", str(rate),
         "-f", "f32le", "-acodec", "pcm_f32le", "-"],
        check=True, capture_output=True,
    ).stdout
    return np.frombuffer(raw, "<f4").reshape(-1, channels)


def concat_cache_name(paths: Sequence[str], gap_s: float, stem: str) -> str:
    sources = []
    for path in paths:
        stat = os.stat(path)
        sources.append([str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns])
    key = json.dumps({"sources": sources, "gap_s": gap_s, "format": CONCAT_FORMAT})
    return f"{stem}-{hashlib.sha256(key.encode()).hexdigest()[:12]}.wav"


def concat_clips(paths: Sequence[str], out_dir: str | os.PathLike, stem: str, gap_s: float = 2.0) -> str:
    """Path of the joined WAV for ``paths`` (written once, then reused)."""
    import soundfile as sf

    if len(paths) < 2:
        raise ValueError("concat_clips needs at least two clips")
    if gap_s < 0:
        raise ValueError("gap_s must be >= 0")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / concat_cache_name(paths, gap_s, stem)
    if target.is_file():
        return str(target)
    formats = [_probe(path) for path in paths]
    rate = max(rate for rate, _ in formats)
    channels = max(channels for _, channels in formats)
    gap = np.zeros((int(round(gap_s * rate)), channels), dtype=np.float32)
    pieces = []
    for index, (path, (_, own_channels)) in enumerate(zip(paths, formats)):
        if index:
            pieces.append(gap)
        if own_channels == 1 and channels > 1:
            # a mono clip goes to every channel at its own level (ffmpeg's upmix would lower it by 3 dB)
            pieces.append(np.repeat(_decode(path, rate, 1), channels, axis=1))
        else:
            pieces.append(_decode(path, rate, channels))
    audio = np.concatenate(pieces)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    sf.write(str(temporary), audio, rate, format="WAV", subtype="PCM_16")
    temporary.replace(target)
    return str(target)
