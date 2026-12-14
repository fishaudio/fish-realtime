"""Download, hashing and audio helpers shared by the benchmark builders."""

from __future__ import annotations

import hashlib
import json
import shutil
import struct
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Iterable, Optional

from .sources import HFFile


class DataError(RuntimeError):
    """A download, build or verification step failed."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _check_sha(path: Path, expected: Optional[str], what: str) -> None:
    if expected is None:
        return
    actual = sha256_file(path)
    if actual != expected:
        raise DataError(f"{what}: sha256 {actual} != pinned {expected}; delete {path} and retry")


def fetch_hf(spec: HFFile, downloads: Path) -> Path:
    """Download one pinned file from a Hugging Face dataset repository and check its sha256."""
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - dependency of the package
        raise DataError("huggingface_hub is required to download the benchmarks") from exc
    local_dir = downloads / spec.repo.replace("/", "__")
    path = Path(hf_hub_download(spec.repo, spec.path, repo_type="dataset", revision=spec.revision,
                                local_dir=str(local_dir)))
    _check_sha(path, spec.sha256, f"{spec.repo}@{spec.revision[:10]}:{spec.path}")
    return path


def fetch_hf_pattern(repo: str, revision: str, patterns: Iterable[str], downloads: Path) -> Path:
    """Download every file of a pinned dataset commit that matches the patterns; return the local copy."""
    from huggingface_hub import snapshot_download

    local_dir = downloads / repo.replace("/", "__")
    snapshot_download(repo_id=repo, repo_type="dataset", revision=revision, allow_patterns=list(patterns),
                      local_dir=str(local_dir), max_workers=8)
    return local_dir


def fetch_url(url: str, sha256: str, dest: Path) -> Path:
    """Download a public URL once and check its sha256."""
    if not dest.exists() or sha256_file(dest) != sha256:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as out:
            shutil.copyfileobj(response, out)
        tmp.replace(dest)
    _check_sha(dest, sha256, url)
    return dest


def write_jsonl(path: Path, records: Iterable[dict]) -> None:
    """One JSON object per line, UTF-8 kept as is (json.dumps defaults otherwise)."""
    with path.open("w", encoding="utf-8") as out:
        for record in records:
            out.write(json.dumps(record, ensure_ascii=False) + "\n")


# --- audio --------------------------------------------------------------------------------------------------
# Some releases store a clip's raw MP3 or FLAC bytes under a ".wav" name. The data these results were
# measured on wraps such bytes in a 44-byte PCM header (16 kHz, mono, 16-bit) and then decodes them to
# 16-bit PCM at the clip's own rate and channel count with FFmpeg. Doing the same steps gives byte-identical
# WAV files with FFmpeg 9.0.1; other FFmpeg versions may differ in the header's encoder tag only, which the
# checksum file allows for (it also records a hash of the decoded samples).

def _pcm_header(payload_len: int) -> bytes:
    return (b"RIFF" + struct.pack("<I", 36 + payload_len) + b"WAVE" + b"fmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16) + b"data" + struct.pack("<I", payload_len))


def _riff_chunks(data: bytes):
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return
    pos = 12
    while pos + 8 <= len(data):
        cid, size = data[pos:pos + 4], struct.unpack("<I", data[pos + 4:pos + 8])[0]
        yield cid, data[pos + 8:pos + 8 + size]
        pos += 8 + size + (size & 1)


def payload_kind(data: bytes) -> str:
    """'wav' for a RIFF/WAVE file (kept byte for byte); otherwise 'flac' or 'mp3' (bare compressed bytes)."""
    if data[:4] == b"RIFF":
        return "wav"
    return "flac" if data[:4] == b"fLaC" else "mp3"


def pcm_sha256(path: Path) -> Optional[str]:
    """sha256 of a PCM WAV's format and samples (ignores other chunks, e.g. the encoder tag)."""
    data = Path(path).read_bytes()
    fmt = samples = None
    for cid, chunk in _riff_chunks(data):
        if cid == b"fmt ":
            fmt = chunk[:16]
        elif cid == b"data":
            samples = chunk
    if fmt is None or samples is None:
        return None
    return hashlib.sha256(fmt + samples).hexdigest()


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise DataError("ffmpeg is required to re-encode the MP3/FLAC clips stored as .wav (install FFmpeg)")
    return exe


def write_wav(data: bytes, dest: Path) -> str:
    """Write a clip as a WAV file; returns 'wav' (copied as released), or 'mp3'/'flac' (decoded to PCM).

    Released WAV files are never decoded: their sample bytes can start like an MP3 frame header, so the
    content is not sniffed. Only clips released as bare MP3/FLAC bytes are decoded.
    """
    kind = payload_kind(data)
    if kind == "wav":
        dest.write_bytes(data)
        return kind
    payload = data
    with tempfile.TemporaryDirectory() as tmp:
        if kind == "flac":
            cmd = [_ffmpeg(), "-nostdin", "-v", "error", "-y", "-f", "flac", "-i", "pipe:0", "-c:a", "pcm_s16le", str(dest)]
            proc = subprocess.run(cmd, input=payload, capture_output=True)
        else:
            wrapped = Path(tmp) / "in.wav"
            wrapped.write_bytes(_pcm_header(len(payload)) + payload)
            cmd = [_ffmpeg(), "-nostdin", "-v", "quiet", "-y", "-i", str(wrapped), "-c:a", "pcm_s16le", str(dest)]
            proc = subprocess.run(cmd, capture_output=True)
    if proc.returncode != 0 or not dest.exists():
        raise DataError(f"ffmpeg could not decode {dest.name} ({kind}): {proc.stderr.decode(errors='replace')[-300:]}")
    return kind
