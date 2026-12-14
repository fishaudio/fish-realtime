"""Checksums of the benchmark data the published results were measured on, and the check against them.

checksums/<bench>.json.gz holds, for one benchmark directory:
  manifest, manifest_sha256   the manifest file (MMAU-Pro: the released test.parquet) and its sha256
  files                        {relative path: [size, sha256]} for every audio file the manifest uses
                               (MMAU-Pro: {path: [size, crc32]} as listed in the released data.zip)
  pcm_sha256                   {relative path: sha256 of the WAV format and samples} for the clips that
                               were re-encoded from MP3/FLAC; a file whose bytes differ only outside the
                               samples (e.g. another FFmpeg version's encoder tag) still passes
No dataset content is stored: paths are item ids, the rest are hashes and sizes.
"""

from __future__ import annotations

import gzip
import json
import logging
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from ._common import DataError, pcm_sha256, sha256_file

log = logging.getLogger(__name__)
CHECKSUM_DIR = Path(__file__).with_name("checksums")


def checksum_path(bench: str) -> Path:
    return CHECKSUM_DIR / f"{bench}.json.gz"


def load(bench: str) -> dict:
    path = checksum_path(bench)
    if not path.exists():
        raise DataError(f"no checksum file for {bench}: {path}")
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def _crc32(path: Path) -> int:
    crc = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            crc = zlib.crc32(block, crc)
    return crc & 0xFFFFFFFF


@dataclass
class Report:
    bench: str
    checked: int = 0
    missing: List[str] = field(default_factory=list)
    wrong_size: List[str] = field(default_factory=list)
    wrong_content: List[str] = field(default_factory=list)
    header_only: List[str] = field(default_factory=list)  # re-encoded clip: same samples, other header bytes
    decoder_differs: List[str] = field(default_factory=list)  # re-encoded clip: other samples (FFmpeg version)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.wrong_size or self.wrong_content)

    def summary(self) -> str:
        parts = [f"{self.bench}: {self.checked} files checked"]
        for name in ("missing", "wrong_size", "wrong_content", "header_only", "decoder_differs"):
            values = getattr(self, name)
            if values:
                parts.append(f"{name} {len(values)} (first: {values[0]})")
        return "; ".join(parts)


def verify(bench: str, root: Path, deep: bool = True, workers: int = 8) -> Report:
    """Check a benchmark directory against its checksum file.

    deep=False: the manifest's sha256 and every file's presence and size (seconds).
    deep=True:  also every file's content (sha256; CRC-32 for MMAU-Pro). Raises DataError on a mismatch
    other than a re-encoded clip decoded slightly differently, which is logged as a warning.
    """
    ref = load(bench)
    root = Path(root)
    report = Report(bench)
    manifest = root / ref["manifest"]
    if not manifest.is_file():
        raise DataError(f"{bench}: {manifest} not found")
    if sha256_file(manifest) != ref["manifest_sha256"]:
        raise DataError(f"{bench}: {manifest.name} differs from the data the results were measured on")
    reencoded: Dict[str, str] = ref.get("pcm_sha256", {})
    crc_mode = ref.get("content_hash") == "crc32"

    def check(item):
        rel, (size, digest) = item
        path = root / rel
        if not path.is_file():
            return rel, "missing"
        if rel not in reencoded and path.stat().st_size != size:
            return rel, "wrong_size"
        if not deep:
            return rel, "ok"
        actual = _crc32(path) if crc_mode else sha256_file(path)
        if actual == digest:
            return rel, "ok"
        if rel in reencoded:
            return rel, "header_only" if pcm_sha256(path) == reencoded[rel] else "decoder_differs"
        return rel, "wrong_content"

    with ThreadPoolExecutor(workers) as pool:
        for rel, status in pool.map(check, ref["files"].items()):
            report.checked += 1
            if status != "ok":
                getattr(report, status).append(rel)
    if report.decoder_differs:
        log.warning("%s: %d re-encoded clip(s) decode to different samples with this FFmpeg (reference: "
                    "FFmpeg 9.0.1); scores may differ slightly", bench, len(report.decoder_differs))
    if not report.ok:
        raise DataError(f"verification failed: {report.summary()}")
    log.info("verified %s", report.summary())
    return report


def make(bench: str, root: Path, manifest: str, files: Iterable[str], reencoded: Iterable[str] = (),
         crc: Optional[Dict[str, List[int]]] = None, workers: int = 8) -> dict:
    """Maintainers only: record the checksums of a reference directory (the data results were measured on)."""
    root = Path(root)
    files = sorted(set(files))
    if crc is not None:  # MMAU-Pro: sizes and CRC-32 as listed in the released archive
        entries = {rel: crc[rel] for rel in files}
        content_hash = "crc32"
    else:
        with ThreadPoolExecutor(workers) as pool:
            digests = list(pool.map(lambda rel: sha256_file(root / rel), files))
        entries = {rel: [(root / rel).stat().st_size, digest] for rel, digest in zip(files, digests)}
        content_hash = "sha256"
    data = {"bench": bench, "manifest": manifest, "manifest_sha256": sha256_file(root / manifest),
            "content_hash": content_hash, "files": entries}
    pcm = {rel: pcm_sha256(root / rel) for rel in sorted(set(reencoded))}
    if pcm:
        data["pcm_sha256"] = pcm
    CHECKSUM_DIR.mkdir(exist_ok=True)
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with checksum_path(bench).open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
        gz.write(payload)  # mtime=0: the same data always gives the same file
    return data
