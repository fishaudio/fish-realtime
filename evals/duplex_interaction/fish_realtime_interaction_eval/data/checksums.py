"""Checksums of the benchmark data our published results were measured on, and the check against them.

checksums/<bench>.json.gz holds ``{"bench": ..., "content_hash": "sha256", "files": {relative path: [size, sha256]}}``
for every file of one benchmark directory. Nothing else is stored: paths are subset names, item ids and the
release's file names. For the CANDOR subsets in particular, the file carries ids, sizes and hashes only.
"""

from __future__ import annotations

import functools
import gzip
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from ._common import DataError, sha256_file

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


@functools.lru_cache(maxsize=None)
def _items(bench: str) -> Dict[Tuple[str, str], Tuple[str, ...]]:
    """(subset, item id) -> the file names the checksum file lists for <subset>/<id>/."""
    items: Dict[Tuple[str, str], List[str]] = {}
    for rel in load(bench)["files"]:
        parts = rel.split("/")
        if len(parts) == 3:
            items.setdefault((parts[0], parts[1]), []).append(parts[2])
    return {k: tuple(sorted(v)) for k, v in items.items()}


def item_files(bench: str, subset: str, item: str) -> Tuple[str, ...]:
    """The file names checksums/<bench>.json.gz lists for <subset>/<item>/ (empty for an item it does not list)."""
    return _items(bench).get((subset, item), ())


def link_item(bench: str, subset: str, item: str, src: Path, dst: Path) -> Tuple[str, ...]:
    """Symlink into ``dst`` the files of ``src`` (the directory <subset>/<item>/ of a data root) that the checksum
    file lists, and nothing else; returns their names.

    A data directory may hold more than the release, e.g. another model's output.wav or a judge verdict written next
    to the inputs. Such a file must never reach a run tree, where it would pass for this model's output or verdict.
    """
    names = item_files(bench, subset, item)
    for name in names:
        link = Path(dst) / name
        if (Path(src) / name).exists() and not os.path.lexists(link):
            os.symlink(Path(src) / name, link)
    return names


def select(files: Dict[str, list], subsets: Optional[Iterable[str]]) -> Dict[str, list]:
    """The entries under the given top-level directories (all entries when subsets is None)."""
    if subsets is None:
        return files
    keep = set(subsets)
    return {rel: v for rel, v in files.items() if rel.split("/", 1)[0] in keep}


@dataclass
class Report:
    bench: str
    checked: int = 0
    bytes: int = 0
    missing: List[str] = field(default_factory=list)
    wrong_size: List[str] = field(default_factory=list)
    wrong_content: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not (self.missing or self.wrong_size or self.wrong_content)

    def summary(self) -> str:
        parts = [f"{self.bench}: {self.checked} files ({self.bytes / 1e6:.1f} MB) checked"]
        for name in ("missing", "wrong_size", "wrong_content"):
            values = getattr(self, name)
            if values:
                parts.append(f"{name} {len(values)} (first: {', '.join(sorted(values)[:3])})")
        return "; ".join(parts)


def verify(bench: str, root: Path, deep: bool = True, subsets: Optional[Iterable[str]] = None,
           workers: int = 8) -> Report:
    """Check a benchmark directory against its checksum file (only ``subsets`` when given).

    deep=False: every file is present with its size (seconds).
    deep=True:  also every file's sha256 (symlinks are followed).
    Files the checksum file does not list (e.g. model outputs written next to the inputs) are ignored.
    Raises DataError on any mismatch.
    """
    files = select(load(bench)["files"], subsets)
    root = Path(root)
    report = Report(bench)

    def check(item):
        rel, (size, digest) = item
        path = root / rel
        if not path.is_file():
            return rel, size, "missing"
        if path.stat().st_size != size:
            return rel, size, "wrong_size"
        if deep and sha256_file(path) != digest:
            return rel, size, "wrong_content"
        return rel, size, "ok"

    with ThreadPoolExecutor(workers) as pool:
        for rel, size, status in pool.map(check, sorted(files.items())):
            report.checked += 1
            report.bytes += size
            if status != "ok":
                getattr(report, status).append(rel)
    if not report.ok:
        raise DataError(f"{root} does not match the data our results were measured on: {report.summary()}")
    log.info("verified (%s) %s", "sha256" if deep else "sizes", report.summary())
    return report


def make(bench: str, root: Path, files: Iterable[str], workers: int = 8) -> dict:
    """Maintainers only: record sizes and sha256 of ``files`` (relative to root) of a reference directory."""
    root = Path(root)
    files = sorted(set(files))
    with ThreadPoolExecutor(workers) as pool:
        digests = list(pool.map(lambda rel: sha256_file(root / rel), files))
    entries = {rel: [(root / rel).stat().st_size, digest] for rel, digest in zip(files, digests)}
    data = {"bench": bench, "content_hash": "sha256", "files": entries}
    CHECKSUM_DIR.mkdir(exist_ok=True)
    payload = json.dumps(data, separators=(",", ":"), sort_keys=True).encode("utf-8")
    with checksum_path(bench).open("wb") as raw, \
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=9, mtime=0) as gz:
        gz.write(payload)  # no file name, mtime=0: the same data always gives the same bytes
    return data
