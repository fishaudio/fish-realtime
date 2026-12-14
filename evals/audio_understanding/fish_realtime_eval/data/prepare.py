"""ensure_bench: download, build and verify one benchmark's data directory."""

from __future__ import annotations

import fcntl
import json
import logging
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict

from . import checksums, sources as S
from ._common import DataError
from .builders import BUILDERS

log = logging.getLogger(__name__)

# bench name -> directory under data_dir (DATA_CONTRACT.md at the suite root)
DIRS: Dict[str, str] = {
    "mmau": "MMAU",
    "mmsu": "MMSU",
    "mmar": "MMAR",
    "audiomc": "audiomc",
    "big_bench_audio": "big_bench_audio",
    "mmau_pro": "MMAU-Pro",
}
BENCHES = tuple(DIRS)
_ALIASES = {"bba": "big_bench_audio", "mmau-mini": "mmau", "mmau_mini": "mmau", "mmau-pro": "mmau_pro",
            "audio_multichallenge": "audiomc"}
# Hugging Face repositories each builder downloads (removed after a successful build unless kept)
_REPOS = {
    "mmau": [S.MMAU_PARQUET.repo],
    "mmar": [S.MMAR_META.repo],
    "mmsu": [S.MMSU_PARQUETS[0].repo],
    "audiomc": [S.AUDIOMC_PARQUET.repo],
    "big_bench_audio": [S.BBA_REPO[0]],
    "mmau_pro": [S.MMAU_PRO_ZIP.repo],
}
MARKER = ".fish_realtime_eval.json"


def _canonical(bench: str) -> str:
    key = bench.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in DIRS:
        raise ValueError(f"unknown benchmark {bench!r}; expected one of {', '.join(BENCHES)}")
    return key


@contextmanager
def _lock(data_dir: Path, bench: str):
    lock_dir = data_dir / ".locks"
    lock_dir.mkdir(parents=True, exist_ok=True)
    with (lock_dir / f"{bench}.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)  # one builder per benchmark, also across processes
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _checksum_digest(bench: str) -> str:
    from ._common import sha256_file
    return sha256_file(checksums.checksum_path(bench))


def _write_marker(root: Path, bench: str, how: str) -> None:
    (root / MARKER).write_text(json.dumps({"bench": bench, "checksums": _checksum_digest(bench), "verified": how,
                                           "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")


def ensure_bench(bench: str, data_dir: Path, verify: bool = True, *, keep_downloads: bool = False) -> Path:
    """Return the data root of ``bench`` under ``data_dir``, downloading and building it first if needed.

    - Not there yet: download the pinned public release into ``data_dir/.downloads``, build the directory,
      check every file's content against checksums/<bench>.json.gz, then move it into place. Downloads are
      removed afterwards unless ``keep_downloads``.
    - Built here before: with ``verify``, a quick check (manifest hash, every file present with its size).
    - Present but not built here (e.g. an existing copy): with ``verify``, a full content check once.
    Raises DataError if the data does not match what the published results were measured on.
    """
    bench = _canonical(bench)
    data_dir = Path(data_dir).expanduser().resolve()
    root = data_dir / DIRS[bench]
    with _lock(data_dir, bench):
        if root.exists():
            if not verify:
                return root
            marker = root / MARKER
            if marker.exists() and json.loads(marker.read_text()).get("checksums") == _checksum_digest(bench):
                checksums.verify(bench, root, deep=False)
            else:
                log.info("%s: checking the existing %s against the reference checksums", bench, root)
                checksums.verify(bench, root, deep=True)
                _write_marker(root, bench, "deep")
            return root
        work = data_dir / f".{DIRS[bench]}.partial"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        downloads = data_dir / ".downloads"
        started = time.time()
        log.info("%s: downloading and building into %s", bench, root)
        stats = BUILDERS[bench](work, downloads)
        log.info("%s: built %s in %.0f s; verifying", bench, stats, time.time() - started)
        try:
            checksums.verify(bench, work, deep=True)
        except DataError:
            log.error("%s: the build in %s does not match; left there for inspection", bench, work)
            raise
        work.rename(root)
        _write_marker(root, bench, "deep")
        if not keep_downloads:
            for repo in _REPOS[bench]:
                shutil.rmtree(downloads / repo.replace("/", "__"), ignore_errors=True)
        return root
