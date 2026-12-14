"""ensure_bench: download, build and verify one benchmark's data directory."""

from __future__ import annotations

import fcntl
import json
import logging
import os
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Optional, Tuple

from . import checksums, sources as S
from ._common import DataError, _gated_message, sha256_file
from .builders import BUILDERS, build_candor

log = logging.getLogger(__name__)

# bench name -> directory under data_dir
DIRS: Dict[str, str] = {"fdb_v1_0": "fdb_v1_0", "fdb_v1_5": "fdb_v1_5", "cekura": "cekura"}
BENCHES = tuple(DIRS)
_ALIASES = {"v1_0": "fdb_v1_0", "v1.0": "fdb_v1_0", "fdb_v1.0": "fdb_v1_0", "fdb-v1.0": "fdb_v1_0",
            "v1_5": "fdb_v1_5", "v1.5": "fdb_v1_5", "fdb_v1.5": "fdb_v1_5", "fdb-v1.5": "fdb_v1_5",
            "turn-taking-bench": "cekura", "turn_taking_bench": "cekura"}
# downloads of each benchmark under data_dir/.downloads (Hugging Face datasets download straight into the build)
_DOWNLOADS = {"fdb_v1_0": "full-duplex-bench/v1.0", "fdb_v1_5": "full-duplex-bench/v1.5"}
STATE_DIR = ".fish_rt_interact"  # under data_dir: locks and verification records (never inside a data root)

# The part of each benchmark that its builder makes (None: the whole directory). FDB v1.0's CANDOR subsets are
# a separate part: they come from a gated repository and can be added later or left out (FDB_SKIP_CANDOR=1).
_MAIN_PART: Dict[str, Tuple[str, Optional[Tuple[str, ...]]]] = {
    "fdb_v1_0": ("public", tuple(z.subset for z in S.FDB_V1_0_ZIPS)),
    "fdb_v1_5": ("all", None),
    "cekura": ("all", None),
}


def _canonical(bench: str) -> str:
    key = bench.strip().lower()
    key = _ALIASES.get(key, key)
    if key not in DIRS:
        raise ValueError(f"unknown benchmark {bench!r}; expected one of {', '.join(BENCHES)}")
    return key


def skip_candor() -> bool:
    return os.environ.get("FDB_SKIP_CANDOR", "").strip().lower() in ("1", "true", "yes")


@contextmanager
def _lock(data_dir: Path, bench: str):
    state = data_dir / STATE_DIR
    state.mkdir(parents=True, exist_ok=True)
    with (state / f"{bench}.lock").open("w") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)  # one builder per benchmark, also across processes
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


class _Record:
    """Which parts of a data root were fully verified (sha256), for which checksum file and which directory."""

    def __init__(self, data_dir: Path, bench: str, root: Path):
        self.path = data_dir / STATE_DIR / f"{bench}.json"
        self.key = {"bench": bench, "checksums": sha256_file(checksums.checksum_path(bench)),
                    "root": str(root.resolve())}
        self.parts: Dict[str, str] = {}
        if self.path.exists():
            data = json.loads(self.path.read_text())
            if all(data.get(k) == v for k, v in self.key.items()):
                self.parts = data.get("parts", {})

    def save(self) -> None:
        self.key["root"] = str(Path(self.key["root"]).resolve())
        self.path.write_text(json.dumps({**self.key, "parts": self.parts,
                                         "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}) + "\n")


def _check_part(bench: str, root: Path, part: str, subsets, record: _Record) -> None:
    if record.parts.get(part):
        checksums.verify(bench, root, deep=False, subsets=subsets)
    else:
        log.info("%s: checking %s (%s) against the reference checksums once", bench, root, part)
        checksums.verify(bench, root, deep=True, subsets=subsets)
        record.parts[part] = "sha256"


def _candor_precheck() -> None:
    """Fail before any download if the CANDOR subsets will be needed but this account cannot get them."""
    try:
        from huggingface_hub import auth_check
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:  # older huggingface_hub: the download itself reports the problem
        return
    try:
        auth_check(S.CANDOR.repo, repo_type="dataset")
    except (GatedRepoError, RepositoryNotFoundError) as exc:
        raise DataError(_gated_message(S.CANDOR, exc)) from exc
    except Exception as exc:  # network trouble etc.: let the download report it
        log.debug("CANDOR access pre-check skipped: %s", exc)


def _ensure_candor(root: Path, data_dir: Path, downloads: Path, verify: bool, record: _Record) -> None:
    """Add the CANDOR subsets that root lacks, each subset on its own (an interrupted earlier call may have added
    only one); every subset already there is checked first."""
    missing = [s for s in S.CANDOR_SUBSETS if not (root / s).exists()]
    if not missing:
        if verify:
            _check_part("fdb_v1_0", root, "candor", S.CANDOR_SUBSETS, record)
        return
    present = [s for s in S.CANDOR_SUBSETS if s not in missing]
    if verify:
        for subset in present:
            _check_part("fdb_v1_0", root, f"candor:{subset}", (subset,), record)
    if skip_candor():
        log.warning("fdb_v1_0: FDB_SKIP_CANDOR is set, so %s left out; v1.0 results then lack them",
                    " and ".join(missing))
        return
    work = data_dir / f".{DIRS['fdb_v1_0']}.candor.partial"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    started = time.time()
    stats = build_candor(work, downloads)
    log.info("fdb_v1_0: CANDOR subsets %s downloaded in %.0f s; verifying %s", stats, time.time() - started, missing)
    try:
        checksums.verify("fdb_v1_0", work, deep=True, subsets=missing)
    except DataError:
        log.error("fdb_v1_0: the CANDOR download in %s does not match; left there for inspection", work)
        raise
    for subset in missing:
        # root may be a symlink to another file system, where a move is a copy: copy next to the target first, then
        # rename, so that a subset is either absent or complete
        stage = root / f".{subset}.partial"
        shutil.rmtree(stage, ignore_errors=True)
        shutil.move(str(work / subset), str(stage))
        os.rename(stage, root / subset)
    shutil.rmtree(work, ignore_errors=True)
    if verify or not present:
        record.parts["candor"] = "sha256"


def ensure_bench(bench: str, data_dir: Path, verify: bool = True, *, keep_downloads: bool = False) -> Path:
    """Return the data root of ``bench`` under ``data_dir``, downloading and building it first if needed.

    - Not there yet: download the pinned public release into ``data_dir/.downloads``, build the directory,
      check every file's sha256 against checksums/<bench>.json.gz, then move it into place. Downloads are
      removed afterwards unless ``keep_downloads``.
    - Built or fully checked here before: with ``verify``, a quick check (every file present with its size).
    - Present but never checked (e.g. an existing copy, or a symlink to one): with ``verify``, a full sha256
      check once. The record of what was checked lives in ``data_dir/.fish_rt_interact``, not in the directory;
      the only write into an existing directory is adding fdb_v1_0's CANDOR subsets when they are missing.
    - fdb_v1_0 also needs the gated CANDOR subsets (HF_TOKEN of an approved account). Set FDB_SKIP_CANDOR=1 to
      prepare it without them; they are added on a later call without that variable.
    Raises DataError if the data does not match what the published results were measured on.
    """
    bench = _canonical(bench)
    data_dir = Path(data_dir).expanduser().absolute()
    root = data_dir / DIRS[bench]
    downloads = data_dir / ".downloads"
    part, subsets = _MAIN_PART[bench]
    with _lock(data_dir, bench):
        record = _Record(data_dir, bench, root)
        if root.exists():
            if verify:
                _check_part(bench, root, part, subsets, record)
        else:
            if bench == "fdb_v1_0" and not skip_candor():
                _candor_precheck()
            work = data_dir / f".{DIRS[bench]}.partial"
            shutil.rmtree(work, ignore_errors=True)
            work.mkdir(parents=True)
            started = time.time()
            log.info("%s: downloading and building into %s", bench, root)
            stats = BUILDERS[bench](work, downloads)
            log.info("%s: built %s in %.0f s; verifying", bench, stats, time.time() - started)
            try:
                checksums.verify(bench, work, deep=True, subsets=subsets)
            except DataError:
                log.error("%s: the build in %s does not match; left there for inspection", bench, work)
                raise
            work.rename(root)
            record.parts = {part: "sha256"}
            if not keep_downloads and bench in _DOWNLOADS:
                shutil.rmtree(downloads / _DOWNLOADS[bench], ignore_errors=True)
                for empty in (downloads / _DOWNLOADS[bench]).parents:
                    if empty == data_dir:
                        break
                    try:
                        empty.rmdir()  # only if nothing else is downloading there
                    except OSError:
                        break
        if bench == "fdb_v1_0":
            _ensure_candor(root, data_dir, downloads, verify, record)
        record.save()
    return root
