"""Full-Duplex-Bench inference for open models, offline (the official FDB protocol for open models).

Each sample's whole input file goes through the model step by step without a wall clock, and the model's output is
written on the input's timeline: ``output.wav`` (v1.5 also ``clean_output.wav`` for ``clean_input.wav``), exactly as
long as the input. The model code runs in the model's own environment: this module only builds the run tree and
starts the driver (``drivers/<driver>_fdb.py``, see drivers/README.md) as a subprocess.

Run tree: ``<setting>/fdb/<version>/<subset>/<id>/`` holds symlinks to the files of ``<root>/<subset>/<id>/`` that
data/checksums/<bench>.json.gz lists (nothing else from the data directory), plus what the driver and the scorer
write. A rerun is a resume: the tree is completed,
drivers skip every sample whose output already exists (outputs are written atomically), and no driver starts when
nothing is left.

Config (``fdb:`` section; strings may use ${VAR} / ${VAR:-default}):

    fdb:
      runner: offline
      driver: personaplex                  # drivers/personaplex_fdb.py
      python: ${PERSONAPLEX_PYTHON}        # interpreter of the model's environment
      args: [--ckpt-dir, "${PERSONAPLEX_7B_DIR}"]   # driver flags
      env: {OMP_NUM_THREADS: "4"}          # optional, added to the driver's environment
      shards: 1                            # optional: concurrent driver processes (--shard i/n), same GPUs

``FDB_DRIVERS_DIR`` overrides where the drivers are looked up (default: ``drivers/`` next to the package).

The driver runs with ``<setting>/fdb/logs`` as its working directory. Relative paths are taken from the directory
``fish-rt-interact`` is started in and made absolute first: ``python`` when it is a path (not a bare command looked up
on PATH), ``FDB_DRIVERS_DIR``, and every entry of ``args`` that names an existing file or directory from there.
"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional

from fish_realtime_interaction_eval.config import expand
from fish_realtime_interaction_eval.data import item_files, link_item

log = logging.getLogger(__name__)

SUBSETS = {
    "v1_0": ("icc_backchannel", "synthetic_pause_handling", "synthetic_user_interruption", "candor_pause_handling",
             "candor_turn_taking"),
    "v1_5": ("user_interruption", "user_backchannel", "talking_to_other", "background_speech"),
}
PREFIXES = {"v1_0": ("",), "v1_5": ("", "clean_")}  # input.wav -> output.wav, clean_input.wav -> clean_output.wav


def drivers_dir() -> Path:
    return Path(os.path.abspath(os.environ.get("FDB_DRIVERS_DIR") or Path(__file__).resolve().parents[2] / "drivers"))


def absolute_spec(spec: dict) -> dict:
    """An expanded ``fdb`` section with the paths the driver gets made absolute (see the module docstring), plus
    ``driver_path``, the driver script. Paths are made absolute without resolving symlinks (a virtualenv's python is
    one)."""
    out = dict(spec)
    python = str(out["python"])
    if os.sep in python and not os.path.isabs(python):
        out["python"] = os.path.abspath(python)
    out["args"] = [os.path.abspath(a) if not os.path.isabs(a) and os.path.exists(a) else a
                   for a in (str(a) for a in out.get("args") or [])]
    out["driver_path"] = str(drivers_dir() / f"{out['driver']}_fdb.py")
    return out


def sample_ids(subset_dir: Path) -> List[str]:
    """Sample directories in the drivers' order: shorter names first, then by name (1, 2, ..., 10, ...)."""
    return sorted((p.name for p in subset_dir.iterdir() if p.is_dir()), key=lambda x: (len(x), x))


def build_tree(fdb_dir: Path, roots: Dict[str, Path], subsets: Optional[List[str]], limit: Optional[int]) -> Dict[str, List[Path]]:
    """Mirror the selected samples of every root into fdb_dir with symlinks to their data files (only those the
    checksum file lists). Returns {"v1_0/<subset>": [dirs]}."""
    tree = {}
    for version, root in roots.items():
        root = Path(root).resolve()
        for subset in SUBSETS[version]:
            if subsets and subset not in subsets:
                continue
            src = root / subset
            if not src.is_dir():
                log.warning("%s/%s is not in %s; skipped", version, subset, root)
                continue
            bench = f"fdb_{version}"
            found = sample_ids(src)
            ids = [i for i in found if item_files(bench, subset, i)]
            if len(ids) < len(found):
                log.warning("%s: %d directories the checksum file does not list: skipped", src, len(found) - len(ids))
            dirs = []
            for i in ids[:limit]:
                dst = fdb_dir / version / subset / i
                dst.mkdir(parents=True, exist_ok=True)
                link_item(bench, subset, i, src / i, dst)
                dirs.append(dst)
            tree[f"{version}/{subset}"] = dirs
    if subsets:
        unknown = set(subsets) - {k.split("/")[1] for k in tree}
        if unknown:
            log.warning("no such FDB subset in the selected versions: %s", sorted(unknown))
    return tree


def missing_outputs(tree: Dict[str, List[Path]]) -> List[Path]:
    out = []
    for key, dirs in tree.items():
        for d in dirs:
            for pf in PREFIXES[key.split("/")[0]]:
                if (d / f"{pf}input.wav").exists() and not (d / f"{pf}output.wav").exists():
                    out.append(d / f"{pf}output.wav")
    return out


def run_fdb_offline(config: dict, setting_dir: Path, roots: Dict[str, Path], subsets: Optional[List[str]] = None,
                    limit: Optional[int] = None) -> None:
    spec = absolute_spec(expand(config["fdb"]))  # before the driver starts in another working directory
    driver = Path(spec["driver_path"])
    if not driver.is_file():
        raise FileNotFoundError(f"driver {driver} not found (set FDB_DRIVERS_DIR)")
    fdb_dir = Path(setting_dir).resolve() / "fdb"
    tree = build_tree(fdb_dir, roots, subsets, limit)
    todo = missing_outputs(tree)
    total = sum(len(PREFIXES[k.split("/")[0]]) * len(v) for k, v in tree.items())
    log.warning("%s: %d of %d outputs to infer", config.get("setting_id", setting_dir), len(todo), total)
    if not todo:
        return
    shards = int(spec.get("shards", 1))
    logs = fdb_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **{k: str(v) for k, v in (spec.get("env") or {}).items()}, "PYTHONUNBUFFERED": "1"}
    base = [spec["python"], str(driver), "--run-dir", str(fdb_dir), "--subsets", *tree]
    if limit:
        base += ["--limit", str(limit)]
    procs = []
    for i in range(shards):
        cmd = base + ["--shard", f"{i}/{shards}"] + spec["args"]
        path = logs / f"infer_{i}.log"
        log.warning("starting %s (log %s)", " ".join(cmd), path)
        with open(path, "a") as f:
            f.write(f"### {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(cmd)}\n")
            f.flush()
            procs.append((subprocess.Popen(cmd, cwd=logs, env=env, stdout=f, stderr=subprocess.STDOUT), path))
    rcs = [(p.wait(), path) for p, path in procs]
    left = missing_outputs(tree)
    bad = [str(path) for rc, path in rcs if rc]
    if bad or left:
        raise RuntimeError(f"{config.get('setting_id', setting_dir)}: driver exit codes {[rc for rc, _ in rcs]}, "
                           f"{len(left)} outputs still missing (e.g. {[str(p) for p in left[:3]]}); see {bad or logs}")
