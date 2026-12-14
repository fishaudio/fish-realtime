"""Shared by the FDB drivers: the job list over a run tree and atomic output writes (standard library only).

Run tree (built by ``fish-rt-interact run``): ``RUN_DIR/<version>/<subset>/<id>/`` with ``input.wav`` (v1.5 also
``clean_input.wav``). A job is one (subset, sample directory, prefix); prefix "" reads input.wav and writes
output.wav, prefix "clean_" reads clean_input.wav and writes clean_output.wav.
"""

import argparse
import glob
import json
import os


def add_job_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--run-dir", required=True, help="<setting>/fdb: holds v1_0/<subset>/<id>/ and v1_5/<subset>/<id>/")
    ap.add_argument("--subsets", nargs="*", default=None, help="e.g. v1_5/user_interruption; default: all under run-dir")
    ap.add_argument("--prefixes", nargs="*", default=None,
                    help="input prefixes; default '' for v1_0, ['', 'clean_'] for v1_5")
    ap.add_argument("--limit", type=int, default=None, help="first N samples per subset only (smoke tests)")
    ap.add_argument("--seed", type=int, default=42424242)
    ap.add_argument("--overwrite", action="store_true", help="redo samples that already have an output")
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th job starting at i")


def list_jobs(a):
    """[(subset, sample dir with trailing '/', prefix)], in the order the published runs used, then sharded."""
    subsets = a.subsets or sorted(os.path.relpath(p, a.run_dir) for p in glob.glob(f"{a.run_dir}/v1_*/*")
                                  if os.path.isdir(p))
    jobs = []
    for sub in subsets:
        prefixes = a.prefixes if a.prefixes is not None else (["", "clean_"] if sub.startswith("v1_5") else [""])
        for d in sorted(glob.glob(f"{a.run_dir}/{sub}/*/"), key=lambda p: (len(p), p))[:a.limit]:
            jobs.extend((sub, d, pf) for pf in prefixes)
    si, sn = map(int, a.shard.split("/"))
    return jobs[si::sn]


def tmp_path(path: str) -> str:
    """Temporary name next to path, with the same extension (writers pick the format from it)."""
    root, ext = os.path.splitext(path)
    return f"{root}.tmp{ext}"


def write_json(path: str, obj, **kwargs) -> None:
    tmp = tmp_path(path)
    with open(tmp, "w") as f:
        json.dump(obj, f, **kwargs)
    os.replace(tmp, path)
