"""Maintainers only: write checksums/<bench>.json.gz from the data directory the published results were measured on.

    python -m fish_realtime_interaction_eval.data.make_checksums fdb_v1_0 --root /path/to/v1_0
    python -m fish_realtime_interaction_eval.data.make_checksums fdb_v1_5 --root /path/to/v1_5
    python -m fish_realtime_interaction_eval.data.make_checksums cekura   --root /path/to/turn-taking-bench

Only the released data is recorded. Anything else in the directory (model outputs written next to the inputs,
logs, macOS metadata, Hugging Face's .cache/) is left out and listed on stderr.
  - Full-Duplex-Bench: every <subset>/<id>/ must hold all of the release's per-item files (sources.py); the
    release's few subset-level files are kept too. Symlinks (e.g. CANDOR subsets linked in) are followed and
    hashed by their target's content.
  - Cekura: the file list of the pinned Hugging Face commit (needs network, no token).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

from . import checksums, sources as S
from ._common import DataError, ignored, walk_files

_FDB = {"fdb_v1_0": S.FDB_V1_0_SUBSETS, "fdb_v1_5": S.FDB_V1_5_SUBSETS}


def fdb_files(root: Path, subsets: Dict[str, S.Subset]) -> Tuple[List[str], List[str], Dict[str, int]]:
    """(kept, left out, items per subset) for a Full-Duplex-Bench directory <root>/<subset>/<id>/<files>."""
    keep, skip, items = [], [], Counter()
    for rel in walk_files(root):
        parts = rel.split("/")
        spec = subsets.get(parts[0])
        if spec is None or ignored(rel):
            skip.append(rel)
        elif len(parts) == 2 and parts[1] in spec.extra_files:
            keep.append(rel)
        elif len(parts) == 3 and parts[2] in spec.item_files:
            keep.append(rel)
        else:
            skip.append(rel)
    kept = set(keep)
    for name, spec in subsets.items():
        ids = sorted({r.split("/")[1] for r in keep if r.startswith(name + "/") and r.count("/") == 2})
        items[name] = len(ids)
        missing = [f"{name}/{i}/{f}" for i in ids for f in spec.item_files if f"{name}/{i}/{f}" not in kept]
        missing += [f"{name}/{f}" for f in spec.extra_files if f"{name}/{f}" not in kept]
        if missing:
            raise DataError(f"{root}: {len(missing)} release file(s) missing, e.g. {missing[:3]}")
        if len(ids) != spec.items:
            raise DataError(f"{root}/{name}: {len(ids)} items, sources.py expects {spec.items}")
    return keep, skip, dict(items)


def hf_files(root: Path, spec: S.HFDataset) -> Tuple[List[str], List[str]]:
    from huggingface_hub import HfApi

    released = set(HfApi().list_repo_files(spec.repo, repo_type="dataset", revision=spec.revision))
    local = set(walk_files(root))
    missing = sorted(released - local)
    if missing:
        raise DataError(f"{root}: {len(missing)} file(s) of {spec.repo}@{spec.revision[:10]} missing, e.g. {missing[:3]}")
    return sorted(released), sorted(local - released)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bench", choices=["fdb_v1_0", "fdb_v1_5", "cekura"])
    parser.add_argument("--root", required=True, type=Path, help="the reference data directory")
    args = parser.parse_args(argv)
    items = {}
    if args.bench in _FDB:
        keep, skip, items = fdb_files(args.root, _FDB[args.bench])
    else:
        keep, skip = hf_files(args.root, S.CEKURA)
    data = checksums.make(args.bench, args.root, keep)
    for rel in skip[:20]:
        print(f"left out: {rel}", file=sys.stderr)
    if len(skip) > 20:
        print(f"left out: ... {len(skip) - 20} more", file=sys.stderr)
    total = sum(size for size, _ in data["files"].values())
    print(json.dumps({"bench": args.bench, "files": len(keep), "bytes": total, "items": items,
                      "left_out": len(skip), "written": checksums.checksum_path(args.bench).name}))


if __name__ == "__main__":
    main()
