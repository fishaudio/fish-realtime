"""Builders: public release -> benchmark directory.

    fdb_v1_0, fdb_v1_5   <root>/<subset>/<id>/<files>, as in the official Full-Duplex-Bench download
    cekura               the Hugging Face dataset as released (parquet, manifest.json, specs/, renders, ...)

Each builder writes into ``out`` (an empty directory) from the pinned sources in ``sources.py`` and returns a
few counts for the log. checksums/<bench>.json.gz verifies the result.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, Tuple

from . import sources as S
from ._common import extract_subset, fetch_drive, fetch_hf_snapshot

log = logging.getLogger(__name__)


def _count_items(out: Path, subsets) -> Dict[str, int]:
    return {s: sum(1 for p in (out / s).iterdir() if p.is_dir()) for s in subsets}


def _build_drive(zips: Tuple[S.DriveZip, ...], folder: str, out: Path, downloads: Path) -> Dict[str, int]:
    files = 0
    for spec in zips:
        archive = fetch_drive(spec, downloads / "full-duplex-bench" / folder / f"{spec.subset}.zip")
        files += extract_subset(archive, spec.subset, out)
    return {"files": files, **_count_items(out, [z.subset for z in zips])}


def build_fdb_v1_0(out: Path, downloads: Path) -> Dict[str, int]:
    """FDB v1.0 public subsets (ICC backchannel, synthetic pause handling, synthetic user interruption).

    The two CANDOR subsets come from a gated repository and are added by ``build_candor``.
    """
    return _build_drive(S.FDB_V1_0_ZIPS, "v1.0", out, downloads)


def build_candor(out: Path, downloads: Path) -> Dict[str, int]:
    """FDB v1.0 CANDOR subsets from BetterUp's gated Hugging Face dataset (needs approved access + HF_TOKEN)."""
    fetch_hf_snapshot(S.CANDOR, out, patterns=[f"{s}/*" for s in S.CANDOR_SUBSETS], gated=True)
    return _count_items(out, S.CANDOR_SUBSETS)


def build_fdb_v1_5(out: Path, downloads: Path) -> Dict[str, int]:
    """FDB v1.5: user interruption, user backchannel (98 items; the dataset README says 99), talking to
    others, background speech."""
    return _build_drive(S.FDB_V1_5_ZIPS, "v1.5", out, downloads)


def build_cekura(out: Path, downloads: Path) -> Dict[str, int]:
    """Cekura turn-taking-bench public set, the whole dataset at the pinned commit (Track 1 reads the parquet
    and JSON files at the top level; Track 2 streams the caller clips in interruption-clips/renders/)."""
    fetch_hf_snapshot(S.CEKURA, out)
    return {"files": sum(1 for p in out.rglob("*") if p.is_file())}


BUILDERS = {
    "fdb_v1_0": build_fdb_v1_0,
    "fdb_v1_5": build_fdb_v1_5,
    "cekura": build_cekura,
}
