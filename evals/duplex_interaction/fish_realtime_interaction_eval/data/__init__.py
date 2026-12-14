"""Benchmark data: built from the public releases and checked against the data the results were measured on.

    from fish_realtime_interaction_eval.data import ensure_bench
    root = ensure_bench("fdb_v1_5", Path("./data"))   # -> ./data/fdb_v1_5/<subset>/<id>/input.wav, ...

See README.md in this directory for sources, revisions, licenses and known differences.
"""

from ._common import DataError
from .checksums import item_files, link_item, verify
from .prepare import BENCHES, DIRS, ensure_bench

__all__ = ["BENCHES", "DIRS", "DataError", "ensure_bench", "item_files", "link_item", "verify"]
