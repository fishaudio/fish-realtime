"""Benchmark data: built from the public releases and checked against the data the results were measured on.

    from fish_realtime_eval.data import ensure_bench
    root = ensure_bench("mmsu", Path("./data"))   # -> ./data/MMSU, ready for the MMSU benchmark class

See README.md in this directory for sources, revisions, licenses and the fixes applied.
"""

from ._common import DataError
from .checksums import verify
from .prepare import BENCHES, DIRS, ensure_bench

__all__ = ["BENCHES", "DIRS", "DataError", "ensure_bench", "verify"]
