"""``fish-rt-eval run``: ask one model setting every item of the chosen benchmarks, N times, resumably.

Layout: ``<out>/<setting>/<bench>/run<k>/predictions.jsonl``, one JSON record per answered request, appended as
each finishes (a resumed run appends; the last record of a key is its answer). A rerun asks only the items without
an answer: a request that ended in an infrastructure error is asked again, while model silence after every
reminder ("no answer after N requests") and, in delegation mode, silence after the delegated result are final
results, scored as empty answers. Which errors are final is the model config's ``final_errors`` regex (default: the
reminder rule's "no answer after N requests" and a gateway's HTTP 422, its model-silence answer). A row that still
fails after every retry is scored as a wrong answer.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from fish_realtime_eval.benches import BENCHES, load_items
from fish_realtime_eval.clients import make_client
from fish_realtime_eval.config import client_section
from fish_realtime_eval.items import Item, last_by_key

logger = logging.getLogger(__name__)
FINAL_ERRORS = r"no answer after|422 Unprocessable Entity"


def run_dir(out: Path, config: Dict[str, Any], bench: str, run: int) -> Path:
    return Path(out) / config["setting_id"] / bench / f"run{run}"


def finished(record: Dict[str, Any], final_errors: str = FINAL_ERRORS) -> bool:
    if record.get("status", "ok") == "ok":
        return True
    error = (record.get("metadata") or {}).get("error") or ""
    return bool(re.search(final_errors, str(error)))


def ensure_data(bench: str, data_dir: Path, verify: bool = True) -> None:
    """Download, prepare and verify the benchmark data when it is missing (``fish_realtime_eval.data``)."""
    from fish_realtime_eval.data import ensure_bench

    ensure_bench(bench, data_dir, verify=verify)


class _Writer:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._file = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def __call__(self, item: Item) -> None:
        line = json.dumps(item.to_record(), ensure_ascii=False) + "\n"
        with self._lock:
            self._file.write(line)
            self._file.flush()

    def close(self) -> None:
        self._file.close()


def run(config: Dict[str, Any], benches: List[str], runs: int, out: Path, data_dir: Path,
        limit: Optional[int] = None, prepare_only: bool = False) -> None:
    for bench in benches:
        if bench not in BENCHES:
            raise ValueError(f"unknown benchmark {bench!r}; one of {BENCHES}")
    for bench in benches:
        ensure_data(bench, data_dir)
    if prepare_only:
        return
    infer = make_client(client_section(config))
    for bench in benches:
        items = load_items(bench, data_dir, config.get("mmau_pro") if bench == "mmau_pro" else None)
        if limit:
            items = items[:limit]  # smoke runs only; published numbers use every item
        for k in range(1, runs + 1):
            path = run_dir(out, config, bench, k) / "predictions.jsonl"
            final = config.get("final_errors") or FINAL_ERRORS
            done = {key for key, record in last_by_key(path).items() if finished(record, final)}
            todo = [copy.deepcopy(item) for item in items if item.key not in done]
            logger.info("%s %s run %d: %d of %d items to ask", config["setting_id"], bench, k, len(todo), len(items))
            if not todo:
                continue
            writer = _Writer(path)
            try:
                infer(todo, writer)
            finally:
                writer.close()
