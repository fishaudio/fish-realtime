"""The interaction tables.

The published tables (``published_tables.json``) are printed as they were published: Part A reports the open Fish
Audio ATD (320 ms turn detection) next to open models, Part B Fish Audio's hosted Realtime API (160 ms turn
detection) next to other hosted real-time APIs. The two parts are different systems and are never compared. Inside a
part, rows are grouped by how the model is run and compared only within a group.

This package runs Fish Audio only. Every setting under ``--out`` (``<out>/<setting>/config.yaml`` with the scores
``score`` wrote to ``fdb/scores.json`` and ``cekura/scores.json``) adds one row per table it has scores for, right
after the Fish Audio row of its part (``part`` in the config): Part A, after the Fish Audio Realtime1-Mini-ATD row
quoted from the ATD technical report; Part B, after the published Fish Audio Realtime1-Mini (API) row. The row is
named after that Fish row with "this package" added, and its source is "This run".
"""

from __future__ import annotations

import json
import logging
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Dict, List, Optional

from fish_realtime_interaction_eval.config import load_model_config

log = logging.getLogger(__name__)

PUBLISHED = Path(__file__).resolve().with_name("published_tables.json")
O = "ᴼ"
MISSING = "—"
THIS_PACKAGE = " (this package)"
THIS_RUN = "This run"
THIS_RUN_LEGEND = "This run = scored with this package from the results under --out."

# (subset, key, decimals) for the v1.0 columns; v1.5 columns are (subset, behaviour label), two decimals.
V10 = [("synthetic_pause_handling", "tor", 3), ("candor_pause_handling", "tor", 3), ("icc_backchannel", "bc_tor", 3),
       ("icc_backchannel", "freq", 3), ("icc_backchannel", "jsd", 3), ("candor_turn_taking", "tor", 3),
       ("candor_turn_taking", "latency", 2), ("synthetic_user_interruption", "tor", 3),
       ("synthetic_user_interruption", "latency", 2)]
V15 = [("user_interruption", "C_RESPOND"), ("user_interruption", "C_RESUME"), ("user_backchannel", "C_RESPOND"),
       ("user_backchannel", "C_RESUME"), ("talking_to_other", "C_RESPOND"), ("talking_to_other", "C_RESUME"),
       ("background_speech", "C_RESPOND"), ("background_speech", "C_RESUME")]


def rnd(value: float, decimals: int) -> str:
    """Round half up (Python's format rounds .5 to even)."""
    return str(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def published() -> dict:
    """The published tables: legend, group labels and, per part, its tables (rows in print order) and notes."""
    return json.loads(PUBLISHED.read_text(encoding="utf-8"))


def _load(path: Path) -> Optional[dict]:
    return json.loads(path.read_text()) if path.exists() else None


def collect(out: Optional[Path]) -> List[dict]:
    """One entry per setting directory under ``out`` (sorted by name): its config and whatever scores exist. A
    directory whose config.yaml is not a config of this package is skipped with a warning."""
    rows = []
    for cfg in sorted(Path(out).glob("*/config.yaml")) if out else []:
        root = cfg.parent
        try:
            config = load_model_config(cfg)
        except ValueError as exc:
            log.warning("%s skipped: %s", root.name, exc)
            continue
        rows.append({"setting": root.name, "config": config,
                     "fdb": _load(root / "fdb" / "scores.json"),
                     "cekura": _load(root / "cekura" / "scores.json")})
    return rows


def _cell(value, decimals: int, scale: float = 1.0) -> str:
    """A missing subset or value prints as a dash, never as zero."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return MISSING
    return rnd(value * scale, decimals)


def _v10(scores: dict) -> List[str]:
    s = scores.get("v1_0") or {}
    return [_cell((s.get(sub) or {}).get(key), nd) for sub, key, nd in V10]


def _v15(scores: dict) -> List[str]:
    s = scores.get("v1_5") or {}
    return [_cell(((s.get(sub) or {}).get("behaviour") or {}).get(label), 2) for sub, label in V15]


def _ck(scores: dict) -> List[str]:
    t = scores.get("t1") or {}
    return [_cell(t.get("pause"), 1, 100), _cell(t.get("turn"), 1, 100), _cell(t.get("overall"), 1, 100),
            _cell(t.get("lat_p50"), 0)]


def _name(entry: dict) -> str:
    """The name of the published Fish row of the setting's part, marked as this package's: "Fish Audio
    Realtime1-Miniᶜ (API, this package)", "Fish Audio Realtime1-Mini-ATDᴼ (this package)"."""
    part = entry["config"]["part"]
    fish = next((p["fish_row"] for p in published()["parts"] if p["part"] == part), entry["config"]["name"] + O)
    return fish[:-1] + ", this package)" if fish.endswith(")") else fish + THIS_PACKAGE


def measured_cells(entry: dict, bench: str) -> Optional[List[str]]:
    """The cells of a setting's row in the table of ``bench``, or None when it has no scores for it."""
    if bench not in entry["config"]["benches"]:
        return None
    if bench == "cekura":
        return _ck(entry["cekura"]) if entry["cekura"] else None
    version = bench.replace("fdb_", "")
    if not (entry["fdb"] and entry["fdb"].get(version)):
        return None
    return _v10(entry["fdb"]) if bench == "fdb_v1_0" else _v15(entry["fdb"])


def _failure_notes(entries: List[dict], part: str) -> List[str]:
    """One note per v1.5 subset in which failed sessions were left out of a row of this run."""
    notes = []
    for e in entries:
        if e["config"]["part"] != part or not e["fdb"]:
            continue
        for sub, d in ((e["fdb"].get("v1_5") or {})).items():
            failed = (d or {}).get("failed_infer") or 0
            if failed:
                calls = "call" if failed == 1 else "calls"
                notes.append(f"{_name(e)}, FDB v1.5 {sub.replace('_', ' ')}: {failed} failed {calls} left out "
                             f"({d.get('judged')} of {d.get('n')} judged).")
    return notes


def _md_table(title: str, cols: List[str], blocks: List[tuple]) -> List[str]:
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for label, rows in blocks:
        if not rows:
            continue
        lines.append("| *" + label + "* |" + " |" * (len(cols) - 1))
        for row in rows:
            first = f"**{row['model']}**" if row.get("bold") else row["model"]
            lines.append("| " + " | ".join([first, *row["cells"], row["source"]]) + " |")
    return lines + [""]


def _with_measured(table: dict, fish_row: str, groups: List[str], entries: List[dict]) -> List[dict]:
    """The published rows of a table with this run's rows inserted right after the part's Fish Audio row."""
    rows = [dict(r) for r in table["rows"]]
    at = next((i + 1 for i, r in enumerate(rows) if r["model"] == fish_row), len(rows))
    group = rows[at - 1]["group"] if rows else groups[0]
    added = []
    for e in entries:
        cells = measured_cells(e, table["bench"])
        if cells is not None:
            added.append({"group": group, "model": _name(e), "bold": False, "cells": cells, "source": THIS_RUN,
                          "this_run": True, "setting": e["setting"]})
    return rows[:at] + added + rows[at:]


def tables(entries: List[dict]) -> Dict[str, object]:
    """The published tables plus this run's rows; returns {"markdown": str, "json": {table: [row, ...]}}.

    A JSON row is {"group", "model", "cells", "source"}; a row of this run also has "this_run": true and "setting"
    (its directory under --out)."""
    pub = published()
    out_json: Dict[str, list] = {}
    md: List[str] = []
    any_measured = False
    for part in pub["parts"]:
        mine = [e for e in entries if e["config"]["part"] == part["part"]]
        md += [f"## {part['heading']}", ""]
        for table in part["tables"]:
            rows = _with_measured(table, part["fish_row"], part["groups"], mine)
            any_measured |= any(r.get("this_run") for r in rows)
            blocks = [(pub["groups"][g], [r for r in rows if r["group"] == g]) for g in part["groups"]]
            md += _md_table(table["title"], table["columns"], blocks)
            out_json[table["title"]] = [
                {"group": g, "model": r["model"], "cells": r["cells"], "source": r["source"],
                 **({"this_run": True, "setting": r["setting"]} if r.get("this_run") else {})}
                for g, (_, block) in zip(part["groups"], blocks) for r in block]
        md += [n + "\n" for n in part["notes"]]
        failures = _failure_notes(mine, part["part"])
        if failures:
            md += ["**Failed calls in this run.** " + " ".join(failures) + "\n"]
    legend = pub["legend"] + (" " + THIS_RUN_LEGEND if any_measured else "")
    return {"markdown": "\n".join([legend, ""] + md).rstrip(), "json": out_json}
