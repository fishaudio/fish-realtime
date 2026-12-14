"""Cekura Track 1 scores from the harness's own report (no rescoring): ``<setting>/cekura/scores.json`` =
{"t1": {...}} with

    pause, pause_ci, pause_n        pause handling: share of mid-turn pauses the model did not talk into, 95% CI, n
    turn, turn_ci, turn_n           turn taking: share of turn ends the model replied to
    lat_p50, lat_p50_ci, lat_p90    reply latency after the true turn end, ms; lat_n replies
    overall, overall_ci             mean of pause handling and turn taking
    n_conv                          calls scored

All values are the report's headline scorecard, unrounded.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

log = logging.getLogger(__name__)


def _ci(x: Dict[str, Any]) -> list:
    c = x.get("ci95") or {}
    return [c.get("lo"), c.get("hi")]


def t1_scores(report: Dict[str, Any]) -> Dict[str, Any]:
    sc = report["blocks"][report["headline_block"]]["scorecard"]
    ph, tt, ov = sc["pause_handling"], sc["turn_taking"], sc["overall"]
    lat = tt["latency_ms"]
    return {"n_conv": report["conversations_scored"], "pause": ph["value"], "pause_ci": _ci(ph), "pause_n": ph["n"],
            "turn": tt["value"], "turn_ci": _ci(tt), "turn_n": tt["n"],
            "lat_p50": lat["p50"]["value"], "lat_p50_ci": _ci(lat["p50"]), "lat_p90": lat["p90"]["value"],
            "lat_n": lat["n"], "overall": ov["value"], "overall_ci": _ci(ov)}


def score_cekura(config: Dict[str, Any], setting_dir: Path) -> Optional[Dict[str, Any]]:
    t1 = Path(setting_dir) / "cekura" / "t1"
    if not (t1 / "report.json").is_file():
        log.warning("%s: no Cekura report (run `fish-rt-interact run --bench cekura` first); skipped", t1)
        return None
    run = json.loads((t1 / "run.json").read_text())
    if run.get("failures"):
        log.warning("%s: %d call(s) failed in this run; scored on the rest", t1, len(run["failures"]))
    scores = {"t1": t1_scores(json.loads((t1 / "report.json").read_text()))}
    (Path(setting_dir) / "cekura" / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    return scores
