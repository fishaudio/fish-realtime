"""``fish-rt-eval score``: score every finished run of a model setting.

Per run directory (``<out>/<setting>/<bench>/run<k>/``) it writes ``score.json`` (the headline and the details) and
``per_item.jsonl`` (each item's headline value, which ``report`` averages over runs and bootstraps):

* MMAU test-mini, MMAR, MMSU: the post-processed choice accuracy (headline), the released official accuracy beside
  it, and with ``--choice-judge`` the MMAU/MMAR LLM-judge accuracy (the tech report's grading).
* Big Bench Audio: the LLM judge's accuracy over all generations.
* Audio MultiChallenge: APR (headline) and ARS.
* MMAU-Pro: the released scorer's total; the predictions file is always written, the GPU scorer runs only when its
  environment is configured (see ``scoring/mmau_pro.py``).

Judge verdicts are cached next to the run; ``--cache-only`` scores without any judge call (and fails on a miss).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from fish_realtime_eval.items import Item, last_by_key, write_json
from fish_realtime_eval.scoring.official import accuracy_summary
from fish_realtime_eval.scoring.postprocess import postprocess
from fish_realtime_eval.scoring.text import strip_thinking

logger = logging.getLogger(__name__)
EXPECTED = {"mmau": 1000, "mmar": 1000, "mmsu": 5000, "audiomc": 452, "big_bench_audio": 3000, "mmau_pro": 5305}
CHOICE_BENCHES = ("mmau", "mmar", "mmsu")


def _rows(path: Path) -> List[Dict[str, Any]]:
    rows = []
    for record in last_by_key(path).values():
        metadata = record.get("metadata") or {}
        rows.append({"key": record["key"], "hyp_text": record.get("hyp_text"), "target_text": record.get("target_text"),
                     "choices": metadata.get("choices"), "metadata": metadata,
                     "status": record.get("status", "ok"), "error": metadata.get("error")})
    return rows


def quality(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    return {"sample_count": len(rows),
            "error_count": sum(row["status"] == "error" for row in rows),
            "empty_answer_count": sum(not strip_thinking(row.get("hyp_text") or "") for row in rows)}


def _write_per_item(run: Path, values: Dict[str, Any]) -> None:
    """One line per item: its value, and for Big Bench Audio the number of judged generations it averages ("n")."""
    with (run / "per_item.jsonl").open("w") as stream:
        for key, value in values.items():
            row = {"key": key, "value": value[0], "n": value[1]} if isinstance(value, tuple) else {"key": key, "value": value}
            stream.write(json.dumps(row) + "\n")


def score_run(run: Path, bench: str, config: Dict[str, Any], cache_only: bool = False,
              choice_judge: bool = False) -> Optional[Dict[str, Any]]:
    """Score one run directory; None when it is not complete yet."""
    from fish_realtime_eval.runner import FINAL_ERRORS, finished

    rows = _rows(run / "predictions.jsonl")
    counts = quality(rows)
    final = config.get("final_errors") or FINAL_ERRORS
    retryable = sum(row["status"] == "error" and not finished({"status": "error", "metadata": {"error": row["error"]}},
                                                               final) for row in rows)
    counts["retryable_error_count"] = retryable
    if len(rows) < EXPECTED[bench] or retryable * 2 > counts["sample_count"]:
        logger.warning("%s: %d of %d items answered, %d retryable errors: not scored yet (rerun `run` first)", run,
                       len(rows), EXPECTED[bench], retryable)
        return None
    result: Dict[str, Any] = {"bench": bench, "quality": counts}
    per_item: Dict[str, Optional[float]] = {}
    if bench in CHOICE_BENCHES:
        relaxed = False  # the spoken-option rule was for audio-only duplex models, not Fish
        post = postprocess(bench, rows, relaxed=relaxed)
        result["official"] = accuracy_summary(bench, rows)
        result["post"] = post
        result["headline"] = post["post_acc"]
        per_item = _choice_per_item(bench, rows, relaxed)
        judge_headline = config.get("choice_headline") == "judge" and bench in ("mmau", "mmar")
        if (choice_judge or judge_headline) and bench in ("mmau", "mmar"):
            from fish_realtime_eval.scoring.judges import judge_choices

            judged = judge_choices(bench, rows, run / f"{bench}-judge-cache.jsonl", cache_only)
            result["judge"] = {k: v for k, v in judged.items() if k != "per_item"}
            if judge_headline:  # the technical report's grading of MMAU and MMAR (Table 6)
                result["headline"] = judged[f"{bench}_judge_acc"]
                per_item = judged["per_item"]
    elif bench == "big_bench_audio":
        from fish_realtime_eval.scoring.judges import judge_bba

        judged = judge_bba(rows, run / "big_bench_audio-judge-cache.jsonl", cache_only)
        result["judge"] = {k: v for k, v in judged.items() if k != "per_generation"}
        result["headline"] = judged["big_bench_audio_judge"]
        per_item = _bba_per_item(rows, judged["per_generation"])
    elif bench == "audiomc":
        from fish_realtime_eval.scoring.judges import judge_audiomc

        judged = judge_audiomc(rows, run / "audiomc-judge-cache.jsonl", cache_only)
        result["judge"] = {k: v for k, v in judged.items() if k != "per_dialogue"}
        result["headline"] = judged["average_pass_rate"]
        per_item = judged["per_dialogue"]
    elif bench == "mmau_pro":
        result.update(_score_mmau_pro(run, rows))
        per_item = result.pop("per_item", {})
    write_json(run / "score.json", result)
    _write_per_item(run, per_item)
    return result


def _choice_per_item(bench: str, rows: List[Dict[str, Any]], relaxed: bool) -> Dict[str, Optional[float]]:
    out = {}
    for row in rows:
        single = postprocess(bench, [row], relaxed=relaxed)
        out[row["key"]] = float(single["post_correct"])
    return out


def _bba_per_item(rows: List[Dict[str, Any]], per_generation: List[Optional[float]]) -> Dict[str, Optional[float]]:
    """Each source item's mean over its judged generations (None when none was judged)."""
    sums: Dict[str, List[float]] = {}
    for row, value in zip(rows, per_generation):
        source = str(row["metadata"].get("official_item_key") or row["key"])
        sums.setdefault(source, [])
        if value is not None:
            sums[source].append(value)
    return {key: ((sum(v) / len(v), len(v)) if v else None) for key, v in sums.items()}


def _score_mmau_pro(run: Path, rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    from fish_realtime_eval.scoring.mmau_pro import MMAUProScorer

    scorer = MMAUProScorer()
    items = [Item(key=row["key"], hyp_text=row.get("hyp_text"), metadata=row["metadata"]) for row in rows]
    directory = run / "mmau_pro_official"
    parquet = directory / "predictions.parquet"
    before = _digest(parquet)
    out: Dict[str, Any] = scorer.write_predictions(items, directory)
    if before is not None and before != _digest(parquet) and (directory / "score").exists():
        # the predictions changed (a resumed run): the old scorer output no longer describes them
        (directory / "score").rename(directory / f"score.stale-{before[:12]}")
    if (directory / "score" / "results.json").exists():
        out.update(scorer.read_scores(directory))
    elif scorer.score_python:
        out.update(scorer.score(directory))
    else:
        out["scored"] = False
        out["score_commands"] = scorer.shell_commands(directory)
        return out
    out["scored"] = True
    out["headline"] = out["mmau_pro_official"]
    out["per_item"] = _mmau_pro_per_item(directory / "score" / "per_item.jsonl")
    return out


def _digest(path: Path) -> Optional[str]:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _mmau_pro_per_item(path: Path) -> Dict[str, Optional[float]]:
    """Each scored row's share of the released total: closed correct, instruction followed, open judge score / 5."""
    out: Dict[str, Optional[float]] = {}
    if not path.exists():
        return out
    for line in path.open():
        if not line.strip():
            continue
        row = json.loads(line)
        kind = row.get("kind")
        if kind == "open":
            out[row["id"]] = float(row["scores"].get("overall", 3.0)) / 5.0
        elif kind == "aif":
            out[row["id"]] = float(bool(row["success"]))
        elif kind == "closed":
            out[row["id"]] = float(bool(row["correct"]))
    return out


def score_setting(out: Path, config: Dict[str, Any], benches: List[str], cache_only: bool = False,
                  choice_judge: bool = False) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    root = Path(out) / config["setting_id"]
    for bench in benches:
        for run in sorted((root / bench).glob("run*")):
            if (run / "predictions.jsonl").exists():
                scored = score_run(run, bench, config, cache_only, choice_judge)
                results[f"{bench}/{run.name}"] = None if scored is None else scored.get("headline")
    return results
