"""``fish-rt-eval report``: run means with bootstrap intervals, and the two tables.

For every setting and benchmark: the mean of the runs' headline scores and a 95% interval from 10,000 bootstrap
resamples of items, after averaging each item over the runs (the technical report's Appendix A.3). With one run the
interval is the single run's sampling interval.

Tables: each model shows one setting, the one with the best mean over the six benchmarks (over the benchmarks every
candidate setting has). Table 1 (offline) adds the numbers our technical report quotes from other reports; Table 2
(full duplex) holds only settings we ran.
"""

from __future__ import annotations

import json
import logging
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from fish_realtime_eval.benches import BENCHES, LABELS

logger = logging.getLogger(__name__)
O, C = "ᴼ", "ᶜ"
OFFLINE_COLUMNS = ["mmau", "mmsu", "mmar", "big_bench_audio"]
DUPLEX_COLUMNS = ["big_bench_audio", "audiomc", "mmau", "mmar", "mmsu", "mmau_pro"]

# Fish Audio Realtime1-Mini's offline row and the other models' reported numbers: Table 4 of the Realtime1-Mini
# technical report (docs/Fish_Audio_Realtime1_Mini_Technical_Report.pdf). * third-party evaluation;
# s speech output measured by Artificial Analysis; ‡ far above every other model.
FISH_OFFLINE = ("Fish Audio Realtime1-Mini", O, "76.9 [74.5, 79.2]", "84.3 [83.3, 85.2]", "72.0 [69.5, 74.5]",
                "99.7ˢ", "Ours (technical report) / AA")
REPORTED = {
    "similar": [
        ("Qwen3-Omni-30B-A3B-Instruct", O, "77.5", "69.0", "–", "58.7ˢ", "Xu et al. (2025) / AA"),
        ("Qwen3-Omni-30B-A3B-Thinking", O, "75.4", "70.2", "66.4*", "–", "Xu et al. (2025) / MMAR board"),
        ("Step-Audio-R1", O, "77.7", "75.9", "–", "98.7", "Tian et al. (2025)"),
        ("MiMo-Audio-7B-Instruct", O, "74.9", "61.7", "63.6", "72.9", "Xiaomi LLM-Core Team et al. (2025)"),
        ("Kimi-Audio", O, "69.6*", "59.8*", "48.0*", "59.4*", "Wu et al. (2025a); Xiaomi LLM-Core Team et al. (2025)"),
    ],
    "larger": [
        ("Qwen3.5-Omni-Plus", C, "82.2", "82.8", "80.0", "98.7ˢ", "Qwen Team (2026b) / AA"),
        ("StepAudio 3 Realtime", C, "79.0", "90.6‡", "86.5", "98.1 / 99.7ˢ", "Lin et al. (2026b) / AA"),
        ("Gemini 3.1 Pro", C, "81.1*", "81.3*", "83.7*", "–", "Qwen Team (2026b)"),
        ("GPT-4o Audio", C, "62.5*", "56.4*", "63.5*", "70.2*", "Xu et al. (2025); Xiaomi LLM-Core Team et al. (2025)"),
    ],
}
OFFLINE_NOTES = [
    "* Third-party evaluation. ˢ Speech output, measured by Artificial Analysis; other BBA scores are text output. "
    "‡ Far above every other model. –: not reported.",
    "Fish: standalone Realtime1-Mini Thinker, three-run means with 95% bootstrap intervals (technical report, "
    "Table 4); its BBA is Artificial Analysis's speech-output score of the production voice agent.",
    "Ours (evaluated): same data, prompts and scorers for every such row; MMAU and MMAR use the released choice lists "
    "and MMSU the option letters, scored as accuracy after extracting the final choice from the reply (every item "
    "counted); BBA is judged by an LLM on the text reply. Each model shows its best setting (thinking on or off, "
    "greedy or sampled), chosen by the mean over six benchmarks (these four plus Audio MultiChallenge and MMAU-Pro).",
]
THINKER_NOTE = (
    "Realtime1-Mini-Thinker (this package): the open weights (fishaudio/realtime1-mini-thinker) run with "
    "configs/offline/fish_thinker.yaml under the technical report's protocol; means of the runs with 95% bootstrap "
    "intervals over items; MMAU and MMAR graded by the LLM judge, MMSU by the final option, BBA by the LLM judge on "
    "the text reply.")
DUPLEX_NOTES = [
    "All rows evaluated by us with the same data, prompts and scorers. Audio is streamed into a live session at 1x "
    "speed and the model decides when to answer; text questions follow the audio (spoken by TTS for audio-only "
    "models). Each model shows its best setting, chosen by the mean over the six benchmarks.",
    "Input granularity: MiniCPM-o 4.5, Sage-Interaction and Realtime-Venus-Audio take audio in 1-second units and "
    "decide to listen or speak once per unit; the hosted Fish Audio API's turn detector ticked every 160 ms during our runs; "
    "PersonaPlex 7B, PersonaPlex-RL, Moshika-RL and VoiceChat 11B run on 80 ms frames.",
    "(delegation): the model's official delegation mode; the voice model hands hard questions to a backend LLM "
    "(DeepSeek V4.1 Flash) and speaks the answer.",
    "BBA: LLM judge on the reply transcript. AudioMC: Audio MultiChallenge APR, DeepSeek V4.1 Flash judge with the "
    "official rubric prompts. MMAU, MMAR, MMSU: accuracy after extracting the final choice. MMAU-Pro: released "
    "official scorer.",
    "Fish Audio Realtime1-Mini: the hosted real-time API (api.fish.audio, model realtime-1-mini) with default settings "
    "(server turn detection, default instructions), run on December 11-12, 2026. At that time the hosted system ran "
    "Realtime1-Mini without the full-duplex Fish Audio Live 3 voice layer, which was added later; its turn detector "
    "ticked every 160 ms (from the sessions' event timestamps), not the open-weight ATD's 320 ms.",
    "PersonaPlex 7B, PersonaPlex-RL, Moshika-RL: an extra rule reads spoken option answers for MMAU, MMAR and MMSU. "
    "VoiceChat 11B: MMAU-Pro open questions add \"Answer the question in one short sentence.\"",
]


def one_decimal(value: float) -> str:
    """Round half up (67.35 -> 67.4; float formatting would give 67.3)."""
    return str(Decimal(repr(float(value))).quantize(Decimal("0.1"), ROUND_HALF_UP))


def bootstrap_ci(per_run: List[Dict[str, Any]], resamples: int = 10000, seed: int = 0) -> Optional[List[float]]:
    """95% interval of the mean (x100) over items, each item first averaged over the runs. An item may weigh n
    judged generations (Big Bench Audio): the statistic is then judged-generation weighted, like the headline."""
    keys = sorted(set().union(*per_run)) if per_run else []  # fixed order: the same seed gives the same interval
    sums, counts = [], []
    for key in keys:
        cells = [run[key] for run in per_run if run.get(key) is not None]
        cells = [cell if isinstance(cell, tuple) else (cell, 1) for cell in cells]
        if cells:
            sums.append(sum(value * n for value, n in cells) / len(cells))
            counts.append(sum(n for _, n in cells) / len(cells))
    if not sums:
        return None
    import numpy as np

    s, c = np.asarray(sums, dtype=np.float64), np.asarray(counts, dtype=np.float64)
    rng = np.random.default_rng(seed)
    stats = []
    for start in range(0, resamples, 500):  # chunks keep memory small for 5,000-item benchmarks
        size = min(500, resamples - start)
        index = rng.integers(0, len(s), size=(size, len(s)))
        stats.append(s[index].sum(axis=1) / c[index].sum(axis=1))
    low, high = np.percentile(100.0 * np.concatenate(stats), [2.5, 97.5])
    return [float(low), float(high)]


def _per_item(run: Path) -> Dict[str, Optional[float]]:
    path = run / "per_item.jsonl"
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.open() if line.strip()]
    return {row["key"]: (None if row["value"] is None else (row["value"], row["n"]) if "n" in row else row["value"])
            for row in rows}


def collect(out: Path, with_ci: bool = True) -> Dict[str, Any]:
    """Every setting under ``out`` (one directory each, with its config.yaml) and its per-benchmark results."""
    settings: Dict[str, Any] = {}
    for config_path in sorted(Path(out).glob("*/config.yaml")):
        config = yaml.safe_load(config_path.read_text())
        root = config_path.parent
        entry = {"config": config, "benches": {}}
        for bench in BENCHES:
            runs = [r for r in sorted((root / bench).glob("run*")) if (r / "score.json").exists()]
            scores = [json.loads((r / "score.json").read_text()) for r in runs]
            headlines = [s.get("headline") for s in scores if s.get("headline") is not None]
            if not headlines:
                continue
            result = {"mean": sum(headlines) / len(headlines), "runs": len(headlines), "run_scores": headlines}
            if with_ci:
                result["ci95"] = bootstrap_ci([_per_item(r) for r in runs])
            entry["benches"][bench] = result
        settings[root.name] = entry
    return settings


def _mean(entry: Dict[str, Any], benches: List[str]) -> float:
    return sum(entry["benches"][b]["mean"] for b in benches) / len(benches)


def best_settings(settings: Dict[str, Any], table: str) -> List[Dict[str, Any]]:
    """Per model: the setting with the best mean over the six benchmarks every candidate setting has."""
    by_model: Dict[str, List[str]] = {}
    for sid, entry in settings.items():
        if entry["config"].get("table") == table and entry["config"].get("in_tables", True) and entry["benches"]:
            by_model.setdefault(entry["config"]["name"], []).append(sid)
    picks = []
    for name, sids in by_model.items():
        shared = [b for b in BENCHES if all(b in settings[s]["benches"] for s in sids)]
        if not shared:
            continue
        if len(shared) < len(BENCHES):
            logger.warning("%s: settings compared on %s only (not every candidate has all six)", name, shared)
        best = max(sids, key=lambda s: _mean(settings[s], shared))
        picks.append({"name": name, "setting": best, "entry": settings[best],
                      "candidates": {s: round(_mean(settings[s], shared), 2) for s in sids}, "compared_on": shared})
    return picks


def _sort_mean(entry: Dict[str, Any], columns: List[str]) -> float:
    present = [b for b in columns if b in entry["benches"]]
    return _mean(entry, present) if present else float("-inf")


def _cell(entry: Dict[str, Any], bench: str) -> str:
    result = entry["benches"].get(bench)
    return one_decimal(result["mean"]) if result else "–"


def _cell_ci(entry: Dict[str, Any], bench: str) -> str:
    """Mean with its 95% interval when there is more than one run, as the technical report prints its row."""
    result = entry["benches"].get(bench)
    if not result:
        return "–"
    ci = result.get("ci95")
    if ci and result.get("runs", 1) > 1:
        return f"{one_decimal(result['mean'])} [{one_decimal(ci[0])}, {one_decimal(ci[1])}]"
    return one_decimal(result["mean"])


def measured_thinker(settings: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The open Thinker run with this package (a setting marked measured_fish_row), if it has any results."""
    for sid, entry in sorted(settings.items()):
        if entry["config"].get("measured_fish_row") and any(b in entry["benches"] for b in OFFLINE_COLUMNS):
            return {"setting": sid, "entry": entry}
    return None


def _md_table(header: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def tables(settings: Dict[str, Any]) -> Dict[str, Any]:
    offline = best_settings(settings, "offline")
    duplex = best_settings(settings, "duplex")
    mark = lambda cfg: O if cfg.get("weights", "open") == "open" else C  # noqa: E731

    header1 = ["Model", "MMAU test-mini ↑", "MMSU ↑", "MMAR ↑", "BBA ↑", "Source"]
    rows1 = [[f"**{FISH_OFFLINE[0]}{FISH_OFFLINE[1]}**", *FISH_OFFLINE[2:]]]
    thinker = measured_thinker(settings)
    if thinker:
        runs = max(r.get("runs", 1) for r in thinker["entry"]["benches"].values())
        rows1.append([f"**Realtime1-Mini-Thinker{O} (this package)**",
                      *(_cell_ci(thinker["entry"], b) for b in OFFLINE_COLUMNS),
                      f"Ours (this package, {runs} run{'s' if runs > 1 else ''})"])
    for group, title in (("similar", "Open models of similar or smaller size"), ("larger", "Larger or proprietary models")):
        rows1.append([f"*{title}*", "", "", "", "", ""])
        rows1 += [[f"{r[0]}{r[1]}", *r[2:]] for r in REPORTED[group]]
        ours = [p for p in offline if p["entry"]["config"].get("size_group", "similar") == group]
        ours.sort(key=lambda p: -_sort_mean(p["entry"], OFFLINE_COLUMNS))
        rows1 += [[f"{p['name']}{mark(p['entry']['config'])}", *(_cell(p["entry"], b) for b in OFFLINE_COLUMNS),
                   "Ours (evaluated)"] for p in ours]

    header2 = ["Model", *(f"{LABELS[b]} ↑" for b in DUPLEX_COLUMNS)]
    highlight = [p for p in duplex if p["entry"]["config"].get("highlight")]
    others = sorted((p for p in duplex if not p["entry"]["config"].get("highlight")),
                    key=lambda p: -_sort_mean(p["entry"], DUPLEX_COLUMNS))
    rows2 = []
    for p in highlight + others:
        cfg = p["entry"]["config"]
        label = f"{p['name']}{mark(cfg)}" + (" (delegation)" if cfg.get("delegation") else "")
        rows2.append([f"**{label}**" if cfg.get("highlight") else label, *(_cell(p["entry"], b) for b in DUPLEX_COLUMNS)])

    markdown = "\n\n".join([
        "## Table 1. Offline audio understanding (whole clip in, text out; no turn detection)",
        _md_table(header1, rows1), *OFFLINE_NOTES, *([THINKER_NOTE] if thinker else []),
        "## Table 2. Full-duplex voice agents (audio streamed at real-time speed)",
        _md_table(header2, rows2), *DUPLEX_NOTES])
    as_json = {
        "fish_thinker": ({"setting": thinker["setting"], **{b: thinker["entry"]["benches"].get(b) for b in BENCHES}}
                         if thinker else None),
        "offline": [{"model": p["name"], "setting": p["setting"], "candidates": p["candidates"],
                     **{b: p["entry"]["benches"].get(b) for b in BENCHES}} for p in offline],
        "duplex": [{"model": p["name"], "setting": p["setting"], "candidates": p["candidates"],
                    "delegation": bool(p["entry"]["config"].get("delegation")),
                    **{b: p["entry"]["benches"].get(b) for b in BENCHES}} for p in duplex],
    }
    return {"markdown": markdown, "json": as_json}
