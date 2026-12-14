"""``fish-rt-eval report``: run means with bootstrap intervals, and the two tables.

For every setting and benchmark: the mean of the runs' headline scores and a 95% interval from 10,000 bootstrap
resamples of items, after averaging each item over the runs (the technical report's Appendix A.3). With one run the
interval is the single run's sampling interval.

Tables: the published numbers are constants below (the technical report's rows and our own runs of other models,
each model at its best setting). A Fish setting run with this package (``measured_fish_row``) adds its own row.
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
DUPLEX_COLUMNS = ["big_bench_audio", "audiomc", "mmau", "mmar", "mmsu", "mmau_pro"]
OFFLINE_COLUMNS = DUPLEX_COLUMNS  # both tables and charts list the six benchmarks in one order

# Table 1. Fish Audio Realtime1-Mini-Thinker's row (the open Thinker; Realtime1-Mini names the full-duplex agent)
# and other models' reported numbers: Table 4 of the Realtime1-Mini
# technical report (docs/Fish_Audio_Realtime1_Mini_Technical_Report.pdf), which has no AudioMC or MMAU-Pro.
# * third-party evaluation; s speech output measured by Artificial Analysis; ‡ far above every other model.
# Fish's AudioMC: the report's Table 8, six runs under the DeepSeek V4.1 Flash judge every row here uses (Table 5's
# 63.6 is under GPT-5 Mini). Fish's MMAU-Pro: our own run of the Thinker (one run, 8,192-token output cap, 67.31).
FISH_OFFLINE = ("Fish Audio Realtime1-Mini-Thinker", O, "99.7ˢ", "59.4 [55.7, 63.2]", "76.9 [74.5, 79.2]",
                "72.0 [69.5, 74.5]", "84.3 [83.3, 85.2]", "67.3", "Ours (technical report; MMAU-Pro our run) / AA")
REPORTED = {
    "similar": [
        ("Qwen3-Omni-30B-A3B-Instruct", O, "58.7ˢ", "–", "77.5", "–", "69.0", "–", "Xu et al. (2025) / AA"),
        ("Qwen3-Omni-30B-A3B-Thinking", O, "–", "–", "75.4", "66.4*", "70.2", "–", "Xu et al. (2025) / MMAR board"),
        ("Step-Audio-R1", O, "98.7", "–", "77.7", "–", "75.9", "–", "Tian et al. (2025)"),
        ("MiMo-Audio-7B-Instruct", O, "72.9", "–", "74.9", "63.6", "61.7", "–", "Xiaomi LLM-Core Team et al. (2025)"),
        ("Kimi-Audio", O, "59.4*", "–", "69.6*", "48.0*", "59.8*", "–",
         "Wu et al. (2025a); Xiaomi LLM-Core Team et al. (2025)"),
    ],
    "larger": [
        ("Qwen3.5-Omni-Plus", C, "98.7ˢ", "–", "82.2", "80.0", "82.8", "–", "Qwen Team (2026b) / AA"),
        ("StepAudio 3 Realtime", C, "98.1 / 99.7ˢ", "–", "79.0", "86.5", "90.6‡", "–", "Lin et al. (2026b) / AA"),
        ("Gemini 3.1 Pro", C, "–", "–", "81.1*", "83.7*", "81.3*", "–", "Qwen Team (2026b)"),
        ("GPT-4o Audio", C, "70.2*", "–", "62.5*", "63.5*", "56.4*", "–",
         "Xu et al. (2025); Xiaomi LLM-Core Team et al. (2025)"),
    ],
}
# Table 1, our runs of other models (one run each, December 2026), each model at the setting with the best mean over
# the six benchmarks: (model, weights, BBA, AudioMC, MMAU test-mini, MMAR, MMSU, MMAU-Pro).
OURS_OFFLINE = {
    "similar": [
        ("Ming-3.0-audio-tiny", O, "97.8", "29.2", "77.4", "64.1", "70.8", "57.8"),
        ("MiniCPM-o 4.5", O, "83.4", "19.9", "76.9", "64.8", "67.0", "58.9"),
        ("Sophon v2", O, "97.7", "14.4", "62.0", "54.0", "77.8", "48.8"),
        ("Realtime-Venus-Audio", O, "84.6", "12.2", "74.7", "62.5", "66.7", "56.7"),
        ("Sage-Interaction", O, "76.3", "12.2", "69.3", "56.9", "69.1", "51.8"),
    ],
    "larger": [
        ("Ming-3.0-audio-flash", O, "99.2", "44.0", "79.5", "73.1", "76.3", "65.9"),
        ("Higgs Realtime 1.5", C, "82.7", "23.5", "70.2", "58.6", "59.3", "53.9"),
    ],
}
# Table 2, our runs (one run each, December 11-14, 2026), each model at its best setting:
# (model, weights, delegation, BBA, AudioMC, MMAU test-mini, MMAR, MMSU, MMAU-Pro).
DUPLEX = [
    ("Fish Audio Realtime1-Mini", C, False, "99.4", "49.1", "64.9", "56.1", "74.9", "51.1"),
    ("Sophon v2", O, False, "96.8", "14.4", "60.4", "53.2", "76.3", "48.6"),
    ("Higgs Realtime 1.5", C, False, "84.1", "22.3", "63.1", "54.3", "58.1", "52.8"),
    ("MiniCPM-o 4.5", O, False, "62.9", "12.6", "73.5", "61.9", "59.0", "56.5"),
    ("Sage-Interaction", O, True, "56.7", "13.5", "73.6", "57.5", "58.6", "53.5"),
    ("MOSS-Live-1.1", C, True, "82.9", "28.8", "57.1", "43.5", "48.9", "44.0"),
    ("Realtime-Venus-Audio", O, True, "19.0", "15.5", "71.3", "58.0", "54.4", "51.9"),
    ("AmphionLive-1.0-9B", O, True, "58.4", "5.5", "52.0", "46.1", "50.1", "44.2"),
    ("VoiceChat 11B", O, False, "43.0", "11.5", "35.9", "27.2", "42.8", "34.5"),
    ("PersonaPlex-RL", O, False, "38.9", "6.0", "13.9", "9.7", "12.0", "31.6"),
    ("PersonaPlex 7B", O, False, "37.9", "7.5", "12.8", "8.8", "13.2", "30.8"),
    ("Moshika-RL", O, False, "36.2", "8.0", "11.0", "10.6", "13.2", "29.9"),
]
OFFLINE_NOTES = [
    "* Third-party evaluation. ˢ Speech output, measured by Artificial Analysis; other BBA scores are text output. "
    "‡ Far above every other model. –: not reported; the quoted rows come from the technical report's Table 4, "
    "which has no AudioMC or MMAU-Pro.",
    "Fish Audio Realtime1-Mini-Thinker: the open Thinker alone, offline. MMAU, MMSU, MMAR: three-run means with 95% "
    "bootstrap intervals (technical report, Table 4); BBA: Artificial Analysis's speech-output score of the "
    "production voice agent (Realtime1-Mini, which runs this Thinker). "
    "AudioMC: six-run mean APR under the DeepSeek V4.1 Flash judge that every row here uses (technical report, "
    "Table 8; 63.6 under the GPT-5 Mini judge of its Table 5). MMAU-Pro: our own run, not in the technical report: "
    "one run with the released official scorer and an 8,192-token output cap.",
    "Ours (evaluated): our own runs, one per model, with the same data, prompts and scorers; MMAU and MMAR use the "
    "released choice lists and MMSU the option letters, scored as accuracy after extracting the final choice from the "
    "reply (every item counted); BBA is judged by an LLM on the text reply; AudioMC is the APR under the DeepSeek V4.1 "
    "Flash judge; MMAU-Pro uses the released official scorer. Each model shows its best setting (thinking on or off, "
    "greedy or sampled), chosen by the mean over the six benchmarks. This package ships only Fish's settings; the "
    "other rows are given as results.",
]
THINKER_NOTE = (
    "Realtime1-Mini-Thinker (this package): the open weights (fishaudio/realtime1-mini-thinker) run with "
    "configs/offline/fish_thinker.yaml under the technical report's protocol; means of the runs with 95% bootstrap "
    "intervals over items; MMAU and MMAR graded by the LLM judge, MMSU by the final option, BBA by the LLM judge on "
    "the text reply, AudioMC by APR, MMAU-Pro by the official scorer.")
DUPLEX_NOTES = [
    "Our own runs, one per model, with the same data, prompts and scorers. Audio is streamed into a live session at "
    "1x speed and the model decides when to answer; text questions follow the audio (spoken by TTS for audio-only "
    "models). Each model shows its best setting, chosen by the mean over the six benchmarks. This package ships only "
    "Fish's settings; the other rows are given as results.",
    "Input granularity: MiniCPM-o 4.5, Sage-Interaction and Realtime-Venus-Audio take audio in 1-second units and "
    "decide to listen or speak once per unit; the hosted Fish Audio API's turn detector ticked every 160 ms during our "
    "runs; PersonaPlex 7B, PersonaPlex-RL, Moshika-RL and VoiceChat 11B run on 80 ms frames.",
    "(delegation): the model's official delegation mode; the voice model hands hard questions to a backend LLM "
    "(DeepSeek V4.1 Flash) and speaks the answer.",
    "BBA: LLM judge on the reply transcript. AudioMC: Audio MultiChallenge APR, DeepSeek V4.1 Flash judge with the "
    "official rubric prompts. MMAU, MMAR, MMSU: accuracy after extracting the final choice. MMAU-Pro: released "
    "official scorer.",
    "Fish Audio Realtime1-Mini (API): the hosted real-time API (api.fish.audio, model realtime-1-mini) with default "
    "settings (server turn detection, default instructions), run on December 11-12, 2026. Its turn detector "
    "ticked every 160 ms (from the sessions' event timestamps), not the open-weight ATD's 320 ms. Results for the "
    "open-weight Realtime1-Mini will be added later.",
    "PersonaPlex 7B, PersonaPlex-RL, Moshika-RL: an extra rule reads spoken option answers for MMAU, MMAR and MMSU. "
    "VoiceChat 11B: MMAU-Pro open questions add \"Answer the question in one short sentence.\"",
]
FISH_RT_NOTE = (
    "Fish Audio Realtime1-Mini (API, this package): the hosted real-time API run with "
    "configs/duplex/fish_realtime.yaml; "
    "means of the runs with 95% bootstrap intervals over items.")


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


def _cell_ci(entry: Dict[str, Any], bench: str) -> str:
    """Mean with its 95% interval when there is more than one run, as the technical report prints its row."""
    result = entry["benches"].get(bench)
    if not result:
        return "–"
    ci = result.get("ci95")
    if ci and result.get("runs", 1) > 1:
        return f"{one_decimal(result['mean'])} [{one_decimal(ci[0])}, {one_decimal(ci[1])}]"
    return one_decimal(result["mean"])


def measured(settings: Dict[str, Any], table: str, columns: List[str]) -> Optional[Dict[str, Any]]:
    """The Fish setting of ``table`` run with this package (marked measured_fish_row), if it has any results."""
    for sid, entry in sorted(settings.items()):
        cfg = entry["config"]
        if cfg.get("measured_fish_row") and cfg.get("table") == table and any(b in entry["benches"] for b in columns):
            return {"setting": sid, "entry": entry}
    return None


def _runs_label(entry: Dict[str, Any]) -> str:
    runs = max(r.get("runs", 1) for r in entry["benches"].values())
    return f"{runs} run{'s' if runs > 1 else ''}"


def _md_table(header: List[str], rows: List[List[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def tables(settings: Dict[str, Any]) -> Dict[str, Any]:
    thinker = measured(settings, "offline", OFFLINE_COLUMNS)
    fish_rt = measured(settings, "duplex", DUPLEX_COLUMNS)

    header1 = ["Model", *(f"{LABELS[b]} ↑" for b in OFFLINE_COLUMNS), "Source"]
    rows1 = [[f"**{FISH_OFFLINE[0]}{FISH_OFFLINE[1]}**", *FISH_OFFLINE[2:]]]
    if thinker:
        rows1.append([f"**Fish Audio Realtime1-Mini-Thinker{O} (this package)**",
                      *(_cell_ci(thinker["entry"], b) for b in OFFLINE_COLUMNS),
                      f"Ours (this package, {_runs_label(thinker['entry'])})"])
    for group, title in (("similar", "Open models of similar or smaller size"), ("larger", "Larger or proprietary models")):
        rows1.append([f"*{title}*", *[""] * (len(header1) - 1)])
        rows1 += [[f"{r[0]}{r[1]}", *r[2:]] for r in REPORTED[group]]
        rows1 += [[f"{r[0]}{r[1]}", *r[2:], "Ours (evaluated)"] for r in OURS_OFFLINE[group]]

    header2 = ["Model", *(f"{LABELS[b]} ↑" for b in DUPLEX_COLUMNS)]
    rows2 = []
    for i, (name, weights, delegation, *cells) in enumerate(DUPLEX):
        label = f"{name}{weights}" + (" (API)" if i == 0 else "") + (" (delegation)" if delegation else "")
        rows2.append([f"**{label}**" if i == 0 else label, *cells])
        if i == 0 and fish_rt:
            rows2.append([f"**{name}{weights} (API, this package, {_runs_label(fish_rt['entry'])})**",
                          *(_cell_ci(fish_rt["entry"], b) for b in DUPLEX_COLUMNS)])

    markdown = "\n\n".join([
        "## Table 1. Offline audio understanding (whole clip in, text out; no turn detection)",
        _md_table(header1, rows1), *OFFLINE_NOTES, *([THINKER_NOTE] if thinker else []),
        "## Table 2. Full-duplex voice agents (audio streamed at real-time speed)",
        _md_table(header2, rows2), *DUPLEX_NOTES, *([FISH_RT_NOTE] if fish_rt else [])])
    pick = lambda m: {"setting": m["setting"], **{b: m["entry"]["benches"].get(b) for b in BENCHES}} if m else None  # noqa: E731
    as_json = {"fish_thinker": pick(thinker), "fish_realtime": pick(fish_rt)}
    return {"markdown": markdown, "json": as_json}
