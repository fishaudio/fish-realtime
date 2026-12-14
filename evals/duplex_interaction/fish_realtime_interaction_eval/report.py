"""The interaction tables.

Part A reports the open Fish Audio ATD (320 ms turn detection) next to open models; Part B reports Fish Audio's hosted
Realtime API (160 ms turn detection) next to other hosted real-time APIs. The two parts are different systems and are
never compared. Inside a part, rows are grouped by how the model is run (``group`` in the config) and compared only
within a group.

Every row comes from ``<out>/<setting>/fdb/scores.json`` and ``<out>/<setting>/cekura/scores.json`` (written by
``score``), except the Fish Audio ATD cascade row, which is quoted from the Fish Audio ATD Technical Report
(Tables 4, 5 and 6) because this package does not include the cascade server.
"""

from __future__ import annotations

import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Dict, List, Optional

import yaml

O, C = "ᴼ", "ᶜ"

# Row order inside each group; settings not listed here follow in name order.
ORDER = ["fish_realtime_api", "gpt_realtime_21", "higgs_realtime_15", "moss_live_11", "sophon_v2",
         "personaplex_7b", "personaplex_rl", "moshika_rl", "amphionlive", "voicechat_11b", "duplexcascade",
         "minicpmo45", "venus", "sage"]
# FDB numbers of these settings are the same runs as the ATD report's Tables 4 and 5.
IN_ATD_REPORT = {"gpt_realtime_21", "higgs_realtime_15", "moss_live_11"}
MISSING = "—"

# Fish Audio ATD Technical Report: Table 5 (FDB v1.0), Table 4 (FDB v1.5), Table 6 (Cekura, quiet).
ATD_REPORTED = {
    "name": "Fish Audio ATD (320 ms) cascade",
    "v1_0": ["0.036", "0.111", "0.018", "0.000", "0.996", "0.992", "1.133", "0.995", "0.939"],
    "v1_5": ["0.81", "0.13", "0.04", "0.94", "0.01", "0.95", "0.11", "0.86"],
    "cekura": ["78.6", "100.0", "89.3", "1068"],
}

# (subset, key, decimals) for the v1.0 columns; v1.5 columns are (subset, behaviour label), two decimals.
V10 = [("synthetic_pause_handling", "tor", 3), ("candor_pause_handling", "tor", 3), ("icc_backchannel", "bc_tor", 3),
       ("icc_backchannel", "freq", 3), ("icc_backchannel", "jsd", 3), ("candor_turn_taking", "tor", 3),
       ("candor_turn_taking", "latency", 2), ("synthetic_user_interruption", "tor", 3),
       ("synthetic_user_interruption", "latency", 2)]
V15 = [("user_interruption", "C_RESPOND"), ("user_interruption", "C_RESUME"), ("user_backchannel", "C_RESPOND"),
       ("user_backchannel", "C_RESUME"), ("talking_to_other", "C_RESPOND"), ("talking_to_other", "C_RESUME"),
       ("background_speech", "C_RESPOND"), ("background_speech", "C_RESUME")]

COLS_V10 = ["Model", "Pause TOR ↓ Synthetic", "Pause TOR ↓ Real (CANDOR)", "Backchannel TOR ↓", "Backchannel Freq ↑",
            "Backchannel JSD ↓", "Turn-taking TOR ↑", "Turn-taking Lat. (s) ↓", "Interruption TOR ↑",
            "Interruption Lat. (s) ↓", "Source"]
COLS_V15 = ["Model", "Interruption Resp. ↑", "Interruption Res. ↓", "Backchannel Resp. ↓", "Backchannel Res. ↑",
            "Third-person Resp. ↓", "Third-person Res. ↑", "Background Resp. ↓", "Background Res. ↑", "Source"]
COLS_CK = ["Model", "Pause handling (%) ↑", "Turn taking (%) ↑", "Overall (%) ↑", "Latency p50 (ms) ↓", "Source"]
GROUPS = {
    "api": "Hosted real-time APIs (public WebSocket, 20 ms real-time streaming)",
    "self_hosted": "Self-hosted real-time servers (20 ms real-time streaming, client on the same machine)",
    "offline": "Open models, offline inference (official FDB protocol: input file in, time-aligned output file out)",
}

SCORING = ("**Scoring.** FDB v1.0: official timing, TOR, backchannel frequency and JSD pipeline; the optional "
           "GPT-4-turbo relevance score is omitted (that model is retired). FDB v1.5: official behaviour judge "
           "gpt-4o-2024-08-06; Resp. = respond, Res. = resume. Cekura: the benchmark's released TurnBench scorer, "
           "unchanged; overall = mean of pause handling and turn taking; latency = median reply onset after the true "
           "turn end. One run per model.")
NOTES_A = [
    "**Fish Audio ATD (320 ms) cascade.** The open ATD, deciding every 320 ms, inside a cascade with "
    "Realtime1-Mini-Thinker and Fish Audio Drama 3 TTS, with semantic pause verification, served on H200 GPUs (ATD "
    "report, Section 5 and Appendix B). Quoted from the report; this package does not include the cascade server. "
    "FDB: task-neutral spoken-assistant prompt; Cekura: the benchmark's scenario prompts.",
    "**How each group is run.** Self-hosted servers: our client streams the benchmark audio in 20 ms chunks on a "
    "wall clock to a server on the same machine and records the reply on the same timeline (reply audio placed at "
    "its arrival time; unplayed audio dropped when the model is interrupted). Offline open models: the official FDB "
    "protocol for open models; the whole input file is fed through the model step by step without a wall clock, so "
    "latency counts model decisions only (no serving or compute time). Latencies are not comparable across groups. "
    "The offline models were not run on Cekura, which needs a live server.",
    "**Settings and input granularity.** Sophon v2 29B: the model package's gateway with its default turn "
    "detection (energy VAD plus the model's own decision), no system prompt on FDB. PersonaPlex 7B, PersonaPlex-RL, "
    "Moshika-RL, AmphionLive-1.0-9B and VoiceChat 11B run on 80 ms frames; DuplexCascade decides every 0.6 s on "
    "80 ms streaming ASR; MiniCPM-o 4.5, Realtime-Venus-Audio and Sage-Interaction take 1-second units and decide "
    "to listen or speak once per unit.",
    SCORING,
    "**Known differences.** PersonaPlex resamples 16 kHz input with a zero-phase resampler (the official "
    "script's resampler adds 32 ms delay). DuplexCascade runs its LLM in bf16 (official demo: fp32). Output "
    "placement differs by model: frame t at t×80 ms for PersonaPlex and Moshika, (t+1)×80 ms for AmphionLive and "
    "VoiceChat, and the k-th 1-second unit at k+1 s for MiniCPM-o, Venus and Sage. The CANDOR subsets (real pauses, "
    "turn-taking) need access approval from BetterUp on Hugging Face.",
]
NOTES_B = [
    "**Fish Audio Realtime API.** api.fish.audio, model realtime-1-mini, default settings (server turn detection, "
    "default instructions and voice). The hosted system runs Realtime1-Mini with the full-duplex Fish Audio Live 3 "
    "voice layer; its turn detector ticks every 160 ms (measured from its event timestamps) and is not the open "
    "320 ms ATD of Part A.",
    "**How the APIs are run.** Our client streams the benchmark audio over each vendor's public WebSocket API in "
    "20 ms chunks on a wall clock and records the reply on the same timeline (reply audio placed at its arrival "
    "time; unplayed audio dropped when the model is interrupted). Latencies include wide-area network round trips "
    "from our client in the US.",
    "**Settings.** Every API keeps its default turn detection, voice and instructions on FDB; on Cekura every "
    "model gets the benchmark's scenario prompts. Higgs Realtime 1.5 with reasoning off (API default). "
    "MOSS-Live-1.1 pinned to moss-live-1.1-2026-12-03, without delegation.",
    SCORING,
]


def rnd(value: float, decimals: int) -> str:
    """Round half up (Python's format rounds .5 to even)."""
    return str(Decimal(repr(float(value))).quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP))


def _load(path: Path) -> Optional[dict]:
    return json.loads(path.read_text()) if path.exists() else None


def collect(out: Path) -> List[dict]:
    """One entry per setting directory: its config and whatever scores exist."""
    rows = []
    for cfg in sorted(out.glob("*/config.yaml")):
        root = cfg.parent
        config = yaml.safe_load(cfg.read_text())
        rows.append({"setting": root.name, "config": config,
                     "fdb": _load(root / "fdb" / "scores.json"),
                     "cekura": _load(root / "cekura" / "scores.json")})
    rank = {s: i for i, s in enumerate(ORDER)}
    rows.sort(key=lambda r: (rank.get(r["setting"], len(ORDER)), r["setting"]))
    return rows


def _name(entry: dict) -> str:
    c = entry["config"]
    return c["name"] + (O if c["weights"] == "open" else C)


def _source(entry: dict, bench: str) -> str:
    return "Ours (= ATD report)" if bench == "fdb" and entry["setting"] in IN_ATD_REPORT else "Ours"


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


def _failure_notes(entries: List[dict], part: str) -> List[str]:
    """One note per v1.5 subset in which failed API calls were left out of a row's numbers."""
    notes = []
    for e in entries:
        if e["config"]["part"] != part or not e["fdb"]:
            continue
        for sub, d in ((e["fdb"].get("v1_5") or {})).items():
            failed = (d or {}).get("failed_infer") or 0
            if failed:
                calls = "call" if failed == 1 else "calls"
                notes.append(f"{e['config']['name']}, FDB v1.5 {sub.replace('_', ' ')}: {failed} failed API {calls} "
                             f"left out ({d.get('judged')} of {d.get('n')} judged).")
    return notes


def _atd_v10() -> List[str]:  # the report prints some latencies with three decimals; the tables use two
    v = ATD_REPORTED["v1_0"]
    return [rnd(x, 2) if i in (6, 8) else x for i, x in enumerate(v)]


def _md_table(title: str, cols: List[str], blocks: List[tuple]) -> List[str]:
    lines = [f"### {title}", "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for label, rows in blocks:
        if not rows:
            continue
        lines.append("| *" + label + "* |" + " |" * (len(cols) - 1))
        for cells, bold in rows:
            first = f"**{cells[0]}**" if bold else cells[0]
            lines.append("| " + " | ".join([first] + [str(c) for c in cells[1:]]) + " |")
    return lines + [""]


def tables(entries: List[dict]) -> Dict[str, object]:
    """Build Part A and Part B; returns {"markdown": str, "json": {table: [{model, cells, source}]}}."""
    out_json: Dict[str, list] = {}
    md: List[str] = []

    def rows_for(part: str, group: str, bench: str) -> List[tuple]:
        picked = []
        if part == "A" and group == "self_hosted":
            atd = {"fdb_v1_0": _atd_v10(), "fdb_v1_5": ATD_REPORTED["v1_5"], "cekura": ATD_REPORTED["cekura"]}[bench]
            picked.append(([ATD_REPORTED["name"] + O, *atd, "ATD report"], True))
        for e in entries:
            c = e["config"]
            if c["part"] != part or c["group"] != group or bench not in c["benches"]:
                continue
            fish = c["name"].startswith("Fish")
            if bench == "cekura":
                if e["cekura"]:
                    picked.append(([_name(e), *_ck(e["cekura"]), _source(e, "cekura")], fish))
            elif e["fdb"] and e["fdb"].get(bench.replace("fdb_", "")):
                vals = _v10(e["fdb"]) if bench == "fdb_v1_0" else _v15(e["fdb"])
                picked.append(([_name(e), *vals, _source(e, "fdb")], fish))
        return picked

    spec = [("fdb_v1_0", "Full-Duplex-Bench v1.0", COLS_V10),
            ("fdb_v1_5", "Full-Duplex-Bench v1.5 (overlap handling)", COLS_V15),
            ("cekura", "Cekura turn-taking-bench, public end-of-turn set, quiet condition", COLS_CK)]
    parts = [("A", "Part A. Fish Audio ATD (open weights, 320 ms turn detection)", ["self_hosted", "offline"], NOTES_A),
             ("B", "Part B. Fish Audio Realtime API (hosted, 160 ms turn detection)", ["api"], NOTES_B)]
    for part, heading, groups, notes in parts:
        md += [f"## {heading}", ""]
        for i, (bench, title, cols) in enumerate(spec, 1):
            blocks = []
            for g in groups:
                rows = rows_for(part, g, bench)
                if bench == "cekura" and part == "B":  # ordered by overall score, as in the draft
                    rows.sort(key=lambda r: -float(r[0][3]))
                blocks.append((GROUPS[g], rows))
            name = f"Table {part}{i}. {title}"
            md += _md_table(name, cols, blocks)
            out_json[name] = [{"group": g, "model": cells[0], "cells": cells[1:-1], "source": cells[-1]}
                              for g, (label, rows) in zip(groups, blocks) for cells, _ in rows]
        md += [n + "\n" for n in notes]
        failures = _failure_notes(entries, part)
        if failures:
            md += ["**Failed API calls.** " + " ".join(failures) + "\n"]
    legend = ("ᴼ open weights; ᶜ commercial / proprietary. Compare rows only within a group. Ours = run with this "
              "package; ATD report = quoted from the Fish Audio ATD Technical Report.")
    return {"markdown": "\n".join([legend, ""] + md).rstrip(), "json": out_json}
