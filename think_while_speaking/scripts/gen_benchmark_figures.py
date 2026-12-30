#!/usr/bin/env python3
"""Generate pure-vector Suite v2 public-benchmark figures for ``think_while_speaking/README.md``.

Reads ``score_judge_summary.json`` (produced by ``bench.score_public_suite``) for
``fishaudio/realtime1-mini-thinker`` across the 4 public modes
(``no_think``, ``native``, ``think_first``, ``speak_first``) and writes:
  1. ``tws-benchmark-table.svg``   — academic booktabs table (4 modes)
  2. ``tws-latency-accuracy.svg``  — 2-panel Speech-Interactive Pareto (p90) + per-benchmark p90 speedup

All summary numbers, speedup multipliers, deltas, and token medians are computed dynamically from
the input JSON using standard half-up rounding.

Usage:
    python scripts/gen_benchmark_figures.py score_judge_summary.json assets/
"""

from __future__ import annotations

import json
import sys
from decimal import Decimal, ROUND_HALF_UP
from html import escape
from pathlib import Path
from typing import Any

SPEECH_SUITES = (
    ("audiomc", "AudioMC"),
    ("voicebench_commoneval", "VB CommonEval"),
    ("voicebench_alpacaeval", "VB AlpacaEval"),
    ("big_bench_audio", "Big-Bench Audio"),
    ("voicebench_openbookqa", "VB OpenBookQA"),
)

MAIN_MODES = (
    ("no_think", "No-Think", "No <think>", "slate", False),
    ("native", "Native (Think-Then-Speak)", "Baseline", "slate", False),
    ("think_first", "Think-First", "Recommended", "blue", True),
    ("speak_first", "Speak-First", "MPS v2+A2", "purple", False),
)


def _round_hu(val: float, ndigits: int = 2) -> str:
    """Format ``val`` using standard round-half-up (avoids banker's rounding mismatches like 2.65 -> 2.6)."""
    q = Decimal("1") if ndigits == 0 else Decimal("1." + "0" * ndigits)
    return str(Decimal(str(val)).quantize(q, rounding=ROUND_HALF_UP))


def _fmt(val: float | None, ndigits: int = 2, suffix: str = "") -> str:
    return "—" if val is None else f"{_round_hu(val, ndigits)}{suffix}"


def _int_hu(val: float | None) -> int:
    return 0 if val is None else int(Decimal(str(val)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def all_suite_totals(ov: dict[str, Any]) -> tuple[int, int]:
    """Failed runs and control-tag leaks of a mode over every suite, MMAR included. ``errors_total`` and
    ``ctrl_leaks_total`` count the speech-interactive suites alone; a summary written before that split
    has only those two keys, and there they cover every suite."""
    return (ov.get("all_suites_errors_total", ov.get("errors_total", 0)),
            ov.get("all_suites_ctrl_leaks_total", ov.get("ctrl_leaks_total", 0)))


def extract_row(summary: dict[str, Any], mode: str, label: str, tag: str, tone: str, highlight: bool) -> dict[str, Any]:
    md = summary["modes"][mode]
    s = md["suites"]
    ov = md["speech_interactive_system"]
    kv = md.get("server_kv") or {}
    mm = md.get("mmar_acoustic_preservation") or s.get("mmar") or {}

    bba = s["big_bench_audio"].get("judge_acc_pct", s["big_bench_audio"].get("det_acc_pct"))
    amc = s["audiomc"].get("audiomc_apr_pct")
    alp5 = s["voicebench_alpacaeval"].get("rating_mean_5")
    alp_pct = s["voicebench_alpacaeval"].get("rating_pct")
    com5 = s["voicebench_commoneval"].get("rating_mean_5")
    com_pct = s["voicebench_commoneval"].get("rating_pct")
    obqa = s["voicebench_openbookqa"].get("det_acc_pct")
    mmar = mm.get("judge_acc_pct", mm.get("det_acc_pct"))

    errors, leaks = all_suite_totals(ov)
    speech_vals = [v for v in (bba, amc, alp_pct, com_pct, obqa) if v is not None]
    avg5 = sum(speech_vals) / len(speech_vals) if len(speech_vals) == 5 else None

    return {
        "mode": mode, "label": label, "tag": tag, "tone": tone, "highlight": highlight,
        "bba": bba, "amc": amc, "alp5": alp5, "com5": com5, "obqa": obqa, "avg5": avg5,
        "mmar": mmar, "fp50": ov.get("first_play_p50_s"), "fp90": ov.get("first_play_p90_s"),
        "sub50": ov.get("first_sub_p50_s"), "empty": ov.get("empty_spoken_rate_pct"),
        "stall_mseg": ov.get("rebuffer_turn_rate_multi_seg_100ms_pct"),
        "kv_hit": kv.get("prefix_cache_hit_rate_pct"), "reqs": ov.get("speech_client_requests_per_item"),
        "n_speech": ov.get("n_done", 0), "n_mmar": mm.get("n_done", 0),
        "errors": errors, "leaks": leaks,
        "meta": md.get("protocol_meta") or {},
        "suites": {
            k: {
                "n_done": s[k].get("n_done", 0),
                "fp50": s[k].get("first_play_p50_s"),
                "fp90": s[k].get("first_play_p90_s"),
                "think_p50": s[k].get("think_tok_p50"),
            }
            for k in (*[sk for sk, _ in SPEECH_SUITES], "mmar") if k in s
        },
    }


def _pill_colors(tone: str) -> tuple[str, str]:
    return {
        "blue": ("#DBEAFE", "#1D4ED8"),
        "purple": ("#EDE9FE", "#6D28D9"),
        "slate": ("#E2E8F0", "#475569"),
    }[tone]


def build_table_svg(main_rows: list[dict[str, Any]]) -> str:
    """Academic booktabs table across the 4 public modes (No-Think, Native, Think-First, Speak-First)."""
    W = 1280
    cols = [
        ("name", 26, 360), ("bba", 360, 440), ("amc", 440, 530), ("alp5", 530, 610),
        ("com5", 610, 694), ("obqa", 694, 776), ("fp50", 776, 858), ("fp90", 858, 940),
        ("empty", 940, 1020), ("stall", 1020, 1102), ("kv", 1102, 1180), ("mmar", 1180, 1254),
    ]
    cbox = {k: (x0, x1) for k, x0, x1 in cols}
    best = {
        "bba": max(r["bba"] for r in main_rows if r["bba"] is not None),
        "amc": max(r["amc"] for r in main_rows if r["amc"] is not None),
        "alp5": max(r["alp5"] for r in main_rows if r["alp5"] is not None),
        "com5": max(r["com5"] for r in main_rows if r["com5"] is not None),
        "obqa": max(r["obqa"] for r in main_rows if r["obqa"] is not None),
        "fp50": min(r["fp50"] for r in main_rows if r["fp50"] is not None),
        "fp90": min(r["fp90"] for r in main_rows if r["fp90"] is not None),
        "kv": max(r["kv_hit"] for r in main_rows if r["kv_hit"] is not None),
        "mmar": max(r["mmar"] for r in main_rows if r["mmar"] is not None),
    }

    ref = next(r for r in main_rows if r["mode"] == "think_first")
    n_speech, n_mmar = ref["n_speech"], ref["n_mmar"]
    n_total = n_speech + n_mmar
    sc = ref["suites"]
    pm = ref["meta"]
    tot_err = sum(r["errors"] for r in main_rows)
    tot_leak = sum(r["leaks"] for r in main_rows)
    f_t, a_t, seed_v = pm.get("f_temperature", 0.6), pm.get("a_temperature", 0.3), pm.get("seed", 42)
    reps = pm.get("repeats", 1)
    gate_need = pm.get("first_think_tokens", 240)
    gate_cap = pm.get("think_first_tokens", 320)
    max_think = pm.get("max_think_tokens", 8192)

    body: list[str] = []
    y = 146
    rh = 38
    for idx, r in enumerate(main_rows):
        if r["highlight"]:
            body.append(f'<rect x="26" y="{y}" width="1228" height="{rh}" fill="#F8FBFF"/>')
        elif r["mode"] in ("no_think", "native"):
            body.append(f'<rect x="26" y="{y}" width="1228" height="{rh}" fill="#FAFAFA"/>')

        for ck, rk in (("bba", "bba"), ("amc", "amc"), ("alp5", "alp5"), ("com5", "com5"),
                       ("obqa", "obqa"), ("fp50", "fp50"), ("fp90", "fp90"), ("kv", "kv_hit"), ("mmar", "mmar")):
            if r[rk] is not None and r[rk] == best[ck]:
                x0, x1 = cbox[ck]
                body.append(f'<rect x="{x0}" y="{y}" width="{x1-x0}" height="{rh}" fill="#CBE2FA"/>')

        if idx < len(main_rows) - 1:
            body.append(f'<line x1="26" y1="{y+rh}" x2="1254" y2="{y+rh}" stroke="#EEF2F6" stroke-width="1"/>')

        yc = y + 24
        muted = r["mode"] in ("no_think", "native")
        lbl_cls = "row-nat" if muted else "row-lbl"
        body.append(f'<text class="{lbl_cls}" x="36" y="{yc}">{escape(r["label"])}</text>')

        bg, fg = _pill_colors(r["tone"])
        tw = max(64, len(r["tag"]) * 7.6 + 18)
        tx = 350 - tw
        body.append(f'<rect x="{tx:.0f}" y="{y+10}" width="{tw:.0f}" height="18" rx="9" fill="{bg}"/>')
        body.append(f'<text class="tag" x="{tx + tw/2:.1f}" y="{y+22.5}" text-anchor="middle" fill="{fg}">{escape(r["tag"])}</text>')

        vals = {
            "bba": _fmt(r["bba"], 1, "%"),
            "amc": _fmt(r["amc"], 2, "%"),
            "alp5": _fmt(r["alp5"], 3),
            "com5": _fmt(r["com5"], 3),
            "obqa": _fmt(r["obqa"], 2, "%"),
            "fp50": _fmt(r["fp50"], 2, "s"),
            "fp90": _fmt(r["fp90"], 2, "s"),
            "empty": _fmt(r["empty"], 2, "%"),
            "stall": "0.0%" if r["mode"] in ("no_think", "native") else _fmt(r["stall_mseg"], 1, "%"),
            "kv": _fmt(r["kv_hit"], 1, "%"),
            "mmar": _fmt(r["mmar"], 1, "%"),
        }
        for k, txt in vals.items():
            x0, x1 = cbox[k]
            rk = "kv_hit" if k == "kv" else k
            is_best = k in best and r.get(rk) is not None and r.get(rk) == best[k]
            cls = "num-best" if is_best else ("num-nat" if muted else "num")
            body.append(f'<text class="{cls}" x="{x1-10}" y="{yc}" text-anchor="end">{escape(txt)}</text>')
        y += rh

    y_end = y
    H = y_end + 82

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Realtime1-Mini-Thinker Public Benchmark Summary Table">
  <defs>
    <style>
      .cap-l {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 15.5px; font-weight: 700; fill: #0F172A; }}
      .cap-r {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11.8px; font-weight: 500; fill: #475569; }}
      .grp {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10.2px; font-weight: 700; fill: #475569; letter-spacing: 0.03em; }}
      .th {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11.4px; font-weight: 700; fill: #1E293B; }}
      .ph {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 12px; font-weight: 700; fill: #0F172A; }}
      .ph-sub {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10.8px; font-weight: 500; fill: #475569; }}
      .row-lbl {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 12.4px; font-weight: 700; fill: #0F172A; }}
      .row-nat {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 12.4px; font-weight: 600; fill: #475569; }}
      .tag {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 9.5px; font-weight: 700; }}
      .num {{ font-family: "Liberation Serif", "Times New Roman", Georgia, serif; font-size: 13.8px; fill: #0F172A; }}
      .num-nat {{ font-family: "Liberation Serif", "Times New Roman", Georgia, serif; font-size: 13.8px; fill: #475569; }}
      .num-best {{ font-family: "Liberation Serif", "Times New Roman", Georgia, serif; font-size: 13.8px; font-weight: 700; fill: #0F172A; }}
      .fn {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 9.8px; fill: #64748B; }}
      .fn-b {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 9.8px; font-weight: 700; fill: #475569; }}
    </style>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.2"/>
  <text class="cap-l" x="26" y="33">Fish Realtime · Think-While-Speaking Public Benchmark Suite ({n_total:,} Items)</text>
  <text class="cap-r" x="1254" y="33" text-anchor="end">fishaudio/realtime1-mini-thinker · Public vLLM-Omni (MTP=3, APC) · {tot_err} errors · {tot_leak} leaks</text>

  <line x1="26" y1="46" x2="1254" y2="46" stroke="#0F172A" stroke-width="2.2"/>

  <text class="grp" x="568" y="63" text-anchor="middle">SPEECH INTERACTIVE QUALITY ({n_speech:,} ITEMS)</text>
  <text class="grp" x="978" y="63" text-anchor="middle">LATENCY &amp; SYSTEM ({n_speech:,})</text>
  <text class="grp" x="1217" y="63" text-anchor="middle">ISOLATED</text>
  <line x1="368" y1="69" x2="768" y2="69" stroke="#CBD5E1" stroke-width="1"/>
  <line x1="784" y1="69" x2="1172" y2="69" stroke="#CBD5E1" stroke-width="1"/>
  <line x1="1186" y1="69" x2="1250" y2="69" stroke="#CBD5E1" stroke-width="1"/>

  <text class="th" x="36" y="97">Mode (Public vLLM-Omni)</text>
  <text class="th" x="430" y="88" text-anchor="end">BBA ↑</text><text class="ph-sub" x="430" y="102" text-anchor="end">{sc['big_bench_audio']['n_done']:,}</text>
  <text class="th" x="520" y="88" text-anchor="end">AudioMC ↑</text><text class="ph-sub" x="520" y="102" text-anchor="end">{sc['audiomc']['n_done']} APR</text>
  <text class="th" x="600" y="88" text-anchor="end">Alpaca ↑</text><text class="ph-sub" x="600" y="102" text-anchor="end">{sc['voicebench_alpacaeval']['n_done']} /5</text>
  <text class="th" x="684" y="88" text-anchor="end">Common ↑</text><text class="ph-sub" x="684" y="102" text-anchor="end">{sc['voicebench_commoneval']['n_done']} /5</text>
  <text class="th" x="766" y="88" text-anchor="end">OBQA ↑</text><text class="ph-sub" x="766" y="102" text-anchor="end">{sc['voicebench_openbookqa']['n_done']}</text>
  <text class="th" x="848" y="88" text-anchor="end">p50 ↓</text><text class="ph-sub" x="848" y="102" text-anchor="end">speech</text>
  <text class="th" x="930" y="88" text-anchor="end">p90 ↓</text><text class="ph-sub" x="930" y="102" text-anchor="end">speech</text>
  <text class="th" x="1010" y="88" text-anchor="end">Empty ↓</text><text class="ph-sub" x="1010" y="102" text-anchor="end">trunc</text>
  <text class="th" x="1092" y="88" text-anchor="end">Stall ↓</text><text class="ph-sub" x="1092" y="102" text-anchor="end">&gt;100ms</text>
  <text class="th" x="1170" y="88" text-anchor="end">KV Hit ↑</text><text class="ph-sub" x="1170" y="102" text-anchor="end">server</text>
  <text class="th" x="1244" y="88" text-anchor="end">MMAR ↑</text><text class="ph-sub" x="1244" y="102" text-anchor="end">{n_mmar:,}</text>
  <line x1="26" y1="112" x2="1254" y2="112" stroke="#334155" stroke-width="1.4"/>

  <rect x="26" y="114" width="1228" height="32" fill="#F1F5F9"/>
  <line x1="26" y1="146" x2="1254" y2="146" stroke="#CBD5E1" stroke-width="1"/>
  <text class="ph" x="36" y="134">Protocol <tspan class="ph-sub" dx="8">Official RT1 sampling (f_temp={f_t}, a_temp={a_t}, top_p=0.95, seed={seed_v}, max_think={max_think}, {gate_need}/{gate_cap} gate) · repeats={reps}</tspan></text>

  {"".join(body)}

  <line x1="1180" y1="74" x2="1180" y2="{y_end}" stroke="#CBD5E1" stroke-width="1.2" stroke-dasharray="4 3"/>
  <line x1="26" y1="{y_end}" x2="1254" y2="{y_end}" stroke="#0F172A" stroke-width="2.2"/>

  <text class="fn" x="26" y="{y_end+21}"><tspan class="fn-b">Benchmarks &amp; isolation:</tspan> Pure-speech interactive ({n_speech:,}): Big-Bench Audio ({sc['big_bench_audio']['n_done']:,}), AudioMC ({sc['audiomc']['n_done']}), VoiceBench AlpacaEval ({sc['voicebench_alpacaeval']['n_done']}) / CommonEval ({sc['voicebench_commoneval']['n_done']}) / OpenBookQA ({sc['voicebench_openbookqa']['n_done']}). MMAR ({n_mmar:,}) is isolated.</text>
  <text class="fn" x="26" y="{y_end+38}"><tspan class="fn-b">Conservative latency:</tspan> No-Think &amp; Native use TTFT+0.15s; TWS modes use first complete speakable clause + 0.15s (conservative against TWS). Stall = multi-segment turn rebuffer rate (&gt;100 ms).</text>
  <text class="fn" x="26" y="{y_end+55}"><tspan class="fn-b">Scoring &amp; highlights:</tspan> Soft-blue marks the best among the {len(main_rows)} modes. Frozen LLM judge (deepseek-v4.1-flash) for AudioMC APR, VoiceBench 1–5 ratings, and BBA/MMAR; exact MCQ for OBQA.</text>
</svg>"""


def build_charts_svg(main_rows: list[dict[str, Any]]) -> str:
    """2-panel SVG: Speech-Interactive Pareto (p90 vs 5-suite mean) + Per-Benchmark p90 Speedup."""
    W, H = 1260, 536
    rm = {r["mode"]: r for r in main_rows}
    n_speech = rm["native"]["n_speech"]

    # Panel A (Left): Speech-Interactive 5-Suite Mean (%) vs First-Audio p90 (s)
    lx0, ly0, lw, lh = 78, 96, 502, 344
    # the axes grow with the data: a slower Native tail or a lower mean must stay inside the panel
    x_min, x_max = 0.0, max(5.4, max(r["fp90"] for r in main_rows if r["fp90"] is not None) + 0.4)
    y_min, y_max = min(68.0, min(r["avg5"] for r in main_rows if r["avg5"] is not None) - 2.0), 90.0
    sx = lambda v: lx0 + (v - x_min) / (x_max - x_min) * lw
    sy = lambda v: ly0 + lh - (v - y_min) / (y_max - y_min) * lh

    grid_l: list[str] = []
    for yv in (70, 74, 78, 82, 86, 90):
        yy = sy(yv)
        grid_l.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        grid_l.append(f'<text class="ax" x="{lx0-10}" y="{yy+4:.1f}" text-anchor="end">{yv}%</text>')
    for xv in range(int(x_max) + 1):
        xx = sx(xv)
        grid_l.append(f'<line x1="{xx:.1f}" y1="{ly0}" x2="{xx:.1f}" y2="{ly0+lh}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3 3"/>')
        grid_l.append(f'<text class="ax" x="{xx:.1f}" y="{ly0+lh+18}" text-anchor="middle">{xv:.0f}s</text>')

    frontier = ["native", "think_first", "speak_first", "no_think"]
    poly = " ".join(f"{sx(rm[m]['fp90']):.1f},{sy(rm[m]['avg5']):.1f}" for m in frontier)
    pts_svg = [f'<polyline fill="none" stroke="#2563EB" stroke-width="2.2" stroke-dasharray="6 4" points="{poly}" opacity="0.55"/>']

    # Dynamic callout numbers (zero hardcoding)
    tf_sp = rm["native"]["fp90"] / rm["think_first"]["fp90"]
    sf_sp = rm["native"]["fp90"] / rm["speak_first"]["fp90"]
    tf_delta = rm["think_first"]["avg5"] - rm["native"]["avg5"]
    delta_s = f"−{_round_hu(abs(tf_delta), 2)} pp" if tf_delta < 0 else f"+{_round_hu(tf_delta, 2)} pp"
    tf_emp_s = "0% empty" if rm["think_first"]["empty"] == 0 else f"{_round_hu(rm['think_first']['empty'], 1)}% empty"

    nx, ny = sx(rm["native"]["fp90"]), sy(rm["native"]["avg5"])
    tx, ty = sx(rm["think_first"]["fp90"]), sy(rm["think_first"]["avg5"])
    pts_svg.append(
        f'<path d="M {nx-10:.1f} {ny-8:.1f} Q {(nx+tx)/2:.1f} {min(ny,ty)-32:.1f} {tx+10:.1f} {ty-7:.1f}" '
        f'fill="none" stroke="#0F766E" stroke-width="1.8" marker-end="url(#arr-g)"/>'
    )
    pts_svg.append(
        f'<text class="delta-lbl" x="{(nx+tx)/2:.1f}" y="{min(ny,ty)-24:.1f}" text-anchor="middle" fill="#0F766E">'
        f'{_round_hu(tf_sp, 1)}× faster p90 · {delta_s} · {tf_emp_s}</text>'
    )

    # the Speak-First label moves under its point when the Think-First label (22 px under its own) would cross it
    sf_dy = 20 if abs(ty + 22 - (sy(rm["speak_first"]["avg5"]) - 10)) < 16 else -10
    spec = {
        "native": ("Native", "", (10, 22, "end"), "#475569"),
        "think_first": ("Think-First", "", (0, 22, "middle"), "#1D4ED8"),
        "speak_first": ("Speak-First", f" · {_round_hu(sf_sp, 1)}×", (12, sf_dy, "start"), "#6D28D9"),
        "no_think": ("No-Think", "", (12, 4, "start"), "#64748B"),
    }
    for m in ("no_think", "speak_first", "think_first", "native"):
        r = rm[m]
        cx, cy = sx(r["fp90"]), sy(r["avg5"])
        if m == "native":
            pts_svg.append(f'<rect x="{cx-6:.1f}" y="{cy-6:.1f}" width="12" height="12" rx="2.5" fill="#FFFFFF" stroke="#475569" stroke-width="2.4"/>')
        elif m == "no_think":
            pts_svg.append(f'<rect x="{cx-5.5:.1f}" y="{cy-5.5:.1f}" width="11" height="11" rx="2" fill="#94A3B8" stroke="#FFFFFF" stroke-width="1.6"/>')
        elif m == "think_first":
            pts_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7.5" fill="#2563EB" stroke="#FFFFFF" stroke-width="2"/>')
        else:
            pts_svg.append(f'<polygon points="{cx:.1f},{cy-7.5:.1f} {cx+7.5:.1f},{cy:.1f} {cx:.1f},{cy+7.5:.1f} {cx-7.5:.1f},{cy:.1f}" fill="#7C3AED" stroke="#FFFFFF" stroke-width="1.8"/>')
        name, extra, (dx, dy, anc), col = spec[m]
        lbl = f"{name} ({_round_hu(r['fp90'], 2)}s, {_round_hu(r['avg5'], 1)}%{extra})"
        pts_svg.append(
            f'<text class="pt-lbl" x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" '
            f'stroke="#FFFFFF" stroke-width="3.6" stroke-linejoin="round" paint-order="stroke" fill="{col}">{lbl}</text>'
        )

    # Panel B (Right): Per-Benchmark First-Audio p90 Latency (5 Speech suites + isolated MMAR)
    rx0, ry0, rw, rh = 804, 114, 344, 344
    x_cap = max(10.5, max(v["fp90"] for v in rm["native"]["suites"].values() if v["fp90"] is not None) + 1.0)
    bars_svg: list[str] = []
    for tv in range(0, int(x_cap) + 1, 2):
        tx_g = rx0 + (tv / x_cap) * rw
        bars_svg.append(f'<line x1="{tx_g:.1f}" y1="{ry0}" x2="{tx_g:.1f}" y2="{ry0+rh}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3 3"/>')
        bars_svg.append(f'<text class="ax-sm" x="{tx_g:.1f}" y="{ry0+rh+16}" text-anchor="middle">{tv}s</text>')

    modes_b = [("native", "#94A3B8", "#475569"), ("think_first", "#2563EB", "#1D4ED8"), ("speak_first", "#7C3AED", "#6D28D9")]
    suites_b = [*SPEECH_SUITES, ("mmar", "MMAR")]
    max_tf_sp = max(rm["native"]["suites"][sk]["fp90"] / rm["think_first"]["suites"][sk]["fp90"] for sk, _ in suites_b)
    max_sf_sp = max(rm["native"]["suites"][sk]["fp90"] / rm["speak_first"]["suites"][sk]["fp90"] for sk, _ in suites_b)

    for s_idx, (sk, sbase) in enumerate(suites_b):
        extra_gap = 12 if sk == "mmar" else 0
        gy = ry0 + 6 + s_idx * 54 + extra_gap
        if sk == "mmar":
            bars_svg.append(f'<line x1="636" y1="{gy-8}" x2="1224" y2="{gy-8}" stroke="#CBD5E1" stroke-width="1" stroke-dasharray="4 3"/>')
        nat_s = rm["native"]["suites"][sk]
        nat_v = nat_s["fp90"]
        n_cnt = nat_s["n_done"]
        tmed = _int_hu(nat_s["think_p50"])
        sname = f"{sbase} ({n_cnt:,}, isolated)" if sk == "mmar" else f"{sbase} ({n_cnt:,})"
        bars_svg.append(f'<text class="suite-lbl" x="{rx0-12}" y="{gy+17:.1f}" text-anchor="end">{escape(sname)}</text>')
        bars_svg.append(f'<text class="suite-sub" x="{rx0-12}" y="{gy+31:.1f}" text-anchor="end">think p50 {tmed} tok</text>')
        for b_idx, (mk, fill, tcol) in enumerate(modes_b):
            val = rm[mk]["suites"][sk]["fp90"]
            bw = max(3.0, min(rw, (val / x_cap) * rw))
            by = gy + b_idx * 13
            bars_svg.append(f'<rect x="{rx0}" y="{by:.1f}" width="{bw:.1f}" height="10.5" rx="2.8" fill="{fill}"/>')
            sp = f" ({_round_hu(nat_v/val, 1)}×)" if (mk != "native" and nat_v / val >= 1.15) else ""
            bars_svg.append(f'<text class="bar-v" x="{rx0+bw+6:.1f}" y="{by+8.8:.1f}" fill="{tcol}">{_round_hu(val, 2)}s{sp}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Realtime1-Mini-Thinker Public Benchmark Quality vs p90 Latency">
  <defs>
    <style>
      .bg {{ fill: #FCFBF8; }}
      .card {{ fill: #FFFFFF; stroke: #E2E8F0; stroke-width: 1.4; rx: 14; }}
      .h1 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 15.2px; font-weight: 700; fill: #0F172A; }}
      .h2 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11.5px; font-weight: 500; fill: #64748B; }}
      .ax {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10.8px; font-weight: 600; fill: #64748B; }}
      .ax-sm {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10px; font-weight: 600; fill: #64748B; }}
      .ax-title {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11.5px; font-weight: 700; fill: #334155; }}
      .pt-lbl {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10.5px; font-weight: 700; }}
      .delta-lbl {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10.8px; font-weight: 700; }}
      .suite-lbl {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #1E293B; }}
      .suite-sub {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 9.6px; font-weight: 500; fill: #64748B; }}
      .bar-v {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 9.6px; font-weight: 700; }}
      .leg {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10.6px; font-weight: 600; fill: #334155; }}
    </style>
    <marker id="arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0F766E"/>
    </marker>
  </defs>

  <rect class="bg" x="0" y="0" width="{W}" height="{H}" rx="16"/>
  <rect x="0.75" y="0.75" width="{W-1.5}" height="{H-1.5}" rx="16" fill="none" stroke="#E2E8F0" stroke-width="1.5"/>

  <rect class="card" x="18" y="18" width="584" height="500"/>
  <text class="h1" x="36" y="46">A. Speech-Interactive Quality vs. Tail Latency (p90)</text>
  <text class="h2" x="36" y="65">5-benchmark mean ({n_speech:,} items, MMAR excluded) · upper-left is better (↖)</text>

  {"".join(grid_l)}
  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" stroke="#334155" stroke-width="1.4"/>
  <line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="#334155" stroke-width="1.4"/>
  {"".join(pts_svg)}

  <text class="ax-title" x="{lx0 + lw/2:.1f}" y="{ly0+lh+38}" text-anchor="middle">Speech-Interactive First-Audio p90 Latency (seconds, lower ↓)</text>
  <text class="ax-title" x="28" y="{ly0 + lh/2:.1f}" text-anchor="middle" transform="rotate(-90 28 {ly0 + lh/2:.1f})">5-Benchmark Speech-Interactive Mean (%, higher ↑)</text>

  <g transform="translate(116, 502)">
    <rect x="0" y="-5" width="9" height="9" rx="1.5" fill="#94A3B8"/>
    <text class="leg" x="14" y="3.5">No-Think</text>
    <rect x="104" y="-5" width="9" height="9" rx="1.5" fill="#FFF" stroke="#475569" stroke-width="2"/>
    <text class="leg" x="118" y="3.5">Native</text>
    <circle cx="198" cy="-0.5" r="5" fill="#2563EB"/>
    <text class="leg" x="208" y="3.5">Think-First</text>
    <polygon points="312,-5.5 317.5,-0.5 312,4.5 306.5,-0.5" fill="#7C3AED"/>
    <text class="leg" x="323" y="3.5">Speak-First</text>
  </g>

  <rect class="card" x="616" y="18" width="626" height="500"/>
  <text class="h1" x="634" y="46">B. Per-Benchmark First-Audio p90 Latency Speedup</text>
  <text class="h2" x="634" y="65">Up to {_round_hu(max_tf_sp, 1)}× lower p90 in Think-First and {_round_hu(max_sf_sp, 1)}× lower p90 in Speak-First</text>

  <g transform="translate(634, 80)">
    <rect x="0" y="0" width="12" height="9" rx="2.5" fill="#94A3B8"/>
    <text class="leg" x="17" y="8">Native (TTFT+0.15s)</text>
    <rect x="176" y="0" width="12" height="9" rx="2.5" fill="#2563EB"/>
    <text class="leg" x="193" y="8">Think-First (Clause+0.15s)</text>
    <rect x="394" y="0" width="12" height="9" rx="2.5" fill="#7C3AED"/>
    <text class="leg" x="411" y="8">Speak-First (Clause+0.15s)</text>
  </g>

  {"".join(bars_svg)}
  <text class="ax-title" x="{rx0 + rw/2:.1f}" y="{ry0+rh+36}" text-anchor="middle">Per-Benchmark First-Audio Latency p90 (seconds, speedup vs. Native)</text>
</svg>"""


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <score_judge_summary.json> <out_dir>")
    summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out_dir = Path(sys.argv[2])
    out_dir.mkdir(parents=True, exist_ok=True)
    main_rows = [extract_row(summary, *spec) for spec in MAIN_MODES]
    tbl = out_dir / "tws-benchmark-table.svg"
    ch = out_dir / "tws-latency-accuracy.svg"
    tbl.write_text(build_table_svg(main_rows), encoding="utf-8")
    ch.write_text(build_charts_svg(main_rows), encoding="utf-8")
    print("WROTE:", tbl, ch)


if __name__ == "__main__":
    main()
