#!/usr/bin/env python3
"""Generate pure-vector benchmark figures for ``think_while_speaking/README.md``.

Reads locked same-config evaluation JSONs for ``fishaudio/realtime1-mini-thinker`` and writes:
  1. ``tws-benchmark-table.svg``   — academic booktabs summary table (779 items + 12-run E2E)
  2. ``tws-latency-accuracy.svg``  — 2-panel Pareto accuracy/latency + 4-suite p50 speedup

Usage:
    python scripts/gen_benchmark_figures.py rt1_v12_locked_summary.json rt1_v12_native_ttfa.json assets/
"""

from __future__ import annotations

import json
import sys
from html import escape
from pathlib import Path
from typing import Any

SUITES_ORDER = (
    ("audiomc_test_v2", "AudioMC-v2 (179)", "~736 tok"),
    ("e_fresh_hold", "E-Fresh-Hold (161)", "~528 tok"),
    ("bba50", "BBA-50 (50)", "~177 tok"),
    ("scheme_b", "Scheme-B (389)", "45 tok"),
)


def _fmt(val: float | None, spec: str = ".2f", suffix: str = "") -> str:
    return "—" if val is None else f"{val:{spec}}{suffix}"


def extract_mode_row(summary: dict[str, Any], native_ttfa: dict[str, Any], mode: str,
                     label: str, tag: str, highlight: bool = False) -> dict[str, Any]:
    if mode == "native":
        pms = summary["per_mode_suites"]["native"]
        tot_n = sum(pms[s]["n_items"] for s in pms)
        acc = sum(pms[s]["acc"] * pms[s]["n_items"] for s in pms) / tot_n if tot_n else None
        fp50 = native_ttfa["overall_weighted"]["first_play_p50"]
        fp90 = native_ttfa["overall_weighted"]["first_play_p90"]
        return {
            "mode": mode, "label": label, "tag": tag, "highlight": False, "is_native": True,
            "comp": None, "acc": round(acc, 2) if acc is not None else None,
            "fp50": fp50, "fp90": fp90, "sub50": fp50, "prem": None,
            "op_trunc": None, "c1_trunc": None, "barge_ms": None, "barge_note": "", "ctrl": 0,
            "suites": {
                s: {"acc": pms[s]["acc"], "fp50": native_ttfa[s]["first_play_p50"],
                    "fp90": native_ttfa[s]["first_play_p90"]}
                for s, _, _ in SUITES_ORDER
            },
        }
    sc = summary["scorecards_locked_60_15_10_10_5"][mode]
    rm, pms = sc["raw_metrics"], summary["per_mode_suites"][mode]
    abmax = rm.get("active_barge_max_ms")
    bmax_fb = (sc.get("e2e_provenance") or {}).get("barge_max_ms")
    barge_ms = abmax if abmax is not None else bmax_fb
    return {
        "mode": mode, "label": label, "tag": tag, "highlight": highlight, "is_native": False,
        "comp": sc.get("composite_score"), "acc": rm.get("dual_acc_pct"),
        "fp50": rm.get("first_play_p50_s"), "fp90": rm.get("first_play_p90_s"),
        "sub50": rm.get("first_substantive_p50_s"), "prem": rm.get("prem_390_pct"),
        "op_trunc": rm.get("opener_trunc_pct"), "c1_trunc": rm.get("c1_spoken_trunc_pct"),
        "barge_ms": barge_ms, "barge_note": "†" if (abmax is None and bmax_fb is not None) else "",
        "ctrl": rm.get("ctrl_leak_total", 0),
        "suites": {
            s: {"acc": pms[s].get("acc"), "fp50": pms[s].get("first_play_p50"),
                "fp90": pms[s].get("first_play_p90")}
            for s, _, _ in SUITES_ORDER
        },
    }


def build_table_svg(rows: list[dict[str, Any]]) -> str:
    """Academic booktabs table rendered in pure crisp SVG (single-model Realtime1-Mini-Thinker)."""
    W, H = 1180, 396
    # Column boundaries (x_left, x_right) for crisp cell highlight fills and right-aligned numerals
    cols = [
        ("name", 26, 294), ("comp", 294, 378), ("acc", 378, 466), ("fp50", 466, 562),
        ("fp90", 562, 658), ("sub50", 658, 764), ("prem", 764, 862), ("trunc", 862, 988),
        ("barge", 988, 1088), ("ctrl", 1088, 1154),
    ]
    cbox = {k: (x0, x1) for k, x0, x1 in cols}
    best = {
        "comp": max(r["comp"] for r in rows if r["comp"] is not None),
        "acc": max(r["acc"] for r in rows if r["acc"] is not None),
        "fp50": min(r["fp50"] for r in rows if r["fp50"] is not None),
        "fp90": min(r["fp90"] for r in rows if r["fp90"] is not None),
        "sub50": min(r["sub50"] for r in rows if r["sub50"] is not None),
        "prem": min(r["prem"] for r in rows if r["prem"] is not None),
    }

    body: list[str] = []
    y = 138
    row_h = 36
    for idx, r in enumerate(rows):
        if r["highlight"]:
            body.append(f'<rect x="26" y="{y}" width="1128" height="{row_h}" fill="#F8FBFF"/>')
        elif r["is_native"]:
            body.append(f'<rect x="26" y="{y}" width="1128" height="{row_h}" fill="#FAFAFA"/>')

        # Best-value soft-blue highlights
        for k in ("comp", "acc", "fp50", "fp90", "sub50", "prem"):
            if r[k] is not None and r[k] == best[k]:
                x0, x1 = cbox[k]
                body.append(f'<rect x="{x0}" y="{y}" width="{x1-x0}" height="{row_h}" fill="#CBE2FA"/>')

        if idx < len(rows) - 1:
            body.append(f'<line x1="26" y1="{y+row_h}" x2="1154" y2="{y+row_h}" stroke="#EEF2F6" stroke-width="1"/>')

        yc = y + 23
        lbl_cls = "row-nat" if r["is_native"] else "row-lbl"
        body.append(f'<text class="{lbl_cls}" x="36" y="{yc}">{escape(r["label"])}</text>')

        # Pill badge next to label
        tag_x = 210 if r["is_native"] else 168
        tag_w = max(38, len(r["tag"]) * 6.8 + 14)
        if r["is_native"]:
            bg, fg = "#E2E8F0", "#475569"
        elif r["mode"].startswith("spkfirst_"):
            bg, fg = "#EDE9FE", "#6D28D9"
        else:
            bg, fg = "#DBEAFE", "#1D4ED8"
        body.append(f'<rect x="{tag_x}" y="{y+9}" width="{tag_w:.0f}" height="18" rx="9" fill="{bg}"/>')
        body.append(f'<text class="tag" x="{tag_x + tag_w/2:.1f}" y="{y+21.5}" text-anchor="middle" fill="{fg}">{escape(r["tag"])}</text>')

        if r["is_native"]:
            trunc_s = "—"
        elif r["mode"].startswith("spkfirst_"):
            trunc_s = f'{_fmt(r["op_trunc"], ".2f", "%")} / {_fmt(0.0 if r["c1_trunc"] is None else r["c1_trunc"], ".2f", "%")}'
        else:
            trunc_s = f'— / {_fmt(0.0 if r["c1_trunc"] is None else r["c1_trunc"], ".2f", "%")}'
        barge_s = "—" if r["barge_ms"] is None else f'{r["barge_ms"]:.1f} ms{r.get("barge_note", "")}'

        vals = {
            "comp": _fmt(r["comp"], ".2f"),
            "acc": _fmt(r["acc"], ".2f", "%"),
            "fp50": _fmt(r["fp50"], ".3f", "s"),
            "fp90": _fmt(r["fp90"], ".3f", "s"),
            "sub50": _fmt(r["sub50"], ".3f", "s"),
            "prem": _fmt(r["prem"], ".2f", "%"),
            "trunc": trunc_s,
            "barge": barge_s,
            "ctrl": str(r["ctrl"]),
        }
        for k, txt in vals.items():
            x0, x1 = cbox[k]
            is_best = k in best and r[k] is not None and r[k] == best[k]
            cls = "num-best" if is_best else ("num-nat" if r["is_native"] else "num")
            body.append(f'<text class="{cls}" x="{x1-10}" y="{yc}" text-anchor="end">{escape(txt)}</text>')
        y += row_h

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Realtime1-Mini-Thinker 779-Item Locked Benchmark Summary Table">
  <defs>
    <style>
      .cap-l {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 15.5px; font-weight: 700; fill: #0F172A; }}
      .cap-r {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 12.5px; font-weight: 500; fill: #475569; }}
      .th {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11.8px; font-weight: 700; fill: #1E293B; }}
      .ph {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 12.5px; font-weight: 700; fill: #0F172A; }}
      .ph-sub {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11.5px; font-weight: 500; fill: #475569; }}
      .row-lbl {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 13px; font-weight: 700; fill: #0F172A; }}
      .row-nat {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 13px; font-weight: 600; fill: #475569; }}
      .tag {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10px; font-weight: 700; }}
      .num {{ font-family: "Liberation Serif", "Times New Roman", Georgia, serif; font-size: 14px; fill: #0F172A; }}
      .num-nat {{ font-family: "Liberation Serif", "Times New Roman", Georgia, serif; font-size: 14px; fill: #475569; }}
      .num-best {{ font-family: "Liberation Serif", "Times New Roman", Georgia, serif; font-size: 14px; font-weight: 700; fill: #0F172A; }}
      .fn {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11px; fill: #64748B; }}
      .fn-b {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11px; font-weight: 700; fill: #475569; }}
    </style>
  </defs>

  <rect x="0" y="0" width="{W}" height="{H}" rx="12" fill="#FFFFFF" stroke="#E2E8F0" stroke-width="1.2"/>

  <text class="cap-l" x="26" y="34">Fish Realtime · Think-While-Speaking 779-Item Locked Benchmark + 12-Run E2E</text>
  <text class="cap-r" x="1154" y="34" text-anchor="end">4 frozen suites · 8× NVIDIA B200 · 0 errors · 0.00 v2 MD/100</text>

  <!-- Booktabs top rule -->
  <line x1="26" y1="48" x2="1154" y2="48" stroke="#0F172A" stroke-width="2.2"/>

  <!-- Header -->
  <text class="th" x="36" y="79">Mode (fishaudio/realtime1-mini-thinker)</text>
  <text class="th" x="368" y="69" text-anchor="end">Locked</text><text class="th" x="368" y="85" text-anchor="end">Score ↑</text>
  <text class="th" x="456" y="69" text-anchor="end">779-Item</text><text class="th" x="456" y="85" text-anchor="end">Acc ↑</text>
  <text class="th" x="552" y="69" text-anchor="end">First Audio</text><text class="th" x="552" y="85" text-anchor="end">p50 ↓</text>
  <text class="th" x="648" y="69" text-anchor="end">First Audio</text><text class="th" x="648" y="85" text-anchor="end">p90 ↓</text>
  <text class="th" x="754" y="69" text-anchor="end">Substantive</text><text class="th" x="754" y="85" text-anchor="end">p50 ↓</text>
  <text class="th" x="852" y="69" text-anchor="end">Premature</text><text class="th" x="852" y="85" text-anchor="end">(390) ↓</text>
  <text class="th" x="978" y="69" text-anchor="end">Trunc.</text><text class="th" x="978" y="85" text-anchor="end">(Open / C1) ↓</text>
  <text class="th" x="1078" y="69" text-anchor="end">Active Barge</text><text class="th" x="1078" y="85" text-anchor="end">Max ↓</text>
  <text class="th" x="1144" y="69" text-anchor="end">Ctrl</text><text class="th" x="1144" y="85" text-anchor="end">Leak ↓</text>
  <line x1="26" y1="98" x2="1154" y2="98" stroke="#334155" stroke-width="1.4"/>

  <!-- Model panel strip -->
  <rect x="26" y="100" width="1128" height="36" fill="#F1F5F9"/>
  <line x1="26" y1="136" x2="1154" y2="136" stroke="#CBD5E1" stroke-width="1"/>
  <text class="ph" x="36" y="123">Native Audio LLM — fishaudio/realtime1-mini-thinker <tspan class="ph-sub" dx="8">Public vLLM-Omni (/v1/chat/completions · raw 16 kHz audio · MTP=3 · APC · T=0.0)</tspan></text>

  {"".join(body)}

  <!-- Booktabs bottom rule -->
  <line x1="26" y1="{y}" x2="1154" y2="{y}" stroke="#0F172A" stroke-width="2.2"/>

  <!-- Footnotes -->
  <text class="fn" x="26" y="{y+22}"><tspan class="fn-b">Locked protocol:</tspan> 779 items (AudioMC-v2 179×2 + Scheme-B 389 + BBA-50 50×2 + E-Fresh-Hold 161 = 1,008 trials/mode), frozen Judge (deepseek-v4.1-flash).</text>
  <text class="fn" x="26" y="{y+39}"><tspan class="fn-b">Same-config timing:</tspan> First Audio includes +0.15s simulated TTS buffer across all modes. Substantive p50 excludes openers. All modes: 0.00% opener-only, 0 leaks, 6/6 E2E follow-up.</text>
  <text class="fn" x="26" y="{y+56}">† On B200 + MTP=3, Speak-First finished generation during its ~2s opener before the 3.78s E2E barge timer (playback-only 0.0 ms; active mid-LLM abort is 0.4 ms on Think-First).</text>
</svg>"""


def build_charts_svg(rows: list[dict[str, Any]]) -> str:
    """2-panel SVG for pure Realtime1-Mini-Thinker: zoomed Pareto + 4-suite grouped speedup bars."""
    W, H = 1180, 512
    rm = {r["mode"]: r for r in rows}

    # Panel A (Left): Pareto Accuracy vs First-Audio Latency p50 (x: 0.0..1.6s, y: 63%..75%)
    lx0, ly0, lw, lh = 78, 92, 476, 338
    x_min, x_max = 0.0, 1.6
    y_min, y_max = 63.0, 75.0
    sx = lambda v: lx0 + (v - x_min) / (x_max - x_min) * lw
    sy = lambda v: ly0 + lh - (v - y_min) / (y_max - y_min) * lh

    grid_l: list[str] = []
    for yv in (64, 66, 68, 70, 72, 74):
        yy = sy(yv)
        grid_l.append(f'<line x1="{lx0}" y1="{yy:.1f}" x2="{lx0+lw}" y2="{yy:.1f}" stroke="#E2E8F0" stroke-width="1"/>')
        grid_l.append(f'<text class="ax" x="{lx0-10}" y="{yy+4:.1f}" text-anchor="end">{yv}%</text>')
    for xi in range(0, 9):
        xv = xi * 0.2
        xx = sx(xv)
        grid_l.append(f'<line x1="{xx:.1f}" y1="{ly0}" x2="{xx:.1f}" y2="{ly0+lh}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3 3"/>')
        grid_l.append(f'<text class="ax" x="{xx:.1f}" y="{ly0+lh+18}" text-anchor="middle">{xv:.1f}s</text>')

    # Trajectory polyline: Native -> TF-240 -> TF-120 -> SF-120 -> SF-240
    order = ["native", "dual_240", "dual_120", "spkfirst_120", "spkfirst_240"]
    poly_pts = " ".join(f"{sx(rm[m]['fp50']):.1f},{sy(rm[m]['acc']):.1f}" for m in order)
    pts_svg = [f'<polyline fill="none" stroke="#2563EB" stroke-width="2.5" points="{poly_pts}" opacity="0.82"/>']

    # Callout box highlighting TF-240 Pareto dominance over Native
    tf_x, tf_y = sx(rm["dual_240"]["fp50"]), sy(rm["dual_240"]["acc"])
    nat_x, nat_y = sx(rm["native"]["fp50"]), sy(rm["native"]["acc"])
    pts_svg.append(
        f'<path d="M {nat_x-8:.1f} {nat_y-7:.1f} Q {(nat_x+tf_x)/2:.1f} {tf_y-20:.1f} {tf_x+10:.1f} {tf_y-6:.1f}" '
        f'fill="none" stroke="#0F766E" stroke-width="1.6" stroke-dasharray="4 3" marker-end="url(#arr-g)"/>'
    )
    pts_svg.append(
        f'<text class="delta-lbl" x="{(nat_x+tf_x)/2 + 12:.1f}" y="{tf_y-16:.1f}" text-anchor="middle" fill="#0F766E">+1.73 pp · 1.5× faster</text>'
    )

    meta = {
        "native": ("Native", (0, 22, "middle"), "#475569"),
        "dual_240": ("TF-240 (Rec.)", (-10, -14, "end"), "#1D4ED8"),
        "dual_120": ("TF-120", (12, 16, "start"), "#0F766E"),
        "spkfirst_120": ("SF-120 (3.6×)", (13, -10, "start"), "#6D28D9"),
        "spkfirst_240": ("SF-240 (3.5×)", (13, 16, "start"), "#6D28D9"),
    }
    for m in order:
        r = rm[m]
        cx, cy = sx(r["fp50"]), sy(r["acc"])
        if m == "native":
            pts_svg.append(f'<rect x="{cx-6:.1f}" y="{cy-6:.1f}" width="12" height="12" rx="2.5" fill="#FFFFFF" stroke="#475569" stroke-width="2.5"/>')
        elif m.startswith("spkfirst_"):
            pts_svg.append(f'<polygon points="{cx:.1f},{cy-7.5:.1f} {cx+7.5:.1f},{cy:.1f} {cx:.1f},{cy+7.5:.1f} {cx-7.5:.1f},{cy:.1f}" fill="#7C3AED" stroke="#FFFFFF" stroke-width="1.6"/>')
        elif m == "dual_240":
            pts_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="7" fill="#2563EB" stroke="#FFFFFF" stroke-width="2"/>')
        else:
            pts_svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="6" fill="#0D9488" stroke="#FFFFFF" stroke-width="1.8"/>')
        name, (dx, dy, anc), col = meta[m]
        lbl = f"{name} ({r['fp50']:.2f}s, {r['acc']:.1f}%)"
        pts_svg.append(
            f'<text class="pt-lbl" x="{cx+dx:.1f}" y="{cy+dy:.1f}" text-anchor="{anc}" '
            f'stroke="#FFFFFF" stroke-width="3.6" stroke-linejoin="round" paint-order="stroke" fill="{col}">{lbl}</text>'
        )

    # Panel B (Right): Per-Suite First-Audio p50 grouped horizontal bars (4 modes × 4 suites)
    rx0, ry0, rw, rh = 730, 114, 356, 326
    x_cap = 3.5
    bars_svg: list[str] = []
    for tv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        tx = rx0 + (tv / x_cap) * rw
        bars_svg.append(f'<line x1="{tx:.1f}" y1="{ry0}" x2="{tx:.1f}" y2="{ry0+rh}" stroke="#E2E8F0" stroke-width="1" stroke-dasharray="3 3"/>')
        bars_svg.append(f'<text class="ax-sm" x="{tx:.1f}" y="{ry0+rh+16}" text-anchor="middle">{tv:.1f}s</text>')

    modes_b = [
        ("native", "#94A3B8", "#475569"),
        ("dual_240", "#2563EB", "#1D4ED8"),
        ("dual_120", "#0D9488", "#0F766E"),
        ("spkfirst_120", "#7C3AED", "#6D28D9"),
    ]
    for s_idx, (sk, sname, think_med) in enumerate(SUITES_ORDER):
        gy = ry0 + 8 + s_idx * 80
        nat_v = rm["native"]["suites"][sk]["fp50"]
        bars_svg.append(f'<text class="suite-lbl" x="{rx0-12}" y="{gy+26:.1f}" text-anchor="end">{sname}</text>')
        bars_svg.append(f'<text class="suite-sub" x="{rx0-12}" y="{gy+42:.1f}" text-anchor="end">think med {think_med}</text>')
        for b_idx, (mk, fill, tcol) in enumerate(modes_b):
            val = rm[mk]["suites"][sk]["fp50"]
            acc = rm[mk]["suites"][sk]["acc"]
            bw = max(3.0, min(rw, (val / x_cap) * rw))
            by = gy + b_idx * 15
            bars_svg.append(f'<rect x="{rx0}" y="{by:.1f}" width="{bw:.1f}" height="11.5" rx="3" fill="{fill}"/>')
            sp = f" ({nat_v/val:.1f}×)" if (mk != "native" and nat_v / val >= 1.15) else ""
            lbl = f"{val:.2f}s{sp} · {acc:.1f}%"
            bars_svg.append(f'<text class="bar-v" x="{rx0+bw+6:.1f}" y="{by+9.5:.1f}" fill="{tcol}">{lbl}</text>')

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Realtime1-Mini-Thinker Accuracy vs Latency Pareto and Per-Suite Speedup">
  <defs>
    <style>
      .bg {{ fill: #FCFBF8; }}
      .card {{ fill: #FFFFFF; stroke: #E2E8F0; stroke-width: 1.4; rx: 14; }}
      .h1 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 15.5px; font-weight: 700; fill: #0F172A; }}
      .h2 {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 12px; font-weight: 500; fill: #64748B; }}
      .ax {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11px; font-weight: 600; fill: #64748B; }}
      .ax-sm {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10px; font-weight: 600; fill: #64748B; }}
      .ax-title {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 12px; font-weight: 700; fill: #334155; }}
      .pt-lbl {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11px; font-weight: 700; }}
      .delta-lbl {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11px; font-weight: 700; }}
      .suite-lbl {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11.5px; font-weight: 700; fill: #1E293B; }}
      .suite-sub {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10px; font-weight: 500; fill: #64748B; }}
      .bar-v {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 10px; font-weight: 700; }}
      .leg {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Arial, sans-serif; font-size: 11px; font-weight: 600; fill: #334155; }}
    </style>
    <marker id="arr-g" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#0F766E"/>
    </marker>
  </defs>

  <rect class="bg" x="0" y="0" width="{W}" height="{H}" rx="16"/>
  <rect x="0.75" y="0.75" width="{W-1.5}" height="{H-1.5}" rx="16" fill="none" stroke="#E2E8F0" stroke-width="1.5"/>

  <!-- Left Card: Pareto -->
  <rect class="card" x="18" y="18" width="556" height="476"/>
  <text class="h1" x="36" y="46">A. Accuracy vs. First-Audio Latency (779-Item Suite)</text>
  <text class="h2" x="36" y="65">fishaudio/realtime1-mini-thinker · upper-left is better (↖ faster &amp; more accurate)</text>

  {"".join(grid_l)}
  <line x1="{lx0}" y1="{ly0}" x2="{lx0}" y2="{ly0+lh}" stroke="#334155" stroke-width="1.4"/>
  <line x1="{lx0}" y1="{ly0+lh}" x2="{lx0+lw}" y2="{ly0+lh}" stroke="#334155" stroke-width="1.4"/>
  {"".join(pts_svg)}

  <text class="ax-title" x="{lx0 + lw/2:.1f}" y="{ly0+lh+38}" text-anchor="middle">First-Audio Latency p50 (seconds, lower is better ↓)</text>
  <text class="ax-title" x="30" y="{ly0 + lh/2:.1f}" text-anchor="middle" transform="rotate(-90 30 {ly0 + lh/2:.1f})">779-Item Weighted Accuracy (%, higher is better ↑)</text>

  <g transform="translate(88, 480)">
    <rect x="0" y="-5" width="9" height="9" rx="1.5" fill="#FFF" stroke="#475569" stroke-width="2"/>
    <text class="leg" x="14" y="4">Native</text>
    <circle cx="80" cy="0" r="5" fill="#2563EB"/>
    <text class="leg" x="90" y="4">Think-First · 240</text>
    <circle cx="212" cy="0" r="5" fill="#0D9488"/>
    <text class="leg" x="222" y="4">Think-First · 120</text>
    <polygon points="348,-5.5 353.5,0 348,5.5 342.5,0" fill="#7C3AED"/>
    <text class="leg" x="359" y="4">Speak-First (MPS v2+A2)</text>
  </g>

  <!-- Right Card: Per-Suite Grouped Speedup -->
  <rect class="card" x="588" y="18" width="574" height="476"/>
  <text class="h1" x="606" y="46">B. Per-Suite First-Audio p50 &amp; Accuracy Breakdown</text>
  <text class="h2" x="606" y="65">Up to 2.8× faster in Think-First and 6.7× faster in Speak-First on long reasoning</text>

  <g transform="translate(606, 80)">
    <rect x="0" y="0" width="12" height="9" rx="2.5" fill="#94A3B8"/>
    <text class="leg" x="17" y="8">Native</text>
    <rect x="74" y="0" width="12" height="9" rx="2.5" fill="#2563EB"/>
    <text class="leg" x="91" y="8">Think-First · 240</text>
    <rect x="206" y="0" width="12" height="9" rx="2.5" fill="#0D9488"/>
    <text class="leg" x="223" y="8">Think-First · 120</text>
    <rect x="338" y="0" width="12" height="9" rx="2.5" fill="#7C3AED"/>
    <text class="leg" x="355" y="8">Speak-First · 120</text>
  </g>

  {"".join(bars_svg)}
  <text class="ax-title" x="{rx0 + rw/2:.1f}" y="{ry0+rh+36}" text-anchor="middle">Per-Suite First-Audio Latency p50 (seconds, with speedup vs. Native &amp; suite Acc)</text>
</svg>"""


def main() -> None:
    if len(sys.argv) != 4:
        raise SystemExit(f"Usage: {sys.argv[0]} <rt1_locked_summary.json> <rt1_native_ttfa.json> <out_dir>")
    rt1_sum = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    nat_ttfa = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))["rt1"]
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        extract_mode_row(rt1_sum, nat_ttfa, "native", "Native (Think-Then-Speak)", "Ref"),
        extract_mode_row(rt1_sum, nat_ttfa, "dual_240", "Think-First · 240", "Recommended", highlight=True),
        extract_mode_row(rt1_sum, nat_ttfa, "dual_120", "Think-First · 120", "Low-Lat"),
        extract_mode_row(rt1_sum, nat_ttfa, "spkfirst_240", "Speak-First · 240", "MPS v2+A2"),
        extract_mode_row(rt1_sum, nat_ttfa, "spkfirst_120", "Speak-First · 120", "Ultra-Low"),
    ]
    tbl = out_dir / "tws-benchmark-table.svg"
    ch = out_dir / "tws-latency-accuracy.svg"
    tbl.write_text(build_table_svg(rows), encoding="utf-8")
    ch.write_text(build_charts_svg(rows), encoding="utf-8")
    print("WROTE:", tbl, ch)


if __name__ == "__main__":
    main()
