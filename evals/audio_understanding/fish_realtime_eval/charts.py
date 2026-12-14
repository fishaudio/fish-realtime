"""Bar charts of the published tables (``figures/`` in RESULTS.md), drawn from the constants in ``report.py``.

Usage: ``python -m fish_realtime_eval.charts figures``. One panel per benchmark, models as rows sorted by score,
grey bars with Fish in green. The output is deterministic; ``tests/test_core.py`` checks the committed files.
"""

from __future__ import annotations

import hashlib
import re
import sys
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fish_realtime_eval.benches import LABELS
from fish_realtime_eval.report import (C, DUPLEX, DUPLEX_COLUMNS, FISH_OFFLINE, O, OFFLINE_COLUMNS, OURS_OFFLINE,
                                       REPORTED)

FISH, GREY = "#008a17", "#7a8699"
TEXT, MUTED, GRID, AXIS = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#b3b3b3"
FONT = 'font-family="Helvetica, Arial, Liberation Sans, sans-serif"'
W, MARGIN, GAP, COLS = 1240, 40, 40, 2
ROW_H, BAR_H, VALUE_W = 22, 14, 92
SUPER = {"ˢ": "s", O: "O", C: "C"}  # drawn as raised small letters: viewers' fonts may lack the modifier letters

# A row: (label, weights mark, marked as our run, cell text per column, is Fish)
Row = Tuple[str, str, bool, List[str], bool]


def _rich(text: str, size: int) -> str:
    """Text with the modifier letters raised as small letters, XML-escaped."""
    out, shift = [], 0
    for part in re.split(f"([{''.join(SUPER)}])", text):
        if part in SUPER:
            out.append(f'<tspan dy="{-size * 0.4:.1f}" font-size="{size * 0.7:.1f}">{SUPER[part]}</tspan>')
            shift = size * 0.4
        elif part:
            out.append(f'<tspan dy="{shift:.1f}">{escape(part)}</tspan>' if shift else escape(part))
            shift = 0
    return "".join(out)


def _width(text: str, size: int) -> float:
    return sum(size * (0.35 if ch in SUPER else 0.6) for ch in text)


def _value(cell: str) -> Optional[float]:
    match = re.match(r"\d+(?:\.\d+)?", cell)
    return float(match.group()) if match else None


def _shown(cell: str) -> str:
    """The cell as printed beside its bar: the mean without its interval, "–" spelled out."""
    return "not reported" if _value(cell) is None else re.sub(r" \[.*\]$", "", cell)


def _bar(x0: float, y: float, length: float, color: str) -> str:
    """A horizontal bar anchored square on the zero line, with a 4px rounded data end."""
    r = min(4, BAR_H / 2, length / 2)
    right = x0 + length
    return (f'<path d="M{x0:.1f},{y:.1f} L{right - r:.1f},{y:.1f} Q{right:.1f},{y:.1f} {right:.1f},{y + r:.1f} '
            f'L{right:.1f},{y + BAR_H - r:.1f} Q{right:.1f},{y + BAR_H:.1f} {right - r:.1f},{y + BAR_H:.1f} '
            f'L{x0:.1f},{y + BAR_H:.1f} Z" fill="{color}"/>')


def _label(row: Row) -> str:
    name, weights, ours, _, _ = row
    return f"{name}{weights}{' †' if ours else ''}"


def chart(title: str, subtitle: str, columns: List[str], groups: List[Tuple[Optional[str], List[Row]]],
          notes: List[str]) -> str:
    """Small multiples: one panel per benchmark; within each group, rows sorted by score."""
    panel_w = (W - 2 * MARGIN - GAP * (COLS - 1)) / COLS
    label_w = max(_width(_label(r), 12) for _, rows in groups for r in rows) + 12
    bar_max = panel_w - label_w - VALUE_W
    n_rows = sum(len(rows) for _, rows in groups) + sum(1 for name, _ in groups if name)
    panel_h = 30 + ROW_H * n_rows + 24
    top = 96
    panel_rows = -(-len(columns) // COLS)
    height = top + panel_rows * (panel_h + 26) + 20 * len(notes) + 10
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}">',
           f'<rect x="0" y="0" width="{W}" height="{height}" fill="#ffffff"/>',
           f'<text x="{MARGIN}" y="34" font-size="22" font-weight="bold" fill="{TEXT}" {FONT}>{escape(title)}</text>',
           f'<text x="{MARGIN}" y="60" font-size="14" fill="{MUTED}" {FONT}>{escape(subtitle)}</text>']
    for k, bench in enumerate(columns):
        px = MARGIN + (k % COLS) * (panel_w + GAP)
        py = top + (k // COLS) * (panel_h + 26)
        x0 = px + label_w
        out.append(f'<text x="{px}" y="{py + 16}" font-size="15" font-weight="bold" fill="{TEXT}" {FONT}>'
                   f'{escape(LABELS[bench])}</text>')
        y_rows = py + 30
        y_axis = y_rows + ROW_H * n_rows
        for tick in (0, 25, 50, 75, 100):  # recessive grid
            x = x0 + bar_max * tick / 100
            out.append(f'<line x1="{x:.1f}" y1="{y_rows - 4}" x2="{x:.1f}" y2="{y_axis}" '
                       f'stroke="{AXIS if tick == 0 else GRID}" stroke-width="1"/>')
            out.append(f'<text x="{x:.1f}" y="{y_axis + 16}" font-size="11" fill="{MUTED}" text-anchor="middle" '
                       f'{FONT}>{tick}</text>')
        r = 0
        for gi, (name, rows) in enumerate(groups):
            if name:
                y = y_rows + r * ROW_H
                if gi:  # separator between groups
                    out.append(f'<line x1="{px}" y1="{y + 2}" x2="{x0 + bar_max:.1f}" y2="{y + 2}" stroke="{AXIS}" '
                               f'stroke-width="1"/>')
                out.append(f'<text x="{px}" y="{y + 16}" font-size="12" font-weight="bold" fill="{MUTED}" stroke="#ffffff" '
                           f'stroke-width="4" paint-order="stroke" {FONT}>{escape(name)}</text>')  # halo over the grid
                r += 1
            cells = [(row, row[3][k]) for row in rows]
            for row, cell in sorted(cells, key=lambda rc: (_value(rc[1]) is None, -(_value(rc[1]) or 0))):
                y = y_rows + r * ROW_H
                r += 1
                out.append(f'<text x="{x0 - 8:.1f}" y="{y + 15}" font-size="12" fill="{TEXT}" text-anchor="end" '
                           f'{FONT}>{_rich(_label(row), 12)}</text>')
                v = _value(cell)
                if v is None:
                    out.append(f'<text x="{x0 + 6:.1f}" y="{y + 15}" font-size="11" fill="{MUTED}" {FONT}>'
                               f'{_shown(cell)}</text>')
                    continue
                length = max(bar_max * v / 100, 1)
                out.append(_bar(x0, y + (ROW_H - BAR_H) / 2, length, FISH if row[4] else GREY))
                out.append(f'<text x="{x0 + length + 6:.1f}" y="{y + 15}" font-size="12" font-weight="bold" '
                           f'fill="{TEXT}" {FONT}>{_rich(_shown(cell), 12)}</text>')
    fy = top + panel_rows * (panel_h + 26) + 6
    for k, line in enumerate(notes):
        out.append(f'<text x="{MARGIN}" y="{fy + 20 * k}" font-size="12" fill="{MUTED}" {FONT}>{_rich(line, 12)}</text>')
    out.append("</svg>")
    return "\n".join(out) + "\n"


def offline_chart() -> str:
    fish: Row = (FISH_OFFLINE[0], FISH_OFFLINE[1], False, list(FISH_OFFLINE[2:-1]), True)
    groups = []
    for group, title in (("similar", "Open models of similar or smaller size"),
                         ("larger", "Larger or proprietary models")):
        rows: List[Row] = [fish] if group == "similar" else []
        rows += [(r[0], r[1], False, list(r[2:-1]), False) for r in REPORTED[group]]
        rows += [(r[0], r[1], True, list(r[2:]), False) for r in OURS_OFFLINE[group]]
        groups.append((title, rows))
    return chart(
        "Table 1. Offline audio understanding (whole clip in, text out)",
        "Score (%, higher is better). Within each size group, models are sorted by score; Fish in green.",
        OFFLINE_COLUMNS, groups,
        [f"{O} open weights, {C} commercial. † Our own run (one per model, same data, prompts and scorers); "
         "other rows are quoted from the technical report, Table 4 (no AudioMC or MMAU-Pro).",
         "* Third-party evaluation. ˢ Speech output, measured by Artificial Analysis; other BBA scores are text "
         "output. ‡ Far above every other model.",
         "Fish Audio Realtime1-Mini-Thinker: the open Thinker alone; its BBA is the production voice agent's speech "
         "output. AudioMC: same judge as every row; MMAU-Pro: our own single run.",
         "Full notes in RESULTS.md."])


def duplex_chart() -> str:
    rows: List[Row] = [(name, weights + (" (API)" if i == 0 else "") + (" (delegation)" if delegation else ""), False,
                        list(cells), i == 0)
                       for i, (name, weights, delegation, *cells) in enumerate(DUPLEX)]
    return chart(
        "Table 2. Full-duplex voice agents (audio streamed at real-time speed)",
        "Score (%, higher is better). Models are sorted by score; Fish in green. Every row is our own run with the "
        "same data, prompts and scorers.",
        DUPLEX_COLUMNS, [(None, rows)],
        [f"{O} open weights, {C} commercial. (delegation): the model's official delegation mode; the voice model "
         "hands hard questions to a backend LLM (DeepSeek V4.1 Flash).",
         "Fish Audio Realtime1-Mini (API): the hosted API with default settings, run on December 11-12, 2026; its turn "
         "detector ticked every 160 ms. Results for the open-weight Realtime1-Mini will be added later.",
         "MiniCPM-o 4.5, Sage-Interaction and Realtime-Venus-Audio take audio in 1-second units. Full notes in "
         "RESULTS.md."])


def render() -> Dict[str, str]:
    """{file name: svg}. Each name ends in a hash of its content, so a changed chart gets a new URL: GitHub serves
    repository images with a five-minute cache, and an unchanged URL would keep showing the old chart."""
    charts = (("table1", offline_chart()), ("table2", duplex_chart()))
    return {f"{stem}-{hashlib.sha256(svg.encode()).hexdigest()[:8]}.svg": svg for stem, svg in charts}


def main(argv=None) -> None:
    out = Path((argv or sys.argv[1:] or ["figures"])[0])
    out.mkdir(parents=True, exist_ok=True)
    charts = render()
    for old in out.glob("table[12]*.svg"):  # earlier versions; RESULTS.md must link the new names
        if old.name not in charts:
            old.unlink()
    for name, svg in charts.items():
        (out / name).write_text(svg)
        print(out / name)


if __name__ == "__main__":
    main()
