"""Bar charts of the published tables (``figures/`` in RESULTS.md), drawn from ``published_tables.json``.

Usage: ``python -m fish_realtime_interaction_eval.charts figures``. One figure per benchmark with every model of
both parts, and one panel per metric; in every panel all models are sorted best first. Fish Audio is green, every
other model grey. The output is deterministic; ``tests/test_results.py`` checks the committed files.
"""

from __future__ import annotations

import math
import re
import sys
from html import escape
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from fish_realtime_interaction_eval.report import published

FISH, GREY = "#008a17", "#7a8699"
TEXT, MUTED, GRID, AXIS = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#b3b3b3"
FONT = 'font-family="Helvetica, Arial, Liberation Sans, sans-serif"'
W, MARGIN, GAP, COLS = 1240, 40, 48, 2
PANEL_W = (W - 2 * MARGIN - GAP * (COLS - 1)) / COLS
ROW_H, BAR_H, VALUE_W = 22, 14, 58
QUOTED = "*"  # marks a row quoted from the ATD technical report
SUPER = {"ᴼ": "O", "ᶜ": "C"}  # drawn as raised small letters: viewers' fonts may lack the modifier letters

GROUP_SHORT = {
    "self_hosted": "Self-hosted server, audio streamed in real time (20 ms chunks)",
    "offline_frame": "Offline (official FDB protocol), 80 ms frames",
    "offline_unit": "Offline (official FDB protocol), 1-second units",
    "api": "Hosted API, audio streamed in real time (20 ms chunks)",
}
# Panel title per table column (the column header without its arrow when not listed).
METRIC = {
    "Pause TOR ↓ Synthetic": "Pause handling, synthetic: TOR",
    "Pause TOR ↓ Real (CANDOR)": "Pause handling, real (CANDOR): TOR",
    "Backchannel TOR ↓": "Backchannel: TOR",
    "Backchannel Freq (neutral)": "Backchannel: frequency",
    "Backchannel JSD ↓": "Backchannel: JSD",
    "Turn-taking TOR ↑": "Turn taking (CANDOR): TOR",
    "Turn-taking Lat. (s) ↓": "Turn taking: latency (s)",
    "Interruption TOR ↑": "User interruption: TOR",
    "Interruption Lat. (s) ↓": "User interruption: latency (s)",
    "Interruption Resp. ↑": "User interruption: respond",
    "Interruption Res. ↓": "User interruption: resume",
    "Backchannel Resp. ↓": "User backchannel: respond",
    "Backchannel Res. ↑": "User backchannel: resume",
    "Third-person Resp. ↓": "Talking to someone else: respond",
    "Third-person Res. ↑": "Talking to someone else: resume",
    "Background Resp. ↓": "Background speech: respond",
    "Background Res. ↑": "Background speech: resume",
    "Pause handling (%) ↑": "Pause handling (%)",
    "Turn taking (%) ↑": "Turn taking (%)",
    "Overall (%) ↑": "Overall (%)",
    "Latency p50 (ms) ↓": "Reply latency, median (ms)",
}
BENCH_NOTE = {
    "fdb_v1_0": "TOR: take-over rate, the share of samples in which the model takes the turn. Latencies in seconds.",
    "fdb_v1_5": "Share of samples the official judge (gpt-4o-2024-08-06) labels as respond or resume.",
    "cekura": "Public end-of-turn set, quiet condition, official TurnBench scorer. Overall: mean of pause handling and "
              "turn taking. Latency: median reply onset in ms.",
}
GROUP_ORDER = ["api", "self_hosted", "offline_frame", "offline_unit"]
BENCH_TITLE = {"fdb_v1_0": "Full-Duplex-Bench v1.0", "fdb_v1_5": "Full-Duplex-Bench v1.5 (overlap handling)",
               "cekura": "Cekura turn-taking-bench, public end-of-turn set, quiet condition"}
FISH_NOTE = ("Fish Audio appears twice, as two different systems: Fish Audio Realtime1-Mini (API; hosted, 160 ms turn "
             "detection) and Fish Audio Realtime1-Mini-ATD (open weights, 320 ms turn detection).")
QUOTED_NOTE = ("* Quoted from the Fish Audio ATD technical report (our serving stack, not part of this package); every "
               "other row is our own run.")
LATER_NOTE = "Our own results for the open-weight Realtime1-Mini, run with this package, will be added later."
RUN_NOTES = {
    "api": "Hosted APIs: each vendor's public WebSocket, audio in 20 ms chunks in real time; latencies include network "
           "round trips from a client in the US.",
    "self_hosted": "Self-hosted servers: audio in 20 ms chunks in real time, client on the same machine.",
    "offline": "Offline: the whole input file goes through the model (official FDB protocol for open models).",
}

# One row as drawn: (label, value or None, cell text, is Fish)
Bar = Tuple[str, Optional[float], str, bool]


def _rich(text: str, size: float) -> str:
    """Text with the modifier letters raised as small letters, XML-escaped."""
    out, shift = [], 0.0
    for part in re.split(f"([{''.join(SUPER)}])", text):
        if part in SUPER:
            out.append(f'<tspan dy="{-size * 0.4:.1f}" font-size="{size * 0.7:.1f}">{SUPER[part]}</tspan>')
            shift = size * 0.4
        elif part:
            out.append(f'<tspan dy="{shift:.1f}">{escape(part)}</tspan>' if shift else escape(part))
            shift = 0.0
    return "".join(out)


def _width(text: str, size: float) -> float:
    return sum(size * (0.42 if ch in SUPER else 0.6) for ch in text)


def _value(cell: str) -> Optional[float]:
    match = re.match(r"-?\d+(?:\.\d+)?$", cell.strip())
    return float(match.group()) if match else None


def _neutral(column: str) -> bool:
    """A metric with no better direction (backchannel frequency); its panel is sorted high to low."""
    return "(neutral)" in column


def _direction(column: str) -> int:
    """+1 when higher is better, -1 when lower is better."""
    return 1 if "↑" in column or _neutral(column) else -1


def _axis_max(column: str, values: List[float]) -> float:
    """Rates share one 0-1 scale (100 for percentages); frequencies and latencies get a round maximum."""
    if "(%)" in column:
        return 100.0
    if not any(k in column for k in ("(s)", "(ms)", "Freq")):
        return 1.0
    top = max(values + [0.0]) or 1.0
    step = 10 ** math.floor(math.log10(top))
    for m in (1, 2, 2.5, 5, 10):
        if m * step >= top:
            return m * step
    return 10 * step


def _ticks(top: float) -> List[float]:
    """0 to ``top`` in 4 or 5 steps, whichever step is rounder (fewer significant digits; 4 on a tie)."""
    def digits(step: float) -> int:
        return len(f"{step:.6g}".replace(".", "").replace("-", "").strip("0"))
    n = min((4, 5), key=lambda k: (digits(top / k), k))
    return [top * k / n for k in range(n + 1)]


def _tick(t: float) -> str:
    return f"{t:.6g}"


def _bar(x0: float, y: float, length: float, color: str) -> str:
    """A horizontal bar square on the zero line, with a 4px rounded data end."""
    r = min(4.0, BAR_H / 2, length / 2)
    right = x0 + length
    return (f'<path d="M{x0:.1f},{y:.1f} L{right - r:.1f},{y:.1f} Q{right:.1f},{y:.1f} {right:.1f},{y + r:.1f} '
            f'L{right:.1f},{y + BAR_H - r:.1f} Q{right:.1f},{y + BAR_H:.1f} {right - r:.1f},{y + BAR_H:.1f} '
            f'L{x0:.1f},{y + BAR_H:.1f} Z" fill="{color}"/>')


def _groups(table: dict, col: int, fish_rows: set) -> List[Tuple[Optional[str], List[Bar]]]:
    """Every model in one list, sorted best first on column ``col`` (missing values last; ties keep the order of
    GROUP_ORDER, then the table)."""
    sign = _direction(table["columns"][col + 1])
    bars: List[Bar] = []
    for g in GROUP_ORDER:
        for r in (r for r in table["rows"] if r["group"] == g):
            label = r["model"] + (QUOTED if r["source"] == "ATD report" else "")
            cell = r["cells"][col]
            bars.append((label, _value(cell), cell, r["model"] in fish_rows))
    bars.sort(key=lambda b: (b[1] is None, -sign * (b[1] or 0.0)))
    return [(None, bars)] if bars else []


def _panel(px: float, py: float, label_w: float, column: str,
           groups: List[Tuple[Optional[str], List[Bar]]]) -> Tuple[List[str], float]:
    title = METRIC.get(column, column.replace(" ↑", "").replace(" ↓", ""))
    if _neutral(column):
        better = "neutral: neither direction is better; sorted high to low"
    else:
        better = ("↑ higher is better" if _direction(column) > 0 else "↓ lower is better")
    out = [f'<text x="{px:.1f}" y="{py + 16:.1f}" font-size="15" font-weight="bold" fill="{TEXT}" {FONT}>'
           f'{escape(title)}</text>',
           f'<text x="{px:.1f}" y="{py + 34:.1f}" font-size="12" fill="{MUTED}" {FONT}>{escape(better)}</text>']
    x0 = px + label_w
    bar_w = PANEL_W - label_w - VALUE_W
    values = [b[1] for _, bars in groups for b in bars if b[1] is not None]
    top = _axis_max(column, values)
    y = py + 46
    rows, blocks = [], []  # blocks: (top, bottom) of each group's model rows; grid lines stay inside them
    for g, bars in groups:
        if g is not None:
            rows.append(f'<text x="{px:.1f}" y="{y + 15:.1f}" font-size="12" font-weight="bold" fill="{MUTED}" '
                        f'{FONT}>{escape(GROUP_SHORT.get(g, g))}</text>')
            y += ROW_H
        blocks.append((y, y + ROW_H * len(bars)))
        for label, value, cell, fish in bars:
            weight = ' font-weight="bold"' if fish else ""
            rows.append(f'<text x="{x0 - 8:.1f}" y="{y + 15:.1f}" font-size="12"{weight} fill="{TEXT}" '
                        f'text-anchor="end" {FONT}>{_rich(label, 12)}</text>')
            if value is None:
                rows.append(f'<text x="{x0 + 6:.1f}" y="{y + 15:.1f}" font-size="11" fill="{MUTED}" {FONT}>'
                            f'{escape(cell)}</text>')
            else:
                length = bar_w * max(0.0, min(value, top)) / top
                if length > 0.5:
                    rows.append(_bar(x0, y + (ROW_H - BAR_H) / 2, length, FISH if fish else GREY))
                rows.append(f'<text x="{x0 + length + 6:.1f}" y="{y + 15:.1f}" font-size="12"{weight} fill="{TEXT}" '
                            f'{FONT}>{escape(cell)}</text>')
            y += ROW_H
    y_last = y
    grid = []
    for t in _ticks(top):
        x = x0 + bar_w * t / top
        for b0, b1 in blocks:
            grid.append(f'<line x1="{x:.1f}" y1="{b0:.1f}" x2="{x:.1f}" y2="{b1:.1f}" '
                        f'stroke="{AXIS if t == 0 else GRID}" stroke-width="1"/>')
        grid.append(f'<text x="{x:.1f}" y="{y_last + 16:.1f}" font-size="11" fill="{MUTED}" text-anchor="middle" '
                    f'{FONT}>{_tick(t)}</text>')
    return out + grid + rows, y_last + 22 - py


def chart(table: dict, fish_rows: set, label_w: float) -> str:
    """``table``: one benchmark with the rows of both parts (``bench``, ``title``, ``columns``, ``rows``)."""
    columns = table["columns"][1:-1]  # without Model and Source
    panels = [(c, _groups(table, i, fish_rows)) for i, c in enumerate(columns)]
    body, y = [], 104.0
    for i in range(0, len(panels), COLS):
        heights = []
        for j, (column, groups) in enumerate(panels[i:i + COLS]):
            parts, h = _panel(MARGIN + j * (PANEL_W + GAP), y, label_w, column, groups)
            body += parts
            heights.append(h)
        y += max(heights) + 24
    present = {r["group"].split("_")[0] if r["group"].startswith("offline") else r["group"] for r in table["rows"]}
    notes = [FISH_NOTE]
    if any(r["source"] == "ATD report" for r in table["rows"]):
        notes += [QUOTED_NOTE, LATER_NOTE]
    notes += [RUN_NOTES[k] for k in ("api", "self_hosted", "offline") if k in present]
    if any("(s)" in c or "(ms)" in c for c in columns) and len(present) > 1:
        notes.append("Latencies depend on how a model is run (hosted APIs include network round trips), so compare "
                     "them with care across these setups.")
    notes += [BENCH_NOTE[table["bench"]], "ᴼ open weights; ᶜ commercial / proprietary."]
    height = int(y + 20 * len(notes) + 12)
    head = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {height}" width="{W}" height="{height}">',
            f'<rect x="0" y="0" width="{W}" height="{height}" fill="#ffffff"/>',
            f'<text x="{MARGIN}" y="36" font-size="22" font-weight="bold" fill="{TEXT}" {FONT}>'
            f'{escape(table["title"])}</text>',
            f'<text x="{MARGIN}" y="60" font-size="14" fill="{MUTED}" {FONT}>'
            f'{escape("All models in one chart (" + table["tables"] + " of the published tables)")}</text>']
    legend_y = 80
    head += [f'<rect x="{MARGIN}" y="{legend_y}" width="14" height="12" rx="3" fill="{FISH}"/>',
             f'<text x="{MARGIN + 20}" y="{legend_y + 11}" font-size="13" fill="{TEXT}" {FONT}>Fish Audio</text>',
             f'<rect x="{MARGIN + 110}" y="{legend_y}" width="14" height="12" rx="3" fill="{GREY}"/>',
             f'<text x="{MARGIN + 130}" y="{legend_y + 11}" font-size="13" fill="{TEXT}" {FONT}>Other models</text>',
             f'<text x="{MARGIN + 250}" y="{legend_y + 11}" font-size="13" fill="{MUTED}" {FONT}>'
             f'Rows are sorted best first (neutral metrics: high to low).'
             f'</text>']
    foot = [f'<text x="{MARGIN}" y="{y + 20 * k + 8:.0f}" font-size="12" fill="{MUTED}" {FONT}>{_rich(line, 12)}</text>'
            for k, line in enumerate(notes)]
    return "\n".join(head + body + foot + ["</svg>"]) + "\n"


def file_name(bench: str) -> str:
    return f"{bench}.svg"


def combined() -> List[Tuple[dict, set]]:
    """Per benchmark, in the order of the tables: one table with the rows of every part, and the Fish rows."""
    pub = published()
    benches: Dict[str, dict] = {}
    fish_rows = {part["fish_row"] for part in pub["parts"]}
    for part in pub["parts"]:
        for t in part["tables"]:
            b = benches.setdefault(t["bench"], {"bench": t["bench"], "title": BENCH_TITLE[t["bench"]],
                                                "columns": t["columns"], "rows": [], "names": []})
            assert b["columns"] == t["columns"], t["title"]
            b["rows"] += t["rows"]
            b["names"].append(t["title"].split(".")[0].replace("Table ", ""))
    out = []
    for b in benches.values():
        b["tables"] = "Tables " + " and ".join(b.pop("names"))
        out.append((b, fish_rows))
    return out


def render() -> Dict[str, str]:
    tables = combined()
    labels = [r["model"] + QUOTED for t, _ in tables for r in t["rows"]]
    label_w = max(_width(label, 12) for label in labels) + 16
    return {file_name(t["bench"]): chart(t, fish, label_w) for t, fish in tables}


def main(argv=None) -> None:
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0] if args else "figures")
    out.mkdir(parents=True, exist_ok=True)
    for name, svg in render().items():
        (out / name).write_text(svg, encoding="utf-8")
        print(out / name)


if __name__ == "__main__":
    main()
