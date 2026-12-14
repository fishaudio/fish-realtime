"""RESULTS.md and figures/ must stay in step with the published tables."""

from pathlib import Path

from fish_realtime_interaction_eval.charts import render
from fish_realtime_interaction_eval.report import tables

ROOT = Path(__file__).resolve().parents[1]


def test_results_doc_matches_report():
    doc = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    assert tables([])["markdown"] in doc


def test_committed_charts_match_render():
    figures = ROOT / "figures"
    rendered = render()
    assert sorted(p.name for p in figures.glob("*.svg")) == sorted(rendered)
    for name, svg in rendered.items():
        assert (figures / name).read_text(encoding="utf-8") == svg, f"re-run: python -m fish_realtime_interaction_eval.charts figures ({name})"


def test_results_doc_shows_every_chart():
    doc = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    for name in render():
        assert f"](figures/{name})" in doc
