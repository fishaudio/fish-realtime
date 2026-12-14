"""Cekura Track 1 glue: score extraction from the harness report, data-directory discovery, resume check and the
adapter patch's scope. No harness run, no network."""

from __future__ import annotations

import json
import re

import pytest

from fish_realtime_interaction_eval.cekura import PATCH
from fish_realtime_interaction_eval.cekura.run import KEY_ENV, _finished, dataset_dir, end_of_turn_ids
from fish_realtime_interaction_eval.cekura.score import score_cekura, t1_scores

REPORT = {
    "conversations_scored": 24,
    "headline_block": "all",
    "blocks": {"all": {"scorecard": {
        "pause_handling": {"value": 0.5238095238095238, "n": 84, "ci95": {"lo": 0.39, "hi": 0.65}},
        "turn_taking": {"value": 0.9895833333333334, "n": 96, "ci95": {"lo": 0.96, "hi": 1.0},
                        "latency_ms": {"n": 95, "p50": {"value": 1030.9999999999989, "ci95": {"lo": 828.0, "hi": 1118.0}},
                                       "p90": {"value": 1475.6000000000004}}},
        "overall": {"value": 0.7566964285714286, "ci95": {"lo": 0.69, "hi": 0.82}}}}},
}


def test_t1_scores_fields_and_values():
    t1 = t1_scores(REPORT)
    assert list(t1) == ["n_conv", "pause", "pause_ci", "pause_n", "turn", "turn_ci", "turn_n", "lat_p50", "lat_p50_ci",
                        "lat_p90", "lat_n", "overall", "overall_ci"]
    assert t1["pause"] == 0.5238095238095238 and t1["lat_p50"] == 1030.9999999999989  # unrounded
    assert t1["pause_ci"] == [0.39, 0.65] and t1["lat_n"] == 95 and t1["n_conv"] == 24


def test_score_cekura_writes_t1_only(tmp_path):
    t1 = tmp_path / "cekura" / "t1"
    t1.mkdir(parents=True)
    (t1 / "report.json").write_text(json.dumps(REPORT))
    (t1 / "run.json").write_text(json.dumps({"failures": []}))
    score_cekura({}, tmp_path)
    assert list(json.loads((tmp_path / "cekura" / "scores.json").read_text())) == ["t1"]
    assert score_cekura({}, tmp_path / "missing") is None


def test_dataset_discovery_and_resume(tmp_path):
    ds = tmp_path / "cekura" / "public"
    ds.mkdir(parents=True)
    (ds / "manifest.json").write_text("{}")
    (ds / "calls_by_test.json").write_text(json.dumps({"end_of_turn": {"conversation_ids": ["8011", "8012"]}}))
    assert dataset_dir(tmp_path / "cekura") == ds and dataset_dir(ds) == ds
    assert end_of_turn_ids(ds) == ["8011", "8012"]
    with pytest.raises(SystemExit):
        dataset_dir(tmp_path / "nothing")
    out = tmp_path / "t1"
    out.mkdir()
    (out / "run.json").write_text(json.dumps({"ids": ["8011"], "failures": []}))
    assert not _finished(out, ["8011"])  # no report yet
    (out / "report.json").write_text("{}")
    assert _finished(out, ["8011"]) and not _finished(out, ["8011", "8012"])


def test_patch_scope():
    text = PATCH.read_text()
    files = re.findall(r"^diff --git a/(\S+) ", text, flags=re.M)
    assert files == ["service/adapters/fish_local.py", "service/adapters/fish_online.py", "service/registry.py",
                     "turn-taking-bench/src/turn_taking_bench/s2s/__init__.py"]
    added = "\n".join(line for line in text.splitlines() if line.startswith("+"))
    registered = sorted(re.findall(r'^\+\s+"([a-z0-9-]+)": ProviderEntry\(', text, flags=re.M))
    assert registered == ["fish-local", "fish-online"] == sorted(KEY_ENV)
    assert sorted(re.findall(r'^\+\s+"([a-z0-9-]+)",$', text, flags=re.M)) == ["fish-local", "fish-online"]
    assert not re.search("[\\u4e00-\\u9fff]", text)  # English only
    assert "ProviderEntry(" in added
    removed = [line for line in text.splitlines() if line.startswith("-") and not line.startswith("---")]
    assert not removed  # the patch only adds


def test_fish_local_adapter():
    """fish-local is fish-online with the URL taken from FISH_OPEN_URL; registered under the key run.py hands over."""
    text = PATCH.read_text()
    assert "+class FishLocalAdapter(FishOnlineAdapter):" in text
    assert '+            raise AdapterError("fish-local: set FISH_OPEN_URL' in text
    assert '+        url = os.environ.get("FISH_OPEN_URL", "").strip()' in text
    entry = re.search(r'^\+    "fish-local": ProviderEntry\((.*?)^\+    \),', text, flags=re.M | re.S).group(1)
    assert "adapter=FishLocalAdapter" in entry and f'credential_env="{KEY_ENV["fish-local"]}"' in entry
    assert "+from service.adapters.fish_local import FishLocalAdapter" in text
