"""The report prints the published tables as published, and adds a row "(this package)" right after the Fish Audio
row of its part for every scored run under --out."""

import json
import logging
from pathlib import Path

import yaml

from fish_realtime_interaction_eval.config import load_model_config
from fish_realtime_interaction_eval.report import THIS_RUN, collect, published, rnd, tables

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
A1, A2, A3 = ("Table A1. Full-Duplex-Bench v1.0", "Table A2. Full-Duplex-Bench v1.5 (overlap handling)",
              "Table A3. Cekura turn-taking-bench, public end-of-turn set, quiet condition")
B1, B2, B3 = (t.replace("Table A", "Table B") for t in (A1, A2, A3))
ATD, API = "Fish Audio Realtime1-Mini-ATDᴼ", "Fish Audio Realtime1-Miniᶜ (API)"


def test_round_half_up():
    assert rnd(0.055, 2) == "0.06"  # float 0.055 is 0.0549999..., Python's format gives 0.05
    assert rnd(82.5, 0) == "83"
    assert rnd(0.0625, 3) == "0.063"
    assert rnd(1.0, 3) == "1.000"


def test_published_tables_load():
    pub = published()
    assert [p["part"] for p in pub["parts"]] == ["A", "B"]
    titles = [t["title"] for p in pub["parts"] for t in p["tables"]]
    assert titles == [A1, A2, A3, B1, B2, B3]
    counts = [len(t["rows"]) for p in pub["parts"] for t in p["tables"]]
    assert counts == [11, 11, 2, 4, 4, 4]
    for part in pub["parts"]:
        for t in part["tables"]:
            assert sum(r["model"] == part["fish_row"] for r in t["rows"]) == 1, t["title"]
            assert all(len(r["cells"]) == len(t["columns"]) - 2 for r in t["rows"])
            assert all(r["group"] in part["groups"] for r in t["rows"])
    a1 = pub["parts"][0]["tables"][0]["rows"][0]
    assert (a1["model"], a1["source"], a1["cells"][6], a1["cells"][8]) == (ATD, "ATD report", "1.13", "0.94")


def test_without_results_the_published_tables_print_unchanged(tmp_path):
    built = tables(collect(tmp_path))
    pub = published()
    assert built["markdown"].split("\n", 1)[0] == pub["legend"]
    assert "(this package)" not in built["markdown"] and THIS_RUN not in built["markdown"]
    for part in pub["parts"]:
        for t in part["tables"]:
            assert built["json"][t["title"]] == [{k: r[k] for k in ("group", "model", "cells", "source")}
                                                 for r in t["rows"]]
    assert tables(collect(None)) == built  # report without --out


def _fake_scores(v):
    v10 = {s: {"tor": v, "bc_tor": v, "freq": v, "jsd": v, "latency": v}
           for s in ["synthetic_pause_handling", "candor_pause_handling", "icc_backchannel", "candor_turn_taking",
                     "synthetic_user_interruption"]}
    v15 = {s: {"behaviour": {"C_RESPOND": v, "C_RESUME": v}}
           for s in ["user_interruption", "user_backchannel", "talking_to_other", "background_speech"]}
    return {"v1_0": v10, "v1_5": v15}


def _setting(out: Path, name: str, config: dict, fdb=None, cekura=None):
    d = out / name
    d.mkdir(parents=True)
    (d / "config.yaml").write_text(yaml.safe_dump(config))
    if fdb is not None:
        (d / "fdb").mkdir()
        (d / "fdb" / "scores.json").write_text(json.dumps(fdb))
    if cekura is not None:
        (d / "cekura").mkdir()
        (d / "cekura" / "scores.json").write_text(json.dumps({"t1": cekura}))


def _models(rows):
    return [r["model"] for r in rows]


def test_this_run_follows_the_fish_row_of_its_part(tmp_path):
    api = load_model_config(CONFIGS / "fish_realtime_api.yaml")
    open_ = load_model_config(CONFIGS / "fish_realtime1_mini_open.yaml")
    ck = {"pause": 0.5, "turn": 1.0, "overall": 0.75, "lat_p50": 1000.0}
    _setting(tmp_path, "fish_realtime_api", api, _fake_scores(0.5), ck)
    _setting(tmp_path, "fish_realtime1_mini_open", open_, _fake_scores(0.25), ck)
    built = tables(collect(tmp_path))
    js = built["json"]
    for title, anchor, mine, group in [(A1, ATD, open_, "self_hosted"), (A2, ATD, open_, "self_hosted"),
                                       (A3, ATD, open_, "self_hosted"), (B1, API, api, "api"),
                                       (B2, API, api, "api"), (B3, API, api, "api")]:
        rows = js[title]
        at = _models(rows).index(anchor) + 1
        row = rows[at]
        assert row["model"] == (anchor[:-1] + ", this package)" if anchor.endswith(")") else anchor + " (this package)"), title
        assert (row["source"], row["this_run"], row["group"]) == (THIS_RUN, True, group)
        assert sum(r.get("this_run", False) for r in rows) == 1  # the other part's run is not in this table
        published_rows = [r for r in rows if not r.get("this_run")]
        assert len(published_rows) == len(rows) - 1
    assert js[B1][1]["cells"][0] == "0.500" and js[A1][1]["cells"][0] == "0.250"
    assert _models(js[B3])[2:4] == [API, API[:-1] + ", this package)"]  # B3 is in score order; the run follows the API row
    assert js[B3][3]["cells"] == ["50.0", "100.0", "75.0", "1000"]
    assert "| Fish Audio Realtime1-Miniᶜ (API, this package) | 0.500 |" in built["markdown"]
    assert built["markdown"].split("\n", 1)[0].endswith("This run = scored with this package from the results under --out.")


def test_missing_subset_prints_dash_and_failures_are_noted(tmp_path):
    api = load_model_config(CONFIGS / "fish_realtime_api.yaml")
    scores = _fake_scores(0.5)
    del scores["v1_0"]["candor_pause_handling"]  # e.g. FDB_SKIP_CANDOR=1
    scores["v1_5"]["talking_to_other"].update(n=100, judged=99, failed_infer=1)
    _setting(tmp_path, "fish_realtime_api", api, scores)
    built = tables(collect(tmp_path))
    mine = [r for r in built["json"][B1] if r.get("this_run")]
    assert mine[0]["cells"][1] == "—" and mine[0]["cells"][0] == "0.500"
    assert not [r for r in built["json"][B3] if r.get("this_run")]  # no Cekura scores: no Cekura row
    assert ("Fish Audio Realtime1-Miniᶜ (API, this package), FDB v1.5 talking to other: 1 failed call left out "
            "(99 of 100 judged).") in built["markdown"]


def test_only_v1_5_scored(tmp_path):
    api = load_model_config(CONFIGS / "fish_realtime_api.yaml")
    scores = _fake_scores(0.5)
    scores["v1_0"] = {}
    _setting(tmp_path, "fish_realtime_api", api, scores)
    js = tables(collect(tmp_path))["json"]
    assert not [r for r in js[B1] if r.get("this_run")]
    assert len([r for r in js[B2] if r.get("this_run")]) == 1


def test_settings_of_other_configs_are_skipped(tmp_path, caplog):
    old = {"name": "Some API", "part": "B", "group": "api", "weights": "commercial", "benches": ["fdb_v1_0"]}
    _setting(tmp_path, "some_api", old, _fake_scores(0.5))
    with caplog.at_level(logging.WARNING):
        assert collect(tmp_path) == []
    assert "some_api skipped" in caplog.text
