"""The report decides what is printed: rounding, the quoted ATD row, and which rows share a table and a group."""

import json
from pathlib import Path

import yaml

from fish_realtime_interaction_eval.config import load_model_config
from fish_realtime_interaction_eval.report import ATD_REPORTED, collect, rnd, tables

CONFIGS = Path(__file__).resolve().parent.parent / "configs"


def test_round_half_up():
    assert rnd(0.055, 2) == "0.06"  # float 0.055 is 0.0549999..., Python's format gives 0.05
    assert rnd(82.5, 0) == "83"
    assert rnd(0.0625, 3) == "0.063"
    assert rnd(1.0, 3) == "1.000"


def test_configs_load():
    for path in CONFIGS.glob("*.yaml"):
        config = load_model_config(path)
        if config["group"] == "offline":
            assert "cekura" not in config["benches"], path
        if config["group"] == "api":
            assert config["part"] == "B", path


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


def test_parts_and_groups_stay_apart(tmp_path):
    api = {"name": "Some API", "part": "B", "group": "api", "weights": "commercial",
           "benches": ["fdb_v1_0", "fdb_v1_5", "cekura"]}
    off = {"name": "Some Open Model", "part": "A", "group": "offline", "weights": "open",
           "benches": ["fdb_v1_0", "fdb_v1_5"]}
    ck = {"pause": 0.5, "turn": 1.0, "overall": 0.75, "lat_p50": 1000.0}
    _setting(tmp_path, "some_api", api, _fake_scores(0.5), ck)
    _setting(tmp_path, "some_open", off, _fake_scores(0.25))
    built = tables(collect(tmp_path))["json"]
    a1 = built["Table A1. Full-Duplex-Bench v1.0"]
    b1 = built["Table B1. Full-Duplex-Bench v1.0"]
    assert [r["model"] for r in a1] == ["Fish Audio ATD (320 ms) cascadeᴼ", "Some Open Modelᴼ"]
    assert a1[0]["source"] == "ATD report" and a1[0]["group"] == "self_hosted"
    assert a1[1]["group"] == "offline"
    assert [r["model"] for r in b1] == ["Some APIᶜ"]
    a3 = built["Table A3. Cekura turn-taking-bench, public end-of-turn set, quiet condition"]
    assert [r["cells"] for r in a3] == [ATD_REPORTED["cekura"]]  # offline models have no Cekura row
    b3 = built["Table B3. Cekura turn-taking-bench, public end-of-turn set, quiet condition"]
    assert b3[0]["cells"] == ["50.0", "100.0", "75.0", "1000"]


def test_atd_latency_two_decimals(tmp_path):
    a1 = tables(collect(tmp_path))["json"]["Table A1. Full-Duplex-Bench v1.0"]
    assert a1[0]["cells"][6] == "1.13" and a1[0]["cells"][8] == "0.94"


def test_missing_subset_prints_dash_and_failures_are_noted(tmp_path):
    api = {"name": "Some API", "part": "B", "group": "api", "weights": "commercial", "benches": ["fdb_v1_0", "fdb_v1_5"]}
    scores = _fake_scores(0.5)
    del scores["v1_0"]["candor_pause_handling"]  # e.g. FDB_SKIP_CANDOR=1
    scores["v1_5"]["talking_to_other"].update(n=100, judged=99, failed_infer=1)
    _setting(tmp_path, "some_api", api, scores)
    built = tables(collect(tmp_path))
    b1 = built["json"]["Table B1. Full-Duplex-Bench v1.0"]
    assert b1[0]["cells"][1] == "—" and b1[0]["cells"][0] == "0.500"
    assert "Some API, FDB v1.5 talking to other: 1 failed API call left out (99 of 100 judged)." in built["markdown"]


def test_only_v1_5_scored(tmp_path):
    api = {"name": "Some API", "part": "B", "group": "api", "weights": "commercial", "benches": ["fdb_v1_0", "fdb_v1_5"]}
    scores = _fake_scores(0.5)
    scores["v1_0"] = {}
    _setting(tmp_path, "some_api", api, scores)
    built = tables(collect(tmp_path))["json"]
    assert built["Table B1. Full-Duplex-Bench v1.0"] == []
    assert len(built["Table B2. Full-Duplex-Bench v1.5 (overlap handling)"]) == 1
