"""What `run` sets up before any model sees audio: the run tree takes only the release's files, a resume stops when the
settings it would use changed, the open-weights config needs FISH_OPEN_URL, CANDOR is completed one subset at a time,
and a Cekura run holds a session slot only under a session cap (the hosted API). No network, no model."""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from fish_realtime_interaction_eval import cli
from fish_realtime_interaction_eval.data import prepare as P
from fish_realtime_interaction_eval.data import sources as SRC
from fish_realtime_interaction_eval.fdb import realtime

CONFIGS = Path(__file__).resolve().parent.parent / "configs"
RELEASE = ("input.wav", "pause.json", "transcription.json")  # synthetic_pause_handling/<id>/ in the checksum file


def test_run_tree_links_only_the_release_files(tmp_path):
    item = tmp_path / "data" / "v1_0" / "synthetic_pause_handling" / "1"
    item.mkdir(parents=True)
    for name in RELEASE + ("output.wav", "infer_meta.json", "output.json"):  # another model's results next to the input
        (item / name).write_text(name)
    (item.parent / "not_in_release").mkdir()
    roots = {"v1_0": tmp_path / "data" / "v1_0"}
    jobs = realtime.build_run_tree(tmp_path / "rt", roots, ["synthetic_pause_handling"], None)
    rt = tmp_path / "rt" / "fdb" / "v1_0" / "synthetic_pause_handling"
    assert os.listdir(rt) == ["1"]
    assert sorted(os.listdir(rt / "1")) == list(RELEASE) and all((rt / "1" / n).is_symlink() for n in RELEASE)
    assert jobs == [(rt / "1" / "input.wav", rt / "1" / "output.wav")]  # not taken as done


def _write_config(path: Path) -> None:
    path.write_text(yaml.safe_dump({
        "name": "M", "part": "B", "benches": ["fdb_v1_0"],
        "fdb": {"provider": "fish", "url": "${T_URL}", "model": "m", "api_key": "${T_KEY}",
                "in_rate": 24000, "out_rate": 24000}}))


def test_resume_stops_when_the_expanded_settings_changed(tmp_path, monkeypatch):
    config = tmp_path / "m.yaml"
    _write_config(config)
    monkeypatch.setattr("fish_realtime_interaction_eval.data.ensure_bench", lambda bench, data_dir: tmp_path / bench)
    runs = []
    monkeypatch.setattr(realtime, "run_fdb_realtime", lambda *a: runs.append(a))
    resolved = tmp_path / "out" / "m" / "config.resolved.json"

    def run():
        cli.main(["run", "--config", str(config), "--out", str(tmp_path / "out")])

    monkeypatch.setenv("T_URL", "ws://a")
    monkeypatch.setenv("T_KEY", "sk-first")
    run()
    saved = resolved.read_text()
    assert json.loads(saved)["fdb"]["url"] == "ws://a"
    assert "api_key" not in saved and "sk-first" not in saved
    monkeypatch.setenv("T_KEY", "sk-second")  # another key, same settings: resumes
    run()
    monkeypatch.setenv("T_URL", "ws://b")
    with pytest.raises(SystemExit, match=r"fdb\.url: 'ws://a' -> 'ws://b'"):
        run()
    assert len(runs) == 2 and resolved.read_text() == saved


def test_open_config_needs_fish_open_url(tmp_path, monkeypatch):
    config = CONFIGS / "fish_realtime1_mini_open.yaml"
    monkeypatch.setattr("fish_realtime_interaction_eval.data.ensure_bench", lambda bench, data_dir: tmp_path / bench)
    runs = []
    monkeypatch.setattr(realtime, "run_fdb_realtime", lambda *a: runs.append(a))
    monkeypatch.setattr("fish_realtime_interaction_eval.cekura.run.run_cekura", lambda *a: runs.append(a))
    monkeypatch.delenv("FISH_OPEN_URL", raising=False)
    monkeypatch.delenv("FISH_OPEN_MODEL", raising=False)
    args = ["run", "--config", str(config), "--out", str(tmp_path / "out")]
    with pytest.raises(SystemExit, match="FISH_OPEN_URL"):
        cli.main(args)
    assert not runs
    monkeypatch.setenv("FISH_OPEN_URL", "ws://127.0.0.1:9/v1/realtime")
    cli.main(args)
    resolved = json.loads((tmp_path / "out" / config.stem / "config.resolved.json").read_text())
    assert resolved["fdb"]["url"] == resolved["cekura"]["url"] == "ws://127.0.0.1:9/v1/realtime"
    assert resolved["fdb"]["model"] == resolved["cekura"]["model"] == "realtime1-mini"  # FISH_OPEN_MODEL's default
    assert "session_extra" not in resolved["fdb"]  # nothing extra is sent by default
    run = realtime.realtime_settings(runs[0][0])
    assert run["session_cap"] is None and run["active"] == [("nokey", "")]  # no cap, no key


def test_api_config_has_the_session_cap():
    from fish_realtime_interaction_eval.config import load_model_config

    api = load_model_config(CONFIGS / "fish_realtime_api.yaml")
    assert api["session_cap"] == 10 and api["part"] == "B" and api["cekura"]["provider"] == "fish-online"
    assert api["fdb"]["concurrency"] <= api["session_cap"]
    assert "session_cap" not in load_model_config(CONFIGS / "fish_realtime1_mini_open.yaml")


@pytest.fixture
def candor(tmp_path, monkeypatch):
    """fdb_v1_0 with the public part and only candor_pause_handling in place; download and checksums faked."""
    data = tmp_path / "data"
    kept = data / "fdb_v1_0" / "candor_pause_handling" / "1" / "input.wav"
    kept.parent.mkdir(parents=True)
    kept.write_text("there before")
    built = []

    def build(work, downloads):
        built.append(work)
        for s in SRC.CANDOR_SUBSETS:
            (work / s / "1").mkdir(parents=True)
            (work / s / "1" / "input.wav").write_text("downloaded")
        return {}

    monkeypatch.setattr(P, "build_candor", build)
    monkeypatch.setattr(P.checksums, "verify", lambda bench, root, deep=True, subsets=None, workers=8: None)
    monkeypatch.delenv("FDB_SKIP_CANDOR", raising=False)
    return SimpleNamespace(data=data, root=data / "fdb_v1_0", kept=kept, built=built)


def test_candor_adds_the_subset_an_interrupted_call_left_out(candor):
    P.ensure_bench("fdb_v1_0", candor.data)
    assert len(candor.built) == 1 and candor.kept.read_text() == "there before"
    assert (candor.root / "candor_turn_taking" / "1" / "input.wav").read_text() == "downloaded"
    assert sorted(p.name for p in candor.root.iterdir()) == sorted(SRC.CANDOR_SUBSETS)  # no staging copy left
    record = json.loads((candor.data / P.STATE_DIR / "fdb_v1_0.json").read_text())
    assert record["parts"]["candor"] == "sha256"
    P.ensure_bench("fdb_v1_0", candor.data)  # both there now: nothing to download
    assert len(candor.built) == 1


def test_candor_skip_with_one_subset_present(candor, monkeypatch):
    monkeypatch.setenv("FDB_SKIP_CANDOR", "1")
    P.ensure_bench("fdb_v1_0", candor.data)
    assert not candor.built and not (candor.root / "candor_turn_taking").exists()


def _cekura_harness(tmp_path, monkeypatch):
    """A fake Cekura dataset and harness; returns (dataset dir, [(free slots, harness env) per harness run])."""
    from fish_realtime_interaction_eval.cekura import run as R

    monkeypatch.setattr(realtime, "FISH_SLOT_DIR", str(tmp_path / "slots"))
    ds = tmp_path / "cekura"
    ds.mkdir()
    (ds / "manifest.json").write_text("{}")
    (ds / "calls_by_test.json").write_text(json.dumps({"end_of_turn": {"conversation_ids": ["8011"]}}))
    monkeypatch.setattr(R, "ensure_harness", lambda data_root: tmp_path)
    monkeypatch.setattr(R, "uv_binary", lambda: "uv")
    seen = []

    def harness(cmd, env=None, **kwargs):
        seen.append((free_slots(10), env))
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "report.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(R.subprocess, "run", harness)
    return ds, seen


def free_slots(n: int) -> int:
    slots = realtime.SessionSlots(n, realtime.FISH_SLOT_DIR)
    fds = []
    while (fd := slots.try_acquire()) is not None:
        fds.append(fd)
    for fd in fds:
        slots.release(fd)
    return len(fds)


def test_cekura_api_run_holds_a_session_slot(tmp_path, monkeypatch):
    from fish_realtime_interaction_eval.cekura import run as R

    ds, seen = _cekura_harness(tmp_path, monkeypatch)
    R.run_cekura({"session_cap": 10, "cekura": {"provider": "fish-online", "model": "m", "api_key": "k"}},
                 tmp_path / "s", ds)
    assert [n for n, _ in seen] == [10 - R.HARNESS_SESSIONS]
    assert seen[0][1]["FISH_API_KEY"] == "k"
    assert free_slots(10) == 10  # given back


def test_cekura_local_run_takes_no_slot_and_gets_the_url(tmp_path, monkeypatch):
    from fish_realtime_interaction_eval.cekura import run as R

    ds, seen = _cekura_harness(tmp_path, monkeypatch)
    monkeypatch.delenv("FISH_OPEN_URL", raising=False)
    with pytest.raises(SystemExit, match="cekura.url"):
        R.run_cekura({"cekura": {"provider": "fish-local", "model": "m"}}, tmp_path / "s0", ds)
    R.run_cekura({"cekura": {"provider": "fish-local", "model": "m", "url": "ws://127.0.0.1:9/v1/realtime"}},
                 tmp_path / "s", ds)
    (n, env), = seen
    assert n == 10  # no session cap: no slot held
    assert env["FISH_OPEN_URL"] == "ws://127.0.0.1:9/v1/realtime" and env["FISH_LOCAL_DUMMY_KEY"] == "local"
