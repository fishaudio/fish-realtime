"""What `run` sets up before any model sees audio: the run tree takes only the release's files, a resume stops when the
settings it would use changed, offline drivers get absolute paths, CANDOR is completed one subset at a time, and a
Cekura Fish run holds a Fish session slot. No network, no model."""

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
from fish_realtime_interaction_eval.fdb import offline, realtime

RELEASE = ("input.wav", "pause.json", "transcription.json")  # synthetic_pause_handling/<id>/ in the checksum file


def test_run_tree_links_only_the_release_files(tmp_path):
    item = tmp_path / "data" / "v1_0" / "synthetic_pause_handling" / "1"
    item.mkdir(parents=True)
    for name in RELEASE + ("output.wav", "infer_meta.json", "output.json"):  # another model's results next to the input
        (item / name).write_text(name)
    (item.parent / "not_in_release").mkdir()
    roots = {"v1_0": tmp_path / "data" / "v1_0"}
    jobs = realtime.build_run_tree(tmp_path / "rt", roots, ["synthetic_pause_handling"], None)
    tree = offline.build_tree(tmp_path / "off" / "fdb", roots, ["synthetic_pause_handling"], None)
    rt = tmp_path / "rt" / "fdb" / "v1_0" / "synthetic_pause_handling"
    off = tmp_path / "off" / "fdb" / "v1_0" / "synthetic_pause_handling"
    for d in (rt, off):
        assert os.listdir(d) == ["1"]
        assert sorted(os.listdir(d / "1")) == list(RELEASE) and all((d / "1" / n).is_symlink() for n in RELEASE)
    assert jobs == [(rt / "1" / "input.wav", rt / "1" / "output.wav")]  # not taken as done
    assert offline.missing_outputs(tree) == [off / "1" / "output.wav"]


def _write_config(path: Path) -> None:
    path.write_text(yaml.safe_dump({
        "name": "M", "part": "B", "group": "self_hosted", "weights": "open", "benches": ["fdb_v1_0"],
        "fdb": {"runner": "realtime", "provider": "sophon", "url": "${T_URL}", "model": "m", "api_key": "${T_KEY}",
                "in_rate": 16000, "out_rate": 24000}}))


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


def test_offline_paths_are_absolute_before_the_driver_starts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "weights").mkdir()
    monkeypatch.setenv("FDB_DRIVERS_DIR", "drivers")
    spec = offline.absolute_spec({"driver": "x", "python": ".venv/bin/python",
                                  "args": ["--ckpt-dir", "weights", "--model", "sage", 3]})
    cwd = os.getcwd()
    assert spec["python"] == os.path.join(cwd, ".venv/bin/python")
    assert spec["args"] == ["--ckpt-dir", os.path.join(cwd, "weights"), "--model", "sage", "3"]
    assert spec["driver_path"] == os.path.join(cwd, "drivers", "x_fdb.py")
    assert offline.absolute_spec({"driver": "x", "python": "python3"})["python"] == "python3"  # looked up on PATH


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


def test_cekura_fish_run_holds_a_fish_session_slot(tmp_path, monkeypatch):
    from fish_realtime_interaction_eval.cekura import run as R

    monkeypatch.setattr(realtime, "FISH_SLOT_DIR", str(tmp_path / "slots"))
    ds = tmp_path / "cekura"
    ds.mkdir()
    (ds / "manifest.json").write_text("{}")
    (ds / "calls_by_test.json").write_text(json.dumps({"end_of_turn": {"conversation_ids": ["8011"]}}))
    monkeypatch.setattr(R, "ensure_harness", lambda data_root: tmp_path)
    monkeypatch.setattr(R, "uv_binary", lambda: "uv")

    def free_slots() -> int:
        slots = realtime.SessionSlots(realtime.FISH_MAX_SESSIONS, realtime.FISH_SLOT_DIR)
        fds = []
        while (fd := slots.try_acquire()) is not None:
            fds.append(fd)
        for fd in fds:
            slots.release(fd)
        return len(fds)

    seen = []

    def harness(cmd, **kwargs):
        seen.append(free_slots())
        out = Path(cmd[cmd.index("--out") + 1])
        out.mkdir(parents=True)
        (out / "report.json").write_text("{}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(R.subprocess, "run", harness)
    R.run_cekura({"cekura": {"provider": "fish-online", "model": "m", "api_key": "k"}}, tmp_path / "s", ds)
    assert seen == [realtime.FISH_MAX_SESSIONS - R.HARNESS_SESSIONS]
    assert free_slots() == realtime.FISH_MAX_SESSIONS  # given back
