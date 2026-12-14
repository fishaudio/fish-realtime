"""The FDB real-time client against the local mock server (tests/parity/mock_realtime_server.py): no network, no keys.

For both forms of Fish Audio (the hosted API with a key and a session cap; a local server without either, with
session_extra): the exact session settings sent, the input audio (bytes, chunking and wall-clock pacing), the handling
of a barge-in (queued audio erased, no conversation.item.truncate, late audio dropped), the output files, the
machine-wide session slots (taken only under a session cap), and resuming (a second run opens no session).
"""

from __future__ import annotations

import asyncio
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent / "parity"))
from mock_realtime_server import CHUNK_BYTES, MockRealtimeServer, client_stream, pacing  # noqa: E402

from fish_realtime_interaction_eval.clients import Timeline, load_input  # noqa: E402
from fish_realtime_interaction_eval.clients.openai_compatible import merge  # noqa: E402
from fish_realtime_interaction_eval.fdb import realtime  # noqa: E402

KEY = "test-key"
EXTRA = {"fish": {"language": "en", "clock": "wall"}}
# fdb sections (plus the top-level session_cap) of the two forms.
SETTINGS = {
    "api": dict(model="realtime-1-mini", api_key=KEY, in_rate=24000, out_rate=24000),
    "open": dict(model="realtime1-mini", in_rate=24000, out_rate=24000, session_extra=EXTRA),
}
CAP = {"api": 10, "open": None}
FORMATS = {"input": {"format": {"type": "audio/pcm", "rate": 24000}},
           "output": {"format": {"type": "audio/pcm", "rate": 24000}}}
# The session settings the client must send (the hosted API's: the published run's settings).
HANDSHAKE = {
    "api": [{"type": "session.update", "session": {"type": "realtime", "audio": FORMATS}}],
    "open": [{"type": "session.update", "session": {"type": "realtime", "audio": FORMATS, **EXTRA}}],
}
DURATION_S = 1.5
DATA_JSON = {"v1_0": "interrupt.json", "v1_5": "metadata.json"}  # a data file of each item besides the audio


def _write_inputs(root: Path) -> dict:
    """A tiny FDB-shaped data tree: one v1.0 sample (48 kHz float) and one v1.5 sample (16 kHz, input + clean)."""
    rng = np.random.default_rng(0)
    files = {}
    for version, sub, rate, subtype, names in [("v1_0", "synthetic_user_interruption", 48000, "FLOAT", ["input.wav"]),
                                              ("v1_5", "user_interruption", 16000, "PCM_16",
                                               ["input.wav", "clean_input.wav"])]:
        d = root / version / sub / "1"
        d.mkdir(parents=True)
        for name in names:
            x = (0.3 * np.sin(2 * np.pi * 220 * np.arange(int(rate * DURATION_S)) / rate)
                 + 0.05 * rng.standard_normal(int(rate * DURATION_S))).astype("float32")
            sf.write(str(d / name), x, rate, subtype=subtype)
            files[(version, name)] = d / name
        (d / DATA_JSON[version]).write_text("{}")
    return files


def _config(form: str, url: str, **over) -> dict:
    fdb = {"provider": "fish", **SETTINGS[form], "url": url, "chunk_ms": 20, "concurrency": 3, "attempts": 1,
           "connect_interval": 0.05, **over}
    return {"setting_id": f"mock_{form}", "session_cap": CAP[form], "fdb": fdb}


class CountingSlots(realtime.SessionSlots):
    made: list = []

    def __init__(self, n: int, d: str) -> None:
        CountingSlots.made.append(n)
        super().__init__(n, d)


async def _run(form: str, tmp_path: Path, monkeypatch) -> tuple:
    monkeypatch.setattr(realtime, "FISH_SLOT_DIR", str(tmp_path / "fish_slots"))
    CountingSlots.made = []
    monkeypatch.setattr(realtime, "SessionSlots", CountingSlots)
    data = tmp_path / "data"
    inputs = _write_inputs(data)
    roots = {"v1_0": data / "v1_0", "v1_5": data / "v1_5"}
    setting = tmp_path / "results" / f"mock_{form}"
    async with MockRealtimeServer() as server:
        config = _config(form, server.url)
        await asyncio.to_thread(realtime.run_fdb_realtime, config, setting, roots, None, None)
        n_first = len(server.sessions)
        await asyncio.to_thread(realtime.run_fdb_realtime, config, setting, roots, None, None)  # resume: nothing to do
        assert len(server.sessions) == n_first
    return server, inputs, setting


@pytest.mark.parametrize("form", sorted(SETTINGS))
def test_session_against_mock(form, tmp_path, monkeypatch):
    server, inputs, setting = asyncio.run(_run(form, tmp_path, monkeypatch))
    s = SETTINGS[form]
    assert len(server.sessions) == 3  # v1.0 input, v1.5 input and clean_input
    # The machine-wide session slots exist only under a session cap (the hosted API), once per run with jobs.
    assert CountingSlots.made == ([10] if CAP[form] else [])

    chunk = s["in_rate"] * 2 * 20 // 1000
    expected_audio = {load_input(p, s["in_rate"])[0] for p in inputs.values()}
    for sess in server.sessions:
        assert sess.path == f"/v1/realtime?model={s['model']}"
        if s.get("api_key"):
            assert sess.headers["authorization"] == f"Bearer {KEY}"
        else:
            assert "authorization" not in sess.headers
        stream = client_stream(sess)
        msgs = [c["msg"] for c in stream["controls"]]
        assert msgs == HANDSHAKE[form]  # nothing after the handshake: no truncate, commit or response.create
        assert all(c["frames_before"] == 0 for c in stream["controls"])  # handshake before any audio

        frames = stream["frames"]
        pcm = b"".join(f for _, f in frames)
        assert all(len(f) == chunk for _, f in frames)
        match = [a for a in expected_audio if pcm[:len(a)] == a and not pcm[len(a):].strip(b"\0")]
        assert match, "input audio differs from the resampled input file"
        assert len(frames) == math.ceil(len(match[0]) / chunk)
        pace = pacing(frames, 0.02)
        assert pace["max_dev_s"] < 0.05, pace

    for version, name in inputs:
        out = setting / "fdb" / version / ("synthetic_user_interruption" if version == "v1_0" else "user_interruption") / "1"
        prefix = name.replace("input.wav", "")
        assert (out / name).is_symlink() and (out / DATA_JSON[version]).is_symlink()
        wav, sr = sf.read(str(out / f"{prefix}output.wav"), dtype="int16")
        assert sr == s["out_rate"] and len(wav) == round(DURATION_S * s["out_rate"])
        meta = json.loads((out / f"{prefix}infer_meta.json").read_text())
        assert (meta["provider"], meta["model"], meta["in_rate"], meta["out_rate"], meta["chunk_ms"]) == \
               ("fish", s["model"], s["in_rate"], s["out_rate"], 20)
        assert meta["instructions"] == "(API default)"
        assert meta["truncates_sent"] == 0
        assert meta["session"].get("fish") == s.get("session_extra", {}).get("fish")  # the server's echo of extras
        # Reply A (0.4 s) and B (0.3 s) arrive; the late chunk of A after the barge-in is dropped.
        assert meta["audio_bytes_received"] == 7 * CHUNK_BYTES
        assert meta["audio_bytes_dropped_after_interrupt"] == CHUNK_BYTES
        assert len(meta["interruptions"]) == 1 and abs(meta["interruptions"][0]["erased_s"] - 0.1) <= 0.05
        assert abs(meta["audio_s_placed"] - 0.6) <= 0.05
        assert abs(np.count_nonzero(wav) / sr - 0.6) <= 0.05


BASE = {"provider": "fish", "url": "ws://x", "model": "m", "in_rate": 24000, "out_rate": 24000}


def test_session_cap_applies_only_when_set():
    realtime.realtime_settings({"session_cap": 10, "fdb": {**BASE, "api_key": "k", "concurrency": 10}})
    with pytest.raises(SystemExit):
        realtime.realtime_settings({"session_cap": 10, "fdb": {**BASE, "api_key": "k", "concurrency": 11}})
    with pytest.raises(SystemExit):
        realtime.realtime_settings({"session_cap": 10, "fdb": {**BASE, "api_key": "k1,k2", "concurrency": 6}})
    run = realtime.realtime_settings({"fdb": {**BASE, "concurrency": 16}})  # a local server: no cap
    assert run["session_cap"] is None and run["active"] == [("nokey", "")]


def test_session_extra_is_merged_into_the_session():
    base = {"type": "realtime", "audio": {"input": {"format": {"rate": 24000}}, "output": {"format": {"rate": 24000}}}}
    assert merge(base, None) == base  # default: nothing extra
    assert merge(base, {"fish": {"language": "en"}}) == {**base, "fish": {"language": "en"}}
    merged = merge(base, {"audio": {"output": {"voice": "v"}}})
    assert merged["audio"]["output"] == {"format": {"rate": 24000}, "voice": "v"}
    assert merged["audio"]["input"] == base["audio"]["input"] and "voice" not in base["audio"]["output"]
    run = realtime.realtime_settings({"fdb": {**BASE, "session_extra": {"fish": {"clock": "wall"}}}})
    assert run["session"].session_extra == {"fish": {"clock": "wall"}}
    assert realtime.realtime_settings({"fdb": BASE})["session"].session_extra is None
    with pytest.raises(ValueError, match="session_extra"):
        realtime.realtime_settings({"fdb": {**BASE, "session_extra": "fish"}})


def test_session_slots_cap(tmp_path):
    async def main():
        slots = realtime.SessionSlots(2, str(tmp_path))
        a, b = await slots.acquire(), await slots.acquire()
        with pytest.raises(asyncio.TimeoutError):
            await asyncio.wait_for(slots.acquire(), 1.5)
        slots.release(a)
        c = await asyncio.wait_for(slots.acquire(), 3)
        slots.release(b), slots.release(c)

    asyncio.run(main())


def test_timeline_queue_and_interrupt(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("fish_realtime_interaction_eval.clients.timeline.time.monotonic", lambda: clock[0])
    tl = Timeline(1000, 2000)
    tl.t0 = 100.0
    clock[0] = 100.2
    tl.add(np.ones(500, "<i2").tobytes(), "a")  # plays 200-700
    tl.add(np.ones(300, "<i2").tobytes(), "a")  # queued behind it: 700-1000
    clock[0] = 100.5
    played = tl.interrupt(None, "barge")
    assert played == {"a": 300}
    assert np.count_nonzero(tl.buf) == 300 and tl.buf[199] == 0 and tl.buf[499] == 1 and tl.buf[500] == 0
    clock[0] = 101.9
    tl.add(np.ones(300, "<i2").tobytes(), "b")  # 1900-2200: 100 samples land past the end
    assert tl.samples_past_end == 200 and tl.samples_placed == 400
    assert tl.interruptions == [{"t": 0.5, "reason": "barge", "erased_s": 0.5}]


def test_unknown_option_rejected():
    with pytest.raises(ValueError):
        realtime.realtime_settings({"fdb": {**BASE, "instructions": "x"}})
    with pytest.raises(ValueError):
        realtime.realtime_settings({"fdb": {**BASE, "provider": "other"}})


def test_reused_reply_id_after_barge_in_plays(monkeypatch):
    """A server may reuse a reply id after a barge-in: audio of the new reply with that id must be kept."""
    import base64

    from fish_realtime_interaction_eval.clients import SessionSettings
    from fish_realtime_interaction_eval.clients.openai_compatible import FishProvider

    clock = [100.0]
    monkeypatch.setattr("fish_realtime_interaction_eval.clients.timeline.time.monotonic", lambda: clock[0])
    tl = Timeline(1000, 5000)
    tl.t0 = 100.0
    p = FishProvider(None, SessionSettings("fish", "ws://mock", "m", 1000, 1000), tl)
    pcm = base64.b64encode(np.ones(100, "<i2").tobytes()).decode()

    def send(**e):
        p.handle(json.dumps(e))

    send(type="response.created", response={"id": "r2"})
    send(type="response.output_audio.delta", response_id="r2", item_id="i1", delta=pcm)
    clock[0] = 100.05
    send(type="input_audio_buffer.speech_started", audio_start_ms=40)
    send(type="response.output_audio.delta", response_id="r2", item_id="i1", delta=pcm)  # old reply: dropped
    assert p.dropped_bytes == 200
    clock[0] = 101.0
    send(type="response.created", response={"id": "r2"})  # a new reply under the same id
    send(type="response.output_audio.delta", response_id="r2", item_id="i2", delta=pcm)
    assert p.dropped_bytes == 200
    assert np.count_nonzero(tl.buf[1000:1100]) == 100
