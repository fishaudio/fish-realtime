"""The FDB real-time client against the local mock server (tests/parity/mock_realtime_server.py): no network, no keys.

For every provider: the exact session settings sent, the input audio (bytes, chunking and wall-clock pacing), the
handling of a barge-in (queued audio erased, conversation.item.truncate only where the API supports it, late audio
dropped), the output files, and resuming (a second run opens no session).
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
from fish_realtime_interaction_eval.fdb import realtime  # noqa: E402

KEY = "test-key"
SETTINGS = {
    "openai": dict(url=None, model="gpt-realtime-2.1", api_key=KEY, in_rate=24000, out_rate=24000),
    "higgs": dict(url=None, model="higgs-realtime-1.5", api_key=KEY, in_rate=16000, out_rate=24000, reasoning="off"),
    "fish": dict(url=None, model="realtime-1-mini", api_key=KEY, in_rate=24000, out_rate=24000),
    "moss": dict(url=None, model="moss-live-1.1-2026-12-03", api_key=KEY, in_rate=16000, out_rate=24000),
    "sophon": dict(url=None, model="sophon-realtime-v2-29b", in_rate=16000, out_rate=24000),
}
# The session settings each client must send (the published runs' settings).
HANDSHAKE = {
    "openai": [{"type": "session.update", "session": {"type": "realtime", "audio": {"output": {"voice": "alloy"}}}}],
    "higgs": [{"type": "session.update", "session": {
        "type": "realtime", "model": "higgs-realtime-1.5", "output_modalities": ["audio"], "reasoning": {"effort": "off"},
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000}, "turn_detection": {"type": "server_vad"}},
                  "output": {"format": {"type": "audio/pcm", "rate": 24000}}}}}],
    "fish": [{"type": "session.update", "session": {"type": "realtime", "audio": {
        "input": {"format": {"type": "audio/pcm", "rate": 24000}},
        "output": {"format": {"type": "audio/pcm", "rate": 24000}}}}}],
    "sophon": [{"type": "session.update", "session": {"extra_body": {"language": "en"}}}],
    "moss": [{"action": "attach_session", "session_id": None},
             {"action": "media.configure", "playback": "server", "output_audio": {"format": "pcm16", "sample_rate": 24000}},
             {"action": "session.update", "session": {"idle_timeout_s": None, "wake_policy": {"type": "none"},
                                                      "reply_language": "en"}},
             {"action": "mic_state", "enabled": True}],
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


def _config(provider: str, url: str, **over) -> dict:
    fdb = {"runner": "realtime", "provider": provider, **SETTINGS[provider], "url": url, "chunk_ms": 20,
           "concurrency": 3, "attempts": 1, "connect_interval": 0.05, **over}
    return {"setting_id": f"mock_{provider}", "fdb": {k: v for k, v in fdb.items() if v is not None}}


async def _run(provider: str, tmp_path: Path, monkeypatch) -> tuple:
    monkeypatch.setattr(realtime, "FISH_SLOT_DIR", str(tmp_path / "fish_slots"))
    data = tmp_path / "data"
    inputs = _write_inputs(data)
    roots = {"v1_0": data / "v1_0", "v1_5": data / "v1_5"}
    setting = tmp_path / "results" / f"mock_{provider}"
    async with MockRealtimeServer(provider) as server:
        config = _config(provider, server.url)
        await asyncio.to_thread(realtime.run_fdb_realtime, config, setting, roots, None, None)
        n_first = len(server.sessions)
        await asyncio.to_thread(realtime.run_fdb_realtime, config, setting, roots, None, None)  # resume: nothing to do
        assert len(server.sessions) == n_first
    return server, inputs, setting


@pytest.mark.parametrize("provider", sorted(SETTINGS))
def test_session_against_mock(provider, tmp_path, monkeypatch):
    server, inputs, setting = asyncio.run(_run(provider, tmp_path, monkeypatch))
    s = SETTINGS[provider]
    assert len(server.sessions) == 3  # v1.0 input, v1.5 input and clean_input

    chunk = s["in_rate"] * 2 * 20 // 1000
    expected_audio = {load_input(p, s["in_rate"])[0] for p in inputs.values()}
    for sess in server.sessions:
        assert sess.path == f"/v1/realtime?model={s['model']}"
        if provider == "sophon":
            assert "authorization" not in sess.headers
        else:
            assert sess.headers["authorization"] == f"Bearer {KEY}"
        stream = client_stream(sess, provider)
        msgs = [c["msg"] for c in stream["controls"]]
        n_hand = len(HANDSHAKE[provider])
        assert msgs[:n_hand] == HANDSHAKE[provider]
        assert all(c["frames_before"] == 0 for c in stream["controls"][:n_hand])  # handshake before any audio
        rest = msgs[n_hand:]
        if provider in ("openai", "higgs"):  # barge-in while reply A played: history truncated to what was heard
            assert [m["type"] for m in rest] == ["conversation.item.truncate"]
            assert rest[0]["item_id"] == "item_A" and rest[0]["content_index"] == 0
            assert abs(rest[0]["audio_end_ms"] - 300) <= 60
        elif provider == "moss":
            assert rest == [{"action": "session.close"}]
        else:
            assert rest == []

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
               (provider, s["model"], s["in_rate"], s["out_rate"], 20)
        assert meta["instructions"] == "(API default)"
        assert meta.get("reasoning") == s.get("reasoning")
        # Reply A (0.4 s) and B (0.3 s) arrive; the late chunk of A after the barge-in is dropped.
        assert meta["audio_bytes_received"] == 7 * CHUNK_BYTES
        assert meta["audio_bytes_dropped_after_interrupt"] == CHUNK_BYTES
        assert len(meta["interruptions"]) == 1 and abs(meta["interruptions"][0]["erased_s"] - 0.1) <= 0.05
        assert abs(meta["audio_s_placed"] - 0.6) <= 0.05
        assert abs(np.count_nonzero(wav) / sr - 0.6) <= 0.05


def test_fish_session_cap():
    base = {"runner": "realtime", "provider": "fish", "url": "ws://x", "model": "m", "in_rate": 24000, "out_rate": 24000}
    realtime.realtime_settings({"fdb": {**base, "api_key": "k", "concurrency": 10}})
    with pytest.raises(SystemExit):
        realtime.realtime_settings({"fdb": {**base, "api_key": "k", "concurrency": 11}})
    with pytest.raises(SystemExit):
        realtime.realtime_settings({"fdb": {**base, "api_key": "k1,k2", "concurrency": 6}})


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
        realtime.realtime_settings({"fdb": {"runner": "realtime", "provider": "openai", "url": "ws://x", "model": "m",
                                            "in_rate": 24000, "out_rate": 24000, "instructions": "x"}})


def test_reused_reply_id_after_barge_in_plays(monkeypatch):
    """Higgs reuses a reply id after a barge-in: audio of the new reply with that id must be kept."""
    import base64

    from fish_realtime_interaction_eval.clients import SessionSettings
    from fish_realtime_interaction_eval.clients.openai_compatible import HiggsProvider

    clock = [100.0]
    monkeypatch.setattr("fish_realtime_interaction_eval.clients.timeline.time.monotonic", lambda: clock[0])
    tl = Timeline(1000, 5000)
    tl.t0 = 100.0
    p = HiggsProvider(None, SessionSettings("higgs", "ws://mock", "m", 1000, 1000), tl)
    p.send_truncate = False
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
