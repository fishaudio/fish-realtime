"""Loopback WebSocket test for ``tws.dual.atd.ATDTurnTaking`` against ``realtime/atd_server`` protocol.

    python -m tests.atd_ws
"""

from __future__ import annotations

import asyncio
import json
import threading

import aiohttp
import numpy as np
from aiohttp import WSMsgType, web

from tws.dual.atd import ATDTurnTaking, CHUNK_MS, LOOKAHEAD_SAMPLES, TICK_SAMPLES
from tws.dual.media import CHUNK_SECONDS
from tws.runtime.events import UserChunk

TOKEN_MAP = {"Q": "silent", "S": "speak", "T": "taken", "B": "backchannel", "E": "eager", "R": "resumed", "X": "turn_end"}
VOICE_SHORT = frozenset(("speak", "taken", "backchannel", "resumed"))


class MockTurnEvents:
    """Minimal mirror of ``realtime/atd_server/events.py`` for loopback WebSocket tests."""

    def __init__(self) -> None:
        self.open = self.eager = False
        self.speech: int | None = None
        self.last_speech: int | None = None
        self.last_end = -1

    def step(self, k: int, token: str, playing: bool) -> list[dict]:
        events: list[dict] = []
        if token in VOICE_SHORT:
            self.speech = k if self.speech is None else self.speech
            self.last_speech = self.speech
        else:
            self.speech = None
        how = None
        if not self.open:
            if token == "taken":
                how = "taken"
            elif token == "backchannel" and not playing:
                how = "recovered_bc"
            elif token in ("eager", "resumed", "turn_end") and self.last_speech is not None:
                how = "recovered"
        if how is not None:
            self.open = True
            events.append({"type": "turn_start", "start_ms": max(self.last_speech, self.last_end + 1) * CHUNK_MS, "how": how})
        if self.open:
            if token == "eager" and not self.eager:
                self.eager = True
                events.append({"type": "eager"})
            elif token == "resumed" and self.eager:
                self.eager = False
                events.append({"type": "resumed", "how": "model"})
            elif token == "turn_end":
                self.open = self.eager = False
                self.last_end, self.speech, self.last_speech = k, None, None
                events.append({"type": "turn_end", "trigger": "model"})
        return events


def check_atd_ws_client() -> dict:
    """Verify ``ATDTurnTaking`` against a loopback server matching ``realtime/atd_server`` protocol."""
    seq = ["taken", "speak", "eager", "resumed", "turn_end", "backchannel", "taken", "turn_end"]
    play_flags = [False, False, False, False, False, True, True, True]
    seen_playing: list[bool] = []
    ready = threading.Event()
    port_box: list[int] = []
    stop_ev: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    async def run_server() -> None:
        async def health(_req):
            return web.json_response({"ok": True, "decode": "realtime1-mini-atd"})

        async def ws_handler(req):
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            buf, playing, k, turns = bytearray(), False, 0, MockTurnEvents()
            preroll_done = False
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    ctrl = json.loads(msg.data)
                    if ctrl.get("type") == "playing":
                        playing = bool(ctrl["value"])
                elif msg.type == WSMsgType.BINARY:
                    buf += msg.data
                    if not preroll_done and len(buf) >= LOOKAHEAD_SAMPLES * 2:
                        del buf[: LOOKAHEAD_SAMPLES * 2]
                        preroll_done = True
                    while preroll_done and len(buf) >= TICK_SAMPLES * 2:
                        del buf[: TICK_SAMPLES * 2]
                        tok = seq[k] if k < len(seq) else "silent"
                        seen_playing.append(playing)
                        evs = turns.step(k, tok, playing)
                        await ws.send_str(json.dumps({"type": "tick", "k": k, "end_ms": (k + 1) * CHUNK_MS,
                                                      "token": tok, "events": evs}))
                        k += 1
            return ws

        app = web.Application()
        app.add_routes([web.get("/health", health), web.get("/v1/atd/session", ws_handler)])
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port_box.append(site._server.sockets[0].getsockname()[1])
        ev = asyncio.Event()
        stop_ev.append((asyncio.get_running_loop(), ev))
        ready.set()
        await ev.wait()
        await runner.cleanup()

    t = threading.Thread(target=lambda: asyncio.run(run_server()), daemon=True)
    t.start()
    assert ready.wait(5.0)
    idx = [0]
    atd = ATDTurnTaking(f"ws://127.0.0.1:{port_box[0]}/v1/atd/session", answering=lambda: play_flags[idx[0]])
    try:
        assert atd.wait_ready()["ok"] is True
        atd.reset()
        got = []
        for i in range(len(seq)):
            idx[0] = i
            chunk = UserChunk((i + 1) * CHUNK_SECONDS, np.zeros(TICK_SAMPLES, np.float32))
            got.append([type(e).__name__ for e in atd.push(chunk)])
        assert seen_playing == play_flags, (seen_playing, play_flags)
        assert got[0] == ["Opened"] and got[2] == ["EagerEnd"] and got[3] == ["Resumed"] and got[4] == ["TurnEnd"], got
        assert got[5] == ["HeldBackchannel"] and got[6] == ["BargeIn", "Opened"] and got[7] == ["TurnEnd"], got
        atd.disconnect()
        assert atd._ws is None
    finally:
        atd.close()
        loop, ev = stop_ev[0]
        loop.call_soon_threadsafe(ev.set)
        t.join(5.0)
    return {"atd_ws": "ok"}


def check_speech_server_tts() -> dict:
    """Verify ``SpeechServerTTS`` retry-until-first-audio, resampling, and instant worker cancel."""
    import queue as qmod
    import time
    from tws.dual.fish_tts import DEFAULT_VOICE, SpeechServerTTS
    from tws.dual.media import SpeechWorker

    assert DEFAULT_VOICE.is_file(), f"missing {DEFAULT_VOICE}"
    seen_req: list[dict] = []
    attempts = [0]
    ready = threading.Event()
    port_box: list[int] = []
    stop_ev: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    async def run_server() -> None:
        async def speech(req):
            body = await req.json()
            seen_req.append(body)
            attempts[0] += 1
            if body["input"] == "stall":
                await asyncio.sleep(30.0)
                return web.Response(status=200)
            if attempts[0] == 1:
                return web.Response(status=503, text="busy")  # triggers retry before first audio
            r = web.StreamResponse()
            await r.prepare(req)
            pcm = np.full(22050, 1000, dtype="<i2")  # 0.5 s @ 44.1 kHz
            for piece in np.array_split(pcm, 3):
                await r.write(piece.tobytes())
            await r.write_eof()
            return r

        app = web.Application()
        app.add_routes([web.post("/v1/audio/speech", speech)])
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port_box.append(site._server.sockets[0].getsockname()[1])
        ev = asyncio.Event()
        stop_ev.append((asyncio.get_running_loop(), ev))
        ready.set()
        await ev.wait()
        await runner.cleanup()

    t = threading.Thread(target=lambda: asyncio.run(run_server()), daemon=True)
    t.start()
    assert ready.wait(5.0)
    tts = SpeechServerTTS(base_url=f"http://127.0.0.1:{port_box[0]}/v1", voice=DEFAULT_VOICE)
    try:
        chunks = list(tts.stream("Hello world."))
        total = sum(len(c) for c in chunks)
        assert attempts[0] == 2, f"expected 1 retry after 503, got {attempts[0]}"
        assert seen_req and seen_req[0]["input"] == "Hello world." and seen_req[0]["ref_text"], seen_req
        assert seen_req[0]["ref_audio"].startswith("data:audio/wav;base64,"), seen_req[0]["ref_audio"][:40]
        assert 7500 <= total <= 8500, f"expected ~8000 samples (0.5 s @ 16 kHz), got {total}"

        # Interrupting an in-flight stalled TTS read unblocks SpeechWorker immediately
        results: qmod.Queue = qmod.Queue()
        worker = SpeechWorker(tts, results)
        worker.submit(1, 0, "stall")
        time.sleep(0.1)
        t0 = time.monotonic()
        worker.cancel(1)
        g, sid, pcm, err, done = results.get(timeout=2.0)
        elapsed = time.monotonic() - t0
        worker.close()
        worker.join(timeout=2.0)
        assert g == 1 and done and pcm is None and elapsed < 1.5, (g, done, err, elapsed)
    finally:
        tts.close()
        loop, ev = stop_ev[0]
        loop.call_soon_threadsafe(ev.set)
        t.join(5.0)
    return {"speech_server_tts": total, "cancel_stalled_s": round(elapsed, 3)}


def check_stt_ready_timeout() -> dict:
    """``FishStt`` fails cleanly if the server upgrades WebSocket but never sends ``session_started``."""
    from tws.dual import stt as stt_mod

    async def run() -> str:
        async def stall_ws(req):
            ws = web.WebSocketResponse()
            await ws.prepare(req)
            async for _ in ws:
                pass
            return ws

        app = web.Application()
        app.add_routes([web.get("/asr", stall_ws)])
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        events: list[tuple] = []
        orig = stt_mod.READY_TIMEOUT_S
        stt_mod.READY_TIMEOUT_S = 0.2
        client = stt_mod.FishStt("", lambda *a: events.append(a), url=f"ws://127.0.0.1:{port}/asr", api_key="k")
        try:
            client.start()
            for _ in range(150):
                client.feed(bytes(stt_mod.CHUNK_BYTES))  # exceeds MAX_PENDING_CHUNKS
            await asyncio.wait_for(client._done.wait(), 3.0)
            assert client.status == "failed" and client._q.qsize() <= stt_mod.MAX_PENDING_CHUNKS
            assert client._dropped_ms == 50 * 100, client._dropped_ms  # 50 evicted 100 ms chunks
            assert client._shift(250) == 5250
            assert events and events[0][0] == "failed", events
            return events[0][2]
        finally:
            stt_mod.READY_TIMEOUT_S = orig
            await client.close()
            await runner.cleanup()

    return {"stt_timeout": asyncio.run(run())}


def check_atd_internal_timeout_and_timing() -> dict:
    """Real ATDTurnTaking internal connect timeout keeps VoiceService idle; underrun gaps & unreachable barge."""
    import socket
    import tempfile
    import time
    from pathlib import Path
    from tws.dual.config import load_dual
    from tws.dual.demo import run_wav, silent_speech
    from tws.dual.media import PCMPlayer, RATE, Timeline
    from tws.dual.timing import turn_latency
    from tws.dual.web import VoiceService, make_app
    from tests.dual_stream import ScriptedThinker

    # 1. Slow TCP socket that accepts but never upgrades HTTP/WS -> ATDTurnTaking internal timeout -> service stays idle
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(4)
    port = srv.getsockname()[1]
    accepted: list[socket.socket] = []

    def accept_forever():
        try:
            while True:
                c, _ = srv.accept()
                accepted.append(c)
        except OSError:
            pass

    threading.Thread(target=accept_forever, daemon=True).start()
    atd = ATDTurnTaking(f"ws://127.0.0.1:{port}/v1/atd/session", timeout=0.3)

    async def check_service() -> str:
        with tempfile.TemporaryDirectory() as root:
            svc = VoiceService(lambda *a: None, atd, root, reset_timeout=5.0)
            runner = web.AppRunner(make_app(svc))
            await runner.setup()
            site = web.TCPSite(runner, "127.0.0.1", 0)
            await site.start()
            wport = site._server.sockets[0].getsockname()[1]
            try:
                async with aiohttp.ClientSession() as http:
                    ws = await http.ws_connect(f"http://127.0.0.1:{wport}/ws")
                    msg = await ws.receive_json(timeout=5.0)
                    await ws.close()
                    assert msg["type"] == "end" and msg["reason"] == "reset_failed", msg
                for _ in range(50):
                    if svc.state == "idle":
                        break
                    await asyncio.sleep(0.02)
                assert svc.state == "idle", f"expected idle after ATD internal timeout, got {svc.state}"
                return svc.state
            finally:
                await runner.cleanup()

    try:
        state = asyncio.run(check_service())
    finally:
        atd.close()
        srv.close()
        for c in accepted:
            c.close()

    # 2. Intra-segment underrun gap is captured in span["intervals"] and turn_latency()["max_gap"]
    player = PCMPlayer(Timeline())
    piece = np.ones(int(0.1 * RATE), dtype=np.float32)
    player.enqueue(1, 0, piece, now=0.0)
    player.advance(0.1)
    player.advance(1.0)  # 0.9 s underrun
    player.enqueue(1, 0, piece, now=1.0)
    player.advance(1.1)
    lat = turn_latency([{"event": "turn_start", "generation": 1, "t": 0.0}], player.spans, 1)
    assert abs(lat["max_gap"] - 0.9) < 0.01, lat

    # 3. Unreachable barge_audio in demo.run_wav terminates cleanly without waiting 180 s
    adapter = ScriptedThinker()
    cfg = load_dual(first_segment="speak_first", opening="", think_mode="always", joint="serial")
    with tempfile.TemporaryDirectory() as d:
        t0 = time.monotonic()
        res = run_wav(adapter, cfg, silent_speech(0.01), np.full(RATE, 0.1, np.float32), Path(d),
                      barge_audio=np.full(RATE, 0.1, np.float32), barge_after=99.0)
        dt = time.monotonic() - t0
        assert res["turns"][1]["status"] == "done" and dt < 15.0, (res, dt)
    return {"atd_internal_timeout_state": state, "underrun_gap": lat["max_gap"], "unreachable_barge_s": round(dt, 2)}


def check_r3_lifecycle_and_browser_intervals() -> dict:
    """Immediate TTS shutdown, rejected LiveSession config cleanup, batched browser ack gaps, and reset cancel."""
    import tempfile
    from tws.dual.browser import BrowserPlayer
    from tws.dual.config import load_dual
    from tws.dual.fish_tts import FishStreamTTS
    from tws.dual.live import LiveSession
    from tws.dual.media import Clock, RATE, Timeline
    from tws.dual.timing import turn_latency
    from tws.dual.web import VoiceService
    from tws.model.openai_chat import OpenAIChatAdapter
    from tests.dual_stream import ScriptedThinker

    # 1. Immediate tts.stream() + tts.close() unblocks next(stream) with error instead of hanging,
    #    and default FishStreamTTS pins a non-empty reference_id so s2-pro keeps one speaker across segments
    tts = FishStreamTTS(api_key="test-key", url="http://127.0.0.1:1/v1/tts")
    assert tts._body("hello").get("reference_id"), tts._body("hello")
    stream = tts.stream("hello")
    tts.close()
    try:
        next(stream)
        raise AssertionError("expected RuntimeError on closed TTS")
    except RuntimeError as exc:
        assert "closed" in str(exc).lower(), exc

    # 2. Rejected DualEngine config in LiveSession closes & joins SpeechWorker (no leaked thread)
    rem = OpenAIChatAdapter("http://127.0.0.1:1", text=ScriptedThinker())
    try:
        before_speech = [t for t in threading.enumerate() if t.name == "speech" and t.is_alive()]
        try:
            LiveSession(rem, load_dual(), lambda s: np.zeros(RATE // 10, np.float32), Clock())
            raise AssertionError("expected ValueError for OpenAIChatAdapter + batch joint")
        except ValueError:
            pass
        after_speech = [t for t in threading.enumerate() if t.name == "speech" and t.is_alive()]
        assert len(after_speech) <= len(before_speech), (before_speech, after_speech)
    finally:
        rem.close()

    # 3. Batched BrowserPlayer acks with hardware intervals preserve underrun gaps in turn_latency()
    bp = BrowserPlayer(Timeline(), lambda *a: None, lambda *a: None)
    seg = np.ones(int(0.2 * RATE), dtype=np.float32)
    bp.enqueue(1, 0, seg, now=0.0)
    bp.ack(1, int(0.1 * RATE), intervals=[[10.0, 10.1]])
    bp.ack(1, int(0.2 * RATE), intervals=[[10.6, 10.7]])  # 0.5 s underrun between batched acks
    bp.advance(now=2.6)
    lat = turn_latency([{"event": "turn_start", "generation": 1, "t": 0.0}], bp.spans, 1)
    assert abs(lat["max_gap"] - 0.5) < 0.01, (bp.spans, lat)

    # 4. Cancelling serve() mid-atd.reset() quarantines service (broken) and disconnects late reset
    release = threading.Event()
    entered = threading.Event()
    disconnected = threading.Event()

    class SlowATD:
        ticks = []
        def reset(self):
            entered.set()
            release.wait(timeout=5.0)
        def disconnect(self):
            disconnected.set()

    class DummyConn:
        info = {}
        async def send_json(self, obj): pass
        async def close(self): pass

    async def cancel_reset() -> tuple[str, bool]:
        with tempfile.TemporaryDirectory() as root:
            svc = VoiceService(lambda *a: None, SlowATD(), root, reset_timeout=5.0)
            assert svc.claim() is None
            task = asyncio.create_task(svc.serve(DummyConn()))
            await asyncio.to_thread(entered.wait, 2.0)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            assert svc.state == "broken" and svc.claim() == "broken", svc.state
            release.set()
            for _ in range(50):
                if disconnected.is_set():
                    break
                await asyncio.sleep(0.02)
            return svc.state, disconnected.is_set()

    cstate, disc = asyncio.run(cancel_reset())
    assert cstate == "broken" and disc, (cstate, disc)
    return {"imm_tts_close": "ok", "live_reject_clean": "ok", "batched_gap": lat["max_gap"], "cancel_reset_disc": disc}


def main() -> None:
    print("atd ws & tts smoke: ok", {**check_atd_ws_client(), **check_speech_server_tts(),
                                     **check_stt_ready_timeout(), **check_atd_internal_timeout_and_timing(),
                                     **check_r3_lifecycle_and_browser_intervals()})


if __name__ == "__main__":
    main()
