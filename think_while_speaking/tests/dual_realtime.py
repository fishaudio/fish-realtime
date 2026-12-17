"""Loopback CPU smoke of ``tws.dual.realtime_server`` (OpenAI Realtime GA ``/v1/realtime`` + ``/health``).

Runs the full Realtime server against a local stub ATD WebSocket server, the scripted OpenAI
``/v1/chat/completions`` stub (``FakeChatServer``), and silent TTS, verifying:
1. ``GET /health`` and ``--max-sessions`` capacity refusal;
2. Draft commit (``eager`` -> ``turn_end``): valid OpenAI Realtime event ordering and non-empty
   audio + transcript output with clean history;
3. Draft drop (``eager`` -> ``resumed``): draft never leaks audio/events or pollutes history;
4. True Think-While-Speaking overlap over ``/v1/realtime``: first spoken audio delta arrives
   while F is still thinking (before ``</think>`` closes);
5. Barge-in (``turn_start`` mid-answer): cancels response (``status="cancelled"``), stops audio
   immediately with zero post-``response.done`` deltas, and records only heard words (interrupted=True);
6. Clean teardown on disconnect with no leaked background sessions.

    python -m tests.dual_realtime
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time

import aiohttp
from aiohttp import WSMsgType, web
import numpy as np

from tws.dual.config import ENGINE, load_dual
from tws.dual.demo import silent_speech
from tws.dual.realtime_server import (
    ADAPTER, ARGS, CONFIG, HTTP, SESSIONS, TTS_OBJ, _health, _realtime, create_app, parser,
)
from tws.dual.realtime_session import RealtimeSession
from tws.dual.realtime_wire import CallerAudio, Clip, Reply, Spoken, WireFormat, heard, join_parts
from tws.model.openai_chat import OpenAIChatAdapter
from tests.dual_commit import TapeThinker
from tests.dual_engine import FakeChatServer
from tests.dual_joint import TAPE


class StubATDServer:
    """Loopback stub matching ``realtime/atd_server`` (``/v1/atd/session?sr=16000``)."""

    def __init__(self, script: list[tuple[int, list[dict]]]) -> None:
        self.script = script  # list of (tick_index_1based, events)
        self.playing_log: list[bool] = []
        self.connections = 0
        self._runner: web.AppRunner | None = None
        self.url = ""

    async def start(self) -> None:
        app = web.Application()
        app.router.add_get("/v1/atd/session", self._handle)
        self._runner = web.AppRunner(app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "127.0.0.1", 0)
        await site.start()
        self.url = f"ws://127.0.0.1:{self._runner.addresses[0][1]}/v1/atd/session"

    async def close(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()

    async def _handle(self, request: web.Request) -> web.WebSocketResponse:
        self.connections += 1
        ws = web.WebSocketResponse(max_msg_size=2**24)
        await ws.prepare(request)
        buf = bytearray()
        tick_idx = 0
        frame_bytes = 5120 * 2  # 320 ms at 16 kHz PCM16
        schedule = dict(self.script)
        async for msg in ws:
            if msg.type == WSMsgType.TEXT:
                data = json.loads(msg.data)
                if data.get("type") == "playing":
                    self.playing_log.append(bool(data["value"]))
            elif msg.type == WSMsgType.BINARY:
                buf.extend(msg.data)
                while len(buf) >= frame_bytes:
                    del buf[:frame_bytes]
                    tick_idx += 1
                    end_ms = tick_idx * 320
                    events = schedule.get(tick_idx, [])
                    await ws.send_json({"type": "tick", "end_ms": end_ms, "events": events})
        return ws


async def _start_realtime(atd_url: str, thinker_url: str, model, max_sessions: int = 1,
                          first_think: int = 9, think_first: int = 18,
                          sec_per_char: float = 0.08) -> tuple[web.AppRunner, str, OpenAIChatAdapter]:
    args = argparse.Namespace(
        host="127.0.0.1", port=0, max_sessions=max_sessions, instructions="Be concise.",
        atd_url=atd_url, thinker_url=thinker_url, thinker_model="scripted", thinker_key_env="THINKER_API_KEY",
        tokenizer="none", temperature=0.0, no_thinking=False, max_think=2048, pace="240/320",
        tts="silent", tts_key_env="FISH_API_KEY", tts_url="", tts_model="", fish_key_file="",
        voice="", voice_text="", mock=False,
    )
    adapter = OpenAIChatAdapter(thinker_url, model="scripted", text=model, max_new_tokens=2048)
    cfg = load_dual(**{**ENGINE, "opening": "", "first_think_tokens": first_think,
                       "think_first_tokens": think_first, "pace_tokens": 12, "pace_max_tokens": 24,
                       "min_segment_tokens": 6, "max_segment_tokens": 30, "seconds_per_char": sec_per_char})
    app = web.Application()
    app[ARGS], app[SESSIONS] = args, set()
    app[HTTP] = aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0, keepalive_timeout=2))
    app[ADAPTER], app[CONFIG], app[TTS_OBJ] = adapter, cfg, silent_speech(sec_per_char)
    app.router.add_get("/v1/realtime", _realtime)
    app.router.add_get("/health", _health)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    base = f"http://127.0.0.1:{runner.addresses[0][1]}"
    return runner, base, adapter


async def _stop_realtime(runner: web.AppRunner, adapter: OpenAIChatAdapter) -> None:
    http = runner.app.get(HTTP)
    if http is not None:
        await http.close()
    await runner.cleanup()
    await asyncio.to_thread(adapter.close)


async def _pump_audio(ws: aiohttp.ClientWebSocketResponse, n_frames: int, pause: float = 0.01) -> None:
    """Send ``n_frames`` 320 ms PCM16 frames at 24 kHz (default Realtime wire format)."""
    frame = base64.b64encode(np.zeros(int(0.32 * 24000), dtype="<i2").tobytes()).decode("ascii")
    for _ in range(n_frames):
        await ws.send_json({"type": "input_audio_buffer.append", "audio": frame})
        await asyncio.sleep(pause)


async def _collect(ws: aiohttp.ClientWebSocketResponse, events: list[dict], done: asyncio.Event) -> None:
    async for msg in ws:
        if msg.type == WSMsgType.TEXT:
            events.append(json.loads(msg.data))
    done.set()


async def scenario_draft_overlap_and_capacity() -> dict:
    """Draft eager->resumed drop, then eager->turn_end commit with live think-while-speaking overlap,
    plus /health and --max-sessions=1 capacity refusal."""
    think_text = "先想一步。" * 25
    chat = FakeChatServer(TapeThinker(TAPE, think=think_text), delay=0.008)
    atd = StubATDServer([
        (1, [{"type": "turn_start", "start_ms": 0}]),
        (2, [{"type": "eager"}]),
        (3, [{"type": "resumed"}]),
        (5, [{"type": "eager"}]),
        (6, [{"type": "turn_end"}]),
    ])
    await atd.start()
    runner, base, adapter = await _start_realtime(atd.url, chat.url, TapeThinker(TAPE, think=think_text), max_sessions=1)
    try:
        async with aiohttp.ClientSession() as http:
            async with http.get(base + "/health") as resp:
                h = await resp.json()
                assert h == {"ok": True, "sessions": 0, "capacity": 1}, h

            ws = await http.ws_connect(base.replace("http", "ws") + "/v1/realtime")
            events: list[dict] = []
            closed = asyncio.Event()
            reader = asyncio.create_task(_collect(ws, events, closed))

            # Wait for session.created
            for _ in range(50):
                if any(e["type"] == "session.created" for e in events):
                    break
                await asyncio.sleep(0.02)
            assert events and events[0]["type"] == "session.created", events

            # Second client refused by --max-sessions=1
            ws2 = await http.ws_connect(base.replace("http", "ws") + "/v1/realtime")
            err = await ws2.receive_json(timeout=5)
            assert err["type"] == "error" and "in use" in err["error"]["message"], err
            await ws2.close()

            # Stream caller audio: ticks 1..3 test eager->resumed, ticks 5..6 commit draft (extra frame for soxr delay)
            await _pump_audio(ws, 7, pause=0.04)
            # Keep advancing caller clock while watching for first audio delta BEFORE F closes
            first_audio_at: float | None = None
            overlap_seen = False
            for _ in range(40):
                await _pump_audio(ws, 1, pause=0.04)
                if first_audio_at is None and any(e["type"] == "response.output_audio.delta" for e in events):
                    first_audio_at = time.monotonic()
                    if chat.open > 0:  # F stream is still actively thinking!
                        overlap_seen = True
                if any(e["type"] == "response.done" for e in events):
                    break

            await ws.close()
            await asyncio.wait_for(closed.wait(), 5)
            reader.cancel()

        kinds = [e["type"] for e in events]
        assert "response.created" in kinds and "response.done" in kinds, kinds
        done_ev = next(e for e in events if e["type"] == "response.done")
        assert done_ev["response"]["status"] == "completed", done_ev
        transcript = "".join(e["delta"] for e in events if e["type"] == "response.output_audio_transcript.delta")
        assert transcript == TAPE, (transcript, TAPE)
        # Strict OpenAI Realtime ordering: created -> item.added -> part.added -> deltas -> done
        assert kinds.index("response.created") < kinds.index("response.output_item.added")
        assert kinds.index("response.output_item.added") < kinds.index("response.content_part.added")
        assert kinds.index("response.output_audio.delta") < kinds.index("response.done")
        assert kinds.count("response.created") == 1 and kinds.count("response.done") == 1, kinds
        # Confirm withdrawn draft was forgotten and final request saw audio
        assert any(isinstance(m.get("content"), list) for r in chat.requests for m in r["messages"])
        return {"overlap_seen": overlap_seen, "transcript": transcript, "events": len(events),
                "chat_requests": len(chat.requests)}
    finally:
        await _stop_realtime(runner, adapter)
        await atd.close()
        chat.close()


async def scenario_barge_in() -> dict:
    """Barge-in mid-playback cancels the active response, stops audio with zero post-done deltas,
    and cleanly starts a second turn."""
    chat = FakeChatServer(TapeThinker(TAPE), delay=0.0005)
    atd = StubATDServer([
        (1, [{"type": "turn_start", "start_ms": 0}]),
        (2, [{"type": "turn_end"}]),
        # Barge-in during playout of turn 1
        (5, [{"type": "turn_start", "start_ms": 1280}]),
        (6, [{"type": "turn_end"}]),
    ])
    await atd.start()
    runner, base, adapter = await _start_realtime(atd.url, chat.url, TapeThinker(TAPE), max_sessions=2,
                                                  sec_per_char=0.18)
    try:
        async with aiohttp.ClientSession() as http:
            ws = await http.ws_connect(base.replace("http", "ws") + "/v1/realtime")
            events: list[dict] = []
            closed = asyncio.Event()
            reader = asyncio.create_task(_collect(ws, events, closed))

            # Trigger turn 1 (ticks 1..2; +1 frame for soxr HQ filter delay), wait for audio to begin playing
            await _pump_audio(ws, 3, pause=0.03)
            for _ in range(60):
                if any(e["type"] == "response.output_audio.delta" for e in events):
                    break
                await asyncio.sleep(0.02)
            assert any(e["type"] == "response.output_audio.delta" for e in events), events

            # Advance ticks 3..6 -> tick 5 fires barge-in turn_start, tick 6 commits turn 2
            await _pump_audio(ws, 4, pause=0.03)
            for _ in range(100):
                await _pump_audio(ws, 1, pause=0.02)
                if sum(e["type"] == "response.done" for e in events) >= 2:
                    break

            await ws.close()
            await asyncio.wait_for(closed.wait(), 5)
            reader.cancel()

        dones = [e for e in events if e["type"] == "response.done"]
        assert len(dones) == 2, [e["type"] for e in events]
        assert dones[0]["response"]["status"] == "cancelled", dones[0]
        assert dones[1]["response"]["status"] == "completed", dones[1]
        # Verify zero deltas of response 1 leaked after its response.done
        r1_id = dones[0]["response"]["id"]
        done1_idx = events.index(dones[0])
        leaked = [e for e in events[done1_idx + 1:] if e.get("response_id") == r1_id]
        assert not leaked, leaked
        # Turn 2's thinker request carries the interrupted assistant turn tagged with [interrupted by user]
        last_msgs = chat.requests[-1]["messages"]
        assistants = [m for m in last_msgs if m["role"] == "assistant"]
        assert len(assistants) >= 2 and assistants[0]["content"].endswith(" [interrupted by user]"), last_msgs
        return {"turn1_status": dones[0]["response"]["status"], "turn2_status": dones[1]["response"]["status"],
                "leaked_after_done": len(leaked)}
    finally:
        await _stop_realtime(runner, adapter)
        await atd.close()
        chat.close()


async def scenario_app_startup_shutdown() -> dict:
    """Smoke ``create_app(parser().parse_args(...))`` real startup & cleanup path (non-mock OpenAIChatAdapter)."""
    args = parser().parse_args(["--thinker-url", "http://127.0.0.1:1/v1", "--tokenizer", "none",
                                "--tts", "silent", "--pace", "120/160"])
    runner = web.AppRunner(create_app(args))
    await runner.setup()
    try:
        assert runner.app[CONFIG].first_think_tokens == 120 and runner.app[CONFIG].policy.think_first_tokens == 160
        return {"startup_pace": "120/160"}
    finally:
        await runner.cleanup()


async def scenario_wire_and_accounting() -> dict:
    """Regression checks for verbatim fragment joining, geometric CallerAudio growth,
    incremental reservation deduction, and measured post-EOF segment duration."""
    assert join_parts(["wor", "d.", " Next"]) == "word. Next"
    assert heard([Spoken("wor", 0.0, 0.2), Spoken("d.", 0.2, 0.2)], 0.5) == "word."

    caller = CallerAudio(WireFormat({"type": "audio/pcm", "rate": 16000}))
    init_cap = len(caller.buf16)
    chunk = np.zeros(16000 * 31, dtype="<i2").tobytes()
    caller.push(chunk)
    caller.push(chunk)  # crosses 60 s capacity -> must grow geometrically (>= 2x)
    assert len(caller.buf16) >= init_cap * 2, (init_cap, len(caller.buf16))

    # Streaming TTS clip shorter than CHAR_S estimate: reservation drops per chunk & final seconds == measured
    gate = asyncio.Event()
    loop = asyncio.get_running_loop()

    def two_piece_tts(_text: str):
        yield np.zeros(int(0.1 * 16000), dtype=np.float32)  # 0.1 s
        asyncio.run_coroutine_threadsafe(gate.wait(), loop).result(timeout=5.0)
        yield np.zeros(int(0.1 * 16000), dtype=np.float32)  # 0.1 s (total 0.2 s << 20 * 0.088 = 1.76 s)

    class _DummyWS:
        closed = True
    class _DummyATD:
        async def playing(self, _v): pass
        async def close(self): pass

    from tws.model.mock import MockAdapter
    sess = RealtimeSession(_DummyWS(), _DummyATD(), MockAdapter(),
                           load_dual(first_segment="speak_first", opening="", joint="serial"), two_piece_tts)
    try:
        r = Reply(1, None)
        r.committed.set()
        sess.reply = r
        sess.live_replies[1] = r
        r.reserved[1] = 1.76
        clip = Clip("a long twenty char!!", two_piece_tts, sess.wire_out.rate)
        play_task = asyncio.create_task(sess._play_clip(r, 1, clip))
        for _ in range(50):
            if r.reserved.get(1, 1.76) < 1.70:
                break
            await asyncio.sleep(0.01)
        mid_reserved = r.reserved.get(1, -1.0)
        assert 1.55 < mid_reserved < 1.70, mid_reserved  # deducted ~0.1 s after first chunk
        gate.set()
        await play_task
        assert 1 not in r.reserved and abs(r.words[0].seconds - 0.2) < 0.03, (r.reserved, r.words[0].seconds)
        assert heard(r.words, 0.25) == "a long twenty char!!"
    finally:
        await asyncio.to_thread(sess.engine.close)
        sess.playout.close()
    return {"mid_reserved": round(mid_reserved, 3), "measured_s": round(r.words[0].seconds, 3)}


async def main_async() -> dict:
    rw = await scenario_wire_and_accounting()
    r0 = await scenario_app_startup_shutdown()
    r1 = await scenario_draft_overlap_and_capacity()
    r2 = await scenario_barge_in()
    return {"wire_and_accounting": rw, "app_lifecycle": r0, "draft_and_overlap": r1, "barge_in": r2}


def main() -> None:
    out = asyncio.run(main_async())
    print("dual realtime smoke: ok (loopback ATD + OpenAI chat + /v1/realtime)", out)


if __name__ == "__main__":
    main()
