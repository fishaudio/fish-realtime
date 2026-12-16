"""Loopback WebSocket test for ``tws.dual.atd.ATDTurnTaking`` against ``realtime/atd_server`` protocol.

    python -m tests.atd_ws
"""

from __future__ import annotations

import asyncio
import json
import threading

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
    finally:
        atd.close()
        loop, ev = stop_ev[0]
        loop.call_soon_threadsafe(ev.set)
        t.join(5.0)
    return {"atd_ws": "ok"}


def check_speech_server_tts() -> dict:
    """Verify ``SpeechServerTTS`` against a loopback ``/v1/audio/speech`` server using ``../realtime/voices/agent.wav``."""
    from tws.dual.fish_tts import DEFAULT_VOICE, SpeechServerTTS

    assert DEFAULT_VOICE.is_file(), f"missing {DEFAULT_VOICE}"
    seen_req: list[dict] = []
    ready = threading.Event()
    port_box: list[int] = []
    stop_ev: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    async def run_server() -> None:
        async def speech(req):
            seen_req.append(await req.json())
            r = web.StreamResponse()
            await r.prepare(req)
            # 0.5 s of 44.1 kHz PCM16 streamed in 3 pieces
            pcm = np.full(22050, 1000, dtype="<i2")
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
        assert seen_req and seen_req[0]["input"] == "Hello world." and seen_req[0]["ref_text"], seen_req
        assert seen_req[0]["ref_audio"].startswith("data:audio/wav;base64,"), seen_req[0]["ref_audio"][:40]
        assert 7500 <= total <= 8500, f"expected ~8000 samples (0.5 s @ 16 kHz), got {total}"
    finally:
        tts.close()
        loop, ev = stop_ev[0]
        loop.call_soon_threadsafe(ev.set)
        t.join(5.0)
    return {"speech_server_tts": total}


def main() -> None:
    print("atd ws & tts smoke: ok", {**check_atd_ws_client(), **check_speech_server_tts()})


if __name__ == "__main__":
    main()
