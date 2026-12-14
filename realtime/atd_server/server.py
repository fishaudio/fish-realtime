"""WebSocket server for Realtime1-Mini-ATD: one connection is one caller.

    python -m atd_server.server --model fishaudio/realtime1-mini-atd --port 9300 --max-sessions 12

A client streams 16 kHz PCM16 mono to ``/v1/atd/session`` and gets one JSON message for every 320 ms of it, with the model's
verdict and the turn events that follow from it. Time is counted in samples received, never by the wall clock, so a recording
can be sent as fast as the network takes it. README.md describes the protocol.
"""
from __future__ import annotations

import argparse
import asyncio
import collections
import concurrent.futures
import itertools
import json
import logging
import time

import numpy as np
import torch
from aiohttp import WSMsgType, web

from .engine import SharedModel
from .events import CHUNK_MS, SHORT, VOICE, TurnEvents

log = logging.getLogger("atd")
SAMPLE_RATE = 16000
CHUNK = SAMPLE_RATE * CHUNK_MS // 1000      # 5120 samples
LOOKAHEAD = 240                             # a chunk is complete 15 ms after its end, with its last 25 ms analysis window


class CallAudio:
    """What the client has sent: its audio, and whether the assistant was playing at each point of it."""

    def __init__(self):
        self.pcm, self.received, self.taken = bytearray(), 0, 0         # bytes not taken yet; bytes received; samples taken
        self.arrived = asyncio.Event()
        self.playing, self.changes = False, collections.deque()         # (first chunk, value) still to come

    def push(self, data: bytes) -> None:
        self.pcm += data
        self.received += len(data)
        self.arrived.set()

    async def take(self, end: int) -> np.ndarray:
        """The samples up to ``end`` that have not been taken yet, as soon as all of them are there."""
        while self.received // 2 < end:
            self.arrived.clear()
            await self.arrived.wait()
        n, self.taken = 2 * (end - self.taken), end
        samples = np.frombuffer(bytes(self.pcm[:n]), dtype="<i2").astype(np.float32) / 32768.0
        del self.pcm[:n]
        return samples

    def control(self, text: str) -> None:
        """A text message. ``playing`` counts from the first chunk that was not complete yet when it arrived."""
        message = json.loads(text)
        if not isinstance(message, dict):
            raise ValueError("expected a JSON object")
        if message.get("type") == "playing":
            if not isinstance(message.get("value"), bool):
                raise ValueError('"playing" needs a boolean "value"')
            self.changes.append((max(0, (self.received // 2 - LOOKAHEAD) // CHUNK), message["value"]))

    def playing_at(self, k: int) -> bool:
        while self.changes and self.changes[0][0] <= k:
            self.playing = self.changes.popleft()[1]
        return self.playing


class Server:
    def __init__(self, model: SharedModel, name: str, debug_probs: bool = False):
        self.model, self.name, self.debug_probs = model, name, debug_probs
        self.live: set[web.WebSocketResponse] = set()

    def app(self) -> web.Application:
        app = web.Application()
        app.add_routes([web.get("/v1/atd/session", self.session), web.get("/health", self.health)])
        app.on_shutdown.append(self.shutdown)
        return app

    async def shutdown(self, _app) -> None:
        for ws in list(self.live):
            await self.fail(ws, "shutdown", "the server is shutting down")

    async def health(self, _request) -> web.Response:
        return web.json_response({"ok": True, "model": self.name, "decode": "realtime1-mini-atd", "tick_ms": CHUNK_MS,
                                  "sessions": len(self.live), "max_sessions": self.model.max_calls})

    @staticmethod
    async def fail(ws: web.WebSocketResponse, code: str, message: str) -> None:
        if not ws.closed:
            await ws.send_json({"type": "error", "code": code, "message": message})
            await ws.close()

    async def session(self, request: web.Request) -> web.StreamResponse:
        """Every refusal is a plain HTTP answer, ``code: message``, before the upgrade."""
        rate = request.query.get("sr", str(SAMPLE_RATE))
        ws = web.WebSocketResponse(heartbeat=20, max_msg_size=64 << 20)
        if rate != str(SAMPLE_RATE):
            return web.Response(status=400, text=f"unsupported_rate: this server takes 16 kHz PCM16 mono, got sr={rate}")
        if not ws.can_prepare(request).ok:
            return web.Response(status=400, text="not_websocket: expected a WebSocket upgrade request")
        patience = time.monotonic() + 2                 # the place of a call that has just ended is free a moment later
        while (engine := self.model.open()) is None:
            if time.monotonic() > patience:
                return web.Response(status=503, text=f"capacity: all {self.model.max_calls} sessions are in use")
            await asyncio.sleep(0.05)
        # the engine's blocking steps run on a thread of this call's own, one after the other, and so does giving it back
        thread = concurrent.futures.ThreadPoolExecutor(1, "call", initializer=torch.set_num_threads, initargs=(1,))
        audio, chunks = CallAudio(), None
        try:
            await ws.prepare(request)
            self.live.add(ws)
            chunks = asyncio.create_task(self.chunks(ws, engine, thread, audio))
            async for message in ws:
                if message.type == WSMsgType.BINARY:
                    audio.push(message.data)
                elif message.type == WSMsgType.TEXT:
                    try:
                        audio.control(message.data)
                    except ValueError as e:
                        await self.fail(ws, "bad_request", str(e))
        finally:
            self.live.discard(ws)
            if chunks is not None:
                chunks.cancel()
            thread.submit(self.model.close, engine)
            thread.shutdown(wait=False)
        return ws

    async def chunks(self, ws: web.WebSocketResponse, engine, thread, audio: CallAudio) -> None:
        try:
            await self.run(ws, engine, thread, audio)
        except ConnectionError:                         # the client is gone
            pass
        except Exception as e:  # noqa: BLE001
            log.exception("a session failed")
            await self.fail(ws, "internal", f"{type(e).__name__}: {e}")

    async def run(self, ws: web.WebSocketResponse, engine, thread, audio: CallAudio) -> None:
        loop, turns = asyncio.get_running_loop(), TurnEvents()
        # the model first hears a moment of silence, as if the call had begun with it; its last chunk reaches into the audio
        await loop.run_in_executor(thread, engine.run_preroll_head)
        await loop.run_in_executor(thread, engine.run_preroll_tail, await audio.take(LOOKAHEAD))
        for k in itertools.count():
            pcm = await audio.take((k + 1) * CHUNK + LOOKAHEAD)
            started, playing = time.perf_counter(), audio.playing_at(k)
            result = await loop.run_in_executor(thread, engine.step, pcm, playing)
            p = dict(zip((SHORT[name] for name in engine.turn_names), result.probs))
            token = SHORT[result.decoded_token]
            events = turns.step(k, token, result.state_machine_rule, playing)
            if result.reset_due is not None:
                events.append(turns.context_reset(result.reset_due.reason, result.reset_due.ctx_chunks))
            message = {"type": "tick", "k": k, "end_ms": (k + 1) * CHUNK_MS, "raw": SHORT[result.raw_token], "token": token,
                       "rule": result.state_machine_rule, "p_eot": round(p["eager"] + p["turn_end"], 4),
                       "p_speak": round(sum(p[t] for t in VOICE), 4), "ms": round(1000 * (time.perf_counter() - started), 1),
                       "events": events, "agg": SHORT[result.aggregated_token], "agg_rule": result.aggregator_rule}
            if self.debug_probs:
                message["probs"] = list(result.probs)
            await ws.send_str(json.dumps(message))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="fishaudio/realtime1-mini-atd", help="a Hugging Face repository or a local copy of it")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=9300)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--max-sessions", type=int, default=12, help="calls at once; each reserves 0.6 GB of GPU memory")
    ap.add_argument("--debug-probs", action="store_true", help="add the eight probabilities to every tick")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    model = SharedModel(args.model, args.max_sessions, args.device)
    log.info("ready for %d calls", args.max_sessions)
    web.run_app(Server(model, args.model, args.debug_probs).app(), host=args.host, port=args.port, access_log=None)


if __name__ == "__main__":
    main()
