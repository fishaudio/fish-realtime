"""Online voice conversation with the dual-stream system: browser AudioWorklets talk to ``VoiceService``.

Frames (browser side):
- browser -> service: binary 16 kHz PCM16 mono; JSON ``played`` (rendered samples), ``ping``, ``end``
  (reason ``user_end``; flushes final STT transcript before closing), ``pace`` (``PACES``), ``log``.
- service -> browser: binary 16-byte header (generation, segment, sample offset, count; ``<IIII``) + PCM16;
  JSON ``ready``, ``busy`` / ``broken`` / ``offline``, ``events``, ``transcript`` (display/record only,
  ``dual/stt.py``), ``cancel``, ``pong``, ``end``.

``VoiceService`` owns one conversation slot (``claim`` before any await -> ``serve`` -> ``_finish``) and
exposes ``LocalConnection`` (``/ws``). Reset timeout or hung join marks the service ``broken``.
SIGTERM/SIGINT finish and save any claimed or active conversation first. Records go under
``<out-root>/<date-time>-<id>/`` (``events.jsonl``, ``turns.json``, ``conversation.wav``, ``tts/``,
``atd_ticks.jsonl``, ``client.jsonl``, ``transcript.jsonl``, ``meta.json``).

    python -m tws.dual.web --engine http://127.0.0.1:30112 \\
        --checkpoint fishaudio/realtime1-mini-thinker \\
        --atd-url ws://127.0.0.1:9300/v1/atd/session
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import secrets
import signal
import struct
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np
from aiohttp import WSMsgType, web

from tws.dual.browser import BrowserMic, BrowserPlayer, pcm16
from tws.dual.live import LiveSession
from tws.dual.media import RATE, Clock, PCMPlayer, Timeline
from tws.dual.stt import FishStt

PAGE = Path(__file__).with_name("web.html")
OUT_ROOT = "recordings"
HEADER = struct.Struct("<IIII")  # generation, segment, sample offset in the generation, sample count
# The first substantive A call of a turn: once F has at least the first number of tokens up to a sentence end,
# or at the second number without one (``pace.Pace``; ``config.ENGINE`` is 240/320).
PACES = {"240/320": (240, 320), "120/160": (120, 160), "80/120": (80, 120)}


def set_pace(live: LiveSession, preset: str) -> None:
    """Turns started from now on use ``preset``: a turn takes the session's config with its ``turn_start``
    (under the session lock, so the ``pace`` event and the next ``turn_start`` are in order)."""
    need, cap = PACES[preset]
    with live.lock:
        config = dataclasses.replace(live.config, first_think_tokens=need,
                                     policy=dataclasses.replace(live.config.policy, think_first_tokens=cap)).validate()
        live.config = live.engine.config = config
        live.log("pace", preset=preset, first_think_tokens=need, think_first_tokens=cap)

NewSession = Callable[[Clock, Callable[[Timeline], PCMPlayer]], LiveSession]


class LocalConnection:
    def __init__(self, ws: web.WebSocketResponse, info: dict) -> None:
        self.ws, self.info = ws, info

    async def send_bytes(self, data: bytes) -> None:
        await self.ws.send_bytes(data)

    async def send_json(self, obj: dict) -> None:
        await self.ws.send_str(json.dumps(obj, ensure_ascii=False))

    async def receive(self) -> tuple[str, Any] | None:
        while True:
            msg = await self.ws.receive()
            if msg.type == WSMsgType.BINARY:
                return "bytes", msg.data
            if msg.type != WSMsgType.TEXT:
                return None
            try:
                obj = json.loads(msg.data)
            except ValueError:
                continue
            if isinstance(obj, dict):
                return "json", obj

    async def close(self) -> None:
        await self.ws.close()


@dataclasses.dataclass
class _Conversation:
    id: str
    conn: Any
    started: float
    live: LiveSession | None = None
    mic: BrowserMic | None = None
    thread: threading.Thread | None = None
    out: asyncio.Queue | None = None
    client: list = dataclasses.field(default_factory=list)
    stt: Any = None
    user_end: bool = False  # the browser asked to end
    transcript: list = dataclasses.field(default_factory=list)
    sent: int = 0  # session events already pushed
    until: float | None = None
    error: str = ""
    start_error: str = ""  # transient start failure (service stays idle)


class VoiceService:
    def __init__(self, new_session: NewSession, atd=None, out_root: str | Path = OUT_ROOT, info: dict | None = None,
                 max_seconds: float = 900.0, idle_seconds: float = 180.0, reset_timeout: float = 60.0,
                 join_timeout: float = 60.0, mic_args: dict | None = None, stt_factory: Callable | None = None) -> None:
        self.new_session, self.atd, self.out_root = new_session, atd, Path(out_root)
        self.stt_factory = stt_factory  # on_text -> an STT session (start / feed / close), or None
        self.info = {**(info or {}), "max_seconds": max_seconds, "idle_seconds": idle_seconds}
        self.max_seconds, self.idle_seconds = max_seconds, idle_seconds
        self.reset_timeout, self.join_timeout = reset_timeout, join_timeout
        self.mic_args = mic_args or {}
        self.state, self.broken_reason, self.closing = "idle", "", False  # idle | busy | broken
        self.current: _Conversation | None = None
        self._slot_done: asyncio.Event | None = None  # covers claim() through serve()/_finish() for shutdown()
        self.saved: list[Path] = []  # record directories, in order

    def claim(self) -> str | None:
        """Take the conversation slot (event-loop thread, no await in between); else why not."""
        if self.closing:
            return "offline"
        if self.state != "idle":
            return self.state
        self.state, self._slot_done = "busy", asyncio.Event()
        return None

    def release_claim(self) -> None:
        """Undo ``claim()`` when the connection failed before ``serve()`` began."""
        if self.current is None:
            if self.state == "busy":
                self.state = "idle"
            if self._slot_done is not None:
                self._slot_done.set()

    def _break(self, reason: str) -> None:
        self.state, self.broken_reason = "broken", reason
        print(f"voice service broken: {reason}", flush=True)

    async def serve(self, conn) -> None:
        """Run one conversation on ``conn``; the slot was claimed with ``claim``."""
        c = _Conversation(datetime.now().strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3), conn, time.time())
        self.current = c
        try:
            if await self._start(c):
                await self._converse(c)
        finally:
            try:
                await self._finish(c)
            finally:
                if self.current is c:
                    self.current = None
                if self._slot_done is not None:
                    self._slot_done.set()

    async def shutdown(self) -> None:
        """Take no new conversation; wait until any claimed or running conversation ends and is saved."""
        self.closing = True
        if self._slot_done is not None:
            await self._slot_done.wait()

    async def _start(self, c: _Conversation) -> bool:
        if self.closing:
            return False
        if self.atd is not None:
            try:  # on a timeout the reset may still run: never hand that turn taking to anyone
                await asyncio.wait_for(asyncio.to_thread(self.atd.reset), self.reset_timeout)
            except asyncio.TimeoutError as e:
                self._break(f"turn-taking reset timed out after {self.reset_timeout:.0f} s")
                c.error = traceback.format_exc()[-4000:]
                return False
            except Exception as e:  # fast failure (refused / 503 / restart): keep service idle for retry
                c.start_error = f"turn-taking reset failed: {type(e).__name__}: {e}"
                c.error = traceback.format_exc()[-4000:]
                return False
        if self.closing:
            return False
        loop, c.out = asyncio.get_running_loop(), asyncio.Queue()

        def send_pcm(g: int, segment: int, offset: int, pcm: np.ndarray) -> None:
            frame = HEADER.pack(g, segment, offset, len(pcm)) + pcm16(pcm)
            loop.call_soon_threadsafe(c.out.put_nowait, frame)

        def send_cancel(g: int) -> None:
            loop.call_soon_threadsafe(c.out.put_nowait, {"type": "cancel", "generation": g})

        clock = Clock()
        c.live = self.new_session(clock, lambda timeline: BrowserPlayer(timeline, send_pcm, send_cancel))
        c.mic = BrowserMic(clock, **self.mic_args)
        if self.stt_factory is not None:
            try:
                c.stt = self.stt_factory(lambda *a: self._transcript(c, *a))
                c.stt.start()
            except Exception as e:  # no transcript, the conversation goes on
                c.stt = None
                self._transcript(c, "failed", None, f"{type(e).__name__}: {e}"[:200], None, None)
        c.thread = threading.Thread(target=self._coordinate, args=(c,), name="voice-session", daemon=True)
        c.thread.start()
        await c.conn.send_json({"type": "ready", "session": c.id, "rate": RATE, "info": self.info})
        return True

    def _coordinate(self, c: _Conversation) -> None:
        try:
            c.until = c.live.run(c.mic, max_seconds=self.max_seconds)
        except BaseException:
            c.error = traceback.format_exc()[-4000:]

    def _push_events(self, c: _Conversation) -> None:
        events = c.live.events[c.sent:]
        if events:
            c.sent += len(events)
            c.out.put_nowait({"type": "events", "events": events})

    async def _close_stt(self, c: _Conversation) -> None:
        if c.stt is not None:  # the last piece's commit is waited for briefly (close is idempotent)
            try:
                await asyncio.wait_for(c.stt.close(), 3.0)
            except Exception:
                pass

    def _transcript(self, c: _Conversation, kind: str, turn, text: str, start_ms, end_ms) -> None:
        t0 = c.mic.t0 if c.mic is not None else None
        at = lambda ms: round(t0 + ms / 1000, 3) if t0 is not None and isinstance(ms, (int, float)) else None
        row = {"t": round(c.live.clock.now(), 3), "kind": kind, "turn": turn, "text": text,
               "start": at(start_ms), "end": at(end_ms)}
        c.transcript.append(row)
        c.out.put_nowait({"type": "transcript", **row})

    async def _converse(self, c: _Conversation) -> None:
        live, mic, now = c.live, c.mic, c.live.clock.now

        async def receive() -> None:
            while (frame := await c.conn.receive()) is not None:
                kind, data = frame
                if kind == "bytes":
                    mic.push(data)
                    if c.stt is not None and not mic.exhausted:  # the STT clock is the microphone's
                        c.stt.feed(data[: len(data) & ~1])
                    continue
                kind = data.get("type")
                if kind == "played":
                    live.player.ack(data.get("generation"), data.get("samples"))
                elif kind == "end":
                    c.user_end = True
                elif kind == "pace" and isinstance(data.get("preset"), str) and data["preset"] in PACES:
                    set_pace(live, data["preset"])
                elif kind == "ping":
                    c.out.put_nowait({"type": "pong", "id": data.get("id"), "t": data.get("t")})
                c.client.append({**{("client_t" if k == "t" else k): v for k, v in data.items()}, "t": round(now(), 3)})

        async def send() -> None:
            while (item := await c.out.get()) is not None:
                await (c.conn.send_bytes(item) if isinstance(item, bytes) else c.conn.send_json(item))

        async def pump() -> None:  # until the session stops (its cleanup is then waited for, bounded)
            busy = mic.started  # idle: neither the user's voice nor an answer for idle_seconds
            while c.thread.is_alive() and live.stopping is None:
                self._push_events(c)
                # supervised here too: the coordinating thread may be stuck in a turn-taking call
                reason = ("shutdown" if self.closing else None) or ("user_end" if c.user_end else None) \
                    or mic.expired(now()) \
                    or ("max_seconds" if now() > self.max_seconds else None)
                if live.active is not None:
                    busy = now()
                elif reason is None and now() - max(busy, mic.last_voice or 0.0) > self.idle_seconds:
                    reason = "idle"
                if reason is not None:
                    await asyncio.to_thread(live.stop, reason)
                await asyncio.sleep(0.05)

        tasks = {asyncio.create_task(f()): f.__name__ for f in (receive, send, pump)}
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if not any(tasks[t] == "pump" for t in done):  # the browser left, or a send failed
            c.client.append({"t": round(now(), 3), "type": "disconnected"})
            await asyncio.to_thread(live.stop, "disconnected")
        mic.close(live.stopping or "disconnected")  # no more audio is taken
        await self._close_stt(c)  # the last words go out now, before the model and speech wind down
        await asyncio.to_thread(c.thread.join, self.join_timeout)
        if c.thread.is_alive():
            self._break(f"conversation {c.id} did not stop within {self.join_timeout:.0f} s")
        else:
            self._push_events(c)
            c.out.put_nowait({"type": "end", "reason": live.stopping})
            c.out.put_nowait(None)  # sentinel: wait for the tail frames to actually finish sending
            sender = next(t for t in tasks if tasks[t] == "send")
            try:
                await asyncio.wait_for(asyncio.shield(sender), 2.0)
            except Exception:
                pass
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _finish(self, c: _Conversation) -> None:
        if c.thread is not None and c.thread.is_alive() and self.state != "broken":  # ended before ``_converse`` ran
            c.mic.close("disconnected")
            await asyncio.to_thread(c.live.stop, "disconnected")
            await asyncio.to_thread(c.thread.join, self.join_timeout)
            if c.thread.is_alive():
                self._break(f"conversation {c.id} did not stop within {self.join_timeout:.0f} s")
        stopped = c.thread is None or not c.thread.is_alive()
        await self._close_stt(c)
        if stopped and self.atd is not None and hasattr(self.atd, "disconnect"):
            try:  # release per-conversation ATD server slot immediately between calls
                await asyncio.to_thread(self.atd.disconnect)
            except Exception:
                pass
        if c.live is not None or self.state == "broken" or c.start_error:
            try:
                await asyncio.to_thread(self._save, c, stopped)
            except Exception:
                print(f"saving conversation {c.id} failed:\n{traceback.format_exc()}", flush=True)
        try:
            if self.state == "broken":
                await c.conn.send_json({"type": "broken", "reason": self.broken_reason})
            elif c.start_error:
                await c.conn.send_json({"type": "end", "reason": "reset_failed", "detail": c.start_error})
            elif c.live is None and self.closing:
                await c.conn.send_json({"type": "offline"})
            await c.conn.close()
        except Exception:
            pass
        if self.state == "busy":
            self.state = "idle"

    def _save(self, c: _Conversation, complete: bool) -> None:
        out = self.out_root / c.id
        out.mkdir(parents=True, exist_ok=True)
        live = c.live
        if live is not None and complete:
            until = c.until if c.until is not None else live.clock.now()
            if c.mic is not None and c.mic.t0 is not None:  # every received sample, wherever the turn taking got
                heard = c.mic.recording()
                live.timeline.replace(0, c.mic.t0, heard)
                until = max(until, c.mic.t0 + len(heard) / RATE)
            live.save(out, until)
        else:  # the coordinating thread is stuck (a snapshot of the events), or there was no session
            events = list(live.events) if live is not None else []
            (out / "events.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in events))
        if self.atd is not None and live is not None:
            rows = list(self.atd.ticks)
            (out / "atd_ticks.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        (out / "client.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in list(c.client)))
        (out / "transcript.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in list(c.transcript)))
        meta = {"session": c.id, "started": datetime.fromtimestamp(c.started).isoformat(timespec="seconds"),
                "ended": datetime.now().isoformat(timespec="seconds"),
                "reason": live.stopping if live is not None else "reset_failed", "error": c.error,
                "complete": complete and live is not None, "service_state": self.state,
                "connection": getattr(c.conn, "info", {}), "info": self.info,
                "config": dataclasses.asdict(live.config) if live is not None else None,
                "status": dict(live.status) if live is not None else {},
                "session_seconds": round(c.until, 3) if c.until is not None else None,
                "mic_chunks": c.mic.made if c.mic else 0,
                "mic_samples": sum(map(len, c.mic.heard)) if c.mic else 0,
                "acks_rejected": getattr(live.player, "rejected", 0) if live is not None else 0,
                "stt": getattr(c.stt, "status", None)}
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2, default=str))
        self.saved.append(out)
        print(f"conversation {c.id} saved to {out} ({meta['reason']})", flush=True)


def make_app(service: VoiceService) -> web.Application:
    async def page(request: web.Request) -> web.FileResponse:
        return web.FileResponse(PAGE)

    async def info(request: web.Request) -> web.Response:
        return web.json_response(service.info)

    async def health(request: web.Request) -> web.Response:
        return web.json_response({"state": service.state, "pid": os.getpid()})

    async def ws(request: web.Request) -> web.WebSocketResponse:
        why = service.claim()  # before any await
        sock = web.WebSocketResponse(heartbeat=20.0)
        try:
            await sock.prepare(request)
        except BaseException:
            if why is None:
                service.release_claim()
            raise
        if why is not None:
            await sock.send_json({"type": why, "reason": service.broken_reason})
            await sock.close()
            return sock
        await service.serve(LocalConnection(sock, {"transport": "local", "ua": request.headers.get("User-Agent", "")}))
        return sock

    app = web.Application()
    app.add_routes([web.get("/", page), web.get("/info", info), web.get("/health", health), web.get("/ws", ws)])
    return app


def real_service(args) -> tuple[VoiceService, list]:
    """Build ``VoiceService`` from CLI args (``--mock`` for local CPU preview, or SGLang ``--engine``)."""
    from tws.dual.atd import ATDTurnTaking
    from tws.dual.config import ENGINE, load_dual
    from tws.dual.demo import silent_speech, warm_up
    from tws.dual.fish_tts import build_tts
    from tws.model.mock import MockAdapter
    from tws.model.remote import RemoteAdapter

    closables: list = []
    if args.mock:
        atd, adapter = None, MockAdapter()
        config = load_dual(first_segment="speak_first", opening="", think_mode="always", joint="serial")
        speech = silent_speech(0.05)
        model_name, speech_name = "mock", "silent"
    else:
        if not args.engine:
            raise SystemExit("Pass --engine URL (or --mock for a local CPU demo without a model server).")
        atd = ATDTurnTaking(args.atd_url) if args.turn_taking == "atd" else None
        adapter = RemoteAdapter.connect(args.engine, args.checkpoint, max_new_tokens=max(2048, args.max_think + 1))
        config = load_dual(max_think_tokens=args.max_think, **ENGINE)
        speech = build_tts(args.tts, args.tts_url, args.tts_model, args.voice, args.voice_text,
                           args.tts_key_env, args.fish_key_file)
        closables.extend(x for x in (atd, speech, adapter) if x is not None)
        warm_up(adapter, config, np.zeros(RATE, dtype=np.float32))
        if atd is not None:
            atd.wait_ready()
        model_name, speech_name = Path(args.checkpoint.rstrip("/")).name, speech.name

    def new_session(clock: Clock, player_factory) -> LiveSession:
        live = LiveSession(adapter, config, speech, clock, turntaking=atd,
                           record=args.record, player_factory=player_factory)
        if atd is not None:
            atd.answering = live.replying
        return live

    info = {"model": model_name, "speech": speech_name,
            "turn_taking": "Realtime1-Mini-ATD" if atd is not None else "Energy VAD",
            "transcript": "Fish 实时转写" if args.stt else "关闭",
            "opening": config.opening, "think_mode": config.think_mode}
    stt = (lambda on_text: FishStt(args.fish_key_file, on_text, key_env=args.tts_key_env)) if args.stt else None
    return VoiceService(new_session, atd, args.out_root, info, stt_factory=stt), closables


async def serve_forever(service: VoiceService, host: str, port: int) -> None:
    """Serve until SIGTERM / SIGINT: the current conversation is ended and saved before exit."""
    runner = web.AppRunner(make_app(service))
    await runner.setup()
    await web.TCPSite(runner, host, port).start()
    print(f"voice service on http://{host}:{port}", flush=True)
    loop, stop = asyncio.get_running_loop(), asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    try:
        await stop.wait()
        print("shutting down: the current conversation ends and is saved first", flush=True)
        await service.shutdown()
    finally:
        await runner.cleanup()
        print("voice service stopped", flush=True)


def main() -> None:
    from tws.dual.atd import DEFAULT_ATD_URL

    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--engine", default="", help="SGLang-compatible server URL exposing /generate")
    p.add_argument("--mock", action="store_true", help="run locally on CPU with MockAdapter and silent audio")
    p.add_argument("--checkpoint", default=os.environ.get("TWS_MODEL", "fishaudio/realtime1-mini-thinker"))
    p.add_argument("--turn-taking", choices=["atd", "vad"], default="atd")
    p.add_argument("--atd-url", default=os.environ.get("ATD_URL", DEFAULT_ATD_URL))
    p.add_argument("--max-think", type=int, default=8192)
    p.add_argument("--tts", choices=["server", "fish"], default="server")
    for flag in ("--tts-url", "--tts-model", "--fish-key-file", "--voice", "--voice-text"):
        p.add_argument(flag, default="")
    p.add_argument("--tts-key-env", default="FISH_API_KEY")
    p.add_argument("--stt", action="store_true", help="enable live user STT transcript via Fish Audio ASR")
    p.add_argument("--no-record", dest="record", action="store_false", help="skip recording audio to disk")
    p.add_argument("--out-root", default=OUT_ROOT)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    service, closables = real_service(args)
    try:
        asyncio.run(serve_forever(service, args.host, args.port))
    finally:
        for obj in closables:
            getattr(obj, "close", lambda: None)()


if __name__ == "__main__":
    main()
