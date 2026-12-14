"""Local stand-in for the real-time speech APIs the FDB client talks to (OpenAI GA Realtime, Higgs Realtime, Fish Audio
Realtime, the Sophon-Realtime v2 gateway and MOSS-Live), for tests: no network, no keys, no model.

It speaks just enough of each protocol to take a client session through its handshake, plays a fixed reply script
keyed to how much input audio has arrived (so the script runs at the same points of the client's own timeline every
time), and records everything the client sends with its arrival time.

    async with MockRealtimeServer("openai") as server:
        ...                                # point a client at server.url (ws://127.0.0.1:<port>/v1/realtime)
    session = server.sessions[0]           # .path, .headers, .messages
    stream = client_stream(session, "openai")   # {"controls": [...], "frames": [(t, pcm bytes), ...]}

The reply script (seconds of input audio received -> what the server does):

    0.30  reply A: 4 x 0.1 s of audio, sent at once (queued by the client's player)
    0.60  barge-in while A plays (OpenAI style: speech_started then response.done cancelled; MOSS: input.speech.started,
          response.audio.stop and response.interrupted), then one late 0.1 s chunk of A that the client must drop
    0.80  speech stopped
    1.00  reply B: 3 x 0.1 s of audio, then the reply's end

Standalone (records every session as JSON lines; binary audio base64-encoded):

    python tests/parity/mock_realtime_server.py --provider moss --port 18765 --record sessions.jsonl
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

IN_RATE = {"openai": 24000, "fish": 24000, "higgs": 16000, "moss": 16000, "sophon": 16000}
OUT_RATE = 24000
CHUNK_S = 0.1
CHUNK_BYTES = int(OUT_RATE * CHUNK_S) * 2
PROVIDERS = tuple(IN_RATE)

SCRIPT = [
    (0.30, "reply", {"rid": "A", "chunks": 4, "freq": 440.0, "done": False}),
    (0.60, "barge_in", {"rid": "A", "freq": 440.0}),
    (0.80, "speech_stopped", {}),
    (1.00, "reply", {"rid": "B", "chunks": 3, "freq": 660.0, "done": True}),
]


def tone(freq: float, index: int) -> bytes:
    """0.1 s of a sine at ``freq`` (chunk ``index`` of a reply), PCM16 at OUT_RATE; deterministic."""
    n = int(OUT_RATE * CHUNK_S)
    t = (np.arange(n) + index * n) / OUT_RATE
    return (np.sin(2 * np.pi * freq * t) * 8000).astype("<i2").tobytes()


@dataclass
class Session:
    path: str
    headers: Dict[str, str]
    messages: List[Dict[str, Any]] = field(default_factory=list)  # {"t", "kind": "json"|"binary", "data"}
    audio_bytes: int = 0


class MockRealtimeServer:
    def __init__(self, provider: str, host: str = "127.0.0.1", port: int = 0, script=None, on_close=None) -> None:
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}")
        self.on_close = on_close  # called with each Session when its connection ends
        self.provider = provider
        self.host = host
        self.port = port
        self.script = SCRIPT if script is None else script
        self.sessions: List[Session] = []
        self._server = None

    @property
    def url(self) -> str:
        return f"ws://{self.host}:{self.port}/v1/realtime"

    async def __aenter__(self) -> "MockRealtimeServer":
        from websockets.asyncio.server import serve

        self._server = await serve(self._handler, self.host, self.port, max_size=None)
        self.port = self._server.sockets[0].getsockname()[1]
        return self

    async def __aexit__(self, *exc: Any) -> None:
        self._server.close()
        await self._server.wait_closed()

    # ------------------------------------------------------------------ protocol
    async def _handler(self, ws: Any) -> None:
        sess = Session(path=ws.request.path, headers={k.lower(): v for k, v in ws.request.headers.raw_items()})
        self.sessions.append(sess)
        p = self.provider
        rate = IN_RATE[p]
        step = 0
        if p in ("openai", "fish", "sophon"):
            await self._send(ws, {"type": "session.created", "event_id": "evt_0",
                                  "session": {"id": f"sess_mock_{len(self.sessions)}", "type": "realtime"}})
        try:
            async for msg in ws:
                now = time.monotonic()
                n_audio = 0
                if isinstance(msg, (bytes, bytearray)):
                    sess.messages.append({"t": now, "kind": "binary", "data": bytes(msg)})
                    n_audio = len(msg) if p == "moss" else 0
                else:
                    obj = json.loads(msg)
                    sess.messages.append({"t": now, "kind": "json", "data": obj})
                    if obj.get("type") == "input_audio_buffer.append":
                        n_audio = len(base64.b64decode(obj.get("audio") or ""))
                    else:
                        if await self._control(ws, obj, sess):
                            return
                sess.audio_bytes += n_audio
                while step < len(self.script) and sess.audio_bytes / (2 * rate) >= self.script[step][0]:
                    _, action, args = self.script[step]
                    await getattr(self, f"_{action}")(ws, sess, **args)
                    step += 1
        except Exception:  # noqa: BLE001 - the client closing mid-script is normal
            pass
        finally:
            if self.on_close is not None:
                self.on_close(sess)

    async def _send(self, ws: Any, obj: Dict[str, Any]) -> None:
        await ws.send(json.dumps(obj))

    async def _control(self, ws: Any, obj: Dict[str, Any], sess: Session) -> bool:
        """Answer a handshake message; True when the session is over."""
        p = self.provider
        if p == "moss":
            act = obj.get("action")
            if act == "attach_session":
                await self._send(ws, {"action": "session_attached", "data": {"session_id": f"moss_mock_{len(self.sessions)}"}})
            elif act == "media.configure":
                await self._send(ws, {"action": "media.configured", "data": {"output_audio": obj.get("output_audio")}})
            elif act == "session.update":
                await self._send(ws, {"action": "session.updated", "data": {"reply_language": "en"}})
            elif act == "session.close":
                await self._send(ws, {"action": "session.closed", "data": {"usage": {"audio_in_s": sess.audio_bytes / 32000}}})
                await ws.close()
                return True
            return False
        if obj.get("type") != "session.update":
            return False
        sent = obj.get("session") or {}
        sid = f"sess_mock_{len(self.sessions)}"
        if p == "openai":
            voice = ((sent.get("audio") or {}).get("output") or {}).get("voice", "default")
            echo = {"id": sid, "type": "realtime", "model": "mock", "output_modalities": ["audio"],
                    "instructions": "mock default instructions",
                    "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                                        "turn_detection": {"type": "server_vad", "silence_duration_ms": 500}},
                              "output": {"format": {"type": "audio/pcm", "rate": 24000}, "voice": voice}}}
            await self._send(ws, {"type": "session.updated", "session": echo})
        elif p == "higgs":  # Higgs acks the first update with session.created
            await self._send(ws, {"type": "session.created", "session": {**sent, "id": sid}})
        elif p == "fish":
            audio = sent.get("audio") or {}
            echo = {"id": sid, "output_modalities": ["audio"],
                    "audio": {"input": {"format": (audio.get("input") or {}).get("format"),
                                        "turn_detection": {"type": "semantic_vad", "eagerness": "auto"}},
                              "output": {"format": (audio.get("output") or {}).get("format"), "voice": None}}}
            await self._send(ws, {"type": "session.updated", "session": echo})
        elif p == "sophon":
            await self._send(ws, {"type": "session.updated", "session": {"turn_detection": {"type": "server_vad"}}})
        return False

    async def _reply(self, ws: Any, sess: Session, rid: str, chunks: int, freq: float, done: bool) -> None:
        if self.provider == "moss":
            await self._send(ws, {"action": "response.created", "data": {"run_id": rid, "kind": "reply"}})
            await self._send(ws, {"action": "response.audio.started", "data": {"run_id": rid, "kind": "reply"}})
            for i in range(chunks):
                await self._send(ws, {"action": "response.audio.context", "data": {"run_id": rid}})
                await ws.send(tone(freq, i))
            if done:
                await self._send(ws, {"action": "response.audio.done", "data": {"run_id": rid}})
                await self._send(ws, {"action": "response.ended", "data": {"run_id": rid, "status": "completed"}})
            return
        await self._send(ws, {"type": "response.created", "response": {"id": rid, "status": "in_progress"}})
        for i in range(chunks):
            await self._send(ws, self._delta(rid, tone(freq, i)))
        if done:
            await self._send(ws, {"type": "response.done", "response": {
                "id": rid, "status": "completed",
                "usage": {"total_tokens": 12, "input_token_details": {"audio_tokens": 7, "cached": False}}}})

    def _delta(self, rid: str, pcm: bytes) -> Dict[str, Any]:
        e = {"type": "response.output_audio.delta", "response_id": rid, "delta": base64.b64encode(pcm).decode()}
        if self.provider != "sophon":  # the Sophon gateway's deltas carry response_id only
            e["item_id"] = f"item_{rid}"
        return e

    async def _barge_in(self, ws: Any, sess: Session, rid: str, freq: float) -> None:
        heard_ms = int(sess.audio_bytes / (2 * IN_RATE[self.provider]) * 1000)
        if self.provider == "moss":
            await self._send(ws, {"action": "input.speech.started", "data": {}})
            await self._send(ws, {"action": "response.audio.stop", "data": {"run_id": rid, "reason": "barge_in"}})
            await self._send(ws, {"action": "response.interrupted", "data": {"run_id": rid}})
            await self._send(ws, {"action": "response.audio.context", "data": {"run_id": rid}})
            await ws.send(tone(freq, 9))  # late audio of the interrupted reply
            return
        await self._send(ws, {"type": "input_audio_buffer.speech_started", "audio_start_ms": heard_ms})
        await self._send(ws, self._delta(rid, tone(freq, 9)))  # late audio of the interrupted reply
        await self._send(ws, {"type": "response.done", "response": {"id": rid, "status": "cancelled"}})

    async def _speech_stopped(self, ws: Any, sess: Session) -> None:
        if self.provider == "moss":
            await self._send(ws, {"action": "input.speech.stopped", "data": {}})
            return
        heard_ms = int(sess.audio_bytes / (2 * IN_RATE[self.provider]) * 1000)
        await self._send(ws, {"type": "input_audio_buffer.speech_stopped", "audio_end_ms": heard_ms})


# ---------------------------------------------------------------------- what the client sent
VOLATILE = ("event_id",)


def client_stream(session: Session, provider: str) -> Dict[str, Any]:
    """Split a recorded session into control messages and input audio frames.

    controls: [{"frames_before": n, "msg": json without event ids}] in arrival order;
    frames: [(arrival time, pcm bytes)] (MOSS: binary frames; others: decoded input_audio_buffer.append).
    """
    controls, frames = [], []
    for m in session.messages:
        if m["kind"] == "binary":
            if provider == "moss":
                frames.append((m["t"], m["data"]))
            else:
                controls.append({"frames_before": len(frames), "msg": {"binary_bytes": len(m["data"])}})
            continue
        obj = m["data"]
        if obj.get("type") == "input_audio_buffer.append":
            frames.append((m["t"], base64.b64decode(obj.get("audio") or "")))
            continue
        controls.append({"frames_before": len(frames), "msg": {k: v for k, v in obj.items() if k not in VOLATILE}})
    return {"controls": controls, "frames": frames}


def pacing(frames: List[tuple], chunk_s: float) -> Dict[str, float]:
    """Arrival offsets of the frames against the ideal i * chunk_s (seconds)."""
    if not frames:
        return {"n": 0, "max_dev_s": 0.0, "mean_dev_s": 0.0, "span_s": 0.0}
    t0 = frames[0][0]
    dev = [abs((t - t0) - i * chunk_s) for i, (t, _) in enumerate(frames)]
    return {"n": len(frames), "max_dev_s": max(dev), "mean_dev_s": sum(dev) / len(dev), "span_s": frames[-1][0] - t0}


# ---------------------------------------------------------------------- standalone
def _jsonable(session: Session) -> Dict[str, Any]:
    msgs = [{"t": m["t"], "kind": m["kind"],
             "data": base64.b64encode(m["data"]).decode() if m["kind"] == "binary" else m["data"]}
            for m in session.messages]
    return {"path": session.path, "headers": {k: v for k, v in session.headers.items() if k != "authorization"},
            "has_authorization": "authorization" in session.headers, "messages": msgs}


async def _main(args: argparse.Namespace) -> None:
    def record(session: Session) -> None:
        if args.record:
            with open(args.record, "a") as f:
                f.write(json.dumps(_jsonable(session)) + "\n")

    async with MockRealtimeServer(args.provider, args.host, args.port, on_close=record) as server:
        print(f"mock {args.provider} server at {server.url}", flush=True)
        await asyncio.Event().wait()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--provider", required=True, choices=PROVIDERS)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=0)
    ap.add_argument("--record", help="append finished sessions to this JSON-lines file")
    try:
        asyncio.run(_main(ap.parse_args()))
    except KeyboardInterrupt:
        pass
