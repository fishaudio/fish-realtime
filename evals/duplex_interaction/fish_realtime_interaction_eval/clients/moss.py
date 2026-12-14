"""MOSS-Live's own real-time protocol: JSON messages carry an ``action`` field, audio travels as binary frames
(16 kHz PCM16 up, 24 kHz PCM16 down). No delegation.

Handshake: attach_session (no delegation) -> media.configure (server-side playback, pcm16 output) -> session.update
(standby off, no wake word, English replies; scenario and instructions left at the API defaults) -> microphone on.
Every binary audio frame is preceded by a ``response.audio.context`` naming the reply (run_id) it belongs to. Whether
the model yields the floor is the server's (semantic) decision: ``response.audio.stop`` / ``response.interrupted``
stop that reply and erase its queued audio; ``input.speech.started`` is only recorded.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Dict, Optional

from fish_realtime_interaction_eval.clients.base import FatalRunError, Provider, SessionError


class MossProvider(Provider):
    binary_audio = True

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.next_run: Optional[str] = None
        self.runs: Dict[str, Dict[str, Any]] = {}
        self.usage: Optional[Dict[str, Any]] = None
        self.closed = asyncio.Event()

    async def send_audio(self, pcm: bytes) -> None:
        await self.ws.send(pcm)  # binary frame, 16 kHz PCM16

    def handle(self, message: Any) -> None:
        if isinstance(message, (bytes, bytearray)):
            run = self.next_run
            if run in self.dead:
                self.dropped_bytes += len(message)
                return
            self.tl.add(bytes(message), run)
            return
        e = json.loads(message)
        act = e.get("action", "")
        d = e.get("data") or {}
        self.count(act)
        run = d.get("run_id")
        if act == "response.audio.context":
            self.next_run = run
        elif act == "response.created":
            self.runs[run] = {"created_t": round(self.tl.now_s(), 3), "kind": d.get("kind")}
            self.ev("response.created", run=run, kind=d.get("kind"))
        elif act == "response.audio.started":
            self.runs.setdefault(run, {})["audio_kind"] = d.get("kind")
            self.ev("audio.started", run=run, kind=d.get("kind"))
        elif act in ("response.audio.stop", "response.interrupted"):
            # Server-side (semantic) interruption: stop this reply and clear its queued audio.
            self.dead.add(run)
            touched = self.tl.interrupt(run, act)
            self.runs.setdefault(run, {})["status"] = "interrupted"
            self.ev(act, run=run, reason=d.get("reason"), erased=bool(touched))
        elif act == "response.ended":
            self.runs.setdefault(run, {})["status"] = d.get("status")
            self.ev("response.ended", run=run, status=d.get("status"))
            if d.get("status") == "failed":  # a failed reply is not model behaviour
                info = json.dumps(d, ensure_ascii=False)[:300]
                self.errors.append({"response_failed": info})
                self.fatal = f"response failed: {info}"
                self.fail_acks(self.fatal)
        elif act == "input.speech.started":
            self.ev("speech_started")
        elif act == "input.speech.stopped":
            self.ev("speech_stopped")
        elif act == "input.completed":
            self.ev("input.completed", turn=d.get("turn"), outcome=d.get("outcome"), run=run)
        elif act == "session_attached":
            self.session_id = d.get("session_id")
            self.resolve(act, e)
        elif act in ("media.configured", "session.updated"):
            self.resolve(act, e)
        elif act == "session.closing":
            self.closed_by_server = f"session.closing {d}"
        elif act == "session.closed":
            self.usage = d.get("usage")
            self.closed.set()
        elif act == "error":
            err = d.get("error") or d
            info = {"t": round(self.tl.now_s(), 3), "error": err}
            self.errors.append(info)
            self.fatal = f"error event {json.dumps(err, ensure_ascii=False)[:300]}"
            self.fail_acks(self.fatal)

    async def configure(self) -> None:
        out_rate = self.settings.out_rate
        await self.send_json({"action": "attach_session", "session_id": None})  # no delegation
        ev = await self.expect("session_attached")
        if (ev.get("data") or {}).get("error"):
            raise SessionError(f"attach_session rejected: {ev['data']['error']}")
        await self.send_json({"action": "media.configure", "playback": "server",
                              "output_audio": {"format": "pcm16", "sample_rate": out_rate}})
        ev = await self.expect("media.configured")
        d = ev.get("data") or {}
        if d.get("error"):
            raise SessionError(f"media.configure rejected: {d['error']}")
        oa = d.get("output_audio") or {}
        if oa.get("format") != "pcm16" or int(oa.get("sample_rate") or 0) != out_rate:
            raise FatalRunError(f"MOSS output audio is {oa}, expected pcm16@{out_rate}")
        # Standby off and no wake word; scenario left at its default (normal).
        session: Dict[str, Any] = {"idle_timeout_s": None, "wake_policy": {"type": "none"}, "reply_language": "en"}
        await self.send_json({"action": "session.update", "session": session})
        ev = await self.expect("session.updated")
        if (ev.get("data") or {}).get("error"):
            raise SessionError(f"session.update rejected: {ev['data']['error']}")
        self.session_echo = ev.get("data") or {}
        await self.send_json({"action": "mic_state", "enabled": True})

    async def finish(self) -> None:
        try:
            await self.send_json({"action": "session.close"})
            await asyncio.wait_for(self.closed.wait(), 5.0)
        except Exception:  # noqa: BLE001 - usage is optional
            pass

    def summary(self) -> Dict[str, Any]:
        kinds: Dict[str, int] = {}
        for r in self.runs.values():
            k = f"{r.get('audio_kind') or r.get('kind')}:{r.get('status')}"
            kinds[k] = kinds.get(k, 0) + 1
        return {"runs": len(self.runs), "run_kinds": kinds, "usage": self.usage}
