"""Clients that speak the OpenAI GA Realtime protocol: OpenAI itself, Higgs Realtime, Fish Audio's Realtime API and
the Sophon-Realtime v2 gateway.

Every session keeps the API's own server-side turn detection: the model decides when to speak and the server decides
when the user interrupts it. The client never commits turns, never asks for a response and never cancels one. On
``input_audio_buffer.speech_started`` (the server's barge-in) every queued sample of the in-flight reply that lies
after "now" is erased from the recording.
"""

from __future__ import annotations

import asyncio
import base64
import json
from typing import Any, Dict

from fish_realtime_interaction_eval.clients.base import FatalRunError, Provider


class OpenAICompatible(Provider):
    """OpenAI GA Realtime events (OpenAI, Higgs Realtime, Fish Audio, and the subset the Sophon gateway speaks)."""

    send_truncate = True

    def __init__(self, *a: Any, **kw: Any) -> None:
        super().__init__(*a, **kw)
        self.active: set = set()  # response ids created and not done
        self.item_response: Dict[str, str] = {}
        self.truncates = 0
        self.responses: Dict[str, Dict[str, Any]] = {}
        self.usage: Dict[str, int] = {}

    def add_usage(self, usage: Dict[str, Any], prefix: str = "") -> None:
        for k, v in (usage or {}).items():
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                self.usage[prefix + k] = self.usage.get(prefix + k, 0) + v
            elif isinstance(v, dict):
                self.add_usage(v, f"{prefix}{k}.")

    async def send_audio(self, pcm: bytes) -> None:
        await self.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()})

    def handle(self, message: Any) -> None:
        if isinstance(message, (bytes, bytearray)):
            return
        e = json.loads(message)
        t = e.get("type", "")
        self.count(t)
        if t in ("response.output_audio.delta", "response.audio.delta"):
            rid = e.get("response_id")
            pcm = base64.b64decode(e.get("delta") or "")
            if rid in self.dead:
                self.dropped_bytes += len(pcm)
                return
            item = e.get("item_id") or rid
            self.item_response[item] = rid
            self.tl.add(pcm, item)
        elif t == "input_audio_buffer.speech_started":
            self.ev("speech_started", audio_start_ms=e.get("audio_start_ms"))
            # Server VAD barge-in: the server cancels the in-flight reply; stop playing what is queued.
            self.dead |= self.active
            touched = self.tl.interrupt(None, "speech_started")
            for item, played_ms in touched.items():
                if self.send_truncate and item in self.item_response:  # keep the server's history in line with what was heard
                    self.truncates += 1
                    asyncio.ensure_future(self._safe_send({
                        "type": "conversation.item.truncate", "event_id": f"trunc_{self.truncates}",
                        "item_id": item, "content_index": 0, "audio_end_ms": int(played_ms)}))
            if touched:
                self.ev("interrupted", items=list(touched), played_ms=list(touched.values()))
        elif t == "input_audio_buffer.speech_stopped":
            self.ev("speech_stopped", audio_end_ms=e.get("audio_end_ms"))
        elif t == "response.created":
            rid = (e.get("response") or {}).get("id")
            # Higgs reuses a reply id after a barge-in: a new response.created with an id marked dead is a new reply,
            # so its audio plays. In our Higgs runs (545 reuses) the server sent no audio between the barge-in and the
            # new response.created and one response.done per id at the end, so no late audio of the cut reply can slip
            # in. Ids of the other APIs are never reused, so this line does nothing for them.
            self.dead.discard(rid)
            self.active.add(rid)
            self.responses[rid] = {"created_t": round(self.tl.now_s(), 3)}
            self.ev("response.created", id=rid)
        elif t == "response.done":
            r = e.get("response") or {}
            rid = r.get("id")
            self.active.discard(rid)
            self.add_usage(r.get("usage") or {})
            self.responses.setdefault(rid, {}).update(done_t=round(self.tl.now_s(), 3), status=r.get("status"))
            self.ev("response.done", id=rid, status=r.get("status"))
            if r.get("status") == "failed":  # e.g. insufficient_quota mid-reply: the audio so far is not model behaviour
                info = json.dumps(r.get("status_details") or {}, ensure_ascii=False)[:300]
                self.errors.append({"response_failed": info})
                self.fatal = f"response failed: {info}"
                self.fail_acks(self.fatal)
        elif t in ("session.created", "session.updated"):
            self.session_id = (e.get("session") or {}).get("id") or self.session_id
            self.session_echo = e.get("session") or {}
            self.resolve(t, e)
        elif t == "error":
            err = e.get("error") or {}
            info = {"t": round(self.tl.now_s(), 3), **{k: err.get(k) for k in ("type", "code", "message", "event_id")}}
            self.errors.append(info)
            if str(err.get("event_id") or "").startswith("trunc_"):
                return  # a truncate that came too late is harmless
            self.fatal = f"error event {info}"
            self.fail_acks(self.fatal)
        elif t in ("session.idle_timeout", "session.max_duration_reached"):
            self.fatal = f"server closing: {t}"

    async def _safe_send(self, obj: Dict[str, Any]) -> None:
        try:
            await self.send_json(obj)
        except Exception:  # noqa: BLE001 - the receive loop reports closed sockets
            pass

    def summary(self) -> Dict[str, Any]:
        return {"responses": len(self.responses),
                "responses_cancelled": sum(1 for r in self.responses.values() if r.get("status") == "cancelled"),
                "truncates_sent": self.truncates, "usage": self.usage}


class OpenAIProvider(OpenAICompatible):
    """OpenAI GA Realtime. Like FDB's official gpt-realtime client only the voice is set; turn detection,
    instructions etc. stay at the API defaults (server VAD). Audio is 24 kHz PCM16 both ways."""

    async def configure(self) -> None:
        await self.expect("session.created")  # OpenAI sends it right after the handshake
        await self.send_json({"type": "session.update", "session": {"type": "realtime", "audio": {"output": {"voice": "alloy"}}}})
        await self.expect("session.updated")


class HiggsProvider(OpenAICompatible):
    """Higgs Realtime: audio formats, server VAD at its default threshold and silence, and the reasoning switch."""

    async def configure(self) -> None:
        s = self.settings
        session: Dict[str, Any] = {
            "type": "realtime", "model": s.model, "output_modalities": ["audio"],
            "reasoning": {"effort": s.reasoning},
            "audio": {"input": {"format": {"type": "audio/pcm", "rate": s.in_rate},
                                "turn_detection": {"type": "server_vad"}},  # default threshold/silence
                      "output": {"format": {"type": "audio/pcm", "rate": s.out_rate}}},
        }
        await self.send_json({"type": "session.update", "session": session})
        ev = await self.expect("session.created")  # Higgs acks the first update with session.created
        got = ((ev.get("session") or {}).get("reasoning") or {}).get("effort")
        if got != s.reasoning:
            raise FatalRunError(f"Higgs session reports reasoning {got!r}, asked for {s.reasoning!r}")


class FishProvider(OpenAICompatible):
    """Fish Audio Realtime API (Realtime1-Mini). Sends session.created on connect. Like the GPT-Realtime runs, only the
    audio formats are set; voice, instructions and turn detection stay at the API defaults (semantic_vad, eagerness
    auto, interrupt_response true). conversation.item.truncate has no effect there (the server cuts an interrupted
    reply by its own playback schedule), so it is not sent. Audio deltas arrive ~0.1 s before the server's playback
    slot; like every API run, output is placed at arrival time."""

    send_truncate = False

    async def configure(self) -> None:
        s = self.settings
        await self.expect("session.created")
        session: Dict[str, Any] = {"type": "realtime",
                                   "audio": {"input": {"format": {"type": "audio/pcm", "rate": s.in_rate}},
                                             "output": {"format": {"type": "audio/pcm", "rate": s.out_rate}}}}
        await self.send_json({"type": "session.update", "session": session})
        ev = await self.expect("session.updated")
        audio = (ev.get("session") or {}).get("audio") or {}
        got_in = ((audio.get("input") or {}).get("format") or {}).get("rate")
        got_out = ((audio.get("output") or {}).get("format") or {}).get("rate")
        if (got_in, got_out) != (s.in_rate, s.out_rate):
            raise FatalRunError(f"Fish session reports rates in={got_in} out={got_out}, asked {s.in_rate}/{s.out_rate}")


class SophonProvider(OpenAICompatible):
    """Sophon-Realtime v2 gateway (the model package's own server): 16 kHz PCM16 in, 24 kHz out, the gateway's own
    full-duplex turn-taking (energy VAD plus the model's turn judge). Like the package's client example, the session
    only sets extra_body.language = "en" (system prompt, voice and VAD stay at the gateway defaults). It sends
    session.created on connect (possibly before we listen, so it is not awaited), answers session.update with
    session.updated, has no conversation.item.truncate (the gateway keeps its own record of what was said), and its
    audio deltas carry response_id only. Every speech_started (the gateway also cancels a playing reply then) drops
    the queued audio, as for OpenAI and Higgs."""

    send_truncate = False

    async def configure(self) -> None:
        session: Dict[str, Any] = {"extra_body": {"language": "en"}}
        await self.send_json({"type": "session.update", "session": session})
        await self.expect("session.updated")
