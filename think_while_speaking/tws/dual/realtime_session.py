"""OpenAI Realtime GA WebSocket session driven by ``AsyncATD`` + Training-Free ``DualEngine``."""

from __future__ import annotations

import asyncio, base64, contextlib, dataclasses, json, logging, threading, time

import numpy as np
from aiohttp import WSMsgType, web

from tws.dual.config import DualConfig
from tws.dual.demo import chunked
from tws.dual.engine import DualEngine
from tws.dual.realtime_wire import (
    RATE, AsyncATD, CallerAudio, Clip, Playout, Reply, Response, Spoken, WireFormat,
    heard, join_parts, new_id,
)
from tws.runtime.loop import Turn

log = logging.getLogger("tws.realtime")
INSTRUCTIONS = "You are a helpful voice assistant. Keep your replies short and conversational."
CHAR_S = 0.088


class RealtimeSession:
    """One OpenAI Realtime call driven by ``AsyncATD`` + Training-Free ``DualEngine``."""

    def __init__(self, ws: web.WebSocketResponse, detector: AsyncATD, adapter, config: DualConfig,
                 tts, instructions: str = INSTRUCTIONS, think: bool = True) -> None:
        self.ws, self.detector, self.adapter, self.tts, self.think = ws, detector, adapter, tts, think
        self.config = dataclasses.replace(config, system_prompt=instructions).validate()
        self.id = new_id("sess")
        self.instructions = instructions
        self.history: list[Turn] = []
        self.wire_in, self.wire_out = WireFormat(), WireFormat()
        self.caller = CallerAudio(self.wire_in)
        self.playout = Playout(self.wire_out.rate, self._send_audio)
        self.loop = asyncio.get_running_loop()
        self.lock = threading.Lock()  # shared between DualEngine worker thread & asyncio loop
        self.generation = 0
        self.reply: Reply | None = None
        self.draft: Reply | None = None
        self.live_replies: dict[int, Reply] = {}
        self.turn_ms: int | None = None
        self.user_item = ""
        self.on_air: Response | None = None
        self.sending = asyncio.Lock()
        self.lead_s = 0.0
        self.engine = DualEngine(adapter, self.config, self)

    @property
    def now(self) -> float: return self.caller.n16 / RATE

    # ── DualEngine Sink (called from DualEngine worker thread) ──
    def schedule_state(self, generation: int) -> tuple[float, int]:
        with self.lock:
            r = self.live_replies.get(generation)
            if r is None:
                return 0.0, 0
            reserved = sum(r.reserved.values())
            pending = len(r.reserved)
        return self.playout.unplayed_s + reserved, pending

    def committed(self, generation: int) -> bool:
        with self.lock:
            r = self.live_replies.get(generation)
            return r is not None and r.committed.is_set()

    def lead_seconds(self) -> float:
        with self.lock:
            return self.lead_s

    def submit(self, generation: int, text: str) -> bool:
        with self.lock:
            r = self.live_replies.get(generation)
            if r is None:
                return False
            r.seg_seq += 1
            sid = r.seg_seq
            est = sum(1.0 if "\u3400" <= ch <= "\u9fff" else 0.35 for ch in text) * self.config.seconds_per_char
            r.reserved[sid] = est
            r.sent_at[sid] = time.monotonic()
        self.loop.call_soon_threadsafe(self._enqueue_segment, generation, sid, text)
        return True

    def model_finished(self, generation: int, status: str, error: str = "") -> None:
        self.loop.call_soon_threadsafe(self._on_model_finished, generation, status, error)

    # ── Event-loop callbacks from DualEngine ──
    def _enqueue_segment(self, generation: int, sid: int, text: str) -> None:
        with self.lock:
            r = self.live_replies.get(generation)
        if r is None:
            return
        clip = Clip(text, self.tts, self.wire_out.rate)
        r.active_clips.append(clip)
        r.clips.put_nowait((sid, clip))

    def _on_model_finished(self, generation: int, status: str, error: str) -> None:
        with self.lock:
            r = self.live_replies.get(generation)
        if r is None:
            return
        r.model_status, r.model_error = status, error
        r.model_done.set()
        r.clips.put_nowait(None)

    # ── OpenAI Realtime protocol ──
    async def send(self, kind: str, **fields) -> None:
        if not self.ws.closed:
            with contextlib.suppress(ConnectionError):
                await self.ws.send_str(json.dumps({"type": kind, "event_id": new_id("event"), **fields}))

    def _view(self) -> dict:
        return {"id": self.id, "object": "realtime.session", "type": "realtime", "output_modalities": ["audio"],
                "instructions": self.instructions,
                "audio": {"input": {"format": self.wire_in.view(), "turn_detection": {"type": "semantic_vad"}},
                          "output": {"format": self.wire_out.view()}}}

    async def run(self) -> None:
        await self.send("session.created", session=self._view())
        listening = asyncio.create_task(self._listen())
        try:
            async for msg in self.ws:
                if msg.type != WSMsgType.TEXT:
                    break
                ev: dict = {}
                try:
                    ev = json.loads(msg.data)
                    await self._on_client(ev)
                except Exception as exc:  # noqa: BLE001
                    log.exception("client event %s", ev.get("type"))
                    await self.send("error", error={"type": "invalid_request_error", "message": str(exc),
                                                    "event_id": ev.get("event_id")})
        finally:
            listening.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await listening
            try:
                await self._drop_draft()
                await self._stop("session_ended")
            finally:
                await asyncio.to_thread(self.engine.close)
                self.playout.close()
                await self.detector.close()

    async def _on_client(self, ev: dict) -> None:
        kind = ev.get("type")
        if kind == "input_audio_buffer.append":
            await self.detector.audio(self.caller.push(base64.b64decode(ev["audio"])))
            self.playout.advance(self.now)
            await self._sync_playing()
        elif kind == "session.update":
            self._configure(ev.get("session") or {})
            await self.send("session.updated", session=self._view())
        elif kind == "conversation.item.create":
            await self._on_item(ev.get("item") or {})
        elif kind == "conversation.item.truncate":
            await self.send("conversation.item.truncated", item_id=ev.get("item_id"), content_index=0,
                            audio_end_ms=ev.get("audio_end_ms") or 0)
        elif kind == "response.create":
            if self.reply is None and self.draft is None and self.turn_ms is None:
                await self._commit(self._begin(None))
        elif kind == "response.cancel":
            await self._stop("client_cancelled")

    def _configure(self, session: dict) -> None:
        if session.get("instructions"):
            self.instructions = session["instructions"]
            self.config = dataclasses.replace(self.config, system_prompt=self.instructions).validate()
            self.engine.config = self.config
        audio = session.get("audio") or {}
        fmt_in = (audio.get("input") or {}).get("format") or session.get("input_audio_format")
        fmt_out = (audio.get("output") or {}).get("format") or session.get("output_audio_format")
        if fmt_in and self.caller.n == 0:
            self.wire_in = WireFormat(fmt_in)
            self.caller = CallerAudio(self.wire_in)
        if fmt_out and self.playout.cursor == 0 and self.reply is None and self.draft is None:
            self.wire_out = WireFormat(fmt_out)
            self.playout.rate = self.wire_out.rate

    async def _on_item(self, item: dict) -> None:
        item = {**item, "id": item.get("id") or new_id("item")}
        await self.send("conversation.item.added", item=item, previous_item_id=None)
        await self.send("conversation.item.done", item=item, previous_item_id=None)
        if item.get("type") == "message":
            text = " ".join(c.get("text") or c.get("transcript") or "" for c in item.get("content") or []).strip()
            if text and item.get("role") in ("user", "assistant"):
                self.history.append(Turn(item["role"], text=text))

    # ── Turn taking ──
    async def _listen(self) -> None:
        try:
            async for tick in self.detector.ticks():
                await self._on_tick(tick)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("turn detection ended")
            await self.send("error", error={"type": "server_error", "message": f"turn detection ended: {exc}"})
            await self.ws.close()

    async def _on_tick(self, tick: dict) -> None:
        for ev in tick.get("events") or ():
            kind = ev["type"]
            if kind == "turn_start":
                self.turn_ms, self.user_item = int(ev.get("start_ms", 0)), new_id("item")
                await self._drop_draft()
                await self._stop("turn_detected")
                await self.send("input_audio_buffer.speech_started", audio_start_ms=int(self.now * 1000),
                                item_id=self.user_item)
            elif self.turn_ms is None:
                continue
            elif kind == "eager" and self.draft is None and self.reply is None:
                self.draft = self._begin(self.caller.segment_16k_float(self.turn_ms, tick["end_ms"]))
            elif kind == "resumed":
                await self._drop_draft()
            elif kind == "turn_end":
                start, self.turn_ms = self.turn_ms, None
                item = {"id": self.user_item, "type": "message", "role": "user", "status": "completed",
                        "content": [{"type": "input_audio", "transcript": None}]}
                await self.send("input_audio_buffer.speech_stopped", audio_end_ms=tick["end_ms"], item_id=self.user_item)
                await self.send("input_audio_buffer.committed", item_id=self.user_item, previous_item_id=None)
                await self.send("conversation.item.added", item=item, previous_item_id=None)
                await self.send("conversation.item.done", item=item, previous_item_id=None)
                if self.reply is not None:
                    await self._drop_draft()
                    await self._stop("turn_detected")
                await self._commit(self.draft or self._begin(self.caller.segment_16k_float(start, tick["end_ms"])))

    async def _sync_playing(self) -> None:
        await self.detector.playing(self.playout.playing or (self.reply is not None and not self.reply.generated))

    # ── Dual-stream reply lifecycle ──
    def _begin(self, audio_16k: np.ndarray | None) -> Reply:
        user = None if audio_16k is None else Turn("user", audio=chunked(audio_16k, pad=True))
        if user is not None:
            self.history.append(user)
        self.generation += 1
        r = Reply(self.generation, user)
        with self.lock:
            self.live_replies[r.generation] = r
        self.engine.start(r.generation, list(self.history), self.think, self.config)
        r.task = asyncio.create_task(self._drive_reply(r))
        return r

    async def _commit(self, r: Reply) -> None:
        self.reply, self.draft = r, None
        r.committed.set()
        await self._sync_playing()

    async def _drop_draft(self) -> None:
        draft, self.draft = self.draft, None
        if draft is None:
            return
        self._cancel_reply(draft)
        if draft.user is not None:
            self.history = [t for t in self.history if t is not draft.user]
            self.engine.forget(draft.user)
        if draft.task is not None and draft.task is not asyncio.current_task():
            await asyncio.wait({draft.task}, timeout=1.0)

    def _cancel_reply(self, r: Reply) -> None:
        with self.lock:
            self.live_replies.pop(r.generation, None)
            r.reserved.clear()
        if r.response is not None:
            r.response.cancelled = True
        self.engine.cancel(r.generation)
        for clip in r.active_clips:
            clip.abort()
        if r.task is not None and not r.task.done() and r.task is not asyncio.current_task():
            r.task.cancel()

    async def _stop(self, reason: str, status: str = "cancelled") -> None:
        reply, self.reply = self.reply, None
        now, on_air = self.now, self.on_air
        if on_air is not None:
            on_air.cancelled = True
        self.playout.stop()
        if reply is not None:
            self._cancel_reply(reply)
            said = heard(reply.words, now)
            if said or reply.words:
                self.history.append(Turn("assistant", text=said, interrupted=(status == "cancelled")))
        if on_air is not None:
            on_air.closing = False
            await self._finish(on_air, status, reason)
        await self._sync_playing()
        if reply is not None and reply.task is not None and reply.task is not asyncio.current_task():
            await asyncio.wait({reply.task}, timeout=1.0)

    async def _drive_reply(self, r: Reply) -> None:
        try:
            while (item := await r.clips.get()) is not None:
                sid, clip = item
                await self._play_clip(r, sid, clip)
            await r.committed.wait()
            if r.model_status == "failed":
                raise RuntimeError(r.model_error[-300:] or "model failed")
            if self.reply is not r:
                return
            r.generated = True
            self._close_response(r, self._response(r))
            await self.playout.drained()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            log.exception("reply failed")
            await r.committed.wait()
            await self.send("error", error={"type": "server_error", "message": str(exc)[:300]})
            if self.reply is r:
                await self._stop("failed", "failed")
            return
        finally:
            with self.lock:
                self.live_replies.pop(r.generation, None)
        if self.reply is r:
            full_text = join_parts([s.text for s in r.words])
            if full_text:
                self.history.append(Turn("assistant", text=full_text))
            self.reply = None
            await self._sync_playing()

    async def _play_clip(self, r: Reply, sid: int, clip: Clip) -> None:
        pcm = await clip.piece()
        with self.lock:
            sent = r.sent_at.pop(sid, None)
            if sent is not None:
                lag = time.monotonic() - sent
                self.lead_s = lag if self.lead_s == 0.0 else 0.5 * (self.lead_s + lag)
        await r.committed.wait()
        if pcm is None or self.reply is not r:
            with self.lock:
                r.reserved.pop(sid, None)
            clip.abort()
            return
        message = self._message(r, clip.text)
        response = message["response"]
        response.filling += 1
        spoken = Spoken(clip.text, self.playout.schedule(message, pcm), len(clip.text) * CHAR_S)
        r.words.append(spoken)
        self._deduct_reserved(r, sid, len(pcm))
        try:
            while (pcm := await clip.piece()) is not None:
                self.playout.schedule(message, pcm)
                self._deduct_reserved(r, sid, len(pcm))
                spoken.seconds = max(spoken.seconds, self.playout.end_s - spoken.start)
            spoken.seconds = max(0.0, self.playout.end_s - spoken.start)
        finally:
            with self.lock:
                r.reserved.pop(sid, None)
            response.filling -= 1
            self._end_response(response)

    def _deduct_reserved(self, r: Reply, sid: int, samples: int) -> None:
        if samples <= 0:
            return
        dur = samples / self.wire_out.rate
        with self.lock:
            if sid in r.reserved:
                r.reserved[sid] = max(0.0, r.reserved[sid] - dur)

    # ── Ordered Realtime response events (synchronized through Playout + sending lock) ──
    def _response(self, r: Reply) -> Response:
        if r.response is None:
            resp = r.response = Response()
            async def created() -> None:
                async with self.sending:
                    if resp.cancelled:
                        return
                    self.on_air = resp
                    await self.send("response.created", response={"id": resp.id, "object": "realtime.response",
                                                                  "status": "in_progress", "output": []})
            self.playout.event(created)
        return r.response

    def _message(self, r: Reply, text: str) -> dict:
        resp = self._response(r)
        if resp.message is None:
            msg = resp.message = {"id": new_id("item"), "response": resp, "words": [], "open": False}
            async def opened() -> None:
                async with self.sending:
                    if resp.cancelled or self.on_air is not resp:
                        return
                    msg["open"] = True
                    await self.send("response.output_item.added", response_id=resp.id, output_index=0, item={
                        "id": msg["id"], "type": "message", "role": "assistant", "status": "in_progress", "content": []})
                    await self.send("response.content_part.added", response_id=resp.id, output_index=0,
                                    item_id=msg["id"], content_index=0, part={"type": "audio", "transcript": ""})
            self.playout.event(opened)
        msg = resp.message
        if text:
            async def words() -> None:
                async with self.sending:
                    if resp.cancelled or self.on_air is not resp:
                        return
                    msg["words"].append(text)
                    await self.send("response.output_audio_transcript.delta", response_id=resp.id, item_id=msg["id"],
                                    output_index=0, content_index=0, delta=text)
            self.playout.event(words)
        return msg

    async def _send_audio(self, msg: dict, pcm: np.ndarray) -> None:
        resp = msg["response"]
        async with self.sending:
            if resp.cancelled or self.on_air is not resp:
                return
            await self.send("response.output_audio.delta", response_id=resp.id, item_id=msg["id"],
                            output_index=0, content_index=0,
                            delta=base64.b64encode(self.wire_out.encode(pcm)).decode("ascii"))

    def _close_response(self, r: Reply, resp: Response) -> None:
        r.response = None
        if not resp.closing:
            resp.closing = True
            self._end_response(resp)

    def _end_response(self, resp: Response) -> None:
        if resp.closing and not resp.filling:
            self.playout.event(lambda: self._finish(resp, "completed"))

    async def _finish(self, resp: Response, status: str, reason: str | None = None) -> None:
        async with self.sending:
            if self.on_air is not resp:
                return
            self.on_air = None
            output, msg = [], resp.message
            if msg is not None and msg["open"]:
                transcript = "".join(msg["words"])
                at = {"response_id": resp.id, "output_index": 0, "item_id": msg["id"], "content_index": 0}
                item = {"id": msg["id"], "type": "message", "role": "assistant",
                        "status": "completed" if status == "completed" else "incomplete",
                        "content": [{"type": "output_audio", "transcript": transcript}]}
                await self.send("response.output_audio.done", **at)
                await self.send("response.output_audio_transcript.done", **at, transcript=transcript)
                await self.send("response.content_part.done", **at, part={"type": "audio", "transcript": transcript})
                await self.send("response.output_item.done", response_id=resp.id, output_index=0, item=item)
                output.append(item)
            details = {"status_details": {"type": status, "reason": reason}} if status != "completed" else {}
            await self.send("response.done", response={"id": resp.id, "object": "realtime.response",
                                                       "status": status, "output": output, "usage": None, **details})
