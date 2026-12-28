"""OpenAI Realtime GA WebSocket session driven by ``AsyncATD`` + Training-Free ``DualEngine``.

Supports full-duplex turn taking (``turn_start`` barge-in, ``eager``/``resumed`` drafts, ``turn_end``),
Think-While-Speaking overlap, and multi-step OpenAI Realtime tool calling (``tools``, ``function_call``,
``function_call_output``) aligned with ``realtime/fish_duplex/session.py``.
"""

from __future__ import annotations

import asyncio, base64, contextlib, dataclasses, json, logging, threading, time

import numpy as np
from aiohttp import WSMsgType, web

from tws.dual.config import DualConfig
from tws.dual.demo import chunked
from tws.dual.engine import DualEngine
from tws.dual.realtime_proto import RealtimeProto
from tws.dual.realtime_wire import (
    RATE, AsyncATD, CallerAudio, Clip, Playout, Reply, Response, Spoken, WireFormat,
    heard, join_parts, new_id,
)
from tws.model.tools import ToolCall, normalize_openai_tools
from tws.runtime.loop import Turn

log = logging.getLogger("tws.realtime")
INSTRUCTIONS = "You are speaking live with the user over audio, not text chat."
CHAR_S = 0.088
TOOL_TIMEOUT_S = 120.0


class RealtimeSession(RealtimeProto):
    """One OpenAI Realtime call driven by ``AsyncATD`` + Training-Free ``DualEngine``."""

    def __init__(self, ws: web.WebSocketResponse, detector: AsyncATD, adapter, config: DualConfig,
                 tts, instructions: str = INSTRUCTIONS, think: bool = True, language: str | None = None) -> None:
        self.ws, self.detector, self.adapter, self.tts, self.think = ws, detector, adapter, tts, think
        self.language = language  # control-prompt language ("zh" / "en"); None: detected per turn
        self.config = dataclasses.replace(config, system_prompt=instructions).validate()
        self.id = new_id("sess")
        self.instructions = instructions
        self.history: list[Turn] = []
        self.tools: list[dict] = []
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
        self.waiting: dict[str, asyncio.Future] = {}
        self.tool_output_at = -1e9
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

    def on_tool_calls(self, generation: int, calls: tuple[ToolCall, ...]) -> None:
        self.loop.call_soon_threadsafe(self._on_tool_calls, generation, calls)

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

    def _on_tool_calls(self, generation: int, calls: tuple[ToolCall, ...]) -> None:
        with self.lock:
            r = self.live_replies.get(generation)
        if r is not None:
            r.tool_calls = tuple(calls)

    def _on_model_finished(self, generation: int, status: str, error: str) -> None:
        with self.lock:
            r = self.live_replies.get(generation)
        if r is None:
            return
        r.model_status, r.model_error = status, error
        r.model_done.set()
        r.clips.put_nowait(None)

    # ── OpenAI Realtime client loop ──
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
            # A turn resumes automatically once tool outputs arrive; ignore a client's redundant response.create.
            late, self.tool_output_at = time.monotonic() - self.tool_output_at < 5.0, -1e9
            if not late and self.draft is None and self.turn_ms is None:
                if self.reply is not None and self.reply.generated and self.on_air is None:
                    await self._settle_finished_reply()
                if self.reply is None:
                    await self._commit(self._begin(None))
        elif kind == "response.cancel":
            await self._stop("client_cancelled")

    def _configure(self, session: dict) -> None:
        if session.get("instructions"):
            self.instructions = session["instructions"]
            self.config = dataclasses.replace(self.config, system_prompt=self.instructions).validate()
            self.engine.config = self.config
        if "tools" in session:
            self.tools = normalize_openai_tools(session.get("tools"))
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
        if item.get("type") == "function_call_output":
            call_id, output = item.get("call_id") or "", item.get("output", "")
            content = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
            at = next((i for i, m in enumerate(self.history) if any(c.id == call_id for c in m.tool_calls)), None)
            if at is None:
                raise ValueError(f"no tool call {call_id!r}")
            while at + 1 < len(self.history) and self.history[at + 1].role == "tool":
                at += 1
            self.history.insert(at + 1, Turn("tool", text=content, tool_call_id=call_id))
            self.tool_output_at = time.monotonic()
            fut = self.waiting.pop(call_id, None)
            if fut is not None and not fut.done():
                fut.set_result(None)
        elif item.get("type") == "message":
            text = " ".join(c.get("text") or c.get("transcript") or "" for c in item.get("content") or []).strip()
            if text and item.get("role") in ("user", "assistant", "system"):
                if item["role"] == "user":
                    if self.reply is not None and self.reply.generated and self.on_air is None:
                        await self._settle_finished_reply()
                    self.tool_output_at = -1e9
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
                self.turn_ms, self.user_item, self.tool_output_at = int(ev.get("start_ms", 0)), new_id("item"), -1e9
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

    # ── Dual-stream reply lifecycle (multi-step tool loop) ──
    def _begin(self, audio_16k: np.ndarray | None) -> Reply:
        user = None if audio_16k is None else Turn("user", audio=chunked(audio_16k, pad=True))
        if user is not None:
            self.history.append(user)
        self.generation += 1
        r = Reply(self.generation, user)
        with self.lock:
            self.live_replies[r.generation] = r
        self.engine.start(r.generation, list(self.history), self.think, self.config, tools=self.tools,
                          language=self.language)
        r.task = asyncio.create_task(self._drive_reply(r))
        return r

    def _start_next_step(self, r: Reply) -> None:
        """Launch the next ``DualEngine`` step inside the same reply after tool outputs arrive."""
        with self.lock:
            self.live_replies.pop(r.generation, None)
            self.generation += 1
            r.generation = self.generation
            r.model_done.clear()
            r.model_status = r.model_error = ""
            r.tool_calls = ()
            r.words = []
            r.reserved.clear()
            r.sent_at.clear()
            r.clips = asyncio.Queue()
            self.live_replies[r.generation] = r
        self.engine.start(r.generation, list(self.history), self.think, self.config, tools=self.tools,
                          language=self.language)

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

    async def _settle_finished_reply(self) -> None:
        """Finalize a reply whose ``response.done`` already went out so a new client turn stays ordered."""
        reply, self.reply = self.reply, None
        if reply is None:
            return
        self._cancel_reply(reply)
        full_text = join_parts([s.text for s in reply.words])
        if full_text:
            self.history.append(Turn("assistant", text=full_text))
        await self._sync_playing()
        if reply.task is not None and reply.task is not asyncio.current_task():
            await asyncio.wait({reply.task}, timeout=1.0)

    async def _stop(self, reason: str, status: str = "cancelled") -> None:
        reply, self.reply = self.reply, None
        now, on_air = self.now, self.on_air
        if on_air is not None:
            on_air.cancelled = True
        self.playout.stop()
        for fut in self.waiting.values():
            if not fut.done():
                fut.cancel()
        self.waiting.clear()
        if reply is not None:
            self._cancel_reply(reply)
            for msg_turn, words in reply.said:
                if words and words[-1].start + words[-1].seconds > now:
                    msg_turn.text = heard(words, now)
            unheard = [m for m, _ in reply.said if not m.text and not m.tool_calls]
            if unheard:
                self.history = [m for m in self.history if not any(m is u for u in unheard)]
            said = heard(reply.words, now)
            if said:  # drop unheard replies; non-empty interrupted turns carry [interrupted by user] in render_turns
                self.history.append(Turn("assistant", text=said, interrupted=(status == "cancelled")))
        if on_air is not None:
            on_air.closing = False
            await self._finish(on_air, status, reason)
        await self._sync_playing()
        if reply is not None and reply.task is not None and reply.task is not asyncio.current_task():
            await asyncio.wait({reply.task}, timeout=1.0)

    async def _drive_reply(self, r: Reply) -> None:
        try:
            while True:
                while (item := await r.clips.get()) is not None:
                    sid, clip = item
                    await self._play_clip(r, sid, clip)
                await r.committed.wait()
                if r.model_status == "failed":
                    raise RuntimeError(r.model_error[-300:] or "model failed")
                if self.reply is not r:
                    return
                calls = r.tool_calls
                if not calls:
                    r.generated = True
                    self._close_response(r, self._response(r))
                    await self.playout.drained()
                    break
                step_words, r.words = r.words, []
                msg_turn = Turn("assistant", text=join_parts([s.text for s in step_words]), tool_calls=calls)
                self.history.append(msg_turn)
                r.said.append((msg_turn, step_words))
                await self._call_tools(r, calls)
                if self.reply is not r:
                    return
                self._start_next_step(r)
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

    async def _call_tools(self, r: Reply, calls: tuple[ToolCall, ...]) -> None:
        r.rounds += 1
        self.waiting = {c.id: self.loop.create_future() for c in calls}
        outputs = list(self.waiting.values())
        target = self._response(r)
        while self.on_air is not target:
            if self.reply is not r or target.cancelled:
                return
            await asyncio.sleep(0.005)
        async with self.sending:
            if self.reply is not r or target.cancelled or self.on_air is not target:
                return
            await self._send_calls(target, calls)
        self._close_response(r, target)
        async with asyncio.timeout(TOOL_TIMEOUT_S):
            await asyncio.gather(*outputs)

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
