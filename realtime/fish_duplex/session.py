"""One call. The turn detector's events drive the agent model and its voice:

- ``turn_start``  the caller takes the floor: stop talking; the history keeps only the words the caller has heard;
- ``eager``       the caller seems to be done: draft a reply, play nothing yet;
- ``resumed``     they went on: throw the draft away;
- ``turn_end``    the turn is over: play the draft as soon as its first audio is there.

The model gets the caller's audio itself, turn by turn. Its text is synthesized sentence by sentence while it is still
being written; its tool calls go to the client, and the turn goes on when the results are in.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import logging
import random
import re
import time
import uuid
from dataclasses import dataclass, field

from aiohttp import WSMsgType

from .audio import RATE, CallerAudio, WireFormat
from .chunker import CJK, Chunker
from .playout import Playout
from .thinker import audio_turn

log = logging.getLogger("fish_duplex")

HOLD_AFTER_S, STILL_AFTER_S, MAX_HOLDS = 3.0, 0.6, 3      # silence before a holding phrase; at most so many a turn
STUCK_AFTER_S, TOOL_TIMEOUT_S = 12.0, 120.0
CHAR_S = 0.088                    # a sentence's length while it is still being synthesized, per character
WRITES = re.compile(r"^(book|reserve|place|create|cancel|modify|update|change|schedule|file|order|send|transfer|add|"
                    r"remove|enable|disable|suspend|resume|refuel|exchange|return|submit|set|pay|refund)(_|$)")
PHRASES = {
    "look": ("Let me pull that up.", "One sec, let me check on that.", "Let me take a look.", "Let me check on that.",
             "One moment, let me check that for you.", "Let me look that up for you."),
    "write": ("Give me just a sec.", "One moment here.", "One sec, please.", "Just a moment here."),
    "hold": ("One sec.", "Give me a sec.", "Just a sec.", "One moment."),
    "still": ("Still looking, one sec.", "Thanks for hanging on, still checking.", "Just a few more seconds."),
}
PHRASES_ZH = {
    "look": ("好的，我帮您查一下。", "稍等，我正在查。"), "write": ("请您稍等。", "稍等片刻。"),
    "hold": ("请稍等。", "稍等一下。"), "still": ("感谢您的耐心，我还在查。", "马上就好，谢谢您的等待。"),
}


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:20]}"


def join(parts) -> str:
    """Sentences as one text: a space between them, none next to a CJK character."""
    out = ""
    for part in parts:
        out += ("" if not out or CJK.match(part[0]) or CJK.match(out[-1]) or out[-1] in "。！？，" else " ") + part
    return out


@dataclass
class Spoken:
    text: str
    start: float                  # session seconds
    seconds: float


def heard(spoken: list[Spoken], until: float) -> str:
    """The words heard by ``until``: whole sentences, and the share of the words of the one that was cut off."""
    out = []
    for s in spoken:
        share = min(1.0, (until - s.start) / max(s.seconds, 1e-6))
        if share <= 0:
            break
        units = list(s.text) if CJK.search(s.text) else s.text.split()
        kept = units[:len(units) if share >= 1 else int(len(units) * share)]
        if kept:
            out.append(("" if CJK.search(s.text) else " ").join(kept))
    return join(out)


@dataclass
class Response:
    """One Realtime response. A turn with tool calls has several, one after the other."""

    id: str = field(default_factory=lambda: new_id("resp"))
    items: list = field(default_factory=list)             # finished output items
    message: dict | None = None                           # the open message: id, index, words
    filling: int = 0                                      # clips whose audio is still coming in
    closing: bool = False                                 # nothing new is added; it ends when its audio is out


class Clip:
    """A sentence being synthesized; its audio is collected as it arrives."""

    def __init__(self, text: str, pieces) -> None:
        self.text, self._queue = text, asyncio.Queue()
        self.task = asyncio.create_task(self._fill(pieces))

    async def _fill(self, pieces) -> None:
        try:
            async for pcm in pieces:
                self._queue.put_nowait(pcm)
            self._queue.put_nowait(None)
        except Exception as exc:  # noqa: BLE001 - raised where the clip is played
            self._queue.put_nowait(exc)

    async def piece(self):
        pcm = await self._queue.get()
        if isinstance(pcm, Exception):
            raise pcm
        return pcm


class Reply:
    """The agent's turn, from the first model step to the last word."""

    def __init__(self, user: dict | None) -> None:
        self.user = user                                  # the caller's turn it answers (a history message)
        self.committed = asyncio.Event()                  # until then it is a draft: nothing is played, no tool runs
        self.generated = False                            # the model has nothing more to say or call
        self.words: list[Spoken] = []                     # what the current step has put on the playout
        self.said: list[tuple[dict, list[Spoken]]] = []   # history messages of the steps before, with their words
        self.response: Response | None = None             # the Realtime response its next output goes to
        self.lock = asyncio.Lock()                        # one clip at a time goes on the playout
        self.pending = 0                                  # sentences of this step not played yet
        self.rounds, self.restarted = 0, False
        self.held = self.holding = False                  # a holding phrase was said or tried; one is on its way
        self.committed_at = self.progress_at = 0.0
        self.first_audio: float | None = None
        self.task: asyncio.Task | None = None
        self.side: list[asyncio.Task] = []                # syntheses, holding phrases


class Session:
    def __init__(self, ws, detector, thinker, tts, instructions: str, fillers: bool = True) -> None:
        self.ws, self.detector, self.thinker, self.tts, self.fillers = ws, detector, thinker, tts, fillers
        self.id, self.voice = new_id("sess"), None
        self.history: list[dict] = [{"role": "system", "content": instructions}]
        self.tools: list[dict] = []
        self.wire_in, self.wire_out = WireFormat(), WireFormat()
        self.caller, self.playout = CallerAudio(self.wire_in), Playout(self.wire_out.rate, self._send_audio)
        self.reply: Reply | None = None                   # committed, in progress
        self.draft: Reply | None = None
        self.turn_ms: int | None = None                   # the caller's open turn: where its audio starts
        self.user_item = ""
        self.caller_talks = False
        self.waiting: dict[str, asyncio.Future] = {}      # tool calls whose output is awaited
        self.tool_output_at = -1e9
        self.on_air: Response | None = None               # response.created sent, response.done not yet
        self.sending = asyncio.Lock()                     # a response's tool calls and its end do not mix
        self.clearing: asyncio.Task | None = None         # cleans up after a failed reply

    @property
    def now(self) -> float:
        """Session seconds: the caller's audio received so far."""
        return self.caller.n16 / RATE

    # ── protocol ──
    async def send(self, kind: str, **fields) -> None:
        if not self.ws.closed:
            with contextlib.suppress(ConnectionError):
                await self.ws.send_str(json.dumps({"type": kind, "event_id": new_id("event"), **fields}))

    async def run(self) -> None:
        await self.send("session.created", session=self._view())
        listening = asyncio.create_task(self._listen())
        try:
            async for message in self.ws:
                if message.type != WSMsgType.TEXT:
                    break
                event: dict = {}
                try:
                    event = json.loads(message.data)
                    await self._on_client(event)
                except Exception as exc:  # noqa: BLE001 - one bad event must not end the call
                    log.exception("client event %s", event.get("type"))
                    await self.send("error", error={"type": "invalid_request_error", "message": str(exc),
                                                    "event_id": event.get("event_id")})
        finally:
            listening.cancel()
            if self.clearing is not None:
                self.clearing.cancel()
            try:
                await self._drop_draft()
                await self._stop("session_ended")
            finally:
                self.playout.close()
                await self.detector.close()

    def _view(self) -> dict:
        return {"id": self.id, "object": "realtime.session", "type": "realtime", "output_modalities": ["audio"],
                "instructions": self.history[0]["content"], "tool_choice": "auto",
                "tools": [{"type": "function", **t["function"]} for t in self.tools],
                "audio": {"input": {"format": self.wire_in.view(), "turn_detection": {"type": "semantic_vad"}},
                          "output": {"format": self.wire_out.view(), "voice": self.voice}}}

    async def _on_client(self, event: dict) -> None:
        kind = event.get("type")
        if kind == "input_audio_buffer.append":
            await self.detector.audio(self.caller.push(base64.b64decode(event["audio"])))
            self.playout.advance(self.now)
            await self._sync_playing()
        elif kind == "session.update":
            self._configure(event.get("session") or {})
            await self.send("session.updated", session=self._view())
        elif kind == "conversation.item.create":
            await self._on_item(event.get("item") or {})
        elif kind == "conversation.item.truncate":      # acknowledged only: the history is cut by the session's own clock
            await self.send("conversation.item.truncated", item_id=event.get("item_id"), content_index=0,
                            audio_end_ms=event.get("audio_end_ms") or 0)
        elif kind == "response.create":
            # A turn goes on by itself once its tool outputs are in; the response.create that clients send with them
            # is not a new request, not even when the caller has interrupted the turn meanwhile.
            late, self.tool_output_at = time.monotonic() - self.tool_output_at < 5.0, -1e9
            if not late and self.reply is None and self.draft is None and self.turn_ms is None:
                await self._commit(self._begin(None))
        elif kind == "response.cancel":
            await self._stop("client_cancelled")

    def _configure(self, session: dict) -> None:
        if session.get("instructions"):
            self.history[0]["content"] = session["instructions"]
        if "tools" in session:
            self.tools = [{"type": "function", "function": {k: t[k] for k in ("name", "description", "parameters") if k in t}}
                          for t in session["tools"] or []]
        audio = session.get("audio") or {}
        fmt_in = (audio.get("input") or {}).get("format") or session.get("input_audio_format")
        fmt_out = (audio.get("output") or {}).get("format") or session.get("output_audio_format")
        if fmt_in and self.caller.n == 0:
            self.wire_in = WireFormat(fmt_in)
            self.caller = CallerAudio(self.wire_in)
        if fmt_out and self.playout.cursor == 0 and self.reply is None and self.draft is None:
            self.wire_out = WireFormat(fmt_out)
            self.playout.rate = self.wire_out.rate
        voice = (audio.get("output") or {}).get("voice") or session.get("voice")
        if isinstance(voice, str) and re.fullmatch(r"[0-9a-f]{32}", voice):      # a Fish Audio voice; others are ignored
            self.voice = voice

    async def _on_item(self, item: dict) -> None:
        item = {"id": new_id("item"), **item}
        await self.send("conversation.item.added", item=item, previous_item_id=None)
        await self.send("conversation.item.done", item=item, previous_item_id=None)
        if item.get("type") == "function_call_output":
            call_id, output = item.get("call_id"), item.get("output", "")
            message = {"role": "tool", "tool_call_id": call_id,
                       "content": output if isinstance(output, str) else json.dumps(output)}
            at = next((i for i, m in enumerate(self.history) if any(c.id == call_id for c in m.get("calls", ()))), None)
            if at is None:
                raise ValueError(f"no tool call {call_id!r}")
            while at + 1 < len(self.history) and self.history[at + 1]["role"] == "tool":
                at += 1
            self.history.insert(at + 1, message)
            self.tool_output_at = time.monotonic()
            future = self.waiting.pop(call_id, None)
            if future is not None and not future.done():
                future.set_result(None)
        elif item.get("type") == "message":
            text = " ".join(c.get("text") or c.get("transcript") or "" for c in item.get("content") or []).strip()
            if text and item.get("role") in ("user", "assistant", "system"):
                self.history.append({"role": item["role"], "content": text})

    # ── turn taking ──
    async def _listen(self) -> None:
        try:
            async for tick in self.detector.ticks():
                await self._on_tick(tick)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - without the turn detector the call cannot go on
            log.exception("turn detection ended")
            await self.send("error", error={"type": "server_error", "message": f"turn detection ended: {exc}"})
            await self.ws.close()

    async def _on_tick(self, tick: dict) -> None:
        self.caller_talks = tick.get("token") in ("speak", "taken", "resumed", "backchannel")
        for event in tick.get("events") or []:
            kind = event["type"]
            if kind == "turn_start":
                self.turn_ms, self.user_item = int(event.get("start_ms", 0)), new_id("item")
                await self._stop("turn_detected")
                await self.send("input_audio_buffer.speech_started", audio_start_ms=int(self.now * 1000),
                                item_id=self.user_item)
            elif self.turn_ms is None:
                continue
            elif kind == "eager" and self.draft is None:
                self.draft = self._begin(self.caller.segment(self.turn_ms, tick["end_ms"]))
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
                await self._stop("turn_detected")
                await self._commit(self.draft or self._begin(self.caller.segment(start, tick["end_ms"])))
        reply = self.reply
        if reply and not reply.generated and not self.waiting and not self.playout.playing and not reply.restarted \
                and self.now - max(reply.progress_at, self.playout.end_s) > STUCK_AFTER_S:
            log.warning("no progress for %.0f s: the reply starts again", STUCK_AFTER_S)
            await self._stop("stuck")
            await self._restart()

    async def _restart(self) -> None:
        """The reply that got stuck or failed, once more from the history as it is, unless the conversation went on meanwhile."""
        if self.reply is not None or self.turn_ms is not None:
            return
        again = self._begin(None)
        again.restarted = True
        await self._commit(again)

    async def _sync_playing(self) -> None:
        """The detector is told that the agent holds the floor from the commit of a reply to its last word."""
        await self.detector.playing(self.playout.playing or (self.reply is not None and not self.reply.generated))

    def _begin(self, audio) -> Reply:
        user = None if audio is None else audio_turn(audio, self.wire_in.rate)
        if user is not None:
            self.history.append(user)
        reply = Reply(user)
        reply.progress_at = self.now
        reply.task = asyncio.create_task(self._generate(reply))
        return reply

    async def _commit(self, reply: Reply) -> None:
        self.reply, self.draft = reply, None
        reply.committed_at = reply.progress_at = self.now
        reply.committed.set()
        if self.fillers:
            reply.side.append(asyncio.create_task(self._keep_company(reply)))
        await self._sync_playing()

    async def _drop_draft(self) -> None:
        draft, self.draft = self.draft, None
        if draft is not None:
            self.history = [m for m in self.history if m is not draft.user]
            await self._gone(self._cancel(draft))

    async def _stop(self, reason: str, status: str = "cancelled") -> None:
        """Fall silent at once. What was not heard is not part of the conversation.

        Everything that a next reply builds on is settled before the first ``await``: one may begin while this one ends."""
        reply, self.reply = self.reply, None
        now, on_air, tasks = self.now, self.on_air, []
        self.playout.stop()
        if reply is not None:
            tasks = self._cancel(reply)
            self.waiting.clear()
            for message, words in reply.said:
                if words and words[-1].start + words[-1].seconds > now:
                    message["content"] = heard(words, now)
            unheard = [m for m, _ in reply.said if not m["content"] and not m.get("calls")]
            self.history = [m for m in self.history if not any(m is u for u in unheard)]
            if said := heard(reply.words, now):
                self.history.append({"role": "assistant", "content": said})
        if on_air is not None:
            on_air.closing = False                           # it ends here, not when its audio is out
            await self._finish(on_air, status, reason)
        await self._sync_playing()
        await self._gone(tasks)

    def _cancel(self, reply: Reply) -> list[asyncio.Task]:
        tasks = [t for t in (reply.task, *reply.side) if t is not None and not t.done()]
        for task in tasks:
            task.cancel()
        return tasks

    async def _gone(self, tasks: list[asyncio.Task]) -> None:
        if tasks:
            await asyncio.wait(tasks, timeout=1.0)

    # ── the agent's turn ──
    async def _generate(self, reply: Reply) -> None:
        try:
            while True:
                text, calls = await self._step(reply)
                await reply.committed.wait()
                if not calls:
                    break
                await self._call_tools(reply, text, calls)
            if text:
                self._remember(reply, {"role": "assistant", "content": text})
            reply.generated = True
            async with reply.lock:                           # the audio of a holding phrase may still be coming in
                self._close(reply, self._response(reply))
            await self.playout.drained()
        except Exception as exc:  # noqa: BLE001 - a failed reply must not end the call
            log.exception("reply failed")
            await reply.committed.wait()
            await self.send("error", error={"type": "server_error", "message": str(exc)[:300]})
            if self.reply is reply:
                self.clearing = asyncio.create_task(self._failed(reply))
            return
        if self.reply is reply:
            self.reply = None
            for task in reply.side:
                task.cancel()
            await self._sync_playing()

    async def _failed(self, reply: Reply) -> None:
        """Clear up after a reply that failed, and start it again, once; not if a tool may have run without an answer."""
        if self.reply is not reply:                          # the caller has spoken meanwhile
            return
        again = not reply.restarted and not self.waiting
        await self._stop("failed", "failed")
        if again:
            await self._restart()

    def _remember(self, reply: Reply, message: dict) -> None:
        """What the step has said and called becomes part of the history."""
        self.history.append(message)
        reply.said.append((message, reply.words))
        reply.words = []

    async def _step(self, reply: Reply) -> tuple[str, tuple]:
        """One model step, spoken as it is written. Returns its text and its tool calls."""
        sentences, calls, clips = [], (), asyncio.Queue()
        reply.words = []

        def add(sentence: str) -> None:
            sentences.append(sentence)
            reply.pending += 1
            clips.put_nowait(self._clip(reply, sentence))

        async def write() -> None:
            nonlocal calls
            chunker, said = Chunker(), False
            try:
                async with contextlib.aclosing(self.thinker.step(list(self.history), self.tools)) as events:
                    async for event in events:
                        reply.progress_at = self.now
                        if event.kind == "text":
                            said = said or bool(event.text.strip())
                            for sentence in chunker.push(event.text):
                                add(sentence)
                        elif event.kind == "tool_start" and self.fillers and not said and not reply.held:
                            kind = "write" if WRITES.match(event.text) else "look"       # silent so far: say that we are on it
                            reply.side.append(asyncio.create_task(self._hold(reply, kind)))
                        elif event.kind == "calls":
                            calls = event.calls
                for sentence in chunker.flush():
                    add(sentence)
            finally:
                clips.put_nowait(None)

        writer = asyncio.create_task(write())
        reply.side.append(writer)
        try:
            while (clip := await clips.get()) is not None:
                await self._say(reply, clip)
                reply.pending -= 1
            await writer
        finally:
            writer.cancel()
            reply.pending = 0
        return join(sentences), calls

    def _clip(self, reply: Reply, text: str) -> Clip:
        clip = Clip(text, self.tts.stream(text, self.wire_out.rate, self.voice))
        reply.side.append(clip.task)
        return clip

    async def _say(self, reply: Reply, clip: Clip, phrase: bool = False) -> bool:
        """Put a clip on the playout, piece by piece as it is synthesized. A holding phrase (``phrase``) is dropped when
        the model's own words are there first, and never enters the history."""
        pcm = await clip.piece()
        await reply.committed.wait()
        async with reply.lock:
            if pcm is None or self.reply is not reply or (phrase and (reply.words or reply.pending or reply.generated)):
                clip.task.cancel()
                return False
            message = self._message(reply, clip.text)
            response = message["response"]
            response.filling += 1
            spoken = Spoken(clip.text, self.playout.schedule(message, pcm), len(clip.text) * CHAR_S)
            if reply.first_audio is None:
                reply.first_audio = spoken.start
            if not phrase:
                reply.words.append(spoken)
            try:
                while (pcm := await clip.piece()) is not None:
                    self.playout.schedule(message, pcm)
                    spoken.seconds = max(spoken.seconds, self.playout.end_s - spoken.start)
                spoken.seconds = self.playout.end_s - spoken.start
            finally:
                response.filling -= 1
                self._end(response)
        return True

    async def _hold(self, reply: Reply, kind: str) -> bool:
        """Say a holding phrase, unless one is on its way already."""
        if reply.holding:
            return False
        reply.holding = reply.held = True
        chinese = CJK.search(self.history[0]["content"][:2000]) is not None
        phrase = random.choice((PHRASES_ZH if chinese else PHRASES)[kind])
        try:
            return await self._say(reply, self._clip(reply, phrase), phrase=True)
        except RuntimeError:                                  # no speech for a phrase: the turn goes on without it
            return False
        finally:
            reply.holding = False

    async def _keep_company(self, reply: Reply) -> None:
        """A holding phrase when the caller would otherwise wait in silence: before the first word, and while tools run."""
        said = 0
        while not reply.generated and said < MAX_HOLDS:
            await asyncio.sleep(0.05)
            if self.turn_ms is not None or self.caller_talks or reply.words or reply.pending or reply.holding:
                continue
            quiet = self.now - max(self.playout.end_s, reply.committed_at)
            if quiet >= HOLD_AFTER_S if reply.first_audio is None else reply.rounds and quiet >= STILL_AFTER_S:
                if await self._hold(reply, "still" if reply.rounds else "hold"):
                    said += 1
                else:
                    await asyncio.sleep(1.0)                  # the model was faster, or there is no speech to be had

    async def _call_tools(self, reply: Reply, text: str, calls) -> None:
        reply.rounds += 1
        self._remember(reply, {"role": "assistant", "content": text, "calls": calls})
        self.waiting = {c.id: asyncio.get_running_loop().create_future() for c in calls}
        outputs = list(self.waiting.values())
        # The calls go out now, not behind the words or the phrase still playing: into the response that is on the air.
        response = None
        while response is None:
            if self.on_air is None:
                self._response(reply)
            while self.on_air is None:
                await asyncio.sleep(0.005)
            async with self.sending:
                if (response := self.on_air) is not None:         # else it has ended meanwhile
                    await self._send_calls(response, calls)
        self._close(reply, reply.response or response)
        async with asyncio.timeout(TOOL_TIMEOUT_S):
            await asyncio.gather(*outputs)
        reply.progress_at = self.now

    async def _send_calls(self, response: Response, calls) -> None:
        for call in calls:
            item = {"id": new_id("item"), "type": "function_call", "call_id": call.id, "name": call.name}
            place = {"response_id": response.id, "output_index": len(response.items) + (response.message is not None)}
            at = {**place, "item_id": item["id"], "call_id": call.id}
            response.items.append({**item, "status": "completed", "arguments": call.arguments})
            await self.send("response.output_item.added", **place, item={**item, "status": "in_progress", "arguments": ""})
            await self.send("response.function_call_arguments.delta", **at, delta=call.arguments)
            await self.send("response.function_call_arguments.done", **at, name=call.name, arguments=call.arguments)
            await self.send("response.output_item.done", **place, item=response.items[-1])

    # ── Realtime responses: their events go through the playout, in step with the audio ──
    def _response(self, reply: Reply) -> Response:
        if reply.response is None:
            response = reply.response = Response()

            async def created() -> None:
                async with self.sending:                     # the one before has ended
                    self.on_air = response
                    await self.send("response.created", response={"id": response.id, "object": "realtime.response",
                                                                  "status": "in_progress", "output": []})
            self.playout.event(created)
        return reply.response

    def _message(self, reply: Reply, text: str) -> dict:
        """The response's message item, opened on first use, with ``text`` added to its transcript."""
        response = self._response(reply)
        if response.message is None:
            message = response.message = {"id": new_id("item"), "response": response, "index": len(response.items),
                                          "words": [], "open": False}
            place = {"response_id": response.id, "output_index": message["index"]}

            async def opened() -> None:
                message["open"] = True
                await self.send("response.output_item.added", **place, item={
                    "id": message["id"], "type": "message", "role": "assistant", "status": "in_progress", "content": []})
                await self.send("response.content_part.added", **place, item_id=message["id"], content_index=0,
                                part={"type": "audio", "transcript": ""})
            self.playout.event(opened)
        message = response.message

        async def words() -> None:
            delta = (" " if message["words"] and not CJK.match(text[0]) else "") + text
            message["words"].append(delta)
            await self.send("response.output_audio_transcript.delta", response_id=response.id, item_id=message["id"],
                            output_index=message["index"], content_index=0, delta=delta)
        self.playout.event(words)
        return message

    async def _send_audio(self, message: dict, pcm) -> None:
        await self.send("response.output_audio.delta", response_id=message["response"].id, item_id=message["id"],
                        output_index=message["index"], content_index=0,
                        delta=base64.b64encode(self.wire_out.encode(pcm)).decode("ascii"))

    def _close(self, reply: Reply, response: Response) -> None:
        """``response.done`` once its audio is out; the turn's next output opens the next response."""
        reply.response = None
        if not response.closing:
            response.closing = True
            self._end(response)

    def _end(self, response: Response) -> None:
        if response.closing and not response.filling:
            self.playout.event(lambda: self._finish(response, "completed"))

    async def _finish(self, response: Response, status: str, reason: str | None = None) -> None:
        async with self.sending:
            if self.on_air is not response:                  # it has ended already
                return
            self.on_air = None
            output, message = list(response.items), response.message
            if message is not None and message["open"]:
                transcript = "".join(message["words"])
                place = {"response_id": response.id, "output_index": message["index"]}
                at = {**place, "item_id": message["id"], "content_index": 0}
                item = {"id": message["id"], "type": "message", "role": "assistant",
                        "status": "completed" if status == "completed" else "incomplete",
                        "content": [{"type": "output_audio", "transcript": transcript}]}
                await self.send("response.output_audio.done", **at)
                await self.send("response.output_audio_transcript.done", **at, transcript=transcript)
                await self.send("response.content_part.done", **at, part={"type": "audio", "transcript": transcript})
                await self.send("response.output_item.done", **place, item=item)
                output.insert(message["index"], item)
            details = {"status_details": {"type": status, "reason": reason}} if status != "completed" else {}
            await self.send("response.done", response={"id": response.id, "object": "realtime.response", "status": status,
                                                       "output": output, "usage": None, **details})
