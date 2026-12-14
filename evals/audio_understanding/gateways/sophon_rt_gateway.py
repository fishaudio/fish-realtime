"""Sophon-Realtime v2 real-time evaluation gateway (OpenAI chat-completions face).

Sophon-Realtime v2 (AdventistsAI/Sophon-Realtime-v2-29B) serves ws /v1/realtime, a subset of the
OpenAI Realtime events, in full duplex: the client sends microphone audio continuously (silence
included), the gateway's own VAD and the model's turn judge decide when the user has finished, and
the reply is spoken (its text arrives as response.output_text.delta). This gateway plays each chat
request through one fresh realtime session, so fish-rt-eval's openai_chat client (an HTTP backend) can drive it.

How a request is played:

* History (AudioMC) is seeded, not generated: each user turn is sent as conversation.item.create
  (input_audio / input_text) and each dataset assistant turn as an assistant item, which the bench
  copy of Sophon's gateway (sophon/gateway_bench.patch applied to the model's gateway.py) closes into a
  history turn, the way Sophon's own /v1/chat/completions builds history from messages. Sophon's
  model reads each user turn as one whole clip in either path; only the final turn is streamed.
* The final user turn's audio is streamed at 1x in 100 ms frames, followed by silence for the rest
  of the session. The model takes the turn when its turn judge (or the 2 s silence fallback) says
  so; user audio arriving after a reply started stops that reply (Sophon's own barge-in).
* Audio-only final turn (Big Bench Audio, AudioMC): the answer is the first reply created no more
  than 1.0 s before the clip's last voiced frame that completes. Replies stopped by the rest of the
  clip, or finished before it, answered part of it and are not used.
* Final turn with a typed question (MMAU, MMAR, MMSU, MMAU-Pro): the clip is streamed; the model's
  reply to the clip (if any) is let run until it ends or REACTION_CAP_S (120) s after its first words (Sophon
  keeps a heard turn in its history only once a reply to it has spoken, so this reply is not
  cancelled); then the question goes in as a user text item plus response.create, and the answer
  is the reply to it. If the clip never got a reply with words, the question item carries the clip's
  audio as well (counted as audio_resent). So does a clip none of whose replies with words is in Sophon's history
  when the question goes: every such reply was merged (stopped by the clip's own audio before
  MERGE_S (8) s of its task's audio had been sent; Sophon's gateway keeps it out of its history; counted as
  reaction_merged) or was still speaking (the reaction cap). And the question waits QUESTION_GRACE_S (0.5) s after
  the last reply ended, with no reply open and no call pending (a reply starting meanwhile is waited for; counted as
  reply_during_grace): Sophon adds a reply to its history only after closing its speech synthesis, a moment after
  response.done, and a question arriving before that drops it. A kept reply covers the clip only up to where Sophon
  cut the audio it answers: if no kept reply's input was cut later than TAIL_S (0.5) s before the clip's last voiced
  frame (cut time from the bench copy's response.created input_cut_ago_s), the question waits for a reply to the rest of the clip, as for
  the clip at first (tail_wait_s), and carries the clip's audio if none comes (tail_reacted = 0).
* Silence: if no reply starts within --auto-wait seconds when one is expected, "Please answer the
  question." is sent as a user text item plus response.create, at most --max-triggers times; then
  HTTP 422 "no answer after N requests" (model silence, kept as final on resume).
* Delegation mode (--delegate): the session declares one function tool, delegate(query). Sophon's
  thinker decides whether to call it; a call arrives as response.function_call_arguments.done
  inside a reply that says one short line and ends. The query goes to the backend shared by every
  delegation runs (minicpmo_duplex_gateway.ask_backend: DeepSeek-V4.1-Flash on
  OpenRouter, thinking on, 180-character answer, 420 s timeout, temperature 0.3); the result goes
  back as a function_call_output item, and Sophon speaks the answer as a new reply by itself. The
  answer is what is spoken after the latest result. If Sophon stays silent after the result (through the
  same --auto-wait / --max-triggers silence rule), the answer is the turn's own earlier replies (e.g. the line
  said with the call), as MOSS-Live, Higgs and AmphionLive delegation mode do; with none, 422 as for silence. Either
  way it is final (stats: silent_after_result), never a 5xx that would be retried. At most 3 calls are executed per request; later
  calls get "I can't take on another task right now.". Sophon's thinker only runs with COWORK=1,
  so delegation mode runs on a thinking gateway.
* The request's system message is ignored (Sophon's own system prompt is kept) and counted.

    python sophon_rt_gateway.py --sophon-url ws://127.0.0.1:18110/v1/realtime --port 19810 --model-id sophon-rt-c1
    (thinking on: a COWORK=1 Sophon server and --model-id sophon-rt-c2)
"""

import argparse
import asyncio
import base64
import json
import logging
import os
import sys
import time
import uuid
from typing import Any

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minicpmo_duplex_gateway import NoAnswer, ask_backend, parse_turns  # noqa: E402

LOG = logging.getLogger("sophon_rt_gateway")
SR = 16000
TRIGGER = "Please answer the question."
EARLY_S = 1.0
# Sophon's gateway (gateway_rt.py, MERGE_S) drops a released reply from its history when the user speaks again
# before this many seconds of the reply's audio have been sent: the reply is "merged" and its audio goes on into
# the next utterance. The client counts each reply's audio deltas the same way (24 kHz PCM16 bytes / 48000).
MERGE_S = 8.0
# Sophon adds a reply to its history only after closing the reply's speech synthesis, a moment after response.done
# (gateway_rt.py run_reply `finally`). A question that arrives in between stops the reply task there
# (response.create -> start_now -> stop_reply), so the reply never enters history. The question waits until this long
# after the last reply to the clip ended (every reply lost this way ended <= 0.02 s before the question).
QUESTION_GRACE_S = 0.5
# A reply covers the clip up to where Sophon cut the user audio it answers: start_reply() snapshots the utterance (t0);
# a speculative reply released later keeps that audio, and release() clears the utterance, so the frames between are
# dropped; speech after the release waits in Sophon's pending utterance, which a typed question does not take in. The
# clip counts as reacted to only if a reply it keeps had its input cut no earlier than this many seconds before the
# clip's last voiced frame (voiced_end_s). response.created comes later (after the release; after the first clause,
# + LONG_HOLD after long utterances; after the thinker in thinking / tool mode), so the cut time is read from BENCH PATCH 2's
# input_cut_ago_s on response.created; a reply without it does not count (the clip's audio is resent).
TAIL_S = 0.5
# Typed questions wait for the reply to the clip to end, at most this long after its first words (20 s would cut a
# third of the thinking-mode replies).
REACTION_CAP_S = 120.0
DELEGATE_TOOL = {
    "type": "function",
    "name": "delegate",
    "description": ("Hand a difficult task (multi-step reasoning, calculation, specialist knowledge) to a "
                    "specialist backend model. It cannot hear audio: put everything it needs into the query, "
                    "including what you heard, the question and any answer options. It returns one short "
                    "answer to speak."),
    "parameters": {"type": "object",
                   "properties": {"query": {"type": "string", "description": "The complete, self-contained task."}},
                   "required": ["query"]},
}
CAPPED = "I can't take on another task right now."


def pcm16(audio) -> bytes:
    import numpy as np

    return (np.clip(audio, -1.0, 1.0) * 32767).astype("<i2").tobytes()


def voiced_end_s(audio, frame=320, threshold=0.01) -> float:
    """Seconds into the clip just past its last frame above about -40 dBFS (0.0 if silent)."""
    import numpy as np

    n = len(audio) // frame
    if n == 0:
        return 0.0
    rms = np.sqrt(np.mean(audio[: n * frame].reshape(n, frame) ** 2, axis=1))
    loud = np.nonzero(rms >= threshold)[0]
    return float((loud[-1] + 1) * frame / SR) if loud.size else 0.0


class Session:
    def __init__(self, ws, args, backend):
        self.ws, self.args, self.backend = ws, args, backend
        self.t0 = time.monotonic()
        self.responses: dict[str, dict] = {}
        self.order: list[str] = []
        self.events: dict[str, asyncio.Event] = {}
        self.errors: list[dict] = []
        self.calls: list[dict] = []
        self.call_tasks: list[asyncio.Task] = []
        self.last_result_t: float | None = None
        self.speech_started = 0
        self.last_thought = 0.0
        self.thought_tokens = 0
        self.closed = False
        self.typed = False  # a typed item (the question) has been sent; until then every reply is to streamed audio
        # Sophon's current reply task: one response, or (tool mode) responses that ended with a call and the response
        # then written from the result; its audio as Sophon counts it (`sent`, cumulative over the task).
        self.task: list[str] = []
        self.task_s = 0.0
        self.task_open = False

    def now(self) -> float:
        return round(time.monotonic() - self.t0, 3)

    async def send(self, **event) -> None:
        await self.ws.send_str(json.dumps(event))

    def mark(self, name: str) -> asyncio.Event:
        return self.events.setdefault(name, asyncio.Event())

    async def receive(self) -> None:
        import aiohttp

        async for message in self.ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                if message.type in (aiohttp.WSMsgType.CLOSED, aiohttp.WSMsgType.ERROR):
                    break
                continue
            event = json.loads(message.data)
            kind = event.get("type")
            self.mark(kind).set()
            if kind == "response.created":
                rid = (event.get("response") or {}).get("id")
                # BENCH PATCH 2: seconds since Sophon released the reply's task / cut the user audio it answers
                rel, cut = event.get("released_ago_s"), event.get("input_cut_ago_s")
                self.responses[rid] = {"t": self.now(), "text": "", "status": None, "call": False,
                                       "released_t": round(self.now() - rel, 3) if isinstance(rel, (int, float)) else None,
                                       "input_cut_t": round(self.now() - cut, 3) if isinstance(cut, (int, float)) else None}
                self.order.append(rid)
                if not self.task_open:
                    self.task, self.task_s = [], 0.0
                self.task.append(rid)
                self.task_open = True
            elif kind == "response.output_audio.delta":
                info = self.responses.get(event.get("response_id"))
                if info is not None:
                    delta = event.get("delta") or ""
                    seconds = (len(delta) * 3 // 4 - delta[-2:].count("=")) / 48000  # 24 kHz PCM16, as Sophon's `sent`
                    info["audio_s"] = info.get("audio_s", 0.0) + seconds
                    if self.task and self.task[-1] == event.get("response_id"):
                        self.task_s += seconds
            elif kind == "response.output_text.delta":
                info = self.responses.get(event.get("response_id"))
                if info is not None:
                    info["text"] += event.get("delta") or ""
                    info.setdefault("first_text_t", self.now())
            elif kind == "response.function_call_arguments.done":
                info = self.responses.get(event.get("response_id"))
                if info is not None:
                    info["call"] = True
                self.on_call(event)
            elif kind == "response.done":
                resp = event.get("response") or {}
                info = self.responses.get(resp.get("id"))
                if info is not None:
                    info["status"] = resp.get("status")
                    info["end_t"] = self.now()
                    if self.task and self.task[-1] == resp.get("id") and not (info["call"] and info["status"] == "completed"):
                        self.task_open = False  # a call response ends with the call; the task goes on with the result
            elif kind == "input_audio_buffer.speech_started":
                self.speech_started += 1
                # The gateway stops its running reply task (barge-in) and, if less than MERGE_S s of the task's audio
                # has been sent, merges the whole task into the user's next utterance instead of keeping it in
                # history. It merges only a task that owns user audio frames: every task before a typed item does
                # (it answers streamed audio).
                if self.task_open and not self.typed and self.task_s < MERGE_S:
                    for r in self.task:
                        self.responses[r]["merged"] = True
                self.task_open = False
            elif kind == "thought.delta":
                self.last_thought = time.monotonic()
                self.thought_tokens += 1
            elif kind == "error":
                self.errors.append({"t": self.now(), **(event.get("error") or {})})
        self.closed = True

    def on_call(self, event: dict) -> None:
        record = {"t": self.now(), "call_id": event.get("call_id"), "name": event.get("name")}
        try:
            record["query"] = str(json.loads(event.get("arguments") or "{}").get("query") or "")
        except (ValueError, AttributeError):
            record["query"] = str(event.get("arguments") or "")
        self.calls.append(record)
        self.call_tasks.append(asyncio.create_task(self.answer_call(record)))

    async def answer_call(self, record: dict) -> None:
        executed = sum(1 for c in self.calls if c.get("executed"))
        if self.backend is None or record["name"] != "delegate" or executed >= self.backend["max_delegations"]:
            record.update(executed=False, content=CAPPED if self.backend is not None else "no such tool")
            output = record["content"]
        else:
            record["executed"] = True
            content, stats = await asyncio.to_thread(ask_backend, self.backend, record["call_id"], record["query"])
            record.update(content=content, **{k: v for k, v in stats.items() if k not in ("query", "content")})
            output = content
        await self.send(type="conversation.item.create",
                        item={"type": "function_call_output", "call_id": record["call_id"], "output": output})
        record["result_t"] = self.now()
        self.last_result_t = time.monotonic()

    def failed_call(self) -> BaseException | None:
        """A delegate call whose backend gave up (every attempt failed): the request fails at once (500, retried as for
        the other delegation runs), wherever it is waiting. An infrastructure failure unless every attempt completed
        with finish_reason=length and no final answer: that is the delegated system's own behaviour and, after all
        passes, counts as delegation_not_delivered (scored as no answer)."""
        for task in self.call_tasks:
            if task.done() and not task.cancelled() and task.exception() is not None:
                return task.exception()
        return None

    def busy(self) -> bool:
        return any(self.responses[r]["status"] is None for r in self.order)

    def active(self) -> bool:
        """A reply is speaking, the thinker is writing (thought events), or a tool call awaits its result."""
        return (self.busy() or time.monotonic() - self.last_thought < 2.0
                or any(not c.get("result_t") for c in self.calls))


async def mic(session: Session, queue: list, chunk_ms: int, sent: dict) -> None:
    """Streams queued PCM at 1x in chunk_ms frames, and silence when nothing is queued."""
    chunk = SR * 2 * chunk_ms // 1000
    silence = bytes(chunk)
    interval = chunk_ms / 1000
    next_at = time.monotonic()
    while True:
        if queue and queue[0]:
            frame = queue[0][:chunk]
            queue[0] = queue[0][chunk:]
            sent["audio"] += len(frame)
            frame += bytes(chunk - len(frame))
        else:
            if queue and not queue[0]:
                queue.pop(0)
            frame = silence
        await session.send(type="input_audio_buffer.append", audio=base64.b64encode(frame).decode())
        sent["drained"] = not queue or (len(queue) == 1 and not queue[0])
        next_at = max(next_at + interval, time.monotonic() - 1.0)
        await asyncio.sleep(max(0.0, next_at - time.monotonic()))


async def wait_for(predicate, timeout: float, session: Session, step: float = 0.1) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        if session.closed:
            raise RuntimeError(f"realtime session closed; errors: {session.errors[-3:]}")
        if (failed := session.failed_call()) is not None:  # e.g. a hand-off made while reacting to the clip
            raise failed
        await asyncio.sleep(step)
    return predicate()


async def run_request(http, args, backend, turns: list[dict]) -> tuple[str, dict]:
    ws = await http.ws_connect(args.sophon_url, max_msg_size=0, heartbeat=30)
    session = Session(ws, args, backend)
    receiver = asyncio.create_task(session.receive())
    sent = {"audio": 0, "drained": True}
    queue: list[bytes] = []
    mic_task = None
    stats: dict[str, Any] = {"triggers": 0, "audio_resent": 0, "history_turns": len(turns) - 1}
    try:
        # thought_events only adds events (the thinker's stream), so the client can tell a reply is being prepared.
        setup = {"extra_body": {"language": "en", "thought_events": True}, "turn_detection": {"type": "server_vad"}}
        if backend is not None:
            setup["tools"] = [DELEGATE_TOOL]
        await session.send(type="session.update", session=setup)
        if not await wait_for(lambda: "session.updated" in session.events and session.events["session.updated"].is_set(),
                              30, session):
            raise RuntimeError("no session.updated")

        # History: user parts as items; an assistant item closes them into one history turn.
        for turn in turns[:-1]:
            content = []
            if turn["role"] == "user":
                if turn["audio"] is not None:
                    content.append({"type": "input_audio", "audio": base64.b64encode(pcm16(turn["audio"])).decode(),
                                    "format": "pcm16", "sample_rate_hz": SR})
                if turn["text"]:
                    content.append({"type": "input_text", "text": turn["text"]})
            else:
                content.append({"type": "input_text", "text": turn["text"]})
            created = session.mark("conversation.item.created")
            created.clear()
            await session.send(type="conversation.item.create",
                               item={"type": "message", "role": turn["role"], "content": content})
            if not await wait_for(created.is_set, 30, session):
                raise RuntimeError("no conversation.item.created for a history turn")

        final = turns[-1]
        audio = final["audio"]
        mic_task = asyncio.create_task(mic(session, queue, args.chunk_ms, sent))
        clip_start = time.monotonic()
        voiced = 0.0
        if audio is not None:
            voiced = voiced_end_s(audio)
            sent["drained"] = False
            queue.append(pcm16(audio))
            await wait_for(lambda: sent["drained"], len(audio) / SR + 60, session, 0.05)
        clip_end = time.monotonic()
        stats.update(audio_s=round(len(audio) / SR, 3) if audio is not None else 0.0, voiced_end_s=round(voiced, 3),
                     streamed_s=round(clip_end - clip_start, 3))
        target_from = len(session.order)

        async def request(text: str, with_audio=None) -> None:
            content = []
            if with_audio is not None:
                content.append({"type": "input_audio", "audio": base64.b64encode(pcm16(with_audio)).decode(),
                                "format": "pcm16", "sample_rate_hz": SR})
            content.append({"type": "input_text", "text": text})
            session.typed = True
            await session.send(type="conversation.item.create", item={"type": "message", "role": "user", "content": content})
            await session.send(type="response.create")

        if final["text"]:
            # Let the reply to the clip (if any) speak, so the heard clip stays in Sophon's history: wait until
            # it has spoken words, or nothing has happened for reaction_start_wait s.
            def spoken() -> list[str]:
                return [r for r in session.order if session.responses[r].get("first_text_t") is not None]

            quiet_since = time.monotonic()
            while audio is not None and not spoken() and time.monotonic() - clip_end < args.reaction_max:
                if session.closed:
                    raise RuntimeError(f"realtime session closed; errors: {session.errors[-3:]}")
                if (failed := session.failed_call()) is not None:
                    raise failed
                if session.active():
                    quiet_since = time.monotonic()
                elif time.monotonic() - quiet_since >= args.reaction_start_wait:
                    break
                await asyncio.sleep(0.1)
            def pending() -> bool:
                return any(not c.get("result_t") for c in session.calls)

            t_first = None
            if spoken():
                t_first = time.monotonic()
                # A tool call made while reacting is waited for with its reply (bounded by the answer timeout).
                await wait_for(lambda: not session.active() or (time.monotonic() - t_first >= args.reaction_cap
                                                                 and not pending()),
                               args.answer_timeout, session)
                stats["reaction_s"] = round(time.monotonic() - t_first, 3)

            def capped() -> bool:  # the reaction cap: the question goes even while a reply to the clip speaks
                return t_first is not None and time.monotonic() - t_first >= args.reaction_cap and not pending()

            def in_flight() -> bool:  # a reply open, a call awaiting its result, or a tool task awaiting its answer
                return session.busy() or pending() or session.task_open

            # Grace: Sophon puts a reply task into its history only when the task ends, after closing its speech
            # synthesis (a moment after response.done), and a question arriving before that drops it. So the question
            # waits until nothing is in flight and QUESTION_GRACE_S have passed since the last reply ended. A reply or
            # task in flight is waited for like the reaction (bounded by the reaction cap from the reaction's first
            # words, or from when the grace saw it), then the grace starts over; a reply that has ended always gets
            # its grace. Not when the question is already due with a reply speaking or a call pending (reaction cap,
            # reaction_max: as before).
            async def grace(due_if_open: bool = True) -> None:
                nonlocal t_first
                if due_if_open and (session.busy() or pending()):
                    return  # the question is due with a reply speaking or a call pending (reaction cap, reaction_max)
                n_before = len(session.order)
                while True:
                    if in_flight():
                        if capped():
                            break
                        if t_first is None:
                            t_first = time.monotonic()
                        if not await wait_for(lambda: not in_flight() or capped(), args.answer_timeout, session):
                            break
                        continue
                    ends = [session.responses[r]["end_t"] for r in session.order if session.responses[r].get("end_t") is not None]
                    left = round(QUESTION_GRACE_S - (session.now() - max(ends)), 3) if ends else 0.0  # ms, as now()
                    if left <= 0:
                        break
                    stats["question_grace_s"] = round(stats.get("question_grace_s", 0.0) + left, 3)
                    await asyncio.sleep(left)
                if len(session.order) > n_before:
                    stats["reply_during_grace"] = stats.get("reply_during_grace", 0) + len(session.order) - n_before

            def unfinished(r: str) -> bool:  # still speaking, or part of a reply task that has not ended
                return session.responses[r]["status"] is None or (session.task_open and r in session.task)

            def kept() -> list[str]:
                # The clip is in Sophon's history only through a reply with words whose task has ended (any status: a
                # stopped or failed reply is kept too) and was not merged into a later utterance. A reply or task
                # still unfinished when the question goes (reaction cap) is stopped by it and may not reach history
                # before the question is answered.
                return [r for r in spoken() if not unfinished(r) and not session.responses[r].get("merged")]

            voiced_at = clip_start - session.t0 + voiced if audio is not None else None  # session time

            def tail_reacted() -> bool:  # a kept reply whose input was cut after the clip's speech (TAIL_S)
                return any(session.responses[r]["input_cut_t"] is not None
                           and session.responses[r]["input_cut_t"] >= voiced_at - TAIL_S for r in kept())

            await grace()
            if audio is not None and spoken() and not tail_reacted() and not in_flight():
                # The clip went on after the replies Sophon keeps (or kept none): wait for a reply to the rest, as for
                # the clip at first (nothing for reaction_start_wait s ends it, reaction_max at most); it is waited for
                # like the reaction. Not when the question is already due with a reply in flight (reaction cap).
                n_tail, t_tail, quiet_since = len(session.order), time.monotonic(), time.monotonic()
                while (not any(session.responses[r].get("first_text_t") is not None for r in session.order[n_tail:])
                       and time.monotonic() - t_tail < args.reaction_max):
                    if session.closed:
                        raise RuntimeError(f"realtime session closed; errors: {session.errors[-3:]}")
                    if (failed := session.failed_call()) is not None:
                        raise failed
                    if in_flight() or session.active():
                        quiet_since = time.monotonic()
                    elif time.monotonic() - quiet_since >= args.reaction_start_wait:
                        break
                    await asyncio.sleep(0.1)
                stats["tail_wait_s"] = round(time.monotonic() - t_tail, 3)
                if any(session.responses[r].get("first_text_t") is not None for r in session.order[n_tail:]):
                    t_first = time.monotonic()  # the reaction cap's clock for the reply to the rest
                    await grace(due_if_open=False)
                stats["tail_reacted"] = int(tail_reacted())

            if spoken():
                stats["reaction"] = " ".join(session.responses[r]["text"].strip() for r in spoken())[:2000]
                if any(session.responses[r]["input_cut_t"] is None for r in spoken()):
                    stats["input_cut_unknown"] = sum(1 for r in spoken() if session.responses[r]["input_cut_t"] is None)
                stats["reaction_interrupted"] = session.busy() or session.task_open
            # Without a kept reply to the whole clip, the question carries the clip's audio, as when it got no reply.
            resend = audio if (audio is not None and not (kept() and tail_reacted())) else None
            if resend is not None and spoken():
                stats["reaction_merged"] = sum(1 for r in spoken() if session.responses[r].get("merged"))
                if any(unfinished(r) for r in spoken()):
                    stats["reaction_open"] = sum(1 for r in spoken() if unfinished(r))
            stats["audio_resent"] = int(resend is not None)
            target_from = len(session.order)
            question_t = session.now()
            await request(final["text"], resend)
            stats["question_t"] = question_t
            expected_from = time.monotonic()
        else:
            target_from = 0
            expected_from = clip_end
            question_t = None

        # The answer: replies from target_from on (audio-only: created no more than EARLY_S before the
        # clip's last voiced frame), ignoring replies that were stopped, until one completes; with
        # delegation mode, what is spoken after the latest tool result.
        voiced_t = clip_start + voiced
        early_cut = session.t0 if final["text"] else voiced_t - EARLY_S

        def candidates() -> list[str]:
            out = []
            for rid in session.order[target_from:]:
                info = session.responses[rid]
                if session.t0 + info["t"] < early_cut - 1e-6:
                    continue
                if info["status"] in ("cancelled", "failed"):
                    continue
                out.append(rid)
            return out

        def answered() -> bool:
            if any(not c.get("result_t") for c in session.calls):
                return False
            rids = [r for r in candidates() if not session.responses[r]["call"]]
            if session.calls:
                last = max(c["result_t"] for c in session.calls)
                rids = [r for r in rids if session.responses[r]["t"] >= last]
            return any(session.responses[r]["status"] == "completed" and session.responses[r]["text"].strip()
                       for r in rids) and not session.busy()

        def earlier() -> list[str]:
            """The turn's own replies with words (including the one that made the call): the answer when Sophon stays
            silent after the latest tool result."""
            return [r for r in candidates()
                    if session.responses[r]["status"] == "completed" and session.responses[r]["text"].strip()]

        deadline = time.monotonic() + args.answer_timeout
        waiting_since = expected_from
        silent_after_result = False
        while not answered():
            if session.closed:
                raise RuntimeError(f"realtime session closed; errors: {session.errors[-3:]}")
            if (failed := session.failed_call()) is not None:
                raise failed
            if time.monotonic() > deadline:
                raise RuntimeError(f"no answer within {args.answer_timeout}s")
            # With tool calls, the replies said before the result stay candidates, so only activity (a reply
            # speaking, thought events, a call awaiting its result) holds off the silence rule.
            if session.active() or (candidates() and not session.calls):
                waiting_since = time.monotonic()
            elif time.monotonic() - waiting_since >= args.auto_wait:
                if stats["triggers"] >= args.max_triggers:
                    if session.calls and earlier():
                        silent_after_result = True
                        break
                    # Kept for the gateway log: tells model silence apart from replies Sophon's gateway failed or cancelled.
                    silent = NoAnswer(f"no answer after {stats['triggers']} requests"
                                      + (" (silent after the delegate result)" if session.calls else ""))
                    silent.stats = {**stats, "no_answer": True, "silent_after_result": bool(session.calls),
                                    "errors": session.errors,
                                    "replies": [{"id": r, "status": session.responses[r]["status"],
                                                 "call": bool(session.responses[r]["call"]),
                                                 "text": session.responses[r]["text"][:200]} for r in session.order],
                                    "calls": session.calls, "thought_events": session.thought_tokens}
                    raise silent
                stats["triggers"] += 1
                target_from = min(target_from, len(session.order))
                await request(TRIGGER)
                waiting_since = time.monotonic()
            await asyncio.sleep(0.1)

        stats["silent_after_result"] = silent_after_result
        if silent_after_result:
            rids = earlier()
        else:
            rids = [r for r in candidates() if not session.responses[r]["call"]]
            if session.calls:
                last = max(c["result_t"] for c in session.calls)
                rids = [r for r in rids if session.responses[r]["t"] >= last]
            rids = [r for r in rids if session.responses[r]["status"] == "completed" and session.responses[r]["text"].strip()]
        # Only replies to the question (or, audio-only, to the clip's end) are scored: never the reply to the clip
        # that came before a typed question.
        after = set(session.order[target_from:])
        if not rids or any(r not in after for r in rids) or (
                question_t is not None and any(session.responses[r]["t"] < question_t for r in rids)):
            raise RuntimeError(f"answer selection error: {rids} not all after the question (from {target_from})")
        answer = " ".join(session.responses[r]["text"].strip() for r in rids)
        first_answer = session.responses[rids[0]]
        # First speech after the question (audio-only: after the clip's last voiced frame), any reply, and the
        # first words of the answer itself (after a tool result, for hand-offs).
        ref_t = question_t if question_t is not None else round(voiced_t - session.t0, 3)
        spoken_after = [session.responses[r] for r in session.order[target_from:]
                        if session.responses[r].get("first_text_t") is not None and session.responses[r]["t"] >= ref_t - EARLY_S]
        stats["first_speech_s"] = round(min(x["first_text_t"] for x in spoken_after) - ref_t, 3) if spoken_after else None
        stats["answer_speech_s"] = round(first_answer.get("first_text_t", first_answer["t"]) - ref_t, 3)
        stats.update(
            answer_created_s=first_answer["t"], answered_s=session.now(),
            answer_vs_voiced_end_s=round(session.t0 + first_answer["t"] - voiced_t, 3) if audio is not None else None,
            replies=[{"id": r, **{k: v for k, v in session.responses[r].items() if k != "text"},
                      "text": session.responses[r]["text"][:200]} for r in session.order],
            calls=session.calls, executed_calls=sum(1 for c in session.calls if c.get("executed")),
            thought_events=session.thought_tokens,
            speech_started=session.speech_started, errors=session.errors,
        )
        return answer, stats
    finally:
        for task in session.call_tasks:
            task.cancel()
        if mic_task is not None:
            mic_task.cancel()
        try:
            await session.send(type="session.close")
        except Exception:  # noqa: BLE001
            pass
        await ws.close()
        receiver.cancel()


def make_app(args, backend):
    import aiohttp
    from aiohttp import web

    gate = asyncio.Semaphore(args.max_sessions)
    log_path = args.log

    async def on_startup(app):
        app["http"] = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None, sock_connect=30))

    async def on_cleanup(app):
        await app["http"].close()

    async def health(request):
        return web.json_response({"object": "list", "data": [{"id": args.model_id, "object": "model"}],
                                  "max_sessions": args.max_sessions})

    async def chat(request):
        body = await request.json()
        request_id = uuid.uuid4().hex[:12]
        try:
            system, turns = await asyncio.to_thread(parse_turns, body.get("messages") or [], args.ffmpeg)
        except ValueError as exc:
            return web.json_response({"detail": str(exc)}, status=400)
        async with gate:
            started = time.time()
            try:
                text, stats = await run_request(request.app["http"], args, backend, turns)
            except NoAnswer as exc:
                LOG.info("request %s: %s", request_id, exc)
                if log_path:
                    with open(log_path, "a") as handle:
                        handle.write(json.dumps({**getattr(exc, "stats", {}), "request_id": request_id,
                                                 "seconds": round(time.time() - started, 3)},
                                                ensure_ascii=False, default=str) + "\n")
                return web.json_response({"detail": f"NoAnswer: {exc}"}, status=422)
            except Exception as exc:  # noqa: BLE001 - a 5xx lets the client retry
                LOG.exception("request %s failed", request_id)
                message = f"{type(exc).__name__}: {exc}"
                if backend is not None:
                    message = message.replace(backend["key"], "<key>")
                return web.json_response({"detail": message[:500]}, status=500)
        stats.update(request_id=request_id, seconds=round(time.time() - started, 3),
                     system_prompt_ignored=bool(system), answer=text[:500])
        if log_path:
            with open(log_path, "a") as handle:
                handle.write(json.dumps(stats, ensure_ascii=False) + "\n")
        return web.json_response({
            "id": f"chatcmpl-{request_id}", "object": "chat.completion", "model": args.model_id,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
            # usage is kept in each item's metadata by fish-rt-eval's openai_chat client: the per-item protocol facts.
            "usage": {"sophon_rt": {k: stats.get(k) for k in (
                "audio_s", "voiced_end_s", "reaction", "reaction_s", "reaction_interrupted", "audio_resent", "question_t",
                "triggers", "first_speech_s", "answer_speech_s", "answer_vs_voiced_end_s", "executed_calls",
                "thought_events", "history_turns", "seconds")} | {
                "calls": [{k: c.get(k) for k in ("t", "query", "content", "executed", "call_seconds", "result_t")}
                          for c in stats.get("calls") or []]}},
            "sophon_rt": stats,
        })

    app = web.Application(client_max_size=512 * 2**20)
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_get("/health", health)
    app.router.add_get("/v1/models", health)
    app.router.add_post("/v1/chat/completions", chat)
    return app


def main() -> None:
    from aiohttp import web

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sophon-url", required=True, help="ws://HOST:PORT/v1/realtime of a Sophon gateway")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--model-id", default="sophon-realtime-v2-rt")
    parser.add_argument("--max-sessions", type=int, default=8)
    parser.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BIN", "ffmpeg"))
    parser.add_argument("--chunk-ms", type=int, default=100)
    parser.add_argument("--auto-wait", type=float, default=None,
                        help="seconds without a reply (none running) before a trigger (default 6; 150 with --delegate, "
                             "whose thinker decides on the tool in silence, without thought events)")
    parser.add_argument("--max-triggers", type=int, default=2)
    parser.add_argument("--reaction-start-wait", type=float, default=None,
                        help="typed questions: quiet seconds after the clip to wait for a reply to the clip to start "
                             "speaking (default 8; 45 with --delegate)")
    parser.add_argument("--reaction-max", type=float, default=180.0,
                        help="typed questions: at most this long after the clip for a reply to the clip to start speaking")
    parser.add_argument("--reaction-cap", type=float, default=REACTION_CAP_S,
                        help="typed questions: seconds after that reply's first words before the question goes in anyway")
    parser.add_argument("--answer-timeout", type=float, default=900.0)
    parser.add_argument("--log", default=None, help="append per-request stats (JSONL)")
    parser.add_argument("--delegate", action="store_true", help="delegation mode: declare the delegate tool")
    parser.add_argument("--backend-url", default="https://openrouter.ai/api/v1")
    parser.add_argument("--backend-model", default="deepseek/deepseek-v4.1-flash")
    parser.add_argument("--backend-key-file", default=os.path.expanduser("~/.openrouter_key"))
    parser.add_argument("--backend-extra", default='{"reasoning": {"enabled": true}}')
    parser.add_argument("--backend-max-chars", type=int, default=180)
    parser.add_argument("--backend-max-tokens", type=int, default=16384)
    parser.add_argument("--backend-timeout", type=float, default=420.0)
    parser.add_argument("--backend-max-delegations", type=int, default=3)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.auto_wait is None:
        args.auto_wait = 150.0 if args.delegate else 6.0
    if args.reaction_start_wait is None:
        args.reaction_start_wait = 45.0 if args.delegate else 8.0
    backend = None
    if args.delegate:
        with open(args.backend_key_file) as handle:
            key = handle.read().strip()
        if not key:
            raise SystemExit(f"{args.backend_key_file} is empty")
        backend = {"url": args.backend_url, "model": args.backend_model, "key": key,
                   "extra": json.loads(args.backend_extra), "max_chars": args.backend_max_chars,
                   "max_tokens": args.backend_max_tokens, "timeout_s": args.backend_timeout,
                   "max_delegations": args.backend_max_delegations}
    web.run_app(make_app(args, backend), host="0.0.0.0", port=args.port, print=None)


if __name__ == "__main__":
    main()
