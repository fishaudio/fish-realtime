"""AmphionLive-1.0 gateway: OpenAI chat-completions in front of the AmphionLive duplex server.

AmphionLive-1.0 (github.com/AmphionTeam/AmphionLive, model_serving/) is served as a
full-duplex WebSocket: the client streams microphone PCM16 16 kHz, the model takes
one step per 80 ms of it and streams its reply back as speech plus its own text
(reply.started / reply.text / reply.done). This gateway lets fish-rt-eval's openai_chat client
drive it. One request = one
fresh session in Q&A mode (mode "qa": the trained plain voice-assistant prompt, no
tools), or, with --backend-url, in delegation mode (below).

* The microphone is the model's clock: audio goes out in 80 ms frames at --speed
  times real time (the server itself admits at most 2x), and silence is sent
  whenever nothing else is, so the model keeps stepping while it answers.
* Each user turn's audio is played as the microphone. Text in a user turn (the
  MMAU/MMAR/MMSU question, exactly as the vLLM backend sends it) goes as typed
  input after the turn's audio, as the trained contract words it:
  input.text {role: user, text: "[USER TEXT #n]\\n<text>", respond: true}, sent on a
  whole second of microphone audio, as the AmphionLive harness paces typed text.
  respond asks the server for a reply once nothing is playing.
* History (AudioMC): assistant text cannot be injected (input.text takes only user
  or tool roles), so earlier user turns are played in order and the model answers
  each itself; its reply must end before the next turn plays. Those replies go to
  the stats.
* A turn is answered once a reply that started after it (after the question was
  read, for a typed question; from the voiced end of the turn's audio, less
  --voiced-tolerance-s, for an audio-only turn, since the model also cuts in at
  pauses inside a recorded turn) has finished and the model then stayed quiet for
  --quiet-s of model time; replies running past --max-reply-s are cut (status
  reply_cap).
* Early replies: a reply that begins at most --early-s
  (1.0 s) before the question was fully delivered also counts. The reference point
  is the server's input.read of a typed question, or the end of an audio-only
  turn's playback (turn start + its audio length). Only when the window above
  gives no answer text (nothing started in it within --max-wait-s, or its replies
  are all empty) does the last reply that started within [reference - --early-s,
  window start) answer the turn (status early_reply, early_s = how long before the
  reference it began). The gateway still waits until that reply has ended and
  --quiet-s passed (an early reply the server never closes with reply.done, seen
  when the typed question arrives while it plays, ends at its last text once it
  has text), capped
  by --max-reply-s. Replies starting after that choice are not looked at, as under
  the window rule nothing after --max-wait-s counts. Otherwise nothing within
  --max-wait-s means no answer (status no_reply).
* The answer is the text of the final turn's replies, from reply.done (the
  model's own text, so no ASR is involved). Speech audio is counted, not kept.
* Delegation mode (--backend-url): mode "delegation", the checkpoint's trained
  delegation contract (config/frontend_contract_v5_1.json, the one its
  duplex_config.json records: the coding-assistant voice prompt and one tool,
  delegate(text); the memory tool stays off, the server default). A delegate
  tool_call goes to the backend (DeepSeek-V4.1-Flash, the same settings as the other
  delegation runs, via ask_backend of minicpmo_duplex_gateway.py); its
  text is expanded as the official harness does (harness/core/src/user-input.ts
  attachPastes: [paste #n] / [USER TEXT #n] become the typed text, and every typed
  text the backend has not had yet is attached). The result goes back as the
  harness words it, input.text role tool "result done\n<answer>"; silence keeps
  flowing at --speed while the call runs, so the call's duration passes in model
  time. A delegate call made while a backend task is still running joins that
  task: steer, the official harness's route when no decider model is configured
  (harness/provider/amphionlive1/src/delegation-route.ts:8-9, 48-53). The agent
  there reads the added words mid-task; our backend is one stateless call, so the
  task's call restarts with all of its delegations in order and only the last
  call's result is delivered (our implementation). A call repeating an instruction
  of the running task is dropped, as the orchestrator drops it
  (harness/core/src/orchestrator.ts:1250). At most --backend-max-delegations backend
  calls per answered turn: in the other delegation runs only the final turn can
  delegate (the history holds the dataset's assistant turns), while here the model
  answers each AudioMC history turn itself, so each turn has its own cap and the
  scored turn always has all of it. Past the cap, a call that would join a running
  task is dropped (the task goes on) and any other gets "result failed". A backend
  that fails three times fails the session
  (retried, never scored without the result, except that a backend which completed every attempt with
  finish_reason=length and no final answer is the delegated system's own behaviour: after all passes such an item
  counts as delegation_not_delivered, scored as no answer).
  When the turn delegated, its answer
  is what the model says after the last result was read (status delegated). If it
  says nothing within --max-wait-s of that read, the turn's own replies answer it
  under the rules above, as the MOSS-Live client keeps its accepted reply (status
  replied_before_result or early_reply_before_result); with none of those either,
  silent_after_delegation. A turn that did not delegate follows the rules above
  unchanged. No progress notices are sent.

    python amphion_gateway.py --server ws://HOST:8765 --port 19600 --out ./amphion_gateway_logs
    (delegation mode: add --backend-url https://openrouter.ai/api/v1; key from DELEGATE_API_KEY)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import logging
import os
import re
import time
import uuid
from pathlib import Path

import numpy as np
from fastapi import Request  # module level: FastAPI resolves the string annotation here

LOG = logging.getLogger("amphion")
RATE = 16000
FRAME = RATE * 80 // 1000  # 80 ms, the model's step
SECOND = RATE


def voiced_end(pcm: np.ndarray, rms: float, frame: int = RATE // 50) -> int:
    """Sample index just past the last 20 ms frame with RMS >= rms (0 if all silent)."""
    x = pcm.astype(np.float64)
    for end in range(len(x) - len(x) % frame, 0, -frame):
        if np.sqrt(np.mean(x[end - frame:end] ** 2)) >= rms:
            return min(end, len(x))
    return 0


def to_pcm(raw: bytes) -> np.ndarray:
    """Encoded audio bytes -> 16 kHz mono int16, with the ffmpeg CLI.

    The same decoder the MOSS, Higgs and Sage clients use (load_pcm16). It also reads
    the MMSU and MMAU ".wav" files whose data chunk is an MP3 stream: ffmpeg
    decodes the MP3 (logging "Header missing"), where PyAV stops with an error and
    soundfile reads the MP3 bytes as PCM noise.
    """
    import shutil
    import subprocess

    binary = os.environ.get("FFMPEG_BIN") or shutil.which("ffmpeg")
    if not binary:
        raise ValueError("ffmpeg not found; set FFMPEG_BIN")
    result = subprocess.run([binary, "-nostdin", "-v", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1",
                             "-ar", str(RATE), "pipe:1"], input=raw, capture_output=True)
    if result.returncode != 0 or not result.stdout:
        raise ValueError(f"ffmpeg could not decode audio: {result.stderr.decode(errors='replace')[:200]}")
    return np.frombuffer(result.stdout[: len(result.stdout) // 2 * 2], dtype="<i2").copy()


def plan_request(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """(system, turns): each turn is {"pcm", "text", "reply"} in play order.

    reply says whether the model's own reply is awaited after the turn (true
    before a dataset assistant turn, and for the last turn).
    """
    system, turns = None, []
    for message in messages:
        role, content = message.get("role"), message.get("content")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else (content or [])
        texts = [p["text"] for p in parts if p.get("type") == "text" and p.get("text")]
        audios = [p for p in parts if p.get("type") in ("audio_url", "input_audio")]
        if role == "system":
            system = "\n".join(texts) or None
            continue
        if role == "assistant":
            if audios:
                raise ValueError("assistant audio turns are not supported")
            if turns:
                turns[-1]["reply"] = True  # the model answers this turn itself; the dataset's text is not used
            continue
        if role != "user":
            raise ValueError(f"unsupported role {role!r}")
        if len(audios) > 1:
            raise ValueError("one audio clip per user turn is supported")
        pcm = None
        if audios:
            part = audios[0]
            url = part["audio_url"]["url"] if part["type"] == "audio_url" else (
                f"data:audio/{part['input_audio'].get('format', 'wav')};base64,{part['input_audio']['data']}")
            if not url.startswith("data:"):
                raise ValueError("audio must be a data: URL")
            pcm = to_pcm(base64.b64decode(url.split(",", 1)[1]))
        text = "\n".join(texts).strip() or None
        if pcm is None and text is None:
            raise ValueError("empty user turn")
        turns.append({"pcm": pcm, "text": text, "reply": False})
    if not turns or messages[-1].get("role") != "user":
        raise ValueError("the conversation must end with a user turn")
    turns[-1]["reply"] = True
    return system, turns


class SessionError(RuntimeError):
    pass


PASTE_REF = re.compile(r"\[(?:paste|user text) #(\d+)\]", re.I)


def attach_pastes(text: str, pastes: dict, delivered: set) -> tuple[str, list[int]]:
    """harness/core/src/user-input.ts attachPastes: the delegation with each known [paste #n] (or
    [USER TEXT #n]) turned into a pointer and its text following once, then every typed text the
    backend has not been given yet; also the numbers it has now."""
    used: list[int] = []

    def pointer(match):
        n = int(match.group(1))
        if n not in pastes:
            return match.group(0)
        if n not in used:
            used.append(n)
        return f"(pasted text #{n}, below)"

    body = PASTE_REF.sub(pointer, text)
    expanded = "\n\n".join([body] + [f"Pasted text #{n}:\n{pastes[n]}" for n in used]) if used else text
    named = [n for n in dict.fromkeys(int(m.group(1)) for m in PASTE_REF.finditer(text)) if n in pastes]
    pending = [n for n in pastes if n not in delivered and n not in named]
    earlier = [f"Pasted text #{n} (sent earlier in this conversation):\n{pastes[n]}" for n in pending]
    return "\n\n".join([expanded] + earlier), named + pending


def load_ask_backend():
    import importlib.util

    path = Path(__file__).resolve().parent / "minicpmo_duplex_gateway.py"
    spec = importlib.util.spec_from_file_location("minicpmo_duplex_gateway", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.ask_backend


class Session:
    """One AmphionLive Q&A session over the frame protocol."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.sent = 0               # microphone samples sent
        self.replies: list[dict] = []
        self.events: list[dict] = []
        self.out_samples = 0        # speech samples received (48 kHz)
        self.read_marks = 0         # input.read events with role user seen
        self.read_at: list[int] = []  # microphone sample count at each of those input.read events
        self.closed = asyncio.Event()
        self.close_reason = None
        self.ready: dict = {}
        self.typed = 0
        # delegation mode
        self.turn = -1               # index of the turn being played or answered
        self.pastes: dict = {}       # typed text by its [USER TEXT #n] number
        self.delivered: set = set()  # typed texts the backend has had
        self.delegations: list[dict] = []
        self.outbox: list = []       # (call, text) tool results to send before the next frame
        self.results_sent = 0
        self.tool_read_at: list[int] = []  # microphone sample count at each input.read with role tool

    def model_s(self, samples: int | None = None) -> float:
        return (self.sent if samples is None else samples) / RATE

    async def _reader(self, ws) -> None:
        try:
            async for message in ws:
                if isinstance(message, bytes):
                    self.out_samples += len(message) // 2
                    continue
                event = json.loads(message)
                kind = event.get("type")
                at = self.sent
                if kind == "reply.started":
                    self.replies.append({"started_at": at, "frame": event.get("frame"), "done_at": None, "text_at": at,
                                         "after_reads": self.read_marks, "text": "", "reason": None,
                                         "forced": bool(event.get("forced")),
                                         "after_tool_reads": len(self.tool_read_at)})
                elif kind == "reply.text" and self.replies:
                    self.replies[-1]["text"] += event.get("delta") or ""
                    self.replies[-1]["text_at"] = at
                elif kind == "reply.done" and self.replies:
                    reply = self.replies[-1]
                    reply.update(done_at=at, reason=event.get("reason"))
                    if isinstance(event.get("text"), str):
                        reply["text"] = event["text"]
                elif kind == "input.read" and event.get("role") == "user":
                    self.read_marks += 1
                    self.read_at.append(at)
                elif kind == "input.read" and event.get("role") == "tool":
                    self.tool_read_at.append(at)
                elif kind == "tool_call":
                    self._tool_call(event, at)
                elif kind == "yield" and self.replies:
                    self.replies[-1]["yielded"] = True
                if kind not in ("reply.text", "stats"):
                    self.events.append({"at_s": round(self.model_s(at), 2), **{k: v for k, v in event.items()
                                                                                if k not in ("delta", "audio")}})
                if kind == "error":
                    # A server error ends the session (the server closes it after one, e.g. "SessionClosed: server
                    # overloaded"): the next frame raises SessionError and the request is retried on a fresh
                    # session, so a turn that had no answer yet is never returned as model silence.
                    self.close_reason = f"server error: {event.get('message') or event.get('code')}"
                    self.closed.set()
        except Exception as exc:  # noqa: BLE001 - the connection went away
            self.close_reason = self.close_reason or f"connection: {exc!r}"[:200]
        finally:
            self.closed.set()

    def _tool_call(self, event: dict, at: int) -> None:
        """Delegation mode: a delegate call starts a backend task; anything else is logged and left unanswered
        (as the harness does with an unusable call)."""
        backend = self.args.backend
        args = event.get("arguments") or {}
        call = {"at": at, "frame": event.get("frame"), "name": event.get("name"), "turn": self.turn,
                "text": str(args.get("text") or "").strip(), "status": "ignored"}
        self.delegations.append(call)
        if backend is None or call["name"] != "delegate" or not call["text"]:
            return
        running = [d for d in self.delegations if d["status"] == "running"]
        if running and call["text"] in running[-1]["texts"]:
            call["status"] = "dropped"  # repeats an instruction of the running task
            return
        if sum(d["status"] in ("running", "done", "superseded") and d["turn"] == self.turn
               for d in self.delegations) >= backend["max_delegations"]:
            if running:
                call["status"] = "dropped"  # the running task goes on as it was
            else:
                call["status"] = "capped"
                self.outbox.append((call, "result failed"))
            return
        texts, given = [call["text"]], set()
        if running:  # steer: the running task restarts with all of its delegations; its old result is never delivered
            old = running[-1]
            old["status"] = "superseded"
            old["task"].cancel()
            texts, given = old["texts"] + texts, set(old["pastes"])
        query, delivered = attach_pastes("\n".join(texts), self.pastes, self.delivered - given)
        self.delivered.update(delivered)
        call.update(status="running", query=query, texts=texts, pastes=sorted(given | set(delivered)),
                    joined=len(texts) - 1)
        call["task"] = asyncio.create_task(self._delegate(call))

    async def _delegate(self, call: dict) -> None:
        started = time.monotonic()
        try:
            content, info = await asyncio.to_thread(self.args.ask_backend, self.args.backend, uuid.uuid4().hex[:8],
                                                    call["query"])
        except Exception as exc:  # noqa: BLE001 - the session is retried (see the module docstring)
            if call["status"] != "running":  # superseded meanwhile: its result was not going to be used either
                call["error"] = f"{exc}"[:300]
                return
            call.update(status="error", error=f"{exc}"[:300])
            self.close_reason = f"delegation backend failed: {exc}"[:300]
            self.closed.set()
            return
        if call["status"] != "running":  # superseded while the backend answered
            return
        call.update(status="done", content=content, backend=info, wall_s=round(time.monotonic() - started, 2),
                    done_at=self.sent)
        self.outbox.append((call, "result done\n" + content))

    async def _send_pcm(self, ws, pcm: np.ndarray) -> None:
        """Play pcm as the microphone, 80 ms at a time, at --speed times real time; tool results
        waiting in the outbox go first."""
        step = FRAME / RATE / self.args.speed
        for start in range(0, len(pcm), FRAME):
            if self.closed.is_set():
                raise SessionError(self.close_reason or "session closed")
            while self.outbox:
                call, text = self.outbox.pop(0)
                await ws.send(json.dumps({"type": "input.text", "role": "tool", "text": text}))
                call["sent_at"] = self.sent
                self.results_sent += 1
            chunk = pcm[start:start + FRAME]
            if len(chunk) < FRAME:
                chunk = np.concatenate([chunk, np.zeros(FRAME - len(chunk), np.int16)])
            await ws.send(chunk.astype("<i2").tobytes())
            self.sent += FRAME
            await asyncio.sleep(step)

    async def _silence(self, ws, samples: int) -> None:
        await self._send_pcm(ws, np.zeros(samples, np.int16))

    def early_reply(self, opened: int, needs_read: int | None, since: int, audio_end: int) -> tuple[dict, float] | None:
        """The early-reply rule: the last reply of this turn that started within [reference - --early-s,
        window start), with its lead (reference - its start, seconds); None if there is none (or a typed
        question was not read yet). Reference = the input.read of the typed question (needs_read), whose
        window starts there; for an audio-only turn, the end of its playback (audio_end), window start
        `since`. Replies before the turn began (before index `opened`) never count."""
        if needs_read is not None:
            if len(self.read_at) < needs_read:
                return None
            ref = self.read_at[needs_read - 1]
            before = [r for r in self.replies[opened:] if r["after_reads"] < needs_read]
        else:
            ref = audio_end
            before = [r for r in self.replies[opened:] if r["started_at"] < since]
        found = [r for r in before if ref - r["started_at"] <= self.args.early_s * RATE]
        return (found[-1], round((ref - found[-1]["started_at"]) / RATE, 2)) if found else None

    async def _await_reply(self, ws, opened: int, needs_read: int | None, since: int, audio_end: int) -> dict:
        """Send silence until a reply in the window has finished and the model went quiet.

        The window holds the replies after the typed question was read (needs_read), or
        for an audio-only turn the replies that started from `since` (the turn's voiced end
        less --voiced-tolerance-s): earlier ones cut in while the user was still talking.
        If the window gives no answer text, the early-reply rule (early_reply) may answer.
        """
        a = self.args
        start = self.sent
        early = None  # (reply, lead seconds) once the early-reply rule answers this turn

        def window():
            return [r for r in self.replies[opened:]
                    if (r["after_reads"] >= needs_read if needs_read is not None else r["started_at"] >= since)]

        def question_at():
            """When this turn's question was complete (typed: read by the server; audio-only: playback end), else None."""
            if needs_read is not None:
                return self.read_at[needs_read - 1] if len(self.read_at) >= needs_read else None
            return audio_end

        # Delegated turn with no words after the result: the earlier-reply rule's answer, waited on like an undelegated
        # turn's: ("own", None) = the turn's own replies in the window, ("early", (reply, lead)) = the early reply.
        fallback, fallback_calls = None, 0

        while True:
            now = self.sent
            if self.closed.is_set():  # e.g. a backend call that failed every attempt: the session is retried
                raise SessionError(self.close_reason or "session closed")
            if needs_read is not None and self.read_marks < needs_read and now - start > a.read_timeout_s * RATE:
                # the server never read the typed question: an infrastructure failure, retried (not silence)
                raise SessionError(f"typed question not read within {a.read_timeout_s} s of model time")
            calls = [d for d in self.delegations
                     if d["turn"] == self.turn and d["status"] in ("running", "done", "capped", "superseded", "dropped")]
            if calls:  # delegation mode: this turn delegated; the answer follows the last result
                pending = (any(d["status"] == "running" for d in self.delegations) or self.outbox
                           or len(self.tool_read_at) < self.results_sent)
                reads = len(self.tool_read_at)
                if fallback is not None and (pending or len(calls) != fallback_calls or any(
                        (r["done_at"] is None and now - r["started_at"] <= a.max_reply_s * RATE) or r["text"].strip()
                        for r in window() if r["after_tool_reads"] >= reads)):
                    # a new delegation, or a reply after the result still open (under the reply cap) or with words:
                    # decide again. One past the cap no longer holds the turn (it would cycle own -> early -> cleared).
                    fallback = None
                if fallback is None and pending:
                    if now - calls[0]["at"] > a.max_delegation_wait_s * RATE:
                        raise SessionError(f"delegation not answered within {a.max_delegation_wait_s} s of model time")
                elif fallback is None:
                    last_read = self.tool_read_at[-1] if reads else calls[-1]["at"]
                    # Same answer window as an undelegated turn: replies after the typed question was read (or, audio
                    # only, from `since`); one that started earlier counts only under the early-reply rule (<= --early-s).
                    after = [r for r in window() if r["after_tool_reads"] >= reads]
                    asked = question_at()
                    start_fallback = False
                    if after:
                        capped = now - after[0]["started_at"] > a.max_reply_s * RATE
                        if capped or (all(r["done_at"] is not None for r in after)
                                      and now - max(r["done_at"] for r in after) >= a.quiet_s * RATE):
                            if any(r["text"].strip() for r in after):
                                return {"status": "reply_cap" if capped else "delegated", "replies": after,
                                        "delegated": True}
                            start_fallback = True  # it said no words after the result: as if it had not spoken
                    elif asked is not None and now - max(last_read, asked) > a.max_wait_s * RATE:
                        start_fallback = True
                    if start_fallback:  # the earlier-reply rule: the turn's own reply, else the early reply, else none
                        if any(r["text"].strip() or r["done_at"] is None for r in window()):
                            fallback = ("own", None)  # a reply still open may yet say words: wait for it first
                        else:
                            found = self.early_reply(opened, needs_read, since, audio_end)
                            if not found:  # an early reply, open or closed, with words or not, is decided in the early branch below
                                return {"status": "silent_after_delegation", "replies": []}
                            fallback = ("early", found)
                        fallback_calls = len(calls)
                # Waiting on the fallback (it may have finished long before the result came): done and quiet first;
                # the reply cap counts from the earliest reply still open, as a reply's own length.
                if fallback is not None and fallback[0] == "own":  # wait for them to finish, as an undelegated turn does
                    mine = window()  # every reply in the window, with words or not yet: one still open may say them
                    own = [r for r in mine if r["text"].strip()]
                    open_ = [r for r in mine if r["done_at"] is None]
                    capped = bool(open_) and now - min(r["started_at"] for r in open_) > a.max_reply_s * RATE
                    if capped or (not open_ and now - max(r["done_at"] for r in mine) >= a.quiet_s * RATE):
                        if own:
                            return ({"status": "reply_cap", "replies": own, "delegated": True} if capped
                                    else {"status": "replied_before_result", "replies": own})
                        found = self.early_reply(opened, needs_read, since, audio_end)  # no words after all
                        if not found:  # an early reply, open or closed, with words or not, is decided in the early branch below
                            return {"status": "silent_after_delegation", "replies": []}
                        fallback = ("early", found)
                if fallback is not None and fallback[0] == "early":  # the early reply (also when the own branch just
                    # handed over to it): wait for it to finish, as an undelegated turn does
                    reply, lead = fallback[1]
                    if not reply["text"].strip() and (
                            (reply["done_at"] is not None and now - reply["done_at"] >= a.quiet_s * RATE)
                            or (reply["done_at"] is None and now - reply["started_at"] > a.max_reply_s * RATE)):
                        # it ended wordless and the model stayed quiet (a new delegation meanwhile clears this
                        # fallback above), or it hit the cap without a word: no answer
                        return {"status": "silent_after_delegation", "replies": []}
                    end = reply["done_at"] if reply["done_at"] is not None else (reply["text_at"] if reply["text"].strip() else None)
                    if end is not None and now - end >= a.quiet_s * RATE:
                        return {"status": "early_reply_before_result" if reply["after_tool_reads"] < reads
                                else "early_reply", "replies": [reply], "early_s": lead, "delegated": True}
                    if reply["done_at"] is None and now - reply["started_at"] > a.max_reply_s * RATE:
                        return {"status": "reply_cap", "replies": [reply], "early_s": lead, "delegated": True}
                await self._silence(ws, FRAME)
                continue
            mine = [early[0]] if early else window()
            if needs_read is not None and self.read_marks < needs_read and now - start > a.read_timeout_s * RATE:
                # the server never read the typed question: an infrastructure failure, retried (not silence)
                raise SessionError(f"typed question not read within {a.read_timeout_s} s of model time")
            if early:
                reply, lead = early
                end = reply["done_at"] if reply["done_at"] is not None else (reply["text_at"] if reply["text"].strip() else None)
                if now - reply["started_at"] > a.max_reply_s * RATE:
                    return {"status": "reply_cap", "replies": mine, "early_s": lead}
                if end is not None and now - end >= a.quiet_s * RATE:
                    return {"status": "early_reply", "replies": mine, "early_s": lead}
            elif mine:
                first = mine[0]["started_at"]
                open_ = [r for r in mine if r["done_at"] is None]
                done = None
                if now - first > a.max_reply_s * RATE:
                    done = "reply_cap"
                elif not open_ and now - max(r["done_at"] for r in mine) >= a.quiet_s * RATE:
                    done = "replied"
                if done and not any(r["text"].strip() for r in mine) and (found := self.early_reply(opened, needs_read, since, audio_end)):
                    early = found  # the window's replies are all empty: the early reply answers
                    continue
                if done:
                    return {"status": done, "replies": mine}
            elif now - start > a.max_wait_s * RATE:
                found = self.early_reply(opened, needs_read, since, audio_end)
                if not found:
                    return {"status": "no_reply", "replies": []}
                early = found
                continue
            await self._silence(ws, FRAME)

    async def run(self, turns: list[dict]) -> dict:
        import websockets

        a = self.args
        async with websockets.connect(a.server, max_size=None, open_timeout=30, ping_interval=None) as ws:
            start = {"type": "session.start", "mode": "delegation" if a.backend else "qa", "memories": []}
            if a.voice:
                start["voice"] = a.voice
            if a.show_prompt:
                start["show_prompt"] = True
            await ws.send(json.dumps(start))
            first = json.loads(await asyncio.wait_for(ws.recv(), a.ready_timeout_s))
            if first.get("type") != "session.ready":
                raise SessionError(f"refused: {first.get('message') or first}")
            self.ready = {k: first.get(k) for k in ("mode", "model", "voice", "decode", "frame_ms",
                                                     "input_sample_rate", "output_sample_rate")}
            if a.show_prompt and not (Path(a.out) / "session_ready.json").exists():
                (Path(a.out) / "session_ready.json").write_text(json.dumps(first, ensure_ascii=False, indent=1))
            reader = asyncio.create_task(self._reader(ws))
            results = []
            try:
                await self._silence(ws, int(a.lead_s * RATE))
                for index, turn in enumerate(turns):
                    self.turn = index
                    opened, needs_read = len(self.replies), None
                    turn_at = self.sent
                    if turn["pcm"] is not None:
                        await self._send_pcm(ws, turn["pcm"])
                    if turn["text"] is not None:
                        await self._silence(ws, (-self.sent) % SECOND)  # typed text goes on a whole second
                        self.typed += 1
                        self.pastes[self.typed] = turn["text"]
                        needs_read = self.read_marks + 1
                        await ws.send(json.dumps({"type": "input.text", "role": "user", "respond": True,
                                                  "text": f"[USER TEXT #{self.typed}]\n{turn['text']}"}))
                    if not turn["reply"]:
                        continue
                    since = turn_at
                    if turn["pcm"] is not None:
                        since += max(0, voiced_end(turn["pcm"], a.voiced_rms) - int(a.voiced_tolerance_s * RATE))
                    audio_end = turn_at + (0 if turn["pcm"] is None else len(turn["pcm"]))
                    got = await self._await_reply(ws, opened, needs_read, since, audio_end)
                    got.update(turn=index, turn_at_s=round(self.model_s(turn_at), 2),
                               input_end_s=round(self.model_s(turn_at + (0 if turn["pcm"] is None else len(turn["pcm"]))), 2))
                    results.append(got)
                await ws.send(json.dumps({"type": "session.end"}))
            finally:
                reader.cancel()
                for call in self.delegations:
                    if call.get("task") is not None:
                        call["task"].cancel()
        return {"turns": results}


def build_app(args: argparse.Namespace):
    from fastapi import FastAPI, HTTPException

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    app = FastAPI()
    slots = asyncio.Semaphore(args.slots)

    @app.get("/health")
    @app.get("/v1/models")
    async def health():
        return {"object": "list", "data": [{"id": "amphionlive-1.0-9b", "object": "model"}], "slots": args.slots}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        request_id = uuid.uuid4().hex[:12]
        try:
            system, turns = plan_request(body.get("messages") or [])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        stats = {"request_id": request_id, "turns": len(turns), "system_ignored": bool(system),
                 "input_s": round(sum(len(t["pcm"]) for t in turns if t["pcm"] is not None) / RATE, 2),
                 "typed": sum(t["text"] is not None for t in turns), "attempts": 0, "errors": []}
        started = time.time()
        async with slots:
            session = None
            while stats["attempts"] < args.max_attempts:
                stats["attempts"] += 1
                session = Session(args)
                try:
                    result = await session.run(turns)
                    break
                except Exception as exc:  # noqa: BLE001 - a broken session is retried on a fresh one
                    stats["errors"].append(f"{type(exc).__name__}: {exc}"[:300])
                    LOG.warning("%s attempt %d failed: %s", request_id, stats["attempts"], stats["errors"][-1])
                    await asyncio.sleep(min(30.0, 2.0 * stats["attempts"]))
            else:
                with open(out / "stats.jsonl", "a") as handle:
                    handle.write(json.dumps({**stats, "ended": "failed"}) + "\n")
                raise HTTPException(status_code=503, detail=f"amphion_session_failed: {stats['errors'][-1]}")
        final = result["turns"][-1]
        answer = " ".join(r["text"].strip() for r in final["replies"] if r["text"].strip())
        mine = final["replies"]
        stats.update(
            ended=final["status"], seconds=round(time.time() - started, 2), model_s=round(session.model_s(), 2),
            speech_s=round(session.out_samples / 48000, 2), ready=session.ready, close_reason=session.close_reason,
            first_reply_after_input_s=(round(session.model_s(mine[0]["started_at"]) - final["input_end_s"], 2)
                                       if mine else None),
            answer_chars=len(answer), answer_replies=len(mine),
            turns_detail=[{k: v for k, v in t.items() if k != "replies"} | {
                "replies": [{"text": r["text"], "reason": r["reason"], "forced": r["forced"],
                             "start_s": round(session.model_s(r["started_at"]), 2),
                             "end_s": None if r["done_at"] is None else round(session.model_s(r["done_at"]), 2)}
                            for r in t["replies"]]} for t in result["turns"]],
            other_replies=[{"text": r["text"], "start_s": round(session.model_s(r["started_at"]), 2)}
                           for r in session.replies if not any(r is m for t in result["turns"] for m in t["replies"])],
            delegations=[{k: (round(session.model_s(v), 2) if k in ("at", "sent_at", "done_at") and v is not None else v)
                          for k, v in d.items() if k not in ("task", "texts")} for d in session.delegations],
            tool_reads_s=[round(session.model_s(t), 2) for t in session.tool_read_at],
            events=session.events[:40])
        with open(out / "stats.jsonl", "a") as handle:
            handle.write(json.dumps(stats, ensure_ascii=False) + "\n")
        return {
            "id": f"chatcmpl-{request_id}", "object": "chat.completion", "model": "amphionlive-1.0-9b",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
            "amphion": {k: stats[k] for k in ("ended", "model_s", "first_reply_after_input_s", "answer_replies")},
        }

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", required=True, help="AmphionLive WebSocket, e.g. ws://HOST:8765")
    parser.add_argument("--port", type=int, default=19600)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--out", required=True, help="directory for stats.jsonl")
    parser.add_argument("--slots", type=int, default=12, help="sessions at once (keep at or below --max-sessions)")
    parser.add_argument("--voice", default="", help="server reference voice; empty: the server default")
    parser.add_argument("--speed", type=float, default=1.0,
                        help="microphone pace, times real time (server cap 2; the published runs used 1.0)")
    parser.add_argument("--lead-s", type=float, default=1.0, help="silence before the first turn")
    parser.add_argument("--quiet-s", type=float, default=2.0, help="model seconds of quiet after a reply that end a turn")
    parser.add_argument("--max-wait-s", type=float, default=20.0, help="model seconds to wait for a reply to start")
    parser.add_argument("--read-timeout-s", type=float, default=10.0, help="model seconds for a typed question to be read")
    parser.add_argument("--max-reply-s", type=float, default=120.0, help="model seconds from a reply's start to cut it")
    parser.add_argument("--voiced-rms", type=float, default=300.0, help="20 ms RMS (int16) counted as speech")
    parser.add_argument("--voiced-tolerance-s", type=float, default=0.5,
                        help="an audio-only turn's answer window opens this long before its voiced end")
    parser.add_argument("--early-s", type=float, default=1.0,
                        help="a reply that began at most this long before the question was fully delivered counts "
                             "when the answer window gives no answer text")
    parser.add_argument("--ready-timeout-s", type=float, default=60.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--show-prompt", action="store_true",
                        help="ask session.ready for the prompt and tools the model reads; the first is saved to "
                             "OUT/session_ready.json")
    # Delegation mode: the same backend and settings as the other delegation runs.
    parser.add_argument("--backend-url", default=None,
                        help="OpenAI-compatible base URL of the delegation backend; sessions then run in delegation mode")
    parser.add_argument("--backend-model", default="deepseek/deepseek-v4.1-flash")
    parser.add_argument("--backend-key-file", default=os.path.expanduser("~/.openrouter_key"),
                        help="file holding the backend API key (read once, never logged)")
    parser.add_argument("--backend-extra", default='{"reasoning": {"enabled": true}}',
                        help="extra JSON fields for the backend request (thinking on)")
    parser.add_argument("--backend-max-chars", type=int, default=180)
    parser.add_argument("--backend-max-tokens", type=int, default=16384)
    parser.add_argument("--backend-timeout", type=float, default=420.0)
    parser.add_argument("--backend-max-delegations", type=int, default=3)
    parser.add_argument("--max-delegation-wait-s", type=float, default=1500.0,
                        help="model seconds from a turn's first delegation until every result is read, else retried")
    args = parser.parse_args()
    args.backend, args.ask_backend = None, None
    if args.backend_url:
        with open(args.backend_key_file) as handle:
            key = handle.read().strip()
        if not key:
            raise SystemExit(f"{args.backend_key_file} is empty")
        args.backend = {"url": args.backend_url, "model": args.backend_model, "key": key,
                        "extra": json.loads(args.backend_extra), "max_chars": args.backend_max_chars,
                        "max_tokens": args.backend_max_tokens, "timeout_s": args.backend_timeout,
                        "max_delegations": args.backend_max_delegations}
        args.ask_backend = load_ask_backend()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    uvicorn.run(build_app(args), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
