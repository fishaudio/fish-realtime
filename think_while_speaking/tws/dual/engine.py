"""Cooperative executor: one worker thread owns the model and interleaves the two streams.

The worker is the only thread that touches the adapter, the tokenizer and the sessions.
Each step does one of these, in this order:

- submit the next released TTS chunk of the turn (``DualTurn.outbox``) unless
  ``max_pending_segments`` segments are still waiting for audio; while that cap holds a
  chunk back, the running A call pauses and F thinks alone;
- advance the running A call by one token, with F alongside per ``joint`` (``dual.joint``:
  serial, interleave or batch);
- retire a finished turn once everything it released was submitted;
- begin a new A call when the turn may speak (the opener first under speak_first; while F
  thinks, only after F has formed new thinking since A last looked, ``dual.pace``), the
  audio buffer (queued unplayed PCM plus estimates for segments still being synthesized) is
  at most tau (not required until the model has said something after the opening), and
  fewer than ``max_pending_segments`` segments are waiting for audio. Pacing and tau gate
  only the beginning of a call;
- otherwise advance F alone while it thinks;
- otherwise wait for playback to drain.

tau is ``tau_seconds``; with ``tau_auto`` it is at least the measured lead time of a call
(from its beginning to its first submitted chunk, opening and empty calls excluded, plus
the sink's synthesis latency) plus ``tau_margin``, so the next audio is ready before the
buffer runs dry.

Between turns the worker can listen ahead (``dual.listen``): it prefills the user's audio
chunk by chunk while the user speaks, and the next turn starts from that cache. A catch-up
whose encoder pass ends while a turn start waits leaves its forward to the turn's prefill.

With ``draft_one_segment`` a draft prepares at most one substantive segment while F thinks: the
first call follows the pacing (``dual.pace``) as in a committed turn, so its text (gated) and its
first audio can be ready when the turn taking commits the turn (``Sink.committed``); once the
answer holds text, no further call begins until the commit, since that audio cannot play earlier
and later segments then see more thinking. F stopping (``</think>``, its cap, an unmasked id)
lifts the wait too (the final continuation). A withdrawn draft drops all of it (``dual.live``). On an
engine adapter, right before an A call the worker reads the F ids the engine has already
delivered (one snapshot, no waiting), so the fork sees the latest thinking.

With an OpenAI chat adapter (``model.openai_chat``) both streams decode on the server concurrently:
``joint`` must be serial (it only says when the worker reads F's stream) and there is no
listening ahead (the server encodes each user turn's WAV clip in one request).

So thinking never waits for user input. Cancellation is checked before and after every
model call; a call already running finishes, its result is dropped and nothing more starts.
A refused submission (the generation is no longer live) ends the turn as cancelled.
Whenever a turn ends (done, cancelled or failed) the worker keeps only its report data
(``reports``) and drops its caches.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

import torch

from tws.dual import joint
from tws.dual.config import DualConfig
from tws.dual.listen import Listener
from tws.dual.turn import Cancelled, DualTurn
from tws.model.adapter import ModelAdapter
from tws.runtime.events import UserChunk
from tws.runtime.loop import Turn


class Sink(Protocol):
    def schedule_state(self, generation: int) -> tuple[float, int]:
        """(seconds of answer audio not yet played, incl. estimates; segments awaiting audio)."""

    def submit(self, generation: int, text: str) -> bool:
        """Commit a segment for synthesis; False when the generation is no longer live."""

    def model_finished(self, generation: int, status: str, error: str = "") -> None:
        """No more segments will come for ``generation`` ("done" or "failed")."""

    def lead_seconds(self) -> float:
        """Recent seconds from submitting a segment to its audio being ready (0 if unknown)."""

    def committed(self, generation: int) -> bool:
        """The turn is no longer a draft (its audio may play)."""


@dataclass
class _Start:
    generation: int
    history: list[Turn]
    think: bool
    config: DualConfig | None = None  # the session's config when the turn started (``None``: the engine's)
    tools: tuple[dict, ...] = ()
    language: str | None = None
    sent: float = field(default_factory=time.perf_counter)


@dataclass
class _Listen:
    key: int  # the generation the user turn will get
    history: list[Turn]  # settled turns before it
    chunks: list[UserChunk]  # its audio so far


@dataclass
class _Hear:
    key: int
    chunk: UserChunk


@dataclass
class _Unlisten:
    key: int  # drop the listener of this generation (its audio was not a user turn)


@dataclass
class _Forget:
    user: Turn  # drop this user turn's cached audio patches (a withdrawn draft)


class DualEngine:
    def __init__(self, adapter: ModelAdapter, config: DualConfig, sink: Sink,
                 log: Callable[..., None] = lambda *a, **k: None, generator: torch.Generator | None = None) -> None:
        if config.joint == "batch" and not joint.supports_batch(adapter):
            raise ValueError("joint=batch needs an adapter with extend_pair")
        if hasattr(adapter, "new_session") and (config.listen_ahead or config.joint != "serial"):
            # engine sessions: F runs on the engine during A calls anyway; listening ahead would
            # split one user turn's audio into several runs
            raise ValueError("an engine adapter needs joint=serial and listen_ahead=false")
        self.adapter, self.config, self.sink, self.log, self.generator = adapter, config, sink, log, generator
        self.commands: queue.Queue = queue.Queue()
        self.cancelled: set[int] = set()
        self.closing = False  # close(): the running turn is cancelled, then the worker exits
        self.turn: DualTurn | None = None
        self.reports: dict[int, dict] = {}  # finished turns, plain data only
        self.listener: Listener | None = None
        self.encoded: dict = {}  # id(user turn) -> (turn, audio patches), reused by later turns
        self.answer_seconds: float | None = None  # recent lead time of a spoken A call (begin -> first chunk)
        self.tau_at_begin = self.buffered_at_begin = 0.0  # scheduling state when the last call began
        self.starts_sent = self.starts_taken = 0  # one writer each (caller / worker): a start waits
        self.thread = threading.Thread(target=self._run, name="dual-engine", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------------ control (any thread)

    def start(self, generation: int, history: Sequence[Turn], think: bool,
              config: DualConfig | None = None, tools: Sequence[dict] = (),
              language: str | None = None) -> None:
        self.starts_sent += 1
        self.commands.put(_Start(generation, list(history), think, config, tuple(tools), language))

    def listen(self, key: int, history: Sequence[Turn], chunks: Sequence[UserChunk]) -> None:
        """Start prefilling the user turn that will become generation ``key``."""
        self.commands.put(_Listen(key, list(history), list(chunks)))

    def hear(self, key: int, chunk: UserChunk) -> None:
        self.commands.put(_Hear(key, chunk))

    def unlisten(self, key: int) -> None:
        self.commands.put(_Unlisten(key))

    def forget(self, user: Turn) -> None:
        """Drop the cached audio of a user turn that left the history (in queue order)."""
        self.commands.put(_Forget(user))

    def cancel(self, generation: int) -> None:
        self.cancelled.add(generation)  # read by the worker before and after every model call
        self.commands.put(("cancel", generation))

    def close(self) -> None:
        self.closing = True  # a model call (or an engine stream wait) checks it and stops
        self.commands.put(None)
        self.thread.join()

    # ------------------------------------------------------------------ worker

    def _run(self) -> None:
        while True:
            try:
                command = self.commands.get(timeout=0.05) if self.turn is None else self.commands.get_nowait()
            except queue.Empty:
                command = ()
            if command is None:
                if self.turn is not None:
                    self._retire("cancelled")  # releases its caches and engine streams
                return
            if isinstance(command, _Start):
                self.starts_taken += 1
                self._begin(command)
            elif isinstance(command, _Listen):
                self._listen(command)
            elif isinstance(command, _Hear):
                self._hear(command)
            elif isinstance(command, _Unlisten):
                if self.listener is not None and self.listener.key == command.key:
                    self.listener = None
                    self.log("listen_stopped", generation=command.key)
            elif isinstance(command, _Forget):
                hit = self.encoded.get(id(command.user))
                if hit is not None and hit[0] is command.user:
                    del self.encoded[id(command.user)]
                    self.log("audio_cache_dropped", patches=len(hit[1]))
            elif command and self.turn is not None and self.turn.generation == command[1]:
                self._retire("cancelled")
            if self.turn is not None:
                self._step(self.turn)
            elif self.listener is not None and self.listener.pending and self.commands.empty():
                self._catch_up()

    def _listen(self, command: _Listen) -> None:
        self.listener, began = None, time.perf_counter()
        try:
            listener = Listener(self.adapter, command.key, command.history, self.config.system_prompt,
                                self.encoded)
            for chunk in command.chunks:
                listener.hear(chunk)
        except Exception:
            self.log("listen_failed", generation=command.key, error=traceback.format_exc()[-2000:])
            return
        self.listener = listener
        self.log("listen_start", generation=command.key, chunks=len(command.chunks),
                 seconds=round(time.perf_counter() - began, 3))

    def _hear(self, command: _Hear) -> None:
        if self.listener is not None and self.listener.key == command.key:
            self.listener.hear(command.chunk)

    def _catch_up(self) -> None:
        try:
            self.listener.catch_up(busy=lambda: self.starts_sent != self.starts_taken)
        except Exception:
            self.log("listen_failed", generation=self.listener.key, error=traceback.format_exc()[-2000:])
            self.listener = None

    def _begin(self, start: _Start) -> None:
        g = start.generation
        listener, self.listener = self.listener, None
        if g in self.cancelled:
            return
        if listener is not None and not listener.matches(g, start.history):
            self.log("listen_unused", generation=g)
            listener = None
        self.log("model_start", generation=g, think=start.think, listened=listener is not None,
                 waited=round(time.perf_counter() - start.sent, 3))
        try:
            turn = DualTurn(self.adapter, start.config or self.config, start.history, start.think, g,
                            stop=lambda: g in self.cancelled or self.closing, generator=self.generator,
                            listener=listener, encoded=self.encoded, tools=start.tools, language=start.language)
        except Exception:
            self.sink.model_finished(g, "failed", traceback.format_exc())
            return
        self.turn = turn
        self.shown = ""  # thought text already logged
        self.logged_close = None  # F's close already logged
        self.prefill_logged = False

    def tau(self) -> float:
        c = self.config
        if not c.tau_auto or self.answer_seconds is None:
            return c.tau_seconds
        return max(c.tau_seconds, self.answer_seconds + self.sink.lead_seconds() + c.tau_margin)

    def _retire(self, status: str) -> None:
        """Archive the current turn as plain data and drop its caches (worker thread only)."""
        turn, self.turn = self.turn, None
        self.reports[turn.generation] = {**turn.report(), "model_status": status}
        turn.release()

    def _step(self, turn: DualTurn) -> None:
        g = turn.generation
        if g in self.cancelled:
            self._retire("cancelled")
            return
        try:
            buffered, pending = self.sink.schedule_state(g)
            full = pending >= self.config.max_pending_segments
            if turn.outbox and not full:
                self._submit(turn, turn.outbox.pop(0))
            elif turn.outbox:  # held back by the cap: the call pauses; F may think, except serial mid-call
                if turn.thinking and hasattr(turn.thinker, "ready"):
                    self._drain_engine_think(turn)
                    time.sleep(0.005)
                elif turn.thinking and not (turn.calling and self.config.joint == "serial"):
                    self._think(turn, 1)
                else:
                    time.sleep(0.005)
            elif turn.calling:
                before = len(turn.think_ids)
                joint.tick(turn, self.config.joint)
                if len(turn.think_ids) != before or turn.closed_by != self.logged_close:
                    self._log_thought(turn, len(turn.think_ids) - before)
                self._log_call(turn)
                self._drain_engine_think(turn)
            elif turn.done:
                calls = tuple(turn.tool_calls)
                self._retire("done")
                if calls and hasattr(self.sink, "on_tool_calls"):
                    self.sink.on_tool_calls(g, calls)
                self.sink.model_finished(g, "done")
            elif turn.can_speak() and (buffered <= self.tau() or not turn.spoken()) and not full \
                    and not self._held(turn):
                # <=: tau 0 still lets A speak into silence
                self.tau_at_begin, self.buffered_at_begin = self.tau(), buffered
                ready = getattr(turn.thinker, "ready", None)  # engine sessions: F ids already delivered
                if turn.thinking and ready is not None:
                    n = ready()
                    if n > 0:
                        self._think(turn, n)  # A forks the latest thinking (a snapshot, no waiting)
                    if turn.thinking and hasattr(turn.thinker, "pump"):
                        turn.thinker.pump(turn.config.f_temp(), turn._check)
                turn.begin_call()
                self._log_prefill(turn)
                self._log_call(turn)
            elif turn.thinking:
                self._think(turn, None)
            else:
                time.sleep(0.005)  # wait for playback to drain
        except Cancelled:
            self._retire("cancelled")
            self.log("model_cancelled", generation=g)
        except Exception:
            self._retire("failed")
            self.sink.model_finished(g, "failed", traceback.format_exc())

    def _drain_engine_think(self, turn: DualTurn) -> None:
        """Consume already-delivered F ids on an engine stream and keep F running across length cuts."""
        ready = getattr(turn.thinker, "ready", None)
        if not turn.thinking or ready is None:
            return
        while turn.thinking and (n := ready()) > 0:
            self._think(turn, n)
        if turn.thinking and hasattr(turn.thinker, "pump"):
            turn.thinker.pump(turn.config.f_temp(), turn._check)

    def _held(self, turn: DualTurn) -> bool:
        """While F thinks, a draft whose answer already holds text waits for the commit
        (``draft_one_segment``): one segment is enough to play at the commit."""
        return (self.config.draft_one_segment and turn.thinking and turn.pace.opened
                and turn.spoken() and not self.sink.committed(turn.generation))

    def _think(self, turn: DualTurn, k: int | None) -> None:
        n = turn.step_think(k)
        self._log_prefill(turn)
        self._log_thought(turn, n)

    def _log_thought(self, turn: DualTurn, n: int) -> None:
        closing = turn.closed_by is not None and self.logged_close is None
        self.logged_close = turn.closed_by
        thought = turn.thought().rstrip("\ufffd")  # display only
        delta = thought[len(self.shown):] if thought.startswith(self.shown) else thought
        self.shown = thought
        # on an engine F's stream may end while an A call holds the worker: how long ago it did (model.remote)
        ended = getattr(getattr(turn.thinker, "stream", None), "ended_at", None) if closing else None
        extra = {"stream_ended_ago": round(time.monotonic() - ended, 3)} if ended is not None else {}
        self.log("think_step", generation=turn.generation, tokens=n, total=len(turn.think_ids),
                 closed_by=turn.closed_by, text=delta, **extra)

    def _submit(self, turn: DualTurn, chunk) -> None:
        g, call = turn.generation, chunk.call
        if not self.sink.submit(g, chunk.text):
            self._retire("cancelled")
            self.log("model_cancelled", generation=g, reason="submit_refused")
            return
        lead = time.perf_counter() - call.began
        if chunk.index == 0 and not chunk.opening:  # the lead time of a call that will be spoken
            self.answer_seconds = lead if self.answer_seconds is None else 0.5 * (self.answer_seconds + lead)
        self.log("answer_emit", generation=g, call=call.id, emit=chunk.index, kind=call.kind, reason=call.reason,
                 opening=chunk.opening, text=chunk.text, lead=round(lead, 3))

    def _log_call(self, turn: DualTurn) -> None:
        """Log the call that just finished (once); before it, the check of what was said (``dual.correct``)."""
        if turn.said_check is not None and not getattr(turn, "check_logged", False):
            turn.check_logged = True
            rec = turn.said_check  # ago: the check began this long before the event (the correction may be in)
            self.log("said_check", generation=turn.generation, ago=round(time.perf_counter() - rec["began"], 3),
                     **{k: v for k, v in rec.items() if k not in ("said", "began")})
        call = turn.call
        if call is None or not call.done or getattr(call, "logged", False):
            return
        call.logged = True
        record = turn.calls[-1]
        self.log("answer_step", generation=turn.generation, call=call.id, kind=call.kind, reason=call.reason,
                 think_tokens=call.think_tokens, new_tokens=call.new_tokens, text=record.text, tokens=len(call.ids),
                 gate=call.gate, gate_s=round(call.gate_s, 3), verdict=call.verdict, candidate=record.candidate,
                 seconds=round(time.perf_counter() - call.began, 3), buffered=round(self.buffered_at_begin, 2),
                 tau=round(self.tau_at_begin, 2), joint=self.config.joint)

    def _log_prefill(self, turn: DualTurn) -> None:
        if turn.prefill is not None and not self.prefill_logged:
            self.prefill_logged = True
            self.log("prefill_done", generation=turn.generation, **turn.prefill)
