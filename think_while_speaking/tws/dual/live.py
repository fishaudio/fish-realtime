"""Live dual-stream session: microphone replay, turn taking, the model worker, speech synthesis
and PCM playback, coordinated on the session clock.

The coordinating thread owns the playback ledger and the player; the model worker reaches
them only through the ``Sink`` methods below, under one lock. A committed segment counts
toward the audio buffer from the moment it is submitted (an estimate for the part of its
audio that has not arrived yet, kept until the segment's end marker), so the next segment is
scheduled without waiting for synthesis, and a streamed segment whose first pieces arrived does
not look shorter than it is.

Ending a generation (barge-in, a new turn end, or a synthesis failure) settles playback
up to now, cancels the ledger, drops the remaining audio and stops the model worker, in
that order; late model, synthesis and playback results of that generation are dropped.
History keeps only fully played segments, as in the shared conversation loop.

With ``listen_ahead``, once the user speaks while no answer is active, the user turn's chunks
(the ones ``_start_turn`` will keep) go to the model worker as they arrive, so the turn's
context is prefilled before the turn end. The synthesis latency of recent segments (from
submitting a segment to its first audio) is measured for the worker's scheduling
(``lead_seconds``).

Speech arrives per segment as pieces and an end marker (``media.SpeechWorker``; one piece for
whole-segment synthesis, many for streaming). A piece plays as soon as it arrives. The ledger
registers the segment's audio span (``queued``) only at its end marker, so a segment never
counts as played while its audio is still coming. A cancellation counts a segment that has
started playing but whose audio is still coming as interrupted (and its playback span as cut),
even when playback had run dry between two pieces.

Drafts (turn taking that tells a complete pause from the turn end, ``dual.atd``): ``EagerEnd``
starts the answer as a draft on the audio heard so far: it thinks, generates and synthesizes, but
its audio is held, not played, and the turn taking sees no reply in progress (``replying``).
``Resumed`` withdraws the draft (model, synthesis, its user turn in the history and that turn's
cached audio are dropped; the user's chunks keep accumulating, and listening ahead starts
again); a draft that fails (model or synthesis) is withdrawn the same way, with the status
"failed". A draft is never settled into the history before ``TurnEnd`` commits it: its held
pieces then play from now on, in order. A ``TurnEnd`` without a draft starts the answer at
once. A ``Backchannel`` (energy turn taking: decided once the acknowledgement is over) drops
the user audio it was decided on and a listener already fed with it. The real turn taking
keeps that audio (``HeldBackchannel``: it may still be recovered) but does not count it as
turn speech (``voiced``), and marks where a user segment begins (``Opened``): the user's
audio is taken from there, and a listener built on other audio is dropped. So only speech of
a user turn starts listening ahead. The turn taking runs outside the session lock, since a
model tick takes a while and the model worker must keep reaching the sink meanwhile.

``stop(reason)`` ends the session from any thread (idempotent): the active generation is cancelled
(a draft withdrawn), turn-taking decisions still in flight are dropped and no segment is accepted
any more; ``session_end`` records the reason apart from the generations' statuses. ``run`` checks
it before every chunk and once more under the lock; a microphone with ``stale`` (``dual.browser``)
is asked again right before each turn-taking call, and one with ``ended`` stops the session with
that reason. Whatever ends ``run``, the model worker and the synthesis thread are closed and
joined. With recording on, every synthesized piece is kept per segment (drafts and unplayed ones
too) and ``save`` writes them under ``tts/``; the recording runs to the end of the session or of
the last played sample, whichever is later.
"""

from __future__ import annotations

import json
import queue
import threading
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

from tws.dual.atd import EagerEnd, HeldBackchannel, Opened, Resumed
from tws.dual.config import DualConfig
from tws.dual.engine import DualEngine
from tws.dual.media import CHUNK_SECONDS, RATE, Clock, FileMic, PCMPlayer, SpeechWorker, Timeline
from tws.dual.turn import wants_thinking
from tws.dual.vad import EnergyVAD
from tws.model.adapter import ModelAdapter
from tws.runtime.events import Backchannel, BargeIn, Event, TurnEnd, UserChunk
from tws.runtime.ledger import PlaybackLedger
from tws.runtime.loop import Turn
from tws.runtime.turntaking import TurnTakingAdapter


class LiveSession:
    def __init__(self, adapter: ModelAdapter, config: DualConfig, synthesize: Callable[[str], np.ndarray],
                 clock: Clock, turntaking: TurnTakingAdapter | None = None, user_texts: list[str] | None = None,
                 generator=None, record: bool = True,
                 player_factory: Callable[[Timeline], PCMPlayer] = PCMPlayer) -> None:
        self.config, self.clock = config, clock
        self.lock = threading.RLock()
        self.ledger = PlaybackLedger()
        self.timeline = Timeline(record)
        self.player = player_factory(self.timeline)
        self.stopping: str | None = None  # the reason the session ends (``stop``)
        self.tts: dict[tuple[int, int], list[np.ndarray]] | None = defaultdict(list) if record else None
        self.results: queue.Queue = queue.Queue()
        self.speech = SpeechWorker(synthesize, self.results)
        self.turntaking = turntaking or EnergyVAD(self.replying)
        self.events: list[dict] = []
        self.history: list[Turn] = []
        self.user_chunks: list[UserChunk] = []
        self.user_texts = list(user_texts or [])
        self.user_start: float | None = None  # where the turn taking says the user's segment begins
        self.listen_from: float | None = None  # first chunk the listener was given
        self.generation = 0
        self.active: int | None = None
        self.reserved: dict[int, dict[int, float]] = defaultdict(dict)
        self.model_done: dict[int, str] = {}
        self.status: dict[int, str] = {}
        self.listening: int | None = None  # generation whose user audio the worker is prefilling
        self.sent_at: dict[tuple[int, int], float] = {}
        self.lead: float | None = None  # recent seconds from submitting a segment to its audio
        self.draft: int | None = None  # active generation that is still a draft (audio held)
        self.draft_user: Turn | None = None  # the draft's user turn in the history
        self.held: dict[int, list[tuple[int, np.ndarray | None]]] = defaultdict(list)  # draft pieces / ends
        self.streaming: dict[tuple[int, int], list[float]] = {}  # (generation, segment) -> span so far
        try:
            self.engine = DualEngine(adapter, config, self, self.log, generator)
        except BaseException:
            self.speech.close()
            self.speech.join(timeout=2.0)
            raise

    def log(self, event: str, **fields) -> None:
        self.events.append({"t": round(self.clock.now(), 3), "event": event, **fields})

    # ------------------------------------------------------------------ sink (model worker)

    def schedule_state(self, generation: int) -> tuple[float, int]:
        with self.lock:
            reserved = self.reserved[generation]
            held = sum(len(pcm) for _, pcm in self.held.get(generation, ()) if pcm is not None) / RATE
            return self.player.unplayed(generation) + held + sum(reserved.values()), len(reserved)

    def committed(self, generation: int) -> bool:
        """The live generation, no longer a draft (a withdrawn or stale one is not)."""
        with self.lock:
            return generation == self.active and generation != self.draft

    def replying(self) -> bool:
        """A committed reply is in progress (the turn taking's ``reply`` state); drafts are not."""
        return self.active is not None and self.active != self.draft

    def submit(self, generation: int, text: str) -> bool:
        with self.lock:
            seg = self.ledger.add(generation, text) if generation == self.active and self.stopping is None else None
            if seg is None:
                self.log("segment_dropped", generation=generation, text=text)
                return False
            self.ledger.submitted(seg)
            self.reserved[generation][seg.id] = sum(1.0 if "\u3400" <= ch <= "\u9fff" else 0.35 for ch in text) * self.config.seconds_per_char
            self.sent_at[(generation, seg.id)] = self.clock.now()
            self.speech.submit(generation, seg.id, text)
            self.log("segment_submitted", generation=generation, segment=seg.id, text=text)
            return True

    def lead_seconds(self) -> float:
        with self.lock:
            return self.lead or 0.0

    def model_finished(self, generation: int, status: str, error: str = "") -> None:
        with self.lock:
            self.model_done[generation] = status
            self.log("model_" + status, generation=generation, error=error[-2000:])
            if status == "failed" and generation == self.active:
                self._end(generation, "failed")

    # ------------------------------------------------------------------ coordinator

    def stop(self, reason: str) -> None:
        with self.lock:
            if self.stopping is not None:
                return
            self.stopping = reason
            if self.active is not None:
                self._end(self.active, "cancelled")
            self._unlisten()
            self.log("session_end", reason=reason)

    def run(self, mic: FileMic, max_seconds: float = 900.0) -> float:
        """Drive the session until it is stopped, or the microphone is exhausted with no answer active."""
        now = self.clock.now()
        stale = getattr(mic, "stale", None)
        try:
            while self.stopping is None:
                now = self.clock.now()
                for chunk in mic.due(now):
                    if self.stopping is not None:
                        break
                    if stale is not None and stale(chunk, self.clock.now()):
                        self.stop("lagging")  # this chunk and the rest of the batch never reach the turn taking
                        break
                    decisions = self.turntaking.push(chunk)  # may be a model call: outside the lock
                    with self.lock:
                        if self.stopping is None:
                            self._chunk(chunk, decisions)
                with self.lock:
                    if self.stopping is not None:
                        break
                    self._audio()
                    self._progress(now)
                    self._maybe_finish()
                    ended = getattr(mic, "ended", None)
                    if ended or (mic.exhausted and self.active is None):
                        self.stop(ended or "microphone_done")
                    elif now > max_seconds:
                        self.stop("max_seconds")
                self.clock.sleep(0.01)
        except BaseException as e:
            self.stop(f"error: {type(e).__name__}: {e}")
            raise
        finally:
            self.engine.close()
            self.speech.close()
            self.speech.join(timeout=5.0)
            while self.tts is not None:  # synthesized but never taken: archived only, never played
                try:
                    g, segment_id, pcm, _, _ = self.results.get_nowait()
                except queue.Empty:
                    break
                if pcm is not None:
                    self.tts[(g, segment_id)].append(pcm)
        return now

    def _chunk(self, chunk: UserChunk, decisions: list[Event]) -> None:
        if chunk.samples is not None:  # typed input has no audio
            self.timeline.write(0, chunk.t - CHUNK_SECONDS, np.asarray(chunk.samples, dtype=np.float32))
            self.user_chunks.append(chunk)
            if self.listening == self.generation + 1:
                self.engine.hear(self.listening, chunk)
        for event in decisions:
            self._event(event)
        self._maybe_listen()

    def _user_audio(self) -> list[UserChunk]:
        """The pending user turn's chunks: from where the turn taking says the user's segment
        begins, else from the first voiced chunk (one chunk before either is kept)."""
        chunks = self.user_chunks
        voiced = getattr(self.turntaking, "voiced", None)
        if self.user_start is not None:
            first = next((i for i, c in enumerate(chunks) if c.t >= self.user_start), len(chunks))
        elif voiced is not None:
            first = next((i for i, c in enumerate(chunks) if voiced(c)), len(chunks))
        else:
            return list(chunks)
        return list(chunks[max(0, first - 1):])

    def _maybe_listen(self) -> None:
        voiced = getattr(self.turntaking, "voiced", None)
        if not self.config.listen_ahead or voiced is None or self.active is not None \
                or self.listening == self.generation + 1:
            return
        chunks = self._user_audio()
        if any(voiced(c) for c in chunks):
            self.listening, self.listen_from = self.generation + 1, chunks[0].t
            self.engine.listen(self.listening, self.history, chunks)

    def _unlisten(self) -> None:
        if self.listening is not None:
            self.engine.unlisten(self.listening)
            self.listening = None

    def _event(self, event) -> None:
        self.log(type(event).__name__, at=event.t)
        if isinstance(event, EagerEnd):
            if self.draft is None:
                if self.active is not None:
                    self._end(self.active, "cancelled")
                self._start_turn(draft=True)
        elif isinstance(event, Resumed):
            if self.draft is not None:
                self._withdraw(self.draft)
        elif isinstance(event, TurnEnd) and self.draft is not None:
            self._commit_draft(self.draft)
        elif isinstance(event, Backchannel):
            if self.draft is None:  # its audio was an acknowledgement, not the start of a user turn
                self.user_chunks = [c for c in self.user_chunks if c.t > event.t]
                self._unlisten()
        elif isinstance(event, HeldBackchannel):
            self._unlisten()  # not turn speech (yet): keep its audio, stop listening to it
        elif isinstance(event, Opened):
            self.user_start = event.start
            chunks = self._user_audio()
            if self.listening is not None and (not chunks or chunks[0].t != self.listen_from):
                self._unlisten()  # built on other audio than the user's segment
        elif isinstance(event, (BargeIn, TurnEnd)):
            if self.active is not None:
                self._end(self.active, "cancelled")
            if isinstance(event, TurnEnd):
                self._start_turn()

    def _start_turn(self, draft: bool = False) -> None:
        """A draft keeps the user's chunks: the user may go on speaking (``_withdraw``)."""
        chunks, self.listening = self._user_audio(), None
        if not draft:
            self.user_chunks, self.user_start = [], None
        text = self.user_texts.pop(0) if self.user_texts else ""
        user = Turn("user", text=text, audio=chunks)
        self.history.append(user)
        self.generation += 1
        g = self.active = self.generation
        if draft:
            self.draft, self.draft_user = g, user
        think = wants_thinking(self.config, user)
        self.log("turn_start", generation=g, think=think, user_seconds=round(len(chunks) * CHUNK_SECONDS, 2),
                 text=text, draft=draft)
        self.engine.start(g, self.history, think, self.config)  # a later config change (``web.set_pace``) waits for the next turn

    def _withdraw(self, g: int, status: str = "withdrawn") -> None:
        """Drop the draft (resumed, or it failed): model, synthesis, held audio and its user
        turn; nothing enters the history, and the user's chunks keep accumulating."""
        self.ledger.cancel(g, 0.0)
        self.speech.cancel(g)
        self.engine.cancel(g)
        self.reserved[g].clear()
        self._drop_audio(g)
        user, self.draft_user = self.draft_user, None
        self.history = [t for t in self.history if t is not user]
        if user is not None:
            self.engine.forget(user)  # its cached audio patches can never be used again
            if user.text:
                self.user_texts.insert(0, user.text)
        self.status[g], self.active, self.draft = status, None, None
        self.log("draft_withdrawn", generation=g, status=status)

    def _commit_draft(self, g: int) -> None:
        """The turn ended: the draft's held audio plays from now on; later chunks are not its audio."""
        self.draft, self.draft_user, self.user_chunks, self.user_start = None, None, [], None
        now = self.clock.now()
        self._progress(now)
        for segment_id, pcm in self.held.pop(g, []):
            self._take(g, segment_id, pcm, now)
        self.log("draft_committed", generation=g)

    def _audio(self) -> None:
        while True:
            try:
                g, segment_id, pcm, error, last = self.results.get_nowait()
            except queue.Empty:
                return
            if self.tts is not None and pcm is not None:
                self.tts[(g, segment_id)].append(pcm)
            reserved = self.reserved[g]
            if last or pcm is None:
                reserved.pop(segment_id, None)  # the segment is over (or never will be heard)
            elif segment_id in reserved:  # the rest of a streamed segment is still on its way
                reserved[segment_id] = max(0.0, reserved[segment_id] - len(pcm) / RATE)
            sent = self.sent_at.pop((g, segment_id), None)
            if not self.ledger.is_live(g):
                if last:
                    self.log("late_audio_dropped", generation=g, segment=segment_id)
            elif error:
                self.log("speech_failed", generation=g, segment=segment_id, error=error)
                self._end(g, "failed")
            else:
                now = self.clock.now()
                if sent is not None:  # the segment's first audio
                    lag = now - sent
                    self.lead = lag if self.lead is None else 0.5 * (self.lead + lag)
                    self.log("segment_audio", generation=g, segment=segment_id, lag=round(lag, 3))
                if g == self.draft:
                    self.held[g].append((segment_id, pcm))
                    if last:
                        self.log("segment_held", generation=g, segment=segment_id)
                    continue
                self._take(g, segment_id, pcm, now)

    def _take(self, g: int, segment_id: int, pcm: np.ndarray | None, now: float) -> None:
        """Play a piece from ``now`` on, or (``pcm`` None) register the finished segment."""
        key = (g, segment_id)
        if pcm is not None:
            self._progress(now)  # settle earlier audio before this piece starts at ``now``
            start, end = self.player.enqueue(g, segment_id, pcm, now)
            span = self.streaming.setdefault(key, [start, end])
            span[1] = end
            self.ledger.segments[segment_id].audio_span = (span[0], end)  # read by a cancellation
            return
        start, end = self.streaming.pop(key)
        self.ledger.queued(g, segment_id, start, end)
        self.log("segment_queued", generation=g, segment=segment_id, start=round(start, 3), end=round(end, 3))
        self._settle(g)  # the player may have consumed it all before its end marker came

    def _drop_audio(self, g: int) -> None:
        self.held.pop(g, None)
        for key in [k for k in self.streaming if k[0] == g]:
            del self.streaming[key]

    def _progress(self, now: float) -> None:
        spans = len(self.player.spans)
        moved = self.player.advance(now)
        for span in self.player.spans[spans:]:  # seconds: the segment's audio that has arrived
            key = (span["generation"], span["segment"])
            seconds = span["end"] - span["start"] if span["end"] is not None else \
                sum(len(q.pcm) for q in self.player.queue if (q.generation, q.segment_id) == key) / RATE
            self.log("segment_started", generation=key[0], segment=key[1], start=round(span["start"], 3),
                     seconds=round(seconds, 3))
        for g in moved:
            self._settle(g)

    def _settle(self, g: int) -> None:
        played = self.player.consumed[g]
        for seg in self.ledger.progress(g, played):
            self.log("segment_played", generation=g, segment=seg.id, played=round(played, 3))

    def _maybe_finish(self) -> None:
        g = self.active
        if g is not None and g != self.draft and self.model_done.get(g) == "done" and not self.reserved[g] \
                and self.ledger.all_played(g):
            self.history.append(Turn("assistant", text=self.ledger.played_text(g)))
            self.status[g], self.active = "done", None
            self.log("turn_done", generation=g, played_text=self.ledger.played_text(g))

    def _end(self, g: int, status: str) -> None:
        """Settle playback, cancel the ledger, drop audio and pending synthesis, stop the
        model, in this order. A draft is withdrawn instead (``_withdraw``)."""
        if g == self.draft:
            self._withdraw(g, status)
            return
        self._progress(self.clock.now())
        consumed = self.player.consumed[g]
        cut = {sid for (gen, sid), span in self.streaming.items() if gen == g and consumed > span[0] + 1e-9}
        dropped = self.ledger.cancel(g, consumed)
        for seg in dropped:  # heard in part: started playing, and cut inside or more audio was coming
            started = seg.audio_span is not None and consumed > seg.audio_span[0] + 1e-9
            seg.interrupted = started and (seg.interrupted or seg.id in cut)
        self.player.cancel(g, cut)
        self._drop_audio(g)
        self.speech.cancel(g)
        self.engine.cancel(g)
        self.reserved[g].clear()
        played = self.ledger.played_text(g)
        if consumed > 0 or (status != "cancelled" and played):  # keep interrupted (even partial seg 0) for after_cut; skip silent failures
            self.history.append(Turn("assistant", text=played, interrupted=status == "cancelled"))
        self.status[g] = status
        if self.active == g:
            self.active = None
        self.log("turn_" + status, generation=g, played_text=played,
                 interrupted=[s.id for s in dropped if s.interrupted])

    # ------------------------------------------------------------------ results

    def report(self) -> dict:
        turns = {}
        for g in range(1, self.generation + 1):
            turns[g] = {"thought": "", "committed": "", **self.engine.reports.get(g, {}),
                        "status": self.status.get(g, "active"), "played_text": self.ledger.played_text(g)}
        return {"turns": turns, "spans": self.player.spans,
                "history": [(t.role, t.text, t.interrupted) for t in self.history]}

    def save(self, out: str | Path, until: float) -> dict:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=True)
        if self.timeline.record:
            self.timeline.save(str(out / "conversation.wav"), max(until, self.player.cursor))
        if self.tts:
            (out / "tts").mkdir(exist_ok=True)
            for (g, segment_id), pieces in sorted(self.tts.items()):
                sf.write(str(out / "tts" / f"{g}-{segment_id}.wav"), np.concatenate(pieces), RATE, subtype="PCM_16")
        with open(out / "events.jsonl", "w") as f:
            for e in self.events:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        report = self.report()
        (out / "turns.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        return report
