"""Lifecycle smoke of the live dual-stream session: cancellation boundaries of streamed audio,
and drafts, listening ahead and cached user audio around withdrawals and backchannels.

Same scripted model, mock synthesis and fast clock as ``tests.dual_live`` (its helpers are
reused); evidence from mock components only. Each check is a case an earlier round got wrong:

- a streamed segment whose audio stalled after its first piece played, then a barge-in: it
  counts as interrupted and cut, and stays out of the history;
- a segment queued but not played at all when cancelled: not interrupted; a next piece that
  arrived after playback ran dry and is cancelled before playing: the span keeps the end of
  the last played sample;
- a draft that fails is withdrawn; a draft that finishes without a word is not settled into
  the history before the turn end (withdrawn by Resumed, settled once by TurnEnd);
- a withdrawn draft's cached audio patches are dropped by the model worker;
- a backchannel during an answer starts no listening once the answer is over;
- a streamed segment counts its audio still to come toward the buffer until its end marker;
- a speech stream cancelled between two pieces never starts its next read, and the next
  generation is synthesized while the old read would still be blocked;
- with the real turn taking's adapter (``ScriptedATD``: its worker replaced by the ported floor
  machine on scripted decoded tokens): an ignored backchannel and the rest of its voice run
  start no listening and stay out of the next user turn; a backchannel recovered as the start
  of a user turn (later eager, or taken in the same voice run) keeps its audio.

    python -m tests.dual_lifecycle
"""

from __future__ import annotations

import queue
import threading
from typing import Callable

import numpy as np

from tws.dual.atd import ATDTurnTaking, CHUNK_MS, EagerEnd, Resumed
from tws.dual.live import LiveSession
from tws.dual.media import CHUNK_SECONDS, RATE, Clip, Clock, FileMic, MockSpeech, SpeechWorker
from tws.policy.config import register_final_continuation
from tws.runtime.events import Backchannel, BargeIn, TurnEnd
from tests.atd_ws import MockTurnEvents, TOKEN_MAP
from tests.dual_live import SlowThinker, WhenTurnTaking, config, noise, of, session


class FrozenClock(Clock):
    """Session time that moves only when a check sets it."""

    def __init__(self) -> None:
        super().__init__()
        self.t = 0.0

    def now(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += seconds


def frozen_session() -> tuple[LiveSession, FrozenClock, int]:
    """A session with one submitted segment of generation 1 and nothing else running."""
    clock = FrozenClock()
    live = LiveSession(SlowThinker(), config(), MockSpeech(clock), clock, WhenTurnTaking([]))
    live.generation = live.active = 1
    seg = live.ledger.add(1, "一段话，")
    live.ledger.submitted(seg)
    return live, clock, seg.id


def check_cancel_boundaries() -> dict:
    """Queued but not played: not interrupted. Played dry, next piece queued, cancelled before
    it plays: interrupted and cut, the span ending at the last played sample."""
    live, _, sid = frozen_session()
    live._take(1, sid, np.ones(1600, np.float32), 0.0)
    live._end(1, "cancelled")
    seg = live.ledger.segments[sid]
    assert not seg.interrupted and of(live, "turn_cancelled", 1)[0]["interrupted"] == [], seg
    live, clock, sid = frozen_session()
    live._take(1, sid, np.ones(1600, np.float32), 0.0)
    clock.t = 0.2
    live._progress(0.2)  # the first 0.1 s played, then nothing to play
    clock.t = 0.3
    live._take(1, sid, np.ones(1600, np.float32), 0.3)
    live._end(1, "cancelled")
    span, seg = live.player.spans[0], live.ledger.segments[sid]
    assert abs(live.player.consumed[1] - 0.1) < 1e-9 and span["cut"] and abs(span["end"] - 0.1) < 1e-9, span
    assert seg.interrupted, seg
    return {"cancel_boundaries": {"unplayed_interrupted": False, "dry_then_cut_end": span["end"]}}


def check_streamed_estimate() -> dict:
    """A streamed segment keeps counting the estimate for its audio still to come once its first
    piece arrived (less what arrived), and stays pending, until its end marker."""
    live, _, sid = frozen_session()
    live.reserved[1][sid] = 2.0
    live.results.put((1, sid, np.ones(8000, np.float32), "", False))  # 0.5 s of an estimated 2 s
    live._audio()
    buffered, pending = live.schedule_state(1)
    assert abs(buffered - 2.0) < 1e-6 and pending == 1, (buffered, pending)
    live.results.put((1, sid, None, "", True))
    live._audio()
    buffered, pending = live.schedule_state(1)
    assert abs(buffered - 0.5) < 1e-6 and pending == 0, (buffered, pending)
    return {"streamed_estimate": "kept until the end marker"}


def check_streamed_cut() -> dict:
    """A barge-in after the first piece of a streamed segment has played out, while its next
    piece is still coming: the segment counts as interrupted, its span as cut, it stays out of
    the history, and nothing more of it plays."""
    gate, holder = threading.Event(), []

    def speech(text: str):
        yield np.full(1600, 0.1, np.float32)  # 0.1 s, then the stream stalls
        gate.wait(5)
        yield np.full(1600, 0.1, np.float32)

    def ran_dry() -> bool:
        live = holder[0]
        return live.player.consumed[1] >= 0.1 - 1e-6 and (1, 0) in live.streaming

    def cancelled() -> bool:
        if holder[0].status.get(1) == "cancelled":
            gate.set()  # the late piece may come now
            return True
        return False

    clock = Clock(scale=10.0)
    live = LiveSession(SlowThinker(), config(), speech, clock,
                       WhenTurnTaking([(lambda: True, TurnEnd), (ran_dry, BargeIn), (cancelled, Backchannel)]))
    holder.append(live)
    live.run(FileMic([Clip(noise(0.64))], tail_seconds=6.0))
    seg, span = live.ledger.segments[0], next(s for s in live.player.spans if s["generation"] == 1)
    assert seg.interrupted and span["cut"] and abs(span["end"] - span["start"] - 0.1) < 1e-3, (seg, span)
    assert of(live, "turn_cancelled", 1)[0]["interrupted"] == [0] and not any(
        t.role == "assistant" for t in live.history), live.history
    assert abs(live.player.consumed[1] - 0.1) < 1e-6 and not of(live, "segment_queued", 1), live.player.consumed
    return {"streamed_cut": {"interrupted": seg.interrupted, "cut": span["cut"]}}


def check_failed_draft() -> dict:
    """A draft whose synthesis fails is withdrawn like a resumed one: its user turn leaves the
    history and nothing is added, so the turn end answers the whole utterance once."""
    holder, calls = [], []

    class FailingFirst(MockSpeech):
        def __call__(self, text: str) -> np.ndarray:
            calls.append(text)
            if len(calls) == 1:
                raise RuntimeError("synthesis down")
            return super().__call__(text)

    clock = Clock(scale=10.0)
    script = [(lambda: True, EagerEnd), (lambda: holder[0].status.get(1) == "failed", Resumed),
              (lambda: True, TurnEnd)]
    live = LiveSession(SlowThinker(), config(), FailingFirst(clock, seed=1), clock, WhenTurnTaking(script))
    holder.append(live)
    live.run(FileMic([Clip(noise(3.0), at=0.32)], tail_seconds=1.0))
    assert live.status == {1: "failed", 2: "done"}, live.status
    assert of(live, "draft_withdrawn", 1)[0]["status"] == "failed", of(live, "draft_withdrawn")
    roles = [t.role for t in live.history]
    assert roles == ["user", "assistant"] and len(live.history[0].audio) > 1 and live.history[1].text, live.history
    return {"failed_draft": {"user_chunks": len(live.history[0].audio)}}


def check_empty_draft() -> dict:
    """A draft that finishes without saying anything (an empty final-continuation hook) stays a
    draft: Resumed withdraws it without a trace; TurnEnd settles it once."""
    register_final_continuation("smoke-empty", lambda r: "")
    cfg = dict(final_continuation="smoke-empty", opening="", first_segment="think_first", think_mode="always",
               max_think_tokens=1)
    out = {}
    for name, then in (("resumed", [Resumed, TurnEnd]), ("turn_end", [TurnEnd])):
        holder: list[LiveSession] = []
        done = lambda: holder[0].model_done.get(1) == "done"  # noqa: E731
        script = [(lambda: True, EagerEnd), (done, then[0])] + [(lambda: True, e) for e in then[1:]]
        live = session(WhenTurnTaking(script), **cfg)
        holder.append(live)
        live.run(FileMic([Clip(noise(3.0), at=0.32)], tail_seconds=1.0))
        roles = [t.role for t in live.history]
        assert roles == ["user", "assistant"] and live.active is None and live.draft is None, live.history
        if name == "resumed":
            assert live.status == {1: "withdrawn", 2: "done"} and len(live.history[0].audio) > 1, live.status
        else:
            assert live.status == {1: "done"} and len(of(live, "turn_done", 1)) == 1, live.status
        out[name] = live.status
    return {"empty_draft": out}


def check_withdrawn_cache() -> dict:
    """The audio patches cached for a withdrawn draft's user turn are dropped by the worker;
    the next draft still answers the accumulated audio."""
    holder: dict = {}

    def prefilled() -> bool:
        if of(holder["live"], "prefill_done", 1):
            holder["user"] = holder["live"].draft_user
            return True
        return False

    script = [(lambda: True, EagerEnd), (prefilled, Resumed),
              (lambda: bool(of(holder["live"], "audio_cache_dropped")), EagerEnd), (lambda: True, TurnEnd)]
    live = holder["live"] = session(WhenTurnTaking(script))
    live.run(FileMic([Clip(noise(6.0), at=0.32)], tail_seconds=1.0))
    user, hit = holder["user"], live.engine.encoded.get(id(holder["user"]))
    assert hit is None or hit[0] is not user, "the withdrawn turn's audio is still cached"
    assert live.status == {1: "withdrawn", 2: "done"}, live.status
    assert len(live.history[0].audio) > len(user.audio) and live.history[1].text, live.history
    return {"withdrawn_cache": {"draft_chunks": len(user.audio), "answered_chunks": len(live.history[0].audio)}}


def after_answer(holder: dict) -> Callable[[], bool]:
    """True from 2 s after generation 1 of ``holder["live"]`` is done; the release time goes to
    ``holder["released"]``."""

    def later() -> bool:
        live = holder["live"]
        done = of(live, "turn_done", 1)
        if done and live.clock.now() > done[0]["t"] + 2.0:
            holder["released"] = live.clock.now()
            return True
        return False

    return later


def check_backchannel_listening() -> dict:
    """Answer, a short acknowledgement during it, the answer ends, silence, a new question:
    nothing listens during the silence; the new question is listened to and answered."""
    holder: dict = {}
    live = holder["live"] = session(None)  # the energy VAD, answering = a reply in progress
    clips = [Clip(noise(1.28), at=0.32), Clip(noise(0.32, seed=3), when=lambda: live.player.consumed[1] > 0.3),
             Clip(noise(1.28, seed=4), when=after_answer(holder))]
    live.run(FileMic(clips, tail_seconds=3.0))
    assert of(live, "Backchannel") and live.status == {1: "done", 2: "done"}, (live.status, of(live, "BargeIn"))
    starts = [e["t"] for e in of(live, "listen_start", 2)]
    assert starts and min(starts) >= holder["released"], (starts, holder["released"])
    assert of(live, "model_start", 2)[0]["listened"], of(live, "model_start", 2)
    return {"backchannel_listening": {"backchannel": of(live, "Backchannel")[0]["t"], "listen_start": starts[0]}}


def check_cancel_between_reads() -> dict:
    """The worker is held right after delivering a stream's first piece; the generation is
    cancelled and a new one submitted: the old stream's next read never starts (its gate is
    never opened) and the new generation is synthesized."""
    began, closed = [], []

    class HoldingQueue(queue.Queue):
        def __init__(self) -> None:
            super().__init__()
            self.held, self.go = threading.Event(), threading.Event()

        def put(self, item, *args, **kw) -> None:
            super().put(item, *args, **kw)
            if item[0] == 1 and item[2] is not None and not self.held.is_set():
                self.held.set()
                self.go.wait(5)

    def synthesize(text: str):
        if text != "old":
            return np.ones(160, np.float32)

        def pieces():
            try:
                yield np.ones(160, np.float32)
                began.append("second read")
                threading.Event().wait(30)  # a read that would block for good
                yield np.ones(160, np.float32)
            finally:
                closed.append(text)

        return pieces()

    results = HoldingQueue()
    worker = SpeechWorker(synthesize, results)
    worker.submit(1, 0, "old")
    assert results.held.wait(5)
    worker.cancel(1)
    worker.submit(2, 1, "new")
    results.go.set()
    got = [results.get(timeout=5) for _ in range(4)]
    worker.close()
    assert not began and closed == ["old"], (began, closed)
    assert [(g[0], g[2] is None) for g in got] == [(1, False), (1, True), (2, False), (2, True)], got
    return {"cancel_between_reads": "no read after the cancel"}


LEVELS = {"B": 0.1, "S": 0.2, "T": 0.3, "E": 0.4, "X": 0.5, "R": 0.6}  # a chunk's constant level = its token


def ticks(tokens: str) -> np.ndarray:
    return np.concatenate([np.full(int(CHUNK_SECONDS * RATE), LEVELS[c], np.float32) for c in tokens])


class ScriptedATD(ATDTurnTaking):
    """``ATDTurnTaking`` driven directly by ``MockTurnEvents`` on scripted chunk amplitudes."""

    def __init__(self) -> None:
        self.answering, self.ready = (lambda: False), {}
        self._closed = False
        self._clear()

    def reset(self) -> dict:
        self._clear()
        self.turns, self.k = MockTurnEvents(), 0
        return {"ok": True}

    def push(self, chunk) -> list:
        if chunk.samples is None:
            return []
        level = round(float(np.asarray(chunk.samples, np.float32).reshape(-1)[0]), 1)
        code = next((c for c, v in LEVELS.items() if v == level), "Q")
        token = TOKEN_MAP[code]
        playing = bool(self.answering())
        events = self.turns.step(self.k, token, playing)
        tick = {"type": "tick", "k": self.k, "end_ms": (self.k + 1) * CHUNK_MS, "token": token,
                "decoded": code, "events": events}
        self.k += 1
        return self._process_tick(chunk.t, playing, tick)

    def close(self) -> None:
        self._closed = True


def atd_run(during: str, then: str | None = None) -> tuple[LiveSession, ScriptedATD, dict]:
    """A question (taken, speech, eager, turn end); ``during`` its answer's playback; ``then``
    2 s after that answer is done."""
    holder: dict = {}
    atd = ScriptedATD()
    live = holder["live"] = session(atd)
    atd.reset()
    atd.answering = live.replying
    clips = [Clip(ticks("TSSEX"), at=0.32), Clip(ticks(during), when=lambda: live.player.consumed[1] > 0.3)]
    if then:
        clips.append(Clip(ticks(then), when=after_answer(holder)))
    live.run(FileMic(clips, tail_seconds=3.0))
    return live, atd, holder


def check_atd_backchannel() -> dict:
    """B, then the aggregator's plain speech (S, S) during the answer; the answer ends; 2 s of
    silence; a new question: nothing listens before it, and its turn holds none of the run."""
    live, atd, holder = atd_run("BSS", "TSSEX")
    assert live.status == {1: "done", 2: "done"} and of(live, "HeldBackchannel"), live.status
    assert all(e["t"] >= holder["released"] for e in of(live, "listen_start", 2)), of(live, "listen_start")
    run = {r["t"] for r in atd.ticks if r["decoded"] in "BS" and r["playing"]}
    user = [t for t in live.history if t.role == "user"][1]
    assert len(run) == 3 and not run & {c.t for c in user.audio}, (sorted(run), [c.t for c in user.audio])
    return {"atd_backchannel": {"run": sorted(run), "next_user_from": user.audio[0].t}}


def check_atd_recovered() -> dict:
    """A backchannel later recovered as the start of a user turn keeps its audio: B then eager
    and turn end (recovery path R), and B then taken in the same voice run."""
    out = {}
    for during in ("BEX", "BTSSEX"):
        live, atd, _ = atd_run(during)
        b = next(r["t"] for r in atd.ticks if r["decoded"] == "B")
        user = [t for t in live.history if t.role == "user"][1]
        assert live.status == {1: "cancelled", 2: "done"} and of(live, "Opened"), live.status
        assert b in {c.t for c in user.audio} and of(live, "Opened")[-1]["at"] >= b, (b, [c.t for c in user.audio])
        out[during] = len(user.audio)
    return {"atd_recovered": out}


def main() -> None:
    out = {**check_cancel_boundaries(), **check_streamed_estimate(), **check_streamed_cut(), **check_failed_draft(), **check_empty_draft(),
           **check_withdrawn_cache(), **check_backchannel_listening(), **check_cancel_between_reads(),
           **check_atd_backchannel(), **check_atd_recovered()}
    print("dual lifecycle smoke: ok (scripted model, mock synthesis and player)", out)


if __name__ == "__main__":
    main()
