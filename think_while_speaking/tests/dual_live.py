"""Live dual-stream smoke: worker thread, synthesis, PCM playback, turn taking and cancellation.

Runs ``LiveSession`` with the scripted thinker of ``tests.dual_stream`` (each forward costs
a little wall time), a mock synthesizer (seeded delays, tone audio) and a clock running ten
times faster than wall time. Ordering that matters is driven by event conditions (playback
started, a generation ended), not by timing. Evidence here is from mock components only.

    python -m tests.dual_live
"""

from __future__ import annotations

import gc
import json
import queue
import threading
import time
from typing import Callable

import numpy as np

from tws.dual.atd import EagerEnd, Resumed
from tws.dual.config import load_dual
from tws.dual.listen import Listener
from tws.dual.live import LiveSession
from tws.dual.media import CHUNK_SECONDS, RATE, Clip, Clock, FileMic, MockSpeech, PCMPlayer, \
    SpeechWorker, Timeline
from tws.dual.turn import DualTurn, render_context
from tws.dual.vad import EnergyVAD
from tws.model.adapter import TextPiece
from tws.model.mock import MockAdapter
from tws.model.template import THINK_OPEN
from tws.runtime.events import Backchannel, BargeIn, Event, TurnEnd, UserChunk
from tws.runtime.loop import Turn
from tws.runtime.session import Session, SessionSnapshot
from tws.runtime.turntaking import TurnTakingAdapter
from tests.dual_stream import CONTROL, ScriptedThinker


class SlowThinker(ScriptedThinker):
    """Every forward takes ``delay`` wall seconds, like a real model would take some."""

    delay = 0.003

    def extend(self, cache, pieces):
        time.sleep(self.delay)
        return super().extend(cache, pieces)


class WhenTurnTaking(TurnTakingAdapter):
    """Emits each scripted decision at the first chunk where its condition holds, in order."""

    def __init__(self, script: list[tuple[Callable[[], bool], type]]) -> None:
        self.script = list(script)

    def push(self, chunk: UserChunk) -> list[Event]:
        if self.script and self.script[0][0]():
            return [self.script.pop(0)[1](chunk.t)]
        return []


class PausedMic(FileMic):
    """Stops producing chunks after ``pause_at``: the answer then runs with no input at all."""

    def __init__(self, clips, pause_at: float) -> None:
        super().__init__(clips)
        self.pause_at = pause_at

    @property
    def exhausted(self) -> bool:
        return self.next_t > self.pause_at

    def due(self, now):
        return [] if self.next_t > self.pause_at else super().due(min(now, self.pause_at + CHUNK_SECONDS / 2))


def noise(seconds: float, seed: int = 0) -> np.ndarray:
    return (np.random.default_rng(seed).standard_normal(int(seconds * RATE)) * 0.1).astype(np.float32)


def config(**kw):
    base = {"min_segment_tokens": 6, "max_segment_tokens": 30, "think_step_tokens": 6, "think_mode": "auto"}
    return load_dual(None, **{**base, **kw})


class StreamedSpeech(MockSpeech):
    """Mock synthesis delivered as pieces of ``piece`` seconds, ``gap`` session seconds apart
    (``gap`` above ``piece`` makes playback run dry inside a segment)."""

    def __init__(self, clock: Clock, piece: float = 0.1, gap: float = 0.03, **kw) -> None:
        super().__init__(clock, **kw)
        self.piece, self.gap = piece, gap

    def __call__(self, text: str):
        pcm, n = super().__call__(text), int(self.piece * RATE)

        def pieces():
            for i in range(0, len(pcm), n):
                if i:
                    self.clock.sleep(self.gap)
                yield pcm[i:i + n]

        return pieces()


def session(turntaking, streamed: dict | None = None, **cfg):
    clock = Clock(scale=10.0)
    speech = StreamedSpeech(clock, seed=1, **streamed) if streamed is not None else MockSpeech(clock, seed=1)
    return LiveSession(SlowThinker(), config(**cfg), speech, clock, turntaking)


def of(live, event: str, g: int | None = None) -> list[dict]:
    return [e for e in live.events if e["event"] == event and (g is None or e.get("generation") == g)]


def check_concurrent_thinking() -> dict:
    """Input stops right after the turn end, yet thinking keeps advancing during playback,
    later segments see the new thinking, and speaking never starves thinking."""
    live = session(WhenTurnTaking([(lambda: True, TurnEnd)]))
    until = live.run(PausedMic([Clip(noise(0.64))], pause_at=0.7))
    report = live.report()
    first_audio = live.player.spans[0]["start"]
    thinking = of(live, "think_step", 1)
    late = [e for e in thinking if e["t"] > first_audio]
    total_then = max([e["total"] for e in thinking if e["t"] <= first_audio] or [0])
    spoken = [e for e in of(live, "answer_step", 1) if e["kind"] == "think"]
    assert late and any(e["t"] > 0.7 for e in late), "thinking stopped with the input"
    assert len(spoken) >= 2 and any(e["think_tokens"] > total_then for e in spoken), (total_then, spoken)
    steps = [e["event"] for e in live.events if e.get("generation") == 1 and e["event"] in ("think_step", "answer_step")]
    answering = [i for i, e in enumerate(steps) if e == "answer_step"]
    for a, b in zip(answering, answering[1:]):  # while thinking, every segment is followed by a thinking step
        if "think_step" in steps[a:]:
            assert "think_step" in steps[a + 1: b] or "think_step" not in steps[b:], steps
    # Playback: progress only grows, only after the audio was queued, and the turn ends after the last segment.
    played = [e["played"] for e in of(live, "segment_played", 1)]
    queued = {e["segment"]: e["t"] for e in of(live, "segment_queued", 1)}
    assert played == sorted(played) and all(e["t"] >= queued[e["segment"]] for e in of(live, "segment_played", 1))
    done = of(live, "turn_done", 1)[0]
    assert done["t"] >= max(e["t"] for e in of(live, "segment_played", 1)) and live.status[1] == "done"
    pending, worst = set(), 0
    for e in live.events:
        if e["event"] == "segment_submitted":
            pending.add(e["segment"])
        elif e["event"] == "segment_queued":
            pending.discard(e["segment"])
        worst = max(worst, len(pending))
    assert worst <= live.config.max_pending_segments, worst
    turn = report["turns"][1]
    assert turn["played_text"] == turn["committed"] and not any(c in turn["committed"] for c in CONTROL), turn
    return {"thinking_after_first_audio": len(late), "think_segments": len(spoken), "session_seconds": round(until, 1)}


def check_failure_and_routing() -> dict:
    """A synthesis failure ends that generation with a failed status and the session goes on;
    the next turn is a simple text turn, so ``auto`` answers it without thinking."""
    clock = Clock(scale=10.0)
    mock = MockSpeech(clock, seed=2)
    failed = []

    def synthesize(text: str):
        if not failed and "第1步" in text:
            failed.append(text)
            raise RuntimeError("scripted synthesis failure")
        return mock(text)

    live = LiveSession(SlowThinker(), config(), synthesize, clock,
                       WhenTurnTaking([(lambda: True, TurnEnd), (lambda: live.status.get(1) == "failed", TurnEnd)]),
                       user_texts=["", "谢谢"])
    live.run(FileMic([Clip(noise(0.64))], tail_seconds=20.0))
    assert live.status == {1: "failed", 2: "done"} and of(live, "speech_failed", 1), live.status
    assert failed[0] not in live.ledger.played_text(1), live.ledger.played_text(1)
    starts = {e["generation"]: e["think"] for e in of(live, "turn_start")}
    second = live.engine.reports[2]
    assert starts == {1: True, 2: False} and not second["think"], starts
    assert {c[0] for c in second["calls"]} == {"answer"}, second
    # Finished turns keep plain report data only: no session or snapshot survives.
    report = live.report()
    json.dumps(report, ensure_ascii=False)
    gc.collect()
    alive = [o for o in gc.get_objects() if isinstance(o, (Session, SessionSnapshot))]
    assert not alive and report["turns"][2]["committed"] == second["committed"], len(alive)
    return {"failed_then": live.status, "routing": starts}


def check_barge_in() -> dict:
    """A barge-in during playback cancels everything of that generation; the next turn is
    answered; a backchannel during that answer changes nothing."""
    holder: list[LiveSession] = []

    def started(g: int) -> Callable[[], bool]:
        return lambda: holder[0].player.consumed[g] > 0.3

    def heard_one() -> bool:
        return bool(holder[0].ledger.played_text(1)) and holder[0].player.consumed[1] > 0.3

    script = [(lambda: True, TurnEnd), (heard_one, BargeIn), (lambda: holder[0].status.get(1) == "cancelled", TurnEnd),
              (started(2), Backchannel)]
    live = session(WhenTurnTaking(script))
    holder.append(live)
    live.run(FileMic([Clip(noise(0.64))], tail_seconds=20.0))
    cut = of(live, "turn_cancelled", 1)[0]
    after = live.events[live.events.index(cut) + 1:]
    for name in ("segment_submitted", "segment_queued", "segment_played"):
        assert not [e for e in after if e["event"] == name and e.get("generation") == 1], name
    assert len([e for e in after if e.get("generation") == 1 and e["event"] in ("answer_step", "think_step")]) <= 1
    first = next(t for t in live.history if t.role == "assistant")
    assert first.interrupted and first.text == live.ledger.played_text(1), first
    for seg in live.ledger.of(1):
        if seg.interrupted:
            assert seg.text not in first.text
    assert (not cut["interrupted"]) or any(s["cut"] for s in live.player.spans if s["generation"] == 1)
    assert live.status.get(2) == "done" and of(live, "Backchannel"), live.status
    return {"barge_in": {"played_before_cut": first.text, "interrupted_segments": cut["interrupted"]}}


def check_speech_cancel() -> dict:
    """One request in flight, one queued request of the same generation, one of the next:
    after cancelling the first generation, its queued request never starts (the one in flight
    still delivers its audio, for the record only)."""
    gate, calls, results = threading.Event(), [], queue.Queue()

    def synthesize(text: str) -> np.ndarray:
        calls.append(text)
        if text == "in flight":
            gate.wait(5)
        return np.ones(160, np.float32)

    worker = SpeechWorker(synthesize, results)
    worker.submit(1, 0, "in flight")
    while not calls:
        time.sleep(0.001)
    worker.submit(1, 1, "queued")
    worker.submit(2, 2, "next turn")
    worker.cancel(1)
    gate.set()
    got = [(g, sid, pcm is None) for g, sid, pcm, *_ in (results.get(timeout=5) for _ in range(3))]
    worker.close()
    assert calls == ["in flight", "next turn"] and got == [(1, 0, False), (1, 0, True), (2, 2, False)], (calls, got)
    return {"speech_cancel": calls}


def check_late_audio() -> dict:
    """Audio arriving at t=5 after an idle player starts at t=5, not at the old cursor."""
    player = PCMPlayer(Timeline())
    player.advance(1.0)
    player.advance(5.0)  # the coordinator settles before queueing
    player.enqueue(1, 0, np.ones(RATE, np.float32), now=5.0)
    assert player.consumed[1] == 0.0 and player.advance(5.0) == {}
    assert abs(player.advance(6.0)[1] - 1.0) < 1e-6 and player.spans[0]["start"] == 5.0, player.spans
    return {"late_audio_start": player.spans[0]["start"]}


def check_vad() -> dict:
    answering = [False]
    vad = EnergyVAD(lambda: answering[0], threshold=0.01, end_chunks=3, barge_chunks=3)
    step = int(CHUNK_SECONDS * RATE)
    loud, quiet = noise(CHUNK_SECONDS)[:step], np.zeros(step, np.float32)

    def feed(pattern: str) -> list[str]:
        return [type(e).__name__ for i, c in enumerate(pattern)
                for e in vad.push(UserChunk(i * CHUNK_SECONDS, loud if c == "x" else quiet))]

    assert feed("xxxx...") == ["TurnEnd"] and feed("....") == []
    answering[0] = True
    assert feed("x...") == ["Backchannel"] and feed("xxxx...") == ["BargeIn", "TurnEnd"]
    return {"vad": "ok"}


def check_listen_ahead() -> dict:
    """The cache prefilled chunk by chunk while the user speaks ends where the context
    rendered from scratch ends (same tokens, same logits), and a live turn starts from it."""
    adapter, step = MockAdapter(), int(CHUNK_SECONDS * RATE)

    def chunks(seed: int, n: int) -> list[UserChunk]:
        rows = noise(n * CHUNK_SECONDS, seed).reshape(n, step)
        return [UserChunk(i * CHUNK_SECONDS, c) for i, c in enumerate(rows)]

    history = [Turn("user", audio=chunks(1, 4)), Turn("assistant", text="好的。"),
               Turn("user", text="", audio=chunks(2, 5))]
    listener = Listener(adapter, 3, history[:-1], "sys", encoded={})
    for i, c in enumerate(history[-1].audio):
        listener.hear(c)
        if i % 2:  # some chunks caught up one by one, the rest together at the turn end
            before = listener.session.length
            listener.catch_up(busy=lambda: i == 1)  # a waiting command: encode only, feed later
            assert (listener.session.length == before) == (i == 1) and bool(listener.unfed) == (i == 1)
    assert listener.matches(3, history) and not listener.matches(2, history)
    assert not listener.matches(3, history[:-1] + [Turn("user", audio=history[-1].audio[:-1])])
    tail = adapter.tokenize(THINK_OPEN)
    ahead = listener.finish(history[-1], lambda: None, tail)
    fresh = Session(adapter)
    fresh.feed(render_context(adapter, history, "sys") + [TextPiece(tail)])
    assert ahead.token_ids() == fresh.token_ids() and torch_close(ahead.logits, fresh.logits)
    assert set(listener.encoded) == {id(history[0]), id(history[-1])}  # both user turns, encoded once
    cached = Session(adapter)
    cached.feed(render_context(adapter, history, "sys", encoded=listener.encoded) + [TextPiece(tail)])
    assert torch_close(cached.logits, fresh.logits)
    # Live: the user speaks, the turn starts from the listened cache.
    live = session(EnergyVAD(lambda: False, threshold=0.01, end_chunks=3))
    live.run(PausedMic([Clip(noise(1.28), at=0.32)], pause_at=3.0))
    started, prefill = of(live, "listen_start", 1), of(live, "prefill_done", 1)
    assert started and prefill and prefill[0]["listened"] and live.status[1] == "done", (started, prefill)
    assert of(live, "model_start", 1)[0]["listened"] and "waited" in of(live, "model_start", 1)[0]
    return {"listen_ahead": {"chunks_at_start": started[0]["chunks"], "prefill": prefill[0]}}


def check_drafts() -> dict:
    """Eager turn end starts a draft that thinks and synthesizes but plays nothing; resumed
    withdraws it (and its user turn); the turn end plays the held audio from then on. With
    whole-segment and with streamed synthesis."""
    out = {}
    for name, streamed in (("whole", None), ("streamed", {})):
        replying = []

        def held() -> bool:
            replying.append(live.replying())
            return bool(live.draft and live.held.get(live.draft))

        live = session(WhenTurnTaking([(lambda: True, EagerEnd), (held, Resumed), (lambda: True, EagerEnd),
                                       (held, TurnEnd)]), streamed)
        live.run(FileMic([Clip(noise(20.0), at=0.32)], tail_seconds=1.0))  # time for both drafts to hold audio
        assert [e["draft"] for e in of(live, "turn_start")] == [True, True] and not any(replying), replying
        assert live.status == {1: "withdrawn", 2: "done"}, live.status
        assert not [s for s in live.player.spans if s["generation"] == 1]
        assert [t.role for t in live.history] == ["user", "assistant"]
        assert live.history[-1].text == live.ledger.played_text(2) != "", live.history
        committed = of(live, "draft_committed", 2)[0]["t"]
        starts = [s["start"] for s in live.player.spans if s["generation"] == 2]
        queued = [e["t"] for e in of(live, "segment_queued", 2)]
        # log t is rounded to ms, and the player may start a held piece just before the commit is logged
        assert starts and min(starts) >= committed - 0.02 and min(queued) >= committed - 0.02, (starts, committed)
        out[name] = round(max(0.0, min(starts) - committed), 3)
    return {"drafts_first_audio_after_commit": out}


def check_draft_hold() -> dict:
    """``draft_one_segment``: while F thinks, a draft's first substantive call does not wait for the
    commit, and once the answer holds text no further call begins before it (tau is out of the way
    here: only the hold stops a second call); after the commit the calls go on."""
    holder = {}

    def thought(n: int):
        return lambda: holder["live"].engine.turn is not None and len(holder["live"].engine.turn.think_ids) >= n

    begun, begin_call = [], DualTurn.begin_call

    def recording(turn):  # the state when a call begins (answer_step is logged at its end)
        begun.append({"committed": holder["live"].committed(turn.generation), "thinking": turn.thinking,
                      "spoken": turn.spoken(), "f": len(turn.think_ids)})
        return begin_call(turn)

    DualTurn.begin_call = recording
    try:  # the scripted thinking is 159 tokens; the first call speaks about 60 while F goes on
        live = holder["live"] = session(WhenTurnTaking([(lambda: True, EagerEnd), (thought(120), TurnEnd)]),
                                        draft_one_segment=True, first_segment="think_first", first_think_tokens=1,
                                        think_first_tokens=4, pace_tokens=1, pace_max_tokens=4,
                                        tau_seconds=100.0, tau_auto=False)
        live.run(FileMic([Clip(noise(3.0), at=0.32)], tail_seconds=1.0))
    finally:
        DualTurn.begin_call = begin_call
    draft = [b for b in begun if not b["committed"]]
    assert live.status == {1: "done"} and draft and draft[0]["thinking"] and draft[0]["f"] < 120, begun
    assert not any(b["spoken"] and b["thinking"] for b in draft), begun  # one prepared segment only
    assert any(b["committed"] and b["thinking"] for b in begun), begun  # the commit lifts the wait
    return {"draft_one_segment": {"draft_calls": len(draft), "first_f": draft[0]["f"], "calls": len(begun)}}


def check_streamed_speech() -> dict:
    """A segment plays from its first piece; the ledger registers its span at its end marker,
    also when playback had already run dry (an underrun inside the segment); a cancelled
    stream delivers the piece it was reading (kept for the record; the receiver does not play a
    cancelled generation), reads nothing more and closes."""
    out = {}
    for name, gap in (("ahead", 0.03), ("underrun", 0.25)):
        live = session(WhenTurnTaking([(lambda: True, TurnEnd)]), {"gap": gap})
        live.run(FileMic([Clip(noise(0.64))], tail_seconds=20.0))
        assert live.status == {1: "done"}, live.status
        spans = [s for s in live.player.spans if s["generation"] == 1]
        queued = {e["segment"]: e["t"] for e in of(live, "segment_queued", 1)}
        assert sorted(s["segment"] for s in spans) == sorted(queued), (spans, queued)  # one span per segment
        first = spans[0]
        assert first["start"] < queued[first["segment"]], (first, queued)  # played before its stream ended
        assert live.ledger.played_text(1) == live.history[-1].text != "", live.history
        out[name] = len(spans)
    gate, results, closed = threading.Event(), queue.Queue(), []

    def pieces(text):
        try:
            yield np.ones(160, np.float32)
            gate.wait(5)
            yield np.ones(160, np.float32)
        finally:
            closed.append(text)

    worker = SpeechWorker(pieces, results)
    worker.submit(1, 0, "cut")
    got = [results.get(timeout=5)]
    worker.cancel(1)
    gate.set()
    got += [results.get(timeout=5), results.get(timeout=5)]
    worker.close()
    worker.join(5)
    assert [g[2] is None for g in got] == [False, False, True] and got[2][3] == "" and closed == ["cut"], got
    assert results.empty(), "a read after the cancel"
    return {"streamed_speech": out}


def check_first_call_ignores_tau() -> dict:
    """With an opening and a tau that waits for an empty buffer, the first model segment is
    still decoded while the opening is buffered; later ones wait for the buffer to drain."""
    opening = "嗯，" * 30  # 12 s of mock audio: still playing when the prefill is done
    live = session(WhenTurnTaking([(lambda: True, TurnEnd)]), opening=opening, tau_seconds=0.01, tau_auto=False)
    live.run(FileMic([Clip(noise(0.64))], tail_seconds=40.0))
    steps = [e for e in of(live, "answer_step", 1) if e["kind"] != "opening"]
    assert live.status == {1: "done"} and steps[0]["text"] and steps[0]["buffered"] > 1.0, steps[:2]
    assert all(e["buffered"] <= 0.01 for e in steps[1:]), steps  # logged rounded to 10 ms
    return {"first_call_buffered": steps[0]["buffered"]}


def torch_close(a, b) -> bool:
    return bool((a - b).abs().max() < 1e-5)


def main() -> None:
    out = {**check_drafts(), **check_draft_hold(),
           **check_streamed_speech(), **check_first_call_ignores_tau(), **check_listen_ahead(), **check_vad(), **check_speech_cancel(),
           **check_late_audio(), **check_concurrent_thinking(), **check_failure_and_routing(), **check_barge_in()}
    print("dual live smoke: ok (scripted model, mock synthesis and player)", out)


if __name__ == "__main__":
    main()
