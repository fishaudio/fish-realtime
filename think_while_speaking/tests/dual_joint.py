"""Smoke of Articulation (A) calls run together with Formulation (F) (``dual.joint``), the
opener and clause-by-clause release (``dual.speak``), on scripted models.

- per mode (serial / interleave / batch): F moves during A calls only when not serial;
  batch goes through ``extend_pair``; F's cache holds only its own thinking; the released
  chunks join to the committed answer, the opener's at its sentence end;
- a cancellation inside the batched step publishes nothing;
- an opener left inside an unclosed emphasis is sealed whole as the opening: nothing of it
  counts as said, so the turn end stays masked until text follows it; one cut inside a
  spelled registered token drops the unfinished prefix, so later text cannot complete it;
- cut rules of a call: the first punctuation after ``first_min_segment_tokens`` while nothing
  was said, ``min_segment_tokens`` after; punctuation completing exactly at the minimum,
  spread over several tokens, an English period (not after a digit), the cap, an immediate
  turn end (allowed once something was said);
- text with nothing to say on its own (a trailing emoji) never becomes a TTS chunk.

Scripted models only (one byte per token).

    python -m tests.dual_joint
"""

from __future__ import annotations

from tws.dual import joint
from tws.dual.speak import speakable
from tws.dual.turn import SEGMENT_PUNCT, Cancelled, DualTurn
from tws.runtime.session import Session
from tests.dual_commit import TapeThinker
from tests.dual_stream import USER, TapeAdapter, config

TAPE = "我先看看。答案是四十二，没错。"


def drive(adapter, mode: str, **kw):
    """Begin calls when paced, tick them per ``mode``, take chunks at once (no queue cap)."""
    turn = DualTurn(adapter, config(joint=mode, first_think_tokens=9, think_first_tokens=18, **kw),
                    USER, think=True)
    chunks, during = [], 0
    for _ in range(20000):
        if turn.outbox:
            chunks += turn.outbox
            turn.outbox.clear()
        elif turn.calling:
            before = len(turn.think_ids)
            joint.tick(turn, mode)
            during += len(turn.think_ids) - before
        elif turn.done:
            return turn, chunks, during
        elif turn.can_speak():
            turn.begin_call()
        elif turn.thinking:
            turn.step_think()
    raise AssertionError("turn did not end")


class Counting(TapeThinker):
    def __init__(self, tape: str) -> None:
        super().__init__(tape)
        self.pairs = 0

    def extend_pair(self, *args):
        self.pairs += 1
        return super().extend_pair(*args)


class ByteTape(TapeThinker):
    """Writes the tape byte by byte from however many answer bytes it sees (no commit-path view)."""

    def _next(self, ids: list[int]):
        seq = self._bytes(ids)
        head = b"<|im_start|>assistant\n<think>\n"
        _, closed, answer = seq[seq.rfind(head) + len(head):].partition(b"</think>")
        if not closed:
            return super()._next(ids)
        n = len(answer.lstrip(b"\n"))
        return self._logits(self.tape[n] if n < len(self.tape) else self.special.im_end)


def check_modes() -> dict:
    out = {}
    for mode in joint.MODES:
        adapter = Counting(TAPE)
        turn, chunks, during = drive(adapter, mode)
        assert turn.committed == TAPE and "".join(c.text for c in chunks) == TAPE, (turn.committed, chunks)
        assert chunks[0].opening and chunks[0].text == "我先看看。" and turn.calls[0].kind == "opener", chunks
        assert (during == 0) == (mode == "serial") and (adapter.pairs > 0) == (mode == "batch"), (during, adapter.pairs)
        own = turn.thinker.token_ids()
        assert adapter.special.think_close not in own and "思考" not in adapter.detokenize(own), "F saw A's context"
        out[mode] = {"chunks": [c.text for c in chunks], "f_tokens_during_calls": during, "pairs": adapter.pairs}
    return out


def check_cancel_in_pair() -> dict:
    adapter, cancelled = TapeThinker(TAPE), [False]
    turn = DualTurn(adapter, config(joint="batch"), USER, think=True, stop=lambda: cancelled[0])
    turn.step_think(2)
    turn.begin_call()
    joint.tick(turn, "batch")  # one token each, fine
    state = (list(turn.call.ids), list(turn.think_ids), turn.call.stream.committed, len(turn.outbox))
    real = adapter.extend_pair

    def cancel_inside(first, a, second, b, check):
        cancelled[0] = True  # arrives while the pair is being packed: the forward must not start
        return real(first, a, second, b, check)

    adapter.extend_pair = cancel_inside
    try:
        joint.tick(turn, "batch")
        raise AssertionError("not cancelled")
    except Cancelled:
        pass
    after = (list(turn.call.ids), list(turn.think_ids), turn.call.stream.committed, len(turn.outbox))
    assert after == state, (state, after)
    return {"cancel_in_pair": "nothing published"}


def check_sealed_opener() -> dict:
    adapter = TapeThinker("**我先看看。答案。")
    turn = DualTurn(adapter, config(), USER, think=True)
    turn.step_think(2)
    turn.step_answer()  # the opener, cut at its sentence end inside the open emphasis
    assert turn.calls[0].kind == "opener" and turn.opening_chars == len(turn.committed) > 0, turn.describe()
    assert turn.answer.settled and not turn.spoken() and not turn._end_ok(), (turn.committed, turn.answer.uncommitted)
    # An opener cut inside a spelled registered token drops the unfinished prefix when sealed;
    # with punctuation ("abc.") it emits cleanly, while without punctuation ("abc") A2 suppresses it cleanly.
    spelled, chunks, _ = drive(ByteTape("abc.<|audio_start|>xyz."), "serial",
                               opener_max_tokens=10, opener_grace_tokens=0, max_segment_tokens=10, min_segment_tokens=1)
    assert chunks[0].opening and chunks[0].text == "abc.", chunks[0].text
    assert "<|audio_start|>" not in spelled.committed, spelled.committed
    suppressed, chunks_nb, _ = drive(ByteTape("abc<|audio_start|>xyz."), "serial",
                                     opener_max_tokens=10, opener_grace_tokens=0, max_segment_tokens=10, min_segment_tokens=1)
    assert suppressed.calls[0].reason == "no_boundary" and suppressed.opening_chars == 0, suppressed.describe()
    assert "<|audio_start|>" not in suppressed.committed and chunks_nb, suppressed.committed
    return {"sealed_opener": turn.committed, "sealed_spelled": [c.text for c in chunks]}


def run_call(turn: DualTurn, session: Session, limit: int):
    """One A call on ``session`` cut as the turn would cut it now: (ids, decoded the turn end)."""
    call = turn._call("think", "test", session, "", turn._least(), limit, False, turn.answer, SEGMENT_PUNCT)
    while not call.done:
        token = turn.choose_answer()
        if token is None:
            turn.end_answer()
        else:
            session.feed_ids([token])
            turn.accept_answer(token)
    return call.ids, call.ended


def tape_call(tape: str, said: str, **kw):
    adapter = TapeAdapter(tape)
    turn = DualTurn(adapter, config(**kw), USER, think=False)
    turn.answer.push_text(said)
    assert turn.spoken() == bool(said), turn.committed
    session = Session(adapter)
    session.feed_text(TapeAdapter.PROMPT)
    ids, ended = run_call(turn, session, 12 if said else 16)
    return adapter.detokenize(ids), ended


class PausingTape(ByteTape):
    """``ByteTape`` that ends a call (a turn end while F thinks: wait) once at each of
    ``stops`` answer bytes."""

    def __init__(self, tape: str, stops: set[int]) -> None:
        super().__init__(tape)
        self.stops = set(stops)

    def _next(self, ids: list[int]):
        seq = self._bytes(ids)
        head = b"<|im_start|>assistant\n<think>\n"
        _, closed, answer = seq[seq.rfind(head) + len(head):].partition(b"</think>")
        n = len(answer.lstrip(b"\n"))
        if closed and n in self.stops:
            self.stops.discard(n)
            return self._logits(self.special.im_end)
        return super()._next(ids)


def check_whitespace_tail() -> dict:
    """Calls that say "red", then only " ", then "blue.": the space leaves with the next text,
    so what was sent joins to the committed answer (the next turn's history)."""
    turn = DualTurn(PausingTape("red blue.", {3, 4}), config(first_segment="think_first",
                    first_think_tokens=1, think_first_tokens=1, min_segment_tokens=1), USER, think=True)
    sent = []
    while not turn.done:
        if turn.can_speak():
            sent.append(turn.step_answer())
        elif turn.thinking:
            turn.step_think()
    assert turn.committed == "red blue." and "".join(sent) == turn.committed, (turn.committed, sent)
    assert any(c.text == " " for c in turn.calls), [c.text for c in turn.calls]  # the case did occur
    return {"whitespace_tail": [t for t in sent if t]}


def check_unspeakable_tail() -> dict:
    """An answer ending in an emoji after its last sentence: the emoji is never a TTS chunk.
    (``think_first``: after a ``speak_first`` opener, a continuation with nothing that can be
    spoken is an empty one and gets the one-shot rescue, see ``tests.dual_spoken_text``.)"""
    turn, chunks, _ = drive(TapeThinker("巴黎。🇫🇷"), "serial", min_segment_tokens=1, first_segment="think_first")
    texts = [c.text for c in chunks]
    assert turn.committed == "巴黎。🇫🇷" and "".join(texts) == "巴黎。" and all(map(speakable, texts)), (turn.committed, texts)
    return {"unspeakable_tail": texts}


def check_cut_rules() -> dict:
    first = {said or "nothing said": tape_call("ab,cdefghij,klmnop", said, first_min_segment_tokens=2,
                                               min_segment_tokens=8)[0] for said in ("", "说了。")}
    assert first == {"nothing said": "ab,", "说了。": "ab,cdefghij,"}, first
    cases = {"abc,defghijklmnop": "abc,", "abc，defghijklmnop": "abc，", "abcd.efghijklmnop": "abcd.",
             "3.14 is pi. ok": "3.14 is pi.", "abcdefghijklmnop": "abcdefghijkl", "": ""}
    for tape, expected in cases.items():
        text, ended = tape_call(tape, "说了。", min_segment_tokens=4, max_segment_tokens=12)
        assert text == expected and ended == (tape == ""), (tape, text, ended)
    return {"first_segment": first, "segments": len(cases)}


def main() -> None:
    out = {**check_modes(), **check_cancel_in_pair(), **check_sealed_opener(), **check_whitespace_tail(),
           **check_unspeakable_tail(), **check_cut_rules()}
    print("dual joint smoke: ok (scripted models)", out)


if __name__ == "__main__":
    main()
