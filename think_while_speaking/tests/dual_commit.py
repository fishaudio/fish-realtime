"""Dual-stream commit-path smoke: what Articulation commits, feeds back and may end on.

Scripted byte-level models only. Each check is a case the earlier
commit path got wrong:

- a registered token spelled by ordinary tokens across segments never reaches the
  committed text, and held text containing one is fed back as plain bytes;
- one spelled inside another: removing the inner one completes the outer one, which is
  removed too, whether the text arrives byte by byte or whole;
- a short answer may end inside its first segment (no padding to the segment length), but
  not before the model has said anything (with or without an opening), and text the commit
  path removes (a backtick) does not count as said;
- emphasis across a sentence stop, a line break, and runs closing several levels; a line
  marker after indentation split from it; each case also equal to the whole text at once;
- an unfinished character's bytes carry across rebuilt Articulation contexts;
- a cancellation that lands inside a forward or an audio-encoder call stops everything
  after it.

    python -m tests.dual_commit
"""

from __future__ import annotations

import torch

from tws.dual.answer import AnswerText, vocab_of
from tws.dual.spoken import SpokenText
from tws.dual.turn import Cancelled, DualTurn, render_context
from tws.model.adapter import TextPiece
from tws.runtime.events import UserChunk
from tws.runtime.loop import Turn
from tests.dual_stream import USER, ReplacingThinker, ScriptedThinker, config, drive

# No opener and almost no wait: A's first call comes after one F token, as these commit-path
# cases were written for (the opener path is covered by ``tests.dual_stream``).
NOW = {"first_segment": "think_first", "first_think_tokens": 1, "think_first_tokens": 1}


class TapeThinker(ReplacingThinker):
    """Thinks ``think`` (then closes), and answers ``tape`` byte by byte, continuing from
    whatever the runtime shows it: the tape prefix as the commit path would show it
    (committed text, held text, unfinished bytes). Records every id it is fed."""

    def __init__(self, tape: str, think: str = "先想。" * 40, opening: str = "", hold_chars: int = 48) -> None:
        super().__init__()
        self.tape, self.think_text, self.opening, self.hold = tape.encode(), think.encode(), opening, hold_chars
        self.fed: list[int] = []

    def extend(self, cache, pieces):
        self.fed += [i for p in pieces if isinstance(p, TextPiece) for i in p.ids]
        return super().extend(cache, pieces)

    def _next(self, ids: list[int]) -> torch.Tensor:
        from tws.dual.pace import OPEN_THINK_GUARD
        seq = self._bytes(ids)
        head = b"<|im_start|>assistant\n<think>\n"
        body = seq[seq.rfind(head) + len(head):]
        think, closed, answer = body.partition(b"</think>")
        if not closed:
            return self._logits(self.think_text[len(body)] if len(body) < len(self.think_text)
                                else self.special.think_close)
        answer = answer.lstrip(b"\n")
        if self.opening and OPEN_THINK_GUARD.encode() in think:
            op = self.opening.encode()
            return self._logits(op[len(answer)] if len(answer) < len(op) else self.special.im_end)
        vocab = vocab_of(self)
        for j in range(len(self.tape), -1, -1):
            shown = AnswerText(list(vocab.controls), self.hold, vocab)
            if self.opening:
                shown.push_text(self.opening)
            shown.push_ids(list(self.tape[:j]))
            if answer == shown.visible_bytes():
                return self._logits(self.tape[j] if j < len(self.tape) else self.special.im_end)
        return self._logits(self.special.im_end)


def check_spelled_controls() -> dict:
    tape = "abc<|audio_start|>xyz."
    adapter = TapeThinker(tape)
    turn = drive(adapter, config(**NOW, max_segment_tokens=4, min_segment_tokens=1, pace_tokens=6, pace_max_tokens=12),
                 checks=False)
    pieces = [c.text for c in turn.calls if c.kind == "think"]
    assert turn.committed == "abcxyz." and "".join(pieces) == "abcxyz." and len(pieces) >= 4, turn.describe()
    assert adapter.special.audio_start not in adapter.fed, "a spelled registered token was fed as its id"

    # Held text (after an emphasis opener) holding a spelled turn end, when F closes and the
    # final session is built from it: fed as bytes, never as the turn-end id.
    adapter = TapeThinker("")
    turn = DualTurn(adapter, config(), USER, think=True)
    while turn.thinking:
        turn.step_think(64)
    turn.answer.push_text("答案是**4<|im_end|>2")
    assert turn.committed == "答案是" and turn.answer.uncommitted == "**4<|im_end|>2", turn.answer.uncommitted
    turn._open_rest()
    ids = turn.speaker.token_ids()
    after = ids[len(ids) - ids[::-1].index(adapter.special.think_close):]
    assert adapter.special.im_end not in after, after
    assert bytes(i for i in after if i < 256).decode().endswith("答案是**4<|im_end|>2"), after
    return {"spelled_controls": pieces}


def check_nested_controls() -> dict:
    adapter = ScriptedThinker()
    vocab, sp = vocab_of(adapter), adapter.special
    raw = "abc<|audio_<|im_end|>start|>xyz."
    stream = AnswerText(list(vocab.controls), 48, vocab)
    deltas = [stream.push_ids([b]) for b in raw.encode()] + [stream.finish()]
    whole_stream = AnswerText(list(vocab.controls), 48)
    whole = whole_stream.push_text(raw) + whole_stream.finish()
    assert stream.committed == whole == "abcxyz." and "".join(deltas) == "abcxyz.", (stream.committed, whole, deltas)
    history = render_context(adapter, [Turn("assistant", text=stream.committed)], "")
    ids = {i for p in history if isinstance(p, TextPiece) for i in p.ids}
    assert not ids & (set(vocab.controls.values()) - {sp.im_start, sp.im_end}), ids
    return {"nested_controls": stream.committed}


class EndFirstThinker(ScriptedThinker):
    """Would rather end before saying anything; its second choice, and what follows, is "ok"."""

    def _speak(self, think: str, answer: bytes) -> torch.Tensor:
        sp = self.special
        script = {b"": [sp.im_end, ord("o")], b"o": [ord("k")], b"ok": [sp.im_end]}
        return self._logits(*script.get(answer, [sp.im_end]))


class BacktickThinker(ScriptedThinker):
    """After the dynamic opener it writes a backtick and would rather end there; its second choice,
    and what follows, is the real answer "hi"."""

    OPENER = "嗯，我想一下。"

    def _speak(self, think: str, answer: bytes) -> torch.Tensor:
        from tws.dual.pace import OPEN_THINK_GUARD
        if OPEN_THINK_GUARD in think:
            op = self.OPENER.encode()
            return self._logits(op[len(answer)] if len(answer) < len(op) else self.special.im_end)
        body = answer.removeprefix(self.OPENER.encode())
        sp = self.special
        script = {b"": [ord("`")], b"`": [sp.im_end, ord("h")], b"`h": [ord("i")], b"`hi": [sp.im_end]}
        return self._logits(*script.get(body, [sp.im_end]))


def check_short_answer() -> dict:
    out = {}
    for name, think, opening in (("no_think", False, ""), ("after_opening", True, "嗯，我想一下。")):
        adapter = TapeThinker("hi", think="想。", opening=opening)
        turn = drive(adapter, config(min_segment_tokens=6, max_segment_tokens=30), think=think, checks=False)
        assert turn.committed == opening + "hi" and turn.ended_by == "turn_end", turn.describe()
        out[name] = turn.continuation_tokens
    assert out["no_think"] == 3, out  # "h", "i", and the turn end
    for think in (False, True):  # nothing said yet: the turn end is masked, so A says its next choice
        turn = drive(EndFirstThinker(), config(**NOW, think_step_tokens=400), think=think, checks=False)
        assert turn.committed == "ok" and turn.ended_by == "turn_end", turn.describe()
    # A backtick after the opening is removed by the commit path, so it is not an answer:
    # the turn end stays masked until "hi" is said (F closes before the first model segment).
    turn = drive(BacktickThinker(), config(think_step_tokens=400), checks=False)
    assert turn.committed == BacktickThinker.OPENER + "hi" and turn.ended_by == "turn_end", turn.describe()
    out["backtick_then_answer"] = turn.continuation_tokens
    return {"short_answer_tokens": out}


def check_emphasis() -> dict:
    cases = {("**重点。**",): "重点。", ("**第一行\n第二行**",): "第一行，第二行", ("**bold *nested***",): "bold nested",
             ("答案是**", "42**。"): "答案是42。", ("3.14和2**3和snake_case",): "3.14和2**3和snake_case",
             ("*a **b** c*",): "a b c", ("**未闭合",): "**未闭合", ("**跨\n\n段落**",): "**跨，段落**",
             (" ", " # Heading"): "Heading", ("答案。\n", " ", " - 一项"): "答案。一项"}
    for pieces, want in cases.items():
        processor = SpokenText()
        got = "".join(processor.push(p) for p in pieces) + processor.finish()
        whole = SpokenText()
        assert got == want == whole.push("".join(pieces)) + whole.finish(), (pieces, got, want)
    return {"emphasis_cases": len(cases)}


def check_split_character() -> dict:
    """Two-byte segments: "你" (three bytes) completes in the second segment, while F thinks."""
    turn = drive(TapeThinker("你好。"), config(**NOW, max_segment_tokens=2, min_segment_tokens=1,
                                              pace_tokens=6, pace_max_tokens=12), checks=False)
    texts = [c.text for c in turn.calls if c.kind == "think"]
    assert "".join(texts) == "你好。" and texts[:3] == ["", "你", "好"], texts
    return {"split_character": texts}


class CancelInForward(ScriptedThinker):
    """The cancellation arrives while the forward of F's tenth thinking token runs (the
    prompt is the first forward)."""

    def __init__(self) -> None:
        super().__init__()
        self.cancelled, self.after, self.forwards = False, 0, 0

    def extend(self, cache, pieces):
        self.after += self.cancelled
        logits = super().extend(cache, pieces)
        self.forwards += 1
        self.cancelled = self.cancelled or self.forwards == 11
        return logits


class CancelDuringAudio(ScriptedThinker):
    """The cancellation arrives while the first audio-encoder call runs."""

    def __init__(self) -> None:
        super().__init__()
        self.cancelled, self.calls, self.extends = False, [], 0

    def extend(self, cache, pieces):
        self.extends += 1
        return super().extend(cache, pieces)

    def audio_stream(self):
        adapter = self

        class Stream:
            def push(self, samples):
                adapter.calls.append("push")
                adapter.cancelled = True
                return torch.zeros((1, adapter.hidden_size))

            def flush(self):
                adapter.calls.append("flush")
                return torch.zeros((0, adapter.hidden_size))

        return Stream()


def check_cancel_in_forward() -> dict:
    adapter = CancelInForward()
    turn = DualTurn(adapter, config(max_think_tokens=10_000), USER, think=True, stop=lambda: adapter.cancelled)
    try:
        while True:
            turn.step_think(64)
    except Cancelled:
        pass
    assert adapter.cancelled and adapter.after == 0 and turn.closed_by is None, (adapter.after, turn.closed_by)
    assert len(turn.think_ids) == 9, turn.think_ids  # the cancelled forward's token is dropped
    adapter = CancelDuringAudio()
    chunks = [UserChunk((i + 1) * 0.32, torch.zeros(5120)) for i in range(3)]
    turn = DualTurn(adapter, config(), [Turn("user", audio=chunks)], think=True,
                    stop=lambda: adapter.cancelled)
    try:
        turn.step_think()
        raise AssertionError("not cancelled")
    except Cancelled:
        pass
    assert adapter.calls == ["push"] and adapter.extends == 0 and turn.prefill is None, (adapter.calls, adapter.extends)
    return {"cancel_in_forward": "ok", "cancel_in_audio": adapter.calls}


def check_spoken_v2_edges() -> dict:
    """SpokenText(spoken_v2=True) table rows, alignment colons, literal pipes, and long emphasis."""
    from tws.dual.speak import SEGMENT_PUNCT, completes_boundary, last_mark

    def run_both(text: str, hold: int = 48) -> str:
        s1 = SpokenText(hold, spoken_v2=True)
        whole = s1.push(text) + s1.finish(drop_unclosed_double=True)
        s2 = SpokenText(hold, spoken_v2=True)
        by_char = "".join(s2.push(ch) for ch in text) + s2.finish(drop_unclosed_double=True)
        assert whole == by_char, (text, whole, by_char)
        return whole

    assert run_both("答案是 |x| = 3。") == "答案是 |x| = 3。"
    assert run_both("|-1| 等于 1") == "|-1| 等于 1"
    assert run_both("|x| + |y|") == "|x| + |y|"
    assert run_both("|x|+|y|≥|x+y|") == "|x|+|y|≥|x+y|"
    assert run_both("| 苹果 | 3元 |\n|---|---|\n| 香蕉 | 5元 |") == "苹果，3元，香蕉，5元"
    assert run_both("|Name|Value|\n|---|---|\n|Foo|Bar|") == "Name, Value, Foo, Bar"
    assert run_both("| Solo |\n|---|\n| One |") == "Solo, One"
    long_body = "|A|B|\n|---|---|\n|" + "x" * 200 + "|Y|\n"
    assert run_both(long_body) == "A, B, " + "x" * 200 + ", Y, "
    run_both("|" + "a" * 260 + "|B|\n|---|---|\n")  # chunk-invariance beyond header cap
    indented = "Intro\n  |" + "x" * 253 + "|\n|---|\n|z|"
    s_a, s_b = SpokenText(48, spoken_v2=True), SpokenText(48, spoken_v2=True)
    w_ind = s_a.push(indented) + s_a.finish(drop_unclosed_double=True)
    sp_ind = s_b.push("Intro\n") + s_b.push("  |" + "x" * 253 + "|\n|---|\n|z|") + s_b.finish(drop_unclosed_double=True)
    assert w_ind == sp_ind == "Intro, " + "x" * 253 + ", z", (w_ind, sp_ind)
    assert run_both(":--- | ---:\nHello.") == "Hello."
    assert run_both("***abc***.", hold=2) == "abc."
    assert run_both("**abc**.", hold=2) == "abc."
    # Thousand-separator commas inside numbers must not cut clauses or A calls
    assert last_mark("The total is 3,", "", SEGMENT_PUNCT) == 0
    assert last_mark("The total is 3,000", "", SEGMENT_PUNCT) == 0
    assert last_mark("The total is 3,000 dollars,", "", SEGMENT_PUNCT) == len("The total is 3,000 dollars,")
    assert last_mark("总共是 12,500 元，", "", SEGMENT_PUNCT) == len("总共是 12,500 元，")
    tok = lambda s: list(s.encode())
    detok = lambda ids: bytes(ids).decode(errors="replace")
    assert not completes_boundary(detok, tok("total 3,"))
    assert not completes_boundary(detok, tok("total 3,0"))
    assert completes_boundary(detok, tok("total 3, "))
    return {"spoken_v2_edges": 12, "number_commas": "ok"}


def main() -> None:
    out = {**check_spelled_controls(), **check_nested_controls(), **check_short_answer(), **check_emphasis(),
           **check_spoken_v2_edges(), **check_split_character(), **check_cancel_in_forward()}
    print("dual commit smoke: ok (scripted models)", out)


if __name__ == "__main__":
    main()
