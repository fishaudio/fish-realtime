"""Smoke of mind pacing (``dual.pace``): Articulation speaks only after new thinking.

- think_first: the first A call waits for a sentence end after ``first_think_tokens`` F
  tokens, and F stops at that token (A never sees a new half sentence); every later call
  while F thinks waits for ``pace_tokens`` more ending a sentence; without sentence ends the
  calls come at ``think_first_tokens``, then every ``pace_max_tokens``;
- A may say nothing while F thinks (it waits): the turn never ends while F thinks and ends
  through exactly one final context;
- F's cache holds only its own thinking (no request, no ``</think>``); A's forks carry the requests
  while F thinks (the first form before anything is said, the "go on" form after) and the
  final note after;
- F that closes before the first gate goes straight to the final; F cut at
  ``max_think_tokens`` gets the "cut off" note.

Scripted models only (one byte per token).

    python -m tests.dual_pace
"""

from __future__ import annotations

from tws.dual.pace import FINAL_NOTE, LIMIT_NOTE, MID_FIRST, MID_NEXT
from tws.dual.turn import DualTurn
from tests.dual_commit import TapeThinker
from tests.dual_stream import USER, config

TAPE = "答案是四十二。"
SENTENCE = "先想。"  # 9 bytes: a sentence end every 9 tokens


def run(think: str = SENTENCE * 60, **kw) -> tuple[DualTurn, TapeThinker]:
    adapter = TapeThinker(TAPE, think=think)
    cfg = config(opening="", first_segment="think_first", first_think_tokens=24, think_first_tokens=48,
                 pace_tokens=16, pace_max_tokens=32, **kw)
    turn = DualTurn(adapter, cfg, USER, think=True)
    for _ in range(5000):
        if turn.done:
            return turn, adapter
        if turn.can_speak():
            was_thinking = turn.thinking
            turn.step_answer()
            assert not (was_thinking and turn.done), turn.describe()
        if turn.thinking and not turn.done:
            turn.step_think()
    raise AssertionError("turn did not end")


def pacing(turn: DualTurn) -> list[tuple]:
    return [(c.kind, c.think_tokens, c.new_tokens, c.reason, c.text) for c in turn.calls]


def check_paced() -> dict:
    turn, adapter = run()
    think = [c for c in turn.calls if c.kind == "think"]
    finals = [c for c in turn.calls if c.kind == "final"]
    assert think[0].think_tokens == 27 and think[0].reason == "boundary", pacing(turn)  # not a 6-token step later
    assert all(c.think_tokens % 9 == 0 and c.new_tokens >= 16 and c.reason == "boundary" for c in think[1:]), \
        pacing(turn)
    assert think[0].text == TAPE and all(c.text == "" for c in think[1:]), pacing(turn)  # then it waits
    assert turn.final_contexts == 1 and finals and turn.ended_by == "turn_end" and turn.committed == TAPE, \
        turn.describe()
    assert finals[0].new_tokens == len(turn.think_ids) - think[-1].think_tokens and finals[0].reason == "final"
    own = turn.thinker.token_ids()
    seen = adapter.detokenize(own)
    assert adapter.special.think_close not in own and MID_FIRST not in seen and MID_NEXT not in seen, "F saw a request"
    assert MID_FIRST in think[0].context and all(MID_NEXT in c.context for c in think[1:]) \
        and FINAL_NOTE in finals[0].context, pacing(turn)
    unbroken, _ = run(think="先想" * 200)  # no sentence end: the caps decide
    calls = [(c.think_tokens, c.reason) for c in unbroken.calls if c.kind == "think"]
    assert calls[:3] == [(48, "cap"), (80, "cap"), (112, "cap")], calls
    english, _ = run(think="Think a bit more. " * 60)  # 18 bytes, an English full stop at 17
    assert english.calls[0].think_tokens == 35 and english.calls[0].reason == "boundary", pacing(english)
    decimal, _ = run(think="x is 3.14 then 2.5 and 7.25 " * 30)  # decimal points are not sentence ends
    assert decimal.calls[0].reason == "cap", pacing(decimal)
    return {"paced": pacing(turn)[:4], "caps": calls[:3], "english": pacing(english)[:1]}


def check_early_close_and_limit() -> dict:
    short, _ = run(think=SENTENCE * 2)  # 18 tokens, then it closes: before the first gate
    assert {c.kind for c in short.calls} == {"final"} and short.calls[0].reason == "final", pacing(short)
    assert short.committed == TAPE and short.final_contexts == 1, short.describe()
    cut, _ = run(max_think_tokens=40)
    finals = [c for c in cut.calls if c.kind == "final"]
    assert cut.closed_by == "limit" and finals[0].reason == "limit_final" and LIMIT_NOTE in finals[0].context, \
        pacing(cut)
    return {"early_close": pacing(short)[:1], "limit": pacing(cut)}


def main() -> None:
    out = {**check_paced(), **check_early_close_and_limit()}
    print("dual pace smoke: ok (scripted models)", out)


if __name__ == "__main__":
    main()
