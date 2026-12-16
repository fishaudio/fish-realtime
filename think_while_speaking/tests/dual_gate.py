"""Smoke: the content gate (``content_gate``: calls made while F thinks are held and spoken
only if a check passes).

- The real gate on the mock model: its check never answers "是", so every call made while F
  thinks is dropped; nothing of them is sent, and the final continuation says the whole answer.
- The gate replaced by "always pass": the calls made while F thinks speak as without the gate.
"""

from __future__ import annotations

from tws.dual.turn import DualTurn
from tests.dual_joint import PausingTape
from tests.dual_stream import USER, config

TAPE = "红色。蓝色。绿色。"


def run(gate=None) -> tuple[DualTurn, list[str]]:
    turn = DualTurn(PausingTape(TAPE, set()), config(opening="", first_segment="think_first", first_think_tokens=1,
                    think_first_tokens=1, min_segment_tokens=1, content_gate=True), USER, think=True)
    if gate is not None:
        turn._gate = gate
    sent = []
    while not turn.done:
        if turn.can_speak():
            sent.append(turn.step_answer())
        elif turn.thinking:
            turn.step_think()
    return turn, sent


def check_reject() -> dict:
    turn, sent = run()
    think = [c for c in turn.calls if c.kind == "think"]
    assert think and all(c.gate in ("reject", "empty") and not c.text for c in think), think
    rejected = [c.candidate for c in think if c.gate == "reject"]
    assert rejected, "no call was checked"
    assert turn.committed == TAPE and "".join(sent) == TAPE, (turn.committed, sent)
    assert all(c.kind == "final" for c in turn.calls if c.text), [(c.kind, c.text) for c in turn.calls]
    return {"rejected": rejected, "final": [c.text for c in turn.calls if c.kind == "final" and c.text]}


def check_pass() -> dict:
    def always(call):
        call.gate = "pass"
        return True

    turn, sent = run(always)
    spoken = [c.text for c in turn.calls if c.kind == "think" and c.text]
    assert spoken and turn.committed == TAPE and "".join(sent) == TAPE, (spoken, turn.committed, sent)
    return {"think_spoken": spoken}


def main() -> None:
    print({**check_reject(), **check_pass()})
    print("dual_gate ok")


if __name__ == "__main__":
    main()
