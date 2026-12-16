"""One step of a running Articulation (A) call, with Formulation (F) alongside.

Modes (``DualConfig.joint``):

- ``serial``: A alone; F does not move during the call (used by engine-backed adapters);
- ``interleave``: one A token, then one F token, each its own batch-1 forward;
- ``batch``: one A token and one F token in one batch-2 forward (``extend_pair``).

Both tokens are chosen first, from each session's own logits: a turn end (A) or
``</think>`` (F) is never fed, and a stream that stops leaves the other one to a batch-1
step. A call keeps the kind, reason and cut rule it began with when F closes during it.
Cancellation is checked before and after every forward (``DualTurn._feed``, and inside
``extend_pair``); a cancelled step publishes nothing.
"""

from __future__ import annotations

from typing import Callable

from tws.model.adapter import TextPiece
from tws.runtime.session import Session

MODES = ("serial", "interleave", "batch")


def supports_batch(adapter) -> bool:
    return callable(getattr(adapter, "extend_pair", None))


def feed_pair(first: Session, first_id: int, second: Session, second_id: int, check: Callable[[], None]) -> None:
    """One token into each session in one batch-2 forward; both sessions' caches, logits and
    pieces move together, and only after the forward passed its checks."""
    first.logits, second.logits = first.adapter.extend_pair(first.cache, [first_id], second.cache, [second_id], check)
    first.pieces.append(TextPiece([first_id]))
    second.pieces.append(TextPiece([second_id]))


def tick(turn, mode: str) -> None:
    """Advance ``turn``'s running A call by one token (F too, unless ``serial``)."""
    call = turn.call
    answer = turn.choose_answer()
    with_f = mode != "serial" and turn.thinking
    thought = turn.choose_think() if with_f else None  # None: F stopped, closed_by set
    if answer is None:
        turn.end_answer()
    if mode == "batch" and answer is not None and thought is not None:
        feed_pair(call.session, answer, turn.thinker, thought, turn._check)
    else:
        if answer is not None:
            turn._feed(call.session, [answer])
        if thought is not None:
            turn._feed(turn.thinker, [thought])
    if answer is not None:
        turn.accept_answer(answer)
    if thought is not None:
        turn.accept_think(thought)
