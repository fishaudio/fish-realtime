"""Hand-written decoding loop (the reference runtime disables ``generate``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch

from tws.model.adapter import ModelAdapter, TextPiece
from tws.model.stop import StopHit, StopMatcher


@dataclass
class DecodeResult:
    ids: list[int]
    stop: StopHit | None
    logits: torch.Tensor  # logits after the last emitted token (already in the cache)


def decode_tokens(
    adapter: ModelAdapter,
    cache: Any,
    logits: torch.Tensor,
    max_new_tokens: int,
    stop: StopMatcher | None = None,
    banned_ids: Iterable[int] = (),
    temperature: float = 0.0,
    generator: torch.Generator | None = None,
) -> DecodeResult:
    """Extend ``cache`` from ``logits`` (the next-token logits it currently ends on).

    ``temperature == 0`` is greedy; otherwise tokens are sampled from the tempered softmax.

    Every emitted token, including the one that triggers a stop, is written into the
    cache, so the cache always matches ``ids``. ``banned_ids`` are masked at every step
    (e.g. the turn-end token while private thinking is still running).
    """
    banned = sorted(set(banned_ids))
    ids: list[int] = []
    hit: StopHit | None = None
    for _ in range(max_new_tokens):
        step = logits.float().clone()
        if banned:
            step[banned] = float("-inf")
        if temperature > 0:
            probs = torch.softmax(step / temperature, dim=-1)
            token = int(torch.multinomial(probs, 1, generator=generator))
        else:
            token = int(step.argmax())
        ids.append(token)
        logits = adapter.extend(cache, [TextPiece([token])])
        if stop is not None:
            hit = stop.feed(token)
            if hit is not None:
                break
    return DecodeResult(ids=ids, stop=hit, logits=logits)
