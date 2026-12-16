"""Register new control tokens on spare vocabulary rows without resizing the model.

The model checkpoint has ``vocab_size`` rows in its embedding and output head but only
uses ids below ``first_spare``; new tokens take the lowest free rows in between, so
existing ids and tensor shapes never change.
"""

from __future__ import annotations

from typing import Mapping, Sequence

import torch


def allocate_spare_ids(
    existing: Mapping[str, int],
    names: Sequence[str],
    first_spare: int,
    vocab_size: int,
) -> tuple[dict[str, int], list[str]]:
    """Map every name to an id; names not in ``existing`` take the lowest free spare rows.

    Returns (ids for all ``names``, the names that were newly allocated).
    """
    taken = {i for i in existing.values() if i >= first_spare}
    free = (i for i in range(first_spare, vocab_size) if i not in taken)
    ids: dict[str, int] = {}
    new: list[str] = []
    for name in names:
        if name in existing:
            ids[name] = existing[name]
            continue
        if name in ids:
            continue
        spare = next(free, None)
        if spare is None:
            raise ValueError(f"no spare vocabulary rows left for {name!r}")
        ids[name] = spare
        new.append(name)
    return ids, new


@torch.no_grad()
def init_rows(weight: torch.Tensor, new_ids: Sequence[int], src_ids: Sequence[int]) -> None:
    """Set rows ``new_ids`` of an embedding or output matrix to the mean of rows ``src_ids``."""
    if not new_ids or not src_ids:
        return
    mean = weight[list(src_ids)].float().mean(0, keepdim=True)
    weight[list(new_ids)] = mean.to(weight.dtype)
