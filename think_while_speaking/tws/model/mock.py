"""Tiny deterministic stand-in for the Realtime1-Mini adapter, for developing without a GPU.

Byte-level tokenizer that knows the same special-token strings as Realtime1-Mini, and a recurrent
decoder whose cache is a hidden state: like Gated DeltaNet it can be copied but not
truncated. Results obtained with it never count as evidence about the real model.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from typing import Sequence

import torch

from tws.model.adapter import (
    AudioPiece,
    AudioStream,
    ModelAdapter,
    Piece,
    SpecialTokens,
    TextPiece,
)
from tws.model.tokens import allocate_spare_ids, init_rows

SPECIAL_NAMES = (
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<|audio_start|>",
    "<|audio_pad|>",
    "<|audio_end|>",
)


@dataclass
class MockCache:
    state: torch.Tensor
    length: int = 0


class MockAudioStream(AudioStream):
    """One patch per ``frame`` samples; a patch is committed once its frame is complete."""

    sample_rate = 16000

    def __init__(self, proj: torch.Tensor, frame: int = 1280) -> None:
        self.proj = proj
        self.frame = frame
        self.buffer = torch.zeros(0)

    @property
    def patches_per_second(self) -> float:
        return self.sample_rate / self.frame

    def _patches(self, frames: torch.Tensor) -> torch.Tensor:
        feats = torch.stack(
            [frames.mean(1), frames.std(1), frames.abs().amax(1), frames.pow(2).mean(1).sqrt()], 1
        )
        return torch.tanh(feats @ self.proj)

    def push(self, waveform: torch.Tensor) -> torch.Tensor:
        self.buffer = torch.cat([self.buffer, waveform.float().flatten()])
        n = self.buffer.numel() // self.frame
        frames = self.buffer[: n * self.frame].view(n, self.frame)
        self.buffer = self.buffer[n * self.frame :]
        return self._patches(frames)

    def flush(self) -> torch.Tensor:
        if self.buffer.numel() == 0:
            return self._patches(torch.zeros(0, self.frame))
        tail = torch.nn.functional.pad(self.buffer, (0, self.frame - self.buffer.numel()))
        self.buffer = torch.zeros(0)
        return self._patches(tail.view(1, self.frame))


class MockAdapter(ModelAdapter):
    def __init__(self, hidden_size: int = 32, spare_rows: int = 8, seed: int = 0) -> None:
        g = torch.Generator().manual_seed(seed)
        self.token_to_id = {name: 256 + i for i, name in enumerate(SPECIAL_NAMES)}
        self.first_spare = 256 + len(SPECIAL_NAMES)
        self.vocab_size = self.first_spare + spare_rows
        self.hidden_size = hidden_size
        self.embed = torch.randn(self.vocab_size, hidden_size, generator=g) * 0.5
        self.lm_head = torch.randn(self.vocab_size, hidden_size, generator=g) * 0.5
        self.w_rec = torch.randn(hidden_size, hidden_size, generator=g) / hidden_size**0.5
        self.audio_proj = torch.randn(4, hidden_size, generator=g)
        t = self.token_to_id
        self.special = SpecialTokens(
            im_start=t["<|im_start|>"],
            im_end=t["<|im_end|>"],
            think_open=t["<think>"],
            think_close=t["</think>"],
            audio_start=t["<|audio_start|>"],
            audio_pad=t["<|audio_pad|>"],
            audio_end=t["<|audio_end|>"],
        )
        self._rebuild_pattern()

    def _rebuild_pattern(self) -> None:
        names = sorted(self.token_to_id, key=len, reverse=True)
        self._split = re.compile("(" + "|".join(re.escape(n) for n in names) + ")")
        self.id_to_token = {i: n for n, i in self.token_to_id.items()}

    def tokenize(self, text: str) -> list[int]:
        ids: list[int] = []
        for part in self._split.split(text):
            if part in self.token_to_id:
                ids.append(self.token_to_id[part])
            elif part:
                ids.extend(part.encode("utf-8"))
        return ids

    def detokenize(self, ids: Sequence[int]) -> str:
        out: list[str] = []
        raw = bytearray()
        for i in ids:
            if i < 256:
                raw.append(i)
                continue
            out.append(raw.decode("utf-8", errors="ignore"))
            raw = bytearray()
            out.append(self.id_to_token.get(i, ""))
        out.append(raw.decode("utf-8", errors="ignore"))
        return "".join(out)

    def new_cache(self) -> MockCache:
        return MockCache(state=torch.zeros(self.hidden_size))

    def copy_cache(self, cache: MockCache) -> MockCache:
        return copy.deepcopy(cache)

    def cache_length(self, cache: MockCache) -> int:
        return cache.length

    def _embed(self, pieces: Sequence[Piece]) -> torch.Tensor:
        parts = []
        for piece in pieces:
            if isinstance(piece, TextPiece):
                parts.append(self.embed[piece.ids])
            elif isinstance(piece, AudioPiece):
                parts.append(piece.embeds.float())
        return torch.cat(parts) if parts else torch.zeros(0, self.hidden_size)

    def _run(self, state: torch.Tensor, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outs = []
        for row in x:
            state = torch.tanh(state @ self.w_rec + row)
            outs.append(state)
        return torch.stack(outs) @ self.lm_head.T, state

    def extend(self, cache: MockCache, pieces: Sequence[Piece]) -> torch.Tensor:
        x = self._embed(pieces)
        logits, cache.state = self._run(cache.state, x)
        cache.length += x.shape[0]
        return logits[-1]

    def extend_pair(self, first, first_ids: Sequence[int], second, second_ids: Sequence[int],
                    check) -> tuple[torch.Tensor, torch.Tensor]:
        """Test stand-in for a batched forward: two ``extend`` calls with the same checks
        around them (and between them) as the real batch-2 forward."""
        check()
        a = self.extend(first, [TextPiece(list(first_ids))])
        check()
        b = self.extend(second, [TextPiece(list(second_ids))])
        check()
        return a, b

    def full_logits(self, pieces: Sequence[Piece]) -> torch.Tensor:
        logits, _ = self._run(torch.zeros(self.hidden_size), self._embed(pieces))
        return logits

    def audio_stream(self) -> MockAudioStream:
        return MockAudioStream(self.audio_proj)

    def register_tokens(
        self, names: Sequence[str], init_from: Sequence[str] | None = None
    ) -> dict[str, int]:
        ids, new = allocate_spare_ids(self.token_to_id, names, self.first_spare, self.vocab_size)
        new_ids = [ids[n] for n in new]
        src = [i for s in (init_from or ()) for i in self.tokenize(s)]
        init_rows(self.embed, new_ids, src)
        init_rows(self.lm_head, new_ids, src)
        self.token_to_id.update({n: ids[n] for n in new})
        self._rebuild_pattern()
        return ids

    def save(self, path: str) -> None:
        torch.save(
            {
                "hidden_size": self.hidden_size,
                "spare_rows": self.vocab_size - self.first_spare,
                "token_to_id": self.token_to_id,
                "embed": self.embed,
                "lm_head": self.lm_head,
                "w_rec": self.w_rec,
                "audio_proj": self.audio_proj,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "MockAdapter":
        blob = torch.load(path)
        adapter = cls(hidden_size=blob["hidden_size"], spare_rows=blob["spare_rows"])
        for key in ("embed", "lm_head", "w_rec", "audio_proj"):
            setattr(adapter, key, blob[key])
        adapter.token_to_id = dict(blob["token_to_id"])
        adapter._rebuild_pattern()
        return adapter
