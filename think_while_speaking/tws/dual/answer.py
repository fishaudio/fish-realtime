"""The answer's commit path: model token bytes to the text that is spoken, kept and fed back.

One turn's answer passes, in this order:

1. raw token bytes (read through the byte-level alphabet, never a lossy decode) into a
   strict incremental UTF-8 state: bytes of an unfinished character stay pending, and
   invalid bytes are dropped;
2. spoken math (``MathSpeech``), which holds a LaTeX span until it closes and reads
   formulas and arithmetic out as words;
3. the spoken-text processor (``SpokenText``), which may hold text after an emphasis opener;
4. the control filter: every registered token of the live vocabulary spelled out as text is
   removed, and a suffix that may still become one is held until it cannot;
5. ``WordSpace``: the marks spoken math put around an English formula's words become a
   space where they meet a word, or nothing.

What leaves the filter is committed: it goes to TTS and the ledger, and later contexts
contain it. Everything not committed (filter suffix, processor tail, pending bytes) is fed
back to the model only through ``context_ids``: text is tokenized with any registered
token string encoded as plain bytes, and pending bytes are fed as single-byte tokens, so
nothing uncommitted can turn into a control token.
"""

from __future__ import annotations

import codecs
import copy
import re
from functools import lru_cache
from typing import Sequence

from tws.dual.mathspeech import SPACE, MathSpeech, WordSpace
from tws.dual.spoken import SpokenText


def _bytes_to_unicode() -> dict[int, str]:
    """The byte-level BPE alphabet (GPT-2 / Qwen): every byte has a printable stand-in."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


def control_vocab(source) -> dict[str, int]:
    """Every registered (added) token of an adapter's or tokenizer's live vocabulary."""
    tokenizer = getattr(source, "tokenizer", source)
    if hasattr(tokenizer, "get_added_vocab"):
        return dict(tokenizer.get_added_vocab())
    return dict(getattr(source, "token_to_id", {}))  # the mock adapter, a byte-level tokenizer


class Vocab:
    """Byte view of an adapter's vocabulary: token bytes, single-byte ids, registered tokens."""

    def __init__(self, adapter) -> None:
        self.adapter = adapter
        self.controls = control_vocab(adapter)
        tokenizer = getattr(adapter, "tokenizer", None)
        if tokenizer is None:  # mock: ids below 256 are bytes, everything else is registered
            self.table: list[bytes | None] = [bytes([i]) for i in range(256)]
            self.byte_ids = list(range(256))
        else:
            alphabet = _bytes_to_unicode()
            decode = {c: b for b, c in alphabet.items()}
            added = set(self.controls)
            self.table = [None if t in added else bytes(decode[c] for c in t)
                          for t in tokenizer.convert_ids_to_tokens(list(range(len(tokenizer))))]
            self.byte_ids = [tokenizer.convert_tokens_to_ids(alphabet[b]) for b in range(256)]
        self.pattern = control_pattern(tuple(self.controls))
        # every id that is not speech: registered tokens and rows without a token
        vsize = getattr(adapter, "vocab_size", len(self.table))
        self.non_speech = [i for i in range(vsize) if i >= len(self.table) or self.table[i] is None]

    def token_bytes(self, ids: Sequence[int]) -> bytes:
        out = [self.table[i] if i < len(self.table) else None for i in ids]
        if any(b is None for b in out):
            raise ValueError(f"not a speech token: {[i for i, b in zip(ids, out) if b is None]}")
        return b"".join(out)

    def bytes_to_ids(self, data: bytes) -> list[int]:
        return [self.byte_ids[b] for b in data]

    def safe_ids(self, text: str) -> list[int]:
        """Tokenize ``text``; a registered token spelled in it is fed as plain bytes."""
        ids: list[int] = []
        for k, part in enumerate(self.pattern.split(text) if self.controls else [text]):
            if part:
                ids += self.bytes_to_ids(part.encode()) if k % 2 else self.adapter.tokenize(part)
        return ids


@lru_cache(maxsize=8)
def _vocab(source) -> Vocab:
    return Vocab(source)


def vocab_of(adapter) -> Vocab:
    """The byte view of ``adapter``'s vocabulary. Adapters built on one tokenizer object
    (``adapter.text``) share one view: its tables cover the whole vocabulary and are built once."""
    return _vocab(getattr(adapter, "text", None) or adapter)


@lru_cache(maxsize=8)
def control_pattern(controls: tuple[str, ...]) -> re.Pattern:
    names = sorted(controls, key=len, reverse=True) or ["(?!)"]
    return re.compile("(" + "|".join(re.escape(n) for n in names) + ")")


@lru_cache(maxsize=8)
def control_prefixes(controls: tuple[str, ...]) -> frozenset[str]:
    return frozenset(c[:k] for c in controls for k in range(1, len(c)))


class ControlFilter:
    """Removes registered token strings from a text stream.

    Characters are appended one at a time, and a registered token completed at the end of
    the pending text is removed at once; so a token removed inside another lets the outer
    one complete, and be removed, too. Pending text stays held while it may still take
    part in such a removal: while it splits into a stack of unfinished registered tokens
    (each piece a proper prefix of one), the outer pieces waiting for the inner ones. Text
    before that can never be removed, so it is released. Feeding a text whole or in pieces
    gives the same result. Spoken math's ``SPACE`` marks are not part of the spelled text:
    a spelling with marks inside is removed with them (``<|im_\\(end\\)|>``).
    """

    def __init__(self, controls: Sequence[str]) -> None:
        key = tuple(sorted(controls))
        self.controls, self.prefixes = frozenset(key), control_prefixes(key)
        self.lengths = sorted({len(c) for c in key}, reverse=True)
        self.longest = self.lengths[0] if key else 0
        self.held = ""

    def copy(self) -> "ControlFilter":
        twin = object.__new__(ControlFilter)
        twin.__dict__.update(self.__dict__)
        return twin

    def push(self, text: str) -> str:
        if not self.controls:
            return text
        s, at = self.held, [i for i, c in enumerate(self.held) if c != SPACE]  # where the characters are
        for ch in text:
            s += ch
            if ch == SPACE:
                continue
            at.append(len(s) - 1)
            for n in self.lengths:
                if len(at) >= n and "".join(s[i] for i in at[-n:]) in self.controls:
                    s, at = s[:at[-n]], at[:-n]
                    break
        start = self._pending_start("".join(s[i] for i in at))
        cut = at[start] if start < len(at) else len(s)
        self.held = s[cut:]
        return s[:cut]

    def _pending_start(self, s: str) -> int:
        """Start of the longest suffix that splits into proper prefixes of registered tokens."""
        n, start, misses = len(s), len(s), 0
        ok = {n: True}
        for i in range(n - 1, -1, -1):
            ok[i] = any(ok[j] and s[i:j] in self.prefixes for j in range(i + 1, min(n, i + self.longest - 1) + 1))
            if ok[i]:
                start, misses = i, 0
            else:
                misses += 1
                if misses >= self.longest - 1:  # no piece can reach back over this gap
                    break
        return start

    def finish(self) -> str:
        """The stream ended: held text can no longer complete a registered token."""
        text, self.held = self.held, ""
        return text


class AnswerText:
    """One turn's answer stream (see the module docstring)."""

    def __init__(self, controls: Sequence[str], hold_chars: int, vocab: Vocab | None = None,
                 *, spoken_v2: bool = True) -> None:
        self._controls, self._hold_chars, self._spoken_v2 = tuple(controls), hold_chars, spoken_v2
        self.vocab = vocab
        self.utf8 = codecs.getincrementaldecoder("utf-8")(errors="ignore")
        self.math = MathSpeech(drop=control_pattern(tuple(sorted(controls))) if controls else None)
        self.spoken = SpokenText(hold_chars, spoken_v2=spoken_v2)
        self.filter = ControlFilter(controls)
        self.space = WordSpace()
        self.committed = ""

    def copy(self) -> "AnswerText":
        """An independent copy of the stream's state (the vocabulary is shared)."""
        twin = object.__new__(AnswerText)
        twin._controls, twin._hold_chars, twin._spoken_v2 = self._controls, self._hold_chars, self._spoken_v2
        twin.vocab, twin.committed = self.vocab, self.committed
        twin.utf8 = codecs.getincrementaldecoder("utf-8")(errors="ignore")
        twin.utf8.setstate(self.utf8.getstate())
        twin.math, twin.spoken, twin.filter = copy.deepcopy(self.math), copy.deepcopy(self.spoken), self.filter.copy()
        twin.space = copy.deepcopy(self.space)
        return twin

    @property
    def pending(self) -> bytes:
        """Bytes of an unfinished character."""
        return self.utf8.getstate()[0]

    @property
    def uncommitted(self) -> str:
        """Text received but not committed: the filter's suffix, then the processors' tails (a
        ``SPACE`` mark is no text)."""
        return (self.filter.held + self.spoken.tail).replace(SPACE, "") + self.math.tail

    @property
    def settled(self) -> bool:
        return not self.uncommitted and not self.pending

    def visible_bytes(self, start: int = 0) -> bytes:
        """What a model continuing this answer has written after ``committed[:start]``."""
        return (self.committed[start:] + self.uncommitted).encode() + self.pending

    def context_ids(self, start: int = 0) -> list[int]:
        """Token ids that re-create ``visible_bytes(start)`` safely (see the module docstring)."""
        return self.vocab.safe_ids(self.committed[start:] + self.uncommitted) + self.vocab.bytes_to_ids(self.pending)

    def preview(self, data: bytes) -> str:
        """The committed text if the answer ended right after the raw bytes ``data``; the
        stream's own state is left untouched."""
        utf8 = codecs.getincrementaldecoder("utf-8")(errors="ignore")
        utf8.setstate(self.utf8.getstate())
        math, spoken, control = copy.deepcopy(self.math), copy.deepcopy(self.spoken), self.filter.copy()
        space = copy.deepcopy(self.space)
        text = utf8.decode(data, final=True)
        text = math.push(text) + math.finish()
        return self.committed + space.push(
            control.push(spoken.push(text) + spoken.finish(drop_unclosed_double=self._spoken_v2)) + control.finish()
        )

    def push_ids(self, ids: Sequence[int]) -> str:
        return self._push(self.utf8.decode(self.vocab.token_bytes(ids)))

    def push_text(self, text: str) -> str:
        """Text from outside the model (the opening, a hook); unfinished model bytes are dropped."""
        self.utf8.reset()
        return self._push(text)

    def finish(self, *, drop_unclosed_double: bool | None = None) -> str:
        """The answer ended: unfinished bytes are dropped, held text is released."""
        drop = self._spoken_v2 if drop_unclosed_double is None else drop_unclosed_double
        text = self.utf8.decode(b"", final=True)
        text = self.math.push(text) + self.math.finish()
        delta = self.space.push(
            self.filter.push(self.spoken.push(text) + self.spoken.finish(drop_unclosed_double=drop))
            + self.filter.finish()
        )
        self.space.finish()
        self.committed += delta
        return delta

    def seal(self) -> str:
        """End a part of the answer that later text must not join (the opening): like
        ``finish``, but a held suffix that could still become a registered token is dropped,
        not committed, so nothing after it can complete one."""
        text = self.utf8.decode(b"", final=True)
        text = self.math.push(text) + self.math.finish()
        delta = self.space.push(self.filter.push(self.spoken.push(text) + self.spoken.finish(drop_unclosed_double=self._spoken_v2)))
        self.filter.held = ""
        self.space.finish()
        self.committed += delta
        return delta

    def _push(self, text: str) -> str:
        delta = self.space.push(self.filter.push(self.spoken.push(self.math.push(text))))
        self.committed += delta
        return delta
