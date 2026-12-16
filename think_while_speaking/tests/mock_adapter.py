"""Smoke check of the adapter contract on the mock model (CPU, a few seconds).

Run from the repo root: python -m tests.mock_adapter
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from tws.model import AudioPiece, StopMatcher, TextPiece, decode_tokens
from tws.model.mock import MockAdapter
from tws.runtime.session import Session


def split_decode_keeps_boundary(m: MockAdapter) -> str:
    """A stop string spanning two tokens fires the same in one call or across two calls."""
    base = Session(m)
    base.feed_text("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n")
    probe = base.clone().decode(2)
    boundary = m.detokenize(probe.ids)
    assert len(probe.ids) == 2 and boundary not in m.detokenize(probe.ids[:1])
    whole = base.clone().decode(2, stop=StopMatcher(m.detokenize, patterns=[boundary]))
    split, stop = base.clone(), StopMatcher(m.detokenize, patterns=[boundary])
    first, second = split.decode(1, stop=stop), split.decode(1, stop=stop)
    assert first.stop is None and second.stop == whole.stop and whole.stop.pattern == boundary
    return boundary


def main() -> None:
    torch.manual_seed(0)
    m = MockAdapter()
    sp = m.special

    # Tokenizer: special strings map to single ids and round-trip.
    text = "<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n<think>\n"
    ids = m.tokenize(text)
    assert m.detokenize(ids) == text
    assert ids[0] == sp.im_start and ids[-2] == sp.think_open

    # Audio arrives in 320 ms chunks; committed patches are never revised.
    stream = m.audio_stream()
    wave = torch.cat([0.01 * torch.randn(16000), 0.8 * torch.randn(8000)])
    chunk = int(0.32 * stream.sample_rate)
    patches = [stream.push(wave[i : i + chunk]) for i in range(0, wave.numel(), chunk)]
    patches.append(stream.flush())
    committed = torch.cat(patches)
    assert committed.shape[0] == -(-wave.numel() // stream.frame)
    quiet = m.audio_stream().push(wave[:16000])
    assert torch.equal(committed[: quiet.shape[0]], quiet), "later loud audio changed committed patches"

    # Incremental prefill and decode match a single full forward.
    prefix = m.tokenize("<|im_start|>user\n<|audio_start|>")
    suffix = m.tokenize("<|audio_end|><|im_end|>\n<|im_start|>assistant\n")
    pieces = [TextPiece(prefix), AudioPiece(committed), TextPiece(suffix)]
    cache = m.new_cache()
    m.extend(cache, pieces[:1])
    for p in patches:
        if p.shape[0]:
            m.extend(cache, [AudioPiece(p)])
    logits = m.extend(cache, pieces[2:])
    full = m.full_logits(pieces)
    assert cache.length == full.shape[0]
    assert torch.allclose(logits, full[-1], atol=1e-5)

    # A copied cache continues independently of its source.
    fork = m.copy_cache(cache)
    state_before = cache.state.clone()
    m.extend(fork, [TextPiece(m.tokenize("<think>\nabc"))])
    assert m.cache_length(cache) == full.shape[0] and torch.equal(cache.state, state_before)

    # Stop matching: id markers at once, multi-token boundaries only when complete.
    nl = m.tokenize("\n")[0]
    stop = StopMatcher(m.detokenize, stop_ids=[sp.think_close, sp.im_end], patterns=["\n\n", "。"])
    assert stop.feed(nl) is None and stop.feed(nl).pattern == "\n\n"
    stop.reset()
    period = m.tokenize("。")
    assert len(period) == 3 and stop.feed(period[0]) is None and stop.feed(period[1]) is None
    assert stop.feed(period[2]).pattern == "。"
    assert stop.feed(sp.think_close).token_id == sp.think_close

    # Greedy decoding keeps the cache in sync and never emits banned ids.
    stop.reset()
    out = decode_tokens(m, cache, logits, max_new_tokens=16, stop=stop, banned_ids=[sp.im_end])
    assert sp.im_end not in out.ids
    replay = m.full_logits(pieces + [TextPiece(out.ids)])
    assert torch.allclose(out.logits, replay[-1], atol=1e-5)

    # New control tokens go to spare rows and survive save/reload.
    new = m.register_tokens(["<|say|>", "<|idle|>"], init_from=["。"])
    assert all(m.first_spare <= i < m.vocab_size for i in new.values())
    assert m.register_tokens(["<|say|>"]) == {"<|say|>": new["<|say|>"]}
    assert torch.allclose(m.embed[new["<|say|>"]], m.embed[period].mean(0))
    assert m.tokenize("a<|say|>b") == [ord("a"), new["<|say|>"], ord("b")]
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "mock.pt")
        m.save(path)
        reloaded = MockAdapter.load(path)
    assert reloaded.token_to_id == m.token_to_id
    assert torch.equal(reloaded.full_logits(pieces), m.full_logits(pieces))

    boundary = split_decode_keeps_boundary(m)
    print("mock adapter smoke: ok", {"patches": committed.shape[0], "decoded": len(out.ids), "split_boundary": boundary})


if __name__ == "__main__":
    main()
