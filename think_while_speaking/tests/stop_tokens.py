"""Stop matching smoke (CPU): runs with MockAdapter by default, or a real tokenizer via --tokenizer.

    python -m tests.stop_tokens [--tokenizer fishaudio/realtime1-mini-thinker]
"""

from __future__ import annotations

import argparse

from tws.model.mock import MockAdapter
from tws.model.stop import StopMatcher


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", default="")
    args = parser.parse_args(argv)
    if not args.tokenizer:
        mock = MockAdapter()
        sp = mock.special
        boundary = "。\n\n"
        ids = mock.tokenize("先想一想这个问题" + boundary + "然后回答")
        stop = StopMatcher(mock.detokenize, stop_ids=[sp.think_close, sp.im_end], patterns=[boundary])
        hits = [stop.feed(i) for i in ids]
        first = next(k for k, h in enumerate(hits) if h)
        assert mock.detokenize(ids[: first + 1]).endswith(boundary) and boundary not in mock.detokenize(ids[:first])
        stop.reset()
        assert stop.feed(mock.tokenize("好")[0]) is None
        assert stop.feed(sp.think_close).token_id == sp.think_close
        assert stop.feed(sp.im_end).token_id == sp.im_end
        print("stop tokens smoke: ok (mock tokenizer)", {"hit_at": first})
        return

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    decode = lambda ids: tok.decode(list(ids), skip_special_tokens=False)
    think_close, im_end = tok.convert_tokens_to_ids("</think>"), tok.convert_tokens_to_ids("<|im_end|>")
    assert tok.encode("</think>", add_special_tokens=False) == [think_close]

    boundary = "。\n\n"
    ids = tok.encode("先想一想这个问题" + boundary + "然后回答", add_special_tokens=False)
    stop = StopMatcher(decode, stop_ids=[think_close, im_end], patterns=[boundary])
    hits = [stop.feed(i) for i in ids]
    first = next(k for k, h in enumerate(hits) if h)
    assert decode(ids[: first + 1]).endswith(boundary) and boundary not in decode(ids[:first])
    pieces = [decode([i]) for i in ids]
    assert boundary not in pieces[first], "boundary should span more than one token here"

    stop.reset()
    assert stop.feed(tok.encode("好", add_special_tokens=False)[0]) is None
    assert stop.feed(think_close).token_id == think_close and stop.feed(im_end).token_id == im_end

    # Byte-level tokens: the decoder shows U+FFFD until the character is complete, then
    # replaces it, so the text does not just grow at the end.
    partial = {}
    for text, ids in (("。", [159, 222, 224]), ("⁇", [50382, 229])):
        assert decode(ids) == text, (text, decode(ids))
        stop = StopMatcher(decode, patterns=[text])
        hits = [stop.feed(i) for i in ids]
        assert all(h is None for h in hits[:-1]) and hits[-1].pattern == text, (text, hits)
        partial[text] = [decode(ids[: k + 1]) for k in range(len(ids))]
    print("stop tokens smoke: ok", {"pieces": pieces, "hit_at": first, "partial_utf8": partial})


if __name__ == "__main__":
    main()
