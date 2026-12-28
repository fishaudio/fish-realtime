"""Streamed chat text is counted in the tokenizer's tokens of the whole text (CPU, no download).

A chat server does not cut its SSE deltas at token boundaries (``' Need thi'`` then ``'nk step'``), so tokenizing
each delta on its own hands the engine more ids than the model produced, and every token threshold fires early.

1. ``CheckpointText.split_stable`` on text cut at arbitrary places gives the ids of the whole text; ``ByteText``
   has nothing to keep back.
2. ``ChatStream`` over a loopback server that cuts inside tokens: thinking in raw and in server-parsed form,
   answer text, a length cut that continues in a second request, and a blocked tool call all hand out ids that
   decode to the server's text, with the whole-text count.

    python -m tests.chat_tokens
"""

from __future__ import annotations

import json, random, tempfile, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tws.model.chat_format import SPECIAL_NAMES, THINK_CLOSE_TAG, ByteText, CheckpointText
from tws.model.openai_chat import OpenAIChatAdapter
from tws.model.tools import normalize_openai_tools
from tws.runtime.loop import Turn

WORDS = ("We", "Ġneed", "Ġthink", "Ġstep", "Ġby", "Ġcareful", "Ġstatements", "Ġpuzzle", "Ġtruth", "Ġtells",
         "Ġargument", "Ġinvalid", "Ġvalid", "ĠThe", "Ġis", "Ġthe", "Ġanswer", "Ġcheck", "Ġthat", "ĠLet", "Ġme")
THOUGHT = ("We need think step by step. Need be careful.\nThe statements: Alice tells the truth, so the puzzle "
           "is unbelievably easy; 12 + 30 = 42.\n\nThe argument is invalid")
ANSWER = "The argument is invalid, and the answer is the truth."
MIXED = "先想清楚，再回答。The answer is 42 😀 think thinking thinks"
F_PROMPT = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
A_PROMPT = F_PROMPT + "\n</think>\n\n"
TOOLS = normalize_openai_tools([{"type": "function", "name": "lookup_order", "description": "Look up an order",
                                 "parameters": {"type": "object", "properties": {"order_id": {"type": "integer"}}}}])


def bpe_checkpoint(folder: str) -> CheckpointText:
    """A byte-level BPE in which every listed word, and each beginning of it, is one token."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    vocab = {c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}
    merges = []
    for word in WORDS:
        piece = word[0]
        for ch in word[1:]:
            if piece + ch not in vocab:
                merges.append((piece, ch))
                vocab[piece + ch] = len(vocab)
            piece += ch
    tok = Tokenizer(models.BPE(vocab=vocab, merges=merges))
    tok.pre_tokenizer, tok.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    tok.add_special_tokens(list(SPECIAL_NAMES))
    PreTrainedTokenizerFast(tokenizer_object=tok, additional_special_tokens=list(SPECIAL_NAMES),
                            clean_up_tokenization_spaces=False).save_pretrained(folder)
    return CheckpointText(folder)


def cut(text: str, rng: random.Random, longest: int = 9) -> list[str]:
    pieces, i = [], 0
    while i < len(text):
        n = rng.randint(1, longest)
        pieces.append(text[i:i + n])
        i += n
    return pieces


def check_split(ckpt: CheckpointText) -> dict:
    rng, per_piece, true = random.Random(11), 0, 0
    for text in (THOUGHT, ANSWER, MIXED):
        whole = ckpt.tokenize(text)
        assert ckpt.detokenize(whole) == text
        for _ in range(60):
            pieces, ids, rest = cut(text, rng), [], ""
            for piece in pieces:
                new, rest = ckpt.split_stable(rest + piece)
                ids += new
            ids += ckpt.tokenize(rest) if rest else []
            assert ids == whole, (pieces, ckpt.detokenize(ids))
            per_piece += sum(len(ckpt.tokenize(p)) for p in pieces)
            true += len(whole)
    assert per_piece > 1.2 * true, (per_piece, true)  # what tokenizing each piece alone would count
    assert ckpt.split_stable("") == ([], "")
    plain = ByteText()
    assert plain.split_stable("héllo <think>") == (plain.tokenize("héllo <think>"), "")
    return {"split_cases": 180, "per_piece_over_count": round(per_piece / true, 3)}


class Scripted:
    """Loopback ``/v1/chat/completions``: request ``n`` streams ``scripts[n]`` (a list of SSE frames)."""

    def __init__(self, scripts: list[list[dict]]) -> None:
        self.requests: list[dict] = []
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                frames = scripts[min(len(outer.requests), len(scripts) - 1)]
                outer.requests.append(body)
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                try:
                    for frame in frames:
                        self.wfile.write(b"data: " + json.dumps(frame).encode() + b"\n\n"); self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                except OSError:
                    pass  # the reader stops at the end of the thought or at a blocked call

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"

    def close(self) -> None:
        self.srv.shutdown(); self.srv.server_close()


def frames(pieces: list[str], key: str = "content", finish: str | None = "stop", stop_reason: str | None = None) -> list[dict]:
    out = [{"choices": [{"index": 0, "delta": {key: p}}]} for p in pieces]
    if finish:
        out.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish, "stop_reason": stop_reason}]})
    return out


def run(text_tok, scripts: list[list[dict]], prompt: str, server_parses: bool = False, tools=()) -> tuple[list[int], object, Scripted]:
    """Read one reply to its end the way a turn does (accept each token); returns its ids, the session, the server."""
    srv = Scripted(scripts)
    ad = OpenAIChatAdapter(srv.url, text=text_tok, server_parses=server_parses)
    try:
        sess = ad.new_session()
        if tools:
            sess.configure_tools(tools, [Turn("user", text="hi")], has_system=False)
        sess.feed_text(prompt)
        ids: list[int] = []
        while True:
            tok = sess.choose(0.0)
            if tok == ad.special.im_end:
                return ids, sess, srv
            ids.append(tok)
            if tok == ad.special.think_close:
                return ids, sess, srv
            sess.feed_ids([tok])
    finally:
        ad.close(); srv.close()


def check_streams(ckpt: CheckpointText) -> dict:
    rng = random.Random(5)
    close = [ckpt.special.think_close]

    def same(scripts, prompt, text, tail=(), **kw) -> None:
        """The ids are the whole text's ids (plus ``tail``), and a byte tokenizer reads the same text."""
        ids, _, _ = run(ckpt, scripts, prompt, **kw)
        assert ids == ckpt.tokenize(text) + list(tail), (ckpt.detokenize(ids), text)
        plain = ByteText()
        ref, _, _ = run(plain, scripts, prompt, **kw)
        assert plain.detokenize(ref) == text + (THINK_CLOSE_TAG if tail else ""), plain.detokenize(ref)

    for _ in range(6):
        pieces = cut(THOUGHT, rng)
        # raw thinking: the closing tag arrives cut in two, after text that ends inside a word
        same([frames(pieces + ["</th", "ink>"], stop_reason=THINK_CLOSE_TAG)], F_PROMPT, THOUGHT, tail=close)
        # a parsing server: reasoning deltas, then the answer's first content delta closes the thought
        for key in ("reasoning_content", "reasoning"):
            same([frames(pieces, key=key, finish=None) + frames(["The"])], F_PROMPT, THOUGHT, tail=close, server_parses=True)
        same([frames(pieces, key="reasoning_content")], F_PROMPT, THOUGHT, tail=close, server_parses=True)
        # answer text, ended by a terminal frame and by an inline end tag
        same([frames(cut(ANSWER, rng))], A_PROMPT, ANSWER)
        same([frames(cut(ANSWER, rng) + ["<|im_", "end|>"], finish=None)], A_PROMPT, ANSWER)
        same([frames(cut(MIXED, rng))], A_PROMPT, MIXED)

    # a length cut inside a word: all text so far is handed out, and the second request continues from it
    head, rest = ANSWER[:22], ANSWER[22:]
    assert not head.endswith(" ") and not rest.startswith(" ")
    ids, _, srv = run(ckpt, [frames(cut(head, rng), finish="length"), frames(cut(rest, rng))], A_PROMPT)
    assert ckpt.detokenize(ids) == ANSWER and len(srv.requests) == 2
    assert srv.requests[1]["messages"][-1]["content"].endswith(head), srv.requests[1]["messages"][-1]

    # a tool call while tools are blocked: the words before it are all there, nothing after
    said = "Let me check that."
    call = "<tool_call>\n<function=lookup_order>\n<parameter=order_id>42</parameter>\n</function>\n</tool_call>"
    for _ in range(6):
        ids, sess, _ = run(ckpt, [frames(cut(said + call, rng))], A_PROMPT, tools=TOOLS)
        assert ids == ckpt.tokenize(said) and sess.tool_blocked, ckpt.detokenize(ids)
    blocked = frames(cut(said, rng), finish=None) + [{"choices": [{"index": 0, "delta": {"tool_calls": [
        {"index": 0, "id": "c1", "function": {"name": "lookup_order", "arguments": "{}"}}]}}]}]
    ids, sess, _ = run(ckpt, [blocked], A_PROMPT, tools=TOOLS, server_parses=True)
    assert ids == ckpt.tokenize(said) and sess.tool_blocked, ckpt.detokenize(ids)
    return {"stream_cases": "ok"}


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:
        ckpt = bpe_checkpoint(folder)
        out = {**check_split(ckpt), **check_streams(ckpt)}
    print("TEST_OK", json.dumps(out))


if __name__ == "__main__":
    main()
