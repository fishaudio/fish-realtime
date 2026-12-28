"""Offline CPU self-test of the public benchmark runner's run configuration.

Covers, against a scripted loopback server:
1. the first-thought gate switch (``--pace``), the configuration record and its fingerprint;
2. the resume guard (another configuration's finished records are never mixed in);
3. generation budgets (``--max-tokens``, ``--max-continuation``);
4. the prefix-cache reset before each mode and the protection of server KV files on resume;
5. the tokenizer guard, shared vocabulary tables and the per-item clock;
6. the single-stream baseline's terminal-frame checks and spoken-text path.
"""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import tempfile
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import aiohttp

import bench.run_public_suite as runner
import bench.runconfig as runconfig
from bench.baseline import run_single_stream, spoken_text
from bench.datasets import load_public_suite
from bench.metrics import server_root
from bench.runconfig import build_mode_config, config_meta, load_tokenizer
from tws.dual.answer import vocab_of
from tws.model.chat_format import THINK_CLOSE_TAG, ByteText
from tws.model.openai_chat import OpenAIChatAdapter

META_FIELDS = (
    "pace", "first_think_tokens", "think_first_tokens", "pace_tokens", "pace_max_tokens", "max_think_tokens",
    "max_continuation_tokens", "max_tokens", "f_temperature", "a_temperature", "top_p", "seed", "thinker_model",
    "tokenizer", "server_parses", "system_prompt_sha256", "fingerprint",
)


def _frame(text: str = "", finish: str | None = None) -> dict:
    return {"choices": [{"index": 0, "delta": {"content": text} if text else {}, "finish_reason": finish}]}


class Scripted:
    """A loopback chat server: answers every request with the frames ``reply(body)`` returns
    (bytes are written as they are), and logs the order of chat and cache-reset requests."""

    def __init__(self, reply=None, reset=(200, '{"success": true}')) -> None:
        self.log: list[tuple[str, dict]] = []
        self.reply = reply or self._default
        self.reset = reset
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass

            def do_GET(self):
                n = sum(1 for kind, _ in outer.log if kind == "chat")
                body = (f"vllm:prefix_cache_hits_total {n * 10}\nvllm:prefix_cache_queries_total {n * 100}\n"
                        f"vllm:prompt_tokens_total {n * 100}\nvllm:generation_tokens_total {n}\n"
                        f"vllm:request_success_total {n}\n").encode()
                self.send_response(200 if self.path == "/metrics" else 404); self.end_headers()
                self.wfile.write(body if self.path == "/metrics" else b"")

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                if self.path.startswith("/reset_"):
                    outer.log.append((self.path.strip("/"), {}))
                    status, text = outer.reset if self.path == "/reset_prefix_cache" else (200, "")
                    self.send_response(status); self.end_headers(); self.wfile.write(text.encode())
                    return
                body = json.loads(raw)
                outer.log.append(("chat", body))
                self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
                for f in outer.reply(body):
                    self.wfile.write(f if isinstance(f, bytes) else b"data: " + json.dumps(f).encode() + b"\n\n")
                    self.wfile.flush()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/v1"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @staticmethod
    def _default(body: dict) -> list:
        if THINK_CLOSE_TAG in set(body.get("stop") or ()):
            return [{"choices": [{"index": 0, "delta": {"content": "Reasoning done." + THINK_CLOSE_TAG},
                                  "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]}, b"data: [DONE]\n\n"]
        return [_frame("Yes."), _frame(finish="stop"), b"data: [DONE]\n\n"]

    def chats(self) -> list[dict]:
        return [body for kind, body in self.log if kind == "chat"]

    def close(self) -> None:
        self.srv.shutdown(); self.srv.server_close()


def _manifest(root: Path, n: int = 2) -> Path:
    with wave.open(str(root / "a.wav"), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000); wf.writeframes(b"\x00\x00" * 1600)
    (root / "bba.jsonl").write_text("".join(json.dumps({
        "id": f"nav_{i}", "turns": [{"role": "user", "content": "", "audio_path": "a.wav"}],
        "metadata": {"category": "navigate", "reference": "yes"},
    }) + "\n" for i in range(n)), encoding="utf-8")
    path = root / "manifest.json"
    path.write_text(json.dumps({"groups": {"heavy_reasoning": [
        {"name": "big_bench_audio", "jsonl": str(root / "bba.jsonl"), "audio_base": str(root)}]}}), encoding="utf-8")
    return path


def _run(url: str, manifest: Path, out: Path, *extra: str) -> None:
    asyncio.run(runner.run_all(runner.parser().parse_args([
        "--thinker-url", url, "--tokenizer", "none", "--manifest", str(manifest), "--out", str(out),
        "--suites", "big_bench_audio", "--concurrency", "1", *extra])))


def _stops(fn) -> str:
    """The message ``fn`` exits with (it must exit)."""
    try:
        with contextlib.redirect_stderr(io.StringIO()):  # argparse prints its usage there
            fn()
    except SystemExit as exc:
        return str(exc)
    raise AssertionError("expected the run to stop")


def check_gate_and_fingerprint() -> dict:
    assert [server_root(u) for u in ("http://h:1/v1", "http://h:1/v1/", "http://h:1/v1/chat/completions", "http://h:1")] \
        == ["http://h:1"] * 4
    for pace, want in (("240/320", (240, 320)), ("120/160", (120, 160)), ("80/120", (80, 120))):
        cfg = build_mode_config("think_first", pace=pace)
        assert (cfg.first_think_tokens, cfg.policy.think_first_tokens) == want, pace
    assert runner.parser().parse_args(["--out", "x"]).pace == "240/320"
    assert _stops(lambda: runner.parser().parse_args(["--out", "x", "--pace", "100/200"])) == "2"
    assert build_mode_config("speak_first").policy.max_continuation_tokens == 8192  # no 512 cap
    assert build_mode_config("think_first", max_continuation_tokens=4096).policy.max_continuation_tokens == 4096

    def meta(mode: str, pace: str = "240/320", **kw) -> dict:
        return config_meta(mode, build_mode_config(mode, pace=pace, **kw), pace=pace, model="m",
                           tokenizer_kind="bytes", vocab_size=263, server_parses=False, max_tokens=8192)

    tf = meta("think_first")
    assert all(k in tf for k in META_FIELDS), [k for k in META_FIELDS if k not in tf]
    assert (tf["pace"], tf["first_think_tokens"], tf["think_first_tokens"]) == ("240/320", 240, 320)
    assert tf["fingerprint"] != meta("think_first", "120/160")["fingerprint"]
    assert tf["fingerprint"] != meta("think_first", max_continuation_tokens=4096)["fingerprint"]
    assert tf["fingerprint"] != meta("think_first", system_prompt="Keep it short.")["fingerprint"]
    assert tf["fingerprint"] == meta("think_first")["fingerprint"]
    # a single-stream baseline does not depend on the gate: one fingerprint whatever the pace
    assert meta("native")["fingerprint"] == meta("native", "120/160")["fingerprint"]
    assert meta("native")["pace"] is None and meta("native")["max_tokens"] == 8192
    return {"gate_and_fingerprint": "ok"}


def check_runner_loopback() -> dict:
    runconfig.RESET_RETRY_S = 0.0
    srv = Scripted()
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td); manifest, out = _manifest(root), root / "runs"
            _run(srv.url, manifest, out, "--modes", "no_think,think_first", "--pace", "120/160", "--max-tokens", "777")
            kinds = [kind for kind, _ in srv.log]
            assert kinds.count("reset_prefix_cache") == 2, kinds  # once before each mode
            assert kinds[0] == "reset_prefix_cache" and "chat" not in kinds[:kinds.index("reset_prefix_cache") + 1]
            second = [i for i, k in enumerate(kinds) if k == "reset_prefix_cache"][1]
            single = [b for b in srv.chats() if not b.get("continue_final_message") and THINK_CLOSE_TAG not in (b.get("stop") or ())]
            assert single and all(b["max_tokens"] == 777 for b in single), [b.get("max_tokens") for b in single]
            assert all("stop" not in b or THINK_CLOSE_TAG not in b["stop"] for _, b in srv.log[:second] if b), "modes interleaved"
            rec = json.loads((out / "big_bench_audio" / "think_first" / "nav_0.json").read_text())
            meta = rec["config_meta"]
            assert rec["status"] == "done" and rec["spoken"] == "Yes.", rec
            assert (meta["pace"], meta["first_think_tokens"], meta["think_first_tokens"]) == ("120/160", 120, 160)
            assert meta["prefix_cache_reset"] == "ok" and meta["media_cache_reset"] == "ok" and meta["tokenizer"] == "bytes"
            assert meta["max_continuation_tokens"] == 8192 and len(meta["fingerprint"]) == 16

            # resume guard: another gate must not be mixed into this directory
            sent = len(srv.log)
            msg = _stops(lambda: _run(srv.url, manifest, out, "--modes", "think_first", "--pace", "240/320"))
            assert "another configuration" in msg and len(srv.log) == sent, (msg, srv.log[sent:])
            _run(srv.url, manifest, out, "--modes", "think_first", "--pace", "240/320", "--overwrite")
            rec = json.loads((out / "big_bench_audio" / "think_first" / "nav_0.json").read_text())
            assert rec["config_meta"]["pace"] == "240/320"

            # a configuration that cannot run stops before the first request: a suite the manifest
            # does not hold, a single-stream budget that is not positive
            sent = len(srv.log)
            msg = _stops(lambda: _run(srv.url, manifest, root / "absent", "--modes", "no_think", "--suites", "big_bench_audio,audiomc"))
            assert "audiomc" in msg and "manifest" in msg and len(srv.log) == sent, (msg, srv.log[sent:])
            for bad in ("0", "-5"):
                msg = _stops(lambda: _run(srv.url, manifest, root / "budget", "--modes", "no_think", "--max-tokens", bad))
                assert "--max-tokens" in msg and len(srv.log) == sent, (msg, srv.log[sent:])

            # the guard covers what other shards and other suites left in the directory
            shards = root / "shards"
            _run(srv.url, manifest, shards, "--modes", "think_first", "--pace", "240/320", "--shard", "0/2")
            assert sorted(p.name for p in (shards / "big_bench_audio" / "think_first").iterdir()) == ["nav_0.json"]
            sent = len(srv.log)
            msg = _stops(lambda: _run(srv.url, manifest, shards, "--modes", "think_first", "--pace", "120/160",
                                      "--shard", "1/2"))
            assert "another configuration" in msg and len(srv.log) == sent, (msg, srv.log[sent:])
            _run(srv.url, manifest, shards, "--modes", "think_first", "--pace", "240/320", "--shard", "1/2")
            same = json.loads((shards / "big_bench_audio" / "think_first" / "nav_1.json").read_text())["config_meta"]
            other = shards / "another_suite" / "think_first"
            other.mkdir(parents=True)
            (other / "x.json").write_text(json.dumps({"status": "done", "config_meta": {"fingerprint": "0" * 16}}))
            assert "another configuration" in _stops(lambda: runconfig.check_resume(shards, "think_first", same["fingerprint"]))
            for body in ("[]", "null", "{", json.dumps({"status": "error", "config_meta": {"fingerprint": "f"}}),
                         json.dumps({"status": "done", "config_meta": same})):  # none of these is a foreign finished record
                (other / "x.json").write_text(body)
                runconfig.check_resume(shards, "think_first", same["fingerprint"])
                assert runner._done(other / "x.json") == body.startswith('{"status": "done"'), body  # and only the last is finished
            (other / "x.json").write_text(json.dumps({"status": "done", "config_meta": "old"}))  # finished, no fingerprint
            assert "another configuration" in _stops(lambda: runconfig.check_resume(shards, "think_first", same["fingerprint"]))

            # server KV counters of a full run survive a resume that runs nothing, or only a part
            kv_file = out / "server_kv_metrics_think_first_shard0.json"
            kept = kv_file.read_text()
            assert json.loads(kept)["items_run"] == 2 and json.loads(kept)["fingerprint"] == rec["config_meta"]["fingerprint"]
            _run(srv.url, manifest, out, "--modes", "think_first")
            assert kv_file.read_text() == kept
            (out / "big_bench_audio" / "think_first" / "nav_1.json").unlink()
            _run(srv.url, manifest, out, "--modes", "think_first")
            assert kv_file.read_text() == kept and (out / "big_bench_audio" / "think_first" / "nav_1.json").is_file()

            # --no-cache-reset sends no reset and says so
            before = sum(1 for k, _ in srv.log if k.startswith("reset_"))
            _run(srv.url, manifest, root / "runs2", "--modes", "no_think", "--no-cache-reset")
            assert sum(1 for k, _ in srv.log if k.startswith("reset_")) == before
            rec = json.loads((root / "runs2" / "big_bench_audio" / "no_think" / "nav_0.json").read_text())
            assert rec["config_meta"]["prefix_cache_reset"] == "skipped" and rec["ended_by"] == "stop"

            # a reset that fails is recorded, and stops the run when it is required
            for reset in ((200, '{"success": false}'), (500, ""), (404, "")):
                bad = Scripted(reset=reset)
                try:
                    msg = _stops(lambda: _run(bad.url, manifest, root / f"bad{reset[0]}{len(reset[1])}",
                                              "--modes", "no_think", "--require-cache-reset"))
                    assert "prefix cache reset" in msg and not bad.chats(), (reset, msg)
                    _run(bad.url, manifest, root / f"soft{reset[0]}{len(reset[1])}", "--modes", "no_think")
                    rec = json.loads((root / f"soft{reset[0]}{len(reset[1])}" / "big_bench_audio" / "no_think" / "nav_0.json").read_text())
                    assert rec["config_meta"]["prefix_cache_reset"] == "failed", rec["config_meta"]
                finally:
                    bad.close()
            msg = _stops(lambda: _run("http://127.0.0.1:9/v1", manifest, root / "down", "--modes", "no_think",
                                      "--require-cache-reset"))
            assert "prefix cache reset" in msg
            return {"runner_loopback": "ok", "requests": len(srv.log)}
    finally:
        srv.close()


def check_tokenizer_and_clock() -> dict:
    assert isinstance(load_tokenizer("m", "none")[0], ByteText) and load_tokenizer("m", "none")[1] == "bytes"
    msg = _stops(lambda: load_tokenizer("m", "/no/such/tokenizer/dir"))
    assert "counted in bytes" in msg and "--tokenizer none" in msg, msg
    real = runconfig.CheckpointText
    runconfig.CheckpointText = lambda ref: ByteText()  # a checkpoint tokenizer that loads
    try:
        assert load_tokenizer("m")[1] == "checkpoint"
    finally:
        runconfig.CheckpointText = real

    text = ByteText()
    first, second = (OpenAIChatAdapter("http://127.0.0.1:9/v1", text=text) for _ in range(2))
    try:
        assert vocab_of(first) is vocab_of(second) is vocab_of(text)  # one table per tokenizer
    finally:
        first.close(); second.close()

    srv, real_vocab = Scripted(), runner.vocab_of
    try:
        with tempfile.TemporaryDirectory() as td:
            item = load_public_suite(_manifest(Path(td), 1))[0]
            cfg = build_mode_config("think_first")

            def slow_setup(adapter):
                time.sleep(0.5)  # client start-up work: it must stay outside the item's clock
                return real_vocab(adapter)

            runner.vocab_of = slow_setup
            began = time.monotonic()
            rec = runner.run_tws_item(srv.url, "m", "", item, "think_first", cfg, server_parses=False,
                                      cfg_meta={}, text_tok=text)
            outer = time.monotonic() - began
            assert rec["status"] == "done" and outer - rec["wall_s"] >= 0.5, (outer, rec["wall_s"])
            return {"tokenizer_and_clock": "ok"}
    finally:
        runner.vocab_of = real_vocab
        srv.close()


def check_baseline_stream() -> dict:
    text = ByteText()
    assert spoken_text("Yes.<|im_end|>", 48, text) == "Yes."
    assert spoken_text("<think>The **answer** is `7`.", 48, text) == "The answer is 7."
    scripts = {
        "ok": [_frame("The **answer** is 7.<|im_end|>"), _frame(finish="stop"),
               {"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 3}}, b"data: [DONE]\n\n"],
        "length": [_frame("Half an ans"), _frame(finish="length"), b"data: [DONE]\n\n"],
        "no_line_end": [_frame("Yes."), b"data: " + json.dumps(_frame(finish="stop")).encode()],
        "native": [_frame("Count the items." + THINK_CLOSE_TAG + "Seven."), _frame(finish="stop")],
        "parsed": [{"choices": [{"index": 0, "delta": {"reasoning_content": "Count the "}}]},
                   {"choices": [{"index": 0, "delta": {"reasoning_content": "items."}}]},
                   _frame("Seven"), _frame("."), _frame(finish="stop")],
        "think_cut": [_frame("Counting and counting"), _frame(finish="length")],
        "error": [_frame("Par"), {"error": {"message": "engine died", "code": 500}}],
        "abort": [_frame("Par"), _frame(finish="abort")],
        "cut": [_frame("Partial text")],
        "done_only": [_frame("Partial text"), b"data: [DONE]\n\n"],
    }
    srv = Scripted(reply=lambda body: scripts[body["messages"][0]["content"]])

    async def one(name: str, mode: str = "no_think") -> dict:
        with tempfile.TemporaryDirectory() as td:
            item = load_public_suite(_manifest(Path(td), 1))[0]
            cfg = build_mode_config(mode, system_prompt=name)  # the system prompt picks the script
            async with aiohttp.ClientSession() as http:
                return await run_single_stream(http, srv.url + "/chat/completions", {}, "m", item, mode, cfg,
                                               server_parses=False, cfg_meta={}, text_tok=text, max_tokens=321)

    try:
        ok = asyncio.run(one("ok"))
        assert (ok["status"], ok["ended_by"], ok["spoken"]) == ("done", "stop", "The answer is 7."), ok
        assert srv.chats()[-1]["max_tokens"] == 321 and ok["kv_usage"]["total_cached_tokens"] is None
        cut = asyncio.run(one("length"))
        assert (cut["ended_by"], cut["spoken"]) == ("length", "Half an ans"), cut
        assert asyncio.run(one("no_line_end"))["ended_by"] == "stop"
        native = asyncio.run(one("native", "native"))
        assert (native["spoken"], native["think_text"], native["closed_by"]) == ("Seven.", "Count the items.", "model")
        parsed = asyncio.run(one("parsed", "native"))  # reasoning parsed by the server, though not announced
        assert (parsed["spoken"], parsed["think_text"], parsed["closed_by"]) == ("Seven.", "Count the items.", "model"), parsed
        assert parsed["think_closed_s"] is not None and parsed["first_play_s"] >= parsed["think_closed_s"], parsed
        thinking = asyncio.run(one("think_cut", "native"))
        assert (thinking["spoken"], thinking["closed_by"], thinking["ended_by"]) == ("", "limit", "length"), thinking
        for name, want in (("error", "engine died"), ("abort", "aborted"), ("cut", "terminal frame"),
                           ("done_only", "terminal frame")):
            try:
                asyncio.run(one(name))
            except RuntimeError as exc:
                assert want in str(exc), (name, exc)
            else:
                raise AssertionError(f"{name}: a broken stream must not be a finished reply")
        return {"baseline_stream": "ok"}
    finally:
        srv.close()


def main() -> None:
    out = {
        **check_gate_and_fingerprint(),
        **check_runner_loopback(),
        **check_tokenizer_and_clock(),
        **check_baseline_stream(),
    }
    print("bench_runner smoke: ok", out)


if __name__ == "__main__":
    main()
