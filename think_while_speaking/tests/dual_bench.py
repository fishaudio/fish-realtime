"""Offline CPU self-test for Suite v2 alignment, bilingual prompts, and the public benchmark harness.

Covers:
1. Split ``f_temperature`` / ``a_temperature`` / ``top_p`` / ``seed`` in ``DualConfig`` & ``build_mode_config``;
2. Bilingual control prompts (``zh`` default + ``en`` explicit/auto-detected) across opener,
   mid-thought, and final calls, plus verifying split F/A temperatures on HTTP requests;
3. End-to-end loopback run of ``bench.run_public_suite`` + ``bench.score_public_suite`` across
   ``no_think``, ``native``, ``think_first``, ``speak_first`` (deterministic scoring, strict MMAR
   isolation, ``client_kv_usage`` <1024 / >=1024 bucketing, token counting, Prometheus KV deltas).
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import threading
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from bench.datasets import load_public_suite
from bench.metrics import count_tokens
from bench.run_public_suite import build_mode_config, parser as run_parser, run_all
from bench.score_public_suite import (
    extract_bba_answer, extract_openbookqa_choice, mmar_string_match, score_suite,
)
from tws.dual.config import ENGINE, load_dual
from tws.dual.pace import (
    FINAL_NOTE_EN, MID_FIRST_EN, MID_NEXT_EN, MID_NO_META_EN, MID_RULES_EN, OPEN_NOTE_EN, OPEN_THINK_GUARD_EN,
    SPOKEN_STYLE_EN, detect_lang,
)
from tws.dual.turn import DualTurn
from tws.model.chat_format import THINK_CLOSE_TAG, build_chat_payload
from tws.model.openai_chat import OpenAIChatAdapter
from tws.runtime.loop import Turn
from tests.dual_stream import USER, ScriptedThinker


def _write_tiny_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 1600)


def check_sampling_and_mode_configs() -> dict:
    cfg = build_mode_config("think_first", temperature_f=0.6, temperature_a=0.3, top_p=0.95, seed=42)
    assert (cfg.f_temp(), cfg.a_temp(), cfg.top_p, cfg.seed) == (0.6, 0.3, 0.95, 42)
    assert cfg.policy.first_segment == "think_first" and (cfg.first_think_tokens, cfg.policy.think_first_tokens) == (240, 320)
    assert build_mode_config("speak_first").policy.first_segment == "speak_first"
    assert build_mode_config("no_think").think_mode == "never"
    try:
        build_mode_config("unsupported_mode")
        raise AssertionError("unsupported_mode must raise ValueError")
    except ValueError:
        pass
    ad = OpenAIChatAdapter("http://127.0.0.1:9/v1", text=ScriptedThinker(), top_p=0.95, seed=42, stream_usage=True)
    try:
        s = ad.new_session()
        s.feed_text("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n")
        payload, is_think = build_chat_payload(ad, s.ids, s.audio, cfg.f_temp(), 64, top_p=0.95, seed=42, stream_usage=True)
        assert is_think and payload["temperature"] == 0.6 and payload["top_p"] == 0.95 and payload["seed"] == 42
        assert payload["stream_options"] == {"include_usage": True}
    finally:
        ad.close()

    assert detect_lang("en", "解一道题。") == "en"
    assert detect_lang(None, "解一道题。", "English thought") == "zh"
    assert detect_lang(None, "Solve this puzzle.") == "en"
    assert detect_lang(None, "", "Step one check the audio.") == "en"
    assert detect_lang(None, "", "") == "zh"
    assert count_tokens("你好世界 hello world") == 6
    return {"sampling_and_mode_configs": "ok"}


def check_english_prompts_and_split_sampling() -> dict:
    seen_temps: list[tuple[bool, float]] = []
    seen_prompts: list[str] = []

    def on_post(body: dict) -> list[dict]:
        is_think = THINK_CLOSE_TAG in set(body.get("stop") or ())
        seen_temps.append((is_think, float(body.get("temperature", 0.0))))
        if is_think:
            return [{"choices": [{"index": 0, "delta": {"content": "Step one is settled. " * 6 + THINK_CLOSE_TAG},
                                  "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]}]
        last = body["messages"][-1]["content"]
        seen_prompts.append(last)
        if OPEN_THINK_GUARD_EN in last:
            assert body["messages"][-2]["content"] == OPEN_NOTE_EN
            assert SPOKEN_STYLE_EN in last
            return [{"choices": [{"index": 0, "delta": {"content": "Let me think through that."}, "finish_reason": "stop"}]}]
        if MID_FIRST_EN in last or MID_NEXT_EN in last:
            return [{"choices": [{"index": 0, "delta": {"content": "First step is clear."}, "finish_reason": "stop"}]}]
        assert FINAL_NOTE_EN in last and SPOKEN_STYLE_EN in last, last
        return [{"choices": [{"index": 0, "delta": {"content": "The answer is yes."}, "finish_reason": "stop"}]}]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            for obj in on_post(body):
                self.wfile.write(b"data: " + json.dumps(obj).encode() + b"\n\n"); self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    ad = OpenAIChatAdapter(f"http://127.0.0.1:{srv.server_address[1]}/v1", text=ScriptedThinker())
    try:
        cfg = load_dual(**{**ENGINE, "first_segment": "speak_first", "f_temperature": 0.6, "a_temperature": 0.3,
                           "first_think_tokens": 20, "think_first_tokens": 40, "pace_tokens": 80, "pace_max_tokens": 120})
        turn = DualTurn(ad, cfg, [Turn("user", text="Solve this question.")], think=True, language="en")
        for _ in range(500):
            if turn.done:
                break
            if turn.can_speak():
                turn.step_answer()
            elif turn.thinking:
                turn.step_think()
        assert turn.done and "The answer is yes." in turn.committed, (turn.describe(), turn.committed)
        assert any(OPEN_THINK_GUARD_EN in p for p in seen_prompts), seen_prompts
        assert any(MID_NEXT_EN in p for p in seen_prompts), seen_prompts
        assert any(FINAL_NOTE_EN in p for p in seen_prompts), seen_prompts
        # Also verify think_first emits MID_FIRST_EN when nothing has been spoken yet
        tf_cfg = load_dual(**{**ENGINE, "first_segment": "think_first", "first_think_tokens": 20, "think_first_tokens": 40})
        tf_turn = DualTurn(ad, tf_cfg, [Turn("user", text="Solve this question.")], think=True, language="en")
        for _ in range(500):
            if tf_turn.done:
                break
            if tf_turn.can_speak():
                tf_turn.step_answer()
            elif tf_turn.thinking:
                tf_turn.step_think()
        assert any(MID_FIRST_EN in p for p in seen_prompts), seen_prompts
        assert any(is_t and t == 0.6 for is_t, t in seen_temps), seen_temps
        assert any((not is_t) and t == 0.3 for is_t, t in seen_temps), seen_temps
        # Chinese default preserved for existing Chinese callers
        zh_turn = DualTurn(ad, cfg, USER, think=True)
        assert zh_turn._prompt_lang() == "zh"
        return {"english_prompts_and_split_sampling": "ok"}
    finally:
        ad.close(); srv.shutdown(); srv.server_close()


def check_mid_notes_en() -> dict:
    """What an English mid-thought note has to keep: a note that tells the model to stop or pause gets spoken as
    a refusal ("I can't continue this reasoning"), and the final continuation then ends on that sentence."""
    for note in (MID_FIRST_EN, MID_NEXT_EN):
        assert note.startswith("(") and note.endswith(")"), note  # in parentheses: closed without the style suffix
        assert MID_RULES_EN in note and MID_NO_META_EN in note, note
        low = note.lower()
        assert "pause" not in low and "stop" not in low, note
        assert "reply with nothing" in low and "the user cannot see it" in low, note
    assert "never say that you cannot continue" in MID_NO_META_EN
    return {"mid_notes_en": "ok"}


def check_public_bench_loopback() -> dict:
    assert extract_bba_answer("navigate", "Yes, you return to the starting point.") == "yes"
    assert extract_bba_answer("object_counting", "The answer is twelve.") == "12"
    assert extract_openbookqa_choice("The answer is B.", "A. cat\nB. dog") == "B"
    assert mmar_string_match("Parrot", "It sounds like a parrot.", ["Owl", "Parrot", "Robot"])

    req_counter = [0]
    saw_en_control = [False]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if self.path == "/metrics":
                n = req_counter[0]
                txt = (
                    f"vllm:prefix_cache_hits_total {n * 600}\n"
                    f"vllm:prefix_cache_queries_total {n * 1000}\n"
                    f"vllm:prompt_tokens_total {n * 1000}\n"
                    f"vllm:generation_tokens_total {n * 40}\n"
                    f"vllm:num_preemptions_total 0\n"
                    f"vllm:request_success_total {n}\n"
                ).encode()
                self.send_response(200); self.send_header("Content-Type", "text/plain"); self.end_headers()
                self.wfile.write(txt)
                return
            self.send_response(404); self.end_headers()

        def do_POST(self):
            req_counter[0] += 1
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            is_think = THINK_CLOSE_TAG in set(body.get("stop") or ())
            en_think = bool((body.get("chat_template_kwargs") or {}).get("enable_thinking", False))
            self.send_response(200); self.send_header("Content-Type", "text/event-stream"); self.end_headers()
            if is_think:
                frames = [{"choices": [{"index": 0, "delta": {"content": "Reasoning done." + THINK_CLOSE_TAG},
                                        "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]}]
            elif en_think and not body.get("continue_final_message"):
                frames = [{"choices": [{"index": 0, "delta": {"content": "Step one two." + THINK_CLOSE_TAG + "Yes. Answer: A. Parrot."},
                                        "finish_reason": "stop"}]}]
            else:
                last = body["messages"][-1]["content"]
                if isinstance(last, str) and (OPEN_THINK_GUARD_EN in last or FINAL_NOTE_EN in last):
                    saw_en_control[0] = True
                txt = "Let me check." if (isinstance(last, str) and OPEN_THINK_GUARD_EN in last) else "Yes. Answer: A. Parrot."
                frames = [{"choices": [{"index": 0, "delta": {"content": txt}, "finish_reason": "stop"}]}]
            # Alternate <1024 and >=1024 prompt token buckets to test client_kv_usage bucketing
            pt = 500 if (req_counter[0] % 2 == 1) else 1200
            ct = 0 if pt < 1024 else 960
            frames.append({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": 12,
                                                    "prompt_tokens_details": {"cached_tokens": ct}}})
            for f in frames:
                self.wfile.write(b"data: " + json.dumps(f).encode() + b"\n\n"); self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _write_tiny_wav(root / "a.wav")
            (root / "bba.jsonl").write_text(json.dumps({
                "id": "nav_0", "turns": [{"role": "user", "content": "", "audio_path": "a.wav"}],
                "metadata": {"category": "navigate", "reference": "yes"},
            }) + "\n", encoding="utf-8")
            (root / "obqa.jsonl").write_text(json.dumps({
                "id": "vb_openbookqa_0", "audio_path": "a.wav",
                "prompt": "Pick:\nA. marsh\nB. desert", "reference": "A",
            }) + "\n", encoding="utf-8")
            (root / "mmar.jsonl").write_text(json.dumps({
                "id": "mm_0", "audio_path": "a.wav", "question": "Sound?",
                "choices": ["Owl", "Parrot"], "answer": "Parrot",
            }) + "\n", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"groups": {
                "heavy_reasoning": [
                    {"name": "big_bench_audio", "jsonl": str(root / "bba.jsonl"), "audio_base": str(root)},
                    {"name": "mmar", "jsonl": str(root / "mmar.jsonl"), "audio_base": str(root)},
                ],
                "fast_direct_qa": [
                    {"name": "voicebench_openbookqa", "jsonl": str(root / "obqa.jsonl"), "audio_base": str(root)},
                ],
            }}), encoding="utf-8")
            assert len(load_public_suite(manifest)) == 3
            runs_dir = root / "runs"
            args = run_parser().parse_args([
                "--thinker-url", f"http://127.0.0.1:{srv.server_address[1]}/v1",
                "--tokenizer", "none", "--manifest", str(manifest), "--out", str(runs_dir),
                "--suites", "big_bench_audio,voicebench_openbookqa,mmar",
                "--modes", "no_think,native,think_first,speak_first", "--concurrency", "2", "--no-cache-reset",
            ])
            asyncio.run(run_all(args))
            assert saw_en_control[0], "expected English control prompts on item.lang='en'"
            summary = asyncio.run(score_suite(
                manifest, runs_dir, ["big_bench_audio", "voicebench_openbookqa", "mmar"],
                ["no_think", "native", "think_first", "speak_first"],
            ))
            for mode in ("no_think", "native", "think_first", "speak_first"):
                md = summary["modes"][mode]
                assert md["speech_interactive_system"]["n_done"] == 2, (mode, md["speech_interactive_system"])
                assert md["speech_interactive_system"]["ctrl_leaks_total"] == 0
                assert md["speech_interactive_system"]["errors_total"] == 0
                assert md["mmar_acoustic_preservation"]["n_done"] == 1
                assert md["mmar_acoustic_preservation"]["det_acc_pct"] == 100.0
                assert md["suites"]["big_bench_audio"]["det_acc_pct"] == 100.0
                assert md["suites"]["voicebench_openbookqa"]["det_acc_pct"] == 100.0
                assert md["server_kv"]["prefix_cache_hit_rate_pct"] == 60.0
                ckv = md.get("client_kv_usage")
                assert ckv is not None and ckv["items_with_kv_usage"] == 3, (mode, ckv)
                assert "prompt_lt_1024" in ckv and "prompt_ge_1024" in ckv, ckv
            return {"public_bench_loopback": "ok", "modes": len(summary["modes"])}
    finally:
        srv.shutdown(); srv.server_close()


def main() -> None:
    out = {
        **check_sampling_and_mode_configs(),
        **check_english_prompts_and_split_sampling(),
        **check_mid_notes_en(),
        **check_public_bench_loopback(),
    }
    print("dual_bench smoke: ok", out)


if __name__ == "__main__":
    main()
