"""Regression suite for MPS v2/A2 dynamic speak_first, Stage A+ boundaries, and vLLM-Omni fixes.

Covers:
1. Closed-think ``enable_thinking=False`` & MPS v2 opener trailing user + ``OPEN_THINK_GUARD`` payload;
2. ``server_parses=True`` empty-reasoning immediate ``content`` / ``delta.tool_calls`` + ``length`` tool guard;
3. Stage A+ 3-state punctuation boundaries (``3.14``, ``3,000``, ``12:30``, URLs, ``1.``, ``Dr.``,
   ``e.g.``, ``etc.``, ellipses, quote/bracket/Markdown balance, closing trail absorption);
4. Opener soft-cap + grace-window + A2 ``no_boundary`` guard (0 bytes to TTS on unpunctuated stubs);
5. One-shot ``final_rescue`` over ``OpenAIChatAdapter`` (text, structured ``delta.tool_calls``, raw ``<tool_call>``);
6. Opener ``tool_suppressed`` guard (raw & structured), ``PIVOT_DRIFT``, and expanded ``simple_turns``.

    python -m tests.dual_speak_first
"""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from tws.dual.boundary import (
    completes_boundary, find_opener_clause_end, find_opener_sentence_end, last_mark,
)
from tws.dual.config import ENGINE, load_dual
from tws.dual.pace import (
    FINAL_NOTE_AFTER_OPENER, MID_NEXT, OPEN_NOTE, OPEN_THINK_GUARD, PIVOT_DRIFT,
)
from tws.dual.turn import DualTurn, wants_thinking
from tws.model.chat_format import THINK_CLOSE_TAG, build_chat_payload
from tws.model.chat_stream import ChatStream
from tws.model.openai_chat import OpenAIChatAdapter
from tws.runtime.loop import Turn
from tests.dual_commit import TapeThinker
from tests.dual_stream import USER, ScriptedThinker
from tests.dual_tools import TOOLS_CHAT


def _start_sse_server(handler_fn):
    reqs: list[dict] = []

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            reqs.append(body)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            for obj in handler_fn(body, len(reqs)):
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1", reqs


def check_closed_think_payload_and_opener_format() -> dict:
    ad = OpenAIChatAdapter("http://127.0.0.1:9/v1", text=ScriptedThinker())
    try:
        for role_note in ("final", "opener"):
            s = ad.new_session()
            if role_note == "opener":
                s.feed_text(f"<|im_start|>user\nhi<|im_end|>\n<|im_start|>user\n{OPEN_NOTE}<|im_end|>\n"
                            f"<|im_start|>assistant\n<think>\n{OPEN_THINK_GUARD}\n</think>\n\n")
            else:
                s.feed_text("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nstep\n</think>\n\nhello")
            payload, is_think = build_chat_payload(ad, s.ids, s.audio, 0.0, 64)
            assert not is_think, role_note
            assert payload["add_generation_prompt"] is False and payload["continue_final_message"] is True
            assert payload["chat_template_kwargs"] == {"enable_thinking": False}, payload
            if role_note == "opener":
                assert payload["messages"][-2] == {"role": "user", "content": OPEN_NOTE}
                assert OPEN_THINK_GUARD in payload["messages"][-1]["content"]
        return {"payload_enable_thinking_false": "ok"}
    finally:
        ad.close()


def check_server_parses_empty_reasoning_and_length_tool() -> dict:
    def on_req(body, idx):
        in_think = THINK_CLOSE_TAG in set(body.get("stop") or ())
        if in_think:
            if idx == 1:
                # Empty reasoning: immediate content with zero delta.reasoning
                return [{"choices": [{"index": 0, "delta": {"content": "Direct answer."}, "finish_reason": "stop"}]}]
            # Empty reasoning: immediate structured tool_calls
            return [{"choices": [{"index": 0, "delta": {"tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "lookup_order", "arguments": '{"order_id":1}'}}
            ]}, "finish_reason": "tool_calls"}]}]
        # Answer truncated by length mid-tool-call
        return [{"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "cut_1", "function": {"name": "lookup_order", "arguments": '{"order_id":'}}
        ]}, "finish_reason": "length"}]}]

    srv, url, _ = _start_sse_server(on_req)
    ad = OpenAIChatAdapter(url, text=ScriptedThinker(), server_parses=True)
    try:
        for _ in range(2):
            s = ad.new_session()
            s.feed_text("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n")
            tok = s.choose(0.0)
            assert tok == ad.special.think_close, f"expected immediate think_close on empty reasoning, got {tok}"
            s.close()
        # Length-truncated structured tool_calls must NOT finalize malformed ToolCall on ChatStream
        st = ChatStream(ad, ad.tokenize("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"),
                        [], 0.0, max_new_tokens=8, tools=TOOLS_CHAT, server_parses=True, allow_tools=True)
        assert st.get(0, lambda: None) is None and st.length_cut and st.tool_calls == (), (st.length_cut, st.tool_calls)
        return {"empty_reasoning_and_length_tool": "ok"}
    finally:
        ad.close()
        srv.shutdown()
        srv.server_close()


def check_stage_a_plus_boundaries() -> dict:
    # segment_mark_positions / last_mark protections
    assert last_mark("3.14") == 0
    assert last_mark("3,000") == 0
    assert last_mark("12:30") == 0
    assert last_mark("http://example.com") == 0
    assert last_mark("https://example.") == 0  # cross-chunk URL dot
    assert last_mark("com", before="https://example.") == 0
    assert last_mark("http:") == 0  # cross-chunk URL scheme colon
    assert last_mark("1.") == 0
    assert last_mark("Dr.") == 0 and last_mark("Mr.") == 0
    assert last_mark('他说“可以。”然后') == len('他说“可以。”')  # absorbs closing quote
    assert last_mark("Meeting at 12:30, then leave.") == len("Meeting at 12:30, then leave.")

    # completes_boundary cross-token lookahead on time colon
    tok = ScriptedThinker()
    assert not completes_boundary(tok.detokenize, tok.tokenize("12:"))
    assert not completes_boundary(tok.detokenize, tok.tokenize("12:3"))
    assert completes_boundary(tok.detokenize, tok.tokenize("12: "))

    # Opener 3-state sentence & clause boundaries
    assert find_opener_sentence_end("Dr. Smith is here.", final=False) == -1  # wait past final dot
    assert find_opener_sentence_end("Dr. Smith is here.", final=True) == len("Dr. Smith is here.")
    assert find_opener_sentence_end("Use e.g. apples.", final=True) == len("Use e.g. apples.")
    assert find_opener_sentence_end("We saw cats, dogs, etc. Then we left.", final=False) == len("We saw cats, dogs, etc.")
    assert find_opener_sentence_end("Check https://a.com now!", final=True) == len("Check https://a.com now!")
    assert find_opener_sentence_end('He said "ok." Next', final=False) == len('He said "ok."')
    assert find_opener_sentence_end('He said "ok. Next', final=False) == -1  # unclosed quote
    assert find_opener_sentence_end("Wait... Next", final=False) == len("Wait...")
    assert find_opener_clause_end("Pay 3,000 today", final=True) == -1
    assert find_opener_clause_end('He said "one, two', final=True) == -1
    assert find_opener_clause_end("Sure, let me check", final=False) == len("Sure,")
    assert find_opener_clause_end("好的，我来看看", final=False) == -1  # < min_chars=4 held back
    assert find_opener_clause_end("我先看看，再给你回复", final=False) == len("我先看看，")
    return {"stage_a_plus": "ok"}


def check_opener_grace_and_a2_guard() -> dict:
    # 1) Before soft cap (20): comma at byte 6 does NOT stop opener; waits for sentence end at byte 18
    turn1 = DualTurn(TapeThinker("First, let us see. More", think="先想。" * 20),
                     load_dual(None, first_segment="speak_first", opener_max_tokens=20, opener_grace_tokens=12,
                               think_mode="always", joint="serial", pace_tokens=12, pace_max_tokens=24),
                     USER, think=True)
    turn1.step_answer()
    assert turn1.calls[0].kind == "opener" and turn1.calls[0].text == "First, let us see.", turn1.calls[0]

    # 2) At soft cap (10): already has safe comma ("First, let") -> stops immediately at comma ("First,")
    turn2 = DualTurn(TapeThinker("First, let us continue without ending soon", think="先想。" * 20),
                     load_dual(None, first_segment="speak_first", opener_max_tokens=10, opener_grace_tokens=12,
                               think_mode="always", joint="serial"),
                     USER, think=True)
    turn2.step_answer()
    assert turn2.calls[0].text == "First," and turn2.opening_chars == len("First,"), turn2.calls[0]

    # 3) Grace window (10..22): no punctuation by 10, comma arrives at 16 -> stops cleanly at comma in grace window
    turn3 = DualTurn(TapeThinker("Let us think now, and continue later", think="先想。" * 20),
                     load_dual(None, first_segment="speak_first", opener_max_tokens=10, opener_grace_tokens=12,
                               think_mode="always", joint="serial"),
                     USER, think=True)
    turn3.step_answer()
    assert turn3.calls[0].text == "Let us think now," and turn3.opening_chars == len("Let us think now,"), turn3.calls[0]

    # 4) A2 no_boundary guard: hits hard cap (10+6=16) with zero punctuation -> 0 bytes emitted, reason=no_boundary
    turn4 = DualTurn(TapeThinker("Because the quick brown fox jumps over", think="先想。" * 20),
                     load_dual(None, first_segment="speak_first", opener_max_tokens=10, opener_grace_tokens=6,
                               think_mode="always", joint="serial"),
                     USER, think=True)
    out4 = turn4.step_answer()
    assert out4 == "" and turn4.calls[0].reason == "no_boundary" and turn4.opening_chars == 0, (out4, turn4.calls[0])
    return {"opener_grace_and_a2": "ok"}


def _drive_turn(turn: DualTurn) -> None:
    for _ in range(2000):
        if turn.done:
            return
        if turn.can_speak():
            turn.step_answer()
        elif turn.thinking:
            turn.step_think()
    raise AssertionError("turn did not finish")


def check_final_rescue_and_opener_tool_suppress() -> dict:
    # Case A: opener -> primary final returns empty EOS -> final_rescue speaks real answer (opener_only == 0)
    def on_text_rescue(body, _idx):
        msgs = body["messages"]
        if THINK_CLOSE_TAG in set(body.get("stop") or ()):
            return [{"choices": [{"index": 0, "delta": {"content": "Step 1 done." + THINK_CLOSE_TAG},
                                  "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]}]
        last = msgs[-1]["content"]
        if OPEN_THINK_GUARD in last:
            return [{"choices": [{"index": 0, "delta": {"content": "Let me check that."}, "finish_reason": "stop"}]}]
        if last.endswith("Let me check that."):
            return [{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]  # opener_only EOS!
        assert FINAL_NOTE_AFTER_OPENER in last and last.endswith("</think>\n\n"), last[-140:]
        return [{"choices": [{"index": 0, "delta": {"content": "The answer is 42."}, "finish_reason": "stop"}]}]

    srv_a, url_a, _ = _start_sse_server(on_text_rescue)
    ad_a = OpenAIChatAdapter(url_a, text=ScriptedThinker())
    try:
        cfg = load_dual(**{**ENGINE, "first_segment": "speak_first", "first_think_tokens": 200, "think_first_tokens": 300})
        t_a = DualTurn(ad_a, cfg, USER, think=True)
        _drive_turn(t_a)
        assert t_a.final_rescued and any(c.reason == "final_rescue" for c in t_a.calls), t_a.describe()
        assert "Let me check that." in t_a.committed and "The answer is 42." in t_a.committed, t_a.committed
    finally:
        ad_a.close(); srv_a.shutdown(); srv_a.server_close()

    # Case B & C: final_rescue preserving structured delta.tool_calls (server_parses=True) & raw XML (server_parses=False)
    for sp in (True, False):
        def on_tool_rescue(body, _idx, sp=sp):
            msgs = body["messages"]
            if THINK_CLOSE_TAG in set(body.get("stop") or ()):
                if sp:
                    return [{"choices": [{"index": 0, "delta": {"reasoning_content": "Need tool."}, "finish_reason": None}]},
                            {"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]}]
                return [{"choices": [{"index": 0, "delta": {"content": "Need tool." + THINK_CLOSE_TAG},
                                      "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]}]
            last = msgs[-1]["content"]
            if OPEN_THINK_GUARD in last:
                return [{"choices": [{"index": 0, "delta": {"content": "Hold on."}, "finish_reason": "stop"}]}]
            if last.endswith("Hold on."):
                return [{"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]  # immediate EOS after opener
            if sp:
                return [{"choices": [{"index": 0, "delta": {"tool_calls": [
                    {"index": 0, "id": "rescue_tc", "function": {"name": "lookup_order", "arguments": '{"order_id": 7}'}}
                ]}, "finish_reason": "tool_calls"}]}]
            return [{"choices": [{"index": 0, "delta": {
                "content": "<tool_call><function=lookup_order><parameter=order_id>7</parameter></function></tool_call>"
            }, "finish_reason": "stop"}]}]

        srv_t, url_t, _ = _start_sse_server(on_tool_rescue)
        ad_t = OpenAIChatAdapter(url_t, text=ScriptedThinker(), server_parses=sp)
        try:
            cfg = load_dual(**{**ENGINE, "first_segment": "speak_first", "first_think_tokens": 200, "think_first_tokens": 300})
            t_t = DualTurn(ad_t, cfg, USER, think=True, tools=TOOLS_CHAT)
            _drive_turn(t_t)
            assert t_t.final_rescued and len(t_t.tool_calls) == 1, t_t.describe()
            assert t_t.tool_calls[0].name == "lookup_order" and json.loads(t_t.tool_calls[0].arguments)["order_id"] == 7
            assert "<tool_call>" not in t_t.committed and "<function=" not in t_t.committed, t_t.committed
        finally:
            ad_t.close(); srv_t.shutdown(); srv_t.server_close()

    # Case D: opener emitting tool call (raw XML or structured) is suppressed with 0 bytes to TTS
    for sp in (True, False):
        def on_opener_tool(body, _idx, sp=sp):
            if THINK_CLOSE_TAG in set(body.get("stop") or ()):
                return [{"choices": [{"index": 0, "delta": {"content": "Thinking." + THINK_CLOSE_TAG},
                                      "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]}]
            if OPEN_THINK_GUARD in body["messages"][-1]["content"]:
                if sp:
                    return [{"choices": [{"index": 0, "delta": {"content": "Checking."}, "finish_reason": None}]},
                            {"choices": [{"index": 0, "delta": {"tool_calls": [
                                {"index": 0, "id": "bad", "function": {"name": "lookup_order", "arguments": "{}"}}
                            ]}, "finish_reason": "tool_calls"}]}]
                return [{"choices": [{"index": 0, "delta": {
                    "content": "Checking.<tool_call><function=lookup_order></function></tool_call>"
                }, "finish_reason": "stop"}]}]
            return [{"choices": [{"index": 0, "delta": {"content": "Done."}, "finish_reason": "stop"}]}]

        srv_o, url_o, _ = _start_sse_server(on_opener_tool)
        ad_o = OpenAIChatAdapter(url_o, text=ScriptedThinker(), server_parses=sp)
        try:
            cfg = load_dual(**{**ENGINE, "first_segment": "speak_first", "first_think_tokens": 200, "think_first_tokens": 300})
            t_o = DualTurn(ad_o, cfg, USER, think=True, tools=TOOLS_CHAT)
            out_op = t_o.step_answer()
            assert out_op == "" and t_o.calls[0].reason == "tool_suppressed" and t_o.opening_chars == 0, (out_op, t_o.calls[0])
            t_o.release()
        finally:
            ad_o.close(); srv_o.shutdown(); srv_o.server_close()

    # Case E: PIVOT_DRIFT in MID_NEXT and expanded simple_turns routing
    assert PIVOT_DRIFT in MID_NEXT
    auto = load_dual(None, think_mode="auto")
    for short in ("可以。", "行吧", "怎么回事？", "Sure!", "got it", "大丈夫"):
        assert not wants_thinking(auto, Turn("user", text=short)), short
    assert wants_thinking(auto, Turn("user", text="计算 17 乘以 23"))
    return {"final_rescue_and_opener_tool_suppress": "ok"}


def check_cli_and_web_mode_toggle() -> dict:
    import asyncio
    from tws.dual import demo as demo_mod, realtime_server as rt_mod, web as web_mod
    from tws.dual.live import LiveSession
    from tws.dual.media import Clock, MockSpeech
    from tws.dual.vad import EnergyVAD

    # 1) CLI flags on realtime_server, web, and demo
    rt_args = rt_mod.parser().parse_args(["--first-segment", "speak_first", "--opener-max-tokens", "18",
                                          "--opener-grace-tokens", "10", "--server-parses"])
    assert (rt_args.first_segment, rt_args.opener_max_tokens, rt_args.opener_grace_tokens, rt_args.server_parses) == (
        "speak_first", 18, 10, True)
    web_args = web_mod.parser().parse_args(["--mock", "--first-segment", "speak_first", "--opener-max-tokens", "18",
                                            "--opener-grace-tokens", "10", "--server-parses"])
    svc, closables = web_mod.real_service(web_args)
    try:
        assert svc.info["first_segment"] == "speak_first", svc.info
    finally:
        for obj in reversed(closables):
            getattr(obj, "close", lambda: None)()

    # 2) Live WS toggle via set_first_segment
    clock = Clock(scale=10.0)
    live = LiveSession(ScriptedThinker(), load_dual(None, first_segment="think_first", joint="serial"),
                       MockSpeech(clock, seed=1), clock)
    try:
        assert live.config.policy.first_segment == "think_first"
        web_mod.set_first_segment(live, "speak_first")
        assert live.config.policy.first_segment == "speak_first"
        assert live.engine.config.policy.first_segment == "speak_first"
        assert any(e.get("event") == "first_segment" and e.get("value") == "speak_first" for e in live.events)
        web_mod.set_first_segment(live, "think_first")
        assert live.config.policy.first_segment == "think_first"
    finally:
        live.engine.close()

    # 3) realtime_server create_app startup wires --first-segment speak_first into CONFIG
    async def _check_rt_start():
        from aiohttp import web
        app = rt_mod.create_app(rt_mod.parser().parse_args(["--mock", "--first-segment", "speak_first",
                                                            "--opener-max-tokens", "16", "--opener-grace-tokens", "8"]))
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            cfg = app[rt_mod.CONFIG]
            assert cfg.policy.first_segment == "speak_first" and cfg.opener_max_tokens == 16 and cfg.opener_grace_tokens == 8
        finally:
            await runner.cleanup()

    asyncio.run(_check_rt_start())
    assert hasattr(demo_mod, "main")
    return {"cli_and_web_mode_toggle": "ok"}


def main() -> None:
    out = {
        **check_closed_think_payload_and_opener_format(),
        **check_server_parses_empty_reasoning_and_length_tool(),
        **check_stage_a_plus_boundaries(),
        **check_opener_grace_and_a2_guard(),
        **check_final_rescue_and_opener_tool_suppress(),
        **check_cli_and_web_mode_toggle(),
    }
    print("dual speak_first smoke: ok", out)


if __name__ == "__main__":
    main()
