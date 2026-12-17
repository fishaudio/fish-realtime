"""Loopback CPU smoke of tool calling in ``think_while_speaking`` (both ``OpenAIChatAdapter``
and ``tws.dual.realtime_server`` ``/v1/realtime``).

Covers:
1. ``RawToolParser`` schema coercion, split-tag handling, and ``build_chat_payload`` serialization
   of ``tools``, ``tool_choice="none"`` vs ``--server-parses``, ``assistant.tool_calls``, and ``role="tool"``;
2. Mid-thought safety boundary: a ``think`` A call attempting raw ``<tool_call>`` or structured
   ``delta.tool_calls`` is hard-truncated before the tag (never spoken, never executed);
3. Final A call emitting both spoken prefix + raw ``<tool_call>`` (and ``--server-parses``
   structured ``delta.tool_calls``) delivers spoken audio cleanly and parses typed ``ToolCall``s;
4. Full multi-step ``/v1/realtime`` tool loop: ``session.update(tools)`` -> step 1 speaks + emits
   ``function_call`` -> client sends ``function_call_output`` + redundant ``response.create`` ->
   step 2 sees tool output and speaks the final answer;
5. Barge-in while waiting for ``function_call_output`` cancels cleanly without hanging or leaking.

    python -m tests.dual_tools
"""

from __future__ import annotations

import asyncio, json, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import aiohttp
from aiohttp import WSMsgType

from tws.dual.config import ENGINE, load_dual
from tws.dual.turn import DualTurn
from tws.model.chat_format import THINK_CLOSE_TAG, build_chat_payload
from tws.model.openai_chat import OpenAIChatAdapter
from tws.model.tools import RawToolParser, ToolCall, normalize_openai_tools
from tws.runtime.loop import Turn
from tests.dual_realtime import StubATDServer, _collect, _pump_audio, _start_realtime, _stop_realtime
from tests.dual_stream import USER, ScriptedThinker, config

TOOLS_RT = [{
    "type": "function", "name": "lookup_order", "description": "Look up an order by id",
    "parameters": {
        "type": "object",
        "properties": {"order_id": {"type": ["integer", "null"]}, "urgent": {"type": "boolean"}, "note": {"type": "string"}},
    },
}]
TOOLS_CHAT = normalize_openai_tools(TOOLS_RT)


class ScriptedToolChatServer:
    """Loopback ``/v1/chat/completions`` stub returning scripted thinking, mid-thought tool attempts,
    final tool calls (raw XML or structured ``delta.tool_calls``), and post-tool answers."""

    def __init__(self, server_parses: bool = False) -> None:
        self.server_parses = server_parses
        self.requests: list[dict] = []
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                srv.requests.append(body)
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    msgs = body["messages"]
                    last_u = max((i for i, m in enumerate(msgs) if m.get("role") == "user"), default=-1)
                    has_tool_result = any(m.get("role") == "tool" for m in msgs[last_u + 1:])
                    in_think = THINK_CLOSE_TAG in set(body.get("stop") or ())
                    if in_think:
                        txt = ("已拿到结果。" * 6) if has_tool_result else ("先想一下。" * 8)
                        if srv.server_parses:
                            for ch in txt:
                                self._sse({"choices": [{"index": 0, "delta": {"reasoning_content": ch}, "finish_reason": None}]})
                            self._sse({"choices": [{"index": 0, "delta": {"content": "x"}, "finish_reason": "stop"}]})
                        else:
                            for ch in txt:
                                self._sse({"choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}]})
                            self._sse({"choices": [{"index": 0, "delta": {"content": THINK_CLOSE_TAG},
                                                    "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]})
                    else:
                        last = msgs[-1]["content"]
                        is_mid = "思考尚未完成" in last
                        if is_mid:
                            if srv.server_parses:
                                self._sse({"choices": [{"index": 0, "delta": {"content": "我先看看。"}, "finish_reason": None}]})
                                self._sse({"choices": [{"index": 0, "delta": {"tool_calls": [
                                    {"index": 0, "id": "bad_mid", "function": {"name": "lookup_order", "arguments": '{"order_id":1}'}}
                                ]}, "finish_reason": "tool_calls"}]})
                            else:
                                raw = "我先看看。<tool_call>\n<function=lookup_order>\n<parameter=order_id>999</parameter>\n</function>\n</tool_call>"
                                for i in range(0, len(raw), 4):
                                    self._sse({"choices": [{"index": 0, "delta": {"content": raw[i:i + 4]}, "finish_reason": None}]})
                                self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                        elif has_tool_result:
                            ans = "订单已经发货了。"
                            for ch in ans:
                                self._sse({"choices": [{"index": 0, "delta": {"content": ch}, "finish_reason": None}]})
                            self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                        else:
                            if srv.server_parses:
                                self._sse({"choices": [{"index": 0, "delta": {"content": "马上帮您查一下。"}, "finish_reason": None}]})
                                self._sse({"choices": [{"index": 0, "delta": {"tool_calls": [
                                    {"index": 0, "id": "call_srv_1", "function": {"name": "lookup_order", "arguments": '{"order_id": 42, '}}
                                ]}, "finish_reason": None}]})
                                self._sse({"choices": [{"index": 0, "delta": {"tool_calls": [
                                    {"index": 0, "function": {"arguments": '"urgent": true}'}}
                                ]}, "finish_reason": "tool_calls"}]})
                            else:
                                raw = ("马上帮您查一下。\n<tool_call>\n<function=lookup_order>\n"
                                       "<parameter=order_id>\n42\n</parameter>\n"
                                       "<parameter=urgent>\ntrue\n</parameter>\n"
                                       "<parameter=note>\nVIP\n</parameter>\n"
                                       "</function>\n</tool_call>")
                                for i in range(0, len(raw), 5):
                                    self._sse({"choices": [{"index": 0, "delta": {"content": raw[i:i + 5]}, "finish_reason": None}]})
                                self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def _sse(self, obj: dict) -> None:
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def check_parser_and_payload() -> dict:
    p = RawToolParser(TOOLS_CHAT)
    spoken = ""
    for chunk in ("Checking <to", "ol_call><function=lookup_order><parameter=order_id>7</parameter>",
                  "<parameter=urgent>false</parameter></function></tool_call>"):
        w, _ = p.push(chunk)
        spoken += w
    calls = p.calls()
    assert spoken == "Checking " and len(calls) == 1, (spoken, calls)
    assert calls[0].name == "lookup_order" and json.loads(calls[0].arguments) == {"order_id": 7, "urgent": False}

    # Verify build_chat_payload encodes assistant.tool_calls, role="tool", and tool_choice="none"
    ad = OpenAIChatAdapter("http://127.0.0.1:9/v1", text=ScriptedThinker())
    try:
        s = ad.new_session()
        hist = [
            Turn("user", text="check order 7"),
            Turn("assistant", text="Sure.", tool_calls=calls),
            Turn("tool", text='{"status":"shipped"}', tool_call_id=calls[0].id),
        ]
        s.configure_tools(TOOLS_CHAT, hist, has_system=True)
        s.feed_text("<|im_start|>system\nsys<|im_end|>\n<|im_start|>user\ncheck order 7<|im_end|>\n"
                    "<|im_start|>assistant\nSure.<|im_end|>\n<|im_start|>tool\n{\"status\":\"shipped\"}<|im_end|>\n"
                    "<|im_start|>assistant\n<think>\n")
        payload, is_think = build_chat_payload(ad, s.ids, s.audio, 0.0, 128, tools=s.tools,
                                               server_parses=False, turn_meta=s.turn_meta)
        assert is_think and payload["tool_choice"] == "none" and payload["tools"] == TOOLS_CHAT
        assert payload["messages"][2]["tool_calls"][0]["id"] == calls[0].id
        assert payload["messages"][3] == {"role": "tool", "tool_call_id": calls[0].id, "content": '{"status":"shipped"}'}
        payload_sp, _ = build_chat_payload(ad, s.ids, s.audio, 0.0, 128, tools=s.tools,
                                           server_parses=True, turn_meta=s.turn_meta)
        assert "tool_choice" not in payload_sp
    finally:
        ad.close()
    def check_length_cut_raw_tool() -> dict:
        """Tool-only raw <tool_call> cut by max_tokens continues cleanly across two HTTP requests."""
        full = "<tool_call>\n<function=lookup_order>\n<parameter=order_id>42</parameter>\n</function>\n</tool_call>"
        reqs: list[dict] = []

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a): pass
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                reqs.append(body)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                last = body["messages"][-1]["content"]
                prefix = last.split("</think>\n\n", 1)[-1]
                assert full.startswith(prefix), (prefix, full)
                rest = full[len(prefix):]
                cut = len(rest) > 40
                part = rest[:40] if cut else rest
                self.wfile.write(b"data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": part},
                                 "finish_reason": "length" if cut else "stop"}]}).encode() + b"\n\n")
                self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()

        s = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        ad = OpenAIChatAdapter(f"http://127.0.0.1:{s.server_address[1]}/v1", text=ScriptedThinker())
        try:
            sess = ad.new_session()
            sess.configure_tools(TOOLS_CHAT, [Turn("user", text="hi")], has_system=False)
            sess.enable_tools(True)
            sess.feed_text("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
            tok = sess.choose(0.0)
            assert tok == ad.special.im_end and len(reqs) >= 2 and len(sess.tool_calls) == 1, (tok, len(reqs), sess.tool_calls)
            assert json.loads(sess.tool_calls[0].arguments) == {"order_id": 42}
            return {"length_cut_raw_tool_reqs": len(reqs)}
        finally:
            ad.close(); s.shutdown(); s.server_close()

    return {"parser_and_payload": "ok", **check_length_cut_raw_tool()}


def check_mid_block_and_final_tools(server_parses: bool = False) -> dict:
    """Mid-thought tool calls are hard-blocked; final call speaks prefix and returns parsed ToolCalls."""
    srv = ScriptedToolChatServer(server_parses=server_parses)
    ad = OpenAIChatAdapter(srv.url, text=ScriptedThinker(), server_parses=server_parses)
    try:
        cfg = config(opening="", joint="serial", first_segment="think_first",
                     first_think_tokens=15, think_first_tokens=30, pace_tokens=60, pace_max_tokens=120)
        turn = DualTurn(ad, cfg, USER, think=True, tools=TOOLS_CHAT)
        while not turn.done:
            if turn.can_speak():
                turn.step_answer()
            elif turn.thinking:
                turn.step_think()
        assert "<tool_call>" not in turn.committed and "<function=" not in turn.committed, turn.committed
        assert "我先看看。" in turn.committed and "马上帮您查一下。" in turn.committed, turn.committed
        assert len(turn.tool_calls) == 1 and turn.tool_calls[0].name == "lookup_order", turn.tool_calls
        parsed = json.loads(turn.tool_calls[0].arguments)
        assert parsed["order_id"] == 42 and parsed["urgent"] is True, parsed
        return {f"sp_{server_parses}": {"committed": turn.committed, "args": parsed}}
    finally:
        ad.close()
        srv.close()


async def scenario_realtime_multi_step_and_barge() -> dict:
    """Full /v1/realtime multi-step tool loop + redundant response.create dedup + barge-in during tool wait."""
    srv = ScriptedToolChatServer(server_parses=False)
    atd = StubATDServer([
        (1, [{"type": "turn_start", "start_ms": 0}]),
        (2, [{"type": "turn_end"}]),
    ])
    await atd.start()
    runner, base, ad = await _start_realtime(atd.url, srv.url, ScriptedThinker(), max_sessions=2,
                                             first_think=15, think_first=30, sec_per_char=0.04)
    try:
        async with aiohttp.ClientSession() as http:
            ws = await http.ws_connect(base.replace("http", "ws") + "/v1/realtime")
            events: list[dict] = []
            closed = asyncio.Event()
            reader = asyncio.create_task(_collect(ws, events, closed))

            await ws.send_json({"type": "session.update", "session": {"tools": TOOLS_RT}})
            for _ in range(50):
                if any(e["type"] == "session.updated" for e in events):
                    break
                await asyncio.sleep(0.02)
            upd = next(e for e in events if e["type"] == "session.updated")
            assert upd["session"]["tools"][0]["name"] == "lookup_order", upd

            # Turn 1: triggers mid-thought speech (tool blocked) + final speech + lookup_order call
            await _pump_audio(ws, 3, pause=0.03)
            for _ in range(80):
                await _pump_audio(ws, 1, pause=0.03)
                if any(e["type"] == "response.function_call_arguments.done" for e in events):
                    break
            fn_ev = next(e for e in events if e["type"] == "response.function_call_arguments.done")
            assert fn_ev["name"] == "lookup_order" and json.loads(fn_ev["arguments"])["order_id"] == 42, fn_ev

            # Return tool output + redundant response.create (must be ignored by 5s dedup)
            await ws.send_json({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": fn_ev["call_id"],
                "output": json.dumps({"status": "shipped"}),
            }})
            await ws.send_json({"type": "response.create"})
            for _ in range(80):
                await _pump_audio(ws, 1, pause=0.03)
                if sum(e["type"] == "response.done" for e in events) >= 2:
                    break

            dones = [e for e in events if e["type"] == "response.done"]
            assert len(dones) == 2 and all(d["response"]["status"] == "completed" for d in dones), dones
            all_transcript = "".join(e["delta"] for e in events if e["type"] == "response.output_audio_transcript.delta")
            assert "<tool_call>" not in all_transcript and "订单已经发货了。" in all_transcript, all_transcript
            assert any(any(m.get("role") == "tool" and m.get("tool_call_id") == fn_ev["call_id"]
                           for m in r["messages"]) for r in srv.requests), srv.requests
            assert not any(e["type"] == "error" for e in events), [e for e in events if e["type"] == "error"]

            # Fresh user message + legitimate response.create within 5s of tool_output must NOT be suppressed
            await ws.send_json({"type": "conversation.item.create", "item": {
                "type": "message", "role": "user", "content": [{"type": "input_text", "text": "Thanks, check again"}],
            }})
            await ws.send_json({"type": "response.create"})
            for _ in range(60):
                await _pump_audio(ws, 1, pause=0.02)
                if sum(e["type"] == "response.function_call_arguments.done" for e in events) >= 2:
                    break
            assert sum(e["type"] == "response.function_call_arguments.done" for e in events) >= 2, events[-10:]

            await ws.close()
            await asyncio.wait_for(closed.wait(), 5)
            reader.cancel()
    finally:
        await _stop_realtime(runner, ad)
        await atd.close()
        srv.close()

    # Dedicated barge-in during tool wait: caller interrupts before sending function_call_output
    srv2 = ScriptedToolChatServer(server_parses=False)
    atd2 = StubATDServer([
        (1, [{"type": "turn_start", "start_ms": 0}]),
        (2, [{"type": "turn_end"}]),
        (10, [{"type": "turn_start", "start_ms": 2880}]),
        (11, [{"type": "turn_end"}]),
    ])
    await atd2.start()
    runner2, base2, ad2 = await _start_realtime(atd2.url, srv2.url, ScriptedThinker(), max_sessions=2,
                                                first_think=15, think_first=30, sec_per_char=0.04)
    try:
        async with aiohttp.ClientSession() as http:
            ws = await http.ws_connect(base2.replace("http", "ws") + "/v1/realtime")
            events2: list[dict] = []
            closed2 = asyncio.Event()
            reader2 = asyncio.create_task(_collect(ws, events2, closed2))
            await ws.send_json({"type": "session.update", "session": {"tools": TOOLS_RT}})
            await _pump_audio(ws, 3, pause=0.03)
            for _ in range(60):
                if any(e["type"] == "response.function_call_arguments.done" for e in events2):
                    break
                await asyncio.sleep(0.02)
            assert any(e["type"] == "response.function_call_arguments.done" for e in events2), events2
            # Barge in at tick 10 without returning tool output -> cancels waiting and runs turn 2 cleanly
            await _pump_audio(ws, 10, pause=0.03)
            for _ in range(60):
                if sum(e["type"] == "response.function_call_arguments.done" for e in events2) >= 2:
                    break
                await asyncio.sleep(0.02)
            assert sum(e["type"] == "response.function_call_arguments.done" for e in events2) >= 2, events2
            assert not any(e["type"] == "error" for e in events2), [e for e in events2 if e["type"] == "error"]
            await ws.close()
            await asyncio.wait_for(closed2.wait(), 5)
            reader2.cancel()
        return {"responses": len(dones), "tool_call": fn_ev["name"], "barge_in_tool_wait": "ok"}
    finally:
        await _stop_realtime(runner2, ad2)
        await atd2.close()
        srv2.close()


def main() -> None:
    out = {
        **check_parser_and_payload(),
        **check_mid_block_and_final_tools(server_parses=False),
        **check_mid_block_and_final_tools(server_parses=True),
        "realtime_tools": asyncio.run(scenario_realtime_multi_step_and_barge()),
    }
    print("dual tools smoke: ok (raw + server-parses + /v1/realtime multi-step)", out)


if __name__ == "__main__":
    main()
