"""Smoke of the dual-stream turn on ``OpenAIChatAdapter`` (``tws.model.openai_chat``) against a
scripted stand-in for public ``vLLM-Omni`` / ``SGLang-Omni`` ``POST /v1/chat/completions``.

Covers:
- parity with local scripted model (same calls, committed answer, TTS chunks, and thought);
  both default raw-text streaming (``</think>`` inline or via ``stop_reason``) and servers with
  ``--reasoning-parser`` (``delta.reasoning_content``);
- ``max_tokens`` length-cut continuation (including while TTS backpressure holds outbox);
- Way A in-place continuation payloads (``continue_final_message=true``, ``add_generation_prompt=false``,
  ``normalize_closed_assistant`` whitespace canonicalization matching ``chat_template.jinja``);
- caller audio sent as standard 16 kHz WAV base64 ``input_audio`` parts inside ``messages``;
- fast cancel-by-disconnect on stalled streams, immediate ``pump()+close()``, ``adapter.close()``
  while ``choose()`` blocks, read timeout, premature HTTP EOF without terminal frame, post-finish
  stall, ``once()`` cleanup, and backend ``finish_reason="abort"`` / HTTP errors.

Scripted models only.

    python -m tests.dual_engine
"""

from __future__ import annotations

import base64, io, json, threading, time, wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from tws.dual import joint
from tws.dual.engine import DualEngine
from tws.dual.turn import Cancelled, DualTurn
from tws.model.audio import SAMPLE_RATE
from tws.model.chat_format import THINK_CLOSE_TAG, normalize_closed_assistant
from tws.model.openai_chat import OpenAIChatAdapter, OpenAIChatSession
from tws.runtime.events import UserChunk
from tws.runtime.loop import Turn
from tests.dual_commit import TapeThinker
from tests.dual_joint import TAPE
from tests.dual_stream import USER, config


def _reconstruct_ids(model, body: dict) -> list[int]:
    """Reconstruct ChatML byte-ids from an OpenAI ``/v1/chat/completions`` request payload."""
    msgs = body["messages"]
    cont = bool(body.get("continue_final_message"))
    out: list[int] = []
    for i, m in enumerate(msgs):
        is_last_cont = cont and i == len(msgs) - 1
        out += model.tokenize(f"<|im_start|>{m['role']}\n")
        content = m.get("content", "")
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "input_audio":
                    out += [model.special.audio_start, model.special.audio_pad, model.special.audio_end]
                elif part.get("type") == "text":
                    out += model.tokenize(part.get("text", ""))
        else:
            out += model.tokenize(content)
        if not is_last_cont:
            out += model.tokenize("<|im_end|>\n")
    if not cont:
        out += model.tokenize("<|im_start|>assistant\n<think>\n")
    return out


def _step_char(model, ids: list[int]) -> tuple[str | None, int | None]:
    """Advance ``model`` until one complete UTF-8 character or special stop token is produced."""
    sp = model.special
    raw = bytearray()
    for _ in range(4):
        tok = int(model._next(ids).argmax())
        if tok in (sp.im_end, sp.think_close):
            return (raw.decode("utf-8", errors="ignore") if raw else None), tok
        ids.append(tok)
        if tok < 256:
            raw.append(tok)
            try:
                return raw.decode("utf-8"), None
            except UnicodeDecodeError:
                continue
        return model.id_to_token.get(tok, ""), None
    return raw.decode("utf-8", errors="replace"), None


class FakeChatServer:
    """Scripted stand-in for public ``vLLM-Omni`` ``POST /v1/chat/completions`` SSE."""

    def __init__(self, model, delay: float = 0.0004, abort_after: int | None = None,
                 reasoning_parser: bool = False, omit_stop_str: bool = False, stall: bool = False,
                 truncate_after: int | None = None, stall_after_finish: bool = False,
                 stall_without_finish: bool = False) -> None:
        self.model, self.delay, self.abort_after = model, delay, abort_after
        self.reasoning_parser, self.omit_stop_str, self.stall = reasoning_parser, omit_stop_str, stall
        self.truncate_after, self.stall_after_finish, self.stall_without_finish = (
            truncate_after, stall_after_finish, stall_without_finish)
        self.requests: list[dict] = []
        self.disconnected = 0
        self.open = 0
        self._lock = threading.Lock()
        self._release_stall = threading.Event()
        srv = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                assert self.path == "/v1/chat/completions", self.path
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with srv._lock:
                    srv.requests.append(body)
                    srv.open += 1
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    if srv.stall:
                        self.wfile.write(b": keep-alive\n\n"); self.wfile.flush()
                        srv._release_stall.wait(10.0)
                        return
                    ids = _reconstruct_ids(srv.model, body)
                    max_toks, sp = int(body.get("max_tokens") or 2048), srv.model.special
                    in_think = THINK_CLOSE_TAG in set(body.get("stop") or ())
                    for n in range(max_toks):
                        if srv.abort_after is not None and n == srv.abort_after:
                            self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "abort",
                                                    "stop_reason": "scheduler full"}]})
                            return
                        ch, special = _step_char(srv.model, ids)
                        if ch:
                            field = "reasoning_content" if (srv.reasoning_parser and in_think) else "content"
                            self._sse({"choices": [{"index": 0, "delta": {field: ch}, "finish_reason": None}]})
                        if special == sp.think_close and in_think:
                            if srv.reasoning_parser:
                                self._sse({"choices": [{"index": 0, "delta": {"content": " "}, "finish_reason": "stop"}]})
                            elif srv.omit_stop_str:
                                self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop",
                                                        "stop_reason": THINK_CLOSE_TAG}]})
                            else:
                                self._sse({"choices": [{"index": 0, "delta": {"content": THINK_CLOSE_TAG},
                                                        "finish_reason": "stop", "stop_reason": THINK_CLOSE_TAG}]})
                            break
                        if special == sp.im_end:
                            self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]})
                            break
                        if srv.stall_without_finish:
                            srv._release_stall.wait(10.0); return
                        if srv.truncate_after is not None and n + 1 >= srv.truncate_after:
                            return
                        if n == max_toks - 1:
                            self._sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "length"}]})
                            break
                        time.sleep(srv.delay)
                    if srv.stall_after_finish:
                        srv._release_stall.wait(10.0); return
                    self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    with srv._lock:
                        srv.disconnected += 1
                finally:
                    with srv._lock:
                        srv.open -= 1

            def _sse(self, obj: dict) -> None:
                self.wfile.write(b"data: " + json.dumps(obj, ensure_ascii=False).encode() + b"\n\n")
                self.wfile.flush()

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/v1"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self._release_stall.set()
        self.server.shutdown()
        self.server.server_close()


def drive(adapter, history=USER, **kw):
    turn = DualTurn(adapter, config(opening="", joint="serial", first_think_tokens=9, think_first_tokens=18, **kw),
                    history, think=True)
    chunks = []
    for _ in range(20000):
        if turn.outbox:
            chunks += [c.text for c in turn.outbox]
            turn.outbox.clear()
        elif turn.calling:
            joint.tick(turn, "serial")
        elif turn.done:
            turn.release()
            return turn, chunks
        elif turn.can_speak():
            turn.begin_call()
        elif turn.thinking:
            turn.step_think()
    raise AssertionError("turn did not end")


def check_same_as_local(max_new_tokens: int = 8192, reasoning_parser: bool = False,
                        omit_stop_str: bool = False) -> dict:
    local, local_chunks = drive(TapeThinker(TAPE))
    srv = FakeChatServer(TapeThinker(TAPE), reasoning_parser=reasoning_parser, omit_stop_str=omit_stop_str)
    adapter = OpenAIChatAdapter(srv.url, text=TapeThinker(TAPE), max_new_tokens=max_new_tokens)
    try:
        remote, remote_chunks = drive(adapter)
    finally:
        adapter.close()
        srv.close()
    calls = lambda t: [(c.kind, c.text) for c in t.calls]
    assert calls(remote) == calls(local) and remote.committed == local.committed == TAPE, (calls(remote), calls(local))
    assert remote_chunks == local_chunks and remote.thought() == local.thought(), (remote_chunks, local_chunks)
    assert adapter.restarts == 0 and remote.unmasked == 0, adapter.stats()
    think_reqs = [r for r in srv.requests if r.get("chat_template_kwargs", {}).get("enable_thinking")]
    cont_reqs = [r for r in srv.requests if r.get("continue_final_message")]
    assert len(think_reqs) == 1 and cont_reqs, (len(think_reqs), len(cont_reqs))
    assert all(r.get("add_generation_prompt") is False and r["messages"][-1]["role"] == "assistant"
               for r in cont_reqs), cont_reqs
    time.sleep(0.05)
    assert srv.open == 0, srv.open
    return {"calls": calls(remote), "requests": len(srv.requests), **adapter.stats()}


def check_cancel() -> dict:
    srv = FakeChatServer(TapeThinker(TAPE), delay=0.05)
    adapter = OpenAIChatAdapter(srv.url, text=TapeThinker(TAPE))
    cancelled = [False]
    turn = DualTurn(adapter, config(opening="", joint="serial"), USER, think=True, stop=lambda: cancelled[0])
    try:
        turn.step_think(2)
        turn.begin_call()
        threading.Timer(0.02, lambda: cancelled.__setitem__(0, True)).start()
        t0 = time.perf_counter()
        try:
            while True:
                joint.tick(turn, "serial")
        except Cancelled:
            waited = time.perf_counter() - t0
        turn.release()
        deadline = time.monotonic() + 2.0
        while srv.open > 0 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert waited < 0.15 and srv.open == 0, (waited, srv.open)
    finally:
        adapter.close()
        srv.close()
    return {"cancelled_after_s": round(waited, 3), "disconnected": srv.disconnected}


def check_audio() -> dict:
    rng = np.random.default_rng(0)
    chunks = [UserChunk(t=i * 0.32, samples=(0.1 * rng.standard_normal(5120)).astype(np.float32)) for i in range(5)]
    srv = FakeChatServer(TapeThinker(TAPE))
    adapter = OpenAIChatAdapter(srv.url, text=TapeThinker(TAPE))
    try:
        drive(adapter, history=[Turn("user", audio=chunks)])
    finally:
        adapter.close()
        srv.close()
    user_msg = next(m for m in srv.requests[0]["messages"] if m["role"] == "user")
    assert isinstance(user_msg["content"], list) and len(user_msg["content"]) == 1, user_msg
    part = user_msg["content"][0]
    assert part["type"] == "input_audio" and part["input_audio"]["format"] == "wav", part
    raw_wav = base64.b64decode(part["input_audio"]["data"])
    with wave.open(io.BytesIO(raw_wav), "rb") as w:
        assert w.getframerate() == SAMPLE_RATE and w.getnchannels() == 1 and w.getnframes() == 5 * 5120
    return {"audio_wav_bytes": len(raw_wav), "frames": 5 * 5120}


class SlowSink:
    def __init__(self, pause: float = 0.02) -> None:
        self.pause, self.done = pause, threading.Event()

    def schedule_state(self, generation):
        time.sleep(self.pause)
        return 0.0, 0

    def submit(self, generation, text): return True
    def model_finished(self, generation, status, error=""):
        self.status = status
        self.done.set()
    def lead_seconds(self): return 0.0
    def committed(self, generation): return True


def check_catch_up() -> dict:
    local, _ = drive(TapeThinker(TAPE))
    srv = FakeChatServer(TapeThinker(TAPE))
    adapter = OpenAIChatAdapter(srv.url, text=TapeThinker(TAPE))
    events, sink = [], SlowSink()
    try:
        session = adapter.new_session()
        session.feed_ids(adapter.tokenize("<|im_start|>user\n问<|im_end|>\n<|im_start|>assistant\n<think>\n"))
        first = session.choose(0.0)
        while len(session.stream.ids) < 12:
            time.sleep(0.005)
        n = session.ready()
        assert n >= 12 and session.stream.ids[0] == first, n
        session.feed_ids(session.stream.ids[:n])
        assert session.ready() == len(session.stream.ids) - n and adapter.restarts == 0
        session.close()

        trace, saved = [], (OpenAIChatSession.ready, DualTurn.step_think, DualTurn.begin_call)

        def ready(s):
            k = saved[0](s)
            off = len(s.ids) - s.base if s.stream is not None else 0
            trace.append(("ready", k, list(s.stream.ids[off:off + k]) if k else []))
            return k

        def step_think(turn, k=None):
            before = len(turn.think_ids)
            out = saved[1](turn, k)
            trace.append(("step", k, before, len(turn.think_ids), {*turn.think_banned, turn.adapter.special.think_close},
                          turn.config.policy.max_think_tokens))
            return out

        def begin_call(turn):
            trace.append(("begin", turn.pace.opened, len(turn.think_ids)))
            return saved[2](turn)

        OpenAIChatSession.ready, DualTurn.step_think, DualTurn.begin_call = ready, step_think, begin_call
        try:
            dual = DualEngine(adapter, config(opening="", joint="serial", listen_ahead=False, first_think_tokens=9,
                                              think_first_tokens=18), sink,
                              log=lambda e, **f: events.append({"event": e, **f}))
            dual.start(1, USER, True)
            assert sink.done.wait(120) and sink.status == "done", getattr(sink, "status", None)
            dual.close()
        finally:
            OpenAIChatSession.ready, DualTurn.step_think, DualTurn.begin_call = saved
    finally:
        adapter.close()
        srv.close()
    i = next(i for i, x in enumerate(trace) if x[0] == "begin" and x[1])
    (_, n, snap), (_, k, before, after, stops, cap) = trace[i - 2], trace[i - 1]
    valid = next((j for j, t in enumerate(snap) if t in stops), len(snap))
    assert n > 0 and k == n and after - before == min(valid, cap - before) and trace[i][2] == after
    seen = [e["think_tokens"] for e in events if e["event"] == "answer_step" and e["kind"] != "opener"]
    paced = next(c.think_tokens for c in local.calls if c.kind != "opener")
    assert seen[0] == after > paced, (seen[:3], after, paced)
    return {"catch_up": {"ready": n, "first_call_f": after, "without": paced}}


def check_abort_and_refusals() -> dict:
    srv = FakeChatServer(TapeThinker(TAPE), abort_after=2)
    adapter = OpenAIChatAdapter(srv.url, text=TapeThinker(TAPE))
    try:
        try:
            drive(adapter)
            raise AssertionError("backend abort ended turn normally")
        except RuntimeError as e:
            assert "aborted" in str(e), e
    finally:
        adapter.close()
        srv.close()

    ad2 = OpenAIChatAdapter("http://127.0.0.1:9/v1", text=TapeThinker(TAPE))
    try:
        refused = 0
        for kw in ({"joint": "interleave", "listen_ahead": False}, {"joint": "serial", "listen_ahead": True}):
            try:
                DualEngine(ad2, config(**kw), sink=None)
            except ValueError:
                refused += 1
        assert refused == 2
    finally:
        ad2.close()

    # Whitespace normalization matching chat_template.jinja for continue_final_message=True
    assert normalize_closed_assistant("<think>\n 步骤1。\n\n</think>\n\n  ") == "<think>\n步骤1。\n</think>\n\n"
    assert normalize_closed_assistant("<think>\n<think>内嵌\n</think>\n\n\n好的") == "<think>\n内嵌\n</think>\n\n好的"
    return {"backend_abort": "raised", "refused": refused, "normalize": "ok"}


def check_length_continue_during_wait() -> dict:
    srv = FakeChatServer(TapeThinker(TAPE), delay=0.0002)
    adapter = OpenAIChatAdapter(srv.url, text=TapeThinker(TAPE), max_new_tokens=5)
    events: list[dict] = []

    class HeldSink(SlowSink):
        def __init__(self) -> None:
            super().__init__(pause=0.0)
            self.hold = True

        def schedule_state(self, generation):
            busy = self.hold and any(e["event"] == "prefill_done" for e in events)
            return (0.0, 2) if busy else (0.0, 0)

    sink = HeldSink()
    try:
        dual = DualEngine(adapter, config(opening="", joint="serial", listen_ahead=False, first_think_tokens=9,
                                          think_first_tokens=18, max_pending_segments=2), sink,
                          log=lambda e, **f: events.append({"event": e, **f}))
        dual.start(1, USER, True)
        end = time.monotonic() + 10.0
        while time.monotonic() < end and not any(e["event"] == "think_step" and e.get("closed_by") for e in events):
            time.sleep(0.02)
        closed_while_held = any(e["event"] == "think_step" and e.get("closed_by") for e in events)
        assert not any(e["event"] == "answer_emit" for e in events)
        sink.hold = False
        assert sink.done.wait(30) and sink.status == "done", getattr(sink, "status", None)
        dual.close()
    finally:
        adapter.close()
        srv.close()
    assert closed_while_held and adapter.streams_started > 3, (closed_while_held, adapter.stats())
    return {"length_continue_while_held": {"closed": closed_while_held, "streams": adapter.streams_started}}


def _open_session(ad: OpenAIChatAdapter) -> OpenAIChatSession:
    s = ad.new_session()
    s.feed_text("<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n")
    return s


def check_stalls_eof_and_once() -> dict:
    stalled = FakeChatServer(TapeThinker(TAPE), stall=True)
    ad = OpenAIChatAdapter(stalled.url, text=TapeThinker(TAPE), timeout=30.0)
    try:
        s1 = _open_session(ad)
        s1.pump(0.0)
        time.sleep(0.05)
        t0 = time.monotonic(); s1.close(); elapsed = time.monotonic() - t0
        assert elapsed < 1.5, elapsed

        s2 = _open_session(ad)
        s2.pump(0.0)
        t1 = time.monotonic(); s2.close(); imm = time.monotonic() - t1
        assert imm < 0.5, imm

        s3, err = _open_session(ad), []
        th = threading.Thread(target=lambda: _capture(lambda: s3.choose(0.0), err), daemon=True)
        th.start()
        time.sleep(0.08)
        ad.close()
        th.join(timeout=3.0)
        assert not th.is_alive() and err and "adapter closed" in str(err[0]), err
    finally:
        ad.close(); stalled.close()

    # Premature HTTP EOF without finish_reason / [DONE] raises
    trunc = FakeChatServer(TapeThinker(TAPE), truncate_after=1)
    ad_t = OpenAIChatAdapter(trunc.url, text=TapeThinker(TAPE), timeout=5.0)
    try:
        st = _open_session(ad_t)
        try:
            for _ in range(10):
                st.feed_ids([st.choose(0.0)])
            raise AssertionError("expected premature EOF error")
        except RuntimeError as exc:
            assert "terminal" in str(exc) or "failed" in str(exc), exc
    finally:
        ad_t.close(); trunc.close()

    # Post-finish stall finishes immediately without waiting for EOF
    hang = FakeChatServer(TapeThinker(TAPE), stall_after_finish=True)
    ad_h = OpenAIChatAdapter(hang.url, text=TapeThinker(TAPE), max_new_tokens=2, timeout=30.0)
    try:
        sh, t_start = _open_session(ad_h), time.monotonic()
        for _ in range(8):
            sh.feed_ids([sh.choose(0.0)])
        sh.close()
        hang_dt = time.monotonic() - t_start
        assert hang_dt < 1.5 and ad_h.streams_started >= 2, (hang_dt, ad_h.stats())
    finally:
        ad_h.close(); hang.close()

    # once() cleans up temporary stream even if server stalls without terminal frame
    once_srv = FakeChatServer(TapeThinker(TAPE), stall_without_finish=True)
    ad_o = OpenAIChatAdapter(once_srv.url, text=TapeThinker(TAPE), timeout=30.0)
    try:
        so, t_once = _open_session(ad_o), time.monotonic()
        assert so.once() is not None
        once_dt = time.monotonic() - t_once
        assert once_dt < 1.5 and not ad_o._active_streams, (once_dt, ad_o._active_streams)
    finally:
        ad_o.close(); once_srv.close()

    return {"stalled_abort_s": round(elapsed, 3), "immediate_abort_s": round(imm, 3),
            "post_finish_stall_s": round(hang_dt, 3), "once_stall_s": round(once_dt, 3)}


def _capture(fn, out: list) -> None:
    try:
        fn()
    except BaseException as exc:
        out.append(exc)


def main() -> None:
    cut = check_same_as_local(max_new_tokens=5)
    rp = check_same_as_local(reasoning_parser=True)
    omit = check_same_as_local(omit_stop_str=True)
    out = {**check_same_as_local(), "cut_streams": cut["streams"], "reasoning_parser_reqs": rp["requests"],
           "omit_stop_str_reqs": omit["requests"], **check_cancel(), **check_audio(), **check_catch_up(),
           **check_abort_and_refusals(), **check_length_continue_during_wait(), **check_stalls_eof_and_once()}
    print("dual openai_chat smoke: ok (scripted models)", out)


if __name__ == "__main__":
    main()
