"""Smoke of the dual-stream turn on an engine adapter (``model.remote``) against a scripted
stand-in for SGLang's ``/generate`` (SSE token-id deltas, ``/abort_request``).

- the same scripted model run locally and behind the fake engine gives the same calls, the
  same committed answer and the same TTS chunks (greedy streams read ahead = local greedy);
  Formulation costs one engine request, nothing is restarted; with a tiny engine length cap
  the cut streams continue and the result is the same;
- a request the engine aborts (HTTP 200, ``finish_reason`` abort) raises instead of ending the
  turn;
- right before an A call the worker reads the F ids already delivered (``ready``, a snapshot):
  the fork sees more thinking than the pacing alone stopped at;
- a cancellation while a call waits for its stream raises ``Cancelled`` at once and ``release``
  aborts every open stream;
- a user turn with audio reaches the engine as one ``<|audio_pad|>`` run whose length matches
  its mel features;
- the dual engine refuses an engine adapter with ``joint`` other than serial or listening ahead.

Scripted models only.

    python -m tests.dual_engine
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

from tws.dual import joint
from tws.dual.engine import DualEngine
from tws.dual.turn import Cancelled, DualTurn
from tws.model.remote import RemoteAdapter, RemoteSession, audio_ids
from tws.runtime.events import UserChunk
from tws.runtime.loop import Turn
from tests.dual_commit import TapeThinker
from tests.dual_joint import TAPE
from tests.dual_stream import USER, config


class FakeEngine:
    """Greedy streams of ``model._next`` over the request's ids, one id per SSE event."""

    def __init__(self, model, delay: float = 0.0005, abort_after: int | None = None,
                 cumulative: bool = False, stall: bool = False, truncate_after: int | None = None,
                 stall_after_finish: bool = False, stall_without_finish: bool = False) -> None:
        self.model, self.delay, self.abort_after = model, delay, abort_after
        self.cumulative, self.stall = cumulative, stall
        self.truncate_after, self.stall_after_finish, self.stall_without_finish = (
            truncate_after, stall_after_finish, stall_without_finish)
        self.requests: list[dict] = []
        self.aborted: set[str] = set()
        self.open: set[str] = set()
        self._release_stall = threading.Event()
        engine = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/abort_request":
                    engine.aborted.add(body["rid"])
                    self.send_response(500 if engine.stall else 200)
                    self.end_headers()
                    return
                engine.requests.append(body)
                if engine.stall:
                    engine._release_stall.wait(10.0)
                    return
                engine.open.add(body["rid"])
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                ids, params, gen = list(body["input_ids"]), body["sampling_params"], []
                try:
                    for n in range(params["max_new_tokens"]):
                        if body["rid"] in engine.aborted:
                            break
                        token = int(engine.model._next(ids).argmax())
                        stop = token in params["stop_token_ids"]
                        last = stop or n == params["max_new_tokens"] - 1
                        meta: dict = {"finish_reason": {"type": "stop" if stop else "length"}} if (last and not engine.stall_without_finish) else {}
                        if engine.abort_after is not None and n == engine.abort_after:
                            token, meta = None, {"finish_reason": {"type": "abort", "message": "scheduler full"}}
                        if token is not None:
                            gen.append(token)
                        if engine.cumulative:
                            meta["completion_tokens"] = len(gen)
                            out_ids = list(gen)
                        else:
                            out_ids = [] if token is None else [token]
                        event = {"output_ids": out_ids, "meta_info": meta}
                        self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                        self.wfile.flush()
                        if engine.stall_without_finish:
                            engine._release_stall.wait(10.0)
                            return
                        time.sleep(engine.delay)
                        if engine.truncate_after is not None and n + 1 >= engine.truncate_after:
                            return
                        if stop or token is None:
                            break
                        ids.append(token)
                    if engine.stall_after_finish:
                        engine._release_stall.wait(10.0)
                        return
                    self.wfile.write(b"data: [DONE]\n\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
                finally:
                    engine.open.discard(body["rid"])

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()


def drive(adapter, history=USER, **kw):
    """Begin calls when paced, tick them serially, take chunks at once (as ``dual_joint.drive``)."""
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


def check_same_as_local(max_new_tokens: int = 2048, cumulative: bool = False) -> dict:
    local, local_chunks = drive(TapeThinker(TAPE))
    engine = FakeEngine(TapeThinker(TAPE), cumulative=cumulative)
    adapter = RemoteAdapter(engine.url, TapeThinker(TAPE), max_new_tokens=max_new_tokens)
    try:
        remote, remote_chunks = drive(adapter)
    finally:
        adapter.close()
        engine.close()
    calls = lambda t: [(c.kind, c.text) for c in t.calls]
    assert calls(remote) == calls(local) and remote.committed == local.committed == TAPE, (calls(remote), calls(local))
    assert remote_chunks == local_chunks and remote.thought() == local.thought(), (remote_chunks, local_chunks)
    think_heads = [r for r in engine.requests if adapter.detokenize(r["input_ids"]).endswith("<think>\n")]
    assert adapter.restarts == 0 and remote.unmasked == 0, adapter.stats()
    assert len(think_heads) == 1 or max_new_tokens < len(remote.think_ids), len(think_heads)  # cut streams go on
    time.sleep(0.05)
    assert not engine.open, engine.open  # every stream ended or was aborted
    return {"calls": calls(remote), "engine_requests": len(engine.requests), **adapter.stats()}


def check_cancel() -> dict:
    engine = FakeEngine(TapeThinker(TAPE), delay=0.05)  # slow: the call waits for its stream
    adapter = RemoteAdapter(engine.url, TapeThinker(TAPE))
    cancelled = [False]
    turn = DualTurn(adapter, config(opening="", joint="serial"), USER, think=True, stop=lambda: cancelled[0])
    try:
        turn.step_think(2)
        turn.begin_call()
        threading.Timer(0.02, lambda: cancelled.__setitem__(0, True)).start()
        start = time.perf_counter()
        try:
            while True:
                joint.tick(turn, "serial")
        except Cancelled:
            waited = time.perf_counter() - start
        turn.release()
        time.sleep(0.2)
        assert waited < 0.1 and not engine.open, (waited, engine.open)
        assert engine.aborted, "no stream was aborted"
    finally:
        adapter.close()
        engine.close()
    return {"cancelled_after_s": round(waited, 3), "aborted_streams": len(engine.aborted)}


def check_audio() -> dict:
    rng = np.random.default_rng(0)
    chunks = [UserChunk(t=i * 0.32, samples=(0.1 * rng.standard_normal(5120)).astype(np.float32)) for i in range(10)]
    engine = FakeEngine(TapeThinker(TAPE))
    adapter = RemoteAdapter(engine.url, TapeThinker(TAPE))
    try:
        drive(adapter, history=[Turn("user", audio=chunks)])
    finally:
        adapter.close()
        engine.close()
    first = engine.requests[0]
    runs = first["audio_features"]
    pads = first["input_ids"].count(adapter.special.audio_pad)
    assert len(runs) == 1 and pads == audio_ids(runs[0]["shape"][1]) > 0 and runs[0]["shape"][0] == 128, (pads, runs[0]["shape"])
    return {"audio_frames": runs[0]["shape"][1], "audio_pads": pads}


class SlowSink:
    """A sink that is never full and takes ``pause`` per worker step: the engine stream runs ahead
    of the worker's local reading of F."""

    def __init__(self, pause: float = 0.02) -> None:
        self.pause, self.done = pause, threading.Event()

    def schedule_state(self, generation):
        time.sleep(self.pause)
        return 0.0, 0

    def submit(self, generation, text):
        return True

    def model_finished(self, generation, status, error=""):
        self.status = status
        self.done.set()

    def lead_seconds(self):
        return 0.0

    def committed(self, generation):
        return True


def check_catch_up() -> dict:
    """Right before an A call the worker reads the F ids the engine already delivered
    (``RemoteSession.ready``, one snapshot): the call sees exactly that snapshot's valid prefix
    (up to ``</think>`` or a banned id, within ``max_think``), more than the pacing alone stopped
    at; ``ready`` itself neither waits nor restarts."""
    local, _ = drive(TapeThinker(TAPE))
    engine = FakeEngine(TapeThinker(TAPE))
    adapter = RemoteAdapter(engine.url, TapeThinker(TAPE))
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
        trace, saved = [], (RemoteSession.ready, DualTurn.step_think, DualTurn.begin_call)

        def ready(s):
            n = saved[0](s)
            off = len(s.ids) - s.base if s.stream is not None else 0
            trace.append(("ready", n, list(s.stream.ids[off:off + n]) if n else []))
            return n

        def step_think(turn, k=None):
            before = len(turn.think_ids)
            out = saved[1](turn, k)
            trace.append(("step", k, before, len(turn.think_ids), {*turn.think_banned, turn.adapter.special.think_close},
                          turn.config.policy.max_think_tokens))
            return out

        def begin_call(turn):
            trace.append(("begin", turn.pace.opened, len(turn.think_ids)))
            return saved[2](turn)

        RemoteSession.ready, DualTurn.step_think, DualTurn.begin_call = ready, step_think, begin_call
        try:
            dual = DualEngine(adapter, config(opening="", joint="serial", listen_ahead=False, first_think_tokens=9,
                                              think_first_tokens=18), sink,
                              log=lambda e, **f: events.append({"event": e, **f}))
            dual.start(1, USER, True)
            assert sink.done.wait(120) and sink.status == "done", getattr(sink, "status", None)
            dual.close()
        finally:
            RemoteSession.ready, DualTurn.step_think, DualTurn.begin_call = saved
    finally:
        adapter.close()
        engine.close()
    i = next(i for i, x in enumerate(trace) if x[0] == "begin" and x[1])  # the first substantive call
    (_, n, snap), (_, k, before, after, stops, cap) = trace[i - 2], trace[i - 1]
    valid = next((j for j, t in enumerate(snap) if t in stops), len(snap))
    assert n > 0 and k == n and after - before == min(valid, cap - before) and trace[i][2] == after, trace[i - 2:i + 1]
    seen = [e["think_tokens"] for e in events if e["event"] == "answer_step" and e["kind"] != "opener"]
    paced = next(c.think_tokens for c in local.calls if c.kind != "opener")
    assert seen[0] == after > paced, (seen[:3], after, paced)
    return {"catch_up": {"ready": n, "first_call_f": after, "without": paced}}


def check_engine_abort() -> dict:
    """A request the engine aborts (HTTP 200, finish_reason abort) fails the turn, not ends it."""
    engine = FakeEngine(TapeThinker(TAPE), abort_after=3)
    adapter = RemoteAdapter(engine.url, TapeThinker(TAPE))
    try:
        drive(adapter)
    except RuntimeError as e:
        assert "engine aborted" in str(e), e
        return {"engine_abort": "raised"}
    finally:
        adapter.close()
        engine.close()
    raise AssertionError("an engine-side abort ended the turn normally")


def check_refusals() -> dict:
    adapter = RemoteAdapter("http://127.0.0.1:9", TapeThinker(TAPE))
    try:
        refused = []
        for kw in ({"joint": "interleave", "listen_ahead": False}, {"joint": "serial", "listen_ahead": True}):
            try:
                DualEngine(adapter, config(**kw), sink=None)
            except ValueError:
                refused.append(kw)
        assert len(refused) == 2, refused
        return {"refused": len(refused)}
    finally:
        adapter.close()


def check_length_continue_during_wait() -> dict:
    """When F's stream hits max_new_tokens while TTS backpressure holds outbox, DualEngine drains and continues it."""
    engine = FakeEngine(TapeThinker(TAPE), delay=0.0002)
    adapter = RemoteAdapter(engine.url, TapeThinker(TAPE), max_new_tokens=7)
    events: list[dict] = []

    class HeldSink(SlowSink):
        def __init__(self) -> None:
            super().__init__(pause=0.0)
            self.hold = True

        def schedule_state(self, generation):
            # hold once prefill_done ran (opener is now running / releasing into outbox)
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
        assert not any(e["event"] == "answer_emit" for e in events), "expected outbox to be held while F continued"
        sink.hold = False
        assert sink.done.wait(30) and sink.status == "done", getattr(sink, "status", None)
        dual.close()
    finally:
        adapter.close()
        engine.close()
    assert closed_while_held and adapter.streams_started > 3, (closed_while_held, adapter.stats())
    return {"length_continue_while_held": {"closed_while_held": closed_while_held, "streams": adapter.streams_started}}


def check_cumulative_and_stalled_abort() -> dict:
    """Stock cumulative SGLang ``output_ids`` decodes identically; stalled stream aborts fast."""
    check_same_as_local(cumulative=True)
    stalled = FakeEngine(TapeThinker(TAPE), stall=True)
    adapter2 = RemoteAdapter(stalled.url, TapeThinker(TAPE), timeout=30.0)
    try:
        sess = adapter2.new_session()
        sess.feed_text("hi")
        sess.pump(0.0)
        time.sleep(0.05)
        t0 = time.monotonic()
        sess.close()
        elapsed = time.monotonic() - t0
        assert elapsed < 1.5, f"stalled stream close took {elapsed:.2f}s"

        # Immediate pump() + close() race: must not wait out the 2 s join timeout
        sess2 = adapter2.new_session()
        sess2.feed_text("hi")
        sess2.pump(0.0)
        t1 = time.monotonic()
        sess2.close()
        imm = time.monotonic() - t1
        assert imm < 0.5, f"immediate abort waited {imm:.2f}s"

        # Closing adapter while choose() is blocked raises "adapter closed" (not silent im_end) and drains abort
        before_aborts = len(stalled.aborted)
        sess3 = adapter2.new_session()
        sess3.feed_text("hi")
        choose_err: list[BaseException] = []
        th = threading.Thread(target=lambda: _capture(lambda: sess3.choose(0.0), choose_err), daemon=True)
        th.start()
        time.sleep(0.08)
        adapter2.close()
        th.join(timeout=3.0)
        assert not th.is_alive() and choose_err and "adapter closed" in str(choose_err[0]), choose_err
        assert len(stalled.aborted) > before_aborts, "adapter.close() did not drain backend abort"

        # Transport read timeout on non-terminal stream still sends /abort_request to backend
        adapter_to = RemoteAdapter(stalled.url, TapeThinker(TAPE), timeout=0.2)
        try:
            before_to = len(stalled.aborted)
            sess4 = adapter_to.new_session()
            sess4.feed_text("hi")
            try:
                sess4.choose(0.0)
                raise AssertionError("expected read timeout")
            except RuntimeError as exc:
                assert "Timeout" in str(exc) or "failed" in str(exc), exc
            deadline = time.monotonic() + 2.0
            while len(stalled.aborted) <= before_to and time.monotonic() < deadline:
                time.sleep(0.02)
            assert len(stalled.aborted) > before_to, "transport read timeout did not abort backend request"
        finally:
            adapter_to.close()
    finally:
        stalled._release_stall.set()
        adapter2.close()
        stalled.close()

    # Premature HTTP EOF without [DONE] or finish_reason raises (on any read) and aborts backend
    trunc = FakeEngine(TapeThinker(TAPE), truncate_after=1)
    ad_t = RemoteAdapter(trunc.url, TapeThinker(TAPE), timeout=5.0)
    try:
        st = ad_t.new_session()
        st.feed_text("hi")
        try:
            for _ in range(3):
                st.feed_ids([st.choose(0.0)])
            raise AssertionError("expected premature EOF error")
        except RuntimeError as exc:
            assert "terminal" in str(exc) or "failed" in str(exc), exc
        deadline = time.monotonic() + 2.0
        while not trunc.aborted and time.monotonic() < deadline:
            time.sleep(0.02)
        assert trunc.aborted, "premature EOF did not send /abort_request"
    finally:
        ad_t.close()
        trunc.close()

    # Terminal finish_reason followed by stalled response finishes immediately without waiting for EOF or abort RPC
    hang = FakeEngine(TapeThinker(TAPE), stall_after_finish=True)
    ad_h = RemoteAdapter(hang.url, TapeThinker(TAPE), max_new_tokens=2, timeout=30.0)
    try:
        sh = ad_h.new_session()
        sh.feed_text("hi")
        t_start = time.monotonic()
        for _ in range(4):  # 2 tokens per stream -> both streams hit length finish_reason then stall HTTP
            tok = sh.choose(0.0)
            sh.feed_ids([tok])
        sh.close()
        hang_dt = time.monotonic() - t_start
        assert hang_dt < 1.5 and ad_h.streams_started == 2 and not hang.aborted, (hang_dt, ad_h.stats(), hang.aborted)
    finally:
        hang._release_stall.set()
        ad_h.close()
        hang.close()

    # once() cleans up its temporary stream even when server stalls without terminal frame after token 0
    once_eng = FakeEngine(TapeThinker(TAPE), stall_without_finish=True)
    ad_o = RemoteAdapter(once_eng.url, TapeThinker(TAPE), timeout=30.0)
    try:
        so = ad_o.new_session()
        so.feed_text("hi")
        t_once = time.monotonic()
        assert so.once() is not None
        once_dt = time.monotonic() - t_once
        deadline = time.monotonic() + 2.0
        while not once_eng.aborted and time.monotonic() < deadline:
            time.sleep(0.02)
        assert once_dt < 1.5 and once_eng.aborted and not ad_o._active_streams, (once_dt, once_eng.aborted)
    finally:
        once_eng._release_stall.set()
        ad_o.close()
        once_eng.close()
    return {"cumulative": "ok", "stalled_abort_s": round(elapsed, 3), "immediate_abort_s": round(imm, 3),
            "post_finish_stall_s": round(hang_dt, 3), "once_stall_s": round(once_dt, 3)}


def _capture(fn, out: list) -> None:
    try:
        fn()
    except BaseException as exc:
        out.append(exc)


def main() -> None:
    cut = check_same_as_local(max_new_tokens=7)  # streams cut by the engine's length cap continue
    out = {**check_same_as_local(), "cut_streams": cut["streams"], **check_cancel(), **check_audio(),
           **check_catch_up(), **check_engine_abort(), **check_refusals(), **check_length_continue_during_wait(),
           **check_cumulative_and_stalled_abort()}
    print("dual engine smoke: ok (scripted models)", out)


if __name__ == "__main__":
    main()
