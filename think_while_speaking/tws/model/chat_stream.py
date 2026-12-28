"""Streamed ``POST /v1/chat/completions`` SSE reader used by ``tws.model.openai_chat``.

Handles:
- Formulation (``<think>``) streams: both raw inline ``</think>`` (with ``stop=["</think>"]``)
  and servers running ``--reasoning-parser`` (``delta.reasoning_content`` / ``delta.reasoning``);
- Articulation (answer) streams: hard-blocks ``<tool_call>`` / ``<function=`` / ``delta.tool_calls``
  while F is still thinking (``allow_tools=False``), and parses both raw ``<tool_call>`` blocks
  and structured ``delta.tool_calls`` on final answer turns (``allow_tools=True``) without leaking
  tool markup into TTS.
"""

from __future__ import annotations

import asyncio, json, threading, time
from typing import Callable, Sequence

import aiohttp

from tws.model.chat_format import IM_END_TAG, THINK_CLOSE_TAG, build_chat_payload, hold_suffix
from tws.model.tools import RawToolParser, ToolCall, finalize_tool_calls


class ChatStream:
    """One streamed ``/v1/chat/completions`` request on ``adapter._loop``."""

    def __init__(self, adapter, ids: list[int], audio: list[str], temperature: float,
                 max_new_tokens: int | None = None, tools: Sequence[dict] = (), server_parses: bool = False,
                 turn_meta: dict[int, dict] | None = None, allow_tools: bool = False,
                 raw_parser: RawToolParser | None = None, top_p: float | None = None,
                 seed: int | None = None, stream_usage: bool = False) -> None:
        self.adapter = adapter
        self.ids: list[int] = []
        self.tool_calls: tuple[ToolCall, ...] = ()
        self.tool_blocked = False
        self.usage: dict | None = None
        self.finished = self._backend_done = self.length_cut = self.aborted = False
        self.ended_at: float | None = None
        self.error: str | None = None
        self._buf, self._saw_reasoning, self._closed_think = "", False, False
        self._unsettled = ""  # end of the text so far, tokenized again with what follows it
        self._server_parses, self._stream_usage, self._flushed = bool(server_parses), bool(stream_usage), False
        self.cond, self._done_ev = threading.Condition(), threading.Event()
        self._task: asyncio.Task | None = None
        payload, self._is_think = build_chat_payload(
            adapter, ids, audio, temperature, max_new_tokens or adapter.max_new_tokens,
            tools=tools, server_parses=server_parses, turn_meta=turn_meta,
            top_p=top_p, seed=seed, stream_usage=stream_usage)
        self._allow_tools = bool(allow_tools and tools and not self._is_think)
        self._block_tools = bool(tools and not allow_tools and not self._is_think)
        self._raw_tools = raw_parser if raw_parser is not None else (
            RawToolParser(tools) if (self._allow_tools or self._block_tools) else None)
        self._delta_calls: dict[int, list[str]] = {}
        adapter.streams_started += 1
        if not adapter._register_stream(self, self._start(payload)):
            self._mark_finished(error="adapter closed")

    def _mark_finished(self, error: str | None = None) -> None:
        with self.cond:
            if error and self.error is None and not self.aborted:
                self.error = error
            if not self.finished:
                self.finished, self.ended_at = True, time.monotonic()
            self.cond.notify_all()
        self.adapter._unregister_stream(self)
        self._done_ev.set()

    async def _start(self, payload: dict) -> None:
        if self.aborted or self.adapter._closed:
            self._backend_done = True
            self._mark_finished(error=None if self.aborted else "adapter closed")
            return
        self._task = asyncio.create_task(self._read(payload))
        self._task.add_done_callback(self._on_task_done)

    def _on_task_done(self, task: asyncio.Task) -> None:
        err = None
        if task.cancelled():
            if not self.aborted:
                err = "adapter closed"
        else:
            exc = task.exception()
            if exc is not None and not self.aborted:
                err = f"{type(exc).__name__}: {exc}"
        self._mark_finished(error=err)

    def _emit_ids(self, new_ids: list[int], length_cut: bool = False) -> None:
        with self.cond:
            if new_ids:
                self.ids += new_ids
            if length_cut:
                self.length_cut = True
            self.cond.notify_all()

    async def _read(self, payload: dict) -> None:
        try:
            if self.aborted:
                return
            http = await self.adapter._ensure_http()
            timeout = aiohttp.ClientTimeout(total=None, sock_connect=10.0, sock_read=self.adapter.timeout)
            async with http.post(self.adapter.chat_url, json=payload, headers=self.adapter.headers,
                                 timeout=timeout) as r:
                if r.status != 200:
                    self._backend_done = True
                    raise RuntimeError(f"HTTP {r.status}: {(await r.text())[:300]}")
                buf = b""
                async for chunk in r.content.iter_any():
                    if self.aborted or self._backend_done:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        raw_line, buf = buf.split(b"\n", 1)
                        self._handle_line(raw_line.rstrip(b"\r"))
                        if self.aborted or self._backend_done:
                            break
                    if self.aborted or self._backend_done:
                        break
                if buf and not self.aborted and not self._backend_done:
                    self._handle_line(buf.rstrip(b"\r"))
                if not self.aborted and not self._backend_done:
                    raise RuntimeError("chat stream ended before terminal frame")
        except asyncio.CancelledError:
            if not self.aborted:
                self._mark_finished(error="adapter closed")
            raise
        except Exception as e:
            if not self.aborted:
                self._mark_finished(error=f"{type(e).__name__}: {e}")
        finally:
            self._mark_finished()

    def _handle_line(self, line: bytes) -> None:
        if not line.startswith(b"data:"):
            return
        data_bytes = line[5:].strip()
        if not data_bytes:
            return
        if data_bytes == b"[DONE]":
            if not self._flushed:
                self._flush_tail(finish_reason="stop", stop_reason=None)
                self._flushed = True
            self._backend_done = True
            return
        d = json.loads(data_bytes)
        if d.get("error"):
            self._backend_done = True
            raise RuntimeError(str(d["error"])[:500])
        if isinstance(d.get("usage"), dict):
            self.usage = dict(d["usage"])
            if hasattr(self.adapter, "record_usage"):
                self.adapter.record_usage(self.usage, is_think=self._is_think)
            if self._flushed:
                self._backend_done = True
                return
        for choice in d.get("choices") or ():
            delta = choice.get("delta") or {}
            self._push_delta(delta)
            if self._backend_done:
                return
            fr = choice.get("finish_reason")
            if fr:
                if fr == "abort":
                    self._backend_done = True
                    raise RuntimeError(f"backend aborted generation: {choice.get('stop_reason') or d}")
                if not self._flushed:
                    self._flush_tail(finish_reason=fr, stop_reason=choice.get("stop_reason"))
                    self._flushed = True
                if not (self._stream_usage and self.usage is None):
                    self._backend_done = True
                return

    def _ids(self, text: str = "", last: bool = False) -> list[int]:
        """Token ids of streamed ``text``, the same ids whatever way the server cut it into deltas: the end
        of the text so far waits in ``_unsettled`` for the text after it, and ``last`` hands it out."""
        text = self._unsettled + text
        if last or not text:
            self._unsettled = ""
            return self.adapter.tokenize(text) if text else []
        ids, self._unsettled = self.adapter.split_stable(text)
        return ids

    def _push_delta(self, delta: dict) -> None:
        sp = self.adapter.special
        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        content = delta.get("content") or ""
        if self._is_think:
            if reasoning:
                self._saw_reasoning = True
                self._emit_ids(self._ids(reasoning))
            if self._server_parses and delta.get("tool_calls"):
                self._closed_think = self._backend_done = True
                self._emit_ids(self._ids(last=True) + [sp.think_close])
                return
            if content:
                if self._saw_reasoning or self._server_parses:
                    self._closed_think = self._backend_done = True
                    self._emit_ids(self._ids(last=True) + [sp.think_close])
                    return
                self._buf += content
                if THINK_CLOSE_TAG in self._buf:
                    before, _, _ = self._buf.partition(THINK_CLOSE_TAG)
                    self._buf = ""
                    self._closed_think = self._backend_done = True
                    self._emit_ids(self._ids(before, last=True) + [sp.think_close])
                    return
                if IM_END_TAG in self._buf:
                    before, _, _ = self._buf.partition(IM_END_TAG)
                    self._buf = ""
                    self._backend_done = True
                    self._emit_ids(self._ids(before, last=True) + [sp.im_end])
                    return
                safe, self._buf = hold_suffix(self._buf, (THINK_CLOSE_TAG, IM_END_TAG))
                if safe:
                    self._emit_ids(self._ids(safe))
            return
        ended = False
        if content:  # before the calls of the same delta: its words belong with the words before them
            self._buf += content
            ended = IM_END_TAG in self._buf
            if ended:
                safe, self._buf = self._buf.partition(IM_END_TAG)[0], ""
            else:
                safe, self._buf = hold_suffix(self._buf, (IM_END_TAG,))
            if safe:
                self._emit_answer(safe)
            if self._backend_done:
                return
        if delta.get("tool_calls"):
            tail, self._buf = self._buf, ""
            self._finish_answer_tools(tail, finalize=False)  # a call starts: the words before it are complete
            if self._block_tools:
                self.tool_blocked = self._backend_done = True
                return
            if self._allow_tools:
                for part in delta["tool_calls"]:
                    slot = self._delta_calls.setdefault(part.get("index", 0), ["", "", ""])
                    fn = part.get("function") or {}
                    slot[0] = part.get("id") or slot[0]
                    slot[1] = fn.get("name") or slot[1]
                    slot[2] += fn.get("arguments") or ""
        if ended:
            self._finish_answer_tools()
            self._backend_done = True

    def _emit_answer(self, text: str) -> None:
        if self._raw_tools is None:
            self._emit_ids(self._ids(text))
            return
        words, _ = self._raw_tools.push(text)
        if words or self._raw_tools.calling:  # no word follows the start of a call: the last ones go out now
            self._emit_ids(self._ids(words, last=self._raw_tools.calling))
        if self._raw_tools.calling and self._block_tools:
            self.tool_blocked = self._backend_done = True

    def _finish_answer_tools(self, tail: str = "", *, finalize: bool = True, length_cut: bool = False) -> None:
        """Hand out every word still held (``tail``, the raw parser's, the unsettled end) as one text."""
        rest = tail
        if self._raw_tools is not None:
            words = self._raw_tools.push(tail)[0] if tail else ""
            if self._raw_tools.calling:
                rest = words
                if self._block_tools:
                    self.tool_blocked = self._backend_done = True
            else:
                rest, self._raw_tools.text = words + self._raw_tools.rest(), ""
        ids = self._ids(rest, last=True)
        if ids or length_cut:
            self._emit_ids(ids, length_cut=length_cut)
        if finalize and self._allow_tools and not self.tool_calls:
            self.tool_calls = finalize_tool_calls(self._delta_calls, self._raw_tools)

    def _flush_tail(self, finish_reason: str | None, stop_reason) -> None:
        sp = self.adapter.special
        tail, self._buf = self._buf, ""
        if self._is_think:
            out = self._ids(tail, last=True)
            if not self._closed_think and (stop_reason == THINK_CLOSE_TAG or (
                    (self._saw_reasoning or self._server_parses) and finish_reason in ("stop", "tool_calls"))):
                out.append(sp.think_close)
                self._closed_think = True
            self._emit_ids(out, length_cut=(finish_reason == "length"))
            return
        self._finish_answer_tools(tail, finalize=(finish_reason != "length"), length_cut=(finish_reason == "length"))

    def get(self, i: int, check: Callable[[], None]) -> int | None:
        with self.cond:
            while len(self.ids) <= i and not self.finished:
                self.cond.wait(0.005)
                check()
            if self.error:
                raise RuntimeError(f"chat stream failed: {self.error}")
            return self.ids[i] if i < len(self.ids) else None

    def abort(self, join_timeout: float = 0.0) -> None:
        need_async = False
        with self.cond:
            if not self.aborted:
                self.aborted = True
                need_async = not self.finished
                self.cond.notify_all()
        if need_async and not self.adapter._schedule(self._abort_async()):
            self._mark_finished()
        if join_timeout > 0:
            self._done_ev.wait(timeout=join_timeout)

    async def _abort_async(self) -> None:
        if self._task is not None and not self._task.done():
            self._task.cancel()
        else:
            self._mark_finished()
