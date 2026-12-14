"""Realtime1-Mini behind an OpenAI-compatible ``/v1/chat/completions`` (vLLM-Omni, SGLang-Omni): one streamed step.

The model hears the caller's raw audio, one ``input_audio`` part per caller turn; nothing is transcribed. It thinks
first (never spoken), then says text and / or calls tools.
"""

from __future__ import annotations

import base64
import json
import uuid
from dataclasses import dataclass

import aiohttp
import numpy as np

from .audio import for_model
from .rawtext import RawText


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str                # a JSON object as text


@dataclass
class Event:
    """``kind``: "thinking" (progress only), "text", "tool_start" (a call's name is known), "calls" (the step's calls)."""

    kind: str
    text: str = ""
    calls: tuple[ToolCall, ...] = ()


class Thinker:
    def __init__(self, http: aiohttp.ClientSession, base_url: str, model: str, api_key: str | None = None,
                 temperature: float = 0.6, max_tokens: int = 8192, think: bool = True,
                 server_parses: bool = False) -> None:
        """Thinking and tool calls are cut out of the model's text here (``RawText``), so the server needs no parsers; what a
        server has parsed already is taken as it comes. ``server_parses``: it has parsers for both and is asked to use them."""
        self.http, self.url, self.model = http, base_url.rstrip("/") + "/chat/completions", model
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        # top_p and top_k are sent along because serving frameworks bring defaults of their own
        self.options = {"temperature": temperature, "top_p": 1.0, "top_k": -1, "max_tokens": max_tokens,
                        "skip_special_tokens": False, "chat_template_kwargs": {"enable_thinking": think}}
        self.think, self.server_parses = think, server_parses
        self.server_cuts_thinking = server_parses        # or as soon as it is seen to

    async def step(self, history: list[dict], tools: list[dict]):
        """One model step over ``history`` as ``Event``s. Closing the generator cancels the request."""
        body = {"model": self.model, "messages": [_message(m) for m in history], "stream": True, **self.options}
        if tools:
            body["tools"] = tools
            if not self.server_parses:
                body["tool_choice"] = "none"             # vLLM: the tools stay in the prompt, the calls in the text
        calls: dict[int, ToolCall] = {}
        raw = RawText(tools, self.think and not self.server_cuts_thinking)
        timeout = aiohttp.ClientTimeout(total=None, sock_connect=10, sock_read=120)
        async with self.http.post(self.url, json=body, headers=self.headers, timeout=timeout) as reply:
            if reply.status != 200:
                raise RuntimeError(f"agent model: HTTP {reply.status}: {(await reply.text())[:300]}")
            async for line in reply.content:
                line = line.strip()
                if not line.startswith(b"data:") or line == b"data: [DONE]":
                    continue
                data = json.loads(line[5:])
                if data.get("error"):
                    raise RuntimeError(f"agent model: {str(data['error'])[:300]}")
                for choice in data.get("choices") or []:
                    delta = choice.get("delta") or {}
                    if delta.get("reasoning_content") or delta.get("reasoning"):
                        raw.thinking, self.server_cuts_thinking = False, True      # the server has a reasoning parser
                        yield Event("thinking")
                    text, name = raw.push(delta.get("content") or "")
                    if raw.thinking:
                        yield Event("thinking")
                    if text:
                        yield Event("text", text)
                    if name:
                        yield Event("tool_start", name)
                    for part in delta.get("tool_calls") or []:
                        call = calls.setdefault(part.get("index", 0), ToolCall("", "", ""))
                        function = part.get("function") or {}
                        call.id = part.get("id") or call.id
                        call.arguments += function.get("arguments") or ""
                        if function.get("name") and not call.name:
                            call.name = function["name"]
                            yield Event("tool_start", call.name)
        if raw.rest():
            yield Event("text", raw.rest())
        for name, arguments in raw.calls():
            calls[len(calls)] = ToolCall("", name, json.dumps(arguments, ensure_ascii=False))
        if calls:
            for i, call in calls.items():
                call.id, call.arguments = call.id or f"call_{uuid.uuid4().hex[:20]}", call.arguments or "{}"
            yield Event("calls", calls=tuple(calls[i] for i in sorted(calls)))


def audio_turn(pcm: np.ndarray, rate: int) -> dict:
    """A caller's turn as a message of the history."""
    data = base64.b64encode(for_model(pcm, rate)).decode("ascii")
    return {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}]}


def _message(m: dict) -> dict:
    if m.get("calls"):
        return {"role": "assistant", "content": m["content"], "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}} for c in m["calls"]]}
    return m
