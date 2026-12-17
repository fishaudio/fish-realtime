"""OpenAI Realtime GA protocol framing mixin for ``RealtimeSession``.

Keeps audio deltas, transcript deltas, ``function_call`` items, and ``response.done`` strictly
ordered through ``Playout`` and serialized by ``self.sending`` (aligned with
``realtime/fish_duplex/session.py``).
"""

from __future__ import annotations

import base64
import contextlib
import json
from typing import Sequence

import numpy as np

from tws.dual.realtime_wire import Reply, Response, new_id
from tws.model.tools import ToolCall


class RealtimeProto:
    """Protocol event helpers mixed into ``RealtimeSession``."""

    async def send(self, kind: str, **fields) -> None:
        if not self.ws.closed:
            with contextlib.suppress(ConnectionError):
                await self.ws.send_str(json.dumps({"type": kind, "event_id": new_id("event"), **fields}))

    def _view(self) -> dict:
        return {
            "id": self.id, "object": "realtime.session", "type": "realtime", "output_modalities": ["audio"],
            "instructions": self.instructions, "tool_choice": "auto",
            "tools": [{"type": "function", **t["function"]} for t in self.tools],
            "audio": {
                "input": {"format": self.wire_in.view(), "turn_detection": {"type": "semantic_vad"}},
                "output": {"format": self.wire_out.view()},
            },
        }

    def _response(self, r: Reply) -> Response:
        if r.response is None:
            resp = r.response = Response()

            async def created() -> None:
                async with self.sending:
                    if resp.cancelled:
                        return
                    self.on_air = resp
                    await self.send("response.created", response={"id": resp.id, "object": "realtime.response",
                                                                  "status": "in_progress", "output": []})
            self.playout.event(created)
        return r.response

    def _message(self, r: Reply, text: str) -> dict:
        resp = self._response(r)
        if resp.message is None:
            msg = resp.message = {"id": new_id("item"), "response": resp, "index": len(resp.items),
                                  "words": [], "open": False}
            place = {"response_id": resp.id, "output_index": msg["index"]}

            async def opened() -> None:
                async with self.sending:
                    if resp.cancelled or self.on_air is not resp:
                        return
                    msg["open"] = True
                    await self.send("response.output_item.added", **place, item={
                        "id": msg["id"], "type": "message", "role": "assistant", "status": "in_progress", "content": []})
                    await self.send("response.content_part.added", **place, item_id=msg["id"], content_index=0,
                                    part={"type": "audio", "transcript": ""})
            self.playout.event(opened)
        msg = resp.message
        if text:
            async def words() -> None:
                async with self.sending:
                    if resp.cancelled or self.on_air is not resp:
                        return
                    msg["words"].append(text)
                    await self.send("response.output_audio_transcript.delta", response_id=resp.id, item_id=msg["id"],
                                    output_index=msg["index"], content_index=0, delta=text)
            self.playout.event(words)
        return msg

    async def _send_audio(self, msg: dict, pcm: np.ndarray) -> None:
        resp = msg["response"]
        async with self.sending:
            if resp.cancelled or self.on_air is not resp:
                return
            await self.send("response.output_audio.delta", response_id=resp.id, item_id=msg["id"],
                            output_index=msg["index"], content_index=0,
                            delta=base64.b64encode(self.wire_out.encode(pcm)).decode("ascii"))

    async def _send_calls(self, resp: Response, calls: Sequence[ToolCall]) -> None:
        """Emit ``function_call`` output items into the active response (caller holds ``self.sending``)."""
        for call in calls:
            item = {"id": new_id("item"), "type": "function_call", "call_id": call.id, "name": call.name}
            place = {"response_id": resp.id, "output_index": len(resp.items) + (resp.message is not None)}
            at = {**place, "item_id": item["id"], "call_id": call.id}
            resp.items.append({**item, "status": "completed", "arguments": call.arguments})
            await self.send("response.output_item.added", **place, item={**item, "status": "in_progress", "arguments": ""})
            await self.send("response.function_call_arguments.delta", **at, delta=call.arguments)
            await self.send("response.function_call_arguments.done", **at, name=call.name, arguments=call.arguments)
            await self.send("response.output_item.done", **place, item=resp.items[-1])

    def _close_response(self, r: Reply, resp: Response) -> None:
        r.response = None
        if not resp.closing:
            resp.closing = True
            self._end_response(resp)

    def _end_response(self, resp: Response) -> None:
        if resp.closing and not resp.filling:
            self.playout.event(lambda: self._finish(resp, "completed"))

    async def _finish(self, resp: Response, status: str, reason: str | None = None) -> None:
        async with self.sending:
            if self.on_air is not resp:
                return
            self.on_air = None
            output, msg = list(resp.items), resp.message
            if msg is not None and msg["open"]:
                transcript = "".join(msg["words"])
                place = {"response_id": resp.id, "output_index": msg["index"]}
                at = {**place, "item_id": msg["id"], "content_index": 0}
                item = {"id": msg["id"], "type": "message", "role": "assistant",
                        "status": "completed" if status == "completed" else "incomplete",
                        "content": [{"type": "output_audio", "transcript": transcript}]}
                await self.send("response.output_audio.done", **at)
                await self.send("response.output_audio_transcript.done", **at, transcript=transcript)
                await self.send("response.content_part.done", **at, part={"type": "audio", "transcript": transcript})
                await self.send("response.output_item.done", **place, item=item)
                output.insert(msg["index"], item)
            details = {"status_details": {"type": status, "reason": reason}} if status != "completed" else {}
            await self.send("response.done", response={"id": resp.id, "object": "realtime.response",
                                                       "status": status, "output": output, "usage": None, **details})
