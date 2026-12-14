"""The Fish realtime client against a local mock OpenAI-Realtime server (no network beyond localhost).

The mock replies deterministically: ``session.created`` on connect, ``session.updated`` echoing the requested
format and turn detection, a VAD that reports ``speech_started`` on the first non-silent frame and ``speech_stopped``
after five silent ones (then starts a reply, as a server VAD does), and replies that say "A" and end 0.3 s after
``response.created`` unless the client cancels them first.

The client is run on three items (a clip with a typed question, an audio-only clip, and a two-clip conversation with
an assistant text turn and a typed question). The test checks the current client's answers and requests, and, when
the git history has it, runs the client as it was before its session layer moved to ``realtime_session.py``
(``OLD_COMMIT``) on the same items and requires the same requests and the same recorded rows.
"""

from __future__ import annotations

import asyncio
import base64
import concurrent.futures
import hashlib
import importlib
import json
import math
import shutil
import struct
import subprocess
import sys
import threading
import wave
from pathlib import Path

import pytest

from fish_realtime_eval.clients import _options, make_client
from fish_realtime_eval.items import Item

ROOT = Path(__file__).resolve().parent.parent
OLD_COMMIT = "c55d404c139b421b8c5d0497d57a7e9d8b7cabcb"
OLD_DIR = "evals/audio_understanding/fish_realtime_eval/clients"
OLD_PACKAGE = "old_realtime_clients"

# The client section of configs/duplex/fish_realtime.yaml (api_key and url point at the mock).
FISH_CLIENT = {
    "type": "fish_realtime",
    "model": "realtime-1-mini",
    "turn_detection": "semantic_vad",
    "eagerness": "auto",
    "chunk_ms": 100,
    "settle_s": 1.0,
    "auto_reply_wait_s": 4.0,
    "max_triggers": 2,
    "trigger_instructions": "Please answer the question.",
    "max_concurrent": 5,
    "max_retries": 3,
    "answer_timeout_s": 300,
}
API_KEY = "test-key"
ANSWER = "A"
STOP_AFTER_SILENT_FRAMES = 5
REPLY_S = 0.3


# --- mock server ----------------------------------------------------------------

class _MockSession:
    def __init__(self, ws, trace):
        self.ws = ws
        self.trace = trace
        self.received = 0  # audio bytes appended so far
        self.speaking = False
        self.silent = 0
        self.voice_end = 0
        self.speech = 0
        self.replies = 0
        self.active = {}  # response id -> completion task
        self.session = {"id": "sess_mock", "type": "realtime",
                        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000},
                                            "turn_detection": {"type": "semantic_vad", "eagerness": "auto"}}}}

    async def emit(self, **event):
        await self.ws.send(json.dumps(event))

    async def run(self):
        from websockets.exceptions import ConnectionClosed

        try:
            await self.emit(type="session.created", session=self.session)
            async for message in self.ws:
                event = json.loads(message)
                self.trace["events"].append(event)
                await self.on_event(event)
        except ConnectionClosed:
            pass
        except Exception as exc:  # noqa: BLE001 - reported by the test
            self.trace["error"] = repr(exc)
        finally:
            for task in self.active.values():
                task.cancel()

    async def on_event(self, event):
        kind = event.get("type")
        if kind == "session.update":
            requested = event["session"]
            self.session["audio"]["input"].update(
                {k: v for k, v in requested["audio"]["input"].items() if k in ("format", "turn_detection")})
            if requested.get("instructions"):
                self.session["instructions"] = requested["instructions"]
            await self.emit(type="session.updated", session=self.session)
        elif kind == "input_audio_buffer.append":
            await self.on_audio(base64.b64decode(event["audio"]))
        elif kind == "conversation.item.create":
            item = event["item"]
            await self.emit(type="conversation.item.added", item=item)
            await self.emit(type="conversation.item.done", item=item)
        elif kind == "conversation.item.delete":
            await self.emit(type="conversation.item.deleted", item_id=event["item_id"])
        elif kind == "response.create":
            await self.start_reply((event.get("response") or {}).get("metadata"))
        elif kind == "response.cancel":
            rid = event["response_id"]
            task = self.active.pop(rid, None)
            if task is None:
                await self.emit(type="error", error={"type": "invalid_request_error",
                                                     "code": "response_cancel_not_active", "message": rid})
                return
            task.cancel()
            await self.emit(type="response.done", response={"id": rid, "status": "cancelled",
                                                            "output": [{"id": f"item_{rid}", "type": "message"}]})

    async def on_audio(self, pcm):
        start = self.received
        self.received += len(pcm)
        if any(pcm):
            if not self.speaking:
                self.speaking, self.speech = True, self.speech + 1
                await self.emit(type="input_audio_buffer.speech_started", audio_start_ms=start // 32,
                                item_id=f"user_{self.speech}")
            self.silent, self.voice_end = 0, self.received
            return
        if not self.speaking:
            return
        self.silent += 1
        if self.silent >= STOP_AFTER_SILENT_FRAMES:
            self.speaking = False
            user_item = f"user_{self.speech}"
            await self.emit(type="input_audio_buffer.speech_stopped", audio_end_ms=self.voice_end // 32,
                            item_id=user_item)
            await self.emit(type="input_audio_buffer.committed", item_id=user_item)
            await self.emit(type="conversation.item.done", item={"id": user_item, "type": "message", "role": "user"})
            await self.start_reply(None)

    async def start_reply(self, metadata):
        self.replies += 1
        rid = f"resp_{self.replies}"
        await self.emit(type="response.created", response={"id": rid, "status": "in_progress", "metadata": metadata})
        await self.emit(type="response.output_item.added", response_id=rid, output_index=0,
                        item={"id": f"item_{rid}", "type": "message", "role": "assistant"})
        self.active[rid] = asyncio.create_task(self.finish(rid, metadata))

    async def finish(self, rid, metadata):
        await asyncio.sleep(REPLY_S)
        self.active.pop(rid, None)
        where = {"response_id": rid, "item_id": f"item_{rid}", "output_index": 0, "content_index": 0}
        await self.emit(type="response.output_audio_transcript.delta", delta=ANSWER, **where)
        await self.emit(type="response.output_audio_transcript.done", transcript=ANSWER, **where)
        await self.emit(type="response.done", response={
            "id": rid, "status": "completed", "metadata": metadata,
            "output": [{"id": f"item_{rid}", "type": "message"}],
            "usage": {"total_tokens": 12, "input_tokens": 10, "output_tokens": 2}})


class MockRealtimeServer:
    """A mock OpenAI-Realtime server on 127.0.0.1 in its own thread; ``traces`` holds one record per connection."""

    def __init__(self):
        self.traces = []
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)

    def __enter__(self):
        from websockets.asyncio.server import serve

        async def start():
            return await serve(self._handler, "127.0.0.1", 0, max_size=None)

        self.thread.start()
        self.server = asyncio.run_coroutine_threadsafe(start(), self.loop).result(10)
        self.url = f"ws://127.0.0.1:{self.server.sockets[0].getsockname()[1]}/v1/realtime"
        return self

    def __exit__(self, *exc):
        async def stop():
            self.server.close()
            await self.server.wait_closed()

        asyncio.run_coroutine_threadsafe(stop(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)

    async def _handler(self, ws):
        trace = {"path": ws.request.path, "authorized": ws.request.headers.get("Authorization") == f"Bearer {API_KEY}",
                 "events": []}
        self.traces.append(trace)
        await _MockSession(ws, trace).run()


# --- items and comparison -----------------------------------------------------------

def _tone(path: Path, hz: float, seconds: float) -> str:
    rate = 16000
    frames = b"".join(struct.pack("<h", int(8000 * math.sin(2 * math.pi * hz * i / rate)))
                      for i in range(int(rate * seconds)))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(frames)
    return str(path)


def _items(audio):
    return [
        Item(key="question", input_audio=audio["a"], prompt_text="Which tone is this? Answer A or B."),
        Item(key="audio_only", input_audio=audio["b"]),
        Item(key="conversation", metadata={"few_shot_turns": [
            {"role": "user", "audio_path": audio["c"]},
            {"role": "assistant", "text": "Noted."},
            {"role": "user", "audio_path": audio["d"], "text": "Was the second tone higher? Answer A or B."},
        ]}),
    ]


def _requests(trace):
    """What the client sent: silent microphone frames dropped (their count follows wall time), audio frames
    reduced to their length and a digest, every other event whole."""
    events, sizes = [], set()
    for event in trace["events"]:
        if event.get("type") == "input_audio_buffer.append":
            pcm = base64.b64decode(event["audio"])
            sizes.add(len(pcm))
            if any(pcm):
                events.append({"type": event["type"], "bytes": len(pcm), "sha1": hashlib.sha1(pcm).hexdigest()})
            continue
        events.append(event)
    return {"path": trace["path"], "authorized": trace["authorized"], "frame_bytes": sorted(sizes),
            "events": events, "error": trace.get("error")}


def _row(item):
    """The recorded row without wall-clock values."""
    meta = json.loads(json.dumps(item.metadata))
    meta.pop("latency_ms")
    rt = meta["fish_realtime"]
    for key in ("session_s", "audio_end_s", "answered_s", "pacing_ratio", "pacing_excess_s"):
        rt.pop(key)
    rt["responses"] = [{k: v for k, v in r.items() if k != "created_t"} for r in rt["responses"]]
    rt["errors"] = [{k: v for k, v in e.items() if k != "t"} for e in rt["errors"]]
    # [session time, audio_start_ms, audio_end_ms]: a later clip's start follows the silence streamed before it
    rt["speech_segments"] = [s[2] - s[1] for s in rt["speech_segments"]]
    return {"hyp_text": item.hyp_text, "metadata": meta}


def _old_client(tmp_path, monkeypatch):
    """The client package as of OLD_COMMIT, importable as OLD_PACKAGE; None if git does not have it."""
    sources = {}
    for name in ("fish_realtime", "higgs_realtime", "moss_live"):
        try:
            sources[name] = subprocess.run(["git", "show", f"{OLD_COMMIT}:{OLD_DIR}/{name}.py"], cwd=ROOT,
                                           capture_output=True, check=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError):
            return None
    package = tmp_path / "old" / OLD_PACKAGE
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    for name, text in sources.items():
        text = text.replace("from fish_realtime_eval.clients import higgs_realtime as H",
                            f"from {OLD_PACKAGE} import higgs_realtime as H")
        text = text.replace("from fish_realtime_eval.clients.moss_live import", f"from {OLD_PACKAGE}.moss_live import")
        (package / f"{name}.py").write_text(text)
    monkeypatch.syspath_prepend(str(tmp_path / "old"))
    for name in [m for m in sys.modules if m == OLD_PACKAGE or m.startswith(OLD_PACKAGE + ".")]:
        monkeypatch.delitem(sys.modules, name)
    return importlib.import_module(f"{OLD_PACKAGE}.fish_realtime")


def _run(infer, items):
    with MockRealtimeServer() as server:
        infer(server.url)(items)
    return sorted((_requests(t) for t in server.traces), key=lambda r: json.dumps(r, sort_keys=True)), \
        {item.key: _row(item) for item in items}


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="the client decodes audio with ffmpeg")
def test_fish_realtime_client_against_mock_server(tmp_path, monkeypatch):
    audio = {name: _tone(tmp_path / f"{name}.wav", hz, seconds)
             for name, hz, seconds in (("a", 440, 1.0), ("b", 660, 1.25), ("c", 550, 1.0), ("d", 880, 1.5))}

    def section(url):
        return {**FISH_CLIENT, "api_key": API_KEY, "url": url}

    def new(url):
        return make_client(section(url))

    old_module = _old_client(tmp_path, monkeypatch)

    def old(url):
        config = old_module.FishRealtimeConfig(**_options(old_module.FishRealtimeConfig, section(url)))
        return lambda items: old_module.infer_with_fish_realtime(items, config)

    runs = [new] + ([old] if old_module is not None else [])
    with concurrent.futures.ThreadPoolExecutor(len(runs)) as pool:
        results = list(pool.map(lambda infer: _run(infer, _items(audio)), runs))

    requests, rows = results[0]
    assert {key: row["hyp_text"] for key, row in rows.items()} == {"question": ANSWER, "audio_only": ANSWER,
                                                                   "conversation": ANSWER}
    sources = {key: row["metadata"]["fish_realtime"]["answer_source"] for key, row in rows.items()}
    assert sources == {"question": "requested", "audio_only": "auto", "conversation": "requested"}
    assert all(row["metadata"]["status"] == "ok" and row["metadata"]["attempts"] == 1 for row in rows.values())
    flows = sorted([e["type"] for e in r["events"] if e["type"] != "input_audio_buffer.append"] for r in requests)
    question = ["session.update", "response.cancel", "conversation.item.delete", "conversation.item.create",
                "response.create"]
    conversation = (["session.update", "response.cancel", "conversation.item.delete", "conversation.item.create"]
                    + question[1:])
    assert flows == sorted([question, ["session.update"], conversation])
    for r in requests:
        assert r["path"] == "/v1/realtime?model=realtime-1-mini" and r["authorized"] and r["error"] is None
        assert r["frame_bytes"] == [3200]
    update = requests[0]["events"][0]
    assert update == {"type": "session.update", "session": {
        "type": "realtime", "fish": {"clock": "wall"},
        "audio": {"input": {"format": {"type": "audio/pcm", "rate": 16000},
                            "turn_detection": {"type": "semantic_vad", "eagerness": "auto"}}}}}

    if old_module is None:
        pytest.skip(f"the pre-refactor client ({OLD_COMMIT[:7]}) is not in this checkout's git history")
    old_requests, old_rows = results[1]
    assert requests == old_requests
    assert rows == old_rows
