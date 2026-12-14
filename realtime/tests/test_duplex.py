"""The duplex server against stand-ins for its three services: no GPU, no network, a few seconds.

    cd realtime && python -m pytest -q tests
"""

import asyncio
import base64
import json

import aiohttp
import numpy as np
import pytest
from aiohttp import web

from fish_duplex import server as duplex
from fish_duplex.chunker import Chunker
from fish_duplex.rawtext import RawText
from fish_duplex.session import Session, Spoken, heard
from fish_duplex.thinker import Event

TICK = 5120                                   # 16 kHz samples in 320 ms


class Services:
    """Turn detector, agent model and speech, all scripted. ``events``: {tick: [event, ...]}; ``steps``: what the model
    answers, one entry per request: (text, [(call id, name, arguments), ...])."""

    def __init__(self, events, steps, model_delay=0.0, raw=False, piece_delay=0.0, broken=0):
        """``piece_delay``: speech comes in five pieces, so many seconds apart; ``broken``: so many of the first speech
        requests break off in the middle."""
        self.events, self.steps, self.model_delay, self.raw = events, list(steps), model_delay, raw
        self.piece_delay, self.broken = piece_delay, broken
        self.requests, self.playing, self.spoken = [], [], []

    async def atd(self, request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        n = k = 0
        async for m in ws:
            if m.type == aiohttp.WSMsgType.TEXT:
                self.playing.append((k, json.loads(m.data)["value"]))
                continue
            n += len(m.data) // 2
            while n >= (k + 1) * TICK:
                if self.events.get(k) == "gone":
                    await ws.close()
                    return ws
                await ws.send_json({"type": "tick", "k": k, "end_ms": 320 * (k + 1), "token": "silent",
                                    "events": self.events.get(k, [])})
                k += 1
        return ws

    async def chat(self, request):
        self.requests.append(await request.json())
        if self.steps and self.steps[0] == "fail":
            self.steps.pop(0)
            return web.Response(status=500, text="out of memory")
        r = web.StreamResponse()
        await r.prepare(request)
        text, calls = self.steps.pop(0) if self.steps else ("Okay.", [])
        await asyncio.sleep(self.model_delay)

        async def out(delta):
            await r.write(b"data: " + json.dumps({"choices": [{"delta": delta}]}).encode() + b"\n\n")
        if self.raw:                                          # a server without parsers: everything is text
            text = f"Let me think.\n</think>\n\n{text}" + "".join(
                f"\n\n<tool_call>\n<function={name}>\n" + "".join(
                    f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in json.loads(arguments).items()) + "</function>\n</tool_call>"
                for _, name, arguments in calls)
            for i in range(0, len(text), 3):
                await out({"content": text[i:i + 3]})
            await r.write(b"data: [DONE]\n\n")
            return r
        await out({"reasoning_content": "Let me think."})
        for word in text.split():
            await out({"content": word + " "})
        for i, (call, name, arguments) in enumerate(calls):
            await out({"tool_calls": [{"index": i, "id": call, "function": {"name": name, "arguments": ""}}]})
            await out({"tool_calls": [{"index": i, "function": {"arguments": arguments}}]})
        await r.write(b"data: [DONE]\n\n")
        return r

    async def tts(self, request):
        text = (await request.json())["text"]
        self.spoken.append(text)
        r = web.StreamResponse()
        await r.prepare(request)
        self.broken -= 1
        for piece in np.array_split(np.full(int(44100 * 0.05 * len(text)), 1000, dtype="<i2"), 5):      # 50 ms a character
            await r.write(piece.tobytes())
            await asyncio.sleep(self.piece_delay)
            if self.broken >= 0:
                request.transport.abort()
                break
        return r


def check_protocol(events):
    """Responses come one after the other, each with one end and nothing after it."""
    on_air, ended = None, set()
    for e in events:
        if e["type"] == "response.created":
            assert on_air is None
            on_air = e["response"]["id"]
        elif e["type"] == "response.done":
            assert e["response"]["id"] == on_air
            ended.add(on_air)
            on_air = None
        elif "response_id" in e:
            assert e["response_id"] == on_air, (e["type"], e["response_id"] in ended)
    opened, closed = ({e["item"]["id"] for e in events if e["type"] == f"response.output_item.{k}"} for k in ("added", "done"))
    assert opened == closed or on_air
    return on_air


async def call(services, seconds, on_event=None, args=()):
    """One call of ``seconds`` of caller audio, sent faster than real time; returns the server's events."""
    stubs = web.Application()
    stubs.router.add_get("/atd", services.atd)
    stubs.router.add_post("/v1/chat/completions", services.chat)
    stubs.router.add_post("/v1/tts", services.tts)
    runner = web.AppRunner(stubs)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    main = web.AppRunner(duplex.create_app(duplex.parser().parse_args([
        "--atd-url", f"ws://127.0.0.1:{port}/atd", "--thinker-url", f"http://127.0.0.1:{port}/v1", "--tts", "fish",
        "--tts-url", f"http://127.0.0.1:{port}", *args])))
    await main.setup()
    front = web.TCPSite(main, "127.0.0.1", 0)
    await front.start()
    events = []
    async with aiohttp.ClientSession() as http, http.ws_connect(
            f"http://127.0.0.1:{front._server.sockets[0].getsockname()[1]}/v1/realtime") as ws:
        async def receive():
            async for m in ws:
                event = json.loads(m.data)
                event["at"] = sent
                events.append(event)
                if on_event:
                    await on_event(ws, event)
        sent = 0.0
        receiver = asyncio.create_task(receive())
        fmt = {"format": {"type": "audio/pcmu"}}
        await ws.send_json({"type": "session.update", "session": {"instructions": "Be brief.", "audio": {"input": fmt, "output": fmt}, "tools": [
            {"type": "function", "name": "get_order", "description": "", "parameters": {"type": "object", "properties": {}}}]}})
        for i in range(int(seconds * 50)):
            if ws.closed:
                break
            await ws.send_json({"type": "input_audio_buffer.append", "audio": base64.b64encode(b"\xff" * 160).decode()})
            sent = (i + 1) / 50
            await asyncio.sleep(0.004)
        await asyncio.sleep(0.2)
        receiver.cancel()
    await main.cleanup()
    await runner.cleanup()
    assert not [t for t in asyncio.all_tasks() if "fish_duplex" in repr(t)]      # nothing of the call lives on
    check_protocol(events)
    return events


def kinds(events, *names):
    return [e["type"] for e in events if not names or e["type"] in names]


def audio_s(events):
    return sum(len(base64.b64decode(e["delta"])) for e in events if e["type"] == "response.output_audio.delta") / 8000


def test_draft_is_played_at_the_turn_end():
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "eager"}], 8: [{"type": "turn_end"}]},
                 [("Hello there, how can I help?", [])])
    events = asyncio.run(call(s, 7))
    assert len(s.requests) == 1 and s.requests[0]["messages"][0] == {"role": "system", "content": "Be brief."}
    assert s.requests[0]["messages"][1]["content"][0]["type"] == "input_audio"
    first = next(e for e in events if e["type"] == "response.output_audio.delta")
    assert 2.88 <= first["at"] < 3.6                       # the turn ended at 2.88 s
    assert kinds(events, "response.created", "response.done") == ["response.created", "response.done"]
    assert abs(audio_s(events) - 0.05 * len("Hello there, how can I help?")) < 0.1
    assert [v for _, v in s.playing] == [True, False]


def test_resumed_drops_the_draft():
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 4: [{"type": "eager"}], 5: [{"type": "resumed"}],
                  9: [{"type": "turn_end"}]}, [("Never heard.", []), ("The real answer.", [])])
    events = asyncio.run(call(s, 7))
    assert "".join(e["delta"] for e in events if e["type"].endswith("transcript.delta")) == "The real answer."
    assert len(s.requests[1]["messages"]) == 2             # the draft's turn is gone from the history


def test_tool_call_and_holding_phrase():
    async def answer(ws, event):
        if event["type"] == "response.function_call_arguments.done":
            await ws.send_json({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": event["call_id"], "output": "shipped"}})
            await ws.send_json({"type": "response.create"})
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]},
                 [("", [("c1", "get_order", "{}")]), ("It has shipped.", [])])
    events = asyncio.run(call(s, 9, answer))
    assert len(s.requests) == 2                            # the client's response.create starts no turn of its own
    assert s.requests[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": "shipped"}
    said = [e["delta"] for e in events if e["type"].endswith("transcript.delta")]
    assert len(said) == 2 and said[1] == "It has shipped."
    order = kinds(events, "response.created", "response.function_call_arguments.done", "response.done")
    assert order.count("response.created") == order.count("response.done") == 2
    assert all(m.get("content") != said[0] for m in s.requests[1]["messages"])       # a holding phrase is no history


@pytest.mark.parametrize("raw, args", [(True, []), (False, []), (False, ["--server-parses"])])
def test_chain_of_tools_while_a_phrase_still_plays(raw, args):
    async def answer(ws, event):
        if event["type"] == "response.function_call_arguments.done":
            await ws.send_json({"type": "conversation.item.create", "item": {
                "type": "function_call_output", "call_id": event["call_id"], "output": "ok"}})
            await ws.send_json({"type": "response.create"})
    steps = [("", [("c1", "get_order", "{}")]), ("", [("c2", "get_order", "{}")]),
             ("One more thing.", [("c3", "cancel_order", "{}"), ("c4", "get_order", "{}")]), ("All done.", [])]
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]}, steps, raw=raw)
    events = asyncio.run(call(s, 12, answer, args=args))
    made = [e for e in events if e["type"] == "response.function_call_arguments.done"]
    assert [e["name"] for e in made] == ["get_order", "get_order", "cancel_order", "get_order"]
    assert len({e["call_id"] for e in made}) == 4 and (raw or made[0]["call_id"] == "c1")
    assert check_protocol(events) is None
    roles = [m["role"] for m in s.requests[-1]["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "tool"]


def test_barge_in_keeps_only_what_was_heard():
    text = "This is a long answer that goes on and on and will be cut somewhere in the middle."
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}],
                  11: [{"type": "turn_start", "start_ms": 3520}], 14: [{"type": "turn_end"}]}, [(text, []), ("Sure.", [])])
    events = asyncio.run(call(s, 8))
    done = [e["response"]["status"] for e in events if e["type"] == "response.done"]
    assert done == ["cancelled", "completed"]
    kept = s.requests[1]["messages"][2]
    assert kept["role"] == "assistant" and text.startswith(kept["content"]) and 2 <= len(kept["content"].split()) < 12


def test_sentences_and_heard_words():
    c = Chunker()
    assert c.push("Sure! That is 12.50 dollars. And ") == ["Sure! That is 12.50 dollars."] and c.flush() == ["And"]
    assert heard([Spoken("one two three four", 0, 4), Spoken("five six", 4, 2)], 5) == "one two three four five"


def test_raw_text():
    tools = [{"type": "function", "function": {"name": "book", "parameters": {"type": "object", "properties": {
        "seat": {"type": "string"}, "count": {"type": "integer"}, "meal": {"type": "boolean"}, "names": {"type": "array"},
        "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}}}}}]
    text = ("I could < say > more.\n</think>\n\nOne moment, 3 < 4.\n\n<tool_call>\n<function=book>\n<parameter=seat>\n12\n</parameter>\n"
            "<parameter=count>\n2\n</parameter>\n<parameter=meal>\nTrue\n</parameter>\n<parameter=names>\n[\"A\", \"B\"]\n</parameter>\n"
            "<parameter=note>\nnull\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=end>\n</function>\n</tool_call>")
    bare = text.replace("<tool_call>", "").replace("</tool_call>", "")        # from a server that skips special tokens
    for size, written in [(size, written) for size in (1, 2, 5, 17, 1000) for written in (text, bare)]:
        raw, words, names = RawText(tools, True), "", []
        for i in range(0, len(written), size):
            said, name = raw.push(written[i:i + size])
            words += said
            names += [name] if name else []
        assert (words + raw.rest()).strip() == "One moment, 3 < 4." and names == ["book"]
        assert raw.calls() == [("book", {"seat": "12", "count": 2, "meal": True, "names": ["A", "B"], "note": None}), ("end", {})]
    raw = RawText([], False)
    assert raw.push("Is 3 <")[0] + raw.push(" 4?")[0] + raw.push(" Yes <f")[0] + raw.rest() == "Is 3 < 4? Yes <f" and raw.calls() == []


def test_a_failed_reply_starts_again_once():
    turn = {1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]}
    s = Services(turn, ["fail", ("Here I am.", [])])
    events = asyncio.run(call(s, 6))
    assert len(s.requests) == 2 and s.requests[0]["messages"] == s.requests[1]["messages"]
    assert [e["delta"] for e in events if e["type"].endswith("transcript.delta")][-1] == "Here I am."
    s = Services(turn, ["fail", "fail", ("Too late.", [])])
    events = asyncio.run(call(s, 6))
    assert len(s.requests) == 2 and kinds(events, "error") == ["error", "error"]


def after(seconds, output):
    """Answers tool calls ``seconds`` of call time later."""
    later = []

    async def answer(ws, event):
        if event["type"] == "response.function_call_arguments.done":
            async def send():
                await asyncio.sleep(seconds / 5)           # the stand-in caller talks five times as fast as real time
                await ws.send_json({"type": "conversation.item.create", "item": {
                    "type": "function_call_output", "call_id": event["call_id"], "output": output}})
            later.append(asyncio.create_task(send()))
    return answer


def test_caller_cuts_in_while_a_tool_runs():
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}],
                  9: [{"type": "turn_start", "start_ms": 2880}], 12: [{"type": "turn_end"}]},
                 [("Let me check that order for you right now, it will not take long.", [("c1", "get_order", "{}")]), ("Fine.", [])])
    asyncio.run(call(s, 9, after(8, "shipped")))
    _, user, assistant, again = s.requests[1]["messages"]
    assert user["role"] == again["role"] == "user" and assistant["tool_calls"][0]["function"]["name"] == "get_order"
    heard_ = assistant["content"]                           # once, and cut where the caller came in
    assert "Let me check that order for you right now, it".startswith(heard_) and 3 <= len(heard_.split()) < 14


def test_slow_tool_gets_a_few_phrases():
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]},
                 [("Let me look.", [("c1", "get_order", "{}")]), ("It has shipped.", [])])
    events = asyncio.run(call(s, 20, after(12, "shipped")))
    said = [e["delta"].strip() for e in events if e["type"].endswith("transcript.delta")]
    assert said[0] == "Let me look." and said[-1] == "It has shipped." and len(said) == len(s.spoken) == 5
    assert kinds(events, "response.created") == ["response.created"] * len(kinds(events, "response.done"))


def test_call_ends_when_the_turn_detector_is_gone():
    for turn in ({4: "gone"}, {5: [{"type": "turn_end"}], 8: "gone"}):              # while the caller talks, and the agent
        s = Services({1: [{"type": "turn_start", "start_ms": 320}], **turn}, [("A long answer that is still being said.", [])])
        events = asyncio.run(call(s, 5))
        error, = [e["error"]["message"] for e in events if e["type"] == "error"]
        assert "turn detector is gone" in error


@pytest.mark.parametrize("broken", [0, 1])
def test_phrase_still_coming_in_when_the_tool_is_called(broken):
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]},
                 [("", [("c1", "get_order", "{}")]), ("It has shipped.", [])], piece_delay=0.1, broken=broken)
    events = asyncio.run(call(s, 12, after(0, "shipped")))
    assert check_protocol(events) is None and len(kinds(events, "response.done")) == 2
    assert [e["delta"] for e in events if e["type"].endswith("transcript.delta")][-1].strip() == "It has shipped."


def test_failure_while_the_agent_is_talking():
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]},
                 [("Let me check that for you, it takes a moment.", [("c1", "get_order", "{}")]), "fail", ("Done.", [])])
    events = asyncio.run(call(s, 8, after(0, "shipped")))
    assert check_protocol(events) is None and [e["response"]["status"] for e in events if e["type"] == "response.done"][-1] == "completed"
    spoken, = [m["content"] for m in s.requests[-1]["messages"] if m["role"] == "assistant"]
    assert spoken == "" or "Let me check that for you, it takes a moment.".startswith(spoken)


def test_nothing_to_say_after_a_tool_while_the_phrase_still_comes_in():
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]},
                 [("", [("c1", "get_order", "{}")]), ("", [])], piece_delay=0.1)
    events = asyncio.run(call(s, 10, after(0, "ok")))
    assert check_protocol(events) is None and len(kinds(events, "response.done")) == len(kinds(events, "response.created")) == 2


def test_session_update_in_the_middle_of_a_reply():
    async def answer(ws, event):
        if event["type"] in ("response.created", "response.function_call_arguments.done"):
            await ws.send_json({"type": "session.update", "session": {"audio": {"output": {"format": {"type": "audio/pcmu"}}}}})
        await tool(ws, event)
    tool = after(0, "ok")
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]},
                 [("", [("c1", "get_order", "{}")]), ("Here it is.", [])])
    events = asyncio.run(call(s, 8, answer, args=["--no-fillers"]))
    assert check_protocol(events) is None and len(kinds(events, "response.done")) == 2
    assert [e["delta"] for e in events if e["type"].endswith("transcript.delta")] == ["Here it is."]


@pytest.mark.parametrize("delay", [0.55, 0.6, 0.65])                        # the holding phrase for a slow model is due after 0.6 s
def test_only_one_phrase_at_a_time(delay):
    s = Services({1: [{"type": "turn_start", "start_ms": 320}], 5: [{"type": "turn_end"}]},
                 [("", [("c1", "get_order", "{}")]), ("Here it is.", [])], model_delay=delay, piece_delay=0.02)
    events = asyncio.run(call(s, 13, after(0, "ok")))
    said = [e for e in events if e["type"].endswith("transcript.delta")]
    assert said[-1]["delta"].strip() == "Here it is." and check_protocol(events) is None
    phrases = [e["at"] for e in said[:-1]]
    assert 1 <= len(phrases) <= 3 and all(b - a > 0.5 for a, b in zip(phrases, phrases[1:]))


def test_next_turn_while_the_reply_before_is_still_ending(monkeypatch):
    """The tasks of a cancelled reply may take a while to end. The caller's next turn does not wait for them, and finds the
    history in order."""
    events = []

    class Client:
        closed = False

        async def send_str(self, text):
            events.append(json.loads(text))

    class Detector:
        async def playing(self, value):
            pass

    class Model:
        async def step(self, history, tools):
            yield Event("text", "This is the answer. ")

    class Voice:
        async def stream(self, text, rate, voice):
            yield np.full(2 * rate, 1000, dtype="<i2")

    async def slow(self, tasks):
        await asyncio.sleep(0.2)

    async def scenario():
        s = Session(Client(), Detector(), Model(), Voice(), "Be brief.")
        monkeypatch.setattr(Session, "_gone", slow)

        async def hear(seconds):
            for _ in range(int(seconds * 50)):
                s.caller.push(bytes(960))
                s.playout.advance(s.now)
                await asyncio.sleep(0)
        turn = {"token": "silent", "end_ms": 320, "events": [{"type": "turn_start", "start_ms": 0}, {"type": "turn_end"}]}
        await hear(0.32)
        await s._on_tick(turn)
        await asyncio.sleep(0.05)
        await hear(1.2)
        ending = asyncio.create_task(s._stop("client_cancelled"))
        await asyncio.sleep(0.01)
        await asyncio.gather(ending, s._on_tick({**turn, "end_ms": 1280}))
        await asyncio.sleep(0.05)
        await hear(0.5)
        s.playout.close()
        return [m["role"] for m in s.history], s.history[2]["content"]
    roles, said = asyncio.run(scenario())
    assert roles[:4] == ["system", "user", "assistant", "user"] and said == "This is"
    assert check_protocol(events) and [e["response"]["status"] for e in events if e["type"] == "response.done"] == ["cancelled"]

