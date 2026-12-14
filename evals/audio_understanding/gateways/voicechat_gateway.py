"""NVIDIA NemotronLabs VoiceChat 11B full-duplex evaluation gateway (OpenAI chat-completions face).

VoiceChat (nvidia/NVIDIA-NemotronLabs-VoiceChat-11B; NeMo Speech branch nemotron-labs-voicechat) reads
one user audio channel in 80 ms frames and writes the agent's text channel frame by frame (a text
token or a pad per frame; a TTS head speaks that text). Its user side is audio only. This gateway plays
each chat request as one user-channel recording through the checkpoint's own step functions
(DuplexSTTModel._init_inference / fusion / forward, greedy, the same calls offline_inference makes)
and returns the agent's text. The TTS head only consumes the text and never feeds back, so it is not
run; the speech LLM runs in bf16 (the speech encoder in fp32) instead of the offline script's fp32.

How a request is played (plain mode, the protocol of the Sage and MiniCPM-o gateways):

* System prompt: SYSTEM_PROMPT below, a neutral assistant prompt built from the model card's own
  prompt sentences (ASCII, as the card requires). The request's system message, if any, is ignored.
* User audio goes into the user channel as is (16 kHz mono). Text in a user turn (the MMAU, MMAR,
  MMSU question and options) is spoken by a fixed TTS voice (spoken_text.py: Fish Audio
  s2-pro, cached) and placed after the turn's audio, after a 0.4 s gap.
* While the user channel carries a user turn, the agent channel is forced to pad (the model listens
  and cannot answer part of a clip).
* An assistant turn in the history (AudioMC) is written into the agent channel the way the model
  writes its own turns (seen on its sample: <s>, then one text token per frame, then pads while the
  speech plays, </s> when it would have finished): <s>, the text tokens, pads up to the speaking time
  at --words-per-s, </s>, over a silent user channel.
* After the final user turn the model is free. If it has not started speaking after
  --auto-wait-s, "Please answer the question." is spoken (TTS) into the user channel, at most
  --max-triggers times.
* Answer = the agent text after the final user turn (after the last trigger, if any), up to its </s>
  (or --idle-stop-s of silence after it spoke, or --max-answer-s).
* No answer after the last trigger: HTTP 422 "no answer after N requests" (decoding is greedy, so the
  client does not retry it; other failures are 5xx and retried).

Frames are only run through the LLM where the model is free; forced frames just extend the input
(the model runs without a KV cache, recomputing the full prefix each free step, as its offline code does).

Delegation mode (requests whose model ends in "+delegate"; the worker needs --backend-url). The model calls
tools on its own function channel (a second output head; NeMo Speech's real-time server declares them
with session.update "tools" and returns results with conversation.item.create). Played here with the
checkpoint's own function-calling path, as NeMo's real-time code does it
(NemotronVoicechatInferenceWrapper._run_fc_async_steps, the blocking mode):

* System prompt: SYSTEM_PROMPT plus one `delegate` tool (DELEGATE_TOOL, the description the Higgs
  delegation runs declares), rendered with the checkpoint's own function-calling template
  (examples/speechlm2/function_calling/template.jinja).
* <SPECIAL_20> (start of a tool call) on the function channel at a free frame starts a call. From the
  next frame the user channel is paused: each frame is inserted into the timeline with a silent user
  frame (the encoder output of 1 s of zeros, frame 0, as the reference caches it) and the agent channel
  forced to pad. The model writes the call until <SPECIAL_21> (end of call; at most --max-call-frames).
* The call (<TOOLCALL>[{"name": "delegate", "arguments": {"objective": ...}}]</TOOLCALL>) goes to the
  backend through minicpmo_duplex_gateway.ask_backend (the same prompt and settings as the Venus,
  Sage-Interaction, MOSS-Live and Higgs delegation runs: DeepSeek-V4.1-Flash, thinking on, at most
  180 characters, 420 s timeout, temperature 0.3, three attempts). The result is forced into the
  function channel, one token per inserted frame, as <TOOL_RESPONSE>[{"result": "..."}]</TOOL_RESPONSE>
  (the JSON-object form of the model's training data and of NeMo's built-in tools); then one more
  inserted frame lets the model close the response (<SPECIAL_22> expected), and the user channel
  resumes where it stopped.
* A backend that fails all three attempts is answered with {"error": "The task failed."}, as the Higgs
  run answers "The task failed.", and the item is scored on what the model then says. A tool name other
  than delegate gets {"error": "Unknown tool."}; a call beyond --backend-max-delegations gets
  {"error": "I can't take on another task right now."} without asking the backend (the Higgs strings),
  and from then on <SPECIAL_20> is masked. A call text that is not valid JSON goes to the backend as is.
  A call with no <SPECIAL_21> within --max-call-frames is abandoned (nothing returned).
* After a call starts, no "Please answer the question." is spoken. After a result the model gets
  --delegate-reply-wait-s to start speaking. The answer is what it says after the latest result; if it
  stays silent, the answer is what it said before (all of the answer window), and with nothing said the
  request fails with 422 (final, not retried), as in plain mode.
* When an answer ends (</s> or --idle-stop-s of silence) and a call is still allowed, the model keeps
  running --delegate-start-wait-s for a call announced at the end of a reply (Higgs's
  delegate_start_wait_s); speech in that window is not added to the answer.

    python voicechat_gateway.py worker --checkpoint DIR --nemo-dir SPEECH_REPO --port 19910
    python voicechat_gateway.py proxy --workers http://h:19910,http://h:19911 --port 19900
"""


import argparse
import asyncio
import json
import logging
import os
import sys
import threading
import time
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from minicpmo_duplex_gateway import ask_backend, parse_turns  # noqa: E402  (shared with the other gateways)
from spoken_text import CACHE_DIR, FishTTS, render_for_speech  # noqa: E402

LOG = logging.getLogger("voicechat_gateway")
SR = 16000
FRAME = 1280  # 80 ms at 16 kHz
MODEL_ID = "nemotronlabs-voicechat-11b"
TRIGGER = "Please answer the question."
SYSTEM_PROMPT = (
    "You are a helpful voice assistant. Your job is to be helpful and harmless and have engaging "
    "conversations in English. Be clear and direct, especially when answering yes or no questions and "
    "multiple-choice questions. DO NOT interrupt the user when they are speaking, let them finish their "
    "turn before answering."
)
# Delegation mode: the tool the Higgs delegation-mode session declares (fish_realtime_eval/clients/higgs_realtime.py
# delegate_tool), same name, description and parameters.
DELEGATE_TOOL = {
    "name": "delegate",
    "description": (
        "Hand a task to a stronger text-only expert that works in the background, for questions that "
        "need careful reasoning, knowledge or calculation. The expert cannot hear the audio: put the "
        "full question, any answer options, and everything relevant you heard into `objective`. Its "
        "short answer comes back as the result; then tell the user the answer."
    ),
    "parameters": {
        "type": "object",
        "properties": {"objective": {"type": "string",
                                     "description": "The complete, self-contained task for the expert."}},
        "required": ["objective"],
    },
}
TASK_FAILED = "The task failed."
UNKNOWN_TOOL = "Unknown tool."
CAPPED = "I can't take on another task right now."


def parse_call(text: str) -> tuple:
    """(name, objective, parsed) of one call text, as NeMo's run_fc_offline_inference parses it: the
    <TOOLCALL>...</TOOLCALL> body is a JSON list (or object) of {"name", "arguments"}; the first call is
    used. Text that does not parse goes to the backend as is, for the only tool."""
    body = text.replace("<SPECIAL_20>", "").replace("<SPECIAL_21>", "").strip()
    if "<TOOLCALL>" in body:
        body = body.split("<TOOLCALL>", 1)[1]
    body = body.split("</TOOLCALL>", 1)[0].strip()
    try:
        calls = json.loads(body)
        call = calls[0] if isinstance(calls, list) else calls
        name = str(call.get("name") or "")
        arguments = call.get("arguments", call.get("parameters", {}))
        if isinstance(arguments, str):
            arguments = json.loads(arguments) if arguments.strip().startswith("{") else {"objective": arguments}
        objective = arguments.get("objective") if isinstance(arguments, dict) else None
        if objective is None:
            objective = json.dumps(arguments, ensure_ascii=False)
        return name, str(objective), True
    except (ValueError, TypeError, AttributeError, IndexError, KeyError):
        return DELEGATE_TOOL["name"], body, False


def tool_response(payload: dict) -> str:
    return "<TOOL_RESPONSE>[" + json.dumps(payload, ensure_ascii=False) + "]</TOOL_RESPONSE>"


def frames(seconds: float) -> int:
    return int(round(seconds * SR / FRAME))


class VoiceChat:
    """One loaded checkpoint; requests run one at a time."""

    def __init__(self, checkpoint: str, nemo_dir: str, tts: FishTTS, args, backend: dict | None = None) -> None:
        sys.path.insert(0, nemo_dir)
        import numpy as np
        import torch
        from nemo.collections.speechlm2.inference.utils.offline_voicechat import load_hf_config
        from nemo.collections.speechlm2.models.nemotron_voicechat import NemotronVoiceChat

        self.np, self.torch, self.tts, self.args = np, torch, tts, args
        model = NemotronVoiceChat(load_hf_config(checkpoint))
        stt = model.stt_model
        model.tts_model = None  # the speech head only reads the text channel; not used here
        del model
        stt.eval()
        for name, child in stt.named_children():
            if name != "perception":
                child.to(torch.bfloat16)
        stt.to("cuda")
        perception_forward = stt.perception.forward

        def perception_bf16(*a, **k):
            out = perception_forward(*a, **k)
            return tuple(x.to(torch.bfloat16) if torch.is_tensor(x) and x.is_floating_point() else x for x in out)

        stt.perception.forward = perception_bf16
        self.stt = stt
        tok = stt.tokenizer
        self.pad, self.bos, self.eos = stt.text_pad_id, stt.text_bos_id, stt.text_eos_id
        ids = [tok.bos_id] + tok.text_to_ids(SYSTEM_PROMPT) + [tok.eos_id]
        self.prompt = torch.tensor(ids, dtype=torch.long, device="cuda").unsqueeze(0)
        self.prompt_len = torch.tensor([len(ids)], dtype=torch.long, device="cuda")
        self.backend = backend
        if backend is not None:  # delegation mode
            from nemo.collections.speechlm2.inference.utils.offline_voicechat import render_fc_system_prompt

            template = os.path.join(nemo_dir, "examples/speechlm2/function_calling/template.jinja")
            self.fc_system_prompt = render_fc_system_prompt(template, SYSTEM_PROMPT, [DELEGATE_TOOL])
            fc_ids = [tok.bos_id] + tok.text_to_ids(self.fc_system_prompt) + [tok.eos_id]
            self.fc_prompt = torch.tensor(fc_ids, dtype=torch.long, device="cuda").unsqueeze(0)
            self.fc_prompt_len = torch.tensor([len(fc_ids)], dtype=torch.long, device="cuda")
            self.sotc, self.eotc, self.eotr = stt._get_function_call_special_tokens()
            with torch.inference_mode():  # the silent user frame of a paused channel (reference: 1 s, frame 0)
                silence = stt.perception(input_signal=torch.zeros(1, SR, device="cuda"),
                                         input_signal_length=torch.tensor([SR], device="cuda"),
                                         return_encoder_emb=True)[0]
            self.silence = silence[:, 0:1].clone()
            LOG.info("delegation mode: prompt %d tokens, call markers %s/%s/%s", len(fc_ids), self.sotc, self.eotc,
                     self.eotr)
        self.lock = threading.Lock()
        self.last_failed = None
        self._pieces: dict[int, bool] = {}
        LOG.info("ready: pad %s bos %s eos %s, prompt %d tokens, gpu %.1f GB", self.pad, self.bos, self.eos,
                 len(ids), torch.cuda.memory_allocated() / 2**30)

    # ---- timeline -------------------------------------------------------------------------------
    def build(self, turns: list[dict]):
        """User-channel waveform, forced agent tokens per audio frame, and the free start frame."""
        np, a = self.np, self.args
        wave, forced = [np.zeros(int(a.lead_s * SR), np.float32)], {}
        pos = len(wave[0])
        last = len(turns) - 1
        for index, turn in enumerate(turns):
            if turn["role"] == "user":
                start = pos
                parts = []
                if turn["audio"] is not None:
                    parts.append(turn["audio"].astype(np.float32))
                if turn["text"]:
                    if parts:
                        parts.append(np.zeros(int(a.text_gap_s * SR), np.float32))
                    parts.append(self.tts.speak(render_for_speech(turn["text"])))
                for part in parts:
                    wave.append(part)
                    pos += len(part)
                end = -(-pos // FRAME)  # frame after the turn's last sample
                for k in range(start // FRAME, end):
                    forced[k] = self.pad
                if index == last:
                    return wave, forced, end, pos
                gap = np.zeros(int(a.turn_gap_s * SR), np.float32)
                wave.append(gap)
                pos += len(gap)
                for k in range(end, -(-pos // FRAME)):
                    forced[k] = self.pad
            else:  # assistant text, teacher-forced at the model's pace
                text = turn["text"].strip()
                ids = self.stt.tokenizer.text_to_ids(text)
                k0 = -(-pos // FRAME)
                speech = max(len(ids), frames(len(text.split()) / a.words_per_s))
                seq = [self.bos] + ids + [self.pad] * (speech - len(ids)) + [self.eos] + [self.pad] * frames(a.turn_gap_s)
                for i, token in enumerate(seq):
                    forced[k0 + i] = token
                n = (k0 + len(seq)) * FRAME - pos
                wave.append(np.zeros(n, np.float32))
                pos += n
        raise ValueError("the conversation must end with a user turn")

    # ---- decoding -------------------------------------------------------------------------------
    def run(self, turns: list[dict], delegate: bool = False) -> tuple[str, dict]:
        with self.lock, self.torch.inference_mode():
            return self._run(turns, delegate)

    def _encode(self, wave, prompt, prompt_len):
        torch = self.torch
        signal = torch.from_numpy(self.np.concatenate(wave)).to(prompt.device).unsqueeze(0)
        lens = torch.tensor([signal.shape[1]], device=prompt.device)
        return self.stt._init_inference(signal, lens, 0, None, prompt, prompt_len)

    def _run(self, turns, delegate=False):
        np, torch, a, stt = self.np, self.torch, self.args, self.stt
        prompt, prompt_len = (self.fc_prompt, self.fc_prompt_len) if delegate else (self.prompt, self.prompt_len)
        wave, forced, free_from, end_sample = self.build(turns)
        trigger = self.tts.speak(TRIGGER)
        wait = frames(a.auto_wait_s)
        # Versions of the answer window: plain silence, and with 1..max_triggers spoken triggers.
        tail_s = a.auto_wait_s * (a.max_triggers + 1) + a.max_answer_s + len(trigger) / SR * a.max_triggers + 2
        versions, trig_frames = [], []
        for n in range(a.max_triggers + 1):
            tail, at = [], free_from * FRAME - end_sample
            tail.append(np.zeros(at, np.float32))
            frames_n, cursor = [], free_from
            for _ in range(n):
                tail.append(np.zeros(wait * FRAME, np.float32))
                cursor += wait
                start = cursor
                tail.append(trigger)
                cursor = start + -(-len(trigger) // FRAME)
                tail.append(np.zeros(cursor * FRAME - (start * FRAME + len(trigger)), np.float32))
                frames_n.append((start, cursor))
            used = sum(len(x) for x in tail)
            tail.append(np.zeros(int(tail_s * SR) - used + at, np.float32))
            versions.append(wave + tail)
            trig_frames.append(frames_n)
        state = self._encode(versions[0], prompt, prompt_len)
        alt = [None] + [self._encode(v, prompt, prompt_len)["audio_embeds"] for v in versions[1:]]
        P = int(prompt_len.item())
        if delegate and state["use_cache"]:
            raise RuntimeError("tool calls insert frames, which needs the no-cache decoding of the Nemotron LLM")
        stats = {"frames": 0, "free_frames": 0, "forced_frames": 0, "triggers": 0, "first_token_s": None,
                 "ended": None, "tool_tokens": 0, "audio_s": round(end_sample / SR, 2)}
        if delegate:
            stats.update(delegations=[], calls_started=0, inserted_frames=0, masked_calls=0,
                         first_token_after_result_s=None, answer_source=None)
        answer, after, spoke, idle, version = [], [], False, 0, 0
        window_start = free_from
        ans = None
        # Delegation mode: frames inserted by tool calls (k stays the frame of the original timeline), whether a
        # call has started (no more triggers), results delivered, where the user channel resumed after the
        # latest call, and the end of the window in which a call may still start after the answer ended.
        shift, called, delivered, reply_from, grace_until, pending = 0, False, 0, None, None, None
        t = 0
        while t + 1 < state["T"]:
            t += 1
            k = t - P - shift
            gen_text, gen_fn = state["gen_text"], state["gen_function"]
            if k < 0 or k in forced or self._in_trigger(k, trig_frames[version]):
                self._fill(t, state)
                token = self.pad if k < 0 or k not in forced else forced[k]
                gen_text[:, t] = token
                if gen_fn is not None:
                    gen_fn[:, t] = self.pad
                stats["forced_frames"] += k >= 0
                continue
            if (k >= free_from and not spoke and not called and version < a.max_triggers
                    and k - window_start >= wait):
                # silent for auto_wait_s: switch the rest of the user channel to the version with one more trigger
                version += 1
                stats["triggers"] += 1
                state["audio_embeds"][:, t:] = alt[version][:, t:]
                window_start = trig_frames[version][-1][1]
                self._fill(t, state)
                gen_text[:, t] = self.pad
                if gen_fn is not None:
                    gen_fn[:, t] = self.pad
                continue
            ans = stt._step_inference(t, state, ans, None)
            stats["free_frames"] += 1
            token = int(gen_text[0, t])
            function = int(gen_fn[0, t]) if gen_fn is not None else self.pad
            if function != self.pad:
                stats["tool_tokens"] += 1
            if k < window_start:
                continue
            ended = None
            if grace_until is None:
                if token == self.eos and spoke:
                    ended = "eos"
                elif token not in (self.pad, self.bos, self.eos) and not self._control(token):
                    if not spoke:
                        if stats["first_token_s"] is None:
                            stats["first_token_s"] = round((k - window_start) * FRAME / SR, 2)
                        if delivered and stats["first_token_after_result_s"] is None:
                            stats["first_token_after_result_s"] = round((k - reply_from) * FRAME / SR, 2)
                    spoke, idle = True, 0
                    answer.append(token)
                    if delivered:
                        after.append(token)
                elif spoke:
                    idle += 1
                    if idle >= frames(a.idle_stop_s):
                        ended = "silence"
                if ended is None and k - (window_start if reply_from is None else reply_from) >= frames(a.max_answer_s):
                    ended = "length"
                if ended is None and called and not spoke and k - reply_from >= frames(a.delegate_reply_wait_s):
                    ended = "silent_after_call"
            if delegate and function == self.sotc:
                if stats["calls_started"] > a.backend_max_delegations:
                    gen_fn[:, t] = self.pad  # masked after the capped call
                    stats["masked_calls"] += 1
                else:
                    stats["calls_started"] += 1
                    called = True
                    last, info = self._call(state, t, stats["calls_started"])
                    info["k"] = k
                    stats["delegations"].append(info)
                    shift += last - t
                    stats["inserted_frames"] += last - t
                    t = last
                    reply_from = k + 1  # the user channel resumes at the next original frame
                    if info.get("delivered"):
                        delivered += 1
                        after = []
                    spoke, idle, grace_until, pending = False, 0, None, None
                    continue
            if grace_until is not None:
                if k >= grace_until:
                    stats["ended"] = pending
                    break
                continue
            if ended is not None:
                if (delegate and ended in ("eos", "silence") and stats["calls_started"] < a.backend_max_delegations
                        and frames(a.delegate_start_wait_s) > 0):
                    grace_until, pending = k + frames(a.delegate_start_wait_s), ended  # a call may still follow
                    continue
                stats["ended"] = ended
                break
        stats["frames"] = t - P - shift
        stats["ended"] = stats["ended"] or pending or "length"
        if delegate and called:
            if delivered and after:
                answer, stats["answer_source"] = after, "after_result"
            else:
                stats["answer_source"] = "earlier_reply_" + ("silent_after_result" if delivered else "no_result")
        if not answer:
            self.last_failed = {**stats, "error": "no answer"}
            if delegate and called:
                # The Venus gateway's texts for the same two cases, read as model silence (silent_after_delegation): a result was delivered, or the call never got one.
                raise NoAnswer("no answer: silent after the delegation result and nothing said before it" if delivered
                               else "no answer: the session ended before a delegation result was delivered (the "
                                    "tool call was never completed) and nothing was said before it")
            raise NoAnswer(f"no answer after {stats['triggers']} requests")
        stats["answer_tokens"] = len(answer)
        return stt.tokenizer.ids_to_text(answer).strip(), stats

    def _call(self, state, t: int, number: int) -> tuple[int, dict]:
        """The tool call whose <SPECIAL_20> was predicted at frame t (see the module docstring): the call
        frames, the backend, the result frames and the closing frame, all inserted after t. Returns the last
        inserted frame and the call's record."""
        a, stt, pad = self.args, self.stt, self.pad
        info = {"call": number, "delivered": False}
        started = time.monotonic()
        call, closed, n = [], False, 0
        while n < a.max_call_frames:
            t, n = t + 1, n + 1
            self._insert(state, t)
            stt._step_inference(t, state, None, None)
            self._mute(state, t)
            token = int(state["gen_function"][0, t])
            if token == self.eotc:
                closed = True
                break
            if token == self.sotc:
                call = []  # a restarted call (the reference resets its call tokens)
            elif token != pad:
                call.append(token)
        text = stt.tokenizer.ids_to_text(call) if call else ""
        info.update(call_frames=n, call_text=text[:800])
        if not closed:
            info["status"] = "abandoned"
            return t, info
        name, objective, parsed = parse_call(text)
        info.update(name=name, objective=objective[:600], parsed=parsed)
        if number > a.backend_max_delegations:
            payload, info["status"] = {"error": CAPPED}, "capped"
        elif name != DELEGATE_TOOL["name"]:
            payload, info["status"] = {"error": UNKNOWN_TOOL}, "unknown_tool"
        else:
            try:
                content, got = ask_backend(self.backend, f"t{number}", objective)
                payload, info["status"] = {"result": content}, "completed"
                info.update(content=content, attempts=got["attempts"], format=got["format"])
            except Exception as exc:  # noqa: BLE001 - three attempts failed: the model hears that the task failed
                payload, info["status"] = {"error": TASK_FAILED}, "failed"
                info["error"] = str(exc)[:1000]  # ask_backend redacts the key
        info["seconds"] = round(time.monotonic() - started, 3)
        ids = stt.tokenizer.text_to_ids(tool_response(payload))
        for token in ids:  # the result, forced into the function channel
            t += 1
            self._insert(state, t)
            state["gen_function"][:, t] = token
            self._fill(t, state)
        t += 1  # one free function-channel frame to close the result
        self._insert(state, t)
        stt._step_inference(t, state, None, None)
        self._mute(state, t)
        closing = int(state["gen_function"][0, t])
        info.update(response_tokens=len(ids), closed_with=stt.tokenizer.ids_to_tokens([closing])[0], delivered=True)
        return t, info

    def _insert(self, state, t: int) -> None:
        """Insert frame t into the timeline: a silent user frame, pad on the agent, user-text and function
        channels (the user channel is paused during a tool call)."""
        torch = self.torch

        def ins(x, row):
            return torch.cat([x[:, :t], row, x[:, t:]], dim=1)

        state["audio_embeds"] = ins(state["audio_embeds"], self.silence.to(state["audio_embeds"].dtype))
        state["input_embeds"] = ins(state["input_embeds"], torch.zeros_like(state["input_embeds"][:, :1]))
        for key in ("gen_text", "gen_asr", "gen_function"):
            if state.get(key) is not None:
                state[key] = ins(state[key], torch.full_like(state[key][:, :1], self.pad))
        mask = state["is_prompt_position_mask"]
        state["is_prompt_position_mask"] = ins(mask, torch.zeros_like(mask[:, :1]))
        state["T"] += 1

    def _mute(self, state, t: int) -> None:
        """Agent (and user-text) channel forced to pad on an inserted frame, as _run_fc_async_steps does."""
        state["gen_text"][:, t] = self.pad
        if state.get("gen_asr") is not None:
            state["gen_asr"][:, t] = self.pad

    def _control(self, token: int) -> bool:
        """<SPECIAL_n> control tokens (silence, tool-call markers) are not spoken text."""
        if token not in self._pieces:
            piece = self.stt.tokenizer.ids_to_tokens([token])[0]
            self._pieces[token] = isinstance(piece, str) and piece.startswith("<") and piece.endswith(">")
        return self._pieces[token]

    @staticmethod
    def _in_trigger(k: int, spans) -> bool:
        return any(s <= k < e for s, e in spans)

    def _fill(self, t: int, state) -> None:
        """Input embedding of frame t without running the LLM (what _step_inference builds first)."""
        stt = self.stt
        agent = stt.embed_tokens(state["gen_text"][:, t - 1]).unsqueeze(1)
        agent, _ = stt._apply_embedding_transformations(agent, None)
        function = None
        if stt.use_function_head:
            function = stt.embed_tokens(state["gen_function"][:, t - 1]).unsqueeze(1)
        state["input_embeds"][:, t:t + 1] = stt.fusion_module(
            agent_text_embeds=agent, user_audio_embeds=state["audio_embeds"][:, t:t + 1],
            user_text_embeds=None, function_embeds=function,
        )


class NoAnswer(RuntimeError):
    """The model stayed silent through every trigger. Decoding is greedy, so a retry would replay the same
    session: the worker answers 422 (not retried by the client) instead of 5xx."""


def worker_app(session: VoiceChat, ffmpeg: str, log_path: str | None):
    from fastapi import FastAPI, HTTPException, Request

    app = FastAPI()
    log_lock = threading.Lock()

    @app.get("/health")
    @app.get("/v1/models")
    async def health():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.json()
        request_id = uuid.uuid4().hex[:12]
        started = time.time()
        try:
            system, turns = parse_turns(body.get("messages") or [], ffmpeg)
            # Delegation mode only when asked for by name (a model name ending in "+delegate").
            delegate = str(body.get("model") or "").endswith("+delegate")
            if delegate and session.backend is None:
                raise ValueError("delegation was requested but this worker has no --backend-url")
            text, stats = await asyncio.to_thread(session.run, turns, delegate)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except Exception as exc:  # noqa: BLE001 - a 5xx lets the client retry; NoAnswer is 422
            LOG.exception("session %s failed", request_id)
            failed, session.last_failed = session.last_failed, None
            if log_path and failed:
                with log_lock, open(log_path, "a") as handle:
                    handle.write(json.dumps({**failed, "request_id": request_id, "error": str(exc)}) + "\n")
            raise HTTPException(status_code=422 if isinstance(exc, NoAnswer) else 500,
                                detail=f"{type(exc).__name__}: {exc}")
        stats.update(request_id=request_id, seconds=round(time.time() - started, 3),
                     system_prompt_ignored=bool(system), answer_chars=len(text), answer=text[:500])
        if log_path:
            with log_lock, open(log_path, "a") as handle:
                handle.write(json.dumps(stats, ensure_ascii=False) + "\n")
        return {
            "id": f"chatcmpl-{request_id}", "object": "chat.completion", "model": MODEL_ID,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "length" if stats["ended"] == "length" else "stop"}],
            "voicechat": stats,
        }

    return app


def proxy_app(workers: list[str]):
    import httpx
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse

    app = FastAPI()
    free: asyncio.Queue = asyncio.Queue()
    for url in workers:
        free.put_nowait(url.rstrip("/"))
    client = httpx.AsyncClient(timeout=httpx.Timeout(7200.0, connect=30.0))

    @app.get("/health")
    @app.get("/v1/models")
    async def health():
        return {"object": "list", "data": [{"id": MODEL_ID, "object": "model"}], "workers": len(workers)}

    @app.post("/v1/chat/completions")
    async def chat(request: Request):
        body = await request.body()
        url = await free.get()
        try:
            response = await client.post(f"{url}/v1/chat/completions", content=body,
                                         headers={"Content-Type": "application/json"})
            return JSONResponse(status_code=response.status_code, content=response.json())
        finally:
            free.put_nowait(url)

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    w = sub.add_parser("worker")
    w.add_argument("--checkpoint", required=True)
    w.add_argument("--nemo-dir", required=True, help="NeMo Speech checkout, branch nemotron-labs-voicechat")
    w.add_argument("--port", type=int, required=True)
    w.add_argument("--ffmpeg", default=os.environ.get("FFMPEG_BIN", "ffmpeg"))
    w.add_argument("--tts-cache", default=CACHE_DIR)
    w.add_argument("--lead-s", type=float, default=0.32)
    w.add_argument("--text-gap-s", type=float, default=0.4)
    w.add_argument("--turn-gap-s", type=float, default=0.48)
    w.add_argument("--words-per-s", type=float, default=2.5, help="speaking pace of teacher-forced history turns")
    w.add_argument("--auto-wait-s", type=float, default=4.0)
    w.add_argument("--max-triggers", type=int, default=2)
    w.add_argument("--idle-stop-s", type=float, default=3.2)
    w.add_argument("--max-answer-s", type=float, default=60.0)
    w.add_argument("--log", default=None, help="append per-request stats (JSONL)")
    # Delegation mode: the same backend and settings as the Venus, Sage-Interaction, MOSS-Live and Higgs runs.
    w.add_argument("--backend-url", default=None,
                   help="OpenAI-compatible base URL of the delegation backend; requests whose model ends in "
                        "'+delegate' then run with the delegate tool")
    w.add_argument("--backend-model", default="deepseek/deepseek-v4.1-flash")
    w.add_argument("--backend-key-file", default=os.path.expanduser("~/.openrouter_key"),
                   help="file holding the backend API key (read once, never logged)")
    w.add_argument("--backend-extra", default='{"reasoning": {"enabled": true}}',
                   help="extra JSON fields for the backend request (thinking on)")
    w.add_argument("--backend-max-chars", type=int, default=180)
    w.add_argument("--backend-max-tokens", type=int, default=16384)
    w.add_argument("--backend-timeout", type=float, default=420.0)
    w.add_argument("--backend-max-delegations", type=int, default=3,
                   help="calls answered per request; the next gets the capped message, later ones are masked")
    w.add_argument("--max-call-frames", type=int, default=400, help="frames a call may take to reach <SPECIAL_21>")
    w.add_argument("--delegate-reply-wait-s", type=float, default=30.0,
                   help="after a call, how long the model may stay silent before the answer is final")
    w.add_argument("--delegate-start-wait-s", type=float, default=5.0,
                   help="after an answer ends, how long a call may still start")
    p = sub.add_parser("proxy")
    p.add_argument("--workers", required=True, help="comma-separated worker base URLs")
    p.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    if args.mode == "worker":
        backend = None
        if args.backend_url:
            with open(args.backend_key_file) as handle:
                key = handle.read().strip()
            if not key:
                raise SystemExit(f"{args.backend_key_file} is empty")
            backend = {"url": args.backend_url, "model": args.backend_model, "key": key,
                       "extra": json.loads(args.backend_extra), "max_chars": args.backend_max_chars,
                       "max_tokens": args.backend_max_tokens, "timeout_s": args.backend_timeout,
                       "max_delegations": args.backend_max_delegations}
        session = VoiceChat(args.checkpoint, args.nemo_dir, FishTTS(args.tts_cache, ffmpeg=args.ffmpeg), args,
                            backend)
        uvicorn.run(worker_app(session, args.ffmpeg, args.log), host="0.0.0.0", port=args.port, log_level="warning")
    else:
        uvicorn.run(proxy_app(args.workers.split(",")), host="0.0.0.0", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
