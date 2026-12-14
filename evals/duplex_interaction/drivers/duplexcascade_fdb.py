#!/usr/bin/env python3
"""FDB v1.0/v1.5 offline inference for DuplexCascade (SB Intuitions, arXiv 2603.09180): VAD-free cascade
Kyutai DSM-ASR -> Qwen2-7B-Instruct+LoRA micro-turn LLM -> Kyutai DSM-TTS.

Offline, event-driven simulation of the official real-time demo (github.com/sbintuitions/DuplexCascade @4289302:
server.py + web/client.js, with the two moshi-server workers of its README), in ONE process. Every component
runs its official code path / weights; only wall-clock waiting is replaced by a simulated clock on which
compute is instantaneous (compute is measured and reported; see [rtf] lines).

  ASR   kyutai/stt-1b-en_fr-candle (= config-stt-en_fr-hf.toml) run with the PyTorch `moshi` LMGen, greedy, but
        stepped like moshi-server's BatchedAsr: the browser sends 80 ms float32 frames at 24 kHz; when frame k
        arrives the model consumes frame k-1 (Rust ItemState::next_token, frame 0 -> pad), the first
        asr_delay_in_tokens-1 = 5 sampled tokens are ignored, and a Word is emitted at the first PAD/EPAD token
        after its text tokens (moshi-core asr.rs).  Word k becomes available at the end of the frame that produced it.
        No silence prefix (server.py --stt-pre-silence-s default 0).
  LLM   DuplexCascade checkpoint (Qwen2-7B-Instruct, LoRA q/v r16 a32 + trained embed/lm_head).  server.py tick
        loop: the clock starts at the first ASR word, a tick fires every overlap_window_s = 0.6 s; each tick appends
        "<|im_start|>user\n{ASR words since last tick | <|no voice|>}<|im_end|>\n<|im_start|>assistant\n" to the full
        history and runs greedy HF generate (max_new_tokens 64, eos = <|im_end|>, Qwen2 generation_config, i.e.
        repetition_penalty 1.05 applies, as in the official from_pretrained model).  Generated tokens are handled
        token by token exactly like server.py (text chunk per token -> TTS with '.' removed; <|user finish talking|>
        sets speaking; <|user is talking|>/<|user interruption|> while speaking -> TTS reset + browser 'stop';
        first <|user is thinking|> after a response -> TTS Eos).
  TTS   kyutai/tts-1.6b-en_fr via moshi-server's own Python module (rust/moshi-server/tts.py, imported read-only)
        with config-tts.toml settings (n_q 24, cfg 2.0, padding_between 1, voice
        expresso/ex03-ex01_happy_001_channel1_334s.wav as server.py requests), driven like py_module.rs: one
        websocket message per loop iteration, -1 on the first word of a connection, -2 on Eos, the channel closes
        after IS_EOS (or on Eos before any text).  Text is split into words like tts_preprocess.rs (whitespace,
        BOS on the first word).  Faithful quirks kept: the TTS only steps with >= 2 words of lookahead (so a
        reply's last words wait for the next text or an Eos), and server.py loses the text it sends to a TTS
        socket the server already closed (it reconnects, without resending).
  Play  web/client.js: received audio is queued and played back to back (start = max(arrival, end of queue));
        'stop' drops everything not yet played.  Output = that playback, exactly the input's length, 24 kHz.
        The LLM writes ~10 tokens per 0.6 s tick, far faster than speech, so the queue runs past the input end; once it
        does, synthesis for that connection is skipped (inaudible), keeping only its socket state (Eos -> closed).

Deviations: (1) the LLM runs in bf16 with LoRA merged into q/v (official: fp32 compute on the same bf16 base
weights + fp32 LoRA; ~35 GB) -- greedy argmax may flip on near-ties; (2) compute latency is not on the timeline
(offline convention, optimistic if a component is slower than real time: per-frame STT, per-tick LLM vs 0.6 s,
per-step TTS vs 80 ms are logged); (3) the PyTorch moshi implementation replaces the Rust/candle ASR (same
weights); (4) no browser resampling/jitter/output buffering.  The paper does not specify its FDB protocol
("under our simulation setting"); its Table 1 (FDB v1.0) is the only calibration point.

Writes <prefix>output.wav (24 kHz, same duration as <prefix>input.wav) and <prefix>output_tokens.json
(ASR words, per-tick LLM I/O, TTS events, compute; not output.json, which the FDB ASR step writes).

  python drivers/duplexcascade_fdb.py --model-dir DIR --qwen-config DIR --stt-dir DIR --tts-dir DIR \
      --voice-dir DIR --moshi-server-tts FILE --run-dir RESULTS/<setting>/fdb [--subsets ...] [--shard i/n]
"""
import argparse, importlib.util, math, os, random, re, sys, tempfile, time
from collections import deque
from pathlib import Path

import numpy as np
import sentencepiece
import soundfile as sf
import torch
import torchaudio
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_driver_common import add_job_args, list_jobs, tmp_path, write_json  # noqa: E402

SR, FRAME = 24000, 1920  # Kyutai/Mimi rate and the browser's 80 ms chunk
SPECIAL_TOKENS = ["<|no voice|>", "<|user is talking|>", "<|user finish talking|>", "<|user is thinking|>",
                  "<|user interruption|>", "<|user backchannel|>"]
ASSIST_SPECIAL = SPECIAL_TOKENS[1:]
ASR_DELAY = 6  # config-stt-en_fr-hf.toml asr_delay_in_tokens
LORA_SCALE = 32 / 16  # train_cfg.json lora_alpha / lora_r

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model-dir", required=True, help="sbintuitions/DuplexCascade")
ap.add_argument("--qwen-config", required=True,
                help="config.json + generation_config.json of Qwen/Qwen2-7B-Instruct (no weights needed)")
ap.add_argument("--stt-dir", required=True, help="kyutai/stt-1b-en_fr-candle")
ap.add_argument("--tts-dir", required=True, help="kyutai/tts-1.6b-en_fr")
ap.add_argument("--voice-dir", required=True, help="kyutai/tts-voices")
ap.add_argument("--voice", default="expresso/ex03-ex01_happy_001_channel1_334s.wav")  # server.py default
ap.add_argument("--moshi-server-tts", required=True,
                help="rust/moshi-server/tts.py of github.com/kyutai-labs/moshi (imported read-only)")
ap.add_argument("--overlap-window-s", type=float, default=0.6)  # server.py default (paper: dt = 0.6 s)
ap.add_argument("--max-new-tokens", type=int, default=64)  # server.py default
add_job_args(ap)
a = ap.parse_args()
TICK = int(round(a.overlap_window_s * SR))
dev = "cuda"
torch.backends.cuda.matmul.allow_tf32 = False

# ---------------------------------------------------------------- ASR (Kyutai STT 1B en/fr, candle weights)
from moshi.models import loaders, LMGen

stt_info = loaders.CheckpointInfo.from_hf_repo(
    "kyutai/stt-1b-en_fr-candle", moshi_weights=Path(a.stt_dir, "model.safetensors"),
    mimi_weights=Path(a.stt_dir, "mimi-pytorch-e351c8d8@125.safetensors"),
    tokenizer=Path(a.stt_dir, "tokenizer_en_fr_audio_8000.model"), config_path=Path(a.stt_dir, "config.json"))
assert stt_info.model_type == "stt" and max(stt_info.lm_config["delays"]) == 0
stt_mimi = stt_info.get_mimi(device=dev)
stt_tok = stt_info.get_text_tokenizer()
stt_lm = stt_info.get_moshi(device=dev, dtype=torch.bfloat16)
stt_gen = LMGen(stt_lm, temp=0.0, temp_text=0.0)  # greedy == moshi-server temperature 0.0
stt_mimi.streaming_forever(1); stt_gen.streaming_forever(1)


def run_asr(x):
    """-> list of (sample position at which the Word message exists, word text), and per-frame compute."""
    stt_mimi.reset_streaming(); stt_gen.reset_streaming()
    words, cur, prev, n_steps = [], [], None, 0
    for k in range(len(x) // FRAME):  # the browser only sends whole 1920-sample frames
        chunk = torch.from_numpy(x[k * FRAME:(k + 1) * FRAME]).to(dev)[None, None]
        codes = stt_mimi.encode(chunk)
        inp, prev = (codes if prev is None else prev), codes  # step k sees frame k-1 (step 0: init tokens)
        tok = int(stt_gen.step(inp)[0, 0, 0].item())
        n_steps += 1
        if n_steps >= ASR_DELAY:
            if tok in (0, 3):
                if cur:
                    words.append(((k + 1) * FRAME, stt_tok.decode(cur)))
                    cur = []
            else:
                cur.append(tok)
    return words


# ---------------------------------------------------------------- LLM (DuplexCascade)
import transformers
from transformers import AutoConfig, AutoTokenizer, GenerationConfig, Qwen2ForCausalLM

transformers.logging.set_verbosity_error()
tok = AutoTokenizer.from_pretrained(os.path.join(a.model_dir, "tokenizer"), use_fast=True)
tok.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
cfg = AutoConfig.from_pretrained(a.qwen_config)
cfg.vocab_size = len(tok)  # official: resize_token_embeddings(len(tokenizer)) = 151652
with torch.device(dev):
    llm = Qwen2ForCausalLM._from_config(cfg, torch_dtype=torch.bfloat16, attn_implementation="sdpa")
llm.eval()
params = dict(llm.named_parameters())
loaded, lora = set(), {}
with safe_open(os.path.join(a.model_dir, "model_state.safetensors"), "pt", device="cpu") as f:
    for k in f.keys():
        n = k.removeprefix("llm.base_model.model.")
        if ".original_module." in n:
            continue  # pre-fine-tuning embed/lm_head copies (unused at inference)
        if ".lora_A.default." in n or ".lora_B.default." in n:
            lora[n] = f.get_tensor(k)
            continue
        n = n.replace(".modules_to_save.default", "")
        params[n].data.copy_(f.get_tensor(k))
        loaded.add(n)
assert loaded == set(params), f"missing {sorted(set(params) - loaded)[:5]}"
mods = sorted({n.split(".lora_")[0] for n in lora})
assert len(mods) == 2 * cfg.num_hidden_layers
for m in mods:
    A, B = lora[m + ".lora_A.default.weight"].to(dev).float(), lora[m + ".lora_B.default.weight"].to(dev).float()
    W = params[m + ".weight"]
    W.data.copy_((W.data.float() + LORA_SCALE * (B @ A)).to(W.dtype))
del lora
llm.generation_config = GenerationConfig.from_pretrained(a.qwen_config)  # what from_pretrained gives server.py


def ids(s):
    return tok.encode(s, add_special_tokens=False)


H_USER, H_ASSIST, IM_END, IM_END_NL, NL, NO_VOICE = (ids("<|im_start|>user\n"), ids("<|im_start|>assistant\n"),
                                                    ids("<|im_end|>"), ids("<|im_end|>\n"), ids("\n"), ids("<|no voice|>"))
IM_END_ID = IM_END[0]
SPECIAL_ID = {}
for s in ASSIST_SPECIAL:
    for t in ids(s):
        SPECIAL_ID[t] = s
SKIP = set(SPECIAL_ID) | set(NO_VOICE) | set(H_USER + H_ASSIST + IM_END_NL + IM_END + NL)
BOS = tok.bos_token_id  # None for Qwen2

# ---------------------------------------------------------------- TTS (moshi-server Py module)
spec = importlib.util.spec_from_file_location("moshi_server_tts", a.moshi_server_tts)
ms_tts = importlib.util.module_from_spec(spec)
sys.dont_write_bytecode = True
spec.loader.exec_module(ms_tts)
svc = ms_tts.init(batch_size=1, config_override=dict(  # [modules.tts_py.py] of config-tts.toml
    log_folder=os.path.join(tempfile.gettempdir(), f"duplexcascade_tts_logs_{os.getuid()}"),
    hf_repo="kyutai/tts-1.6b-en_fr",
    moshi_weight=Path(a.tts_dir, "dsm_tts_1e68beda@240.safetensors"),
    mimi_weight=Path(a.tts_dir, "tokenizer-e351c8d8-checkpoint125.safetensors"),
    tokenizer=Path(a.tts_dir, "tokenizer_spm_8k_en_fr_audio.model"), config_path=Path(a.tts_dir, "config.json"),
    voice_folder=a.voice_dir, default_voice="unmute-prod-website/default_voice.wav",
    cfg_coef=2.0, padding_between=1, n_q=24, padding_bonus=0.0))
assert a.voice in svc.cross_attention_cache, f"voice {a.voice} not loaded"
tts_sp = sentencepiece.SentencePieceProcessor(os.path.join(a.tts_dir, "tokenizer_spm_8k_en_fr_audio.model"))
TTS_BOS = 1  # config-tts.toml text_bos_token
F_PCM, F_EOS, F_AR = ms_tts.MaskFlags.HAS_PCM.value, ms_tts.MaskFlags.IS_EOS.value, ms_tts.MaskFlags.AR_STEP.value
pcm_out, flags_out, code_out = np.zeros((1, FRAME), np.float32), np.zeros(1, np.int32), np.zeros((1, 33), np.int32)
BREAK = re.compile(r'<break\s+time="([0-9.]+)s"\s*/>')


def tts_words(text, conn):
    """tts_preprocess.rs Tokenizer::preprocess (one per connection: BOS on its first word)."""
    out, last = [], 0
    segs = []
    for mt in BREAK.finditer(text):
        if mt.start() > last and text[last:mt.start()].strip():
            segs.append(text[last:mt.start()])
        segs.append(float(mt.group(1)))
        last = mt.end()
    if last < len(text) and text[last:].strip():
        segs.append(text[last:].strip())
    for s in segs:
        if isinstance(s, float):
            if s > 0:
                out.append((f"<break {s}>", [3] * max(int(min(s, 10.0) * 12.5), 1)))
            continue
        s = s.replace("’", "'").replace("–", "").replace(":", " ").replace("(", "").replace(")", "")
        for w in s.split():
            t = tts_sp.encode(w)
            if not conn["bos"]:
                conn["bos"] = True
                t = [TTS_BOS] + t
            out.append((w, t))
    return out


class Playback:
    """web/client.js player: queue played back to back from arrival; 'stop' drops what is not played yet."""

    def __init__(self, n):
        self.n, self.buf, self.cursor = n, np.zeros(n, np.float32), 0
        self.first, self.recv, self.erased, self.stops = None, 0, 0, 0

    def add(self, pcm, t):
        start = max(self.cursor, t)
        if self.first is None:
            self.first = start
        if start < self.n:
            k = min(start + len(pcm), self.n) - start
            self.buf[start:start + k] = pcm[:k]
        self.cursor = start + len(pcm)
        self.recv += len(pcm)

    def stop(self, t):
        self.stops += 1
        if self.cursor > t:
            self.buf[t:min(self.cursor, self.n)] = 0
            self.erased += self.cursor - t
            self.cursor = t


class Session:
    """server.py session state: TTSClient (websocket to moshi-server tts) + playback + speaking/thinking flags."""

    def __init__(self, n):
        self.play = Playback(n)
        self.conn = None
        self.events, self.tts_text = [], []
        self.ar_steps, self.tts_s, self.n_conn = 0, 0.0, 0
        self.connect()

    def ev(self, t, e, **kw):
        self.events.append({"t": round(t / SR, 3), "ev": e, **kw})

    def connect(self):
        # TTS sampling (temp 0.6) is the only random part (ASR and LLM are greedy): reseed per connection so a
        # connection's audio does not depend on how much inaudible synthesis was skipped before it.
        self.n_conn += 1
        torch.manual_seed(a.seed + self.n_conn)
        self.conn = {"q": deque(), "init": False, "closed": False, "bos": False}

    def reset(self, t, reason):  # TTSClient.reset: audio_control stop, close, reconnect
        self.play.stop(t)
        self.ev(t, "tts_reset", reason=reason)
        self.connect()

    def send_text(self, text, send_eos, t):
        if self.conn["closed"]:  # server closed this socket after IS_EOS: send raises -> reconnect, text is lost
            self.ev(t, "text_lost_on_closed_socket", text=text, eos=send_eos)
            self.connect()
            return
        for w, tt in tts_words(text, self.conn):
            self.conn["q"].append(("text", tt))
        self.tts_text.append(text)
        if send_eos:
            self.conn["q"].append(("eos", None))
            self.ev(t, "tts_eos")
        self.pump(t)

    def send_eos(self, t):
        if self.conn["closed"]:
            self.ev(t, "eos_lost_on_closed_socket")
            self.connect()
            return
        self.conn["q"].append(("eos", None))
        self.ev(t, "tts_eos")
        self.pump(t)

    def skip(self, t):
        """Playback queue already reaches past the end of the input: nothing this connection synthesizes from now on
        can be heard (a later stop discards the connection too), so only its socket state is emulated: an Eos runs the
        TTS to IS_EOS within this same instant and closes the socket, Eos before any text closes it at once."""
        c = self.conn
        while c["q"] and not c["closed"]:
            kind, _ = c["q"].popleft()
            if kind == "text":
                c["init"] = True
            else:
                self.ev(t, "tts_closed", why="is_eos" if c["init"] else "eos_before_text", synth_skipped=True)
                c["closed"] = True
                c["q"].clear()

    def pump(self, t):
        """py_module.rs model loop for this channel until it idles; all audio becomes available at t."""
        c = self.conn
        t0 = time.perf_counter()
        for _ in range(100000):
            if c["closed"]:
                break
            if self.play.cursor >= self.play.n:
                self.skip(t)
                break
            updates = []
            if c["q"]:
                kind, tt = c["q"].popleft()
                if kind == "text":
                    updates.append((0, ([] if c["init"] else [-1]) + tt, None if c["init"] else a.voice))
                    c["init"] = True
                elif c["init"]:
                    updates.append((0, [-2], None))
                else:  # Eos before any text: the server drops the channel
                    c["closed"] = True
                    self.ev(t, "tts_closed", why="eos_before_text")
                    break
            elif not c["init"]:
                break
            svc.step(updates, pcm_out=pcm_out, flags_out=flags_out, code_out=code_out)
            fl = int(flags_out[0])
            self.ar_steps += bool(fl & F_AR)
            if fl & F_PCM:
                self.play.add(pcm_out[0].copy(), t)
            if fl & F_EOS:
                c["closed"] = True
                c["q"].clear()
                self.ev(t, "tts_closed", why="is_eos")
                break
            if not c["q"] and not fl & F_AR:
                break
        else:
            raise RuntimeError("TTS pump did not idle")
        self.tts_s += time.perf_counter() - t0


def run_llm(sess, words, n):
    history = [] if BOS is None else [BOS]
    speaking = thinking = 0
    ticks, wi, dts = [], 0, []
    if not words:
        return ticks, dts, history
    T = words[0][0] + TICK
    while T < n:
        delta = []
        while wi < len(words) and words[wi][0] < T:
            delta.append(words[wi][1]); wi += 1
        delta = " ".join(delta)
        history += H_USER + (ids(delta) if delta.strip() else NO_VOICE) + IM_END_NL + H_ASSIST
        torch.cuda.synchronize(); tg = time.perf_counter()
        inp = torch.tensor([history], dtype=torch.long, device=dev)
        with torch.no_grad():
            gen = llm.generate(input_ids=inp, attention_mask=torch.ones_like(inp), max_new_tokens=a.max_new_tokens,
                               eos_token_id=IM_END_ID, pad_token_id=IM_END_ID, do_sample=False)[0, inp.shape[1]:].tolist()
        torch.cuda.synchronize(); dt = time.perf_counter() - tg
        dts.append(dt)
        pend, prev, buf = [], "", [""]

        def flush(eos=False):
            if buf[0]:
                sess.send_text(buf[0], eos, T)
            elif eos:
                sess.send_eos(T)
            buf[0] = ""

        def take_pending():
            nonlocal pend, prev
            if pend:
                full = tok.decode(pend, skip_special_tokens=True)
                ch = full[len(prev):]
                if ch:
                    buf[0] += ch.replace(".", "")  # filter_period_for_tts
            pend, prev = [], ""

        for tid in gen:
            history.append(tid)
            if tid in SPECIAL_ID:
                s = SPECIAL_ID[tid]
                eos = s == "<|user is thinking|>" and thinking == 0
                take_pending()
                flush(eos)
                if s == "<|user finish talking|>":
                    speaking, thinking = 1, 0
                elif s == "<|user is thinking|>":
                    thinking = 1
                elif s in ("<|user interruption|>", "<|user is talking|>") and speaking == 1:
                    sess.reset(T, s)
                    speaking = 0
            elif tid in SKIP:
                if tid in IM_END or tid in IM_END_NL:
                    take_pending()
                    flush(False)
            else:
                pend.append(tid)
                full = tok.decode(pend, skip_special_tokens=True)
                ch = full[len(prev):]
                if ch:
                    buf[0] += ch.replace(".", "")
                    prev = full
                flush(False)
        ticks.append({"t": round(T / SR, 3), "user": delta, "out": tok.decode(gen), "compute_s": round(dt, 3)})
        T += TICK
    return ticks, dts, history


def load24(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    n = wav.shape[0]
    x = torch.from_numpy(wav.mean(axis=1))
    if sr != SR:
        x = torchaudio.functional.resample(x, sr, SR)  # zero-phase windowed sinc (no delay)
    n24 = int(round(n * SR / sr))
    x = x.numpy().astype(np.float32)
    x = x[:n24] if len(x) >= n24 else np.pad(x, (0, n24 - len(x)))
    return x, n, sr


print(f"[load] stt={a.stt_dir} llm={a.model_dir} (bf16, LoRA merged) tts={a.tts_dir} voice={a.voice} "
      f"tick={a.overlap_window_s}s max_new_tokens={a.max_new_tokens} rep_penalty={llm.generation_config.repetition_penalty} "
      f"mem={torch.cuda.memory_allocated() / 2**30:.1f}GiB", flush=True)

# ---------------------------------------------------------------- jobs
jobs = list_jobs(a)
print(f"[batch] {len(jobs)} jobs, shard {a.shard}", flush=True)

tot = {"dur": 0.0, "stt": 0.0, "llm": 0.0, "tts": 0.0, "frames": 0, "ar": 0}
all_ticks, t_start = [], time.time()
with torch.inference_mode():
    for k, (sub, d, pf) in enumerate(jobs):
        inp, out_wav, out_tok = d + f"{pf}input.wav", d + f"{pf}output.wav", d + f"{pf}output_tokens.json"
        if os.path.exists(out_wav) and not a.overwrite:
            continue
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
        x, n_in, sr_in = load24(inp)
        n = len(x)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        words = run_asr(x)
        torch.cuda.synchronize(); stt_s = time.perf_counter() - t0
        sess = Session(n)
        ticks, dts, history = run_llm(sess, words, n)
        llm_s = float(sum(dts))
        dur = n / SR
        comp = stt_s + llm_s + sess.tts_s
        n_fr = n // FRAME
        dts_a = np.array(dts) if dts else np.zeros(1)
        rec = {"model": "duplexcascade", "input": os.path.basename(inp), "input_s": round(n_in / sr_in, 3),
               "asr_words": [[round(p / SR, 2), w] for p, w in words],
               "ticks": ticks, "tts_events": sess.events, "tts_text": "".join(sess.tts_text),
               "audio": {"first_s": None if sess.play.first is None else round(sess.play.first / SR, 3),
                         "synthesized_s": round(sess.play.recv / SR, 3), "erased_by_stop_s": round(sess.play.erased / SR, 3),
                         "stops": sess.play.stops, "tts_ar_steps": sess.ar_steps},
               "history_tokens": len(history),
               "compute": {"stt_s": round(stt_s, 2), "stt_ms_per_frame": round(1000 * stt_s / max(n_fr, 1), 1),
                           "llm_s": round(llm_s, 2), "llm_tick_mean_s": round(float(dts_a.mean()), 3),
                           "llm_tick_max_s": round(float(dts_a.max()), 3), "llm_ticks_over_window": int((dts_a > a.overlap_window_s).sum()),
                           "tts_s": round(sess.tts_s, 2), "tts_ms_per_ar_step": round(1000 * sess.tts_s / max(sess.ar_steps, 1), 1),
                           "rtf": round(comp / dur, 3)},
               "settings": {"tick_s": a.overlap_window_s, "max_new_tokens": a.max_new_tokens, "voice": a.voice,
                            "llm_dtype": "bf16 (LoRA merged)", "seed": a.seed}}
        write_json(out_tok, rec, ensure_ascii=False, indent=1)
        sf.write(tmp_path(out_wav), np.clip(sess.play.buf, -1, 1), SR, subtype="PCM_16")
        os.replace(tmp_path(out_wav), out_wav)
        tot["dur"] += dur; tot["stt"] += stt_s; tot["llm"] += llm_s; tot["tts"] += sess.tts_s
        tot["frames"] += n_fr; tot["ar"] += sess.ar_steps
        all_ticks.extend(dts)
        nspk = sum("<|user finish talking|>" in t_["out"] for t_ in ticks)
        print(f"[{k+1}/{len(jobs)}] {inp} dur={dur:.1f}s words={len(words)} ticks={len(ticks)} finish_talking={nspk} "
              f"first_audio={rec['audio']['first_s']}s synth={rec['audio']['synthesized_s']}s erased={rec['audio']['erased_by_stop_s']}s "
              f"resets={sum(e['ev'] == 'tts_reset' for e in sess.events)} lost={sum('lost' in e['ev'] for e in sess.events)} "
              f"rtf={rec['compute']['rtf']:.3f} (stt {rec['compute']['stt_ms_per_frame']}ms/frame, llm {rec['compute']['llm_tick_mean_s']:.3f}s/tick "
              f"max {rec['compute']['llm_tick_max_s']:.3f}, tts {rec['compute']['tts_ms_per_ar_step']}ms/step) "
              f"elapsed={time.time() - t_start:.0f}s", flush=True)
if tot["dur"]:
    v = np.array(all_ticks) if all_ticks else np.zeros(1)
    print(f"[rtf] audio={tot['dur']:.0f}s rtf={(tot['stt'] + tot['llm'] + tot['tts']) / tot['dur']:.3f} "
          f"stt={1000 * tot['stt'] / max(tot['frames'], 1):.1f}ms/80ms-frame llm_tick mean={v.mean():.3f} p90={np.percentile(v, 90):.3f} "
          f"max={v.max():.3f} over_{a.overlap_window_s}s={(v > a.overlap_window_s).mean():.3f} "
          f"tts={1000 * tot['tts'] / max(tot['ar'], 1):.1f}ms/80ms-step "
          f"max_mem_alloc={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB max_mem_reserved={torch.cuda.max_memory_reserved() / 2**30:.1f}GiB",
          flush=True)
print("[batch] done", flush=True)
