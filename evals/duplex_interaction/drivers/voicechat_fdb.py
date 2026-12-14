#!/usr/bin/env python3
"""FDB v1.0/v1.5 offline inference for NVIDIA NemotronLabs-VoiceChat-11B, speech output through its TTS head.

Free full duplex, frame-synchronous offline simulation of the model card's offline path
(NemotronVoiceChat.offline_inference, NeMo Speech branch nemotron-labs-voicechat, imported read-only):
per sample one _init_inference (system prompt prepended on the LM timeline, as offline_inference does), _step_zero,
then for every 80 ms step t: DuplexSTTModel._step_inference (greedy, T=0) and DuplexEARTTS.infer_codes_one_step
(speaker "Aria", the checkpoint's pre-baked latent = load_hf_config default; CFG scale / noise / top-p from
config.json). The whole input is fed, trailing silence included (last partial 80 ms frame zero-padded); nothing is
forced. config.json has predict_user_text = False, so the offline path's ASR-based force_turn_taking never runs,
and no inference_*_boost is set. The streaming pipeline's serving heuristics (force_turn_taking + RNNT EOU/BOU
forcing, inference_user_pad_boost 0.8, max_agent_response_sec, tts_text_token_ratio_cap, FC async/acks,
PAD->silence substitution) are not used.

Causality / timeline:
  * Perception = cache-aware streaming FastConformer (att_context [70, 0], chunked_limited, causal conv + causal
    subsampling): encoding the whole file once is causal at the 80 ms frame boundary (frames before a cut equal the
    full-file frames to bf16 precision). It yields one frame more than whole 80 ms frames (centred last mel window);
    that frame's audio falls past the end.
  * LM step P+t (P = prompt tokens) reads audio frame t, i.e. input up to (t+1)*80 ms. Its TTS code is decoded with
    the codec's streaming cache (CausalConv1dCache, as the official streaming wrapper does, after
    replace_control_speech_codes) and placed at (t+1)*80 ms, one frame later than offline_inference's own
    alignment (which plays it at t*80 ms, before the frame has been heard). Frame 0 of the output is silence.
    The cached decode equals offline_inference's one-shot decode delayed by 8 samples (0.36 ms).
  * Compute: like both official native paths, the Nemotron-H LM runs without a KV cache (full prefix each step).
    Per-step compute is logged (RTF); it does not affect the simulated timeline.
dtype as the official streaming wrapper (compute_dtype bfloat16): LM, heads, embeddings, fusion in bf16;
perception, TTS and codec in fp32.

Writes <prefix>output.wav (22.05 kHz, the codec rate; same duration as <prefix>input.wav) and
<prefix>output_tokens.json (one agent text-channel token per 80 ms output frame, aligned to output.wav, plus turn
times and compute stats; not output.json, which the FDB ASR step writes).

  python drivers/voicechat_fdb.py --ckpt-dir DIR --nemo-dir DIR --run-dir RESULTS/<setting>/fdb [--subsets ...]
"""
import argparse
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fdb_driver_common import add_job_args, list_jobs, tmp_path, write_json  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ckpt-dir", required=True, help="nvidia/NVIDIA-NemotronLabs-VoiceChat-11B")
ap.add_argument("--nemo-dir", required=True, help="NeMo Speech repository, branch nemotron-labs-voicechat (read-only)")
# = DEFAULT_SYSTEM_PROMPT of examples/speechlm2/offline_voicechat_infer.py (model card's offline inference)
ap.add_argument("--system-prompt", default=(
    "You are an AI voice assistant developed by NVIDIA. "
    "Your name is NVIDIA Voice Chat. "
    "Answer in a spoken, conversational style rather than a written one. "
    "Do not repeat the same sentence over and over again. "
    "Start the conversation by greeting the user."))
ap.add_argument("--speaker", default="Aria", help="pre-baked TTS speaker latent (load_hf_config default)")
add_job_args(ap)
a = ap.parse_args()

sys.dont_write_bytecode = True  # never write into the (read-only) NeMo tree
sys.path.insert(0, a.nemo_dir)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from nemo.collections.speechlm2.inference.utils.offline_voicechat import load_hf_config  # noqa: E402
from nemo.collections.speechlm2.models.duplex_ear_tts import replace_control_speech_codes  # noqa: E402
from nemo.collections.speechlm2.models.nemotron_voicechat import NemotronVoiceChat  # noqa: E402
from nemo.collections.speechlm2.modules.ear_tts_vae_codec import CausalConv1dCache  # noqa: E402
from nemo.collections.speechlm2.parts.precision import fp32_precision  # noqa: E402

IN_SR, OUT_SR = 16000, 22050
FIN, FOUT = 1280, 1764  # samples per 80 ms frame in / out


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load16(path):
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    x = torch.from_numpy(wav.mean(axis=1))
    if sr != IN_SR:  # windowed-sinc, zero-phase (sphn's resampler would add a 32 ms delay)
        x = torchaudio.functional.resample(x, sr, IN_SR)
    return x, sr, wav.shape[0]


# ---------------------------------------------------------------- model
t_load = time.time()
model = NemotronVoiceChat(load_hf_config(a.ckpt_dir, speaker_name=a.speaker))
stt, tts = model.stt_model, model.tts_model
for name, child in stt.named_children():  # streaming wrapper: LM side in compute_dtype, perception fp32
    if name != "perception":
        child.to(torch.bfloat16)
model.to("cuda").eval()
_perc_fwd = stt.perception.forward


def perception_bf16(*args, **kw):  # wrapper: source_encoded.to(compute_dtype)
    out = _perc_fwd(*args, **kw)
    return tuple(x.to(torch.bfloat16) if torch.is_tensor(x) and x.is_floating_point() else x for x in out)


stt.perception.forward = perception_bf16

tok = stt.tokenizer
PAD, BOS, EOS = stt.text_pad_id, stt.text_bos_id, stt.text_eos_id
prompt_ids = [tok.bos_id] + tok.text_to_ids(a.system_prompt) + [tok.eos_id]  # = offline encode_system_prompt
P = len(prompt_ids)
prompt_tokens = torch.tensor(prompt_ids, dtype=torch.long, device="cuda")[None]
prompt_lens = torch.tensor([P], dtype=torch.long, device="cuda")
gen_cfg = tts._get_generation_config(True)
assert tts.audio_codec.config.wav_to_token_ratio == FOUT and model.target_sample_rate == OUT_SR
print(f"[load] {time.time() - t_load:.0f}s ckpt={a.ckpt_dir} speaker={a.speaker} prompt_tokens={P} "
      f"function_head={stt.use_function_head} predict_user_text={stt.predict_user_text} "
      f"force_turn_taking={stt.cfg.get('force_turn_taking', None)} tts_gen={gen_cfg} "
      f"llm_dtype={next(stt.llm.parameters()).dtype} mem={torch.cuda.memory_allocated() / 2**30:.1f}GiB", flush=True)
print(f"[prompt] {a.system_prompt!r}", flush=True)


def piece(t):
    return "" if t == PAD else "<s>" if t == BOS else "</s>" if t == EOS else tok.ids_to_tokens([t])[0]


@torch.no_grad()
def run(x):
    """x: 16 kHz float tensor (whole frames). Returns per-frame tokens, codes, wav chunks, step times."""
    sig = x[None].to("cuda")
    st = stt._init_inference(sig, torch.tensor([sig.shape[1]], device="cuda"), 0, None, prompt_tokens, prompt_lens)
    st.update(temperature=0.0, top_p=1.0, repetition_penalty=1.0, presence_penalty=0.0,
              _text_special_ids={PAD, BOS, EOS}, rnnt_src_text=None, _run_rnnt_in_loop=False)
    ans, st = stt._step_zero(st)
    T = st["T"]
    tts.set_init_inputs(speaker_name=a.speaker)
    init = tts.get_init_inputs(B=1)
    init.update({"use_cache": True, "past_key_values": None, "guidance_enabled": True})
    pkv = tts.tts_model(**init).past_key_values
    code, first_ctx = init["code"][:, -1:], init["subword_ids"][:, -1].unsqueeze(-1)
    mask = torch.ones(1, 1, dtype=torch.bool, device="cuda")
    cache, codes, chunks, dts, lm_s = CausalConv1dCache(), [], [], [], 0.0
    for t in range(1, T):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        ans = stt._step_inference(t, st, ans, None)
        torch.cuda.synchronize()
        lm_s += time.perf_counter() - t0
        g = st["gen_text"]
        prev = first_ctx if t == 1 else g[:, t - 1:t]
        code, pkv = tts.infer_codes_one_step(current_subword_id=g[:, t:t + 1], prev_subword_id=prev,
                                             current_subword_mask=mask, prev_audio_tokens=code, past_key_values=pkv,
                                             guidance_enabled=True, generation_config=gen_cfg, ignore_eos_flag_stop=True)
        if t >= P:  # audio region (offline_inference trims the prompt region the same way)
            c = replace_control_speech_codes(code, tts._control_codes, tts.codec_silence_tokens)
            codes.append(c)
            with fp32_precision():
                w, _ = tts.audio_codec.decode(c, torch.tensor([1], device="cuda"), cache=cache)
            chunks.append(w.reshape(-1).float().cpu().numpy())
        torch.cuda.synchronize()
        dts.append(time.perf_counter() - t0)
    toks = st["gen_text"][0, P:T].tolist()
    func = st["gen_function"][0, P:T] if st.get("gen_function") is not None else None
    n_func = int((func != PAD).sum()) if func is not None else 0
    run.lm_s = lm_s
    return toks, codes, chunks, np.array(dts), T - P, n_func


jobs = list_jobs(a)
print(f"[batch] {len(jobs)} jobs, shard {a.shard}", flush=True)

all_dt, audio_s, t_all = [], 0.0, time.time()
for k, (sub, d, pf) in enumerate(jobs):
    inp, out_wav, out_tok = d + f"{pf}input.wav", d + f"{pf}output.wav", d + f"{pf}output_tokens.json"
    if os.path.exists(out_wav) and not a.overwrite:
        continue
    seed_all(a.seed)
    x, sr_in, n_in = load16(inp)
    n_frames = max(1, math.ceil(len(x) / FIN))
    x = torch.nn.functional.pad(x, (0, n_frames * FIN - len(x)))
    n_out = int(round(n_in * OUT_SR / sr_in))
    seed_all(a.seed)
    toks, codes, chunks, dts, n_aud, n_func = run(x)
    # perception gives ceil((n/160 + 1) / 8) frames: one more than whole 80 ms frames (centred last mel window)
    assert n_aud == len(chunks) >= n_frames, (n_aud, n_frames, len(chunks))
    buf = np.zeros((n_frames + 1) * FOUT, np.float32)
    for t, w in enumerate(chunks[:n_frames]):  # frame t heard by the end of (t+1)*80 ms -> plays from there
        assert len(w) == FOUT, len(w)
        buf[(t + 1) * FOUT:(t + 2) * FOUT] = w
    pcm = np.clip(buf[:n_out], -1, 1)
    pcm = np.pad(pcm, (0, n_out - len(pcm)))
    pieces = [piece(t) for t in toks]  # output frame i = [i*80, (i+1)*80) ms holds the token of input frame i-1
    turns, cur = [], None
    for i, t in enumerate(toks):
        if t == BOS:
            cur = {"bos_s": round((i + 1) * 0.08, 2)}
            turns.append(cur)
        elif t == EOS and cur is not None:
            cur["eos_s"] = round((i + 1) * 0.08, 2)
            cur = None
    segs = [[]]
    for t in toks:
        if t == BOS:
            segs.append([])
        elif t not in (PAD, EOS):
            segs[-1].append(t)
    text = " ".join(tok.ids_to_text(g).strip() for g in segs if g)
    dur = n_in / sr_in
    rtf = dts.sum() / dur
    all_dt.extend(dts.tolist())
    audio_s += dur
    rec = {"model": "voicechat", "input": os.path.basename(inp), "input_s": round(dur, 3), "prompt_tokens": P,
           "frames": n_frames, "tokens": [""] + pieces[:n_frames - 1], "lm_cache": False, "text": text, "turns": turns,
           "function_tokens": n_func, "timeline": "token/audio of input frame t placed at (t+1)*80 ms",
           "step_compute_s": {"mean": round(float(dts.mean()), 4), "p90": round(float(np.percentile(dts, 90)), 4),
                              "max": round(float(dts.max()), 4), "last": round(float(dts[-1]), 4),
                              "sum": round(float(dts.sum()), 2), "lm_sum": round(run.lm_s, 2)},
           "rtf": round(float(rtf), 3), "seed": a.seed, "speaker": a.speaker, "system_prompt": a.system_prompt}
    write_json(out_tok, rec, ensure_ascii=False, indent=1)
    sf.write(tmp_path(out_wav), pcm, OUT_SR, subtype="PCM_16")
    os.replace(tmp_path(out_wav), out_wav)
    print(f"[{k+1}/{len(jobs)}] {inp} dur={dur:.1f}s rtf={rtf:.2f} turns={len(turns)} "
          f"first_bos={turns[0]['bos_s'] if turns else '-'}s step_mean={dts.mean()*1000:.0f}ms "
          f"step_last={dts[-1]*1000:.0f}ms lm_share={run.lm_s / dts.sum():.2f} text={text[:120]!r} "
          f"elapsed={time.time() - t_all:.0f}s", flush=True)
if all_dt:
    v = np.array(all_dt)
    print(f"[rtf] steps={len(v)} rtf={v.sum() / max(audio_s, 1e-9):.3f} step_mean={v.mean()*1000:.1f}ms "
          f"p50={np.median(v)*1000:.1f}ms p90={np.percentile(v, 90)*1000:.1f}ms max={v.max()*1000:.1f}ms "
          f"frac_over_80ms={(v > 0.08).mean():.3f} max_mem_alloc={torch.cuda.max_memory_allocated() / 2**30:.1f}GiB "
          f"max_mem_reserved={torch.cuda.max_memory_reserved() / 2**30:.1f}GiB", flush=True)
print("[batch] done", flush=True)
