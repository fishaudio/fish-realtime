# Training-Free Think-While-Speaking for Realtime1-Mini

> [!NOTE]
> **Parallel experimental runtime.** This directory sits next to [`realtime/`](../realtime) and leaves it untouched. It runs a **training-free dual-stream** think-while-speaking loop on an unmodified `Realtime1-Mini-Thinker`, using the same public `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` serving stack, [`realtime/atd_server`](../realtime/atd_server), and `s2-pro` / Fish Audio streaming TTS as [`realtime/`](../realtime).

![Training-Free Think-While-Speaking dual-stream timeline comparing Native, Think-First, and Speak-First modes](assets/tws-timeline.svg)

## Overview

In standard audio-reasoning serving (`realtime/`), the model finishes its entire `<think>...</think>` block before speaking the first word. **Think-While-Speaking** keeps model weights and `chat_template.jinja` unchanged, uses no extra VRAM, and coordinates two logical streams over standard `/v1/chat/completions`:

- **Formulation (F)** opens one streaming `/v1/chat/completions` request (`chat_template_kwargs={"enable_thinking": true}`, `skip_special_tokens=false`, `stop=["</think>"]`, up to `--max-think` tokens) over the caller's raw 16 kHz WAV `input_audio` turns and settled history. F never sees speaking instructions or partial spoken branches.
- **Articulation (A)** closes F's thinking in place inside the last `assistant` message (`<think>\n{F_so_far}\n{note}\n</think>\n\n{said_so_far}`) and continues with `continue_final_message=true, add_generation_prompt=false, chat_template_kwargs={"enable_thinking": false}` (**Way A**). The default `chat_template.jinja` stays intact, vLLM 0.32 and 0.35+ (`--reasoning-parser qwen3`) behave the same way, and the server reuses its KV prefix cache across the audio tokens and F's reasoning tokens.
- **Two live-switchable opening modes**:
  - **`Think-First` (default, `--first-segment think_first`)** waits until F finishes a thought sentence past `240` tokens (hard cap `320`, or presets `120/160` and `80/120`), then speaks settled intermediate points while F keeps thinking. Short queries finish thinking before the gate and go straight to the final answer.
  - **`Speak-First` (MPS v2 + A2 dynamic opener, `--first-segment speak_first`)** starts a parallel model-generated opening clause at `t = 0` alongside F (no hardcoded filler phrases). It uses a `20`-token soft target, a `12`-token punctuation grace window, an A2 no-boundary guard that suppresses unpunctuated stubs, anti-drift mid-thought continuation, and a one-shot `final_rescue` that keeps tool calls working.
- **Tool boundary and cancellation**: speculative `opener` and mid-thought `think` calls block tool calling (`<tool_call>` and `delta.tool_calls`); tools run only after `</think>` closes. Barge-in or cancel aborts in-flight F/A HTTP streams and TTS requests immediately.

```
OpenAI Realtime client / browser / WAV
         │
         ▼
  turn detection    fishaudio/realtime1-mini-atd   (../realtime/atd_server, 320 ms WS, or EnergyVAD)
         │  turn_start / eager / resumed / turn_end / barge-in
         ▼
  RealtimeSession (/v1/realtime)  |  LiveSession (web UI / WAV CLI)
         ├──► DualEngine (F thinking stream + A Way-A continuation / dynamic opener via OpenAIChatAdapter)
         │         └──► AnswerText + Stage A+ Boundary (spoken math, Markdown/table stripping, safe cuts)
         └──► Streaming TTS (s2-pro /v1/audio/speech or hosted Fish API /v1/tts) ──► Playout / BrowserPlayer
```

### Alignment with [`realtime/`](../realtime)

| Component | [`realtime/`](../realtime) | `think_while_speaking/` |
| --- | --- | --- |
| **Agent model** | Public `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` (`input_audio` WAV base64) | Same public `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` (`tws/model/openai_chat.py`, Way A `continue_final_message=true` + `enable_thinking=false` on closed continuations) |
| **Turn detection** | `atd_server` (`fishaudio/realtime1-mini-atd`, 320 ms WS) | Connects directly to `realtime/atd_server` (`/v1/atd/session?sr=16000`), or `--turn-taking vad` (`web` / `demo`) |
| **Speech (TTS)** | `--tts server` (`s2-pro` `/v1/audio/speech`, `voices/agent.wav`) or `--tts fish` (`FISH_API_KEY`) | Same `--tts server` (`../realtime/voices/agent.wav`, 44.1 kHz → 16 kHz via `soxr`) and `--tts fish` (pinned default voice `FISH_VOICE`, overridable via `--voice`) |
| **Client interfaces** | OpenAI Realtime GA WebSocket (`/v1/realtime`, with tool calling) | OpenAI Realtime GA WebSocket (`tws.dual.realtime_server`, multi-step tool calling), browser AudioWorklet UI (`tws.dual.web`, live Think-First / Speak-First and pace toggles), and offline WAV CLI (`tws.dual.demo`) |

## Public Benchmark Results (3,306 Items)

All numbers below come from a single-run (`repeats=1`) evaluation of **`fishaudio/realtime1-mini-thinker`** on public **`vLLM-Omni`** (`bfloat16`, `MTP=3`, `--enable-prefix-caching`, `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, 8× NVIDIA B200, TP=1) with official recommended sampling (`f_temperature=0.6`, `a_temperature=0.3`, `top_p=0.95`, `seed=42`, `max_think_tokens=8192`, `system_prompt=""`, default `240/320` first-thought gate) across **6 public audio benchmarks (3,306 items total)**:

- **Pure-speech interactive benchmarks (2,306 items)**: `Big-Bench Audio` (1,000), `AudioMC` (452 multi-turn dialogues), `VoiceBench AlpacaEval` (199), `VoiceBench CommonEval` (200), and `VoiceBench OpenBookQA` (455).
- **Acoustic reasoning preservation (1,000 items, isolated)**: `MMAR` (1,000) is always reported separately and excluded from the speech-interactive latency and quality aggregates.

> [!NOTE]
> **Conservative latency accounting.** For `No-Think` and `Native`, `first_play_s` measures time to the first post-think text token plus a fixed `0.15s` simulated TTS buffer (`TTFT + 0.15s`). For all TWS modes, `first_play_s` measures time to the first complete speakable clause emitted to TTS plus `0.15s` (`First-Clause + 0.15s`), which puts TWS at a deliberate handicap on short turns. Every mode recorded **0 inference errors** and **0 control-tag leaks** (`<think>`, `</think>`, `<|im_end|>`, `<tool_call>`). AudioMC APR, VoiceBench 1–5 ratings, and BBA/MMAR semantic checks use a frozen LLM judge (`deepseek-v4.1-flash`); OpenBookQA uses deterministic MCQ extraction.

[![Realtime1-Mini-Thinker Public Benchmark Summary Table](assets/tws-benchmark-table.svg)](assets/tws-benchmark-table.svg)

[![Realtime1-Mini-Thinker Speech-Interactive Quality vs p90 Latency and Per-Benchmark Speedup](assets/tws-latency-accuracy.svg)](assets/tws-latency-accuracy.svg)

### Main Modes (`fishaudio/realtime1-mini-thinker` on Public `vLLM-Omni`)

| Mode | BBA ↑ *(1,000)* | AudioMC ↑ *(452 APR)* | AlpacaEval ↑ *(199, /5)* | CommonEval ↑ *(200, /5)* | OpenBookQA ↑ *(455)* | Speech p50 ↓ | Speech p90 ↓ | Sub. p50 ↓ | Empty ↓ | Stall >100ms ↓ *(all / mseg)* | Server KV Hit ↑ | Req / Item | MMAR ↑ *(1,000, isolated)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **No-Think** *(`enable_thinking=False`)* | 61.4% *(57.0%)* | 37.61% | 4.482 | 3.795 | 88.79% | **0.29s** | **0.41s** | **0.29s** | 0.00% | 0.0% / 0.0% | 0.0% | 1.00 | **73.1%** *(73.6%)* |
| **Native** *(Think-Then-Speak)* | **99.6%** *(98.5%)* | 61.73% | **4.814** | 4.205 | 93.63% | 1.22s | 4.91s | 1.22s | 1.65% | 0.0% / 0.0% | 39.9% | 1.00 | 71.8% *(71.8%)* |
| **Think-First** *(Recommended)* | 97.7% *(92.8%)* | **63.94%** | 4.673 | **4.275** | **93.85%** | 1.31s | 1.92s | 1.31s | **0.00%** | 2.5% / 4.3% | **72.3%** | 2.73 | 73.0% *(73.5%)* |
| **Speak-First** *(MPS v2+A2)* | 98.1% *(86.1%)* | 51.11% | 4.608 | 4.125 | 93.19% | 0.36s | 0.50s | 3.99s | **0.00%** | 2.7% / 2.7% | 63.3% | 4.47 | 67.5% *(59.3%)* |

> Numbers in parentheses under **BBA** and **MMAR** are deterministic exact/regex accuracies alongside LLM-judge accuracies. **Empty** is the rate of turns with empty spoken output on the 2,306 speech-interactive items (all 38 empty turns in `Native` were `length`-truncated thinking blocks; `Native` also had `2.5%` empty replies on `MMAR`, vs. `0.00%` for every TWS mode). **Sub. p50** is median time to the first reasoning-backed clause (excluding `Speak-First` openers). **Req / Item** counts all client-initiated model requests on the 2,306 speech-interactive items. AudioMC APR is scored against the merged `pass_criteria` prompt (`APR = ARS`); `bench/datasets.py` also unpacks individual atomic rubrics from `ScaleAI/audiomc`, so offline per-rubric scoring is stricter.

### Per-Benchmark First-Audio Latency (`p50 / p90`, seconds)

| Benchmark (*items*) | Think p50 *(Native)* | No-Think | Native | Think-First | Speak-First |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`AudioMC`** (452) | 764 tok | 0.40s / 0.57s | 3.86s / 9.75s | **1.86s / 2.17s** *(4.5× p90)* | **0.49s / 0.72s** *(13.6× p90)* |
| **`VoiceBench CommonEval`** (200) | 218 tok | 0.25s / 0.28s | 1.19s / 5.41s | 1.45s / **1.83s** *(3.0× p90)* | **0.31s / 0.36s** *(15.1× p90)* |
| **`VoiceBench AlpacaEval`** (199) | 114 tok | 0.24s / 0.29s | 0.82s / 5.16s | 0.88s / **1.86s** *(2.8× p90)* | **0.33s / 0.38s** *(13.5× p90)* |
| **`Big-Bench Audio`** (1,000) | 180 tok | 0.29s / 0.35s | 1.21s / 2.90s | 1.26s / **1.74s** *(1.7× p90)* | **0.34s / 0.42s** *(6.9× p90)* |
| **`VoiceBench OpenBookQA`** (455) | 64 tok | 0.30s / 0.32s | 0.64s / 1.61s | 0.69s / 1.58s | **0.37s / 0.43s** *(3.7× p90)* |
| **`MMAR`** (1,000, *isolated*) | 45 tok | 0.31s / 0.34s | 0.55s / 0.85s | 0.60s / 1.00s | **0.35s / 0.44s** *(1.9× p90)* |

### Benchmark Findings and Trade-Offs

1. **`No-Think` vs. `Native`**: Turning off `<think>` keeps p90 at `0.41s`, but `Big-Bench Audio` falls from `99.6%` to `61.4%` (`-38.2 pp`) and `AudioMC` falls from `61.73%` to `37.61%` (`-24.12 pp`). Turning `<think>` on restores reasoning accuracy at the cost of `4.91s` speech p90 (`9.75s` on `AudioMC`) and `1.65%` length-truncated empty replies (`4.2%` on `AudioMC`, `7.0%` on `CommonEval`, `2.5%` on `MMAR`).
2. **`Think-First` (recommended default)**: Cuts speech-interactive p90 **2.6×** (`4.91s → 1.92s`) and `AudioMC` p90 **4.5×** (`9.75s → 2.17s`), brings empty truncated replies down to **`0.00%`** via `LIMIT_NOTE`, and edges past `Native` on `AudioMC` (`+2.21 pp`), `CommonEval` (`+0.070`), `OpenBookQA` (`+0.22 pp`), and isolated `MMAR` (`+1.2 pp`), with a **`72.3%`** server KV prefix-cache hit rate (`80.8%` on prompts ≥1,024 tokens). On the downside, `Big-Bench Audio` drops `-1.9 pp` (`99.6% → 97.7%`; deterministic regex `98.5% → 92.8%`), `AlpacaEval` drops `-0.141/5` (`4.814 → 4.673`), and median speech p50 is `0.08s` slower than `Native` (`1.31s` vs. `1.22s`) under the conservative first-clause metric. It sends `2.73` client requests/item, and `2.52%` of all turns (`4.33%` of multi-segment turns, mean gap `3.8 ms`) hit a `>100 ms` inter-segment rebuffer.
3. **`Speak-First` (MPS v2 + A2)**: Lowers speech-interactive `p50 / p90` to **`0.36s / 0.50s`** (**9.8×** lower p90 than `Native`, and up to **15.1×** lower on `CommonEval` at `0.36s` / **13.6×** on `AudioMC` at `0.72s`), keeps empty turns at `0.00%`, keeps opener-to-substantive gap p50/p90 at `0.0 ms`, and holds `Big-Bench Audio` at `98.1%` and `OpenBookQA` at `93.19%`. Speaking before any `<think>` token costs **`-10.62 pp`** on multi-turn constraint-heavy `AudioMC` (`61.73% → 51.11%`) and **`-4.3 pp`** on isolated `MMAR` (`71.8% → 67.5%`), pushes the first *substantive* clause median out to `3.99s` while the opener plays, and sends `4.47` client requests/item.

## Reproducing the Public Benchmarks

The `bench/` package loads all 6 public benchmarks directly from pinned HuggingFace datasets (`ArtificialAnalysis/big_bench_audio`, `ScaleAI/audiomc`, `hlt-lab/voicebench`, and `BoJack/MMAR`), runs `think_while_speaking`'s own `DualEngine` + `OpenAIChatAdapter` (plus `no_think` and `native` single-stream baselines), and writes deterministic and optional LLM-judge scorecards.

```bash
cd think_while_speaking

# 1. Start public vLLM-Omni (see section below; add --enable-prompt-tokens-details for per-request KV usage,
#    and set VLLM_SERVER_DEV_MODE=1 so the runner can reset the prefix cache between modes)
# 2. Run any subset of suites and modes (downloads/caches public HF datasets into ./bench_cache on first run)
python -m bench.run_public_suite \
  --thinker-url http://127.0.0.1:8000/v1 \
  --thinker-model fishaudio/realtime1-mini-thinker \
  --server-parses \
  --suites big_bench_audio,audiomc,voicebench_alpacaeval,voicebench_commoneval,voicebench_openbookqa,mmar \
  --modes no_think,native,think_first,speak_first \
  --temperature-f 0.6 --temperature-a 0.3 --top-p 0.95 --seed 42 --max-think 8192 \
  --pace 240/320 --cache-dir ./bench_cache --out ./bench_runs --concurrency 6

# 3a. Score deterministically offline (BBA regex, OpenBookQA MCQ, MMAR string_match, latency, rebuffer, KV hit)
python -m bench.score_public_suite \
  --manifest ./bench_cache/public_suite_manifest.json \
  --runs-dir ./bench_runs \
  --modes no_think,native,think_first,speak_first \
  --no-judge --out ./bench_runs/score_det_summary.json

# 3b. Score with your own OpenAI-compatible LLM judge (AudioMC APR, VoiceBench 1-5, optional --judge-bba-mmar)
OPENAI_API_KEY=... python -m bench.score_public_suite \
  --manifest ./bench_cache/public_suite_manifest.json \
  --runs-dir ./bench_runs \
  --modes no_think,native,think_first,speak_first \
  --judge-base-url https://api.openai.com/v1 \
  --judge-model gpt-4o-mini --judge-api-key-env OPENAI_API_KEY \
  --judge-bba-mmar --out ./bench_runs/score_judge_summary.json

# 4. Regenerate the benchmark SVG figures from a full scored summary JSON
python scripts/gen_benchmark_figures.py ./bench_runs/score_judge_summary.json assets/
```

For multi-GPU runs, launch one `vLLM-Omni` server per GPU and pass `--shard 0/8` … `--shard 7/8` across parallel runner processes; `--overwrite` forces recomputation of already completed JSON traces. Prepare the datasets once, then pass the resulting `--manifest` to every shard.

The runner and scorer enforce a few rules so that runs can be compared:

- **One configuration per results directory.** `--pace {240/320,120/160,80/120}` sets the first-thought gate of `think_first` and `speak_first`. `--max-continuation` (default `8192`) is their answer-token budget, and `--max-tokens` (default `8192`) is the `max_tokens` of a `no_think` or `native` request, the same cap `realtime/fish_duplex` puts on a reply. Each item record stores these values in `config_meta` with a `fingerprint` of everything that changes what the model is asked. The runner will not resume into a directory whose finished records carry another fingerprint, and the scorer will not score a mode that mixes two, so give each gate or budget its own `--out`.
- **The prefix cache is reset before each mode.** The runner calls `POST /reset_prefix_cache`, which vLLM serves only with `VLLM_SERVER_DEV_MODE=1`. The record keeps the outcome (`prefix_cache_reset`: `ok`, `failed` or `skipped`). `--require-cache-reset` stops the run when the reset fails; `--no-cache-reset` skips it.
- **The checkpoint tokenizer is required.** The gates are counted in tokens, so the runner stops if it cannot load the tokenizer. Pass `--tokenizer none` to use the byte-level tokenizer on purpose; the record then says `"tokenizer": "bytes"`.
- **Every listed item is counted.** The scorer reports `n_expected`, `n_missing`, `n_err` and `n_done` per suite. A failed run counts as wrong (or as rating 1). An empty reply gets the lowest result without a judge call. Items with no record or no judge verdict set `"complete": false` in the summary, and the command exits non-zero unless you pass `--allow-incomplete`. For a smoke run, give the scorer the same `--limit-per-suite` as the runner.
- **Truncated replies are counted.** `n_answer_limit_empty` / `n_answer_limit_nonempty` count replies that ran into the answer budget, and `n_think_limit_*` count replies whose thinking was cut at `--max-think`.

## System Prompt & Runtime Behavior

### System Prompt (`--instructions`)

Both `tws.dual.realtime_server` and `tws.dual.web` share the same default `system` prompt (`INSTRUCTIONS` in `tws/dual/realtime_session.py`):

```text
You are speaking live with the user over audio, not text chat.
```

- **Overriding**: pass `--instructions "..."` on `realtime_server` or `web` (pass `--instructions ""` to omit the `system` message). On `/v1/realtime`, clients can also override it per session through `session.update` (`session.instructions`). `DualConfig.system_prompt` defaults to `""`, and both `tws.dual.demo` and `bench.run_public_suite` default to no system prompt.
- **Omitting `"short"` / `"concise"`**:
  - Leaving `system` empty in live chat occasionally makes the base model answer as if the user were typing.
  - Adding explicit brevity wording such as *"Keep replies short and concise"* cuts `<think>` depth on `Realtime1-Mini-Thinker`. In a 50-item controlled GPU check on `vLLM-Omni` (20 Big-Bench Audio logic + 10 math/logic + 20 multi-step audio reasoning items, `T=0.0`), brevity wording cut `<think>` length by ~41–42% (BBA median `519.5 → 288.5` tokens), dropped `≥240`-token mid-thought triggers on BBA from `18/20` to `11/20`, and caused one multi-step navigation item to end wrong.
  - The voice-only line grounds the model in a voice call while keeping deep reasoning intact (`19/20` BBA, `10/10` math/logic, `16/20` BBA turns reaching `≥240` think tokens).
- **F vs. A prompt separation (bilingual `zh` / `en`)**: F sees only the `system` prompt (if set) and conversation history. A receives internal control notes (`tws/dual/pace.py`) only on its own branch: `MID_FIRST`, `MID_NEXT` (with `PIVOT_DRIFT`), `MID_NO_TOOL`, `FINAL_NOTE`, `FINAL_NOTE_AFTER_OPENER`, `LIMIT_NOTE`, `LIMIT_NOTE_AFTER_OPENER`, `FINAL_NOTE_TOOLS`, and `LIMIT_NOTE_TOOLS`, in Chinese or English (selected via explicit `language` or auto-detected from user text / thinking, defaulting to Chinese). `AnswerText` (`tws/dual/answer.py`, `tws/dual/spoken.py`, `tws/dual/mathspeech.py`) strips Markdown and tables and turns math expressions into spoken words before TTS.

### Dynamic `Speak-First` (MPS v2 + A2) & `final_rescue`

When `--first-segment speak_first` is enabled (or toggled live in the Web UI):

1. **No hardcoded filler scripts**: the opener is generated dynamically by the model in parallel with F at `t = 0`. It puts `OPEN_NOTE` in a trailing `user` turn and `OPEN_THINK_GUARD` + `SPOKEN_STYLE` inside a closed `<think>...</think>` prefix (`continue_final_message=true, enable_thinking=false`), keeping audio and KV prefix caching intact.
2. **Soft cap (`20`) and punctuation grace window (`+12` = `32`)**: before `opener_max_tokens=20`, the opener stops only on a full sentence end; past `20` tokens it enters a `opener_grace_tokens=12` window and cuts at the first safe balanced clause boundary. Any `<tool_call>` or `delta.tool_calls` during opener generation aborts and suppresses the opener (`tool_suppressed`).
3. **A2 no-boundary guard**: if the opener reaches the 32-token hard cap or stops without a safe punctuation boundary, it is suppressed (`no_boundary`, 0 bytes to TTS) and hands off to mid-thought or final speech.
4. **One-shot `final_rescue` preserving tool calls**: HTTP serving engines do not expose logit-level EOS masking, so a base model given only an opener prefix can occasionally emit immediate EOS on the primary final call. When that happens with no substantive speech and no tool calls, `Articulation` issues one `final_rescue` continuation (`FINAL_NOTE_AFTER_OPENER` / `LIMIT_NOTE_AFTER_OPENER`, without repeating the opener prefix) while preserving both structured `delta.tool_calls` and raw `<tool_call>` XML parsing (`0.00%` empty spoken replies on all 3,306 public benchmark items).

### Mind Pacing & Stage A+ Boundary Protection

Engine-backed live runs (`ENGINE` in `tws/dual/config.py`) use `joint="serial"`, `first_segment="think_first"` (default), and `draft_one_segment=True` (during an ATD `eager` event, A prepares at most one substantive segment and holds playback until `turn_end` commits):

- **First mid-thought call (`--pace`, default `240/320`)**: presets `240/320`, `120/160`, and `80/120` (CLI `--pace` on `realtime_server`; live toggle in `web` UI). A waits until F finishes a thought sentence after `first_think_tokens` (`240`) tokens, or fires at `think_first_tokens` (`320`). This gate controls only when A starts; F keeps thinking up to `--max-think` (`8192`).
- **Later mid-thought calls**: `pace_tokens=80` / `pace_max_tokens=128`, gated by playback watermark `tau_seconds=1.2 s` (`tau_auto` raises `tau` to measured decode + TTS lead time + `0.3 s`).
- **Expanded `simple_turns` routing**: `think_mode="auto"` skips thinking for short confirmations and greetings in Chinese, English, and Japanese (`DEFAULT_SIMPLE_TURNS` in `tws/dual/config.py`); raw audio turns without a transcript always think. Pass `--no-thinking` on `realtime_server` to turn off thinking globally.
- **Stage A+ 3-state boundary protection (`tws/dual/boundary.py`, `tws/dual/speak.py`)**: protects decimals (`3.14`), thousands (`3,000`), timestamps (`12:30`), URLs and cross-chunk domains (`http://`, `https://example.com`), line-start list numbers (`1.`), title vs. clause-ending abbreviations (`Dr. Smith` vs. `etc. The answer is B.`), ellipses, and balanced quotes, brackets, and Markdown spans, absorbing trailing closing quotes. Once audio has started (`sent > 0`), `_release()` prefers full sentence ends and holds comma splits until `≥16` characters accumulate (`first_min_segment_tokens=8`, `min_segment_tokens=16`, `emit_min_chars=8`).

### Barge-In & Interruption History

When the caller barges in (`turn_start`) or cancels a response (`response.cancel`):

1. **Immediate teardown**: unplayed browser AudioWorklet / playout audio, pending and in-flight TTS HTTP streams, active F/A SSE streams, and queued `outbox` text are aborted and dropped immediately.
2. **History accounting (`tws/dual/live.py`, `tws/dual/realtime_session.py`, `tws/dual/turn.py`)**:
   - **Unheard turn**: if interruption happens before any complete text is heard (`played == ""` / `said == ""`), no blank `assistant` turn is added to history.
   - **Partially heard turn**: only the heard prefix stays in history with `interrupted=True`, and `render_turns()` appends ` [interrupted by user]` (`INTERRUPTED_TAG`) to model-facing context (kept out of UI transcripts).
3. **Next turn**: after a barge-in, the next turn resumes normal dual-stream pacing.

### TTS & Default Voice (`tws/dual/fish_tts.py`)

- **`--tts server` (default)**: connects to a local OpenAI-compatible `s2-pro` `/v1/audio/speech` server (`--tts-url`, default `http://127.0.0.1:8091/v1`), reuses `../realtime/voices/agent.wav` (override with `--voice <wav>` and `--voice-text`), and resamples 44.1 kHz → 16 kHz via `soxr`.
- **`--tts fish`**: connects to the hosted Fish Audio `/v1/tts` API (`s2-pro`, 16 kHz PCM; API key via `FISH_API_KEY`, `--tts-key-env`, or `--fish-key-file`). Pins default `FISH_VOICE = "faccba1a8ac54016bcfc02761285e67f"` (Chinese/bilingual female voice from Fish Audio's public library) because omitting `reference_id` causes `s2-pro` to sample a random speaker on each clause. Override with `--voice <reference_id>`.
- **`--tts silent`**: paced silent PCM output (`realtime_server` and `demo`).

## Directory Structure

```
think_while_speaking/
├── assets/         # Vector SVG diagrams & 3,306-item public benchmark figures (tws-timeline, tws-benchmark-table, tws-latency-accuracy)
├── bench/          # Public HF dataset prep/loader (datasets.py), metrics/KV helpers (metrics.py), runner (run_public_suite.py, runconfig.py, baseline.py), scorer (score_public_suite.py, extract.py, judge.py)
├── scripts/        # Figure regeneration script (gen_benchmark_figures.py)
├── requirements.txt
├── tws/
│   ├── model/      # ModelAdapter, 16 kHz WAV helpers, OpenAIChatAdapter (/v1/chat/completions),
│   │               # chat_format (Way A + enable_thinking=False + top_p/seed/usage), chat_stream, tools, MockAdapter
│   ├── policy/     # Shared scheduling policy config (PolicyConfig, default.yaml)
│   ├── runtime/    # Events, playback ledger, session abstraction, TurnTakingAdapter
│   └── dual/       # DualTurn, Mind Pacing (zh/en prompts), Articulation (MPS v2+A2 opener, final_rescue),
│                   # Stage A+ boundary.py, SpokenText/MathSpeech, DualEngine, ATDTurnTaking, EnergyVAD, LiveSession,
│                   # SpeechServerTTS / FishStreamTTS, FishStt, OpenAI Realtime server (realtime_*.py),
│                   # Browser UI (web.py + web_cli.py + web.html), WAV CLI (demo.py)
└── tests/          # 20 CPU unit & loopback integration tests (including speak_first, Stage A+, final_rescue, tool calling, public bench harness)
```

## Quickstart (CPU, Immediately Runnable)

```bash
cd think_while_speaking
pip install -r requirements.txt

# 1. Run all 20 CPU tests (no GPU, no external servers required)
python -m pytest -q tests

# 2. Offline dual-stream demo on CPU (MockAdapter + silent audio)
python -m tws.dual.demo --mock --out ./demo_out

# 3. Local browser voice UI preview on CPU (http://127.0.0.1:8765)
python -m tws.dual.web --mock --host 127.0.0.1 --port 8765

# 4. OpenAI Realtime WebSocket server preview (requires an ATD server on --atd-url)
python -m tws.dual.realtime_server --mock --atd-url ws://127.0.0.1:9300/v1/atd/session --port 8795
```

> [!NOTE]
> **Session recordings.** By default, `tws.dual.web` writes each session's audio, transcripts, and logs under `./recordings/<timestamp>-<id>/` (`--out-root` to change directory, `--no-record` to disable audio recording).

## Running with Public `vLLM-Omni` + `atd_server` + `s2-pro`

Start the same three public model servers used by [`realtime/README.md`](../realtime/README.md).

> [!IMPORTANT]
> **vLLM-Omni parser pairing:** If you enable tool parsing (`--enable-auto-tool-choice --tool-call-parser qwen3_coder`), pair it with `--reasoning-parser qwen3` and pass `--server-parses` to `realtime_server` / `web` / `demo` / `bench.run_public_suite`. Running `qwen3_coder` without `--reasoning-parser qwen3` causes `vLLM-Omni`'s streaming chat handler to drop `</think>` on requests with `tools`. Running with neither parser (raw mode, no `--server-parses`) also works.

```bash
# Terminal 1: Thinker on public vLLM-Omni (from ../realtime)
cd ../realtime
CUDA_VISIBLE_DEVICES=0 vllm serve fishaudio/realtime1-mini-thinker --omni \
  --deploy-config fish_omni_thinker.yaml \
  --port 8000 --enable-prefix-caching --enable-prompt-tokens-details \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'

# Terminal 2: Turn detection (from ../realtime)
CUDA_VISIBLE_DEVICES=1 python -m atd_server.server --model fishaudio/realtime1-mini-atd --port 9300

# Terminal 3: Local open-weight speech (from ../realtime; or skip and pass --tts fish with FISH_API_KEY)
CUDA_VISIBLE_DEVICES=1 sgl-omni serve --model-path fishaudio/s2-pro --config examples/configs/s2pro_tts.yaml --port 8091 \
  --vocoder.factory.stream_stride 12 --vocoder.factory.stream_followup_stride 20 --tts_engine.engine.mem_fraction_static 0.5
```

Then launch any of the three Think-While-Speaking entrypoints from `think_while_speaking/` (add `--server-parses` when Terminal 1 runs `--reasoning-parser qwen3`):

```bash
cd ../think_while_speaking

# Option A: OpenAI Realtime GA WebSocket server (ws://127.0.0.1:8795/v1/realtime, GET /health)
# Add --first-segment speak_first for sub-500 ms p90 dynamic opening
python -m tws.dual.realtime_server \
  --thinker-url http://127.0.0.1:8000/v1 \
  --thinker-model fishaudio/realtime1-mini-thinker \
  --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --server-parses \
  --host 127.0.0.1 --port 8795

# Option B: Built-in browser AudioWorklet voice UI (http://127.0.0.1:8765)
# Supports live Think-First / Speak-First and pace (240/320, 120/160, 80/120) switching in the UI
python -m tws.dual.web \
  --thinker-url http://127.0.0.1:8000/v1 \
  --thinker-model fishaudio/realtime1-mini-thinker \
  --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --server-parses \
  --host 127.0.0.1 --port 8765

# Option C: Offline WAV replay CLI (with optional barge-in)
python -m tws.dual.demo \
  --thinker-url http://127.0.0.1:8000/v1 \
  --thinker-model fishaudio/realtime1-mini-thinker \
  --wav path/to/question.wav \
  --barge-wav path/to/interrupt.wav \
  --turn-taking atd --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --server-parses \
  --out ./demo_out
```

Useful flags:
- `--first-segment {think_first,speak_first}` (all entrypoints, default `think_first`): selects Think-First or MPS v2+A2 dynamic Speak-First (`web` can also toggle modes live in the browser UI).
- `--opener-max-tokens N` / `--opener-grace-tokens N` (all entrypoints, defaults `20` / `12`): soft target and punctuation grace window for dynamic `speak_first` openers.
- `--temperature-f T` / `--temperature-a T` / `--top-p P` / `--seed N` (all entrypoints, optional): split sampling overrides for Formulation (F) and Articulation (A), matching the public benchmark protocol (`0.6 / 0.3 / 0.95 / 42`) when set.
- `--instructions "..."` (`realtime_server` / `web`): overrides the default voice-only `system` prompt (pass `""` to omit it).
- `--pace {240/320,120/160,80/120}` (`realtime_server` and `bench.run_public_suite`, default `240/320`): sets the first mid-thought A threshold (`web` switches presets live in the browser UI).
- `--max-think N` (all entrypoints, default `8192`): maximum F thinking tokens per turn; `--no-thinking` (`realtime_server`) disables `<think>` globally.
- `--max-continuation N` (`realtime_server`, `bench.run_public_suite`): answer-token budget of a turn. `realtime_server` keeps the value in `tws/dual/default.yaml` (`256`) unless the flag is given; the benchmark runner defaults to `8192`.
- `--language {zh,en}` (`realtime_server`): language of the control prompts for every turn. Without it the language is detected per turn, and a turn with no text yet (audio only) starts in Chinese.
- `--server-parses` (all entrypoints): enables compatibility with servers running paired `--reasoning-parser qwen3` + `--tool-call-parser qwen3_coder` (including empty-reasoning turns).
- `--tts {server,fish,silent}` (`web` supports `server` / `fish`): `--tts fish` uses hosted Fish Audio `/v1/tts` (`FISH_API_KEY`, `--tts-key-env`, or `--fish-key-file`); `--voice` overrides the reference WAV (`server`) or Fish Audio `reference_id` (`fish`, default `faccba1a8ac54016bcfc02761285e67f`).
- `--thinker-key-env THINKER_API_KEY` sends a bearer token when connecting to an authenticated OpenAI-compatible server.
- `--tokenizer <hf-repo-or-path>` selects the tokenizer used locally for pacing/token-counting (defaults to `--thinker-model`, falling back to offline byte-level tokenization if unavailable; pass `--tokenizer none` to stay fully offline). `bench.run_public_suite` stops instead of falling back.
- `--turn-taking {atd,vad}` (`web` defaults to `atd`, `demo` defaults to `vad`): switches between `realtime/atd_server` and built-in energy VAD.
- `--stt` (`web`, requires Fish Audio API key) displays live caller transcripts in the browser UI; `--out-root DIR` / `--no-record` control browser session recordings.

## Verification Scope & Known Limitations

> [!IMPORTANT]
> - **Verified on CPU loopback**: all 23 tests in `tests/` pass, covering scripted `/v1/chat/completions`, closed-think `enable_thinking=False`, split F/A sampling (`f_temperature` / `a_temperature` / `top_p` / `seed`), bilingual (`zh` / `en`) control prompt selection, `--reasoning-parser` / `--server-parses` empty-reasoning and `length` tool guards, Way A `continue_final_message` normalization, MPS v2+A2 `speak_first` soft-cap / grace-window / `no_boundary` / `tool_suppressed`, one-shot `final_rescue` with structured and raw tool calls, Stage A+ punctuation boundaries, `input_audio` WAV encoding, loopback ATD, `/v1/realtime` draft/overlap/barge-in, `[interrupted by user]` + empty-turn drop history semantics, pinned `FISH_VOICE`, CLI + Web UI live mode toggle, browser `/ws` + `node --check`, WAV replay, and the offline `bench/` loopback runner/scorer (`client_kv_usage` bucketing and strict MMAR isolation).
> - **Verified on live GPU (`fishaudio/realtime1-mini-thinker` on public `vLLM-Omni`)**:
>   - **3,306-item public benchmark suite (6 benchmarks × 4 modes)** on 8× B200 with public `vLLM-Omni` (`MTP=3`, APC, `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, official sampling `0.6 / 0.3 / 0.95`, `seed=42`, `max_think=8192`, default `240/320` gate). The benchmark results above come from the aligned `vLLM-Omni` evaluation pipeline under the same protocol; the standalone `bench/` package here has been verified via CPU loopback tests and real manifest loading.
>   - **Live real-time voice serving** on B200 (`vLLM-Omni` + `realtime/atd_server` + hosted Fish `s2-pro` TTS) across `/v1/realtime` audio E2E, concurrent F/A overlap, multi-step tool calling, mid-turn barge-in + next-turn TWS, live browser AudioWorklet UI sessions, 10-scenario barge-in history A/B test, and 50-question `system_prompt` trade-off check.
> - **Not yet verified / known limitations**:
>   - Local self-hosted `sgl-omni` `s2-pro` TTS (`--tts server`) and `SGLang-Omni` as the Thinker backend have not yet been tested end-to-end on GPU with `think_while_speaking/` (validated via CPU loopback and protocol parity with `realtime/`).
>   - The repository's `evals/duplex_interaction` and `evals/tau_voice` harnesses have not yet been run end-to-end against `tws.dual.realtime_server`.
>   - Because the runtime runs training-free over an unmodified checkpoint, `Think-First` trades `-1.9 pp` on `Big-Bench Audio` for `2.6×` lower speech p90 latency, and `Speak-First` trades `-10.62 pp` on `AudioMC` and `-4.3 pp` on isolated `MMAR` for sub-500 ms p90 latency; base-model speech-recognition mistakes on very fast or clipped audio can also occur.
>   - Keep `--max-think` at or below `max_new_tokens` (handled automatically in all CLI entrypoints) so Formulation finishes in one request without mid-`<think>` continuation.

## Tests

```bash
cd think_while_speaking
python -m pytest -q tests
```

Optional test prerequisite: if `node` is installed on `PATH`, `tests/dual_web.py` also syntax-checks the embedded browser script and AudioWorklets with `node --check` (otherwise that sub-check is skipped).
