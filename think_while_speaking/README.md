# Training-Free Think-While-Speaking for Realtime1-Mini

> [!NOTE]
> **Parallel experimental runtime.** This directory lives alongside [`realtime/`](../realtime) without modifying it. It implements a **100% training-free dual-stream** think-while-speaking runtime for an unmodified `Realtime1-Mini-Thinker`, running on **the same public open-source `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` serving stack**, [`realtime/atd_server`](../realtime/atd_server), and `s2-pro` / Fish Audio streaming TTS as [`realtime/`](../realtime).

![Training-Free Think-While-Speaking dual-stream timeline comparing Native, Think-First, and Speak-First modes](assets/tws-timeline.svg)

## Overview

In standard audio-reasoning serving (`realtime/`), the model finishes its entire `<think>...</think>` block before producing its first spoken word. **Think-While-Speaking** keeps model weights and `chat_template.jinja` completely unmodified, adds zero extra VRAM, and coordinates two logical streams over standard `/v1/chat/completions`:

- **Formulation (F)** — keeps one open streaming `/v1/chat/completions` request (`chat_template_kwargs={"enable_thinking": true}`, `skip_special_tokens=false`, `stop=["</think>"]`, up to `--max-think` tokens) over the caller's raw 16 kHz WAV `input_audio` turns and settled history. F never sees speaking prompts or partial speech branches.
- **Articulation (A)** — closes F's thinking **in place** inside the final `assistant` message (`<think>\n{F_so_far}\n{note}\n</think>\n\n{said_so_far}`) and continues via `continue_final_message=true, add_generation_prompt=false, chat_template_kwargs={"enable_thinking": false}` (**Way A**). This keeps the default `chat_template.jinja` intact, works identically across `vLLM` 0.32 and 0.35+ (`--reasoning-parser qwen3`), and reuses the engine's KV prefix cache across all audio and F thinking tokens.
- **Two Live-Switchable Opening Modes**:
  - **`Think-First` (Recommended default, `--first-segment think_first`)** — waits until F reaches a thought sentence boundary past `240` tokens (cap `320`, or `120/160` / `80/120`), then speaks settled progress in parallel while F keeps thinking. Short queries finish thinking before the gate and go straight to the final reply.
  - **`Speak-First` (MPS v2 + A2 Dynamic Opener, `--first-segment speak_first`)** — starts a parallel model-generated opening clause immediately at `t = 0` alongside F (zero hardcoded filler scripts), using a `20`-token soft target + `12`-token punctuation grace window, an A2 no-boundary guard (`0.00%` opener truncation), anti-drift mid-thought continuation, and a one-shot `final_rescue` preserving tool calls (`0.00%` opener-only stalls).
- **Strict Tool Boundary & Cancellation** — speculative `opener` and mid-thought `think` calls hard-block tool calling (`<tool_call>` / `delta.tool_calls`); tools execute only after `</think>` closes. Barge-in or cancel aborts in-flight F/A HTTP/SSE streams and TTS requests immediately.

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
| **Turn detection** | `atd_server` (`fishaudio/realtime1-mini-atd`, 320 ms WS) | Connects directly to the same `realtime/atd_server` (`/v1/atd/session?sr=16000`), or `--turn-taking vad` (`web` / `demo`) |
| **Speech (TTS)** | `--tts server` (`s2-pro` `/v1/audio/speech`, `voices/agent.wav`) or `--tts fish` (`FISH_API_KEY`) | Same `--tts server` (`../realtime/voices/agent.wav`, 44.1 kHz → 16 kHz via `soxr`) and `--tts fish` (pinned default voice `FISH_VOICE`, overridable via `--voice`) |
| **Client interfaces** | OpenAI Realtime GA WebSocket (`/v1/realtime`, with tool calling) | **All three**: OpenAI Realtime GA WebSocket (`tws.dual.realtime_server`, multi-step tool calling, compatible with `evals/duplex_interaction` and `evals/tau_voice`), browser AudioWorklet UI (`tws.dual.web`, live Think-First/Speak-First + pace toggles), and offline WAV CLI (`tws.dual.demo`) |

## Locked 779-Item Benchmark & 12-Run Full-Duplex E2E

All metrics below are measured under a **strict same-configuration protocol** on **`fishaudio/realtime1-mini-thinker`** (`vLLM-Omni` 0.35.0, `bfloat16`, `MTP=3`, `--enable-prefix-caching`, `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`, 8× NVIDIA B200, TP=1, `T=0.0`) across **4 frozen benchmark suites** (`AudioMC-v2` 179×2 + `Scheme-B` 389 + `BBA-50` 50×2 + `E-Fresh-Hold` 161 = **1,008 official trials per mode**, scored by frozen Judge `deepseek-v4.1-flash`) plus **12 full-duplex E2E runs per TWS mode** (6 normal + 6 barge-in with follow-up).

> **Same-config timing note:** **First Audio** latency includes the same simulated `+0.15s` first-chunk TTS buffer across `Native` and all TWS modes identically. **Substantive p50** measures time to the first reasoning-backed clause (excluding dynamic openers). All 5 modes had **0 inference errors**, **0 Judge unknowns**, **0 control leaks**, and **0.00 v2 Markdown defects per 100 turns**.

[![Realtime1-Mini-Thinker 779-Item Locked Benchmark Summary Table](assets/tws-benchmark-table.svg)](assets/tws-benchmark-table.svg)

[![Realtime1-Mini-Thinker Accuracy vs Latency Pareto and Per-Suite Speedup](assets/tws-latency-accuracy.svg)](assets/tws-latency-accuracy.svg)

### Overall Summary (`fishaudio/realtime1-mini-thinker` on Public `vLLM-Omni`)

| Mode | Locked Score ↑ | 779-Item Acc ↑ | First Audio p50 ↓ | First Audio p90 ↓ | Substantive p50 ↓ | Premature (390) ↓ | Opener-Only ↓ | Trunc. (Open / C1) ↓ | Active Barge Max ↓ | E2E Follow-Up | Ctrl Leak / v2 MD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Native** *(Single-stream ref)* | — | 71.05% | 1.353s | 3.053s | 1.353s | — | 0.00% | — | — | — | 0 / 0.00 |
| **Think-First · 240** *(Recommended)* | **78.08** | **72.78%** | 0.926s | 1.286s | 0.926s | **5.77%** | **0.00%** | — / **0.00%** | **0.4 ms** | 6/6 | 0 / 0.00 |
| **Think-First · 120** | 75.84 | 69.90% | 0.771s | 1.072s | **0.771s** | 12.31% | **0.00%** | — / 0.18% | **0.4 ms** | 6/6 | 0 / 0.00 |
| **Speak-First · 240** *(MPS v2+A2)* | 71.04 | 66.75% | 0.383s | 0.532s | 3.354s | 34.74% | **0.00%** | **0.00%** / 0.17% | 0.0 ms† | 6/6 | 0 / 0.00 |
| **Speak-First · 120** *(MPS v2+A2)* | 71.03 | 67.27% | **0.381s** | **0.531s** | 3.337s | 36.02% | **0.00%** | **0.00%** / 0.16% | 0.0 ms† | 6/6 | 0 / 0.00 |

> † On B200 with MTP=3, `Speak-First` finished all ~725–792 thinking tokens plus the final answer while its ~2 s dynamic opener was still playing (before the 3.78 s E2E barge-in timer fired), so all 6 barge-ins occurred during pure playback (`0.0 ms`, 6/6 follow-up pass); active mid-LLM stream cancellation on the same `vLLM-Omni` engine is verified at **0.4 ms** on `Think-First`.

### Per-Suite Breakdown (Accuracy / First-Audio p50 / p90)

| Suite (*items / trials*) | Think Med. | Native (Acc / p50 / p90) | Think-First · 240 | Think-First · 120 | Speak-First · 240 | Speak-First · 120 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AudioMC-v2`** (179 / 358) | ~736 tok | 58.10% / 3.00s / 6.74s | 56.70% / 1.51s / 1.78s *(prem 7.82%)* | 57.54% / 1.06s / 1.32s *(prem 10.34%)* | 47.49% / 0.45s / 0.65s *(prem 32.40%)* | 50.28% / 0.45s / 0.65s *(prem 32.96%)* |
| **`E-Fresh-Hold`** (161 / 161) | ~528 tok | 64.60% / 1.77s / 4.93s | **72.05%** / 1.29s / 1.83s *(prem 4.97%)* | 63.35% / 1.03s / 1.40s *(prem 12.42%)* | 67.08% / 0.47s / 0.79s *(prem 44.72%)* | 65.84% / 0.46s / 0.78s *(prem 46.58%)* |
| **`BBA-50`** (50 / 100) | ~177 tok | 99.00% / 0.94s / 1.87s | **99.00%** / 0.91s / 1.29s *(prem 1.00%)* | 91.00% / 0.81s / 0.94s *(prem 19.00%)* | 96.00% / 0.33s / 0.38s *(prem 11.00%)* | 96.00% / 0.33s / 0.39s *(prem 13.00%)* |
| **`Scheme-B`** (389 / 389) | 45 tok | 76.09% / 0.47s / 0.73s | **77.12%** / 0.51s / 0.83s | 75.58% / 0.53s / 0.84s | 71.72% / 0.32s / 0.39s | 71.98% / 0.32s / 0.39s |

### Objective Analysis & Honest Trade-Offs

1. **`Think-First · 240` is the recommended default** — Pareto-dominates `Native` with **72.78% accuracy (+1.73 pp over Native)** (`E-Fresh-Hold +7.45 pp`, `BBA-50 99.00%`), cuts overall p90 latency **2.4×** (`3.05s → 1.29s`) and `AudioMC-v2` p90 **3.8×** (`6.74s → 1.78s`), while keeping premature claims at **5.77%** and C1 truncation at **0.00%**.
2. **`Speak-First` (MPS v2 + A2) delivers sub-400 ms TTFA with clear zero-training trade-offs**:
   - **Gains**: cuts overall first-audio p50/p90 to **`0.38s / 0.53s`** (`AudioMC-v2` **6.7×** faster), generates natural context-aware openers with zero hardcoded scripts, and keeps opener truncation at **`0.00%`** and opener-only stalls at **`0.00%`** (`BBA-50 96.00%`, `E-Fresh-Hold 65.8–67.1%`).
   - **Trade-offs**: without *Think-Incomplete SFT*, opening before any `<think>` tokens lowers 779-item accuracy by **3.8–4.3 pp** (primarily on complex multiple-choice audio comprehension `AudioMC-v2`), increases premature-claim rate to **34.7–36.0%** (of which the opener contributes `32.7–33.0%`), and defers the first *substantive* reasoning clause to `~3.35s` while the ~2 s opener plays. Keep `Think-First · 240` as the default for accuracy-critical tasks and switch to `Speak-First` when immediate sub-400 ms conversational responsiveness is prioritized.
3. **Short queries (`Scheme-B`)**: when `<think>` takes ~45 tokens (`Native` `0.47s`), `Think-First` adds ~`0.04–0.06s` scheduling overhead (`0.51–0.53s`), while `Speak-First` still responds in `0.32s`.

## System Prompt & Runtime Behavior

### System Prompt (`--instructions`)

Both `tws.dual.realtime_server` and `tws.dual.web` share the same default `system` prompt (`INSTRUCTIONS` in `tws/dual/realtime_session.py`):

```text
You are speaking live with the user over audio, not text chat.
```

- **How to override**: pass `--instructions "..."` on `realtime_server` or `web` (pass `--instructions ""` to omit the `system` message completely). On `/v1/realtime`, clients can also override it per session via `session.update` (`session.instructions`). `DualConfig.system_prompt` itself defaults to `""`, and the offline `tws.dual.demo` CLI leaves it empty.
- **Why `"short"` / `"concise"` is intentionally omitted**:
  - Leaving the `system` prompt completely empty occasionally causes the base model to treat live voice turns as text chat (for example, claiming it can see the user typing).
  - Conversely, adding explicit brevity directives such as *"Keep replies short and concise"* noticeably suppresses reasoning depth on `Realtime1-Mini-Thinker`. In a 50-question controlled GPU check on `vLLM-Omni` (20 Big Bench Audio logic + 10 hard math/logic + 20 Argon audio reasoning items, `T=0.0`), adding brevity wording cut `<think>` length by ~41–42% (BBA median `519.5 → 288.5` tokens), dropped `≥240`-token mid-thought overlap triggers on BBA from `18/20` to `11/20`, and rushed one multi-step navigation item to a wrong answer.
  - The voice-only default grounds the model in a live audio call while preserving deep reasoning and mid-thought overlap on complex questions (`19/20` BBA, `10/10` hard math/logic, `16/20` BBA turns reaching `≥240` think tokens).
- **F vs. A prompt separation**:
  - **F** sees only the `system` prompt (if non-empty) and conversation history — never speaking-style directives or partial-speech constraints.
  - **A** receives internal control notes (`tws/dual/pace.py`) only on its own branch: `MID_FIRST`, `MID_NEXT` (with explicit anti-drift pivot `PIVOT_DRIFT`), `MID_NO_TOOL`, `FINAL_NOTE`, `FINAL_NOTE_AFTER_OPENER`, `LIMIT_NOTE`, `LIMIT_NOTE_AFTER_OPENER`, `FINAL_NOTE_TOOLS`, and `LIMIT_NOTE_TOOLS`. `AnswerText` (`tws/dual/answer.py`, `tws/dual/spoken.py`, `tws/dual/mathspeech.py`) further strips Markdown/tables and converts math expressions into speakable text before TTS.

### Dynamic `Speak-First` (MPS v2 + A2) & `final_rescue`

When `--first-segment speak_first` is selected (or toggled live in the Web UI):

1. **Zero hardcoded filler scripts**: the opener is always dynamically generated by the model in parallel with F (`t = 0`), placing `OPEN_NOTE` in a trailing `user` turn and `OPEN_THINK_GUARD` + `SPOKEN_STYLE` inside a closed `<think>...</think>` prefix (`continue_final_message=true, enable_thinking=false`) so base audio + KV prefix caching remains 100% intact.
2. **Soft cap (`20`) + punctuation grace window (`+12` = `32`)**: before `opener_max_tokens=20`, the opener stops only on a complete sentence end; once `≥20` tokens are reached without one, it enters a `opener_grace_tokens=12` grace window and cuts cleanly at the first safe balanced clause boundary. Any `<tool_call>` or `delta.tool_calls` during opener generation immediately aborts and suppresses the opener (`tool_suppressed`).
3. **A2 no-boundary guard**: if the opener hits the 32-token hard cap or stops early with no safe punctuation boundary, it is cleanly suppressed (`no_boundary`, 0 bytes sent to TTS) and hands off seamlessly to mid-thought/final generation.
4. **One-shot `final_rescue` preserving tool calls**: because HTTP serving engines do not support logit-level EOS masking, a base model given only an opener prefix can occasionally emit immediate EOS on the primary final call. When that happens with no substantive speech and no tool calls, `Articulation` automatically issues one `final_rescue` continuation (`FINAL_NOTE_AFTER_OPENER` / `LIMIT_NOTE_AFTER_OPENER`, without repeating the opener prefix) while preserving both structured `delta.tool_calls` and raw `<tool_call>` XML parsing (`0.00%` opener-only stalls on 779 items).

### Mind Pacing & Stage A+ Boundary Protection

Engine-backed runs (`ENGINE` in `tws/dual/config.py`) use `joint="serial"`, `first_segment="think_first"` (default), and `draft_one_segment=True` (during an ATD `eager` event, A prepares at most one substantive segment and holds playback until `turn_end` commits):

- **First mid-thought call (`--pace`, default `240/320`)**: presets `240/320`, `120/160`, and `80/120` (CLI `--pace` on `realtime_server`; live toggle in `web` UI). A waits until F reaches a thought sentence boundary after `first_think_tokens` (`240`) tokens, or fires at `think_first_tokens` (`320`). This is only an A-start gate — F continues thinking up to `--max-think` (`8192`).
- **Subsequent mid-thought calls**: `pace_tokens=80` / `pace_max_tokens=128`, gated by playback watermark `tau_seconds=1.2 s` (`tau_auto` raises `tau` to measured decode+TTS lead time + `0.3 s`).
- **Expanded `simple_turns` routing**: `think_mode="auto"` skips thinking for short confirmation/greeting text turns across Chinese, English, and Japanese (`DEFAULT_SIMPLE_TURNS` in `tws/dual/config.py`); raw audio turns without a transcript always think. Pass `--no-thinking` on `realtime_server` to disable thinking globally.
- **Stage A+ 3-state boundary protection (`tws/dual/boundary.py`, `tws/dual/speak.py`)**: protects decimals (`3.14`), thousands (`3,000`), timestamps (`12:30`), URLs and cross-chunk domains (`http://`, `https://example.com`), line-start list numbers (`1.`), title vs. clause-ending abbreviations (`Dr. Smith` vs. `etc. The answer is B.`), ellipses, and balanced quotes/brackets/Markdown spans, absorbing trailing closing quotes/delimiters cleanly. Once audio playback has started (`sent > 0`), `_release()` prefers full sentence ends and holds comma splits until `≥16` characters accumulate (`first_min_segment_tokens=8`, `min_segment_tokens=16`, `emit_min_chars=8`).

### Barge-In & Interruption History

When the caller barges in (`turn_start`) or cancels a response (`response.cancel`):

1. **Immediate teardown**: unplayed browser AudioWorklet / playout audio, pending and in-flight TTS HTTP streams, active F/A SSE streams, and queued `outbox` text are aborted and discarded immediately (`0.4 ms` active abort on `vLLM-Omni`).
2. **History accounting (`tws/dual/live.py`, `tws/dual/realtime_session.py`, `tws/dual/turn.py`)**:
   - **Unheard turn → dropped**: if interruption happened before any complete text was heard (`played == ""` / `said == ""`), no blank `assistant` turn is added to history.
   - **Partially heard turn → kept with explicit marker**: only the heard prefix stays in history with `interrupted=True`, and `render_turns()` appends ` [interrupted by user]` (`INTERRUPTED_TAG`) to the model-facing context (kept out of UI transcripts).
3. **Next turn stays think-while-speaking**: after a barge-in, the very next turn resumes normal dual-stream pacing.

### TTS & Default Voice (`tws/dual/fish_tts.py`)

- **`--tts server` (default)**: connects to a local OpenAI-compatible `s2-pro` `/v1/audio/speech` server (`--tts-url`, default `http://127.0.0.1:8091/v1`), reuses `../realtime/voices/agent.wav` (override with `--voice <wav>` and `--voice-text`), and resamples 44.1 kHz → 16 kHz via `soxr`.
- **`--tts fish`**: connects to the hosted Fish Audio `/v1/tts` API (`s2-pro`, 16 kHz PCM; API key via `FISH_API_KEY`, `--tts-key-env`, or `--fish-key-file`). Pins default `FISH_VOICE = "faccba1a8ac54016bcfc02761285e67f"` (gentle Chinese/bilingual female voice from Fish Audio's public library) because omitting `reference_id` causes `s2-pro` to sample a random speaker per clause. Override with `--voice <reference_id>`.
- **`--tts silent`**: paced silent PCM output (`realtime_server` and `demo`).

## Directory Structure

```
think_while_speaking/
├── assets/         # Vector SVG diagrams & 779-item benchmark figures (tws-timeline, tws-benchmark-table, tws-latency-accuracy)
├── scripts/        # Figure regeneration script (gen_benchmark_figures.py)
├── requirements.txt
├── tws/
│   ├── model/      # ModelAdapter, 16 kHz WAV helpers, OpenAIChatAdapter (/v1/chat/completions),
│   │               # chat_format (Way A + enable_thinking=False), chat_stream (empty-reasoning & length guards), tools, MockAdapter
│   ├── policy/     # Shared scheduling policy config (PolicyConfig, default.yaml)
│   ├── runtime/    # Events, playback ledger, session abstraction, TurnTakingAdapter
│   └── dual/       # DualTurn, Mind Pacing, Articulation (MPS v2+A2 opener, final_rescue), Stage A+ boundary.py,
│                   # SpokenText/MathSpeech, DualEngine, ATDTurnTaking, EnergyVAD, LiveSession,
│                   # SpeechServerTTS / FishStreamTTS, FishStt, OpenAI Realtime server (realtime_*.py),
│                   # Browser UI (web.py + web_cli.py + web.html), WAV CLI (demo.py)
└── tests/          # 19 CPU unit & loopback integration tests (including speak_first, Stage A+, final_rescue, tool calling)
```

## Quickstart (CPU, Immediately Runnable)

```bash
cd think_while_speaking
pip install -r requirements.txt

# 1. Run all 19 CPU tests (no GPU, no external servers required)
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
> **vLLM-Omni parser pairing:** If you enable tool parsing (`--enable-auto-tool-choice --tool-call-parser qwen3_coder`), you **must** pair it with `--reasoning-parser qwen3` (and pass `--server-parses` to `realtime_server` / `web` / `demo`). Running `qwen3_coder` without `--reasoning-parser qwen3` causes `vLLM-Omni`'s streaming chat handler to silently strip `</think>` on requests with `tools`. Running with neither parser (raw mode, no `--server-parses`) also works cleanly.

```bash
# Terminal 1: Thinker on public vLLM-Omni (from ../realtime)
# Option 1 (recommended when using tools): paired reasoning + tool parsers (pass --server-parses to TWS client)
cd ../realtime
CUDA_VISIBLE_DEVICES=0 vllm serve fishaudio/realtime1-mini-thinker --omni \
  --deploy-config fish_omni_thinker.yaml \
  --port 8000 --enable-prefix-caching \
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
# Add --first-segment speak_first for sub-400 ms MPS v2+A2 dynamic opening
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
- `--first-segment {think_first,speak_first}` (all entrypoints, default `think_first`): chooses Think-First or MPS v2+A2 dynamic Speak-First (`web` can also toggle modes live in the browser UI).
- `--opener-max-tokens N` / `--opener-grace-tokens N` (all entrypoints, defaults `20` / `12`): soft target and punctuation grace window for dynamic `speak_first` openers.
- `--instructions "..."` (`realtime_server` / `web`): overrides the default voice-only `system` prompt (pass `""` to omit it).
- `--pace {240/320,120/160,80/120}` (`realtime_server`, default `240/320`): sets the first mid-thought A threshold (`web` switches presets live in the browser UI).
- `--max-think N` (all entrypoints, default `8192`): maximum F thinking tokens per turn; `--no-thinking` (`realtime_server`) disables `<think>` globally.
- `--server-parses` (all entrypoints): enables compatibility with servers running paired `--reasoning-parser qwen3` + `--tool-call-parser qwen3_coder` (including empty-reasoning turns).
- `--tts {server,fish,silent}` (`web` supports `server` / `fish`): `--tts fish` uses hosted Fish Audio `/v1/tts` (`FISH_API_KEY`, `--tts-key-env`, or `--fish-key-file`); `--voice` overrides the reference WAV (`server`) or Fish Audio `reference_id` (`fish`, default `faccba1a8ac54016bcfc02761285e67f`).
- `--thinker-key-env THINKER_API_KEY` sends a bearer token when connecting to an authenticated OpenAI-compatible server.
- `--tokenizer <hf-repo-or-path>` selects the tokenizer used locally for pacing/token-counting (defaults to `--thinker-model`, falling back to offline byte-level tokenization if unavailable; pass `--tokenizer none` to stay fully offline).
- `--turn-taking {atd,vad}` (`web` defaults to `atd`, `demo` defaults to `vad`): switches between `realtime/atd_server` and built-in energy VAD.
- `--stt` (`web`, requires Fish Audio API key) displays live caller transcripts in the browser UI; `--out-root DIR` / `--no-record` control browser session recordings.

## Verification Scope & Known Limitations

> [!IMPORTANT]
> - **Verified on CPU loopback**: all 19 tests in `tests/` pass (scripted `/v1/chat/completions`, closed-think `enable_thinking=False`, `--reasoning-parser` / `--server-parses` empty-reasoning & `length` tool guards, Way A `continue_final_message` + `chat_template.jinja` normalization, MPS v2+A2 `speak_first` soft-cap/grace-window/`no_boundary`/`tool_suppressed`, one-shot `final_rescue` with structured & raw tool calls, Stage A+ punctuation boundaries, `input_audio` WAV encoding, loopback ATD, `/v1/realtime` draft/overlap/barge-in, `[interrupted by user]` + empty-turn drop history semantics, pinned `FISH_VOICE`, CLI + Web UI live mode toggle, browser `/ws` + `node --check`, and WAV replay).
> - **Verified on live GPU (`fishaudio/realtime1-mini-thinker` on public `vLLM-Omni`)**:
>   - **779-item locked benchmark + 12-run full-duplex E2E** across all 5 modes (`Native`, `Think-First 240/120`, `Speak-First 240/120`) on 8× B200 with public `vLLM-Omni` (`MTP=3`, APC, `--reasoning-parser qwen3`, `--tool-call-parser qwen3_coder`);
>   - **Live real-time voice serving** on B200 (`vLLM-Omni` + `realtime/atd_server` + hosted Fish `s2-pro` TTS) verified across `/v1/realtime` audio E2E, concurrent F/A overlap, multi-step tool calling, mid-turn barge-in + next-turn TWS, live browser AudioWorklet UI sessions, 10-scenario barge-in history A/B test, and 50-question `system_prompt` trade-off check.
> - **Not yet verified / known limitations**:
>   - Local self-hosted `sgl-omni` `s2-pro` TTS (`--tts server`) and `SGLang-Omni` as the Thinker backend have not yet been tested end-to-end on GPU with `think_while_speaking/` (validated via CPU loopback and protocol parity with `realtime/`).
>   - The repository's `evals/duplex_interaction` and `evals/tau_voice` harnesses have not yet been run end-to-end against `tws.dual.realtime_server`.
>   - Because this runtime is training-free over an unmodified checkpoint, `Speak-First` trades 3.8–4.3 pp of 779-item accuracy (mainly on multi-choice audio `AudioMC-v2`) for sub-400 ms TTFA; base-model speech-recognition mistakes on very fast or clipped audio can also occur.
>   - Keep `--max-think` at or below `max_new_tokens` (handled automatically in all CLI entrypoints) so Formulation finishes in a single request without mid-`<think>` continuation.

## Tests

```bash
cd think_while_speaking
python -m pytest -q tests
```

Optional test prerequisite: if `node` is installed on `PATH`, `tests/dual_web.py` also syntax-checks the embedded browser script and AudioWorklets with `node --check` (otherwise that sub-check is skipped).
