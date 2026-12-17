# Training-Free Think-While-Speaking for Realtime1-Mini

> [!NOTE]
> **Parallel experimental runtime.** This directory lives alongside [`realtime/`](../realtime) without modifying it. It implements a **100% training-free dual-stream** think-while-speaking runtime for an unmodified `Realtime1-Mini-Thinker`, running on **the same public open-source `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` serving stack**, [`realtime/atd_server`](../realtime/atd_server), and `s2-pro` / Fish Audio streaming TTS as [`realtime/`](../realtime).

## Overview

In standard audio-reasoning serving (`realtime/`), the model finishes its entire `<think>...</think>` block before producing its first spoken word. **Think-While-Speaking** keeps model weights and `chat_template.jinja` completely unmodified and coordinates two logical streams over standard `/v1/chat/completions`:

- **Formulation (F)** — keeps one open streaming `/v1/chat/completions` request (`chat_template_kwargs={"enable_thinking": true}`, `skip_special_tokens=false`, `stop=["</think>"]`) over the caller's raw 16 kHz WAV `input_audio` turns and settled history. F never sees speaking prompts or partial speech branches.
- **Articulation (A)** — closes F's thinking **in place** inside the final `assistant` message (`<think>\n{F_so_far}\n{note}\n</think>\n\n{said_so_far}`) and continues via `continue_final_message=true, add_generation_prompt=false` (**Way A**). This keeps the default `chat_template.jinja` intact and lets vLLM-Omni / SGLang-Omni reuse the prefix cache across all audio and F thinking tokens. Once F closes `</think>`, A continues once more with `FINAL_NOTE` to finish or concisely correct the answer.
- **Cancellation** — aborts any in-flight stream by closing its HTTP/SSE connection immediately (no proprietary `/abort_request` endpoint or local log-mel extractor).

```
OpenAI Realtime client / browser / WAV
         │
         ▼
  turn detection    fishaudio/realtime1-mini-atd   (../realtime/atd_server, 320 ms WS, or EnergyVAD)
         │  turn_start / eager / resumed / turn_end / barge-in
         ▼
  RealtimeSession (/v1/realtime)  |  LiveSession (web UI / WAV CLI)
         ├──► DualEngine (F thinking stream + A in-place continuation via OpenAIChatAdapter /v1/chat/completions)
         │         └──► AnswerText (byte-safe decode, spoken math, Markdown/table stripping)
         └──► Streaming TTS (s2-pro /v1/audio/speech or hosted Fish API /v1/tts) ──► Playout / BrowserPlayer
```

### Alignment with [`realtime/`](../realtime)

| Component | [`realtime/`](../realtime) | `think_while_speaking/` |
| --- | --- | --- |
| **Agent model** | Public `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` (`input_audio` WAV base64) | Same public `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` (`tws/model/openai_chat.py`, Way A `continue_final_message=true`) |
| **Turn detection** | `atd_server` (`fishaudio/realtime1-mini-atd`, 320 ms WS) | Connects directly to the same `realtime/atd_server` (`/v1/atd/session?sr=16000`), or `--turn-taking vad` (`web` / `demo`) |
| **Speech (TTS)** | `--tts server` (`s2-pro` `/v1/audio/speech`, `voices/agent.wav`) or `--tts fish` (`FISH_API_KEY`) | Same `--tts server` (reuses `../realtime/voices/agent.wav`, 44.1 kHz → 16 kHz via `soxr`) and `--tts fish` |
| **Client interfaces** | OpenAI Realtime GA WebSocket (`/v1/realtime`, with tool calling) | **All three**: OpenAI Realtime GA WebSocket (`tws.dual.realtime_server`, voice-only, compatible with `evals/duplex_interaction`), browser AudioWorklet UI (`tws.dual.web`), and offline WAV CLI (`tws.dual.demo`) |

## Directory Structure

```
think_while_speaking/
├── requirements.txt
├── tws/
│   ├── model/      # ModelAdapter interface, 16 kHz WAV helpers, OpenAIChatAdapter (/v1/chat/completions),
│   │               # chat_format (Way A payload + chat_template normalization), MockAdapter
│   ├── policy/     # Shared scheduling policy config (PolicyConfig, default.yaml)
│   ├── runtime/    # Events, playback ledger, session abstraction, TurnTakingAdapter
│   └── dual/       # DualTurn, Mind Pacing, Articulation, SpokenText/MathSpeech, DualEngine,
│                   # ATDTurnTaking, EnergyVAD, LiveSession, SpeechServerTTS / FishStreamTTS, FishStt,
│                   # OpenAI Realtime server (realtime_server.py / realtime_session.py / realtime_wire.py),
│                   # Browser UI (web.py + web.html), WAV CLI (demo.py)
└── tests/          # 17 CPU unit & loopback integration tests (including /v1/chat/completions & /v1/realtime)
```

## Quickstart (CPU, Immediately Runnable)

```bash
cd think_while_speaking
pip install -r requirements.txt

# 1. Run all 17 CPU tests (no GPU, no external servers required)
python -m pytest -q tests

# 2. Offline dual-stream demo on CPU (MockAdapter + silent audio)
python -m tws.dual.demo --mock --out ./demo_out

# 3. Local browser voice UI preview on CPU (http://127.0.0.1:8765)
python -m tws.dual.web --mock --host 127.0.0.1 --port 8765

# 4. OpenAI Realtime WebSocket server preview (requires an ATD server on --atd-url)
python -m tws.dual.realtime_server --mock --atd-url ws://127.0.0.1:9300/v1/atd/session --port 8795
```

> [!NOTE]
> **Session recordings.** By default, `tws.dual.web` writes each session's audio, transcripts, and logs under `./recordings/<timestamp>-<id>/`. Pass `--no-record` to disable audio recording.

## Running with Public `vLLM-Omni` + `atd_server` + `s2-pro`

Start the exact same three model servers used by [`realtime/README.md`](../realtime/README.md) (no `--reasoning-parser` or custom `chat_template` required; servers running `--reasoning-parser` are also supported):

```bash
# Terminal 1: Thinker on public vLLM-Omni (from ../realtime)
cd ../realtime
CUDA_VISIBLE_DEVICES=0 vllm serve fishaudio/realtime1-mini-thinker --omni \
  --deploy-config fish_omni_thinker.yaml \
  --port 8000 --enable-prefix-caching \
  --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'

# Terminal 2: Turn detection (from ../realtime)
CUDA_VISIBLE_DEVICES=1 python -m atd_server.server --model fishaudio/realtime1-mini-atd --port 9300

# Terminal 3: Local open-weight speech (from ../realtime; or skip and pass --tts fish with FISH_API_KEY)
CUDA_VISIBLE_DEVICES=1 sgl-omni serve --model-path fishaudio/s2-pro --config examples/configs/s2pro_tts.yaml --port 8091 \
  --vocoder.factory.stream_stride 12 --vocoder.factory.stream_followup_stride 20 --tts_engine.engine.mem_fraction_static 0.5
```

Then launch any of the three Think-While-Speaking entrypoints from `think_while_speaking/`:

```bash
cd ../think_while_speaking

# Option A: OpenAI Realtime GA WebSocket server (ws://127.0.0.1:8795/v1/realtime, GET /health)
# Compatible with ../evals/duplex_interaction
python -m tws.dual.realtime_server \
  --thinker-url http://127.0.0.1:8000/v1 \
  --thinker-model fishaudio/realtime1-mini-thinker \
  --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --host 127.0.0.1 --port 8795

# Option B: Built-in browser AudioWorklet voice UI (http://127.0.0.1:8765)
python -m tws.dual.web \
  --thinker-url http://127.0.0.1:8000/v1 \
  --thinker-model fishaudio/realtime1-mini-thinker \
  --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --host 127.0.0.1 --port 8765

# Option C: Offline WAV replay CLI (with optional barge-in)
python -m tws.dual.demo \
  --thinker-url http://127.0.0.1:8000/v1 \
  --thinker-model fishaudio/realtime1-mini-thinker \
  --wav path/to/question.wav \
  --barge-wav path/to/interrupt.wav \
  --turn-taking atd --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --out ./demo_out
```

Useful flags:
- `--tts fish` (with `FISH_API_KEY` set) uses the hosted Fish Audio `/v1/tts` API instead of a local `s2-pro` GPU server.
- `--thinker-key-env THINKER_API_KEY` sends a bearer token when connecting to an authenticated OpenAI-compatible server.
- `--tokenizer <hf-repo-or-path>` selects the tokenizer used locally for pacing/token-counting (defaults to `--thinker-model`, falling back to offline byte-level tokenization if unavailable; pass `--tokenizer none` to stay fully offline).
- `--turn-taking vad` (`web` / `demo`) uses the built-in energy VAD instead of `realtime/atd_server`.
- `--stt` (`web`, requires `FISH_API_KEY`) displays live caller transcripts in the browser UI.

## Verification Scope & Known Limitations

> [!IMPORTANT]
> - **Verified on CPU loopback**: all 17 tests in `tests/` pass (scripted `/v1/chat/completions` streaming, `--reasoning-parser` compatibility, Way A `continue_final_message` payload & `chat_template.jinja` whitespace normalization, `input_audio` WAV encoding, loopback ATD, loopback `/v1/realtime` draft/overlap/barge-in, browser `/ws`, and WAV replay).
> - **Live GPU `vLLM-Omni` / `SGLang-Omni` end-to-end check pending**: multimodal `input_audio` requests combined with `continue_final_message=true`, `add_generation_prompt=false`, `stop=["</think>"]`, and `include_stop_str_in_output=true` have not yet been verified on a live GPU `vLLM-Omni` server. Keep `--max-think` at or below `max_new_tokens` (automatic in all CLI entrypoints) so Formulation completes in a single request without mid-`<think>` continuation.
> - **No tool calling in `/v1/realtime`**: `tws.dual.realtime_server` targets voice-only full-duplex conversation (`evals/duplex_interaction`). For tool-calling benchmarks (`evals/tau_voice`), continue using [`realtime/`](../realtime).

## Tests

```bash
cd think_while_speaking
python -m pytest -q tests
```

Optional test prerequisite: if `node` is installed on `PATH`, `tests/dual_web.py` also syntax-checks the embedded browser script and AudioWorklets with `node --check` (otherwise that sub-check is skipped).
