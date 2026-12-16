# Training-Free Think-While-Speaking for Realtime1-Mini

> [!NOTE]
> **Parallel experimental runtime.** This directory lives alongside [`realtime/`](../realtime) without modifying it. It implements a **100% training-free dual-stream** think-while-speaking runtime for an unmodified `Realtime1-Mini` audio-reasoning model, reusing [`realtime/atd_server`](../realtime/atd_server) and the same `s2-pro` / Fish Audio streaming speech setup as [`realtime/`](../realtime).

## Overview

In standard audio-reasoning serving (`realtime/`), the model finishes its entire `<think>...</think>` block before producing its first spoken word. **Think-While-Speaking** keeps model weights completely unmodified and coordinates two sessions of one model on a single worker thread:

- **Formulation (F)** — keeps an open `<think>...</think>` reasoning stream over the caller's raw audio and settled conversation history. F never sees speaking prompts or partial speech branches.
- **Articulation (A)** — forks from F's current prefix to produce short spoken segments while F is still thinking, paced by real PCM playback progress (`tau_seconds` / adaptive lead-time estimation) and mind pacing (`first_think_tokens`, `pace_tokens`). Once F finishes thinking, A continues directly from F's final answer turn (`FINAL_NOTE`) to complete or correct the reply concisely.

```
browser / wav ──► turn detection   fishaudio/realtime1-mini-atd      (../realtime/atd_server, 320 ms WS, or EnergyVAD)
                         │  Opened / EagerEnd / Resumed / TurnEnd / BargeIn / HeldBackchannel
                         ▼
                  LiveSession (clock, playback ledger, draft hold/commit, barge-in rollback)
                         ├──► DualEngine (F thinking stream + A forked speech calls via ModelAdapter / RemoteAdapter)
                         │         └──► AnswerText (byte-safe decode, spoken math, Markdown/table stripping)
                         └──► SpeechWorker (s2-pro /v1/audio/speech or hosted Fish API /v1/tts) ──► BrowserPlayer / Timeline
```

### Alignment with [`realtime/`](../realtime)

| Component | [`realtime/`](../realtime) | `think_while_speaking/` |
| --- | --- | --- |
| **Turn detection** | `atd_server` (`fishaudio/realtime1-mini-atd`, 320 ms WS) | Connects directly to the same `realtime/atd_server` (`/v1/atd/session?sr=16000`), or `--turn-taking vad` |
| **Speech (TTS)** | `--tts server` (`s2-pro` `/v1/audio/speech`, `voices/agent.wav`) or `--tts fish` (`FISH_API_KEY`) | Same `--tts server` (reuses `../realtime/voices/agent.wav`, 44.1 kHz → 16 kHz via `soxr`) and `--tts fish` (hosted Fish Audio API `/v1/tts` @ 16 kHz) |
| **Agent model** | OpenAI `/v1/chat/completions` (vLLM-Omni / SGLang-Omni) | Custom SGLang-style `/generate` contract (`tws/model/remote.py`, see **Serving Backend Contract** below) or custom `ModelAdapter` |
| **Client UI / Protocol** | OpenAI Realtime WebSocket (`/v1/realtime`) | Built-in browser AudioWorklet voice UI (`tws.dual.web`) & offline WAV CLI (`tws.dual.demo`) |

## Directory Structure

```
think_while_speaking/
├── requirements.txt
├── tws/
│   ├── model/      # ModelAdapter interface, CausalLogMel frontend, RemoteAdapter (/generate), MockAdapter
│   ├── policy/     # Shared scheduling policy config (PolicyConfig, default.yaml)
│   ├── runtime/    # Events, playback ledger, session abstraction, TurnTakingAdapter
│   └── dual/       # DualTurn, Mind Pacing, Articulation, SpokenText/MathSpeech, DualEngine,
│                   # ATDTurnTaking (WS client for realtime/atd_server), EnergyVAD, LiveSession,
│                   # SpeechServerTTS / FishStreamTTS, FishStt, Browser UI (web.py + web.html), WAV CLI (demo.py)
└── tests/          # 16 CPU unit & integration tests (MockAdapter + loopback ATD/TTS/STT/engine servers)
```

## Quickstart (CPU, Immediately Runnable)

```bash
cd think_while_speaking
pip install -r requirements.txt

# 1. Run all 16 CPU tests (no GPU, no external servers required)
python -m pytest -q tests

# 2. Offline dual-stream demo on CPU (MockAdapter + silent audio)
python -m tws.dual.demo --mock --out ./demo_out

# 3. Local browser voice UI preview on CPU (http://127.0.0.1:8765)
python -m tws.dual.web --mock --host 127.0.0.1 --port 8765
```

> [!NOTE]
> **Session recordings.** By default, `tws.dual.web` writes each session's audio, transcripts, and logs under `./recordings/<timestamp>-<id>/`. Pass `--no-record` to disable audio recording.

## Serving Backend Contract (Live GPU Inference)

> [!IMPORTANT]
> **Why `RemoteAdapter` does not use OpenAI `/v1/chat/completions`.** Training-free mid-thought branching forks exact token prefixes inside an open `<think>` block and continues partial assistant replies token-by-token. `tws/model/remote.py` therefore targets a custom SGLang-compatible `/generate` + `/abort_request` endpoint rather than public `vLLM-Omni` `/v1/chat/completions` or stock upstream SGLang (whose native schema expects `audio_data` rather than precomputed causal log-mel `audio_features`).
>
> Public open-source builds of `vLLM-Omni` / upstream `SGLang` do **not** expose this custom `audio_features` `/generate` contract out of the box. To run live GPU inference, either connect `RemoteAdapter` to an SGLang server build implementing the contract below, or implement `tws.model.adapter.ModelAdapter` for your own serving engine.

### Required `/generate` and `/abort_request` Contract (`tws/model/remote.py`)

1. **`POST /generate`** (SSE `text/event-stream`, JSON body):
   - `rid`: unique request ID string (used for `/abort_request`).
   - `input_ids`: full token-ID prompt list, with each audio turn represented by `<|audio_start|>`, `get_feat_extract_output_lengths(T)` copies of `<|audio_pad|>`, and `<|audio_end|>`.
   - `audio_features` *(optional, omitted for text-only turns)*: list of `{"shape": [128, T], "dtype": "float32", "data": "<base64 raw bytes>"}` causal log-mel tensors (matching `tws/model/audio.py`, 13 audio patches per 100 mel frames).
   - `stream`: `true`.
   - `sampling_params`: `{"max_new_tokens": int, "temperature": float, "stop_token_ids": [im_end_id, think_close_id]}` — the stop token ID itself must be included in `output_ids` when triggered.
   - **SSE chunks**: `data: {"output_ids": [...], "meta_info": {"completion_tokens": int, "finish_reason": {"type": "stop" | "length" | "abort"}}}`. Both **incremental deltas** and **stock cumulative `output_ids`** arrays are handled automatically by `extract_delta()`.
2. **`POST /abort_request`** (JSON body `{"rid": "..."}`): cancels the active backend generation.

### Connecting a Compatible Engine with `realtime/atd_server` & `s2-pro`

Once a compatible `/generate` server for `fishaudio/realtime1-mini-thinker` is listening on port `30112`:

```bash
# Terminal 1: turn detection (from ../realtime)
cd ../realtime
CUDA_VISIBLE_DEVICES=1 python -m atd_server.server --model fishaudio/realtime1-mini-atd --port 9300

# Terminal 2: local open-weight speech (from ../realtime; or skip and pass --tts fish with FISH_API_KEY)
CUDA_VISIBLE_DEVICES=1 sgl-omni serve --model-path fishaudio/s2-pro --config examples/configs/s2pro_tts.yaml --port 8091 \
  --vocoder.factory.stream_stride 12 --vocoder.factory.stream_followup_stride 20 --tts_engine.engine.mem_fraction_static 0.5

# Terminal 3: browser voice UI (http://127.0.0.1:8765)
cd ../think_while_speaking
python -m tws.dual.web \
  --engine http://127.0.0.1:30112 \
  --checkpoint fishaudio/realtime1-mini-thinker \
  --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --host 127.0.0.1 --port 8765
```

- Pass `--tts fish` (with `FISH_API_KEY` set) to use the hosted Fish Audio `/v1/tts` API instead of a local `s2-pro` GPU server.
- Pass `--turn-taking vad` to use the built-in energy VAD instead of `realtime/atd_server`.
- Pass `--stt` (requires `FISH_API_KEY`) to display live user transcripts in the browser UI.
- For offline WAV replay with optional barge-in:

```bash
python -m tws.dual.demo \
  --engine http://127.0.0.1:30112 \
  --checkpoint fishaudio/realtime1-mini-thinker \
  --wav path/to/question.wav \
  --barge-wav path/to/interrupt.wav \
  --turn-taking atd --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --out ./demo_out
```

## Tests

```bash
cd think_while_speaking
python -m pytest -q tests
```

Optional test prerequisite: if `node` is installed on `PATH`, `tests/dual_web.py` also syntax-checks the embedded browser script and AudioWorklets with `node --check` (otherwise that sub-check is skipped).
