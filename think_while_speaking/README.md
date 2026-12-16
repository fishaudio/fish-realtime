# Training-Free Think-While-Speaking for Realtime1-Mini

> [!NOTE]
> **Parallel experimental runtime.** This directory lives alongside [`realtime/`](../realtime) without modifying it. It implements a **100% training-free dual-stream** think-while-speaking runtime for an unmodified `Realtime1-Mini` audio-reasoning model, reusing the open turn detector ([`realtime/atd_server`](../realtime/atd_server)) and the same local/API `s2-pro` streaming speech setup as [`realtime/`](../realtime).

## Overview

In standard audio-reasoning serving (`realtime/`), the model finishes its entire `<think>...</think>` block before producing its first spoken word. **Think-While-Speaking** keeps the weights completely unmodified and splits one model into two coordinated sessions on a single worker thread:

- **Formulation (F)** — keeps an open `<think>...</think>` reasoning stream over the caller's raw audio and settled conversation history. F never sees speaking prompts or partial speech branches.
- **Articulation (A)** — forks from F's current prefix to produce short spoken segments while F is still thinking, paced by real PCM playback progress (`tau_seconds` / adaptive lead-time estimation) and mind pacing (`first_think_tokens`, `pace_tokens`). Once F finishes thinking, A continues directly from F's final answer turn (`FINAL_NOTE`) to complete or correct the reply concisely.

```
browser / wav ──► turn detection   fishaudio/realtime1-mini-atd      (../realtime/atd_server, every 320 ms, or EnergyVAD)
                         │  Opened / EagerEnd / Resumed / TurnEnd / BargeIn / HeldBackchannel
                         ▼
                  LiveSession (clock, playback ledger, draft hold/commit, barge-in rollback)
                         ├──► DualEngine (F thinking stream + A forked speech calls via SGLang /generate)
                         │         └──► AnswerText (byte-safe decode, spoken math, Markdown/table stripping)
                         └──► SpeechWorker (s2-pro /v1/audio/speech or Fish Audio /v1/tts) ──► BrowserPlayer / Timeline
```

### Alignment with [`realtime/`](../realtime)

| Component | [`realtime/`](../realtime) | `think_while_speaking/` |
| --- | --- | --- |
| **Turn detection** | `atd_server` (`fishaudio/realtime1-mini-atd`, 320 ms WS) | Connects directly to the same `realtime/atd_server` (`/v1/atd/session?sr=16000`), or `--turn-taking vad` |
| **Speech (TTS)** | `--tts server` (`s2-pro` `/v1/audio/speech`, `voices/agent.wav`) or `--tts fish` (`FISH_API_KEY`) | Same `--tts server` (reuses `../realtime/voices/agent.wav`) and `--tts fish` (`FISH_API_KEY`) |
| **Agent model** | OpenAI `/v1/chat/completions` (vLLM-Omni / SGLang-Omni) | SGLang native `/generate` (`input_ids` + causal log-mel `audio_features`, see below) |
| **Client UI / Protocol** | OpenAI Realtime WebSocket (`/v1/realtime`) | Built-in browser AudioWorklet voice UI (`tws.dual.web`) & offline WAV CLI (`tws.dual.demo`) |

> [!IMPORTANT]
> **Engine API requirement (`tws/model/remote.py`).** Because training-free mid-thought branching forks token prefixes inside an open `<think>` block and continues partial assistant outputs token-by-token, `RemoteAdapter` talks to an **SGLang native `/generate` and `/abort_request`** endpoint accepting raw `input_ids` and causal log-mel `audio_features` (rather than OpenAI `/v1/chat/completions`). Use an SGLang server build that supports `Realtime1-Mini` native `/generate` audio feature inputs, or implement `ModelAdapter` for a custom backend.

## Directory Structure

```
think_while_speaking/
├── requirements.txt
├── tws/
│   ├── model/      # ModelAdapter interface, CausalLogMel frontend, SGLang /generate RemoteAdapter, MockAdapter
│   ├── policy/     # Shared scheduling policy config (PolicyConfig, default.yaml)
│   ├── runtime/    # Events, playback ledger, session abstraction, TurnTakingAdapter
│   └── dual/       # DualTurn, Mind Pacing, Articulation, SpokenText/MathSpeech, DualEngine,
│                   # ATDTurnTaking (WS client for realtime/atd_server), EnergyVAD, LiveSession,
│                   # SpeechServerTTS / FishStreamTTS, FishStt, Browser UI (web.py + web.html), WAV CLI (demo.py)
└── tests/          # 16 self-contained CPU unit & integration tests (mock model + loopback ATD/TTS servers)
```

## Run it

```bash
cd think_while_speaking
pip install -r requirements.txt
```

### 1. Browser Voice Demo (`tws.dual.web`)

```bash
# Terminal 1: turn detection (shared with ../realtime)
cd ../realtime
CUDA_VISIBLE_DEVICES=1 python -m atd_server.server --model fishaudio/realtime1-mini-atd --port 9300

# Terminal 2: speech with SGLang-Omni (shared with ../realtime; or skip and pass --tts fish with FISH_API_KEY)
CUDA_VISIBLE_DEVICES=1 sgl-omni serve --model-path fishaudio/s2-pro --config examples/configs/s2pro_tts.yaml --port 8091 \
  --vocoder.factory.stream_stride 12 --vocoder.factory.stream_followup_stride 20 --tts_engine.engine.mem_fraction_static 0.5

# Terminal 3: start your SGLang /generate server serving fishaudio/realtime1-mini-thinker on port 30112

# Terminal 4: launch the Think-While-Speaking web UI (http://127.0.0.1:8765)
cd ../think_while_speaking
python -m tws.dual.web \
  --engine http://127.0.0.1:30112 \
  --checkpoint fishaudio/realtime1-mini-thinker \
  --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --host 127.0.0.1 --port 8765
```

- Without a local TTS GPU, pass `--tts fish` (with `FISH_API_KEY` set) and optionally `--voice <voice_id>`.
- Without `atd_server`, pass `--turn-taking vad` to use the built-in energy VAD.
- Add `--stt` (requires `FISH_API_KEY`) to enable live user transcript display in the browser UI.

### 2. Offline WAV Replay (`tws.dual.demo`)

```bash
python -m tws.dual.demo \
  --engine http://127.0.0.1:30112 \
  --checkpoint fishaudio/realtime1-mini-thinker \
  --wav path/to/question.wav \
  --turn-taking vad \
  --tts server --tts-url http://127.0.0.1:8091/v1 \
  --out ./demo_out
```

Use `--tts silent` to run without a TTS server or API key, and `--barge-wav path/to/interrupt.wav` to simulate a mid-answer interruption.

## Tests (CPU, No GPU Required)

All 16 tests run locally on CPU using `MockAdapter` plus loopback servers mirroring `realtime/atd_server` and `/v1/audio/speech`:

```bash
cd think_while_speaking
# With pytest (matching ../realtime/tests):
python -m pytest -q tests

# Or directly with Python (no pytest required):
for m in mock_adapter policy_config runtime_events stop_tokens \
         dual_stream dual_commit dual_pace dual_math dual_gate \
         dual_joint dual_engine dual_live atd_ws dual_lifecycle \
         dual_web dual_record; do
  python -m tests.$m || exit 1
done
```
