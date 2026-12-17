# Training-Free Think-While-Speaking for Realtime1-Mini

> [!NOTE]
> **Parallel experimental runtime.** This directory lives alongside [`realtime/`](../realtime) without modifying it. It implements a **100% training-free dual-stream** think-while-speaking runtime for an unmodified `Realtime1-Mini-Thinker`, running on **the same public open-source `vLLM-Omni` / `SGLang-Omni` `/v1/chat/completions` serving stack**, [`realtime/atd_server`](../realtime/atd_server), and `s2-pro` / Fish Audio streaming TTS as [`realtime/`](../realtime).

## Overview

In standard audio-reasoning serving (`realtime/`), the model finishes its entire `<think>...</think>` block before producing its first spoken word. **Think-While-Speaking** keeps model weights and `chat_template.jinja` completely unmodified and coordinates two logical streams over standard `/v1/chat/completions`:

- **Formulation (F)** — keeps one open streaming `/v1/chat/completions` request (`chat_template_kwargs={"enable_thinking": true}`, `skip_special_tokens=false`, `stop=["</think>"]`, up to `--max-think` tokens) over the caller's raw 16 kHz WAV `input_audio` turns and settled history. F never sees speaking prompts or partial speech branches.
- **Articulation (A)** — closes F's thinking **in place** inside the final `assistant` message (`<think>\n{F_so_far}\n{note}\n</think>\n\n{said_so_far}`) and continues via `continue_final_message=true, add_generation_prompt=false` (**Way A**). This keeps the default `chat_template.jinja` intact and lets vLLM-Omni / SGLang-Omni reuse the prefix cache across all audio and F thinking tokens. Mid-thought calls hard-block tool calling so partial reasoning never triggers premature side effects. Once F closes `</think>` (or hits `--max-think`), A continues with `FINAL_NOTE` / `LIMIT_NOTE` to finish, concisely correct earlier speech, or invoke tools.
- **Cancellation** — aborts any in-flight F/A HTTP/SSE stream and in-flight TTS request immediately on barge-in or cancel (no proprietary `/abort_request` endpoint or local log-mel extractor).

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
| **Speech (TTS)** | `--tts server` (`s2-pro` `/v1/audio/speech`, `voices/agent.wav`) or `--tts fish` (`FISH_API_KEY`) | Same `--tts server` (`../realtime/voices/agent.wav`, 44.1 kHz → 16 kHz via `soxr`) and `--tts fish` (pinned default voice `FISH_VOICE`, overridable via `--voice`) |
| **Client interfaces** | OpenAI Realtime GA WebSocket (`/v1/realtime`, with tool calling) | **All three**: OpenAI Realtime GA WebSocket (`tws.dual.realtime_server`, with multi-step tool calling, compatible with `evals/duplex_interaction` and `evals/tau_voice`), browser AudioWorklet UI (`tws.dual.web`), and offline WAV CLI (`tws.dual.demo`) |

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
  - **A** receives internal Way-A control notes (`tws/dual/pace.py`: `MID_FIRST`, `MID_NEXT`, `MID_NO_TOOL`, `FINAL_NOTE`, `LIMIT_NOTE`, `FINAL_NOTE_TOOLS`, `LIMIT_NOTE_TOOLS`, `OPEN_NOTE`) exclusively inside its in-place `</think>` closure. These notes instruct A to speak naturally in the user's language, avoid premature conclusions while thinking, skip Markdown/lists, and never repeat already-spoken text. `AnswerText` (`tws/dual/answer.py`, `tws/dual/spoken.py`, `tws/dual/math_speech.py`) further strips Markdown/tables and converts math expressions into speakable text before TTS.

### Mind Pacing & Clause Segmentation

Engine-backed runs (`ENGINE` in `tws/dual/config.py`) use `joint="serial"`, `first_segment="think_first"` (no filler opener), and `draft_one_segment=True` (during an ATD `eager` end-of-turn event, A prepares at most one substantive segment and holds playback until `turn_end` commits):

- **First mid-thought call (`--pace`, default `240/320`)**:
  - Presets (`PACES` in `tws/dual/web.py`): `240/320` (default), `120/160`, and `80/120` (CLI `--pace` on `realtime_server`; live toggle in the `web` UI).
  - For the **first** mid-thought A call of a turn, A waits until F reaches a thought sentence boundary after `first_think_tokens` (`240`) tokens, or fires immediately at `think_first_tokens` (`320`) tokens without one. Short turns that finish `</think>` before `240` tokens speak directly from the final continuation with no mid-thought branch.
  - **`240/320` is an A-start threshold, not a thinking cap**: F continues thinking in the background up to `--max-think` (`8192` by default).
- **Subsequent mid-thought calls**: while F is still thinking, later A calls wait for `pace_tokens=80` (at a sentence boundary) or `pace_max_tokens=128` new F tokens, gated by playback lead time (`tau_seconds=1.2 s`, auto-raised to measured decode+TTS lead time + `0.3 s` margin).
- **Thinking mode**: `think_mode="auto"` skips thinking only for exact-match simple text turns (`DualConfig.simple_turns`); raw audio turns without a transcript always think. Pass `--no-thinking` on `realtime_server` to disable thinking for all turns.
- **Clause segmentation & anti-choppy TTS chunking (`config.py`, `tws/dual/speak.py`)**:
  - Engine defaults set `first_min_segment_tokens=8`, `min_segment_tokens=16`, and `emit_min_chars=8` so the first spoken chunk starts quickly while avoiding tiny 3–4 character TTS fragments.
  - Once audio playback has already begun (`sent > 0`), `Articulation._release()` prefers full sentence boundaries (`。！？!?` and non-decimal `.`) and holds comma/clause splits until at least `16` characters accumulate, reducing choppy TTS pitch resets.

### Barge-In & Interruption History

When the caller barges in (`turn_start`) or cancels a response (`response.cancel`):

1. **Immediate teardown**: unplayed browser AudioWorklet / playout audio, pending and in-flight TTS HTTP streams, active F/A SSE streams, and queued `outbox` text are aborted and discarded immediately.
2. **History accounting (`tws/dual/live.py`, `tws/dual/realtime_session.py`, `tws/dual/turn.py`)**:
   - **Unheard turn → dropped**: if interruption happened before any complete text was heard (`played == ""` / `said == ""`), no blank `assistant` turn is added to history.
   - **Partially heard turn → kept with explicit marker**: if the caller already heard a prefix, only the heard prefix is stored in history with `interrupted=True`. When rendering model context, `render_turns()` appends ` [interrupted by user]` (`INTERRUPTED_TAG`) to that assistant turn (kept out of UI transcripts). In a 10-scenario × 4-arm live GPU A/B check, keeping the heard prefix with `[interrupted by user]` achieved 10/10 clean pivots with 0 tag leaks, whereas dropping heard prefixes caused amnesia on corrective barge-ins (e.g., *"No, you misheard me!"*) and role confusion from adjacent `user` turns.
3. **Next turn stays think-while-speaking**: after a barge-in, the very next turn resumes normal `240/320` dual-stream pacing (no fallback to think-then-speak).

### TTS & Default Voice (`tws/dual/fish_tts.py`)

- **`--tts server` (default)**: connects to a local OpenAI-compatible `s2-pro` `/v1/audio/speech` server (`--tts-url`, default `http://127.0.0.1:8091/v1`), reuses `../realtime/voices/agent.wav` (override with `--voice <wav>` and `--voice-text`), and resamples 44.1 kHz → 16 kHz via `soxr`.
- **`--tts fish`**: connects to the hosted Fish Audio `/v1/tts` API (`s2-pro`, 16 kHz PCM; API key via `FISH_API_KEY`, `--tts-key-env`, or `--fish-key-file`). Because `s2-pro` samples a random speaker per request when `reference_id` is omitted, `FishStreamTTS` pins a default public voice:
  - `FISH_VOICE = "faccba1a8ac54016bcfc02761285e67f"` (public library: gentle Chinese/bilingual female voice, *温柔动听女声*).
  - Override with `--voice <reference_id>` to use any other Fish Audio voice ID.
- **`--tts silent`**: paced silent PCM output (`realtime_server` and `demo`).

## Directory Structure

```
think_while_speaking/
├── requirements.txt
├── tws/
│   ├── model/      # ModelAdapter interface, 16 kHz WAV helpers, OpenAIChatAdapter (/v1/chat/completions),
│   │               # chat_format (Way A payload + chat_template normalization), chat_stream, tools, MockAdapter
│   ├── policy/     # Shared scheduling policy config (PolicyConfig, default.yaml)
│   ├── runtime/    # Events, playback ledger, session abstraction, TurnTakingAdapter
│   └── dual/       # DualTurn, Mind Pacing, Articulation, SpokenText/MathSpeech, DualEngine,
│                   # ATDTurnTaking, EnergyVAD, LiveSession, SpeechServerTTS / FishStreamTTS, FishStt,
│                   # OpenAI Realtime server (realtime_{server,session,proto,wire}.py),
│                   # Browser UI (web.py + web.html), WAV CLI (demo.py)
└── tests/          # 18 CPU unit & loopback integration tests (/v1/chat/completions, /v1/realtime, tool calling)
```

## Quickstart (CPU, Immediately Runnable)

```bash
cd think_while_speaking
pip install -r requirements.txt

# 1. Run all 18 CPU tests (no GPU, no external servers required)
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
# Compatible with ../evals/duplex_interaction and ../evals/tau_voice (add --server-parses if the server enables parsers)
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
- `--instructions "..."` (`realtime_server` / `web`): overrides the default voice-only `system` prompt (pass `""` to omit it).
- `--pace {240/320,120/160,80/120}` (`realtime_server`, default `240/320`): sets the first mid-thought A threshold (`web` switches presets live in the browser UI).
- `--max-think N` (all entrypoints, default `8192`): maximum F thinking tokens per turn; `--no-thinking` (`realtime_server`) disables `<think>` globally.
- `--tts {server,fish,silent}` (`web` supports `server` / `fish`): `--tts fish` uses hosted Fish Audio `/v1/tts` (`FISH_API_KEY`, `--tts-key-env`, or `--fish-key-file`); `--voice` overrides the reference WAV (`server`) or Fish Audio `reference_id` (`fish`, default `faccba1a8ac54016bcfc02761285e67f`).
- `--thinker-key-env THINKER_API_KEY` sends a bearer token when connecting to an authenticated OpenAI-compatible server; `--server-parses` (`realtime_server`) enables compatibility with servers running reasoning/tool parsers.
- `--tokenizer <hf-repo-or-path>` selects the tokenizer used locally for pacing/token-counting (defaults to `--thinker-model`, falling back to offline byte-level tokenization if unavailable; pass `--tokenizer none` to stay fully offline).
- `--turn-taking {atd,vad}` (`web` defaults to `atd`, `demo` defaults to `vad`): switches between `realtime/atd_server` and built-in energy VAD.
- `--stt` (`web`, requires Fish Audio API key) displays live caller transcripts in the browser UI; `--out-root DIR` / `--no-record` control browser session recordings.

## Verification Scope & Known Limitations

> [!IMPORTANT]
> - **Verified on CPU loopback**: all 18 tests in `tests/` pass (scripted `/v1/chat/completions` streaming, `--reasoning-parser` / `--server-parses` compatibility, Way A `continue_final_message` payload & `chat_template.jinja` whitespace normalization, `input_audio` WAV encoding, mid-thought tool blocking + final multi-step tool calling, loopback ATD, loopback `/v1/realtime` draft/overlap/barge-in, `[interrupted by user]` + empty-turn drop history semantics, pinned `FISH_VOICE`, browser `/ws`, and WAV replay).
> - **Verified on live GPU (`vLLM-Omni` + `atd_server` + hosted Fish `s2-pro` API)**: end-to-end serving on B200 with public `vLLM-Omni` (`--omni --enable-prefix-caching` + 3-token MTP), `realtime/atd_server`, and `--tts fish` has been verified for `/v1/realtime` voice turns, concurrent F/A overlap during long thinking, multi-step tool calling (`function_call` → `function_call_output` → final spoken reply with zero tag leaks), mid-turn barge-in followed by next-turn think-while-speaking, live browser AudioWorklet UI sessions, plus the 10-scenario barge-in history A/B test and 50-question `system_prompt` trade-off check noted above.
> - **Not yet verified / known limitations**:
>   - Local self-hosted `sgl-omni` `s2-pro` TTS (`--tts server`) and `SGLang-Omni` as the Thinker backend have not yet been tested end-to-end on GPU with `think_while_speaking/` (validated only via CPU loopback and protocol parity with `realtime/`).
>   - Full benchmark suites (`evals/duplex_interaction` and `evals/tau_voice`) have not yet been run end-to-end against `tws.dual.realtime_server`.
>   - Because this runtime is training-free over an unmodified checkpoint, base-model speech-recognition mistakes (e.g., very fast or clipped audio) and occasional premature mid-thought phrasing when `<think>` has not yet settled at `240/320` tokens can still occur.
>   - Keep `--max-think` at or below `max_new_tokens` (handled automatically in all CLI entrypoints) so Formulation finishes in a single request without mid-`<think>` continuation.

## Tests

```bash
cd think_while_speaking
python -m pytest -q tests
```

Optional test prerequisite: if `node` is installed on `PATH`, `tests/dual_web.py` also syntax-checks the embedded browser script and AudioWorklets with `node --check` (otherwise that sub-check is skipped).
