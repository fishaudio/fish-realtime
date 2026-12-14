# Full-duplex voice agent on Realtime1-Mini

> [!IMPORTANT]
> **Reference implementation.** It is here so that everybody can run the open models in a full-duplex call, and as the agent under
> test in [`evals/tau_voice`](../evals/tau_voice) and [`evals/duplex_interaction`](../evals/duplex_interaction). It is not our
> production environment: the hosted service runs its own serving stack, a different turn-detection version (160 ms, not the open
> 320 ms ATD) and its own speech layer, so results of this server are not results of that one.

A small server that puts three open models together and speaks the current (GA) version of the
[OpenAI Realtime protocol](https://platform.openai.com/docs/guides/realtime) over WebSocket:

```
client <--WebSocket--> fish_duplex ──► turn detection   fishaudio/realtime1-mini-atd       (atd_server/, every 320 ms)
                                   ──► agent model      fishaudio/realtime1-mini-thinker   (vLLM-Omni)
                                   ──► speech           fishaudio/s2-pro                   (SGLang-Omni)
```

| Turn detector says | The server |
| --- | --- |
| `turn_start` | stops talking at once; the history keeps only the words the caller has heard |
| `eager` (the caller seems to be done) | drafts a reply, plays nothing yet |
| `resumed` (they went on) | throws the draft away |
| `turn_end` | plays the draft as soon as its first audio is there |

The agent model hears the caller's raw audio, turn by turn; there is no transcription in between. It thinks, speaks and calls
tools; its text is synthesized sentence by sentence while it is still being written. That is all there is to it: no voting, no
rewriting of the prompt, no second model. The only thing the server adds on its own is a short holding phrase ("One moment,
let me check that for you.") when the model calls a tool without saying anything first, or takes long. It is spoken in the
agent's own voice and never enters the conversation's history; `--no-fillers` turns it off.

## Run it

Two GPUs: one for the agent model (66 GB of weights, so 96 GB or more), one that the turn detector (10 GB and 0.7 GB per call)
and the speech model (8 GB of weights) share. The speech server fills most of the free memory with its cache unless it is told
otherwise (`mem_fraction_static`), and then the turn detector fails. We ran this layout on B200 GPUs with 12 calls at once, about
as many as the speech model's GPU can take. All three models fit on one GPU, but there they do not keep up with 12 calls: the first
audio of a sentence came after 2 to 4 s instead of 0.5 s.

```bash
pip install -r requirements.txt

# 1. turn detection (atd_server/README.md)
CUDA_VISIBLE_DEVICES=1 python -m atd_server.server --model fishaudio/realtime1-mini-atd --port 9300

# 2. the agent model, with vLLM-Omni (see below)
CUDA_VISIBLE_DEVICES=0 vllm serve fishaudio/realtime1-mini-thinker --omni --deploy-config fish_omni_thinker.yaml \
  --port 8000 --stage-init-timeout 1200 --init-timeout 1500 \
  --enable-prefix-caching --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'

# 3. speech, with SGLang-Omni: from a clone of https://github.com/sgl-project/sglang-omni, installed as its documentation says,
#    and with: uv pip install "descript-audiotools==0.7.2" "descript-audio-codec==1.0.0"
CUDA_VISIBLE_DEVICES=1 sgl-omni serve --model-path fishaudio/s2-pro --config examples/configs/s2pro_tts.yaml --port 8091 \
  --vocoder.factory.stream_stride 12 --vocoder.factory.stream_followup_stride 20 --tts_engine.engine.mem_fraction_static 0.5

# 4. the server: ws://127.0.0.1:8795/v1/realtime
python -m fish_duplex.server \
  --atd-url ws://127.0.0.1:9300/v1/atd/session \
  --thinker-url http://127.0.0.1:8000/v1 \
  --tts-url http://127.0.0.1:8091/v1
```

It takes and sends 24 kHz PCM or 8 kHz G.711, instructions and tools come with `session.update`, function calls and their outputs
work as usual, and `GET /health` shows the calls in progress. The agent's audio is sent in real time, and the transcript of a
sentence together with its audio, so a client never knows more than it could have heard. Not implemented: turns that the client
ends itself (`input_audio_buffer.commit`), text-only output, transcripts of the caller, and the event names of the old beta
protocol. The server has no authentication and listens on this machine only; put it behind something that has before you give it
another `--host`.

To measure turn taking with [`evals/duplex_interaction`](../evals/duplex_interaction) (its Part A), start the server with
`--no-fillers`, so that only the model's own replies count, and set `FISH_OPEN_URL=ws://127.0.0.1:8795/v1/realtime`.

### The agent model

Support for [fishaudio/realtime1-mini-thinker](https://huggingface.co/fishaudio/realtime1-mini-thinker) is being added to
vLLM-Omni in [vllm-project/vllm-omni#12270](https://github.com/vllm-project/vllm-omni/pull/12270). Until it is released, install it
from there, in an environment of its own:

```bash
uv pip install vllm==0.35.0 "vllm-omni @ git+https://github.com/vllm-project/vllm-omni.git@refs/pull/12270/head"
```

Only the model is taken from vLLM-Omni; the full-duplex part is this server. Good to know:

- `fish_omni_thinker.yaml`, the configuration for the model on its own, comes with vLLM-Omni. Every turn of the caller is an
  audio clip of its own, so a server of another kind has to allow many clips in one request (`--limit-mm-per-prompt` in vLLM).
- Prefix caching and the speculative decoding (the model's own multi-token prediction) only make it faster: with 12 requests at
  once the first word came after 0.40 s instead of 0.99 s on a B200, and the answers were as good as without them.
- No `--reasoning-parser` or `--tool-call-parser` is needed: `fish_duplex` reads the thinking and the tool calls from the model's
  text.
- The first start compiles GPU kernels, which needs a CUDA toolkit (`CUDA_HOME`) and ten minutes or more, hence the timeouts;
  later starts take two to three.

Any other server works that has an OpenAI-compatible, streaming `/v1/chat/completions` and takes several `input_audio` parts (WAV) in
one conversation. If it leaves the tools out of the prompt when `tool_choice` is `none`, as SGLang does, start it with its parsers
and `fish_duplex` with `--server-parses`.

### The agent's voice

The default voice, [`voices/agent.wav`](voices), was made by s2-pro itself; it is nobody's voice. For another one pass
`--voice my_voice.wav` with a clean recording of 5 to 15 seconds and what it says, in `--voice-text` or in `my_voice.txt` beside
it. Only clone voices you have the right to use.

Without a GPU for speech, use the Fish Audio API: `--tts fish --voice <voice id>`, with the key in `FISH_API_KEY`.

The two `stream_*` settings above make s2-pro send its first audio after 12 codec frames instead of 40, which starts a sentence
after about 0.33 s instead of 0.60 s (one stream on a B200).

## The session clock

Turn taking depends on knowing what the caller has heard so far. The server counts time in **received caller audio**, not in
wall-clock time, so a client has to stream the microphone all the time, silence included (live clients do). Simulated calls
usually run slower than real time; with a wall clock the server would believe that a sentence had been heard long before the
simulated caller heard it, and would misread interruptions. See [evals/tau_voice](../evals/tau_voice) for such a benchmark.

## Tests

`python -m pytest tests` runs whole calls against stand-ins for the three models, without a GPU.
