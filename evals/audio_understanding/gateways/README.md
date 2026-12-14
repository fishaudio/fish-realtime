# Model servers and duplex gateways

`fish-rt-eval` talks to every self-hosted model through one OpenAI-compatible chat API (`client.type: openai_chat`).
Offline models are served by vLLM. A full-duplex model has no such API, so a gateway in this directory plays each
request through one fresh duplex session: it streams the audio at 1x, lets the model decide when to speak, and
returns the reply's text. The gateways are the exact code behind the published numbers. Only comments, help
strings and default paths were changed for release.

Every gateway has its protocol in its module docstring: turn taking, reminders, the answer window, delegation and
what counts as model silence. Model silence comes back as HTTP 422, which the runner keeps as a final (wrong)
answer. Infrastructure failures come back as 5xx and are retried.

## Offline servers (Table 1)

| Model | Weights | Server | Config env |
|---|---|---|---|
| MiniCPM-o 4.5 | `openbmb/MiniCPM-o-4_5` | `serve/vllm_serve.sh minicpmo45 DIR PORT` | `MINICPMO_VLLM_URL` |
| Realtime-Venus-Audio | `inclusionAI/Realtime-Venus` | `serve/make_venus_dir.sh SRC DST`, then `serve/vllm_serve.sh venus-audio DST PORT` | `VENUS_VLLM_URL` |
| Sage-Interaction | InternLM Sage-Interaction release | `serve/vllm_serve.sh sage-interaction DIR PORT` | `SAGE_VLLM_URL` |
| Ming-3.0-audio-flash / -tiny | `inclusionAI/Ming-3.0-audio-flash`, `-tiny` | `MING_MODEL_DIR=DIR serve/ming_serve.sh flash\|tiny PORT` (vLLM-Omni) | `MING_URL` |
| Sophon v2 | `AdventistsAI/Sophon-Realtime-v2-29B` | the model's own `serve.sh` (`/v1/chat/completions`); thinking on: gateway with `COWORK=1`, off: `COWORK=0` | `SOPHON_URL` |
| Higgs Realtime 1.5 | hosted API | none | `HIGGS_API_KEY` |

The vLLM servers ran vLLM 0.35.0 with the one-line patch in `serve/vllm_serve.sh`.

## Full-duplex gateways (Table 2)

| Model | Weights / upstream code | Gateway | Config env |
|---|---|---|---|
| MiniCPM-o 4.5 | `openbmb/MiniCPM-o-4_5` | `minicpmo_duplex_gateway.py worker --model-kind minicpmo` | `MINICPMO_GATEWAY_URL` |
| Realtime-Venus-Audio | `inclusionAI/Realtime-Venus` | `minicpmo_duplex_gateway.py` (Venus checkpoint; delegation: `--backend-url`, model `realtime-venus-audio+delegate`) | `VENUS_GATEWAY_URL` |
| Sage-Interaction | InternLM Sage-Interaction (checkpoint plus its `demo/`) | `sage_interaction_gateway.py` (delegation: model `sage-interaction+delegate`) | `SAGE_GATEWAY_URL` |
| Sophon v2 | `AdventistsAI/Sophon-Realtime-v2-29B` | the model's `gateway.py` with `sophon/gateway_bench.patch` applied, then `sophon_rt_gateway.py` | `SOPHON_RT_URL` |
| AmphionLive-1.0-9B | `AmphionLive/AmphionLive-1.0-9B`, server from github.com/AmphionTeam/AmphionLive (`model_serving/`) | `amphion_gateway.py`; delegation: a second gateway started with `--backend-url` | `AMPHION_GATEWAY_URL`, `AMPHION_DELEGATE_GATEWAY_URL` |
| VoiceChat 11B | `nvidia/NVIDIA-NemotronLabs-VoiceChat-11B`, NeMo Speech branch `nemotron-labs-voicechat` | `voicechat_gateway.py` | `VOICECHAT_GATEWAY_URL` |
| PersonaPlex 7B | `nvidia/personaplex-7b-v1`, github.com/NVIDIA/personaplex | `personaplex_gateway.py` | `PERSONAPLEX_GATEWAY_URL` |
| PersonaPlex-RL | `kyutai/personaplex-rl-seamless` | `personaplex_gateway.py` | `PERSONAPLEX_RL_GATEWAY_URL` |
| Moshika-RL | `kyutai/moshika-rl-seamless` | `personaplex_gateway.py` | `MOSHIKA_RL_GATEWAY_URL` |

Most gateways run one `worker` per GPU and a `proxy` in front of them. Point the config's URL at the proxy. The
usage lines are at the end of each module docstring.

**Delegation.** Each model with an official delegation mode sends hand-offs to the same backend: DeepSeek V4.1
Flash on OpenRouter, thinking on, a spoken answer of at most 180 characters, at most 3 hand-offs per item. The key
comes from `--backend-key-file` (default `~/.openrouter_key`). The Sage gateway reads it from the environment
variable named by `--backend-key-env` (default `SAGE_BACKEND_API_KEY`).

**Spoken questions.** PersonaPlex 7B, PersonaPlex-RL, Moshika-RL and VoiceChat 11B only hear audio. Their text
questions and reminders are spoken by Fish Audio TTS (`spoken_text.py`: model `s2-pro`, one fixed public voice).
Each rendering is cached, so every model and every rerun hears the same audio. This needs `FISH_API_KEY` (else the key is read from `~/.env/fishaudio`).

**Dependencies.** Each gateway runs in its model's own environment: the upstream repository's requirements,
plus `fastapi`, `uvicorn` and `httpx` (`aiohttp` for the Sophon gateway). FFmpeg must be on PATH.
