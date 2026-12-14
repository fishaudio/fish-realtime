# τ-Voice with open callers

> [!IMPORTANT]
> **Reference implementation.** These scripts are released for the community, to try and compare voice agents. They are not the
> harness behind the hosted Fish Audio service, and the open agent in [`realtime/`](../../realtime) is not that service either: it
> has another serving stack, another turn-detection version and another speech layer.

Runs [τ-Voice](https://github.com/sierra-research/tau2-bench) 2.0 and 1.0 on a realtime voice agent: a simulated customer calls
in, speaks with an accent over a noisy telephone line, interrupts, says "mm-hmm" and coughs; the agent has to look things up and
change them with tools. The call counts only if the database is right at the end and the caller was told what the task asks for.

**Everything is the benchmark's own, in its released versions, except the callers' voices.** tau2-bench speaks through
ElevenLabs; here [fishaudio/s2-pro](https://huggingface.co/fishaudio/s2-pro) does, an open-weight model that you run yourself.
Each of the seven caller personas is cloned from the sample recording that tau2-bench publishes of it.

| | τ-Voice 2.0 | τ-Voice 1.0 |
| --- | --- | --- |
| tau2-bench | `v2.0.0`, `--benchmark voice`, English | `v1.0.1`, `--speech-complexity regular` |
| Tasks | airline, retail, telecom: 50 each | airline 50, retail 114, telecom 114 |
| Caller | gpt-5.5 (low) | gpt-4.1 |
| When to interrupt, backchannel | gpt-5.4-mini (low) | gpt-4.1 |
| Grading | database state, gpt-5.5 (low), gpt-5.4-mini (low) | database state, gpt-4.1 |
| Check that the caller kept to its instructions | claude-opus-4.5 | claude-opus-4.5 |
| Longest call | 2400 s | 600 s |
| Score | pass@1, mean of the three domains | the same |

## 1. Install

Needs `git`, [`uv`](https://docs.astral.sh/uv/) and portaudio (`apt install portaudio19-dev`).

```bash
./setup.sh                              # both releases of tau2-bench, side by side in ./tau2
cp config.env.example config.env        # then fill in section 2: the URL and key of your LLM API
```

`config.env` is where you enter your own APIs. Every language model of the benchmark goes to one OpenAI-compatible API
(OpenAI, OpenRouter, a gateway of your own, a local server); the reviewer may have another one. The keys stay in that file:
they are neither printed nor written to the results.

## 2. Serve the callers' voices

With [SGLang-Omni](https://github.com/sgl-project/sglang-omni), from its repository root (8 GB of weights; the server fills most of
the free memory of its GPU with its cache):

```bash
uv pip install "descript-audiotools==0.7.2" "descript-audio-codec==1.0.0"      # its codec, not part of sglang-omni
sgl-omni serve --model-path fishaudio/s2-pro --config examples/configs/s2pro_tts.yaml --port 8091
```

Any other server with an OpenAI-style `/v1/audio/speech` that takes `ref_audio` and `ref_text` will do (vLLM-Omni 0.34.0 cannot
load s2-pro). The agent of [`realtime/`](../../realtime) can speak through the same server. s2-pro's weights are under the Fish Audio
Research License, free for research and non-commercial use.

## 3. Start the voice agent

Any endpoint that speaks the OpenAI Realtime protocol: set `REALTIME_URL` in `config.env`. For the open Realtime1-Mini models,
start the reference server in [`realtime/`](../../realtime).

> **The server's clock.** tau2 pauses the simulated call whenever a language model is thinking, so a call runs at about half of
> real time. A server that measures time by the wall clock believes the agent has finished a sentence while the simulated caller
> is still in the middle of it, misreads interruptions and scores lower than it should. The server in `realtime/` counts the
> audio it has received instead. If yours has both clocks, choose that one.

## 4. Run

```bash
./run.sh 2.0 results/v2                                     # all three domains, one trial
./run.sh 1.0 results/v1
./run.sh 2.0 results/try --domain retail --num-tasks 4      # a quick look first
python3 score.py 2.0 results/v2                             # the score again
```

The same command goes on where an interrupted run stopped, and repeats calls that failed for technical reasons. `CONCURRENCY`
in `config.env` is the number of calls at once: the agent, the turn detector and the callers' voices all have to keep up with
them. At 12 calls at once, one trial of 2.0 takes about an hour and a half, 1.0 about two and a half.

**Look at the answer time that is printed below the scores.** A simulated caller who gets no answer for 5 seconds speaks again,
straight into the late answer. So an overloaded server loses many calls without a single error message. With the open models on
two B200 GPUs and 12 calls at once the agent answered after 1.4 s (median); with everything on one GPU it took 5 s, and the
scores meant nothing.

## Reading the scores

- **What differs from an official run:** the callers' voices. And in 1.0 the simulated caller reads what the agent says from the
  agent's own transcript, as tau2-bench does by default; Artificial Analysis had the caller listen to the agent's voice through
  a speech recognizer, so its archived 1.0 scores follow another protocol.
- **One trial is noisy.** With 50 tasks in a domain, two runs of the same agent easily differ by 5 to 10 points in that domain.
  Compare agents on the same tasks, with several trials.
- **Not comparable with leaderboards.** The callers speak with other voices than in the official runs. Compare runs that were
  made with this setup with each other.
- About two calls in a hundred end because the simulated caller hangs up in its first sentence. That is part of the benchmark.
