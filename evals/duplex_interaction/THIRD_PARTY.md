# Third-party code, prompts and data

This file covers material in `evals/duplex_interaction/` that comes from other projects. Everything else in
`evals/duplex_interaction/` was written by Fish Audio.

## Benchmark code used at run time (not vendored)

| Item | How it is used | Source | License |
|---|---|---|---|
| Full-Duplex-Bench evaluation (ASR, timing, TOR, JSD, behaviour and relevance judge prompts) | `score` downloads it at commit `35c6a95` into `FDB_OFFICIAL_CACHE`, applies `fish_realtime_interaction_eval/fdb/patches/0001-judge-model-from-env-and-retry-cap.patch` and checks the sha256 of every file it runs | github.com/DanielLin94144/Full-Duplex-Bench | CC BY-NC 4.0 (repository `LICENSE`) |
| Cekura turn-taking-bench harness and TurnBench scorer | `run` clones it at commit `c29b7d3` into `CEKURA_BENCH_DIR` and applies `fish_realtime_interaction_eval/cekura/cekura-bench-c29b7d3.patch`; uv installs its locked dependencies | github.com/cekura-ai/cekura-bench | MIT, Copyright (c) 2026 Cekura |

The two patch files are diffs. Besides our changes, they contain a few context lines from the upstream files.

- **The FDB patch** reads the two judge model names from environment variables, keeping the official names as
  defaults. It also stops the behaviour judge after 10 failed attempts instead of retrying forever.
- **The Cekura patch** adds three provider adapters (`fish-online`, `moss-live`, `sophon-local`) and registers them.
  Two of them subclass the harness's OpenAI Realtime adapter.

Cekura's MIT license requires its copyright and permission notice to accompany substantial portions of its code. We
reproduce the notice here for the context lines and the subclassed interfaces in the patch:

> MIT License
>
> Copyright (c) 2026 Cekura
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
> persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
> Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
> WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
> COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
> OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Model-side code

The real-time clients (`fish_realtime_interaction_eval/clients/`) and the offline drivers (`drivers/`) are our code.
The clients speak each vendor's public WebSocket protocol. The drivers call each model's own runtime, which you
install from upstream; `drivers/README.md` lists the repositories, commits and weights. This repository ships no
upstream code or weights. The runtimes are:

- the PersonaPlex and Kyutai `moshi` packages;
- the AmphionLive model-serving code;
- NeMo Speech (VoiceChat);
- the DuplexCascade checkpoint, with Kyutai's STT/TTS models and `moshi-server`'s Python TTS module, imported read-only;
- the MiniCPM-o 4.5 remote code (also used for Realtime-Venus-Audio);
- the Sage-Interaction demo code.

Each comes under its own license.

`drivers/duplexcascade_fdb.py` re-implements, without a wall clock, the control loop of the official DuplexCascade
demo (`server.py` at `sbintuitions/DuplexCascade@4289302`). It follows that loop's timing and token handling.

## Data

This repository contains no benchmark data, only relative paths, sizes and hashes (`fish_realtime_interaction_eval/data/checksums/`).
Sources and licenses are listed in `fish_realtime_interaction_eval/data/README.md`:

- **Full-Duplex-Bench data:** MIT according to its dataset README, while the repository `LICENSE` is CC BY-NC 4.0.
- **CANDOR subsets:** CANDOR Corpus License v2.2, which forbids redistribution. Access is gated.
- **Cekura turn-taking-bench:** CC BY 4.0.

## Python dependencies

Python dependencies are installed from PyPI, as listed in `pyproject.toml`: huggingface_hub, numpy, PyYAML, soundfile,
soxr, tqdm and websockets.
