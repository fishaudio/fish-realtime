"""Cekura turn-taking-bench, Track 1 (end of turn): the 24 end-of-turn calls of the public set, clean condition.

The harness is the benchmark's own (github.com/cekura-ai/cekura-bench, MIT, pinned to commit c29b7d3), cloned at run
time and patched with ``cekura-bench-c29b7d3.patch``, which only adds two provider adapters and registers them:
fish-online (Fish Audio Realtime1-Mini through the hosted API) and fish-local (a server you run on the open weights, at
FISH_OPEN_URL). Both are the harness's own OpenAI Realtime adapter with another URL. Streaming, the playback-time model, the default prompt and the scoring (Sesame's TurnBench
scorer, pinned by the harness) are the harness's code, unchanged.

``run.run_cekura`` runs one model; ``score.score_cekura`` reads the official report into ``cekura/scores.json``.
"""

from pathlib import Path

REPO_URL = "https://github.com/cekura-ai/cekura-bench"
COMMIT = "c29b7d3db186612908193c1e0c0644d550ab0ba1"
PATCH = Path(__file__).resolve().with_name("cekura-bench-c29b7d3.patch")
