#!/bin/bash
# Installs the two public releases of tau2-bench side by side under ./tau2 (needs git, uv, and portaudio for pyaudio:
# apt install portaudio19-dev, brew install portaudio). tau2-bench itself is not changed.
set -euo pipefail
cd "$(dirname "$0")"
for version in v2.0.0 v1.0.1; do
  [ -d "tau2/$version" ] || git clone --depth 1 --branch "$version" https://github.com/sierra-research/tau2-bench "tau2/$version"
  (cd "tau2/$version" && uv sync --extra voice)
done
# The caller personas' sample recordings, published in the benchmark's repository: the voices s2-pro clones.
ls tau2/v2.0.0/web/leaderboard/public/talks/assets/audio/persona_*.mp3
