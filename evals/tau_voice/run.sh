#!/bin/bash
# run.sh 2.0|1.0 OUTPUT_DIR [--domain retail ...] [--num-tasks N] [--num-trials N]
#   2.0   airline, retail, telecom, 50 tasks each (the released voice benchmark)
#   1.0   airline 50, retail 114, telecom 114 tasks
# Run the same command again to go on after an interruption.
set -euo pipefail
{ set +x; } 2>/dev/null                                  # never trace: the keys would be printed
cd "$(dirname "$0")"
version=${1:?2.0 or 1.0}; out=${2:?output directory}; shift 2
[ -f config.env ] || { echo "copy config.env.example to config.env and fill it in" >&2; exit 2; }
set -a; source config.env; set +a
case $version in 2.0) tau2=tau2/v2.0.0 ;; 1.0) tau2=tau2/v1.0.1 ;; *) echo "2.0 or 1.0" >&2; exit 2 ;; esac
mkdir -p "$out"; out=$(cd "$out" && pwd); here=$PWD
cd "$tau2" && PYTHONHASHSEED=0 .venv/bin/python "$here/tau_voice.py" "$version" "$out" "$@"
python3 "$here/score.py" "$version" "$out"
