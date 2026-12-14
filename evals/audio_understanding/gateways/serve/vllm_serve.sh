#!/bin/bash
# vLLM OpenAI server for MiniCPM-o 4.5, Realtime-Venus-Audio or Sage-Interaction in offline chat mode (thinking
# capable). Our runs: vLLM 0.35.0 with the patch below, max-model-len 16384, up to 16 audio parts per request.
#   ./vllm_serve.sh minicpmo45       /path/to/MiniCPM-o-4_5        PORT [GPU_MEM_FRACTION]   -> MINICPMO_VLLM_URL
#   ./vllm_serve.sh venus-audio      /path/to/venus_audio_vllm     PORT [GPU_MEM_FRACTION]   -> VENUS_VLLM_URL
#   ./vllm_serve.sh sage-interaction /path/to/sage-interaction     PORT [GPU_MEM_FRACTION]   -> SAGE_VLLM_URL
# Realtime-Venus-Audio needs a loadable view of its checkpoint first: make_venus_dir.sh.
#
# vLLM 0.35.0 patch: MiniCPM-o's audio schema rejects a request whose audios split into different numbers of 30-s
# slices (Audio MultiChallenge: several clips per prompt), although the encoder handles that ragged list:
#   F=$(python -c 'import vllm,os;print(os.path.dirname(vllm.__file__))')/model_executor/models/minicpmo.py
#   sed -i 's/TensorShape("bn", "s"),/TensorShape("bn", "s", dynamic_dims={"s"}),/' "$F"
set -e
NAME=${1:?served model name: minicpmo45, venus-audio or sage-interaction}
MODEL=${2:?model directory}
PORT=${3:?port}
# vLLM rejects audio files over 25 MB by default; 440 MMAU-Pro files are larger (up to 109 MB).
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=1024 VLLM_MAX_AUDIO_DECODE_BYTES=2147483648 VLLM_MAX_AUDIO_DECODE_DURATION_S=3600
exec vllm serve "$MODEL" --trust-remote-code --served-model-name "$NAME" --port "$PORT" --host 0.0.0.0 \
  --gpu-memory-utilization "${4:-0.45}" --max-model-len 16384 --limit-mm-per-prompt '{"audio": 16, "image": 0}'
