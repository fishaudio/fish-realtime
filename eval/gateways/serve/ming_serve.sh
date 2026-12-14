#!/bin/bash
# Ming-3.0-audio (flash or tiny) on vLLM-Omni, text output, OpenAI-compatible API.
#   MING_MODEL_DIR=/path/to/Ming-3.0-audio-flash ./ming_serve.sh flash [PORT]   (4 GPUs, tensor parallel 4)
#   MING_MODEL_DIR=/path/to/Ming-3.0-audio-tiny  ./ming_serve.sh tiny  [PORT]   (1 GPU)
# Then: export MING_URL=http://HOST:PORT
set -e
V=${1:?tiny or flash}
case $V in tiny|flash) ;; *) echo "variant must be tiny or flash" >&2; exit 2;; esac
PORT=${2:-8000}
HERE=$(cd "$(dirname "$0")" && pwd)
# vLLM's FlashInfer sampler JIT-compiles kernels; the PyTorch sampler avoids a CUDA toolkit mismatch.
export VLLM_USE_FLASHINFER_SAMPLER=0
export VLLM_ALLREDUCE_USE_FLASHINFER=0 VLLM_ALLREDUCE_USE_SYMM_MEM=0 VLLM_ALLREDUCE_USE_FLASHINFER_PCIE_IPC=0 VLLM_USE_NCCL_SYMM_MEM=0
# vLLM rejects audio files over 25 MB by default; 440 MMAU-Pro files are larger (up to 109 MB).
export VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=1024 VLLM_MAX_AUDIO_DECODE_BYTES=2147483648 VLLM_MAX_AUDIO_DECODE_DURATION_S=3600
exec vllm serve "${MING_MODEL_DIR:?set MING_MODEL_DIR}" --omni \
  --deploy-config "$HERE/ming3_audio_${V}.yaml" --served-model-name "ming-3.0-audio-$V" \
  --init-timeout 1800 --stage-init-timeout 1800 --host 0.0.0.0 --port "$PORT"
