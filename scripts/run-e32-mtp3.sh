#!/usr/bin/env bash
# Launch one NemoChonk E32 + MTP3 replica.
#
# Required:
#   MODEL_DIR  path to the model directory on the host
#   API_KEY    bearer key used by the OpenAI-compatible API
#
# Optional:
#   IMAGE=nemochonk-e32:latest  (override with the real image tag)
#   CONTAINER=nemochonk
#   PORT=8000
#   MAX_MODEL_LEN=1048576
#   MAX_NUM_SEQS=16
#   MAX_NUM_BATCHED_TOKENS=8192
#   GPU_MEMORY_UTILIZATION=0.75
#   MTP_TOKENS=3
#   CACHE_DIR=/var/lib/nemochonk/cache
#   SERVED_MODEL_NAME=nemochonk-nano
#
set -euo pipefail

: "${MODEL_DIR:?Set MODEL_DIR to the model directory on the host}"
: "${API_KEY:?Set API_KEY to the API bearer key}"

IMAGE="${IMAGE:-nemochonk-e32:latest}"
CONTAINER="${CONTAINER:-nemochonk}"
PORT="${PORT:-8000}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-16}"
MAX_NUM_BATCHED_TOKENS="${MAX_NUM_BATCHED_TOKENS:-8192}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.75}"
MTP_TOKENS="${MTP_TOKENS:-3}"
CACHE_DIR="${CACHE_DIR:-/var/lib/nemochonk/cache}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-nemochonk-nano}"

test -d "${MODEL_DIR}" || { echo "MODEL_DIR not found: ${MODEL_DIR}" >&2; exit 1; }
mkdir -p "${CACHE_DIR}"

docker rm -f "${CONTAINER}" >/dev/null 2>&1 || true

docker run -d \
  --name "${CONTAINER}" \
  --restart unless-stopped \
  --gpus all \
  --ipc host \
  --network host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "${MODEL_DIR}:/models/model:ro" \
  -v "${CACHE_DIR}:/cache" \
  -e VLLM_ML5_ONLINE_INT4=1 \
  -e VLLM_ML5_INT4_LM_HEAD=1 \
  -e VLLM_ML5_INT4_GROUP_SIZE=32 \
  -e VLLM_ML5_KEEP_ATTN=1 \
  -e VLLM_ML5_KEEP_LATENT=1 \
  -e VLLM_ML5_FAST_MOE_ACT=1 \
  -e VLLM_ML5_INT4_MSE_CLIP=1 \
  -e VLLM_PLUGINS="" \
  -e VLLM_DISABLED_KERNELS="FlashInferCutedslMxfp8LinearKernel,FlashInferCutlassMxfp8LinearKernel,MarlinMxfp8LinearKernel,B12xNvFp4W4A16LinearKernel,FlashInferCuteDslNvFp4W4A16LinearKernel,MarlinNvFp4LinearKernel,MarlinLinearKernel,ConchLinearKernel,CutlassW4A8LinearKernel,MacheteLinearKernel,B12xMxfp8LinearKernel,EmulationMxfp8LinearKernel" \
  -e TRITON_CACHE_DIR=/cache/triton \
  -e VLLM_CACHE_ROOT=/cache/vllm \
  -e FLASHINFER_WORKSPACE_BASE=/cache/flashinfer \
  -e TORCHINDUCTOR_CACHE_DIR=/cache/inductor \
  -e CUDA_CACHE_PATH=/cache/nv \
  "${IMAGE}" /models/model \
  --served-model-name "${SERVED_MODEL_NAME}" \
  --host 0.0.0.0 \
  --port "${PORT}" \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --mm-encoder-attn-backend TORCH_SDPA \
  --max-model-len "${MAX_MODEL_LEN}" \
  --max-num-seqs "${MAX_NUM_SEQS}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS}" \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}" \
  --speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS}}" \
  --api-key "${API_KEY}"

echo "Started ${CONTAINER} from ${IMAGE}; waiting for /health ..."
for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Ready on port ${PORT}"
    exit 0
  fi
  sleep 5
done

echo "Server did not become ready; inspect: docker logs ${CONTAINER}" >&2
exit 1
