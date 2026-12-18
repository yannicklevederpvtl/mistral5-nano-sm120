#!/usr/bin/env bash
# Build mistral5-nano-sm120 (vLLM PR #75326 + SM120 Humming patch).
# First build often takes 30–90+ minutes (CUDA extension compile).
#
#   ./scripts/build-image.sh
#   VLLM_REF=<sha> TORCH_CUDA_ARCH_LIST=12.1 ./scripts/build-image.sh   # e.g. GB10
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-mistral5-nano-sm120}"
VLLM_REF="${VLLM_REF:-b4ba5f85324f7a54149b031723a347f2f3c0199f}"
LOG="${LOG:-$ROOT/build.log}"

cd "$ROOT"
echo "building $IMAGE (VLLM_REF=$VLLM_REF) — log: $LOG"
docker build \
  --build-arg "VLLM_REF=$VLLM_REF" \
  ${TORCH_CUDA_ARCH_LIST:+--build-arg "TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST"} \
  -t "$IMAGE" \
  -f Dockerfile \
  . 2>&1 | tee "$LOG"

label=$(docker image inspect -f '{{index .Config.Labels "mistral5.sm120"}}' "$IMAGE" 2>/dev/null || true)
if [[ "$label" != "humming" ]]; then
  echo "build finished but label mistral5.sm120=humming missing" >&2
  exit 1
fi
echo "Ready. Start with: MODEL_DIR=... ./scripts/start.sh --wait"
