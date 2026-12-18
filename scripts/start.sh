#!/usr/bin/env bash
# Serve Mistral 5 Nano on one SM120 GPU (TP=1).
#
#   MODEL_DIR=/path/to/weights ./scripts/start.sh
#   MODEL_DIR=... ./scripts/start.sh --wait
#
# Env: GPU MAX_MODEL_LEN SPEC_TOKENS LINEAR_BACKEND GPU_MEMORY_UTILIZATION
#      SERVED_MODEL_NAME PORT IMAGE API_KEY_FILE SHM_SIZE
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${IMAGE:-mistral5-nano-sm120}"
CONTAINER_NAME="${CONTAINER_NAME:-mistral5-nano}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-mistral-5-nano}"
PORT="${PORT:-8001}"
GPU="${GPU:-0}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
SPEC_TOKENS="${SPEC_TOKENS:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
LINEAR_BACKEND="${LINEAR_BACKEND:-humming}"
ONLINE_MXFP8="${ONLINE_MXFP8:-0}"
SHM_SIZE="${SHM_SIZE:-64g}"
API_KEY_FILE="${API_KEY_FILE:-$HOME/.mistral5_nano_api_key}"
STATE_DIR="${STATE_DIR:-$HOME/.cache/mistral5-nano-sm120}"
LOG="$STATE_DIR/serve.log"

WAIT=0
for arg in "$@"; do
  case "$arg" in
    --wait) WAIT=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *) echo "unknown argument: $arg" >&2; exit 2 ;;
  esac
done

MODEL_DIR="${MODEL_DIR:-}"
if [[ -z "$MODEL_DIR" ]]; then
  echo "Set MODEL_DIR to the NemoChonk-Nano checkpoint directory." >&2
  exit 2
fi
[[ -f "$MODEL_DIR/params.json" && -f "$MODEL_DIR/tekken.json" ]] || {
  echo "pack missing at $MODEL_DIR (need params.json + tekken.json)" >&2
  echo "Run: MODEL_DIR=... ./scripts/download-weights.sh" >&2
  exit 2
}
docker image inspect "$IMAGE" >/dev/null 2>&1 || {
  echo "image $IMAGE missing — run ./scripts/build-image.sh" >&2
  exit 2
}

if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" == true ]]; then
  echo "$CONTAINER_NAME is already running (docker logs -f $CONTAINER_NAME)"
  exit 0
fi

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU" 2>/dev/null | head -1 || echo 99999)
if (( used >= 2048 )); then
  echo "GPU $GPU still holds ${used} MiB; free it or set GPU=<index>." >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv >&2 || true
  exit 1
fi

if [[ ! -s "$API_KEY_FILE" ]]; then
  (umask 077; openssl rand -hex 24 > "$API_KEY_FILE")
  echo "created API key in $API_KEY_FILE"
fi
API_KEY=$(<"$API_KEY_FILE")

mkdir -p "$STATE_DIR"
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
{ echo; echo "===== $(date -Iseconds) start gpu=$GPU max_len=$MAX_MODEL_LEN mtp=$SPEC_TOKENS"; } >> "$LOG"

model_dir=$(cd "$MODEL_DIR" && pwd)

docker run -d --name "$CONTAINER_NAME" --init --rm \
  --gpus "device=${GPU}" \
  --shm-size "$SHM_SIZE" \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --publish "${PORT}:8001" \
  --volume "${model_dir}:/models/mistral5-nano:ro" \
  --volume "${ROOT}/entrypoint.sh:/opt/entrypoint.sh:ro" \
  --volume "${ROOT}/apply_sm120_humming.py:/opt/apply_sm120_humming.py:ro" \
  --volume "${STATE_DIR}/hf-cache:/root/.cache/huggingface" \
  --env NVIDIA_VISIBLE_DEVICES="$GPU" \
  --env CUDA_VISIBLE_DEVICES=0 \
  --env MODEL_PATH=/models/mistral5-nano \
  --env SERVED_MODEL_NAME="$SERVED_MODEL_NAME" \
  --env MAX_MODEL_LEN="$MAX_MODEL_LEN" \
  --env SPEC_TOKENS="$SPEC_TOKENS" \
  --env GPU_MEMORY_UTILIZATION="$GPU_MEMORY_UTILIZATION" \
  --env LINEAR_BACKEND="$LINEAR_BACKEND" \
  --env ONLINE_MXFP8="$ONLINE_MXFP8" \
  --env PORT=8001 \
  --env API_KEY="$API_KEY" \
  --env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  --env HF_HUB_OFFLINE=1 \
  --env TRANSFORMERS_OFFLINE=1 \
  "$IMAGE" \
  >>"$LOG" 2>&1

echo
echo "Started $CONTAINER_NAME  ->  http://127.0.0.1:${PORT}/v1  (model: $SERVED_MODEL_NAME)"
echo "API key: $API_KEY_FILE"
echo "GPU:     $GPU (TP=1)   max_model_len=$MAX_MODEL_LEN   MTP=$SPEC_TOKENS   linear=$LINEAR_BACKEND"
echo "Logs:    docker logs -f $CONTAINER_NAME"
echo "First start loads ~59 GiB and warms kernels: allow 5–15 minutes."

if (( WAIT )); then
  deadline=$((SECONDS + 2400))
  until curl -sf -H "Authorization: Bearer $API_KEY" "http://127.0.0.1:${PORT}/v1/models" \
      | grep -q "$SERVED_MODEL_NAME"; do
    if (( SECONDS >= deadline )); then
      echo "readiness timeout; last logs:" >&2
      docker logs --tail 40 "$CONTAINER_NAME" >&2 || true
      exit 1
    fi
    if [[ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER_NAME" 2>/dev/null)" != true ]]; then
      echo "container exited before readiness; last logs:" >&2
      docker logs --tail 50 "$CONTAINER_NAME" >&2 || true
      exit 1
    fi
    sleep 8
  done
  echo "READY model=$SERVED_MODEL_NAME"
  curl -sf -H "Authorization: Bearer $API_KEY" \
    -H "Content-Type: application/json" \
    "http://127.0.0.1:${PORT}/v1/chat/completions" \
    -d "{\"model\":\"$SERVED_MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}],\"max_tokens\":4,\"temperature\":1.0}" \
    >/dev/null && echo "warmed" || echo "warm skipped"
fi
