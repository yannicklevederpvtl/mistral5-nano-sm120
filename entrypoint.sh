#!/usr/bin/env bash
# Inside-container entrypoint for Mistral 5 Nano on sm_120 / sm_121.
# Env knobs (set by scripts/start.sh):
#   MODEL_PATH  SERVED_MODEL_NAME  MAX_MODEL_LEN  PORT  API_KEY
#   GPU_MEMORY_UTILIZATION  SPEC_TOKENS  MOE_BACKEND  LINEAR_BACKEND
#   ONLINE_MXFP8  (experimental; default off — see README)
set -euo pipefail

MODEL_PATH="${MODEL_PATH:-/models/mistral5-nano}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-mistral-5-nano}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-262144}"
PORT="${PORT:-8001}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.95}"
SPEC_TOKENS="${SPEC_TOKENS:-1}"
HOST="${HOST:-0.0.0.0}"

# Re-apply SM120 patch on every start so image rebuilds / volume overlays stay safe.
if [[ -f /opt/apply_sm120_humming.py ]]; then
  python3 /opt/apply_sm120_humming.py /opt/vllm || python3 /opt/apply_sm120_humming.py || true
fi

EXTRA=()
if [[ -n "${API_KEY:-}" ]]; then
  EXTRA+=(--api-key "$API_KEY")
fi

# SM12x: CuTe-DSL MXFP4 is sm_100/103-only; Humming supports SM120 + clamped ReLU².
MOE_BACKEND="${MOE_BACKEND:-humming}"
LINEAR_BACKEND="${LINEAR_BACKEND:-humming}"
ONLINE_MXFP8="${ONLINE_MXFP8:-0}"

if [[ -n "$LINEAR_BACKEND" && "$LINEAR_BACKEND" != "0" && "$LINEAR_BACKEND" != "auto" ]]; then
  EXTRA+=(--linear-backend "$LINEAR_BACKEND")
fi

# Experimental online MXFP8 (routed latent only). Needs APPLY_ONLINE_MXFP8_WIRE=1
# at patch time and still hits pad/load gaps on the pinned PR — leave off.
if [[ "$ONLINE_MXFP8" == "1" || "$ONLINE_MXFP8" == "true" || "$ONLINE_MXFP8" == "yes" ]]; then
  EXTRA+=(--quantization-config '{"targets":{"re:.*routed_expert_down_proj$":"mxfp8","re:.*routed_expert_up_proj$":"mxfp8"}}')
fi

exec vllm serve "$MODEL_PATH" \
  --host "$HOST" \
  --port "$PORT" \
  --tokenizer-mode mistral \
  --config-format mistral \
  --load-format mistral \
  --served-model-name "$SERVED_MODEL_NAME" \
  --trust-remote-code \
  --dtype auto \
  --max-model-len "$MAX_MODEL_LEN" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --moe-backend "$MOE_BACKEND" \
  --enable-chunked-prefill \
  --enable-prefix-caching \
  --reasoning-parser mistral \
  --tool-call-parser mistral \
  --enable-auto-tool-choice \
  --speculative-config "{\"method\": \"mtp\", \"num_speculative_tokens\": ${SPEC_TOKENS}}" \
  "${EXTRA[@]}" \
  "$@"
