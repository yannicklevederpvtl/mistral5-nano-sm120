#!/usr/bin/env bash
# Download mistralai/NemoChonk-Nano-95B-A7B-Preview (~59 GiB MXFP4).
#
#   export HF_TOKEN=hf_...
#   export MODEL_DIR=/path/to/NemoChonk-Nano-95B-A7B-Preview
#   ./scripts/download-weights.sh
set -euo pipefail

MODEL_REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview
MODEL_DIR="${MODEL_DIR:-$PWD/models/NemoChonk-Nano-95B-A7B-Preview}"
MIN_BYTES=55000000000
MAX_BYTES=75000000000
export PATH="${HOME}/.local/bin:${PATH}"

if [[ -z "${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}" && -f "${HOME}/.cache/huggingface/token" ]]; then
  export HF_TOKEN
  HF_TOKEN=$(cat "${HOME}/.cache/huggingface/token")
  export HUGGING_FACE_HUB_TOKEN="$HF_TOKEN"
fi
if [[ -z "${HF_TOKEN:-}" ]]; then
  echo "HF_TOKEN required (Mistral 5 Ecosystem Hub access)." >&2
  exit 1
fi

if ! command -v hf >/dev/null; then
  echo "installing Hugging Face CLI via uv"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
  uv tool install --upgrade "huggingface_hub[cli]"
fi
hf auth whoami >/dev/null

mkdir -p "$MODEL_DIR"
echo "downloading $MODEL_REPO -> $MODEL_DIR"
HF_XET_HIGH_PERFORMANCE=1 HF_XET_FIXED_DOWNLOAD_CONCURRENCY="${HF_XET_FIXED_DOWNLOAD_CONCURRENCY:-4}" \
  hf download "$MODEL_REPO" --local-dir "$MODEL_DIR" --max-workers "${HF_MAX_WORKERS:-4}"

python3 - "$MODEL_DIR" "$MIN_BYTES" "$MAX_BYTES" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
for n in ("params.json", "tekken.json"):
    if not (root / n).is_file():
        raise SystemExit(f"FAIL missing {n}")
shards = sorted(root.glob("consolidated*.safetensors")) or sorted(root.glob("*.safetensors"))
size = sum(p.stat().st_size for p in shards)
print(f"shards={len(shards)} bytes={size}")
lo, hi = int(sys.argv[2]), int(sys.argv[3])
if not (lo <= size <= hi):
    raise SystemExit(f"FAIL shard bytes {size} outside [{lo}, {hi}]")
print("checkpoint pin: pass")
PY

printf '%s\n' "$MODEL_REPO" > "$MODEL_DIR/RECIPE_PIN.txt"
du -sh "$MODEL_DIR"
echo "Done. Build image: ./scripts/build-image.sh"
echo "Start: MODEL_DIR=$MODEL_DIR ./scripts/start.sh --wait"
