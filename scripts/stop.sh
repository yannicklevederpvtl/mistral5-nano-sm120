#!/usr/bin/env bash
# Stop the mistral5-nano container. Weights and image stay on disk.
set -euo pipefail

NAME="${CONTAINER_NAME:-mistral5-nano}"

if ! docker inspect "$NAME" >/dev/null 2>&1; then
  echo "$NAME is not present"
  exit 0
fi

echo "Stopping $NAME (up to 30s for a clean CUDA teardown)..."
docker stop -t 30 "$NAME" >/dev/null || true
docker rm -f "$NAME" >/dev/null 2>&1 || true
echo "Stopped and removed $NAME"

echo
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader 2>/dev/null || true
