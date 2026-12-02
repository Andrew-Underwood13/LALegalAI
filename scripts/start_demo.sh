#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${LA_LEGAL_IMAGE:-la-legal-ai:unsloth}"
CACHE_ROOT="${HF_HOME:-$HOME/huggingface}"
PORT="${LA_LEGAL_PORT:-8765}"
CONTAINER_NAME="${LA_LEGAL_CONTAINER_NAME:-la-legal-demo}"

for required in \
  "$ROOT/configs/dgx_spark.json" \
  "$ROOT/indexes/retrieval.sqlite3" \
  "$ROOT/indexes/legal_vectors.faiss" \
  "$ROOT/adapters/qwen3-30b-a3b-legal/adapter_config.json"; do
  if [[ ! -f "$required" ]]; then
    echo "Required demo file is missing: $required" >&2
    exit 1
  fi
done

if sudo docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  echo "Container '$CONTAINER_NAME' already exists." >&2
  echo "Attach to it or remove it with: sudo docker rm -f $CONTAINER_NAME" >&2
  exit 1
fi

mkdir -p "$CACHE_ROOT"
echo "Starting Louisiana Legal AI on http://127.0.0.1:$PORT"
echo "The first health response waits for the model to finish loading."

exec sudo docker run --rm -it \
  --name "$CONTAINER_NAME" \
  --gpus all \
  --ipc=host \
  --network=host \
  -e HF_HOME=/model-cache \
  -e HF_HUB_OFFLINE=1 \
  -e TRANSFORMERS_OFFLINE=1 \
  -e LA_LEGAL_CONFIG=/workspace/project/configs/dgx_spark.json \
  -v "$ROOT:/workspace/project" \
  -v "$CACHE_ROOT:/model-cache" \
  -w /workspace/project \
  "$IMAGE" \
  python -m la_legal_ai.api_service \
    --config configs/dgx_spark.json \
    --host 127.0.0.1 \
    --port "$PORT"
