#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${NGC_PYTORCH_IMAGE:-nvcr.io/nvidia/pytorch:25.10-py3}"
CACHE_ROOT="${HF_HOME:-${SCRATCH:-$HOME}/huggingface}"
mkdir -p "$CACHE_ROOT"

exec docker run --rm -it \
  --gpus all \
  --ipc=host \
  --network=host \
  -e HF_HOME=/model-cache \
  -e LA_LEGAL_CONFIG=/workspace/project/configs/dgx_spark.json \
  -v "$ROOT:/workspace/project" \
  -v "$CACHE_ROOT:/model-cache" \
  -w /workspace/project \
  "$IMAGE" bash
