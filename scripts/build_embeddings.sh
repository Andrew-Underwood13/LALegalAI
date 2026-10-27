#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .venv-dgx/bin/activate ]]; then
  source .venv-dgx/bin/activate
fi

python -m la_legal_ai.remote_preflight --stage embedding --deep
python -m la_legal_ai.vector_index \
  --device cuda \
  --batch-size "${EMBED_BATCH_SIZE:-16}"
python -m la_legal_ai.remote_preflight --stage serve
