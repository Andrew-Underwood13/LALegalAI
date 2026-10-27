#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .venv-dgx/bin/activate ]]; then
  source .venv-dgx/bin/activate
fi

python -m la_legal_ai.remote_preflight --stage serve
python -m la_legal_ai.api_service \
  --config "${LA_LEGAL_CONFIG:-configs/dgx_spark.json}" \
  --host "${LA_LEGAL_HOST:-127.0.0.1}" \
  --port "${LA_LEGAL_PORT:-8765}" "$@"
