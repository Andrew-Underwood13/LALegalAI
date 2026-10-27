#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ -f .venv-dgx/bin/activate ]]; then
  source .venv-dgx/bin/activate
fi

python -m la_legal_ai.remote_preflight --stage training --deep
python -m la_legal_ai.train_qlora --config "${LA_LEGAL_CONFIG:-configs/dgx_spark.json}"
