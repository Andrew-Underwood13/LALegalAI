#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV="${LA_LEGAL_VENV:-$ROOT/.venv-dgx}"
PYTHON="${PYTHON:-python3}"

cd "$ROOT"
echo "Project: $ROOT"
echo "Architecture: $(uname -m)"

if [[ "$(uname -m)" != "aarch64" ]]; then
  echo "Warning: DGX Spark normally reports aarch64; continuing for portability." >&2
fi

"$PYTHON" - <<'PY'
import sys
if sys.version_info < (3, 11):
    raise SystemExit("Python 3.11 or newer is required")
PY

if [[ ! -d "$VENV" ]]; then
  "$PYTHON" -m venv --system-site-packages "$VENV"
fi

source "$VENV/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements/training.txt
python -m pip install -r requirements/serving.txt
python -m pip install -r requirements/postgres.txt
python -m pip install -e .

mkdir -p indexes artifacts adapters checkpoints models/huggingface data/training

python - <<'PY'
try:
    import torch
except ImportError as error:
    raise SystemExit(
        "CUDA-enabled PyTorch is missing. Run this bootstrap inside an NVIDIA NGC "
        "PyTorch container or the campus-provided DGX Spark Python environment."
    ) from error
print(f"PyTorch {torch.__version__}; CUDA available: {torch.cuda.is_available()}")
if not torch.cuda.is_available():
    raise SystemExit("PyTorch cannot see CUDA; do not start model downloads or training yet")
PY

echo "DGX Spark environment is installed in $VENV"
echo "Run: source '$VENV/bin/activate'"
echo "Then: python -m la_legal_ai.remote_preflight --stage setup --deep"
