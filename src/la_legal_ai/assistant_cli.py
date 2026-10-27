from __future__ import annotations

import argparse
import json
from pathlib import Path

from .legal_assistant import load_assistant


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the grounded Louisiana legal assistant.")
    parser.add_argument("question")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cuda")
    parser.add_argument("--base-model", action="store_true", help="Do not load a trained adapter.")
    parser.add_argument("--evidence-only", action="store_true")
    args = parser.parse_args()
    assistant = load_assistant(args.config, args.device, use_adapter=not args.base_model)
    result = assistant.retrieve(args.question) if args.evidence_only else assistant.ask(args.question)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.evidence_only:
        return 0
    return 0 if result["validation"]["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
