from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .paths import PROJECT_ROOT


ARTIFACTS = {
    "runtime_config": "configs/dgx_spark.json",
    "dataset_manifest": "datasets/dataset_manifest.json",
    "training_dataset": "datasets/training.jsonl",
    "validation_dataset": "datasets/validation.jsonl",
    "evaluation_dataset": "datasets/evaluation.jsonl",
    "chunk_manifest": "reports/chunk-audit/chunking_manifest.json",
    "chunks": "data/chunks/legal_chunks.jsonl",
    "lexical_index": "indexes/retrieval.sqlite3",
    "vector_manifest": "indexes/legal_vectors.manifest.json",
    "vector_index": "indexes/legal_vectors.faiss",
    "adapter_config": "adapters/qwen3-30b-a3b-legal/adapter_config.json",
    "adapter_weights": "adapters/qwen3-30b-a3b-legal/adapter_model.safetensors",
    "base_evaluation": "reports/evaluation/base_rag.jsonl",
    "tuned_evaluation": "reports/evaluation/tuned_rag.jsonl",
    "comparison_summary": "reports/evaluation/comparison/comparison_summary.json",
    "automatic_results": "reports/evaluation/comparison/automatic_results.md",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_entry(path: Path, include_large: bool, large_threshold: int) -> dict[str, Any]:
    if not path.is_file():
        return {"path": str(path), "present": False}
    size = path.stat().st_size
    should_hash = include_large or size <= large_threshold
    return {
        "path": str(path),
        "present": True,
        "bytes": size,
        "sha256": file_sha256(path) if should_hash else None,
        "hash_deferred": not should_hash,
    }


def git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def build_manifest(include_large: bool = False) -> dict[str, Any]:
    threshold = 100 * 1024 * 1024
    artifacts = {
        name: artifact_entry(PROJECT_ROOT / relative, include_large, threshold)
        for name, relative in ARTIFACTS.items()
    }
    return {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "include_large_hashes": include_large,
        "artifacts": artifacts,
        "missing": [name for name, entry in artifacts.items() if not entry["present"]],
        "deferred_hashes": [
            name for name, entry in artifacts.items() if entry.get("hash_deferred")
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hash final datasets, indexes, adapter, and evaluation evidence."
    )
    parser.add_argument("--include-large", action="store_true")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/final/reproducibility_manifest.json"),
    )
    args = parser.parse_args()
    output = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(include_large=args.include_large)
    output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    return 0 if not manifest["missing"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
