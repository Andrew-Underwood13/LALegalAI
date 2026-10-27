from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .runtime_config import config_value, load_runtime_config, project_path


def download_model(repo_id: str, cache_dir: Path, revision: str | None = None) -> dict[str, Any]:
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError("Install requirements/training.txt before downloading models") from error
    cache_dir.mkdir(parents=True, exist_ok=True)
    snapshot = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=cache_dir,
        resume_download=True,
    )
    return {"model": repo_id, "snapshot": snapshot}


def main() -> int:
    parser = argparse.ArgumentParser(description="Resumably download configured Hugging Face models.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--only", choices=("generator", "embedding", "all"), default="all")
    parser.add_argument("--revision")
    args = parser.parse_args()
    config = load_runtime_config(args.config)
    cache_dir = project_path(config, "paths.model_cache")
    names = [args.only] if args.only != "all" else ["embedding", "generator"]
    results = []
    for name in names:
        repo_id = str(config_value(config, f"models.{name}"))
        results.append(download_model(repo_id, cache_dir, args.revision))
    print(json.dumps({"cache_dir": str(cache_dir), "downloads": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
