from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .paths import REPORTS_DIR
from .runtime_config import config_value, load_runtime_config, project_path


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def memory_gb(field: str = "MemTotal") -> float:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        for line in meminfo.read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{field}:"):
                return int(line.split()[1]) / 1024 / 1024
    return 0.0


def command_output(command: list[str]) -> str | None:
    if shutil.which(command[0]) is None:
        return None
    result = subprocess.run(command, capture_output=True, text=True, check=False, timeout=20)
    output = (result.stdout or result.stderr).strip()
    return output[:2000] if output else f"exit {result.returncode}"


def inspect_remote(config: dict[str, Any], stage: str, deep: bool = False) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, passed: bool, detail: Any, blocking: bool = True) -> None:
        checks.append({"name": name, "passed": bool(passed), "blocking": blocking, "detail": detail})

    architecture = platform.machine().lower()
    require_arm = bool(config_value(config, "preflight.require_aarch64", True))
    check("ARM64 architecture", not require_arm or architecture in {"aarch64", "arm64"}, architecture)

    total_memory = memory_gb()
    required_memory = float(config_value(config, "preflight.minimum_memory_gb", 96))
    check(
        "unified/system memory capacity",
        total_memory >= required_memory,
        {"total_gb": round(total_memory, 1), "required_gb": required_memory},
    )
    if stage == "training":
        available_memory = memory_gb("MemAvailable")
        required_available = float(
            config_value(config, "preflight.minimum_available_memory_gb", 96)
        )
        check(
            "available unified memory before training",
            available_memory >= required_available,
            {
                "available_gb": round(available_memory, 1),
                "required_gb": required_available,
            },
        )

    cache_path = project_path(config, "paths.model_cache")
    cache_parent = next((parent for parent in [cache_path, *cache_path.parents] if parent.exists()), Path.home())
    free_disk = shutil.disk_usage(cache_parent).free / 1024**3
    required_disk = float(config_value(config, "preflight.minimum_free_disk_gb", 120))
    check("free model/checkpoint storage", free_disk >= required_disk, {"path": str(cache_parent), "free_gb": round(free_disk, 1), "required_gb": required_disk})

    chunks = project_path(config, "paths.chunks")
    lexical_index = project_path(config, "paths.lexical_index")
    check("validated chunks present", chunks.is_file(), str(chunks))
    check("SQLite BM25 index present", lexical_index.is_file(), str(lexical_index))

    manifest_path = REPORTS_DIR / "chunk-audit" / "chunking_manifest.json"
    if chunks.is_file() and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected = manifest.get("output", {}).get("sha256")
        actual = file_sha256(chunks) if deep else None
        check("chunk manifest", not deep or actual == expected, {"expected_sha256": expected, "actual_sha256": actual or "skipped (use --deep)"})
    else:
        check("chunk manifest", False, str(manifest_path))

    docker = command_output(["docker", "--version"])
    nvidia_smi = command_output(["nvidia-smi", "-L"])
    check("Docker available", docker is not None, docker or "not found", blocking=False)
    check("NVIDIA device visible", nvidia_smi is not None, nvidia_smi or "nvidia-smi not found")

    torch_detail: dict[str, Any]
    try:
        import torch

        torch_detail = {
            "version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        torch_ok = torch.cuda.is_available()
    except ImportError:
        torch_detail = {"error": "PyTorch is not installed in this environment"}
        torch_ok = False
    check("CUDA-enabled PyTorch", torch_ok, torch_detail, blocking=stage != "setup")

    if stage in {"serve", "training"}:
        vector_index = project_path(config, "paths.vector_index")
        vector_manifest = project_path(config, "paths.vector_manifest")
        check("full FAISS vector index", vector_index.is_file(), str(vector_index))
        check("vector manifest", vector_manifest.is_file(), str(vector_manifest))
    if stage == "training":
        train_file = project_path(config, "training.train_file")
        check("training dataset", train_file.is_file(), str(train_file))

    blocking_failures = [item for item in checks if item["blocking"] and not item["passed"]]
    return {
        "status": "ready" if not blocking_failures else "attention_needed",
        "stage": stage,
        "profile": config.get("profile"),
        "checks": checks,
        "blocking_failures": [item["name"] for item in blocking_failures],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate a remote DGX Spark environment.")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage", choices=("setup", "embedding", "serve", "training"), default="setup")
    parser.add_argument("--deep", action="store_true", help="Recalculate the complete chunk hash.")
    args = parser.parse_args()
    report = inspect_remote(load_runtime_config(args.config), args.stage, args.deep)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "ready" else 1


if __name__ == "__main__":
    raise SystemExit(main())
