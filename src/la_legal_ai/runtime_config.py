from __future__ import annotations

import json
import os
import re
from copy import deepcopy
from pathlib import Path
from typing import Any

from .paths import PROJECT_ROOT


DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "dgx_spark.json"
ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?}")


def _expand_environment(value: str) -> str:
    def replace(match: re.Match[str]) -> str:
        name, fallback = match.group(1), match.group(2) or ""
        return os.environ.get(name, fallback)

    return os.path.expanduser(ENV_PATTERN.sub(replace, value))


def _expand_values(value: Any) -> Any:
    if isinstance(value, str):
        return _expand_environment(value)
    if isinstance(value, list):
        return [_expand_values(item) for item in value]
    if isinstance(value, dict):
        return {key: _expand_values(item) for key, item in value.items()}
    return value


def load_runtime_config(path: Path | str | None = None) -> dict[str, Any]:
    selected = Path(path or os.environ.get("LA_LEGAL_CONFIG", DEFAULT_CONFIG)).resolve()
    if not selected.is_file():
        raise FileNotFoundError(f"Runtime configuration not found: {selected}")
    config = _expand_values(json.loads(selected.read_text(encoding="utf-8")))
    config["config_path"] = str(selected)
    return config


def config_value(config: dict[str, Any], dotted_key: str, default: Any = None) -> Any:
    current: Any = config
    for key in dotted_key.split("."):
        if not isinstance(current, dict) or key not in current:
            return default
        current = current[key]
    return current


def project_path(config: dict[str, Any], dotted_key: str) -> Path:
    value = config_value(config, dotted_key)
    if not value:
        raise ValueError(f"Configuration value {dotted_key!r} is missing")
    path = Path(str(value))
    return path if path.is_absolute() else PROJECT_ROOT / path


def with_overrides(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(config)
    for dotted_key, value in overrides.items():
        target = result
        parts = dotted_key.split(".")
        for key in parts[:-1]:
            target = target.setdefault(key, {})
        target[parts[-1]] = value
    return result
