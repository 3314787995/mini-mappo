from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def ensure_directories(config: dict[str, Any]) -> None:
    for key in ("log_dir", "curve_dir", "checkpoint_dir"):
        path = Path(config["paths"][key])
        path.mkdir(parents=True, exist_ok=True)


def resolve_device(config: dict[str, Any], device_override: str | None = None) -> str:
    if device_override:
        return device_override
    return config.get("device", "auto")


def load_config(config_path: str) -> dict[str, Any]:
    path = Path(config_path)
    config = _load_yaml(path)
    base_config_path = config.get("base_config")
    if base_config_path:
        base_path = Path(base_config_path)
        if not base_path.is_absolute():
            base_path = path.parent.parent / base_path
        base_config = _load_yaml(base_path)
        config = deep_merge(base_config, {k: v for k, v in config.items() if k != "base_config"})
    ensure_directories(config)
    return config
