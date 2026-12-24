"""Configuration loader with deep-merge support for experiment overrides."""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.json"


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load a JSON configuration file; merges over base_config if specified."""
    if path is None:
        cfg_path = DEFAULT_CONFIG_PATH
    else:
        cfg_path = Path(path)

    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    if "base_config" in cfg:
        base_path = Path(cfg["base_config"])
        if not base_path.is_absolute():
            # Resolve relative to repository root (two levels up from src/physioadapt)
            repo_root = Path(__file__).resolve().parents[2]
            candidate = repo_root / base_path
            if candidate.exists():
                base_path = candidate
            else:
                base_path = cfg_path.parent / base_path
        with base_path.open("r", encoding="utf-8") as bf:
            base_cfg = json.load(bf)
        return _deep_merge(base_cfg, cfg)
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of a configuration dictionary."""
    canonical = json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()
