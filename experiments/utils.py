"""Shared immutable run folder and reproducibility manifest writer (Component 516)."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from physioadapt.config import config_hash


def get_git_revision() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "uncommitted"
    except Exception:
        return "no_git_commit"


def create_run_dir(experiment_name: str, seed: int, base_dir: str | Path = "results") -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(base_dir) / f"{experiment_name}_{ts}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def write_manifest(
    run_dir: Path,
    *,
    experiment_name: str,
    seed: int,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    manifest = {
        "experiment": experiment_name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": int(seed),
        "spec_version": config.get("spec_version", "unknown"),
        "config_sha256": config_hash(config),
        "git_revision": get_git_revision(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "synthetic_disclaimer": "All data and metrics are synthetically generated research prototype outputs, NOT clinical evidence.",
    }
    if extra:
        manifest.update(extra)

    with (run_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
    with (run_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest
