"""Configuration loading and path resolution helpers for local and Colab runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file safely."""
    resolved = Path(path)
    if not resolved.is_absolute():
        resolved = REPO_ROOT / resolved
    with resolved.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {resolved}, got {type(data).__name__}")
    return data


def resolve_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    """Resolve a path relative to the repo root (or an explicit base directory)."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    anchor = base_dir if base_dir is not None else REPO_ROOT
    return (anchor / path).resolve()
