"""Loads config.yaml and resolves project paths.

Every module gets its settings from here so there is one place to change
sample rate, thresholds, buzzer patterns and folders.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Returns the config as a dict. Raises a clear error if the file is missing."""
    p = Path(path) if path else DEFAULT_CONFIG
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}. Run commands from the bottle-seal-acoustic folder.")
    with open(p, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    cfg = copy.deepcopy(cfg)
    cfg["_root"] = str(p.resolve().parent)
    return cfg


def project_path(cfg: dict[str, Any], key: str) -> Path:
    """Absolute path for an entry of the `paths:` section."""
    rel = cfg["paths"][key]
    return Path(cfg.get("_root", PROJECT_ROOT)) / rel


def model_dir(cfg: dict[str, Any]) -> Path:
    """Folder holding the trained model bundle and its validation report."""
    return Path(cfg.get("_root", PROJECT_ROOT)) / cfg["model"]["dir"]
