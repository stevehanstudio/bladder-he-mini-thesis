"""Project paths. Prefer relative locations and optional local configuration."""

from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[2]


def project_root() -> Path:
    env = os.environ.get("HE_MINI_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    cwd = Path.cwd().resolve()
    if (cwd / "roi_metadata.json").exists() or (cwd / "notebooks").exists():
        return cwd
    if cwd.name == "notebooks" and (cwd.parent / "roi_metadata.json").exists():
        return cwd.parent
    return PACKAGE_ROOT


ROOT = project_root()
CONFIG_PATH = ROOT / "config" / "local_config.json"
META_PATH = ROOT / "roi_metadata.json"


def load_local_config() -> dict:
    if CONFIG_PATH.exists():
        return json.loads(CONFIG_PATH.read_text())
    return {}


def load_metadata() -> dict:
    if META_PATH.exists():
        return json.loads(META_PATH.read_text())
    cfg = load_local_config()
    if cfg:
        return cfg
    raise FileNotFoundError(
        "Missing roi_metadata.json. Copy config/local_config.example.json to "
        "config/local_config.json and set the local slide path."
    )


def slide_path() -> Path:
    meta = load_metadata()
    cfg = load_local_config()
    path = cfg.get("slide_path") or meta.get("slide_path")
    if not path:
        raise FileNotFoundError("No slide_path found in local metadata or config.")
    return Path(path)
