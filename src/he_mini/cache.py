"""Dependency-aware local cache helpers."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


FEATURE_IMPL_VERSION = "morphology-v2"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def fingerprint_array(arr: np.ndarray) -> str:
    return sha256_bytes(np.ascontiguousarray(arr).tobytes())


def fingerprint_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str))


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def metadata_matches(record: dict, expected: dict, keys: list[str]) -> bool:
    return all(record.get(k) == expected.get(k) for k in keys)


def count_objects(masks: np.ndarray) -> int:
    """Count labeled objects without assuming consecutive label IDs."""
    labels = np.unique(masks)
    return int(np.count_nonzero(labels))
