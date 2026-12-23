"""Process-level runtime helpers for Napari launch."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any

THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "NUMBA_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def apply_cpu_thread_limit(n_threads: int | None) -> int | None:
    """Limit numerical library threads for this process only."""
    if n_threads is None:
        return None
    n = max(1, int(n_threads))
    for name in THREAD_ENV_VARS:
        os.environ[name] = str(n)
    try:
        import threadpoolctl

        threadpoolctl.threadpool_limits(n)
    except Exception:
        pass
    return n


def rss_mb() -> float:
    try:
        with open("/proc/self/status", encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        return float("nan")
    return float("nan")


def process_snapshot() -> dict[str, Any]:
    info = {
        "pid": os.getpid(),
        "rss_mb": round(rss_mb(), 1),
        "threads": threading.active_count(),
        "cpu_count": os.cpu_count(),
    }
    try:
        load1, load5, load15 = os.getloadavg()
        info["loadavg"] = [round(load1, 2), round(load5, 2), round(load15, 2)]
    except Exception:
        pass
    try:
        import threadpoolctl

        info["threadpools"] = threadpoolctl.threadpool_info()
    except Exception:
        pass
    return info


def diagnostics_dir(root: Path) -> Path:
    path = Path(root) / "results" / "diagnostics"
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_startup_log(root: Path, payload: dict[str, Any], name: str = "startup_profile.json") -> Path:
    path = diagnostics_dir(root) / name
    payload = dict(payload)
    payload.setdefault("written_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path
