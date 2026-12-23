#!/usr/bin/env python3
"""Prepare spatially distributed annotation queues. Does not assign morphology labels."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.annotation import write_sampling_tables
from he_mini.nuclei import load_clustered


def main() -> None:
    clustered = load_clustered()
    paths = write_sampling_tables(clustered)
    current = ROOT / "results" / "annotations" / "nuclear_morphology" / "annotations_current.csv"
    if current.exists() and current.stat().st_size > 0:
        print("Existing annotations found. Queues were left unchanged.")
    for name, path in paths.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
