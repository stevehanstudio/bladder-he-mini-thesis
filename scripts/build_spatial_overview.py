#!/usr/bin/env python3
"""Build whole-slide, ROI, and comparison-field overview figures."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.spatial_overview import save_overview_figures, validate_spatial_layout


def main() -> None:
    report = validate_spatial_layout(ROOT)
    print("discrepancies:", report["discrepancies"] or "none")
    paths = save_overview_figures(ROOT)
    for name, path in paths.items():
        print(name, path)


if __name__ == "__main__":
    main()
