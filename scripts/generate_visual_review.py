#!/usr/bin/env python3
"""Generate Notebook 12 visual-review figures and the annotation guide."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from he_mini.annotation_guide import write_annotation_guide
from he_mini.visual_review import generate_all


def main() -> None:
    written = generate_all(ROOT)
    for key, value in written.items():
        if hasattr(value, "shape"):
            print(f"{key}: table {value.shape}")
        else:
            print(f"{key}: {value}")
    guide = write_annotation_guide(ROOT)
    for key, value in guide.items():
        print(f"guide_{key}: {value}")


if __name__ == "__main__":
    main()
