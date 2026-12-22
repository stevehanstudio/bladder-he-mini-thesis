"""Shared cluster colors. Experiment labels are independent."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

TAB20 = np.array(plt.cm.tab20.colors)


def cluster_rgb(label: int) -> tuple[float, float, float]:
    color = TAB20[int(label) % len(TAB20)]
    return float(color[0]), float(color[1]), float(color[2])


def cluster_hex(label: int) -> str:
    r, g, b = cluster_rgb(label)
    return "#{:02x}{:02x}{:02x}".format(int(r * 255), int(g * 255), int(b * 255))


def cluster_rgba_table(n_labels: int, opacity: float = 1.0) -> np.ndarray:
    colors = np.zeros((max(n_labels, 0) + 1, 4), dtype=np.float32)
    for label in range(n_labels + 1):
        colors[label, :3] = cluster_rgb(label)
        colors[label, 3] = opacity
    return colors
