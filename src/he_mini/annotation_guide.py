"""Visual annotation guide from development nuclei only.

Examples illustrate visible morphology. They are not confirmed cell types
and they are not reserved evaluation nuclei.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from he_mini.annotation import assign_spatial_blocks, reserved_evaluation_blocks
from he_mini.morphology_atlas import educational_pool, nucleus_views
from he_mini.nuclei import load_clustered
from he_mini.paths import project_root
from he_mini.visualization import as_rgb_uint8

CROP_UM = 28.0
GUIDE_SPECS = (
    ("round", "Round nucleus", "Look for a nearly circular outline with similar width and height."),
    ("oval", "Oval nucleus", "Look for a smooth elongated outline that is longer than it is wide."),
    ("elongated", "Elongated nucleus", "Look for a distinctly long, narrow profile."),
    ("irregular", "Irregular outline", "Look for an uneven contour rather than a smooth oval."),
    ("small_dark", "Small dark nucleus", "Look for a compact, dark-staining profile. Size is relative within the same crop scale."),
    ("larger_pale", "Larger pale nucleus", "Look for a larger profile with lighter staining than nearby small dark nuclei."),
    ("merged", "Potentially merged objects", "Look for a mask that may cover more than one nuclear profile."),
    ("partial", "Potentially partial mask", "Look for a mask that may cover only part of a visible nucleus."),
    ("non_nuclear", "Potentially non-nuclear object", "Look for a segmented object without a clear hematoxylin-rich nuclear profile."),
    ("ambiguous", "Ambiguous example", "Look for overlapping cues that make a single morphology category unreliable."),
)


def guide_dir(root: Path | None = None) -> Path:
    root = project_root() if root is None else Path(root)
    path = root / "figures" / "10_manual_annotation" / "annotation_guide"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _font(size: int = 14):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def development_nuclei(root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else Path(root)
    table = educational_pool(load_clustered(root), root=root, exclude_evaluation=True)
    blocked = assign_spatial_blocks(table)
    reserved = set(reserved_evaluation_blocks())
    return blocked[~blocked.spatial_block_id.isin(reserved)].copy()


def _pick(table: pd.DataFrame, mask: pd.Series, used: set[str], sort_cols: list[str], ascending: list[bool]) -> pd.Series | None:
    cand = table[mask & ~table.object_id.isin(used)].copy()
    if cand.empty:
        cand = table[~table.object_id.isin(used)].copy()
    if cand.empty:
        return None
    cand = cand.sort_values(sort_cols, ascending=ascending)
    return cand.iloc[0]


def select_guide_examples(table: pd.DataFrame) -> pd.DataFrame:
    used: set[str] = set()
    picks = []
    rules = [
        ("round", (table.eccentricity <= 0.45) & (table.circularity >= 0.90), ["circularity", "eccentricity"], [False, True]),
        ("oval", (table.eccentricity.between(0.70, 0.82)) & (table.circularity >= 0.80), ["eccentricity"], [True]),
        ("elongated", table.eccentricity >= 0.92, ["eccentricity"], [False]),
        ("irregular", (table.solidity <= table.solidity.quantile(0.08)) & (table.area_um2.between(table.area_um2.quantile(0.20), table.area_um2.quantile(0.80))) & (table.hematoxylin_od_mean >= table.hematoxylin_od_mean.quantile(0.40)), ["solidity"], [True]),
        ("small_dark", (table.area_um2 <= table.area_um2.quantile(0.15)) & (table.hematoxylin_od_mean >= table.hematoxylin_od_mean.quantile(0.75)), ["area_um2"], [True]),
        ("larger_pale", (table.area_um2.between(table.area_um2.quantile(0.70), table.area_um2.quantile(0.88))) & (table.hematoxylin_od_mean <= table.hematoxylin_od_mean.quantile(0.35)) & (table.eccentricity <= 0.80) & (~table.touches_boundary.astype(bool)), ["area_um2"], [False]),
        ("merged", (table.area_um2.between(table.area_um2.quantile(0.92), table.area_um2.quantile(0.985))) & (table.solidity <= 0.90) & (table.eccentricity <= 0.85), ["area_um2"], [False]),
        ("partial", (table.area_um2 <= table.area_um2.quantile(0.10)) & (table.hematoxylin_od_mean >= table.hematoxylin_od_mean.quantile(0.50)) & (table.circularity <= table.circularity.quantile(0.30)), ["area_um2"], [True]),
        ("non_nuclear", (table.hematoxylin_od_mean <= table.hematoxylin_od_mean.quantile(0.10)) & (table.eosin_od_mean >= table.eosin_od_mean.quantile(0.60)) & (table.area_um2 >= table.area_um2.quantile(0.20)), ["hematoxylin_od_mean"], [True]),
        ("ambiguous", (table.eccentricity.between(0.78, 0.88)) & (table.circularity.between(0.70, 0.82)) & (table.area_um2.between(table.area_um2.quantile(0.25), table.area_um2.quantile(0.75))), ["circularity"], [True]),
    ]
    for key, mask, cols, ascending in rules:
        row = _pick(table, mask, used, cols, ascending)
        if row is None:
            continue
        used.add(str(row.object_id))
        rec = row.to_dict()
        rec["guide_key"] = key
        picks.append(rec)
    return pd.DataFrame(picks)


def _pair_panel(rgb: np.ndarray, overlay: np.ndarray, title: str) -> Image.Image:
    left = Image.fromarray(as_rgb_uint8(rgb))
    right = Image.fromarray(as_rgb_uint8(overlay))
    w, h = left.size
    canvas = Image.new("RGB", (w * 2 + 18, h + 28), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), title, fill=(20, 20, 20), font=_font(13))
    canvas.paste(left, (0, 24))
    canvas.paste(right, (w + 18, 24))
    return canvas


def write_annotation_guide(root: Path | None = None) -> dict[str, Path]:
    root = project_root() if root is None else Path(root)
    out = guide_dir(root)
    pool = development_nuclei(root)
    examples = select_guide_examples(pool)
    examples.to_csv(out / "annotation_guide_examples.csv", index=False)
    panels = []
    spec_map = {key: (title, hint) for key, title, hint in GUIDE_SPECS}
    for row in examples.itertuples(index=False):
        series = pd.Series(row._asdict())
        views = nucleus_views(series, crop_um=CROP_UM, show_boundary=True, root=root)
        rgb = as_rgb_uint8(views["rgb"])
        overlay = as_rgb_uint8(views["overlay"])
        title, _hint = spec_map[row.guide_key]
        panel = _pair_panel(rgb, overlay, title)
        panel.save(out / f"{row.guide_key}_{row.object_id}.png")
        panels.append(panel)
    if not panels:
        raise RuntimeError("No development nuclei were available for the annotation guide.")
    cols = 2
    rows = int(np.ceil(len(panels) / cols))
    pw, ph = panels[0].size
    canvas = Image.new("RGB", (cols * pw + 24, rows * ph + 48), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Annotation guide: H&E and Experiment A boundary. Development nuclei only.", fill=(20, 20, 20), font=_font(16))
    for i, panel in enumerate(panels):
        r, c = divmod(i, cols)
        canvas.paste(panel, (8 + c * pw, 36 + r * ph))
    figure = out / "annotation_guide.png"
    canvas.save(figure)
    preview = canvas.copy()
    preview.thumbnail((1400, 1400))
    preview.save(out / "annotation_guide_preview.png")
    readme = out / "README.md"
    lines = [
        "# Visual annotation guide",
        "",
        "These examples come from eligible development-block nuclei. Reserved evaluation nuclei were excluded.",
        "Each pair shows original H&E on the left and the Experiment A nuclear boundary on the right.",
        "All crops use the same 28 µm field of view and a 10 µm scale bar.",
        "The captions describe visible appearance. They do not assign biological cell types.",
        "",
    ]
    for key, title, hint in GUIDE_SPECS:
        lines.append(f"- **{title}.** {hint}")
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"figure": figure, "examples": out / "annotation_guide_examples.csv", "readme": readme}
