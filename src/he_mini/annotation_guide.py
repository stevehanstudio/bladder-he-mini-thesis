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
N_PER_CATEGORY = 4
GUIDE_SECTIONS = (
    (
        "small_round_dark",
        "Small round dark nuclei",
        "Look for a compact, approximately round profile with relatively dark staining.",
    ),
    (
        "large_round_or_oval",
        "Large round or oval nuclei",
        "Look for a larger round or oval profile. Judge size relative to nearby nuclei in the same crop.",
    ),
    (
        "elongated_or_spindle",
        "Elongated and spindle-shaped nuclei",
        "Look for a distinctly long, narrow profile.",
    ),
    (
        "ambiguous",
        "Ambiguous morphology",
        "Use uncertain when shape, size, and staining cues disagree or the profile is hard to place.",
    ),
    (
        "artifact",
        "Potential segmentation artifacts",
        "Look for partial masks, merged profiles, or objects without a clear nuclear appearance.",
    ),
    (
        "small_pale_vs_dark",
        "Small pale versus small dark round nuclei",
        "Compare staining intensity among similarly small round profiles. Do not use a hidden measurement.",
    ),
    (
        "large_dark_vs_pale",
        "Large dark versus large pale nuclei",
        "Large nuclei can be dark or pale. Size alone does not determine the category.",
    ),
    (
        "oval_vs_elongated",
        "Oval versus elongated nuclei",
        "Oval profiles are longer than they are wide, but elongated profiles are distinctly narrow.",
    ),
    (
        "irregular_vs_merged",
        "Irregular nuclei versus merged masks",
        "An irregular outline may still be one nucleus. A merged mask may cover two adjacent profiles.",
    ),
    (
        "partial_vs_small",
        "Partial masks versus genuinely small nuclei",
        "A small complete profile is different from a mask that covers only part of a visible nucleus.",
    ),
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


def _queue_ids(root: Path) -> set[str]:
    ids: set[str] = set()
    folder = root / "results" / "annotations" / "nuclear_morphology"
    for name in ("pilot_random_nuclei.csv", "repeat_blinded_nuclei.csv"):
        path = folder / name
        if path.exists():
            ids.update(pd.read_csv(path).object_id.astype(str))
    return ids


def development_nuclei(root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else Path(root)
    table = educational_pool(load_clustered(root), root=root, exclude_evaluation=True)
    blocked = assign_spatial_blocks(table)
    reserved = set(reserved_evaluation_blocks())
    blocked = blocked[~blocked.spatial_block_id.isin(reserved)].copy()
    excluded = _queue_ids(root)
    if excluded:
        blocked = blocked[~blocked.object_id.astype(str).isin(excluded)].copy()
    return blocked


def _take(table: pd.DataFrame, mask: pd.Series, used: set[str], sort_col: str, ascending: bool, n: int) -> list[dict]:
    cand = table[mask & ~table.object_id.isin(used)].sort_values(sort_col, ascending=ascending)
    rows = []
    for _, row in cand.head(n).iterrows():
        used.add(str(row.object_id))
        rows.append(row.to_dict())
    return rows


def select_guide_examples(table: pd.DataFrame) -> pd.DataFrame:
    used: set[str] = set()
    picks = []
    rules = {
        "small_round_dark": (
            (table.area_um2 <= table.area_um2.quantile(0.20))
            & (table.eccentricity <= 0.70)
            & (table.hematoxylin_od_mean >= table.hematoxylin_od_mean.quantile(0.70)),
            "area_um2",
            True,
        ),
        "large_round_or_oval": (
            (table.area_um2.between(table.area_um2.quantile(0.70), table.area_um2.quantile(0.90)))
            & (table.eccentricity <= 0.80)
            & (~table.touches_boundary.astype(bool)),
            "area_um2",
            False,
        ),
        "elongated_or_spindle": (table.eccentricity >= 0.92, "eccentricity", False),
        "ambiguous": (
            (table.eccentricity.between(0.78, 0.88))
            & (table.circularity.between(0.70, 0.84))
            & (table.area_um2.between(table.area_um2.quantile(0.25), table.area_um2.quantile(0.75))),
            "circularity",
            True,
        ),
        "artifact": (
            ((table.area_um2 <= table.area_um2.quantile(0.10)) & (table.circularity <= table.circularity.quantile(0.30)))
            | ((table.area_um2 >= table.area_um2.quantile(0.95)) & (table.solidity <= 0.90))
            | (table.hematoxylin_od_mean <= table.hematoxylin_od_mean.quantile(0.08)),
            "solidity",
            True,
        ),
        "small_pale_vs_dark": (
            (table.area_um2 <= table.area_um2.quantile(0.25)) & (table.eccentricity <= 0.70),
            "hematoxylin_od_mean",
            True,
        ),
        "large_dark_vs_pale": (
            table.area_um2 >= table.area_um2.quantile(0.75),
            "hematoxylin_od_mean",
            False,
        ),
        "oval_vs_elongated": (table.eccentricity.between(0.72, 0.95), "eccentricity", True),
        "irregular_vs_merged": (
            (table.solidity <= table.solidity.quantile(0.15))
            & (table.area_um2.between(table.area_um2.quantile(0.30), table.area_um2.quantile(0.98))),
            "solidity",
            True,
        ),
        "partial_vs_small": (
            (table.area_um2 <= table.area_um2.quantile(0.15))
            & (table.hematoxylin_od_mean >= table.hematoxylin_od_mean.quantile(0.45)),
            "circularity",
            True,
        ),
    }
    for key, _title, _hint in GUIDE_SECTIONS:
        mask, col, ascending = rules[key]
        n = N_PER_CATEGORY if key != "small_pale_vs_dark" else 4
        for rec in _take(table, mask, used, col, ascending, n):
            rec["guide_key"] = key
            picks.append(rec)
        if key in {"small_pale_vs_dark", "large_dark_vs_pale", "oval_vs_elongated"}:
            extra = _take(table, mask, used, col, not ascending, 2)
            for rec in extra:
                rec["guide_key"] = key
                picks.append(rec)
    return pd.DataFrame(picks)


def _pair_panel(rgb: np.ndarray, overlay: np.ndarray, title: str) -> Image.Image:
    left = Image.fromarray(as_rgb_uint8(rgb))
    right = Image.fromarray(as_rgb_uint8(overlay))
    w, h = left.size
    canvas = Image.new("RGB", (w * 2 + 16, h + 36), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 6), title, fill=(20, 20, 20), font=_font(13))
    canvas.paste(left, (0, 32))
    canvas.paste(right, (w + 16, 32))
    return canvas


def _label_scale(rgb: np.ndarray) -> np.ndarray:
    image = Image.fromarray(as_rgb_uint8(rgb).copy())
    draw = ImageDraw.Draw(image)
    draw.text((8, image.size[1] - 28), "10 µm", fill=(255, 255, 255), font=_font(12))
    return np.array(image)


def write_annotation_guide(root: Path | None = None) -> dict[str, Path]:
    root = project_root() if root is None else Path(root)
    out = guide_dir(root)
    pool = development_nuclei(root)
    examples = select_guide_examples(pool)
    examples.to_csv(out / "annotation_guide_examples.csv", index=False)
    section_images = []
    spec_map = {key: (title, hint) for key, title, hint in GUIDE_SECTIONS}
    for key, title, hint in GUIDE_SECTIONS:
        subset = examples[examples.guide_key == key]
        panels = []
        for i, row in enumerate(subset.itertuples(index=False), start=1):
            series = pd.Series(row._asdict())
            views = nucleus_views(series, crop_um=CROP_UM, show_boundary=True, root=root)
            rgb = _label_scale(views["rgb"])
            overlay = _label_scale(views["overlay"])
            panel = _pair_panel(rgb, overlay, f"Example {i}")
            panel.save(out / f"{key}_{i}_{row.object_id}.png")
            panels.append(panel)
        if not panels:
            continue
        pw, ph = panels[0].size
        cols = min(3, len(panels))
        rows = int(np.ceil(len(panels) / cols))
        header_h = 64
        canvas = Image.new("RGB", (cols * pw + 24, header_h + rows * ph + 16), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        draw.text((8, 8), title, fill=(20, 20, 20), font=_font(20))
        draw.text((8, 34), hint, fill=(40, 40, 40), font=_font(13))
        for i, panel in enumerate(panels):
            r, c = divmod(i, cols)
            canvas.paste(panel, (8 + c * pw, header_h + r * ph))
        canvas.save(out / f"section_{key}.png")
        section_images.append(canvas)
    if not section_images:
        raise RuntimeError("No development nuclei were available for the annotation guide.")
    width = max(im.size[0] for im in section_images)
    intro_h = 90
    height = intro_h + sum(im.size[1] + 12 for im in section_images)
    full = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(full)
    draw.text((12, 10), "Visual annotation guide", fill=(20, 20, 20), font=_font(24))
    draw.text((12, 42), "H&E and Experiment A boundary. Same 28 µm crop and 10 µm scale bar.", fill=(30, 30, 30), font=_font(14))
    draw.text((12, 62), "Development nuclei only. Pilot, repeat, and reserved evaluation objects are excluded.", fill=(30, 30, 30), font=_font(14))
    y = intro_h
    for image in section_images:
        full.paste(image, (0, y))
        y += image.size[1] + 12
    figure = out / "annotation_guide.png"
    full.save(figure)
    preview = full.copy()
    preview.thumbnail((1400, 1800))
    preview.save(out / "annotation_guide_preview.png")
    readme = out / "README.md"
    lines = [
        "# Visual annotation guide",
        "",
        "These examples come from eligible development-block nuclei.",
        "Pilot, repeated-review, and reserved evaluation nuclei were excluded.",
        "Each pair shows original H&E on the left and the Experiment A nuclear boundary on the right.",
        "All crops use the same 28 µm field of view and a labeled 10 µm scale bar.",
        "The captions describe visible appearance. They do not assign biological cell types.",
        "",
        "## How to handle ambiguous cases",
        "",
        "- If two morphology categories both seem plausible, choose Uncertain or ambiguous.",
        "- Record segmentation quality separately from morphology.",
        "- Optional shape, size, staining, and confidence fields can capture details that the primary category leaves out.",
        "- Do not infer a category from hidden measurements or cluster labels.",
        "",
    ]
    for _key, title, hint in GUIDE_SECTIONS:
        lines.append(f"- **{title}.** {hint}")
    readme.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"figure": figure, "examples": out / "annotation_guide_examples.csv", "readme": readme}
