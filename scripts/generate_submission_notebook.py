#!/usr/bin/env python3
"""Generate the Colab submission notebook from permitted aggregate results.

Individual nuclear measurements, images, masks, and annotation records stay
local. This script reads those local files only to compute de-identified
aggregate tables that are embedded in the notebook.
"""

from __future__ import annotations

import json
from pathlib import Path

import nbformat as nbf
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submission" / "Steve_Han_Computational_Pathology_Mini_Thesis.ipynb"
SEEDS = [42, 7, 99, 1, 2, 3, 11, 13, 17, 19]


def ari_matrix() -> tuple[list[list[float]], dict[str, float]]:
    labels = {
        seed: np.load(ROOT / "results" / "resolution_sweep" / "labels" / f"res_0.50_seed_{seed}.npy")
        for seed in SEEDS
    }
    matrix = np.eye(len(SEEDS))
    values = []
    for i, seed_i in enumerate(SEEDS):
        for j, seed_j in enumerate(SEEDS):
            if i < j:
                score = float(adjusted_rand_score(labels[seed_i], labels[seed_j]))
                matrix[i, j] = matrix[j, i] = score
                values.append(score)
    summary = {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "n_pairs": len(values),
    }
    expected = json.loads((ROOT / "results" / "interpretation" / "stability_validation_summary.json").read_text())
    if abs(summary["mean"] - expected["stability"]["mean_ari"]) > 1e-12:
        raise SystemExit("Pairwise ARI matrix does not match the saved ten-seed summary")
    return matrix.round(6).tolist(), summary


def annotation_summary() -> dict:
    ann = pd.read_csv(ROOT / "results" / "annotations" / "nuclear_morphology" / "annotations_current.csv")
    morphology = ann["morphology_annotation"].value_counts().to_dict()
    qc = ann["segmentation_qc"].value_counts().to_dict()
    ambiguous = ann[ann["morphology_annotation"] == "uncertain_or_ambiguous"]
    summary = {
        "n_unique": int(ann["object_id"].nunique()),
        "n_passes": int(ann["review_pass"].nunique()),
        "morphology": {
            "small_round_dark": int(morphology.get("small_round_dark", 0)),
            "large_round_or_oval": int(morphology.get("large_round_or_oval", 0)),
            "elongated_or_spindle": int(morphology.get("elongated_or_spindle", 0)),
            "uncertain_or_ambiguous": int(morphology.get("uncertain_or_ambiguous", 0)),
            "artifact": int(morphology.get("artifact", 0)),
        },
        "qc": {
            "acceptable": int(qc.get("acceptable", 0)),
            "uncertain": int(qc.get("uncertain", 0)),
            "partial_or_undersized": int(qc.get("partial_or_undersized", 0)),
        },
        "ambiguous_acceptable_qc": int((ambiguous["segmentation_qc"] == "acceptable").sum()),
    }
    if summary["n_unique"] != 21:
        raise SystemExit("Unexpected annotation count")
    return summary


def md(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(text.strip() + "\n")


def build_notebook() -> nbf.NotebookNode:
    matrix, ari_summary = ari_matrix()
    annotations = annotation_summary()
    qc = pd.read_csv(ROOT / "results" / "features" / "segmentation_qc_summary.csv")[
        ["roi_id", "n_detected", "n_retained", "tissue_mm2", "nuclei_per_mm2", "median_diameter_um"]
    ]
    roi_features = pd.read_csv(ROOT / "figures" / "07_stability_and_validation" / "tables" / "roi_feature_comparison.csv")
    clusters = pd.read_csv(ROOT / "results" / "clustering" / "cluster_summary_C.csv")
    composition = pd.read_csv(ROOT / "results" / "interpretation" / "experiment_C_roi_composition.csv")
    clustering = json.loads((ROOT / "results" / "clustering" / "clustering_results.json").read_text())
    four = pd.read_csv(ROOT / "figures" / "12_nuclear_vs_whole_cell" / "tables" / "four_experiment_summary.csv")[
        ["experiment", "total_objects", "pooled_median_diameter_um"]
    ]
    fields = pd.read_csv(ROOT / "figures" / "12_nuclear_vs_whole_cell" / "visual_review" / "tables" / "field_level_A_vs_C_summary.csv")[
        ["field_id", "A_object_count", "C_object_count", "A_match_pct_iou_0_50"]
    ]
    rbc = pd.read_csv(ROOT / "figures" / "12_nuclear_vs_whole_cell" / "visual_review" / "tables" / "f3_rbc_like_summary.csv")
    silhouette = float(clustering["experiments"]["C"]["silhouette_pca"])
    n_pcs = int(clustering["experiments"]["C"]["n_pcs"])
    variance_pct = 100.0 * float(np.sum(clustering["experiments"]["C"]["explained_variance_ratio"][:n_pcs]))

    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "pygments_lexer": "ipython3"}

    cells = []
    cells.append(md("""
# Computational Analysis of Nuclear Morphological Heterogeneity in Bladder Tissue Using H&E Histopathology Images

**Steve Han**  
OmicsLogic Applied Computational Pathology Workshop  
December 2026  

GitHub: https://github.com/stevehanstudio/bladder-he-mini-thesis

This notebook is a condensed computational companion to the mini-thesis. It uses permitted aggregate numerical results from a larger local investigation. Original H&E images, nuclear thumbnails, segmentation masks, and individual nuclear measurements are not included.

The source H&E images are confidential unpublished research images from ongoing work in the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.
"""))
    cells.append(md("""
## Contents

1. Project overview
2. Environment and dependencies
3. Dataset and image preprocessing
4. Nuclear segmentation
5. Quantitative feature extraction
6. Exploratory data analysis
7. PCA, UMAP, and Leiden clustering
8. Clustering stability
9. Segmentation input comparison
10. Erythrocyte-like detections
11. Manual annotation pilot
12. Future supervised classification
13. Conclusions
14. References
"""))
    cells.append(md("""
## 1. Project overview

Hematoxylin and eosin (H&E) staining is the routine method for viewing tissue architecture in histopathology. Computational pathology converts those images into quantitative measurements that can be compared across regions. Nuclear size, shape, staining intensity, and chromatin texture are useful because they can be measured from ordinary H&E slides. Manual interpretation is slower and can vary between observers, especially when nuclear profiles overlap or staining is uneven.

This exploratory study asks to what extent nuclear morphology, staining intensity, and texture features from H&E-stained bladder tissue can characterize nuclear heterogeneity, and how sensitive the resulting interpretations are to segmentation strategy and unsupervised clustering stability. The objectives are to document a reproducible measurement workflow, describe heterogeneity in two selected regions, explore unsupervised groups, and test how robust those groups and boundaries are.

The workshop demonstrated supervised classification of tumor cells and tumor-infiltrating lymphocytes. This project uses unsupervised nuclear morphology because independently verified cell-type labels are unavailable for the original bladder tissue. The analysis is not equivalent to supervised cell-type classification.
"""))
    cells.append(md("""
## 2. Environment and dependencies

The default notebook uses standard scientific Python libraries. Optional Cellpose and Mahotas packages are installed only if image analysis is enabled. Random seed 42 is used throughout. Napari, Qt, and the local `he_mini` package are not required.
"""))
    cells.append(code("""
# Environment, seeds, and execution flags.
# Optional image analysis and stability recomputation stay off by default.

import importlib.util
import subprocess
import sys
from io import StringIO
from pathlib import Path

RANDOM_SEED = 42
RUN_IMAGE_ANALYSIS = False
RUN_STABILITY_ANALYSIS = False
FEATURE_TABLE_PATH = None  # optional authorized per-nucleus table
IMAGE_PATH = None          # optional authorized RGB H&E image
USER_MPP_UM = None         # micrometers per pixel for a user-supplied image

def ensure_package(package, import_name=None):
    name = import_name or package
    if importlib.util.find_spec(name) is None:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", package])

for package, import_name in [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("scipy", "scipy"),
    ("scikit-learn", "sklearn"),
    ("scikit-image", "skimage"),
    ("umap-learn", "umap"),
    ("igraph", "igraph"),
    ("leidenalg", "leidenalg"),
]:
    ensure_package(package, import_name)

if RUN_IMAGE_ANALYSIS:
    ensure_package("cellpose")
    ensure_package("mahotas")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

np.random.seed(RANDOM_SEED)
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 11,
})
ROI_COLORS = {"ROI_1": "#0072B2", "ROI_2": "#E69F00"}
INPUT_COLORS = {"A": "#0072B2", "B": "#E69F00", "C": "#CC79A7", "D": "#009E73"}
print("Default mode: aggregate numerical results only.")
print("RUN_IMAGE_ANALYSIS =", RUN_IMAGE_ANALYSIS)
print("RUN_STABILITY_ANALYSIS =", RUN_STABILITY_ANALYSIS)
"""))
    cells.append(md("""
## 3. Dataset and image preprocessing

The primary dataset is one bladder H&E whole-slide image. Diagnosis, grade, and tissue-compartment identities have not been independently confirmed. The slide measures 113,415 × 87,668 pixels at native 40× magnification and 0.263012 µm/pixel. Two regions of interest (ROIs) were cropped at level 0. Each ROI is 4,096 × 4,096 pixels.

The source H&E images are confidential unpublished research images from ongoing work in the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded. Project documentation also keeps ROI images, masks, and per-nucleus feature tables local. This notebook therefore uses aggregate numerical summaries only.

The tables embedded below were generated from local saved results: ROI detection and tissue-area summaries, eligible-nucleus feature medians, Feature Set C clustering summaries, ten-seed Leiden labels, six-field segmentation-input summaries, F3 erythrocyte-like counts, and a de-identified annotation aggregate.

Color deconvolution used `skimage.color.rgb2hed`, which applies the Ruifrok–Johnston stain vectors. The HED output contains hematoxylin, eosin, and DAB channels. Only the hematoxylin and eosin estimates are used here. Estimated hematoxylin optical density is an image-derived stain estimate. It is not DNA-specific fluorescence.
"""))
    cells.append(code(f"""
# Convert pixel dimensions to physical units and load aggregate ROI summaries.

pixel_size_um = 0.263012
slide_width_px = 113415
slide_height_px = 87668
roi_width_px = 4096

slide_width_mm = slide_width_px * pixel_size_um / 1000
slide_height_mm = slide_height_px * pixel_size_um / 1000
roi_width_um = roi_width_px * pixel_size_um
roi_area_mm2 = (roi_width_um / 1000) ** 2

print(f"Slide size: {{slide_width_mm:.2f}} × {{slide_height_mm:.2f}} mm")
print(f"ROI width: {{roi_width_um:.1f}} µm")
print(f"Total ROI area: {{roi_area_mm2:.3f}} mm²")

roi_qc = pd.read_csv(StringIO('''{qc.to_csv(index=False)}'''))
display_cols = [
    "roi_id", "n_detected", "n_retained", "tissue_mm2", "nuclei_per_mm2",
]
print(roi_qc[display_cols].round(3).to_string(index=False))
print()
print("Total ROI area is the full 4096 × 4096 crop.")
print("Tissue area is the measured tissue fraction inside that crop and is the denominator for nuclear density.")
"""))
    cells.append(md("""
## 4. Nuclear segmentation

The reference method is Cellpose-SAM on the original RGB images (Cellpose 4.0.8). Inference used `diameter=50`, `normalize=True`, `flow_threshold=0.4`, `cellprob_threshold=0.0`, and `min_size=15`. The diameter setting is an inference rescaling parameter, not a measured nuclear diameter. Measured median nuclear diameter is about 4.2 µm.

Masks were filtered by tissue membership of the centroid, a minimum area of 100 pixels, and a maximum area of 1% of the ROI. The optional cell below can segment a user-supplied authorized RGB image. It is disabled by default and is a demonstration, not a reanalysis of the original bladder slide.
"""))
    cells.append(code("""
# Optional demonstration: segment a user-supplied authorized H&E image.
# This cell does not load the original bladder images.

if not RUN_IMAGE_ANALYSIS:
    print("Optional image analysis is disabled. Set RUN_IMAGE_ANALYSIS = True to try a user-supplied image.")
else:
    from PIL import Image
    from cellpose import models
    from skimage.segmentation import find_boundaries

    image_path = Path(IMAGE_PATH) if IMAGE_PATH else None
    if image_path is None:
        try:
            from google.colab import files
            uploaded = files.upload()
            if not uploaded:
                raise FileNotFoundError("No image was uploaded.")
            image_path = Path(next(iter(uploaded)))
        except ImportError as exc:
            raise FileNotFoundError("Set IMAGE_PATH to an authorized RGB H&E image.") from exc

    rgb = np.array(Image.open(image_path).convert("RGB"))
    try:
        import torch
        use_gpu = bool(torch.cuda.is_available())
    except ImportError:
        use_gpu = False
    model = models.CellposeModel(gpu=use_gpu)
    masks = model.eval(
        rgb,
        diameter=50,
        channel_axis=-1,
        normalize=True,
        flow_threshold=0.4,
        cellprob_threshold=0.0,
        min_size=15,
    )[0]
    overlay = rgb.copy()
    overlay[find_boundaries(masks, mode="outer")] = [255, 255, 0]
    n_objects = int(masks.max())

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].imshow(rgb)
    axes[0].set_title("User-supplied RGB image")
    axes[1].imshow(overlay)
    axes[1].set_title(f"Demonstration boundaries (n = {n_objects})")
    for ax in axes:
        ax.axis("off")
        if USER_MPP_UM:
            bar_px = 50 / USER_MPP_UM
            ax.plot([20, 20 + bar_px], [rgb.shape[0] - 20, rgb.shape[0] - 20], color="black", lw=3)
            ax.text(20, rgb.shape[0] - 28, "50 µm", color="black")
    plt.tight_layout()
    plt.show()
    if USER_MPP_UM is None:
        print("No scale bar was drawn because USER_MPP_UM was not supplied.")
    print("This is a demonstration on a user-supplied image, not the original bladder analysis.")
"""))
    cells.append(md("""
## 5. Quantitative feature extraction

| Feature | Meaning | Units |
|---|---|---|
| Nuclear area | Mask area after conversion from pixels | µm² |
| Equivalent diameter | Diameter of a circle with the same area | µm |
| Perimeter | Crofton perimeter of the nuclear mask | µm |
| Eccentricity | Elongation of the fitted ellipse | unitless, 0–1 |
| Circularity | Compactness from area and perimeter | unitless |
| Solidity | Area divided by convex-hull area | unitless |
| Aspect ratio | Major axis divided by minor axis | unitless |
| Hematoxylin optical density | Mean deconvolved hematoxylin signal | OD |
| Haralick contrast | Local intensity variation | unitless |
| Haralick entropy | Texture irregularity | unitless |

Equivalent diameter:

$$
d = 2\\sqrt{A/\\pi}
$$

Circularity:

$$
C = 4\\pi A / P^{2}
$$

Haralick features were computed from the hematoxylin channel after shared 32-level quantization. Shared limits were estimated from both ROIs so that texture values could be compared. Texture was treated as invalid when fewer than 16 co-occurrence pairs were available.

The optional feature-extraction example uses the same Crofton perimeter convention as the original analysis. It runs only when `RUN_IMAGE_ANALYSIS` is True.
"""))
    cells.append(code("""
# Optional demonstration feature extraction for a user-supplied image.

if not RUN_IMAGE_ANALYSIS:
    print("Optional feature extraction is disabled.")
elif "masks" not in globals() or "rgb" not in globals():
    print("Run the optional segmentation cell first.")
else:
    from skimage.color import rgb2hed
    from skimage.measure import regionprops, regionprops_table
    import mahotas as mt

    props = pd.DataFrame(
        regionprops_table(
            masks,
            properties=(
                "label", "area", "perimeter_crofton", "eccentricity",
                "solidity", "extent", "major_axis_length", "minor_axis_length",
            ),
        )
    )
    props["equivalent_diameter_px"] = 2.0 * np.sqrt(props["area"] / np.pi)
    props["circularity"] = 4.0 * np.pi * props["area"] / (props["perimeter_crofton"] ** 2)
    props["aspect_ratio"] = props["major_axis_length"] / props["minor_axis_length"].replace(0, np.nan)
    if USER_MPP_UM:
        props["area_um2"] = props["area"] * (USER_MPP_UM ** 2)
        props["equivalent_diameter_um"] = props["equivalent_diameter_px"] * USER_MPP_UM
        print(props[["label", "area_um2", "equivalent_diameter_um", "eccentricity", "circularity"]].head().round(3).to_string(index=False))
    else:
        print("Physical units were not computed because USER_MPP_UM was not supplied.")
        print(props[["label", "area", "equivalent_diameter_px", "eccentricity", "circularity"]].head().round(3).to_string(index=False))

    hed = rgb2hed(rgb)
    hematoxylin = hed[..., 0]
    demo_rows = []
    for region in list(regionprops(masks))[:5]:
        minr, minc, maxr, maxc = region.bbox
        patch = hematoxylin[minr:maxr, minc:maxc]
        local = masks[minr:maxr, minc:maxc] == region.label
        values = patch[local]
        if values.size == 0:
            continue
        lo, hi = np.percentile(values, [1, 99])
        scaled = np.clip((patch - lo) / max(hi - lo, 1e-8), 0, 1)
        quantized = np.round(scaled * 31).astype(np.uint8)
        quantized[~local] = 0
        try:
            haralick = mt.features.haralick(
                quantized, ignore_zeros=True, preserve_haralick_bug=False, return_mean=True, distance=1
            )
            demo_rows.append({"label": int(region.label), "haralick_contrast": float(haralick[1]), "haralick_entropy": float(haralick[8])})
        except Exception:
            demo_rows.append({"label": int(region.label), "haralick_contrast": np.nan, "haralick_entropy": np.nan})
    if demo_rows:
        print(pd.DataFrame(demo_rows).round(3).to_string(index=False))
    print("These demonstration measurements are not part of the original bladder analysis.")
"""))
    cells.append(code(f"""
# Aggregate segmentation and feature summaries for the original bladder ROIs.

roi_features = pd.read_csv(StringIO('''{roi_features.to_csv(index=False)}'''))
eligible = {{"ROI_1": 10573, "ROI_2": 11040}}

summary = pd.DataFrame({{
    "Measure": [
        "Detected objects",
        "Retained profiles",
        "Eligible nuclei",
        "Tissue area (mm²)",
        "Nuclei/mm²",
        "Median diameter (µm)",
        "Median eccentricity",
        "Median contrast",
    ],
    "ROI 1": [
        int(roi_qc.loc[roi_qc.roi_id == "ROI_1", "n_detected"].iloc[0]),
        int(roi_qc.loc[roi_qc.roi_id == "ROI_1", "n_retained"].iloc[0]),
        eligible["ROI_1"],
        float(roi_qc.loc[roi_qc.roi_id == "ROI_1", "tissue_mm2"].iloc[0]),
        float(roi_qc.loc[roi_qc.roi_id == "ROI_1", "nuclei_per_mm2"].iloc[0]),
        float(roi_features.loc[roi_features.feature == "equivalent_diameter_um", "ROI_1_median"].iloc[0]),
        float(roi_features.loc[roi_features.feature == "eccentricity", "ROI_1_median"].iloc[0]),
        float(roi_features.loc[roi_features.feature == "haralick_contrast", "ROI_1_median"].iloc[0]),
    ],
    "ROI 2": [
        int(roi_qc.loc[roi_qc.roi_id == "ROI_2", "n_detected"].iloc[0]),
        int(roi_qc.loc[roi_qc.roi_id == "ROI_2", "n_retained"].iloc[0]),
        eligible["ROI_2"],
        float(roi_qc.loc[roi_qc.roi_id == "ROI_2", "tissue_mm2"].iloc[0]),
        float(roi_qc.loc[roi_qc.roi_id == "ROI_2", "nuclei_per_mm2"].iloc[0]),
        float(roi_features.loc[roi_features.feature == "equivalent_diameter_um", "ROI_2_median"].iloc[0]),
        float(roi_features.loc[roi_features.feature == "eccentricity", "ROI_2_median"].iloc[0]),
        float(roi_features.loc[roi_features.feature == "haralick_contrast", "ROI_2_median"].iloc[0]),
    ],
}})
def format_summary_value(measure, value):
    if measure in {{"Detected objects", "Retained profiles", "Eligible nuclei", "Nuclei/mm²"}}:
        return f"{{int(round(value)):,}}"
    if measure == "Tissue area (mm²)":
        return f"{{value:.3f}}"
    if measure in {{"Median diameter (µm)", "Median contrast"}}:
        return f"{{value:.2f}}"
    return f"{{value:.3f}}"

summary_display = summary.copy()
summary_display["ROI 1"] = [format_summary_value(m, v) for m, v in zip(summary["Measure"], summary["ROI 1"])]
summary_display["ROI 2"] = [format_summary_value(m, v) for m, v in zip(summary["Measure"], summary["ROI 2"])]
print(summary_display.to_string(index=False))

total_retained = int(roi_qc["n_retained"].sum())
total_eligible = eligible["ROI_1"] + eligible["ROI_2"]
diam_diff = summary.loc[summary.Measure == "Median diameter (µm)", "ROI 2"].iloc[0] - summary.loc[summary.Measure == "Median diameter (µm)", "ROI 1"].iloc[0]
contrast_roi1 = summary.loc[summary.Measure == "Median contrast", "ROI 1"].iloc[0]
contrast_roi2 = summary.loc[summary.Measure == "Median contrast", "ROI 2"].iloc[0]
contrast_pct = 100.0 * (contrast_roi1 - contrast_roi2) / contrast_roi2

print()
print(f"Total retained nuclear profiles: {{total_retained:,}}")
print(f"Total eligible nuclei: {{total_eligible:,}}")
print(f"ROI 2 − ROI 1 median diameter: {{diam_diff:.3f}} µm")
print(f"ROI 1 median contrast is {{contrast_pct:.1f}}% higher than ROI 2")
"""))
    cells.append(md("""
The two ROIs have similar median nuclear diameters, but ROI 1 nuclei are more elongated and have higher median Haralick contrast. Density uses retained nuclei and measured tissue area, not the full square crop.
"""))
    cells.append(md("""
## 6. Exploratory data analysis

Individual nuclear measurements stay local, so the default notebook does not reconstruct histograms from summary statistics. The plots below use verified medians and interquartile ranges. They show the same pattern as the original per-nucleus analysis: similar size, different elongation and texture.
"""))
    cells.append(code("""
# Honest aggregate comparison plots from saved ROI medians and IQRs.

plot_features = [
    ("equivalent_diameter_um", "Median equivalent diameter (µm)"),
    ("eccentricity", "Median eccentricity"),
    ("hematoxylin_od_mean", "Median hematoxylin OD"),
    ("haralick_contrast", "Median Haralick contrast"),
    ("haralick_entropy", "Median Haralick entropy"),
]
fig, axes = plt.subplots(1, 5, figsize=(14, 3.6))
for ax, (feature, title) in zip(axes, plot_features):
    row = roi_features.loc[roi_features.feature == feature].iloc[0]
    x = np.arange(2)
    medians = [row.ROI_1_median, row.ROI_2_median]
    yerr = np.array([
        [row.ROI_1_median - row.ROI_1_q25, row.ROI_2_median - row.ROI_2_q25],
        [row.ROI_1_q75 - row.ROI_1_median, row.ROI_2_q75 - row.ROI_2_median],
    ])
    ax.bar(x, medians, color=[ROI_COLORS["ROI_1"], ROI_COLORS["ROI_2"]], width=0.7)
    ax.errorbar(x, medians, yerr=yerr, fmt="none", ecolor="black", capsize=4)
    ax.set_xticks(x, ["ROI 1", "ROI 2"])
    ax.set_title(title, fontsize=10)
fig.suptitle("ROI comparison of eligible-nucleus medians and IQRs", y=1.05)
plt.tight_layout()
plt.show()

corr_features = [
    "equivalent_diameter_um", "eccentricity", "circularity",
    "hematoxylin_od_mean", "haralick_contrast", "haralick_entropy",
]
effect = roi_features.set_index("feature").loc[corr_features, ["cliffs_delta_roi1_vs_roi2"]]
effect.index = ["Diameter", "Eccentricity", "Circularity", "Hematoxylin OD", "Contrast", "Entropy"]
fig, ax = plt.subplots(figsize=(6.2, 3.4))
colors = ["#0072B2" if v >= 0 else "#E69F00" for v in effect.iloc[:, 0]]
ax.barh(effect.index, effect.iloc[:, 0], color=colors)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Cliff's delta, ROI 1 versus ROI 2")
ax.set_title("Descriptive ROI effect sizes")
plt.tight_layout()
plt.show()
"""))
    cells.append(md("""
Median diameter is nearly identical in the two ROIs. Eccentricity and Haralick contrast differ more clearly: ROI 1 nuclei tend to be more elongated and have higher texture contrast. These are descriptive differences between two selected regions, not evidence of different cell types.
"""))
    cells.append(md("""
## 7. PCA, UMAP, and Leiden clustering

Clustering used Feature Set C: morphology, stain intensity, and five Haralick features. Area, aspect ratio, and Haralick contrast were log1p-transformed, then all features were standardized. PCA retained the smallest number of components explaining at least 90% of variance. A 15-nearest-neighbor graph was built in PCA space. Leiden clustering used resolution 0.50 and seed 42. UMAP was used only for visualization and was not the clustering space.

Per-nucleus features and UMAP coordinates stay local, so the default notebook does not recompute or invent those embeddings. The reusable workflow below can be run later if an authorized feature table is supplied. The plots that follow use saved aggregate clustering results.
"""))
    cells.append(code(f"""
# Saved Feature Set C results, plus reusable clustering code for an authorized table.

FEATURES_C = {json.dumps(clustering["experiments"]["C"]["features"])}
LOG1P_FEATURES = ["area_um2", "aspect_ratio", "haralick_contrast"]
PCA_VARIANCE = np.array({json.dumps(clustering["experiments"]["C"]["explained_variance_ratio"])})
cluster_summary = pd.read_csv(StringIO('''{clusters.to_csv(index=False)}'''))
composition = pd.read_csv(StringIO('''{composition.to_csv(index=False)}'''))

print("Feature Set C features:")
print(", ".join(FEATURES_C))
print(f"Eligible nuclei: {{int(cluster_summary['n'].sum()):,}}")
print(f"Retained PCs: {n_pcs}")
print(f"Cumulative variance, {n_pcs} PCs: {variance_pct:.1f}%")
print(f"Leiden clusters: {{cluster_summary.shape[0]}}")
print(f"Saved PCA-space silhouette score: {silhouette:.3f}")

def eligible_mask(df):
    ok = ~df["touches_boundary"].astype(bool)
    ok &= df["area_um2"].notna() & (df["area_um2"] > 0)
    ok &= df["equivalent_diameter_um"].notna()
    if "haralick_valid" in df.columns:
        ok &= df["haralick_valid"].astype(bool)
    return ok

def run_feature_set_c(df):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    from sklearn.neighbors import NearestNeighbors
    import igraph as ig
    import leidenalg
    import umap

    df = df.loc[eligible_mask(df)].copy()
    work = df[FEATURES_C].copy()
    for col in LOG1P_FEATURES:
        work[col] = np.log1p(work[col].clip(lower=0))
    scaled = StandardScaler().fit_transform(work.to_numpy(dtype=float))
    pca = PCA(random_state=RANDOM_SEED).fit(scaled)
    n_pcs = int(np.searchsorted(np.cumsum(pca.explained_variance_ratio_), 0.90) + 1)
    embedding = pca.transform(scaled)[:, :n_pcs]
    nn = NearestNeighbors(n_neighbors=15, metric="euclidean").fit(embedding)
    neighbors = nn.kneighbors(return_distance=False)
    edges = sorted({{
        (min(i, int(j)), max(i, int(j)))
        for i, nbrs in enumerate(neighbors)
        for j in nbrs if i != j
    }})
    graph = ig.Graph(n=embedding.shape[0], edges=edges, directed=False)
    labels = np.asarray(
        leidenalg.find_partition(
            graph,
            leidenalg.RBConfigurationVertexPartition,
            resolution_parameter=0.50,
            seed=RANDOM_SEED,
        ).membership
    )
    umap_xy = umap.UMAP(
        n_neighbors=15, min_dist=0.3, metric="euclidean", random_state=RANDOM_SEED
    ).fit_transform(embedding)
    return embedding, labels, umap_xy, pca

if FEATURE_TABLE_PATH:
    feature_df = pd.read_csv(Path(FEATURE_TABLE_PATH))
    embedding, labels, umap_xy, pca = run_feature_set_c(feature_df)
    print("Recomputed clusters:", len(np.unique(labels)))
    print("If these labels differ from the saved baseline, keep the original verified results.")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    axes[0].scatter(umap_xy[:, 0], umap_xy[:, 1], c=labels, s=4, cmap="tab10", linewidths=0)
    axes[0].set_title("Recomputed UMAP by Leiden cluster")
    if "roi_id" in feature_df.columns:
        eligible_df = feature_df.loc[eligible_mask(feature_df)]
        roi_codes = eligible_df["roi_id"].map({{"ROI_1": 0, "ROI_2": 1}}).to_numpy()
        axes[1].scatter(umap_xy[:, 0], umap_xy[:, 1], c=roi_codes, s=4, cmap="coolwarm", linewidths=0)
        axes[1].set_title("Recomputed UMAP by ROI")
    else:
        axes[1].axis("off")
    for ax in axes:
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
    plt.tight_layout()
    plt.show()
else:
    print("No authorized per-nucleus feature table was supplied.")
    print("UMAP coordinates are not reconstructed from aggregate statistics.")

fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.0))
axes[0].plot(np.arange(1, len(PCA_VARIANCE) + 1), np.cumsum(PCA_VARIANCE), marker="o")
axes[0].axhline(0.90, color="gray", ls="--", lw=1)
axes[0].set_xlabel("Principal components")
axes[0].set_ylabel("Cumulative explained variance")
axes[0].set_title("Feature Set C PCA")

x = np.arange(len(composition))
axes[1].bar(x - 0.18, composition.roi1_pct, width=0.36, color=ROI_COLORS["ROI_1"], label="ROI 1")
axes[1].bar(x + 0.18, composition.roi2_pct, width=0.36, color=ROI_COLORS["ROI_2"], label="ROI 2")
axes[1].set_xticks(x, composition.cluster.astype(int))
axes[1].set_xlabel("Leiden cluster")
axes[1].set_ylabel("Percent of eligible nuclei")
axes[1].set_title("Cluster composition by ROI")
axes[1].legend(frameon=False)

heat_cols = [
    "median_diameter_um", "median_eccentricity", "median_circularity",
    "median_hematoxylin_od", "median_haralick_contrast", "median_haralick_entropy",
]
heat = cluster_summary.set_index("cluster")[heat_cols]
heat = (heat - heat.mean()) / heat.std(ddof=0)
heat.columns = ["Diameter", "Eccentricity", "Circularity", "Hematoxylin OD", "Contrast", "Entropy"]
sns.heatmap(heat.T, cmap="vlag", center=0, ax=axes[2], cbar_kws={{"label": "Cluster median z-score"}})
axes[2].set_title("Cluster feature medians")
axes[2].set_xlabel("Leiden cluster")
axes[2].tick_params(axis="y", labelsize=8)
plt.tight_layout()
plt.show()
"""))
    cells.append(md("""
Feature Set C retained 7 principal components and 92.3% of variance, then produced 7 Leiden groups. The saved silhouette score is about 0.086, which indicates weak separation. Cluster 1 is more common in ROI 1 and has higher median eccentricity. Cluster 4 contains larger, paler profiles. These are exploratory morphological groups, not validated cell types.
"""))
    cells.append(md("""
## 8. Clustering stability

Unsupervised labels can change when Leiden is restarted, even if the neighborhood graph is unchanged. The adjusted Rand index (ARI) compares two partitions of the same nuclei. Values near 1 mean the partitions agree; values near 0 mean agreement is close to chance.

The principal stability result is the ten-seed fixed-graph analysis for Feature Set C. Seeds were 42, 7, 99, 1, 2, 3, 11, 13, 17, and 19. The earlier three-seed ARI of 0.459 is not the principal result. Graph reconstruction matched the saved checksum, so the observed variation comes from Leiden community assignment rather than from rebuilding the graph.
"""))
    cells.append(code(f"""
# Pairwise ARI from the saved ten-seed Feature Set C labels.
# Only the aggregate 10 × 10 matrix is embedded here.

seeds = {SEEDS}
ari = np.array({json.dumps(matrix)})
off_diag = ari[np.triu_indices(len(seeds), k=1)]
print(f"Seeds: {{len(seeds)}}")
print(f"Pairwise comparisons: {{len(off_diag)}}")
print(f"Mean ARI: {{off_diag.mean():.3f}}")
print(f"Median ARI: {{np.median(off_diag):.3f}}")
print(f"Minimum ARI: {{off_diag.min():.3f}}")
print(f"Maximum ARI: {{off_diag.max():.3f}}")

fig, ax = plt.subplots(figsize=(6.2, 5.2))
sns.heatmap(
    pd.DataFrame(ari, index=seeds, columns=seeds),
    vmin=0, vmax=1, cmap="viridis", annot=True, fmt=".2f", ax=ax,
    cbar_kws={{"label": "Adjusted Rand index"}},
)
ax.set_title("Feature Set C Leiden ARI, fixed neighborhood graph")
ax.set_xlabel("Seed")
ax.set_ylabel("Seed")
plt.tight_layout()
plt.show()

if RUN_STABILITY_ANALYSIS and FEATURE_TABLE_PATH:
    from sklearn.metrics import adjusted_rand_score
    feature_df = pd.read_csv(Path(FEATURE_TABLE_PATH))
    embedding, _, _, _ = run_feature_set_c(feature_df)
    from sklearn.neighbors import NearestNeighbors
    import igraph as ig
    import leidenalg
    nn = NearestNeighbors(n_neighbors=15, metric="euclidean").fit(embedding)
    neighbors = nn.kneighbors(return_distance=False)
    edges = sorted({{
        (min(i, int(j)), max(i, int(j)))
        for i, nbrs in enumerate(neighbors)
        for j in nbrs if i != j
    }})
    graph = ig.Graph(n=embedding.shape[0], edges=edges, directed=False)
    recomputed = []
    labels_by_seed = []
    for seed in seeds:
        labels_by_seed.append(np.asarray(
            leidenalg.find_partition(
                graph, leidenalg.RBConfigurationVertexPartition,
                resolution_parameter=0.50, seed=seed,
            ).membership
        ))
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            recomputed.append(adjusted_rand_score(labels_by_seed[i], labels_by_seed[j]))
    print(f"Recomputed mean ARI: {{np.mean(recomputed):.3f}}")
    print("If this differs from 0.431, retain the original verified ten-seed result.")
else:
    print("Stability recomputation is disabled. The heatmap uses the saved ten-seed aggregate matrix.")
"""))
    cells.append(md("""
Mean pairwise ARI is 0.431, with a range from 0.289 to 0.565. The neighborhood graph can be rebuilt reproducibly, but Leiden community assignment still changes with the random seed. Cluster identities should therefore be treated as exploratory.
"""))
    cells.append(md("""
## 9. Segmentation input comparison

Notebook 12 compared four Cellpose-SAM inputs on six fields. These labels are segmentation configurations, not the clustering feature sets:

- A: original RGB H&E
- B: [H, H, H]
- C: [H, E, 0]
- D: [H, 0, 0]

Intersection over union (IoU) is

$$
\\mathrm{{IoU}} = \\frac{{|A \\cap B|}}{{|A \\cup B|}}
$$

Objects were matched one-to-one, and match rates were reported at IoU thresholds 0.30, 0.50, and 0.70.
"""))
    cells.append(code(f"""
# Six-field segmentation-input comparison from saved pooled summaries.

four = pd.read_csv(StringIO('''{four.to_csv(index=False)}'''))
fields = pd.read_csv(StringIO('''{fields.to_csv(index=False)}'''))
print(four[["experiment", "total_objects", "pooled_median_diameter_um"]].round(3).to_string(index=False))

a_count = int(four.loc[four.experiment == "A", "total_objects"].iloc[0])
c_count = int(four.loc[four.experiment == "C", "total_objects"].iloc[0])
a_diam = float(four.loc[four.experiment == "A", "pooled_median_diameter_um"].iloc[0])
c_diam = float(four.loc[four.experiment == "C", "pooled_median_diameter_um"].iloc[0])
print(f"C versus A object-count change: {{100 * (c_count - a_count) / a_count:.1f}}%")
print(f"C versus A pooled median-diameter change: {{100 * (c_diam - a_diam) / a_diam:.1f}}%")

fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
axes[0].bar(four.experiment, four.total_objects, color=[INPUT_COLORS[x] for x in four.experiment])
axes[0].set_ylabel("Object count")
axes[0].set_xlabel("Segmentation input")
axes[0].set_title("Objects across six fields")
axes[1].bar(four.experiment, four.pooled_median_diameter_um, color=[INPUT_COLORS[x] for x in four.experiment])
axes[1].set_ylabel("Pooled median equivalent diameter (µm)")
axes[1].set_xlabel("Segmentation input")
axes[1].set_title("Pooled median diameter")
plt.tight_layout()
plt.show()

print("A versus C match rates at IoU ≥ 0.50:")
for field_id in ["F1", "F5", "F6"]:
    row = fields.loc[fields.field_id == field_id].iloc[0]
    print(f"  {{field_id}}: {{row.A_match_pct_iou_0_50:.1f}}%  (A {{int(row.A_object_count)}}, C {{int(row.C_object_count)}})")
"""))
    cells.append(md("""
Input C detected more objects and produced larger masks. Differences in pooled medians can reflect both boundary expansion of matched objects and detection of additional objects. Input A was retained as the reference nuclear method because its masks more closely followed dark nuclear interiors. Input C is an expanded segmentation input, not validated whole-cell segmentation.
"""))
    cells.append(md("""
## 10. Erythrocyte-like detections

Field F3 was used as a segmentation quality-control example. Potential erythrocyte-like objects were flagged when mean RGB values satisfied all of the following:

- mean R > 140
- mean R > mean G + 15
- mean R > mean B + 15
- mean B > 80

These are heuristic color flags. They are not validated false-positive rates. No objects were removed on this basis.
"""))
    cells.append(code(f"""
# F3 erythrocyte-like flag counts and percentages.

rbc = pd.read_csv(StringIO('''{rbc.to_csv(index=False)}'''))
rbc["flag_pct"] = 100.0 * rbc["RBC-like candidates"] / rbc["Total detected objects"]
print(rbc[["Experiment", "Total detected objects", "RBC-like candidates", "flag_pct"]].round(1).to_string(index=False))

fig, ax = plt.subplots(figsize=(6.2, 3.6))
ax.bar(rbc["Experiment"], rbc["flag_pct"], color=[INPUT_COLORS[x] for x in rbc["Experiment"]])
ax.set_ylabel("Heuristic RBC-like flags (%)")
ax.set_xlabel("Segmentation input")
ax.set_title("F3 erythrocyte-like flags")
ax.set_ylim(0, 100)
plt.tight_layout()
plt.show()
"""))
    cells.append(md("""
RGB input A detected 83 objects and flagged none of them. Inputs B, C, and D flagged about three-quarters of their detections. Estimated hematoxylin images retained erythrocyte-like structures. Input D contained no eosin channel, so removing eosin alone did not eliminate these detections. The precise cause remains uncertain.
"""))
    cells.append(md("""
## 11. Manual annotation pilot

The current pilot contains 21 unique annotated nuclear profiles from one ROI and one review pass. The original annotation file is not included. The summary below was generated from that file and contains only aggregate counts. The pilot used a single reviewer with AI-assisted calibration. These labels are not independent expert pathology ground truth.
"""))
    cells.append(code(f"""
# De-identified aggregate annotation summary.

annotation = {json.dumps(annotations)}
morph = pd.Series(annotation["morphology"], name="count")
qc = pd.Series(annotation["qc"], name="count")
ambiguous_pct = 100.0 * annotation["morphology"]["uncertain_or_ambiguous"] / annotation["n_unique"]
print(f"Unique annotated profiles: {{annotation['n_unique']}}")
print(f"Ambiguous classifications: {{ambiguous_pct:.1f}}%")
print(
    "Ambiguous profiles with acceptable segmentation QC: "
    f"{{annotation['ambiguous_acceptable_qc']}} of {{annotation['morphology']['uncertain_or_ambiguous']}}"
)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].barh(
    ["Small round dark", "Large round or oval", "Elongated or spindle", "Uncertain or ambiguous", "Artifact"],
    [
        morph["small_round_dark"], morph["large_round_or_oval"], morph["elongated_or_spindle"],
        morph["uncertain_or_ambiguous"], morph["artifact"],
    ],
    color="#0072B2",
)
axes[0].set_xlabel("Count")
axes[0].set_title("Primary morphology labels")
axes[1].bar(["Acceptable", "Uncertain", "Partial"], [qc["acceptable"], qc["uncertain"], qc["partial_or_undersized"]], color="#009E73")
axes[1].set_ylabel("Count")
axes[1].set_title("Segmentation QC")
plt.tight_layout()
plt.show()
"""))
    cells.append(md("""
Seven of 21 profiles were labeled uncertain or ambiguous, and five of those seven had acceptable segmentation QC. Combined primary labels therefore mix morphology, size, and staining in a way that is often hard to apply. Independent shape, size, and staining attributes may be more reliable for later annotation.
"""))
    cells.append(md("""
## 12. Future supervised classification

A later Random Forest workflow would require expanded independent annotations, separate morphology classes, independent segmentation QC, and spatially separated training and evaluation blocks. The classifier could then be compared with simple feature-based baselines using a confusion matrix, balanced accuracy, macro F1 score, and feature importance.

No classifier was trained on the existing 21 labels. No hypothetical accuracy, feature importance, or confusion matrix is reported here.
"""))
    cells.append(md("""
## 13. Conclusions

1. RGB Cellpose-SAM segmentation retained 21,679 nuclear profiles across two bladder tissue ROIs.
2. Nuclear texture and elongation differed between regions despite similar median nuclear diameter.
3. Leiden clustering identified seven exploratory morphological groups with sensitivity to random initialization.
4. Alternative segmentation inputs substantially changed object counts and mask sizes.
5. Erythrocyte-like detections and annotation ambiguity show why quality control is necessary.

Limitations include a single slide, two selected ROIs, no independent pathology ground truth, segmentation uncertainty, a small annotation sample, and no validated biological classification. Future work can compare H&E-derived nuclear morphology with CellDIVE spatial proteomics at the regional level, recognizing that adjacent sections may not contain identical cells.
"""))
    cells.append(md("""
## 14. References

1. Bera, K., Schalper, K. A., Rimm, D. L., Velcheti, V. & Madabhushi, A. Artificial intelligence in digital pathology — new tools for diagnosis and precision oncology. *Nature Reviews Clinical Oncology* 16, 703–715 (2019). https://doi.org/10.1038/s41571-019-0252-y
2. Ruifrok, A. C. & Johnston, D. A. Quantification of histochemical staining by color deconvolution. *Analytical and Quantitative Cytology and Histology* 23, 291–299 (2001).
3. Haralick, R. M., Shanmugam, K. & Dinstein, I. Textural features for image classification. *IEEE Transactions on Systems, Man, and Cybernetics* SMC-3, 610–621 (1973). https://doi.org/10.1109/TSMC.1973.4309314
4. Jolliffe, I. T. *Principal Component Analysis*, 2nd edition. Springer (2002). https://doi.org/10.1007/b98835
5. McInnes, L., Healy, J. & Melville, J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018). https://doi.org/10.48550/arXiv.1802.03426
6. Traag, V. A., Waltman, L. & van Eck, N. J. From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports* 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z
7. Hubert, L. & Arabie, P. Comparing partitions. *Journal of Classification* 2, 193–218 (1985). https://doi.org/10.1007/BF01908075
8. Rousseeuw, P. J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics* 20, 53–65 (1987). https://doi.org/10.1016/0377-0427(87)90125-7
9. van der Walt, S. et al. scikit-image: image processing in Python. *PeerJ* 2, e453 (2014). https://doi.org/10.7717/peerj.453
10. Coelho, L. P. Mahotas: Open source software for scriptable computer vision. *Journal of Open Research Software* 1, e3 (2013). https://doi.org/10.5334/jors.ac
11. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods* 18, 100–106 (2021). https://doi.org/10.1038/s41592-020-01018-x
12. Pachitariu, M., Rariden, M. & Stringer, C. Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv* (2025). https://doi.org/10.1101/2025.04.28.651001
"""))

    nb.cells = cells
    return nb


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    notebook = build_notebook()
    nbf.write(notebook, OUT)
    print(f"Wrote {OUT}")
    print(f"Cells: {len(notebook.cells)}")


if __name__ == "__main__":
    main()
