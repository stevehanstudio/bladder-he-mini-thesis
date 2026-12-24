#!/usr/bin/env python3
"""Write educational notebooks 04 and 05. Numerical tables are loaded at runtime."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


def write(path: Path, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    nbf.write(nb, path)
    print("wrote", path)


NOTEBOOK_04 = [
    md("""
# 4. Nuclear feature extraction

This notebook explains how a filtered Cellpose mask becomes a table of nuclear measurements. The production functions live in `src/he_mini/`. The current feature matrix uses shared Haralick quantization across both ROIs.

The H&E images and overlays shown here are confidential unpublished research images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

The masks represent **nuclear profiles**, not complete cell boundaries. Cytoplasm, membrane shape, and extracellular matrix are outside the measured region.

See also: [03_nuclear_segmentation.ipynb](03_nuclear_segmentation.ipynb), [glossary](../docs/glossary.md), [references](../docs/references.md).
"""),
    md("""
## 4.1 Research question

Which nuclear measurements can be computed reproducibly from the native 40x H&E images, and what do those measurements actually describe?
"""),
    md("""
## 4.2 Setup
"""),
    code("""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from PIL import Image
from skimage.measure import regionprops, perimeter_crofton

NOTEBOOK_DIR = Path.cwd()
ROOT = NOTEBOOK_DIR.parent if NOTEBOOK_DIR.name == "notebooks" else NOTEBOOK_DIR
sys.path.insert(0, str(ROOT / "src"))
from he_mini.stains import separate_stains
from he_mini.texture import HARALICK_NAMES, quantize_channel, haralick_for_mask, glcm_horizontal, count_valid_pairs
from he_mini.morphology import circularity, equivalent_diameter_um
from he_mini.display_names import display_name

SHOW_INTERACTIVE_VIEWER = False
ROI_ID = "ROI_1"
LABEL_ID = 5607
plt.rcParams["figure.dpi"] = 90
"""),
    md("""
## 4.3 Nuclear morphology versus whole-cell morphology

A two-dimensional tissue section intersects a three-dimensional nucleus. The same nucleus can look smaller if the section passes near its edge, and larger if the section passes near its equator. Apparent size is therefore not identical to the true nuclear volume.

Partial segmentation can also shrink the measured profile. The pooled median equivalent diameter is about 4.19 µm. That value should be interpreted cautiously until segmentation quality is reviewed by a pathologist.

### Area

Area counts mask pixels and converts them with the pixel size:

\\[
A = N_{\\text{pixels}} \\times (0.263012\\,\\mu m)^2
\\]

A high value means a large segmented profile. A low value can mean a genuinely small nucleus, an off-equatorial section, or an under-segmented object.

### Equivalent diameter

\\[
d = 2\\sqrt{A/\\pi}
\\]

This is the diameter of a circle with the same area. It is useful for comparing sizes, but it hides elongation.

### Perimeter

Perimeter is the length of the mask boundary. The pipeline uses the Crofton perimeter. Noisy or jagged masks increase perimeter even when area is unchanged.

### Circularity

\\[
C = 4\\pi A / P^2
\\]

A circle has circularity 1. Lower values indicate elongation or an irregular boundary. Segmentation noise lowers circularity.

### Eccentricity and aspect ratio

Eccentricity comes from an ellipse fitted to the mask. Zero is circular; values approaching 1 are elongated. Aspect ratio is the major axis divided by the minor axis. Both measurements can rise if two neighboring nuclei are merged.

### Solidity

Solidity is mask area divided by convex-hull area. Values near 1 indicate a compact, convex profile. Indentations or incomplete masks lower solidity.

### Intensity and optical density

Mean grayscale intensity and its standard deviation describe brightness inside the mask. Hematoxylin and eosin optical density (OD) come from Ruifrok-Johnston color deconvolution. Higher hematoxylin OD usually means darker nuclear staining. These are staining measurements, not molecular concentrations.

Segmentation quality affects every feature. A mask that includes neighboring pixels, background, or only part of the nucleus will change size, shape, staining, and texture together.
"""),
    md("""
## 4.4 Single-nucleus walkthrough

A small round dark candidate is used as the default example. Change `ROI_ID` and `LABEL_ID` to inspect another nucleus.
"""),
    code("""
rgb = np.array(Image.open(ROOT / "rois/native_40x" / f"{ROI_ID}_40x.png").convert("RGB"))
masks = np.load(ROOT / "results/segmentation" / f"{ROI_ID}_filtered_masks.npy")
region = next(r for r in regionprops(masks) if r.label == LABEL_ID)
minr, minc, maxr, maxc = region.bbox
binary = masks[minr:maxr, minc:maxc] == LABEL_ID
patch = rgb[minr:maxr, minc:maxc]
stains = separate_stains(rgb)
mpp = 0.263012
area_px = int(binary.sum())
area_um2 = area_px * mpp ** 2
diam = float(equivalent_diameter_um(area_um2))
perim = float(perimeter_crofton(binary, directions=4))
circ = float(circularity(area_px, perim))
print({"area_px": area_px, "area_um2": area_um2, "diameter_um": diam, "perimeter_px": perim, "circularity": circ, "eccentricity": region.eccentricity, "solidity": region.solidity})

fig, axes = plt.subplots(1, 3, figsize=(8, 2.8))
axes[0].imshow(patch); axes[0].set_title("H&E patch")
axes[1].imshow(binary, cmap="gray"); axes[1].set_title("Binary mask")
axes[2].imshow(patch); axes[2].contour(binary, colors="yellow", linewidths=0.8); axes[2].set_title("Boundary")
for ax in axes:
    ax.axis("off")
plt.show()
"""),
    code("""
limits = json.loads((ROOT / "results/features/v2_shared_quantization/quantization_limits.json").read_text())
q = quantize_channel(stains["hematoxylin_od"], n_levels=32, vmin=limits["vmin"], vmax=limits["vmax"])
pairs = count_valid_pairs(masks, LABEL_ID, q, bbox=region.bbox)
feats = haralick_for_mask(q, masks, LABEL_ID)
print("shared limits", limits["vmin"], limits["vmax"])
print("pairs", pairs)
display(pd.Series({display_name(k): feats[k] for k in HARALICK_NAMES}, name="Haralick").to_frame())

table = pd.read_csv(ROOT / "results/features/v2_shared_quantization/all_features.csv")
row = table[(table.roi_id == ROI_ID) & (table.label == LABEL_ID)].iloc[0]
print("pipeline diameter", row.equivalent_diameter_um, "walkthrough", diam)
print("pipeline entropy", row.haralick_entropy, "walkthrough", feats["haralick_entropy"])
print("eligible nuclei median diameter", pd.read_csv(ROOT / "results/clustering/eligible_with_clusters.csv").equivalent_diameter_um.median())
"""),
    md("""
## 4.5 What image texture means

Texture describes how intensity is arranged, not only the average intensity. Two nuclei can have the same mean hematoxylin OD and still differ if one is uniformly stained and the other contains coarse clumps.

A gray-level co-occurrence matrix (GLCM) counts neighboring quantized gray-level pairs. At native 40x, distance 1 corresponds to 0.263 µm. The implementation counts four undirected orientations: 0°, 45°, 90°, and 135°.

Quantization reduces the continuous OD image to 32 levels. Shared `vmin` and `vmax` are required so that the same OD value receives the same gray level in both ROIs. The nuclear mask restricts pairs to pixels inside one segmented profile. A pair is valid only when both pixels belong to that nucleus. Tiny nuclei have few valid pairs, so their texture estimates are less reliable.

Mahotas 1.4.18 returns 13 features. `ignore_zeros=True` treats 0 as background. `preserve_haralick_bug=False` uses the corrected sum-variance definition. The 14th Haralick feature, maximal correlation coefficient, is not computed.
"""),
    md("""
## 4.6 GLCM example

For a normalized GLCM \\(P_{ij}\\):

- Contrast: \\(\\sum_{ij}(i-j)^2 P_{ij}\\)
- Angular second moment: \\(\\sum_{ij} P_{ij}^2\\)
- Entropy: \\(-\\sum_{ij} P_{ij}\\log P_{ij}\\)
- Inverse difference moment: \\(\\sum_{ij} P_{ij}/(1+(i-j)^2)\\)
"""),
    code("""
toy = np.array([
    [1, 1, 2, 2],
    [1, 2, 2, 3],
    [0, 2, 3, 3],
    [0, 0, 3, 1],
])
raw = glcm_horizontal(toy, n_levels=3, ignore_zeros=True)
sym = raw + raw.T
prob = sym / sym.sum()
ii, jj = np.indices(prob.shape)
contrast = float(((ii - jj) ** 2 * prob).sum())
asm = float((prob ** 2).sum())
nz = prob[prob > 0]
entropy = float(-(nz * np.log(nz)).sum())
idm = float((prob / (1 + (ii - jj) ** 2)).sum())
print(toy)
print("raw horizontal GLCM")
print(raw)
print({"contrast": contrast, "ASM": asm, "entropy": entropy, "IDM": idm})
fig, ax = plt.subplots(figsize=(3.5, 3))
ax.imshow(prob, cmap="magma")
ax.set_title("Normalized symmetric GLCM")
plt.show()
"""),
    md("""
## 4.7 Two patches with similar mean intensity but different texture

The next cell builds two synthetic 16 x 16 patches. Both have nearly the same mean gray level. One is smooth; the other alternates strongly between neighboring pixels.
"""),
    code("""
smooth = np.full((16, 16), 8, dtype=np.uint8)
checker = np.indices((16, 16)).sum(axis=0) % 2
checker = np.where(checker == 0, 4, 12).astype(np.uint8)
print("means", smooth.mean(), checker.mean())

def haralick_patch(patch):
    mask = np.ones(patch.shape, dtype=np.int32)
    return haralick_for_mask(patch, mask, 1, min_pairs=8)

rows = []
for name, patch in [("smooth", smooth), ("checkerboard", checker)]:
    feats = haralick_patch(patch)
    rows.append({"patch": name, "mean": float(patch.mean()), **{k: feats[k] for k in ["haralick_contrast", "haralick_entropy", "haralick_angular_second_moment", "haralick_inverse_difference_moment"]}})
display(pd.DataFrame(rows).round(3))
fig, axes = plt.subplots(1, 2, figsize=(6, 3))
axes[0].imshow(smooth, cmap="gray", vmin=0, vmax=16); axes[0].set_title("Smooth patch")
axes[1].imshow(checker, cmap="gray", vmin=0, vmax=16); axes[1].set_title("Checkerboard patch")
for ax in axes:
    ax.axis("off")
plt.show()
"""),
    md("""
The checkerboard has much higher contrast and entropy, and lower ASM and IDM, even though the mean intensity is similar. That is the distinction between tone and texture.

Higher Haralick contrast can be associated with heterogeneous staining inside a nuclear mask. It is not a measurement of chromatin accessibility, gene expression, malignancy, or proliferation.
"""),
    md("""
## 4.8 Haralick feature guide

The formulas below follow the standard Haralick definitions as implemented by Mahotas for the 13 returned features. Clustering uses only a subset.

| # | Feature | High value | Low value | Used in clustering? |
|---|---|---|---|---|
| 1 | Angular second moment | Uniform texture | Heterogeneous texture | Experiment C |
| 2 | Contrast | Large local gray-level jumps | Smooth texture | Experiment C |
| 3 | Correlation | Linear gray-level dependence | Weak dependence | Experiment C |
| 4 | Sum of squares variance | Wide gray-level spread | Narrow spread | Calculated, not clustered |
| 5 | Inverse difference moment | Local homogeneity | Local contrast | Experiment C |
| 6 | Sum average | Higher paired gray levels | Lower paired gray levels | Calculated, not clustered |
| 7 | Sum variance | Variable summed gray levels | Uniform sums | Calculated, not clustered |
| 8 | Sum entropy | Diverse gray-level sums | Few sum values | Calculated, not clustered |
| 9 | Entropy | Complex texture | Simple texture | Experiment C |
| 10 | Difference variance | Variable local differences | Uniform differences | Calculated, not clustered |
| 11 | Difference entropy | Diverse local differences | Uniform differences | Calculated, not clustered |
| 12 | Information measure of correlation 1 | Strong dependence | Weak dependence | Calculated, not clustered |
| 13 | Information measure of correlation 2 | Strong dependence | Weak dependence | Calculated, not clustered |

The unused features were excluded because several of them track the same local contrast or intensity-spread pattern already represented by contrast, entropy, ASM, IDM, and correlation. Keeping all 13 would add redundant, highly correlated inputs.

These measurements describe mask texture. They do not establish a biological state.
"""),
    md("""
## 4.9 Shared quantization and ROI comparison

The previous feature version estimated 1st and 99th percentile limits separately in each ROI. The corrected version uses equal nuclear-pixel samples from both ROIs and applies the same `vmin` and `vmax`.
"""),
    code("""
v1 = pd.read_csv(ROOT / "results/features/v1_roi_quantization/all_features.csv")
v2 = pd.read_csv(ROOT / "results/features/v2_shared_quantization/all_features.csv")
print("v1 contrast medians", v1.groupby("roi_id").haralick_contrast.median().round(3).to_dict())
print("v2 contrast medians", v2.groupby("roi_id").haralick_contrast.median().round(3).to_dict())
print("v2 pair count median", float(v2.haralick_total_pairs.median()))
cmp = pd.read_csv(ROOT / "results/features/v2_shared_quantization/haralick_v1_v2_comparison.csv")
display(cmp[cmp.feature.isin(["haralick_contrast", "haralick_entropy"])].round(3))
"""),
    md("""
The ROI 1 versus ROI 2 contrast difference is smaller after shared quantization, but it does not disappear. That remaining difference may reflect staining, nuclear composition, tissue architecture, or residual processing effects. It is not yet a confirmed biological finding.

## 4.10 Exploratory analysis
"""),
    code("""
morph = v2[~v2.touches_boundary]
fig, axes = plt.subplots(2, 3, figsize=(11, 6.5))
plots = [
    ("area_um2", "Nuclear area (µm²)"),
    ("equivalent_diameter_um", "Equivalent diameter (µm)"),
    ("aspect_ratio", "Aspect ratio"),
    ("hematoxylin_od_mean", "Mean hematoxylin OD"),
    ("haralick_contrast", "Contrast"),
    ("haralick_entropy", "Entropy"),
]
for ax, (col, title) in zip(axes.ravel(), plots):
    for roi, color in [("ROI_1", "#1f77b4"), ("ROI_2", "#d62728")]:
        ax.hist(morph.loc[morph.roi_id == roi, col], bins=40, histtype="step", density=True, label=roi, color=color)
    ax.set_title(title)
    ax.legend(fontsize=8)
plt.tight_layout(); plt.show()

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].hexbin(morph.area_um2, morph.hematoxylin_od_mean, gridsize=40, cmap="viridis")
axes[0].set_xlabel("Nuclear area (µm²)"); axes[0].set_ylabel("Mean hematoxylin OD")
axes[1].hexbin(morph.haralick_total_pairs, morph.haralick_entropy, gridsize=40, cmap="magma")
axes[1].set_xlabel("Valid texture pixel pairs"); axes[1].set_ylabel("Entropy")
plt.tight_layout(); plt.show()
"""),
    md("""
## 4.11 Interpretation, limitations, and takeaway

Area and diameter remain concentrated near 4.2 µm in both ROIs. Contrast and entropy differ more between ROIs than median size. Entropy also varies with the number of valid pixel pairs, so texture comparisons should be read together with nuclear size and pair support.

**Limitations.** The masks are nuclear profiles from one specimen. Sectioning plane, staining, and segmentation error can all change the measurements. No pathologist labels are available.

**Takeaway.** Feature extraction turns each nuclear mask into a numeric description of size, shape, staining, and texture. Those numbers are useful for comparison, but they are not cell-type labels.

## 4.12 Interactive inspection
"""),
    code("""
if not SHOW_INTERACTIVE_VIEWER:
    print("Interactive viewer is off for batch execution.")
else:
    from he_mini.viewer import MultiROIViewer
    rois = {}
    for roi in ["ROI_1", "ROI_2"]:
        rois[roi] = {
            "image": np.array(Image.open(ROOT / "rois/native_40x" / f"{roi}_40x.png").convert("RGB")),
            "masks": np.load(ROOT / "results/segmentation" / f"{roi}_filtered_masks.npy"),
            "features": v2[v2.roi_id == roi],
        }
    MultiROIViewer(rois).show()
"""),
]


NOTEBOOK_05 = [
    md("""
# 5. Unsupervised morphological populations

This notebook explores nuclear heterogeneity without predefined cell-type labels. Leiden clusters are morphological groups, not confirmed biological cell types.

Spatial maps in this notebook use confidential unpublished H&E images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

Previous notebook: [04_feature_extraction.ipynb](04_feature_extraction.ipynb).  
Next notebooks: [06_cluster_interpretation.ipynb](06_cluster_interpretation.ipynb) and [07_stability_and_validation.ipynb](07_stability_and_validation.ipynb).
"""),
    md("""
## 5.1 Research question and biological motivation

Can the measured nuclear features be compressed and grouped without using pathologist labels? If two ROIs have similar density and median size, they may still contain different mixtures of morphological populations.

Unsupervised analysis is used first because supervised classification needs labels that do not yet exist.
"""),
    md("""
## 5.2 Setup
"""),
    code("""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown, Image as IPImage

NOTEBOOK_DIR = Path.cwd()
ROOT = NOTEBOOK_DIR.parent if NOTEBOOK_DIR.name == "notebooks" else NOTEBOOK_DIR
sys.path.insert(0, str(ROOT / "src"))
from he_mini.clustering import FEATURE_SETS, prepare_matrix, run_pca
from he_mini.display_names import display_name
from he_mini.interpretation import pca_embedding_for_experiment

SHOW_INTERACTIVE_VIEWER = False
results = json.loads((ROOT / "results/clustering/clustering_results.json").read_text())
table = pd.read_csv(ROOT / "results/clustering/eligible_with_clusters.csv")
summary = pd.read_csv(ROOT / "results/clustering/cluster_summary_C.csv")
print("eligible", results["eligible"])
"""),
    md("""
## 5.3 Why features are scaled and sometimes transformed

Area is measured in µm², hematoxylin OD is dimensionless, and Haralick contrast has its own scale. Without standardization, a large-unit feature can dominate Euclidean distance.

Area, aspect ratio, and Haralick contrast are right-skewed, so they are `log1p`-transformed before standardization. Standardization is then applied jointly to eligible nuclei from both ROIs:

\\[
z = (x - \\mu) / \\sigma
\\]

Correlated measurements create redundancy. Nuclear area and equivalent diameter contain overlapping size information because diameter is a deterministic function of area. Including both in PCA would not add an independent size axis.
"""),
    code("""
demo = table[["area_um2", "equivalent_diameter_um"]].dropna()
print(demo.corr().round(4))
fig, ax = plt.subplots(figsize=(4.6, 4.2))
ax.scatter(demo.area_um2, demo.equivalent_diameter_um, s=4, alpha=0.2)
ax.set_xlabel("Nuclear area (µm²)")
ax.set_ylabel("Equivalent diameter (µm)")
ax.set_title("Area and diameter carry overlapping size information")
plt.tight_layout(); plt.show()
"""),
    md("""
## 5.4 Principal component analysis

PCA rewrites the standardized feature matrix as orthogonal axes ordered by explained variance. An eigenvector gives the direction of a component. The corresponding eigenvalue is the variance along that direction. Explained variance is the fraction of total standardized variance captured by the component.

A loading is the weight of one original feature in a component. Large positive or negative loadings identify the measurements that dominate that axis. The sign of a component can be reversed without changing the solution: a nucleus with a high positive score on PC1 would then have a high negative score, but distances stay the same.

This analysis keeps enough leading components to reach about 90% cumulative explained variance. Later components, and any discarded features, are the information lost during dimensionality reduction.
"""),
    code("""
pcs, pca, features, n_pcs = pca_embedding_for_experiment(table, "C")
ratio = pca.explained_variance_ratio_
cumulative = np.cumsum(ratio)
print("Experiment C retained PCs", n_pcs)
print("cumulative variance at retained PCs", float(cumulative[n_pcs - 1]))

fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
axes[0].plot(np.arange(1, len(ratio) + 1), ratio, marker="o")
axes[0].set_xlabel("Principal component")
axes[0].set_ylabel("Explained variance ratio")
axes[0].set_title("Experiment C scree plot")
axes[1].plot(np.arange(1, len(ratio) + 1), cumulative, marker="o")
axes[1].axhline(0.90, color="black", ls="--", lw=0.8)
axes[1].set_xlabel("Principal component")
axes[1].set_ylabel("Cumulative explained variance")
axes[1].set_title("Experiment C cumulative variance")
plt.tight_layout(); plt.show()

loadings = pd.DataFrame(pca.components_[:5].T, index=features, columns=[f"PC{i+1}" for i in range(5)])
display(loadings.rename(index=display_name).round(3))

fig, ax = plt.subplots(figsize=(8.2, 7.2))
im = ax.imshow(loadings.to_numpy(), cmap="coolwarm", vmin=-0.6, vmax=0.6, aspect="auto")
ax.set_yticks(range(len(loadings.index)))
ax.set_yticklabels([display_name(name) for name in loadings.index])
ax.set_xticks(range(5))
ax.set_xticklabels(loadings.columns)
ax.set_title("Experiment C PCA loadings")
fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout(); plt.show()

for pc in loadings.columns:
    series = loadings[pc].sort_values()
    print(pc, "strongest negative", [(display_name(i), round(v, 3)) for i, v in series.head(3).items()])
    print(pc, "strongest positive", [(display_name(i), round(v, 3)) for i, v in series.tail(3).items()])
"""),
    md("""
### Interpretation of the observed Experiment C components

These interpretations use the loading table above, not assumed cell types.

- PC1 has the strongest positive loadings for contrast, hematoxylin OD, and circularity, and the strongest negative loadings for IDM, grayscale mean, and aspect ratio. It is a mixed staining, texture, and shape axis.
- PC2 loads positively on grayscale intensity SD, entropy, and hematoxylin OD SD, and negatively on circularity, extent, and IDM. It is mainly a local-variation and shape axis.
- PC3 loads positively on Haralick correlation, nuclear area, and grayscale SD, and negatively on hematoxylin OD. It is closer to a size, correlation, and staining axis.
- PC4 is dominated by angular second moment and hematoxylin OD standard deviation.
- PC5 has a strong positive loading for Haralick correlation and a strong negative loading for grayscale mean.

No component is a pure biological process. Each axis is a weighted combination of measured nuclear features.
"""),
    md("""
## 5.5 Neighborhood graph and Leiden clustering

A nearest-neighbor graph treats each nucleus as a node. An edge connects nuclei that are among each other's closest neighbors in PCA space. In the current implementation the graph is undirected and unweighted: an edge is present or absent.

The number of neighbors changes graph structure. Fewer neighbors produce a more local graph. More neighbors connect a nucleus to a broader region of feature space.

Leiden clustering searches for communities: groups of nodes with more internal connections than expected. The resolution parameter changes how readily the algorithm splits communities. Different random seeds can produce different partitions because the optimization is stochastic.

A community can contain multiple biological cell types if those types have similar measured morphology. Similarity in feature space is not the same as physical proximity in tissue. Nuclei in one Leiden cluster may lie far apart on the H&E image.
"""),
    code("""
# Small synthetic graph: three loose groups of points.
rng = np.random.default_rng(0)
groups = [rng.normal(loc, 0.25, size=(12, 2)) for loc in [(0, 0), (3, 0), (1.5, 2.5)]]
points = np.vstack(groups)
fig, ax = plt.subplots(figsize=(4.4, 4.0))
for i, group in enumerate(groups):
    ax.scatter(group[:, 0], group[:, 1], label=f"group {i}")
ax.set_title("Synthetic points with three neighborhoods")
ax.legend()
plt.tight_layout(); plt.show()
print("A Leiden community is a graph concept. It is not automatically a cell type.")
"""),
    md("""
## 5.6 UMAP visualization

UMAP (Uniform Manifold Approximation and Projection) places nuclei in two dimensions so that local neighborhoods are preserved as far as possible. The axes have no measurement units. Distances between distant islands should be interpreted cautiously. Cluster sizes and densities on a UMAP can be misleading, and a visible island is not necessarily a distinct biological cell type.

Leiden clustering is performed on the PCA neighborhood graph, not on UMAP coordinates. UMAP is a display of neighborhood structure.
"""),
    md("""
## 5.7 Experiments A, B, and C

- Experiment A: morphology only
- Experiment B: morphology plus stain and intensity
- Experiment C: morphology, intensity, and selected Haralick features

Baseline clustering uses 15 neighbors, Euclidean distance, Leiden resolution 0.5, and seed 42.
"""),
    code("""
rows = []
for exp, rec in results["experiments"].items():
    rows.append({
        "experiment": exp,
        "n_features": rec["n_features"],
        "n_pcs": rec["n_pcs"],
        "n_clusters": rec["n_clusters"],
        "stability_ari_3seed": rec["stability_mean_ari"],
        "silhouette_pca": rec["silhouette_pca"],
        "features": ", ".join(rec["features"]),
    })
display(pd.DataFrame(rows).round(3))
display(pd.DataFrame(results["comparisons"]).T.round(3))
display(pd.DataFrame(results["sensitivity_C"]))
display(IPImage(filename=str(ROOT / "figures/05_umap_leiden_clustering/previews/umap_ABC.png")))
display(Markdown("[Full-resolution UMAP comparison](../figures/05_umap_leiden_clustering/experiment_comparisons/umap_ABC.png)"))
for exp in ["A", "B", "C"]:
    display(Markdown(f"Experiment {exp} cumulative variance: [full resolution](../figures/05_umap_leiden_clustering/pca/experiment_{exp}_cumulative_variance.png)"))
    display(IPImage(filename=str(ROOT / "figures/05_umap_leiden_clustering/previews" / f"experiment_{exp}_cumulative_variance.png")))
"""),
    md("""
### What can and cannot be concluded

Experiment A used 6 morphology features, retained 3 PCs, and produced 14 clusters. Its 3-seed stability ARI was about 0.34 and its silhouette score was about 0.076.

Experiment B used 11 features, retained 5 PCs, and produced 6 clusters. Its silhouette score was the highest of the three experiments, about 0.129, while its 3-seed stability ARI was about 0.31.

Experiment C used 16 features, retained 7 PCs, and produced 7 clusters. Its silhouette score was about 0.086, lower than Experiment B, while its 3-seed stability ARI was the highest, about 0.46.

The highest silhouette score and the highest stability score therefore occur in different experiments. Silhouette measures geometric separation in the embedding. Stability measures whether repeated Leiden runs agree. Adding staining and texture changes the discovered groups; it does not automatically make those groups more biologically valid.

Low silhouette scores are consistent with continuous morphological variation rather than sharply separated populations. Agreement between experiments is limited, so the feature set changes the partition.

The 3-seed ARI values above come from the original clustering run. Notebook 07 reports the later 10-seed fixed-graph stability analysis for Experiment C.
"""),
    md("""
## 5.8 Experiment C cluster profiles

Experiment C is used as the working exploratory result because it includes texture while remaining interpretable. This is not a claim that more features are automatically better.
"""),
    code("""
display(summary.round(3))
print("ROI composition by cluster is in roi1_n and roi2_n.")
print(table.groupby(["roi_id", "leiden_C"]).size().unstack(fill_value=0))
for lab in range(7):
    path = ROOT / "figures/05_umap_leiden_clustering/previews" / f"cluster_{lab}_montage.png"
    display(Markdown(f"### Cluster {lab}"))
    display(Markdown(f"[Full-resolution montage](../figures/05_umap_leiden_clustering/cluster_montages/cluster_{lab}_montage.png)"))
    display(IPImage(filename=str(path)))
"""),
    md("""
Provisional morphology-based descriptions are expanded in notebook 06. They remain descriptive. Uncertain objects keep their Leiden IDs.

## 5.9 Spatial maps

Cluster maps are descriptive. Physical proximity is not treated as evidence of interaction. Nuclei in the same Leiden cluster can be far apart because clustering uses feature similarity, not tissue distance.
"""),
    code("""
for roi in ["ROI_1", "ROI_2"]:
    display(Markdown(f"[{roi} full-resolution centroid map](../figures/05_umap_leiden_clustering/spatial_maps/{roi}_leiden_C_centroids.png)"))
    display(IPImage(filename=str(ROOT / "figures/05_umap_leiden_clustering/previews" / f"{roi}_leiden_C_centroids.png")))
"""),
    md("""
In both ROIs, small dark clusters occupy densely packed regions, while elongated and lightly stained clusters are more common in paler stromal-appearing areas. Cluster proportions differ between ROIs even though overall density and median size are similar.

**Limitations.** These maps show two fields from one specimen. They do not establish tissue compartments or cell identities.

**Takeaway.** PCA, a neighborhood graph, and Leiden clustering can reveal morphological structure, but UMAP pictures and cluster numbers are exploratory summaries.

## 5.10 Linked UMAP and H&E viewer
"""),
    code("""
if not SHOW_INTERACTIVE_VIEWER:
    print("Interactive viewer is off for batch execution.")
else:
    import numpy as np
    from PIL import Image
    from he_mini.viewer import LinkedUMAPViewer
    rois = {roi: {"image": np.array(Image.open(ROOT / "rois/native_40x" / f"{roi}_40x.png").convert("RGB"))} for roi in ["ROI_1", "ROI_2"]}
    LinkedUMAPViewer(table, rois, experiment="C").show()
"""),
]


def main() -> None:
    write(NB / "04_feature_extraction.ipynb", NOTEBOOK_04)
    write(NB / "05_umap_leiden_clustering.ipynb", NOTEBOOK_05)


if __name__ == "__main__":
    main()
