#!/usr/bin/env python3
"""Write notebook 11. Figures and tables are loaded at runtime."""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "11_nuclear_morphology_atlas.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(text: str):
    return nbf.v4.new_code_cell(text.strip() + "\n")


CELLS = [
    md("""
# 11. Nuclear morphology atlas

This notebook is a visual reference for nuclear morphology, staining, and texture in the native 40x bladder H&E dataset. It uses the saved segmentation masks and feature tables. It does not recompute Cellpose, PCA, UMAP, or Leiden clustering.

The H&E images and nuclear thumbnails shown here are confidential unpublished research images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

The atlas is educational. It does not assign biological cell identities and it is not a training set for later classification.

## Table of contents

1. [Introduction to nuclear morphology](#11.1-introduction-to-nuclear-morphology)
2. [Dataset and feature inventory](#11.2-dataset-and-feature-inventory)
3. [Standard nuclear image display](#11.3-standard-nuclear-image-display)
4. [Morphological feature atlas](#11.4-morphological-feature-atlas)
5. [Geometric intuition](#11.5-geometric-intuition-and-feature-comparisons)
6. [Staining and color](#11.6-staining-and-color-atlas)
7. [Haralick texture introduction](#11.7-introduction-to-haralick-texture)
8. [The 13 Haralick features](#11.8-the-13-haralick-features)
9. [Texture quality control](#11.9-texture-quality-control)
10. [Matched visual comparisons](#11.10-matched-visual-comparisons)
11. [Feature relationships](#11.11-feature-relationships-and-redundancy)
12. [Leiden clusters](#11.12-connect-the-atlas-to-leiden-clusters)
13. [Segmentation artifact atlas](#11.13-segmentation-artifact-atlas)
14. [Interactive explorer](#11.14-interactive-nuclear-atlas-explorer)
15. [Self-assessment](#11.15-interactive-self-assessment)
16. [Annotation reference](#11.16-visual-annotation-reference)
17. [References and limits](#11.17-references-and-limits)
"""),
    md("""
## 11.1 Introduction to nuclear morphology

A **cell** is a living unit bounded by a membrane. The **nucleus** is the compartment that holds most of the cell's DNA. This project segments nuclear profiles, not whole cells. **Nuclear morphology** describes the size and shape of the nucleus. **Whole-cell morphology** would also include cytoplasm and the cell membrane, which are often hard to see as separate objects in H&E.

**Hematoxylin** binds nucleic acids and other acidic structures, so nuclei usually appear blue-purple. **Eosin** binds many proteins, so cytoplasm and extracellular matrix usually appear pink.

**Chromatin** is DNA packaged with proteins. **Euchromatin** is more loosely packed and often looks paler. **Heterochromatin** is more condensed and often looks darker. A **nucleolus** is a nuclear substructure involved in ribosome production; it is not separately segmented here.

An **open or vesicular nucleus** looks pale with visible internal texture. A **hyperchromatic nucleus** looks darkly stained. **Pleomorphism** means variation in size and shape. **Atypia** means abnormal appearance. These words are descriptive. A large or irregular nucleus does not automatically establish malignancy. A small, dark, round nucleus does not automatically establish lymphocyte identity.

An H&E slide is a thin two-dimensional section through three-dimensional tissue. Different sectioning planes through the same nucleus can change the apparent area, diameter, and shape. Our median equivalent diameter is about 4.2 µm, which is smaller than many textbook drawings of intact nuclei because a section can cut off-center and because segmentation follows the visible profile.

Other sources of variation include partial segmentation, fixation, processing, compression, staining, and imaging resolution.
"""),
    code("""
from pathlib import Path
from IPython.display import display, Markdown
import json
import pandas as pd

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG = ROOT / "figures/11_nuclear_morphology_atlas"
display(Markdown("![Sectioning planes](../figures/11_nuclear_morphology_atlas/previews/sectioning_planes.png)"))
"""),
    md("""
## 11.2 Dataset and feature inventory

The atlas uses both native 40x ROIs. Each image is 4096 x 4096 pixels. The pixel size is 0.263012 µm, so each field is about 1077 µm wide.

Raw measured values are used for the educational pictures. Experiment C clustering used a subset of features after optional `log1p` transformation and z-score standardization. Those transformed values are not the numbers printed on the montages.
"""),
    code("""
inventory = json.loads((FIG / "tables/dataset_inventory.json").read_text())
print(json.dumps(inventory, indent=2))
dictionary = pd.read_csv(FIG / "tables/feature_dictionary.csv")
display(dictionary.round(3))
"""),
    md("""
## 11.3 Standard nuclear image display

Each crop is a fixed 30 µm by 30 µm field. Nuclei are not resized to fill the panel, so real size differences remain visible. The cyan outline is one pixel thick. Optical-density and grayscale views use shared display limits.

The six standard views are RGB H&E, H&E with the target boundary, the binary mask, hematoxylin OD, eosin OD, and grayscale. An optional isolated view masks surrounding pixels.
"""),
    code("""
import sys
sys.path.insert(0, str(ROOT / "src"))
from he_mini.morphology_atlas import load_atlas_table, lookup_object, nucleus_views, pooled_display_limits

table = load_atlas_table(ROOT)
limits = pooled_display_limits(ROOT)
row = lookup_object(table, "ROI_1_5358")
views = nucleus_views(row, display_limits=limits)
print(row.object_id, row.roi_id, int(row.label), "area_um2", round(float(row.area_um2), 2))
print("crop pixels", views["crop_px"], "crop µm", views["crop_um"])
display(Markdown("Example object `ROI_1_5358` can also be opened in Napari."))
"""),
    md("""
## 11.4 Morphological feature atlas

Each montage has five columns for the 5th, 25th, 50th, 75th, and 95th percentiles, and five rows of different nuclei. The H&E montage and the overlay montage use the same nuclei in the same positions. Sampling is reproducible with seed 42 and prefers examples from both ROIs.

### Area and equivalent diameter

Area is the number of mask pixels multiplied by the squared pixel size. Equivalent diameter is the diameter of a circle with the same area:

$$
d = 2\\sqrt{A/\\pi}
$$

Low values look small. High values look large. Partial masks shrink both measurements. Area is used in Experiment C after `log1p`. Equivalent diameter is mathematically determined by area.

![Area montage](../figures/11_nuclear_morphology_atlas/previews/area_um2_overlay_montage.png)

### Perimeter, major axis, and minor axis

Perimeter is the Crofton outline length converted to micrometers. Major and minor axes come from the ellipse with the same second moments as the mask. A jagged outline increases perimeter without necessarily increasing area.

### Aspect ratio and eccentricity

$$
AR = L_{major}/L_{minor}, \\qquad e = \\sqrt{1-(b/a)^2}
$$

A circle has eccentricity 0 and aspect ratio 1. As eccentricity approaches 1, the nucleus looks more elongated, but equal steps in eccentricity are not equal visual steps.

![Eccentricity montage](../figures/11_nuclear_morphology_atlas/previews/eccentricity_overlay_montage.png)

### Circularity, solidity, extent, convex area, and orientation

Circularity is $4\\pi A / P^2$. Solidity is area divided by convex-hull area. Extent is area divided by bounding-box area. Orientation is the major-axis angle and is not a size or staining measurement.

Low solidity can mean a concave or irregular mask. Low circularity can come from elongation or from a jagged boundary. These measurements describe the segmented profile, not a confirmed cell type.
"""),
    code("""
for feature in ["area_um2", "equivalent_diameter_um", "perimeter_um", "aspect_ratio", "eccentricity", "circularity", "solidity", "extent"]:
    display(Markdown(f"![{feature} histogram](../figures/11_nuclear_morphology_atlas/previews/{feature}_histogram.png)"))
    display(Markdown(f"[Full {feature} H&E montage](../figures/11_nuclear_morphology_atlas/morphology/{feature}_he_montage.png)"))
display(pd.read_csv(FIG / "tables/percentile_montage_ids.csv").query("feature == 'eccentricity'").head(10))
"""),
    md("""
## 11.5 Geometric intuition and feature comparisons

Similarly sized objects can still differ in eccentricity, circularity, solidity, or perimeter. Area and equivalent diameter move together. Eccentricity and aspect ratio are two writings of the same ellipse elongation. Circularity also falls when the outline is jagged. Solidity falls when the mask is concave. Extent depends on orientation and bounding-box fill.

![Synthetic shapes](../figures/11_nuclear_morphology_atlas/previews/synthetic_shapes.png)

![Ellipse chart](../figures/11_nuclear_morphology_atlas/previews/ellipse_eccentricity_chart.png)
"""),
    code("""
display(pd.read_csv(FIG / "tables/synthetic_shape_measurements.csv")[["shape", "area", "eccentricity", "aspect_ratio", "circularity", "solidity", "extent"]].round(3))
display(pd.read_csv(FIG / "tables/ellipse_reference.csv").round(3))
"""),
    md("""
## 11.6 Staining and color atlas

RGB values are camera intensities. Grayscale intensity is a weighted combination of those channels. Optical density is a logarithmic measure of absorption. The pipeline uses scikit-image `rgb2hed`, which applies Ruifrok-Johnston color deconvolution.

A simple optical-density idea is $OD = -\\log_{10}(I / I_0)$. Higher hematoxylin OD generally means stronger hematoxylin absorption. Higher grayscale intensity usually means a lighter pixel.

![Stain separation](../figures/11_nuclear_morphology_atlas/previews/stain_separation_roi1.png)

![Hematoxylin montage](../figures/11_nuclear_morphology_atlas/previews/hematoxylin_od_mean_he_montage.png)

Staining intensity alone cannot establish cell identity. In this analysis it is not a measurement of gene expression, transcription, proliferation, or DNA content. Thickness, staining time, scanner response, and mask boundaries all affect the numbers.
"""),
    md("""
## 11.7 Introduction to Haralick texture

Texture describes the spatial arrangement of intensities, not only the average intensity. Two nuclei can have the same mean hematoxylin OD and different chromatin patterns.

A gray-level co-occurrence matrix (GLCM) counts how often pairs of gray levels occur at a chosen distance and direction. The pipeline uses hematoxylin OD, shared 32-level quantization, distance 1, four directions, and directional averaging. Texture is calculated inside the nuclear mask. Pixels outside the mask are set to 0 and ignored.

![GLCM walkthrough](../figures/11_nuclear_morphology_atlas/previews/glcm_walkthrough.png)

![Synthetic textures](../figures/11_nuclear_morphology_atlas/previews/synthetic_texture_examples.png)
"""),
    code("""
print(json.loads((FIG / "tables/glcm_walkthrough.json").read_text())["manual"])
display(pd.read_csv(FIG / "tables/synthetic_texture_measurements.csv")[["name", "haralick_contrast", "haralick_entropy", "haralick_angular_second_moment"]].round(3))
"""),
    md("""
## 11.8 The 13 Haralick features

Mahotas 1.4.18 returns 13 features in this order: angular second moment, contrast, correlation, sum of squares variance, inverse difference moment, sum average, sum variance, sum entropy, entropy, difference variance, difference entropy, IMC1, and IMC2. The pipeline uses `ignore_zeros=True`, `distance=1`, `return_mean=True`, and `preserve_haralick_bug=False`.

With the corrected convention, sum variance is the variance of the sum histogram, not the buggy Haralick expression. Difference variance uses `px_minus_y.var()` because `use_x_minus_y_variance=False`. IMC1 and IMC2 are information-theoretic correlation measures. They are mathematical properties of the GLCM. They do not have a simple visual biological meaning.

Experiment C used only contrast, correlation, entropy, ASM, and inverse difference moment. The other eight features remain in the feature table for interpretation.

Low ASM or high entropy usually means a more mixed set of gray-level pairs. High contrast means neighboring pixels often differ. Some of these features are strongly related, so they should not be treated as independent biological measurements.
"""),
    code("""
for feature in ["haralick_contrast", "haralick_entropy", "haralick_angular_second_moment", "haralick_inverse_difference_moment"]:
    display(Markdown(f"![{feature}](../figures/11_nuclear_morphology_atlas/previews/{feature}_overlay_montage.png)"))
"""),
    md("""
## 11.9 Texture quality control

Texture uses hematoxylin OD, 32 shared gray levels, and nuclear pixels only. Valid pairs must lie inside the same nucleus. Nuclei with fewer than 16 valid pairs are flagged as low support. Small masks have fewer pairs, so their texture estimates are less stable.

The demonstrations below change quantization for teaching only. They do not replace the baseline shared-quantization results used in notebooks 04 and 07.

![Pair counts](../figures/11_nuclear_morphology_atlas/previews/texture_pair_counts.png)

![Quantization demo](../figures/11_nuclear_morphology_atlas/previews/quantization_demo.png)
"""),
    md("""
## 11.10 Matched visual comparisons

A matched pair is accepted only when every control feature differs by no more than the stated tolerance **between the two nuclei**. Being close to the dataset median is not enough. If no pair satisfies the constraints, the table reports `no_valid_pair` and the tolerance is not relaxed.

Matched pairs keep selected control features close while changing one demonstrated feature. Other biological and technical variables are not fully controlled.

![Matched eccentricity](../figures/11_nuclear_morphology_atlas/previews/matched_eccentricity.png)
"""),
    code("""
display(pd.read_csv(FIG / "tables/matched_pairs.csv"))
"""),
    md("""
## 11.11 Feature relationships and redundancy

Spearman correlation measures whether two features tend to increase together. It does not prove causation. Area and equivalent diameter are mathematically dependent. Eccentricity and aspect ratio are also closely related. Correlated features can share importance in PCA, Leiden clustering, and later Random Forest models.

![Correlation heatmap](../figures/11_nuclear_morphology_atlas/previews/spearman_heatmap.png)

![Area versus diameter](../figures/11_nuclear_morphology_atlas/previews/scatter_area_um2_vs_equivalent_diameter_um.png)

![Eccentricity versus aspect ratio](../figures/11_nuclear_morphology_atlas/previews/scatter_eccentricity_vs_aspect_ratio.png)
"""),
    md("""
## 11.12 Connect the atlas to Leiden clusters

The seven Experiment C clusters remain exploratory morphological groups. Cluster summaries below use saved labels, neighborhood purity, and stability. They are not cell-type names.

Cluster 1 contains nuclei that look rounder, oval, or elongated. Leiden uses several features at once, so shape alone does not decide membership. Cluster 3 showed more neighborhood mixing on UMAP than in PCA space in notebook 09. Similar-looking nuclei can still receive different cluster labels, and different-looking nuclei can share a label.

![Cluster galleries](../figures/11_nuclear_morphology_atlas/previews/cluster_galleries.png)

![Cluster 1 diversity](../figures/11_nuclear_morphology_atlas/previews/cluster1_shape_diversity.png)
"""),
    code("""
display(pd.read_csv(FIG / "tables/cluster_atlas_summary.csv").round(3))
"""),
    md("""
## 11.13 Segmentation artifact atlas

The gallery below shows automatically selected candidates from QC flags and extreme measurements. They are **unreviewed**. They are not expert-confirmed errors.

Look for masks that miss part of the nucleus, spill into neighbors, split one nucleus, or sit on the ROI edge. Such errors can change area, diameter, eccentricity, circularity, solidity, staining summaries, Haralick texture, clustering, and later classification.

![QC candidates](../figures/11_nuclear_morphology_atlas/previews/qc_candidate_gallery.png)

Napari review checklist:

1. Does the outline follow the visible nuclear edge?
2. Is the mask much smaller or larger than the stained nucleus?
3. Are two nuclei merged, or is one nucleus split?
4. Is the object a nucleus, or a red-cell, vessel, fold, or stain artifact?
5. Is the nucleus truncated by the ROI border?
6. Record uncertainty instead of forcing a class.
"""),
    md("""
## 11.14 Interactive nuclear atlas explorer

The static notebook remains usable without widgets. If `ipywidgets` is available, the next cell provides ROI, feature, percentile, cluster, crop-size, and display controls. Crops are cached. PCA, UMAP, Leiden, and segmentation are not recomputed.
"""),
    code("""
try:
    import ipywidgets as widgets
    from IPython.display import display as ipy_display
    import matplotlib.pyplot as plt
    import numpy as np

    from he_mini.morphology_atlas import educational_pool

    pool = educational_pool(table)
    roi_w = widgets.Dropdown(options=["ROI_1", "ROI_2"], description="ROI")
    feature_w = widgets.Dropdown(options=[c for c in dictionary.column], description="Feature")
    pct_w = widgets.IntRangeSlider(value=[25, 75], min=0, max=100, step=5, description="Percentile")
    cluster_w = widgets.Dropdown(options=["all"] + [str(int(c)) for c in sorted(pool.leiden_C.dropna().unique())], description="Cluster")
    n_w = widgets.IntSlider(value=3, min=1, max=6, description="Examples")
    object_w = widgets.Text(value="", description="object_id")
    crop_w = widgets.FloatSlider(value=30.0, min=20.0, max=90.0, step=5.0, description="crop µm")
    outline_w = widgets.Checkbox(value=True, description="Show boundary")
    out = widgets.Output()

    def _filtered():
        work = pool[pool.roi_id == roi_w.value].copy()
        if cluster_w.value != "all":
            work = work[work.leiden_C == int(cluster_w.value)]
        feature = feature_w.value
        lo, hi = np.percentile(work[feature].dropna(), list(pct_w.value))
        return work[(work[feature] >= lo) & (work[feature] <= hi)]

    def _show_rows(rows):
        with out:
            out.clear_output()
            if rows.empty:
                print("No nuclei match the current filters.")
                return
            n = min(int(n_w.value), len(rows))
            fig, axes = plt.subplots(n, 4, figsize=(10.4, 2.5 * n))
            axes = np.atleast_2d(axes)
            for i, (_, rec) in enumerate(rows.head(n).iterrows()):
                views = nucleus_views(rec, crop_um=float(crop_w.value), show_boundary=outline_w.value, display_limits=limits)
                axes[i, 0].imshow(views["rgb"]); axes[i, 0].set_title(f"{rec.object_id} H&E")
                axes[i, 1].imshow(views["hematoxylin"], cmap="gray"); axes[i, 1].set_title("Hematoxylin")
                axes[i, 2].imshow(views["eosin"], cmap="gray"); axes[i, 2].set_title("Eosin")
                axes[i, 3].imshow(views["mask"], cmap="gray"); axes[i, 3].set_title("Mask")
                for ax in axes[i]:
                    ax.axis("off")
            plt.show()
            print(rows.head(n)[["object_id", feature_w.value, "area_um2", "eccentricity"]].to_string(index=False))

    def _show(_=None):
        if object_w.value.strip():
            rec = lookup_object(table, object_w.value.strip())
            _show_rows(pd.DataFrame([rec]))
            return
        _show_rows(_filtered().sample(n=min(int(n_w.value), max(len(_filtered()), 1)), random_state=None) if len(_filtered()) else _filtered())

    button = widgets.Button(description="Show examples")
    button.on_click(_show)
    ipy_display(widgets.VBox([roi_w, feature_w, pct_w, cluster_w, n_w, object_w, crop_w, outline_w, button, out]))
except Exception as exc:
    print("Interactive explorer unavailable:", type(exc).__name__, exc)
    print("Use the static figures above. The notebook remains usable without widgets.")
"""),
    md("""
## 11.15 Interactive self-assessment

This exercise is practice only. Responses are not saved as formal annotations. The nucleus is shown without measurements until **Reveal measurements** is pressed. Segmentation quality is not automatically graded.
"""),
    code("""
try:
    import ipywidgets as widgets
    from IPython.display import display as ipy_display
    import matplotlib.pyplot as plt

    from he_mini.morphology_atlas import educational_pool

    practice = educational_pool(table)
    state = {"row": practice.sample(1, random_state=42).iloc[0]}
    out = widgets.Output()
    size_w = widgets.Dropdown(options=["small", "medium", "large"], description="Size")
    shape_w = widgets.Dropdown(options=["round", "oval", "elongated", "irregular"], description="Shape")
    dark_w = widgets.Dropdown(options=["light", "intermediate", "dark"], description="Stain")
    texture_w = widgets.Dropdown(options=["uniform", "intermediate", "heterogeneous"], description="Texture")
    outline_w = widgets.Checkbox(value=True, description="Show boundary")

    def _pct(feature, value):
        return 100.0 * float((practice[feature] <= value).mean())

    def _category(feature, value, labels):
        pct = _pct(feature, value)
        if pct < 33:
            return labels[0], pct
        if pct < 67:
            return labels[1], pct
        return labels[2], pct

    def _draw(reveal=False):
        with out:
            out.clear_output()
            rec = state["row"]
            views = nucleus_views(rec, show_boundary=outline_w.value, display_limits=limits)
            plt.imshow(views["overlay"] if outline_w.value else views["rgb"])
            plt.title(f"Target {rec.object_id}")
            plt.axis("off")
            plt.show()
            if reveal:
                size_cat, size_pct = _category("area_um2", float(rec.area_um2), ["small", "medium", "large"])
                stain_cat, stain_pct = _category("hematoxylin_od_mean", float(rec.hematoxylin_od_mean), ["light", "intermediate", "dark"])
                tex_cat, tex_pct = _category("haralick_entropy", float(rec.haralick_entropy), ["uniform", "intermediate", "heterogeneous"])
                if rec.solidity < 0.90:
                    shape_cat = "irregular"
                elif rec.eccentricity < 0.60:
                    shape_cat = "round"
                elif rec.eccentricity < 0.80:
                    shape_cat = "oval"
                else:
                    shape_cat = "elongated"
                print("Educational thresholds only: size/stain/texture use dataset tertiles; shape uses eccentricity 0.60/0.80 and solidity 0.90.")
                print(f"Size: you chose {size_w.value}; measurement category {size_cat}; area {rec.area_um2:.3g} µm²; percentile {size_pct:.1f}")
                print(f"Shape: you chose {shape_w.value}; measurement category {shape_cat}; eccentricity {rec.eccentricity:.3f}; solidity {rec.solidity:.3f}")
                print(f"Stain: you chose {dark_w.value}; measurement category {stain_cat}; hematoxylin OD {rec.hematoxylin_od_mean:.3g}; percentile {stain_pct:.1f}")
                print(f"Texture: you chose {texture_w.value}; measurement category {tex_cat}; entropy {rec.haralick_entropy:.3g}; percentile {tex_pct:.1f}")
                print("These categories help you compare a visual impression with a measurement. They are not validated biological classes.")

    def _next(_=None):
        size_w.index = 0
        shape_w.index = 0
        dark_w.index = 0
        texture_w.index = 0
        outline_w.value = True
        state["row"] = practice.sample(1).iloc[0]
        _draw(False)

    reveal = widgets.Button(description="Reveal measurements")
    nxt = widgets.Button(description="Next example")
    reveal.on_click(lambda _: _draw(True))
    nxt.on_click(_next)
    outline_w.observe(lambda _: _draw(False), names="value")
    ipy_display(widgets.VBox([size_w, shape_w, dark_w, texture_w, outline_w, reveal, nxt, out]))
    _draw(False)
except Exception as exc:
    print("Self-assessment widgets unavailable:", type(exc).__name__, exc)
"""),
    md("""
## 11.16 Visual annotation reference

A compact guide is in [docs/nuclear_morphology_reference.md](../docs/nuclear_morphology_reference.md). Atlas examples are teaching material. They should not be treated as independent validation data for later classification. Some atlas nuclei fall in reserved evaluation blocks; the overlap is recorded in `figures/11_nuclear_morphology_atlas/tables/atlas_reserved_overlap.json`.

![Annotation examples](../figures/11_nuclear_morphology_atlas/previews/annotation_reference_examples.png)
"""),
    md("""
## 11.17 References and limits

Established sources:

- Ruifrok and Johnston, 2001, color deconvolution. PMID: 11531144.
- Haralick, Shanmugam, and Dinstein, 1973, texture features. https://doi.org/10.1109/TSMC.1973.4309314
- Stringer et al., 2021, Cellpose. https://doi.org/10.1038/s41592-020-01018-x
- scikit-image `regionprops` documentation: https://scikit-image.org/docs/stable/api/skimage.measure.html
- Mahotas Haralick implementation: https://mahotas.readthedocs.io/
- Bancroft and Gamble, *Theory and Practice of Histological Techniques*, for H&E interpretation.

Dataset-specific observations, such as the median diameter near 4.2 µm, apply to these two ROIs only. One specimen cannot establish general nuclear appearance. No Random Forest model is trained in this notebook.
"""),
]


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    }
    nbf.write(nb, NB)
    print("wrote", NB)


if __name__ == "__main__":
    main()
