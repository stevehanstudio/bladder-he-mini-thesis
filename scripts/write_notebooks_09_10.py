#!/usr/bin/env python3
"""Write educational notebooks 09 and 10. Tables and figures are loaded at runtime."""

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


NOTEBOOK_09 = [
    md("""
# 9. Cluster separation and overlap

The main question is: how well separated are the seven Leiden morphological clusters, and is the apparent overlap of Cluster 3 with Clusters 0 and 1 a property of the underlying feature space or a consequence of the two-dimensional UMAP projection?

This notebook keeps Experiment C, resolution 0.5, seed 42 as the reference partition. It does not recluster nuclei.

Any H&E or nuclear images shown here are confidential unpublished research images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

Previous notebooks: [07_stability_and_validation.ipynb](07_stability_and_validation.ipynb), [08_leiden_resolution_analysis.ipynb](08_leiden_resolution_analysis.ipynb).
"""),
    md("""
## 9.1 Distinctions that are easy to mix up

- **Cluster membership** is the Leiden label assigned to a nucleus.
- **Cluster stability** asks whether that membership stays similar when the Leiden random seed changes.
- **Cluster separation** asks whether nuclei in one cluster are farther from other clusters than from their own cluster.
- **Neighborhood mixing** asks which labels appear among a nucleus's nearest neighbors.
- **Dimensionality reduction** here means PCA, which keeps the leading linear axes of the standardized features.
- **Projection fidelity** asks whether the two-dimensional UMAP picture preserves the neighbor relationships of the PCA space used for clustering.

Jaccard similarity is intersection divided by union. Two Leiden clusters from the **same** run share no nuclei, so their Jaccard similarity is always 0. That is different from the seed-to-seed Jaccard comparisons in notebook 07, which match clusters across two partitions of the same nuclei.
"""),
    code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
FIG = ROOT / "figures/09_cluster_separation_and_overlap"
summary = json.loads((ROOT / "results/interpretation/separation_summary.json").read_text())
params = summary["parameters"]
print("nuclei", params["n_nuclei"])
print("features", params["n_features"], params["features"])
print("retained PCs", params["n_pcs"], "cumulative variance", round(params["cumulative_explained_variance"], 3))
print("distance", params["distance_metric"], "Leiden neighbors", params["leiden_n_neighbors"])
print("graph checksum matches baseline", params["matches_baseline_graph"])
print("same-run Jaccard Cluster 0 vs 1", summary["same_run_jaccard_c0_c1"])
print("same-run Jaccard Cluster 0 vs 3", summary["same_run_jaccard_c0_c3"])
print("same-run Jaccard Cluster 1 vs 3", summary["same_run_jaccard_c1_c3"])
"""),
    md("""
## 9.2 Nearest-neighbor cluster mixing

The primary analysis uses the 7-component PCA representation that built the Leiden graph. Distances are Euclidean. For each nucleus the 15 nearest neighbors are found **excluding the query nucleus itself**. This directed 15-neighbor list is not the symmetrized Leiden graph.

For one nucleus, neighborhood purity is the fraction of its 15 neighbors that share its cluster. Neighborhood entropy is 0 when every neighbor has the same label. If 15 neighbors were split as evenly as possible across several clusters, entropy would be higher.

A simple example: 15 neighbors all from Cluster 3 give entropy 0. Eight neighbors from Cluster 3 and 7 from Cluster 1 give a mixed neighborhood and higher entropy.

Large clusters are expected to appear more often among neighbors even under random mixing. Enrichment divides the observed neighbor percentage by the percentage expected from cluster abundance.
"""),
    code("""
display(pd.read_csv(FIG / "tables/pca_neighborhood_mixing_k15.csv", index_col=0).round(1))
display(pd.read_csv(FIG / "tables/umap_neighborhood_mixing_k15.csv", index_col=0).round(1))
display(pd.read_csv(FIG / "tables/umap_minus_pca_mixing_k15.csv", index_col=0).round(1))
display(pd.read_csv(FIG / "tables/pca_mixing_summary_k15.csv").round(3))
display(pd.read_csv(FIG / "tables/mixing_sensitivity_k.csv").round(3))
display(Markdown("![PCA mixing](../figures/09_cluster_separation_and_overlap/previews/pca_mixing_heatmap.png)"))
display(Markdown("![UMAP mixing](../figures/09_cluster_separation_and_overlap/previews/umap_mixing_heatmap.png)"))
display(Markdown("![Mixing difference](../figures/09_cluster_separation_and_overlap/previews/mixing_difference_heatmap.png)"))
display(Markdown("![PCA enrichment](../figures/09_cluster_separation_and_overlap/previews/pca_enrichment_heatmap.png)"))
"""),
    md("""
### Mixing interpretation

In PCA space, every cluster has a high own-neighbor percentage, from about 81% to 90%. Cluster 3 nuclei have 87.1% of their PCA neighbors in Cluster 3, 4.9% in Cluster 0, and 4.1% in Cluster 1.

In the saved UMAP, Cluster 3 own-neighbor percentage falls to 61.3%, while Cluster 1 neighbors rise to 22.9% and Cluster 0 neighbors rise to 12.7%. Cluster 6 is even more mixed in UMAP: 40.5% of its UMAP neighbors belong to Cluster 1.

The UMAP picture therefore exaggerates some overlaps, especially Cluster 3 with Cluster 1 and Cluster 6 with Cluster 1. Sensitivity checks with k = 10 and k = 30 keep the same pattern: PCA neighborhoods stay purer than UMAP neighborhoods. The original clustering was not changed.
"""),
    md("""
## 9.3 Jaccard neighborhood preservation

For every nucleus, compare the 15 PCA neighbors with the 15 UMAP neighbors.

Worked example: 15 neighbors in each space and 10 shared neighbors. The union contains 15 + 15 - 10 = 20 nuclei. Jaccard similarity is 10/20 = 0.50. The fraction of PCA neighbors retained in UMAP is 10/15 = 0.67. Jaccard is stricter because neighbors found only in UMAP also enlarge the union.

Low neighborhood Jaccard means UMAP did not keep the same local neighbors. It does not by itself prove that a Leiden cluster is invalid. There is no universal cutoff for "good" preservation.
"""),
    code("""
print("worked example", summary["jaccard_example"])
print("median Jaccard", round(summary["median_neighborhood_jaccard"], 3))
print("median PCA neighbors retained", round(summary["median_pca_neighbors_retained"], 3))
display(pd.read_csv(FIG / "tables/jaccard_by_cluster.csv").round(3))
display(Markdown("![Jaccard histogram](../figures/09_cluster_separation_and_overlap/previews/jaccard_histogram.png)"))
display(Markdown("![Jaccard by cluster](../figures/09_cluster_separation_and_overlap/previews/jaccard_by_cluster.png)"))
display(Markdown("![UMAP Jaccard](../figures/09_cluster_separation_and_overlap/previews/umap_neighborhood_jaccard.png)"))
display(Markdown("![Spatial Jaccard](../figures/09_cluster_separation_and_overlap/previews/spatial_neighborhood_jaccard.png)"))
"""),
    md("""
The median 15-neighbor Jaccard is 0.034, and the median retained PCA-neighbor fraction is 0.067. UMAP preserves cluster-level visual structure better than it preserves each nucleus's exact PCA neighbor list. Cluster 4 has a higher median Jaccard than the other clusters, but even that value is modest. Low preservation is expected when a 7-dimensional neighborhood is drawn in two dimensions.
"""),
    md("""
## 9.4 Silhouette analysis

For nucleus i:

- a(i) is the mean distance to other nuclei in the same cluster.
- b(i) is the smallest mean distance to nuclei in any other cluster.
- s(i) = (b(i) - a(i)) / max(a(i), b(i)).

A positive silhouette means the nucleus is closer to its own cluster than to the nearest alternative cluster. A value near 0 means the nucleus sits near a boundary. A negative value means it is closer to another cluster.

The existing Experiment C mean PCA silhouette was 0.086. The per-nucleus calculation here recovers that mean. Leiden optimizes graph communities. It does not optimize silhouette. A low silhouette does not automatically invalidate a Leiden cluster, especially when morphology varies continuously.
"""),
    code("""
print("mean PCA silhouette", round(summary["mean_silhouette_pca"], 3))
print("percent negative", round(summary["pct_negative_silhouette_pca"], 1))
display(pd.read_csv(FIG / "tables/silhouette_pca_by_cluster.csv").round(3))
display(Markdown("![Silhouette plot](../figures/09_cluster_separation_and_overlap/previews/silhouette_pca_plot.png)"))
display(Markdown("![Silhouette by cluster](../figures/09_cluster_separation_and_overlap/previews/silhouette_pca_by_cluster.png)"))
"""),
    md("""
Cluster 1 has a negative median silhouette and 61.9% negative values. Its most common nearest alternative is Cluster 6. Cluster 3 has a positive median silhouette, and 75.1% of Cluster 3 nuclei have Cluster 0 as the nearest alternative cluster. That is consistent with Cluster 3 being closer to Cluster 0 than to Cluster 1 in PCA space, even though UMAP places many Cluster 3 points near Cluster 1.
"""),
    md("""
## 9.5 Focused analysis of Clusters 0, 1, and 3

Cluster 3 is not assumed to contain two subtypes. The PCA neighbor fractions are used only to describe neighborhood patterns.

Descriptive categories:

- Cluster 3 core: own-cluster neighbor fraction at or above the Cluster 3 75th percentile, without a high Cluster 0 or Cluster 1 neighbor fraction.
- High Cluster 0 neighborhood: Cluster 0 neighbor fraction at least max(75th percentile, 2/15) and greater than the Cluster 1 fraction.
- High Cluster 1 neighborhood: the analogous Cluster 1 rule.
- Intermediate: the remaining Cluster 3 nuclei.
"""),
    code("""
print("Cluster 3 n", summary["cluster3_n"])
print("categories", summary["cluster3_categories"])
print("median PCA neighbor fractions C0/C1/C3",
      round(summary["cluster3_median_pca_neighbor_fraction_c0"], 3),
      round(summary["cluster3_median_pca_neighbor_fraction_c1"], 3),
      round(summary["cluster3_median_pca_neighbor_fraction_c3"], 3))
print("median UMAP neighbor fractions C0/C1/C3",
      round(summary["cluster3_median_umap_neighbor_fraction_c0"], 3),
      round(summary["cluster3_median_umap_neighbor_fraction_c1"], 3),
      round(summary["cluster3_median_umap_neighbor_fraction_c3"], 3))
display(pd.read_csv(FIG / "tables/cluster_013_cliffs_delta.csv").round(3))
display(Markdown("![Cluster 3 PCA scatter](../figures/09_cluster_separation_and_overlap/previews/cluster3_pca_neighbor_scatter.png)"))
display(Markdown("![Cluster 3 UMAP scatter](../figures/09_cluster_separation_and_overlap/previews/cluster3_umap_neighbor_scatter.png)"))
display(Markdown("![Violins](../figures/09_cluster_separation_and_overlap/previews/cluster_013_violins.png)"))
display(Markdown("![Heatmap](../figures/09_cluster_separation_and_overlap/previews/cluster_013_median_heatmap.png)"))
display(Markdown("![UMAP 0 1 3](../figures/09_cluster_separation_and_overlap/previews/umap_clusters_0_1_3.png)"))
display(Markdown("![Small multiples](../figures/09_cluster_separation_and_overlap/previews/umap_small_multiples.png)"))
display(pd.read_csv(FIG / "tables/montage_object_ids.csv"))
for stem in [
    "cluster0_core_montage",
    "cluster1_core_montage",
    "cluster3_core_montage",
    "cluster3_high_c0_montage",
    "cluster3_high_c1_montage",
]:
    display(Markdown(f"![{stem}](../figures/09_cluster_separation_and_overlap/previews/{stem}.png)"))
"""),
    md("""
### Cluster 3 interpretation

Most Cluster 3 nuclei have a Cluster 3-dominated PCA neighborhood: the median Cluster 3 neighbor fraction is 0.933, and the median Cluster 0 and Cluster 1 fractions are both 0. The descriptive categories still find 1,560 core nuclei, 529 with relatively high Cluster 0 neighbors, 447 with relatively high Cluster 1 neighbors, and 840 intermediate nuclei. That is a mixed pattern with a large core, not evidence of two clean subtypes.

Feature comparisons support a different reading from the UMAP picture. Cluster 3 is closer to Cluster 0 in shape: both have high circularity and moderate eccentricity. Cluster 1 is the elongated group. Cluster 3 is larger than Cluster 0, has lower hematoxylin OD, and higher Haralick entropy. Cliff's delta is a descriptive effect size. Small p-values are not treated as independent evidence, because nuclei from one specimen are spatially correlated.

The apparent UMAP overlap of Cluster 3 with Clusters 0 and 1 is therefore stronger in the two-dimensional projection than in the PCA neighborhood graph used for Leiden. Some boundary mixing exists in PCA space, but it is much smaller than the UMAP mixing.

Montage examples should be inspected in Napari by object ID. Unusual outlines, very small masks, or merged profiles can create intermediate measurements. The montages show the H&E crop and the nuclear boundary at a constant 30 µm crop size.
"""),
    md("""
## 9.6 Limits and takeaway

These measurements describe one specimen, two ROIs, and one saved embedding. Neighborhood mixing and silhouette are computational summaries. They do not establish cell identities.

**Takeaway.** The seven Experiment C clusters are more separated in PCA neighbor space than the UMAP plot suggests. Cluster 3 is mainly a round-to-oval group with a Cluster 3 core. Its visual overlap with Cluster 1 on UMAP is largely a projection effect. Manual review is still needed before any supervised model is trained.
"""),
]


NOTEBOOK_10 = [
    md("""
# 10. Manual annotation and quality control

The goal is to prepare independent human-reviewed morphology labels for a later Random Forest experiment. Pathologist-confirmed tumor or immune-cell labels are not available. This notebook does not invent those identities.

Nuclear thumbnails and H&E context images shown here are confidential unpublished research images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

The provisional morphology categories are:

1. Small round dark nucleus
2. Large round or oval nucleus
3. Elongated or spindle-shaped nucleus
4. Uncertain or ambiguous morphology
5. Artifact or segmentation failure

Segmentation quality is stored separately, because a nucleus can be morphologically readable and still have an incomplete mask.
"""),
    md("""
## 10.1 Why blinded review matters

If Leiden colors, UMAP cluster IDs, or calculated eccentricity values are visible during annotation, the reviewer may unconsciously copy the algorithm. Blinded review mode hides those algorithm outputs. Exploratory Napari viewing remains available in a separate launch.
"""),
    code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
ANN = ROOT / "results/annotations/nuclear_morphology"
plan_path = ANN / "sampling_plan.json"
if plan_path.exists():
    plan = json.loads(plan_path.read_text())
    print(json.dumps(plan, indent=2))
    display(pd.read_csv(ANN / "pilot_random_nuclei.csv").groupby("roi_id").size().rename("pilot_n"))
    print("supplemental", len(pd.read_csv(ANN / "supplemental_review_nuclei.csv")))
    print("repeat blinded", len(pd.read_csv(ANN / "repeat_blinded_nuclei.csv")))
else:
    print("Sampling tables are local. Run scripts/prepare_annotation_sets.py.")
current = ANN / "annotations_current.csv"
if current.exists():
    annotations = pd.read_csv(current)
    print("reviewed nuclei", len(annotations))
    display(annotations.morphology_annotation.value_counts())
    display(annotations.segmentation_qc.value_counts())
else:
    print("No reviewed morphology annotations are stored yet. Frequencies will be counted after manual review.")
"""),
    md("""
## 10.2 Sampling plan

The pilot set contains 100 nuclei, 50 from each ROI, drawn by spatially distributed random sampling across an 8 by 8 block grid. The sample does not use Leiden IDs, area, eccentricity, or staining to propose a class.

A supplemental review set of unusual masks and extreme sizes is kept separate from the random evaluation population. A repeated blinded subset of 20 pilot nuclei is reserved for later intra-reviewer agreement.

These counts are planning targets for a first review, not statistically established sample-size requirements. A later expansion to about 300 to 600 reviewed nuclei will depend on class availability and reviewer consistency.
"""),
    md("""
## 10.3 Spatial blocks and leakage

Each nucleus receives a spatial block ID from its ROI centroid. A checkerboard of blocks is reserved for evaluation before model development.

Randomly splitting neighboring nuclei between training and testing can overestimate performance. Nearby nuclei share staining, sectioning, and tissue architecture, so the test set would not be independent.

After a repeated blinded pass, intra-reviewer agreement can be measured with percent agreement and Cohen's kappa. Kappa compares observed agreement with the agreement expected from the two label frequencies. No agreement statistics are reported here because the repeated review has not been done.
"""),
    md("""
## 10.4 Launching annotation

```bash
conda activate napari-env
python scripts/prepare_annotation_sets.py
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set pilot_random
```

The annotation dock shows the object ID, ROI, and an enlarged H&E crop. Morphology and segmentation QC are separate fields. Save writes incrementally to a local file keyed by `object_id`. Revising a nucleus updates the current table and appends a history record. Duplicate rows are not created.

Keyboard shortcuts: 1-5 choose morphology, A sets acceptable segmentation QC, arrows move, S saves, Ctrl+Z undoes.

Annotations stay in `results/annotations/nuclear_morphology/` and are not added to Git until reviewed.
"""),
    md("""
## 10.5 Tissue-fold review

ROI 2 contains a visible dark linear region. Dark staining alone is not enough to call a fold.

```bash
conda activate napari-env
python scripts/annotate_tissue_fold.py --roi ROI_2 --notes "Reviewed suspected fold"
```

Draw polygons around the suspected fold, then close the viewer. After a reviewed mask exists, nuclei overlapping the mask by at least 25% can be excluded in a sensitivity analysis. Baseline tables stay unchanged.
"""),
    md("""
## 10.6 How segmentation errors can affect later measurements

- Partial masks shrink area and equivalent diameter.
- Partial or irregular masks change eccentricity, circularity, and solidity.
- Including background or neighboring cytoplasm can change hematoxylin and eosin summaries.
- Texture features depend on the pixels inside the mask, so a bad outline changes Haralick values.
- Leiden clustering uses those features, so segmentation errors can move a nucleus across a computational boundary.
- A future Random Forest trained on human morphology labels will also inherit those mask errors unless unacceptable masks are excluded.

Once review exists, the QC summary should count acceptable masks, partial masks, merged nuclei, false positives, and the other QC categories. Those counts are not filled in before annotation.
"""),
    md("""
## 10.7 Limits and takeaway

Human morphology labels are still judgments. They are not pathologist-confirmed cell types. Uncertain nuclei and unacceptable masks should be excluded from the first classifier, which also means the classifier will not cover every segmented object.

**Takeaway.** Finish the pilot blinded review before training Random Forest models. Keep morphology labels, segmentation QC, and Leiden cluster IDs as separate pieces of information.
"""),
]


def main() -> None:
    write(NB / "09_cluster_separation_and_overlap.ipynb", NOTEBOOK_09)
    write(NB / "10_manual_annotation_and_quality_control.ipynb", NOTEBOOK_10)


if __name__ == "__main__":
    main()
