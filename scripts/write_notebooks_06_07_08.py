#!/usr/bin/env python3
"""Write notebooks 06, 07, and 08. Tables and figures are loaded at runtime."""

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


# Reuse the previous notebook 06/07 content by importing the earlier writer pieces
# and then appending the new educational sections.
from write_notebooks_06_07 import NOTEBOOK_06 as OLD_06
from write_notebooks_06_07 import NOTEBOOK_07 as OLD_07


NOTEBOOK_06 = OLD_06[:-1] + [
    md("""
## 6.6 Within-cluster morphological heterogeneity

A cluster median answers which features are relatively high or low. It does not describe every nucleus in the cluster. Two groups can share a median and still have very different spreads.

- A violin plot shows the estimated density of a measurement.
- A box plot marks the median and interquartile range (IQR), the range from the 25th to the 75th percentile.
- Median absolute deviation (MAD) is a robust spread measure around the median.
- An empirical cumulative distribution function (ECDF) shows, for each value, the fraction of nuclei at or below that value. Curves that rise in different places indicate shifted distributions. Closely overlapping curves indicate substantial overlap.

The synthetic example below has two populations with similar medians and different variability.
"""),
    code("""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

rng = np.random.default_rng(0)
narrow = rng.normal(10, 0.6, 400)
broad = rng.normal(10, 2.2, 400)
print("medians", float(np.median(narrow)), float(np.median(broad)))
print("IQRs", float(np.subtract(*np.percentile(narrow, [75, 25]))), float(np.subtract(*np.percentile(broad, [75, 25]))))
display(Markdown("![Synthetic median example](../figures/06_cluster_interpretation/previews/synthetic_same_median_different_spread.png)"))
display(pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/cluster_descriptive_pooled.csv").query("feature in ['eccentricity','circularity','area_um2','hematoxylin_od_mean','haralick_contrast']")[["cluster","display_name","n_valid","median","iqr","mad","p05","p95"]].round(3))
display(Markdown("[ROI 1 descriptive table](../figures/06_cluster_interpretation/tables/cluster_descriptive_ROI_1.csv)"))
display(Markdown("[ROI 2 descriptive table](../figures/06_cluster_interpretation/tables/cluster_descriptive_ROI_2.csv)"))
display(Markdown("![Morphology violins](../figures/06_cluster_interpretation/previews/violin_morphology.png)"))
display(Markdown("[Full-resolution morphology violins](../figures/06_cluster_interpretation/heterogeneity/violin_morphology.png)"))
display(Markdown("![Staining violins](../figures/06_cluster_interpretation/previews/violin_staining.png)"))
display(Markdown("![Texture violins](../figures/06_cluster_interpretation/previews/violin_texture.png)"))
display(Markdown("![ROI comparison violins](../figures/06_cluster_interpretation/previews/violin_roi_comparison.png)"))
display(Markdown("![Selected box plots](../figures/06_cluster_interpretation/previews/boxplots_selected_features.png)"))
display(Markdown("![Cluster ECDFs](../figures/06_cluster_interpretation/previews/experiment_C_cluster_ecdf.png)"))
display(Markdown("![Variability heatmap](../figures/06_cluster_interpretation/previews/variability_heatmap.png)"))
display(Markdown("[Annotated variability heatmap](../figures/06_cluster_interpretation/heterogeneity/variability_heatmap_annotated.png)"))
display(pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/cluster_variability_iqr_ratio.csv", index_col=0).round(2))
"""),
    md("""
### Interpretation of within-cluster variation

The violin and ECDF plots show substantial overlap among clusters. Cluster 1 has a high median eccentricity, but its eccentricity distribution is narrower than the pooled population (IQR ratio about 0.50). Its circularity distribution is broader than the pooled population (IQR ratio about 1.51). That combination is consistent with a group whose typical members are elongated, while still containing a range of boundary shapes.

Cluster 4 is heterogeneous for several size and shape measurements. Clusters 0 and 5 are relatively narrow for size. These are distributional observations, not evidence of distinct biological cell types.
"""),
    md("""
## 6.7 Case study: Why does cluster 1 contain both round and elongated nuclei?

The napari review found that cluster 1 is not uniformly elongated. This section checks that observation against the measurements.

Eccentricity is computed from the ellipse fitted to the nuclear mask:

\\[
e = \\sqrt{1 - b^2/a^2}
\\]

where \\(a\\) is the semi-major axis and \\(b\\) is the semi-minor axis. Aspect ratio is \\(a/b\\). The two quantities are mathematically related: higher eccentricity implies higher aspect ratio. Circularity also falls when a profile is elongated, but it also falls when the boundary is irregular. Solidity falls when the mask is concave or incomplete.

The categories below are exploratory geometrical labels only.
"""),
    code("""
c1 = pd.read_csv(ROOT / "results/clustering/eligible_with_clusters.csv")
c1 = c1[c1.leiden_C == 1]
print(c1[["area_um2","equivalent_diameter_um","aspect_ratio","eccentricity","circularity","hematoxylin_od_mean","haralick_contrast","haralick_entropy"]].median().round(3))
print(c1.eccentricity.describe().round(3))
display(pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/cluster1_eccentricity_categories.csv").round(3))
display(pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/cluster1_eccentricity_quantiles.csv").round(3))
display(pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/cluster1_eccentricity_quartile_comparison.csv").round(3))
display(Markdown("![Ellipse examples](../figures/06_cluster_interpretation/previews/ellipse_eccentricity_examples.png)"))
display(Markdown("![Irregular boundary example](../figures/06_cluster_interpretation/previews/irregular_boundary_example.png)"))
display(Markdown("![Ellipsoid section examples](../figures/06_cluster_interpretation/previews/ellipsoid_section_examples.png)"))
display(Markdown("![Cluster 1 shape histograms](../figures/06_cluster_interpretation/previews/cluster1_shape_histograms.png)"))
display(Markdown("![Cluster 1 density plots](../figures/06_cluster_interpretation/previews/cluster1_shape_density.png)"))
display(Markdown("![Cluster 1 categories by ROI](../figures/06_cluster_interpretation/previews/cluster1_eccentricity_categories_by_roi.png)"))
display(Markdown("![Cluster 1 eccentricity continuum](../figures/06_cluster_interpretation/previews/cluster1_eccentricity_continuum.png)"))
for key in ["nearly_circular", "mildly_elongated", "moderately_elongated", "highly_elongated", "very_highly_elongated"]:
    display(Markdown(f"![{key}](../figures/06_cluster_interpretation/previews/cluster1_gallery_{key}.png)"))
    display(Markdown(f"[Full-resolution {key} gallery](../figures/06_cluster_interpretation/cluster1/cluster1_gallery_{key}.png)"))
"""),
    md("""
### What the cluster 1 measurements show

Recalculated cluster 1 medians remain: 5,031 nuclei, area 15.01 µm², diameter 4.37 µm, aspect ratio 1.861, eccentricity 0.843, circularity 0.823.

Using the exploratory eccentricity categories:

- Nearly circular, eccentricity < 0.40: 3 nuclei, 0.06%
- Mildly elongated, 0.40 to < 0.70: 304 nuclei, 6.04%
- Moderately elongated, 0.70 to < 0.85: 2,362 nuclei, 46.95%
- Highly elongated, 0.85 to < 0.95: 1,975 nuclei, 39.26%
- Very highly elongated, ≥ 0.95: 387 nuclei, 7.69%

Nuclei that look nearly circular by eye are uncommon under the eccentricity < 0.40 rule. Many oval profiles fall in the mildly or moderately elongated categories. The continuum gallery shows a gradual change from rounder or irregular profiles to clearly elongated profiles. The histograms do not show a clean second peak of nearly circular nuclei.

The lowest and highest eccentricity quartiles also differ in staining and texture. The high-eccentricity quartile has lower median hematoxylin OD and contrast. Those shape groups therefore do not share identical staining and texture. Eccentricity, aspect ratio, and circularity remain strongly correlated, so their differences are not independent discoveries.

Possible explanations, none of which is established as the sole cause:

1. Leiden uses several measurements at once, so shape can vary inside a cluster.
2. An elongated 3D nucleus can produce round, oval, or elongated 2D profiles depending on sectioning plane. The ellipsoid figure is only a geometrical illustration.
3. A computational cluster can contain more than one biological population.
4. Irregular, merged, or partial masks can change circularity and solidity.
5. Nuclear shape in tissue may vary continuously, while Leiden draws discrete borders.

The current data demonstrate continuous shape variation inside cluster 1. They do not identify the cells.
"""),
    md("""
## 6.8 Visualizing continuous morphological features on UMAP

These plots use the saved Experiment C UMAP coordinates. The embedding was not recomputed. Color shows the original measurement. Color limits use the pooled 1st and 99th percentiles and are disclosed on the overview figures. UMAP can distort distances, so gradients should be checked against the original measurements and PCA space. A color gradient is not a biological trajectory.
"""),
    code("""
display(Markdown("![UMAP Leiden reference](../figures/06_cluster_interpretation/previews/umap_leiden_reference.png)"))
display(Markdown("![UMAP ROI reference](../figures/06_cluster_interpretation/previews/umap_roi_reference.png)"))
display(Markdown("![UMAP morphology overview](../figures/06_cluster_interpretation/previews/umap_overview_morphology.png)"))
display(Markdown("![UMAP staining overview](../figures/06_cluster_interpretation/previews/umap_overview_staining.png)"))
display(Markdown("![UMAP texture overview](../figures/06_cluster_interpretation/previews/umap_overview_texture.png)"))
display(Markdown("![UMAP quality overview](../figures/06_cluster_interpretation/previews/umap_overview_quality.png)"))
display(Markdown("![Cluster 1 feature UMAPs](../figures/06_cluster_interpretation/previews/umap_cluster1_feature_views.png)"))
display(Markdown("[Full-resolution cluster 1 UMAP views](../figures/06_cluster_interpretation/umap_features/umap_cluster1_feature_views.png)"))
"""),
    md("""
Cluster 1 occupies a connected region of the Experiment C UMAP. Eccentricity, hematoxylin OD, contrast, and neighborhood stability change gradually across that region rather than forming isolated islands. That pattern is consistent with continuous morphological variation. It is not evidence of a developmental trajectory.

Continue with [07_stability_and_validation.ipynb](07_stability_and_validation.ipynb) and [08_leiden_resolution_analysis.ipynb](08_leiden_resolution_analysis.ipynb).
"""),
    md("""
## 6.9 Limits and takeaway

Median heatmaps remain useful, but they hide within-cluster distributions. Cluster 1 is enriched for elongated nuclei and still contains oval and irregular profiles. Nearly circular cluster 1 nuclei are rare by the eccentricity < 0.40 definition.

**Takeaway.** Discrete Leiden labels sit on top of continuous nuclear measurements. Visual review of masks is necessary, and the measurements should be inspected as distributions.
"""),
]


NOTEBOOK_07 = OLD_07[:-1] + [
    md("""
## 7.13 Shape and clustering stability

Neighborhood stability asks whether a nucleus remains grouped with its PCA neighbors. Membership retention asks whether it stays in a suitably matched version of its baseline cluster. These measurements can disagree: a nucleus can keep its local neighbors even when the global cluster ID changes.

The associations below are descriptive. The same features contributed to the clustering graph, so they are not independent biological validation.
"""),
    code("""
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/stability_feature_spearman.csv").query("scope == 'pooled' or cluster == 1").round(3))
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/retention_by_cluster.csv"))
display(Markdown("![Stability versus features](../figures/07_stability_and_validation/previews/stability_vs_features_pooled.png)"))
display(Markdown("![Cluster 1 stability by eccentricity](../figures/07_stability_and_validation/previews/cluster1_stability_by_eccentricity.png)"))
display(Markdown("![Stability versus retention](../figures/07_stability_and_validation/previews/stability_vs_retention.png)"))
"""),
    md("""
Pooled Spearman correlations between neighborhood stability and the listed shape or staining features are weak. Inside cluster 1 the pattern is stronger: more elongated nuclei have higher neighborhood stability (ρ ≈ 0.46) and higher membership retention. The high-eccentricity quartile has median stability 0.956 and median retention 0.667, compared with 0.822 and 0.222 in the low-eccentricity quartile.

Cluster 1 median membership retention is 0.444 across 9 adequately matched runs. Clusters 5 and 6 have high conditional retention, but only 2 and 1 adequately matched runs contribute. Those values are not strong evidence of stable cluster identity.

The more elongated members of cluster 1 are the more stable members in this dataset. That does not prove they are a separate cell type.
"""),
    md("""
## 7.14 Updated recommendation

Keep the baseline resolution 0.5 partition for now. Cluster 1 heterogeneity and the resolution sweep in notebook 08 should be reviewed before any change to the working Leiden resolution. Supervised classification still needs reviewed labels.
"""),
]


NOTEBOOK_08 = [
    md("""
# 8. Leiden resolution analysis

The baseline Experiment C partition uses 16 features, 7 principal components, 15 neighbors, resolution 0.5, and seed 42. Seven principal components and seven clusters are coincidental. Leiden does not require a predetermined cluster number.

Any H&E images shown here are confidential unpublished research images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

Previous notebooks: [06_cluster_interpretation.ipynb](06_cluster_interpretation.ipynb), [07_stability_and_validation.ipynb](07_stability_and_validation.ipynb).
"""),
    md("""
## 8.1 Why resolution matters

The resolution parameter changes how readily Leiden splits communities. Higher resolution generally produces more clusters. The number of clusters can still vary across random seeds. Resolution is not the same as the neighbor count or the number of principal components.

Too low a resolution can hide useful morphological variation. Too high a resolution can create unstable subdivisions. More clusters do not automatically mean more biological information. A one-cluster solution can look reproducible without being informative.
"""),
    code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
metrics = pd.read_csv(ROOT / "figures/08_leiden_resolution_analysis/tables/resolution_sweep_metrics.csv")
summary = json.loads((ROOT / "results/resolution_sweep/resolution_sweep_summary.json").read_text())
print("graph checksum", summary["graph_checksum"], "matches baseline", summary["matches_baseline"])
print("silhouette sample", summary["silhouette_sample"])
display(metrics[["resolution","n_clusters_median","n_clusters_min","n_clusters_max","mean_pairwise_ari","median_pairwise_ari","median_silhouette","seed42_n_clusters","small_cluster_pct_1pct_median","small_cluster_pct_5pct_median"]].round(3))
display(Markdown("![Resolution sweep summary](../figures/08_leiden_resolution_analysis/previews/resolution_sweep_summary.png)"))
display(Markdown("[Full-resolution sweep summary](../figures/08_leiden_resolution_analysis/sweep/resolution_sweep_summary.png)"))
display(Markdown("![UMAP resolution comparison](../figures/08_leiden_resolution_analysis/previews/umap_resolution_comparison.png)"))
"""),
    md("""
### Sweep interpretation

The neighborhood graph checksum matches the baseline. Resolution 0.50 seed 42 still produces the saved 7-cluster partition. Across seeds, the median number of clusters at resolution 0.50 is 6, so seed 42 is not identical to every alternative seed.

Resolution 0.10 is not a useful reference: several seeds produce a single cluster, and the median pairwise ARI is 0. Resolution 0.20 produces 2 clusters and a higher mean ARI, but it collapses most morphological distinctions. Resolutions 0.25 and 0.30 are less stable. Resolution 0.40 produces a median of 5 clusters with mean ARI 0.395. Resolution 0.70 produces more clusters with mean ARI 0.418 and lower silhouette.

Silhouette falls as resolution increases. That is expected when communities become finer and less separated. It is not a reason to choose the lowest resolution.
"""),
    md("""
## 8.2 Clustering trees

A clustering tree places resolutions from low to high. Each node is a cluster at one resolution. Node size represents nucleus count. Edges represent shared nuclei between adjacent resolutions. Edge width follows the shared count. Weak flows below 8% of the source cluster are hidden in the figure; the unfiltered table is saved.

This tree is not a model of cell development or differentiation. Cluster numbers are arbitrary and can change from one resolution to the next. Leiden partitions are also not guaranteed to form a strict hierarchy: clusters can split, merge, or reorganize.
"""),
    code("""
display(Markdown("![Clustering tree](../figures/08_leiden_resolution_analysis/previews/clustering_tree_seed42.png)"))
display(Markdown("[Full-resolution clustering tree](../figures/08_leiden_resolution_analysis/trees/clustering_tree_seed42.png)"))
display(Markdown("![Tree colored by eccentricity](../figures/08_leiden_resolution_analysis/previews/tree_median_eccentricity.png)"))
display(Markdown("![Baseline cluster trace](../figures/08_leiden_resolution_analysis/previews/baseline_cluster_trace.png)"))
display(pd.read_csv(ROOT / "figures/08_leiden_resolution_analysis/tables/baseline_cluster_trace.csv").round(2))
display(pd.read_csv(ROOT / "figures/08_leiden_resolution_analysis/tables/cross_seed_branch_summary.csv").round(3))
display(Markdown("[Unfiltered flow table](../figures/08_leiden_resolution_analysis/tables/clustering_tree_flows.csv)"))
"""),
    md("""
### Tree interpretation, including clusters 1, 5, and 6

At seed 42, baseline cluster 1 remains largely together at lower resolutions: at least 97% of its nuclei share one destination from resolution 0.20 through 0.40. Above 0.50 it begins to split.

Baseline cluster 5 is mostly absorbed at lower resolutions. At resolution 0.30, 99.8% of cluster 5 nuclei join a destination whose median eccentricity is 0.591, close to the rounder population rather than the elongated one. At resolution 0.40, 84.4% join a destination with median eccentricity 0.569. That is consistent with absorption into a rounder group, but it is not a cell-type assignment.

Baseline cluster 6 is less persistent. At resolution 0.20 only 66.6% share the largest destination.

Cross-seed summaries show that strong adjacent-resolution flows are common, but the number of strong branches changes with seed. A tree from one seed should not be treated as the only possible history of the partition.
"""),
    md("""
## 8.3 Candidate resolutions

The candidates below are compared without changing the baseline.
"""),
    code("""
display(pd.read_csv(ROOT / "figures/08_leiden_resolution_analysis/tables/candidate_resolution_summary.csv").round(3))
for res in ["0.30", "0.40", "0.50", "0.70"]:
    display(Markdown(f"### Resolution {res}"))
    display(pd.read_csv(ROOT / f"figures/08_leiden_resolution_analysis/tables/candidate_res_{res}_composition.csv").round(3))
    display(Markdown(f"![Heatmap {res}](../figures/08_leiden_resolution_analysis/previews/heatmap_res_{res}.png)"))
    display(Markdown(f"![Composition {res}](../figures/08_leiden_resolution_analysis/previews/composition_res_{res}.png)"))
    display(Markdown(f"![Spatial {res}](../figures/08_leiden_resolution_analysis/previews/spatial_res_{res}.png)"))
"""),
    md("""
Resolution 0.30 seed 42 has 3 clusters. One of them is a small pale, high-eccentricity group. The two large groups differ in elongation and staining, but the partition is less stable across seeds.

Resolution 0.40 seed 42 has 5 clusters. It retains an elongated group, a paler lower-contrast group, a darker high-contrast group, and a small pale group of 89 nuclei. Mean ARI is 0.395, lower than the baseline 0.431.

Resolution 0.70 is a finer partition. It can reveal additional subdivisions, but silhouette is lower and some of those subdivisions may be seed-dependent.

**Recommendation.** Keep resolution 0.50 as the working baseline. Use 0.40 as a broader comparison partition and 0.70 as a finer comparison partition. Do not change the baseline in this iteration. Do not choose a resolution only because it maximizes ARI, silhouette, or the ROI difference.
"""),
    md("""
## 8.4 Limits

The sweep uses one specimen, one feature set, and one fixed graph. Stability and silhouette describe computational partitions. They do not establish cell identities.
"""),
]


def main() -> None:
    write(NB / "06_cluster_interpretation.ipynb", NOTEBOOK_06)
    write(NB / "07_stability_and_validation.ipynb", NOTEBOOK_07)
    write(NB / "08_leiden_resolution_analysis.ipynb", NOTEBOOK_08)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    main()
