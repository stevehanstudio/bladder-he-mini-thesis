#!/usr/bin/env python3
"""Write educational notebooks 06 and 07. Tables and figures are loaded at runtime."""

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


NOTEBOOK_06 = [
    md("""
# 6. Cluster interpretation

This notebook interprets the saved Experiment C Leiden clusters. It does not change the baseline partition, train a classifier, or assign biological cell types.

Nuclear galleries and H&E context images shown here are confidential unpublished research images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

The two ROIs are selected fields from one specimen. Cluster percentages describe these fields only.

Previous notebook: [05_umap_leiden_clustering.ipynb](05_umap_leiden_clustering.ipynb).  
Stability, composition robustness, and texture QC continue in [07_stability_and_validation.ipynb](07_stability_and_validation.ipynb).
"""),
    md("""
## 6.1 Load saved results

Nuclei are keyed by `object_id` and by `roi_id` plus `label`. See [docs/data_model.md](../docs/data_model.md).
"""),
    code("""
from pathlib import Path
import sys
import json
import pandas as pd
from IPython.display import display, Markdown, Image as IPImage

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
from he_mini.display_names import display_name

clustered = pd.read_csv(ROOT / "results/clustering/eligible_with_clusters.csv")
summary = json.loads((ROOT / "results/interpretation/interpretation_summary.json").read_text())
raw = pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/experiment_C_raw_medians.csv", index_col=0)
comp = pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/experiment_C_roi_composition.csv")
print("eligible nuclei", len(clustered))
print(clustered.roi_id.value_counts().to_dict())
print("experiment C clusters", sorted(clustered.leiden_C.unique()))
"""),
    md("""
## 6.2 How to read the heatmap

**Research question.** Which measured features distinguish the Experiment C clusters?

**Computational approach.** For each feature, values were transformed with the same `log1p` rules used in clustering when applicable, then standardized on the pooled eligible nuclei from both ROIs. Each heatmap cell is the median standardized value in that cluster.

- Rows are features, grouped into nuclear morphology, staining and intensity, and Haralick texture.
- Columns are Leiden clusters, labeled with nucleus counts and percentages.
- Blue means below the pooled mean, white means near the pooled mean, and red means above the pooled mean.
- Standardized values allow comparison across different measurement units. Raw medians are still required for biological reading.

Features marked `[A]`, `[B]`, or `[C]` were clustering inputs for those experiments. Features marked `[interp.]` are shown only for interpretation. Color limits are clipped at ±1.5 for display. The underlying measurements are unchanged.

A clean presentation heatmap and an annotated heatmap are both saved.
"""),
    code("""
display(raw.rename(columns=display_name).round(3))
display(Markdown("![Experiment C heatmap](../figures/06_cluster_interpretation/previews/experiment_C_pooled_heatmap.png)"))
display(Markdown("[Full-resolution heatmap](../figures/06_cluster_interpretation/heatmaps/experiment_C_pooled_heatmap.png)"))
display(Markdown("[Annotated heatmap](../figures/06_cluster_interpretation/heatmaps/experiment_C_pooled_heatmap_annotated.png)"))
display(Markdown("[Hierarchical clustering heatmap](../figures/06_cluster_interpretation/heatmaps/experiment_C_clustered_heatmap.png)"))
"""),
    md("""
### Heatmap interpretation

The strongest visual contrasts are:

- Clusters 0 and 5 are small, circular, and darkly stained.
- Cluster 1 is elongated, with high eccentricity and aspect ratio and low circularity.
- Cluster 2 is similar in size and roundness to cluster 0, but has lower hematoxylin OD and much lower contrast.
- Cluster 3 is larger and round, with high contrast and the highest entropy.
- Clusters 4 and 6 are large and lightly stained. Cluster 4 is more elongated and has very low contrast.

These are measurement patterns. They are not confirmed cell types.
"""),
    md("""
## 6.3 How to read the dot plot

Dot color is the median standardized feature value. Dot area is the percentage of nuclei in that cluster above the pooled 75th percentile of that feature.

For a continuous feature with no ties, about 25% of all nuclei lie above the pooled 75th percentile. A 25% reference dot is therefore a useful visual baseline. This is different from a conventional single-cell RNA-seq marker-expression dot plot, where color and size usually describe gene detection and mean expression.

A small dot does not necessarily mean a feature is biologically unimportant. A cluster of unusually small nuclei can have a very small upper-quartile dot for nuclear area.

Example: if a cluster of elongated nuclei shows a large red dot for eccentricity, that means the cluster median eccentricity is high and many of its nuclei lie above the pooled 75th percentile. In this dataset, cluster 1 is the main elongated group.

The lower-quartile dot plot is retained as a secondary figure. It highlights unusually low measurements that the upper-quartile plot can hide.
"""),
    code("""
display(Markdown("![Upper-quartile dot plot](../figures/06_cluster_interpretation/previews/experiment_C_upper_quartile_dotplot.png)"))
display(Markdown("[Full-resolution upper-quartile dot plot](../figures/06_cluster_interpretation/dotplots/experiment_C_upper_quartile_dotplot.png)"))
display(Markdown("![Lower-quartile dot plot](../figures/06_cluster_interpretation/previews/experiment_C_lower_quartile_dotplot.png)"))
display(Markdown("[Full-resolution lower-quartile dot plot](../figures/06_cluster_interpretation/dotplots/experiment_C_lower_quartile_dotplot.png)"))
"""),
    md("""
## 6.4 Cluster composition within each ROI

Within-ROI percentages use the eligible clustered nuclei in that ROI as the denominator:

- ROI 1: 10,573
- ROI 2: 11,040

These are not patient-level replicates, so the plots are descriptive.
"""),
    code("""
display(comp.round(2))
print("ROI 1 percentages sum", round(comp.roi1_pct.sum(), 6))
print("ROI 2 percentages sum", round(comp.roi2_pct.sum(), 6))
display(Markdown("![Grouped percentages](../figures/06_cluster_interpretation/previews/experiment_C_grouped_percentages.png)"))
display(Markdown("[Full-resolution grouped percentages](../figures/06_cluster_interpretation/composition/experiment_C_grouped_percentages.png)"))
display(Markdown("![Percentage-point differences](../figures/06_cluster_interpretation/previews/experiment_C_percentage_point_difference.png)"))
"""),
    md("""
The largest baseline within-ROI differences are cluster 1, which is more common in ROI 1, and clusters 2 and 5, which are more common in ROI 2. Notebook 07 asks whether those differences persist across Leiden seeds.
"""),
    md("""
## 6.5 Individual Experiment C clusters

The descriptions below use measured medians, heatmaps, dot plots, and galleries. Names are morphology-based. Possible resemblances to lymphocytes, fibroblasts, endothelial cells, smooth-muscle cells, epithelial cells, or segmentation artifacts are hypotheses only.
"""),
    code("""
sizes = clustered.leiden_C.value_counts().sort_index()
rows = []
for cluster, n in sizes.items():
    rec = {
        "cluster": int(cluster),
        "n": int(n),
        "pct_all": 100.0 * n / len(clustered),
        "pct_ROI_1": float(comp.loc[comp.cluster == cluster, "roi1_pct"].iloc[0]),
        "pct_ROI_2": float(comp.loc[comp.cluster == cluster, "roi2_pct"].iloc[0]),
    }
    rec.update(raw.loc[cluster, ["area_um2", "equivalent_diameter_um", "circularity", "eccentricity", "aspect_ratio", "hematoxylin_od_mean", "haralick_contrast", "haralick_entropy"]].to_dict())
    rows.append(rec)
display(pd.DataFrame(rows).round(3))
"""),
    md("""
### Cluster 0 — small, round, darkly stained nuclei with higher texture contrast

- Count: 5,064 nuclei, 23.4% of eligible nuclei
- Within ROI 1: 23.3%; within ROI 2: 23.6%
- Median area 12.38 µm², diameter 3.97 µm, circularity 0.960, eccentricity 0.630
- Median hematoxylin OD 0.071, contrast 13.06, entropy 6.92

This group could resemble small dark nuclei, including lymphocyte-like profiles, but staining intensity alone does not identify immune cells. Partial segmentation could also shrink apparent size.

![Cluster 0 gallery](../figures/06_cluster_interpretation/previews/cluster_0_pca_representative.png)

[Random gallery](../figures/06_cluster_interpretation/galleries/cluster_0_random.png), [PCA representatives](../figures/06_cluster_interpretation/galleries/cluster_0_pca_representative.png), [tissue context](../figures/06_cluster_interpretation/galleries/cluster_0_context.png)

Confidence is moderate for the measurement pattern and low for any cell-type name. Stability details are in notebook 07.
"""),
    md("""
### Cluster 1 — elongated nuclei with high eccentricity and aspect ratio

- Count: 5,031 nuclei, 23.3% of eligible nuclei
- Within ROI 1: 28.8%; within ROI 2: 18.0%
- Median area 15.01 µm², diameter 4.37 µm, circularity 0.823, eccentricity 0.843, aspect ratio 1.86
- Median hematoxylin OD 0.051, contrast 9.60

Elongated nuclear profiles can resemble fibroblasts, endothelial cells, or smooth-muscle cells in tissue sections. They can also arise from merged neighboring masks. The ROI 1 enrichment is a descriptive composition difference, not a confirmed stromal expansion.

![Cluster 1 versus 4](../figures/06_cluster_interpretation/previews/compare_C1_C4.png)

[Random gallery](../figures/06_cluster_interpretation/galleries/cluster_1_random.png), [PCA representatives](../figures/06_cluster_interpretation/galleries/cluster_1_pca_representative.png), [tissue context](../figures/06_cluster_interpretation/galleries/cluster_1_context.png)
"""),
    md("""
### Cluster 2 — small, relatively round nuclei with lower hematoxylin staining and texture contrast

- Count: 4,159 nuclei, 19.2% of eligible nuclei
- Within ROI 1: 14.9%; within ROI 2: 23.4%
- Median area 13.00 µm², diameter 4.07 µm, circularity 0.952, eccentricity 0.633
- Median hematoxylin OD 0.050, contrast 6.41, entropy 6.47

Cluster 0 versus cluster 2 is the clearest staining and texture contrast among nuclei of similar size. Paler staining can reflect chromatin appearance, sectioning, or local stain variation.

![Cluster 0 versus 2](../figures/06_cluster_interpretation/previews/compare_C0_C2.png)

[Random gallery](../figures/06_cluster_interpretation/galleries/cluster_2_random.png), [PCA representatives](../figures/06_cluster_interpretation/galleries/cluster_2_pca_representative.png), [tissue context](../figures/06_cluster_interpretation/galleries/cluster_2_context.png)
"""),
    md("""
### Cluster 3 — larger, relatively round nuclei with greater texture complexity

- Count: 3,376 nuclei, 15.6% of eligible nuclei
- Within ROI 1: 18.0%; within ROI 2: 13.3%
- Median area 15.84 µm², diameter 4.49 µm, circularity 0.966, eccentricity 0.582
- Median hematoxylin OD 0.056, contrast 13.01, entropy 7.25

Larger round nuclei can resemble epithelial profiles, but size and roundness are not sufficient for that assignment. High entropy indicates more diverse gray-level pairs inside the mask.

[Random gallery](../figures/06_cluster_interpretation/galleries/cluster_3_random.png), [PCA representatives](../figures/06_cluster_interpretation/galleries/cluster_3_pca_representative.png), [tissue context](../figures/06_cluster_interpretation/galleries/cluster_3_context.png)
"""),
    md("""
### Cluster 4 — larger, elongated, lightly stained nuclei

- Count: 1,537 nuclei, 7.1% of eligible nuclei
- Within ROI 1: 4.7%; within ROI 2: 9.4%
- Median area 21.10 µm², diameter 5.18 µm, circularity 0.851, eccentricity 0.826, aspect ratio 1.78
- Median hematoxylin OD 0.026, contrast 2.66, entropy 5.52

This is the palest and lowest-contrast group. Light staining can reflect genuine nuclear appearance, pale tissue, or a fold-adjacent region. No definitive stromal identity is assigned.

[Random gallery](../figures/06_cluster_interpretation/galleries/cluster_4_random.png), [PCA representatives](../figures/06_cluster_interpretation/galleries/cluster_4_pca_representative.png), [tissue context](../figures/06_cluster_interpretation/galleries/cluster_4_context.png)
"""),
    md("""
### Cluster 5 — very small, circular, darkly stained nuclei

- Count: 1,355 nuclei, 6.3% of eligible nuclei
- Within ROI 1: 3.8%; within ROI 2: 8.6%
- Median area 11.83 µm², diameter 3.88 µm, circularity 0.977, eccentricity 0.488, aspect ratio 1.15
- Median hematoxylin OD 0.075, contrast 9.41

These are the smallest and roundest profiles. They could resemble tightly packed small nuclei or under-segmented fragments. Notebook 07 shows that this cluster is poorly recovered by one-to-one seed matching, often because its nuclei are absorbed into a larger group.

![Cluster 0 versus 5](../figures/06_cluster_interpretation/previews/compare_C0_C5.png)

[Random gallery](../figures/06_cluster_interpretation/galleries/cluster_5_random.png), [PCA representatives](../figures/06_cluster_interpretation/galleries/cluster_5_pca_representative.png), [tissue context](../figures/06_cluster_interpretation/galleries/cluster_5_context.png)
"""),
    md("""
### Cluster 6 — large, relatively lightly stained nuclei

- Count: 1,091 nuclei, 5.0% of eligible nuclei
- Within ROI 1: 6.4%; within ROI 2: 3.7%
- Median area 21.65 µm², diameter 5.25 µm, circularity 0.920, eccentricity 0.735, aspect ratio 1.47
- Median hematoxylin OD 0.030, contrast 6.71, entropy 6.66

This is the largest median-area group. It is paler than clusters 0, 3, and 5, and less elongated than clusters 1 and 4. One-to-one seed matching is especially unstable for this cluster.

[Random gallery](../figures/06_cluster_interpretation/galleries/cluster_6_random.png), [PCA representatives](../figures/06_cluster_interpretation/galleries/cluster_6_pca_representative.png), [tissue context](../figures/06_cluster_interpretation/galleries/cluster_6_context.png)
"""),
    md("""
## 6.6 Limits and takeaway

No pathologist labels are available. Gallery review can flag possible merges, splits, folds, or pale nuclei, but those observations remain provisional.

**Takeaway.** Experiment C separates several recurring nuclear measurement patterns. Those patterns are useful for describing the two ROIs, but they are not validated cell types.

Continue with [07_stability_and_validation.ipynb](07_stability_and_validation.ipynb).
"""),
]


NOTEBOOK_07 = [
    md("""
# 7. Stability and validation

This notebook examines Leiden stability, ROI composition robustness, clustering-independent morphology, and texture quality control. It does not change the baseline seed-42 partition.

Any H&E review images shown here are confidential unpublished research images from the Peng He Lab CellDIVE bladder project at UCSF. They are not to be shared, redistributed, or uploaded.

Previous notebooks: [05_umap_leiden_clustering.ipynb](05_umap_leiden_clustering.ipynb), [06_cluster_interpretation.ipynb](06_cluster_interpretation.ipynb).
"""),
    md("""
## 7.1 Load saved validation results
"""),
    code("""
from pathlib import Path
import json
import pandas as pd
from IPython.display import display, Markdown

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
summary = json.loads((ROOT / "results/interpretation/stability_validation_summary.json").read_text())
interp = json.loads((ROOT / "results/interpretation/interpretation_summary.json").read_text())
print(json.dumps(summary["fixed_graph"], indent=2))
print(json.dumps(summary["stability"], indent=2))
"""),
    md("""
## 7.2 Metrics used for stability

**Adjusted Rand Index (ARI).** ARI compares two partitions of the same nuclei after accounting for chance agreement. Cluster numbers themselves are ignored, so label matching is unnecessary. A value near 1 means the partitions agree. A value near 0 means agreement is close to chance. ARI does not say whether either partition is biologically correct.

**Normalized mutual information (NMI).** NMI measures shared information between two partitions. It is also independent of the arbitrary cluster numbers. High NMI means the partitions carry similar grouping information.

**Jaccard similarity.**

\\[
J(A,B) = \\frac{|A \\cap B|}{|A \\cup B|}
\\]

Example: if baseline cluster 5 contains nucleus IDs `{1,2,3,4}` and a later cluster contains `{3,4,5}`, then \\(J = 2/5 = 0.4\\). Jaccard requires a decision about which later cluster to compare. Cluster labels are arbitrary, so one-to-one matching is used for per-cluster scores.

**Silhouette score.** Silhouette compares within-cluster cohesion with separation from the nearest other cluster. Values near 1 indicate compact, well-separated groups. Values near 0 indicate overlapping groups. Silhouette is computed in the PCA embedding, not on the H&E image.

A small numerical ARI example: if two partitions of four nuclei are identical, ARI = 1. If one partition groups `{A,B}` and `{C,D}` while the other groups `{A,C}` and `{B,D}`, agreement is near chance and ARI is near 0.
"""),
    md("""
## 7.3 Fixed neighborhood graph

`leiden_from_embedding()` previously rebuilt the k-nearest-neighbor graph on every call. sklearn Euclidean nearest neighbors are deterministic for a fixed embedding, but the stability experiment now builds the graph once and reuses it.

The rebuilt graph checksum matched the original checksum, and seed 42 reproduced the saved baseline labels. The 10-seed analysis is therefore a fixed-graph Leiden optimization experiment. Neighborhood-size and resolution changes are reported separately as graph and parameter sensitivity.
"""),
    code("""
display(Markdown("![Fixed-graph ARI](../figures/07_stability_and_validation/previews/experiment_C_fixed_graph_ari.png)"))
display(Markdown("[Full-resolution ARI heatmap](../figures/07_stability_and_validation/stability/experiment_C_fixed_graph_ari.png)"))
jac = pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/experiment_C_cluster_jaccard.csv")
display(jac[jac.seed != 42].groupby("cluster").jaccard_to_seed42.agg(["mean", "median", "min"]).round(3))
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/graph_parameter_sensitivity.csv").round(3))
"""),
    md("""
Experiment C mean pairwise ARI across the 10 seeds is 0.431. The graph was held fixed, so this variation comes from Leiden optimization, not from rebuilding a stochastic neighbor graph.

Clusters 0, 2, and 3 rematch more consistently. Clusters 5 and 6 have very low one-to-one Jaccard scores.
"""),
    md("""
## 7.4 Cluster transition heatmaps

Each transition matrix compares baseline seed 42 with one alternative seed. Rows are baseline clusters. Columns are alternative cluster IDs, reordered by maximum-overlap matching. Unmatched alternative clusters are retained. Each row sums to 100%.
"""),
    code("""
for label, seed, ari in [
    ("highest", summary["stability"]["highest_vs_seed42"]["seed"], summary["stability"]["highest_vs_seed42"]["ari"]),
    ("median", summary["stability"]["median_vs_seed42"]["seed"], summary["stability"]["median_vs_seed42"]["ari"]),
    ("lowest", summary["stability"]["lowest_vs_seed42"]["seed"], summary["stability"]["lowest_vs_seed42"]["ari"]),
]:
    display(Markdown(f"### {label.capitalize()} ARI relative to seed 42: seed {seed}, ARI {ari:.3f}"))
    display(Markdown(f"![Transition {label}](../figures/07_stability_and_validation/previews/transition_{label}_seed{seed}.png)"))
    display(Markdown(f"[Counts table](../figures/07_stability_and_validation/tables/transition_{label}_seed{seed}_counts.csv)"))
display(Markdown("![Alluvial redistribution](../figures/07_stability_and_validation/previews/alluvial_seed3.png)"))
"""),
    md("""
## 7.5 Why clusters 5 and 6 look unstable

Low one-to-one Jaccard scores do not automatically mean that a morphological pattern disappeared. Hungarian matching can leave a small cluster unmatched even when most of its nuclei moved together into a larger group.

For each alternative run, notebook tables report the largest destination, the recovered fraction, the best-overlap Jaccard score, and the one-to-one matched Jaccard score.
"""),
    code("""
dest = pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/cluster_destination_summary.csv")
display(dest[dest.cluster.isin([5, 6])].round(3))
display(dest.groupby("cluster")[["matched_jaccard", "best_jaccard", "recovered_fraction_pct", "largest_destination_pct"]].mean().round(3))
display(dest.groupby(["cluster", "pattern"]).size().unstack(fill_value=0))
"""),
    md("""
Across the nine alternative seeds, cluster 5 has mean one-to-one Jaccard 0.095, but its best-overlap destination recovers about 84.5% of the original nuclei on average. In most runs the pattern is absorption into a larger cluster rather than complete disappearance.

Cluster 6 has mean one-to-one Jaccard 0.041 and mean recovery about 67.6%. Some runs absorb it; others split it across several destinations. Cluster 6 is therefore less coherent across seeds than cluster 5.

These results are consistent with limited separation and sensitivity to Leiden initialization. They are not, by themselves, evidence of biological heterogeneity or segmentation failure.
"""),
    md("""
## 7.6 Per-nucleus neighborhood stability

For nucleus \\(i\\), let \\(N_i\\) be its 15 nearest PCA neighbors, excluding itself. For each alternative labeling \\(L_s\\),

\\[
c_{i,s} = \\frac{1}{|N_i|}\\sum_{j \\in N_i} \\mathbf{1}[L_s(i) = L_s(j)]
\\]

The reported stability is the mean of \\(c_{i,s}\\) across the nine alternative seeds. A dense 21,613 by 21,613 co-assignment matrix is not required.

This measurement asks whether a nucleus remains grouped with its baseline morphological neighbors. It does not diagnose segmentation failure.
"""),
    code("""
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/cluster_neighborhood_stability.csv").round(3))
display(Markdown("![UMAP stability](../figures/07_stability_and_validation/previews/umap_neighborhood_stability.png)"))
display(Markdown("![ROI 1 stability](../figures/07_stability_and_validation/previews/ROI_1_neighborhood_stability.png)"))
display(Markdown("![ROI 2 stability](../figures/07_stability_and_validation/previews/ROI_2_neighborhood_stability.png)"))
display(Markdown("![Stability by cluster](../figures/07_stability_and_validation/previews/stability_by_cluster.png)"))
"""),
    md("""
Median neighborhood stability is high in every baseline cluster, including clusters 5 and 6. A nucleus can remain with its local PCA neighbors even when the global cluster ID is rematched poorly. Instability of a cluster label is therefore not the same as instability of local neighborhoods.

The spatial maps should be read as exploratory. Low-stability nuclei are not automatically fold artifacts or bad masks.
"""),
    md("""
## 7.7 Composition robustness across seeds

For each alternative seed, clusters were matched to the baseline only when one-to-one Jaccard similarity was at least 0.25. Unmatched clusters were left unmatched. Zero abundance was not assigned to missing clusters. A sensitivity check used a stricter Jaccard threshold of 0.40.

The intervals below show algorithmic variability across seeds. They are not biological confidence intervals.
"""),
    code("""
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/composition_robustness_summary.csv").round(3))
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/composition_robustness_summary_jaccard040.csv").round(3))
display(Markdown("![Composition across seeds](../figures/07_stability_and_validation/previews/composition_difference_across_seeds.png)"))
"""),
    md("""
Clusters 1, 2, 3, and 4 keep the same direction of ROI difference in every adequately matched seed at the 0.25 threshold. Cluster 1 remains more common in ROI 1. Clusters 2 and 4 remain more common in ROI 2. Cluster 0 is nearly balanced at baseline, and its seed-to-seed differences change sign.

Clusters 5 and 6 match adequately in only 2 and 1 of the alternative seeds. Their baseline composition differences should not be treated as stable cluster-level findings. The stricter 0.40 threshold leaves both clusters unmatched in every alternative run.
"""),
    md("""
## 7.8 Clustering-independent morphology comparisons

Because individual Leiden IDs are only moderately stable, the two ROIs were also compared with continuous features. These summaries are descriptive. They are not patient-level significance tests.
"""),
    code("""
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/roi_feature_comparison.csv").round(3))
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/elongated_nuclei_roi.csv").round(2))
display(Markdown("![Violin plots](../figures/07_stability_and_validation/previews/roi_violin_features.png)"))
display(Markdown("![ECDF plots](../figures/07_stability_and_validation/previews/roi_ecdf_selected_features.png)"))
display(Markdown("![Cliff's delta](../figures/07_stability_and_validation/previews/roi_cliffs_delta.png)"))
"""),
    md("""
Median nuclear area and equivalent diameter remain similar in the two ROIs. ROI 1 has higher median eccentricity and aspect ratio, and a larger fraction of nuclei above the pooled 75th percentile of eccentricity: 29.1% versus 21.1%. That elongation difference is visible without Leiden clustering and is consistent with the baseline enrichment of elongated cluster 1 in ROI 1.

ROI 1 also has higher median Haralick contrast and entropy. Cliff's delta values are descriptive effect sizes for these two fields only.
"""),
    md("""
## 7.9 Texture quality control

Spearman correlation measures monotonic association, including relationships that are not linear. Nuclear size and staining intensity can both influence Haralick estimates. Comparing ROI medians without accounting for those variables can be misleading. Stratification helps, but residual confounding remains possible.
"""),
    code("""
corr = pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/texture_qc_spearman.csv")
display(corr.round(3))
display(pd.read_csv(ROOT / "figures/06_cluster_interpretation/tables/texture_exclusion_sensitivity.csv").round(3))
display(pd.read_csv(ROOT / "figures/07_stability_and_validation/tables/texture_matched_strata_expanded.csv").round(3))
print(json.dumps(summary["weighted_contrast"], indent=2))
print(json.dumps(summary["weighted_entropy"], indent=2))
display(Markdown("![Matched contrast heatmaps](../figures/07_stability_and_validation/previews/matched_contrast_heatmaps.png)"))
display(Markdown("![Matched contrast counts](../figures/07_stability_and_validation/previews/matched_contrast_counts.png)"))
display(Markdown("![Matched entropy heatmaps](../figures/07_stability_and_validation/previews/matched_entropy_heatmaps.png)"))
display(Markdown("![Feature correlation heatmap](../figures/06_cluster_interpretation/previews/feature_correlation_heatmap.png)"))
"""),
    md("""
Hematoxylin OD and Haralick contrast have Spearman ρ ≈ 0.568. The p-value is not displayed as 0.0; the saved table uses scientific notation or a lower bound. Because nuclei are spatially correlated and come from one specimen, the magnitude of the association is more informative than an inferential p-value.

The unadjusted median contrast is about 21.0% higher in ROI 1. After matching on pooled area and hematoxylin quartiles, every eligible stratum still has higher ROI 1 median contrast. All 16 strata met the minimum of 30 nuclei per ROI. A weighted average of stratum-specific medians, using pooled stratum proportions, remains about 22.3% higher in ROI 1. A weighted average of stratum medians is not the same statistic as the overall median.

Entropy differences are smaller. The crude median entropy difference is about 2.8%, and the weighted comparison is about 3.1%.

Quartile matching does not fully eliminate confounding. Staining gradients, tissue architecture, and segmentation quality can still contribute.
"""),
    md("""
## 7.10 Tissue-fold sensitivity

ROI 2 metadata records a tissue fold, and a dark linear region is visible on the native crop. No reviewed exclusion mask is currently saved. Dark staining was not used to invent a fold mask, because dense lymphoid aggregates can also appear dark.

Manual annotation instructions are in [docs/tissue_fold_annotation.md](../docs/tissue_fold_annotation.md). Until a reviewed mask exists, fold exclusion remains an open sensitivity analysis. The baseline results are unchanged.
"""),
    code("""
print(json.dumps(summary["fold"], indent=2))
display(Markdown("![ROI 2 overview](../figures/07_stability_and_validation/previews/ROI_2_fold_review_overview.png)"))
"""),
    md("""
## 7.11 Biological replication and pseudoreplication

The current analysis contains 21,613 eligible nuclei. Those nuclei come from two selected ROIs in one tissue specimen.

- The number of nuclei is not the number of independent biological samples.
- Nearby nuclei can have correlated measurements.
- A very small p-value would not establish generalizability across patients.
- Differences between these ROIs describe regional heterogeneity within the examined tissue.
- Additional specimens would be necessary for patient-level biological inference.
"""),
    md("""
## 7.12 Interpretation, limitations, and next-step recommendation

**Supported computational conclusions**

- The native 40x ROIs have similar nuclear density and similar median size.
- Experiment C produces recurring morphological groups, but seed stability is only moderate.
- Clusters 5 and 6 are poorly recovered by one-to-one matching, largely because of absorption or splitting.
- Several ROI composition differences persist across adequately matched seeds, especially the enrichment of elongated cluster 1 in ROI 1.
- ROI 1 has more elongated nuclei and higher Haralick contrast even without clustering.
- The contrast difference remains after area and hematoxylin matching.

**Not established**

- Cell-type identities
- Tumor, immune, or stromal labels
- Patient-level differences
- A completed tissue-fold exclusion analysis

**Recommendation for the next phase.** Supervised classification should wait for pathologist labels or another independently reviewed reference. Leiden IDs should not be used as ground-truth classes. If a later classifier is trained, continuous nuclear features and spatially blocked validation would be more appropriate than treating neighboring nuclei as independent samples.

Random Forest classification, BANKSY, MorphoLeiden, CellDIVE registration, and additional clustering algorithms were not run in this iteration.
"""),
]


def main() -> None:
    write(NB / "06_cluster_interpretation.ipynb", NOTEBOOK_06)
    write(NB / "07_stability_and_validation.ipynb", NOTEBOOK_07)


if __name__ == "__main__":
    main()
