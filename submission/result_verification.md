# Result verification notes

Internal review file. Not part of the submitted thesis.

Clustering feature sets A/B/C are distinct from Notebook 12 segmentation inputs A/B/C/D.

| Claim | Value | Source | Experiment / stage |
|---|---|---|---|
| WSI dimensions | 113415 × 87668 px | OpenSlide read of the local slide; also Notebook 12 | primary slide |
| Native MPP | 0.263012 µm/pixel | roi metadata; Notebook 12 | native 40× |
| ROI size | 4096 × 4096 px; ~1077 µm | spatial_validation.json; Notebook 12 | ROI 1 and ROI 2 |
| Detected objects | ROI 1 11487; ROI 2 11988 | results/segmentation/segmentation_manifest.json | baseline RGB Cellpose-SAM |
| Retained nuclei | ROI 1 10606; ROI 2 11073; total 21679 | results/features/segmentation_qc_summary.csv | after tissue/area filtering |
| Eligible clustered nuclei | ROI 1 10573; ROI 2 11040; total 21613 | results/clustering/eligible_with_clusters.csv; clustering_results.json | exclude boundary and invalid Haralick |
| Tissue area / density | ROI 1 0.893 mm², 11879 nuclei/mm²; ROI 2 0.927 mm², 11948 nuclei/mm² | segmentation_qc_summary.csv | retained nuclei |
| Median diameter, eligible | ROI 1 4.187 µm; ROI 2 4.197 µm; pooled 4.197 µm | eligible_with_clusters.csv; roi_feature_comparison.csv | baseline RGB masks |
| Median contrast | ROI 1 10.682; ROI 2 8.830; crude relative difference 21.0% | roi_feature_comparison.csv; stability_validation_summary.json | shared quantization |
| Feature-set C PCA | 7 PCs; 92.3% variance; PC1 38.6% | clustering_results.json; separation_summary.json | clustering feature set C |
| Feature-set C clusters | 7 clusters; sizes 5064, 5031, 4159, 3376, 1537, 1355, 1091 | clustering_results.json; cluster_summary_C.csv | Leiden resolution 0.50, seed 42 |
| Feature-set C silhouette | 0.086 | clustering_results.json | PCA space |
| Ten-seed mean pairwise ARI | 0.431254 | stability_validation_summary.json; resolution_sweep_metrics.csv resolution 0.50 | feature-set C, fixed graph, seeds 42, 7, 99, 1, 2, 3, 11, 13, 17, 19 |
| Earlier three-seed ARI | 0.458918 | clustering_results.json stability_mean_ari | feature-set C, seeds 42, 7, 99; not the ten-seed result |
| Six-field object counts | A 4495; B 5211; C 6182; D 5367 | four_experiment_summary.csv | Notebook 12 segmentation inputs |
| Six-field pooled median diameter | A 4.047502 µm; C 5.552194 µm; C vs A +37.2% | four_experiment_summary.csv | pooled objects |
| Six-field object-count change | C vs A +37.5% | four_experiment_summary.csv | (6182-4495)/4495 |
| F3 RBC-like flags | A 83/0; B 359/269; C 414/306; D 367/277 | f3_rbc_like_summary.csv | RGB heuristic |
| Annotations | 21 unique ROI 1 pass-1 objects | annotations_current.csv | morphology_qc_v1 |

## Unresolved or stage-specific notes

- `clustering_results.json` reports feature-set C `stability_mean_ari` 0.459 from the earlier three-seed calculation. The later ten-seed fixed-graph analysis reports 0.431. The thesis uses 0.431. The three-seed value is retained here only as a historical distinction.
- `experiment_summary.csv` stores the median of field-median diameters. `four_experiment_summary.csv` stores pooled object medians. The thesis uses the pooled values.
- The local sharing note states that H&E images are not to be shared, redistributed, or uploaded. The illustrated thesis includes derived microscopy figures and should remain local unless sharing is authorized.
- The HED transform uses hematoxylin, eosin, and DAB stain vectors. The manuscript no longer describes the third channel as a residual channel.
