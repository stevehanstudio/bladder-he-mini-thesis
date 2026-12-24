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
| Median area, eligible | ROI 1 13.766 µm²; ROI 2 13.835 µm²; pooled 13.835 µm² | same | baseline RGB masks |
| Median eccentricity | ROI 1 0.703; ROI 2 0.653 | roi_feature_comparison.csv | eligible nuclei |
| Median contrast | ROI 1 10.682; ROI 2 8.830; crude relative difference 21.0% | roi_feature_comparison.csv; stability_validation_summary.json | shared quantization |
| Weighted contrast difference | 22.3% | stability_validation_summary.json | area-by-hematoxylin strata |
| Feature-set C PCA | 7 PCs; 92.3% variance; PC1 38.6% | clustering_results.json; separation_summary.json | clustering feature set C |
| Feature-set C clusters | 7 clusters; sizes 5064, 5031, 4159, 3376, 1537, 1355, 1091 | clustering_results.json; cluster_summary_C.csv | Leiden resolution 0.50, seed 42 |
| Feature-set C silhouette | 0.086 | clustering_results.json | PCA space |
| Ten-seed mean pairwise ARI | 0.431254 | stability_validation_summary.json; resolution_sweep_metrics.csv resolution 0.50 | feature-set C, fixed graph, seeds 42, 7, 99, 1, 2, 3, 11, 13, 17, 19 |
| Earlier three-seed ARI | 0.458918 | clustering_results.json stability_mean_ari | feature-set C, seeds 42, 7, 99; not the ten-seed result |
| Cluster 1 ROI composition | ROI 1 28.8%; ROI 2 18.0%; difference 10.7 percentage points | experiment_C_roi_composition.csv | baseline seed 42 |
| Neighborhood stability medians | 0.911, 0.874, 0.867, 0.933, 0.956, 0.963, 0.889 | cluster_neighborhood_stability.csv | feature-set C |
| Clusters 5 and 6 rematch | 2/9 and 1/9 adequately matched | composition_robustness_summary.csv | Jaccard ≥ 0.25 |
| Six-field object counts | A 4495; B 5211; C 6182; D 5367 | four_experiment_summary.csv | Notebook 12 segmentation inputs |
| Six-field pooled median diameter | A 4.048 µm; B 4.080 µm; C 5.552 µm; D 4.239 µm | four_experiment_summary.csv | pooled objects, not median of field medians |
| Median of field-median diameters | A 4.266 µm; B 4.176 µm; C 5.619 µm | experiment_summary.csv | different summary statistic; not used as the pooled median |
| F1 A/C counts and IoU 0.50 match | 1269 / 1727; 36.7% | field_level_A_vs_C_summary.csv | segmentation A vs C |
| F5 A/C counts and IoU 0.50 match | 1072 / 1433; 48.2% | same | segmentation A vs C |
| F6 A/C counts and IoU 0.50 match | 258 / 322; 80.2% | same | segmentation A vs C |
| F3 A/C counts | 83 / 414 | same | erythrocyte-rich field |
| F3 RBC-like flags | A 83/0; B 359/269; C 414/306; D 367/277 | f3_rbc_like_summary.csv | RGB heuristic |
| Additional C pixels vs shared | 99.3% lower hematoxylin; 95.8% higher eosin | additional_pixel_stain_summary.csv | A vs C matched objects |
| Annotations | 21 unique ROI 1 pass-1 objects | annotations_current.csv | morphology_qc_v1 |
| Morphology counts | small_round_dark 5; large_round_or_oval 2; elongated_or_spindle 7; uncertain_or_ambiguous 7; artifact 0 | annotations_current.csv | current pilot |
| QC counts | acceptable 16; uncertain 4; partial_or_undersized 1 | annotations_current.csv | current pilot |
| Ambiguous with acceptable QC | 5 of 7 | annotations_current.csv | ROI_1_8630, 5569, 9744, 144, 307 |
| Conflicting combined labels | oval/medium/intermediate: ROI_1_510 large_round_or_oval vs ROI_1_8283 small_round_dark; round/medium/intermediate: ROI_1_977 small_round_dark vs ROI_1_8630 uncertain_or_ambiguous | annotations_current.csv | current pilot |

## Unresolved or stage-specific notes

- `clustering_results.json` reports feature-set C `stability_mean_ari` 0.459 from the earlier three-seed calculation. The later ten-seed fixed-graph analysis reports 0.431. The thesis uses 0.431 and identifies the experiment.
- `experiment_summary.csv` stores the median of field-median diameters. `four_experiment_summary.csv` stores pooled object medians. The thesis uses the pooled values and reports field-level medians separately.
- README and older outline text still describe annotation and Random Forest as planned. The current annotation file contains 21 records. No classifier was trained.
- Slide metadata notes contain diagnostic language. Diagnosis was not independently confirmed, so the thesis uses visual descriptions only.
- The local sharing note states that H&E images are not to be shared, redistributed, or uploaded. The thesis is a local document and includes derived figures. GitHub upload of those figures needs personal confirmation.
