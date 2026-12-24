# Computational Analysis of Nuclear Morphological Heterogeneity in Bladder Tissue Using H&E Histopathology Images

**Steve Han**  
OmicsLogic Computational Pathology Workshop  
December 2026  

Open computational companion notebook in Google Colab: https://colab.research.google.com/github/stevehanstudio/bladder-he-mini-thesis/blob/main/submission/Steve_Han_Computational_Pathology_Mini_Thesis.ipynb

GitHub: https://github.com/stevehanstudio/bladder-he-mini-thesis

## Abstract

Hematoxylin and eosin (H&E) staining remains the standard method for visualizing tissue architecture in histopathology. This exploratory study asked to what extent nuclear morphology, staining intensity, and texture features extracted from H&E-stained bladder tissue can characterize nuclear heterogeneity, and how sensitive the resulting interpretations are to segmentation strategy and unsupervised clustering stability. Two native 40× regions of interest were cropped from one bladder whole-slide image measuring 113,415 × 87,668 pixels at 0.263012 µm/pixel. Cellpose-SAM applied to RGB images retained 21,679 nuclear profiles; 21,613 eligible nuclei entered clustering. Median equivalent diameter was 4.20 µm and median nuclear area was 13.8 µm². Leiden clustering of morphology, stain, and Haralick texture features produced seven groups. The mean pairwise adjusted Rand index across ten random seeds on a fixed neighborhood graph was 0.431, indicating only moderate partition stability. Across six comparison fields, RGB segmentation detected 4,495 objects, whereas a hematoxylin–eosin input detected 6,182 objects with a larger pooled median diameter (5.55 µm versus 4.05 µm). In an erythrocyte-rich field, RGB detected 83 objects with no heuristic red-cell flags, while alternative inputs flagged most additional detections. A 21-object manual annotation pilot showed that combined morphology categories were often ambiguous. Quantitative nuclear features can describe heterogeneity, but segmentation choice and clustering reproducibility constrain biological interpretation.

**Keywords:** Computational pathology, hematoxylin and eosin, nuclear morphology, Cellpose-SAM, Haralick texture, Leiden clustering, bladder tissue.

## 1. Introduction

H&E staining remains the standard method for viewing nuclear and tissue architecture. Computational pathology converts those images into measurements that can be compared across regions [1]. Nuclear size, shape, staining intensity, and chromatin texture are useful H&E descriptors, but they depend on the nuclear boundaries from which they are calculated [2, 3].

The workshop demonstrated Random Forest classification of tumor cells and tumor-infiltrating lymphocytes. The bladder H&E dataset used here lacks independently verified cell-type annotations. This study therefore used unsupervised clustering to explore nuclear morphological heterogeneity. Generating training labels solely from nuclear area and staining thresholds could introduce circularity when those same measurements are later used as predictive features. A manual annotation pilot was initiated to evaluate the feasibility of a future supervised workflow. Unsupervised clustering is not equivalent to validated supervised classification.

**Research question.** To what extent can nuclear morphology, staining intensity, and texture features from H&E-stained bladder tissue characterize nuclear heterogeneity, and how sensitive are the resulting interpretations to segmentation strategy and unsupervised clustering stability?

## 2. Materials and Methods

The computational sequence is summarized in Table 1. The sections below record dataset choices and analysis decisions that are not fully captured by that table.

### 2.1 Dataset and region selection

The primary dataset is one bladder H&E whole-slide image. Diagnosis, grade, and tissue-compartment identities have not been independently confirmed. The slide measures 113,415 × 87,668 pixels at native 40× magnification, or approximately 29.83 × 23.06 mm. Two 4,096 × 4,096 pixel ROIs were cropped at level 0 (about 1.16 mm² each). ROI 1 contains vessels, densely packed small dark nuclear profiles, and larger surrounding nuclei. ROI 2 contains clustered small dark nuclei, mixed stroma, and a dark linear region that may represent a tissue fold. These notes are visual descriptions only. The H&E images are confidential unpublished research images from ongoing work in the Peng He Lab CellDIVE bladder project at UCSF. They are used here only for this workshop analysis and are not to be shared, redistributed, or uploaded.

### 2.2 Analysis decisions

Color deconvolution used the Ruifrok–Johnston vectors in `skimage.color.rgb2hed` [2, 14]. The HED transformation uses hematoxylin, eosin, and DAB stain vectors. Only the estimated hematoxylin and eosin components were used. Estimated hematoxylin optical density is an image-derived stain estimate, not DNA-specific fluorescence. Cellpose diameter 50 is an inference rescaling parameter, not a measured nuclear diameter. Equivalent diameter was computed as \(d = 2\sqrt{A/\pi}\). Clustering feature sets A–C are distinct from segmentation inputs A–D.

Eligible nuclei excluded objects touching the ROI boundary or lacking valid Haralick measurements. Feature set C, the baseline clustering analysis, combined morphology, stain intensity, and five Haralick features. PCA, Leiden clustering, and UMAP used the settings in Table 1. UMAP was not used to construct the Leiden graph. Stability used a verified fixed neighborhood graph. Six 1,024 × 1,024 pixel fields were used for the segmentation-input comparison. A blinded Napari interface recorded 21 unique ROI 1 annotations from one review pass. Those labels are not independent expert pathology ground truth, and no classifier was trained.

## 3. Results

### 3.1 Nuclear segmentation and feature extraction

Cellpose-SAM detected 11,487 objects in ROI 1 and 11,988 in ROI 2. After filtering, 10,606 and 11,073 nuclear profiles were retained (Table 2). Tissue area was 0.893 mm² and 0.927 mm², giving densities of 11,879 and 11,948 retained nuclei/mm². After excluding boundary-touching nuclei and invalid Haralick measurements, 10,573 and 11,040 nuclei remained eligible (n = 21,613).

Eligible-nucleus median diameter was 4.19 µm in ROI 1 and 4.20 µm in ROI 2. ROI 1 nuclei were more elongated (median eccentricity 0.703 versus 0.653). Median Haralick contrast was 10.68 versus 8.83, a 21.0% higher ROI 1 median; the weighted difference remained 22.3%. Figure 1 shows the slide overview and comparison fields. Figure 2 shows baseline segmentation and feature distributions. The distributions overlap, but they are not identical. These measurements describe two-dimensional nuclear profiles and do not identify cell types. The next question is whether the combined feature space contains discrete groups.

### 3.2 Unsupervised clustering and spatial distribution

Feature set C retained 7 principal components and 92.3% of variance (Figure 3A). Leiden clustering produced 7 groups. The low silhouette score of 0.086 indicates weak separation among the seven clusters in the selected principal component space. The observed overlap is consistent with gradual morphological variation, although the underlying population structure remains uncertain. UMAP showed overlapping neighborhoods rather than isolated islands (Figure 3B).

Cluster medians distinguished descriptive groups (Figure 3C; Table 3). Cluster 1 contained more elongated profiles and was more common in ROI 1 (28.8% versus 18.0%). Cluster 4 contained larger, paler profiles. Spatial maps showed mixed local neighborhoods rather than exclusive regional occupancy (Figure 4A, B). These labels remain descriptive. The next question is whether the same groups reappear when Leiden is restarted.

### 3.3 Clustering stability

Across 45 seed pairs on the fixed graph, mean ARI was 0.431, median 0.426, minimum 0.289, and maximum 0.565 (Figure 4C). Graph reconstruction was exact, so the variability came from Leiden initialization. Neighborhood-stability medians were high within the baseline partition (0.867–0.963; Figure 4D), but clusters 5 and 6 rematched poorly across seeds. Some composition findings are more reproducible than the identities of the smaller clusters. The next question is whether the measured objects themselves depend on segmentation input.

### 3.4 Effects of segmentation strategy

Across six fields, inputs A–D detected 4,495, 5,211, 6,182, and 5,367 objects, with pooled median diameters of 4.05, 4.08, 5.55, and 4.24 µm (Table 4). Relative to input A, input C increased object count by 37.5% and pooled median diameter by 37.2%. At IoU ≥ 0.50, A-to-C match rates ranged from 22.9% in F4 to 80.2% in F6. Input C often extended beyond dark nuclear interiors (Figure 5). Input C is an expanded segmentation input, not validated whole-cell segmentation. RGB input A was retained as the reference nuclear method.

### 3.5 Erythrocyte-like detections and annotation pilot

In F3, the heuristic flag identified 0 of 83 A objects, 269 of 359 B objects (74.9%), 306 of 414 C objects (73.9%), and 277 of 367 D objects (75.5%). Residual erythrocyte-like structures remained visible in the estimated hematoxylin channel (Figure 6A). Input D contained no eosin channel, so removing eosin alone did not eliminate these detections. The flags are not validated false-positive rates.

The annotation pilot contains 21 unique objects (Table 5). Seven were labeled uncertain or ambiguous, and five of those seven had acceptable segmentation QC. Combined morphology categories did not map uniquely onto independent shape, size, and staining attributes. The sample is too small for classification.

## 4. Discussion

Similar nuclear density and median diameter coexisted with regional differences in elongation and chromatin texture. Feature-set C recovered descriptive morphological groups, but those groups are not validated cell types.

Segmentation input selection changed object counts, nuclear boundaries, and quantitative measurements. Later clustering used the RGB masks, so those results describe the reference nuclear profiles rather than expanded C objects.

Reproducible graph construction did not guarantee stable Leiden community assignments. Mean pairwise ARI was 0.431.

Reliable supervised classification will require clearer annotation definitions and independent validation. Combined primary labels were often ambiguous even when segmentation QC was acceptable.

H&E morphology could later be compared with CellDIVE spatial proteomics at a regional scale. Adjacent sections may not contain the same individual cells.

## 5. Limitations and future directions

This is a single-slide study with two selected ROIs and no independent pathology ground truth. Segmentation and stain separation remain uncertain. Clustering is sensitive to initialization. The annotation pilot is small and based on one reviewer with AI-assisted calibration. Future work should expand independent annotations, keep shape, size, and staining labels separate, and train a Random Forest only after spatially separated evaluation sets are available.

## 6. Conclusion

A reproducible H&E workflow segmented 21,679 nuclear profiles and quantified 21,613 eligible nuclei. The measurements revealed nuclear heterogeneity and seven exploratory Leiden groups, but mean clustering agreement across seeds was only moderate (ARI 0.431). Alternative segmentation inputs changed object counts and mask size, and erythrocyte-like detections remained a confounder after stain separation.

## 7. References

1. Bera, K., Schalper, K. A., Rimm, D. L., Velcheti, V. & Madabhushi, A. Artificial intelligence in digital pathology. Nature Reviews Clinical Oncology 16, 703–715 (2019). https://doi.org/10.1038/s41571-019-0252-y
2. Ruifrok, A. C. & Johnston, D. A. Quantification of histochemical staining by color deconvolution. Analytical and Quantitative Cytology and Histology 23, 291–299 (2001).
3. Haralick, R. M., Shanmugam, K. & Dinstein, I. Textural features for image classification. IEEE Transactions on Systems, Man, and Cybernetics SMC-3, 610–621 (1973). https://doi.org/10.1109/TSMC.1973.4309314
4. Jolliffe, I. T. Principal Component Analysis, 2nd edition. Springer (2002). https://doi.org/10.1007/b98835
5. McInnes, L., Healy, J. & Melville, J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018). https://doi.org/10.48550/arXiv.1802.03426
6. Traag, V. A., Waltman, L. & van Eck, N. J. From Louvain to Leiden: guaranteeing well-connected communities. Scientific Reports 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z
7. Hubert, L. & Arabie, P. Comparing partitions. Journal of Classification 2, 193–218 (1985). https://doi.org/10.1007/BF01908075
8. Jaccard, P. The distribution of the flora in the alpine zone. New Phytologist 11, 37–50 (1912). https://doi.org/10.1111/j.1469-8137.1912.tb05611.x
9. Rousseeuw, P. J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. Journal of Computational and Applied Mathematics 20, 53–65 (1987). https://doi.org/10.1016/0377-0427(87)90125-7
10. napari contributors. napari: a multi-dimensional image viewer for Python. Zenodo. https://doi.org/10.5281/zenodo.3555620
11. napari stable documentation. https://napari.org/stable/
12. scikit-image regionprops documentation. https://scikit-image.org/docs/stable/api/skimage.measure.html
13. Coelho, L. P. Mahotas: Open source software for scriptable computer vision. Journal of Open Research Software 1, e3 (2013). https://doi.org/10.5334/jors.ac
14. van der Walt, S. et al. scikit-image: image processing in Python. PeerJ 2, e453 (2014). https://doi.org/10.7717/peerj.453
15. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. Nature Methods 18, 100–106 (2021). https://doi.org/10.1038/s41592-020-01018-x
16. Pachitariu, M., Rariden, M. & Stringer, C. Cellpose-SAM: superhuman generalization for cellular segmentation. bioRxiv (2025). https://doi.org/10.1101/2025.04.28.651001
