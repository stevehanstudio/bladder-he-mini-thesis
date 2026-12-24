# Computational Analysis of Nuclear Morphological Heterogeneity in Bladder Tissue Using H&E Histopathology Images

**Steve Han**  
OmicsLogic Computational Pathology Workshop  
December 2026  
https://github.com/stevehanstudio/bladder-he-mini-thesis

## Abstract

Hematoxylin and eosin (H&E) staining remains the standard method for visualizing tissue architecture in histopathology. This exploratory study asked to what extent nuclear morphology, staining intensity, and texture features extracted from H&E-stained bladder tissue can characterize nuclear heterogeneity, and how sensitive the resulting interpretations are to segmentation strategy and unsupervised clustering stability. Two native 40× regions of interest were cropped from one bladder whole-slide image measuring 113,415 × 87,668 pixels at 0.263012 µm/pixel. Cellpose-SAM applied to RGB images retained 21,679 nuclear profiles; 21,613 eligible nuclei entered clustering. Median equivalent diameter was 4.20 µm and median nuclear area was 13.8 µm². Leiden clustering of morphology, stain, and Haralick texture features produced seven groups. The mean pairwise adjusted Rand index across ten random seeds on a fixed neighborhood graph was 0.431, indicating only moderate partition stability. Across six comparison fields, RGB segmentation detected 4,495 objects, whereas a hematoxylin–eosin input detected 6,182 objects with a larger pooled median diameter (5.55 µm versus 4.05 µm). In an erythrocyte-rich field, RGB detected 83 objects with no heuristic red-cell flags, while alternative inputs flagged most additional detections. A 21-object manual annotation pilot showed that combined morphology categories were often ambiguous. Quantitative nuclear features can describe heterogeneity, but segmentation choice and clustering reproducibility constrain biological interpretation.

**Keywords:** Computational pathology, hematoxylin and eosin, nuclear morphology, Cellpose-SAM, Haralick texture, Leiden clustering, bladder tissue.

## 1. Introduction

Hematoxylin and eosin (H&E) staining is the routine method used to visualize nuclear and cytoplasmic organization in tissue sections. Hematoxylin binds basophilic nuclear material and appears blue-purple, whereas eosin stains eosinophilic cytoplasm and extracellular matrix pink. Computational pathology converts these images into quantitative measurements that can be compared across regions, samples, and later molecular assays [1].

Nuclear size, shape, staining intensity, and chromatin texture are among the most accessible H&E descriptors. Area, equivalent diameter, eccentricity, and circularity summarize two-dimensional nuclear profiles. Optical-density estimates after color deconvolution provide stain-specific intensity measurements [2]. Haralick features computed from gray-level co-occurrence matrices describe local staining variation inside each mask [3]. These measurements are only as reliable as the nuclear boundaries from which they are calculated. Segmentation errors change object counts, size distributions, and downstream clusters.

Unsupervised clustering can reveal morphological structure without predefined cell-type labels. Principal component analysis (PCA) reduces correlated features [4], Uniform Manifold Approximation and Projection (UMAP) provides a two-dimensional display [5], and Leiden community detection partitions a neighborhood graph [6]. Cluster labels are exploratory groups. They are not validated biological cell types, and they can change when the random seed, graph, or feature set changes.

This project follows the OmicsLogic Computational Pathology Workshop sequence of image selection, nuclear segmentation, feature extraction, exploratory clustering, and quality control. A later comparison with spatial proteomics is scientifically attractive, but adjacent sections may not contain identical individual cells. The present analysis is restricted to H&E morphology.

**Research question.** To what extent can nuclear morphology, staining intensity, and texture features extracted from H&E-stained bladder tissue characterize nuclear heterogeneity, and how sensitive are the resulting interpretations to segmentation strategy and unsupervised clustering stability?

**Objectives.** (1) Document a reproducible workflow for nuclear segmentation and quantitative feature extraction. (2) Characterize nuclear heterogeneity using morphological, intensity, and texture features. (3) Explore morphological patterns with dimensionality reduction and unsupervised clustering. (4) Evaluate clustering reproducibility. (5) Investigate how alternative segmentation inputs affect nuclear boundaries, object detection, and interpretation. A secondary objective was to test the feasibility of a manual morphology annotation framework for future supervised classification.

## 2. Materials and Methods

### 2.1 Dataset and region selection

The primary dataset is one bladder H&E whole-slide image (Figure 1A). Diagnosis, grade, histological subtype, and tissue-compartment identities have not been independently confirmed and are not inferred here. The slide measures 113,415 × 87,668 pixels at native 40× magnification and 0.263012 µm/pixel, corresponding to approximately 29.83 × 23.06 mm. Two regions of interest (ROIs) were cropped at level 0. Each ROI is 4,096 × 4,096 pixels, or approximately 1,077 × 1,077 µm (about 1.16 mm²).

ROI 1 and ROI 2 were selected as spatially separate fields with visually distinct nuclear packing. ROI 1 contains vessels, densely packed small dark nuclear profiles, and larger surrounding nuclei. ROI 2 contains clustered small dark nuclei, mixed stroma, and a dark linear region that may represent a tissue fold. These notes are visual descriptions. No reviewed fold mask was available, and dark regions were not automatically classified as folds. The study is an exploratory analysis of two selected regions from a single slide. Historical 20× workshop exports were not used for the final measurements. A separate public atlas example, if present in the wider workshop materials, was not part of this analysis.

### 2.2 Image preprocessing and stain separation

Native 40× RGB crops were loaded without further downsampling. Color deconvolution used the Ruifrok–Johnston H&E vectors as implemented in `skimage.color.rgb2hed` [2, 14]. The first optical-density channel is the hematoxylin estimate, the second is the eosin estimate, and the third is a residual channel. Estimated hematoxylin optical density is an image-derived stain estimate. It is not equivalent to a DNA-specific fluorescence measurement. For display and for some segmentation inputs, stain channels were percentile-scaled between the 1st and 99th percentiles.

### 2.3 Nuclear segmentation

Baseline nuclear segmentation used Cellpose-SAM (`CellposeModel`, Cellpose 4.0.8) on the original RGB images [15, 16]. Inference used diameter 50, `normalize=True`, `flow_threshold=0.4`, `cellprob_threshold=0.0`, and `min_size=15`. Diameter is an inference rescaling parameter, not a measured nuclear diameter. An earlier resolution and diameter benchmark compared 20× and 40× inputs and found that native 40× did not increase median nuclear diameter, but produced more plausible circularity and smoother contours. That benchmark is distinct from the later nuclear-versus-expanded segmentation investigation in Section 2.7.

Detected masks were filtered by tissue membership of the centroid, a minimum area of 100 pixels, and a maximum area of 1% of the ROI. Objects whose centroids fell outside tissue were removed as background. Pixel measurements were converted to physical units with 0.263012 µm/pixel. Equivalent diameter was computed as \(d = 2\sqrt{A/\pi}\).

To avoid ambiguity, clustering feature sets and segmentation inputs are named separately. Clustering feature sets A, B, and C are defined in Section 2.5. Segmentation inputs A–D are defined in Section 2.7.

### 2.4 Quantitative feature extraction

Morphology features included area, Crofton perimeter, equivalent diameter, major and minor axis lengths, aspect ratio, eccentricity, solidity, extent, and circularity [12, 14]. Intensity features included RGB channel statistics, grayscale mean and standard deviation, and hematoxylin and eosin optical-density mean and standard deviation. Thirteen Haralick features were computed with Mahotas from the hematoxylin optical-density channel after shared 32-level quantization [3, 13]. Shared limits were estimated from equal samples of nuclear pixels in both ROIs (1st–99th percentiles; seed 42). Texture was marked invalid when fewer than 16 co-occurrence pairs were available. Clustering used five Haralick features: contrast, correlation, entropy, angular second moment, and inverse difference moment.

### 2.5 Dimensionality reduction and clustering

Nuclei touching the ROI boundary or lacking valid Haralick measurements were excluded from clustering. Three feature sets were evaluated. Feature set A used six morphology measurements. Feature set B added stain and grayscale intensity. Feature set C added the five Haralick features and is the baseline clustering analysis. Area, aspect ratio, and Haralick contrast were log1p-transformed. Features were standardized, and PCA retained the smallest number of components explaining at least 90% of variance [4]. An unweighted undirected 15-nearest-neighbor graph was built in PCA space with Euclidean distance. Leiden clustering used resolution 0.50 and seed 42 [6]. UMAP was computed from the same PCA embedding for visualization only (`n_neighbors=15`, `min_dist=0.3`, seed 42) [5]. UMAP coordinates were not used to construct the Leiden graph.

### 2.6 Clustering stability

Stability of feature-set C was assessed by repeating Leiden clustering on a verified fixed neighborhood graph with seeds 42, 7, 99, 1, 2, 3, 11, 13, 17, and 19. Pairwise agreement was summarized with the adjusted Rand index (ARI) [7]. Graph reconstruction reproduced the saved checksum. Cluster-level neighborhood stability was defined as the fraction of a nucleus’s 15 PCA neighbors that retained the same baseline cluster label across seeds. Composition robustness compared ROI 1 minus ROI 2 cluster percentages after matching clusters across seeds by Jaccard similarity of at least 0.25 [8]. Reproducible graph construction does not guarantee reproducible community assignments.

### 2.7 Alternative segmentation investigation

Six 1,024 × 1,024 pixel fields (about 269 × 269 µm) were cropped from the two ROIs (Figure 1B): F1 densely packed dark nuclear profiles, F2 a vascular field, F3 an erythrocyte-rich field, F4 a suspected tissue-fold field, F5 mixed nuclear morphology, and F6 more sparsely distributed nuclear profiles. Four Cellpose-SAM inputs were compared, all with diameter 50: segmentation input A, original RGB H&E; input B, [H, H, H]; input C, [H, E, 0]; and input D, [H, 0, 0]. Hematoxylin and eosin channels were percentile-scaled before stacking.

Objects were matched one-to-one by the Hungarian algorithm on intersection over union (IoU). Match rates were reported at IoU thresholds 0.30, 0.50, and 0.70. Additional comparisons included equivalent diameter, unmatched objects, containment, and pixels present in C but not in A. Potential erythrocyte-like detections were flagged when mean RGB values satisfied red > 140, red > green + 15, red > blue + 15, and blue > 80. These flags are heuristic. They are not measured false-positive rates, and no objects were removed on this basis. Visual review used Napari overlays of the saved masks [10, 11].

### 2.8 Manual annotation pilot

A blinded Napari interface recorded morphology_qc_v1 labels while concealing clustering and feature overlays. The planned pilot was a spatially distributed random sample of 100 nuclei from development blocks. The current file `annotations_current.csv` contains 21 unique ROI 1 objects, all from review pass 1. Primary categories were small round dark nucleus, large round or oval nucleus, elongated or spindle-shaped nucleus, uncertain or ambiguous morphology, and artifact or segmentation failure. Independent shape, size, staining, confidence, and segmentation QC attributes were also recorded. The pilot involved a single reviewer with AI-assisted discussion and calibration. These annotations are not independent expert pathology ground truth. No supervised classifier was trained.

## 3. Results

### 3.1 Nuclear segmentation and feature extraction

Cellpose-SAM detected 11,487 objects in ROI 1 and 11,988 objects in ROI 2. After filtering, 10,606 and 11,073 nuclear profiles were retained (Table 1). Tissue area was 0.893 mm² in ROI 1 and 0.927 mm² in ROI 2, giving densities of 11,879 and 11,948 retained nuclei/mm². Thirty-three retained nuclei touched the ROI boundary in each region. After excluding boundary-touching nuclei and invalid Haralick measurements, 10,573 ROI 1 nuclei and 11,040 ROI 2 nuclei remained eligible for clustering (n = 21,613).

Among eligible nuclei, median equivalent diameter was 4.19 µm in ROI 1 and 4.20 µm in ROI 2 (pooled 4.20 µm). Median area was 13.77 µm² and 13.84 µm². ROI 1 nuclei were slightly more elongated (median eccentricity 0.703 versus 0.653) and slightly less circular (0.932 versus 0.948). Median hematoxylin optical density was similar (0.056 versus 0.058). Median Haralick contrast was 10.68 in ROI 1 and 8.83 in ROI 2, a 21.0% higher ROI 1 median. After weighting by pooled area-by-hematoxylin strata, the relative contrast difference remained 22.3%. Median entropy differed by only 2.8%.

### 3.2 Nuclear morphological heterogeneity

Feature distributions overlapped substantially between ROIs, but they were not identical (Figure 2C). Area and diameter were right-skewed. Circularity was concentrated near 1, with a tail of less circular profiles. Eccentricity spanned nearly the full 0–1 range. Hematoxylin optical density and Haralick entropy also showed continuous rather than discrete variation. These measurements describe heterogeneity of two-dimensional nuclear profiles. They do not by themselves identify cell types.

### 3.3 Unsupervised clustering and spatial distribution

Feature set C retained 7 principal components, explaining 92.3% of variance (PC1 38.6%, PC2 19.7%, PC3 13.9%; Figure 3A). Leiden clustering produced 7 groups containing 5,064, 5,031, 4,159, 3,376, 1,537, 1,355, and 1,091 nuclei (23.4%, 23.3%, 19.2%, 15.6%, 7.1%, 6.3%, and 5.0%). The PCA-space silhouette score was 0.086, indicating weak separation. UMAP showed overlapping neighborhoods rather than isolated islands (Figure 3B). Feature-set A produced 14 clusters and feature-set B produced 6 clusters; ARI between feature-set partitions was low (A versus C, 0.128; B versus C, 0.224).

Cluster medians distinguished descriptive morphological groups (Figure 3C). Cluster 0 contained relatively small, dark profiles (median diameter 3.97 µm; hematoxylin OD 0.071; contrast 13.06). Cluster 1 contained more elongated profiles (median eccentricity 0.843; aspect ratio 1.86; circularity 0.823) and was more common in ROI 1 (28.8% versus 18.0%). Cluster 2 had lower contrast (6.41). Cluster 4 contained larger, paler profiles (median diameter 5.18 µm; hematoxylin OD 0.026; contrast 2.66). Cluster 5 contained small, dark, relatively circular profiles and was more common in ROI 2 (8.6% versus 3.8%). Cluster 6 contained larger profiles (median diameter 5.25 µm). Spatial maps showed mixed local neighborhoods rather than exclusive regional occupancy (Figure 4A, B). These labels remain descriptive.

### 3.4 Clustering stability

The previously cited mean pairwise ARI of approximately 0.431 belongs to feature-set C Leiden clustering on the fixed 15-nearest-neighbor graph. Across the 45 seed pairs, mean ARI was 0.431, median ARI 0.426, minimum 0.289, and maximum 0.565 (Figure 4C). An earlier three-seed calculation on the same baseline graph gave a mean ARI of 0.459; that value is not the ten-seed result. Graph reconstruction was exact, so the observed variability arose from Leiden initialization rather than from rebuilding the neighborhood graph.

Neighborhood-stability medians were high within the baseline partition (0.867–0.963; Figure 4D), but cluster matching across seeds was uneven. Clusters 1–4 retained the direction of the ROI composition difference in every adequately matched seed. Cluster 0 changed direction across seeds. Clusters 5 and 6 matched adequately in only 2 of 9 and 1 of 9 comparison seeds. Limited clustering stability is therefore an important result: some composition findings are more reproducible than the identities of the smaller clusters.

### 3.5 Effects of segmentation strategy

Across the six fields, segmentation input A detected 4,495 objects, B 5,211, C 6,182, and D 5,367 (Table 2). Pooled median equivalent diameters were 4.05, 4.08, 5.55, and 4.24 µm. Input C therefore produced both more objects and larger masks. At IoU ≥ 0.50, the fraction of A objects matched to C ranged from 22.9% in F4 to 80.2% in F6. Match rates were much higher at IoU ≥ 0.30, indicating that many A–C pairs overlapped but did not share a tight boundary.

In F1, A detected 1,269 objects and C detected 1,727; the A match rate at IoU 0.50 was 36.7%, and the median paired C − A diameter difference was 1.38 µm. In F5, counts were 1,072 versus 1,433, with a 48.2% match rate and a 1.42 µm paired diameter increase. In F6, counts were closer (258 versus 322), the match rate was 80.2%, and the paired diameter increase was 0.76 µm. In F3, A detected only 83 objects, whereas C detected 414. Additional C pixels, relative to shared pixels, had lower hematoxylin optical density in 99.3% of matched A–C objects and higher eosin optical density in 95.8%. Visual review showed that C often extended beyond dark nuclear interiors into surrounding cytoplasm or extracellular space (Figure 5). Input C is therefore an expanded segmentation input, not validated whole-cell segmentation. RGB input A was retained as the reference nuclear method because its masks more closely followed dark nuclear profiles and did not show the same systematic expansion.

### 3.6 Erythrocyte-like detections and stain separation

In F3, the heuristic flag identified 0 of 83 A objects, 269 of 359 B objects (74.9%), 306 of 414 C objects (73.9%), and 277 of 367 D objects (75.5%). Residual erythrocyte-like structures remained visible in the estimated hematoxylin channel (Figure 6A). Input D contained no eosin channel, so eosin contrast cannot explain every residual detection. The exact cause of the residual signal was not established. Because the flag itself uses RGB color, subsequent stain-intensity comparisons of flagged objects are not independent of the detection rule. No objects were removed on the basis of these flags.

### 3.7 Exploratory manual annotation findings

The current annotation table contains 21 unique objects, all from ROI 1 and review pass 1 (Table 3). Primary labels were elongated or spindle-shaped (7), uncertain or ambiguous (7), small round dark (5), and large round or oval (2). No object was labeled as an artifact or segmentation failure. Segmentation QC was acceptable for 16 objects, uncertain for 4, and partial or undersized for 1. Five of the seven ambiguous annotations had acceptable segmentation QC, indicating that morphological uncertainty was not explained solely by mask failure.

Identical recorded shape, size, and staining combinations sometimes received different primary labels. ROI_1_510 and ROI_1_8283 were both recorded as oval, medium, and intermediate, but were labeled large round or oval and small round dark. ROI_1_977 and ROI_1_8630 were both recorded as round, medium, and intermediate, but were labeled small round dark and uncertain or ambiguous. The combined categories therefore did not map uniquely onto the independent attributes. The sample is too small to estimate class prevalence, classification performance, or annotation reproducibility.

## 4. Discussion

The two ROIs had similar nuclear density and median size, yet they differed in elongation, texture, and cluster composition. Feature-set C recovered descriptive groups of small dark profiles, elongated profiles, and larger paler profiles. Those groups are useful for exploring heterogeneity. They are not validated cell types, and the low silhouette score shows that the feature space is continuous.

Segmentation strategy changed the objects being measured. RGB input A produced nuclear-scale masks. Input C expanded many masks and increased detections, especially in dense or erythrocyte-rich fields. Extra C pixels tended to have lower hematoxylin and higher eosin signal, consistent with inclusion of non-nuclear tissue. Because later clustering used the RGB masks, those clustering results should be interpreted as properties of the reference nuclear profiles, not of expanded C objects.

Stain deconvolution made hematoxylin and eosin estimates available, but separation was imperfect. Erythrocyte-like structures remained visible in the hematoxylin display, and color-based flags cannot serve as independent validation. Combined morphology labels were also unstable relative to independent shape, size, and staining attributes. Future annotation may be more reliable if those attributes remain separate.

H&E morphology could later be compared with spatial proteomics at a regional scale. Adjacent sections may not contain the same individual cells, so one-to-one nuclear matching should not be assumed. The present study remains exploratory. It does not establish diagnostic or clinical utility.

## 5. Limitations

This is a single-slide study with two selected ROIs, so ROI selection bias is possible. No independent pathology ground truth is available. Measurements describe two-dimensional nuclear profiles in tissue sections. Segmentation boundaries remain uncertain, and stain separation is imperfect. Clustering is sensitive to random initialization, and some clusters rematch poorly across seeds. The annotation pilot is small, limited to ROI 1, and based on a single reviewer with AI-assisted calibration. No supervised classifier was trained or independently validated. Nuclei from one slide are not independent biological replicates.

## 6. Future Directions

Further work should expand manual annotation, keep shape, size, and staining labels independent, and train a Random Forest only after spatially separated training and evaluation sets are available. Simple feature-based baselines should be compared with any classifier. Additional tissue samples are needed before biological generalization. H&E-derived nuclear morphology can later be compared with CellDIVE spatial proteomics at a regional scale, recognizing that adjacent sections may not contain identical cells.

## 7. Conclusion

A reproducible H&E workflow segmented 21,679 nuclear profiles in two bladder ROIs and quantified morphology, staining, and texture in 21,613 eligible nuclei. The measurements revealed continuous nuclear heterogeneity and seven exploratory Leiden groups, but mean clustering agreement across seeds was only moderate (ARI 0.431). Alternative segmentation inputs changed object counts and mask size, and erythrocyte-like detections remained a confounder after stain separation. Quantitative nuclear morphology is a useful framework for exploring tissue heterogeneity, while segmentation quality and clustering reproducibility constrain biological interpretation.

## 8. References

1. Bera, K., Schalper, K. A., Rimm, D. L., Velcheti, V. & Madabhushi, A. Artificial intelligence in digital pathology — new tools for diagnosis and precision oncology. *Nature Reviews Clinical Oncology* 16, 703–715 (2019). https://doi.org/10.1038/s41571-019-0252-y
2. Ruifrok, A. C. & Johnston, D. A. Quantification of histochemical staining by color deconvolution. *Analytical and Quantitative Cytology and Histology* 23, 291–299 (2001).
3. Haralick, R. M., Shanmugam, K. & Dinstein, I. Textural features for image classification. *IEEE Transactions on Systems, Man, and Cybernetics* SMC-3, 610–621 (1973). https://doi.org/10.1109/TSMC.1973.4309314
4. Jolliffe, I. T. *Principal Component Analysis*, 2nd edition. Springer (2002). https://doi.org/10.1007/b98835
5. McInnes, L., Healy, J. & Melville, J. UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction. arXiv:1802.03426 (2018). https://doi.org/10.48550/arXiv.1802.03426
6. Traag, V. A., Waltman, L. & van Eck, N. J. From Louvain to Leiden: guaranteeing well-connected communities. *Scientific Reports* 9, 5233 (2019). https://doi.org/10.1038/s41598-019-41695-z
7. Hubert, L. & Arabie, P. Comparing partitions. *Journal of Classification* 2, 193–218 (1985). https://doi.org/10.1007/BF01908075
8. Jaccard, P. The distribution of the flora in the alpine zone. *New Phytologist* 11, 37–50 (1912). https://doi.org/10.1111/j.1469-8137.1912.tb05611.x
9. Rousseeuw, P. J. Silhouettes: a graphical aid to the interpretation and validation of cluster analysis. *Journal of Computational and Applied Mathematics* 20, 53–65 (1987). https://doi.org/10.1016/0377-0427(87)90125-7
10. napari contributors. napari: a multi-dimensional image viewer for Python. Zenodo. https://doi.org/10.5281/zenodo.3555620
11. napari stable documentation. https://napari.org/stable/
12. scikit-image `regionprops` documentation. https://scikit-image.org/docs/stable/api/skimage.measure.html
13. Coelho, L. P. Mahotas: Open source software for scriptable computer vision. *Journal of Open Research Software* 1, e3 (2013). https://doi.org/10.5334/jors.ac
14. van der Walt, S. et al. scikit-image: image processing in Python. *PeerJ* 2, e453 (2014). https://doi.org/10.7717/peerj.453
15. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. *Nature Methods* 18, 100–106 (2021). https://doi.org/10.1038/s41592-020-01018-x
16. Pachitariu, M., Rariden, M. & Stringer, C. Cellpose-SAM: superhuman generalization for cellular segmentation. *bioRxiv* (2025). https://doi.org/10.1101/2025.04.28.651001

Software used for the saved analysis included Cellpose 4.0.8, NumPy 2.2.6, pandas 2.3.3, scikit-learn 1.7.2, scikit-image 0.25.2, UMAP 0.6.1, leidenalg 0.12.0, igraph 1.0.0, and Mahotas 1.4.18.

## Figures and tables

Figure 1. Tissue overview. (A) Whole-slide H&E thumbnail with ROI 1 and ROI 2 locations and a 5 mm scale bar. (B) Native 40× ROI crops showing the six comparison fields.

Figure 2. Baseline nuclear segmentation and feature distributions.

Figure 3. Clustering feature set C: PCA variance, UMAP, and cluster heatmap.

Figure 4. Spatial distribution and clustering stability for feature set C.

Figure 5. Segmentation inputs A and C in representative fields.

Figure 6. Erythrocyte-rich field F3 and diameter distributions for segmentation inputs A–D.

Table 1. Dataset and nuclear segmentation summary by ROI.

Table 2. Segmentation-input comparison across the six Notebook 12 fields.

Table 3. Exploratory manual annotation results.
