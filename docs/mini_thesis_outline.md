# Proposed mini-thesis outline

The final Word mini-thesis and simplified Colab notebook have not been created yet. This outline keeps the submission manageable.

## Main sections

1. Introduction and research motivation
2. Bladder H&E dataset and ROI selection
3. Cellpose-SAM nuclear segmentation
4. Nuclear morphology, staining, and texture feature extraction
5. Exploratory PCA, Leiden clustering, and UMAP
6. Manual morphology annotation
7. Supervised Random Forest classification
8. Comparison between ROI 1 and ROI 2
9. Limitations and future CellDIVE integration
10. Conclusion

## Main figures and tables

- Whole-slide and ROI overview
- Representative H&E with Experiment A nuclear boundaries
- Nuclear feature summary for ROI 1 and ROI 2
- PCA variance and Leiden cluster composition
- UMAP colored by Leiden cluster
- One cluster-interpretation figure, such as the Experiment C heatmap or grouped percentages
- Manual annotation category counts after the pilot review
- Random Forest confusion matrix and per-class metrics, after training
- ROI 1 versus ROI 2 comparison of morphology classes or cluster composition

## Supplementary material

These investigations can be summarized briefly in the main text or kept as supplements:

- 20x versus 40x segmentation comparison
- Detailed Leiden stability analysis
- Complete nuclear morphology atlas
- Detailed Haralick feature explanations
- RGB versus separated-stain segmentation experiments
- Red blood cell segmentation investigation
- Napari implementation details
