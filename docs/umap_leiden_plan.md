# Planned UMAP and Leiden clustering notebook

`notebooks/07_umap_leiden_clustering.ipynb` is optional and is not implemented yet.

## Questions

- Can unsupervised clustering of nuclear morphology, stain intensity, color, and texture identify distinct morphological populations?
- Do those populations correspond to recognizable tissue structures?
- How much agreement exists between morphology clusters and later Random Forest labels?
- Does clustering reveal populations missed by a binary rule?

## Planned AnnData structure

- `adata.X`: numerical morphology, intensity, color, and texture features
- `adata.obs`: nuclear ID, ROI ID, QC flags, boundary status, later classifier labels
- `adata.var`: feature names, categories, and units
- `adata.obsm["spatial"]`: physical centroid coordinates

Nuclear IDs, ROI identifiers, spatial coordinates, and classifier outputs will not be used as clustering features in the initial morphology-only analysis.

## Planned workflow

1. Inspect missing values and feature distributions.
2. Remove invalid or uninformative features.
3. Transform skewed measurements if needed.
4. Standardize features.
5. PCA.
6. Nearest-neighbor graph.
7. UMAP for visualization only.
8. Leiden clustering on the neighbor graph, not on UMAP coordinates.
9. Characterize clusters with morphology and stain measurements.
10. Map clusters back onto H&E.

Leiden clusters will not be interpreted automatically as confirmed cell types. This notebook should not delay the workshop mini-thesis.
