# Glossary

**Adjusted Rand Index (ARI).** A score comparing two partitions of the same nuclei. It ignores the arbitrary cluster numbers. Values near 1 mean the partitions agree; values near 0 mean agreement is close to chance.

**Array coordinates.** Pixel indices in `(row, column)` order. These are the coordinates used to index NumPy masks.

**Cellpose.** A deep-learning segmentation method used here to outline nuclear profiles on the native 40x H&E crops.

**Cliff's delta.** A descriptive effect size equal to the probability that a random ROI 1 value exceeds a random ROI 2 value, minus the reverse probability.

**Equivalent diameter.** The diameter of a circle with the same area as the segmented nuclear profile.

**Gray-level co-occurrence matrix (GLCM).** A table counting how often pairs of quantized gray levels occur at a chosen distance and orientation.

**Haralick features.** Texture measurements computed from a GLCM. In this project they describe staining variation inside nuclear masks.

**Cohen's kappa.** An agreement score that compares observed label agreement with the agreement expected from the two label frequencies.

**Jaccard similarity.** The size of the intersection of two sets divided by the size of their union.

**Neighborhood purity.** The fraction of a nucleus's nearest neighbors that share its cluster label.

**Neighborhood entropy.** A measure of how mixed the cluster labels are among a nucleus's nearest neighbors. A uniform neighborhood has entropy 0.

**Leiden clustering.** A community-detection algorithm applied to a nearest-neighbor graph of nuclear feature vectors.

**Micrometers per pixel (MPP).** The physical size of one native 40x pixel, 0.263012 µm in this dataset.

**Napari world coordinates.** The coordinate system used by napari mouse events and the camera. With the current layer scale, these values are in micrometers.

**Optical density (OD).** A logarithmic measure of stain absorption after color deconvolution.

**Principal component analysis (PCA).** A linear transform that rewrites correlated measurements as orthogonal components ordered by explained variance.

**Pseudoreplication.** Treating many correlated nuclei from one specimen as if they were independent biological samples.

**Projection fidelity.** The degree to which a low-dimensional picture, such as UMAP, preserves neighbor relationships from the original feature space.

**Silhouette score.** A measure of how similar a nucleus is to its own cluster compared with the nearest other cluster. Positive values mean the nucleus is closer to its own cluster. Negative values mean it is closer to another cluster.

**UMAP.** A nonlinear embedding used here only for visualization. Leiden clustering is performed on the PCA neighborhood graph, not on UMAP coordinates.
