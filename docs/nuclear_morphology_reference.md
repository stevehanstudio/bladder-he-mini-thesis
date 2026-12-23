# Nuclear morphology reference

This guide is for visual review before manual annotation. The examples are descriptive. They are not cell-type labels and they are not independent validation data.

## Nuclear size

Look at the stained nucleus and the mask together. Area and equivalent diameter describe the segmented profile. A small mask can come from a small nucleus or from partial segmentation. Median equivalent diameter in this dataset is about 4.2 µm.

## Nuclear shape

Round, oval, elongated, and irregular are visual descriptions. Eccentricity and aspect ratio increase with elongation. Solidity falls when the outline is concave. A visibly elongated nucleus can still share a Leiden cluster with rounder nuclei because clustering uses several features at once.

## Nuclear staining

Hematoxylin usually makes nuclei blue-purple. Higher hematoxylin optical density generally means stronger absorption. Darkness alone does not identify a cell type.

## Nuclear texture

Texture describes spatial variation inside the mask. Haralick contrast and entropy are easier to discuss than the information measures of correlation. Small masks have fewer pixel pairs and less stable texture estimates.

## Segmentation quality

Check whether the outline follows the nuclear edge, whether two nuclei are merged, whether one nucleus is split, and whether the object is truncated by the ROI border. Automatically selected QC candidates in the atlas are unreviewed.

## Common artifacts

Possible confounders include tissue folds, stain deposits, red blood cells, vessels, blur, and edge truncation. Dark staining alone is not evidence of a fold.

## Ambiguous examples

If size, shape, staining, and mask quality disagree, record uncertainty. Do not force a morphology class to match a Leiden label.

Atlas figures: `figures/11_nuclear_morphology_atlas/`. Printable PDF: `figures/11_nuclear_morphology_atlas/annotation_guide/nuclear_morphology_reference.pdf`.
