# Random Forest annotation recommendation

Do not train a Random Forest model until segmentation review and a blinded morphology pilot are complete. Experiment A remains the reference segmentation. Experiment C is exploratory.

## Two classification objectives

**Option A. Nuclear morphology.** Use the existing protocol categories: small round dark nuclei, larger round or oval nuclei, elongated or spindle-shaped nuclei, uncertain, and artifact or segmentation failure. Shape, size, staining, and confidence stay optional. This matches what a reviewer can see on H&E without assigning a cell type. It is the more defensible first target. Adding a separate irregular class to the primary label would make the first decision harder, because irregularity overlaps with elongation, partial masks, and merges.

**Option B. Putative biological classification.** Categories such as lymphocyte-like, epithelial-like, stromal-like, and uncertain or other. These names are hypotheses. Epithelial-like nuclei are not automatically malignant. Small dark nuclei are not automatically tumor-infiltrating lymphocytes. Without pathologist confirmation, Option B should stay descriptive and secondary.

Leiden cluster IDs are not ground truth. Segmentation QC categories are not biological classes.

## Recommended next step

Use Option A.

1. Finish visual A-versus-C review on the six Notebook 12 fields. Record only exploratory QC notes.
2. Run a blinded pilot of 50 Experiment A nuclei from each ROI, plus a small repeated subset.
3. Keep uncertain and poorly segmented objects out of the first training set, and report how many were excluded.
4. Split training and evaluation by spatially separated tissue blocks. Do not use a random nucleus-level split as the primary result.
5. Keep a held-out evaluation set untouched during feature selection.
6. Drop near-duplicate predictors, such as area and equivalent diameter together, from the primary model or report them as a sensitivity check.
7. Do not use Leiden labels, UMAP coordinates, or the same nuclei both to invent a class rule and to score the classifier.
8. Compare two review passes on the repeated subset before expanding toward 300 to 600 nuclei.

The existing plan in [random_forest_analysis_plan.md](random_forest_analysis_plan.md) remains the modeling outline. This note only sets the annotation order.
