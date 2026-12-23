# Random Forest analysis plan

This document is a plan. The final Random Forest models are not trained in the current iteration.

The recommended annotation order is in [rf_annotation_recommendation.md](rf_annotation_recommendation.md). Prefer nuclear morphology classes for the first model. Do not treat putative cell-type names as confirmed biology.

## Target

The planned classification target is manually annotated nuclear morphology, not Leiden cluster ID and not a pathologist-confirmed cell type.

Initial supervised classes:

- Small round dark nuclei
- Large round or oval nuclei
- Elongated or spindle-shaped nuclei

Uncertain annotations and unacceptable segmentation masks are excluded from the first training and evaluation sets. Those exclusions make the classifier applicable only to nuclei that a reviewer judged morphologically readable and adequately segmented.

## Models

Use the same training and testing nuclei for all three models.

| Model | Features |
|---|---|
| RF-A | Morphology only |
| RF-B | Morphology plus staining intensity |
| RF-C | Morphology plus staining intensity plus selected Haralick texture |

Start with 100 trees and `random_state=42` to stay close to the workshop setting.

Do not use Leiden assignments, UMAP coordinates, spatial coordinates, object IDs, or ROI identifiers as predictors in the primary models.

A later experiment that tries to predict Leiden labels must be labeled as an exploratory cluster-interpretation exercise and kept separate.

## Evaluation design

Use spatially separated training and evaluation blocks. Neighboring nuclei are correlated, so a random nucleus-level split can overestimate performance.

When class counts allow, add ROI 1 to ROI 2 and ROI 2 to ROI 1 transfer experiments as sensitivity analyses.

Report:

- Overall accuracy
- Balanced accuracy
- Macro F1 score
- Per-class precision and recall
- Confusion matrix
- Class probabilities
- Held-out permutation feature importance
- Representative misclassified nuclei
- Predicted morphology overlays
- Population counts and percentages

Include a majority-class baseline.

## Interpretation limit

The classifier will reproduce human morphological judgments from this review protocol. Those judgments are not equivalent to pathologist-confirmed cell identities.
