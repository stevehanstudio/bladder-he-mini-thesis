# Random Forest analysis plan

This document is a plan. The Random Forest models are not trained in the current iteration.

The recommended annotation order is in [rf_annotation_recommendation.md](rf_annotation_recommendation.md). Prefer nuclear morphology classes for the first model. Do not treat putative cell-type names as confirmed biology.

## Classification objective

The planned classifier will predict manually assigned nuclear morphology from Experiment A measurements. The labels describe visible appearance. They are not Leiden cluster IDs and they are not pathologist-confirmed cell types.

This supervised analysis differs from the existing unsupervised Leiden clustering. Leiden groups nuclei by similarity in a selected feature space without using human labels. The Random Forest will instead learn to reproduce the reviewer's morphology categories from the same kinds of measurements. Agreement with those labels would show that the chosen features can recover the annotation scheme. It would not establish biological cell identity.

## Proposed labels

Keep the existing protocol `morphology_qc_v1` categories:

- Small round dark nucleus
- Large round or oval nucleus
- Elongated or spindle-shaped nucleus
- Uncertain or ambiguous morphology
- Artifact or segmentation failure

These are simpler for a beginner than adding a separate irregular class to the primary label. Shape, size, staining intensity, and confidence remain optional attributes. Segmentation quality stays a separate assessment.

The proposed five-way scheme that adds "irregular or atypically shaped nucleus" was reviewed and not adopted as the primary label. Irregularity often overlaps with elongation, partial masks, and merges. Recording irregularity as an optional shape attribute keeps the primary decision simpler.

## Training and evaluation data

Use the blinded pilot annotations from development spatial blocks only. Reserved checkerboard evaluation blocks stay unused during model development.

When class counts allow, expand toward 300 to 600 reviewed nuclei. Do not invent labels from Leiden IDs or extracted features.

Uncertain annotations and unacceptable segmentation masks are excluded from the first training and evaluation sets. Report how many nuclei were excluded for each reason.

## Spatially separated validation

Neighboring nuclei are correlated, so a random nucleus-level split can overestimate performance. Train on development blocks and evaluate on reserved blocks after the annotation protocol is stable.

When class counts allow, add ROI 1 to ROI 2 and ROI 2 to ROI 1 transfer experiments as sensitivity analyses.

## Models

Use the same training and testing nuclei for all three models.

| Model | Features |
|---|---|
| RF-A | Morphology only |
| RF-B | Morphology plus staining intensity |
| RF-C | Morphology plus staining intensity plus selected Haralick texture |

Start with 100 trees and `random_state=42` to stay close to the workshop setting.

Do not use Leiden assignments, UMAP coordinates, spatial coordinates, object IDs, or ROI identifiers as predictors in the primary models.

## Class imbalance and redundant features

Report class counts before training. If one morphology class dominates, include a majority-class baseline and use macro-averaged metrics.

Area and equivalent diameter are redundant. Keep one size feature in the primary model, or report the pair as a sensitivity check. Review other highly correlated predictors before interpreting feature importance.

## Metrics

Report:

- Confusion matrix
- Precision, recall, and F1-score per class
- Macro F1-score
- Overall accuracy and balanced accuracy
- Class probabilities
- Held-out permutation feature importance
- Representative misclassified nuclei

## Limitations

This project has one specimen and two ROIs. Performance on these fields may not transfer to another slide, stain batch, or tissue region. Predicting manually assigned morphology labels does not establish biological cell identity.
