# Manual nuclear morphology annotation

This workflow collects provisional morphology and segmentation-QC labels. It does not assign confirmed cell types.

Annotation uses confidential unpublished H&E images from the Peng He Lab CellDIVE bladder project at UCSF. Nuclear thumbnails and viewer screenshots are not to be shared, redistributed, or uploaded.

Annotation mode opens a dedicated viewer. It does not load Leiden controls, UMAP, the feature explorer, or the measurement inspector.

## Prepare queues

```bash
conda activate comp_path_workshop
python scripts/prepare_annotation_sets.py
```

The pilot queue contains 50 spatially distributed nuclei from each ROI, drawn from development spatial blocks only. The blinded repeat subset contains 10 nuclei from ROI 1 and 10 nuclei from ROI 2, selected from the pilot queue. Reserved evaluation blocks are excluded. If annotations already exist, `prepare_annotation_sets.py` leaves the queues unchanged.

## Launch blinded review

```bash
conda activate napari-env
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set repeat_blinded --review-pass 2
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set repeat_blinded --review-pass 2
```

The annotation window opens first. The H&E image, masks, and queue then load in the background, and the first nucleus becomes ready after that. The loading dock reports progress and any load error.

Low-resource launch, with reduced CPU priority and two numerical threads:

```bash
bash scripts/launch_annotation.sh ROI_1 pilot_random
bash scripts/launch_annotation.sh ROI_2 pilot_random
REVIEW_PASS=2 bash scripts/launch_annotation.sh ROI_1 repeat_blinded
REVIEW_PASS=2 bash scripts/launch_annotation.sh ROI_2 repeat_blinded
```

Optional controls:

```bash
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random --cpu-threads 2
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random --profile-startup
BACKGROUND=1 bash scripts/launch_annotation.sh ROI_1 pilot_random
```

`--profile-startup` writes `results/diagnostics/startup_profile.json`. The shell launcher writes a timestamped log under `results/diagnostics/`.

If the requested queue is missing, the annotation dock shows an error and does not silently open the entire ROI.

The viewer opens on the current queued nucleus, centers the camera on that nucleus, and uses an approximately 80 µm standard field of view. The selected nucleus is outlined in cyan. All nuclear boundaries and the translucent fill stay off until you enable them.

Blinded review shows the original H&E image, surrounding tissue context, and the Experiment A boundary. It does not show Leiden clusters, UMAP positions, predicted labels, or quantitative measurements.

A visual guide is available from **Open annotation guide**. The examples come from development nuclei that are not in the pilot or repeat queues.

## Keyboard shortcuts

These shortcuts apply only in annotation mode and are ignored while typing in a text field.

- `1`–`5`: morphology categories
- `Enter`: save and next
- `Left`: previous
- `Right`: next without saving, with a warning if there are unsaved changes
- `C`: recenter
- `H`: toggle selected outline
- `B`: toggle all nuclear boundaries
- `R`: reset standard zoom
- `Ctrl+Z`: undo

## Save and resume

Annotations are written to `results/annotations/nuclear_morphology/annotations_current.csv`. Revision history is appended to `annotations_history.jsonl`. Session position is stored in `session_state.json`. These files stay local. To resume, relaunch the same ROI, sample set, and review pass.

Each record stores `object_id`, `roi_id`, segmentation label, morphology annotation, segmentation QC, optional confidence, optional shape/size/stain attributes, reviewer identifier, timestamp, notes, protocol version, and review pass. A repeated blinded pass does not display the first-pass answers.

## After review

Count morphology and QC categories from the saved table. Do not treat Leiden clusters as the annotation key. Expand toward 300 to 600 reviewed nuclei only after the pilot review and the repeated blinded subset have been inspected.
