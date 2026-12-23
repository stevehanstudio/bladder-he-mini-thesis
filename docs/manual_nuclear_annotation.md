# Manual nuclear morphology annotation

This workflow collects provisional morphology and segmentation-QC labels. It does not assign confirmed cell types.

## Prepare queues

```bash
conda activate comp_path_workshop
python scripts/prepare_annotation_sets.py
```

The pilot queue contains 50 spatially distributed nuclei from each ROI, drawn from development spatial blocks only. Reserved evaluation blocks are excluded. The supplemental and repeat-blinded queues stay separate. If annotations already exist, `prepare_annotation_sets.py` leaves the queues unchanged.

## Launch blinded review

```bash
conda activate napari-env
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_2 --annotate --sample-set pilot_random
python scripts/launch_napari.py --roi ROI_1 --annotate --sample-set repeat_blinded --review-pass 2
```

If the requested queue is missing, the annotation dock shows an error and does not silently open the entire ROI. Use `--sample-set roi_all` only when you intentionally want full-ROI review.

Blinded mode hides Leiden colors, UMAP cluster identities, calculated morphology measurements, and Experiment C comparison overlays. The reviewer can inspect the original H&E image, surrounding tissue context, and the Experiment A boundary. Uncheck **Show segmentation outline** to hide the boundary. Uncertain remains available. Uncheck **Blinded review mode** only after the annotation decision if you want to inspect those exploratory views.

A visual guide is in `figures/10_manual_annotation/annotation_guide/`. The examples come from development nuclei and show H&E beside the Experiment A boundary. They illustrate appearance only.

## Save and resume

Annotations are written to `results/annotations/nuclear_morphology/annotations_current.csv`. Revision history is appended to `annotations_history.jsonl`. Session position is stored in `session_state.json`. These files stay local. To resume, relaunch the same ROI, sample set, and review pass. The dock restores the last saved index for that session.

Each record stores `object_id`, `roi_id`, segmentation label, morphology annotation, segmentation QC, optional confidence, optional shape/size/stain attributes, reviewer identifier, timestamp, notes, protocol version, and review pass. A repeated blinded pass does not display the first-pass answers.

## After review

Count morphology and QC categories from the saved table. Do not treat Leiden clusters as the annotation key. Expand toward 300 to 600 reviewed nuclei only after the pilot review and the repeated blinded subset have been inspected.
