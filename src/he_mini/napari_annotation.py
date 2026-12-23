"""Manual nuclear morphology annotation dock for napari.

Blinded review mode hides Leiden labels, UMAP cluster identities, and
calculated morphology measurements so annotation is less exposed to
confirmation bias. Exploratory viewing remains available separately.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from he_mini.annotation import (
    CONFIDENCE_LEVELS,
    MORPHOLOGY_CATEGORIES,
    MORPHOLOGY_LABELS,
    PROTOCOL_VERSION,
    SEGMENTATION_QC,
    SEGMENTATION_QC_LABELS,
    SHAPE_ATTRIBUTES,
    SIZE_ATTRIBUTES,
    STAIN_ATTRIBUTES,
    MissingAnnotationQueue,
    load_annotation_queue,
    load_current_annotations,
    load_session_for,
    lookup_annotation,
    restore_annotation,
    save_annotation,
    save_session_state,
    should_reveal_previous_answers,
)
from he_mini.napari_viewer import crop_nucleus_views
from he_mini.paths import project_root

UNSELECTED = ""


class AnnotationDock:
    def __init__(
        self,
        session,
        sample_set: str = "pilot_random",
        blinded: bool = True,
        review_pass: int | None = None,
    ):
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import (
            QComboBox,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QPushButton,
            QTextEdit,
            QVBoxLayout,
            QWidget,
            QCheckBox,
        )

        self.session = session
        self.viewer = session.viewer
        self.bundle = session.bundle
        self.root = Path(self.bundle.get("root") or project_root())
        self.sample_set = sample_set
        self.blinded = blinded
        self.review_pass = int(review_pass if review_pass is not None else (2 if sample_set == "repeat_blinded" else 1))
        self.history_stack: list[dict] = []
        self.queue_error = ""
        self.queue = self._load_queue()
        self.index = 0
        self.widget = QWidget()
        layout = QVBoxLayout()
        self.progress = QLabel("Annotation")
        self.object_label = QLabel("No nucleus")
        self.crop_label = QLabel()
        self.crop_label.setMinimumHeight(180)
        self.show_outline = QCheckBox("Show segmentation outline")
        self.show_outline.setChecked(True)
        self.blind_box = QCheckBox("Blinded review mode")
        self.blind_box.setChecked(blinded)
        self.morphology = QComboBox()
        self.morphology.addItem("Select morphology", UNSELECTED)
        for key in MORPHOLOGY_CATEGORIES:
            self.morphology.addItem(MORPHOLOGY_LABELS[key], key)
        self.qc = QComboBox()
        self.qc.addItem("Select segmentation QC", UNSELECTED)
        for key in SEGMENTATION_QC:
            self.qc.addItem(SEGMENTATION_QC_LABELS[key], key)
        self.confidence = QComboBox()
        self.confidence.addItem("Optional confidence", UNSELECTED)
        self.confidence.addItems(CONFIDENCE_LEVELS)
        self.shape_attr = QComboBox()
        self.shape_attr.addItem("Optional shape", UNSELECTED)
        self.shape_attr.addItems(SHAPE_ATTRIBUTES)
        self.size_attr = QComboBox()
        self.size_attr.addItem("Optional relative size", UNSELECTED)
        self.size_attr.addItems(SIZE_ATTRIBUTES)
        self.stain_attr = QComboBox()
        self.stain_attr.addItem("Optional staining", UNSELECTED)
        self.stain_attr.addItems(STAIN_ATTRIBUTES)
        self.reviewer = QLineEdit("reviewer")
        self.notes = QTextEdit()
        self.notes.setMaximumHeight(70)
        buttons = QHBoxLayout()
        prev_btn = QPushButton("Previous")
        next_btn = QPushButton("Next")
        skip_btn = QPushButton("Skip")
        undo_btn = QPushButton("Undo")
        save_btn = QPushButton("Save")
        prev_btn.clicked.connect(self.previous_nucleus)
        next_btn.clicked.connect(self.next_nucleus)
        skip_btn.clicked.connect(self.skip_nucleus)
        undo_btn.clicked.connect(self.undo)
        save_btn.clicked.connect(self.save_current)
        for btn in (prev_btn, next_btn, skip_btn, undo_btn, save_btn):
            buttons.addWidget(btn)
        layout.addWidget(QLabel("Manual nuclear annotation"))
        layout.addWidget(self.progress)
        layout.addWidget(self.object_label)
        layout.addWidget(self.crop_label)
        layout.addWidget(self.show_outline)
        layout.addWidget(self.blind_box)
        layout.addWidget(QLabel("Morphology"))
        layout.addWidget(self.morphology)
        layout.addWidget(QLabel("Segmentation QC"))
        layout.addWidget(self.qc)
        layout.addWidget(QLabel("Confidence"))
        layout.addWidget(self.confidence)
        layout.addWidget(QLabel("Optional shape"))
        layout.addWidget(self.shape_attr)
        layout.addWidget(QLabel("Optional relative size"))
        layout.addWidget(self.size_attr)
        layout.addWidget(QLabel("Optional staining"))
        layout.addWidget(self.stain_attr)
        layout.addWidget(QLabel("Reviewer"))
        layout.addWidget(self.reviewer)
        layout.addWidget(QLabel("Notes"))
        layout.addWidget(self.notes)
        layout.addLayout(buttons)
        self.status = QLabel("Keys: 1-5 morphology, A acceptable QC, arrows navigate, S save")
        layout.addWidget(self.status)
        self.widget.setLayout(layout)
        self.widget.setFocusPolicy(Qt.StrongFocus)
        self.widget.keyPressEvent = self._key_press
        self.show_outline.stateChanged.connect(self.refresh_crop)
        self.blind_box.stateChanged.connect(self._toggle_blind)
        session.annotation = self
        self._restore_session()
        self._apply_blind_mode()
        self.show_current()

    def _reviewer_id(self) -> str:
        return self.reviewer.text().strip() or "reviewer"

    def _load_queue(self) -> pd.DataFrame:
        try:
            return load_annotation_queue(
                self.sample_set,
                self.bundle["roi_id"],
                self.bundle["clustered"],
                root=self.root,
                allow_full_roi=self.sample_set == "roi_all",
            )
        except MissingAnnotationQueue as exc:
            self.queue_error = str(exc)
            return pd.DataFrame(columns=["object_id", "roi_id", "label"])

    def _restore_session(self) -> None:
        state = load_session_for(
            self._reviewer_id(),
            self.bundle["roi_id"],
            self.sample_set,
            PROTOCOL_VERSION,
            self.review_pass,
            self.root,
        )
        if state:
            self.index = int(state.get("index", 0))
            self.reviewer.setText(state.get("reviewer_id", "reviewer"))

    def _persist_session(self) -> None:
        save_session_state(
            {
                "roi_id": self.bundle["roi_id"],
                "sample_set": self.sample_set,
                "index": self.index,
                "reviewer_id": self._reviewer_id(),
                "protocol_version": PROTOCOL_VERSION,
                "review_pass": self.review_pass,
            },
            self.root,
        )

    def _toggle_blind(self) -> None:
        self.blinded = self.blind_box.isChecked()
        self._apply_blind_mode()
        self.show_current()

    def _apply_blind_mode(self) -> None:
        hide_names = []
        if self.blinded:
            hide_names = [
                layer.name
                for layer in self.viewer.layers
                if layer.name.startswith("Cluster ")
                or layer.name
                in {
                    "Leiden clusters (all)",
                    "Leiden cluster centroids",
                    "Feature overlay",
                    "Feature boundaries",
                    "Feature centroids",
                    "Feature threshold",
                    "Segmentation comparison fields",
                }
            ]
            if self.session.umap is not None:
                self.session.umap.widget.setVisible(False)
            if self.session.feature_explorer is not None:
                self.session.feature_explorer.widget.setVisible(False)
            if self.session.inspector is not None:
                self.session.inspector.info.setVisible(False)
        else:
            if self.session.umap is not None:
                self.session.umap.widget.setVisible(True)
            if self.session.feature_explorer is not None:
                self.session.feature_explorer.widget.setVisible(True)
            if self.session.inspector is not None:
                self.session.inspector.info.setVisible(True)
        for name in hide_names:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def current_row(self):
        if self.queue.empty:
            return None
        self.index = int(np.clip(self.index, 0, len(self.queue) - 1))
        return self.queue.iloc[self.index]

    def _reset_fields(self) -> None:
        self.morphology.setCurrentIndex(0)
        self.qc.setCurrentIndex(0)
        self.confidence.setCurrentIndex(0)
        self.shape_attr.setCurrentIndex(0)
        self.size_attr.setCurrentIndex(0)
        self.stain_attr.setCurrentIndex(0)
        self.notes.setPlainText("")

    def _reveal_previous_answers(self) -> bool:
        return should_reveal_previous_answers(self.blinded, self.review_pass)

    def show_current(self) -> None:
        if self.queue_error:
            self.progress.setText("Annotation queue unavailable")
            self.object_label.setText(self.queue_error)
            self._reset_fields()
            return
        row = self.current_row()
        annotated = load_current_annotations(self.root)
        n_done = 0
        if not self.queue.empty and not annotated.empty:
            keys = annotated[
                (annotated.reviewer_id == self._reviewer_id())
                & (annotated.review_pass == self.review_pass)
                & (annotated.protocol_version == PROTOCOL_VERSION)
            ]
            n_done = int(keys.object_id.isin(self.queue.object_id).sum())
        self.progress.setText(
            f"{self.bundle['roi_id']} {self.sample_set} pass {self.review_pass}: "
            f"{self.index + 1}/{max(len(self.queue), 1)} | saved {n_done}"
        )
        if row is None:
            self.object_label.setText("No nuclei in this annotation queue.")
            self._reset_fields()
            return
        if self.blinded:
            self.object_label.setText(f"{row.object_id} | {row.roi_id} | label {int(row.label)}")
        else:
            cluster = int(row.leiden_C) if "leiden_C" in row and pd.notna(row.leiden_C) else "NA"
            self.object_label.setText(f"{row.object_id} | cluster {cluster}")
        self._reset_fields()
        if self._reveal_previous_answers():
            existing = lookup_annotation(
                annotated,
                row.object_id,
                self._reviewer_id(),
                self.review_pass,
                PROTOCOL_VERSION,
            )
            if existing is not None:
                idx = self.morphology.findData(existing.morphology_annotation)
                if idx >= 0:
                    self.morphology.setCurrentIndex(idx)
                qidx = self.qc.findData(existing.segmentation_qc)
                if qidx >= 0:
                    self.qc.setCurrentIndex(qidx)
                cidx = self.confidence.findText(str(existing.annotation_confidence))
                if cidx >= 0:
                    self.confidence.setCurrentIndex(cidx)
                self.notes.setPlainText(str(existing.notes) if pd.notna(existing.notes) else "")
                for combo, column in (
                    (self.shape_attr, "shape_attribute"),
                    (self.size_attr, "size_attribute"),
                    (self.stain_attr, "stain_attribute"),
                ):
                    value = existing.get(column) if hasattr(existing, "get") else existing[column] if column in existing.index else ""
                    if pd.isna(value) or value in (None, ""):
                        combo.setCurrentIndex(0)
                    else:
                        idx = combo.findText(str(value))
                        combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.session.select_label(int(row.label), center=True, source="annotation")
        self.refresh_crop()
        self._persist_session()

    def refresh_crop(self) -> None:
        row = self.current_row()
        if row is None:
            return
        try:
            from qtpy.QtGui import QImage, QPixmap
        except Exception:
            return
        record = row.to_dict()
        crop, outlined = crop_nucleus_views(self.bundle, record, crop_um=28.0)
        canvas = outlined if self.show_outline.isChecked() else crop
        canvas = np.ascontiguousarray(canvas)
        height, width = canvas.shape[:2]
        image = QImage(canvas.data, width, height, 3 * width, QImage.Format_RGB888)
        pix = QPixmap.fromImage(image.copy()).scaledToHeight(180)
        self.crop_label.setPixmap(pix)

    def _optional_value(self, combo) -> str:
        text = combo.currentText()
        if text.startswith("Optional") or text.startswith("Select"):
            return ""
        return text

    def save_current(self) -> None:
        row = self.current_row()
        if row is None:
            return
        morphology = self.morphology.currentData()
        qc = self.qc.currentData()
        if not morphology or not qc:
            self.status.setText("Select morphology and segmentation QC before saving.")
            return
        record = {
            "object_id": row.object_id,
            "roi_id": row.roi_id,
            "label": int(row.label),
            "morphology_annotation": morphology,
            "segmentation_qc": qc,
            "annotation_confidence": self._optional_value(self.confidence),
            "reviewer_id": self._reviewer_id(),
            "notes": self.notes.toPlainText().strip(),
            "protocol_version": PROTOCOL_VERSION,
            "review_pass": self.review_pass,
            "spatial_block_id": row.spatial_block_id if "spatial_block_id" in row else "",
            "sample_set": self.sample_set,
            "shape_attribute": self._optional_value(self.shape_attr),
            "size_attribute": self._optional_value(self.size_attr),
            "stain_attribute": self._optional_value(self.stain_attr),
        }
        previous = lookup_annotation(
            load_current_annotations(self.root),
            row.object_id,
            self._reviewer_id(),
            self.review_pass,
            PROTOCOL_VERSION,
        )
        self.history_stack.append(
            {
                "previous": None if previous is None else previous.to_dict(),
                "saved": record,
            }
        )
        save_annotation(record, self.root, review_pass=self.review_pass)
        self.status.setText(f"Saved {row.object_id} pass {self.review_pass}")
        self.next_nucleus()

    def undo(self) -> None:
        if not self.history_stack:
            self.status.setText("Nothing to undo.")
            return
        item = self.history_stack.pop()
        restore_annotation(item["previous"], item["saved"], self.root)
        self.status.setText(f"Undid {item['saved']['object_id']}")
        self.show_current()

    def next_nucleus(self) -> None:
        if self.index < len(self.queue) - 1:
            self.index += 1
        self.show_current()

    def previous_nucleus(self) -> None:
        if self.index > 0:
            self.index -= 1
        self.show_current()

    def skip_nucleus(self) -> None:
        self.status.setText("Skipped without saving.")
        self.next_nucleus()

    def _key_press(self, event) -> None:
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import QWidget

        key = event.key()
        mapping = {
            Qt.Key_1: 1,
            Qt.Key_2: 2,
            Qt.Key_3: 3,
            Qt.Key_4: 4,
            Qt.Key_5: 5,
        }
        if key in mapping:
            self.morphology.setCurrentIndex(mapping[key])
            return
        if key == Qt.Key_A:
            self.qc.setCurrentIndex(1)
            return
        if key in (Qt.Key_Right, Qt.Key_N):
            self.next_nucleus()
            return
        if key in (Qt.Key_Left, Qt.Key_P):
            self.previous_nucleus()
            return
        if key == Qt.Key_S:
            self.save_current()
            return
        if key == Qt.Key_Z and event.modifiers() & Qt.ControlModifier:
            self.undo()
            return
        QWidget.keyPressEvent(self.widget, event)
