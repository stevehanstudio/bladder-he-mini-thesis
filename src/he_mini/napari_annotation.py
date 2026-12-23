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
    annotation_root,
    load_current_annotations,
    load_session_state,
    save_annotation,
    save_session_state,
)
from he_mini.napari_viewer import crop_nucleus_views, lookup_nucleus
from he_mini.paths import project_root


class AnnotationDock:
    def __init__(self, session, sample_set: str = "pilot_random", blinded: bool = True):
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
        self.history_stack: list[dict] = []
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
        for key in MORPHOLOGY_CATEGORIES:
            self.morphology.addItem(MORPHOLOGY_LABELS[key], key)
        self.qc = QComboBox()
        for key in SEGMENTATION_QC:
            self.qc.addItem(SEGMENTATION_QC_LABELS[key], key)
        self.confidence = QComboBox()
        self.confidence.addItems([""] + CONFIDENCE_LEVELS)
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

    def _load_queue(self) -> pd.DataFrame:
        path = annotation_root(self.root) / f"{self.sample_set}_nuclei.csv"
        clustered = self.bundle["clustered"]
        if path.exists():
            sample = pd.read_csv(path)
            sample = sample[sample.roi_id == self.bundle["roi_id"]].copy()
            merged = sample.merge(clustered, on=["object_id", "roi_id", "label"], how="left", suffixes=("", "_feat"))
            return merged.reset_index(drop=True)
        fallback = clustered.copy()
        fallback["sample_set"] = "roi_all"
        fallback["spatial_block_id"] = ""
        return fallback.reset_index(drop=True)

    def _restore_session(self) -> None:
        state = load_session_state(self.root)
        if state.get("roi_id") == self.bundle["roi_id"] and state.get("sample_set") == self.sample_set:
            self.index = int(state.get("index", 0))
            self.reviewer.setText(state.get("reviewer_id", "reviewer"))

    def _persist_session(self) -> None:
        save_session_state(
            {
                "roi_id": self.bundle["roi_id"],
                "sample_set": self.sample_set,
                "index": self.index,
                "reviewer_id": self.reviewer.text().strip() or "reviewer",
                "protocol_version": PROTOCOL_VERSION,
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
                or layer.name in {"Leiden clusters (all)", "Leiden cluster centroids", "Feature overlay", "Feature boundaries", "Feature centroids"}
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

    def show_current(self) -> None:
        row = self.current_row()
        annotated = load_current_annotations(self.root)
        n_done = int(annotated.object_id.isin(self.queue.object_id).sum()) if not self.queue.empty else 0
        self.progress.setText(f"{self.bundle['roi_id']} {self.sample_set}: {self.index + 1}/{max(len(self.queue), 1)} | saved {n_done}")
        if row is None:
            self.object_label.setText("No nuclei in this annotation queue.")
            return
        if self.blinded:
            self.object_label.setText(f"{row.object_id} | {row.roi_id} | label {int(row.label)}")
        else:
            cluster = int(row.leiden_C) if "leiden_C" in row and pd.notna(row.leiden_C) else "NA"
            self.object_label.setText(f"{row.object_id} | cluster {cluster}")
        existing = annotated[annotated.object_id == row.object_id]
        if not existing.empty:
            rec = existing.iloc[0]
            idx = self.morphology.findData(rec.morphology_annotation)
            if idx >= 0:
                self.morphology.setCurrentIndex(idx)
            qidx = self.qc.findData(rec.segmentation_qc)
            if qidx >= 0:
                self.qc.setCurrentIndex(qidx)
            self.notes.setPlainText(str(rec.notes) if pd.notna(rec.notes) else "")
        else:
            self.notes.setPlainText("")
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

    def save_current(self) -> None:
        row = self.current_row()
        if row is None:
            return
        record = {
            "object_id": row.object_id,
            "roi_id": row.roi_id,
            "label": int(row.label),
            "morphology_annotation": self.morphology.currentData(),
            "segmentation_qc": self.qc.currentData(),
            "annotation_confidence": self.confidence.currentText(),
            "reviewer_id": self.reviewer.text().strip() or "reviewer",
            "notes": self.notes.toPlainText().strip(),
            "protocol_version": PROTOCOL_VERSION,
            "spatial_block_id": row.spatial_block_id if "spatial_block_id" in row else "",
            "sample_set": self.sample_set,
        }
        previous = load_current_annotations(self.root)
        hit = previous[previous.object_id == row.object_id]
        if not hit.empty:
            self.history_stack.append(hit.iloc[0].to_dict())
        save_annotation(record, self.root)
        self.status.setText(f"Saved {row.object_id}")
        self.next_nucleus()

    def undo(self) -> None:
        if not self.history_stack:
            self.status.setText("Nothing to undo.")
            return
        previous = self.history_stack.pop()
        save_annotation(previous, self.root)
        self.status.setText(f"Restored {previous['object_id']}")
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
            Qt.Key_1: 0,
            Qt.Key_2: 1,
            Qt.Key_3: 2,
            Qt.Key_4: 3,
            Qt.Key_5: 4,
        }
        if key in mapping:
            self.morphology.setCurrentIndex(mapping[key])
            return
        if key == Qt.Key_A:
            self.qc.setCurrentIndex(0)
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
