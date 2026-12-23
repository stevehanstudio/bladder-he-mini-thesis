"""Dedicated manual nuclear morphology annotation dock.

Blinded annotation shows H&E appearance, tissue context, and the selected
Experiment A boundary. Cluster IDs, UMAP positions, and quantitative
measurements stay hidden.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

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
    load_annotation_queue_lite,
    load_current_annotations,
    load_session_for,
    lookup_annotation,
    restore_annotation,
    save_annotation,
    save_session_state,
    should_reveal_previous_answers,
)
from he_mini.annotation_guide import guide_dir
from he_mini.napari_annotation_viewer import (
    FOV_PRESETS,
    LAYER_BOUNDARIES,
    LAYER_FILL,
    LAYER_OUTLINE,
    crop_annotation_views,
)
from he_mini.paths import project_root

UNSELECTED = ""
CROP_UM = 28.0
MORPHOLOGY_TOOLTIPS = {
    "small_round_dark": "Compact, approximately round profile with relatively dark staining.",
    "large_round_or_oval": "Larger round or oval profile. Size is judged relative to nearby nuclei.",
    "elongated_or_spindle": "Distinctly long and narrow profile.",
    "uncertain_or_ambiguous": "Use when the visible morphology is unclear or mixed.",
    "artifact_or_segmentation_failure": "Use when the object is not a usable nuclear profile.",
}
SHORTCUT_TEXT = (
    "Keys: 1-5 morphology, Enter save and next, Left previous, Right next without saving, "
    "C recenter, H outline, B all boundaries, R standard zoom, Ctrl+Z undo"
)


def _font(size: int = 12):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def add_labeled_scale_bar(rgb: np.ndarray, mpp: float, length_um: float = 5.0) -> np.ndarray:
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8).copy())
    draw = ImageDraw.Draw(image)
    length_px = max(1, int(round(length_um / mpp)))
    x0, y0 = 8, image.size[1] - 14
    draw.rectangle((x0 - 1, y0 - 1, x0 + length_px + 1, y0 + 4), fill=(0, 0, 0))
    draw.rectangle((x0, y0, x0 + length_px, y0 + 3), fill=(255, 255, 255))
    draw.text((x0, y0 - 13), f"{length_um:.0f} µm", fill=(255, 255, 255), font=_font(11))
    return np.array(image)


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
            QButtonGroup,
            QCheckBox,
            QComboBox,
            QGridLayout,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QProgressBar,
            QPushButton,
            QRadioButton,
            QScrollArea,
            QSlider,
            QTextEdit,
            QVBoxLayout,
            QWidget,
        )

        self.session = session
        self.viewer = session.viewer
        self.bundle = session.bundle
        self.root = Path(self.bundle.get("root") or project_root())
        self.sample_set = sample_set
        self.blinded = True
        self.review_pass = int(review_pass if review_pass is not None else (2 if sample_set == "repeat_blinded" else 1))
        self.history_stack: list[dict] = []
        self.skipped_ids: set[str] = set()
        self.queue_error = ""
        self.queue = self._load_queue()
        self.index = 0
        self._dirty = False
        self._loading = False
        self.widget = QWidget()
        outer = QVBoxLayout()
        self.progress = QLabel("Annotation")
        self.object_label = QLabel("No nucleus")
        self.counts_label = QLabel("")
        self.progress_bar = QProgressBar()
        self.progress_bar.setMinimum(0)
        outer.addWidget(QLabel("Review progress"))
        outer.addWidget(self.progress)
        outer.addWidget(self.object_label)
        outer.addWidget(self.counts_label)
        outer.addWidget(self.progress_bar)

        preview_row = QHBoxLayout()
        rgb_col = QVBoxLayout()
        outline_col = QVBoxLayout()
        self.preview_rgb = QLabel("H&E")
        self.preview_outline = QLabel("H&E + boundary")
        for label in (self.preview_rgb, self.preview_outline):
            label.setMinimumSize(140, 140)
            label.setMaximumHeight(180)
            label.setAlignment(Qt.AlignCenter)
            label.setScaledContents(False)
        self.preview_rgb.mousePressEvent = lambda _event: self._enlarge_previews()
        self.preview_outline.mousePressEvent = lambda _event: self._enlarge_previews()
        rgb_caption = QLabel("H&E")
        outline_caption = QLabel("H&E + boundary")
        rgb_caption.setAlignment(Qt.AlignCenter)
        outline_caption.setAlignment(Qt.AlignCenter)
        rgb_col.addWidget(rgb_caption)
        rgb_col.addWidget(self.preview_rgb)
        outline_col.addWidget(outline_caption)
        outline_col.addWidget(self.preview_outline)
        preview_row.addLayout(rgb_col)
        preview_row.addLayout(outline_col)
        outer.addWidget(QLabel("Enlarged nuclear previews"))
        outer.addLayout(preview_row)
        preview_help = QLabel("Click either preview to enlarge. Crop width is 28 µm.")
        preview_help.setWordWrap(True)
        outer.addWidget(preview_help)

        self.morphology_group = QButtonGroup(self.widget)
        self.morphology_group.setExclusive(True)
        self.morphology_buttons = {}
        outer.addWidget(QLabel("Primary morphology"))
        for i, key in enumerate(MORPHOLOGY_CATEGORIES, start=1):
            button = QRadioButton(f"{i}. {MORPHOLOGY_LABELS[key]}")
            button.setToolTip(MORPHOLOGY_TOOLTIPS[key])
            self.morphology_group.addButton(button, i)
            self.morphology_buttons[key] = button
            outer.addWidget(button)
            button.toggled.connect(self._mark_dirty)

        self.qc_group = QButtonGroup(self.widget)
        self.qc_group.setExclusive(True)
        self.qc_buttons = {}
        outer.addWidget(QLabel("Segmentation quality"))
        for key in SEGMENTATION_QC:
            button = QRadioButton(SEGMENTATION_QC_LABELS[key])
            self.qc_group.addButton(button)
            self.qc_buttons[key] = button
            outer.addWidget(button)
            button.toggled.connect(self._mark_dirty)

        outer.addWidget(QLabel("Optional attributes"))
        self.shape_attr = self._optional_combo("Optional shape", SHAPE_ATTRIBUTES)
        self.size_attr = self._optional_combo("Optional relative size", SIZE_ATTRIBUTES)
        self.stain_attr = self._optional_combo("Optional staining", STAIN_ATTRIBUTES)
        self.confidence = self._optional_combo("Optional confidence", CONFIDENCE_LEVELS)
        for combo in (self.shape_attr, self.size_attr, self.stain_attr, self.confidence):
            outer.addWidget(combo)
            combo.currentIndexChanged.connect(self._mark_dirty)

        self.reviewer = QLineEdit("reviewer")
        self.notes = QTextEdit()
        self.notes.setMaximumHeight(70)
        self.notes.textChanged.connect(self._mark_dirty)
        outer.addWidget(QLabel("Reviewer"))
        outer.addWidget(self.reviewer)
        outer.addWidget(QLabel("Notes"))
        outer.addWidget(self.notes)

        view_row = QGridLayout()
        self.fov_box = QComboBox()
        self.fov_box.addItems(list(FOV_PRESETS))
        self.fov_box.setCurrentText("Standard")
        self.preserve_box = QCheckBox("Preserve current zoom when advancing")
        self.outline_box = QCheckBox("Show selected nucleus outline")
        self.outline_box.setChecked(True)
        self.boundary_box = QCheckBox("Show all nuclear boundaries")
        self.fill_box = QCheckBox("Show selected nucleus fill")
        self.thickness = QSlider(Qt.Horizontal)
        self.thickness.setMinimum(1)
        self.thickness.setMaximum(2)
        self.thickness.setValue(1)
        view_row.addWidget(QLabel("View preset"), 0, 0)
        view_row.addWidget(self.fov_box, 0, 1)
        outer.addLayout(view_row)
        outer.addWidget(self.preserve_box)
        outer.addWidget(self.outline_box)
        outer.addWidget(self.boundary_box)
        outer.addWidget(self.fill_box)
        outer.addWidget(QLabel("Outline thickness (pixels)"))
        outer.addWidget(self.thickness)
        self.layers_btn = QPushButton("Show Napari layer panels")
        self.guide_btn = QPushButton("Open annotation guide")
        self.recenter_btn = QPushButton("Recenter selected nucleus")
        self.reset_btn = QPushButton("Reset to standard zoom")
        self.fit_btn = QPushButton("Fit entire ROI")
        for btn in (self.layers_btn, self.guide_btn, self.recenter_btn, self.reset_btn, self.fit_btn):
            outer.addWidget(btn)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        outer.addWidget(self.status)
        shortcut_label = QLabel(SHORTCUT_TEXT)
        shortcut_label.setWordWrap(True)
        outer.addWidget(shortcut_label)
        outer.addStretch(1)

        nav_host = QWidget()
        nav = QGridLayout()
        self.prev_btn = QPushButton("Previous")
        self.save_btn = QPushButton("Save and Next")
        self.skip_btn = QPushButton("Skip")
        self.nav_recenter_btn = QPushButton("Recenter")
        self.undo_btn = QPushButton("Undo")
        nav.addWidget(self.prev_btn, 0, 0)
        nav.addWidget(self.save_btn, 0, 1)
        nav.addWidget(self.skip_btn, 0, 2)
        nav.addWidget(self.nav_recenter_btn, 1, 0)
        nav.addWidget(self.undo_btn, 1, 1)
        nav_host.setLayout(nav)

        container = QVBoxLayout()
        scroll_body = QWidget()
        scroll_body.setLayout(outer)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(scroll_body)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        container.addWidget(scroll, 1)
        container.addWidget(nav_host)
        self.widget.setLayout(container)
        self.widget.setMinimumWidth(360)

        self.prev_btn.clicked.connect(self.previous_nucleus)
        self.save_btn.clicked.connect(self.save_current)
        self.skip_btn.clicked.connect(self.skip_nucleus)
        self.nav_recenter_btn.clicked.connect(self.session.center_on_selected)
        self.undo_btn.clicked.connect(self.undo)
        self.recenter_btn.clicked.connect(self.session.center_on_selected)
        self.reset_btn.clicked.connect(self.session.reset_standard_view)
        self.fit_btn.clicked.connect(self.session.fit_entire_roi)
        self.guide_btn.clicked.connect(self._open_guide)
        self.layers_btn.clicked.connect(self._toggle_layer_panels)
        self.fov_box.currentTextChanged.connect(self._on_fov)
        self.preserve_box.toggled.connect(self._on_preserve)
        self.outline_box.toggled.connect(self._on_outline)
        self.boundary_box.toggled.connect(self._on_boundaries)
        self.fill_box.toggled.connect(self._on_fill)
        self.thickness.valueChanged.connect(self.session.set_outline_thickness)
        session.annotation = self
        self._layer_panels_visible = False
        self._restore_session()
        self._bind_shortcuts()
        self.show_current()

    def _optional_combo(self, placeholder: str, values: list[str]):
        from qtpy.QtWidgets import QComboBox

        combo = QComboBox()
        combo.addItem(placeholder, UNSELECTED)
        for value in values:
            combo.addItem(value, value)
        return combo

    def _reviewer_id(self) -> str:
        return self.reviewer.text().strip() or "reviewer"

    def _load_queue(self) -> pd.DataFrame:
        try:
            if "queue" in self.bundle and self.sample_set != "roi_all":
                return self.bundle["queue"]
            return load_annotation_queue_lite(
                self.sample_set,
                self.bundle["roi_id"],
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
            self.skipped_ids = set(state.get("skipped_ids") or [])

    def _persist_session(self) -> None:
        save_session_state(
            {
                "roi_id": self.bundle["roi_id"],
                "sample_set": self.sample_set,
                "index": self.index,
                "reviewer_id": self._reviewer_id(),
                "protocol_version": PROTOCOL_VERSION,
                "review_pass": self.review_pass,
                "skipped_ids": sorted(self.skipped_ids),
            },
            self.root,
        )

    def current_row(self):
        if self.queue.empty:
            return None
        self.index = int(np.clip(self.index, 0, len(self.queue) - 1))
        return self.queue.iloc[self.index]

    def _mark_dirty(self, *_args) -> None:
        if not self._loading:
            self._dirty = True

    def _reset_fields(self) -> None:
        self._loading = True
        self.morphology_group.setExclusive(False)
        for button in self.morphology_buttons.values():
            button.setChecked(False)
        self.morphology_group.setExclusive(True)
        self.qc_group.setExclusive(False)
        for button in self.qc_buttons.values():
            button.setChecked(False)
        self.qc_group.setExclusive(True)
        for combo in (self.confidence, self.shape_attr, self.size_attr, self.stain_attr):
            combo.setCurrentIndex(0)
        self.notes.setPlainText("")
        self._loading = False
        self._dirty = False

    def _selected_morphology(self) -> str:
        for key, button in self.morphology_buttons.items():
            if button.isChecked():
                return key
        return ""

    def _selected_qc(self) -> str:
        for key, button in self.qc_buttons.items():
            if button.isChecked():
                return key
        return ""

    def _optional_value(self, combo) -> str:
        data = combo.currentData()
        return "" if data in (None, UNSELECTED) else str(data)

    def _reveal_previous_answers(self) -> bool:
        return should_reveal_previous_answers(self.blinded, self.review_pass)

    def _confirm_leave(self) -> bool:
        if not self._dirty:
            return True
        try:
            from qtpy.QtWidgets import QMessageBox

            answer = QMessageBox.question(
                self.widget,
                "Unsaved annotation",
                "This nucleus has unsaved changes. Leave without saving?",
            )
            return answer == QMessageBox.Yes
        except Exception:
            return True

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
        n_total = max(len(self.queue), 1)
        remaining = max(len(self.queue) - n_done, 0)
        sample_label = "Pilot review" if self.sample_set == "pilot_random" else self.sample_set.replace("_", " ")
        self.progress.setText(f"{self.bundle['roi_id'].replace('_', ' ')} — {sample_label} — Pass {self.review_pass}")
        self.progress_bar.setMaximum(n_total)
        self.progress_bar.setValue(n_done)
        if row is None:
            self.object_label.setText("No nuclei in this annotation queue.")
            self._reset_fields()
            return
        skipped = " | skipped earlier" if str(row.object_id) in self.skipped_ids else ""
        self.object_label.setText(f"Object: {row.object_id}{skipped}")
        self.counts_label.setText(
            f"Nucleus {self.index + 1} of {len(self.queue)}\nSaved: {n_done}/{len(self.queue)} | Remaining: {remaining}"
        )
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
                self._loading = True
                if existing.morphology_annotation in self.morphology_buttons:
                    self.morphology_buttons[existing.morphology_annotation].setChecked(True)
                if existing.segmentation_qc in self.qc_buttons:
                    self.qc_buttons[existing.segmentation_qc].setChecked(True)
                for combo, column in (
                    (self.confidence, "annotation_confidence"),
                    (self.shape_attr, "shape_attribute"),
                    (self.size_attr, "size_attribute"),
                    (self.stain_attr, "stain_attribute"),
                ):
                    value = existing[column] if column in existing.index else ""
                    if pd.isna(value) or value in (None, ""):
                        combo.setCurrentIndex(0)
                    else:
                        idx = combo.findData(str(value))
                        combo.setCurrentIndex(idx if idx >= 0 else 0)
                self.notes.setPlainText(str(existing.notes) if pd.notna(existing.notes) else "")
                self._loading = False
                self._dirty = False
        self.session.preserve_zoom = self.preserve_box.isChecked()
        self.session.select_queue_label(int(row.label), center=True)
        self.refresh_crop()
        self._persist_session()
        if self.index == len(self.queue) - 1 and n_done == len(self.queue):
            self.status.setText(f"Queue complete: {n_done}/{len(self.queue)} nuclei saved for this ROI.")

    def refresh_crop(self) -> None:
        row = self.current_row()
        if row is None:
            return
        try:
            from qtpy.QtCore import Qt
            from qtpy.QtGui import QImage, QPixmap
        except Exception:
            return
        crop, outlined = crop_annotation_views(self.bundle, row.to_dict(), crop_um=CROP_UM)
        rgb = add_labeled_scale_bar(crop, self.bundle["mpp"], 5.0)
        overlay = add_labeled_scale_bar(outlined, self.bundle["mpp"], 5.0)
        self._preview_rgb = rgb
        self._preview_outline = overlay
        target = max(140, min(170, max(self.preview_rgb.width(), 140)))
        self.preview_rgb.setPixmap(self._pixmap(rgb).scaledToHeight(target, Qt.SmoothTransformation))
        self.preview_outline.setPixmap(self._pixmap(overlay).scaledToHeight(target, Qt.SmoothTransformation))

    def _pixmap(self, canvas: np.ndarray):
        from qtpy.QtGui import QImage, QPixmap

        canvas = np.ascontiguousarray(canvas)
        height, width = canvas.shape[:2]
        image = QImage(canvas.data, width, height, 3 * width, QImage.Format_RGB888)
        return QPixmap.fromImage(image.copy())

    def _enlarge_previews(self) -> None:
        if not hasattr(self, "_preview_rgb"):
            return
        from qtpy.QtWidgets import QDialog, QHBoxLayout, QLabel, QVBoxLayout

        dialog = QDialog()
        dialog.setWindowTitle("Nuclear preview comparison")
        layout = QVBoxLayout()
        row = QHBoxLayout()
        left = QLabel()
        right = QLabel()
        left.setPixmap(self._pixmap(self._preview_rgb).scaledToHeight(360))
        right.setPixmap(self._pixmap(self._preview_outline).scaledToHeight(360))
        row.addWidget(left)
        row.addWidget(right)
        layout.addLayout(row)
        dialog.setLayout(layout)
        dialog.resize(780, 420)
        dialog.exec_()

    def save_current(self) -> None:
        row = self.current_row()
        if row is None:
            return
        morphology = self._selected_morphology()
        qc = self._selected_qc()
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
        self.history_stack.append({"previous": None if previous is None else previous.to_dict(), "saved": record})
        save_annotation(record, self.root, review_pass=self.review_pass)
        self.skipped_ids.discard(str(row.object_id))
        self._dirty = False
        self.status.setText(f"Saved {row.object_id} pass {self.review_pass}")
        if self.index >= len(self.queue) - 1:
            annotated = load_current_annotations(self.root)
            n_done = 0
            if not annotated.empty:
                keys = annotated[
                    (annotated.reviewer_id == self._reviewer_id())
                    & (annotated.review_pass == self.review_pass)
                    & (annotated.protocol_version == PROTOCOL_VERSION)
                ]
                n_done = int(keys.object_id.isin(self.queue.object_id).sum())
            self.show_current()
            self.status.setText(f"Saved {row.object_id}. Queue complete: {n_done}/{len(self.queue)} nuclei saved.")
            return
        self.next_nucleus(force=True)

    def undo(self) -> None:
        if not self.history_stack:
            self.status.setText("Nothing to undo.")
            return
        item = self.history_stack.pop()
        restore_annotation(item["previous"], item["saved"], self.root)
        self.status.setText(f"Undid {item['saved']['object_id']}")
        self.show_current()

    def next_nucleus(self, force: bool = False) -> None:
        if not force and not self._confirm_leave():
            return
        if self.index < len(self.queue) - 1:
            self.index += 1
            self.show_current()
        else:
            self.status.setText("Already at the last nucleus in this queue.")

    def previous_nucleus(self) -> None:
        if not self._confirm_leave():
            return
        if self.index > 0:
            self.index -= 1
            self.show_current()

    def skip_nucleus(self) -> None:
        if not self._confirm_leave():
            return
        row = self.current_row()
        if row is not None:
            self.skipped_ids.add(str(row.object_id))
        self.status.setText("Skipped without saving. The object remains available to revisit.")
        self.next_nucleus(force=True)

    def _on_fov(self, name: str) -> None:
        self.session.fov_name = name
        self.session.preserve_zoom = False
        self.session.center_on_selected()

    def _on_preserve(self, checked: bool) -> None:
        self.session.preserve_zoom = bool(checked)

    def _on_outline(self, checked: bool) -> None:
        self.session.set_outline_visible(bool(checked))

    def _on_boundaries(self, checked: bool) -> None:
        if checked:
            self.session.ensure_boundaries()
        if LAYER_BOUNDARIES in self.viewer.layers:
            self.viewer.layers[LAYER_BOUNDARIES].visible = bool(checked)

    def _on_fill(self, checked: bool) -> None:
        if LAYER_FILL in self.viewer.layers:
            self.viewer.layers[LAYER_FILL].visible = bool(checked)
            if checked:
                self.session.refresh_selection()

    def _toggle_layer_panels(self) -> None:
        from he_mini.napari_annotation_viewer import set_layer_panels_visible

        self._layer_panels_visible = not self._layer_panels_visible
        set_layer_panels_visible(self.viewer, self._layer_panels_visible)
        self.layers_btn.setText("Hide Napari layer panels" if self._layer_panels_visible else "Show Napari layer panels")

    def _open_guide(self) -> None:
        from qtpy.QtGui import QPixmap
        from qtpy.QtWidgets import QDialog, QLabel, QScrollArea, QVBoxLayout

        path = guide_dir(self.root) / "annotation_guide.png"
        dialog = QDialog()
        dialog.setWindowTitle("Visual annotation guide")
        layout = QVBoxLayout()
        note = QLabel("General examples only. The guide does not suggest a category for the current nucleus.")
        note.setWordWrap(True)
        image = QLabel()
        if path.exists():
            image.setPixmap(QPixmap(str(path)))
        else:
            image.setText(f"Guide image not found: {path}")
        scroll = QScrollArea()
        scroll.setWidget(image)
        scroll.setWidgetResizable(True)
        layout.addWidget(note)
        layout.addWidget(scroll)
        dialog.setLayout(layout)
        dialog.resize(980, 720)
        dialog.exec_()

    def _typing(self) -> bool:
        from qtpy.QtWidgets import QApplication, QLineEdit, QTextEdit

        if self.notes.hasFocus() or self.reviewer.hasFocus():
            return True
        widget = QApplication.focusWidget()
        return isinstance(widget, (QLineEdit, QTextEdit))

    def _bind_shortcuts(self) -> None:
        mapping = {
            "1": lambda _v=None: self._choose_morphology(0),
            "2": lambda _v=None: self._choose_morphology(1),
            "3": lambda _v=None: self._choose_morphology(2),
            "4": lambda _v=None: self._choose_morphology(3),
            "5": lambda _v=None: self._choose_morphology(4),
            "Enter": lambda _v=None: self.save_current(),
            "Left": lambda _v=None: self.previous_nucleus(),
            "Right": lambda _v=None: self.next_nucleus(),
            "c": lambda _v=None: self.session.center_on_selected(),
            "h": lambda _v=None: self.outline_box.setChecked(not self.outline_box.isChecked()),
            "b": lambda _v=None: self.boundary_box.setChecked(not self.boundary_box.isChecked()),
            "r": lambda _v=None: self.session.reset_standard_view(),
            "Control-z": lambda _v=None: self.undo(),
        }
        for key, callback in mapping.items():
            try:
                self.viewer.bind_key(key, self._guard(callback), overwrite=True)
            except Exception:
                pass

    def _guard(self, callback):
        def wrapped(viewer=None):
            if self._typing():
                return
            callback(viewer)

        return wrapped

    def _choose_morphology(self, index: int) -> None:
        key = MORPHOLOGY_CATEGORIES[index]
        self.morphology_buttons[key].setChecked(True)
