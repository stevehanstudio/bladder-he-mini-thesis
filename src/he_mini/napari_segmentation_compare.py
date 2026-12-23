"""Napari segmentation-comparison mode for Notebook 12 fields.

This mode is separate from Leiden exploration and formal annotation.
It loads existing images and masks. It does not rerun Cellpose.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from he_mini.coordinates import MPP_UM, data_yx_to_world
from he_mini.napari_viewer import _require_napari, fit_viewer_to_screen, scrollable_dock
from he_mini.paths import project_root
from he_mini.spatial_overview import field_by_crop, parent_roi_overview
from he_mini.segmentation_compare import (
    BOUNDARY_COLORS,
    DEFAULT_COMPARISON,
    DEFAULT_FIELD,
    DEFAULT_REFERENCE,
    EXPERIMENTS,
    EXPERIMENT_LABELS,
    FIELDS,
    REVIEW_CATEGORIES,
    REVIEW_FILTERS,
    additional_pixel_masks,
    boundary_image,
    corresponding_labels,
    correspondence,
    export_comparison_figures,
    inspector_table,
    load_field_bundle,
    MEASUREMENT_ROWS,
    PAIR_ROWS,
    lookup_object,
    merge_split_image,
    pairwise_summary,
    preview_panels,
    rbc_image,
    review_queue,
    save_review_note,
    select_label_from_world,
    unmatched_image,
)

LAYER_RGB = "Original RGB H&E"
LAYER_H = "Hematoxylin OD (display)"
LAYER_E = "Eosin OD (display)"
LAYER_HE = "Separated H&E composite (display)"
LAYER_B_IN = "Experiment B Cellpose input [H,H,H]"
LAYER_C_IN = "Experiment C Cellpose input [H,E,0]"
LAYER_D_IN = "Experiment D Cellpose input [H,0,0]"
LAYER_SHARED = "Shared reference and comparison pixels"
LAYER_C_ONLY = "Additional pixels captured by comparison"
LAYER_A_ONLY = "Pixels captured only by reference"
LAYER_RBC = "Potential red-blood-cell-like detections"
LAYER_UNMATCHED = "Unmatched objects"
LAYER_MERGE = "Potential merges and splits"
LAYER_SELECTED = "Selected object highlight"

PRESETS = (
    "Original H&E only",
    "A versus B",
    "A versus C",
    "B versus D",
    "C versus D",
    "All four experiments",
    "Additional C pixels",
    "Blood-rich field review",
)

_SESSIONS: dict[Any, "CompareSession"] = {}


def boundary_layer_name(experiment: str) -> str:
    return f"Experiment {experiment} boundaries"


def mask_layer_name(experiment: str) -> str:
    return f"Experiment {experiment} filled masks"


def _transparent_colormap(rgb: tuple[float, float, float]) -> dict:
    return {None: np.array([0, 0, 0, 0.0]), 0: np.array([0, 0, 0, 0.0]), 1: np.array([*rgb, 1.0])}


class CompareSession:
    def __init__(self, viewer, field: str = DEFAULT_FIELD, root: Path | None = None):
        self.viewer = viewer
        self.root = project_root() if root is None else Path(root)
        self.field = field
        self.reference = DEFAULT_REFERENCE
        self.comparison = DEFAULT_COMPARISON
        self.boundary_thickness = 1
        self.mask_opacity = 0.35
        self.selected_source = DEFAULT_REFERENCE
        self.selected_label = 0
        self.review_category = "Random objects"
        self.review_index = 0
        self.follow_selection = False
        self.show_highlight = True
        self.note_dirty = False
        self.bundle = load_field_bundle(field, self.root)
        self.queue = review_queue(self.bundle, self.review_category, reference=self.reference, comparison=self.comparison)
        self._updating = False
        self.dock = None

    @property
    def scale(self) -> tuple[float, float]:
        return (self.bundle["mpp"], self.bundle["mpp"])

    def selected_labels(self) -> dict[str, int | None]:
        if self.selected_label <= 0:
            return {exp: None for exp in EXPERIMENTS}
        return corresponding_labels(self.bundle, self.selected_source, self.selected_label, self.reference)

    def load_field(self, field: str, reset_camera: bool = True) -> None:
        camera = (tuple(self.viewer.camera.center), float(self.viewer.camera.zoom))
        self.field = field
        self.bundle = load_field_bundle(field, self.root)
        self.selected_label = 0
        self.queue = review_queue(
            self.bundle, self.review_category, reference=self.reference, comparison=self.comparison
        )
        self.review_index = 0
        self.refresh_layers()
        if reset_camera:
            self.viewer.reset_view()
        else:
            self.viewer.camera.center = camera[0]
            self.viewer.camera.zoom = camera[1]
        self._update_title()
        if self.dock is not None:
            self.dock.refresh_controls()
            self.dock.reset_note_fields()

    def set_pair(self, reference: str, comparison: str) -> None:
        camera = (tuple(self.viewer.camera.center), float(self.viewer.camera.zoom))
        self.reference = reference
        self.comparison = comparison
        self.queue = review_queue(
            self.bundle, self.review_category, reference=self.reference, comparison=self.comparison
        )
        self.review_index = 0
        self.refresh_comparison_layers()
        for exp in EXPERIMENTS:
            name = boundary_layer_name(exp)
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = exp in {reference, comparison}
        self.viewer.camera.center = camera[0]
        self.viewer.camera.zoom = camera[1]
        if self.dock is not None:
            self.dock.sync_boundary_boxes()
            self.dock.refresh_inspector()

    def refresh_layers(self) -> None:
        self._updating = True
        try:
            bundle = self.bundle
            scale = self.scale
            inputs = bundle["inputs"]
            stains = bundle["stains"]
            he = np.stack(
                [
                    stains["display_hematoxylin"],
                    stains["display_eosin"],
                    np.zeros_like(stains["display_hematoxylin"]),
                ],
                axis=-1,
            )
            updates = {
                LAYER_RGB: bundle["rgb"],
                LAYER_H: stains["display_hematoxylin"],
                LAYER_E: stains["display_eosin"],
                LAYER_HE: he,
                LAYER_B_IN: inputs["cellpose_hematoxylin"],
                LAYER_C_IN: inputs["cellpose_hematoxylin_eosin"],
                LAYER_D_IN: inputs["cellpose_hematoxylin_zeros"],
            }
            for name, data in updates.items():
                if name in self.viewer.layers:
                    self.viewer.layers[name].data = data
                    self.viewer.layers[name].scale = scale
            for exp in EXPERIMENTS:
                bname = boundary_layer_name(exp)
                mname = mask_layer_name(exp)
                if bname in self.viewer.layers:
                    self.viewer.layers[bname].data = boundary_image(bundle["masks"][exp], self.boundary_thickness)
                    self.viewer.layers[bname].scale = scale
                if mname in self.viewer.layers:
                    self.viewer.layers[mname].data = bundle["masks"][exp]
                    self.viewer.layers[mname].scale = scale
            self.refresh_comparison_layers()
            self.refresh_selection_layer()
        finally:
            self._updating = False

    def refresh_comparison_layers(self) -> None:
        extras = additional_pixel_masks(self.bundle["masks"][self.reference], self.bundle["masks"][self.comparison])
        mapping = {
            LAYER_SHARED: extras["shared"],
            LAYER_C_ONLY: extras["comparison_only"],
            LAYER_A_ONLY: extras["reference_only"],
            LAYER_RBC: rbc_image(self.bundle),
            LAYER_UNMATCHED: unmatched_image(self.bundle, self.reference, self.comparison),
            LAYER_MERGE: merge_split_image(self.bundle, self.reference, self.comparison),
        }
        for name, data in mapping.items():
            if name in self.viewer.layers:
                self.viewer.layers[name].data = data
                self.viewer.layers[name].scale = self.scale

    def refresh_selection_layer(self) -> None:
        highlight = np.zeros(self.bundle["shape"], dtype=np.int32)
        labels = self.selected_labels()
        for i, exp in enumerate(EXPERIMENTS, start=1):
            lab = labels.get(exp)
            if lab:
                highlight[self.bundle["masks"][exp] == int(lab)] = i
        if LAYER_SELECTED in self.viewer.layers:
            self.viewer.layers[LAYER_SELECTED].data = highlight
            self.viewer.layers[LAYER_SELECTED].scale = self.scale
            self.viewer.layers[LAYER_SELECTED].visible = bool(self.show_highlight and self.selected_label > 0)

    def set_boundary_thickness(self, thickness: int) -> None:
        self.boundary_thickness = max(1, int(thickness))
        for exp in EXPERIMENTS:
            name = boundary_layer_name(exp)
            if name in self.viewer.layers:
                self.viewer.layers[name].data = boundary_image(self.bundle["masks"][exp], self.boundary_thickness)

    def set_mask_opacity(self, opacity: float) -> None:
        self.mask_opacity = float(opacity)
        for exp in EXPERIMENTS:
            name = mask_layer_name(exp)
            if name in self.viewer.layers:
                self.viewer.layers[name].opacity = self.mask_opacity

    def apply_preset(self, preset: str) -> None:
        camera = (tuple(self.viewer.camera.center), float(self.viewer.camera.zoom))
        for layer in self.viewer.layers:
            layer.visible = False
        self.viewer.layers[LAYER_RGB].visible = True
        if preset == "Original H&E only":
            pass
        elif preset == "A versus B":
            self.set_pair("A", "B")
            self.viewer.layers[boundary_layer_name("A")].visible = True
            self.viewer.layers[boundary_layer_name("B")].visible = True
        elif preset == "A versus C":
            self.set_pair("A", "C")
            self.viewer.layers[boundary_layer_name("A")].visible = True
            self.viewer.layers[boundary_layer_name("C")].visible = True
        elif preset == "B versus D":
            self.set_pair("B", "D")
            self.viewer.layers[boundary_layer_name("B")].visible = True
            self.viewer.layers[boundary_layer_name("D")].visible = True
        elif preset == "C versus D":
            self.set_pair("C", "D")
            self.viewer.layers[boundary_layer_name("C")].visible = True
            self.viewer.layers[boundary_layer_name("D")].visible = True
        elif preset == "All four experiments":
            for exp in EXPERIMENTS:
                self.viewer.layers[boundary_layer_name(exp)].visible = True
        elif preset == "Additional C pixels":
            self.set_pair("A", "C")
            self.viewer.layers[boundary_layer_name("A")].visible = True
            self.viewer.layers[boundary_layer_name("C")].visible = True
            self.viewer.layers[LAYER_C_ONLY].visible = True
        elif preset == "Blood-rich field review":
            if self.field != "r1_sparse_rbc":
                self.load_field("r1_sparse_rbc", reset_camera=True)
            self.set_pair("A", "C")
            for exp in ("B", "C", "D"):
                self.viewer.layers[boundary_layer_name(exp)].visible = True
            self.viewer.layers[LAYER_RBC].visible = True
            if self.dock is not None:
                self.dock.field_box.setCurrentText("r1_sparse_rbc")
            return
        self.viewer.camera.center = camera[0]
        self.viewer.camera.zoom = camera[1]
        self.refresh_selection_layer()
        if self.dock is not None:
            self.dock.sync_pair_boxes()
            self.dock.sync_visibility_boxes()

    def _update_title(self) -> None:
        spec = field_by_crop(self.field)
        roi = spec["roi"].replace("_", " ")
        self.viewer.title = f"Segmentation comparison — {spec['field_id']} — {self.field} — {roi}"

    def set_highlight_visible(self, visible: bool) -> None:
        self.show_highlight = bool(visible)
        self.refresh_selection_layer()

    def clear_selection(self) -> None:
        self.selected_label = 0
        self.refresh_selection_layer()
        if self.dock is not None:
            self.dock.refresh_inspector()

    def select_world(self, world_position) -> int:
        layer = self.viewer.layers[mask_layer_name(self.reference)]
        label = select_label_from_world(layer, world_position, self.bundle["masks"][self.reference])
        source = self.reference
        if label <= 0:
            for exp in EXPERIMENTS:
                other = self.viewer.layers[mask_layer_name(exp)]
                label = select_label_from_world(other, world_position, self.bundle["masks"][exp])
                if label > 0:
                    source = exp
                    break
        same_object = source == self.selected_source and int(label) == int(self.selected_label)
        if self.dock is not None and not same_object and not self.dock.confirm_discard_notes():
            return int(self.selected_label)
        self.selected_source = source
        self.selected_label = int(label)
        self.refresh_selection_layer()
        if self.dock is not None:
            self.dock.clear_note_text()
            self.dock.refresh_inspector()
        if self.follow_selection and label > 0:
            rec = lookup_object(self.bundle, source, int(label))
            if rec is not None:
                layer = self.viewer.layers[mask_layer_name(source)]
                world = data_yx_to_world(layer, rec.centroid_y, rec.centroid_x)
                zoom = float(self.viewer.camera.zoom)
                self.viewer.camera.center = tuple(np.asarray(world).reshape(-1)[-2:])
                self.viewer.camera.zoom = zoom
        return int(label)

    def select_review_item(self, experiment: str, label: int, follow: bool | None = None) -> None:
        same_object = experiment == self.selected_source and int(label) == int(self.selected_label)
        if self.dock is not None and not same_object and not self.dock.confirm_discard_notes():
            return
        self.selected_source = experiment
        self.selected_label = int(label)
        rec = lookup_object(self.bundle, experiment, int(label))
        self.refresh_selection_layer()
        should_follow = self.follow_selection if follow is None else follow
        if rec is not None and should_follow:
            layer = self.viewer.layers[mask_layer_name(experiment)]
            world = data_yx_to_world(layer, rec.centroid_y, rec.centroid_x)
            zoom = float(self.viewer.camera.zoom)
            self.viewer.camera.center = tuple(np.asarray(world).reshape(-1)[-2:])
            self.viewer.camera.zoom = zoom
        if self.dock is not None:
            self.dock.clear_note_text()
            self.dock.refresh_inspector()

    def step_review(self, delta: int) -> None:
        if not self.queue:
            return
        self.review_index = (self.review_index + int(delta)) % len(self.queue)
        item = self.queue[self.review_index]
        self.select_review_item(str(item["experiment"]), int(item["label"]))

    def set_review_category(self, category: str) -> None:
        self.review_category = category
        self.queue = review_queue(
            self.bundle, category, reference=self.reference, comparison=self.comparison
        )
        self.review_index = 0
        if self.queue:
            item = self.queue[0]
            self.select_review_item(str(item["experiment"]), int(item["label"]))
        elif self.dock is not None:
            self.dock.refresh_inspector()


def add_compare_layers(viewer, session: CompareSession) -> None:
    bundle = session.bundle
    scale = session.scale
    stains = bundle["stains"]
    inputs = bundle["inputs"]
    he = np.stack(
        [stains["display_hematoxylin"], stains["display_eosin"], np.zeros_like(stains["display_hematoxylin"])],
        axis=-1,
    )
    viewer.add_image(bundle["rgb"], name=LAYER_RGB, rgb=True, scale=scale)
    viewer.add_image(stains["display_hematoxylin"], name=LAYER_H, colormap="gray", visible=False, scale=scale)
    viewer.add_image(stains["display_eosin"], name=LAYER_E, colormap="gray", visible=False, scale=scale)
    viewer.add_image(he, name=LAYER_HE, rgb=True, visible=False, scale=scale)
    viewer.add_image(inputs["cellpose_hematoxylin"], name=LAYER_B_IN, rgb=True, visible=False, scale=scale)
    viewer.add_image(inputs["cellpose_hematoxylin_eosin"], name=LAYER_C_IN, rgb=True, visible=False, scale=scale)
    viewer.add_image(inputs["cellpose_hematoxylin_zeros"], name=LAYER_D_IN, rgb=True, visible=False, scale=scale)
    for exp in EXPERIMENTS:
        viewer.add_labels(
            boundary_image(bundle["masks"][exp], session.boundary_thickness),
            name=boundary_layer_name(exp),
            visible=exp in {"A", "C"},
            opacity=1.0,
            scale=scale,
        )
        try:
            viewer.layers[boundary_layer_name(exp)].colormap = _transparent_colormap(BOUNDARY_COLORS[exp])
        except Exception:
            pass
        viewer.add_labels(
            bundle["masks"][exp],
            name=mask_layer_name(exp),
            visible=False,
            opacity=session.mask_opacity,
            scale=scale,
        )
    extras = additional_pixel_masks(bundle["masks"][session.reference], bundle["masks"][session.comparison])
    viewer.add_labels(extras["shared"], name=LAYER_SHARED, visible=False, opacity=0.45, scale=scale)
    viewer.add_labels(extras["comparison_only"], name=LAYER_C_ONLY, visible=False, opacity=0.45, scale=scale)
    viewer.add_labels(extras["reference_only"], name=LAYER_A_ONLY, visible=False, opacity=0.45, scale=scale)
    for name, color in (
        (LAYER_SHARED, (0.95, 0.95, 0.2)),
        (LAYER_C_ONLY, (1.0, 0.0, 0.86)),
        (LAYER_A_ONLY, (0.0, 0.86, 1.0)),
    ):
        try:
            viewer.layers[name].colormap = _transparent_colormap(color)
        except Exception:
            pass
    viewer.add_labels(rbc_image(bundle), name=LAYER_RBC, visible=False, opacity=0.45, scale=scale)
    viewer.add_labels(unmatched_image(bundle, session.reference, session.comparison), name=LAYER_UNMATCHED, visible=False, opacity=0.45, scale=scale)
    viewer.add_labels(merge_split_image(bundle, session.reference, session.comparison), name=LAYER_MERGE, visible=False, opacity=0.45, scale=scale)
    viewer.add_labels(np.zeros(bundle["shape"], dtype=np.int32), name=LAYER_SELECTED, visible=False, opacity=0.55, scale=scale)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "um"


class CompareDock:
    def __init__(self, session: CompareSession):
        from qtpy.QtCore import Qt
        from qtpy.QtGui import QImage, QPixmap
        from qtpy.QtWidgets import (
            QCheckBox,
            QComboBox,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QPushButton,
            QSlider,
            QTableWidget,
            QTableWidgetItem,
            QTextEdit,
            QVBoxLayout,
            QWidget,
            QDialog,
        )

        self.session = session
        self.QImage = QImage
        self.QPixmap = QPixmap
        self.QDialog = QDialog
        self.QLabel = QLabel
        self.widget = QWidget()
        layout = QVBoxLayout()
        intro = QLabel("Segmentation comparison. Experiment A is the reference method. Experiment C is exploratory.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.field_box = QComboBox()
        self.field_box.addItems(list(FIELDS))
        self.field_box.setCurrentText(session.field)
        self.ref_box = QComboBox()
        self.cmp_box = QComboBox()
        self.ref_box.addItems(list(EXPERIMENTS))
        self.cmp_box.addItems(list(EXPERIMENTS))
        self.ref_box.setCurrentText(session.reference)
        self.cmp_box.setCurrentText(session.comparison)
        self.preset_box = QComboBox()
        self.preset_box.addItems(list(PRESETS))
        self.preset_box.setCurrentText("A versus C")

        layout.addWidget(QLabel("Field"))
        layout.addWidget(self.field_box)
        layout.addWidget(QLabel("Reference"))
        layout.addWidget(self.ref_box)
        layout.addWidget(QLabel("Comparison"))
        layout.addWidget(self.cmp_box)
        layout.addWidget(QLabel("Preset"))
        layout.addWidget(self.preset_box)

        self.bound_a = QCheckBox("A boundaries")
        self.bound_b = QCheckBox("B boundaries")
        self.bound_c = QCheckBox("C boundaries")
        self.bound_d = QCheckBox("D boundaries")
        self.bound_a.setChecked(True)
        self.bound_c.setChecked(True)
        bound_row1 = QHBoxLayout()
        bound_row2 = QHBoxLayout()
        bound_row1.addWidget(self.bound_a)
        bound_row1.addWidget(self.bound_b)
        bound_row2.addWidget(self.bound_c)
        bound_row2.addWidget(self.bound_d)
        layout.addLayout(bound_row1)
        layout.addLayout(bound_row2)

        self.thickness = QSlider(Qt.Horizontal)
        self.thickness.setMinimum(1)
        self.thickness.setMaximum(4)
        self.thickness.setValue(1)
        self.opacity = QSlider(Qt.Horizontal)
        self.opacity.setMinimum(5)
        self.opacity.setMaximum(80)
        self.opacity.setValue(35)
        layout.addWidget(QLabel("Boundary thickness"))
        layout.addWidget(self.thickness)
        layout.addWidget(QLabel("Mask opacity"))
        layout.addWidget(self.opacity)

        self.show_extra = QCheckBox("Show additional pixels")
        self.show_unmatched = QCheckBox("Show unmatched objects")
        self.show_rbc = QCheckBox("Show potential red blood cell detections")
        self.show_rbc.setToolTip("Potential red blood cell detections")
        self.follow_box = QCheckBox("Follow selection")
        self.follow_box.setChecked(False)
        self.highlight_box = QCheckBox("Show selected object highlight")
        self.highlight_box.setChecked(True)
        layout.addWidget(self.show_extra)
        layout.addWidget(self.show_unmatched)
        layout.addWidget(self.show_rbc)
        layout.addWidget(self.follow_box)
        layout.addWidget(self.highlight_box)

        btn_row = QHBoxLayout()
        self.reset_btn = QPushButton("Reset view")
        self.clear_btn = QPushButton("Clear selection")
        btn_row.addWidget(self.reset_btn)
        btn_row.addWidget(self.clear_btn)
        layout.addLayout(btn_row)

        self.review_box = QComboBox()
        self.review_box.addItems(list(REVIEW_FILTERS))
        self.review_label = QLabel("Review object 0 / 0")
        nav = QHBoxLayout()
        self.prev_btn = QPushButton("Previous")
        self.next_btn = QPushButton("Next")
        nav.addWidget(self.prev_btn)
        nav.addWidget(self.next_btn)
        layout.addWidget(QLabel("Review filter"))
        layout.addWidget(self.review_box)
        layout.addWidget(self.review_label)
        layout.addLayout(nav)

        self.measure_table = QTableWidget(7, 5)
        self.measure_table.setHorizontalHeaderLabels(["Measurement", "A", "B", "C", "D"])
        self.measure_table.verticalHeader().setVisible(False)
        self.measure_table.setMinimumHeight(190)
        self.measure_table.setWordWrap(True)
        self.measure_table.horizontalHeader().setStretchLastSection(True)
        self.pair_table = QTableWidget(8, 2)
        self.pair_table.setHorizontalHeaderLabels(["Pairwise measurement", "Value"])
        self.pair_table.verticalHeader().setVisible(False)
        self.pair_table.setMinimumHeight(210)
        self.pair_table.setWordWrap(True)
        self.pair_table.horizontalHeader().setStretchLastSection(True)
        layout.addWidget(QLabel("Object inspector"))
        layout.addWidget(self.measure_table)
        layout.addWidget(self.pair_table)

        self.preview = QLabel("Select an object to preview")
        self.preview.setMinimumHeight(160)
        self.enlarge_btn = QPushButton("Enlarge preview")
        layout.addWidget(self.preview)
        layout.addWidget(self.enlarge_btn)

        self.overview_toggle = QCheckBox("Show parent ROI overview")
        self.overview_toggle.setChecked(True)
        self.overview = QLabel()
        self.overview.setMinimumHeight(140)
        layout.addWidget(self.overview_toggle)
        layout.addWidget(self.overview)

        self.note_box = QComboBox()
        self.note_box.addItems(list(REVIEW_CATEGORIES))
        self.note_text = QTextEdit()
        self.note_text.setMaximumHeight(60)
        self.note_status = QLabel("")
        self.note_status.setWordWrap(True)
        self.save_note_btn = QPushButton("Save review note")
        layout.addWidget(QLabel("Exploratory QC note, not an RF label"))
        layout.addWidget(self.note_box)
        layout.addWidget(self.note_text)
        layout.addWidget(self.note_status)
        layout.addWidget(self.save_note_btn)

        export_row = QHBoxLayout()
        self.export_clean = QPushButton("Export clean H&E")
        self.export_ann = QPushButton("Export comparison")
        export_row.addWidget(self.export_clean)
        export_row.addWidget(self.export_ann)
        layout.addLayout(export_row)
        self.status = QLabel("")
        layout.addWidget(self.status)
        layout.addStretch(1)
        self.widget.setLayout(layout)

        self.field_box.currentTextChanged.connect(self._on_field)
        self.ref_box.currentTextChanged.connect(self._on_pair)
        self.cmp_box.currentTextChanged.connect(self._on_pair)
        self.preset_box.currentTextChanged.connect(self._on_preset)
        self.bound_a.toggled.connect(lambda v: self._toggle(boundary_layer_name("A"), v))
        self.bound_b.toggled.connect(lambda v: self._toggle(boundary_layer_name("B"), v))
        self.bound_c.toggled.connect(lambda v: self._toggle(boundary_layer_name("C"), v))
        self.bound_d.toggled.connect(lambda v: self._toggle(boundary_layer_name("D"), v))
        self.thickness.valueChanged.connect(session.set_boundary_thickness)
        self.opacity.valueChanged.connect(lambda v: session.set_mask_opacity(v / 100.0))
        self.show_extra.toggled.connect(self._toggle_extra)
        self.show_unmatched.toggled.connect(lambda v: self._toggle(LAYER_UNMATCHED, v))
        self.show_rbc.toggled.connect(lambda v: self._toggle(LAYER_RBC, v))
        self.follow_box.toggled.connect(self._on_follow)
        self.highlight_box.toggled.connect(session.set_highlight_visible)
        self.note_box.currentTextChanged.connect(self._mark_note_dirty)
        self.note_text.textChanged.connect(self._mark_note_dirty)
        self.overview_toggle.toggled.connect(self._on_overview)
        self.reset_btn.clicked.connect(session.viewer.reset_view)
        self.clear_btn.clicked.connect(session.clear_selection)
        self.review_box.currentTextChanged.connect(session.set_review_category)
        self.prev_btn.clicked.connect(lambda: session.step_review(-1))
        self.next_btn.clicked.connect(lambda: session.step_review(1))
        self.enlarge_btn.clicked.connect(self._enlarge_preview)
        self.save_note_btn.clicked.connect(self._save_note)
        self.export_clean.clicked.connect(lambda: self._export(clean_only=True))
        self.export_ann.clicked.connect(lambda: self._export(clean_only=False))
        self.widget.setMinimumWidth(280)
        self._syncing = False
        self._connect_layer_visibility()
        session._update_title()
        self.refresh_controls()
        try:
            session.viewer.bind_key("h", self._toggle_highlight_key, overwrite=False)
        except Exception:
            pass

    def _toggle(self, name: str, visible: bool) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            if name in self.session.viewer.layers:
                self.session.viewer.layers[name].visible = bool(visible)
        finally:
            self._syncing = False

    def _toggle_extra(self, visible: bool) -> None:
        for name in (LAYER_SHARED, LAYER_C_ONLY, LAYER_A_ONLY):
            self._toggle(name, visible)

    def _on_follow(self, checked: bool) -> None:
        self.session.follow_selection = bool(checked)

    def _on_overview(self, checked: bool) -> None:
        self.overview.setVisible(bool(checked))
        if checked:
            self._update_overview()

    def _toggle_highlight_key(self, _viewer=None) -> None:
        self.highlight_box.setChecked(not self.highlight_box.isChecked())

    def _mark_note_dirty(self, *_args) -> None:
        if getattr(self, "_resetting_notes", False):
            return
        self.session.note_dirty = True
        self.note_status.setText("Unsaved review note for the current object.")

    def confirm_discard_notes(self) -> bool:
        if not self.session.note_dirty:
            return True
        try:
            from qtpy.QtWidgets import QMessageBox

            answer = QMessageBox.question(
                self.widget,
                "Unsaved review note",
                "The current object has an unsaved exploratory review note. Discard it and continue?",
            )
            return answer == QMessageBox.Yes
        except Exception:
            self.note_status.setText("Unsaved review note was discarded.")
            return True

    def reset_note_fields(self) -> None:
        if self.session.note_dirty:
            self.note_status.setText("Previous unsaved note was discarded.")
        else:
            self.note_status.setText("")
        self._resetting_notes = True
        self.note_box.blockSignals(True)
        self.note_text.blockSignals(True)
        self.note_box.setCurrentIndex(0)
        self.note_text.clear()
        self.note_box.blockSignals(False)
        self.note_text.blockSignals(False)
        self._resetting_notes = False
        self.session.note_dirty = False

    def clear_note_text(self) -> None:
        self.reset_note_fields()

    def _connect_layer_visibility(self) -> None:
        mapping = {
            boundary_layer_name("A"): self.bound_a,
            boundary_layer_name("B"): self.bound_b,
            boundary_layer_name("C"): self.bound_c,
            boundary_layer_name("D"): self.bound_d,
            LAYER_UNMATCHED: self.show_unmatched,
            LAYER_RBC: self.show_rbc,
            LAYER_SELECTED: self.highlight_box,
        }
        self._layer_boxes = mapping
        extra_names = (LAYER_SHARED, LAYER_C_ONLY, LAYER_A_ONLY, LAYER_MERGE)
        for name in list(mapping) + list(extra_names):
            if name in self.session.viewer.layers:
                self.session.viewer.layers[name].events.visible.connect(self._on_layer_visible)

    def _on_layer_visible(self, event=None) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            for name, box in self._layer_boxes.items():
                if name in self.session.viewer.layers:
                    visible = bool(self.session.viewer.layers[name].visible)
                    if box.isChecked() != visible:
                        box.blockSignals(True)
                        box.setChecked(visible)
                        box.blockSignals(False)
            extra_names = [name for name in (LAYER_SHARED, LAYER_C_ONLY, LAYER_A_ONLY) if name in self.session.viewer.layers]
            if extra_names:
                extra_visible = all(bool(self.session.viewer.layers[name].visible) for name in extra_names)
                if self.show_extra.isChecked() != extra_visible:
                    self.show_extra.blockSignals(True)
                    self.show_extra.setChecked(extra_visible)
                    self.show_extra.blockSignals(False)
        finally:
            self._syncing = False

    def sync_boundary_boxes(self) -> None:
        mapping = {"A": self.bound_a, "B": self.bound_b, "C": self.bound_c, "D": self.bound_d}
        for exp, box in mapping.items():
            box.blockSignals(True)
            box.setChecked(exp in {self.session.reference, self.session.comparison})
            box.blockSignals(False)

    def _update_overview(self) -> None:
        if not self.overview_toggle.isChecked():
            return
        rgb = parent_roi_overview(self.session.field, self.session.root)
        qimg = self.QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], self.QImage.Format_RGB888)
        self.overview.setPixmap(self.QPixmap.fromImage(qimg.copy()).scaledToWidth(260))

    def _on_field(self, field: str) -> None:
        if field and field != self.session.field:
            if not self.confirm_discard_notes():
                self.field_box.blockSignals(True)
                self.field_box.setCurrentText(self.session.field)
                self.field_box.blockSignals(False)
                return
            self.session.load_field(field, reset_camera=True)

    def _on_pair(self, _value: str) -> None:
        ref = self.ref_box.currentText()
        cmp = self.cmp_box.currentText()
        if ref == cmp:
            return
        self.session.set_pair(ref, cmp)

    def _on_preset(self, preset: str) -> None:
        self.session.apply_preset(preset)

    def sync_pair_boxes(self) -> None:
        self.ref_box.blockSignals(True)
        self.cmp_box.blockSignals(True)
        self.ref_box.setCurrentText(self.session.reference)
        self.cmp_box.setCurrentText(self.session.comparison)
        self.ref_box.blockSignals(False)
        self.cmp_box.blockSignals(False)

    def refresh_controls(self) -> None:
        self.field_box.blockSignals(True)
        self.field_box.setCurrentText(self.session.field)
        self.field_box.blockSignals(False)
        self.sync_pair_boxes()
        self.sync_boundary_boxes()
        self._update_overview()
        self.sync_visibility_boxes()
        self.refresh_inspector()

    def sync_visibility_boxes(self) -> None:
        self._on_layer_visible()

    def refresh_inspector(self) -> None:
        from qtpy.QtWidgets import QTableWidgetItem

        labels = self.session.selected_labels()
        table = inspector_table(self.session.bundle, labels)
        self.measure_table.setRowCount(len(table))
        for i, row in table.iterrows():
            for j, col in enumerate(["Measurement", "A", "B", "C", "D"]):
                self.measure_table.setItem(i, j, QTableWidgetItem(str(row[col])))
        ref_label = labels.get(self.session.reference)
        if ref_label:
            pair = pairwise_summary(self.session.bundle, self.session.reference, self.session.comparison, int(ref_label))
        elif self.session.selected_label > 0 and self.session.selected_source == self.session.comparison:
            pair = {name: "N/A" for name in pairwise_summary(self.session.bundle, self.session.reference, self.session.comparison, 1)}
            pair["Matching status"] = (
                f"Unmatched comparison object {self.session.comparison}{int(self.session.selected_label)}: "
                "no IoU 0.50 reference partner"
            )
        else:
            pair = {name: "N/A" for name in pairwise_summary(self.session.bundle, self.session.reference, self.session.comparison, 1)}
        self.pair_table.setRowCount(len(pair))
        for i, (name, value) in enumerate(pair.items()):
            self.pair_table.setItem(i, 0, QTableWidgetItem(name))
            self.pair_table.setItem(i, 1, QTableWidgetItem(str(value)))
        n = len(self.session.queue)
        idx = self.session.review_index + 1 if n else 0
        self.review_label.setText(f"Review object {idx} / {n}")
        self._update_preview(labels)
        from qtpy.QtWidgets import QHeaderView

        for table in (self.measure_table, self.pair_table):
            header = table.horizontalHeader()
            header.setSectionResizeMode(0, QHeaderView.ResizeToContents)
            for col in range(1, table.columnCount()):
                header.setSectionResizeMode(col, QHeaderView.Stretch)
            table.resizeRowsToContents()

    def _pixmap_from_panels(self, panels: dict[str, np.ndarray]):
        names = list(panels)
        images = [panels[name] for name in names]
        h = max(im.shape[0] for im in images)
        w = max(im.shape[1] for im in images)
        canvas = np.zeros((h * 2, w * 3, 3), dtype=np.uint8)
        for i, im in enumerate(images):
            r, c = divmod(i, 3)
            canvas[r * h : r * h + im.shape[0], c * w : c * w + im.shape[1]] = im
        qimg = self.QImage(canvas.data, canvas.shape[1], canvas.shape[0], 3 * canvas.shape[1], self.QImage.Format_RGB888)
        return self.QPixmap.fromImage(qimg.copy()), canvas

    def _update_preview(self, labels: dict[str, int | None]) -> None:
        if not any(labels.values()):
            self.preview.setText("Select an object to preview")
            self._preview_canvas = None
            return
        panels = preview_panels(
            self.session.bundle, labels, reference=self.session.reference, comparison=self.session.comparison
        )
        pix, canvas = self._pixmap_from_panels(panels)
        self._preview_canvas = canvas
        self.preview.setPixmap(pix.scaledToWidth(320))

    def _enlarge_preview(self) -> None:
        if getattr(self, "_preview_canvas", None) is None:
            return
        dialog = self.QDialog()
        dialog.setWindowTitle("Magnified comparison preview")
        layout = __import__("qtpy.QtWidgets", fromlist=["QVBoxLayout"]).QVBoxLayout()
        label = self.QLabel()
        pix, _ = self._pixmap_from_panels(
            preview_panels(
                self.session.bundle,
                self.session.selected_labels(),
                reference=self.session.reference,
                comparison=self.session.comparison,
            )
        )
        label.setPixmap(pix)
        layout.addWidget(label)
        dialog.setLayout(layout)
        dialog.resize(900, 640)
        dialog.exec_()

    def _save_note(self) -> None:
        labels = self.session.selected_labels()
        if not any(labels.values()):
            self.status.setText("Select an object before saving a review note.")
            return
        path = save_review_note(
            field_id=self.session.field,
            experiment_pair=f"{self.session.reference}_vs_{self.session.comparison}",
            object_ids=labels,
            review_category=self.note_box.currentText(),
            notes=self.note_text.toPlainText().strip(),
            root=self.session.root,
        )
        self.session.note_dirty = False
        self.note_status.setText(f"Saved exploratory QC note to {path}")

    def _export(self, clean_only: bool) -> None:
        paths = export_comparison_figures(
            self.session.bundle,
            self.session.selected_labels(),
            reference=self.session.reference,
            comparison=self.session.comparison,
        )
        if clean_only:
            self.status.setText(f"Saved {paths['clean'].name}")
        else:
            self.status.setText(f"Saved {paths['annotated'].name} and {paths['additional'].name}")


def build_compare_viewer(field: str = DEFAULT_FIELD, show: bool = True, root: Path | None = None):
    napari = _require_napari()
    if field not in FIELDS:
        raise ValueError(f"Unknown field {field}")
    viewer = napari.Viewer(title=f"Segmentation comparison — {field}", show=show)
    session = CompareSession(viewer, field=field, root=root)
    session._update_title()
    add_compare_layers(viewer, session)
    dock = CompareDock(session)
    session.dock = dock
    viewer.window.add_dock_widget(scrollable_dock(dock.widget, min_width=340, min_height=220), name="Segmentation comparison", area="right")
    fit_viewer_to_screen(viewer)

    @viewer.mouse_drag_callbacks.append
    def _on_click(viewer, event):
        if event.type == "mouse_press" and event.button == 1:
            session.select_world(event.position)

    if show:
        try:
            from qtpy.QtCore import QTimer

            QTimer.singleShot(0, lambda: fit_viewer_to_screen(viewer))
            QTimer.singleShot(250, lambda: fit_viewer_to_screen(viewer))
        except Exception:
            pass
    _SESSIONS[viewer] = session
    return viewer


def get_compare_session(viewer) -> CompareSession | None:
    return _SESSIONS.get(viewer)


def launch_compare(field: str = DEFAULT_FIELD) -> Any:
    napari = _require_napari()
    viewer = build_compare_viewer(field=field, show=True)
    napari.run()
    return viewer


def check_compare(field: str = DEFAULT_FIELD) -> dict[str, Any]:
    """Build the comparison viewer without a long GUI session."""
    viewer = build_compare_viewer(field=field, show=False)
    session = get_compare_session(viewer)
    names = [layer.name for layer in viewer.layers]
    required = [
        LAYER_RGB,
        LAYER_H,
        LAYER_E,
        LAYER_HE,
        LAYER_B_IN,
        LAYER_C_IN,
        LAYER_D_IN,
        LAYER_SHARED,
        LAYER_C_ONLY,
        LAYER_A_ONLY,
        LAYER_RBC,
        LAYER_UNMATCHED,
        LAYER_MERGE,
        LAYER_SELECTED,
    ]
    required.extend(boundary_layer_name(exp) for exp in EXPERIMENTS)
    required.extend(mask_layer_name(exp) for exp in EXPERIMENTS)
    missing = [name for name in required if name not in names]
    visible = [layer.name for layer in viewer.layers if layer.visible]
    mask_layer = viewer.layers[mask_layer_name("A")]
    masks = session.bundle["masks"]["A"]
    labels = [int(x) for x in np.unique(masks) if x > 0]
    failures = []
    tested = 0
    for lab in labels[:: max(1, len(labels) // 12)][:12]:
        ys, xs = np.where(masks == lab)
        y, x = int(ys[len(ys) // 2]), int(xs[len(xs) // 2])
        world = data_yx_to_world(mask_layer, y, x)
        observed = select_label_from_world(mask_layer, world, masks)
        tested += 1
        if observed != lab:
            failures.append({"label": lab, "observed": observed})
    aligned = all(session.bundle["masks"][exp].shape == session.bundle["rgb"].shape[:2] for exp in EXPERIMENTS)
    scale_ok = all(tuple(np.round(layer.scale[-2:], 6)) == (round(MPP_UM, 6), round(MPP_UM, 6)) for layer in viewer.layers)
    result = {
        "field": field,
        "n_layers": len(names),
        "missing_layers": missing,
        "default_visible": visible,
        "tested": tested,
        "failures": failures,
        "aligned": aligned,
        "scale_ok": scale_ok,
        "n_A": int(len(labels)),
        "title": str(viewer.title),
        "inspector_rows": list(MEASUREMENT_ROWS),
        "pair_rows": list(PAIR_ROWS),
    }
    viewer.close()
    return result
