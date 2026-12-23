"""Optional napari desktop viewer for native 40x H&E ROIs.

Napari is not required by the analysis pipeline. Launch with the existing
napari-env environment.

Coordinate systems used here:
- Array / data coordinates: (row, column) = (y, x) in native pixels.
- Napari world coordinates: mouse events and camera.center. With the default
  layer scale of 0.263012 µm/pixel, world units are micrometers.
- Physical coordinates: micrometers, stored as centroid_x_um / centroid_y_um.

Mouse selection converts world coordinates with the Instance masks layer
transform. Do not index the mask with rounded world coordinates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
from weakref import WeakKeyDictionary

import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes
from skimage.morphology import closing, dilation, disk
from skimage.segmentation import find_boundaries

from he_mini.coordinates import (
    camera_center_from_data,
    label_at_world,
    mask_index_from_world,
)
from he_mini.display_names import display_name
from he_mini.morphology import tissue_mask
from he_mini.nuclei import (
    MPP_UM,
    cluster_binary_image,
    cluster_label_image,
    load_clustered,
    load_features,
    load_masks,
    load_rgb,
    load_stain_channels,
    lookup_nucleus,
    lookup_object,
    points_yx,
    qc_label_image,
)
from he_mini.palette import cluster_rgb
from he_mini.paths import project_root
from he_mini.visualization import overlay_boundaries

INSPECT_SECTIONS = {
    "Identification": [
        "roi_id",
        "object_id",
        "label",
    ],
    "Location": [
        "centroid_x",
        "centroid_y",
        "centroid_x_um",
        "centroid_y_um",
    ],
    "Morphology": [
        "area_um2",
        "equivalent_diameter_um",
        "perimeter_um",
        "circularity",
        "eccentricity",
        "aspect_ratio",
        "solidity",
        "extent",
    ],
    "Staining": [
        "hematoxylin_od_mean",
        "eosin_od_mean",
        "grayscale_mean",
        "grayscale_std",
        "hematoxylin_od_std",
    ],
    "Texture": [
        "haralick_contrast",
        "haralick_entropy",
        "haralick_correlation",
        "haralick_angular_second_moment",
        "haralick_inverse_difference_moment",
        "haralick_sum_of_squares_variance",
        "haralick_sum_average",
        "haralick_sum_variance",
        "haralick_sum_entropy",
        "haralick_difference_variance",
        "haralick_difference_entropy",
        "haralick_imc1",
        "haralick_imc2",
    ],
    "Clustering": [
        "leiden_A",
        "leiden_B",
        "leiden_C",
        "neighborhood_stability",
        "pca_neighborhood_purity",
        "umap_neighborhood_purity",
        "neighborhood_jaccard",
        "silhouette_pca",
        "pca_neighbor_fraction_c0",
        "pca_neighbor_fraction_c1",
        "pca_neighbor_fraction_c3",
    ],
    "Quality control": [
        "touches_boundary",
        "haralick_valid",
        "haralick_low_support",
        "haralick_total_pairs",
        "haralick_min_direction_pairs",
        "haralick_n_pixels",
        "haralick_pairs_0",
        "haralick_pairs_45",
        "haralick_pairs_90",
        "haralick_pairs_135",
    ],
}

INTEGER_FIELDS = {
    "label",
    "leiden_A",
    "leiden_B",
    "leiden_C",
    "haralick_total_pairs",
    "haralick_min_direction_pairs",
    "haralick_n_pixels",
    "haralick_pairs_0",
    "haralick_pairs_45",
    "haralick_pairs_90",
    "haralick_pairs_135",
}
BOOL_FIELDS = {"touches_boundary", "haralick_valid", "haralick_low_support"}
SELECTION_COLOR = (0.0, 1.0, 1.0, 1.0)
_SESSIONS: WeakKeyDictionary = WeakKeyDictionary()


def _require_napari():
    try:
        import napari
    except ImportError as exc:
        raise ImportError(
            "napari is not installed in this environment. "
            "Activate napari-env and rerun scripts/launch_napari.py."
        ) from exc
    return napari


def load_roi_bundle(roi_id: str, root: Path | None = None) -> dict[str, Any]:
    root = project_root() if root is None else Path(root)
    rgb = load_rgb(roi_id, root)
    masks = load_masks(roi_id, root)
    features = load_features(root)
    clustered = load_clustered(root)
    features = features[features.roi_id == roi_id].copy()
    clustered = clustered[clustered.roi_id == roi_id].copy()
    try:
        from he_mini.napari_features import attach_stability_columns

        clustered = attach_stability_columns(clustered, root)
    except Exception as exc:
        print("Could not attach stability or separation columns:", type(exc).__name__, exc)
    stains = load_stain_channels(roi_id, rgb=rgb, root=root)
    return {
        "roi_id": roi_id,
        "rgb": rgb,
        "masks": masks,
        "features": features,
        "clustered": clustered,
        "stains": stains,
        "tissue": tissue_mask(rgb),
        "mpp": MPP_UM,
        "root": root,
    }


TRANSPARENT = np.array([0.0, 0.0, 0.0, 0.0])
CLUSTER_LAYER_PREFIX = "Cluster "


def cluster_layer_name(cluster_id: int) -> str:
    return f"{CLUSTER_LAYER_PREFIX}{int(cluster_id)}"


def _direct_colormap(color_dict: dict) -> dict:
    colors = {None: TRANSPARENT, 0: TRANSPARENT}
    colors.update(color_dict)
    return colors


def _binary_colormap(rgb: tuple[float, float, float]) -> dict:
    return _direct_colormap({1: np.array([rgb[0], rgb[1], rgb[2], 1.0])})


def _cluster_colormap(n_clusters: int) -> dict:
    colors = {}
    for cluster in range(n_clusters):
        rgb = cluster_rgb(cluster)
        colors[cluster + 1] = np.array([rgb[0], rgb[1], rgb[2], 1.0])
    return _direct_colormap(colors)


def _apply_label_colormap(layer, colormap: dict) -> None:
    try:
        layer.colormap = colormap
    except Exception:
        pass


def _raise_layers(viewer, names: list[str]) -> None:
    for name in names:
        if name in viewer.layers:
            viewer.layers.move(viewer.layers.index(name), len(viewer.layers))


def nuclear_boundary_image(masks: np.ndarray, thickness: int = 1) -> np.ndarray:
    """Outer nuclear outlines, thickened so they remain visible at overview zoom."""
    boundaries = find_boundaries(masks, mode="outer")
    if thickness > 0:
        boundaries = dilation(boundaries, disk(thickness))
    return boundaries.astype(np.uint8)


def tissue_outline_image(tissue: np.ndarray, thickness: int = 2) -> np.ndarray:
    """Outline the tissue region after closing small gaps and filling pale holes."""
    cleaned = binary_fill_holes(closing(tissue.astype(bool), disk(3)))
    outline = find_boundaries(cleaned, mode="outer")
    if thickness > 0:
        outline = dilation(outline, disk(thickness))
    return outline.astype(np.uint8)


def cluster_ids(clustered: pd.DataFrame, experiment: str) -> list[int]:
    if clustered.empty:
        return []
    return sorted(int(v) for v in clustered[f"leiden_{experiment}"].unique())


def remove_cluster_layers(viewer) -> None:
    for name in [layer.name for layer in viewer.layers if layer.name.startswith(CLUSTER_LAYER_PREFIX)]:
        viewer.layers.remove(name)


def add_cluster_layers(
    viewer,
    bundle: dict[str, Any],
    experiment: str = "C",
    opacity: float = 0.45,
    visible: bool = True,
) -> list[str]:
    """Add one colored Labels layer per Leiden cluster."""
    remove_cluster_layers(viewer)
    masks = bundle["masks"]
    clustered = bundle["clustered"]
    scale = (bundle["mpp"], bundle["mpp"])
    names = []
    for cluster_id in cluster_ids(clustered, experiment):
        name = cluster_layer_name(cluster_id)
        viewer.add_labels(
            cluster_binary_image(masks, clustered, experiment, cluster_id),
            name=name,
            visible=visible,
            opacity=opacity,
            scale=scale,
        )
        _apply_label_colormap(viewer.layers[name], _binary_colormap(cluster_rgb(cluster_id)))
        names.append(name)
    _raise_layers(
        viewer,
        [
            "Nuclear boundaries",
            "Nuclear boundaries (black)",
            "Tissue outline",
            "Selected nucleus",
            "Selected nucleus outline",
            "Selected nuclei",
        ],
    )
    return names


COMPARISON_FIELD_LAYER = "Segmentation comparison fields"


def add_comparison_field_layer(viewer, bundle: dict[str, Any]) -> None:
    """Optional ROI overlay of the three Notebook 12 comparison fields."""
    from he_mini.spatial_overview import napari_rectangles

    shapes, labels, colors = napari_rectangles(bundle["roi_id"])
    viewer.add_shapes(
        shapes,
        shape_type="polygon",
        edge_color=colors,
        face_color="transparent",
        edge_width=8,
        name=COMPARISON_FIELD_LAYER,
        visible=False,
        scale=(bundle["mpp"], bundle["mpp"]),
        text={"string": labels, "color": "white", "size": 14},
    )


def zoom_to_comparison_field(viewer, bundle: dict[str, Any], field_id: str) -> None:
    from he_mini.spatial_overview import FIELD_SIZE, field_by_id, field_xy40

    spec = field_by_id(field_id)
    if spec["roi"] != bundle["roi_id"]:
        raise ValueError(f"{field_id} belongs to {spec['roi']}, not {bundle['roi_id']}")
    x, y = field_xy40(spec)
    mpp = float(bundle["mpp"])
    viewer.camera.center = ((y + FIELD_SIZE / 2.0) * mpp, (x + FIELD_SIZE / 2.0) * mpp)
    viewer.camera.zoom = 1.6


class FieldNavigationDock:
    def __init__(self, session):
        from qtpy.QtWidgets import QComboBox, QLabel, QPushButton, QVBoxLayout, QWidget

        from he_mini.spatial_overview import fields_for_roi

        self.session = session
        self.widget = QWidget()
        layout = QVBoxLayout()
        layout.addWidget(QLabel("Comparison fields on this ROI"))
        self.field_box = QComboBox()
        self.field_box.addItem("Full ROI")
        for spec in fields_for_roi(session.bundle["roi_id"]):
            self.field_box.addItem(f"{spec['field_id']} — {spec['short_name']}")
        show = QPushButton("Show field boxes")
        reset = QPushButton("Reset to full ROI")
        layout.addWidget(self.field_box)
        layout.addWidget(show)
        layout.addWidget(reset)
        self.widget.setLayout(layout)
        self.field_box.currentIndexChanged.connect(self._on_field)
        show.clicked.connect(self._show_boxes)
        reset.clicked.connect(self.reset_full_roi)

    def _show_boxes(self) -> None:
        if COMPARISON_FIELD_LAYER in self.session.viewer.layers:
            self.session.viewer.layers[COMPARISON_FIELD_LAYER].visible = True

    def _on_field(self, index: int) -> None:
        if index <= 0:
            self.reset_full_roi()
            return
        from he_mini.spatial_overview import fields_for_roi

        spec = fields_for_roi(self.session.bundle["roi_id"])[index - 1]
        self._show_boxes()
        zoom_to_comparison_field(self.session.viewer, self.session.bundle, spec["field_id"])

    def reset_full_roi(self) -> None:
        self.field_box.blockSignals(True)
        self.field_box.setCurrentIndex(0)
        self.field_box.blockSignals(False)
        self.session.viewer.reset_view()


def add_roi_layers(viewer, bundle: dict[str, Any], experiment: str = "C") -> dict[str, Any]:
    rgb = bundle["rgb"]
    masks = bundle["masks"]
    mpp = bundle["mpp"]
    scale = (mpp, mpp)
    clustered = bundle["clustered"]
    n_clusters = len(cluster_ids(clustered, experiment)) or 1

    viewer.add_image(rgb, name="H&E RGB", rgb=True, scale=scale, interpolation2d="linear")
    viewer.add_image(
        bundle["stains"]["display_hematoxylin"],
        name="Hematoxylin",
        colormap="gray",
        blending="additive",
        visible=False,
        scale=scale,
    )
    viewer.add_image(
        bundle["stains"]["display_eosin"],
        name="Eosin",
        colormap="gray",
        blending="additive",
        visible=False,
        scale=scale,
    )
    tissue = bundle["tissue"].astype(np.uint8)
    viewer.add_labels(tissue, name="Tissue mask", visible=False, opacity=0.35, scale=scale)
    _apply_label_colormap(viewer.layers["Tissue mask"], _binary_colormap((0.15, 0.85, 0.25)))
    viewer.add_labels(
        tissue_outline_image(bundle["tissue"]),
        name="Tissue outline",
        visible=False,
        opacity=0.95,
        scale=scale,
    )
    _apply_label_colormap(viewer.layers["Tissue outline"], _binary_colormap((0.1, 1.0, 0.35)))
    viewer.add_labels(masks, name="Instance masks", visible=False, scale=scale)
    boundaries = nuclear_boundary_image(masks)
    viewer.add_labels(
        boundaries,
        name="Nuclear boundaries",
        visible=False,
        opacity=0.95,
        scale=scale,
    )
    _apply_label_colormap(viewer.layers["Nuclear boundaries"], _binary_colormap((1.0, 1.0, 0.0)))
    viewer.add_labels(
        boundaries,
        name="Nuclear boundaries (black)",
        visible=True,
        opacity=1.0,
        scale=scale,
    )
    _apply_label_colormap(viewer.layers["Nuclear boundaries (black)"], _binary_colormap((0.0, 0.0, 0.0)))
    viewer.add_points(
        points_yx(bundle["features"]),
        name="Centroids",
        size=4,
        face_color="cyan",
        visible=False,
        scale=scale,
    )
    cluster_img = cluster_label_image(masks, clustered, experiment)
    viewer.add_labels(
        cluster_img,
        name="Leiden clusters (all)",
        visible=False,
        scale=scale,
        opacity=0.45,
    )
    _apply_label_colormap(viewer.layers["Leiden clusters (all)"], _cluster_colormap(n_clusters))
    add_cluster_layers(viewer, bundle, experiment=experiment, visible=True)
    cluster_points = points_yx(clustered)
    colors = np.array([cluster_rgb(int(v)) for v in clustered[f"leiden_{experiment}"]], dtype=float)
    viewer.add_points(
        cluster_points,
        name="Leiden cluster centroids",
        size=6,
        face_color=colors,
        visible=False,
        scale=scale,
    )
    viewer.add_labels(qc_label_image(masks, bundle["features"]), name="QC flags", visible=False, scale=scale)
    add_comparison_field_layer(viewer, bundle)
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "um"
    _raise_layers(viewer, ["Nuclear boundaries", "Nuclear boundaries (black)", "Tissue outline"])
    return {
        "cluster_layer": "Leiden clusters (all)",
        "cluster_layers": [cluster_layer_name(i) for i in cluster_ids(clustered, experiment)],
        "n_clusters": n_clusters,
    }


def _format_value(key: str, value: Any) -> str:
    if key in BOOL_FIELDS:
        return "yes" if bool(value) else "no"
    if key in INTEGER_FIELDS:
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        magnitude = abs(float(value))
        if magnitude >= 100:
            return f"{float(value):.2f}"
        if magnitude >= 1:
            return f"{float(value):.3f}"
        return f"{float(value):.4f}"
    return str(value)


def merged_nucleus_record(
    features: pd.DataFrame, clustered: pd.DataFrame, roi_id: str, label: int
) -> dict[str, Any] | None:
    record = lookup_nucleus(features, roi_id, label)
    if record is None:
        record = lookup_nucleus(clustered, roi_id, label)
    if record is None:
        return None
    merged = record.to_dict()
    cluster_row = lookup_nucleus(clustered, roi_id, label)
    if cluster_row is not None:
        for key in ("object_id", "leiden_A", "leiden_B", "leiden_C", "centroid_x", "centroid_y"):
            if key in cluster_row and (key not in merged or pd.isna(merged.get(key))):
                merged[key] = cluster_row.get(key)
        for key in cluster_row.index:
            if key not in merged:
                merged[key] = cluster_row.get(key)
    return merged


def format_inspector_text(
    record: dict[str, Any] | None,
    roi_id: str,
    label: int,
    experiment: str,
) -> str:
    if label <= 0:
        return "No segmented nucleus at this location."
    if record is None:
        return f"{roi_id} label {label}: no feature record."
    lines = [f"Current experiment: {experiment}"]
    current_key = f"leiden_{experiment}"
    if current_key in record and pd.notna(record[current_key]):
        lines.append(f"Current Leiden cluster: {int(record[current_key])}")
    else:
        lines.append("Current Leiden cluster: not in the eligible clustered table")
    for section, keys in INSPECT_SECTIONS.items():
        section_lines = []
        for key in keys:
            if key in record and pd.notna(record[key]):
                section_lines.append(f"  {display_name(key)}: {_format_value(key, record[key])}")
        if section_lines:
            lines.append("")
            lines.append(section)
            lines.extend(section_lines)
    return "\n".join(lines)


def selection_outline_image(masks: np.ndarray, labels: list[int], thickness: int = 2) -> np.ndarray:
    outline = np.zeros(masks.shape, dtype=np.uint8)
    for label in labels:
        if int(label) <= 0:
            continue
        outline[find_boundaries(masks == int(label), mode="outer")] = 1
    if thickness > 0 and outline.any():
        outline = dilation(outline.astype(bool), disk(thickness)).astype(np.uint8)
    return outline


def crop_nucleus_views(bundle: dict[str, Any], record: dict[str, Any], crop_um: float = 24.0):
    rgb = bundle["rgb"]
    masks = bundle["masks"]
    half = int(round((crop_um / bundle["mpp"]) / 2))
    cy = int(round(float(record["centroid_y"])))
    cx = int(round(float(record["centroid_x"])))
    y0, x0 = max(0, cy - half), max(0, cx - half)
    y1, x1 = min(rgb.shape[0], cy + half), min(rgb.shape[1], cx + half)
    crop = rgb[y0:y1, x0:x1]
    local = masks[y0:y1, x0:x1] == int(record["label"])
    outlined = overlay_boundaries(crop, local.astype(np.int32), color=(0, 255, 255))
    return crop, outlined


class ViewerSession:
    """Shared selection and experiment state for one ROI viewer."""

    def __init__(self, viewer, bundle: dict[str, Any], experiment: str = "C"):
        self.viewer = viewer
        self.bundle = bundle
        self.experiment = experiment
        self.selected_label = 0
        self.selected_labels: list[int] = []
        self.center_on_select = True
        self.listeners: list[Callable[[], None]] = []
        self.inspector = None
        self.controls = None
        self.umap = None
        self.feature_explorer = None
        self.umap_color_mode = "leiden"
        self.feature_name = "eccentricity"
        self.feature_cmap = "viridis"
        self.feature_limits = (0.0, 1.0)
        self.feature_invert = False
        self.feature_table = None
        self.feature_filter_active = False
        self.annotation = None
        self.baseline_umap = None
        self.baseline_leiden = None

    def add_listener(self, callback: Callable[[], None]) -> None:
        self.listeners.append(callback)

    def notify(self) -> None:
        for callback in self.listeners:
            callback()

    def mask_layer(self):
        return self.viewer.layers["Instance masks"]

    def select_world_position(self, world_position) -> int:
        label = label_at_world(self.mask_layer(), world_position, self.bundle["masks"])
        self.select_label(label, center=False, source="tissue")
        return label

    def select_label(
        self,
        label: int,
        center: bool | None = None,
        source: str = "api",
        extra_labels: list[int] | None = None,
    ) -> None:
        labels = [int(label)] if int(label) > 0 else []
        if extra_labels:
            labels = [int(v) for v in extra_labels if int(v) > 0]
        self.selected_labels = labels
        self.selected_label = labels[0] if labels else 0
        self._update_highlight()
        should_center = self.center_on_select if center is None else bool(center)
        if should_center and self.selected_label > 0:
            self.center_on_label(self.selected_label)
        self.notify()

    def center_on_label(self, label: int) -> None:
        record = lookup_nucleus(self.bundle["clustered"], self.bundle["roi_id"], label)
        if record is None:
            record = lookup_nucleus(self.bundle["features"], self.bundle["roi_id"], label)
        if record is None:
            return
        layer = self.mask_layer()
        self.viewer.camera.center = camera_center_from_data(
            layer, float(record.centroid_y), float(record.centroid_x)
        )

    def clear_selection(self) -> None:
        self.select_label(0, center=False, source="clear")

    def set_experiment(self, experiment: str) -> None:
        self.experiment = experiment
        if self.controls is not None and self.controls.experiment != experiment:
            self.controls.reload_experiment(experiment)
        self.notify()

    def _update_highlight(self) -> None:
        masks = self.bundle["masks"]
        fill = np.zeros(masks.shape, dtype=np.uint8)
        multi = np.zeros(masks.shape, dtype=np.uint8)
        for label in self.selected_labels:
            fill[masks == int(label)] = 1
            multi[masks == int(label)] = 1
        outline = selection_outline_image(masks, self.selected_labels, thickness=2)
        if "Selected nucleus" in self.viewer.layers:
            self.viewer.layers["Selected nucleus"].data = fill if len(self.selected_labels) <= 1 else np.zeros_like(fill)
        if "Selected nuclei" in self.viewer.layers:
            self.viewer.layers["Selected nuclei"].data = multi if len(self.selected_labels) > 1 else np.zeros_like(multi)
        if "Selected nucleus outline" in self.viewer.layers:
            self.viewer.layers["Selected nucleus outline"].data = outline
        _raise_layers(
            self.viewer,
            ["Selected nucleus", "Selected nuclei", "Selected nucleus outline"],
        )


class NucleusInspector:
    def __init__(self, session: ViewerSession):
        from qtpy.QtWidgets import (
            QApplication,
            QCheckBox,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QPushButton,
            QTextEdit,
            QVBoxLayout,
            QWidget,
        )

        self.session = session
        self.viewer = session.viewer
        self.bundle = session.bundle
        self.widget = QWidget()
        layout = QVBoxLayout()
        self.info = QTextEdit()
        self.info.setReadOnly(True)
        self.info.setPlainText("Click a nucleus to inspect measurements.")
        search_row = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("object_id or label")
        go = QPushButton("Find")
        clear = QPushButton("Clear")
        copy = QPushButton("Copy measurements")
        go.clicked.connect(self.search_nucleus)
        clear.clicked.connect(self.session.clear_selection)
        copy.clicked.connect(self.copy_info)
        search_row.addWidget(self.search)
        search_row.addWidget(go)
        search_row.addWidget(clear)
        search_row.addWidget(copy)
        self.center_box = QCheckBox("Center view on selection")
        self.center_box.setChecked(True)
        self.center_box.stateChanged.connect(self._toggle_center)
        self.crop_label = QLabel("Selected crop")
        self.crop_image = QLabel()
        self.crop_image.setMinimumHeight(140)
        layout.addWidget(QLabel(f"{self.bundle['roi_id']} nucleus inspector"))
        layout.addLayout(search_row)
        layout.addWidget(self.center_box)
        layout.addWidget(self.info)
        layout.addWidget(self.crop_label)
        layout.addWidget(self.crop_image)
        self.widget.setLayout(layout)
        scale = (self.bundle["mpp"], self.bundle["mpp"])
        zeros = np.zeros(self.bundle["masks"].shape, dtype=np.uint8)
        self.viewer.add_labels(zeros, name="Selected nucleus", opacity=0.25, scale=scale)
        _apply_label_colormap(self.viewer.layers["Selected nucleus"], _binary_colormap((0.0, 1.0, 1.0)))
        self.viewer.add_labels(zeros.copy(), name="Selected nuclei", opacity=0.20, scale=scale, visible=True)
        _apply_label_colormap(self.viewer.layers["Selected nuclei"], _binary_colormap((1.0, 0.4, 0.0)))
        outline = self.viewer.add_labels(
            zeros.copy(),
            name="Selected nucleus outline",
            opacity=1.0,
            scale=scale,
        )
        _apply_label_colormap(outline, _binary_colormap((0.0, 1.0, 1.0)))
        self.viewer.mouse_drag_callbacks.append(self._on_click)
        self._clipboard = QApplication.clipboard
        session.inspector = self
        session.add_listener(self.refresh)

    def _toggle_center(self) -> None:
        self.session.center_on_select = self.center_box.isChecked()

    def _on_click(self, viewer, event):
        if event.type != "mouse_press":
            return
        position = getattr(event, "position", None)
        if position is None:
            position = viewer.cursor.position
        if position is None or len(position) < 2:
            return
        self.session.select_world_position(position)
        yield

    def refresh(self) -> None:
        label = self.session.selected_label
        if label <= 0 and not self.session.selected_labels:
            if self.info.toPlainText() != "Selection cleared.":
                self.info.setPlainText("Click a nucleus to inspect measurements.")
            self.crop_image.clear()
            return
        record = merged_nucleus_record(
            self.bundle["features"], self.bundle["clustered"], self.bundle["roi_id"], label
        )
        text = format_inspector_text(record, self.bundle["roi_id"], label, self.session.experiment)
        if len(self.session.selected_labels) > 1:
            n = len(self.session.selected_labels)
            pct = 100.0 * n / max(len(self.bundle["clustered"]), 1)
            text = f"Selected nuclei: {n} ({pct:.2f}% of eligible nuclei in this ROI)\n\n" + text
        self.info.setPlainText(text)
        self._update_crop(record)

    def _update_crop(self, record: dict[str, Any] | None) -> None:
        if record is None or "centroid_y" not in record:
            self.crop_image.clear()
            return
        try:
            from qtpy.QtGui import QImage, QPixmap
        except Exception:
            return
        crop, outlined = crop_nucleus_views(self.bundle, record)
        if crop.size == 0:
            self.crop_image.clear()
            return
        canvas = np.concatenate([crop, outlined], axis=1)
        canvas = np.ascontiguousarray(canvas)
        height, width = canvas.shape[:2]
        image = QImage(canvas.data, width, height, 3 * width, QImage.Format_RGB888)
        pix = QPixmap.fromImage(image.copy()).scaledToHeight(140)
        self.crop_image.setPixmap(pix)

    def search_nucleus(self) -> None:
        text = self.search.text().strip()
        if not text:
            return
        if text.isdigit():
            self.session.select_label(int(text), center=True, source="search")
            return
        row = lookup_object(self.bundle["clustered"], text)
        if row is None:
            row = lookup_object(self.bundle["features"], text)
        if row is None:
            self.info.setPlainText(f"No nucleus found for {text}")
            return
        if row.roi_id != self.bundle["roi_id"]:
            self.info.setPlainText(f"{text} belongs to {row.roi_id}, not {self.bundle['roi_id']}")
            return
        self.session.select_label(int(row.label), center=True, source="search")

    def copy_info(self) -> None:
        clipboard = self._clipboard()
        clipboard.setText(self.info.toPlainText())


class ClusterControl:
    def __init__(self, session: ViewerSession):
        from qtpy.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QFormLayout,
            QListWidget,
            QWidget,
        )

        self.session = session
        self.viewer = session.viewer
        self.bundle = session.bundle
        self.experiment = session.experiment
        self.widget = QWidget()
        form = QFormLayout()
        self.experiment_box = QComboBox()
        self.experiment_box.addItems(["A", "B", "C"])
        self.experiment_box.setCurrentText(session.experiment)
        self.cluster_list = QListWidget()
        self.cluster_list.setSelectionMode(QListWidget.MultiSelection)
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.0, 1.0)
        self.opacity.setSingleStep(0.05)
        self.opacity.setValue(0.45)
        self.show_bounds = QCheckBox("Show boundaries")
        self.show_bounds.setChecked(True)
        self.show_centroids = QCheckBox("Show cluster centroids")
        self.centroid_size = QDoubleSpinBox()
        self.centroid_size.setRange(1.0, 20.0)
        self.centroid_size.setValue(6.0)
        self.dim_unselected = QCheckBox("Dim unselected clusters")
        from qtpy.QtWidgets import QPushButton

        restore = QPushButton("Restore all clusters")
        restore.clicked.connect(self.restore_all_clusters)
        form.addRow("Experiment", self.experiment_box)
        form.addRow("Clusters", self.cluster_list)
        form.addRow("Overlay opacity", self.opacity)
        form.addRow(self.dim_unselected)
        form.addRow(restore)
        form.addRow(self.show_bounds)
        form.addRow(self.show_centroids)
        form.addRow("Centroid size", self.centroid_size)
        self.widget.setLayout(form)
        self.experiment_box.currentTextChanged.connect(self.reload_experiment)
        self.cluster_list.itemSelectionChanged.connect(self.apply_filter)
        self.opacity.valueChanged.connect(self.apply_filter)
        self.show_bounds.stateChanged.connect(self.apply_filter)
        self.show_centroids.stateChanged.connect(self.apply_filter)
        self.centroid_size.valueChanged.connect(self.apply_filter)
        self.dim_unselected.stateChanged.connect(self.apply_filter)
        session.controls = self
        self.reload_experiment(session.experiment)

    def reload_experiment(self, experiment: str) -> None:
        self.experiment = experiment
        self.session.experiment = experiment
        clustered = self.bundle["clustered"]
        labels = sorted(int(v) for v in clustered[f"leiden_{experiment}"].unique())
        self.cluster_list.blockSignals(True)
        self.cluster_list.clear()
        for label in labels:
            self.cluster_list.addItem(str(label))
        self.cluster_list.blockSignals(False)
        cluster_img = cluster_label_image(self.bundle["masks"], clustered, experiment)
        layer_name = "Leiden clusters (all)"
        n_clusters = len(labels) or 1
        if layer_name in self.viewer.layers:
            self.viewer.layers[layer_name].data = cluster_img
            _apply_label_colormap(self.viewer.layers[layer_name], _cluster_colormap(n_clusters))
        else:
            self.viewer.add_labels(
                cluster_img,
                name=layer_name,
                visible=False,
                opacity=self.opacity.value(),
                scale=(self.bundle["mpp"], self.bundle["mpp"]),
            )
            _apply_label_colormap(self.viewer.layers[layer_name], _cluster_colormap(n_clusters))
        add_cluster_layers(
            self.viewer,
            self.bundle,
            experiment=experiment,
            opacity=self.opacity.value(),
            visible=True,
        )
        colors = np.array([cluster_rgb(int(v)) for v in clustered[f"leiden_{experiment}"]], dtype=float)
        point_name = "Leiden cluster centroids"
        if point_name in self.viewer.layers:
            self.viewer.layers[point_name].data = points_yx(clustered)
            self.viewer.layers[point_name].face_color = colors
        else:
            self.viewer.add_points(
                points_yx(clustered),
                name=point_name,
                size=self.centroid_size.value(),
                face_color=colors,
                visible=False,
                scale=(self.bundle["mpp"], self.bundle["mpp"]),
            )
        self.apply_filter()
        self.session.notify()

    def selected_clusters(self) -> list[int] | None:
        items = self.cluster_list.selectedItems()
        if not items:
            return None
        return [int(item.text()) for item in items]

    def restore_all_clusters(self) -> None:
        self.cluster_list.blockSignals(True)
        self.cluster_list.clearSelection()
        self.cluster_list.blockSignals(False)
        self.dim_unselected.setChecked(False)
        self.apply_filter()

    def apply_filter(self) -> None:
        selected = self.selected_clusters()
        clustered = self.bundle["clustered"]
        experiment = self.experiment
        masks = self.bundle["masks"]
        cluster_img = cluster_label_image(masks, clustered, experiment)
        if selected is not None:
            keep = np.isin(clustered[f"leiden_{experiment}"].to_numpy(), selected)
            filtered = clustered.loc[keep]
            cluster_img = cluster_label_image(masks, filtered, experiment)
        if "Leiden clusters (all)" in self.viewer.layers:
            layer = self.viewer.layers["Leiden clusters (all)"]
            layer.data = cluster_img
            layer.opacity = float(self.opacity.value())
        for cluster_id in cluster_ids(clustered, experiment):
            name = cluster_layer_name(cluster_id)
            if name not in self.viewer.layers:
                continue
            layer = self.viewer.layers[name]
            if selected is None or cluster_id in selected:
                layer.visible = True
                layer.opacity = float(self.opacity.value())
            elif self.dim_unselected.isChecked():
                layer.visible = True
                layer.opacity = min(0.12, float(self.opacity.value()))
            else:
                layer.visible = False
                layer.opacity = float(self.opacity.value())
        if "Nuclear boundaries (black)" in self.viewer.layers:
            self.viewer.layers["Nuclear boundaries (black)"].visible = self.show_bounds.isChecked()
        if "Leiden cluster centroids" in self.viewer.layers:
            points_layer = self.viewer.layers["Leiden cluster centroids"]
            points_layer.visible = self.show_centroids.isChecked()
            points_layer.size = float(self.centroid_size.value())
            if selected is None:
                points_layer.data = points_yx(clustered)
            else:
                points_layer.data = points_yx(clustered[clustered[f"leiden_{experiment}"].isin(selected)])
        self.session.notify()


class UMAPDock:
    def __init__(self, session: ViewerSession):
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from matplotlib.widgets import LassoSelector, RectangleSelector
        from qtpy.QtCore import Qt
        from qtpy.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QHBoxLayout,
            QLabel,
            QListWidget,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )

        self.session = session
        self.bundle = session.bundle
        self.widget = QWidget()
        self.widget.setMinimumSize(360, 280)
        layout = QVBoxLayout()
        self.status = QLabel("UMAP")
        self.fig = Figure(figsize=(6.2, 5.4))
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot(111)
        controls = QHBoxLayout()
        self.size = QDoubleSpinBox()
        self.size.setRange(1.0, 40.0)
        self.size.setValue(8.0)
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.05, 1.0)
        self.opacity.setSingleStep(0.05)
        self.opacity.setValue(0.75)
        self.mode = QComboBox()
        self.mode.addItems(["Click", "Rectangle", "Lasso"])
        self.color_mode = QComboBox()
        self.color_mode.addItems(
            [
                "Leiden cluster",
                "Continuous feature",
                "ROI",
                "Stability",
                "PCA neighborhood purity",
                "UMAP neighborhood purity",
                "Neighborhood Jaccard",
                "PCA silhouette",
                "PCA neighbors in Cluster 0",
                "PCA neighbors in Cluster 1",
                "PCA neighbors in Cluster 3",
            ]
        )
        reset = QPushButton("Reset view")
        clear = QPushButton("Clear selection")
        restore = QPushButton("Restore all clusters")
        hide_others = QPushButton("Hide unselected clusters")
        reset.clicked.connect(self.reset_view)
        clear.clicked.connect(self.session.clear_selection)
        restore.clicked.connect(self.restore_all_clusters)
        hide_others.clicked.connect(self.hide_unselected_clusters)
        controls.addWidget(QLabel("Size"))
        controls.addWidget(self.size)
        controls.addWidget(QLabel("Opacity"))
        controls.addWidget(self.opacity)
        controls.addWidget(self.mode)
        controls.addWidget(self.color_mode)
        controls.addWidget(reset)
        controls.addWidget(clear)
        controls.addWidget(restore)
        controls.addWidget(hide_others)
        self.highlight = QCheckBox("Highlight selected cluster and dim others")
        self.cluster_list = QListWidget()
        self.cluster_list.setSelectionMode(QListWidget.MultiSelection)
        self.cluster_list.setMaximumHeight(110)
        layout.addWidget(self.status)
        layout.addLayout(controls)
        layout.addWidget(self.highlight)
        layout.addWidget(QLabel("Show clusters"))
        layout.addWidget(self.cluster_list)
        layout.addWidget(self.canvas)
        self.widget.setLayout(layout)
        self.widget.setFocusPolicy(Qt.StrongFocus)
        self.size.valueChanged.connect(self.redraw)
        self.opacity.valueChanged.connect(self.redraw)
        self.highlight.stateChanged.connect(self.redraw)
        self.cluster_list.itemSelectionChanged.connect(self.redraw)
        self.canvas.mpl_connect("button_press_event", self.on_click)
        self.rect = RectangleSelector(
            self.ax,
            self.on_rectangle,
            useblit=True,
            button=[1],
            minspanx=0.05,
            minspany=0.05,
            interactive=False,
        )
        self.lasso = LassoSelector(self.ax, self.on_lasso)
        self.mode.currentTextChanged.connect(self._update_mode)
        self.color_mode.currentTextChanged.connect(self._set_color_mode)
        self.widget.keyPressEvent = self._key_press
        session.umap = self
        session.add_listener(self.redraw)
        self._rebuild_cluster_list()
        self._update_mode(self.mode.currentText())
        self.redraw()

    def _key_press(self, event) -> None:
        from qtpy.QtCore import Qt

        if event.key() == Qt.Key_Escape:
            self.session.clear_selection()
        else:
            from qtpy.QtWidgets import QWidget

            QWidget.keyPressEvent(self.widget, event)

    def _update_mode(self, mode: str) -> None:
        self.rect.set_active(mode == "Rectangle")
        self.lasso.set_active(mode == "Lasso")

    def _set_color_mode(self, mode: str) -> None:
        mapping = {
            "Leiden cluster": "leiden",
            "Continuous feature": "feature",
            "ROI": "roi",
            "Stability": "stability",
            "PCA neighborhood purity": "pca_neighborhood_purity",
            "UMAP neighborhood purity": "umap_neighborhood_purity",
            "Neighborhood Jaccard": "neighborhood_jaccard",
            "PCA silhouette": "silhouette_pca",
            "PCA neighbors in Cluster 0": "pca_neighbor_fraction_c0",
            "PCA neighbors in Cluster 1": "pca_neighbor_fraction_c1",
            "PCA neighbors in Cluster 3": "pca_neighbor_fraction_c3",
        }
        self.session.umap_color_mode = mapping.get(mode, "leiden")
        feature_for_mode = {
            "stability": "neighborhood_stability",
            "pca_neighborhood_purity": "pca_neighborhood_purity",
            "umap_neighborhood_purity": "umap_neighborhood_purity",
            "neighborhood_jaccard": "neighborhood_jaccard",
            "silhouette_pca": "silhouette_pca",
            "pca_neighbor_fraction_c0": "pca_neighbor_fraction_c0",
            "pca_neighbor_fraction_c1": "pca_neighbor_fraction_c1",
            "pca_neighbor_fraction_c3": "pca_neighbor_fraction_c3",
        }
        if self.session.umap_color_mode in feature_for_mode:
            self.session.feature_name = feature_for_mode[self.session.umap_color_mode]
            if self.session.umap_color_mode in {"stability", "pca_neighborhood_purity", "umap_neighborhood_purity", "neighborhood_jaccard", "pca_neighbor_fraction_c0", "pca_neighbor_fraction_c1", "pca_neighbor_fraction_c3"}:
                self.session.feature_limits = (0.0, 1.0)
            elif self.session.umap_color_mode == "silhouette_pca":
                self.session.feature_limits = (-1.0, 1.0)
        self.redraw()

    def _clustered(self) -> pd.DataFrame:
        return self.bundle["clustered"]

    def _coords(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        clustered = self._clustered()
        experiment = self.session.experiment
        x = clustered[f"umap1_{experiment}"].to_numpy()
        y = clustered[f"umap2_{experiment}"].to_numpy()
        labels = clustered[f"leiden_{experiment}"].to_numpy()
        return x, y, labels

    def _rebuild_cluster_list(self) -> None:
        _, _, labels = self._coords()
        current = {int(item.text().split()[0]) for item in self.cluster_list.selectedItems()}
        self.cluster_list.blockSignals(True)
        self.cluster_list.clear()
        for cluster in sorted(int(v) for v in np.unique(labels)):
            self.cluster_list.addItem(str(cluster))
        self.cluster_list.blockSignals(False)
        if current:
            for i in range(self.cluster_list.count()):
                item = self.cluster_list.item(i)
                if int(item.text()) in current:
                    item.setSelected(True)

    def visible_clusters(self) -> set[int] | None:
        items = self.cluster_list.selectedItems()
        if not items:
            return None
        return {int(item.text()) for item in items}

    def restore_all_clusters(self) -> None:
        self.cluster_list.blockSignals(True)
        self.cluster_list.clearSelection()
        self.cluster_list.blockSignals(False)
        self.highlight.setChecked(False)
        if self.session.controls is not None:
            self.session.controls.restore_all_clusters()
        self.redraw()

    def hide_unselected_clusters(self) -> None:
        selected = None
        if self.session.controls is not None:
            selected = self.session.controls.selected_clusters()
        if not selected:
            return
        self.cluster_list.blockSignals(True)
        for i in range(self.cluster_list.count()):
            item = self.cluster_list.item(i)
            item.setSelected(int(item.text()) in selected)
        self.cluster_list.blockSignals(False)
        self.redraw()

    def reset_view(self) -> None:
        x, y, _ = self._coords()
        if len(x) == 0:
            return
        pad_x = 0.05 * (np.nanmax(x) - np.nanmin(x) + 1e-6)
        pad_y = 0.05 * (np.nanmax(y) - np.nanmin(y) + 1e-6)
        self.ax.set_xlim(np.nanmin(x) - pad_x, np.nanmax(x) + pad_x)
        self.ax.set_ylim(np.nanmin(y) - pad_y, np.nanmax(y) + pad_y)
        self.ax.set_aspect("equal", adjustable="box")
        self.canvas.draw_idle()

    def redraw(self) -> None:
        previous_experiment = getattr(self, "_drawn_experiment", None)
        if previous_experiment != self.session.experiment:
            self._rebuild_cluster_list()
        xlim = self.ax.get_xlim()
        ylim = self.ax.get_ylim()
        self.ax.clear()
        x, y, labels = self._coords()
        visible = self.visible_clusters()
        highlight_mode = self.highlight.isChecked()
        selected_clusters = None
        if self.session.controls is not None:
            selected_clusters = self.session.controls.selected_clusters()
        colors = []
        alphas = []
        sizes = []
        clustered = self._clustered()
        color_mode = getattr(self.session, "umap_color_mode", "leiden")
        feature_values = None
        continuous_modes = {
            "feature",
            "stability",
            "pca_neighborhood_purity",
            "umap_neighborhood_purity",
            "neighborhood_jaccard",
            "silhouette_pca",
            "pca_neighbor_fraction_c0",
            "pca_neighbor_fraction_c1",
            "pca_neighbor_fraction_c3",
        }
        feature_name = getattr(self.session, "feature_name", None)
        if color_mode == "stability":
            feature_name = "neighborhood_stability"
        elif color_mode in continuous_modes and color_mode != "feature":
            feature_name = color_mode
        if color_mode in continuous_modes and feature_name in clustered.columns:
            feature_values = clustered[feature_name].to_numpy(dtype=float)
        filter_labels = None
        if getattr(self.session, "feature_filter_active", False) and getattr(self.session, "feature_table", None) is not None:
            filter_labels = set(self.session.feature_table["label"].astype(int))
        if feature_values is not None:
            from he_mini.feature_overlay import colorize

            if color_mode == "stability" or feature_name in {
                "neighborhood_stability",
                "pca_neighborhood_purity",
                "umap_neighborhood_purity",
                "neighborhood_jaccard",
                "pca_neighbor_fraction_c0",
                "pca_neighbor_fraction_c1",
                "pca_neighbor_fraction_c3",
            }:
                vmin, vmax = 0.0, 1.0
            elif feature_name == "silhouette_pca":
                vmin, vmax = -1.0, 1.0
            else:
                vmin, vmax = getattr(self.session, "feature_limits", (np.nanmin(feature_values), np.nanmax(feature_values)))
            rgba = colorize(
                feature_values,
                getattr(self.session, "feature_cmap", "viridis"),
                float(vmin),
                float(vmax),
                invert=getattr(self.session, "feature_invert", False),
            )
            point_labels = clustered["label"].to_numpy(dtype=int)
            for i, cluster in enumerate(labels):
                show = visible is None or int(cluster) in visible
                if filter_labels is not None and int(point_labels[i]) not in filter_labels:
                    show = False
                colors.append(tuple(rgba[i, :3]) if show else (0.8, 0.8, 0.8))
                alphas.append(float(self.opacity.value()) if show else 0.0)
                sizes.append(float(self.size.value()))
        else:
            for i, cluster in enumerate(labels):
                if color_mode == "roi":
                    rgb = (0.12, 0.47, 0.71) if clustered.iloc[i].roi_id == "ROI_1" else (0.84, 0.15, 0.16)
                else:
                    rgb = cluster_rgb(int(cluster))
                show = visible is None or int(cluster) in visible
                if filter_labels is not None and int(clustered.iloc[i].label) not in filter_labels:
                    show = False
                dim = False
                if highlight_mode and selected_clusters:
                    dim = int(cluster) not in selected_clusters
                elif highlight_mode and self.session.selected_label > 0:
                    row = lookup_nucleus(
                        self.bundle["clustered"], self.bundle["roi_id"], self.session.selected_label
                    )
                    if row is not None:
                        dim = int(cluster) != int(row[f"leiden_{self.session.experiment}"])
                if not show:
                    colors.append((0.8, 0.8, 0.8))
                    alphas.append(0.0)
                elif dim:
                    colors.append((0.7, 0.7, 0.7))
                    alphas.append(0.18)
                else:
                    colors.append(rgb)
                    alphas.append(float(self.opacity.value()))
                sizes.append(float(self.size.value()))
        self.ax.scatter(x, y, s=sizes, c=colors, alpha=alphas, linewidths=0)
        selected_mask = np.isin(self._clustered()["label"].to_numpy(), self.session.selected_labels)
        if selected_mask.any():
            self.ax.scatter(
                x[selected_mask],
                y[selected_mask],
                s=float(self.size.value()) * 4.0,
                facecolors="none",
                edgecolors="black",
                linewidths=1.4,
            )
            self.ax.scatter(
                x[selected_mask],
                y[selected_mask],
                s=float(self.size.value()) * 2.2,
                c="cyan",
                edgecolors="black",
                linewidths=0.6,
            )
        handles = []
        from matplotlib.lines import Line2D

        for cluster in sorted(int(v) for v in np.unique(labels)):
            handles.append(
                Line2D(
                    [0],
                    [0],
                    marker="o",
                    color="none",
                    markerfacecolor=cluster_rgb(cluster),
                    markersize=7,
                    label=str(cluster),
                )
            )
        self.ax.legend(handles=handles, title="Cluster", fontsize=8, loc="best", frameon=False)
        title = f"{self.bundle['roi_id']} UMAP experiment {self.session.experiment}"
        if self.session.selected_label > 0:
            row = lookup_nucleus(self.bundle["clustered"], self.bundle["roi_id"], self.session.selected_label)
            if row is not None:
                title += f" | {row.object_id} cluster {int(row[f'leiden_{self.session.experiment}'])}"
        self.ax.set_title(title)
        self.ax.set_xlabel("UMAP 1")
        self.ax.set_ylabel("UMAP 2")
        self.ax.set_aspect("equal", adjustable="box")
        n_sel = len(self.session.selected_labels)
        pct = 100.0 * n_sel / max(len(self._clustered()), 1)
        self.status.setText(f"Selected: {n_sel} nuclei ({pct:.2f}% of eligible nuclei in this ROI)")
        if previous_experiment == self.session.experiment and xlim != (0.0, 1.0):
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
        else:
            self.reset_view()
        self._drawn_experiment = self.session.experiment
        self.fig.tight_layout()
        self.ax.set_aspect("equal", adjustable="box")
        self.canvas.draw_idle()

    def _nearest_within_tolerance(self, event, tolerance_px: float = 10.0):
        if event.x is None or event.y is None:
            return None
        x, y, _ = self._coords()
        display = self.ax.transData.transform(np.column_stack([x, y]))
        dist = np.hypot(display[:, 0] - event.x, display[:, 1] - event.y)
        idx = int(np.argmin(dist))
        if dist[idx] > tolerance_px:
            return None
        return self._clustered().iloc[idx]

    def on_click(self, event) -> None:
        if self.mode.currentText() != "Click":
            return
        if event.inaxes != self.ax:
            return
        row = self._nearest_within_tolerance(event)
        if row is None:
            self.session.clear_selection()
            return
        self.session.select_label(int(row.label), center=True, source="umap")

    def on_rectangle(self, eclick, erelease) -> None:
        if self.mode.currentText() != "Rectangle":
            return
        x0, x1 = sorted([eclick.xdata, erelease.xdata])
        y0, y1 = sorted([eclick.ydata, erelease.ydata])
        x, y, _ = self._coords()
        hit = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
        labels = self._clustered().loc[hit, "label"].astype(int).tolist()
        if not labels:
            self.session.clear_selection()
            return
        self.session.select_label(labels[0], center=False, source="umap", extra_labels=labels)

    def on_lasso(self, vertices) -> None:
        if self.mode.currentText() != "Lasso":
            return
        from matplotlib.path import Path as MplPath

        path = MplPath(vertices)
        x, y, _ = self._coords()
        hit = path.contains_points(np.column_stack([x, y]))
        labels = self._clustered().loc[hit, "label"].astype(int).tolist()
        if not labels:
            self.session.clear_selection()
            return
        self.session.select_label(labels[0], center=False, source="umap", extra_labels=labels)


def scrollable_dock(widget, min_width: int = 320, min_height: int = 180):
    """Wrap a tall dock so its contents can scroll instead of forcing window height."""
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QScrollArea

    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setWidget(widget)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
    scroll.setMinimumWidth(min_width)
    scroll.setMinimumHeight(min_height)
    return scroll


def fit_viewer_to_screen(viewer) -> None:
    """Keep the napari window inside the current display's available area."""
    try:
        from qtpy.QtWidgets import QApplication
    except Exception:
        return
    window = getattr(viewer.window, "_qt_window", None)
    if window is None:
        return
    screen = window.screen() or QApplication.primaryScreen()
    if screen is None:
        return
    available = screen.availableGeometry()
    margin = 24
    max_w = max(640, available.width() - margin)
    max_h = max(480, available.height() - margin)
    window.setMinimumSize(640, 480)
    width = min(max(window.width(), 1100), max_w)
    height = min(max(window.height(), 800), max_h)
    x = available.x() + max(0, (available.width() - width) // 2)
    y = available.y() + max(0, (available.height() - height) // 2)
    window.setGeometry(x, y, width, height)


def add_umap_dock(viewer, bundle: dict[str, Any], inspector: NucleusInspector, experiment: str = "C"):
    try:
        session = inspector.session
        dock = UMAPDock(session)
    except Exception:
        return None
    viewer.window.add_dock_widget(scrollable_dock(dock.widget, min_width=360, min_height=220), name="UMAP", area="right")
    return dock.canvas


def build_viewer(
    roi_id: str = "ROI_1",
    experiment: str = "C",
    show: bool = True,
    annotate: bool = False,
    sample_set: str = "pilot_random",
    review_pass: int | None = None,
):
    napari = _require_napari()
    if annotate:
        from he_mini.napari_annotation_viewer import build_annotation_viewer

        return build_annotation_viewer(
            roi_id=roi_id,
            sample_set=sample_set,
            review_pass=review_pass,
            show=show,
        )
    bundle = load_roi_bundle(roi_id)
    viewer = napari.Viewer(title=f"{roi_id} H&E", show=show)
    add_roi_layers(viewer, bundle, experiment=experiment)
    session = ViewerSession(viewer, bundle, experiment=experiment)
    clustered = bundle["clustered"]
    session.baseline_leiden = clustered[f"leiden_{experiment}"].to_numpy().copy()
    if f"umap1_{experiment}" in clustered.columns:
        session.baseline_umap = clustered[[f"umap1_{experiment}", f"umap2_{experiment}"]].to_numpy().copy()
    inspector = NucleusInspector(session)
    controls = ClusterControl(session)
    viewer.window.add_dock_widget(scrollable_dock(inspector.widget), name="Nucleus inspector", area="right")
    viewer.window.add_dock_widget(scrollable_dock(controls.widget), name="Leiden controls", area="right")
    field_nav = FieldNavigationDock(session)
    viewer.window.add_dock_widget(scrollable_dock(field_nav.widget, min_width=240, min_height=140), name="Comparison fields", area="right")
    add_umap_dock(viewer, bundle, inspector, experiment=experiment)
    try:
        from he_mini.napari_features import FeatureExplorer

        explorer = FeatureExplorer(session)
        viewer.window.add_dock_widget(
            scrollable_dock(explorer.widget, min_width=340, min_height=220),
            name="Nuclear Feature Explorer",
            area="right",
        )
    except Exception as exc:
        print("Nuclear Feature Explorer unavailable:", type(exc).__name__, exc)
    fit_viewer_to_screen(viewer)
    if show:
        try:
            from qtpy.QtCore import QTimer

            QTimer.singleShot(0, lambda: fit_viewer_to_screen(viewer))
            QTimer.singleShot(250, lambda: fit_viewer_to_screen(viewer))
        except Exception:
            pass
    _SESSIONS[viewer] = session
    return viewer


def get_session(viewer) -> ViewerSession | None:
    return _SESSIONS.get(viewer)


def launch(
    roi_id: str = "ROI_1",
    experiment: str = "C",
    both: bool = False,
    annotate: bool = False,
    sample_set: str = "pilot_random",
    review_pass: int | None = None,
):
    napari = _require_napari()
    if annotate:
        from he_mini.napari_annotation_viewer import start_annotation_viewer

        rois = ("ROI_1", "ROI_2") if both else (roi_id,)
        viewers = [
            start_annotation_viewer(roi, sample_set=sample_set, review_pass=review_pass)
            for roi in rois
        ]
        napari.run()
        return viewers if both else viewers[0]
    if both:
        viewers = [
            build_viewer(
                roi,
                experiment=experiment,
                show=True,
                annotate=annotate,
                sample_set=sample_set,
                review_pass=review_pass,
            )
            for roi in ("ROI_1", "ROI_2")
        ]
        napari.run()
        return viewers
    viewer = build_viewer(
        roi_id,
        experiment=experiment,
        show=True,
        annotate=annotate,
        sample_set=sample_set,
        review_pass=review_pass,
    )
    napari.run()
    return viewer


def select_label_from_world(viewer, world_position) -> int:
    """GUI selection helper used by automated coordinate tests."""
    session = get_session(viewer)
    if session is None:
        layer = viewer.layers["Instance masks"]
        masks = np.asarray(layer.data)
        return label_at_world(layer, world_position, masks)
    return session.select_world_position(world_position)
