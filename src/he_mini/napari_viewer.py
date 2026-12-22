"""Optional napari desktop viewer for native 40x H&E ROIs.

Napari is not required by the analysis pipeline. Launch with the existing
napari-env environment. Coordinates follow the authoritative 40x masks:
row = centroid_y, column = centroid_x.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.ndimage import binary_fill_holes
from skimage.morphology import closing, dilation, disk
from skimage.segmentation import find_boundaries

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

INSPECT_FIELDS = [
    "roi_id",
    "object_id",
    "label",
    "centroid_x",
    "centroid_y",
    "centroid_x_um",
    "centroid_y_um",
    "area_um2",
    "equivalent_diameter_um",
    "perimeter_um",
    "circularity",
    "eccentricity",
    "aspect_ratio",
    "solidity",
    "extent",
    "hematoxylin_od_mean",
    "eosin_od_mean",
    "grayscale_mean",
    "grayscale_std",
    "haralick_contrast",
    "haralick_entropy",
    "haralick_correlation",
    "haralick_angular_second_moment",
    "haralick_inverse_difference_moment",
    "haralick_valid",
    "haralick_low_support",
    "haralick_total_pairs",
    "touches_boundary",
    "leiden_A",
    "leiden_B",
    "leiden_C",
]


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
        ["Nuclear boundaries", "Nuclear boundaries (black)", "Tissue outline", "Selected nucleus"],
    )
    return names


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
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "um"
    _raise_layers(viewer, ["Nuclear boundaries", "Nuclear boundaries (black)", "Tissue outline"])
    return {
        "cluster_layer": "Leiden clusters (all)",
        "cluster_layers": [cluster_layer_name(i) for i in cluster_ids(clustered, experiment)],
        "n_clusters": n_clusters,
    }


def _format_record(record: pd.Series | None, clustered: pd.DataFrame, roi_id: str, label: int) -> str:
    if label <= 0:
        return "No segmented nucleus at this location."
    if record is None:
        return f"{roi_id} label {label}: no feature record."
    lines = []
    merged = record.to_dict()
    cluster_row = lookup_nucleus(clustered, roi_id, label)
    if cluster_row is not None:
        for key in ("leiden_A", "leiden_B", "leiden_C"):
            merged[key] = cluster_row.get(key)
    for key in INSPECT_FIELDS:
        if key in merged and pd.notna(merged[key]):
            lines.append(f"{key}: {merged[key]}")
    return "\n".join(lines)


class NucleusInspector:
    def __init__(self, viewer, bundle: dict[str, Any], experiment: str = "C"):
        from qtpy.QtWidgets import (
            QApplication,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QPushButton,
            QTextEdit,
            QVBoxLayout,
            QWidget,
        )

        self.viewer = viewer
        self.bundle = bundle
        self.experiment = experiment
        self.selected_label = 0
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
        copy = QPushButton("Copy")
        go.clicked.connect(self.search_nucleus)
        clear.clicked.connect(self.clear_selection)
        copy.clicked.connect(self.copy_info)
        search_row.addWidget(self.search)
        search_row.addWidget(go)
        search_row.addWidget(clear)
        search_row.addWidget(copy)
        layout.addWidget(QLabel(f"{bundle['roi_id']} nucleus inspector"))
        layout.addLayout(search_row)
        layout.addWidget(self.info)
        self.widget.setLayout(layout)
        self.highlight = viewer.add_labels(
            np.zeros(bundle["masks"].shape, dtype=np.uint8),
            name="Selected nucleus",
            opacity=0.8,
            scale=(bundle["mpp"], bundle["mpp"]),
        )
        viewer.mouse_drag_callbacks.append(self._on_click)
        self._clipboard = QApplication.clipboard

    def _on_click(self, viewer, event):
        if event.type != "mouse_press":
            return
        coords = viewer.cursor.position
        if coords is None or len(coords) < 2:
            return
        y, x = int(round(coords[-2])), int(round(coords[-1]))
        masks = self.bundle["masks"]
        if not (0 <= y < masks.shape[0] and 0 <= x < masks.shape[1]):
            return
        self.select_label(int(masks[y, x]), center=False)
        yield

    def select_label(self, label: int, center: bool = True) -> None:
        self.selected_label = int(label)
        masks = self.bundle["masks"]
        highlight = np.zeros(masks.shape, dtype=np.uint8)
        if label > 0:
            highlight[masks == label] = 1
        self.highlight.data = highlight
        record = lookup_nucleus(self.bundle["features"], self.bundle["roi_id"], label)
        self.info.setPlainText(_format_record(record, self.bundle["clustered"], self.bundle["roi_id"], label))
        if center and record is not None:
            self.viewer.camera.center = (
                float(record.centroid_y) * self.bundle["mpp"],
                float(record.centroid_x) * self.bundle["mpp"],
            )
            self.viewer.camera.zoom = 4.0

    def search_nucleus(self) -> None:
        text = self.search.text().strip()
        if not text:
            return
        if text.isdigit():
            self.select_label(int(text), center=True)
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
        self.select_label(int(row.label), center=True)

    def clear_selection(self) -> None:
        self.select_label(0, center=False)
        self.info.setPlainText("Selection cleared.")

    def copy_info(self) -> None:
        clipboard = self._clipboard()
        clipboard.setText(self.info.toPlainText())


class ClusterControl:
    def __init__(self, viewer, bundle: dict[str, Any], experiment: str = "C"):
        from qtpy.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QFormLayout,
            QListWidget,
            QListWidgetItem,
            QWidget,
        )
        from qtpy.QtCore import Qt

        self.viewer = viewer
        self.bundle = bundle
        self.experiment = experiment
        self.widget = QWidget()
        form = QFormLayout()
        self.experiment_box = QComboBox()
        self.experiment_box.addItems(["A", "B", "C"])
        self.experiment_box.setCurrentText(experiment)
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
        form.addRow("Experiment", self.experiment_box)
        form.addRow("Clusters", self.cluster_list)
        form.addRow("Overlay opacity", self.opacity)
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
        self.reload_experiment(experiment)

    def reload_experiment(self, experiment: str) -> None:
        self.experiment = experiment
        clustered = self.bundle["clustered"]
        labels = sorted(int(v) for v in clustered[f"leiden_{experiment}"].unique())
        self.cluster_list.clear()
        for label in labels:
            self.cluster_list.addItem(str(label))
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

    def selected_clusters(self) -> list[int] | None:
        items = self.cluster_list.selectedItems()
        if not items:
            return None
        return [int(item.text()) for item in items]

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
            layer.opacity = float(self.opacity.value())
            layer.visible = selected is None or cluster_id in selected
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


def add_umap_dock(viewer, bundle: dict[str, Any], inspector: NucleusInspector, experiment: str = "C"):
    try:
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
    except Exception:
        return None

    clustered = bundle["clustered"]
    fig = Figure(figsize=(4.2, 4.0))
    canvas = FigureCanvasQTAgg(fig)
    ax = fig.add_subplot(111)
    x = clustered[f"umap1_{experiment}"].to_numpy()
    y = clustered[f"umap2_{experiment}"].to_numpy()
    labels = clustered[f"leiden_{experiment}"].to_numpy()
    colors = np.array([cluster_rgb(int(v)) for v in labels])
    ax.scatter(x, y, s=4, c=colors, alpha=0.7)
    ax.set_title(f"{bundle['roi_id']} UMAP {experiment}")
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()

    def on_click(event):
        if event.xdata is None or event.ydata is None:
            return
        dist = (x - event.xdata) ** 2 + (y - event.ydata) ** 2
        row = clustered.iloc[int(np.argmin(dist))]
        inspector.select_label(int(row.label), center=True)

    canvas.mpl_connect("button_press_event", on_click)
    viewer.window.add_dock_widget(canvas, name="UMAP", area="right")
    return canvas


def build_viewer(roi_id: str = "ROI_1", experiment: str = "C", show: bool = True):
    napari = _require_napari()
    bundle = load_roi_bundle(roi_id)
    viewer = napari.Viewer(title=f"{roi_id} H&E", show=show)
    add_roi_layers(viewer, bundle, experiment=experiment)
    inspector = NucleusInspector(viewer, bundle, experiment=experiment)
    controls = ClusterControl(viewer, bundle, experiment=experiment)
    viewer.window.add_dock_widget(inspector.widget, name="Nucleus inspector", area="right")
    viewer.window.add_dock_widget(controls.widget, name="Leiden controls", area="right")
    add_umap_dock(viewer, bundle, inspector, experiment=experiment)
    return viewer


def launch(roi_id: str = "ROI_1", experiment: str = "C", both: bool = False):
    napari = _require_napari()
    if both:
        viewers = [build_viewer(roi, experiment=experiment, show=True) for roi in ("ROI_1", "ROI_2")]
        napari.run()
        return viewers
    viewer = build_viewer(roi_id, experiment=experiment, show=True)
    napari.run()
    return viewer
