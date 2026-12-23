"""Nuclear Feature Explorer dock for continuous measurements in napari."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from he_mini.display_names import BOUNDED_01_FEATURES, FEATURE_GROUPS, display_name
from he_mini.feature_overlay import (
    boundary_feature_image,
    centroid_colors,
    feature_lookup,
    filled_feature_image,
    robust_limits,
    threshold_mask,
)
from he_mini.nuclei import load_clustered, points_yx
from he_mini.paths import project_root

EXPLORER_GROUPS = {
    "Morphology": FEATURE_GROUPS["Nuclear morphology"],
    "Staining and intensity": FEATURE_GROUPS["Staining and intensity"],
    "Haralick texture": FEATURE_GROUPS["Haralick texture"],
    "Clustering stability": FEATURE_GROUPS["Clustering stability"],
    "Cluster separation": [
        "pca_neighborhood_purity",
        "umap_neighborhood_purity",
        "neighborhood_jaccard",
        "silhouette_pca",
        "pca_neighbor_fraction_c0",
        "pca_neighbor_fraction_c1",
        "pca_neighbor_fraction_c3",
    ],
    "Quality control": FEATURE_GROUPS["Quality control"],
}

OVERLAY_NAMES = [
    "Feature overlay",
    "Feature boundaries",
    "Feature centroids",
    "Feature threshold",
]


SEPARATION_COLUMNS = [
    "pca_neighborhood_purity",
    "umap_neighborhood_purity",
    "neighborhood_jaccard",
    "pca_neighbors_retained_in_umap",
    "silhouette_pca",
    "silhouette_umap",
    "pca_neighbor_fraction_c0",
    "pca_neighbor_fraction_c1",
    "pca_neighbor_fraction_c3",
]


def attach_stability_columns(clustered: pd.DataFrame, root: Path | None = None) -> pd.DataFrame:
    root = project_root() if root is None else Path(root)
    work = clustered.copy()
    stab_path = root / "figures" / "07_stability_and_validation" / "tables" / "per_nucleus_stability.csv"
    ret_path = root / "figures" / "07_stability_and_validation" / "tables" / "per_nucleus_retention.csv"
    sep_path = root / "results" / "interpretation" / "separation_per_nucleus.csv"
    if stab_path.exists() and "neighborhood_stability" not in work.columns:
        stab = pd.read_csv(stab_path)
        work = work.merge(stab[["object_id", "neighborhood_stability"]], on="object_id", how="left")
    if ret_path.exists() and "membership_retention" not in work.columns:
        ret = pd.read_csv(ret_path)
        cols = [c for c in ["object_id", "membership_retention"] if c in ret.columns]
        work = work.merge(ret[cols], on="object_id", how="left")
    if sep_path.exists():
        sep = pd.read_csv(sep_path)
        missing = [c for c in SEPARATION_COLUMNS if c in sep.columns and c not in work.columns]
        if missing:
            work = work.merge(sep[["object_id"] + missing], on="object_id", how="left")
    return work


def pooled_feature_table(root: Path | None = None) -> pd.DataFrame:
    return attach_stability_columns(load_clustered(root), root)


class FeatureExplorer:
    def __init__(self, session):
        from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        from qtpy.QtCore import QTimer
        from qtpy.QtWidgets import (
            QCheckBox,
            QComboBox,
            QDoubleSpinBox,
            QFormLayout,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QListWidget,
            QPushButton,
            QVBoxLayout,
            QWidget,
        )

        self.session = session
        self.viewer = session.viewer
        self.bundle = session.bundle
        self.root = self.bundle.get("root") or project_root()
        self.pooled = pooled_feature_table(self.root)
        self.roi_table = attach_stability_columns(self.bundle["clustered"], self.root)
        self.bundle["clustered"] = self.roi_table
        self.widget = QWidget()
        self.widget.setMinimumWidth(320)
        self.widget.setMinimumHeight(240)
        layout = QVBoxLayout()
        form = QFormLayout()
        self.group = QComboBox()
        self.group.addItems(list(EXPLORER_GROUPS))
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search features")
        self.feature = QComboBox()
        self.mode = QComboBox()
        self.mode.addItems(["Filled masks", "Boundaries", "Centroids"])
        self.cmap = QComboBox()
        self.cmap.addItems(["viridis", "inferno", "magma", "cividis"])
        self.opacity = QDoubleSpinBox()
        self.opacity.setRange(0.05, 1.0)
        self.opacity.setValue(0.65)
        self.vmin = QDoubleSpinBox()
        self.vmax = QDoubleSpinBox()
        for box in (self.vmin, self.vmax):
            box.setDecimals(4)
            box.setRange(-1e6, 1e6)
        self.auto_contrast = QCheckBox("Automatic contrast limits")
        self.auto_contrast.setChecked(True)
        self.roi_contrast = QCheckBox("ROI-specific contrast")
        self.full_range = QCheckBox("Use full 0-1 range for bounded features")
        self.full_range.setChecked(True)
        self.invert = QCheckBox("Invert colormap")
        self.thickness = QDoubleSpinBox()
        self.thickness.setRange(1, 5)
        self.thickness.setValue(1)
        self.centroid_size = QDoubleSpinBox()
        self.centroid_size.setRange(2, 20)
        self.centroid_size.setValue(6)
        self.show_he = QCheckBox("Show H&E")
        self.show_he.setChecked(True)
        self.show_bounds = QCheckBox("Show segmentation boundaries")
        self.show_bounds.setChecked(True)
        self.show_colorbar = QCheckBox("Show color-bar note")
        self.show_colorbar.setChecked(True)
        self.hide_unselected = QCheckBox("Hide nuclei outside cluster/selection filter")
        self.gray_unselected = QCheckBox("Show unselected nuclei in gray")
        self.gray_unselected.setChecked(True)
        self.use_threshold = QCheckBox("Apply measurement threshold")
        self.thresh_low = QDoubleSpinBox()
        self.thresh_high = QDoubleSpinBox()
        for box in (self.thresh_low, self.thresh_high):
            box.setDecimals(4)
            box.setRange(-1e6, 1e6)
        self.percentile_mode = QCheckBox("Interpret thresholds as percentiles")
        self.cluster_list = QListWidget()
        self.cluster_list.setSelectionMode(QListWidget.MultiSelection)
        self.cluster_list.setMaximumHeight(90)
        self.status = QLabel("Nuclear Feature Explorer")
        self.limit_note = QLabel("Display limits: pooled robust percentiles")
        form.addRow("Feature group", self.group)
        form.addRow("Search", self.search)
        form.addRow("Feature", self.feature)
        form.addRow("Display mode", self.mode)
        form.addRow("Colormap", self.cmap)
        form.addRow("Opacity", self.opacity)
        form.addRow("Minimum", self.vmin)
        form.addRow("Maximum", self.vmax)
        form.addRow(self.auto_contrast)
        form.addRow(self.roi_contrast)
        form.addRow(self.full_range)
        form.addRow(self.invert)
        form.addRow("Boundary thickness", self.thickness)
        form.addRow("Centroid size", self.centroid_size)
        form.addRow(self.show_he)
        form.addRow(self.show_bounds)
        form.addRow(self.hide_unselected)
        form.addRow(self.gray_unselected)
        form.addRow("Cluster filter", self.cluster_list)
        form.addRow(self.use_threshold)
        form.addRow("Threshold low", self.thresh_low)
        form.addRow("Threshold high", self.thresh_high)
        form.addRow(self.percentile_mode)
        reset_limits = QPushButton("Reset contrast limits")
        reset_filters = QPushButton("Reset filters")
        restore_leiden = QPushButton("Restore Leiden coloring")
        export = QPushButton("Export selected CSV")
        reset_limits.clicked.connect(self.reset_limits)
        reset_filters.clicked.connect(self.reset_filters)
        restore_leiden.clicked.connect(self.restore_leiden_coloring)
        export.clicked.connect(self.export_selection)
        self.show_hist = QCheckBox("Show histogram")
        self.show_hist.setChecked(True)
        self.fig = Figure(figsize=(3.6, 2.2))
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.ax = self.fig.add_subplot(111)
        layout.addWidget(QLabel("Nuclear Feature Explorer"))
        layout.addLayout(form)
        buttons = QHBoxLayout()
        buttons.addWidget(reset_limits)
        buttons.addWidget(reset_filters)
        buttons.addWidget(restore_leiden)
        buttons.addWidget(export)
        layout.addLayout(buttons)
        layout.addWidget(self.limit_note)
        layout.addWidget(self.status)
        layout.addWidget(self.show_hist)
        layout.addWidget(self.canvas)
        self.widget.setLayout(layout)

        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.setInterval(180)
        self.timer.timeout.connect(self.refresh)
        self.group.currentTextChanged.connect(self._rebuild_features)
        self.search.textChanged.connect(self._rebuild_features)
        for widget in [
            self.feature,
            self.mode,
            self.cmap,
            self.opacity,
            self.vmin,
            self.vmax,
            self.thickness,
            self.centroid_size,
            self.thresh_low,
            self.thresh_high,
        ]:
            signal = getattr(widget, "currentTextChanged", None) or getattr(widget, "valueChanged")
            signal.connect(self.schedule_refresh)
        for box in [
            self.auto_contrast,
            self.roi_contrast,
            self.full_range,
            self.invert,
            self.show_he,
            self.show_bounds,
            self.hide_unselected,
            self.gray_unselected,
            self.use_threshold,
            self.percentile_mode,
            self.show_hist,
        ]:
            box.stateChanged.connect(self.schedule_refresh)
        self.cluster_list.itemSelectionChanged.connect(self.schedule_refresh)
        session.feature_explorer = self
        session.umap_color_mode = "leiden"
        session.feature_name = "eccentricity"
        session.feature_cmap = "viridis"
        session.feature_limits = (0.0, 1.0)
        session.add_listener(self._on_session)
        self._rebuild_clusters()
        self._rebuild_features()
        self._ensure_layers()
        self.refresh()

    def schedule_refresh(self, *_args) -> None:
        self.timer.start()

    def _on_session(self) -> None:
        self._rebuild_clusters()
        self.schedule_refresh()

    def _rebuild_clusters(self) -> None:
        current = {item.text() for item in self.cluster_list.selectedItems()}
        labels = sorted(int(v) for v in self.roi_table[f"leiden_{self.session.experiment}"].unique())
        self.cluster_list.blockSignals(True)
        self.cluster_list.clear()
        for label in labels:
            self.cluster_list.addItem(str(label))
        self.cluster_list.blockSignals(False)
        if current:
            for i in range(self.cluster_list.count()):
                item = self.cluster_list.item(i)
                if item.text() in current:
                    item.setSelected(True)

    def _rebuild_features(self, *_args) -> None:
        names = [name for name in EXPLORER_GROUPS[self.group.currentText()] if name in self.roi_table.columns]
        query = self.search.text().strip().lower()
        if query:
            names = [name for name in names if query in name.lower() or query in display_name(name).lower()]
        current = self.feature.currentData()
        self.feature.blockSignals(True)
        self.feature.clear()
        for name in names:
            self.feature.addItem(display_name(name), name)
        self.feature.blockSignals(False)
        if current:
            idx = self.feature.findData(current)
            if idx >= 0:
                self.feature.setCurrentIndex(idx)
        self.schedule_refresh()

    def current_feature(self) -> str | None:
        return self.feature.currentData()

    def selected_clusters(self) -> list[int] | None:
        items = self.cluster_list.selectedItems()
        if not items:
            return None
        return [int(item.text()) for item in items]

    def filtered_table(self) -> pd.DataFrame:
        table = self.roi_table
        clusters = self.selected_clusters()
        if clusters is not None:
            table = table[table[f"leiden_{self.session.experiment}"].isin(clusters)]
        if self.session.selected_labels and self.hide_unselected.isChecked():
            table = table[table.label.isin(self.session.selected_labels)]
        feature = self.current_feature()
        if feature and self.use_threshold.isChecked():
            low, high = self._threshold_values(feature)
            table = table[(table[feature] >= low) & (table[feature] <= high)]
        return table

    def _threshold_values(self, feature: str) -> tuple[float, float]:
        low = float(self.thresh_low.value())
        high = float(self.thresh_high.value())
        if self.percentile_mode.isChecked():
            values = self.pooled[feature].dropna()
            low = float(np.percentile(values, np.clip(low, 0, 100)))
            high = float(np.percentile(values, np.clip(high, 0, 100)))
        if low > high:
            low, high = high, low
        return low, high

    def _limits(self, feature: str) -> tuple[float, float]:
        if self.full_range.isChecked() and feature in BOUNDED_01_FEATURES:
            return 0.0, 1.0
        source = self.roi_table if self.roi_contrast.isChecked() else self.pooled
        return robust_limits(source[feature].to_numpy(dtype=float), feature)

    def reset_limits(self) -> None:
        feature = self.current_feature()
        if not feature:
            return
        vmin, vmax = self._limits(feature)
        self.vmin.blockSignals(True)
        self.vmax.blockSignals(True)
        self.vmin.setValue(vmin)
        self.vmax.setValue(vmax)
        self.vmin.blockSignals(False)
        self.vmax.blockSignals(False)
        self.refresh()

    def reset_filters(self) -> None:
        self.cluster_list.clearSelection()
        self.use_threshold.setChecked(False)
        self.hide_unselected.setChecked(False)
        self.refresh()

    def _ensure_layers(self) -> None:
        scale = (self.bundle["mpp"], self.bundle["mpp"])
        zeros = np.full(self.bundle["masks"].shape, np.nan, dtype=np.float32)
        if "Feature overlay" not in self.viewer.layers:
            self.viewer.add_image(zeros, name="Feature overlay", colormap="viridis", opacity=0.65, scale=scale, visible=False)
        if "Feature boundaries" not in self.viewer.layers:
            self.viewer.add_image(zeros.copy(), name="Feature boundaries", colormap="viridis", opacity=0.9, scale=scale, visible=False)
        if "Feature centroids" not in self.viewer.layers:
            self.viewer.add_points(
                points_yx(self.roi_table),
                name="Feature centroids",
                size=6,
                scale=scale,
                visible=False,
            )
        if "Feature threshold" not in self.viewer.layers:
            self.viewer.add_labels(
                np.zeros(self.bundle["masks"].shape, dtype=np.uint8),
                name="Feature threshold",
                opacity=0.35,
                scale=scale,
                visible=False,
            )

    def refresh(self) -> None:
        feature = self.current_feature()
        if not feature:
            return
        if self.auto_contrast.isChecked():
            vmin, vmax = self._limits(feature)
            self.vmin.blockSignals(True)
            self.vmax.blockSignals(True)
            self.vmin.setValue(vmin)
            self.vmax.setValue(vmax)
            self.vmin.blockSignals(False)
            self.vmax.blockSignals(False)
        else:
            vmin, vmax = float(self.vmin.value()), float(self.vmax.value())
        table = self.filtered_table()
        display_table = table
        if self.gray_unselected.isChecked() and len(table) < len(self.roi_table) and not self.hide_unselected.isChecked():
            display_table = self.roi_table
        lut = feature_lookup(display_table if self.hide_unselected.isChecked() or not self.gray_unselected.isChecked() else table, feature, int(self.bundle["masks"].max()))
        if self.gray_unselected.isChecked() and not self.hide_unselected.isChecked() and len(table) < len(self.roi_table):
            # Keep selected nuclei colored; other eligible nuclei remain visible as mid-scale gray via a second pass.
            lut = feature_lookup(self.roi_table, feature, int(self.bundle["masks"].max()))
            keep = set(table.label.astype(int))
            for label in self.roi_table.label.astype(int):
                if label not in keep:
                    lut[label] = np.nan
        masks = self.bundle["masks"]
        filled = filled_feature_image(masks, lut)
        bounds = boundary_feature_image(masks, lut, thickness=int(self.thickness.value()))
        cmap = self.cmap.currentText() + ("_r" if self.invert.isChecked() else "")
        mode = self.mode.currentText()
        self.viewer.layers["Feature overlay"].data = filled
        self.viewer.layers["Feature overlay"].colormap = cmap
        self.viewer.layers["Feature overlay"].contrast_limits = (vmin, vmax)
        self.viewer.layers["Feature overlay"].opacity = float(self.opacity.value())
        self.viewer.layers["Feature overlay"].visible = mode == "Filled masks"
        self.viewer.layers["Feature boundaries"].data = bounds
        self.viewer.layers["Feature boundaries"].colormap = cmap
        self.viewer.layers["Feature boundaries"].contrast_limits = (vmin, vmax)
        self.viewer.layers["Feature boundaries"].visible = mode == "Boundaries"
        colors = centroid_colors(table, feature, self.cmap.currentText(), vmin, vmax, invert=self.invert.isChecked())
        self.viewer.layers["Feature centroids"].data = points_yx(table)
        self.viewer.layers["Feature centroids"].face_color = colors
        self.viewer.layers["Feature centroids"].size = float(self.centroid_size.value())
        self.viewer.layers["Feature centroids"].visible = mode == "Centroids"
        if self.use_threshold.isChecked():
            low, high = self._threshold_values(feature)
            # Threshold overlays follow the same cluster, selection, and measurement filters as the colored nuclei.
            self.viewer.layers["Feature threshold"].data = threshold_mask(
                masks, feature_lookup(table, feature, int(masks.max())), low, high
            )
            self.viewer.layers["Feature threshold"].visible = True
        else:
            self.viewer.layers["Feature threshold"].visible = False
        if "H&E RGB" in self.viewer.layers:
            self.viewer.layers["H&E RGB"].visible = self.show_he.isChecked()
        if "Nuclear boundaries (black)" in self.viewer.layers:
            self.viewer.layers["Nuclear boundaries (black)"].visible = self.show_bounds.isChecked()
        # Hide categorical cluster overlays while continuous coloring is active.
        for layer in self.viewer.layers:
            if layer.name.startswith("Cluster "):
                layer.visible = False
        n = int(len(table))
        pct_eligible = 100.0 * n / max(len(self.roi_table), 1)
        pct_roi = 100.0 * n / max(len(self.bundle["features"]), 1)
        median = float(table[feature].median()) if n else np.nan
        iqr = float(table[feature].quantile(0.75) - table[feature].quantile(0.25)) if n else np.nan
        scope = "ROI-specific" if self.roi_contrast.isChecked() else "pooled"
        if self.full_range.isChecked() and feature in BOUNDED_01_FEATURES:
            scope = "full 0-1 range"
        self.limit_note.setText(f"Display limits: {scope}; {vmin:.4g} to {vmax:.4g}")
        self.status.setText(
            f"{display_name(feature)} | n={n} | {pct_eligible:.2f}% of eligible ROI nuclei | "
            f"{pct_roi:.2f}% of ROI feature rows | median={median:.4g} | IQR={iqr:.4g}"
        )
        self.session.feature_name = feature
        self.session.feature_cmap = self.cmap.currentText()
        self.session.feature_limits = (vmin, vmax)
        self.session.feature_invert = self.invert.isChecked()
        self.session.feature_table = table
        filters_active = (
            self.selected_clusters() is not None
            or self.use_threshold.isChecked()
            or (self.hide_unselected.isChecked() and bool(self.session.selected_labels))
        )
        self.session.feature_filter_active = filters_active
        if self.session.umap is not None and self.session.umap_color_mode == "leiden":
            self.session.umap_color_mode = "feature"
            if hasattr(self.session.umap, "color_mode"):
                self.session.umap.color_mode.blockSignals(True)
                self.session.umap.color_mode.setCurrentText("Continuous feature")
                self.session.umap.color_mode.blockSignals(False)
        if self.show_hist.isChecked():
            self.canvas.setVisible(True)
            self._draw_histogram(feature, table)
        else:
            self.canvas.setVisible(False)
        if self.session.umap is not None:
            self.session.umap.redraw()

    def _draw_histogram(self, feature: str, table: pd.DataFrame) -> None:
        self.ax.clear()
        roi_vals = self.roi_table[feature].dropna()
        self.ax.hist(roi_vals, bins=40, color="0.75", density=True, label="ROI eligible")
        if len(table):
            self.ax.hist(table[feature].dropna(), bins=40, color="#d62728", density=True, alpha=0.65, label="Current filter")
        if self.use_threshold.isChecked():
            low, high = self._threshold_values(feature)
            self.ax.axvspan(low, high, color="#1f77b4", alpha=0.15)
        self.ax.set_title(display_name(feature), fontsize=9)
        self.ax.legend(fontsize=7)
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def restore_leiden_coloring(self) -> None:
        self.session.umap_color_mode = "leiden"
        self.session.feature_filter_active = False
        if self.session.umap is not None and hasattr(self.session.umap, "color_mode"):
            self.session.umap.color_mode.blockSignals(True)
            self.session.umap.color_mode.setCurrentText("Leiden cluster")
            self.session.umap.color_mode.blockSignals(False)
            self.session.umap.redraw()
        for layer in self.viewer.layers:
            if layer.name.startswith("Cluster "):
                layer.visible = True
        for name in OVERLAY_NAMES:
            if name in self.viewer.layers:
                self.viewer.layers[name].visible = False

    def export_selection(self) -> None:
        table = self.filtered_table()
        out = Path(self.root) / "results" / "exports"
        out.mkdir(parents=True, exist_ok=True)
        path = out / f"{self.bundle['roi_id']}_feature_explorer_selection.csv"
        cols = [c for c in ["object_id", "roi_id", "label", "leiden_C", self.current_feature()] if c in table.columns]
        table[cols].to_csv(path, index=False)
        self.status.setText(self.status.text() + f" | exported {path.name}")
