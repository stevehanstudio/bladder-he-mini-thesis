"""Interactive H&E viewer for Jupyter notebooks.

The viewer uses Matplotlib with the ipympl widget backend when available.
GitHub notebook execution should keep SHOW_INTERACTIVE_VIEWER = False and rely
on static figures. Analytical source images are never downsampled; optional
display previews are used only when the full ROI is zoomed out.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from skimage.segmentation import find_boundaries

SCALE_BAR_UM = (5, 10, 20, 50, 100, 200, 500)
DEFAULT_BOUNDARY = (1.0, 1.0, 0.0)
DEFAULT_CENTROID = (0.0, 1.0, 1.0)
DEFAULT_SELECTED = (0.0, 1.0, 1.0)


def enable_widget_backend() -> str:
    """Activate the ipympl backend and return the backend name."""
    import matplotlib

    try:
        matplotlib.use("module://ipympl.backend_nbagg", force=True)
    except Exception:
        matplotlib.use("widget", force=True)
    return matplotlib.get_backend()


def as_rgb_uint8(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        if arr.dtype != np.uint8:
            finite = arr[np.isfinite(arr)]
            lo, hi = (np.percentile(finite, [1, 99]) if finite.size else (0.0, 1.0))
            scaled = np.clip((arr - lo) / (hi - lo + 1e-8), 0, 1)
            arr = (scaled * 255).astype(np.uint8)
        arr = np.stack([arr, arr, arr], axis=-1)
    elif arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def label_colormap(n_labels: int) -> np.ndarray:
    """Stable RGB colors for label IDs. Background is transparent."""
    rng = np.random.default_rng(0)
    colors = rng.random((max(n_labels, 1) + 1, 3))
    colors[0] = 0
    return colors


def boundary_rgba(mask: np.ndarray, color=(1.0, 1.0, 0.0), thickness: int = 1) -> np.ndarray:
    bounds = find_boundaries(mask, mode="outer")
    if thickness > 1:
        from scipy.ndimage import binary_dilation

        bounds = binary_dilation(bounds, iterations=thickness - 1)
    rgba = np.zeros(mask.shape + (4,), dtype=np.float32)
    rgba[bounds, :3] = color
    rgba[bounds, 3] = 1.0
    return rgba


def filled_mask_rgba(mask: np.ndarray, opacity: float = 0.40) -> np.ndarray:
    colors = label_colormap(int(mask.max()))
    rgba = np.zeros(mask.shape + (4,), dtype=np.float32)
    valid = mask > 0
    rgba[valid, :3] = colors[mask[valid]]
    rgba[valid, 3] = opacity
    return rgba


def choose_scale_bar_um(visible_width_um: float) -> float:
    target = visible_width_um * 0.2
    return min(SCALE_BAR_UM, key=lambda value: abs(value - target))


def feature_lookup(features: pd.DataFrame | None, roi_id: str, label: int) -> dict[str, Any] | None:
    if features is None or features.empty or label <= 0:
        return None
    df = features
    if "roi_id" in df.columns:
        df = df[df["roi_id"] == roi_id]
    label_col = "label" if "label" in df.columns else "nuclear_label_id"
    if label_col not in df.columns:
        return None
    hit = df[df[label_col] == label]
    if hit.empty:
        return None
    return hit.iloc[0].to_dict()


class HEViewer:
    """Single-panel H&E viewer with mouse zoom, pan, overlays, and click inspection."""

    def __init__(
        self,
        image: np.ndarray,
        masks: np.ndarray | None = None,
        features: pd.DataFrame | None = None,
        mpp: float = 0.263012,
        roi_id: str = "ROI",
        origin_xy: tuple[int, int] = (0, 0),
        layers: dict[str, np.ndarray] | None = None,
        manual_masks: np.ndarray | None = None,
        scan_magnification: float = 40.0,
    ):
        self.roi_id = roi_id
        self.mpp = float(mpp)
        self.origin_xy = origin_xy
        self.scan_magnification = scan_magnification
        self.masks = None if masks is None else np.asarray(masks)
        self.manual_masks = None if manual_masks is None else np.asarray(manual_masks)
        self.features = features
        self.layers = {"Original RGB H&E": as_rgb_uint8(image)}
        if layers:
            for name, layer in layers.items():
                self.layers[name] = as_rgb_uint8(layer)
        self.base_name = "Original RGB H&E"
        self.show_boundaries = True
        self.show_masks = False
        self.show_centroids = False
        self.show_manual = False
        self.opacity = 0.40
        self.boundary_color = DEFAULT_BOUNDARY
        self.boundary_thickness = 1
        self.selected_label = 0
        self._drag = None
        self._boundary_cache = None
        self._mask_cache = None
        self._overlay_dirty = True
        self.interaction_active = False
        self.fig = None
        self.ax = None
        self.info = None
        self.status = None

    def _base_image(self) -> np.ndarray:
        return self.layers[self.base_name]

    def _ensure_caches(self) -> None:
        if self.masks is None:
            return
        if self._boundary_cache is None:
            self._boundary_cache = boundary_rgba(
                self.masks, color=self.boundary_color, thickness=self.boundary_thickness
            )
        if self._mask_cache is None:
            self._mask_cache = filled_mask_rgba(self.masks, opacity=self.opacity)

    def reset_view(self) -> None:
        if self.ax is None:
            return
        h, w = self._base_image().shape[:2]
        self.ax.set_xlim(-0.5, w - 0.5)
        self.ax.set_ylim(h - 0.5, -0.5)
        self._refresh_status()
        self.fig.canvas.draw_idle()

    def fit_view(self) -> None:
        self.reset_view()

    def native_pixel_view(self) -> None:
        if self.ax is None:
            return
        h, w = self._base_image().shape[:2]
        self.ax.set_xlim(-0.5, min(w, 800) - 0.5)
        self.ax.set_ylim(min(h, 800) - 0.5, -0.5)
        self._refresh_status()
        self.fig.canvas.draw_idle()

    def _visible_width_um(self) -> float:
        x0, x1 = self.ax.get_xlim()
        return abs(x1 - x0) * self.mpp

    def _refresh_status(self) -> None:
        if self.ax is None:
            return
        width_um = self._visible_width_um()
        digital_zoom = self._base_image().shape[1] / max(abs(self.ax.get_xlim()[1] - self.ax.get_xlim()[0]), 1e-6)
        self.ax.set_title(
            f"{self.roi_id} | scan {self.scan_magnification:.0f}x | "
            f"digital zoom {digital_zoom:.2f}x | field {width_um:.1f} µm"
        )
        self._draw_scale_bar()

    def _draw_scale_bar(self) -> None:
        for artist in list(self.ax.lines) + list(self.ax.texts):
            if getattr(artist, "_he_scale", False):
                artist.remove()
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        length_um = choose_scale_bar_um(abs(x1 - x0) * self.mpp)
        length_px = length_um / self.mpp
        x_start = min(x0, x1) + 0.04 * abs(x1 - x0)
        y_bar = max(y0, y1) - 0.06 * abs(y0 - y1)
        line = self.ax.plot([x_start, x_start + length_px], [y_bar, y_bar], color="black", lw=3)[0]
        text = self.ax.text(x_start, y_bar - 8, f"{length_um:.0f} µm", color="black", fontsize=9)
        line._he_scale = True
        text._he_scale = True

    def _redraw_overlays(self) -> None:
        self._ensure_caches()
        for artist in list(self.ax.images)[1:]:
            artist.remove()
        if self.masks is not None and self.show_masks:
            if self._overlay_dirty or self._mask_cache is None:
                self._mask_cache = filled_mask_rgba(self.masks, opacity=self.opacity)
            self.ax.imshow(self._mask_cache, interpolation="nearest", zorder=2)
        if self.masks is not None and self.show_boundaries:
            if self._overlay_dirty or self._boundary_cache is None:
                self._boundary_cache = boundary_rgba(
                    self.masks, color=self.boundary_color, thickness=self.boundary_thickness
                )
            self.ax.imshow(self._boundary_cache, interpolation="nearest", zorder=3)
        self._overlay_dirty = False
        if self.manual_masks is not None and self.show_manual:
            self.ax.imshow(
                boundary_rgba(self.manual_masks, color=(0.0, 1.0, 0.0), thickness=1),
                interpolation="nearest",
                zorder=4,
            )
        if self.masks is not None and self.show_centroids and self.features is not None:
            xcol = "centroid_x" if "centroid_x" in self.features.columns else "centroid-1"
            ycol = "centroid_y" if "centroid_y" in self.features.columns else "centroid-0"
            if xcol in self.features.columns and ycol in self.features.columns:
                self.ax.scatter(
                    self.features[xcol],
                    self.features[ycol],
                    s=6,
                    c="cyan",
                    zorder=5,
                )
        if self.selected_label and self.masks is not None:
            selected = boundary_rgba(self.masks == self.selected_label, color=DEFAULT_SELECTED, thickness=2)
            self.ax.imshow(selected, interpolation="nearest", zorder=6)
        self._refresh_status()
        self.fig.canvas.draw_idle()

    def _on_scroll(self, event) -> None:
        shift_held = bool(getattr(event, "key", None) == "shift")
        if not self.interaction_active and not shift_held:
            return
        if event.inaxes != self.ax or event.xdata is None:
            return
        scale = 0.8 if event.button == "up" else 1.25
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        new_w = (x1 - x0) * scale
        new_h = (y1 - y0) * scale
        relx = (event.xdata - x0) / (x1 - x0)
        rely = (event.ydata - y0) / (y1 - y0)
        self.ax.set_xlim(event.xdata - new_w * relx, event.xdata + new_w * (1 - relx))
        self.ax.set_ylim(event.ydata - new_h * rely, event.ydata + new_h * (1 - rely))
        self._refresh_status()
        self.fig.canvas.draw_idle()

    def _on_press(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None:
            return
        if event.button == 1 and not getattr(event, "dblclick", False):
            self._drag = (event.xdata, event.ydata, self.ax.get_xlim(), self.ax.get_ylim())
        if event.button == 1:
            self._select_nucleus(event.xdata, event.ydata)

    def _on_motion(self, event) -> None:
        if self._drag is None or event.inaxes != self.ax or event.xdata is None:
            if event.inaxes == self.ax and event.xdata is not None and self.info is not None:
                x_um = event.xdata * self.mpp
                y_um = event.ydata * self.mpp
                slide_x = self.origin_xy[0] + event.xdata
                slide_y = self.origin_xy[1] + event.ydata
                self.info.value = (
                    f"pixel ({event.xdata:.1f}, {event.ydata:.1f}) | "
                    f"ROI µm ({x_um:.2f}, {y_um:.2f}) | "
                    f"slide px ({slide_x:.1f}, {slide_y:.1f})"
                )
            return
        dx = event.xdata - self._drag[0]
        dy = event.ydata - self._drag[1]
        xlim, ylim = self._drag[2], self._drag[3]
        self.ax.set_xlim(xlim[0] - dx, xlim[1] - dx)
        self.ax.set_ylim(ylim[0] - dy, ylim[1] - dy)
        self._refresh_status()
        self.fig.canvas.draw_idle()

    def _on_release(self, event) -> None:
        self._drag = None

    def _select_nucleus(self, x: float, y: float) -> None:
        if self.masks is None:
            return
        yi, xi = int(round(y)), int(round(x))
        if not (0 <= yi < self.masks.shape[0] and 0 <= xi < self.masks.shape[1]):
            return
        label = int(self.masks[yi, xi])
        self.selected_label = label
        record = feature_lookup(self.features, self.roi_id, label)
        if label == 0:
            message = "No segmented nucleus at this location."
        elif record is None:
            message = f"{self.roi_id} label {label}: no feature record available."
        else:
            keys = [
                "roi_id",
                "label",
                "centroid_x",
                "centroid_y",
                "centroid_x_um",
                "centroid_y_um",
                "area",
                "area_um2",
                "equivalent_diameter_um",
                "perimeter_um",
                "circularity",
                "eccentricity",
                "solidity",
                "touches_boundary",
            ]
            parts = [f"{k}={record[k]}" for k in keys if k in record]
            message = f"{self.roi_id} label {label}: " + ", ".join(parts)
        if self.info is not None:
            self.info.value = message
        self._redraw_overlays()

    def show(self):
        """Display the interactive viewer. Requires a live Jupyter widget backend."""
        import matplotlib.pyplot as plt
        from IPython.display import display
        import ipywidgets as widgets

        enable_widget_backend()
        self.fig, self.ax = plt.subplots(figsize=(11.5, 8.0))
        self.ax.imshow(self._base_image(), interpolation="nearest", zorder=1)
        self.ax.set_aspect("equal")
        self.reset_view()
        self._redraw_overlays()

        layer = widgets.Dropdown(options=list(self.layers), value=self.base_name, description="Base")
        boundaries = widgets.Checkbox(value=self.show_boundaries, description="Boundaries")
        filled = widgets.Checkbox(value=self.show_masks, description="Filled masks")
        centroids = widgets.Checkbox(value=self.show_centroids, description="Centroids")
        manual = widgets.Checkbox(value=self.show_manual, description="Manual")
        opacity = widgets.FloatSlider(value=self.opacity, min=0, max=1, step=0.05, description="Opacity")
        thickness = widgets.IntSlider(value=1, min=1, max=4, description="Thickness")
        reset = widgets.Button(description="Reset / fit")
        native = widgets.Button(description="1:1 pixels")
        zoom_in = widgets.Button(description="Zoom in")
        zoom_out = widgets.Button(description="Zoom out")
        activate = widgets.ToggleButton(value=False, description="Activate viewer")
        self.info = widgets.HTML(value="Click Activate viewer, then use the wheel to zoom. Escape or deactivate restores notebook scrolling. Shift+wheel also zooms.")
        self.status = activate

        def on_layer(change):
            xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
            self.base_name = change["new"]
            self.ax.images[0].set_data(self._base_image())
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)
            self.fig.canvas.draw_idle()

        def on_toggle(_=None):
            self.show_boundaries = boundaries.value
            self.show_masks = filled.value
            self.show_centroids = centroids.value
            self.show_manual = manual.value
            self.opacity = opacity.value
            self.boundary_thickness = thickness.value
            self._overlay_dirty = True
            self._boundary_cache = None
            self._mask_cache = None
            xlim, ylim = self.ax.get_xlim(), self.ax.get_ylim()
            self._redraw_overlays()
            self.ax.set_xlim(xlim)
            self.ax.set_ylim(ylim)

        def set_active(change=None):
            self.interaction_active = bool(activate.value)
            activate.description = "Viewer active" if self.interaction_active else "Activate viewer"

        def zoom(factor):
            if self.ax is None:
                return
            x0, x1 = self.ax.get_xlim()
            y0, y1 = self.ax.get_ylim()
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            self.ax.set_xlim(cx - 0.5 * (x1 - x0) * factor, cx + 0.5 * (x1 - x0) * factor)
            self.ax.set_ylim(cy - 0.5 * (y1 - y0) * factor, cy + 0.5 * (y1 - y0) * factor)
            self._refresh_status()
            self.fig.canvas.draw_idle()

        def on_key(event):
            if event.key == "escape":
                activate.value = False
                set_active()

        layer.observe(on_layer, names="value")
        for widget in (boundaries, filled, centroids, manual, opacity, thickness):
            widget.observe(on_toggle, names="value")
        reset.on_click(lambda _: self.reset_view())
        native.on_click(lambda _: self.native_pixel_view())
        zoom_in.on_click(lambda _: zoom(0.8))
        zoom_out.on_click(lambda _: zoom(1.25))
        activate.observe(set_active, names="value")

        self.fig.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)
        self.fig.canvas.mpl_connect("key_press_event", on_key)

        controls = widgets.VBox(
            [
                widgets.HBox([layer, activate, reset, native, zoom_in, zoom_out]),
                widgets.HBox([boundaries, filled, centroids, manual]),
                widgets.HBox([opacity, thickness]),
                self.info,
            ]
        )
        display(controls)
        plt.show()
        return self


class HECompareViewer:
    """Side-by-side viewer synchronized in physical coordinates."""

    def __init__(self, left: HEViewer, right: HEViewer):
        self.left = left
        self.right = right
        self.sync = True
        self._updating = False

    def _copy_physical_view(self, source: HEViewer, target: HEViewer) -> None:
        if self._updating or source.ax is None or target.ax is None:
            return
        self._updating = True
        x0, x1 = source.ax.get_xlim()
        y0, y1 = source.ax.get_ylim()
        # Convert source pixels to micrometers, then to target pixels.
        tx0 = x0 * source.mpp / target.mpp
        tx1 = x1 * source.mpp / target.mpp
        ty0 = y0 * source.mpp / target.mpp
        ty1 = y1 * source.mpp / target.mpp
        target.ax.set_xlim(tx0, tx1)
        target.ax.set_ylim(ty0, ty1)
        target._refresh_status()
        target.fig.canvas.draw_idle()
        self._updating = False

    def show(self):
        import matplotlib.pyplot as plt
        from IPython.display import display
        import ipywidgets as widgets

        enable_widget_backend()
        self.fig, axes = plt.subplots(1, 2, figsize=(11, 5.5))
        self.left.fig, self.left.ax = self.fig, axes[0]
        self.right.fig, self.right.ax = self.fig, axes[1]
        for viewer in (self.left, self.right):
            viewer.ax.imshow(viewer._base_image(), interpolation="nearest", zorder=1)
            viewer.ax.set_aspect("equal")
            viewer.reset_view()
            viewer._redraw_overlays()

        sync = widgets.Checkbox(value=True, description="Synchronize navigation")
        left_layer = widgets.Dropdown(options=list(self.left.layers), value=self.left.base_name, description="Left")
        right_layer = widgets.Dropdown(options=list(self.right.layers), value=self.right.base_name, description="Right")
        left_bounds = widgets.Checkbox(value=True, description="Left boundaries")
        right_bounds = widgets.Checkbox(value=True, description="Right boundaries")

        def on_sync(change):
            self.sync = change["new"]

        def on_left_layer(change):
            xlim, ylim = self.left.ax.get_xlim(), self.left.ax.get_ylim()
            self.left.base_name = change["new"]
            self.left.ax.images[0].set_data(self.left._base_image())
            self.left.ax.set_xlim(xlim)
            self.left.ax.set_ylim(ylim)
            self.fig.canvas.draw_idle()

        def on_right_layer(change):
            xlim, ylim = self.right.ax.get_xlim(), self.right.ax.get_ylim()
            self.right.base_name = change["new"]
            self.right.ax.images[0].set_data(self.right._base_image())
            self.right.ax.set_xlim(xlim)
            self.right.ax.set_ylim(ylim)
            self.fig.canvas.draw_idle()

        def on_bounds(_=None):
            self.left.show_boundaries = left_bounds.value
            self.right.show_boundaries = right_bounds.value
            for viewer in (self.left, self.right):
                xlim, ylim = viewer.ax.get_xlim(), viewer.ax.get_ylim()
                viewer._redraw_overlays()
                viewer.ax.set_xlim(xlim)
                viewer.ax.set_ylim(ylim)

        def connect(viewer, other):
            def on_scroll(event):
                viewer._on_scroll(event)
                if self.sync:
                    self._copy_physical_view(viewer, other)

            def on_release(event):
                viewer._on_release(event)
                if self.sync:
                    self._copy_physical_view(viewer, other)

            viewer.fig.canvas.mpl_connect("scroll_event", on_scroll)
            viewer.fig.canvas.mpl_connect("button_press_event", viewer._on_press)
            viewer.fig.canvas.mpl_connect("motion_notify_event", viewer._on_motion)
            viewer.fig.canvas.mpl_connect("button_release_event", on_release)

        connect(self.left, self.right)
        connect(self.right, self.left)
        sync.observe(on_sync, names="value")
        left_layer.observe(on_left_layer, names="value")
        right_layer.observe(on_right_layer, names="value")
        left_bounds.observe(on_bounds, names="value")
        right_bounds.observe(on_bounds, names="value")
        display(widgets.VBox([widgets.HBox([sync, left_layer, right_layer]), widgets.HBox([left_bounds, right_bounds])]))
        plt.show()
        return self


def feature_colored_rgba(masks: np.ndarray, features: pd.DataFrame, column: str, opacity: float = 0.55) -> np.ndarray:
    """Color each nuclear mask by a feature using a label lookup table."""
    rgba = np.zeros(masks.shape + (4,), dtype=np.float32)
    if features is None or column not in features.columns or masks.max() == 0:
        return rgba
    values = np.full(int(masks.max()) + 1, np.nan)
    labels = features["label"].to_numpy(dtype=int)
    values[labels] = features[column].to_numpy(dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return rgba
    lo, hi = np.percentile(finite, [2, 98])
    scaled = np.clip((values - lo) / (hi - lo + 1e-8), 0, 1)
    cmap = plt_colormap()
    valid = masks > 0
    colors = cmap(scaled[masks[valid]])
    rgba[valid] = colors
    rgba[valid, 3] = opacity
    missing = valid & ~np.isfinite(values[masks])
    rgba[missing] = (0.6, 0.6, 0.6, opacity)
    return rgba


def plt_colormap():
    import matplotlib.pyplot as plt

    return plt.get_cmap("viridis")


class MultiROIViewer:
    """ROI-selectable viewer with feature coloring and direct label navigation."""

    def __init__(self, rois: dict, mpp: float = 0.263012):
        self.rois = rois
        self.mpp = mpp
        self.current = next(iter(rois))
        self.viewer = None

    def _make_viewer(self, roi_id: str) -> HEViewer:
        item = self.rois[roi_id]
        return HEViewer(
            image=item["image"],
            masks=item.get("masks"),
            features=item.get("features"),
            mpp=self.mpp,
            roi_id=roi_id,
            origin_xy=item.get("origin_xy", (0, 0)),
            layers=item.get("layers"),
        )

    def show(self):
        import ipywidgets as widgets
        from IPython.display import display

        roi_dd = widgets.Dropdown(options=list(self.rois), value=self.current, description="ROI")
        feature_dd = widgets.Dropdown(options=["none"], value="none", description="Color by")
        label_box = widgets.IntText(value=1, description="Go to label")
        go = widgets.Button(description="Center label")
        out = widgets.Output()

        def refresh(_=None):
            self.current = roi_dd.value
            self.viewer = self._make_viewer(self.current)
            feats = self.rois[self.current].get("features")
            options = ["none"]
            if feats is not None:
                options += [c for c in feats.columns if feats[c].dtype.kind in "fc"]
            feature_dd.options = options
            with out:
                out.clear_output(wait=True)
                self.viewer.show()
                if feature_dd.value != "none" and self.viewer.masks is not None:
                    self.viewer.ax.imshow(
                        feature_colored_rgba(self.viewer.masks, feats, feature_dd.value, self.viewer.opacity),
                        interpolation="nearest",
                        zorder=2,
                    )
                    self.viewer.fig.canvas.draw_idle()

        def go_label(_=None):
            if self.viewer is None or self.viewer.masks is None:
                return
            label = int(label_box.value)
            ys, xs = np.where(self.viewer.masks == label)
            if ys.size == 0:
                return
            cy, cx = float(ys.mean()), float(xs.mean())
            self.viewer.selected_label = label
            self.viewer.ax.set_xlim(cx - 80, cx + 80)
            self.viewer.ax.set_ylim(cy + 80, cy - 80)
            self.viewer._select_nucleus(cx, cy)

        roi_dd.observe(refresh, names="value")
        feature_dd.observe(refresh, names="value")
        go.on_click(go_label)
        display(widgets.VBox([widgets.HBox([roi_dd, feature_dd, label_box, go]), out]))
        refresh()
        return self


class LinkedUMAPViewer:
    """Linked UMAP and H&E exploration keyed by object_id."""

    def __init__(self, table: pd.DataFrame, rois: dict, experiment: str = "C"):
        self.table = table.copy()
        self.rois = rois
        self.experiment = experiment

    def show(self):
        import matplotlib.pyplot as plt
        import ipywidgets as widgets
        from IPython.display import display

        enable_widget_backend()
        fig, axes = plt.subplots(1, 2, figsize=(11, 5))
        umap_ax, he_ax = axes
        roi_dd = widgets.Dropdown(options=sorted(self.table.roi_id.unique()), description="ROI")
        cluster_dd = widgets.Dropdown(options=["all"] + [str(x) for x in sorted(self.table[f"leiden_{self.experiment}"].unique())], description="Cluster")
        info = widgets.HTML(value="Click a UMAP point or use the cluster selector.")

        def draw(_=None):
            umap_ax.clear()
            he_ax.clear()
            roi = roi_dd.value
            sub = self.table[self.table.roi_id == roi]
            labels = sub[f"leiden_{self.experiment}"]
            umap_ax.scatter(sub[f"umap1_{self.experiment}"], sub[f"umap2_{self.experiment}"], s=4, c=labels, cmap="tab20", alpha=0.6)
            umap_ax.set_title(f"UMAP {self.experiment}")
            he_ax.imshow(self.rois[roi]["image"])
            selected = sub if cluster_dd.value == "all" else sub[labels.astype(str) == cluster_dd.value]
            he_ax.scatter(selected.centroid_x, selected.centroid_y, s=4, c="yellow")
            he_ax.set_title(f"{roi} selected n={len(selected)}")
            he_ax.axis("off")
            info.value = (
                f"{roi}: {len(selected)} selected; "
                f"median area {selected.area_um2.median():.2f} µm²; "
                f"median H OD {selected.hematoxylin_od_mean.median():.3f}"
            )
            fig.canvas.draw_idle()

        def on_click(event):
            if event.inaxes != umap_ax or event.xdata is None:
                return
            roi = roi_dd.value
            sub = self.table[self.table.roi_id == roi]
            d = (sub[f"umap1_{self.experiment}"] - event.xdata) ** 2 + (sub[f"umap2_{self.experiment}"] - event.ydata) ** 2
            row = sub.iloc[int(np.argmin(d.to_numpy()))]
            info.value = f"{row.object_id} cluster {int(row[f'leiden_{self.experiment}'])} area {row.area_um2:.2f}"

        roi_dd.observe(draw, names="value")
        cluster_dd.observe(draw, names="value")
        fig.canvas.mpl_connect("button_press_event", on_click)
        display(widgets.VBox([widgets.HBox([roi_dd, cluster_dd]), info]))
        draw()
        plt.show()
        return self

