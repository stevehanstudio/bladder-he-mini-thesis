"""Dedicated Napari viewer for blinded manual nuclear annotation.

This mode loads the Experiment A RGB image and masks only. It does not
create Leiden, UMAP, feature, or segmentation-comparison controls.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from skimage.morphology import binary_dilation, disk
from skimage.segmentation import find_boundaries

from he_mini.coordinates import MPP_UM, camera_center_from_data
from he_mini.paths import project_root

LAYER_RGB = "Original RGB H&E"
LAYER_MASKS = "Instance masks"
LAYER_BOUNDARIES = "All nuclear boundaries"
LAYER_FILL = "Selected nucleus fill"
LAYER_OUTLINE = "Selected nucleus outline"

FOV_PRESETS = {
    "Detail": 40.0,
    "Standard": 80.0,
    "Context": 160.0,
}
DEFAULT_FOV = "Standard"
TRANSPARENT = np.array([0.0, 0.0, 0.0, 0.0])

_SESSIONS: dict[Any, "AnnotationViewerSession"] = {}
_LOADERS: dict[Any, Any] = {}


def _require_napari():
    try:
        import napari
    except ImportError as exc:
        raise ImportError(
            "napari is not installed in this environment. "
            "Activate napari-env and rerun scripts/launch_napari.py."
        ) from exc
    return napari


def annotation_title(roi_id: str, sample_set: str, review_pass: int) -> str:
    sample_label = {
        "pilot_random": "Pilot",
        "repeat_blinded": "Repeat blinded",
        "supplemental_review": "Supplemental",
        "roi_all": "Full ROI",
    }.get(sample_set, sample_set)
    roi_label = roi_id.replace("_", " ")
    return f"Bladder H&E — Manual Nuclear Annotation — {roi_label} — {sample_label} — Pass {int(review_pass)}"


def _binary_colormap(rgb: tuple[float, float, float]) -> dict:
    return {None: TRANSPARENT, 0: TRANSPARENT, 1: np.array([rgb[0], rgb[1], rgb[2], 1.0])}


def _apply_label_colormap(layer, colormap: dict) -> None:
    try:
        layer.colormap = colormap
    except Exception:
        pass


def selected_outline_image(masks: np.ndarray, label: int, thickness: int = 1) -> np.ndarray:
    outline = np.zeros(masks.shape, dtype=np.uint8)
    paint_label_outline(outline, masks, int(label), thickness=thickness)
    return outline


def _pad_slice(slc, shape: tuple[int, int], pad: int) -> tuple[slice, slice]:
    y0 = max(0, int(slc[0].start) - pad)
    x0 = max(0, int(slc[1].start) - pad)
    y1 = min(int(shape[0]), int(slc[0].stop) + pad)
    x1 = min(int(shape[1]), int(slc[1].stop) + pad)
    return slice(y0, y1), slice(x0, x1)


def label_bbox(masks: np.ndarray, label: int, slices=None, pad: int = 2):
    if int(label) <= 0:
        return None
    slc = None
    if slices is not None and int(label) - 1 < len(slices):
        slc = slices[int(label) - 1]
    if slc is None:
        ys, xs = np.where(np.asarray(masks) == int(label))
        if ys.size == 0:
            return None
        slc = (slice(int(ys.min()), int(ys.max()) + 1), slice(int(xs.min()), int(xs.max()) + 1))
    return _pad_slice(slc, masks.shape, pad)


def paint_label_outline(
    outline: np.ndarray,
    masks: np.ndarray,
    label: int,
    thickness: int = 1,
    slices=None,
    previous_bbox=None,
) -> tuple[slice, slice] | None:
    if previous_bbox is not None:
        outline[previous_bbox] = 0
    bbox = label_bbox(masks, label, slices=slices, pad=max(2, int(thickness) + 1))
    if bbox is None:
        return None
    local = np.asarray(masks[bbox]) == int(label)
    boundary = find_boundaries(local, mode="outer")
    extra = max(0, int(thickness) - 1)
    if extra:
        boundary = binary_dilation(boundary, disk(extra))
    outline[bbox][boundary] = 1
    return bbox


def paint_label_fill(
    fill: np.ndarray,
    masks: np.ndarray,
    label: int,
    slices=None,
    previous_bbox=None,
) -> tuple[slice, slice] | None:
    if previous_bbox is not None:
        fill[previous_bbox] = 0
    bbox = label_bbox(masks, label, slices=slices, pad=1)
    if bbox is None:
        return None
    fill[bbox][np.asarray(masks[bbox]) == int(label)] = 1
    return bbox


def nuclear_boundary_image(masks: np.ndarray, thickness: int = 1) -> np.ndarray:
    boundaries = find_boundaries(np.asarray(masks), mode="outer")
    if thickness > 0:
        boundaries = binary_dilation(boundaries, disk(thickness))
    return boundaries.astype(np.uint8)


def crop_annotation_views(bundle: dict[str, Any], record: dict[str, Any], crop_um: float = 28.0):
    rgb = bundle["rgb"]
    masks = bundle["masks"]
    half = int(round((crop_um / bundle["mpp"]) / 2))
    cy = int(round(float(record["centroid_y"])))
    cx = int(round(float(record["centroid_x"])))
    y0, x0 = max(0, cy - half), max(0, cx - half)
    y1, x1 = min(rgb.shape[0], cy + half), min(rgb.shape[1], cx + half)
    crop = np.asarray(rgb[y0:y1, x0:x1])
    local = np.asarray(masks[y0:y1, x0:x1]) == int(record["label"])
    outlined = crop.copy()
    outlined[find_boundaries(local, mode="outer")] = (0, 255, 255)
    return crop, outlined


def load_annotation_bundle(
    roi_id: str,
    sample_set: str = "pilot_random",
    root: Path | None = None,
    progress=None,
) -> dict[str, Any]:
    """Load only the arrays and queue fields required for annotation."""
    from he_mini.annotation import load_annotation_queue_lite
    from he_mini.nuclei import load_rgb, roi_mask_path
    from scipy.ndimage import find_objects

    root = project_root() if root is None else Path(root)

    def note(message: str) -> None:
        if progress is not None:
            progress(message)

    note("Loading H&E image")
    rgb = load_rgb(roi_id, root)
    if rgb.dtype != np.uint8:
        rgb = np.asarray(rgb, dtype=np.uint8)
    note("Loading segmentation masks")
    masks = np.load(roi_mask_path(roi_id, root), mmap_mode="r")
    note("Preparing annotation queue")
    queue = load_annotation_queue_lite(
        sample_set,
        roi_id,
        root=root,
        allow_full_roi=sample_set == "roi_all",
    )
    note("Preparing first nucleus")
    slices = find_objects(np.asarray(masks))
    return {
        "roi_id": roi_id,
        "rgb": rgb,
        "masks": masks,
        "queue": queue,
        "label_slices": slices,
        "mpp": MPP_UM,
        "root": root,
        "sample_set": sample_set,
    }


def canvas_size_px(viewer) -> tuple[int, int]:
    try:
        canvas = viewer.window._qt_viewer.canvas.native
        width = int(canvas.width())
        height = int(canvas.height())
        if width > 50 and height > 50:
            return width, height
    except Exception:
        pass
    return 960, 800


def zoom_for_fov(viewer, fov_um: float) -> float:
    width_px, _height_px = canvas_size_px(viewer)
    return max(0.05, float(width_px) / max(float(fov_um), 1.0))


class AnnotationViewerSession:
    def __init__(self, viewer, bundle: dict[str, Any], sample_set: str, review_pass: int):
        self.viewer = viewer
        self.bundle = bundle
        self.sample_set = sample_set
        self.review_pass = int(review_pass)
        self.selected_label = 0
        self.outline_thickness = 1
        self.fov_name = DEFAULT_FOV
        self.preserve_zoom = False
        self.show_outline = True
        self.annotation = None
        self.inspector = None
        self.feature_explorer = None
        self.umap = None
        self.controls = None
        self._outline = None
        self._fill = None
        self._outline_bbox = None
        self._fill_bbox = None
        self._boundaries_ready = False
        self.closed = False

    @property
    def scale(self) -> tuple[float, float]:
        return (float(self.bundle["mpp"]), float(self.bundle["mpp"]))

    def mask_layer(self):
        if LAYER_MASKS not in self.viewer.layers:
            return None
        return self.viewer.layers[LAYER_MASKS]

    def set_outline_thickness(self, thickness: int) -> None:
        self.outline_thickness = int(np.clip(int(thickness), 1, 2))
        self.refresh_selection()

    def set_outline_visible(self, visible: bool) -> None:
        self.show_outline = bool(visible)
        if LAYER_OUTLINE in self.viewer.layers:
            self.viewer.layers[LAYER_OUTLINE].visible = self.show_outline and self.selected_label > 0

    def ensure_boundaries(self) -> None:
        if self._boundaries_ready or LAYER_BOUNDARIES not in self.viewer.layers:
            return
        self.viewer.layers[LAYER_BOUNDARIES].data = nuclear_boundary_image(self.bundle["masks"], thickness=1)
        self._boundaries_ready = True

    def refresh_selection(self) -> None:
        masks = self.bundle["masks"]
        slices = self.bundle.get("label_slices")
        if self._outline is None:
            self._outline = np.zeros(masks.shape, dtype=np.uint8)
        self._outline_bbox = paint_label_outline(
            self._outline,
            masks,
            self.selected_label,
            thickness=self.outline_thickness,
            slices=slices,
            previous_bbox=self._outline_bbox,
        )
        if LAYER_OUTLINE in self.viewer.layers:
            self.viewer.layers[LAYER_OUTLINE].data = self._outline
            self.viewer.layers[LAYER_OUTLINE].visible = self.show_outline and self.selected_label > 0
            try:
                self.viewer.layers[LAYER_OUTLINE].refresh()
            except Exception:
                pass
        if LAYER_FILL in self.viewer.layers and self.viewer.layers[LAYER_FILL].visible:
            if self._fill is None:
                self._fill = np.zeros(masks.shape, dtype=np.uint8)
            self._fill_bbox = paint_label_fill(
                self._fill,
                masks,
                self.selected_label,
                slices=slices,
                previous_bbox=self._fill_bbox,
            )
            self.viewer.layers[LAYER_FILL].data = self._fill

    def select_queue_label(self, label: int, center: bool = True) -> None:
        self.selected_label = int(label)
        self.refresh_selection()
        if center and self.selected_label > 0:
            self.center_on_selected()

    def centroid_yx(self, label: int) -> tuple[float, float] | None:
        queue = self.bundle.get("queue")
        if queue is not None and not queue.empty and "label" in queue.columns:
            hit = queue[queue.label == int(label)]
            if not hit.empty and "centroid_y" in hit.columns:
                row = hit.iloc[0]
                return float(row.centroid_y), float(row.centroid_x)
        masks = self.bundle["masks"]
        ys, xs = np.where(np.asarray(masks) == int(label))
        if ys.size == 0:
            return None
        return float(ys.mean()), float(xs.mean())

    def expected_world_center(self, label: int | None = None) -> tuple[float, float] | None:
        lab = self.selected_label if label is None else int(label)
        centroid = self.centroid_yx(lab)
        layer = self.mask_layer()
        if centroid is None or layer is None:
            return None
        return camera_center_from_data(layer, centroid[0], centroid[1])

    def center_on_selected(self) -> None:
        expected = self.expected_world_center()
        if expected is None:
            return
        self.viewer.camera.center = expected
        if not self.preserve_zoom:
            self.apply_fov(self.fov_name)

    def apply_fov(self, name: str) -> None:
        self.fov_name = name if name in FOV_PRESETS else DEFAULT_FOV
        self.viewer.camera.zoom = zoom_for_fov(self.viewer, FOV_PRESETS[self.fov_name])

    def reset_standard_view(self) -> None:
        self.preserve_zoom = False
        self.fov_name = DEFAULT_FOV
        self.center_on_selected()

    def fit_entire_roi(self) -> None:
        self.viewer.reset_view()

    def restore_view_after_layout(self) -> None:
        if self.closed or self.mask_layer() is None:
            return
        if self.selected_label > 0:
            expected = self.expected_world_center()
            if expected is not None:
                self.viewer.camera.center = expected
            if not self.preserve_zoom:
                self.apply_fov(self.fov_name)


def add_annotation_layers(viewer, session: AnnotationViewerSession) -> None:
    bundle = session.bundle
    scale = session.scale
    masks = bundle["masks"]
    zeros = np.zeros(masks.shape, dtype=np.uint8)
    session._outline = zeros.copy()
    session._fill = zeros.copy()
    viewer.add_image(bundle["rgb"], name=LAYER_RGB, rgb=True, scale=scale, interpolation2d="linear")
    viewer.add_labels(masks, name=LAYER_MASKS, visible=False, scale=scale)
    viewer.add_labels(
        zeros,
        name=LAYER_BOUNDARIES,
        visible=False,
        opacity=0.9,
        scale=scale,
    )
    _apply_label_colormap(viewer.layers[LAYER_BOUNDARIES], _binary_colormap((0.0, 0.0, 0.0)))
    viewer.add_labels(session._fill, name=LAYER_FILL, visible=False, opacity=0.25, scale=scale)
    _apply_label_colormap(viewer.layers[LAYER_FILL], _binary_colormap((0.0, 1.0, 1.0)))
    viewer.add_labels(session._outline, name=LAYER_OUTLINE, visible=True, opacity=1.0, scale=scale)
    _apply_label_colormap(viewer.layers[LAYER_OUTLINE], _binary_colormap((0.0, 1.0, 1.0)))
    for name in (LAYER_RGB, LAYER_MASKS, LAYER_BOUNDARIES, LAYER_FILL, LAYER_OUTLINE):
        try:
            viewer.layers[name].editable = False
        except Exception:
            pass
    viewer.scale_bar.visible = True
    viewer.scale_bar.unit = "um"
    try:
        viewer.layers.selection.active = viewer.layers[LAYER_RGB]
    except Exception:
        pass


def fit_annotation_window(viewer) -> None:
    """Open a large annotation window so the H&E viewport keeps most of the width."""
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
    max_w = max(960, available.width() - margin)
    max_h = max(640, available.height() - margin)
    window.setMinimumSize(960, 640)
    width = min(max(window.width(), 1500), max_w)
    height = min(max(window.height(), 920), max_h)
    x = available.x() + max(0, (available.width() - width) // 2)
    y = available.y() + max(0, (available.height() - height) // 2)
    window.setGeometry(x, y, width, height)


def _size_annotation_dock(viewer, dock_widget) -> None:
    try:
        from qtpy.QtCore import Qt

        window = viewer.window._qt_window
        target = int(max(360, min(440, round(window.width() * 0.28))))
        window.resizeDocks([dock_widget], [target], Qt.Horizontal)
    except Exception:
        pass


def set_layer_panels_visible(viewer, visible: bool) -> None:
    try:
        qt = viewer.window._qt_viewer
        qt.dockLayerList.setVisible(bool(visible))
        qt.dockLayerControls.setVisible(bool(visible))
    except Exception:
        pass


class _LoadingDock:
    def __init__(self):
        from qtpy.QtWidgets import QLabel, QProgressBar, QVBoxLayout, QWidget

        self.widget = QWidget()
        layout = QVBoxLayout()
        self.title = QLabel("Loading annotation data")
        self.message = QLabel("Opening viewer")
        self.message.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 0)
        layout.addWidget(self.title)
        layout.addWidget(self.message)
        layout.addWidget(self.bar)
        layout.addStretch(1)
        self.widget.setLayout(layout)

    def set_message(self, text: str) -> None:
        self.message.setText(str(text))

    def set_error(self, text: str) -> None:
        self.bar.setRange(0, 1)
        self.bar.setValue(0)
        self.title.setText("Annotation loading failed")
        self.message.setText(str(text))


def _finish_annotation_viewer(viewer, bundle: dict[str, Any], sample_set: str, review_pass: int):
    session = AnnotationViewerSession(viewer, bundle, sample_set, review_pass)
    add_annotation_layers(viewer, session)
    from he_mini.napari_annotation import AnnotationDock

    dock = AnnotationDock(session, sample_set=sample_set, blinded=True, review_pass=review_pass)
    session.annotation = dock
    dock_widget = viewer.window.add_dock_widget(
        dock.widget,
        name="Manual annotation",
        area="right",
    )
    fit_annotation_window(viewer)
    set_layer_panels_visible(viewer, False)
    _size_annotation_dock(viewer, dock_widget)
    session.restore_view_after_layout()
    try:
        from qtpy.QtCore import QTimer

        def _relayout():
            if session.closed:
                return
            fit_annotation_window(viewer)
            set_layer_panels_visible(viewer, False)
            _size_annotation_dock(viewer, dock_widget)
            session.restore_view_after_layout()
            if session.annotation is not None:
                session.annotation.refresh_crop()

        QTimer.singleShot(0, _relayout)
        QTimer.singleShot(250, _relayout)
        QTimer.singleShot(600, session.restore_view_after_layout)
    except Exception:
        pass
    _SESSIONS[viewer] = session
    try:
        viewer.window._qt_window.destroyed.connect(lambda *_: setattr(session, "closed", True))
    except Exception:
        pass
    return session


def build_annotation_viewer(
    roi_id: str = "ROI_1",
    sample_set: str = "pilot_random",
    review_pass: int | None = None,
    show: bool = True,
    root: Path | None = None,
):
    napari = _require_napari()
    root = project_root() if root is None else Path(root)
    resolved_pass = int(review_pass if review_pass is not None else (2 if sample_set == "repeat_blinded" else 1))
    bundle = load_annotation_bundle(roi_id, sample_set=sample_set, root=root)
    viewer = napari.Viewer(title=annotation_title(roi_id, sample_set, resolved_pass), show=show)
    _finish_annotation_viewer(viewer, bundle, sample_set, resolved_pass)
    return viewer


def start_annotation_viewer(
    roi_id: str = "ROI_1",
    sample_set: str = "pilot_random",
    review_pass: int | None = None,
    root: Path | None = None,
    on_ready=None,
    on_error=None,
):
    """Open the annotation window immediately and load data on a worker thread."""
    napari = _require_napari()
    from napari.qt.threading import thread_worker

    root = project_root() if root is None else Path(root)
    resolved_pass = int(review_pass if review_pass is not None else (2 if sample_set == "repeat_blinded" else 1))
    viewer = napari.Viewer(title=annotation_title(roi_id, sample_set, resolved_pass), show=True)
    loading = _LoadingDock()
    loading_dock = viewer.window.add_dock_widget(loading.widget, name="Loading annotation", area="right")
    fit_annotation_window(viewer)
    set_layer_panels_visible(viewer, False)
    state = {"closed": False, "ready": False, "started": time.perf_counter()}

    def _mark_closed(*_args):
        state["closed"] = True

    try:
        viewer.window._qt_window.destroyed.connect(_mark_closed)
    except Exception:
        pass

    @thread_worker
    def _load():
        from he_mini.annotation import load_annotation_queue_lite
        from he_mini.nuclei import load_rgb, roi_mask_path
        from scipy.ndimage import find_objects

        yield "Loading H&E image"
        rgb = load_rgb(roi_id, root)
        if rgb.dtype != np.uint8:
            rgb = np.asarray(rgb, dtype=np.uint8)
        yield "Loading segmentation masks"
        masks = np.load(roi_mask_path(roi_id, root), mmap_mode="r")
        yield "Preparing annotation queue"
        queue = load_annotation_queue_lite(
            sample_set,
            roi_id,
            root=root,
            allow_full_roi=sample_set == "roi_all",
        )
        yield "Preparing first nucleus"
        slices = find_objects(np.asarray(masks))
        return {
            "roi_id": roi_id,
            "rgb": rgb,
            "masks": masks,
            "queue": queue,
            "label_slices": slices,
            "mpp": MPP_UM,
            "root": root,
            "sample_set": sample_set,
        }

    worker = _load()

    def _progress(message):
        if state["closed"]:
            return
        loading.set_message(str(message))

    def _ready(bundle):
        if state["closed"]:
            return
        try:
            loading.set_message("Preparing first nucleus")
            try:
                viewer.window.remove_dock_widget(loading_dock)
            except Exception:
                pass
            session = _finish_annotation_viewer(viewer, bundle, sample_set, resolved_pass)
            loading.set_message("Ready for annotation")
            state["ready"] = True
            state["ready_s"] = time.perf_counter() - state["started"]
            if on_ready is not None:
                on_ready(viewer, session, state)
        except Exception as exc:
            loading.set_error(f"{type(exc).__name__}: {exc}")
            if on_error is not None:
                on_error(exc)

    def _failed(exc):
        if state["closed"]:
            return
        loading.set_error(f"{type(exc).__name__}: {exc}")
        if on_error is not None:
            on_error(exc)

    worker.yielded.connect(_progress)
    worker.returned.connect(_ready)
    worker.errored.connect(_failed)
    worker.start()
    _LOADERS[viewer] = {"worker": worker, "state": state}
    return viewer


def get_annotation_session(viewer) -> AnnotationViewerSession | None:
    return _SESSIONS.get(viewer)


def launch_annotation(
    roi_id: str = "ROI_1",
    sample_set: str = "pilot_random",
    review_pass: int | None = None,
):
    napari = _require_napari()
    viewer = start_annotation_viewer(roi_id=roi_id, sample_set=sample_set, review_pass=review_pass)
    napari.run()
    return viewer


def check_annotation_viewer(
    roi_id: str = "ROI_1",
    sample_set: str = "pilot_random",
    review_pass: int | None = None,
) -> dict[str, Any]:
    viewer = build_annotation_viewer(
        roi_id=roi_id,
        sample_set=sample_set,
        review_pass=review_pass,
        show=False,
    )
    session = get_annotation_session(viewer)
    dock = session.annotation
    row = dock.current_row()
    outline = np.asarray(viewer.layers[LAYER_OUTLINE].data)
    expected = session.expected_world_center()
    center = tuple(float(v) for v in np.asarray(viewer.camera.center).reshape(-1)[-2:])
    delta = None if expected is None else [center[0] - expected[0], center[1] - expected[1]]
    docks = list(viewer.window.dock_widgets.keys()) if hasattr(viewer.window, "dock_widgets") else []
    result = {
        "title": str(viewer.title),
        "object_id": None if row is None else str(row.object_id),
        "label": None if row is None else int(row.label),
        "selected_label": int(session.selected_label),
        "outline_pixels": int((outline > 0).sum()),
        "mask_pixels": int((np.asarray(session.bundle["masks"]) == int(session.selected_label)).sum()) if session.selected_label else 0,
        "camera_center": center,
        "expected_center": expected,
        "camera_delta": delta,
        "zoom": float(viewer.camera.zoom),
        "visible_layers": [layer.name for layer in viewer.layers if layer.visible],
        "layer_names": [layer.name for layer in viewer.layers],
        "docks": docks,
        "mpp": MPP_UM,
        "bundle_keys": sorted(session.bundle.keys()),
    }
    viewer.close()
    return result
