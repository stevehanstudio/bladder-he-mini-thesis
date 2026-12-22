"""Synthetic circles and ellipses for perimeter and circularity validation."""

from __future__ import annotations

import numpy as np
import pandas as pd
from skimage.draw import ellipse, ellipse_perimeter
from skimage.measure import label

from he_mini.morphology import circularity, contour_perimeter_px, equivalent_diameter_um
from skimage.measure import perimeter, perimeter_crofton, regionprops


def raster_circle(diameter_um: float, mpp: float, pad: int = 8) -> np.ndarray:
    radius_px = (diameter_um / 2.0) / mpp
    size = int(np.ceil(2 * radius_px)) + 2 * pad
    yy, xx = np.ogrid[:size, :size]
    cy = cx = size / 2.0
    return ((yy - cy) ** 2 + (xx - cx) ** 2) <= radius_px ** 2


def raster_ellipse(major_um: float, minor_um: float, mpp: float, orientation_deg: float, pad: int = 10) -> np.ndarray:
    a = (major_um / 2.0) / mpp
    b = (minor_um / 2.0) / mpp
    size = int(np.ceil(2 * max(a, b))) + 2 * pad
    img = np.zeros((size, size), dtype=bool)
    rr, cc = ellipse(size / 2.0, size / 2.0, b, a, shape=img.shape, rotation=np.deg2rad(orientation_deg))
    img[rr, cc] = True
    return img


def measure_binary(binary: np.ndarray, mpp: float) -> dict:
    lab = label(binary)
    region = regionprops(lab)[0]
    local = lab == region.label
    perims = {
        "regionprops": float(region.perimeter),
        "crofton": float(perimeter_crofton(local, directions=4)),
        "contour": contour_perimeter_px(local),
        "skimage": float(perimeter(local, neighborhood=4)),
    }
    area_um2 = region.area * (mpp ** 2)
    out = {
        "area_px": int(region.area),
        "area_um2": area_um2,
        "equivalent_diameter_um": float(equivalent_diameter_um(area_um2)),
    }
    for name, per in perims.items():
        out[f"perimeter_{name}_um"] = per * mpp
        out[f"circularity_{name}"] = float(circularity(region.area, per))
    return out


def run_synthetic_validation(mpp_20: float = 0.526024, mpp_40: float = 0.263012) -> pd.DataFrame:
    rows = []
    for diameter in [3, 4, 5, 7, 10, 15]:
        for res, mpp in [("20x", mpp_20), ("40x", mpp_40)]:
            measured = measure_binary(raster_circle(diameter, mpp), mpp)
            true_area = np.pi * (diameter / 2.0) ** 2
            true_perim = np.pi * diameter
            rows.append(
                {
                    "shape": "circle",
                    "resolution": res,
                    "true_diameter_um": diameter,
                    "true_area_um2": true_area,
                    "true_perimeter_um": true_perim,
                    "true_circularity": 1.0,
                    "orientation_deg": 0,
                    **measured,
                }
            )
    for orientation in [0, 45, 90]:
        for res, mpp in [("20x", mpp_20), ("40x", mpp_40)]:
            measured = measure_binary(raster_ellipse(12.0, 5.0, mpp, orientation), mpp)
            # Ramanujan ellipse perimeter approximation
            a, b = 6.0, 2.5
            h = ((a - b) ** 2) / ((a + b) ** 2)
            true_perim = np.pi * (a + b) * (1 + 3 * h / (10 + np.sqrt(4 - 3 * h)))
            true_area = np.pi * a * b
            rows.append(
                {
                    "shape": "ellipse",
                    "resolution": res,
                    "true_diameter_um": np.nan,
                    "true_area_um2": true_area,
                    "true_perimeter_um": true_perim,
                    "true_circularity": 4 * np.pi * true_area / (true_perim ** 2),
                    "orientation_deg": orientation,
                    **measured,
                }
            )
    df = pd.DataFrame(rows)
    for name in ["regionprops", "crofton", "contour", "skimage"]:
        df[f"perimeter_error_{name}_pct"] = 100.0 * (df[f"perimeter_{name}_um"] - df["true_perimeter_um"]) / df["true_perimeter_um"]
        df[f"circularity_error_{name}"] = df[f"circularity_{name}"] - df["true_circularity"]
    df["area_error_pct"] = 100.0 * (df["area_um2"] - df["true_area_um2"]) / df["true_area_um2"]
    return df
