"""Human-readable names for nuclear measurements.

Programmatic column names stay unchanged in tables and arrays. Display names
are used in figures, the napari inspector, and notebook tables.
"""

from __future__ import annotations

FEATURE_DISPLAY_NAMES = {
    "area_um2": "Nuclear area (µm²)",
    "equivalent_diameter_um": "Equivalent diameter (µm)",
    "perimeter_um": "Perimeter (µm)",
    "major_axis_um": "Major axis length (µm)",
    "minor_axis_um": "Minor axis length (µm)",
    "convex_area": "Convex area (pixels)",
    "orientation": "Orientation (radians)",
    "red_mean": "Mean red intensity",
    "green_mean": "Mean green intensity",
    "blue_mean": "Mean blue intensity",
    "circularity": "Circularity",
    "eccentricity": "Eccentricity",
    "aspect_ratio": "Aspect ratio",
    "solidity": "Solidity",
    "extent": "Extent",
    "hematoxylin_od_mean": "Mean hematoxylin OD",
    "hematoxylin_od_std": "Hematoxylin OD SD",
    "eosin_od_mean": "Mean eosin OD",
    "grayscale_mean": "Mean grayscale intensity",
    "grayscale_std": "Grayscale intensity SD",
    "haralick_contrast": "Contrast",
    "haralick_entropy": "Entropy",
    "haralick_correlation": "Correlation",
    "haralick_angular_second_moment": "Angular second moment (ASM)",
    "haralick_inverse_difference_moment": "Inverse difference moment (IDM)",
    "haralick_sum_of_squares_variance": "Sum of squares variance",
    "haralick_sum_average": "Sum average",
    "haralick_sum_variance": "Sum variance",
    "haralick_sum_entropy": "Sum entropy",
    "haralick_difference_variance": "Difference variance",
    "haralick_difference_entropy": "Difference entropy",
    "haralick_imc1": "Information measure of correlation 1",
    "haralick_imc2": "Information measure of correlation 2",
    "haralick_total_pairs": "Valid texture pixel pairs",
    "haralick_min_direction_pairs": "Minimum directional pixel pairs",
    "haralick_n_pixels": "Nuclear pixel count",
    "haralick_valid": "Haralick valid",
    "haralick_low_support": "Low texture support",
    "touches_boundary": "Touches ROI boundary",
    "centroid_x": "X coordinate (pixels)",
    "centroid_y": "Y coordinate (pixels)",
    "centroid_x_um": "X coordinate (µm)",
    "centroid_y_um": "Y coordinate (µm)",
    "roi_id": "ROI",
    "object_id": "Object ID",
    "label": "Segmentation label",
    "leiden_A": "Experiment A cluster",
    "leiden_B": "Experiment B cluster",
    "leiden_C": "Experiment C cluster",
    "neighborhood_stability": "Neighborhood stability",
    "membership_retention": "Cluster membership retention",
    "pca_neighborhood_purity": "PCA neighborhood purity",
    "umap_neighborhood_purity": "UMAP neighborhood purity",
    "neighborhood_jaccard": "PCA versus UMAP neighborhood Jaccard",
    "pca_neighbors_retained_in_umap": "PCA neighbors retained in UMAP",
    "silhouette_pca": "PCA silhouette coefficient",
    "silhouette_umap": "UMAP silhouette coefficient",
    "pca_neighbor_fraction_c0": "Fraction of PCA neighbors in Cluster 0",
    "pca_neighbor_fraction_c1": "Fraction of PCA neighbors in Cluster 1",
    "pca_neighbor_fraction_c3": "Fraction of PCA neighbors in Cluster 3",
}

FEATURE_UNITS = {
    "area_um2": "µm²",
    "equivalent_diameter_um": "µm",
    "perimeter_um": "µm",
    "centroid_x": "pixels",
    "centroid_y": "pixels",
    "centroid_x_um": "µm",
    "centroid_y_um": "µm",
}

FEATURE_GROUPS = {
    "Nuclear morphology": [
        "area_um2",
        "equivalent_diameter_um",
        "perimeter_um",
        "circularity",
        "eccentricity",
        "aspect_ratio",
        "solidity",
        "extent",
    ],
    "Staining and intensity": [
        "hematoxylin_od_mean",
        "hematoxylin_od_std",
        "eosin_od_mean",
        "grayscale_mean",
        "grayscale_std",
    ],
    "Haralick texture": [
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
    "Clustering stability": [
        "neighborhood_stability",
        "membership_retention",
    ],
    "Quality control": [
        "haralick_total_pairs",
        "haralick_n_pixels",
        "touches_boundary",
        "haralick_low_support",
    ],
}

RATIO_SCALE_FEATURES = {
    "area_um2",
    "equivalent_diameter_um",
    "perimeter_um",
    "aspect_ratio",
    "hematoxylin_od_mean",
    "hematoxylin_od_std",
    "eosin_od_mean",
    "grayscale_mean",
    "grayscale_std",
    "haralick_contrast",
    "haralick_entropy",
    "haralick_angular_second_moment",
    "haralick_inverse_difference_moment",
    "haralick_sum_of_squares_variance",
    "haralick_sum_average",
    "haralick_sum_variance",
    "haralick_sum_entropy",
    "haralick_difference_variance",
    "haralick_difference_entropy",
    "haralick_total_pairs",
    "haralick_n_pixels",
}

BOUNDED_01_FEATURES = {
    "eccentricity",
    "circularity",
    "solidity",
    "extent",
    "neighborhood_stability",
    "membership_retention",
    "pca_neighborhood_purity",
    "umap_neighborhood_purity",
    "neighborhood_jaccard",
    "pca_neighbors_retained_in_umap",
    "pca_neighbor_fraction_c0",
    "pca_neighbor_fraction_c1",
    "pca_neighbor_fraction_c3",
}


def display_name(column: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(column, column.replace("_", " "))


def display_names(columns: list[str]) -> list[str]:
    return [display_name(column) for column in columns]


def grouped_features(available: list[str] | None = None) -> list[tuple[str, list[str]]]:
    groups = []
    for group, names in FEATURE_GROUPS.items():
        selected = names if available is None else [name for name in names if name in available]
        if selected:
            groups.append((group, selected))
    return groups


def ordered_grouped_features(available: list[str]) -> list[str]:
    ordered = []
    for _, names in grouped_features(available):
        ordered.extend(names)
    extras = [name for name in available if name not in ordered]
    return ordered + extras
