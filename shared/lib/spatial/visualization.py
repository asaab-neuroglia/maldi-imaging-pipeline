"""
Spatial visualization utilities for multivariate analysis results.

Provides functions to map per-pixel scores (from PCA, NMF, etc.) and
integer labels (from segmentation) back to 2D spatial images, and to
render publication-ready PNGs with rotation, scaling, and colormap.

These are shared helpers used by future analysis modules (Phase B/C).
"""

import numpy as np

from shared.lib.core.image_utils import (
    percentile_scale,
    rotate_section,
    apply_colormap,
    tight_crop,
    upscale,
    save_png,
)


def scores_to_spatial_image(scores, coordinates, grid_shape):
    """Map a 1D per-pixel score array back to a 2D spatial image.

    Pixels not in the section are set to NaN.

    Parameters
    ----------
    scores : np.ndarray
        1D array (n_pixels,) of score values (e.g., PCA component scores,
        NMF coefficients, metabolite intensities).
    coordinates : np.ndarray
        (n_pixels, 2) int32 array of [row, col] coordinates in the full grid.
        These come from the HDF5 feature matrix {section}/coordinates dataset.
    grid_shape : tuple
        (height, width) of the full acquisition grid.

    Returns
    -------
    np.ndarray
        Float32 array (height, width). NaN for non-section pixels.
    """
    scores = np.asarray(scores, dtype=np.float32)
    image = np.full(grid_shape, np.nan, dtype=np.float32)
    rows = coordinates[:, 0]
    cols = coordinates[:, 1]
    image[rows, cols] = scores
    return image


def render_label_map(labels, coordinates, grid_shape, n_classes):
    """Map integer cluster labels to a color-coded RGBA spatial image.

    Uses a categorical colormap with distinct colors per class.
    Background (non-section) pixels are transparent.

    Parameters
    ----------
    labels : np.ndarray
        1D integer array (n_pixels,) of cluster labels (0-indexed).
    coordinates : np.ndarray
        (n_pixels, 2) int32 array of [row, col] coordinates.
    grid_shape : tuple
        (height, width) of the full acquisition grid.
    n_classes : int
        Number of distinct classes. Used to set up the colormap.

    Returns
    -------
    np.ndarray
        RGBA uint8 array (height, width, 4). Transparent background.
    """
    import matplotlib

    # Use a qualitative colormap for distinct cluster colors
    if n_classes <= 10:
        cmap = matplotlib.colormaps['tab10']
    elif n_classes <= 20:
        cmap = matplotlib.colormaps['tab20']
    else:
        cmap = matplotlib.colormaps['tab20b']

    # Build RGBA image
    rgba = np.zeros((*grid_shape, 4), dtype=np.uint8)
    rows = coordinates[:, 0]
    cols = coordinates[:, 1]

    for k in range(n_classes):
        mask = labels == k
        if not mask.any():
            continue
        color = (np.array(cmap(k / max(n_classes - 1, 1))) * 255).astype(np.uint8)
        rgba[rows[mask], cols[mask]] = color

    return rgba


def render_section_png(image_2d, dataset, section_name, angles_dict,
                       output_path, cmap='viridis', upscale_factor=3):
    """Full pipeline from 2D spatial array to saved PNG.

    Steps: crop to section bbox → rotate by configured angle →
    percentile scale → apply colormap → tight crop → upscale → save.

    Parameters
    ----------
    image_2d : np.ndarray
        Full-grid float32 array (height, width) with NaN for non-section pixels.
        Typically the output of scores_to_spatial_image().
    dataset : ImzMLDataset
        The loaded dataset (for crop_to_section).
    section_name : str
        Age label (e.g., 'P5', 'P60').
    angles_dict : dict
        {age: degrees} rotation angles for this dataset.
    output_path : str or Path
        Where to save the PNG.
    cmap : str
        Matplotlib colormap name.
    upscale_factor : int
        Nearest-neighbor upscale factor.

    Returns
    -------
    float
        The clip value used for percentile scaling.
    """
    from pathlib import Path
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Crop to section bounding box
    cropped = dataset.crop_to_section(image_2d, section_name)

    # Rotate
    angle = angles_dict[section_name]
    rotated = rotate_section(cropped, angle)

    # Percentile scale
    scaled, clip_value = percentile_scale(rotated)

    # Colormap
    rgba = apply_colormap(scaled, cmap_name=cmap)

    # Tight crop, upscale, save
    rgba = tight_crop(rgba)
    rgba = upscale(rgba, factor=upscale_factor)
    save_png(rgba, output_path)

    return clip_value
