"""
Image processing utilities for MALDI ion images.

Provides isoScope-style percentile scaling, canvas-expanding rotation,
colormap application, and PNG export. Also generates intensity bars and
scale bars for the web viewer.

Processing chain (per section):
  crop_to_section → rotate_section → percentile_scale → apply_colormap
    → upscale → save_png

For cross-slide comparison, use compute_shared_clip() on both slides' images
before calling percentile_scale() with the shared clip_value.

All functions operate on numpy arrays. No config loading or imzML I/O.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import rotate as ndimage_rotate


# ---------------------------------------------------------------------------
# Intensity scaling
# ---------------------------------------------------------------------------

def percentile_scale(image, clip_percentile=99, clip_value=None):
    """Apply isoScope-style percentile intensity scaling.

    Replicates isoScope's msi2rgb auto-scaling:
      1. Compute clip threshold (99th percentile of acquired pixels)
      2. Clip intensities to [0, threshold]
      3. Normalize to [0, 1]

    The threshold is max(percentile, min_nonzero) to handle sparse signals
    where the percentile could be zero.

    NaN pixels (non-acquired) remain NaN in the output.

    Parameters
    ----------
    image : np.ndarray
        Float array with NaN for non-acquired pixels, 0.0 for no-signal.
    clip_percentile : float
        Percentile for auto-scaling. Default 99 (matches isoScope).
        Ignored if clip_value is provided.
    clip_value : float or None
        Explicit clip threshold. If provided, overrides percentile
        calculation. Use this for shared scaling across slides.

    Returns
    -------
    normalized : np.ndarray
        Float32 array in [0, 1]. NaN preserved.
    clip_value : float
        The clip threshold used (useful for intensity bar generation
        and for applying the same scaling to other images).
    """
    acquired = ~np.isnan(image)

    if clip_value is None:
        if not acquired.any():
            return np.full_like(image, np.nan, dtype=np.float32), 0.0
        values = image[acquired]
        pctl = float(np.percentile(values, clip_percentile))
        if pctl > 0:
            clip_value = pctl
        else:
            # Sparse signal: <1% of acquired pixels have signal, so the
            # percentile of all pixels is 0. Fall back to 99th percentile
            # of signal pixels to preserve dynamic range.
            nonzero = values[values > 0]
            if len(nonzero) > 0:
                clip_value = float(np.percentile(nonzero, clip_percentile))
            else:
                clip_value = 0.0

    if clip_value <= 0:
        result = np.zeros_like(image, dtype=np.float32)
        result[~acquired] = np.nan
        return result, 0.0

    result = np.clip(image, 0.0, clip_value).astype(np.float32)
    result /= clip_value
    result[~acquired] = np.nan

    return result, clip_value


def compute_shared_clip(images, clip_percentile=99):
    """Compute a shared clip value from multiple images.

    Pools all acquired pixel values from the given images and returns
    the clip threshold. Use this for cross-slide intensity comparison
    (e.g., anterior + posterior of the same experiment sharing one
    intensity bar).

    Parameters
    ----------
    images : list of np.ndarray
        Float arrays with NaN for non-acquired pixels.
    clip_percentile : float
        Percentile for the clip threshold. Default 99.

    Returns
    -------
    float
        Shared clip value. Pass to percentile_scale(clip_value=...).
    """
    all_values = []
    for img in images:
        acquired = ~np.isnan(img)
        if acquired.any():
            all_values.append(img[acquired])

    if not all_values:
        return 0.0

    combined = np.concatenate(all_values)
    pctl = float(np.percentile(combined, clip_percentile))
    if pctl > 0:
        return pctl
    # Sparse signal fallback: percentile of signal pixels only
    nonzero = combined[combined > 0]
    if len(nonzero) > 0:
        return float(np.percentile(nonzero, clip_percentile))
    return 0.0


# ---------------------------------------------------------------------------
# Rotation
# ---------------------------------------------------------------------------

def rotate_section(image, angle_degrees, order=0):
    """Rotate an image clockwise by the given angle.

    Canvas is expanded to fit the rotated image (no cropping).
    NaN pixels are handled via a parallel mask rotation: the mask is
    rotated with the same parameters, and positions where the
    rotated mask < 0.5 are set back to NaN.

    Parameters
    ----------
    image : np.ndarray
        Float array with NaN for background pixels.
    angle_degrees : float
        Clockwise rotation in degrees.
    order : int
        Interpolation order: 0 = nearest neighbor, 1 = bilinear.
        Default 0 (nearest neighbor preserves discrete MALDI pixel
        measurements without creating non-physical averaged values).

    Returns
    -------
    np.ndarray
        Rotated float32 array with NaN for background.
    """
    nan_mask = np.isnan(image)
    data = np.where(nan_mask, 0.0, image).astype(np.float64)
    mask = (~nan_mask).astype(np.float64)

    # scipy.ndimage.rotate rotates counterclockwise; negate for clockwise.
    # reshape=True expands the canvas to fit.
    rotated_data = ndimage_rotate(
        data, -angle_degrees, reshape=True,
        order=order, mode='constant', cval=0.0,
    )
    rotated_mask = ndimage_rotate(
        mask, -angle_degrees, reshape=True,
        order=order, mode='constant', cval=0.0,
    )

    result = rotated_data.astype(np.float32)
    result[rotated_mask < 0.5] = np.nan

    return result


# ---------------------------------------------------------------------------
# Colormap and PNG export
# ---------------------------------------------------------------------------

def apply_colormap(image_normalized, cmap_name='viridis'):
    """Apply a matplotlib colormap to a [0, 1] normalized image.

    Parameters
    ----------
    image_normalized : np.ndarray
        Float array in [0, 1]. NaN = background.
    cmap_name : str
        Matplotlib colormap name. Default 'viridis'.

    Returns
    -------
    np.ndarray
        RGBA uint8 array (H x W x 4). NaN pixels have alpha=0.
    """
    import matplotlib
    cmap = matplotlib.colormaps[cmap_name]

    safe = np.where(np.isnan(image_normalized), 0.0, image_normalized)
    rgba_float = cmap(safe)
    rgba = (rgba_float * 255).astype(np.uint8)

    # Transparent background for NaN pixels
    rgba[np.isnan(image_normalized)] = [0, 0, 0, 0]

    return rgba


def save_png(rgba_array, path):
    """Save an RGBA uint8 array as a PNG file.

    Parameters
    ----------
    rgba_array : np.ndarray
        RGBA uint8 array (H x W x 4).
    path : str or Path
        Output PNG path. Parent directory must exist.
    """
    Image.fromarray(rgba_array, mode='RGBA').save(str(path))


# ---------------------------------------------------------------------------
# Tight crop (remove transparent padding from rotation)
# ---------------------------------------------------------------------------

def tight_crop(rgba_array):
    """Remove fully transparent rows and columns from an RGBA image.

    After rotation, the canvas is expanded to fit the rotated rectangle,
    leaving transparent (alpha=0) padding in the corners. This padding
    varies with rotation angle, so PNG dimensions do not reflect physical
    tissue extent. Tight-cropping removes this padding so that pixel
    dimensions are proportional to physical size.

    Parameters
    ----------
    rgba_array : np.ndarray
        RGBA uint8 array (H x W x 4).

    Returns
    -------
    np.ndarray
        Cropped RGBA uint8 array with no fully transparent border rows/cols.
    """
    alpha = rgba_array[:, :, 3]
    rows = np.any(alpha > 0, axis=1)
    cols = np.any(alpha > 0, axis=0)

    if not rows.any() or not cols.any():
        return rgba_array

    rmin, rmax = np.where(rows)[0][[0, -1]]
    cmin, cmax = np.where(cols)[0][[0, -1]]

    return rgba_array[rmin:rmax + 1, cmin:cmax + 1]


# ---------------------------------------------------------------------------
# Upscaling
# ---------------------------------------------------------------------------

def upscale(rgba_array, factor=3):
    """Upscale an RGBA image by an integer factor using nearest neighbor.

    Nearest neighbor preserves the discrete MALDI pixel structure without
    introducing interpolation artifacts. isoScope used 5-7x upscaling;
    3x is a reasonable default for web display.

    Parameters
    ----------
    rgba_array : np.ndarray
        RGBA uint8 array (H x W x 4).
    factor : int
        Upscale factor. Must be >= 1.

    Returns
    -------
    np.ndarray
        Upscaled RGBA uint8 array (H*factor x W*factor x 4).
    """
    if factor <= 1:
        return rgba_array
    h, w = rgba_array.shape[:2]
    img = Image.fromarray(rgba_array, mode='RGBA')
    img = img.resize((w * factor, h * factor), Image.Resampling.NEAREST)
    return np.array(img)


# ---------------------------------------------------------------------------
# Intensity bar and scale bar
# ---------------------------------------------------------------------------

_FONT_PATHS = [
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
    '/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf',
    '/usr/share/fonts/truetype/freefont/FreeSans.ttf',
]


def _load_font(size):
    """Load a TrueType font, falling back to PIL default."""
    for path in _FONT_PATHS:
        try:
            return ImageFont.truetype(path, size)
        except (OSError, IOError):
            continue
    return ImageFont.load_default()


def make_intensity_bar(clip_value, cmap_name='viridis',
                       bar_height=256, bar_width=30, label_width=70,
                       font_size=16, n_ticks=5):
    """Generate a vertical intensity bar with numeric labels.

    The bar shows the colormap gradient from 0 (bottom) to clip_value
    (top), with evenly spaced tick labels on the right side.

    Parameters
    ----------
    clip_value : float
        Maximum intensity value (top of the bar).
    cmap_name : str
        Matplotlib colormap name.
    bar_height : int
        Gradient height in pixels.
    bar_width : int
        Gradient width in pixels.
    label_width : int
        Extra width for numeric labels.
    font_size : int
        Font size for labels.
    n_ticks : int
        Number of labeled tick marks (including 0 and max).

    Returns
    -------
    np.ndarray
        RGBA uint8 array. Gradient on the left, labels on the right.
    """
    import matplotlib
    cmap = matplotlib.colormaps[cmap_name]

    # Build gradient
    gradient = np.linspace(1.0, 0.0, bar_height).reshape(-1, 1)
    gradient = np.tile(gradient, (1, bar_width))
    rgba_float = cmap(gradient)
    bar_rgba = (rgba_float * 255).astype(np.uint8)

    # Pad top and bottom by half the font size so labels aren't clipped
    pad = font_size // 2 + 2
    total_width = bar_width + label_width
    total_height = bar_height + 2 * pad

    # Black opaque background so labels are visible on any viewer background
    img = Image.new('RGBA', (total_width, total_height), (0, 0, 0, 255))
    img.paste(Image.fromarray(bar_rgba, 'RGBA'), (0, pad))

    # Draw labels
    draw = ImageDraw.Draw(img)
    font = _load_font(font_size)

    for i in range(n_ticks):
        frac = i / (n_ticks - 1)       # 0.0 at top, 1.0 at bottom
        value = clip_value * (1.0 - frac)
        y = pad + int(frac * (bar_height - 1))

        if value >= 100:
            text = f'{value:.0f}'
        elif value >= 10:
            text = f'{value:.1f}'
        elif value >= 1:
            text = f'{value:.2f}'
        else:
            text = f'{value:.3f}'

        draw.text(
            (bar_width + 4, y - font_size // 2),
            text, fill=(255, 255, 255, 255), font=font,
        )

    return np.array(img)


def make_scale_bar(pixel_size_um=20.0, target_mm=5.0, bar_height=4):
    """Generate a horizontal scale bar image.

    Parameters
    ----------
    pixel_size_um : float
        Size of one pixel in micrometers.
    target_mm : float
        Desired scale bar length in millimeters.
    bar_height : int
        Bar thickness in pixels.

    Returns
    -------
    bar : np.ndarray
        RGBA uint8 array. White bar on transparent background.
    width_pixels : int
        Actual bar width in native pixels.
    """
    width_pixels = int(target_mm * 1000.0 / pixel_size_um)

    bar = np.zeros((bar_height, width_pixels, 4), dtype=np.uint8)
    bar[:, :, :3] = 255  # White
    bar[:, :, 3] = 255   # Opaque

    return bar, width_pixels
