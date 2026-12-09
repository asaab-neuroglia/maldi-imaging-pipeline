"""
Ion image extraction from imzML datasets.

Provides single-target and multi-target (vectorized) extraction of 2D ion
images from pyimzML data. Uses np.searchsorted for efficient peak matching
within ppm tolerance windows.

Signal method: MAX (highest peak in window per pixel), matching isoScope
option==1 and extraction_config.yaml signal_method.

Mass accuracy: each extraction also returns the PPM error of the selected
peak relative to the target m/z, enabling isoScope-style quality scoring
(centering, narrowness) downstream.

Pixel convention (intensity images):
  - NaN  = non-acquired (no spectrum at this pixel)
  - 0.0  = acquired but no peaks found in the m/z window
  - >0.0 = MAX intensity of peaks within the ppm window

Pixel convention (PPM error images):
  - NaN  = non-acquired OR no peaks found in the window
  - float = (observed_mz - target_mz) / target_mz × 1e6
             Positive = observed is heavier than target.

All functions work with ImzMLDataset from imzml_reader.py.
"""

import numpy as np

from .mz_utils import ppm_window


def extract_ion_image(dataset, target_mz, tolerance_ppm=10.0):
    """Extract a single ion image from an imzML dataset.

    Iterates through all spectra, finds the MAX intensity peak within the
    ppm window around target_mz, and places it in a 2D grid.

    Parameters
    ----------
    dataset : ImzMLDataset
        Loaded dataset (from imzml_reader.py).
    target_mz : float
        Target m/z value (already adduct-shifted).
    tolerance_ppm : float
        Symmetric ppm tolerance for peak matching. Default 10.
        Empirically determined optimal value (10 ppm loses <2% signal
        vs 12 ppm, while 8 ppm loses 20-40% on some metabolites).

    Returns
    -------
    image : np.ndarray
        Float32 array (height x width). NaN for non-acquired pixels,
        0.0 for acquired pixels with no signal in the window.
    ppm_error : np.ndarray
        Float32 array (height x width). PPM error of the MAX-intensity
        peak. NaN for non-acquired and no-signal pixels.
    """
    mz_low, mz_high = ppm_window(target_mz, tolerance_ppm)
    shape = (dataset.height, dataset.width)
    image = np.full(shape, np.nan, dtype=np.float32)
    ppm_error = np.full(shape, np.nan, dtype=np.float32)

    parser = dataset.parser
    xs = dataset.xs
    ys = dataset.ys

    for i in range(dataset.n_pixels):
        try:
            mzs, intensities = parser.getspectrum(i)
        except Exception as e:
            # Corrupted spectrum or I/O error - leave as NaN and continue
            print(f"Warning: Failed to read spectrum {i}: {type(e).__name__}: {e}")
            continue

        lo = np.searchsorted(mzs, mz_low, side='left')
        hi = np.searchsorted(mzs, mz_high, side='right')

        r, c = ys[i] - 1, xs[i] - 1

        if lo < hi:
            window_ints = intensities[lo:hi]
            max_idx = window_ints.argmax()
            image[r, c] = window_ints[max_idx]
            observed_mz = mzs[lo + max_idx]
            ppm_error[r, c] = (observed_mz - target_mz) / target_mz * 1e6
        else:
            image[r, c] = 0.0

    return image, ppm_error


def extract_ion_images(dataset, target_mzs, tolerance_ppm=10.0,
                       progress_interval=50000):
    """Extract multiple ion images in a single pass through the data.

    Uses vectorized np.searchsorted to match all target m/z windows
    simultaneously per spectrum. This is much faster than calling
    extract_ion_image() in a loop: one pass through pyimzML data serves
    all targets.

    Also returns per-pixel PPM error arrays for mass accuracy assessment.

    Memory usage: 2 × n_targets × height × width × 4 bytes (float32).
    For dataset_a (2146 × 771) with 200 targets: ~2.6 GB.

    Parameters
    ----------
    dataset : ImzMLDataset
        Loaded dataset.
    target_mzs : array-like of float
        Target m/z values (already adduct-shifted). Order is preserved
        in the output array's first axis.
    tolerance_ppm : float
        Symmetric ppm tolerance. Default 10.
        Empirically determined optimal value.
    progress_interval : int
        Print progress every N spectra. Set to 0 to disable.

    Returns
    -------
    images : np.ndarray
        Float32 array (n_targets × height × width). NaN for non-acquired
        pixels, 0.0 for acquired pixels with no signal.
    ppm_errors : np.ndarray
        Float32 array (n_targets × height × width). PPM error of the
        MAX-intensity peak. NaN for non-acquired and no-signal pixels.
    """
    target_mzs = np.asarray(target_mzs, dtype=np.float64)
    n_targets = len(target_mzs)

    # Pre-compute all ppm windows
    lows = target_mzs * (1.0 - tolerance_ppm * 1e-6)
    highs = target_mzs * (1.0 + tolerance_ppm * 1e-6)

    # Allocate output
    shape = (n_targets, dataset.height, dataset.width)
    images = np.full(shape, np.nan, dtype=np.float32)
    ppm_errors = np.full(shape, np.nan, dtype=np.float32)

    parser = dataset.parser
    xs = dataset.xs
    ys = dataset.ys

    for i in range(dataset.n_pixels):
        try:
            mzs, intensities = parser.getspectrum(i)
        except Exception as e:
            # Corrupted spectrum or I/O error - leave as NaN and continue
            print(f"Warning: Failed to read spectrum {i}: {type(e).__name__}: {e}")
            continue

        row = ys[i] - 1
        col = xs[i] - 1

        if len(mzs) == 0:
            images[:, row, col] = 0.0
            continue

        # Vectorized binary search: find window boundaries for all targets
        left_idx = np.searchsorted(mzs, lows, side='left')
        right_idx = np.searchsorted(mzs, highs, side='right')

        # Identify which targets have at least one peak in their window
        has_peak = right_idx > left_idx

        # Set all acquired pixels to 0.0, then overwrite hits
        images[:, row, col] = 0.0
        for j in np.where(has_peak)[0]:
            lo = left_idx[j]
            hi = right_idx[j]
            window_ints = intensities[lo:hi]
            max_idx = window_ints.argmax()
            images[j, row, col] = window_ints[max_idx]
            observed_mz = mzs[lo + max_idx]
            ppm_errors[j, row, col] = \
                (observed_mz - target_mzs[j]) / target_mzs[j] * 1e6

        if progress_interval and (i + 1) % progress_interval == 0:
            print(f"  {i + 1:,}/{dataset.n_pixels:,} spectra processed")

    if progress_interval:
        print(f"  {dataset.n_pixels:,}/{dataset.n_pixels:,} spectra — done")

    return images, ppm_errors
