"""
GPU-accelerated ion image extraction from imzML datasets.

Uses CuPy for batch-vectorized peak matching, eliminating Python loops.
Falls back to optimized NumPy if GPU is unavailable.

Strategy:
1. Pre-load spectra in batches (configurable size, default 50K)
2. Pad to uniform length within batch (variable-length → fixed arrays)
3. GPU vectorized searchsorted + masked max-finding
4. Accumulate results to output arrays

Memory: ~3 GB GPU memory per 50K spectra batch (assuming ~5K peaks/spectrum).
RTX 5090 (32 GB) can handle larger batches if needed.
"""

import time
from typing import Tuple

import numpy as np

# GPU imports - try CuPy, fall back to NumPy
try:
    import cupy as cp
    HAS_GPU = True
except ImportError:
    cp = None
    HAS_GPU = False


def extract_ion_images_gpu(
    dataset,
    target_mzs: np.ndarray,
    tolerance_ppm: float = 10.0,
    batch_size: int = 50000,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract multiple ion images using GPU-accelerated batch processing.

    Parameters
    ----------
    dataset : ImzMLDataset
        Loaded dataset (from imzml_reader.py).
    target_mzs : array-like of float
        Target m/z values (already adduct-shifted).
    tolerance_ppm : float
        Symmetric ppm tolerance. Default 10.
    batch_size : int
        Number of spectra to process per GPU batch. Default 50000.
    verbose : bool
        Print progress messages. Default True.

    Returns
    -------
    images : np.ndarray
        Float32 array (n_targets × height × width). NaN for non-acquired
        pixels, 0.0 for acquired pixels with no signal.
    ppm_errors : np.ndarray
        Float32 array (n_targets × height × width). PPM error of the
        MAX-intensity peak. NaN for non-acquired and no-signal pixels.
    """
    if HAS_GPU:
        return _extract_gpu(dataset, target_mzs, tolerance_ppm, batch_size, verbose)
    else:
        if verbose:
            print("GPU not available, using optimized CPU extraction")
        return _extract_cpu_vectorized(dataset, target_mzs, tolerance_ppm, batch_size, verbose)


def _extract_gpu(
    dataset,
    target_mzs: np.ndarray,
    tolerance_ppm: float,
    batch_size: int,
    verbose: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """GPU implementation using CuPy."""
    target_mzs = np.asarray(target_mzs, dtype=np.float64)
    n_targets = len(target_mzs)
    n_pixels = dataset.n_pixels

    # Pre-compute ppm windows on GPU
    target_mzs_gpu = cp.asarray(target_mzs)
    lows_gpu = target_mzs_gpu * (1.0 - tolerance_ppm * 1e-6)
    highs_gpu = target_mzs_gpu * (1.0 + tolerance_ppm * 1e-6)

    # Allocate output arrays (CPU - will accumulate results here)
    shape = (n_targets, dataset.height, dataset.width)
    images = np.full(shape, np.nan, dtype=np.float32)
    ppm_errors = np.full(shape, np.nan, dtype=np.float32)

    # Get coordinate arrays
    xs = dataset.xs
    ys = dataset.ys
    parser = dataset.parser

    # Process in batches
    n_batches = (n_pixels + batch_size - 1) // batch_size
    total_time = 0.0

    if verbose:
        print(f"GPU extraction: {n_pixels:,} spectra, {n_targets} targets, {n_batches} batches")

    for batch_idx in range(n_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, n_pixels)
        batch_n = batch_end - batch_start

        t0 = time.perf_counter()

        # --- Phase 1: Load spectra from disk (CPU-bound, unavoidable) ---
        batch_mzs = []
        batch_ints = []
        batch_lengths = []

        for i in range(batch_start, batch_end):
            try:
                mzs, intensities = parser.getspectrum(i)
                if np.any(np.isnan(mzs)) or np.any(np.isnan(intensities)):
                    mzs = np.array([], dtype=np.float64)
                    intensities = np.array([], dtype=np.float32)
            except Exception:
                mzs = np.array([], dtype=np.float64)
                intensities = np.array([], dtype=np.float32)
            batch_mzs.append(mzs)
            batch_ints.append(intensities)
            batch_lengths.append(len(mzs))

        t_load = time.perf_counter() - t0

        # --- Phase 2: Pad and transfer to GPU ---
        t1 = time.perf_counter()

        max_len = max(batch_lengths) if batch_lengths else 0
        if max_len == 0:
            # All empty spectra in this batch
            for i in range(batch_start, batch_end):
                r, c = ys[i] - 1, xs[i] - 1
                images[:, r, c] = 0.0
            continue

        # Create padded arrays (pad with inf for mz so searchsorted works correctly)
        mzs_padded = np.full((batch_n, max_len), np.inf, dtype=np.float64)
        ints_padded = np.zeros((batch_n, max_len), dtype=np.float32)

        for j, (mzs, ints) in enumerate(zip(batch_mzs, batch_ints)):
            if len(mzs) > 0:
                mzs_padded[j, :len(mzs)] = mzs
                ints_padded[j, :len(ints)] = ints

        # Transfer to GPU
        mzs_gpu = cp.asarray(mzs_padded)
        ints_gpu = cp.asarray(ints_padded)
        lengths_gpu = cp.asarray(batch_lengths, dtype=cp.int32)

        t_transfer = time.perf_counter() - t1

        # --- Phase 3: GPU vectorized extraction ---
        t2 = time.perf_counter()

        # Vectorized searchsorted: (batch_n, n_targets)
        # For each spectrum and each target, find window boundaries
        # CuPy searchsorted works on 1D arrays, so we need to loop over spectra
        # But we can vectorize over targets for each spectrum

        # Actually, let's use a different approach: broadcast and compare
        # This avoids the searchsorted limitation

        # Shape: (batch_n, max_len, 1) vs (1, 1, n_targets)
        mzs_expanded = mzs_gpu[:, :, cp.newaxis]  # (batch_n, max_len, 1)
        lows_expanded = lows_gpu[cp.newaxis, cp.newaxis, :]  # (1, 1, n_targets)
        highs_expanded = highs_gpu[cp.newaxis, cp.newaxis, :]  # (1, 1, n_targets)

        # Boolean mask: which (spectrum, peak, target) combinations are in-window
        # Shape: (batch_n, max_len, n_targets)
        in_window = (mzs_expanded >= lows_expanded) & (mzs_expanded <= highs_expanded)

        # Mask intensities outside window with -inf for max finding
        ints_expanded = ints_gpu[:, :, cp.newaxis]  # (batch_n, max_len, 1)
        ints_masked = cp.where(in_window, ints_expanded, -cp.inf)

        # Find max intensity per (spectrum, target)
        # Shape: (batch_n, n_targets)
        max_ints = cp.max(ints_masked, axis=1)
        max_indices = cp.argmax(ints_masked, axis=1)

        # Get the m/z values at max positions for PPM error calculation
        # Shape: (batch_n, n_targets)
        batch_indices = cp.arange(batch_n)[:, cp.newaxis]
        observed_mzs = mzs_gpu[batch_indices, max_indices]

        # Calculate PPM errors
        ppm_errs = (observed_mzs - target_mzs_gpu[cp.newaxis, :]) / target_mzs_gpu[cp.newaxis, :] * 1e6

        # Handle no-signal cases (max_ints == -inf means no peaks in window)
        no_signal = max_ints == -cp.inf
        max_ints = cp.where(no_signal, 0.0, max_ints)
        ppm_errs = cp.where(no_signal, cp.nan, ppm_errs)

        # Transfer results back to CPU
        max_ints_cpu = cp.asnumpy(max_ints)
        ppm_errs_cpu = cp.asnumpy(ppm_errs)

        t_compute = time.perf_counter() - t2

        # --- Phase 4: Write to output arrays ---
        t3 = time.perf_counter()

        for j in range(batch_n):
            i = batch_start + j
            r, c = ys[i] - 1, xs[i] - 1
            images[:, r, c] = max_ints_cpu[j, :]
            ppm_errors[:, r, c] = ppm_errs_cpu[j, :]

        t_write = time.perf_counter() - t3
        batch_time = time.perf_counter() - t0
        total_time += batch_time

        if verbose:
            spectra_per_sec = batch_n / batch_time
            print(f"  Batch {batch_idx + 1}/{n_batches}: {batch_n:,} spectra in {batch_time:.1f}s "
                  f"({spectra_per_sec:,.0f}/s) [load:{t_load:.1f}s, xfer:{t_transfer:.1f}s, "
                  f"GPU:{t_compute:.1f}s, write:{t_write:.1f}s]")

        # Free GPU memory
        del mzs_gpu, ints_gpu, lengths_gpu, mzs_expanded, ints_expanded
        del in_window, ints_masked, max_ints, max_indices, observed_mzs, ppm_errs
        cp.get_default_memory_pool().free_all_blocks()

    if verbose:
        print(f"Total extraction time: {total_time:.1f}s ({n_pixels / total_time:,.0f} spectra/s)")

    return images, ppm_errors


def _extract_cpu_vectorized(
    dataset,
    target_mzs: np.ndarray,
    tolerance_ppm: float,
    batch_size: int,
    verbose: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Optimized CPU implementation using NumPy vectorization.

    Same algorithm as GPU but using NumPy. Useful for comparison and fallback.
    """
    target_mzs = np.asarray(target_mzs, dtype=np.float64)
    n_targets = len(target_mzs)
    n_pixels = dataset.n_pixels

    # Pre-compute ppm windows
    lows = target_mzs * (1.0 - tolerance_ppm * 1e-6)
    highs = target_mzs * (1.0 + tolerance_ppm * 1e-6)

    # Allocate output arrays
    shape = (n_targets, dataset.height, dataset.width)
    images = np.full(shape, np.nan, dtype=np.float32)
    ppm_errors = np.full(shape, np.nan, dtype=np.float32)

    xs = dataset.xs
    ys = dataset.ys
    parser = dataset.parser

    n_batches = (n_pixels + batch_size - 1) // batch_size
    total_time = 0.0

    if verbose:
        print(f"CPU extraction: {n_pixels:,} spectra, {n_targets} targets, {n_batches} batches")

    for batch_idx in range(n_batches):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, n_pixels)
        batch_n = batch_end - batch_start

        t0 = time.perf_counter()

        # Load spectra
        batch_mzs = []
        batch_ints = []

        for i in range(batch_start, batch_end):
            try:
                mzs, intensities = parser.getspectrum(i)
                if np.any(np.isnan(mzs)) or np.any(np.isnan(intensities)):
                    mzs = np.array([], dtype=np.float64)
                    intensities = np.array([], dtype=np.float32)
            except Exception:
                mzs = np.array([], dtype=np.float64)
                intensities = np.array([], dtype=np.float32)
            batch_mzs.append(mzs)
            batch_ints.append(intensities)

        # Pad arrays
        max_len = max(len(m) for m in batch_mzs) if batch_mzs else 0
        if max_len == 0:
            for i in range(batch_start, batch_end):
                r, c = ys[i] - 1, xs[i] - 1
                images[:, r, c] = 0.0
            continue

        mzs_padded = np.full((batch_n, max_len), np.inf, dtype=np.float64)
        ints_padded = np.zeros((batch_n, max_len), dtype=np.float32)

        for j, (mzs, ints) in enumerate(zip(batch_mzs, batch_ints)):
            if len(mzs) > 0:
                mzs_padded[j, :len(mzs)] = mzs
                ints_padded[j, :len(ints)] = ints

        # Vectorized extraction (same logic as GPU)
        mzs_expanded = mzs_padded[:, :, np.newaxis]
        in_window = (mzs_expanded >= lows[np.newaxis, np.newaxis, :]) & \
                    (mzs_expanded <= highs[np.newaxis, np.newaxis, :])

        ints_expanded = ints_padded[:, :, np.newaxis]
        ints_masked = np.where(in_window, ints_expanded, -np.inf)

        max_ints = np.max(ints_masked, axis=1)
        max_indices = np.argmax(ints_masked, axis=1)

        batch_indices = np.arange(batch_n)[:, np.newaxis]
        observed_mzs = mzs_padded[batch_indices, max_indices]

        ppm_errs = (observed_mzs - target_mzs[np.newaxis, :]) / target_mzs[np.newaxis, :] * 1e6

        no_signal = max_ints == -np.inf
        max_ints = np.where(no_signal, 0.0, max_ints)
        ppm_errs = np.where(no_signal, np.nan, ppm_errs)

        # Write to output
        for j in range(batch_n):
            i = batch_start + j
            r, c = ys[i] - 1, xs[i] - 1
            images[:, r, c] = max_ints[j, :]
            ppm_errors[:, r, c] = ppm_errs[j, :]

        batch_time = time.perf_counter() - t0
        total_time += batch_time

        if verbose and (batch_idx + 1) % 5 == 0:
            spectra_per_sec = batch_n / batch_time
            print(f"  Batch {batch_idx + 1}/{n_batches}: {batch_n:,} spectra in {batch_time:.1f}s "
                  f"({spectra_per_sec:,.0f}/s)")

    if verbose:
        print(f"Total extraction time: {total_time:.1f}s ({n_pixels / total_time:,.0f} spectra/s)")

    return images, ppm_errors
