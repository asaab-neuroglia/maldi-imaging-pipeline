"""
SAMI-style normalization functions for metabolomics data.

Implements the normalization pipeline from Clarke et al. 2025:
- TIC (Total Ion Count) normalization: scale each pixel to constant sum
- Log2 transformation with pseudocount: log2(x + 1)

This is the default normalization in SAMI (norm.py) and is recommended for
Leiden clustering analysis. The combination of TIC + log2 ensures:
1. Pixel-to-pixel variation in total signal is removed (TIC)
2. High-abundance features don't dominate (log compression)
3. Zero values become zero after log2(0+1) = 0

For comparison, also provides:
- Pareto scaling (center, divide by sqrt(std)), the standard definition. Not the SCiLS
  default: SCiLS PCA defaults to unit variance, and the SCiLS option named "Pareto"
  divides by the variance (checked against the software and its manual, 2026-11-25)
- Z-score (autoscaling) - center, divide by std
- Range scaling - center, divide by (max-min)

References:
    Clarke et al. (2025) Nature Communications - SAMI paper
    SAMI GitHub: https://github.com/XinBiostats/SAMI/blob/main/sami/norm.py
"""

import numpy as np


def tic_normalize(X, target_sum=1.0):
    """TIC (Total Ion Count) normalization per pixel.

    Scales each pixel (row) so that intensities sum to target_sum.
    This removes variation in total signal intensity across pixels
    while preserving relative feature abundances within each pixel.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features).
    target_sum : float
        Target sum for each pixel. Default 1.0 (normalized to fractions).

    Returns
    -------
    X_norm : np.ndarray
        TIC-normalized matrix (same shape as X).

    Notes
    -----
    This is equivalent to SAMI's SumNorm() function:
        out = c * x / np.nansum(x, axis=1, keepdims=True)

    Pixels with zero total intensity remain as zeros.
    """
    X = np.asarray(X, dtype=np.float64)
    row_sums = np.nansum(X, axis=1, keepdims=True)

    # Avoid division by zero for empty pixels
    row_sums = np.where(row_sums == 0, 1.0, row_sums)

    X_norm = target_sum * X / row_sums
    return X_norm


def log_transform(X, base=2, pseudocount=1):
    """Log transformation with pseudocount.

    Applies log(x + pseudocount) to compress dynamic range.
    Zero values become log(0 + 1) = 0.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features).
    base : int
        Logarithm base. Default 2 (log2).
    pseudocount : float
        Value added before log. Default 1.

    Returns
    -------
    X_log : np.ndarray
        Log-transformed matrix (same shape as X).

    Notes
    -----
    This is equivalent to SAMI's LogTrans2() function:
        out = np.log2(x + 1)  # when base=2
    """
    X = np.asarray(X, dtype=np.float64)

    if base == 2:
        X_log = np.log2(X + pseudocount)
    elif base == 10:
        X_log = np.log10(X + pseudocount)
    elif base == np.e:
        X_log = np.log(X + pseudocount)
    else:
        X_log = np.log(X + pseudocount) / np.log(base)

    return X_log


def sami_normalize(X, target_sum=1.0, log_base=2, pseudocount=1):
    """Full SAMI normalization pipeline: TIC + log2.

    This is the default normalization used in Clarke et al. 2025 for
    Leiden clustering of metabolomics data.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features).
    target_sum : float
        Target sum for TIC normalization. Default 1.0.
    log_base : int
        Logarithm base. Default 2.
    pseudocount : float
        Pseudocount for log transformation. Default 1.

    Returns
    -------
    X_norm : np.ndarray
        Normalized matrix (same shape as X).
    """
    X_tic = tic_normalize(X, target_sum=target_sum)
    X_norm = log_transform(X_tic, base=log_base, pseudocount=pseudocount)
    return X_norm


def normalize_adata(adata, method='pareto', target_sum=1.0, log_base=2,
                    pseudocount=1, inplace=True):
    """Apply normalization to AnnData object.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData with raw intensities in X.
    method : str
        Normalization method: 'sami', 'tic', 'log', 'pareto', 'zscore', 'range'.
        Default is 'pareto' — data is already RMS-normalized at conversion (joint RMS in
    tsf_to_imzml_norm.py; NOT a SCiLS export — corrected 2026-07-31),
        so Pareto scaling is appropriate. The old 'sami' (TIC+log2) default was
        redundant and harmful (double normalization).
    target_sum : float
        Target sum for TIC normalization (used by 'sami' and 'tic').
    log_base : int
        Logarithm base (used by 'sami' and 'log').
    pseudocount : float
        Pseudocount for log (used by 'sami' and 'log').
    inplace : bool
        If True, modifies adata.X in place and stores raw in adata.layers['raw'].
        If False, returns a new AnnData with normalized X.

    Returns
    -------
    adata : anndata.AnnData
        AnnData with normalized X. If inplace=True, returns the same object.
    """
    if not inplace:
        adata = adata.copy()

    # Store raw data in layers
    if 'raw' not in adata.layers:
        adata.layers['raw'] = adata.X.copy()

    X = np.asarray(adata.X, dtype=np.float64)

    if method == 'sami':
        X_norm = sami_normalize(X, target_sum=target_sum, log_base=log_base,
                                pseudocount=pseudocount)
    elif method == 'tic':
        X_norm = tic_normalize(X, target_sum=target_sum)
    elif method == 'log':
        X_norm = log_transform(X, base=log_base, pseudocount=pseudocount)
    elif method == 'pareto':
        X_norm = pareto_scale(X)
    elif method == 'zscore':
        X_norm = zscore_scale(X)
    elif method == 'range':
        X_norm = range_scale(X)
    else:
        raise ValueError(f"Unknown normalization method: {method}")

    adata.X = X_norm.astype(np.float32)

    # Record normalization in uns
    adata.uns['normalization'] = {
        'method': method,
        'target_sum': target_sum if method in ('sami', 'tic') else None,
        'log_base': log_base if method in ('sami', 'log') else None,
        'pseudocount': pseudocount if method in ('sami', 'log') else None,
    }

    return adata


# ---------------------------------------------------------------------------
# Alternative scaling methods (for comparison with existing pipeline)
# ---------------------------------------------------------------------------

def pareto_scale(X):
    """Pareto scaling: center, divide by sqrt(std).

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features).

    Returns
    -------
    X_scaled : np.ndarray
        Pareto-scaled matrix.

    Notes
    -----
    This matches SAMI's ParetoNorm():
        return (x - np.nanmean(x, axis=0)) / np.sqrt(np.nanstd(x, axis=0))
    """
    X = np.asarray(X, dtype=np.float64)
    mean = np.nanmean(X, axis=0)
    std = np.nanstd(X, axis=0)

    # Avoid division by zero
    scale = np.sqrt(std)
    scale[scale == 0] = 1.0

    return (X - mean) / scale


def zscore_scale(X):
    """Z-score (autoscaling): center, divide by std.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features).

    Returns
    -------
    X_scaled : np.ndarray
        Z-score scaled matrix.

    Notes
    -----
    This matches SAMI's AutoNorm():
        return (x - np.nanmean(x, axis=0)) / np.nanstd(x, axis=0)
    """
    X = np.asarray(X, dtype=np.float64)
    mean = np.nanmean(X, axis=0)
    std = np.nanstd(X, axis=0)

    # Avoid division by zero
    std[std == 0] = 1.0

    return (X - mean) / std


def range_scale(X):
    """Range scaling: center, divide by (max - min).

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features).

    Returns
    -------
    X_scaled : np.ndarray
        Range-scaled matrix.

    Notes
    -----
    This matches SAMI's RangeNorm():
        return (x - np.nanmean(x, axis=0)) / (np.nanmax(x, axis=0) - np.nanmin(x, axis=0))
    """
    X = np.asarray(X, dtype=np.float64)
    mean = np.nanmean(X, axis=0)
    range_val = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)

    # Avoid division by zero
    range_val[range_val == 0] = 1.0

    return (X - mean) / range_val


# ---------------------------------------------------------------------------
# Quality filtering (from SAMI utils.py)
# ---------------------------------------------------------------------------

def add_prevalence_abundance(adata):
    """Compute abundance and prevalence metrics for filtering.

    Abundance: fraction of features detected per pixel (row-wise)
    Prevalence: fraction of pixels with signal per feature (column-wise)

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object.

    Returns
    -------
    adata : anndata.AnnData
        Same object with abundance in obs and prevalence in var.

    Notes
    -----
    Matches SAMI's add_preva_abund():
        abundance = np.sum(adata.X != 0, axis=1) / adata.shape[1]
        prevalence = np.sum(adata.X != 0, axis=0) / adata.shape[0]
    """
    X = np.asarray(adata.X)

    # Abundance: for each pixel, fraction of features with signal
    abundance = np.sum(X != 0, axis=1) / adata.shape[1]
    adata.obs['abundance'] = abundance

    # Prevalence: for each feature, fraction of pixels with signal
    prevalence = np.sum(X != 0, axis=0) / adata.shape[0]
    adata.var['prevalence'] = prevalence

    return adata


def filter_adata(adata, min_abundance=0.1, min_prevalence=0.1):
    """Filter pixels and features by abundance and prevalence.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object.
    min_abundance : float
        Minimum abundance threshold (fraction of features per pixel).
    min_prevalence : float
        Minimum prevalence threshold (fraction of pixels per feature).

    Returns
    -------
    adata_filtered : anndata.AnnData
        Filtered AnnData.

    Notes
    -----
    Matches SAMI's adata_filter():
        adata_filter = adata[
            adata.obs['abundance'] >= abundance,
            adata.var['prevalence'] >= prevalence
        ]
    """
    # Ensure metrics are computed
    if 'abundance' not in adata.obs or 'prevalence' not in adata.var:
        adata = add_prevalence_abundance(adata)

    # Filter
    pixel_mask = adata.obs['abundance'] >= min_abundance
    feature_mask = adata.var['prevalence'] >= min_prevalence

    adata_filtered = adata[pixel_mask, feature_mask].copy()

    n_pixels_removed = (~pixel_mask).sum()
    n_features_removed = (~feature_mask).sum()

    print(f"Filtering: removed {n_pixels_removed} pixels (abundance < {min_abundance})")
    print(f"           removed {n_features_removed} features (prevalence < {min_prevalence})")
    print(f"           kept {adata_filtered.shape[0]} pixels x {adata_filtered.shape[1]} features")

    return adata_filtered
