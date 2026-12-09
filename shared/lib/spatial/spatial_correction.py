"""
Spatial autocorrelation correction for Wilcoxon marker analysis.

Computes Moran's I per feature and derives a Variance Inflation Factor (VIF)
to correct Wilcoxon z-statistics for spatial autocorrelation. Nearby MALDI
pixels have correlated intensities due to tissue structure, inflating naive
test statistics.

Method:
    1. Build k-NN spatial weights matrix W (row-normalized)
    2. Compute Moran's I per feature via vectorized sparse matmul
    3. Estimate VIF = (1 + I) / (1 - I)  (AR(1) analogue, Dutilleul 1993)
    4. Correct z: z_corrected = z_raw / sqrt(VIF)

References:
    Dutilleul 1993, Biometrics 49:305-314
    Clifford, Richardson & Hemon 1989, Biometrics 45:123-134
    Cassese et al. 2016, Anal. Chem. 88(11):5871-5878
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


def build_spatial_weights(coords, k=8):
    """Build row-normalized k-NN spatial weights matrix.

    Parameters
    ----------
    coords : np.ndarray, shape (n, 2)
        Spatial coordinates [x, y].
    k : int
        Number of nearest neighbors (default 8 for queen contiguity).

    Returns
    -------
    W : scipy.sparse.csr_matrix, shape (n, n)
        Row-normalized spatial weights matrix.
    """
    n = coords.shape[0]
    tree = cKDTree(coords)
    # k+1 because query includes the point itself
    distances, indices = tree.query(coords, k=k + 1)

    # Build sparse matrix (exclude self-neighbor at column 0)
    rows = np.repeat(np.arange(n), k)
    cols = indices[:, 1:].ravel()
    data = np.ones(n * k, dtype=np.float64)

    W = csr_matrix((data, (rows, cols)), shape=(n, n))

    # Row-normalize
    row_sums = np.array(W.sum(axis=1)).flatten()
    row_sums[row_sums == 0] = 1.0
    W = W.multiply(1.0 / row_sums[:, np.newaxis])
    W = csr_matrix(W)

    return W


def compute_morans_i(X, W):
    """Compute Moran's I for all features simultaneously.

    Uses vectorized sparse matrix multiplication:
        I[j] = (Z[:,j]^T @ W @ Z[:,j]) / (Z[:,j]^T @ Z[:,j])
    where Z = X - mean(X, axis=0).

    Parameters
    ----------
    X : np.ndarray, shape (n, p)
        Feature matrix (n pixels, p features).
    W : scipy.sparse.csr_matrix, shape (n, n)
        Row-normalized spatial weights matrix.

    Returns
    -------
    morans_i : np.ndarray, shape (p,)
        Moran's I for each feature. NaN for zero-variance features.
    """
    Z = X - X.mean(axis=0)
    denom = np.sum(Z ** 2, axis=0)  # shape (p,)

    # Sparse matmul: W @ Z has shape (n, p)
    WZ = W.dot(Z)

    # Numerator: sum_i Z[i,j] * (W @ Z)[i,j] for each feature j
    numer = np.sum(Z * WZ, axis=0)  # shape (p,)

    with np.errstate(invalid='ignore', divide='ignore'):
        morans_i = np.where(denom > 0, numer / denom, np.nan)

    return morans_i


def compute_vif(morans_i):
    """Compute Variance Inflation Factor from Moran's I.

    VIF = (1 + I) / (1 - I), clamped: negative I -> 0, VIF capped at 50.

    Parameters
    ----------
    morans_i : np.ndarray, shape (p,)
        Moran's I per feature.

    Returns
    -------
    vif : np.ndarray, shape (p,)
        Variance Inflation Factor per feature. NaN I -> VIF = 1.0.
    """
    I = morans_i.copy()

    # NaN -> VIF = 1.0
    nan_mask = np.isnan(I)
    I[nan_mask] = 0.0

    # Negative I (anti-correlation) -> no inflation
    I = np.maximum(I, 0.0)

    with np.errstate(divide='ignore'):
        vif = (1.0 + I) / (1.0 - I)

    # Cap extreme VIF at 50 (I > 0.96)
    cap_mask = vif > 50.0
    if np.any(cap_mask):
        n_capped = int(np.sum(cap_mask))
        print(f"  WARNING: {n_capped} features with VIF > 50 (Moran's I > 0.96), capped to 50")
    vif = np.minimum(vif, 50.0)

    # Ensure minimum VIF = 1.0
    vif = np.maximum(vif, 1.0)

    return vif


class SpatialCorrection:
    """Compute and cache spatial autocorrelation correction for an AnnData.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData with obsm['spatial'] coordinates and layers['raw'] intensities.
    k : int
        Number of nearest neighbors for spatial weights (default 8).

    Attributes
    ----------
    W : scipy.sparse.csr_matrix
        Row-normalized spatial weights matrix.
    morans_i : np.ndarray
        Moran's I per feature.
    vif : np.ndarray
        Variance Inflation Factor per feature.
    feature_names : np.ndarray
        Feature names from adata.var_names.
    """

    def __init__(self, adata, k=8):
        coords = adata.obsm['spatial']
        X = np.asarray(adata.layers['raw'] if 'raw' in adata.layers else adata.X,
                        dtype=np.float64)

        self.feature_names = np.array(adata.var_names)

        print(f"  Spatial correction: building {k}-NN weights for {coords.shape[0]:,} pixels...")
        self.W = build_spatial_weights(coords, k=k)

        print(f"  Computing Moran's I for {X.shape[1]} features...")
        self.morans_i = compute_morans_i(X, self.W)
        self.vif = compute_vif(self.morans_i)

        # Summary
        valid = self.morans_i[~np.isnan(self.morans_i)]
        n_high = int(np.sum(valid > 0.1))
        print(f"  Moran's I: median={np.median(valid):.3f}, mean={np.mean(valid):.3f}, "
              f"features with I>0.1: {n_high}/{len(valid)}")

    def get_vif(self, feature_name):
        """Look up VIF for a single feature by name.

        Returns 1.0 if feature not found.
        """
        idx = np.where(self.feature_names == feature_name)[0]
        if len(idx) == 0:
            return 1.0
        return self.vif[idx[0]]

    def to_dataframe(self):
        """Return Moran's I and VIF as a DataFrame, sorted by descending I."""
        import pandas as pd
        df = pd.DataFrame({
            'feature': self.feature_names,
            'morans_i': self.morans_i,
            'vif': self.vif,
        })
        return df.sort_values('morans_i', ascending=False).reset_index(drop=True)
