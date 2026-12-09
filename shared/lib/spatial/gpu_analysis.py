"""
GPU-accelerated spatial analysis for MALDI feature matrices.

Provides dimensionality reduction (PCA, NMF) and clustering (K-means, HDBSCAN)
using cuML when available, with automatic fallback to scikit-learn on CPU.

Run through the command-line runner, from the repository root:
    python shared/lib/spatial/analysis_runner.py \\
        --dataset dataset_a --analysis pca

All functions accept and return numpy arrays, with GPU arrays used only
internally when cuML is available.
"""

import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from shared.lib.core.feature_matrix_guard import check_feature_matrix

# ---------------------------------------------------------------------------
# GPU detection and array module selection
# ---------------------------------------------------------------------------

# CuPy for array operations
_CUPY_AVAILABLE = False
cp = None
try:
    import cupy as cp
    _CUPY_AVAILABLE = True
except ImportError:
    pass

# cuML components - import each separately so one failure doesn't break all
cuPCA = None
cuKMeans = None
cuHDBSCAN = None

try:
    from cuml.decomposition import PCA as cuPCA
except ImportError:
    pass

try:
    from cuml.cluster import KMeans as cuKMeans
except ImportError:
    pass

try:
    from cuml.cluster import HDBSCAN as cuHDBSCAN
except ImportError:
    pass

# CPU fallbacks (always available)
from sklearn.decomposition import PCA as skPCA
from sklearn.decomposition import NMF as skNMF
from sklearn.cluster import KMeans as skKMeans

skHDBSCAN = None
try:
    from sklearn.cluster import HDBSCAN as skHDBSCAN
except ImportError:
    try:
        from hdbscan import HDBSCAN as skHDBSCAN
    except ImportError:
        pass


def gpu_available():
    """Check if GPU acceleration is available (CuPy + at least one cuML algorithm)."""
    return _CUPY_AVAILABLE and (cuPCA is not None or cuKMeans is not None)


def _get_array_module():
    """Return (cupy, True) if CuPy available, else (numpy, False)."""
    if _CUPY_AVAILABLE:
        return cp, True
    return np, False


# ---------------------------------------------------------------------------
# Feature matrix loading
# ---------------------------------------------------------------------------

def load_feature_matrix(h5_path, sections=None):
    """Load feature matrix from HDF5 into memory.

    Parameters
    ----------
    h5_path : str or Path
        Path to feature matrix HDF5 (e.g., dataset_a_feature_matrix.h5).
    sections : list of str or None
        Which sections to load. If None, loads all available.

    Returns
    -------
    dict
        {
            'intensities': {section: np.ndarray (n_pixels, n_features)},
            'coordinates': {section: np.ndarray (n_pixels, 2)},
            'feature_names': list of str,
            'metabolite_names': list of str,
            'mz': np.ndarray (n_features,),
            'grid_shape': (height, width),
            'section_names': list of str (loaded sections),
            'attrs': dict (root HDF5 attributes),
        }
    """
    h5_path = Path(h5_path)
    check_feature_matrix(h5_path)   # refuse stale-list matrices (2026-10-29)

    with h5py.File(h5_path, 'r') as f:
        attrs = dict(f.attrs)
        available_sections = list(attrs['section_names'])
        grid_shape = tuple(attrs['grid_shape'])

        if sections is None:
            sections = available_sections
        else:
            # Validate requested sections
            for s in sections:
                if s not in available_sections:
                    raise ValueError(
                        f"Section '{s}' not in file. Available: {available_sections}"
                    )

        # Load feature metadata
        feature_names = [x.decode() if isinstance(x, bytes) else x
                         for x in f['features/names'][:]]
        metabolite_names = [x.decode() if isinstance(x, bytes) else x
                            for x in f['features/metabolite_names'][:]]
        mz = f['features/mz'][:]

        # Load section data
        intensities = {}
        coordinates = {}
        for section in sections:
            intensities[section] = f[f'{section}/intensities'][:]
            coordinates[section] = f[f'{section}/coordinates'][:]

    return {
        'intensities': intensities,
        'coordinates': coordinates,
        'feature_names': feature_names,
        'metabolite_names': metabolite_names,
        'mz': mz,
        'grid_shape': grid_shape,
        'section_names': sections,
        'attrs': attrs,
    }


def load_multi_dataset(dataset_list, sections=None, feature_matrix_dir=None,
                      verify_alignment=False, filter_matrix_contaminated=False,
                      contamination_csv=None):
    """Load and concatenate multiple datasets for joint analysis.

    Designed for joint anterior+posterior PCA to analyze age progression and
    regional identity in shared PCA space.

    Parameters
    ----------
    dataset_list : list of str
        Dataset names (e.g., ['dataset_a', 'dataset_b']).
    sections : list of str or None
        Which sections to include from each dataset. None = all available.
        Applied to ALL datasets (must exist in all).
    feature_matrix_dir : Path or None
        Directory containing feature matrices. If None, uses default.
    verify_alignment : bool
        If True, require identical features across datasets (raises error if mismatch).
        If False (default), automatically use shared features only.
    filter_matrix_contaminated : bool
        If True, filter out features flagged as matrix-contaminated in ANY dataset.
        Uses is_matrix_contaminated flags from feature matrices. Default: False.
    contamination_csv : str or Path or None
        Path to contamination classification CSV.
        When provided, features classified as contaminated/matrix_dominated/
        pure_contaminant/suspect_contaminant are pruned. Overrides HDF5
        is_matrix_contaminated flags. Default: None (uses HDF5 flags).

    Returns
    -------
    dict
        {
            'intensities': np.ndarray (total_pixels, n_features),
            'coordinates': np.ndarray (total_pixels, 2),
            'dataset_indices': np.ndarray (total_pixels,) int32 - which dataset,
            'section_indices': np.ndarray (total_pixels,) int32 - which section,
            'dataset_names': list of str,
            'section_names': list of str (unique sections across all datasets),
            'dataset_section_labels': list of str - e.g. ['dataset_a_P5', 'dataset_a_P10', ...],
            'dataset_section_offsets': dict {label: (start, end)},
            'feature_names': list of str (verified identical across datasets),
            'metabolite_names': list of str (verified identical),
            'mz': np.ndarray (verified identical),
            'grid_shape': tuple (from first dataset),
            'attrs': dict (merged attributes),
        }

    Raises
    ------
    ValueError
        If features don't align across datasets (when verify_alignment=True).
    FileNotFoundError
        If any feature matrix file is missing.
    """
    if feature_matrix_dir is None:
        feature_matrix_dir = Path(__file__).parents[3] / 'shared' / 'outputs' / 'feature_matrices'
    else:
        feature_matrix_dir = Path(feature_matrix_dir)

    if len(dataset_list) < 2:
        raise ValueError(f"load_multi_dataset requires at least 2 datasets, got {len(dataset_list)}")

    # Load all datasets
    all_data = {}
    for dataset in dataset_list:
        h5_path = feature_matrix_dir / f'{dataset}_feature_matrix.h5'
        if not h5_path.exists():
            raise FileNotFoundError(f"Feature matrix not found: {h5_path}")
        all_data[dataset] = load_feature_matrix(h5_path, sections=sections)

    # Issue #4 fix: Validate that requested sections exist in ALL datasets
    if sections is not None:
        for dataset in dataset_list:
            available_sections = set(all_data[dataset]['section_names'])
            requested_sections = set(sections)
            missing = requested_sections - available_sections
            if missing:
                raise ValueError(
                    f"Requested sections not found in {dataset}: {sorted(missing)}\n"
                    f"Available sections: {sorted(available_sections)}"
                )

    # Verify feature alignment if requested
    if verify_alignment:
        reference = dataset_list[0]
        ref_features = set(all_data[reference]['feature_names'])
        ref_mz = all_data[reference]['mz']

        for dataset in dataset_list[1:]:
            curr_features = set(all_data[dataset]['feature_names'])
            curr_mz = all_data[dataset]['mz']

            if ref_features != curr_features:
                missing_in_curr = ref_features - curr_features
                missing_in_ref = curr_features - ref_features
                raise ValueError(
                    f"Feature mismatch between {reference} and {dataset}.\n"
                    f"  In {reference} but not {dataset}: {len(missing_in_curr)} features\n"
                    f"  In {dataset} but not {reference}: {len(missing_in_ref)} features\n"
                    f"  Rerun with verify_alignment=False to automatically use shared features only,\n"
                    f"  or rebuild matrices with identical coverage threshold."
                )

            if not np.allclose(ref_mz, curr_mz, rtol=1e-6):
                raise ValueError(
                    f"m/z values don't match between {reference} and {dataset}. "
                    f"Features may be in different order."
                )

    # Identify shared features across all datasets
    feature_sets = [set(all_data[ds]['feature_names']) for ds in dataset_list]
    shared_features = set.intersection(*feature_sets)

    if len(shared_features) == 0:
        raise ValueError("No shared features found across all datasets")

    # Issue #1 & #5 fix: Warn if too few shared features, show reduction per dataset
    print(f"\nShared features: {len(shared_features)}")
    for dataset in dataset_list:
        n_original = len(all_data[dataset]['feature_names'])
        n_dropped = n_original - len(shared_features)
        pct_dropped = (n_dropped / n_original * 100) if n_original > 0 else 0
        print(f"  {dataset}: {n_original} → {len(shared_features)} "
              f"({n_dropped} dropped, {pct_dropped:.1f}%)")

    # Issue #1: Warn if more than 20% features dropped
    max_dropped_pct = max(
        (len(all_data[ds]['feature_names']) - len(shared_features)) / len(all_data[ds]['feature_names']) * 100
        for ds in dataset_list
    )
    if max_dropped_pct > 20:
        print(f"⚠️  WARNING: More than 20% of features dropped from at least one dataset.")
        print(f"   Consider rebuilding feature matrices with consistent coverage threshold.")

    # Matrix contamination filtering
    if filter_matrix_contaminated:
        print(f"\nApplying matrix contamination filter...")

        if contamination_csv is not None:
            # Classification CSV path: prune features with specific classifications
            import pandas as pd
            csv_path = Path(contamination_csv)
            if not csv_path.exists():
                raise FileNotFoundError(f"Contamination CSV not found: {csv_path}")

            contam_df = pd.read_csv(csv_path)
            prune_classifications = {
                'contaminated', 'matrix_dominated',
                'pure_contaminant', 'suspect_contaminant',
            }
            # Build set of feature names (name + adduct) to prune
            # Feature names in HDF5 are formatted as "metabolite [adduct]"
            prune_set = set()
            for _, row in contam_df.iterrows():
                if row['classification'] in prune_classifications:
                    # Match feature name format: "name [adduct]" e.g. "Kynurenic acid [M-H]-"
                    feature_name = f"{row['name']} {row['adduct']}"
                    prune_set.add(feature_name)

            print(f"  Classification CSV: {csv_path.name}")
            print(f"  Features to prune (from classifier): {len(prune_set)}")

            clean_features = [f for f in shared_features if f not in prune_set]
            n_pruned = len(shared_features) - len(clean_features)
            print(f"  Pruned from shared features: {n_pruned}")
            print(f"  Clean shared features: {len(clean_features)} / {len(shared_features)} "
                  f"({len(clean_features)/len(shared_features)*100:.1f}%)")

            if n_pruned > 0:
                pruned_names = sorted(shared_features - set(clean_features))
                for name in pruned_names:
                    print(f"    - {name}")

            shared_features = set(clean_features)

        else:
            # Fallback: HDF5 is_matrix_contaminated flags
            contamination_data = {}
            for dataset in dataset_list:
                h5_path = feature_matrix_dir / f'{dataset}_feature_matrix.h5'
                with h5py.File(h5_path, 'r') as f:
                    if 'is_matrix_contaminated' in f['features']:
                        contamination_data[dataset] = {
                            'flags': f['features']['is_matrix_contaminated'][:],
                            'feature_names': all_data[dataset]['feature_names']
                        }
                    else:
                        print(f"  WARNING: No matrix contamination data in {dataset}, skipping filter")
                        filter_matrix_contaminated = False
                        break

            if filter_matrix_contaminated and contamination_data:
                clean_features = []
                for feature in shared_features:
                    is_clean = True
                    for dataset in dataset_list:
                        if dataset in contamination_data:
                            feat_idx = contamination_data[dataset]['feature_names'].index(feature)
                            if contamination_data[dataset]['flags'][feat_idx]:
                                is_clean = False
                                break
                    if is_clean:
                        clean_features.append(feature)

                n_contaminated = len(shared_features) - len(clean_features)
                print(f"  Matrix contaminated features removed: {n_contaminated}")
                print(f"  Clean shared features: {len(clean_features)} / {len(shared_features)} "
                      f"({len(clean_features)/len(shared_features)*100:.1f}%)")

                shared_features = set(clean_features)

        if len(shared_features) == 0:
            raise ValueError("No clean shared features after matrix filtering")

    # Get feature order from first dataset, filter to shared only
    ref_features = all_data[dataset_list[0]]['feature_names']
    shared_feature_indices = [i for i, f in enumerate(ref_features) if f in shared_features]
    shared_feature_names = [ref_features[i] for i in shared_feature_indices]
    shared_mz = all_data[dataset_list[0]]['mz'][shared_feature_indices]
    shared_metabolite_names = [all_data[dataset_list[0]]['metabolite_names'][i]
                                for i in shared_feature_indices]

    # Build concatenated arrays
    intensities_list = []
    coordinates_list = []
    dataset_indices_list = []
    section_indices_list = []
    dataset_section_labels = []
    dataset_section_offsets = {}

    # Get unique section names across all datasets
    all_sections = []
    for dataset in dataset_list:
        all_sections.extend(all_data[dataset]['section_names'])
    unique_sections = sorted(set(all_sections), key=lambda x: all_sections.index(x))
    section_to_idx = {s: i for i, s in enumerate(unique_sections)}

    current_offset = 0
    for dataset_idx, dataset in enumerate(dataset_list):
        data = all_data[dataset]

        # Get feature indices for this dataset (map to shared features)
        curr_features = data['feature_names']
        curr_feat_lookup = {name: i for i, name in enumerate(curr_features)}
        curr_indices = [curr_feat_lookup[f] for f in shared_feature_names]

        for section in data['section_names']:
            label = f"{dataset}_{section}"
            dataset_section_labels.append(label)

            # Extract intensities for shared features only
            X = data['intensities'][section][:, curr_indices]
            coords = data['coordinates'][section]
            n_pixels = X.shape[0]

            intensities_list.append(X)
            coordinates_list.append(coords)
            dataset_indices_list.append(np.full(n_pixels, dataset_idx, dtype=np.int32))
            section_indices_list.append(np.full(n_pixels, section_to_idx[section], dtype=np.int32))

            dataset_section_offsets[label] = (current_offset, current_offset + n_pixels)
            current_offset += n_pixels

    return {
        'intensities': np.vstack(intensities_list),
        'coordinates': np.vstack(coordinates_list),
        'dataset_indices': np.concatenate(dataset_indices_list),
        'section_indices': np.concatenate(section_indices_list),
        'dataset_names': dataset_list,
        'section_names': unique_sections,
        'dataset_section_labels': dataset_section_labels,
        'dataset_section_offsets': dataset_section_offsets,
        'feature_names': shared_feature_names,
        'metabolite_names': shared_metabolite_names,
        'mz': shared_mz,
        'grid_shape': all_data[dataset_list[0]]['grid_shape'],
        'attrs': {
            'datasets': dataset_list,
            'n_datasets': len(dataset_list),
            'joint_analysis': True,
        },
    }


# ---------------------------------------------------------------------------
# GPU scaling functions
# ---------------------------------------------------------------------------

def gpu_pareto_scale(X):
    """Pareto-scale a feature matrix using GPU if available.

    Pareto scaling: center, then divide by sqrt(std).
    Recommended for multi-condition MALDI data.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features), float.

    Returns
    -------
    X_scaled : np.ndarray
        Pareto-scaled matrix (same shape as X), float64.
    params : dict
        Scaling parameters: mean, scale, method='pareto'.
    """
    _, on_gpu = _get_array_module()

    if on_gpu:
        X_gpu = cp.asarray(X, dtype=cp.float64)
        mean = X_gpu.mean(axis=0)
        std = X_gpu.std(axis=0)
        scale = cp.sqrt(std)
        scale[scale == 0] = 1.0
        X_scaled = (X_gpu - mean) / scale
        # Transfer back to CPU
        return (
            cp.asnumpy(X_scaled),
            {
                'mean': cp.asnumpy(mean),
                'scale': cp.asnumpy(scale),
                'method': 'pareto',
            }
        )
    else:
        X = np.asarray(X, dtype=np.float64)
        mean = np.nanmean(X, axis=0)
        std = np.nanstd(X, axis=0)
        scale = np.sqrt(std)
        scale[scale == 0] = 1.0
        X_scaled = (X - mean) / scale
        return X_scaled, {'mean': mean, 'scale': scale, 'method': 'pareto'}


def gpu_unit_scale(X):
    """Unit-variance scale a feature matrix using GPU if available.

    Unit scaling: center, then divide by std.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features), float.

    Returns
    -------
    X_scaled : np.ndarray
        Unit-variance scaled matrix (same shape as X), float64.
    params : dict
        Scaling parameters: mean, scale, method='unit'.
    """
    _, on_gpu = _get_array_module()

    if on_gpu:
        X_gpu = cp.asarray(X, dtype=cp.float64)
        mean = X_gpu.mean(axis=0)
        scale = X_gpu.std(axis=0)
        scale[scale == 0] = 1.0
        X_scaled = (X_gpu - mean) / scale
        return (
            cp.asnumpy(X_scaled),
            {
                'mean': cp.asnumpy(mean),
                'scale': cp.asnumpy(scale),
                'method': 'unit',
            }
        )
    else:
        X = np.asarray(X, dtype=np.float64)
        mean = np.nanmean(X, axis=0)
        scale = np.nanstd(X, axis=0)
        scale[scale == 0] = 1.0
        X_scaled = (X - mean) / scale
        return X_scaled, {'mean': mean, 'scale': scale, 'method': 'unit'}


def gpu_no_scale(X):
    """Mean-center a feature matrix without variance scaling.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix (n_pixels, n_features), float.

    Returns
    -------
    X_scaled : np.ndarray
        Mean-centered matrix (same shape as X), float64.
    params : dict
        Scaling parameters: mean, scale (all ones), method='none'.
    """
    _, on_gpu = _get_array_module()

    if on_gpu:
        X_gpu = cp.asarray(X, dtype=cp.float64)
        mean = X_gpu.mean(axis=0)
        X_scaled = X_gpu - mean
        scale = cp.ones(X_gpu.shape[1], dtype=cp.float64)
        return (
            cp.asnumpy(X_scaled),
            {
                'mean': cp.asnumpy(mean),
                'scale': cp.asnumpy(scale),
                'method': 'none',
            }
        )
    else:
        X = np.asarray(X, dtype=np.float64)
        mean = X.mean(axis=0)
        scale = np.ones(X.shape[1], dtype=np.float64)
        X_scaled = X - mean
        return X_scaled, {'mean': mean, 'scale': scale, 'method': 'none'}


SCALING_FUNCTIONS = {
    'pareto': gpu_pareto_scale,
    'unit': gpu_unit_scale,
    'none': gpu_no_scale,
}


# ---------------------------------------------------------------------------
# Dimensionality reduction: PCA
# ---------------------------------------------------------------------------

def run_pca(X, n_components=20, random_state=42):
    """Run PCA on a feature matrix using GPU if available.

    Parameters
    ----------
    X : np.ndarray
        Scaled feature matrix (n_pixels, n_features), float.
        Should be mean-centered (Pareto or unit scaled).
    n_components : int
        Number of principal components to compute.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        {
            'scores': np.ndarray (n_pixels, n_components),
            'components': np.ndarray (n_components, n_features),
            'explained_variance_ratio': np.ndarray (n_components,),
            'singular_values': np.ndarray (n_components,),
            'gpu_accelerated': bool,
        }
    """
    n_samples, n_features = X.shape
    n_components = min(n_components, n_samples, n_features)

    if _CUPY_AVAILABLE and cuPCA is not None:
        X_gpu = cp.asarray(X, dtype=cp.float64)
        pca = cuPCA(n_components=n_components)  # cuML PCA is deterministic (SVD)
        scores = pca.fit_transform(X_gpu)
        return {
            'scores': cp.asnumpy(scores),
            'components': cp.asnumpy(pca.components_),
            'explained_variance_ratio': cp.asnumpy(pca.explained_variance_ratio_),
            'singular_values': cp.asnumpy(pca.singular_values_),
            'gpu_accelerated': True,
        }
    else:
        pca = skPCA(n_components=n_components, random_state=random_state)
        scores = pca.fit_transform(X.astype(np.float64))
        return {
            'scores': scores,
            'components': pca.components_,
            'explained_variance_ratio': pca.explained_variance_ratio_,
            'singular_values': pca.singular_values_,
            'gpu_accelerated': False,
        }


# ---------------------------------------------------------------------------
# Dimensionality reduction: NMF
# ---------------------------------------------------------------------------

def run_nmf(X, n_components=10, max_iter=200, random_state=42):
    """Run Non-negative Matrix Factorization (CPU only).

    Note: cuML does not include NMF, so this always runs on CPU via sklearn.

    NMF requires non-negative input, so use raw intensities (not scaled).

    Parameters
    ----------
    X : np.ndarray
        Non-negative feature matrix (n_pixels, n_features), float.
        Should NOT be mean-centered (use raw intensities).
    n_components : int
        Number of NMF components.
    max_iter : int
        Maximum iterations.
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        {
            'coefficients': np.ndarray (n_pixels, n_components),
            'components': np.ndarray (n_components, n_features),
            'reconstruction_error': float,
            'gpu_accelerated': bool,
        }
    """
    # Ensure non-negative
    X_nn = np.maximum(X, 0).astype(np.float32)

    # NMF is CPU-only (cuML doesn't have it)
    nmf = skNMF(
        n_components=n_components,
        init='nndsvda',
        max_iter=max_iter,
        random_state=random_state,
    )
    coefficients = nmf.fit_transform(X_nn)
    return {
        'coefficients': coefficients.astype(np.float32),
        'components': nmf.components_.astype(np.float32),
        'reconstruction_error': float(nmf.reconstruction_err_),
        'gpu_accelerated': False,
    }


# ---------------------------------------------------------------------------
# Clustering: K-means
# ---------------------------------------------------------------------------

def run_kmeans(X, n_clusters=8, n_init=10, random_state=42):
    """Run K-means clustering using GPU if available.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix or PCA scores (n_pixels, n_features), float.
    n_clusters : int
        Number of clusters.
    n_init : int
        Number of initializations (best is kept).
    random_state : int
        Random seed for reproducibility.

    Returns
    -------
    dict
        {
            'labels': np.ndarray (n_pixels,) int32,
            'cluster_centers': np.ndarray (n_clusters, n_features),
            'inertia': float,
            'gpu_accelerated': bool,
        }
    """
    if _CUPY_AVAILABLE and cuKMeans is not None:
        X_gpu = cp.asarray(X, dtype=cp.float64)
        kmeans = cuKMeans(
            n_clusters=n_clusters,
            n_init=n_init,
            random_state=random_state,
        )
        labels = kmeans.fit_predict(X_gpu)
        return {
            'labels': cp.asnumpy(labels).astype(np.int32),
            'cluster_centers': cp.asnumpy(kmeans.cluster_centers_),
            'inertia': float(kmeans.inertia_),
            'gpu_accelerated': True,
        }
    else:
        kmeans = skKMeans(
            n_clusters=n_clusters,
            init='k-means++',
            n_init=n_init,
            random_state=random_state,
        )
        labels = kmeans.fit_predict(X.astype(np.float64))
        return {
            'labels': labels.astype(np.int32),
            'cluster_centers': kmeans.cluster_centers_,
            'inertia': float(kmeans.inertia_),
            'gpu_accelerated': False,
        }


# ---------------------------------------------------------------------------
# Clustering: HDBSCAN
# ---------------------------------------------------------------------------

def run_hdbscan(X, min_cluster_size=500, min_samples=50):
    """Run HDBSCAN clustering using GPU if available.

    HDBSCAN is a density-based clustering algorithm that automatically
    determines the number of clusters and identifies noise points (label=-1).

    Parameters
    ----------
    X : np.ndarray
        Feature matrix or PCA scores (n_pixels, n_features), float.
    min_cluster_size : int
        Minimum cluster size.
    min_samples : int
        Minimum samples in neighborhood for core points.

    Returns
    -------
    dict
        {
            'labels': np.ndarray (n_pixels,) int32 (-1 = noise),
            'n_clusters': int (excluding noise),
            'n_noise': int (pixels labeled -1),
            'gpu_accelerated': bool,
        }
    """
    use_gpu = _CUPY_AVAILABLE and cuHDBSCAN is not None

    if use_gpu:
        X_gpu = cp.asarray(X, dtype=cp.float64)
        hdbscan = cuHDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
        )
        labels = hdbscan.fit_predict(X_gpu)
        labels_np = cp.asnumpy(labels).astype(np.int32)
    else:
        if skHDBSCAN is None:
            raise ImportError(
                "HDBSCAN not available. Install scikit-learn>=1.3 or hdbscan package."
            )
        hdbscan = skHDBSCAN(
            min_cluster_size=min_cluster_size,
            min_samples=min_samples,
        )
        labels_np = hdbscan.fit_predict(X.astype(np.float64)).astype(np.int32)

    n_clusters = len(set(labels_np)) - (1 if -1 in labels_np else 0)
    n_noise = int((labels_np == -1).sum())

    return {
        'labels': labels_np,
        'n_clusters': n_clusters,
        'n_noise': n_noise,
        'gpu_accelerated': use_gpu,
    }


# ---------------------------------------------------------------------------
# Cross-section concatenation
# ---------------------------------------------------------------------------

def concatenate_sections(data, sections=None):
    """Concatenate multiple sections for joint analysis.

    Parameters
    ----------
    data : dict
        Output from load_feature_matrix().
    sections : list of str or None
        Which sections to concatenate. If None, uses all loaded sections.

    Returns
    -------
    dict
        {
            'intensities': np.ndarray (total_pixels, n_features),
            'coordinates': np.ndarray (total_pixels, 2),
            'section_indices': np.ndarray (total_pixels,) int32,
            'section_names': list of str,
            'section_offsets': dict {section: (start_idx, end_idx)},
        }
    """
    if sections is None:
        sections = data['section_names']

    intensities_list = []
    coordinates_list = []
    section_indices_list = []
    section_offsets = {}

    current_offset = 0
    for i, section in enumerate(sections):
        X = data['intensities'][section]
        coords = data['coordinates'][section]
        n_pixels = X.shape[0]

        intensities_list.append(X)
        coordinates_list.append(coords)
        section_indices_list.append(np.full(n_pixels, i, dtype=np.int32))
        section_offsets[section] = (current_offset, current_offset + n_pixels)
        current_offset += n_pixels

    return {
        'intensities': np.vstack(intensities_list),
        'coordinates': np.vstack(coordinates_list),
        'section_indices': np.concatenate(section_indices_list),
        'section_names': sections,
        'section_offsets': section_offsets,
    }


def split_by_section(results, section_offsets, section_names):
    """Split concatenated results back into per-section arrays.

    Parameters
    ----------
    results : np.ndarray
        Concatenated array (total_pixels, ...) or (total_pixels,).
    section_offsets : dict
        {section: (start_idx, end_idx)} from concatenate_sections().
    section_names : list of str
        Ordered section names.

    Returns
    -------
    dict
        {section: np.ndarray} with per-section slices.
    """
    split = {}
    for section in section_names:
        start, end = section_offsets[section]
        split[section] = results[start:end]
    return split


# ---------------------------------------------------------------------------
# Result saving
# ---------------------------------------------------------------------------

def save_analysis_results(results, output_path, analysis_type, data, scaling_params,
                          cross_age=False, concatenated_info=None, joint_dataset=False):
    """Save analysis results to HDF5 with JSON manifest.

    Parameters
    ----------
    results : dict
        Output from run_pca, run_nmf, run_kmeans, or run_hdbscan.
    output_path : str or Path
        Output HDF5 path (e.g., dataset_a_pca_pareto_20comp.h5 or joint_dataset_a_dataset_b_pca.h5).
    analysis_type : str
        'pca', 'nmf', 'kmeans', or 'hdbscan'.
    data : dict
        Original data from load_feature_matrix() or load_multi_dataset().
    scaling_params : dict or None
        Scaling parameters from gpu_*_scale(), or None for NMF.
    cross_age : bool
        Whether this was a cross-age (concatenated) analysis.
    concatenated_info : dict or None
        Output from concatenate_sections() if cross_age=True.
    joint_dataset : bool
        Whether this was a joint multi-dataset analysis (from load_multi_dataset()).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(output_path, 'w') as f:
        # Root attributes
        f.attrs['analysis_type'] = analysis_type
        f.attrs['date'] = datetime.now(timezone.utc).isoformat()
        f.attrs['gpu_accelerated'] = results.get('gpu_accelerated', False)
        f.attrs['cross_age'] = cross_age
        f.attrs['joint_dataset'] = joint_dataset
        f.attrs['grid_shape'] = data['grid_shape']

        # Source information (different for joint vs single dataset)
        if joint_dataset:
            dt_str = h5py.string_dtype()
            f.attrs['datasets'] = data['attrs']['datasets']
            f.attrs['n_datasets'] = data['attrs']['n_datasets']
            f.create_dataset('dataset_section_labels', data=data['dataset_section_labels'], dtype=dt_str)
        else:
            f.attrs['source_h5'] = str(data['attrs'].get('dataset_name', 'unknown'))

        # Analysis-specific global data
        global_grp = f.create_group('global')

        if analysis_type == 'pca':
            global_grp.create_dataset('components', data=results['components'])
            global_grp.create_dataset(
                'explained_variance_ratio', data=results['explained_variance_ratio']
            )
            global_grp.create_dataset('singular_values', data=results['singular_values'])
            f.attrs['n_components'] = results['components'].shape[0]

        elif analysis_type == 'nmf':
            global_grp.create_dataset('components', data=results['components'])
            global_grp.attrs['reconstruction_error'] = results['reconstruction_error']
            f.attrs['n_components'] = results['components'].shape[0]

        elif analysis_type == 'kmeans':
            global_grp.create_dataset('cluster_centers', data=results['cluster_centers'])
            global_grp.attrs['inertia'] = results['inertia']
            f.attrs['n_clusters'] = results['cluster_centers'].shape[0]

        elif analysis_type == 'hdbscan':
            global_grp.attrs['n_clusters'] = results['n_clusters']
            global_grp.attrs['n_noise'] = results['n_noise']

        # Per-section data (always split back to sections for spatial mapping)
        if joint_dataset:
            # Joint dataset: split by dataset-section labels
            if analysis_type == 'pca':
                for label in data['dataset_section_labels']:
                    start, end = data['dataset_section_offsets'][label]
                    grp = f.create_group(label)
                    grp.create_dataset(
                        'scores',
                        data=results['scores'][start:end],
                        compression='gzip',
                        compression_opts=4
                    )
                    grp.create_dataset('coordinates', data=data['coordinates'][start:end])

            elif analysis_type == 'nmf':
                for label in data['dataset_section_labels']:
                    start, end = data['dataset_section_offsets'][label]
                    grp = f.create_group(label)
                    grp.create_dataset(
                        'coefficients',
                        data=results['coefficients'][start:end],
                        compression='gzip',
                        compression_opts=4
                    )
                    grp.create_dataset('coordinates', data=data['coordinates'][start:end])

            elif analysis_type in ('kmeans', 'hdbscan'):
                for label in data['dataset_section_labels']:
                    start, end = data['dataset_section_offsets'][label]
                    grp = f.create_group(label)
                    grp.create_dataset('labels', data=results['labels'][start:end])
                    grp.create_dataset('coordinates', data=data['coordinates'][start:end])

        elif concatenated_info is not None:
            # Single dataset cross-age: split by section
            if analysis_type == 'pca':
                scores_by_section = split_by_section(
                    results['scores'],
                    concatenated_info['section_offsets'],
                    concatenated_info['section_names'],
                )
                for section in concatenated_info['section_names']:
                    grp = f.create_group(section)
                    grp.create_dataset('scores', data=scores_by_section[section],
                                       compression='gzip', compression_opts=4)
                    grp.create_dataset('coordinates', data=data['coordinates'][section])

            elif analysis_type == 'nmf':
                coeffs_by_section = split_by_section(
                    results['coefficients'],
                    concatenated_info['section_offsets'],
                    concatenated_info['section_names'],
                )
                for section in concatenated_info['section_names']:
                    grp = f.create_group(section)
                    grp.create_dataset('coefficients', data=coeffs_by_section[section],
                                       compression='gzip', compression_opts=4)
                    grp.create_dataset('coordinates', data=data['coordinates'][section])

            elif analysis_type in ('kmeans', 'hdbscan'):
                labels_by_section = split_by_section(
                    results['labels'],
                    concatenated_info['section_offsets'],
                    concatenated_info['section_names'],
                )
                for section in concatenated_info['section_names']:
                    grp = f.create_group(section)
                    grp.create_dataset('labels', data=labels_by_section[section])
                    grp.create_dataset('coordinates', data=data['coordinates'][section])

        # Scaling parameters
        if scaling_params is not None:
            scale_grp = f.create_group('scaling_params')
            scale_grp.create_dataset('mean', data=scaling_params['mean'])
            scale_grp.create_dataset('scale', data=scaling_params['scale'])
            scale_grp.attrs['method'] = scaling_params['method']

        # Feature names
        dt_str = h5py.string_dtype()
        f.create_dataset('feature_names', data=data['feature_names'], dtype=dt_str)
        f.create_dataset('metabolite_names', data=data['metabolite_names'], dtype=dt_str)
        f.create_dataset('mz', data=data['mz'])

    # Write JSON manifest
    manifest_path = output_path.with_suffix('.json')
    manifest = {
        'h5_path': str(output_path),
        'analysis_type': analysis_type,
        'date': datetime.now(timezone.utc).isoformat(),
        'gpu_accelerated': results.get('gpu_accelerated', False),
        'cross_age': cross_age,
        'joint_dataset': joint_dataset,
        'sections': list(data['section_names']),
        'n_features': len(data['feature_names']),
        'scaling_method': scaling_params['method'] if scaling_params else 'none',
    }

    # Source information (different for joint vs single dataset)
    if joint_dataset:
        manifest['datasets'] = data['attrs']['datasets']
        manifest['n_datasets'] = data['attrs']['n_datasets']
        manifest['dataset_section_labels'] = data['dataset_section_labels']
    else:
        manifest['source_dataset'] = str(data['attrs'].get('dataset_name', 'unknown'))

    if analysis_type == 'pca':
        manifest['n_components'] = int(results['components'].shape[0])
        manifest['explained_variance_total'] = float(
            results['explained_variance_ratio'].sum()
        )
    elif analysis_type == 'nmf':
        manifest['n_components'] = int(results['components'].shape[0])
        manifest['reconstruction_error'] = float(results['reconstruction_error'])
    elif analysis_type == 'kmeans':
        manifest['n_clusters'] = int(results['cluster_centers'].shape[0])
        manifest['inertia'] = float(results['inertia'])
    elif analysis_type == 'hdbscan':
        manifest['n_clusters'] = results['n_clusters']
        manifest['n_noise'] = results['n_noise']

    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    return output_path, manifest_path
