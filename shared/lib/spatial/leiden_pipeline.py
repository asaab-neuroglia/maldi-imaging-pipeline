"""
Leiden clustering pipeline for spatial metabolomics.

Implements the Clarke et al. 2025 (SAMI) clustering workflow:
1. PCA for dimension reduction (n_components=20)
2. Neighbor graph construction (n_neighbors=15)
3. Leiden clustering with tunable resolution
4. UMAP embedding for visualization
5. Silhouette score for quality evaluation

This module provides a high-level interface matching SAMI's Clusters class
but adapted for our HDF5-based data structure.

Usage:
    from shared.lib.spatial.adata_converter import h5_to_adata
    from shared.lib.spatial.sami_norm import normalize_adata
    from shared.lib.spatial.leiden_pipeline import LeidenClustering

    # Load and normalize (Pareto — data is already RMS-normalized by tsf_to_imzml_norm.py)
    adata = h5_to_adata('shared/outputs/feature_matrices/dataset_a_feature_matrix.h5', 'P5')
    normalize_adata(adata, method='pareto')

    # Cluster
    leiden = LeidenClustering(result_path='outputs/leiden/dataset_a/P5',
                              section='P5', resolution=1.0)
    leiden.run(adata)

    # Cluster figures are rendered in R via shared/scripts/visualization/generate_cluster_plots.R
    # (callers export a cluster_data CSV, then run Rscript — see sami_runner.py).

References:
    Clarke et al. (2025) Nature Communications - SAMI paper
    SAMI GitHub: https://github.com/XinBiostats/SAMI/blob/main/sami/clustering.py
"""

import subprocess
from pathlib import Path
from typing import List, Union

import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.metrics import silhouette_score


# Cluster figures are rendered in R (project rule: all figures in R). Callers
# export a cluster_data CSV and shell out to this script (see sami_runner.py).
_R_CLUSTER_PLOTS = (
    Path(__file__).resolve().parents[3] / "shared" / "scripts" / "visualization" / "generate_cluster_plots.R"
)


class LeidenClustering:
    """SAMI-style Leiden clustering pipeline for spatial metabolomics.

    Implements the workflow from Clarke et al. 2025:
    - PCA → neighbor graph → Leiden clustering → UMAP
    - Spatial visualization with cluster coloring
    - Silhouette score for cluster quality evaluation

    Parameters
    ----------
    result_path : str or Path
        Directory for saving results (h5ad files, plots).
    section : str
        Section name (e.g., 'P5', 'P10') for labeling outputs.
    resolution : float
        Leiden resolution parameter. Higher = more clusters.
        Clarke et al. used 1.4; typical range is 0.5-2.0.
    n_pcs : int
        Number of PCs to use for neighbor graph. Default 20.
    n_neighbors : int
        Number of neighbors for graph construction. Default 15.
    random_state : int
        Random seed for reproducibility. Default 42.
    """

    def __init__(
        self,
        result_path: Union[str, Path],
        section: str,
        resolution: float = 1.0,
        n_pcs: int = 20,
        n_neighbors: int = 15,
        random_state: int = 42,
    ):
        self.result_path = Path(result_path)
        self.section = section
        self.resolution = round(resolution, 2)
        self.n_pcs = n_pcs
        self.n_neighbors = n_neighbors
        self.random_state = random_state

        # Create output directory
        self.result_path.mkdir(parents=True, exist_ok=True)

        # Store AnnData after clustering
        self.adata = None

    @property
    def h5ad_path(self) -> Path:
        """Path to clustered AnnData file."""
        return self.result_path / f"{self.section}_res{self.resolution}.h5ad"

    def run(self, adata, save: bool = True):
        """Run the full Leiden clustering pipeline.

        Parameters
        ----------
        adata : anndata.AnnData
            Normalized AnnData (from h5_to_adata + normalize_adata).
        save : bool
            If True, save clustered adata to h5ad file.

        Returns
        -------
        adata : anndata.AnnData
            AnnData with cluster labels in obs['leiden'] and UMAP in obsm.
        """
        print(f"\n{'='*60}")
        print(f"Leiden Clustering: {self.section} (resolution={self.resolution})")
        print(f"{'='*60}")
        print(f"Input: {adata.shape[0]} pixels x {adata.shape[1]} features")

        # --- Step 1: PCA ---
        print(f"\n1. PCA...")
        sc.pp.pca(adata, random_state=self.random_state)

        # Determine n_pcs (can't exceed actual PCs computed)
        n_pcs = min(self.n_pcs, adata.obsm['X_pca'].shape[1])
        variance_explained = adata.uns['pca']['variance_ratio'][:n_pcs].sum() * 100
        print(f"   Using first {n_pcs} PCs ({variance_explained:.1f}% variance)")

        # --- Step 2: Neighbor graph ---
        print(f"\n2. Building neighbor graph (n_neighbors={self.n_neighbors})...")
        sc.pp.neighbors(adata, n_pcs=n_pcs, n_neighbors=self.n_neighbors,
                        random_state=self.random_state)

        # --- Step 3: UMAP ---
        print(f"\n3. Computing UMAP embedding...")
        sc.tl.umap(adata, random_state=self.random_state)

        # --- Step 4: Leiden clustering ---
        print(f"\n4. Leiden clustering (resolution={self.resolution})...")
        sc.tl.leiden(
            adata,
            resolution=self.resolution,
            random_state=self.random_state,
            flavor='igraph',
            n_iterations=2,
            directed=False,
        )

        n_clusters = adata.obs['leiden'].nunique()
        print(f"   Found {n_clusters} clusters")

        # Cluster sizes
        cluster_sizes = adata.obs['leiden'].value_counts().sort_index()
        print(f"   Cluster sizes:")
        for cid, count in cluster_sizes.items():
            pct = count / len(adata) * 100
            print(f"     {cid}: {count:,} pixels ({pct:.1f}%)")

        # --- Step 5: Silhouette score ---
        print(f"\n5. Computing silhouette score...")
        silhouette = self.compute_silhouette(adata)
        print(f"   Silhouette score: {silhouette:.4f}")

        # Store metadata
        adata.uns['leiden_params'] = {
            'resolution': self.resolution,
            'n_pcs': n_pcs,
            'n_neighbors': self.n_neighbors,
            'n_clusters': n_clusters,
            'silhouette_score': silhouette,
            'section': self.section,
        }

        self.adata = adata

        # Save
        if save:
            print(f"\nSaving: {self.h5ad_path}")
            adata.write(self.h5ad_path)

        print(f"\n{'='*60}")
        print(f"Clustering complete: {n_clusters} clusters, silhouette={silhouette:.4f}")
        print(f"{'='*60}")

        return adata

    def compute_silhouette(self, adata=None) -> float:
        """Compute silhouette score for clustering quality.

        Parameters
        ----------
        adata : anndata.AnnData or None
            AnnData with leiden clusters. If None, uses self.adata.

        Returns
        -------
        score : float
            Silhouette score in range [-1, 1]. Higher is better.

        Notes
        -----
        Uses PCA space (X_pca) for distance computation, consistent with
        how the neighbor graph was built.
        """
        if adata is None:
            adata = self.adata
        if adata is None:
            raise ValueError("No AnnData available. Run clustering first.")

        labels = adata.obs['leiden'].astype(int).values
        X_pca = adata.obsm['X_pca'][:, :self.n_pcs]

        # Need at least 2 clusters
        if len(np.unique(labels)) < 2:
            return 0.0

        score = silhouette_score(X_pca, labels)
        return float(score)

    def load(self):
        """Load previously saved clustered AnnData."""
        if not self.h5ad_path.exists():
            raise FileNotFoundError(f"No saved results: {self.h5ad_path}")
        self.adata = sc.read(self.h5ad_path)
        print(f"Loaded: {self.h5ad_path}")
        return self.adata


# ---------------------------------------------------------------------------
# Convenience functions
# ---------------------------------------------------------------------------

def run_leiden_resolution_sweep(
    adata,
    result_path: Union[str, Path],
    section: str,
    resolutions: List[float] = [0.5, 1.0, 1.4, 2.0],
    n_pcs: int = 20,
    n_neighbors: int = 15,
    random_state: int = 42,
    save_plots: bool = True,
):
    """Run Leiden clustering across multiple resolution values.

    Useful for determining optimal resolution by comparing silhouette scores.

    Parameters
    ----------
    adata : anndata.AnnData
        Normalized AnnData.
    result_path : str or Path
        Base directory for results.
    section : str
        Section name.
    resolutions : list[float]
        Resolution values to test.
    n_pcs, n_neighbors, random_state : int
        Clustering parameters.
    save_plots : bool
        If True, save combined plots for each resolution.

    Returns
    -------
    results : pd.DataFrame
        Summary with columns: resolution, n_clusters, silhouette_score.
    """
    result_path = Path(result_path)
    results = []

    for res in resolutions:
        print(f"\n{'#'*60}")
        print(f"Resolution: {res}")
        print(f"{'#'*60}")

        # Clone adata for this run (clustering modifies in place)
        adata_run = adata.copy()

        leiden = LeidenClustering(
            result_path=result_path,
            section=section,
            resolution=res,
            n_pcs=n_pcs,
            n_neighbors=n_neighbors,
            random_state=random_state,
        )

        leiden.run(adata_run, save=True)

        if save_plots:
            # Cluster figures in R; per-resolution label keeps outputs unique
            # (generate_cluster_plots.R hardcodes "res1.0" in its filenames).
            coords = adata_run.obsm['spatial']
            umap = adata_run.obsm['X_umap']
            csv_p = result_path / f"{section}_res{res}_cluster_data.csv"
            pd.DataFrame({
                'spatial_x': coords[:, 0], 'spatial_y': coords[:, 1],
                'umap_1': umap[:, 0], 'umap_2': umap[:, 1],
                'cluster': adata_run.obs['leiden'].values.astype(int),
            }).to_csv(csv_p, index=False)
            subprocess.run(['Rscript', str(_R_CLUSTER_PLOTS), str(csv_p),
                            str(result_path), f"{section}_res{res}", section])

        results.append({
            'resolution': res,
            'n_clusters': adata_run.obs['leiden'].nunique(),
            'silhouette_score': leiden.compute_silhouette(adata_run),
        })

    results_df = pd.DataFrame(results)

    # Save summary
    summary_path = result_path / f"{section}_resolution_sweep.csv"
    results_df.to_csv(summary_path, index=False)
    print(f"\nResolution sweep summary: {summary_path}")
    print(results_df.to_string(index=False))

    return results_df
