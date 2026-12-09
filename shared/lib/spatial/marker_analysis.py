"""
Differential abundance analysis for cluster marker identification.

Implements the marker identification workflow from Clarke et al. 2025 (SAMI):
- Wilcoxon rank-sum test: cluster vs rest for each feature
- Benjamini-Hochberg FDR correction
- Filter by adjusted p-value and log2 fold change
- Return top N markers per cluster

Usage:
    from shared.lib.spatial.marker_analysis import MarkerFinder

    # After clustering
    marker_finder = MarkerFinder(result_path='outputs/leiden/dataset_a/P5', section='P5')
    markers_df = marker_finder.find_markers(adata, adj_pval_cutoff=0.05, top=50)

    # Volcano plots are rendered in R via shared/scripts/visualization/generate_volcano_plots.R
    # (find_all_markers writes {section}_pvalues.csv, then runs Rscript on the full cloud).

References:
    Clarke et al. (2025) Nature Communications - SAMI paper
    SAMI GitHub: https://github.com/XinBiostats/SAMI/blob/main/sami/markers.py
"""

import subprocess
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import ranksums, norm
from statsmodels.stats.multitest import multipletests


class MarkerFinder:
    """Differential abundance analysis for cluster markers.

    Implements the SAMI marker identification workflow:
    - For each cluster, compare feature abundance vs rest
    - Wilcoxon rank-sum test for significance
    - FDR correction via Benjamini-Hochberg
    - Filter by adjusted p-value and rank by log2 fold change

    Parameters
    ----------
    result_path : str or Path
        Directory for saving results (CSVs, plots).
    section : str
        Section name for labeling outputs.
    """

    def __init__(self, result_path: Union[str, Path], section: str,
                 spatial_correction=None):
        self.result_path = Path(result_path)
        self.section = section
        self.spatial_correction = spatial_correction

        # Create output directory
        self.result_path.mkdir(parents=True, exist_ok=True)

        # Store results
        self.pvalue_result = None
        self.marker_result = None

    def find_markers(
        self,
        adata,
        adj_pval_cutoff: float = 0.05,
        top: int = 50,
        min_pct: float = 0.1,
        cluster_key: str = 'leiden',
    ) -> pd.DataFrame:
        """Identify marker features for each cluster.

        Parameters
        ----------
        adata : anndata.AnnData
            Clustered AnnData with cluster labels in obs[cluster_key].
        adj_pval_cutoff : float
            Maximum adjusted p-value for significance. Default 0.05.
        top : int
            Number of top markers to return per cluster. Default 50.
        min_pct : float
            Minimum fraction of pixels with signal in both groups. Default 0.1.
            Features below this threshold are skipped (noisy features).
        cluster_key : str
            Column name in adata.obs containing cluster labels. Default 'leiden'.

        Returns
        -------
        markers_df : pd.DataFrame
            Combined marker results for all clusters with columns:
            - feature: feature name
            - cluster: cluster ID
            - pvalue: raw p-value from Wilcoxon test
            - adj_pvalue: FDR-adjusted p-value
            - avg_log2FC: log2(mean_cluster / mean_rest)
            - abs_avg_log2FC: absolute fold change
            - pct1: fraction of cluster pixels with signal
            - pct2: fraction of other pixels with signal
            - mean_a: mean intensity in cluster
            - mean_b: mean intensity in rest
        """
        print(f"\n{'='*60}")
        print(f"Marker Identification: {self.section}")
        print(f"{'='*60}")
        print(f"Parameters: adj_pval_cutoff={adj_pval_cutoff}, top={top}, min_pct={min_pct}")

        # Get cluster IDs
        clusters = sorted(adata.obs[cluster_key].unique(), key=lambda x: int(x))
        n_clusters = len(clusters)
        n_features = adata.shape[1]

        print(f"Input: {adata.shape[0]} pixels x {n_features} features, {n_clusters} clusters")

        # Fold changes require uncentered intensity values. Fail before writing
        # output if a scaled/invalid matrix was supplied as raw input.
        X_raw = adata.layers['raw'] if 'raw' in adata.layers else adata.X
        raw_values = X_raw.data if sparse.issparse(X_raw) else np.asarray(X_raw)
        if not np.all(np.isfinite(raw_values)):
            raise ValueError(
                "Marker fold changes require finite raw intensities; provide "
                "uncentered intensities in adata.layers['raw']"
            )
        if np.any(raw_values < 0):
            raise ValueError(
                "Marker fold changes require nonnegative raw intensities; provide "
                "uncentered intensities in adata.layers['raw']"
            )

        # Initialize results
        all_pvalues = []
        all_markers = []

        # Process each cluster
        for cluster in clusters:
            print(f"\n--- Cluster {cluster} ---")

            # Split data
            # Use raw (RMS-normalized) intensities for fold change and
            # prevalence if available; Wilcoxon is rank-based so the
            # scaled adata.X gives identical p-values for linear transforms,
            # but log2FC must come from uncentered raw values.
            mask_cluster = adata.obs[cluster_key] == cluster
            X_cluster = X_raw[mask_cluster, :]
            X_rest = X_raw[~mask_cluster, :]

            n_cluster = X_cluster.shape[0]
            n_rest = X_rest.shape[0]
            print(f"  Pixels: {n_cluster} in cluster, {n_rest} in rest")

            cluster_results = []

            for i, feature in enumerate(adata.var_names):
                a = X_cluster[:, i].flatten()
                b = X_rest[:, i].flatten()

                # Convert sparse to dense if needed
                if hasattr(a, 'toarray'):
                    a = a.toarray().flatten()
                if hasattr(b, 'toarray'):
                    b = b.toarray().flatten()

                # Skip if not enough signal
                if len(a) == 0 or len(b) == 0:
                    continue

                # Prevalence filter: require signal in the cluster itself,
                # but allow low prevalence in rest (high-specificity markers)
                pct1 = np.sum(a != 0) / len(a)
                pct2 = np.sum(b != 0) / len(b)

                if pct1 < min_pct:
                    continue

                # Wilcoxon rank-sum test
                try:
                    stat, pvalue = ranksums(a, b)
                except Exception:
                    continue

                if np.isnan(pvalue):
                    continue

                # Log2 fold change
                mean_a = np.mean(a)
                mean_b = np.mean(b)

                # Handle zeros
                if mean_b == 0:
                    avg_log2FC = np.inf if mean_a > 0 else 0.0
                elif mean_a == 0:
                    avg_log2FC = -np.inf if mean_b > 0 else 0.0
                else:
                    avg_log2FC = np.log2(mean_a / mean_b)

                cluster_results.append({
                    'feature': feature,
                    'cluster': cluster,
                    'pvalue': pvalue,
                    'z_stat': stat,
                    'avg_log2FC': avg_log2FC,
                    'abs_avg_log2FC': abs(avg_log2FC),
                    'pct1': pct1,
                    'pct2': pct2,
                    'mean_a': mean_a,
                    'mean_b': mean_b,
                })

            if len(cluster_results) == 0:
                print(f"  No features passed filters")
                continue

            cluster_df = pd.DataFrame(cluster_results)

            # Cap infinite fold changes to max finite |log2FC| + 1
            finite_mask = np.isfinite(cluster_df['avg_log2FC'])
            cluster_df['inf_fc'] = ~finite_mask
            if finite_mask.any() and (~finite_mask).any():
                max_finite = cluster_df.loc[finite_mask, 'abs_avg_log2FC'].max()
                cap = max_finite + 1.0
            else:
                cap = 10.0  # fallback if all or none are infinite
            cluster_df.loc[cluster_df['avg_log2FC'] == np.inf, 'avg_log2FC'] = cap
            cluster_df.loc[cluster_df['avg_log2FC'] == -np.inf, 'avg_log2FC'] = -cap
            cluster_df['abs_avg_log2FC'] = cluster_df['avg_log2FC'].abs()

            # FDR correction (Benjamini-Hochberg)
            cluster_df = cluster_df.sort_values('pvalue').reset_index(drop=True)
            _, adj_pvals, _, _ = multipletests(
                cluster_df['pvalue'].values,
                method='fdr_bh',
                is_sorted=True
            )
            cluster_df['adj_pvalue'] = adj_pvals
            cluster_df['rank'] = range(1, len(cluster_df) + 1)

            # Spatial autocorrelation correction
            if self.spatial_correction is not None:
                vif_vals = np.array([
                    self.spatial_correction.get_vif(f)
                    for f in cluster_df['feature']
                ])
                # Build O(1) lookup dict instead of O(n) np.where per feature
                _fname_to_idx = {name: i for i, name in
                                 enumerate(self.spatial_correction.feature_names)}
                morans_vals = np.array([
                    self.spatial_correction.morans_i[_fname_to_idx[f]]
                    if f in _fname_to_idx else np.nan
                    for f in cluster_df['feature']
                ])

                cluster_df['morans_i'] = morans_vals
                cluster_df['vif'] = vif_vals
                cluster_df['z_corrected'] = cluster_df['z_stat'] / np.sqrt(vif_vals)
                cluster_df['pvalue_corrected'] = 2.0 * (
                    1.0 - norm.cdf(np.abs(cluster_df['z_corrected']))
                )

                # Separate BH-FDR on corrected p-values
                _, adj_pvals_corr, _, _ = multipletests(
                    cluster_df['pvalue_corrected'].values,
                    method='fdr_bh',
                    is_sorted=False,
                )
                cluster_df['adj_pvalue_corrected'] = adj_pvals_corr
            else:
                cluster_df['morans_i'] = np.nan
                cluster_df['vif'] = np.nan
                cluster_df['z_corrected'] = np.nan
                cluster_df['pvalue_corrected'] = np.nan
                cluster_df['adj_pvalue_corrected'] = np.nan

            all_pvalues.append(cluster_df)

            # Filter significant markers
            sig_df = cluster_df[cluster_df['adj_pvalue'] <= adj_pval_cutoff].copy()

            # Sort by absolute fold change and take top N
            sig_df = sig_df.sort_values('abs_avg_log2FC', ascending=False)
            top_markers = sig_df.head(top)

            all_markers.append(top_markers)

            n_tested = len(cluster_df)
            n_sig = len(sig_df)
            n_top = len(top_markers)
            print(f"  Tested: {n_tested} features")
            print(f"  Significant: {n_sig} (adj_p <= {adj_pval_cutoff})")
            print(f"  Top markers: {n_top}")

        # Combine results
        if len(all_pvalues) > 0:
            self.pvalue_result = pd.concat(all_pvalues, ignore_index=True)
        else:
            self.pvalue_result = pd.DataFrame()

        if len(all_markers) > 0:
            self.marker_result = pd.concat(all_markers, ignore_index=True)
        else:
            self.marker_result = pd.DataFrame()

        # Save results
        pval_path = self.result_path / f"{self.section}_pvalues.csv"
        marker_path = self.result_path / f"{self.section}_markers.csv"

        self.pvalue_result.to_csv(pval_path, index=False)
        self.marker_result.to_csv(marker_path, index=False)

        print(f"\n{'='*60}")
        print(f"Results saved:")
        print(f"  {pval_path} ({len(self.pvalue_result)} rows)")
        print(f"  {marker_path} ({len(self.marker_result)} rows)")
        print(f"{'='*60}")

        return self.marker_result

    def load_results(self):
        """Load previously saved marker results."""
        pval_path = self.result_path / f"{self.section}_pvalues.csv"
        marker_path = self.result_path / f"{self.section}_markers.csv"

        if pval_path.exists():
            self.pvalue_result = pd.read_csv(pval_path)
        if marker_path.exists():
            self.marker_result = pd.read_csv(marker_path)

    def get_cluster_markers(self, cluster: Union[int, str]) -> pd.DataFrame:
        """Get markers for a specific cluster.

        Parameters
        ----------
        cluster : int or str
            Cluster ID (will be converted to string for matching).

        Returns
        -------
        markers : pd.DataFrame
            Markers for this cluster, sorted by absolute fold change.
        """
        if self.marker_result is None:
            self.load_results()
        if self.marker_result is None or len(self.marker_result) == 0:
            return pd.DataFrame()

        mask = self.marker_result['cluster'] == str(cluster)
        return self.marker_result[mask].sort_values('abs_avg_log2FC', ascending=False)

    # -----------------------------------------------------------------------
    # Visualization
    # -----------------------------------------------------------------------

    def summary_table(self, n_per_cluster: int = 10) -> pd.DataFrame:
        """Create summary table of top markers per cluster.

        Parameters
        ----------
        n_per_cluster : int
            Number of markers to show per cluster.

        Returns
        -------
        summary : pd.DataFrame
            Summary with top markers per cluster.
        """
        if self.marker_result is None:
            self.load_results()
        if self.marker_result is None or len(self.marker_result) == 0:
            return pd.DataFrame()

        summary_rows = []
        for cluster in self.marker_result['cluster'].unique():
            cluster_markers = self.get_cluster_markers(int(cluster)).head(n_per_cluster)
            for _, row in cluster_markers.iterrows():
                summary_rows.append({
                    'cluster': cluster,
                    'feature': row['feature'],
                    'log2FC': f"{row['avg_log2FC']:.2f}",
                    'adj_p': f"{row['adj_pvalue']:.2e}",
                    'pct_cluster': f"{row['pct1']*100:.0f}%",
                    'pct_rest': f"{row['pct2']*100:.0f}%",
                })

        return pd.DataFrame(summary_rows)


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def find_all_markers(
    adata,
    result_path: Union[str, Path],
    section: str,
    adj_pval_cutoff: float = 0.05,
    top: int = 50,
    min_pct: float = 0.1,
    create_volcano_plots: bool = True,
    spatial_correction=None,
) -> pd.DataFrame:
    """Run marker identification and create volcano plots for all clusters.

    Parameters
    ----------
    adata : anndata.AnnData
        Clustered AnnData.
    result_path : str or Path
        Output directory.
    section : str
        Section name.
    adj_pval_cutoff : float
        Significance threshold.
    top : int
        Number of top markers per cluster.
    min_pct : float
        Minimum prevalence threshold.
    create_volcano_plots : bool
        If True, create volcano plots for each cluster.
    spatial_correction : SpatialCorrection, optional
        Spatial autocorrelation correction object.

    Returns
    -------
    markers_df : pd.DataFrame
        Combined marker results.
    """
    finder = MarkerFinder(result_path=result_path, section=section,
                          spatial_correction=spatial_correction)
    markers = finder.find_markers(
        adata,
        adj_pval_cutoff=adj_pval_cutoff,
        top=top,
        min_pct=min_pct,
    )

    if create_volcano_plots:
        # Volcano plots in R (full cloud) — project rule: all figures in R.
        # find_markers already wrote {section}_pvalues.csv (every metabolite x cluster).
        pvalues_csv = Path(result_path) / f"{section}_pvalues.csv"
        r_script = Path(__file__).resolve().parents[3] / "shared" / "scripts" / "visualization" / "generate_volcano_plots.R"
        subprocess.run(["Rscript", str(r_script), str(pvalues_csv),
                        str(result_path), section, section])

    return markers
