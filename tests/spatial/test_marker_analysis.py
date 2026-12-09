"""
Tests for marker identification analysis and spatial autocorrelation correction.
"""

import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy.ndimage import gaussian_filter

from shared.lib.spatial.marker_analysis import (
    MarkerFinder,
    find_all_markers,
)
from shared.lib.spatial.spatial_correction import (
    build_spatial_weights,
    compute_vif,
    SpatialCorrection,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def clustered_adata():
    """Create a mock clustered AnnData with known differential features.

    Creates 2 clusters where:
    - feature_0: highly expressed in cluster 0
    - feature_1: highly expressed in cluster 1
    - feature_2-9: no differential expression
    """
    np.random.seed(42)

    n_per_cluster = 100
    n_features = 10

    # Cluster 0: high feature_0, low feature_1
    cluster0_X = np.random.rand(n_per_cluster, n_features).astype(np.float32)
    cluster0_X[:, 0] = np.random.rand(n_per_cluster) * 5 + 5  # High values (5-10)
    cluster0_X[:, 1] = np.random.rand(n_per_cluster) * 0.5    # Low values (0-0.5)

    # Cluster 1: low feature_0, high feature_1
    cluster1_X = np.random.rand(n_per_cluster, n_features).astype(np.float32)
    cluster1_X[:, 0] = np.random.rand(n_per_cluster) * 0.5    # Low values (0-0.5)
    cluster1_X[:, 1] = np.random.rand(n_per_cluster) * 5 + 5  # High values (5-10)

    X = np.vstack([cluster0_X, cluster1_X])

    adata = ad.AnnData(X=X)
    adata.obs_names = [f'pixel_{i}' for i in range(n_per_cluster * 2)]
    adata.var_names = [f'feature_{i}' for i in range(n_features)]

    # Add cluster labels
    labels = ['0'] * n_per_cluster + ['1'] * n_per_cluster
    adata.obs['leiden'] = pd.Categorical(labels)

    # Add spatial coordinates
    adata.obsm['spatial'] = np.random.rand(n_per_cluster * 2, 2).astype(np.float32)

    return adata


@pytest.fixture
def marker_finder(tmp_path):
    """Create a MarkerFinder instance."""
    return MarkerFinder(result_path=tmp_path, section='TestSection')


# ---------------------------------------------------------------------------
# MarkerFinder Initialization Tests
# ---------------------------------------------------------------------------

class TestMarkerFinderInit:

    def test_creates_output_directory(self, tmp_path):
        """Should create the result_path directory."""
        result_path = tmp_path / 'new_dir' / 'markers'

        MarkerFinder(result_path=result_path, section='P5')

        assert result_path.exists()

    def test_initializes_empty_results(self, marker_finder):
        """Results should be None before running."""
        assert marker_finder.pvalue_result is None
        assert marker_finder.marker_result is None


# ---------------------------------------------------------------------------
# find_markers Tests
# ---------------------------------------------------------------------------

class TestFindMarkers:

    def test_returns_dataframe(self, clustered_adata, marker_finder):
        """find_markers should return a DataFrame."""
        result = marker_finder.find_markers(clustered_adata)

        assert isinstance(result, pd.DataFrame)

    def test_identifies_cluster0_marker(self, clustered_adata, marker_finder):
        """Should identify feature_0 as marker for cluster 0."""
        markers = marker_finder.find_markers(clustered_adata, adj_pval_cutoff=0.05, top=50)

        cluster0_markers = markers[markers['cluster'] == '0']['feature'].tolist()

        assert 'feature_0' in cluster0_markers

    def test_identifies_cluster1_marker(self, clustered_adata, marker_finder):
        """Should identify feature_1 as marker for cluster 1."""
        markers = marker_finder.find_markers(clustered_adata, adj_pval_cutoff=0.05, top=50)

        cluster1_markers = markers[markers['cluster'] == '1']['feature'].tolist()

        assert 'feature_1' in cluster1_markers

    def test_positive_fold_change_for_upregulated(self, clustered_adata, marker_finder):
        """Upregulated markers should have positive log2FC."""
        marker_finder.find_markers(clustered_adata)

        # feature_0 is upregulated in cluster 0
        cluster0_results = marker_finder.pvalue_result[
            (marker_finder.pvalue_result['cluster'] == '0') &
            (marker_finder.pvalue_result['feature'] == 'feature_0')
        ]

        assert len(cluster0_results) == 1
        assert cluster0_results['avg_log2FC'].iloc[0] > 0

    def test_saves_pvalue_csv(self, clustered_adata, marker_finder):
        """Should save p-value results to CSV."""
        marker_finder.find_markers(clustered_adata)

        pval_path = marker_finder.result_path / f"{marker_finder.section}_pvalues.csv"
        assert pval_path.exists()

    def test_saves_marker_csv(self, clustered_adata, marker_finder):
        """Should save marker results to CSV."""
        marker_finder.find_markers(clustered_adata)

        marker_path = marker_finder.result_path / f"{marker_finder.section}_markers.csv"
        assert marker_path.exists()

    def test_respects_top_parameter(self, clustered_adata, marker_finder):
        """Should return at most 'top' markers per cluster."""
        markers = marker_finder.find_markers(clustered_adata, top=3)

        for cluster in markers['cluster'].unique():
            cluster_markers = markers[markers['cluster'] == cluster]
            assert len(cluster_markers) <= 3

    def test_respects_adj_pval_cutoff(self, clustered_adata, marker_finder):
        """All returned markers should pass adj_pval_cutoff."""
        markers = marker_finder.find_markers(clustered_adata, adj_pval_cutoff=0.01)

        if len(markers) > 0:
            assert all(markers['adj_pvalue'] <= 0.01)

    def test_stores_pct_columns(self, clustered_adata, marker_finder):
        """Results should include pct1 and pct2 columns."""
        marker_finder.find_markers(clustered_adata)

        assert 'pct1' in marker_finder.pvalue_result.columns
        assert 'pct2' in marker_finder.pvalue_result.columns

    def test_handles_empty_cluster(self, marker_finder):
        """Should handle case where cluster has no significant markers."""
        # Create data with no real differences
        X = np.random.rand(200, 5).astype(np.float32)
        adata = ad.AnnData(X=X)
        adata.obs['leiden'] = pd.Categorical(['0'] * 100 + ['1'] * 100)
        adata.var_names = [f'feature_{i}' for i in range(5)]

        # With strict cutoff, might get no markers
        markers = marker_finder.find_markers(adata, adj_pval_cutoff=1e-10)

        # Should not raise, just return empty or few markers
        assert isinstance(markers, pd.DataFrame)

    @pytest.mark.parametrize(
        ("invalid_value", "message"),
        [
            (-0.1, "nonnegative raw intensities"),
            (np.nan, "finite raw intensities"),
            (np.inf, "finite raw intensities"),
        ],
    )
    def test_rejects_invalid_raw_intensities(
        self,
        clustered_adata,
        marker_finder,
        invalid_value,
        message,
    ):
        """Fold changes must fail closed for scaled or non-finite raw data."""
        raw = np.asarray(clustered_adata.X).copy()
        raw[0, 0] = invalid_value
        clustered_adata.layers['raw'] = raw

        with pytest.raises(ValueError, match=message):
            marker_finder.find_markers(clustered_adata)


# ---------------------------------------------------------------------------
# load_results Tests
# ---------------------------------------------------------------------------

class TestLoadResults:

    def test_loads_saved_results(self, clustered_adata, marker_finder):
        """load_results should restore previously saved results."""
        # Run and save
        original_markers = marker_finder.find_markers(clustered_adata)

        # Clear and reload
        marker_finder.pvalue_result = None
        marker_finder.marker_result = None
        marker_finder.load_results()

        assert marker_finder.pvalue_result is not None
        assert marker_finder.marker_result is not None
        assert len(marker_finder.marker_result) == len(original_markers)


# ---------------------------------------------------------------------------
# get_cluster_markers Tests
# ---------------------------------------------------------------------------

class TestGetClusterMarkers:

    def test_returns_markers_for_cluster(self, clustered_adata, marker_finder):
        """Should return markers for specified cluster."""
        marker_finder.find_markers(clustered_adata)

        cluster0_markers = marker_finder.get_cluster_markers(0)

        assert isinstance(cluster0_markers, pd.DataFrame)
        if len(cluster0_markers) > 0:
            assert all(cluster0_markers['cluster'] == '0')

    def test_sorted_by_abs_fold_change(self, clustered_adata, marker_finder):
        """Results should be sorted by absolute fold change."""
        marker_finder.find_markers(clustered_adata)

        cluster0_markers = marker_finder.get_cluster_markers(0)

        if len(cluster0_markers) > 1:
            fc_values = cluster0_markers['abs_avg_log2FC'].values
            assert all(fc_values[i] >= fc_values[i+1] for i in range(len(fc_values)-1))


# ---------------------------------------------------------------------------
# summary_table Tests
# ---------------------------------------------------------------------------

class TestSummaryTable:

    def test_returns_formatted_summary(self, clustered_adata, marker_finder):
        """summary_table should return formatted DataFrame."""
        marker_finder.find_markers(clustered_adata)

        summary = marker_finder.summary_table(n_per_cluster=5)

        assert isinstance(summary, pd.DataFrame)
        assert 'cluster' in summary.columns
        assert 'feature' in summary.columns
        assert 'log2FC' in summary.columns

    def test_respects_n_per_cluster(self, clustered_adata, marker_finder):
        """Should return at most n_per_cluster markers per cluster."""
        marker_finder.find_markers(clustered_adata, top=50)

        summary = marker_finder.summary_table(n_per_cluster=2)

        for cluster in summary['cluster'].unique():
            cluster_rows = summary[summary['cluster'] == cluster]
            assert len(cluster_rows) <= 2


# ---------------------------------------------------------------------------
# find_all_markers Convenience Function Tests
# ---------------------------------------------------------------------------

class TestFindAllMarkers:

    def test_runs_full_pipeline(self, clustered_adata, tmp_path):
        """find_all_markers should run the full pipeline."""
        markers = find_all_markers(
            adata=clustered_adata,
            result_path=tmp_path,
            section='TestSection',
            create_volcano_plots=False,
        )

        assert isinstance(markers, pd.DataFrame)
        assert len(markers) > 0

    def test_creates_volcano_plots_when_requested(self, clustered_adata, tmp_path):
        """Should create volcano plots when requested."""
        find_all_markers(
            adata=clustered_adata,
            result_path=tmp_path,
            section='TestSection',
            create_volcano_plots=True,
        )

        # Check for volcano plot files
        volcano_files = list(tmp_path.glob('*volcano*.png'))
        assert len(volcano_files) >= 1


# ---------------------------------------------------------------------------
# Statistical Correctness Tests
# ---------------------------------------------------------------------------

class TestStatisticalCorrectness:

    def test_wilcoxon_pvalue_reasonable(self, clustered_adata, marker_finder):
        """P-values for differential features should be very small."""
        marker_finder.find_markers(clustered_adata)

        # feature_0 is strongly differential between clusters
        feature0_results = marker_finder.pvalue_result[
            marker_finder.pvalue_result['feature'] == 'feature_0'
        ]

        assert len(feature0_results) > 0
        # With such clear differences, p-value should be very small
        assert feature0_results['pvalue'].min() < 0.001

    def test_fdr_correction_increases_pvalues(self, clustered_adata, marker_finder):
        """Adjusted p-values should be >= raw p-values."""
        marker_finder.find_markers(clustered_adata)

        results = marker_finder.pvalue_result

        # FDR-adjusted p-values should be >= raw p-values
        assert all(results['adj_pvalue'] >= results['pvalue'] - 1e-10)  # Small tolerance

    def test_fold_change_direction(self, clustered_adata, marker_finder):
        """Fold change sign should match expression difference."""
        marker_finder.find_markers(clustered_adata)

        results = marker_finder.pvalue_result

        # If mean_a > mean_b, log2FC should be positive
        positive_fc = results[results['avg_log2FC'] > 0]
        if len(positive_fc) > 0:
            # Filter out inf values
            valid = positive_fc[~np.isinf(positive_fc['avg_log2FC'])]
            if len(valid) > 0:
                assert all(valid['mean_a'] > valid['mean_b'])


# ---------------------------------------------------------------------------
# Spatial Autocorrelation Correction Tests
# ---------------------------------------------------------------------------

@pytest.fixture
def spatial_grid_adata():
    """Create a 50x50 grid AnnData with known spatial autocorrelation.

    Features 0-4: Gaussian-smoothed (high Moran's I, ~0.3-0.8)
    Features 5-9: random noise (low Moran's I, ~0)
    """
    np.random.seed(42)
    grid_size = 50
    n_pixels = grid_size * grid_size

    # Create grid coordinates
    xx, yy = np.meshgrid(np.arange(grid_size), np.arange(grid_size))
    coords = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)

    # Create features
    n_features = 10
    X = np.zeros((n_pixels, n_features), dtype=np.float64)

    # Features 0-4: spatially smooth (high autocorrelation)
    for j in range(5):
        noise = np.random.randn(grid_size, grid_size)
        smoothed = gaussian_filter(noise, sigma=5.0 + j)
        X[:, j] = smoothed.ravel()

    # Features 5-9: pure random noise (no autocorrelation)
    for j in range(5, 10):
        X[:, j] = np.random.randn(n_pixels)

    # Keep the centered matrix for spatial statistics, but expose a strictly
    # positive synthetic raw-intensity layer for marker fold changes.
    raw_intensities = X - X.min(axis=0, keepdims=True) + 0.1
    adata = ad.AnnData(X=X.astype(np.float32))
    adata.layers['raw'] = raw_intensities.astype(np.float32)
    adata.obs_names = [f'pixel_{i}' for i in range(n_pixels)]
    adata.var_names = [f'feature_{i}' for i in range(n_features)]
    adata.obsm['spatial'] = coords

    # Add cluster labels (split by x-coordinate midpoint)
    labels = ['0' if c[0] < 25 else '1' for c in coords]
    adata.obs['leiden'] = pd.Categorical(labels)

    return adata


class TestSpatialCorrection:

    def test_morans_i_detects_spatial_structure(self, spatial_grid_adata):
        """Smoothed features should have high I, random features low I."""
        sc = SpatialCorrection(spatial_grid_adata, k=8)

        # Smoothed features (0-4): I should be > 0.1
        for j in range(5):
            assert sc.morans_i[j] > 0.1, \
                f"feature_{j} (smoothed): Moran's I = {sc.morans_i[j]:.3f}, expected > 0.1"

        # Random features (5-9): I should be < 0.05
        for j in range(5, 10):
            assert sc.morans_i[j] < 0.05, \
                f"feature_{j} (random): Moran's I = {sc.morans_i[j]:.3f}, expected < 0.05"

    def test_vif_monotonic_with_morans_i(self, spatial_grid_adata):
        """VIF should increase monotonically with Moran's I."""
        sc = SpatialCorrection(spatial_grid_adata, k=8)

        valid = ~np.isnan(sc.morans_i)
        I_valid = sc.morans_i[valid]
        vif_valid = sc.vif[valid]

        # Sort by I and check VIF increases
        order = np.argsort(I_valid)
        I_sorted = I_valid[order]
        vif_sorted = vif_valid[order]

        # For positive I values, VIF should be monotonically increasing
        pos_mask = I_sorted > 0
        if np.sum(pos_mask) > 1:
            vif_pos = vif_sorted[pos_mask]
            assert all(vif_pos[i] <= vif_pos[i + 1] + 1e-10
                       for i in range(len(vif_pos) - 1)), \
                "VIF should increase monotonically with positive Moran's I"

    def test_corrected_pvalues_geq_uncorrected(self, spatial_grid_adata, tmp_path):
        """Corrected p-values must be >= uncorrected (VIF >= 1 shrinks z)."""
        sc = SpatialCorrection(spatial_grid_adata, k=8)
        finder = MarkerFinder(result_path=tmp_path, section='Test',
                              spatial_correction=sc)
        finder.find_markers(spatial_grid_adata)

        results = finder.pvalue_result
        valid = results['pvalue_corrected'].notna()

        if valid.any():
            # Raw p-values should be <= corrected p-values
            assert all(results.loc[valid, 'pvalue'] <=
                       results.loc[valid, 'pvalue_corrected'] + 1e-10), \
                "Corrected p-values must be >= uncorrected"

    def test_no_correction_preserves_nans(self, spatial_grid_adata, tmp_path):
        """Without spatial_correction, all 6 new columns should be NaN."""
        finder = MarkerFinder(result_path=tmp_path, section='Test')
        finder.find_markers(spatial_grid_adata)

        results = finder.pvalue_result
        new_cols = ['morans_i', 'vif', 'z_corrected',
                    'pvalue_corrected', 'adj_pvalue_corrected']

        for col in new_cols:
            assert col in results.columns, f"Missing column: {col}"
            assert results[col].isna().all(), \
                f"Column {col} should be all NaN without spatial_correction"

        # z_stat should still be present and non-NaN
        assert 'z_stat' in results.columns
        assert results['z_stat'].notna().all()

    def test_csv_columns_present(self, spatial_grid_adata, tmp_path):
        """Output CSVs should have all 18 columns."""
        sc = SpatialCorrection(spatial_grid_adata, k=8)
        finder = MarkerFinder(result_path=tmp_path, section='Test',
                              spatial_correction=sc)
        finder.find_markers(spatial_grid_adata)

        expected_cols = [
            'feature', 'cluster', 'pvalue', 'avg_log2FC', 'abs_avg_log2FC',
            'pct1', 'pct2', 'mean_a', 'mean_b', 'inf_fc', 'adj_pvalue', 'rank',
            'z_stat', 'morans_i', 'vif', 'z_corrected',
            'pvalue_corrected', 'adj_pvalue_corrected',
        ]

        results = finder.pvalue_result
        for col in expected_cols:
            assert col in results.columns, f"Missing column: {col}"

    def test_zero_variance_handled(self, tmp_path):
        """Zero-variance feature should get VIF=1.0, not NaN/inf."""
        np.random.seed(42)
        n = 100
        coords = np.column_stack([np.arange(n) % 10,
                                   np.arange(n) // 10]).astype(np.float32)

        X = np.random.randn(n, 3).astype(np.float32)
        X[:, 2] = 5.0  # constant feature

        adata = ad.AnnData(X=X)
        adata.layers['raw'] = X
        adata.var_names = [f'f{i}' for i in range(3)]
        adata.obs_names = [f'p{i}' for i in range(n)]
        adata.obsm['spatial'] = coords
        adata.obs['leiden'] = pd.Categorical(['0'] * 50 + ['1'] * 50)

        sc = SpatialCorrection(adata, k=8)

        # Zero-variance feature should have NaN Moran's I
        assert np.isnan(sc.morans_i[2])
        # But VIF should be 1.0 (no correction)
        assert sc.vif[2] == 1.0

    def test_build_spatial_weights_shape(self):
        """Weights matrix should be n x n sparse."""
        coords = np.random.rand(100, 2).astype(np.float32)
        W = build_spatial_weights(coords, k=8)

        assert W.shape == (100, 100)
        # Each row should sum to ~1.0 (row-normalized)
        row_sums = np.array(W.sum(axis=1)).flatten()
        np.testing.assert_allclose(row_sums, 1.0, atol=1e-10)

    def test_compute_vif_edge_cases(self):
        """Test VIF computation edge cases."""
        I = np.array([0.0, 0.5, 0.9, -0.3, np.nan, 0.99])
        vif = compute_vif(I)

        # I=0 -> VIF=1
        assert vif[0] == 1.0
        # I=0.5 -> VIF=3.0
        np.testing.assert_allclose(vif[1], 3.0)
        # I=0.9 -> VIF=19.0
        np.testing.assert_allclose(vif[2], 19.0)
        # I=-0.3 -> clamped to 0 -> VIF=1.0
        assert vif[3] == 1.0
        # NaN -> VIF=1.0
        assert vif[4] == 1.0
        # I=0.99 -> VIF=199, capped to 50
        assert vif[5] == 50.0

    def test_spatial_correction_dataframe(self, spatial_grid_adata):
        """to_dataframe should return sorted DataFrame."""
        sc = SpatialCorrection(spatial_grid_adata, k=8)
        df = sc.to_dataframe()

        assert len(df) == 10
        assert list(df.columns) == ['feature', 'morans_i', 'vif']
        # Should be sorted descending by morans_i
        valid = df[df['morans_i'].notna()]
        assert all(valid['morans_i'].iloc[i] >= valid['morans_i'].iloc[i + 1]
                   for i in range(len(valid) - 1))
