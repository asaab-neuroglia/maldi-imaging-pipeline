"""
Tests for SAMI-style normalization functions.
"""

import numpy as np
import pytest
import anndata as ad

from shared.lib.spatial.sami_norm import (
    tic_normalize,
    log_transform,
    sami_normalize,
    normalize_adata,
    pareto_scale,
    zscore_scale,
    range_scale,
    add_prevalence_abundance,
    filter_adata,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def simple_matrix():
    """Simple 4x3 matrix for testing."""
    return np.array([
        [10.0, 20.0, 30.0],
        [5.0, 10.0, 15.0],
        [0.0, 0.0, 0.0],      # Zero row (edge case)
        [100.0, 0.0, 0.0],    # Single non-zero value
    ], dtype=np.float64)


@pytest.fixture
def simple_adata(simple_matrix):
    """Simple AnnData for testing."""
    adata = ad.AnnData(X=simple_matrix)
    adata.obs_names = [f'pixel_{i}' for i in range(4)]
    adata.var_names = ['feature_A', 'feature_B', 'feature_C']
    adata.obsm['spatial'] = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    return adata


# ---------------------------------------------------------------------------
# TIC Normalization Tests
# ---------------------------------------------------------------------------

class TestTicNormalize:

    def test_row_sums_equal_target(self, simple_matrix):
        """After TIC normalization, each row should sum to target_sum."""
        result = tic_normalize(simple_matrix, target_sum=1.0)

        # Non-zero rows should sum to 1.0
        assert np.isclose(result[0].sum(), 1.0)
        assert np.isclose(result[1].sum(), 1.0)
        assert np.isclose(result[3].sum(), 1.0)

        # Zero row stays zero
        assert result[2].sum() == 0.0

    def test_preserves_proportions(self, simple_matrix):
        """TIC normalization should preserve within-row proportions."""
        result = tic_normalize(simple_matrix, target_sum=1.0)

        # Row 0: [10, 20, 30] -> ratios 1:2:3
        assert np.isclose(result[0, 1] / result[0, 0], 2.0)
        assert np.isclose(result[0, 2] / result[0, 0], 3.0)

    def test_custom_target_sum(self, simple_matrix):
        """TIC normalization with custom target sum."""
        result = tic_normalize(simple_matrix, target_sum=100.0)

        assert np.isclose(result[0].sum(), 100.0)
        assert np.isclose(result[1].sum(), 100.0)

    def test_handles_zero_rows(self):
        """Zero rows should remain zero (no division by zero)."""
        X = np.zeros((3, 4))
        result = tic_normalize(X)

        assert np.all(result == 0.0)
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))


# ---------------------------------------------------------------------------
# Log Transform Tests
# ---------------------------------------------------------------------------

class TestLogTransform:

    def test_log2_transform(self):
        """Log2 transformation with pseudocount=1."""
        X = np.array([[0.0, 1.0, 3.0, 7.0]])
        result = log_transform(X, base=2, pseudocount=1)

        # log2(0+1) = 0, log2(1+1) = 1, log2(3+1) = 2, log2(7+1) = 3
        expected = np.array([[0.0, 1.0, 2.0, 3.0]])
        np.testing.assert_array_almost_equal(result, expected)

    def test_log10_transform(self):
        """Log10 transformation."""
        X = np.array([[0.0, 9.0, 99.0]])
        result = log_transform(X, base=10, pseudocount=1)

        # log10(0+1) = 0, log10(9+1) = 1, log10(99+1) = 2
        expected = np.array([[0.0, 1.0, 2.0]])
        np.testing.assert_array_almost_equal(result, expected)

    def test_zero_values_become_zero(self):
        """Zero values should become zero after log(0+1)."""
        X = np.zeros((5, 5))
        result = log_transform(X, base=2, pseudocount=1)

        np.testing.assert_array_equal(result, np.zeros((5, 5)))

    def test_natural_log(self):
        """Natural log transformation."""
        X = np.array([[np.e - 1]])  # e - 1
        result = log_transform(X, base=np.e, pseudocount=1)

        # ln(e-1+1) = ln(e) = 1
        assert np.isclose(result[0, 0], 1.0)


# ---------------------------------------------------------------------------
# SAMI Normalize (TIC + Log2) Tests
# ---------------------------------------------------------------------------

class TestSamiNormalize:

    def test_combines_tic_and_log2(self, simple_matrix):
        """SAMI normalization should apply TIC then log2."""
        result = sami_normalize(simple_matrix, target_sum=1.0, log_base=2, pseudocount=1)

        # Manual calculation for row 0: [10, 20, 30] / 60 = [1/6, 1/3, 1/2]
        # Then log2([1/6+1, 1/3+1, 1/2+1]) = log2([7/6, 4/3, 3/2])
        tic_row0 = simple_matrix[0] / simple_matrix[0].sum()
        expected_row0 = np.log2(tic_row0 + 1)

        np.testing.assert_array_almost_equal(result[0], expected_row0)

    def test_output_shape_preserved(self, simple_matrix):
        """Output shape should match input."""
        result = sami_normalize(simple_matrix)
        assert result.shape == simple_matrix.shape


# ---------------------------------------------------------------------------
# Alternative Scaling Tests
# ---------------------------------------------------------------------------

class TestParetoScale:

    def test_centers_data(self):
        """Pareto scaling should center the data."""
        X = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        result = pareto_scale(X)

        # Column means should be ~0
        np.testing.assert_array_almost_equal(result.mean(axis=0), [0.0, 0.0])

    def test_divides_by_sqrt_std(self):
        """Pareto scaling divides by sqrt(std), not std."""
        X = np.array([[0.0], [2.0], [4.0]])  # mean=2, std=sqrt(8/3)
        result = pareto_scale(X)

        std = np.std(X[:, 0])
        sqrt_std = np.sqrt(std)
        expected = (X[:, 0] - 2.0) / sqrt_std

        np.testing.assert_array_almost_equal(result[:, 0], expected)

    def test_handles_zero_variance(self):
        """Zero-variance columns should not cause division by zero."""
        X = np.array([[5.0, 1.0], [5.0, 2.0], [5.0, 3.0]])  # First col is constant
        result = pareto_scale(X)

        # First column: all same value, should become zeros after centering
        assert np.all(result[:, 0] == 0.0)
        assert not np.any(np.isnan(result))
        assert not np.any(np.isinf(result))


class TestZscoreScale:

    def test_unit_variance(self):
        """Z-score scaling should produce unit variance."""
        X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0], [4.0, 40.0]])
        result = zscore_scale(X)

        # Each column should have std ~1 (using population std)
        np.testing.assert_array_almost_equal(result.std(axis=0), [1.0, 1.0])


class TestRangeScale:

    def test_range_scaling(self):
        """Range scaling divides by (max - min)."""
        X = np.array([[0.0], [5.0], [10.0]])  # mean=5, range=10
        result = range_scale(X)

        # (X - mean) / range = ([0,5,10] - 5) / 10 = [-0.5, 0, 0.5]
        expected = np.array([[-0.5], [0.0], [0.5]])
        np.testing.assert_array_almost_equal(result, expected)


# ---------------------------------------------------------------------------
# AnnData Normalization Tests
# ---------------------------------------------------------------------------

class TestNormalizeAdata:

    def test_stores_raw_in_layers(self, simple_adata):
        """Normalization should store raw data in layers."""
        original_X = simple_adata.X.copy()
        normalize_adata(simple_adata, method='sami', inplace=True)

        assert 'raw' in simple_adata.layers
        np.testing.assert_array_equal(simple_adata.layers['raw'], original_X)

    def test_records_normalization_params(self, simple_adata):
        """Normalization parameters should be recorded in uns."""
        normalize_adata(simple_adata, method='sami', target_sum=1.0, log_base=2, inplace=True)

        assert 'normalization' in simple_adata.uns
        assert simple_adata.uns['normalization']['method'] == 'sami'
        assert simple_adata.uns['normalization']['target_sum'] == 1.0
        assert simple_adata.uns['normalization']['log_base'] == 2

    def test_inplace_false_returns_copy(self, simple_adata):
        """When inplace=False, should return a new AnnData."""
        original_X = simple_adata.X.copy()
        result = normalize_adata(simple_adata, method='sami', inplace=False)

        # Original should be unchanged
        np.testing.assert_array_equal(simple_adata.X, original_X)

        # Result should be different
        assert result is not simple_adata
        assert not np.array_equal(result.X, original_X)

    def test_unknown_method_raises(self, simple_adata):
        """Unknown normalization method should raise ValueError."""
        with pytest.raises(ValueError, match="Unknown normalization method"):
            normalize_adata(simple_adata, method='invalid_method')

    def test_all_methods_run(self, simple_adata):
        """All normalization methods should run without error."""
        methods = ['sami', 'tic', 'log', 'pareto', 'zscore', 'range']

        for method in methods:
            adata_copy = simple_adata.copy()
            result = normalize_adata(adata_copy, method=method, inplace=True)
            assert result is adata_copy
            assert not np.any(np.isnan(result.X))


# ---------------------------------------------------------------------------
# Prevalence/Abundance Tests
# ---------------------------------------------------------------------------

class TestAddPrevalenceAbundance:

    def test_abundance_calculation(self):
        """Abundance = fraction of features detected per pixel."""
        X = np.array([
            [1.0, 1.0, 1.0, 0.0],  # 3/4 = 0.75
            [1.0, 0.0, 0.0, 0.0],  # 1/4 = 0.25
            [0.0, 0.0, 0.0, 0.0],  # 0/4 = 0.0
        ])
        adata = ad.AnnData(X=X)
        add_prevalence_abundance(adata)

        expected_abundance = [0.75, 0.25, 0.0]
        np.testing.assert_array_almost_equal(adata.obs['abundance'], expected_abundance)

    def test_prevalence_calculation(self):
        """Prevalence = fraction of pixels with signal per feature."""
        X = np.array([
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
        ])
        adata = ad.AnnData(X=X)
        add_prevalence_abundance(adata)

        expected_prevalence = [0.75, 0.25, 0.0]  # 3/4, 1/4, 0/4
        np.testing.assert_array_almost_equal(adata.var['prevalence'], expected_prevalence)


class TestFilterAdata:

    def test_filters_by_abundance(self):
        """Should filter pixels with low abundance."""
        X = np.array([
            [1.0, 1.0, 1.0, 1.0],  # abundance = 1.0
            [1.0, 0.0, 0.0, 0.0],  # abundance = 0.25
            [0.0, 0.0, 0.0, 0.0],  # abundance = 0.0
        ])
        adata = ad.AnnData(X=X)

        result = filter_adata(adata, min_abundance=0.5, min_prevalence=0.0)

        assert result.shape[0] == 1  # Only first pixel passes

    def test_filters_by_prevalence(self):
        """Should filter features with low prevalence."""
        X = np.array([
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
        ])
        adata = ad.AnnData(X=X)

        result = filter_adata(adata, min_abundance=0.0, min_prevalence=0.5)

        assert result.shape[1] == 1  # Only first feature passes (prevalence=1.0)
