"""
Tests for Leiden clustering pipeline.
"""

import numpy as np
import pytest
import anndata as ad

from shared.lib.spatial.leiden_pipeline import (
    LeidenClustering,
    run_leiden_resolution_sweep,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_normalized_adata():
    """Create a mock normalized AnnData for clustering tests.

    Creates 3 distinct clusters in feature space for reliable clustering.
    """
    np.random.seed(42)

    n_pixels_per_cluster = 100
    n_features = 20

    # Create 3 distinct clusters in feature space
    cluster1 = np.random.randn(n_pixels_per_cluster, n_features) + np.array([5, 0] + [0]*(n_features-2))
    cluster2 = np.random.randn(n_pixels_per_cluster, n_features) + np.array([0, 5] + [0]*(n_features-2))
    cluster3 = np.random.randn(n_pixels_per_cluster, n_features) + np.array([-5, -5] + [0]*(n_features-2))

    X = np.vstack([cluster1, cluster2, cluster3]).astype(np.float32)

    # Create spatial coordinates (grid layout)
    n_total = n_pixels_per_cluster * 3
    coords = np.column_stack([
        np.arange(n_total) % 30,  # x
        np.arange(n_total) // 30  # y
    ]).astype(np.float32)

    adata = ad.AnnData(X=X)
    adata.obs_names = [f'pixel_{i}' for i in range(n_total)]
    adata.var_names = [f'feature_{i}' for i in range(n_features)]
    adata.obsm['spatial'] = coords

    return adata


@pytest.fixture
def clustering_instance(tmp_path):
    """Create a LeidenClustering instance."""
    return LeidenClustering(
        result_path=tmp_path / 'leiden_results',
        section='TestSection',
        resolution=1.0,
        n_pcs=10,
        n_neighbors=15,
        random_state=42,
    )


# ---------------------------------------------------------------------------
# LeidenClustering Initialization Tests
# ---------------------------------------------------------------------------

class TestLeidenClusteringInit:

    def test_creates_output_directory(self, tmp_path):
        """Should create the result_path directory."""
        result_path = tmp_path / 'new_dir' / 'leiden'

        LeidenClustering(
            result_path=result_path,
            section='P5',
            resolution=1.0,
        )

        assert result_path.exists()

    def test_resolution_rounding(self, tmp_path):
        """Resolution should be rounded to 2 decimal places."""
        leiden = LeidenClustering(
            result_path=tmp_path,
            section='P5',
            resolution=1.4567,
        )

        assert leiden.resolution == 1.46

    def test_h5ad_path_property(self, tmp_path):
        """h5ad_path should follow naming convention."""
        leiden = LeidenClustering(
            result_path=tmp_path,
            section='P5',
            resolution=1.4,
        )

        expected = tmp_path / 'P5_res1.4.h5ad'
        assert leiden.h5ad_path == expected


# ---------------------------------------------------------------------------
# Clustering Run Tests
# ---------------------------------------------------------------------------

class TestLeidenRun:

    def test_adds_leiden_labels(self, mock_normalized_adata, clustering_instance):
        """Running clustering should add leiden labels to obs."""
        result = clustering_instance.run(mock_normalized_adata, save=False)

        assert 'leiden' in result.obs.columns
        assert len(result.obs['leiden'].unique()) >= 2  # At least 2 clusters

    def test_adds_pca(self, mock_normalized_adata, clustering_instance):
        """Running clustering should add PCA to obsm."""
        result = clustering_instance.run(mock_normalized_adata, save=False)

        assert 'X_pca' in result.obsm
        assert result.obsm['X_pca'].shape[0] == mock_normalized_adata.shape[0]

    def test_adds_umap(self, mock_normalized_adata, clustering_instance):
        """Running clustering should add UMAP to obsm."""
        result = clustering_instance.run(mock_normalized_adata, save=False)

        assert 'X_umap' in result.obsm
        assert result.obsm['X_umap'].shape == (mock_normalized_adata.shape[0], 2)

    def test_stores_leiden_params(self, mock_normalized_adata, clustering_instance):
        """Should store clustering parameters in uns."""
        result = clustering_instance.run(mock_normalized_adata, save=False)

        assert 'leiden_params' in result.uns
        assert result.uns['leiden_params']['resolution'] == 1.0
        assert result.uns['leiden_params']['n_pcs'] <= 10
        assert 'silhouette_score' in result.uns['leiden_params']

    def test_saves_h5ad_when_requested(self, mock_normalized_adata, clustering_instance):
        """Should save h5ad file when save=True."""
        clustering_instance.run(mock_normalized_adata, save=True)

        assert clustering_instance.h5ad_path.exists()

    def test_stores_adata_in_instance(self, mock_normalized_adata, clustering_instance):
        """Should store adata in self.adata after run."""
        clustering_instance.run(mock_normalized_adata, save=False)

        assert clustering_instance.adata is not None
        assert 'leiden' in clustering_instance.adata.obs.columns


# ---------------------------------------------------------------------------
# Silhouette Score Tests
# ---------------------------------------------------------------------------

class TestSilhouetteScore:

    def test_computes_silhouette(self, mock_normalized_adata, clustering_instance):
        """Should compute silhouette score after clustering."""
        clustering_instance.run(mock_normalized_adata, save=False)

        score = clustering_instance.compute_silhouette()

        assert isinstance(score, float)
        assert -1 <= score <= 1

    def test_silhouette_for_distinct_clusters(self, mock_normalized_adata, clustering_instance):
        """Well-separated clusters should have positive silhouette."""
        clustering_instance.run(mock_normalized_adata, save=False)

        score = clustering_instance.compute_silhouette()

        # With well-separated mock data, expect positive score
        assert score > 0

    def test_silhouette_single_cluster_returns_zero(self, clustering_instance):
        """Single cluster should return 0 silhouette score."""
        import scanpy as sc

        # Create random data (PCA needs variance) but assign all to single cluster
        np.random.seed(42)
        adata = ad.AnnData(X=np.random.rand(100, 10).astype(np.float32))
        adata.obsm['spatial'] = np.random.rand(100, 2).astype(np.float32)

        # Run PCA to create X_pca
        sc.pp.pca(adata)

        # Manually assign all pixels to single cluster
        adata.obs['leiden'] = '0'
        adata.obs['leiden'] = adata.obs['leiden'].astype('category')

        clustering_instance.adata = adata

        score = clustering_instance.compute_silhouette()
        assert score == 0.0

    def test_raises_without_adata(self, clustering_instance):
        """Should raise if no adata available."""
        with pytest.raises(ValueError, match="No AnnData available"):
            clustering_instance.compute_silhouette()


# ---------------------------------------------------------------------------
# Load/Save Tests
# ---------------------------------------------------------------------------

class TestLoadSave:

    def test_load_restores_adata(self, mock_normalized_adata, clustering_instance):
        """Load should restore previously saved adata."""
        # Run and save
        clustering_instance.run(mock_normalized_adata, save=True)
        n_clusters_original = clustering_instance.adata.obs['leiden'].nunique()

        # Clear and reload
        clustering_instance.adata = None
        clustering_instance.load()

        assert clustering_instance.adata is not None
        assert clustering_instance.adata.obs['leiden'].nunique() == n_clusters_original

    def test_load_raises_if_no_file(self, clustering_instance):
        """Load should raise if file doesn't exist."""
        with pytest.raises(FileNotFoundError):
            clustering_instance.load()


# ---------------------------------------------------------------------------
# Resolution Sweep Tests
# ---------------------------------------------------------------------------

class TestResolutionSweep:

    def test_returns_dataframe(self, mock_normalized_adata, tmp_path):
        """Resolution sweep should return a DataFrame."""
        results = run_leiden_resolution_sweep(
            adata=mock_normalized_adata,
            result_path=tmp_path,
            section='TestSection',
            resolutions=[0.5, 1.0],
            save_plots=False,
        )

        assert hasattr(results, 'columns')
        assert 'resolution' in results.columns
        assert 'n_clusters' in results.columns
        assert 'silhouette_score' in results.columns

    def test_tests_all_resolutions(self, mock_normalized_adata, tmp_path):
        """Should test all specified resolutions."""
        resolutions = [0.5, 1.0, 1.5]

        results = run_leiden_resolution_sweep(
            adata=mock_normalized_adata,
            result_path=tmp_path,
            section='TestSection',
            resolutions=resolutions,
            save_plots=False,
        )

        assert len(results) == len(resolutions)
        assert list(results['resolution']) == resolutions

    def test_saves_summary_csv(self, mock_normalized_adata, tmp_path):
        """Should save resolution sweep summary to CSV."""
        run_leiden_resolution_sweep(
            adata=mock_normalized_adata,
            result_path=tmp_path,
            section='TestSection',
            resolutions=[0.5, 1.0],
            save_plots=False,
        )

        summary_path = tmp_path / 'TestSection_resolution_sweep.csv'
        assert summary_path.exists()

    def test_higher_resolution_more_clusters(self, mock_normalized_adata, tmp_path):
        """Higher resolution should generally produce more clusters."""
        results = run_leiden_resolution_sweep(
            adata=mock_normalized_adata,
            result_path=tmp_path,
            section='TestSection',
            resolutions=[0.1, 2.0],
            save_plots=False,
        )

        low_res_clusters = results[results['resolution'] == 0.1]['n_clusters'].iloc[0]
        high_res_clusters = results[results['resolution'] == 2.0]['n_clusters'].iloc[0]

        assert high_res_clusters >= low_res_clusters
