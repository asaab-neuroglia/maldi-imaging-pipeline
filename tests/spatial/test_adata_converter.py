"""
Tests for HDF5 to AnnData conversion.
"""

import hashlib
import json

import numpy as np
import pytest
import h5py

from shared.lib.core import feature_matrix_guard
from shared.lib.spatial.adata_converter import (
    h5_to_adata,
    h5_to_adata_combined,
    load_feature_matrix_h5,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def mock_h5_path(tmp_path, monkeypatch):
    """Create a mock HDF5 feature matrix file, stamped with a metabolite list pinned in a temporary manifest."""
    h5_path = tmp_path / "test_feature_matrix.h5"

    # The guard accepts a matrix only when its list stamp equals the pin of that list in the preservation manifest.
    # The fixture provides a list file and a manifest under tmp_path and points the guard at them; the guard itself
    # runs unchanged.
    list_rel = feature_matrix_guard.EXTRACTION_LISTS[0]
    list_file = tmp_path / list_rel
    list_file.parent.mkdir(parents=True)
    list_file.write_bytes(b"test metabolite list")
    list_sha = hashlib.sha256(list_file.read_bytes()).hexdigest()
    manifest = tmp_path / "config" / "preservation_manifest.json"
    manifest.write_text(json.dumps({"entries": [{"path": list_rel, "sha256": list_sha}]}))
    monkeypatch.setattr(feature_matrix_guard, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(feature_matrix_guard, "MANIFEST", manifest)

    n_features = 10
    sections = ['P5', 'P10', 'P21']

    with h5py.File(h5_path, 'w') as f:
        # Root attributes
        f.attrs['dataset_name'] = 'TestDataset'
        f.attrs['tolerance_ppm'] = 10.0
        f.attrs['pixel_size_um'] = 20.0
        f.attrs['grid_shape'] = [100, 200]
        f.attrs['section_names'] = sections
        f.attrs['n_metabolites_total'] = 5
        f.attrs['n_features_total'] = 10
        f.attrs['n_features_kept'] = 10
        f.attrs['n_unique_metabolites'] = 5
        f.attrs['metabolite_list_path'] = list_rel
        f.attrs['metabolite_list_sha256'] = list_sha

        # Per-section data
        for i, section in enumerate(sections):
            n_pixels = 50 + i * 10  # Different sizes per section
            grp = f.create_group(section)

            # Random intensities
            intensities = np.random.rand(n_pixels, n_features).astype(np.float32)
            grp.create_dataset('intensities', data=intensities)

            # Unique coordinates within each section. Coordinates intentionally
            # recur across sections to exercise section-qualified combined IDs.
            linear = np.arange(n_pixels, dtype=np.int32)
            coords = np.column_stack([
                linear // 200,
                linear % 200,
            ]).astype(np.int32)
            grp.create_dataset('coordinates', data=coords)

            grp.attrs['n_pixels'] = n_pixels
            grp.attrs['n_features'] = n_features

        # Feature metadata
        feat_grp = f.create_group('features')
        feature_names = [f'Metabolite_{i} [M-H]-' for i in range(5)] + \
                        [f'Metabolite_{i} [M+Cl]-' for i in range(5)]
        metabolite_names = [f'Metabolite_{i}' for i in range(5)] * 2
        adducts = ['[M-H]-'] * 5 + ['[M+Cl]-'] * 5

        feat_grp.create_dataset('names', data=feature_names)
        feat_grp.create_dataset('metabolite_names', data=metabolite_names)
        feat_grp.create_dataset('adduct', data=adducts)
        feat_grp.create_dataset('mz', data=np.arange(100, 110, dtype=np.float64))
        feat_grp.create_dataset('neutral_mass', data=np.arange(99, 109, dtype=np.float64))
        feat_grp.create_dataset('coverage_by_section',
                               data=np.random.rand(len(sections), n_features).astype(np.float32))

    return h5_path


# ---------------------------------------------------------------------------
# h5_to_adata Tests
# ---------------------------------------------------------------------------

class TestH5ToAdata:

    def test_loads_single_section(self, mock_h5_path):
        """Should load a single section from HDF5."""
        adata = h5_to_adata(mock_h5_path, 'P5')

        assert adata is not None
        assert adata.shape[0] == 50  # n_pixels for P5
        assert adata.shape[1] == 10  # n_features

    def test_creates_obsindex(self, mock_h5_path):
        """Should create obsindex from coordinates."""
        adata = h5_to_adata(mock_h5_path, 'P5')

        # obsindex should be in format "{row}x{col}"
        assert 'obsindex' in adata.obs.columns
        assert all('x' in idx for idx in adata.obs['obsindex'])

    def test_stores_spatial_coordinates(self, mock_h5_path):
        """Should store spatial coordinates in obsm."""
        adata = h5_to_adata(mock_h5_path, 'P5')

        assert 'spatial' in adata.obsm
        assert 'spatial_rowcol' in adata.obsm
        assert adata.obsm['spatial'].shape == (50, 2)

    def test_spatial_coordinates_swapped(self, mock_h5_path):
        """Spatial coords should be [col, row] for scanpy compatibility."""
        # Create known coordinates
        h5_path = mock_h5_path.parent / "known_coords.h5"

        with h5py.File(mock_h5_path, 'r') as src, h5py.File(h5_path, 'w') as dst:
            # Copy structure
            for key in src.attrs:
                dst.attrs[key] = src.attrs[key]
            dst.attrs['section_names'] = ['P5']

            grp = dst.create_group('P5')
            grp.create_dataset('intensities', data=np.ones((3, 10), dtype=np.float32))
            # Known coords: [row, col]
            coords = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.int32)
            grp.create_dataset('coordinates', data=coords)
            grp.attrs['n_pixels'] = 3
            grp.attrs['n_features'] = 10

            # Copy features
            src.copy('features', dst)

        adata = h5_to_adata(h5_path, 'P5')

        # obsm['spatial'] should be [col, row] = [20, 10], [40, 30], [60, 50]
        expected_spatial = np.array([[20, 10], [40, 30], [60, 50]], dtype=np.float32)
        np.testing.assert_array_equal(adata.obsm['spatial'], expected_spatial)

        # obsm['spatial_rowcol'] should be original [row, col]
        expected_rowcol = np.array([[10, 20], [30, 40], [50, 60]], dtype=np.int32)
        np.testing.assert_array_equal(adata.obsm['spatial_rowcol'], expected_rowcol)

    def test_loads_feature_metadata(self, mock_h5_path):
        """Should load feature metadata into var."""
        adata = h5_to_adata(mock_h5_path, 'P5')

        assert 'name' in adata.var.columns
        assert 'metabolite' in adata.var.columns
        assert 'adduct' in adata.var.columns
        assert 'mz' in adata.var.columns
        assert 'neutral_mass' in adata.var.columns
        assert 'coverage' in adata.var.columns

    def test_stores_metadata_in_uns(self, mock_h5_path):
        """Should store dataset metadata in uns."""
        adata = h5_to_adata(mock_h5_path, 'P5')

        assert 'spatial_metadata' in adata.uns
        assert adata.uns['spatial_metadata']['dataset_name'] == 'TestDataset'
        assert adata.uns['spatial_metadata']['tolerance_ppm'] == 10.0
        assert adata.uns['spatial_metadata']['pixel_size_um'] == 20.0

    def test_invalid_section_raises(self, mock_h5_path):
        """Should raise ValueError for invalid section."""
        with pytest.raises(ValueError, match="Section 'P60' not found"):
            h5_to_adata(mock_h5_path, 'P60')

    def test_missing_file_raises(self, tmp_path):
        """Should raise FileNotFoundError for missing file."""
        with pytest.raises(FileNotFoundError):
            h5_to_adata(tmp_path / "nonexistent.h5", 'P5')

    def test_duplicate_coordinates_raise(self, mock_h5_path):
        """A section cannot map multiple pixels to the same observation ID."""
        with h5py.File(mock_h5_path, 'r+') as f:
            coords = f['P5']['coordinates'][:]
            coords[1] = coords[0]
            f['P5']['coordinates'][:] = coords

        with pytest.raises(ValueError, match="duplicate spatial coordinates"):
            h5_to_adata(mock_h5_path, 'P5')


# ---------------------------------------------------------------------------
# h5_to_adata_combined Tests
# ---------------------------------------------------------------------------

class TestH5ToAdataCombined:

    def test_combines_multiple_sections(self, mock_h5_path):
        """Should combine multiple sections."""
        adata = h5_to_adata_combined(mock_h5_path, sections=['P5', 'P10'])

        # P5 has 50 pixels, P10 has 60 pixels
        assert adata.shape[0] == 50 + 60
        assert adata.shape[1] == 10  # features unchanged

    def test_all_sections_by_default(self, mock_h5_path):
        """Should use all sections if none specified."""
        adata = h5_to_adata_combined(mock_h5_path, sections=None)

        # P5=50, P10=60, P21=70
        assert adata.shape[0] == 50 + 60 + 70

    def test_section_labels_preserved(self, mock_h5_path):
        """Combined adata should have section labels in obs."""
        adata = h5_to_adata_combined(mock_h5_path, sections=['P5', 'P10'])

        assert 'section' in adata.obs.columns
        assert set(adata.obs['section'].unique()) == {'P5', 'P10'}

    def test_observation_ids_are_section_qualified_and_unique(self, mock_h5_path):
        """Overlapping section coordinates should retain deterministic IDs."""
        adata = h5_to_adata_combined(mock_h5_path, sections=['P5', 'P10'])

        assert adata.obs_names.is_unique
        assert 'P5:0x0' in adata.obs_names
        assert 'P10:0x0' in adata.obs_names
        assert adata.obs.loc['P5:0x0', 'obsindex'] == '0x0'
        assert adata.obs.loc['P10:0x0', 'obsindex'] == '0x0'

    def test_invalid_section_raises(self, mock_h5_path):
        """Should raise ValueError for invalid section in list."""
        with pytest.raises(ValueError, match="Sections not found"):
            h5_to_adata_combined(mock_h5_path, sections=['P5', 'InvalidSection'])


# ---------------------------------------------------------------------------
# load_feature_matrix_h5 Tests
# ---------------------------------------------------------------------------

class TestLoadFeatureMatrixH5:

    def test_returns_info_dict(self, mock_h5_path):
        """Should return dictionary with dataset info."""
        info = load_feature_matrix_h5(mock_h5_path)

        assert isinstance(info, dict)
        assert info['dataset_name'] == 'TestDataset'
        assert info['tolerance_ppm'] == 10.0
        assert info['pixel_size_um'] == 20.0

    def test_counts_adduct_types(self, mock_h5_path):
        """Should count features by adduct type."""
        info = load_feature_matrix_h5(mock_h5_path)

        assert info['n_deprot_features'] == 5
        assert info['n_chlor_features'] == 5

    def test_section_info(self, mock_h5_path):
        """Should include per-section statistics."""
        info = load_feature_matrix_h5(mock_h5_path)

        assert 'sections' in info
        assert 'P5' in info['sections']
        assert info['sections']['P5']['n_pixels'] == 50
        assert info['sections']['P10']['n_pixels'] == 60
