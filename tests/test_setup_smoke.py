"""Small file round trips catch missing or incompatible workflow dependencies."""

import numpy as np


def test_viewer_h5ad_round_trip(tmp_path):
    import anndata as ad
    import h5py

    path = tmp_path / 'fixture.h5ad'
    values = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    ad.AnnData(values).write_h5ad(path)
    with h5py.File(path, 'r') as handle:
        np.testing.assert_array_equal(handle['X'][:], values)
    np.testing.assert_array_equal(ad.read_h5ad(path).X, values)


def test_pipeline_imzml_round_trip(tmp_path):
    from pyimzml.ImzMLWriter import ImzMLWriter
    from shared.lib.core.imzml_reader import ImzMLDataset
    from shared.lib.core.ion_image import extract_ion_image

    path = tmp_path / 'fixture.imzML'
    with ImzMLWriter(str(path)) as writer:
        writer.addSpectrum(np.array([100.0, 200.0]),
                           np.array([7.0, 11.0]), (1, 1, 1))
        writer.addSpectrum(np.array([100.0, 200.0]),
                           np.array([13.0, 17.0]), (2, 1, 1))
    dataset = ImzMLDataset(path, ['fixture'])
    try:
        image, errors = extract_ion_image(dataset, 100.0)
        np.testing.assert_array_equal(image, [[7.0, 13.0]])
        np.testing.assert_array_equal(errors, [[0.0, 0.0]])
    finally:
        dataset.parser.m.close()
