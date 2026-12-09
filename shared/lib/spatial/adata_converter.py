"""
Convert HDF5 feature matrices to AnnData format for SAMI/scanpy analysis.

Provides bridge between the existing build_feature_matrix.py output (HDF5)
and the scanpy ecosystem used by the SAMI workflow (Clarke et al. 2025).

The HDF5 structure produced by build_feature_matrix.py:
    {dataset}_feature_matrix.h5
    ├── {section}/
    │   ├── intensities   (n_pixels, n_features) float32
    │   └── coordinates   (n_pixels, 2) int32 [row, col]
    ├── features/
    │   ├── names, metabolite_names, adduct, mz, neutral_mass
    │   └── coverage_by_section (n_sections, n_features) float32
    └── attrs: dataset_name, tolerance_ppm, pixel_size_um, etc.

The target AnnData structure for scanpy:
    adata.X = intensities (n_pixels, n_features)
    adata.obs = pixel metadata (section, obsindex)
    adata.obsm['spatial'] = coordinates (n_pixels, 2)
    adata.var = feature metadata (name, metabolite, adduct, mz)

Usage:
    from shared.lib.spatial.adata_converter import h5_to_adata

    # Single section
    adata = h5_to_adata('shared/outputs/feature_matrices/dataset_a_feature_matrix.h5', 'P5')

    # Combined sections
    adata = h5_to_adata_combined(
        'shared/outputs/feature_matrices/dataset_a_feature_matrix.h5',
        sections=['P5', 'P10', 'P21', 'P60']
    )
"""

from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd

from shared.lib.core.feature_matrix_guard import check_feature_matrix


def h5_to_adata(h5_path, section):
    """Convert a single section from HDF5 feature matrix to AnnData.

    Parameters
    ----------
    h5_path : str or Path
        Path to HDF5 feature matrix file.
    section : str
        Section name (e.g., 'P5', 'P10', 'P21', 'P60').

    Returns
    -------
    adata : anndata.AnnData
        AnnData object with:
        - X: intensity matrix (n_pixels, n_features)
        - obs: pixel metadata with 'section' and 'obsindex' columns
        - obsm['spatial']: coordinates (n_pixels, 2) as [col, row] for scanpy
        - var: feature metadata with name, metabolite, adduct, mz columns
        - uns: dataset metadata (tolerance_ppm, pixel_size_um, etc.)
    """
    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
    check_feature_matrix(h5_path)   # refuse stale-list matrices (2026-10-29)

    with h5py.File(h5_path, 'r') as f:
        # Check section exists
        section_names = list(f.attrs['section_names'])
        if section not in section_names:
            raise ValueError(
                f"Section '{section}' not found. Available: {section_names}"
            )

        # Load intensities and coordinates
        intensities = f[section]['intensities'][:]  # (n_pixels, n_features)
        coords = f[section]['coordinates'][:]       # (n_pixels, 2) as [row, col]

        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(
                f"Section '{section}' coordinates must have shape (n_pixels, 2); "
                f"got {coords.shape}"
            )
        if coords.shape[0] != intensities.shape[0]:
            raise ValueError(
                f"Section '{section}' has {intensities.shape[0]} intensity rows "
                f"but {coords.shape[0]} coordinate rows"
            )
        if np.unique(coords, axis=0).shape[0] != coords.shape[0]:
            raise ValueError(
                f"Section '{section}' has duplicate spatial coordinates; "
                "pixel observation IDs must be unique within a section"
            )

        # Load feature metadata
        feat_grp = f['features']
        feature_names = [s.decode() if isinstance(s, bytes) else s
                         for s in feat_grp['names'][:]]
        metabolite_names = [s.decode() if isinstance(s, bytes) else s
                            for s in feat_grp['metabolite_names'][:]]
        adducts = [s.decode() if isinstance(s, bytes) else s
                   for s in feat_grp['adduct'][:]]
        mz_values = feat_grp['mz'][:]
        neutral_masses = feat_grp['neutral_mass'][:]

        # Get section index for coverage
        section_idx = section_names.index(section)
        coverage = feat_grp['coverage_by_section'][section_idx, :]

        # Load matrix contamination data if available
        has_matrix_data = 'matrix_tissue_ratio' in feat_grp
        if has_matrix_data:
            matrix_ratio = feat_grp['matrix_tissue_ratio'][:]
            is_contaminated = feat_grp['is_matrix_contaminated'][:]
            matrix_ratio_threshold = feat_grp.attrs.get('matrix_ratio_threshold', 0.5)
        else:
            matrix_ratio = None
            is_contaminated = None
            matrix_ratio_threshold = None

        # Load dataset metadata
        metadata = {
            'dataset_name': f.attrs['dataset_name'],
            'tolerance_ppm': float(f.attrs['tolerance_ppm']),
            'pixel_size_um': float(f.attrs['pixel_size_um']),
            'grid_shape': list(f.attrs['grid_shape']),
            'section_names': section_names,
            'h5_path': str(h5_path),
            'has_matrix_contamination_data': has_matrix_data,
        }
        if has_matrix_data:
            metadata['matrix_ratio_threshold'] = matrix_ratio_threshold

    n_pixels = intensities.shape[0]

    # Build obs DataFrame
    # obsindex format: "{row}x{col}" following SAMI convention
    obsindex = [f"{r}x{c}" for r, c in coords]
    obs = pd.DataFrame({
        'section': [section] * n_pixels,
        'obsindex': obsindex,
    })
    obs.index = obsindex

    # Build var DataFrame
    var_data = {
        'name': feature_names,
        'metabolite': metabolite_names,
        'adduct': adducts,
        'mz': mz_values,
        'neutral_mass': neutral_masses,
        'coverage': coverage,
    }

    # Add matrix contamination data if available
    if matrix_ratio is not None:
        var_data['matrix_tissue_ratio'] = matrix_ratio
        var_data['is_matrix_contaminated'] = is_contaminated

    var = pd.DataFrame(var_data)
    var.index = feature_names

    # Build AnnData
    adata = ad.AnnData(
        X=intensities,
        obs=obs,
        var=var,
    )

    # Store spatial coordinates in obsm
    # scanpy.pl.spatial expects [x, y] which is [col, row]
    adata.obsm['spatial'] = coords[:, ::-1].astype(np.float32)  # [row, col] -> [col, row]

    # Store original [row, col] coordinates for reference
    adata.obsm['spatial_rowcol'] = coords.astype(np.int32)

    # Store metadata in uns
    adata.uns['spatial_metadata'] = metadata

    return adata


def h5_to_adata_combined(h5_path, sections=None):
    """Convert multiple sections from HDF5 to a combined AnnData.

    Parameters
    ----------
    h5_path : str or Path
        Path to HDF5 feature matrix file.
    sections : list[str] or None
        Sections to include. If None, uses all sections in the file.

    Returns
    -------
    adata : anndata.AnnData
        Combined AnnData with all sections. The 'section' column in obs
        identifies which section each pixel belongs to.

    Notes
    -----
    For multi-section analysis, Harmony batch correction can be applied
    using scanpy.external.pp.harmony_integrate(adata, key='section').
    """
    h5_path = Path(h5_path)
    if not h5_path.exists():
        raise FileNotFoundError(f"HDF5 file not found: {h5_path}")
    check_feature_matrix(h5_path)   # refuse stale-list matrices (2026-10-29)

    # Get available sections
    with h5py.File(h5_path, 'r') as f:
        available_sections = list(f.attrs['section_names'])

    if sections is None:
        sections = available_sections
    else:
        # Validate requested sections
        missing = set(sections) - set(available_sections)
        if missing:
            raise ValueError(
                f"Sections not found: {missing}. Available: {available_sections}"
            )

    # Load each section and concatenate
    adata_list = []
    for section in sections:
        adata_section = h5_to_adata(h5_path, section)
        # Coordinate-derived IDs can legitimately recur across sections. Prefix
        # before concatenation so IDs remain semantic and deterministic rather
        # than relying on AnnData's order-dependent "-1" suffixes.
        adata_section.obs_names = [
            f"{section}:{obsindex}" for obsindex in adata_section.obs_names
        ]
        adata_list.append(adata_section)

    # Concatenate along obs axis
    adata = ad.concat(adata_list, axis=0, join='outer', merge='same')

    if not adata.obs_names.is_unique:
        raise ValueError(
            "Combined observation IDs are not unique after section qualification"
        )

    # Restore uns metadata from first section (shared across sections)
    adata.uns['spatial_metadata'] = adata_list[0].uns['spatial_metadata']
    adata.uns['spatial_metadata']['sections_included'] = sections

    return adata


def adata_to_csv(adata, output_path):
    """Export AnnData to CSV for inspection or external tools.

    Parameters
    ----------
    adata : anndata.AnnData
        AnnData object to export.
    output_path : str or Path
        Path for output CSV file.

    Notes
    -----
    Exports a tidy CSV with columns:
    - obsindex, section, x, y (from obs and obsm['spatial'])
    - All feature columns from X
    """
    output_path = Path(output_path)

    # Build DataFrame
    df = pd.DataFrame(
        adata.X,
        index=adata.obs_names,
        columns=adata.var_names,
    )

    # Add spatial coordinates
    df.insert(0, 'y', adata.obsm['spatial'][:, 1])
    df.insert(0, 'x', adata.obsm['spatial'][:, 0])
    df.insert(0, 'section', adata.obs['section'].values)

    # Save
    df.to_csv(output_path)
    print(f"Exported {len(df)} pixels x {len(adata.var_names)} features to {output_path}")


def load_feature_matrix_h5(h5_path):
    """Load metadata from HDF5 feature matrix without loading intensities.

    Useful for inspecting what's in a feature matrix file.

    Parameters
    ----------
    h5_path : str or Path
        Path to HDF5 feature matrix file.

    Returns
    -------
    info : dict
        Dictionary with dataset info, section stats, and feature metadata.
    """
    h5_path = Path(h5_path)

    with h5py.File(h5_path, 'r') as f:
        section_names = list(f.attrs['section_names'])

        section_info = {}
        for section in section_names:
            grp = f[section]
            section_info[section] = {
                'n_pixels': int(grp.attrs['n_pixels']),
                'n_features': int(grp.attrs['n_features']),
            }

        # Feature summary
        feat_grp = f['features']
        adducts = [s.decode() if isinstance(s, bytes) else s
                   for s in feat_grp['adduct'][:]]
        n_deprot = sum(1 for a in adducts if a == '[M-H]-')
        n_chlor = sum(1 for a in adducts if a == '[M+Cl]-')

        info = {
            'dataset_name': f.attrs['dataset_name'],
            'h5_path': str(h5_path),
            'tolerance_ppm': float(f.attrs['tolerance_ppm']),
            'pixel_size_um': float(f.attrs['pixel_size_um']),
            'grid_shape': list(f.attrs['grid_shape']),
            'n_metabolites_total': int(f.attrs['n_metabolites_total']),
            'n_features_kept': int(f.attrs['n_features_kept']),
            'n_unique_metabolites': int(f.attrs['n_unique_metabolites']),
            'n_deprot_features': n_deprot,
            'n_chlor_features': n_chlor,
            'sections': section_info,
        }

    return info
