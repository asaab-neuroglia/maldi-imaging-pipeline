"""
Build per-section feature matrices from imzML datasets.

Extracts ion images for all metabolites (both [M-H]⁻ and [M+Cl]⁻ adducts),
includes both adducts as separate features, filters by coverage, and saves
to HDF5.

Both adducts are included rather than selecting one — this avoids lossy
heuristic thresholds and lets downstream analyses (PCA, NMF) determine
which features are informative. For metabolites like glucose where [M+Cl]⁻
gives far better spatial detail than [M-H]⁻, both signals are preserved.

The feature matrix is the foundation for all spatial analyses: PCA,
segmentation, co-localization, NMF, etc. Extraction is slow (~12 min per
dataset), so this module builds the matrix once and caches it to disk.

Usage:
    # Build for one dataset
    python -m shared.lib.spatial.build_feature_matrix --dataset dataset_a

    # Build for all datasets in config
    python -m shared.lib.spatial.build_feature_matrix --all

HDF5 output structure:
    {dataset}_feature_matrix.h5
    ├── {section}/
    │   ├── intensities             (n_pixels, n_features) float32
    │   └── coordinates             (n_pixels, 2) int32 [row, col]
    ├── features/
    │   ├── names                   (n_features,) string — "{Metabolite} [M-H]-"
    │   ├── metabolite_names        (n_features,) string — "{Metabolite}"
    │   ├── adduct                  (n_features,) string — "[M-H]-" or "[M+Cl]-"
    │   ├── mz                      (n_features,) float64
    │   ├── neutral_mass            (n_features,) float64
    │   └── coverage_by_section     (n_sections, n_features) float32
    └── metadata/                   attrs on root group
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

from shared.lib.core.config_loader import (
    load_extraction_config,
    get_dataset_imzml_path,
    get_extraction_defaults,
    load_metabolite_list,
    PROJECT_ROOT,
)
from shared.lib.core.feature_matrix_guard import list_provenance
from shared.lib.core.mz_utils import ADDUCT_SHIFTS, neutral_to_adduct_mz, build_target_list
from shared.lib.core.imzml_reader import ImzMLDataset
from shared.lib.core.ion_image import extract_ion_images
from shared.lib.spatial.gpu_extraction import extract_ion_images_gpu, HAS_GPU


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Default batch size for GPU extraction (spectra per batch)
# Memory usage scales as: batch_size × max_peaks_per_spectrum × n_targets × 4 bytes
# With ~5K peaks/spectrum and 200 targets: 1000 × 5000 × 200 × 4 = 4 GB
DEFAULT_GPU_BATCH_SIZE = 1000

# Default sections for spatial analysis (excludes 'matrix' and 'P10+13C').
# P10+13C is excluded by default because the 13C6-glucose tracer alters
# metabolite profiles (glycolysis, TCA, PPP) — this tracer-driven variance
# would dominate PCA/NMF over developmental spatial patterns.
# Use --include-13c to add P10+13C for tracer-specific analyses.
DEFAULT_SECTIONS = ['P5', 'P10', 'P21', 'P60']

# Default coverage thresholds
DEFAULT_MIN_COVERAGE = 0.05       # 5% — feature must exceed this in at least 1 section

# Matrix contamination detection
# Features with matrix/tissue intensity ratio > threshold are flagged
# A high ratio indicates the signal comes from matrix, not biological tissue
DEFAULT_MATRIX_RATIO_THRESHOLD = 0.5  # matrix mean > 50% of tissue mean = suspicious

# Extraction chunk size (metabolites per pass)
DEFAULT_CHUNK_SIZE = 100


# ---------------------------------------------------------------------------
# Target list
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# Section pixel extraction
# ---------------------------------------------------------------------------

def extract_section_pixels(image_2d, section_mask):
    """Extract pixel values from a 2D image using a boolean section mask.

    Parameters
    ----------
    image_2d : np.ndarray
        Full-grid ion image (height, width). NaN = non-acquired.
    section_mask : np.ndarray
        Boolean mask (height, width). True = pixel belongs to section.

    Returns
    -------
    values : np.ndarray
        1D array of intensity values for pixels in the section.
        NaN pixels within the mask are replaced with 0.0.
    """
    values = image_2d[section_mask]
    values = np.where(np.isnan(values), 0.0, values)
    return values


def compute_section_coverage(values):
    """Fraction of section pixels with signal > 0."""
    if len(values) == 0:
        return 0.0
    return float((values > 0).sum() / len(values))


# ---------------------------------------------------------------------------
# Feature matrix building
# ---------------------------------------------------------------------------

def build_feature_matrix(dataset_name, config, metabolite_df,
                         output_dir, min_coverage=DEFAULT_MIN_COVERAGE,
                         chunk_size=DEFAULT_CHUNK_SIZE,
                         sections=None, use_gpu=False,
                         gpu_batch_size=DEFAULT_GPU_BATCH_SIZE,
                         compute_matrix_ratio=False,
                         matrix_ratio_threshold=DEFAULT_MATRIX_RATIO_THRESHOLD,
                         list_stamp=None):
    """Build and save a feature matrix for one dataset.

    Both [M-H]⁻ and [M+Cl]⁻ adducts are included as separate features.
    Each feature that passes the coverage filter becomes a column in the
    output matrix.

    Parameters
    ----------
    dataset_name : str
        Dataset key in config (e.g., 'dataset_a', 'dataset_b').
    config : dict
        Loaded extraction config.
    metabolite_df : pd.DataFrame
        Metabolite list with Name, Formula, neutral_mass columns.
    output_dir : Path
        Directory to write HDF5 output.
    min_coverage : float
        Minimum coverage threshold for keeping a feature.
    chunk_size : int
        Metabolites per extraction chunk.
    sections : list[str] or None
        Which brain sections to include. If None, uses DEFAULT_SECTIONS.
    use_gpu : bool
        Use GPU-accelerated extraction (requires CuPy). Default False.
    gpu_batch_size : int
        Spectra per GPU batch (only used if use_gpu=True). Default 50000.
    compute_matrix_ratio : bool
        If True, also extract the 'matrix' section and compute matrix/tissue
        intensity ratios to flag potential matrix contamination. Default False.
    matrix_ratio_threshold : float
        Features with matrix/tissue ratio above this are flagged as potentially
        matrix-derived. Default 0.5 (matrix signal > 50% of tissue signal).

    Returns
    -------
    dict
        Build log with extraction parameters and feature counts.
    """
    if sections is None:
        # Default to THIS DATASET's own sections, not the developmental age list.
        # DEFAULT_SECTIONS is P5/P10/P21/P60, which is right for the developmental
        # series and empty-set wrong for anything else: on another slide it asked
        # for ages against sections named A / B_2 / ... and aborted with "No matching
        # sections found". The bare-matrix square is excluded because it is a blank,
        # not a section -- callers wanting it can pass it explicitly.
        sections = [s for s in config['section_mapping'][dataset_name]
                    if s != 'matrix']
    defaults = get_extraction_defaults(config)
    # Per-dataset override (e.g. dataset_e: 20 ppm, documented in extraction_config.yaml)
    tolerance_ppm = config['datasets'][dataset_name].get('tolerance_ppm', defaults['tolerance_ppm'])

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    h5_path = output_dir / f'{dataset_name}_feature_matrix.h5'

    # --- Load dataset ---
    print(f"\n{'='*60}")
    print(f"Building feature matrix: {dataset_name}")
    print(f"{'='*60}")

    imzml_path = get_dataset_imzml_path(config, dataset_name)
    section_mapping = config['section_mapping'][dataset_name]

    print(f"Loading {dataset_name} from {imzml_path}...")
    t0 = time.time()
    dataset = ImzMLDataset(str(imzml_path), section_mapping)
    print(f"  {dataset.n_pixels:,} pixels, {dataset.width}x{dataset.height} grid")
    print(f"  Loaded in {time.time()-t0:.1f}s")

    # Section info — filter to requested sections
    available_ages = dataset.brain_ages()
    section_names = [age for age in available_ages if age in sections]
    if not section_names:
        raise ValueError(
            f"No matching sections found. Requested: {sections}, "
            f"available: {available_ages}"
        )
    n_sections = len(section_names)
    print(f"  Sections: {section_names}")
    for age in section_names:
        s = dataset.sections[age]
        print(f"    {age}: {s['pixel_count']:,} pixels")

    # Precompute section masks and coordinate arrays
    section_masks = {}
    section_coords = {}
    for age in section_names:
        mask = dataset.get_section_mask(age)
        section_masks[age] = mask
        rows, cols = np.where(mask)
        section_coords[age] = np.column_stack([rows, cols]).astype(np.int32)

    # Check for matrix section (for contamination detection)
    # Note: use dataset.sections not available_ages (which excludes 'matrix')
    has_matrix_section = 'matrix' in dataset.sections
    matrix_mask = None
    if compute_matrix_ratio:
        if has_matrix_section:
            matrix_mask = dataset.get_section_mask('matrix')
            matrix_n_pixels = dataset.sections['matrix']['pixel_count']
            print(f"\n  Matrix section: {matrix_n_pixels:,} pixels (for contamination detection)")
        else:
            print(f"\n  WARNING: No 'matrix' section found - cannot compute matrix ratio")
            compute_matrix_ratio = False

    # --- Build target list ---
    all_targets = build_target_list(metabolite_df)
    n_metabolites = len(all_targets)
    n_chunks = (n_metabolites + chunk_size - 1) // chunk_size

    # Total features = n_metabolites × 2 adducts (before filtering)
    n_features_raw = n_metabolites * 2

    print(f"\n{n_metabolites} metabolites x 2 adducts = {n_features_raw} features (before filtering)")
    print(f"{n_chunks} chunks of <={chunk_size} metabolites")
    print(f"Tolerance: {tolerance_ppm} ppm")

    # --- Allocate per-section accumulators ---
    # For each section, store lists of 1D arrays.
    # Feature order: [deprot_0, chlor_0, deprot_1, chlor_1, ...]
    feature_columns = {age: [] for age in section_names}

    # Coverage tracking: (n_sections, n_features_raw)
    coverage_all = np.zeros((n_sections, n_features_raw), dtype=np.float32)

    # Matrix contamination tracking
    if compute_matrix_ratio and matrix_mask is not None:
        # Accumulate sum and count for mean computation
        matrix_intensity_sum = np.zeros(n_features_raw, dtype=np.float64)
        matrix_pixel_count = np.zeros(n_features_raw, dtype=np.int64)
        tissue_intensity_sum = np.zeros(n_features_raw, dtype=np.float64)
        tissue_pixel_count = np.zeros(n_features_raw, dtype=np.int64)

    # Feature metadata (parallel with columns)
    feature_names = []       # "{Metabolite} [M-H]-"
    metabolite_names = []    # "{Metabolite}"
    feature_adducts = []     # "[M-H]-" or "[M+Cl]-"
    feature_mz = []          # observed m/z
    feature_neutral = []     # neutral mass

    for t in all_targets:
        # [M-H]⁻ feature
        feature_names.append(f"{t['name']} [M-H]-")
        metabolite_names.append(t['name'])
        feature_adducts.append('[M-H]-')
        feature_mz.append(t['deprot_mz'])
        feature_neutral.append(t['neutral_mass'])
        # [M+Cl]⁻ feature
        feature_names.append(f"{t['name']} [M+Cl]-")
        metabolite_names.append(t['name'])
        feature_adducts.append('[M+Cl]-')
        feature_mz.append(t['chlor_mz'])
        feature_neutral.append(t['neutral_mass'])

    t_start = time.time()

    # --- Process chunks ---
    for chunk_idx in range(n_chunks):
        chunk_start = chunk_idx * chunk_size
        chunk_end = min(chunk_start + chunk_size, n_metabolites)
        chunk = all_targets[chunk_start:chunk_end]

        print(f"\n--- Chunk {chunk_idx+1}/{n_chunks}: "
              f"metabolites {chunk_start+1}-{chunk_end} ---")

        # Build interleaved m/z array: [deprot_0, chlor_0, deprot_1, ...]
        chunk_mzs = []
        for t in chunk:
            chunk_mzs.append(t['deprot_mz'])
            chunk_mzs.append(t['chlor_mz'])
        chunk_mzs = np.array(chunk_mzs, dtype=np.float64)

        # Extract ion images
        print(f"  Extracting {len(chunk_mzs)} targets...")
        t0 = time.time()
        if use_gpu:
            images, _ = extract_ion_images_gpu(
                dataset, chunk_mzs, tolerance_ppm,
                batch_size=gpu_batch_size, verbose=True,
            )
        else:
            images, _ = extract_ion_images(
                dataset, chunk_mzs, tolerance_ppm, progress_interval=100000,
            )
        print(f"  Extracted in {time.time()-t0:.1f}s")

        # For each metabolite in chunk, extract section pixels for both adducts
        for i in range(len(chunk)):
            global_metabolite_idx = chunk_start + i
            deprot_feature_idx = global_metabolite_idx * 2
            chlor_feature_idx = global_metabolite_idx * 2 + 1

            deprot_img = images[i * 2]       # (height, width)
            chlor_img = images[i * 2 + 1]    # (height, width)

            for s_idx, age in enumerate(section_names):
                mask = section_masks[age]

                deprot_vals = extract_section_pixels(deprot_img, mask)
                chlor_vals = extract_section_pixels(chlor_img, mask)

                feature_columns[age].append(deprot_vals)
                feature_columns[age].append(chlor_vals)

                coverage_all[s_idx, deprot_feature_idx] = compute_section_coverage(deprot_vals)
                coverage_all[s_idx, chlor_feature_idx] = compute_section_coverage(chlor_vals)

                # Accumulate tissue intensities for matrix ratio
                if compute_matrix_ratio and matrix_mask is not None:
                    tissue_intensity_sum[deprot_feature_idx] += np.sum(deprot_vals)
                    tissue_pixel_count[deprot_feature_idx] += len(deprot_vals)
                    tissue_intensity_sum[chlor_feature_idx] += np.sum(chlor_vals)
                    tissue_pixel_count[chlor_feature_idx] += len(chlor_vals)

            # Extract matrix section for contamination detection
            if compute_matrix_ratio and matrix_mask is not None:
                matrix_deprot_vals = extract_section_pixels(deprot_img, matrix_mask)
                matrix_chlor_vals = extract_section_pixels(chlor_img, matrix_mask)

                matrix_intensity_sum[deprot_feature_idx] = np.sum(matrix_deprot_vals)
                matrix_pixel_count[deprot_feature_idx] = len(matrix_deprot_vals)
                matrix_intensity_sum[chlor_feature_idx] = np.sum(matrix_chlor_vals)
                matrix_pixel_count[chlor_feature_idx] = len(matrix_chlor_vals)

        # Free chunk memory
        del images

    extraction_elapsed = time.time() - t_start
    print(f"\nExtraction complete in {extraction_elapsed/60:.1f} min")

    # --- Filter features by coverage ---
    # Keep features with > min_coverage in at least one section
    max_coverage = coverage_all.max(axis=0)  # (n_features_raw,)
    keep_mask = max_coverage > min_coverage
    n_kept = int(keep_mask.sum())
    n_removed = n_features_raw - n_kept

    # Count by adduct type
    keep_indices = np.where(keep_mask)[0]
    n_deprot_kept = sum(1 for idx in keep_indices if feature_adducts[idx] == '[M-H]-')
    n_chlor_kept = sum(1 for idx in keep_indices if feature_adducts[idx] == '[M+Cl]-')

    # Count unique metabolites
    kept_metabolite_set = set(metabolite_names[idx] for idx in keep_indices)
    n_unique_metabolites = len(kept_metabolite_set)

    print(f"\nCoverage filter (>{min_coverage*100:.0f}% in at least 1 section):")
    print(f"  Kept: {n_kept} features ({n_deprot_kept} [M-H]-, {n_chlor_kept} [M+Cl]-)")
    print(f"  Covering {n_unique_metabolites} unique metabolites")
    print(f"  Removed: {n_removed} features")

    # Apply filter to metadata
    filtered_names = [feature_names[i] for i in keep_indices]
    filtered_metabolite_names = [metabolite_names[i] for i in keep_indices]
    filtered_adducts = [feature_adducts[i] for i in keep_indices]
    filtered_mz = np.array([feature_mz[i] for i in keep_indices], dtype=np.float64)
    filtered_neutral = np.array([feature_neutral[i] for i in keep_indices], dtype=np.float64)
    filtered_coverage = coverage_all[:, keep_indices]

    # Compute matrix/tissue ratios
    matrix_ratio_data = None
    n_matrix_contaminated = 0
    if compute_matrix_ratio and matrix_mask is not None:
        # Compute mean intensities
        with np.errstate(divide='ignore', invalid='ignore'):
            matrix_mean = matrix_intensity_sum / np.maximum(matrix_pixel_count, 1)
            tissue_mean = tissue_intensity_sum / np.maximum(tissue_pixel_count, 1)
            # Ratio: matrix / tissue (high = potential contamination)
            ratio = np.where(tissue_mean > 0, matrix_mean / tissue_mean, 0.0)

        # Apply to kept features
        filtered_matrix_mean = matrix_mean[keep_indices]
        filtered_tissue_mean = tissue_mean[keep_indices]
        filtered_ratio = ratio[keep_indices]
        is_contaminated = filtered_ratio > matrix_ratio_threshold

        n_matrix_contaminated = int(np.sum(is_contaminated))

        matrix_ratio_data = {
            'matrix_mean_intensity': filtered_matrix_mean.astype(np.float32),
            'tissue_mean_intensity': filtered_tissue_mean.astype(np.float32),
            'matrix_tissue_ratio': filtered_ratio.astype(np.float32),
            'is_matrix_contaminated': is_contaminated,
        }

        print(f"\nMatrix contamination analysis:")
        print(f"  Matrix/tissue ratio threshold: {matrix_ratio_threshold}")
        print(f"  Features flagged as potentially matrix-derived: {n_matrix_contaminated}/{n_kept}")
        if n_matrix_contaminated > 0:
            flagged_names = [filtered_names[i] for i in range(n_kept) if is_contaminated[i]]
            print(f"  Flagged features (top 10):")
            # Sort by ratio descending
            sorted_idx = np.argsort(filtered_ratio)[::-1]
            for idx in sorted_idx[:10]:
                if is_contaminated[idx]:
                    print(f"    {filtered_names[idx]}: ratio={filtered_ratio[idx]:.2f}")

    # Assemble feature matrices
    print("Assembling feature matrices...")
    section_matrices = {}
    for age in section_names:
        n_pixels = dataset.sections[age]['pixel_count']
        all_cols = feature_columns[age]
        matrix = np.column_stack([all_cols[i] for i in keep_indices])
        section_matrices[age] = matrix.astype(np.float32)

    # Free column accumulators
    del feature_columns

    # --- Save HDF5 ---
    print(f"\nSaving HDF5: {h5_path}")
    t0 = time.time()

    with h5py.File(h5_path, 'w') as f:
        # Root metadata
        f.attrs['dataset_name'] = dataset_name
        f.attrs['tolerance_ppm'] = tolerance_ppm
        f.attrs['signal_method'] = defaults['signal_method']
        f.attrs['pixel_size_um'] = dataset.pixel_size_um
        f.attrs['grid_shape'] = [dataset.height, dataset.width]
        f.attrs['section_names'] = section_names
        f.attrs['n_metabolites_total'] = n_metabolites
        f.attrs['n_features_total'] = n_features_raw
        f.attrs['n_features_kept'] = n_kept
        f.attrs['n_unique_metabolites'] = n_unique_metabolites
        f.attrs['min_coverage_threshold'] = min_coverage
        f.attrs['extraction_date'] = datetime.now(timezone.utc).isoformat()
        # which list defined the identities (feature_matrix_guard refuses matrices without a current stamp)
        for key, value in (list_stamp or {}).items():
            f.attrs[key] = value

        # Per-section data
        for age in section_names:
            grp = f.create_group(age)
            grp.create_dataset(
                'intensities', data=section_matrices[age],
                compression='gzip', compression_opts=4,
            )
            grp.create_dataset(
                'coordinates', data=section_coords[age],
            )
            grp.attrs['n_pixels'] = section_matrices[age].shape[0]
            grp.attrs['n_features'] = n_kept

        # Feature metadata
        feat_grp = f.create_group('features')
        dt_str = h5py.string_dtype()
        feat_grp.create_dataset('names', data=filtered_names, dtype=dt_str)
        feat_grp.create_dataset('metabolite_names', data=filtered_metabolite_names, dtype=dt_str)
        feat_grp.create_dataset('adduct', data=filtered_adducts, dtype=dt_str)
        feat_grp.create_dataset('mz', data=filtered_mz)
        feat_grp.create_dataset('neutral_mass', data=filtered_neutral)
        feat_grp.create_dataset(
            'coverage_by_section', data=filtered_coverage,
            compression='gzip', compression_opts=4,
        )

        # Matrix contamination data (if computed)
        if matrix_ratio_data is not None:
            feat_grp.create_dataset('matrix_mean_intensity',
                                    data=matrix_ratio_data['matrix_mean_intensity'])
            feat_grp.create_dataset('tissue_mean_intensity',
                                    data=matrix_ratio_data['tissue_mean_intensity'])
            feat_grp.create_dataset('matrix_tissue_ratio',
                                    data=matrix_ratio_data['matrix_tissue_ratio'])
            feat_grp.create_dataset('is_matrix_contaminated',
                                    data=matrix_ratio_data['is_matrix_contaminated'])
            feat_grp.attrs['matrix_ratio_threshold'] = matrix_ratio_threshold
            feat_grp.attrs['n_matrix_contaminated'] = n_matrix_contaminated

    h5_size_mb = h5_path.stat().st_size / (1024 * 1024)
    print(f"  Saved in {time.time()-t0:.1f}s ({h5_size_mb:.0f} MB)")

    # --- Build log ---
    build_log = {
        'dataset': dataset_name,
        'h5_path': str(h5_path),
        'h5_size_mb': round(h5_size_mb, 1),
        'extraction_date': datetime.now(timezone.utc).isoformat(),
        'tolerance_ppm': tolerance_ppm,
        'signal_method': defaults['signal_method'],
        'gpu_accelerated': use_gpu and HAS_GPU,
        'pixel_size_um': dataset.pixel_size_um,
        'grid_shape': [dataset.height, dataset.width],
        'n_pixels_total': dataset.n_pixels,
        'section_names': section_names,
        'section_pixels': {
            age: dataset.sections[age]['pixel_count']
            for age in section_names
        },
        'n_metabolites_total': n_metabolites,
        'n_features_total': n_features_raw,
        'n_features_kept': n_kept,
        'n_features_removed': n_removed,
        'n_deprot_kept': n_deprot_kept,
        'n_chlor_kept': n_chlor_kept,
        'n_unique_metabolites': n_unique_metabolites,
        'min_coverage_threshold': min_coverage,
        'extraction_time_min': round(extraction_elapsed / 60, 1),
    }

    # Print summary
    print(f"\n{'='*60}")
    print(f"Feature matrix built: {dataset_name}")
    print(f"  {n_kept} features ({n_deprot_kept} [M-H]-, {n_chlor_kept} [M+Cl]-)")
    print(f"  {n_unique_metabolites} unique metabolites x {n_sections} sections")
    for age in section_names:
        n_pix = section_matrices[age].shape[0]
        print(f"  {age}: {n_pix:,} pixels x {n_kept} features")
    print(f"  HDF5: {h5_path} ({h5_size_mb:.0f} MB)")
    print(f"{'='*60}")

    return build_log


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='Build feature matrices from imzML datasets for spatial analysis.',
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        '--dataset', type=str,
        help="Dataset name (e.g., 'dataset_a', 'dataset_b').",
    )
    group.add_argument(
        '--all', action='store_true',
        help='Build for all datasets in config.',
    )
    parser.add_argument(
        '--metabolite-list', type=str,
        default=str(PROJECT_ROOT / 'config' / 'metabolite_list_pipeline.xlsx'),
        help='Path to metabolite list (default: config/metabolite_list_pipeline.xlsx).',
    )
    parser.add_argument(
        '--output-dir', type=str,
        default=str(PROJECT_ROOT / 'shared' / 'outputs' / 'feature_matrices'),
        help='Output directory (default: shared/outputs/feature_matrices/).',
    )
    parser.add_argument(
        '--min-coverage', type=float, default=DEFAULT_MIN_COVERAGE,
        help=f'Minimum coverage to keep a feature (default: {DEFAULT_MIN_COVERAGE}).',
    )
    parser.add_argument(
        '--chunk-size', type=int, default=DEFAULT_CHUNK_SIZE,
        help=f'Metabolites per extraction chunk (default: {DEFAULT_CHUNK_SIZE}).',
    )
    parser.add_argument(
        '--include-13c', action='store_true',
        help='Include P10+13C section (excluded by default due to tracer confound).',
    )
    parser.add_argument(
        '--gpu', action='store_true',
        help='Use GPU-accelerated extraction (requires CuPy/CUDA).',
    )
    parser.add_argument(
        '--gpu-batch-size', type=int, default=DEFAULT_GPU_BATCH_SIZE,
        help=f'Spectra per GPU batch (default: {DEFAULT_GPU_BATCH_SIZE}).',
    )
    parser.add_argument(
        '--compute-matrix-ratio', action='store_true',
        help='Extract matrix section and compute matrix/tissue intensity ratios '
             'to flag potential matrix contamination.',
    )
    parser.add_argument(
        '--matrix-ratio-threshold', type=float, default=DEFAULT_MATRIX_RATIO_THRESHOLD,
        help=f'Matrix/tissue ratio threshold for flagging contamination '
             f'(default: {DEFAULT_MATRIX_RATIO_THRESHOLD}).',
    )

    args = parser.parse_args()

    # Determine sections. None => each dataset uses its OWN section_mapping (see
    # build_feature_matrix); a single hardcoded list cannot serve datasets whose
    # sections are named by the instrument rather than by age.
    sections = None
    if args.include_13c:
        sections = list(DEFAULT_SECTIONS)
        sections.insert(2, 'P10+13C')  # Insert after P10

    # Load config and metabolite list
    config = load_extraction_config()
    metabolite_df = load_metabolite_list(args.metabolite_list)
    list_stamp = list_provenance(args.metabolite_list)
    output_dir = Path(args.output_dir)

    print(f"Metabolite list: {args.metabolite_list} ({len(metabolite_df)} rows)")
    print(f"Sections: {sections if sections else 'per-dataset (from section_mapping)'}")
    print(f"Output: {output_dir}")

    # GPU status
    if args.gpu:
        if HAS_GPU:
            import cupy as cp
            device_id = cp.cuda.runtime.getDevice()
            props = cp.cuda.runtime.getDeviceProperties(device_id)
            mem_info = cp.cuda.runtime.memGetInfo()
            print(f"GPU: ENABLED ({props['name'].decode()}, {mem_info[1]/1e9:.1f} GB)")
        else:
            print("GPU: REQUESTED but CuPy not available, will use CPU fallback")
    else:
        print("GPU: disabled (use --gpu to enable)")

    # Determine datasets
    if args.all:
        dataset_names = sorted(config['datasets'].keys())
    else:
        if args.dataset not in config['datasets']:
            print(f"Error: unknown dataset '{args.dataset}'. "
                  f"Available: {sorted(config['datasets'].keys())}")
            sys.exit(1)
        dataset_names = [args.dataset]

    print(f"Datasets: {dataset_names}")

    # Build
    all_logs = []
    for ds_name in dataset_names:
        log = build_feature_matrix(
            ds_name, config, metabolite_df, output_dir,
            min_coverage=args.min_coverage,
            chunk_size=args.chunk_size,
            sections=sections,
            use_gpu=args.gpu,
            gpu_batch_size=args.gpu_batch_size,
            compute_matrix_ratio=args.compute_matrix_ratio,
            matrix_ratio_threshold=args.matrix_ratio_threshold,
            list_stamp=list_stamp,
        )
        log.update(list_stamp)
        all_logs.append(log)

    # Save build log
    log_path = output_dir / 'build_log.json'
    with open(log_path, 'w') as f:
        json.dump(all_logs if len(all_logs) > 1 else all_logs[0], f, indent=2)
    print(f"\nBuild log: {log_path}")
    print("Done.")


if __name__ == '__main__':
    main()
