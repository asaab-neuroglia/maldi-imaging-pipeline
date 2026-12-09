"""
Pipeline orchestrator: imzML → per-section per-metabolite PNGs.

Replaces 33 batch processing scripts with one configurable pipeline.
Processes experiment pairs (anterior + posterior) together for valid
cross-slide intensity comparison via shared clip values.

Usage:
    python -m shared.lib.pipeline.run_pipeline --experiment experiment_1 \
        --metabolite-list path/to/listSS.xlsx

    python -m shared.lib.pipeline.run_pipeline --all \
        --metabolite-list path/to/listSS.xlsx

Output structure:
    shared/outputs/pipeline/{experiment}/
    ├── anterior/{mz}_{Metabolite}/{Metabolite}_{age}_{adduct}.png
    ├── posterior/{mz}_{Metabolite}/{Metabolite}_{age}_{adduct}.png
    ├── intensity_bars/{mz}_{Metabolite}_{adduct}.png
    ├── scale_bar.png
    └── manifest.json
"""

import argparse
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from shared.lib.core.config_loader import (
    load_extraction_config,
    get_dataset_imzml_path,
    get_extraction_defaults,
    load_metabolite_list,
    PROJECT_ROOT,
)
from shared.lib.core.mz_utils import ADDUCT_SHIFTS, neutral_to_adduct_mz, build_target_list
from shared.lib.core.imzml_reader import ImzMLDataset
from shared.lib.core.ion_image import extract_ion_images
from shared.lib.core.image_utils import (
    percentile_scale,
    compute_shared_clip,
    rotate_section,
    apply_colormap,
    tight_crop,
    upscale,
    save_png,
    make_intensity_bar,
    make_scale_bar,
)
from shared.lib.pipeline.resume import (
    ResumeError,
    assert_inputs_unchanged,
    build_run_identity,
    experiment_writer_lock,
    load_resume_manifest,
    write_manifest_atomic,
)


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Sections included in web viewer output.
# P10+13C excluded (validation-only, future second applet).
VIEWER_AGES = ['P5', 'P10', 'P21', 'P60', 'matrix']

# Metabolites per extraction chunk.
# Each metabolite → 2 targets ([M-H]⁻ + [M+Cl]⁻).
# 100 metabolites = 200 targets ≈ 2.8 GB peak memory for dataset_a + dataset_b.
CHUNK_METABOLITES = 100

DEFAULT_UPSCALE = 3

# Matrix contamination threshold (intensity ratio: matrix_mean / tissue_mean)
MATRIX_RATIO_THRESHOLD = 0.5

# Manifest schema version
# Version history:
#   1: Original schema (pre-2026-02-04)
#   2: Added matrix_ratio field (2026-02-04)
#      Additive run_status/failed_metabolites/last_update fields (2026-07-17)
#      do not change existing metabolite-entry compatibility.
#   3: Verified resume identity and exact target-list membership (2026-09-15).
MANIFEST_SCHEMA_VERSION = 3


# ---------------------------------------------------------------------------
# Log tee
# ---------------------------------------------------------------------------

class LogTee:
    """Write to both stdout and a log file."""

    def __init__(self, log_path):
        self.terminal = sys.stdout
        self.log = open(log_path, 'a')

    def write(self, msg):
        self.terminal.write(msg)
        self.log.write(msg)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()
        sys.stdout = self.terminal


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_experiment_pair(config, experiment_name):
    """Look up anterior and posterior dataset names for an experiment.

    Parameters
    ----------
    config : dict
        Loaded extraction config.
    experiment_name : str
        Experiment date string, e.g. 'experiment_1'.

    Returns
    -------
    dict
        {'anterior': dataset_name, 'posterior': dataset_name or None}
    """
    pair = {}
    for exp_key, exp_val in config['experiments'].items():
        if exp_key.startswith(experiment_name + '_'):
            section = exp_key.split('_', 1)[1]
            pair[section] = exp_val['dataset']

    if 'anterior' not in pair:
        raise ValueError(
            f"Experiment '{experiment_name}' requires at least an anterior "
            f"dataset. Found: {pair}"
        )
    pair.setdefault('posterior', None)
    return pair


def get_experiment_names(config):
    """Return sorted list of unique experiment names from config."""
    prefixes = set()
    for exp_key in config['experiments']:
        prefix = exp_key.split('_', 1)[0]
        prefixes.add(prefix)
    return sorted(prefixes)


def sanitize_name(name):
    """Replace Greek letters and special Unicode with ASCII equivalents."""
    name = name.replace('α', 'alpha-').replace('β', 'beta-').replace('γ', 'gamma-')
    name = name.replace('±', '+/-')
    # Fix double hyphens from α- → alpha-- patterns
    name = name.replace('alpha--', 'alpha-').replace('beta--', 'beta-')
    name = name.replace('gamma--', 'gamma-')
    return name


def sanitize_filename(name):
    """Convert a metabolite name to a filesystem/URL-safe directory name.

    Preserves alphanumerics, hyphens, underscores, parentheses, plus signs.
    Replaces spaces with underscores.
    """
    name = sanitize_name(name.strip())
    name = name.replace(' ', '_')
    name = re.sub(r'[<>:"/\\|?*\[\]{}]', '', name)
    return name or '_unnamed_'


def make_folder_name(deprot_mz, name):
    """Build m/z-prefixed directory name: '{deprot_mz:.3f}_{sanitized_name}'."""
    return f'{deprot_mz:.3f}_{sanitize_filename(name)}'


def compute_coverage(image):
    """Fraction of acquired pixels with signal > 0."""
    acquired = ~np.isnan(image)
    n_acquired = int(acquired.sum())
    if n_acquired == 0:
        return 0.0
    return float((image[acquired] > 0).sum() / n_acquired)


def compute_coverage_in_mask(image, mask):
    """Fraction of masked pixels with signal > 0.

    Parameters
    ----------
    image : np.ndarray
        Ion image (2D, float). NaN for non-acquired pixels.
    mask : np.ndarray
        Boolean mask (2D). True for pixels to consider (e.g., matrix region).

    Returns
    -------
    float
        Coverage fraction [0, 1]. Returns 0.0 if mask has no acquired pixels.
    """
    # Intersection of mask and acquired pixels
    in_mask = mask & ~np.isnan(image)
    n_in_mask = int(in_mask.sum())
    if n_in_mask == 0:
        return 0.0
    return float((image[in_mask] > 0).sum() / n_in_mask)


def compute_matrix_tissue_ratio(image, matrix_mask, tissue_masks):
    """Compute matrix/tissue intensity ratio for contamination detection.

    Parameters
    ----------
    image : np.ndarray
        2D ion image with NaN for non-acquired pixels.
    matrix_mask : np.ndarray
        2D boolean mask for matrix section.
    tissue_masks : list of np.ndarray
        List of 2D boolean masks for tissue sections.

    Returns
    -------
    float or None
        Matrix/tissue intensity ratio. Returns None if insufficient data.
    """
    # Extract matrix pixels
    matrix_pixels = image[matrix_mask & ~np.isnan(image)]
    if len(matrix_pixels) == 0:
        return None
    matrix_mean = float(np.mean(matrix_pixels))

    # Extract tissue pixels (combine all tissue sections)
    tissue_pixels = []
    for tissue_mask in tissue_masks:
        pixels = image[tissue_mask & ~np.isnan(image)]
        if len(pixels) > 0:
            tissue_pixels.append(pixels)

    if not tissue_pixels:
        return None

    tissue_pixels = np.concatenate(tissue_pixels)
    tissue_mean = float(np.mean(tissue_pixels))

    # Compute ratio (avoid division by zero)
    if tissue_mean == 0:
        return 0.0 if matrix_mean == 0 else None

    return matrix_mean / tissue_mean


def compute_mass_accuracy(ppm_error_images):
    """Compute mass accuracy statistics from PPM error arrays.

    Pools all non-NaN PPM error values across the given images and
    returns summary statistics (mean, std, pixel count).

    Parameters
    ----------
    ppm_error_images : list of np.ndarray
        PPM error arrays (one per slide). NaN = no signal or non-acquired.

    Returns
    -------
    dict or None
        Keys: 'n_pixels', 'mean_ppm', 'std_ppm'.
        Returns None if no signal pixels exist across all images.
    """
    all_errors = []
    for img in ppm_error_images:
        valid = ~np.isnan(img)
        if valid.any():
            all_errors.append(img[valid])

    if not all_errors:
        return None

    combined = np.concatenate(all_errors)
    # Filter out Inf values (can occur from edge cases in PPM calculation)
    finite_mask = np.isfinite(combined)
    if not finite_mask.any():
        return None
    combined = combined[finite_mask]

    mean_val = float(np.mean(combined))
    std_val = float(np.std(combined))

    # Convert any remaining Inf/NaN to None for JSON compatibility
    return {
        'n_pixels': int(len(combined)),
        'mean_ppm': round(mean_val, 3) if np.isfinite(mean_val) else None,
        'std_ppm': round(std_val, 3) if np.isfinite(std_val) else None,
    }


def compute_quality_score(coverage, mean_ppm, std_ppm, tolerance_ppm):
    """Compute isoScope-style quality score from mass accuracy stats.

    Replicates isoScope err2score.m. Three sub-scores, each [0, 1]:
      - Coverage:  min(1, coverage × 2)²
      - Centering: max(0, 1 - |mean_error| / tolerance)
      - Narrowness: max(0, 1 - std_error / tolerance)
    Final score = min of all three.

    Parameters
    ----------
    coverage : float
        Fraction of acquired pixels with signal [0, 1].
    mean_ppm : float
        Mean PPM error of matched peaks.
    std_ppm : float
        Standard deviation of PPM error.
    tolerance_ppm : float
        Extraction tolerance used.

    Returns
    -------
    dict
        Keys: 'score_coverage', 'score_centering', 'score_narrowness',
              'quality_score' (the min of the three).
    """
    s_cov = min(1.0, coverage * 2.0) ** 2
    s_center = max(0.0, 1.0 - abs(mean_ppm) / tolerance_ppm) if mean_ppm is not None else 0.0
    s_narrow = max(0.0, 1.0 - std_ppm / tolerance_ppm) if std_ppm is not None else 0.0
    return {
        'score_coverage': round(s_cov, 4),
        'score_centering': round(s_center, 4),
        'score_narrowness': round(s_narrow, 4),
        'quality_score': round(min(s_cov, s_center, s_narrow), 4),
    }


def check_duplicate_names(targets):
    """Reject ambiguous manifest keys or output paths before any writes."""
    seen_keys = {}
    seen_folders = {}
    for t in targets:
        key = sanitize_name(t['name'])
        folder = make_folder_name(t['deprot_mz'], t['name'])
        for value, seen, label in ((key, seen_keys, 'manifest key'),
                                   (folder, seen_folders, 'output directory')):
            if value in seen:
                raise ValueError(
                    f"'{t['name']}' and '{seen[value]}' share {label} "
                    f"{value!r}; resolve the metabolite-list collision first."
                )
            seen[value] = t['name']
        if not key.strip() or any(
                not np.isfinite(t[field]) or t[field] <= 0
                for field in ('neutral_mass', 'deprot_mz', 'chlor_mz')):
            raise ValueError(f"Invalid target name or mass: {t['name']!r}")


def detect_mz_overlaps(targets, tolerance_ppm):
    """Find metabolite pairs whose extraction windows overlap.

    Two targets overlap when any of their adduct m/z values are within
    2 × tolerance_ppm of each other (i.e., their extraction windows
    intersect). Returns a dict mapping metabolite name to a list of
    overlap descriptions.

    Parameters
    ----------
    targets : list[dict]
        Target list from build_target_list().
    tolerance_ppm : float
        Extraction tolerance in ppm.

    Returns
    -------
    dict[str, list[str]]
        Maps metabolite name to overlap descriptions. Only metabolites
        with at least one overlap are included.
    """
    # Collect all (mz, metabolite_name, adduct_label) sorted by mz
    all_targets = []
    for t in targets:
        all_targets.append((t['deprot_mz'], t['name'], '[M-H]-'))
        all_targets.append((t['chlor_mz'], t['name'], '[M+Cl]-'))
    all_targets.sort(key=lambda x: x[0])

    overlaps = {}
    for i in range(len(all_targets) - 1):
        mz1, n1, a1 = all_targets[i]
        mz2, n2, a2 = all_targets[i + 1]
        if n1 == n2:
            continue
        ppm_diff = (mz2 - mz1) / mz1 * 1e6
        if ppm_diff < 2 * tolerance_ppm:
            desc1 = f"{n2} {a2} ({ppm_diff:.1f} ppm)"
            desc2 = f"{n1} {a1} ({ppm_diff:.1f} ppm)"
            overlaps.setdefault(n1, []).append(desc1)
            overlaps.setdefault(n2, []).append(desc2)

    return overlaps


# ---------------------------------------------------------------------------
# Section PNG generation
# ---------------------------------------------------------------------------

def generate_section_pngs(dataset, deprot_image, chlor_image,
                          angles, deprot_clip, chlor_clip,
                          output_dir, upscale_factor,
                          metabolite_name=''):
    """Generate PNGs for all viewer ages from one dataset.

    Writes {metabolite_name}_{age}_deprotonated.png and
    {metabolite_name}_{age}_chloride.png for each age in VIEWER_AGES
    into output_dir.

    Parameters
    ----------
    dataset : ImzMLDataset
        The loaded dataset (for crop_to_section).
    deprot_image : np.ndarray
        Full-grid [M-H]⁻ ion image.
    chlor_image : np.ndarray
        Full-grid [M+Cl]⁻ ion image.
    angles : dict
        {age: degrees} rotation angles for this dataset.
    deprot_clip : float
        Shared clip value for [M-H]⁻.
    chlor_clip : float
        Shared clip value for [M+Cl]⁻.
    output_dir : Path
        Metabolite directory to write PNGs into.
    upscale_factor : int
        Nearest-neighbor upscale factor.

    Returns
    -------
    int
        Number of PNGs written.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0

    for age in VIEWER_AGES:
        angle = angles[age]

        # [M-H]⁻
        cropped = dataset.crop_to_section(deprot_image, age)
        rotated = rotate_section(cropped, angle)
        scaled, _ = percentile_scale(rotated, clip_value=deprot_clip)
        rgba = apply_colormap(scaled)
        rgba = tight_crop(rgba)
        rgba = upscale(rgba, factor=upscale_factor)
        save_png(rgba, output_dir / f'{metabolite_name}_{age}_deprotonated.png')
        count += 1

        # [M+Cl]⁻
        cropped = dataset.crop_to_section(chlor_image, age)
        rotated = rotate_section(cropped, angle)
        scaled, _ = percentile_scale(rotated, clip_value=chlor_clip)
        rgba = apply_colormap(scaled)
        rgba = tight_crop(rgba)
        rgba = upscale(rgba, factor=upscale_factor)
        save_png(rgba, output_dir / f'{metabolite_name}_{age}_chloride.png')
        count += 1

    return count


# ---------------------------------------------------------------------------
# Experiment processing
# ---------------------------------------------------------------------------

def process_experiment(config, experiment_name, metabolite_df, output_dir,
                       upscale_factor=DEFAULT_UPSCALE,
                       chunk_size=CHUNK_METABOLITES,
                       resume=False):
    """Process one experiment (anterior + optional posterior).

    Extracts all metabolites in chunks, computes shared intensity scaling
    across both slides (or anterior-only), generates PNGs for each age ×
    adduct × section, plus intensity bars and scale bar. Writes manifest.json
    after each chunk.

    Parameters
    ----------
    config : dict
        Loaded extraction config.
    experiment_name : str
        E.g. 'experiment_1'.
    metabolite_df : pd.DataFrame
        Metabolite list with Name, Formula, neutral_mass columns.
    output_dir : Path
        Base output directory. Experiment subdirectory created inside.
    upscale_factor : int
        Nearest-neighbor upscale factor.
    chunk_size : int
        Metabolites per extraction chunk.
    resume : bool
        If True, load existing manifest and skip already-processed metabolites.

    Returns
    -------
    dict
        Manifest data for this experiment.
    """
    if chunk_size <= 0 or upscale_factor <= 0:
        raise ValueError('chunk_size and upscale_factor must be positive.')
    if Path(experiment_name).name != experiment_name or experiment_name in {'.', '..'}:
        raise ValueError('experiment_name must be a single directory name.')
    with experiment_writer_lock(Path(output_dir) / experiment_name):
        return _process_experiment_locked(
            config, experiment_name, metabolite_df, Path(output_dir),
            upscale_factor, chunk_size, resume,
        )


def _process_experiment_locked(config, experiment_name, metabolite_df, output_dir,
                               upscale_factor, chunk_size, resume):
    """Run while holding the experiment directory's exclusive writer lock."""
    pair = get_experiment_pair(config, experiment_name)
    defaults = get_extraction_defaults(config)
    exp_dir = output_dir / experiment_name
    manifest_path = exp_dir / 'manifest.json'
    if not resume and any(exp_dir.iterdir()):
        raise ResumeError(
            f'Output directory already contains files: {exp_dir}. '
            'Use --resume only for a compatible interrupted run, or choose a '
            'new --output-dir. Existing outputs were left unchanged.'
        )
    all_targets = build_target_list(metabolite_df)
    if not all_targets:
        raise ValueError('The metabolite list contains no extraction targets.')
    check_duplicate_names(all_targets)
    targets_by_key = {sanitize_name(t['name']): t for t in all_targets}
    ant_name, post_name = pair['anterior'], pair['posterior']
    has_posterior = post_name is not None
    ant_cfg = config['datasets'][ant_name]
    tolerance_ppm = ant_cfg.get('tolerance_ppm', defaults['tolerance_ppm'])
    dataset_paths = {
        name: get_dataset_imzml_path(config, name)
        for name in (ant_name, post_name) if name is not None
    }
    source_paths = {
        str(path.relative_to(PROJECT_ROOT)): path
        for path in sorted((PROJECT_ROOT / 'shared' / 'lib' / 'core').glob('*.py'))
    }
    for filename in ('run_pipeline.py', 'resume.py'):
        source_paths[f'shared/lib/pipeline/{filename}'] = Path(__file__).with_name(filename)
    run_identity = build_run_identity(
        config, experiment_name, all_targets, dataset_paths,
        settings={
            'tolerance_ppm': tolerance_ppm, 'signal_method': defaults['signal_method'],
            'upscale_factor': upscale_factor, 'viewer_ages': VIEWER_AGES,
            'orientations': ['anterior', 'posterior'] if has_posterior else ['anterior'],
            'datasets': pair,
            'adduct_shifts': ADDUCT_SHIFTS,
            'matrix_ratio_threshold': MATRIX_RATIO_THRESHOLD,
        },
        source_paths=source_paths,
    )
    # Bind the parser to the captured source, rather than resolving a config
    # symlink again after validation. pyimzML infers the binary companion from
    # this filename, so verify that this is exactly the ibd we recorded too.
    for name, files in run_identity['inputs'].items():
        dataset_paths[name] = Path(files['imzml']['path'])
        companion = dataset_paths[name].with_suffix('.ibd').resolve(strict=True)
        if str(companion) != files['ibd']['path']:
            raise ResumeError(
                f'Dataset {name}: the resolved imzML companion does not match '
                'the configured ibd. Point the configuration at a matching '
                'imzML/ibd pair before running. Outputs were left unchanged.'
            )
    existing_manifest = None
    if resume:
        existing_manifest = load_resume_manifest(
            manifest_path, run_identity, targets_by_key, MANIFEST_SCHEMA_VERSION,
            make_folder_name, sanitize_filename,
        )
    completed = set(existing_manifest['metabolites']) if existing_manifest else set()
    targets = [t for key, t in targets_by_key.items() if key not in completed]
    n_total = len(targets_by_key)

    # Validation above must finish before parsing spectra or writing run outputs.
    ant_dir = exp_dir / 'anterior'
    post_dir = exp_dir / 'posterior'
    bars_dir = exp_dir / 'intensity_bars'
    bars_dir.mkdir(parents=True, exist_ok=True)

    # --- Log tee ---
    log_path = exp_dir / (
        f"pipeline_{experiment_name}_"
        f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    tee = LogTee(str(log_path))
    sys.stdout = tee

    try:

        # --- Load both datasets ---
        print(f"\n{'='*60}")
        print(f"Experiment: {experiment_name}")
        print(f"{'='*60}")

        print(f"Loading {ant_name} (anterior)...")
        ant_ds = ImzMLDataset(
            str(dataset_paths[ant_name]),
            config['section_mapping'][ant_name],
        )
        print(f"  {ant_ds.n_pixels:,} pixels, {ant_ds.width}x{ant_ds.height}")

        pixel_size_um = ant_cfg.get('pixel_size_um', ant_ds.pixel_size_um)

        if has_posterior:
            print(f"Loading {post_name} (posterior)...")
            post_ds = ImzMLDataset(
                str(dataset_paths[post_name]),
                config['section_mapping'][post_name],
            )
            print(f"  {post_ds.n_pixels:,} pixels, {post_ds.width}x{post_ds.height}")
        else:
            post_ds = None
            print("  No posterior dataset for this experiment")

        ant_angles = config['rotation_angles'][ant_name]
        post_angles = config['rotation_angles'][post_name] if has_posterior else None

        # --- Prepare tissue masks for matrix contamination detection ---
        # Tissue = all sections except matrix
        tissue_ages = [age for age in VIEWER_AGES if age != 'matrix']
        ant_tissue_masks = [ant_ds.get_section_mask(age) for age in tissue_ages]
        if has_posterior:
            post_tissue_masks = [post_ds.get_section_mask(age) for age in tissue_ages]
        else:
            post_tissue_masks = None

        mz_overlaps = detect_mz_overlaps(all_targets, tolerance_ppm)
        n_metabolites = len(targets)
        n_chunks = (n_metabolites + chunk_size - 1) // chunk_size

        if mz_overlaps:
            print(f"  WARNING: {len(mz_overlaps)} metabolites have overlapping "
                  f"extraction windows at {tolerance_ppm} ppm")

        if completed:
            print(f"\n{n_total} total metabolites, {len(completed)} already done, "
                  f"{n_metabolites} remaining in {n_chunks} chunks of ≤{chunk_size}")
        else:
            print(f"\n{n_metabolites} metabolites, {n_chunks} chunks of ≤{chunk_size}")
        print(f"Tolerance: {tolerance_ppm} ppm | Upscale: {upscale_factor}x")
        print(f"Sections: {VIEWER_AGES}")
        print(f"Output: {exp_dir}")

        # --- Initialize manifest ---
        if existing_manifest is not None:
            # Carry forward the existing manifest (preserves original date + data)
            manifest = existing_manifest
            manifest['resume_date'] = datetime.now(timezone.utc).isoformat()
            manifest['n_metabolites'] = n_total
        else:
            # Build section dimensions for physical-scale normalization in viewer.
            # These are PRE-ROTATION bounding box sizes in native MALDI pixels.
            # The viewer must use these (not PNG dimensions) for correct scaling.
            section_dims = {}
            for age in VIEWER_AGES:
                ant_bbox = ant_ds.sections[age]['bbox']
                dims = {
                    'anterior': {
                        'width': ant_bbox[3] - ant_bbox[2] + 1,
                        'height': ant_bbox[1] - ant_bbox[0] + 1,
                    },
                }
                if has_posterior:
                    post_bbox = post_ds.sections[age]['bbox']
                    dims['posterior'] = {
                        'width': post_bbox[3] - post_bbox[2] + 1,
                        'height': post_bbox[1] - post_bbox[0] + 1,
                    }
                else:
                    dims['posterior'] = None
                section_dims[age] = dims

            manifest = {
                'schema_version': MANIFEST_SCHEMA_VERSION,
                'experiment': experiment_name,
                'anterior_dataset': ant_name,
                'posterior_dataset': post_name,
                'extraction_date': datetime.now(timezone.utc).isoformat(),
                'tolerance_ppm': tolerance_ppm,
                'signal_method': defaults['signal_method'],
                'upscale_factor': upscale_factor,
                'pixel_size_um': pixel_size_um,
                'viewer_ages': VIEWER_AGES,
                'section_dimensions': section_dims,  # Pre-rotation physical dimensions
                'n_metabolites': n_total,
                'metabolites': {},
                'run_identity': run_identity,
            }

        # Persist an explicit current-run state before extraction. This makes
        # first-chunk failure resumable and prevents a stale prior manifest from
        # continuing to advertise completion during a fresh rebuild.
        manifest_path = exp_dir / 'manifest.json'
        manifest['run_status'] = 'in_progress'
        manifest['failed_metabolites'] = None
        manifest['last_update'] = datetime.now(timezone.utc).isoformat()
        assert_inputs_unchanged(run_identity)
        write_manifest_atomic(manifest, manifest_path)

        # --- Process chunks ---
        total_pngs = 0
        t_experiment = time.time()

        for chunk_idx in range(n_chunks):
            chunk_start = chunk_idx * chunk_size
            chunk_end = min(chunk_start + chunk_size, n_metabolites)
            chunk = targets[chunk_start:chunk_end]

            print(f"\n--- Chunk {chunk_idx+1}/{n_chunks}: "
                  f"metabolites {chunk_start+1}–{chunk_end} ---")

            # Build interleaved m/z array: [deprot_0, chlor_0, deprot_1, ...]
            chunk_mzs = []
            for t in chunk:
                chunk_mzs.append(t['deprot_mz'])
                chunk_mzs.append(t['chlor_mz'])
            chunk_mzs = np.array(chunk_mzs, dtype=np.float64)

            # Extract from both datasets with error handling
            # If extraction fails, skip this chunk and continue to next
            print(f"  Extracting {len(chunk_mzs)} targets from {ant_name}...")
            t0 = time.time()
            try:
                ant_images, ant_ppm = extract_ion_images(
                    ant_ds, chunk_mzs, tolerance_ppm, progress_interval=100000,
                )
                print(f"    {time.time()-t0:.1f}s")
            except Exception as e:
                print(f"    ✗ EXTRACTION FAILED: {type(e).__name__}: {e}")
                print(f"    Skipping chunk {chunk_idx+1}/{n_chunks} "
                      f"(metabolites {chunk_start+1}-{chunk_end})")
                print(f"    This chunk will be retried if you re-run with --resume")
                continue  # Skip to next chunk

            if has_posterior:
                print(f"  Extracting {len(chunk_mzs)} targets from {post_name}...")
                t0 = time.time()
                try:
                    post_images, post_ppm = extract_ion_images(
                        post_ds, chunk_mzs, tolerance_ppm, progress_interval=100000,
                    )
                    print(f"    {time.time()-t0:.1f}s")
                except Exception as e:
                    print(f"    ✗ EXTRACTION FAILED: {type(e).__name__}: {e}")
                    print(f"    Skipping chunk {chunk_idx+1}/{n_chunks} "
                          f"(metabolites {chunk_start+1}-{chunk_end})")
                    print(f"    This chunk will be retried if you re-run with --resume")
                    continue  # Skip to next chunk
            else:
                post_images = None
                post_ppm = None

            # Generate PNGs for each metabolite in chunk
            print(f"  Generating PNGs...")
            t0 = time.time()
            chunk_pngs = 0

            # Cache matrix masks (same for all metabolites in chunk)
            ant_matrix_mask = ant_ds.get_section_mask('matrix')
            post_matrix_mask = post_ds.get_section_mask('matrix') if has_posterior else None

            for i, t in enumerate(chunk):
                deprot_idx = i * 2
                chlor_idx = i * 2 + 1
                safe_name = sanitize_filename(t['name'])
                folder_name = make_folder_name(t['deprot_mz'], t['name'])

                ant_deprot = ant_images[deprot_idx]
                ant_chlor = ant_images[chlor_idx]

                ant_deprot_ppm = ant_ppm[deprot_idx]
                ant_chlor_ppm = ant_ppm[chlor_idx]

                if has_posterior:
                    post_deprot = post_images[deprot_idx]
                    post_chlor = post_images[chlor_idx]
                    post_deprot_ppm = post_ppm[deprot_idx]
                    post_chlor_ppm = post_ppm[chlor_idx]
                else:
                    post_deprot = post_chlor = None
                    post_deprot_ppm = post_chlor_ppm = None

                # Shared clips across anterior + posterior (or anterior-only)
                deprot_imgs = [ant_deprot] + ([post_deprot] if has_posterior else [])
                chlor_imgs = [ant_chlor] + ([post_chlor] if has_posterior else [])
                deprot_clip = compute_shared_clip(deprot_imgs)
                chlor_clip = compute_shared_clip(chlor_imgs)

                # Section PNGs — anterior
                chunk_pngs += generate_section_pngs(
                    ant_ds, ant_deprot, ant_chlor,
                    ant_angles, deprot_clip, chlor_clip,
                    ant_dir / folder_name, upscale_factor,
                    metabolite_name=safe_name,
                )

                # Section PNGs — posterior
                if has_posterior:
                    chunk_pngs += generate_section_pngs(
                        post_ds, post_deprot, post_chlor,
                        post_angles, deprot_clip, chlor_clip,
                        post_dir / folder_name, upscale_factor,
                        metabolite_name=safe_name,
                    )

                # Intensity bars
                save_png(
                    make_intensity_bar(deprot_clip),
                    bars_dir / f'{folder_name}_deprotonated.png',
                )
                save_png(
                    make_intensity_bar(chlor_clip),
                    bars_dir / f'{folder_name}_chloride.png',
                )
                chunk_pngs += 2

                # Coverage stats (tissue)
                ant_deprot_cov = compute_coverage(ant_deprot)
                ant_chlor_cov = compute_coverage(ant_chlor)
                post_deprot_cov = compute_coverage(post_deprot) if has_posterior else None
                post_chlor_cov = compute_coverage(post_chlor) if has_posterior else None

                # Matrix contamination (intensity ratio: matrix_mean / tissue_mean)
                ant_matrix_deprot_ratio = compute_matrix_tissue_ratio(
                    ant_deprot, ant_matrix_mask, ant_tissue_masks)
                ant_matrix_chlor_ratio = compute_matrix_tissue_ratio(
                    ant_chlor, ant_matrix_mask, ant_tissue_masks)
                if has_posterior:
                    post_matrix_deprot_ratio = compute_matrix_tissue_ratio(
                        post_deprot, post_matrix_mask, post_tissue_masks)
                    post_matrix_chlor_ratio = compute_matrix_tissue_ratio(
                        post_chlor, post_matrix_mask, post_tissue_masks)
                else:
                    post_matrix_deprot_ratio = None
                    post_matrix_chlor_ratio = None

                # Mass accuracy stats (pooled across slides per adduct)
                deprot_ppm_imgs = [ant_deprot_ppm] + ([post_deprot_ppm] if has_posterior else [])
                chlor_ppm_imgs = [ant_chlor_ppm] + ([post_chlor_ppm] if has_posterior else [])
                deprot_acc = compute_mass_accuracy(deprot_ppm_imgs)
                chlor_acc = compute_mass_accuracy(chlor_ppm_imgs)

                # Pooled coverage for quality scoring
                deprot_arrays = [ant_deprot.ravel()] + ([post_deprot.ravel()] if has_posterior else [])
                chlor_arrays = [ant_chlor.ravel()] + ([post_chlor.ravel()] if has_posterior else [])
                deprot_cov_pooled = compute_coverage(np.concatenate(deprot_arrays))
                chlor_cov_pooled = compute_coverage(np.concatenate(chlor_arrays))

                # Quality scores (isoScope err2score)
                deprot_score = None
                if deprot_acc is not None:
                    deprot_score = compute_quality_score(
                        deprot_cov_pooled, deprot_acc['mean_ppm'],
                        deprot_acc['std_ppm'], tolerance_ppm)
                chlor_score = None
                if chlor_acc is not None:
                    chlor_score = compute_quality_score(
                        chlor_cov_pooled, chlor_acc['mean_ppm'],
                        chlor_acc['std_ppm'], tolerance_ppm)

                # Manifest entry
                entry = {
                    'formula': t['formula'],
                    'neutral_mass': round(t['neutral_mass'], 4),
                    'deprotonated_mz': round(t['deprot_mz'], 4),
                    'chloride_mz': round(t['chlor_mz'], 4),
                    'deprotonated_clip': round(deprot_clip, 4),
                    'chloride_clip': round(chlor_clip, 4),
                    'coverage': {
                        'anterior_deprotonated': round(ant_deprot_cov, 4),
                        'anterior_chloride': round(ant_chlor_cov, 4),
                        'posterior_deprotonated': round(post_deprot_cov, 4) if post_deprot_cov is not None else None,
                        'posterior_chloride': round(post_chlor_cov, 4) if post_chlor_cov is not None else None,
                    },
                    'matrix_ratio': {
                        'anterior_deprotonated': round(ant_matrix_deprot_ratio, 4) if ant_matrix_deprot_ratio is not None else None,
                        'anterior_chloride': round(ant_matrix_chlor_ratio, 4) if ant_matrix_chlor_ratio is not None else None,
                        'posterior_deprotonated': round(post_matrix_deprot_ratio, 4) if post_matrix_deprot_ratio is not None else None,
                        'posterior_chloride': round(post_matrix_chlor_ratio, 4) if post_matrix_chlor_ratio is not None else None,
                    },
                    'mass_accuracy': {
                        'deprotonated': deprot_acc,
                        'chloride': chlor_acc,
                    },
                    'quality': {
                        'deprotonated': deprot_score,
                        'chloride': chlor_score,
                    },
                    'directory': folder_name,
                }
                # Provenance + METASPACE confidence (optional list columns). Absent
                # -> entry has no 'source' and the viewer treats it as curated. No
                # Entry compatibility is checked against the full target identity.
                src = t.get('source')
                if isinstance(src, str) and src.strip():
                    entry['source'] = src.strip()
                    for k in ('ms_fdr', 'ms_msm', 'n_isobars'):
                        v = t.get(k)
                        if v is not None and v == v:        # not None, not NaN
                            entry[k] = int(v) if k == 'n_isobars' else round(float(v), 4)
                if t['name'] in mz_overlaps:
                    entry['mz_overlaps'] = mz_overlaps[t['name']]

                # Quality flags based on coverage, clip, and mass accuracy
                cov_values = [ant_deprot_cov, ant_chlor_cov]
                if has_posterior:
                    cov_values.extend([post_deprot_cov, post_chlor_cov])
                max_cov = max(cov_values)
                flags = []
                if max_cov == 0:
                    flags.append('no_signal')
                elif max_cov < 0.01:
                    flags.append('very_low_signal')
                if deprot_clip == 0 and chlor_clip == 0:
                    flags.append('zero_clip')
                if t['name'] in mz_overlaps:
                    flags.append('mz_overlap')
                # Matrix background: flag only if the BEST adduct (cleanest) still
                # exceeds threshold.  Per-adduct max across sections, then take min.
                deprot_ratios = [r for r in [ant_matrix_deprot_ratio, post_matrix_deprot_ratio] if r is not None]
                chlor_ratios = [r for r in [ant_matrix_chlor_ratio, post_matrix_chlor_ratio] if r is not None]
                deprot_max = max(deprot_ratios) if deprot_ratios else None
                chlor_max = max(chlor_ratios) if chlor_ratios else None
                adduct_maxes = [r for r in [deprot_max, chlor_max] if r is not None]
                if adduct_maxes and min(adduct_maxes) > MATRIX_RATIO_THRESHOLD:
                    flags.append('matrix_background')
                # Flag poor mass accuracy (score < 0.3 in best adduct)
                best_qs = 0.0
                if deprot_score:
                    best_qs = max(best_qs, deprot_score['quality_score'])
                if chlor_score:
                    best_qs = max(best_qs, chlor_score['quality_score'])
                if max_cov > 0 and best_qs < 0.3:
                    flags.append('poor_mass_accuracy')
                if flags:
                    entry['quality_flags'] = flags

                manifest['metabolites'][sanitize_name(t['name'])] = entry

            # Free chunk memory
            del ant_images, ant_ppm
            if has_posterior:
                del post_images, post_ppm

            # Incremental manifest write — atomic to prevent corruption if interrupted
            manifest['last_update'] = datetime.now(timezone.utc).isoformat()
            assert_inputs_unchanged(run_identity)
            write_manifest_atomic(manifest, manifest_path)

            elapsed = time.time() - t0
            total_pngs += chunk_pngs
            rate = chunk_pngs / elapsed if elapsed > 0 else 0
            print(f"    {chunk_pngs} PNGs in {elapsed:.1f}s ({rate:.0f} img/s)")

        # --- Scale bar ---
        sbar, _ = make_scale_bar(pixel_size_um=pixel_size_um)
        sbar = upscale(sbar, factor=upscale_factor)
        save_png(sbar, exp_dir / 'scale_bar.png')

        # --- Quality summary ---
        n_in_manifest = len(manifest['metabolites'])
        n_no_signal = sum(
            1 for m in manifest['metabolites'].values()
            if 'no_signal' in m.get('quality_flags', [])
        )
        n_low_signal = sum(
            1 for m in manifest['metabolites'].values()
            if 'very_low_signal' in m.get('quality_flags', [])
        )
        n_overlap = sum(
            1 for m in manifest['metabolites'].values()
            if 'mz_overlap' in m.get('quality_flags', [])
        )
        n_clean = n_in_manifest - n_no_signal - n_low_signal

        n_failed = len(set(targets_by_key) - set(manifest['metabolites']))
        manifest['run_status'] = 'incomplete' if n_failed > 0 else 'complete'
        manifest['failed_metabolites'] = n_failed
        manifest['last_update'] = datetime.now(timezone.utc).isoformat()
        assert_inputs_unchanged(run_identity)
        write_manifest_atomic(manifest, manifest_path)

        total_elapsed = time.time() - t_experiment
        print(f"\n{'='*60}")
        print(f"Experiment {experiment_name} {manifest['run_status']}")
        print(f"  {total_pngs:,} PNGs in {total_elapsed/60:.1f} min")
        print(f"  Manifest: {manifest_path} ({n_in_manifest} metabolites)")
        print(f"  Quality: {n_clean} with signal, "
              f"{n_low_signal} very low (<1%), "
              f"{n_no_signal} no signal, "
              f"{n_overlap} with m/z overlaps")

        # --- Extraction failure summary ---
        if n_failed > 0:
            print(f"\n⚠ WARNING: {n_failed} metabolites failed extraction and were skipped")
            print(f"  Run with --resume to retry failed chunks")

        print(f"{'='*60}")

        if n_failed > 0:
            raise RuntimeError(
                f"Experiment {experiment_name} incomplete: "
                f"{n_failed} metabolites failed extraction. "
                "The partial manifest was saved; retry with --resume."
            )

        return manifest

    finally:
        tee.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='MALDI pipeline: imzML → per-section per-metabolite PNGs',
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        '--experiment', type=str,
        help="Experiment name, e.g. 'experiment_1'.",
    )
    group.add_argument(
        '--all', action='store_true',
        help='Process all experiments.',
    )
    parser.add_argument(
        '--metabolite-list', type=str, required=True,
        help='Path to metabolite list (.xlsx or .csv).',
    )
    parser.add_argument(
        '--output-dir', type=str,
        default=str(PROJECT_ROOT / 'shared' / 'outputs' / 'pipeline'),
        help='Output directory (default: shared/outputs/pipeline/).',
    )
    parser.add_argument(
        '--upscale', type=int, default=DEFAULT_UPSCALE,
        help=f'Nearest-neighbor upscale factor (default: {DEFAULT_UPSCALE}).',
    )
    parser.add_argument(
        '--chunk-size', type=int, default=CHUNK_METABOLITES,
        help=f'Metabolites per extraction chunk (default: {CHUNK_METABOLITES}).',
    )
    parser.add_argument(
        '--resume', action='store_true',
        help='Resume a matching schema-3 run after validating inputs and completed outputs.',
    )
    parser.add_argument(
        '--limit', type=int, default=None,
        help='Process only the first N metabolites (for testing).',
    )

    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive')

    # Load config and metabolite list
    config = load_extraction_config()
    metabolite_df = load_metabolite_list(args.metabolite_list)
    if args.limit:
        metabolite_df = metabolite_df.head(args.limit)
    output_dir = Path(args.output_dir)

    print(f"Metabolite list: {args.metabolite_list} ({len(metabolite_df)} rows)")
    print(f"Output: {output_dir}")

    # Determine experiments
    if args.all:
        experiments = get_experiment_names(config)
    else:
        experiments = [args.experiment]

    print(f"Experiments: {experiments}")

    # Process
    for exp_name in experiments:
        process_experiment(
            config, exp_name, metabolite_df, output_dir,
            upscale_factor=args.upscale,
            chunk_size=args.chunk_size,
            resume=args.resume,
        )

    print("\nPipeline complete.")


if __name__ == '__main__':
    main()
