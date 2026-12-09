#!/usr/bin/env python3
"""
CLI runner for GPU-accelerated spatial analysis.

Run from the repository root (on a GPU node when cuML is installed):

    python shared/lib/spatial/analysis_runner.py \\
        --dataset dataset_a \\
        --analysis pca \\
        --n-components 20 \\
        --scaling pareto

Supports:
- PCA (dimensionality reduction)
- NMF (non-negative matrix factorization)
- K-means (clustering)
- HDBSCAN (density-based clustering)

With optional cross-age analysis (--cross-age) that concatenates all
sections for joint analysis.
"""

import argparse
import sys
import time
from pathlib import Path

import h5py

# Add project root to path for imports
PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.lib.spatial.gpu_analysis import (
    gpu_available,
    load_feature_matrix,
    load_multi_dataset,
    concatenate_sections,
    SCALING_FUNCTIONS,
    run_pca,
    run_nmf,
    run_kmeans,
    run_hdbscan,
    save_analysis_results,
)


# ---------------------------------------------------------------------------
# Default paths
# ---------------------------------------------------------------------------

DEFAULT_FEATURE_MATRIX_DIR = PROJECT_ROOT / 'shared' / 'outputs' / 'feature_matrices'
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / 'outputs' / 'analysis'
DEFAULT_CONTAMINATION_CSV = PROJECT_ROOT / 'outputs' / 'analysis' / 'matrix_contamination_classified.csv'


# ---------------------------------------------------------------------------
# Per-section analysis helper
# ---------------------------------------------------------------------------

def _run_per_section_analysis(
    data,
    sections_loaded,
    analysis,
    n_components,
    n_clusters,
    scaling,
    output_path,
    output_dir,
    dataset,
    filter_suffix="",
):
    """Run analysis independently on each section with separate loadings."""
    import json
    from datetime import datetime, timezone

    scale_func = SCALING_FUNCTIONS[scaling]
    all_results = {}

    print(f"\n{'='*60}")
    print(f"PER-SECTION ANALYSIS: {analysis.upper()}")
    print(f"{'='*60}")

    for section in sections_loaded:
        print(f"\n--- {section} ---")
        X = data['intensities'][section]
        coords = data['coordinates'][section]
        print(f"Pixels: {X.shape[0]:,}")

        # Scale
        if analysis != 'nmf':
            t0 = time.time()
            X_scaled, scaling_params = scale_func(X)
            print(f"Scaled ({scaling}) in {time.time()-t0:.2f}s")
        else:
            X_scaled = X
            scaling_params = None

        # Run analysis
        t0 = time.time()
        if analysis == 'pca':
            results = run_pca(X_scaled, n_components=n_components)
            var_total = results['explained_variance_ratio'].sum() * 100
            top3 = results['explained_variance_ratio'][:3] * 100
            print(f"PCA: {var_total:.1f}% variance in {time.time()-t0:.2f}s")
            print(f"  PC1={top3[0]:.1f}%, PC2={top3[1]:.1f}%, PC3={top3[2]:.1f}%")
        elif analysis == 'nmf':
            results = run_nmf(X_scaled, n_components=n_components)
            print(f"NMF: error={results['reconstruction_error']:.2f} in {time.time()-t0:.2f}s")
        elif analysis == 'kmeans':
            results = run_kmeans(X_scaled, n_clusters=n_clusters)
            print(f"K-means: inertia={results['inertia']:.2f} in {time.time()-t0:.2f}s")
        elif analysis == 'hdbscan':
            results = run_hdbscan(X_scaled)
            print(f"HDBSCAN: {results['n_clusters']} clusters in {time.time()-t0:.2f}s")

        all_results[section] = {
            'results': results,
            'scaling_params': scaling_params,
            'coordinates': coords,
        }

    # Save all results to single HDF5
    print(f"\nSaving to {output_path}...")

    with h5py.File(output_path, 'w') as f:
        f.attrs['analysis_type'] = analysis
        f.attrs['per_section'] = True
        f.attrs['date'] = datetime.now(timezone.utc).isoformat()
        f.attrs['source_h5'] = dataset
        f.attrs['grid_shape'] = data['grid_shape']
        f.attrs['sections'] = sections_loaded
        if analysis in ('pca', 'nmf'):
            f.attrs['n_components'] = n_components
        elif analysis == 'kmeans':
            f.attrs['n_clusters'] = n_clusters

        # Feature metadata
        dt_str = h5py.string_dtype()
        f.create_dataset('feature_names', data=data['feature_names'], dtype=dt_str)
        f.create_dataset('metabolite_names', data=data['metabolite_names'], dtype=dt_str)
        f.create_dataset('mz', data=data['mz'])

        # Per-section results
        for section in sections_loaded:
            grp = f.create_group(section)
            res = all_results[section]['results']
            coords = all_results[section]['coordinates']
            scaling_params = all_results[section]['scaling_params']

            grp.create_dataset('coordinates', data=coords)
            grp.attrs['gpu_accelerated'] = res.get('gpu_accelerated', False)

            if analysis == 'pca':
                grp.create_dataset('scores', data=res['scores'], compression='gzip')
                grp.create_dataset('components', data=res['components'])
                grp.create_dataset('explained_variance_ratio', data=res['explained_variance_ratio'])
                grp.create_dataset('singular_values', data=res['singular_values'])
            elif analysis == 'nmf':
                grp.create_dataset('coefficients', data=res['coefficients'], compression='gzip')
                grp.create_dataset('components', data=res['components'])
                grp.attrs['reconstruction_error'] = res['reconstruction_error']
            elif analysis == 'kmeans':
                grp.create_dataset('labels', data=res['labels'])
                grp.create_dataset('cluster_centers', data=res['cluster_centers'])
                grp.attrs['inertia'] = res['inertia']
            elif analysis == 'hdbscan':
                grp.create_dataset('labels', data=res['labels'])
                grp.attrs['n_clusters'] = res['n_clusters']
                grp.attrs['n_noise'] = res['n_noise']

            if scaling_params is not None:
                scale_grp = grp.create_group('scaling_params')
                scale_grp.create_dataset('mean', data=scaling_params['mean'])
                scale_grp.create_dataset('scale', data=scaling_params['scale'])
                scale_grp.attrs['method'] = scaling_params['method']

    # JSON manifest
    manifest_path = output_path.with_suffix('.json')
    manifest = {
        'h5_path': str(output_path),
        'analysis_type': analysis,
        'per_section': True,
        'date': datetime.now(timezone.utc).isoformat(),
        'source_dataset': dataset,
        'sections': sections_loaded,
        'n_features': len(data['feature_names']),
        'scaling_method': scaling if analysis != 'nmf' else 'none',
    }
    if analysis in ('pca', 'nmf'):
        manifest['n_components'] = n_components
    elif analysis == 'kmeans':
        manifest['n_clusters'] = n_clusters

    # Add per-section summaries
    manifest['section_summaries'] = {}
    for section in sections_loaded:
        res = all_results[section]['results']
        summary = {'gpu_accelerated': res.get('gpu_accelerated', False)}
        if analysis == 'pca':
            summary['explained_variance_total'] = float(res['explained_variance_ratio'].sum())
        elif analysis == 'nmf':
            summary['reconstruction_error'] = float(res['reconstruction_error'])
        elif analysis == 'kmeans':
            summary['inertia'] = float(res['inertia'])
        elif analysis == 'hdbscan':
            summary['n_clusters'] = res['n_clusters']
            summary['n_noise'] = res['n_noise']
        manifest['section_summaries'][section] = summary

    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=2)

    print(f"Saved: {output_path}")
    print(f"Manifest: {manifest_path}")

    print(f"\n{'='*60}")
    print(f"Per-section analysis complete")
    print(f"{'='*60}")

    return output_path, manifest_path


# ---------------------------------------------------------------------------
# Main analysis function
# ---------------------------------------------------------------------------

def run_analysis(
    dataset=None,
    datasets=None,
    analysis=None,
    n_components=None,
    n_clusters=None,
    scaling='pareto',
    cross_age=False,
    per_section=False,
    filter_matrix_contaminated=False,
    contamination_csv=None,
    sections=None,
    feature_matrix_dir=None,
    output_dir=None,
):
    """Run a spatial analysis on a feature matrix or multiple datasets.

    Parameters
    ----------
    dataset : str or None
        Single dataset name (e.g., 'dataset_a', 'dataset_b'). Mutually exclusive with datasets.
    datasets : list of str or None
        Multiple dataset names for joint analysis (e.g., ['dataset_a', 'dataset_b']).
        Mutually exclusive with dataset.
    analysis : str
        Analysis type: 'pca', 'nmf', 'kmeans', 'hdbscan'.
    n_components : int or None
        For PCA/NMF: number of components. Defaults: PCA=20, NMF=10.
    n_clusters : int or None
        For K-means: number of clusters. Default: 8.
    scaling : str
        Scaling method: 'pareto', 'unit', 'none'. Default: 'pareto'.
        Note: NMF ignores this and uses raw intensities.
    cross_age : bool
        If True, concatenate all sections for joint analysis (single dataset only).
    per_section : bool
        If True, run analysis independently on each section (single dataset only).
    filter_matrix_contaminated : bool
        If True, filter out features flagged as matrix-contaminated (joint only).
        Uses is_matrix_contaminated from feature matrices. Default: False.
    contamination_csv : str or Path or None
        Path to contamination classification CSV. When provided with
        --filter-matrix-contaminated, overrides HDF5 flags. Default: None.
    sections : list of str or None
        Which sections to analyze. Default: all available.
    feature_matrix_dir : Path or None
        Directory containing feature matrices.
    output_dir : Path or None
        Output directory for results.

    Returns
    -------
    tuple
        (h5_path, manifest_path) of saved results.
    """
    # Validate dataset/datasets arguments
    if dataset is None and datasets is None:
        raise ValueError("Must specify either --dataset or --datasets")
    if dataset is not None and datasets is not None:
        raise ValueError("Cannot specify both --dataset and --datasets")

    joint_dataset = datasets is not None

    # Convert single dataset to list for uniform handling
    if joint_dataset:
        if per_section or cross_age:
            raise ValueError("--per-section and --cross-age not supported with --datasets (joint analysis)")
        dataset_list = datasets
        dataset_name = "_".join(datasets)
    else:
        dataset_list = [dataset]
        dataset_name = dataset
    if feature_matrix_dir is None:
        feature_matrix_dir = DEFAULT_FEATURE_MATRIX_DIR
    if output_dir is None:
        output_dir = DEFAULT_OUTPUT_DIR

    feature_matrix_dir = Path(feature_matrix_dir)
    output_dir = Path(output_dir)

    # Set defaults for analysis-specific parameters
    if analysis == 'pca' and n_components is None:
        n_components = 20
    elif analysis == 'nmf' and n_components is None:
        n_components = 10
    elif analysis == 'kmeans' and n_clusters is None:
        n_clusters = 8

    # Load feature matrix (single or multi-dataset)
    print(f"\n{'='*60}")
    if joint_dataset:
        print(f"Joint Analysis: {' + '.join(dataset_list)} - {analysis.upper()}")
    else:
        print(f"Spatial Analysis: {dataset_name} - {analysis.upper()}")
    print(f"{'='*60}")
    print(f"GPU acceleration: {'ENABLED' if gpu_available() else 'DISABLED (CPU fallback)'}")

    t0 = time.time()
    if joint_dataset:
        data = load_multi_dataset(dataset_list, sections=sections,
                                 feature_matrix_dir=feature_matrix_dir,
                                 filter_matrix_contaminated=filter_matrix_contaminated,
                                 contamination_csv=contamination_csv)
        print(f"Loaded {len(dataset_list)} datasets in {time.time()-t0:.1f}s")
    else:
        h5_path = feature_matrix_dir / f'{dataset}_feature_matrix.h5'
        if not h5_path.exists():
            print(f"Error: Feature matrix not found: {h5_path}")
            sys.exit(1)
        print(f"Feature matrix: {h5_path}")
        data = load_feature_matrix(h5_path, sections=sections)
        print(f"Loaded in {time.time()-t0:.1f}s")

    n_features = len(data['feature_names'])

    # Issue #8 fix: Validate n_components for PCA/NMF
    if analysis in ('pca', 'nmf'):
        if n_components > n_features:
            raise ValueError(
                f"n_components ({n_components}) cannot exceed number of features ({n_features}).\n"
                f"{'Shared features: ' + str(n_features) if joint_dataset else ''}"
            )

    if joint_dataset:
        # Joint dataset: intensities already concatenated
        total_pixels = data['intensities'].shape[0]
        sections_loaded = data['section_names']
        print(f"Datasets: {data['dataset_names']}")
        print(f"Dataset-sections: {data['dataset_section_labels']}")
        print(f"Sections: {sections_loaded}")
        print(f"Features (shared): {n_features}")
        print(f"Total pixels: {total_pixels:,}")
    else:
        # Single dataset: intensities in dict by section
        sections_loaded = data['section_names']
        total_pixels = sum(data['intensities'][s].shape[0] for s in sections_loaded)
        print(f"Sections: {sections_loaded}")
        print(f"Features: {n_features}")
        print(f"Total pixels: {total_pixels:,}")

    # Output filename suffix for filtered results
    filter_suffix = ""
    if filter_matrix_contaminated:
        filter_suffix = "_filtered"

    # Build output filename
    if joint_dataset:
        # Joint dataset: use "joint_DS1_DS2" prefix
        prefix = f"joint_{'_'.join(dataset_list)}"
    else:
        prefix = dataset_name

    if analysis in ('pca', 'nmf'):
        if analysis == 'nmf':
            # NMF uses raw intensities, not scaled
            output_name = f"{prefix}_{analysis}_{n_components}comp"
        else:
            output_name = f"{prefix}_{analysis}_{scaling}_{n_components}comp"
    elif analysis == 'kmeans':
        output_name = f"{prefix}_{analysis}_{scaling}_{n_clusters}clusters"
    elif analysis == 'hdbscan':
        output_name = f"{prefix}_{analysis}_{scaling}"

    if cross_age:
        output_name += "_crossage"
    if per_section:
        output_name += "_persection"
    output_name += filter_suffix

    output_path = output_dir / f"{output_name}.h5"

    # Per-section mode: run analysis independently on each section
    if per_section:
        return _run_per_section_analysis(
            data=data,
            sections_loaded=sections_loaded,
            analysis=analysis,
            n_components=n_components,
            n_clusters=n_clusters,
            scaling=scaling,
            output_path=output_path,
            output_dir=output_dir,
            dataset=dataset,
            filter_suffix=filter_suffix,
        )

    # Joint analysis mode (default or cross_age or joint_dataset)
    if joint_dataset:
        # Joint dataset: data already concatenated by load_multi_dataset()
        print("\nUsing joint multi-dataset data...")
        X = data['intensities']
        concatenated = None  # Not applicable for joint datasets
        print(f"Data shape: {X.shape}")
    elif cross_age or not per_section:
        # Single dataset: concatenate sections
        if cross_age:
            print("\nConcatenating sections for joint analysis...")
        concatenated = concatenate_sections(data, sections_loaded)
        X = concatenated['intensities']
        print(f"Data shape: {X.shape}")
    else:
        raise RuntimeError("Unexpected code path: neither joint_dataset, cross_age, nor per_section")

    # Apply scaling (except for NMF which needs non-negative input)
    scaling_params = None
    if analysis != 'nmf':
        print(f"\nApplying {scaling} scaling...")
        t0 = time.time()
        scale_func = SCALING_FUNCTIONS[scaling]
        X_scaled, scaling_params = scale_func(X)
        print(f"Scaling done in {time.time()-t0:.1f}s")
    else:
        print("\nNMF: using raw intensities (no scaling)")
        X_scaled = X

    # Run analysis
    print(f"\nRunning {analysis.upper()}...")
    t0 = time.time()

    if analysis == 'pca':
        results = run_pca(X_scaled, n_components=n_components)
        print(f"PCA done in {time.time()-t0:.1f}s")
        print(f"Explained variance: {results['explained_variance_ratio'].sum()*100:.1f}% "
              f"({n_components} components)")
        top3 = results['explained_variance_ratio'][:3] * 100
        print(f"Top 3 PCs: {top3[0]:.1f}%, {top3[1]:.1f}%, {top3[2]:.1f}%")

    elif analysis == 'nmf':
        results = run_nmf(X_scaled, n_components=n_components)
        print(f"NMF done in {time.time()-t0:.1f}s")
        print(f"Reconstruction error: {results['reconstruction_error']:.2f}")

    elif analysis == 'kmeans':
        results = run_kmeans(X_scaled, n_clusters=n_clusters)
        print(f"K-means done in {time.time()-t0:.1f}s")
        print(f"Inertia: {results['inertia']:.2f}")
        # Count pixels per cluster
        labels = results['labels']
        for k in range(n_clusters):
            count = (labels == k).sum()
            print(f"  Cluster {k}: {count:,} pixels ({count/len(labels)*100:.1f}%)")

    elif analysis == 'hdbscan':
        results = run_hdbscan(X_scaled)
        print(f"HDBSCAN done in {time.time()-t0:.1f}s")
        print(f"Found {results['n_clusters']} clusters, {results['n_noise']:,} noise pixels")

    # Save results
    print(f"\nSaving results to {output_path}...")
    h5_out, json_out = save_analysis_results(
        results=results,
        output_path=output_path,
        analysis_type=analysis,
        data=data,
        scaling_params=scaling_params,
        cross_age=cross_age,
        concatenated_info=concatenated,
        joint_dataset=joint_dataset,
    )
    print(f"Saved: {h5_out}")
    print(f"Manifest: {json_out}")

    print(f"\n{'='*60}")
    if joint_dataset:
        print(f"Analysis complete: {' + '.join(dataset_list)} - {analysis.upper()}")
    else:
        print(f"Analysis complete: {dataset_name} - {analysis.upper()}")
    print(f"{'='*60}")

    return h5_out, json_out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description='GPU-accelerated spatial analysis for MALDI feature matrices.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # PCA with 20 components, Pareto scaling (single dataset)
  analysis_runner.py --dataset dataset_a --analysis pca --n-components 20

  # Joint anterior+posterior PCA (multi-dataset)
  analysis_runner.py --datasets dataset_a dataset_b --analysis pca --n-components 20

  # K-means with 8 clusters
  analysis_runner.py --dataset dataset_a --analysis kmeans --n-clusters 8

  # Cross-age joint PCA (all sections concatenated within one dataset)
  analysis_runner.py --dataset dataset_a --analysis pca --cross-age

  # NMF (always uses raw intensities)
  analysis_runner.py --dataset dataset_a --analysis nmf --n-components 10
        """,
    )

    parser.add_argument(
        '--dataset', type=str, default=None,
        help="Single dataset name (e.g., 'dataset_a', 'dataset_b'). Mutually exclusive with --datasets.",
    )
    parser.add_argument(
        '--datasets', type=str, nargs='+', default=None,
        help="Multiple datasets for joint analysis (e.g., dataset_a dataset_b). Mutually exclusive with --dataset.",
    )
    parser.add_argument(
        '--analysis', type=str, required=True,
        choices=['pca', 'nmf', 'kmeans', 'hdbscan'],
        help="Analysis type.",
    )
    parser.add_argument(
        '--n-components', type=int, default=None,
        help="Number of components for PCA/NMF. Default: PCA=20, NMF=10.",
    )
    parser.add_argument(
        '--n-clusters', type=int, default=None,
        help="Number of clusters for K-means. Default: 8.",
    )
    parser.add_argument(
        '--scaling', type=str, default='pareto',
        choices=['pareto', 'unit', 'none'],
        help="Scaling method. Default: pareto. Ignored for NMF.",
    )
    parser.add_argument(
        '--cross-age', action='store_true',
        help="Concatenate all sections for joint analysis.",
    )
    parser.add_argument(
        '--per-section', action='store_true',
        help="Run analysis independently on each section (separate loadings per age).",
    )
    parser.add_argument(
        '--sections', type=str, nargs='+', default=None,
        help="Specific sections to analyze (e.g., P5 P10). Default: all.",
    )
    parser.add_argument(
        '--filter-matrix-contaminated', action='store_true',
        help="Filter out matrix-contaminated features (joint analysis only).",
    )
    parser.add_argument(
        '--contamination-csv', type=str, default=None,
        help=(
            "Path to contamination classification CSV. When provided with "
            "--filter-matrix-contaminated, uses classifier-based pruning instead of "
            f"HDF5 flags. Default: {DEFAULT_CONTAMINATION_CSV}"
        ),
    )
    parser.add_argument(
        '--feature-matrix-dir', type=str, default=None,
        help=f"Feature matrix directory. Default: {DEFAULT_FEATURE_MATRIX_DIR}",
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help=f"Output directory. Default: {DEFAULT_OUTPUT_DIR}",
    )

    args = parser.parse_args()

    # Convert paths
    feature_matrix_dir = Path(args.feature_matrix_dir) if args.feature_matrix_dir else None
    output_dir = Path(args.output_dir) if args.output_dir else None

    # Resolve contamination CSV: use default if --filter-matrix-contaminated but no explicit CSV
    contamination_csv = args.contamination_csv
    if contamination_csv is None and args.filter_matrix_contaminated:
        contamination_csv = str(DEFAULT_CONTAMINATION_CSV)

    run_analysis(
        dataset=args.dataset,
        datasets=args.datasets,
        analysis=args.analysis,
        n_components=args.n_components,
        n_clusters=args.n_clusters,
        scaling=args.scaling,
        cross_age=args.cross_age,
        per_section=args.per_section,
        filter_matrix_contaminated=args.filter_matrix_contaminated,
        contamination_csv=contamination_csv,
        sections=args.sections,
        feature_matrix_dir=feature_matrix_dir,
        output_dir=output_dir,
    )


if __name__ == '__main__':
    main()
