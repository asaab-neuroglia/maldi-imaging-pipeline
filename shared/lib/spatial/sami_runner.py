#!/usr/bin/env python3
"""
CLI for running SAMI-style spatial analysis pipeline.

Implements the full Clarke et al. 2025 workflow:
1. Load feature matrix from HDF5
2. Convert to AnnData
3. Normalize (Pareto scaling — data is already RMS-normalized at conversion)
4. Leiden clustering
5. Marker identification
6. Visualization

Usage:
    # Run clustering on one section
    python -m shared.lib.spatial.sami_runner --dataset dataset_a --section P5 --resolution 1.0

    # Run clustering and marker identification
    python -m shared.lib.spatial.sami_runner --dataset dataset_a --section P5 --resolution 1.0 --markers

    # Resolution sweep
    python -m shared.lib.spatial.sami_runner --dataset dataset_a --section P5 --resolution-sweep

    # All sections for a dataset
    python -m shared.lib.spatial.sami_runner --dataset dataset_a --all-sections --resolution 1.0
"""

import argparse
import subprocess
import sys
from pathlib import Path

import pandas as pd

from shared.lib.core.config_loader import PROJECT_ROOT


def main():
    parser = argparse.ArgumentParser(
        description='SAMI-style spatial analysis pipeline for MALDI metabolomics.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Basic clustering
    python -m shared.lib.spatial.sami_runner --dataset dataset_a --section P5 --resolution 1.0

    # With marker identification
    python -m shared.lib.spatial.sami_runner --dataset dataset_a --section P5 --resolution 1.0 --markers

    # Test multiple resolutions
    python -m shared.lib.spatial.sami_runner --dataset dataset_a --section P5 --resolution-sweep

    # All sections
    python -m shared.lib.spatial.sami_runner --dataset dataset_a --all-sections --resolution 1.0
        """
    )

    # Dataset selection
    parser.add_argument(
        '--dataset', type=str, required=True,
        help='Dataset name: the prefix of <dataset>_feature_matrix.h5 in --feature-matrix-dir.',
    )

    # Section selection
    section_group = parser.add_mutually_exclusive_group(required=True)
    section_group.add_argument(
        '--section', type=str,
        choices=['P5', 'P10', 'P21', 'P60'],
        help='Single section to analyze.',
    )
    section_group.add_argument(
        '--all-sections', action='store_true',
        help='Run on all sections (P5, P10, P21, P60).',
    )

    # Clustering parameters
    parser.add_argument(
        '--resolution', type=float, default=1.0,
        help='Leiden resolution parameter (default: 1.0). Higher = more clusters.',
    )
    parser.add_argument(
        '--resolution-sweep', action='store_true',
        help='Test multiple resolutions (0.5, 1.0, 1.4, 2.0) and compare.',
    )
    parser.add_argument(
        '--n-pcs', type=int, default=20,
        help='Number of PCs for neighbor graph (default: 20).',
    )
    parser.add_argument(
        '--n-neighbors', type=int, default=15,
        help='Number of neighbors for graph (default: 15).',
    )
    parser.add_argument(
        '--random-state', type=int, default=42,
        help='Random seed for reproducibility (default: 42).',
    )

    # Normalization
    parser.add_argument(
        '--norm-method', type=str, default='pareto',
        choices=['sami', 'tic', 'log', 'pareto', 'zscore', 'range'],
        help='Normalization method (default: pareto). Data is already RMS-normalized at conversion.',
    )

    # Marker identification
    parser.add_argument(
        '--markers', action='store_true',
        help='Run marker identification after clustering.',
    )
    parser.add_argument(
        '--adj-pval-cutoff', type=float, default=0.05,
        help='Adjusted p-value cutoff for markers (default: 0.05).',
    )
    parser.add_argument(
        '--top-markers', type=int, default=50,
        help='Number of top markers per cluster (default: 50).',
    )

    # Contamination filtering
    parser.add_argument(
        '--filter-matrix-contaminated', action='store_true',
        help='Filter out matrix-contaminated features before clustering.',
    )
    parser.add_argument(
        '--contamination-csv', type=str,
        default=str(PROJECT_ROOT / 'outputs' / 'analysis' / 'matrix_contamination_classified.csv'),
        help='Path to contamination classification CSV.',
    )

    # I/O
    parser.add_argument(
        '--feature-matrix-dir', type=str,
        default=str(PROJECT_ROOT / 'shared' / 'outputs' / 'feature_matrices'),
        help='Directory containing feature matrix HDF5 files.',
    )
    parser.add_argument(
        '--output-dir', type=str,
        default=str(PROJECT_ROOT / 'outputs' / 'leiden'),
        help='Output directory for results.',
    )
    parser.add_argument(
        '--no-plots', action='store_true',
        help='Skip plot generation (save time).',
    )

    args = parser.parse_args()

    # Import after parsing to show help faster
    from shared.lib.spatial.adata_converter import h5_to_adata
    from shared.lib.spatial.sami_norm import normalize_adata
    from shared.lib.spatial.leiden_pipeline import LeidenClustering, run_leiden_resolution_sweep
    from shared.lib.spatial.marker_analysis import find_all_markers

    # Paths
    feature_matrix_dir = Path(args.feature_matrix_dir)
    output_dir = Path(args.output_dir)

    h5_path = feature_matrix_dir / f'{args.dataset}_feature_matrix.h5'
    if not h5_path.exists():
        print(f"Error: Feature matrix not found: {h5_path}")
        print("Run build_feature_matrix.py first to create it.")
        sys.exit(1)

    # Determine sections
    if args.all_sections:
        sections = ['P5', 'P10', 'P21', 'P60']
    else:
        sections = [args.section]

    # Build contamination prune set (once, before section loop)
    contam_prune_set = set()
    if args.filter_matrix_contaminated:
        import pandas as pd
        csv_path = Path(args.contamination_csv)
        if not csv_path.exists():
            print(f"Error: Contamination CSV not found: {csv_path}")
            sys.exit(1)
        contam_df = pd.read_csv(csv_path)
        prune_classifications = {
            'contaminated', 'matrix_dominated',
            'pure_contaminant', 'suspect_contaminant',
        }
        for _, row in contam_df.iterrows():
            if row['classification'] in prune_classifications:
                contam_prune_set.add(f"{row['name']} {row['adduct']}")
        print(f"Contamination filter: {len(contam_prune_set)} features to prune")

    print(f"\n{'#'*70}")
    print(f"SAMI Spatial Analysis Pipeline")
    print(f"{'#'*70}")
    print(f"Dataset: {args.dataset}")
    print(f"Sections: {sections}")
    print(f"Feature matrix: {h5_path}")
    print(f"Output: {output_dir}")
    print(f"Normalization: {args.norm_method}")
    print(f"Resolution: {args.resolution}" if not args.resolution_sweep else "Resolution: sweep")
    print(f"Markers: {args.markers}")
    print(f"Contamination filter: {'ON' if args.filter_matrix_contaminated else 'OFF'}")
    print(f"{'#'*70}")

    # Process each section
    for section in sections:
        print(f"\n\n{'='*70}")
        print(f"Processing: {args.dataset} / {section}")
        print(f"{'='*70}")

        # Load data
        print(f"\n1. Loading AnnData from {h5_path}...")
        adata = h5_to_adata(h5_path, section)
        print(f"   Shape: {adata.shape[0]} pixels x {adata.shape[1]} features")

        # Filter contaminated features
        if contam_prune_set:
            keep_mask = ~adata.var_names.isin(contam_prune_set)
            n_before = adata.shape[1]
            adata = adata[:, keep_mask].copy()
            n_pruned = n_before - adata.shape[1]
            print(f"   Pruned {n_pruned} contaminated features → {adata.shape[1]} remaining")

        # Normalize
        print(f"\n2. Normalizing ({args.norm_method})...")
        normalize_adata(adata, method=args.norm_method, inplace=True)

        # Output path for this section
        section_output = output_dir / args.dataset / section
        section_output.mkdir(parents=True, exist_ok=True)

        # Clustering
        if args.resolution_sweep:
            print(f"\n3. Resolution sweep...")
            resolutions = [0.5, 1.0, 1.4, 2.0]
            results_df = run_leiden_resolution_sweep(
                adata=adata,
                result_path=section_output,
                section=section,
                resolutions=resolutions,
                n_pcs=args.n_pcs,
                n_neighbors=args.n_neighbors,
                random_state=args.random_state,
                save_plots=not args.no_plots,
            )

            # Find best resolution by silhouette
            best_idx = results_df['silhouette_score'].idxmax()
            best_res = results_df.loc[best_idx, 'resolution']
            best_sil = results_df.loc[best_idx, 'silhouette_score']
            print(f"\nBest resolution: {best_res} (silhouette={best_sil:.4f})")

            # Load best result for marker analysis
            if args.markers:
                best_h5ad = section_output / f"{section}_res{best_res}.h5ad"
                import scanpy as sc
                adata = sc.read(best_h5ad)

        else:
            print(f"\n3. Leiden clustering (resolution={args.resolution})...")
            leiden = LeidenClustering(
                result_path=section_output,
                section=section,
                resolution=args.resolution,
                n_pcs=args.n_pcs,
                n_neighbors=args.n_neighbors,
                random_state=args.random_state,
            )
            adata = leiden.run(adata, save=True)

            # Generate cluster plots in R (project rule: all figures in R)
            if not args.no_plots:
                print(f"\n4. Generating cluster plots (R)...")
                coords = adata.obsm['spatial']
                umap = adata.obsm['X_umap']
                csv_p = section_output / f"{section}_cluster_data.csv"
                pd.DataFrame({
                    'spatial_x': coords[:, 0], 'spatial_y': coords[:, 1],
                    'umap_1': umap[:, 0], 'umap_2': umap[:, 1],
                    'cluster': adata.obs['leiden'].values.astype(int),
                }).to_csv(csv_p, index=False)
                r_script = PROJECT_ROOT / "shared" / "scripts" / "visualization" / "generate_cluster_plots.R"
                subprocess.run(["Rscript", str(r_script), str(csv_p),
                                str(section_output), section, args.dataset])

        # Marker identification
        if args.markers:
            print(f"\n5. Marker identification...")
            markers = find_all_markers(
                adata=adata,
                result_path=section_output,
                section=section,
                adj_pval_cutoff=args.adj_pval_cutoff,
                top=args.top_markers,
                create_volcano_plots=not args.no_plots,
            )
            print(f"   Found {len(markers)} markers across all clusters")

        print(f"\nResults saved to: {section_output}")

    print(f"\n\n{'#'*70}")
    print("Pipeline complete.")
    print(f"{'#'*70}")


if __name__ == '__main__':
    main()
