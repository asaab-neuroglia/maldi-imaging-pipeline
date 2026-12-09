"""
Run spatially-detrended Leiden clustering for all sections.

For each section:
1. Load existing matrix_filtered h5ad (border pixels + contamination already handled)
2. Fit 2nd-order polynomial surface per feature on raw intensities
3. Subtract spatial trend → Pareto scale → PCA → Leiden → UMAP
4. Export CSVs, markers, R plots

Output: outputs/leiden/{dataset}/{section}/detrended/
"""

import sys
import gc
import json
import subprocess
import numpy as np
import pandas as pd
import scanpy as sc
from pathlib import Path
from sklearn.metrics import silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from shared.lib.spatial.sami_norm import pareto_scale
from shared.lib.spatial.marker_analysis import MarkerFinder
from shared.lib.spatial.spatial_correction import SpatialCorrection

PROJECT_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = PROJECT_DIR / 'shared' / 'scripts' / 'visualization'
LEIDEN_DIR = PROJECT_DIR / 'outputs/leiden'


def spatial_detrend(X_raw, coords, degree=2):
    """Remove spatial trend via polynomial surface fit.

    Parameters
    ----------
    X_raw : np.ndarray, shape (n_pixels, n_features)
        Raw (RMS-normalized) intensities.
    coords : np.ndarray, shape (n_pixels, 2)
        Spatial coordinates [x, y].
    degree : int
        Polynomial degree (2 = quadratic surface).

    Returns
    -------
    X_detrended : np.ndarray
        Residuals after subtracting fitted surface.
    r2_per_feature : np.ndarray
        R^2 of polynomial fit per feature.
    """
    x = coords[:, 0].astype(np.float64)
    y = coords[:, 1].astype(np.float64)

    # Normalize coordinates to [0, 1] for numerical stability
    x_norm = (x - x.min()) / max(x.max() - x.min(), 1)
    y_norm = (y - y.min()) / max(y.max() - y.min(), 1)

    # Design matrix for degree-2 polynomial: 1, x, y, x^2, xy, y^2
    A = np.column_stack([
        np.ones(len(x_norm)),
        x_norm, y_norm,
        x_norm**2, x_norm * y_norm, y_norm**2,
    ])

    # Fit polynomial surface per feature (vectorized least-squares)
    coeffs, _, rank, sv = np.linalg.lstsq(A, X_raw, rcond=None)
    fitted = A @ coeffs

    # R^2 per feature
    ss_total = np.sum((X_raw - X_raw.mean(axis=0))**2, axis=0)
    ss_trend = np.sum((fitted - X_raw.mean(axis=0))**2, axis=0)
    with np.errstate(invalid='ignore', divide='ignore'):
        r2 = np.where(ss_total > 0, ss_trend / ss_total, 0)

    X_detrended = X_raw - fitted
    return X_detrended, r2


def compute_lateralization(adata):
    """Compute per-cluster lateralization using median x as midline."""
    coords = adata.obsm['spatial']
    midpoint = np.median(coords[:, 0])
    clusters = adata.obs['leiden'].values

    stats = []
    for cid in sorted(set(clusters), key=int):
        mask = clusters == cid
        x_vals = coords[mask, 0]
        n_right = np.sum(x_vals > midpoint)
        n_total = len(x_vals)
        pct_right = 100 * n_right / n_total
        lateralized = pct_right > 65 or pct_right < 35
        stats.append({
            'cluster': int(cid),
            'n_pixels': n_total,
            'pct_right': round(pct_right, 1),
            'lateralized': lateralized,
            'side': 'right' if pct_right > 65 else ('left' if pct_right < 35 else 'bilateral'),
        })
    return pd.DataFrame(stats)


def export_and_plot(adata, out_dir, section, dataset, spatial_correction=None):
    """Export CSVs, run markers, generate R plots."""
    coords = adata.obsm['spatial']
    umap = adata.obsm['X_umap']
    clusters = adata.obs['leiden'].values

    # Cluster data CSV
    pd.DataFrame({
        'spatial_x': coords[:, 0],
        'spatial_y': coords[:, 1],
        'umap_1': umap[:, 0],
        'umap_2': umap[:, 1],
        'cluster': clusters.astype(int),
    }).to_csv(out_dir / f'{section}_cluster_data.csv', index=False)

    # Markers
    marker_finder = MarkerFinder(result_path=str(out_dir), section=section,
                                 spatial_correction=spatial_correction)
    markers_df = marker_finder.find_markers(adata, adj_pval_cutoff=0.05, top=50)

    # Mask CSVs
    for cid in sorted(adata.obs['leiden'].unique(), key=int):
        in_cluster = (adata.obs['leiden'] == cid).astype(int).values
        pd.DataFrame({
            'x': coords[:, 0], 'y': coords[:, 1], 'in_cluster': in_cluster,
        }).to_csv(out_dir / f'{section}_cluster{cid}_mask.csv', index=False)

    # R plots
    cluster_csv = out_dir / f'{section}_cluster_data.csv'
    markers_csv = out_dir / f'{section}_markers.csv'
    ds_label = f'{dataset}-Detrended'

    r = subprocess.run([
        'Rscript', str(SCRIPTS_DIR / 'generate_cluster_plots.R'),
        str(cluster_csv), str(out_dir), section, ds_label
    ], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  WARNING: R cluster_plots failed: {r.stderr[:200]}")

    r = subprocess.run([
        'Rscript', str(SCRIPTS_DIR / 'generate_labeled_spatial.R'),
        str(cluster_csv), str(out_dir), section, ds_label
    ], capture_output=True, text=True)
    if r.returncode != 0:
        print(f"  WARNING: R labeled_spatial failed: {r.stderr[:200]}")

    for mask_csv in sorted(out_dir.glob(f'{section}_cluster*_mask.csv')):
        cid = mask_csv.stem.replace(f'{section}_cluster', '').replace('_mask', '')
        out_file = out_dir / f'{section}_cluster{cid}.png'
        r = subprocess.run([
            'Rscript', str(SCRIPTS_DIR / 'generate_combined_mask_volcano.R'),
            str(mask_csv), str(markers_csv), cid, str(out_file), section, ds_label
        ], capture_output=True, text=True)
        if r.returncode != 0:
            print(f"  WARNING: R combined_mask_volcano (cluster {cid}) failed: {r.stderr[:200]}")

    return markers_df


def process_section(dataset, section, output_subdir='detrended'):
    """Full detrended Leiden pipeline for one section."""
    h5ad_path = LEIDEN_DIR / dataset / section / 'matrix_filtered' / f'{section}_res1.0.h5ad'
    out_dir = LEIDEN_DIR / dataset / section / output_subdir

    if not h5ad_path.exists():
        print(f"  SKIP {dataset} {section}: no matrix_filtered h5ad")
        return None

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  {dataset} {section}")
    print(f"{'='*60}")

    # Load
    adata = sc.read(h5ad_path)
    print(f"  Loaded: {adata.shape[0]:,} pixels x {adata.shape[1]} features")

    if 'raw' not in adata.layers:
        print(f"  ERROR: no 'raw' layer in h5ad")
        return None

    # Detrend
    X_raw = np.asarray(adata.layers['raw'], dtype=np.float64)
    coords = adata.obsm['spatial']
    X_detrended, r2 = spatial_detrend(X_raw, coords)

    median_r2 = np.median(r2)
    n_r2_gt10 = np.sum(r2 > 0.1)
    print(f"  Spatial trend R^2: median={median_r2:.3f}, features with R^2>0.1: {n_r2_gt10}/{len(r2)}")

    # Save R^2
    pd.DataFrame({
        'feature': adata.var_names,
        'r2_spatial_trend': r2,
    }).sort_values('r2_spatial_trend', ascending=False).to_csv(
        out_dir / f'{section}_spatial_trend_r2.csv', index=False
    )

    # Pareto scale detrended data
    X_pareto = pareto_scale(X_detrended)
    adata.X = X_pareto.astype(np.float32)

    # PCA → Neighbors → UMAP → Leiden
    sc.pp.pca(adata, random_state=42)
    n_pcs = min(20, adata.obsm['X_pca'].shape[1])
    var_explained = adata.uns['pca']['variance_ratio'][:n_pcs].sum() * 100
    print(f"  PCA: {n_pcs} PCs, {var_explained:.1f}% variance")

    sc.pp.neighbors(adata, n_pcs=n_pcs, n_neighbors=15, random_state=42)
    sc.tl.umap(adata, random_state=42)
    sc.tl.leiden(adata, resolution=1.0, random_state=42,
                 flavor='igraph', n_iterations=2, directed=False)

    n_clusters = adata.obs['leiden'].nunique()
    labels = adata.obs['leiden'].astype(int).values
    X_pca = adata.obsm['X_pca'][:, :n_pcs]
    sil = silhouette_score(X_pca, labels) if len(np.unique(labels)) >= 2 else 0.0
    print(f"  Leiden: {n_clusters} clusters, silhouette={sil:.4f}")

    # Store metadata
    adata.uns['leiden_params'] = {
        'resolution': 1.0, 'n_pcs': n_pcs, 'n_neighbors': 15,
        'n_clusters': n_clusters, 'silhouette_score': sil,
        'section': section, 'approach': 'detrended',
        'spatial_detrend_degree': 2, 'spatial_trend_median_r2': float(median_r2),
    }

    # Save h5ad
    adata.write(out_dir / f'{section}_res1.0.h5ad')

    # Lateralization
    lat = compute_lateralization(adata)
    lat.to_csv(out_dir / f'{section}_lateralization.csv', index=False)
    n_lat = lat['lateralized'].sum()
    n_bi = (~lat['lateralized']).sum()
    print(f"  Lateralization: {n_lat}/{n_clusters} lateralized, {n_bi}/{n_clusters} bilateral")

    # Spatial autocorrelation correction
    print(f"  Computing spatial autocorrelation correction...")
    sc_corr = SpatialCorrection(adata, k=8)

    # Save per-feature Moran's I CSV
    morans_df = sc_corr.to_dataframe()
    morans_df.to_csv(out_dir / f'{section}_morans_i.csv', index=False)

    valid_i = sc_corr.morans_i[~np.isnan(sc_corr.morans_i)]
    morans_median = float(np.median(valid_i)) if len(valid_i) > 0 else 0.0
    morans_mean = float(np.mean(valid_i)) if len(valid_i) > 0 else 0.0

    # Export + plots
    print(f"  Generating markers + R plots...")
    export_and_plot(adata, out_dir, section, dataset, spatial_correction=sc_corr)

    # Summary JSON
    info = {
        'approach': 'detrended',
        'n_clusters': int(n_clusters),
        'silhouette': float(sil),
        'n_lateralized': int(n_lat),
        'n_bilateral': int(n_bi),
        'pct_bilateral': round(100 * n_bi / n_clusters, 1),
        'n_pixels': int(adata.shape[0]),
        'n_features': int(adata.shape[1]),
        'spatial_trend_median_r2': float(median_r2),
        'morans_i_median': morans_median,
        'morans_i_mean': morans_mean,
    }
    with open(out_dir / 'experiment_info.json', 'w') as f:
        json.dump(info, f, indent=2)

    print(f"  Done: {dataset} {section}")

    del adata, X_raw, X_detrended, X_pareto
    gc.collect()

    return info


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--skip-existing', action='store_true',
                    help='Skip sections that already have results')
    ap.add_argument('--output-subdir', default='detrended',
                    help='Output subdirectory name (default: detrended)')
    ap.add_argument('--datasets', nargs='+',
                    default=['dataset_a', 'dataset_b', 'dataset_c', 'dataset_d'],
                    help='Datasets to process (each on P5/P10/P21/P60)')
    args = ap.parse_args()

    output_subdir = args.output_subdir

    datasets = {d: ['P5', 'P10', 'P21', 'P60'] for d in args.datasets}

    results = []

    for dataset, sections in datasets.items():
        print(f"\n{'#'*60}")
        print(f"# Dataset: {dataset}")
        print(f"{'#'*60}")

        for section in sections:
            out_dir = LEIDEN_DIR / dataset / section / output_subdir
            if args.skip_existing and (out_dir / f'{section}_res1.0.h5ad').exists():
                print(f"  SKIP {dataset} {section}: already exists")
                # Load existing info
                info_path = out_dir / 'experiment_info.json'
                if info_path.exists():
                    with open(info_path) as f:
                        info = json.load(f)
                    info['dataset'] = dataset
                    info['section'] = section
                    results.append(info)
                continue

            try:
                info = process_section(dataset, section, output_subdir=output_subdir)
                if info:
                    info['dataset'] = dataset
                    info['section'] = section
                    results.append(info)
            except Exception as e:
                print(f"  ERROR {dataset} {section}: {e}")
                import traceback
                traceback.print_exc()

    # Summary table
    if results:
        print(f"\n{'='*70}")
        print(f"  SUMMARY — Spatially Detrended Leiden Clustering")
        print(f"{'='*70}")
        print(f"  {'Dataset':<8} {'Section':<8} {'Clusters':>8} {'Bilateral':>10} {'Lateralized':>12} {'Silhouette':>11} {'R^2':>6}")
        print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*10} {'-'*12} {'-'*11} {'-'*6}")
        for r in results:
            print(f"  {r['dataset']:<8} {r['section']:<8} {r['n_clusters']:>8} "
                  f"{r['n_bilateral']:>10} {r['n_lateralized']:>12} "
                  f"{r['silhouette']:>11.4f} {r.get('spatial_trend_median_r2', 0):>6.3f}")
        print(f"{'='*70}")

        # Save summary CSV
        summary_path = LEIDEN_DIR / f'{output_subdir}_summary.csv'
        pd.DataFrame(results).to_csv(summary_path, index=False)
        print(f"  Summary saved: {summary_path}")


if __name__ == '__main__':
    main()
