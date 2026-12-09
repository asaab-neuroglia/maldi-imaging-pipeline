#!/usr/bin/env python3
# Requires the CellTransformer package (https://github.com/abbasilab/celltransformer), which is not included in this repository.
"""Prepare MALDI data for CellTransformer training.

Loads detrended Leiden h5ad files from dataset_a and dataset_b (experiment experiment_1),
finds the 263 common metabolites, combines into a single AnnData with
log1p(raw) expression, globally-offset Leiden cluster labels, and outputs:
  - outputs/celltransformer/maldi_expression.h5ad
  - outputs/celltransformer/maldi_metadata.csv
"""

import numpy as np
import pandas as pd
import anndata as ad
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
LEIDEN_BASE = PROJECT_DIR / "outputs" / "leiden"
OUTPUT_DIR = PROJECT_DIR / "outputs" / "celltransformer"

DATASETS = ["dataset_a", "dataset_b"]
SECTIONS = ["P5", "P10", "P21", "P60"]


def load_h5ad(dataset: str, section: str) -> ad.AnnData:
    """Load a detrended Leiden h5ad file."""
    path = LEIDEN_BASE / dataset / section / "detrended" / f"{section}_res1.0.h5ad"
    if not path.exists():
        raise FileNotFoundError(f"Missing: {path}")
    return ad.read_h5ad(path)


def find_common_features(datasets: list[str], sections: list[str]) -> list[str]:
    """Find metabolite features common to all datasets (within an experiment)."""
    feature_sets = []
    for ds in datasets:
        # Use P60 as reference (all sections within a dataset share features)
        adata = load_h5ad(ds, "P60")
        feature_sets.append(set(adata.var_names))
    common = sorted(feature_sets[0].intersection(*feature_sets[1:]))
    return common


def main():
    print("=== Preparing MALDI data for CellTransformer ===\n")

    # Step 1: Find common features
    print("Finding common metabolites across dataset_a and dataset_b...")
    common_features = find_common_features(DATASETS, SECTIONS)
    n_features = len(common_features)
    print(f"  Common metabolites: {n_features}")

    # Step 2: Load and combine all sections
    adatas = []
    cluster_offset = 0
    section_info = []

    for ds in DATASETS:
        for sec in SECTIONS:
            label = f"{ds}_{sec}"
            print(f"\nLoading {label}...")
            adata = load_h5ad(ds, sec)

            # Subset to common features
            adata = adata[:, common_features].copy()

            # Get raw intensities and apply log1p
            raw = adata.layers["raw"]
            if hasattr(raw, "toarray"):
                raw = raw.toarray()
            raw = raw.astype(np.float32)
            log_expr = np.log1p(raw)

            # Create new AnnData with log1p expression as X
            new_adata = ad.AnnData(
                X=log_expr,
                var=adata.var.loc[common_features].copy(),
            )

            # Prefix pixel IDs with section name for global uniqueness
            pixel_ids = [f"{label}_{idx}" for idx in adata.obs["obsindex"].values]
            new_adata.obs_names = pixel_ids

            # Offset cluster labels for global uniqueness
            local_clusters = adata.obs["leiden"].astype(int).values
            n_local_clusters = local_clusters.max() + 1
            global_clusters = local_clusters + cluster_offset
            new_adata.obs["cell_type"] = global_clusters

            # Store spatial coordinates (col, row from obsm["spatial"])
            spatial = adata.obsm["spatial"].copy()  # (col, row) = (x, y)
            new_adata.obsm["spatial"] = spatial

            # Store section label
            new_adata.obs["brain_section_label"] = label

            print(f"  Pixels: {adata.n_obs:,}")
            print(f"  Local clusters: {n_local_clusters} (labels 0-{n_local_clusters-1})")
            print(f"  Global cluster offset: {cluster_offset} → {cluster_offset + n_local_clusters - 1}")
            print(f"  Raw intensity range: [{raw.min():.1f}, {raw.max():.1f}]")
            print(f"  log1p range: [{log_expr.min():.3f}, {log_expr.max():.3f}]")
            print(f"  Zero fraction: {(raw == 0).sum() / raw.size:.1%}")

            section_info.append({
                "section": label,
                "n_pixels": adata.n_obs,
                "n_clusters": int(n_local_clusters),
                "cluster_offset": cluster_offset,
            })

            cluster_offset += n_local_clusters
            adatas.append(new_adata)

    # Step 3: Concatenate
    print(f"\nConcatenating {len(adatas)} sections...")
    combined = ad.concat(adatas, join="inner")
    print(f"  Combined shape: {combined.shape}")
    print(f"  Total unique cluster IDs: {cluster_offset}")

    # Step 4: Build metadata CSV
    print("\nBuilding metadata CSV...")
    metadata = pd.DataFrame({
        "cell_label": combined.obs_names,
        "x": combined.obsm["spatial"][:, 0],  # col = x
        "y": combined.obsm["spatial"][:, 1],  # row = y
        "cell_type": combined.obs["cell_type"].values.astype(int),
        "brain_section_label": combined.obs["brain_section_label"].values,
    })

    # Step 5: Save outputs
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    h5ad_path = OUTPUT_DIR / "maldi_expression.h5ad"
    csv_path = OUTPUT_DIR / "maldi_metadata.csv"

    print(f"\nSaving h5ad to {h5ad_path}...")
    combined.write_h5ad(h5ad_path)

    print(f"Saving metadata CSV to {csv_path}...")
    metadata.to_csv(csv_path, index=False)

    # Summary
    print("\n=== Summary ===")
    print(f"Combined h5ad: {combined.shape[0]:,} pixels × {combined.shape[1]} metabolites")
    print(f"Total unique cluster IDs: {cluster_offset}")
    print(f"Sections: {len(adatas)}")
    print(f"\nPer-section breakdown:")
    for info in section_info:
        print(f"  {info['section']}: {info['n_pixels']:,} pixels, "
              f"{info['n_clusters']} clusters (offset {info['cluster_offset']})")

    # Verify roundtrip: exp(log1p(x)) - 1 ≈ x
    sample_idx = 0
    raw_sample = adatas[0].X[sample_idx, :5]
    recovered = np.exp(raw_sample) - 1
    orig_raw = np.expm1(raw_sample)  # equivalent
    print(f"\nRoundtrip check (first pixel, first 5 features):")
    print(f"  log1p values: {raw_sample}")
    print(f"  exp()-1 recovered: {recovered}")
    print(f"  Match: {np.allclose(raw_sample, np.log1p(recovered))}")

    print(f"\nOutput files:")
    print(f"  {h5ad_path}")
    print(f"  {csv_path}")
    print("\nDone!")


if __name__ == "__main__":
    main()
