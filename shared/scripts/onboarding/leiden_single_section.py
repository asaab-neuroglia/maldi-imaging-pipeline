#!/usr/bin/env python3
"""Standalone spatially-detrended Leiden clustering for one onboarded section
(a reference slide). Mirrors the canonical detrended pipeline
(shared/scripts/clustering/run_detrended_leiden.py) but runs WITHOUT editing
extraction_config.yaml / run_pipeline.py.

Flow: full [M-H]-/[M+Cl]- feature matrix in-window from the RMS-normalized imzML
-> coverage feature filter -> matrix-correlation prune -> degree-2 spatial
detrend -> Pareto -> PCA -> neighbors -> UMAP -> Leiden(RES) -> CSV + h5ad.

The full extracted matrix is cached (npz) so resolution / filter tuning is instant.

Caveats (single onboarded section): no per-experiment contamination classifier
exists, so matrix contamination is pruned via correlation with the NEDC matrix
marker m/z 254.78 (proxy). Otsu border-pixel removal stays OFF — this acquisition
is drawn tight around tissue, so it would cut real pixels (reported below).
"""
import argparse
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "shared" / "lib"))

import numpy as np
import pandas as pd
import scanpy as sc
import anndata as ad
from scipy import ndimage
from skimage.filters import threshold_otsu
from sklearn.metrics import silhouette_score
from pyimzml.ImzMLParser import ImzMLParser

from core.ion_image import extract_ion_images
from core.mz_utils import build_target_list
from spatial.sami_norm import pareto_scale

_p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_p.add_argument("--imzml", default="data/raw/example_slide/converted/example_slide_norm.imzML")
_p.add_argument("--section", default="example_slide", help="label used in output filenames")
_p.add_argument("--outdir", default="outputs/onboarding/example_slide/leiden",
                help="project-relative output directory")
_p.add_argument("--res", type=float, default=0.5, help="Leiden resolution")
_p.add_argument("--mz-lo", type=float, default=72.0)
_p.add_argument("--mz-hi", type=float, default=598.0)
_p.add_argument("--tol-ppm", type=float, default=10.0)
_p.add_argument("--matrix-mz", type=float, default=254.78)
_p.add_argument("--cov-min", type=float, default=0.10,
                help="drop features present in <this fraction of pixels (noise)")
_p.add_argument("--matrix-corr-max", type=float, default=0.50,
                help="drop features with |Pearson r| >= this vs the matrix marker")
_p.add_argument("--apply-border", action="store_true",
                help="apply the Otsu matrix-border cut (OFF by default: it cuts real "
                     "tissue on acquisitions rastered tight around the section)")
_p.add_argument("--offset-csv", default=None,
                help="CSV of measured per-metabolite mass offsets (columns: mz, "
                     "median_ppm_offset) used to shift every target m/z before "
                     "extraction, interpolated by mass. REQUIRED on acquisitions with "
                     "a systematic calibration offset: a symmetric window on the "
                     "theoretical m/z samples off-peak, so real metabolites fail the "
                     "coverage filter and clustering collapses to noise.")
_args = _p.parse_args()

IMZML = _args.imzml
OUTDIR = PROJECT / _args.outdir
OUTDIR.mkdir(parents=True, exist_ok=True)
OFFSET_CSV = _args.offset_csv
# Offset-corrected and uncorrected matrices are NOT interchangeable — keep separate
# caches so a re-run with --offset-csv can't silently load the uncorrected one.
CACHE = OUTDIR / ("_feature_matrix_cache_offsetcorr.npz" if OFFSET_CSV
                  else "_feature_matrix_cache.npz")
SECTION = _args.section
MZ_LO, MZ_HI = _args.mz_lo, _args.mz_hi
TOL_PPM = _args.tol_ppm
MATRIX_MZ = _args.matrix_mz
COV_MIN = _args.cov_min
MATRIX_CORR_MAX = _args.matrix_corr_max
RES = _args.res
APPLY_BORDER = _args.apply_border


def spatial_detrend(X_raw, coords, degree=2):
    """Degree-2 polynomial-surface detrend (verbatim from run_detrended_leiden.py)."""
    x = coords[:, 0].astype(np.float64); y = coords[:, 1].astype(np.float64)
    x_norm = (x - x.min()) / max(x.max() - x.min(), 1)
    y_norm = (y - y.min()) / max(y.max() - y.min(), 1)
    A = np.column_stack([np.ones(len(x_norm)), x_norm, y_norm,
                         x_norm**2, x_norm * y_norm, y_norm**2])
    coeffs, _, _, _ = np.linalg.lstsq(A, X_raw, rcond=None)
    fitted = A @ coeffs
    ss_total = np.sum((X_raw - X_raw.mean(axis=0))**2, axis=0)
    ss_trend = np.sum((fitted - X_raw.mean(axis=0))**2, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        r2 = np.where(ss_total > 0, ss_trend / ss_total, 0)
    return X_raw - fitted, r2


# --- targets: both adducts, in-window ---
mdf = pd.read_excel(PROJECT / "config/metabolite_list_pipeline.xlsx").rename(columns={"mz": "neutral_mass"})
targets = build_target_list(mdf)
feats = []
for t in targets:
    if MZ_LO <= t["deprot_mz"] <= MZ_HI:
        feats.append((f"{t['name']} [M-H]-", t["deprot_mz"]))
    if MZ_LO <= t["chlor_mz"] <= MZ_HI:
        feats.append((f"{t['name']} [M+Cl]-", t["chlor_mz"]))
labels = [f[0] for f in feats]
mzs = np.array([f[1] for f in feats])

# --- optional mass-offset correction -------------------------------------
# The offset here is strongly mass-dependent (it worsens below the lowest
# calibration anchor), so a single global ppm shift is not enough — interpolate
# the measured per-metabolite offsets by m/z. Outside the measured range np.interp
# holds the edge value, which is the conservative choice.
if OFFSET_CSV:
    odf = pd.read_csv(OFFSET_CSV).sort_values("mz")
    off_ppm = np.interp(mzs, odf["mz"].values, odf["median_ppm_offset"].values)
    mzs = mzs * (1.0 + off_ppm / 1e6)
    print(f"offset-corrected {len(mzs)} targets from {OFFSET_CSV} "
          f"({len(odf)} measured points): median {np.median(off_ppm):+.2f} ppm, "
          f"range [{off_ppm.min():+.2f}, {off_ppm.max():+.2f}]")

# --- extraction (cached) ---
if CACHE.exists():
    z = np.load(CACHE, allow_pickle=True)
    M_full = z["M"]; matrix_sig = z["matrix_sig"]; xs = z["xs"]; ys = z["ys"]; labels = list(z["labels"])
    print(f"loaded cache: M_full {M_full.shape}, {len(labels)} features")
else:
    print(f"{len(feats)} features (both adducts in {MZ_LO}-{MZ_HI})")
    parser = ImzMLParser(IMZML)
    coords = parser.coordinates
    xs = np.array([c[0] for c in coords]); ys = np.array([c[1] for c in coords])
    xs_s = xs - xs.min() + 1; ys_s = ys - ys.min() + 1
    class _DS: pass
    ds = _DS(); ds.parser = parser; ds.xs = xs_s; ds.ys = ys_s
    ds.n_pixels = len(coords); ds.height = int(ys_s.max()); ds.width = int(xs_s.max())
    print(f"extracting {len(mzs)+1} ions over {ds.height}x{ds.width} grid ...")
    images, _ = extract_ion_images(ds, np.append(mzs, MATRIX_MZ), tolerance_ppm=TOL_PPM)
    r = ys_s - 1; c = xs_s - 1
    M_full = np.nan_to_num(images[:len(mzs), r, c].T.astype(np.float32), nan=0.0)
    matrix_sig = np.nan_to_num(images[len(mzs), r, c].astype(np.float32), nan=0.0)
    del images
    np.savez_compressed(CACHE, M=M_full, matrix_sig=matrix_sig, xs=xs, ys=ys,
                        labels=np.array(labels, dtype=object))
    print(f"cached -> {CACHE}")

# --- Otsu m/z 254.78 border report (geometry; not applied unless APPLY_BORDER) ---
xs_s = xs - xs.min() + 1; ys_s = ys - ys.min() + 1
H, W = int(ys_s.max()), int(xs_s.max())
thr = float(threshold_otsu(matrix_sig)) if (matrix_sig > 0).any() else np.inf
removed = matrix_sig > thr
tiss = np.zeros((H + 1, W + 1), bool); tiss[ys_s, xs_s] = True
boundary = tiss & ~ndimage.binary_erosion(tiss)
rem2d = np.zeros_like(tiss); rem2d[ys_s[removed], xs_s[removed]] = True
frac_bnd = float((rem2d & boundary).sum() / max(rem2d.sum(), 1))
print(f"Otsu m/z {MATRIX_MZ}={thr:.0f}: would remove {removed.sum():,} px ({100*removed.mean():.1f}%), "
      f"{100*frac_bnd:.0f}% on tissue boundary [border filter {'ON' if APPLY_BORDER else 'OFF'}]")

M = M_full
if APPLY_BORDER:
    keep = ~removed
    M = M[keep]; xs, ys = xs[keep], ys[keep]; matrix_sig = matrix_sig[keep]
    print(f"  border applied -> {keep.sum():,} px")

# --- coverage feature filter ---
cov = (M > 0).mean(axis=0)
keep_f = cov >= COV_MIN
M = M[:, keep_f]; labels_k = [l for l, k in zip(labels, keep_f) if k]
print(f"coverage>={COV_MIN}: {keep_f.sum()}/{len(keep_f)} features kept")

# --- matrix-correlation prune (proxy for contamination; no classifier for this slide) ---
ms = matrix_sig.astype(np.float64); ms_c = ms - ms.mean(); dm = np.sqrt((ms_c**2).sum())
Mc = M - M.mean(axis=0); dfn = np.sqrt((Mc**2).sum(axis=0))
with np.errstate(invalid="ignore", divide="ignore"):
    corr = np.nan_to_num((Mc * ms_c[:, None]).sum(axis=0) / (dfn * dm), nan=0.0)
keep_c = np.abs(corr) < MATRIX_CORR_MAX
print(f"matrix-corr prune |r({MATRIX_MZ})|>={MATRIX_CORR_MAX}: dropping {(~keep_c).sum()}/{len(keep_c)} features")
for idx in np.argsort(-np.abs(corr))[:10]:
    print(f"    r={corr[idx]:+.2f} {'DROP' if not keep_c[idx] else 'keep'}  {labels_k[idx]}")
M = M[:, keep_c]; labels_k = [l for l, k in zip(labels_k, keep_c) if k]
print(f"  -> {len(labels_k)} features after matrix-corr prune")

# --- anndata: raw layer + spatial (original coords) ---
adata = ad.AnnData(X=M.copy())
adata.var_names = labels_k
adata.var_names_make_unique()
adata.layers["raw"] = M.copy()
adata.obsm["spatial"] = np.column_stack([xs, ys]).astype(float)
adata.obs["section"] = SECTION
adata.obs["matrix254"] = matrix_sig

# --- detrend -> Pareto -> PCA -> neighbors -> UMAP -> Leiden ---
X_det, r2 = spatial_detrend(np.asarray(adata.layers["raw"], np.float64), adata.obsm["spatial"])
print(f"spatial trend R^2 median={np.median(r2):.3f}, R^2>0.1: {(r2>0.1).sum()}/{len(r2)}")
adata.X = pareto_scale(X_det).astype(np.float32)
sc.pp.pca(adata, random_state=42)
n_pcs = min(20, adata.obsm["X_pca"].shape[1])
sc.pp.neighbors(adata, n_pcs=n_pcs, n_neighbors=15, random_state=42)
sc.tl.umap(adata, random_state=42)
sc.tl.leiden(adata, resolution=RES, random_state=42, flavor="igraph", n_iterations=2, directed=False)
nclust = adata.obs["leiden"].nunique()
lab = adata.obs["leiden"].astype(int).values
sil = silhouette_score(adata.obsm["X_pca"][:, :n_pcs], lab, sample_size=10000, random_state=42) if nclust >= 2 else 0.0
print(f"Leiden res={RES}: {nclust} clusters, silhouette={sil:.4f}, {adata.shape[0]:,} px x {adata.shape[1]} feat")

# --- export ---
# Filenames carry BOTH the resolution and the offset-correction state. Without the
# offset tag an offset-corrected re-run silently overwrites the uncorrected .h5ad and
# .csv at the same paths, leaving corrected data sitting next to uncorrected figures
# with nothing to distinguish them.
TAG = f"res{RES}" + ("_offsetcorr" if OFFSET_CSV else "")
umap = adata.obsm["X_umap"]
csv_path = OUTDIR / f"{SECTION}_{TAG}_cluster_data.csv"
pd.DataFrame({
    "spatial_x": xs, "spatial_y": ys,
    "umap_1": umap[:, 0], "umap_2": umap[:, 1],
    "cluster": lab,
}).to_csv(csv_path, index=False)
adata.write(OUTDIR / f"{SECTION}_{TAG}.h5ad")
print(f"wrote {csv_path} + {SECTION}_{TAG}.h5ad")
