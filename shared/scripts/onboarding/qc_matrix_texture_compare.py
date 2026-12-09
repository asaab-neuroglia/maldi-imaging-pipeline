#!/usr/bin/env python3
"""Matrix-coating texture QC: compare sections pixel-by-pixel for crystal-scale
heterogeneity, spray banding and edge pooling. Compute only; figure = R.

WHY. Mean peaks/frame (pre-flight) is blind to coating quality: a coarse or uneven NEDC
layer gives salt-and-pepper ion images with a normal peak count. What the eye calls
"speckle" is low spatial autocorrelation between neighbouring 20 um pixels; what a
sprayer leaves behind is DIRECTIONAL (bands along the nozzle path) and shows in the
matrix ions' row/column profiles, independent of anatomy.

INPUT  per section: the 16-ion panel CSV and the matrix-ion CSV written by
       extract_ion_panel_single.py (x, y, x_um, y_um, one column per ion).
OUTPUT <outdir>/matrix_texture_metrics.csv   long: section, ion, kind, metric, value
       <outdir>/matrix_texture_profiles.csv  section, ion, axis, pos_um, mean (banding)
       <outdir>/matrix_texture_pixels.csv    long pixels of the map ions for the R figure

METRICS (tissue pixels only, tissue = Otsu on the summed tissue panel, largest component,
eroded 2 px so the rim does not enter the texture statistics)
  lag1_corr_x / lag1_corr_y   Pearson r between a pixel and its right / lower neighbour
                              (1 = smooth, 0 = pure speckle). Compared across sections at
                              the same raster it is a coating-roughness index.
  local_cv                    median over pixels of std/mean in the 3x3 neighbourhood
  zero_frac                   fraction of tissue pixels with no peak in the window
  rim_ratio                   mean in the outer 3-px band of the tissue mask / interior mean
  band_cv_x / band_cv_y       CV of the column / row mean profile of a MATRIX ion across
                              the tissue interior (banding along either axis)
  matrix_share                sum of matrix-ion intensity / (matrix + tissue-panel sum)
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.filters import threshold_otsu

MAP_IONS = ["glutamate_l_glutamic_acid_o_acetyl_l_serine_mh", "n_acetylaspartic_acid_mh",
            "glucose_mcl", "mx_257", "mx_097"]


def grid(df, col):
    W, H = int(df.x.max()), int(df.y.max())
    g = np.full((H + 1, W + 1), np.nan)
    g[df.y.values, df.x.values] = df[col].values
    return g


def tissue_mask(df, tissue_cols):
    s = df[tissue_cols].sum(axis=1)
    g = grid(df.assign(_s=s), "_s")
    acq = ~np.isnan(g)
    v = np.log1p(g[acq])
    thr = threshold_otsu(v)
    m = np.zeros_like(acq); m[acq] = v > thr
    lab, n = ndimage.label(m)
    if n > 1:
        sizes = ndimage.sum(m, lab, range(1, n + 1))
        m = lab == (1 + int(np.argmax(sizes)))
    m = ndimage.binary_fill_holes(m)
    interior = ndimage.binary_erosion(m, iterations=2)
    rim = m & ~ndimage.binary_erosion(m, iterations=3)
    return acq, m, interior, rim


def lag1(g, mask, axis):
    a = g; b = np.roll(g, -1, axis=axis); mb = np.roll(mask, -1, axis=axis)
    ok = mask & mb & ~np.isnan(a) & ~np.isnan(b)
    if axis == 0: ok[-1, :] = False
    else: ok[:, -1] = False
    x, y = a[ok], b[ok]
    return float(np.corrcoef(x, y)[0, 1]) if ok.sum() > 100 and x.std() > 0 and y.std() > 0 else np.nan


def local_cv(g, mask):
    f = np.where(np.isnan(g), 0, g)
    k = np.ones((3, 3))
    n = ndimage.convolve(mask.astype(float), k, mode="constant")
    s1 = ndimage.convolve(f * mask, k, mode="constant"); s2 = ndimage.convolve(f * f * mask, k, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = s1 / n; var = s2 / n - mean ** 2; cv = np.sqrt(np.maximum(var, 0)) / mean
    ok = mask & (n >= 6) & (mean > 0)
    return float(np.nanmedian(cv[ok]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--section", action="append", required=True,
                    help="LABEL=<panel.csv>:<matrix.csv>  (repeat per section)")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--pixel-um", type=float, default=20.0)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    metrics, profiles, pixels = [], [], []
    for spec in a.section:
        label, files = spec.split("=", 1); pf, mf = files.split(":", 1)
        p = pd.read_csv(pf); m = pd.read_csv(mf)
        df = p.merge(m, on=["x", "y", "x_um", "y_um"], how="inner")
        tissue_cols = [c for c in p.columns if c not in ("x", "y", "x_um", "y_um")]
        matrix_cols = [c for c in m.columns if c not in ("x", "y", "x_um", "y_um")]
        acq, mask, interior, rim = tissue_mask(df, tissue_cols)
        n_acq, n_tis = int(acq.sum()), int(mask.sum())
        metrics += [dict(section=label, ion="(section)", kind="section", metric="acquired_px", value=n_acq),
                    dict(section=label, ion="(section)", kind="section", metric="tissue_px", value=n_tis),
                    dict(section=label, ion="(section)", kind="section", metric="off_tissue_frac", value=1 - n_tis / n_acq)]
        tsum = df[tissue_cols].sum(axis=1).values; msum = df[matrix_cols].sum(axis=1).values
        gi = grid(df.assign(_t=tsum), "_t"); gm = grid(df.assign(_m=msum), "_m")
        share = float(np.nansum(gm[interior]) / (np.nansum(gm[interior]) + np.nansum(gi[interior])))
        metrics.append(dict(section=label, ion="(all matrix ions)", kind="matrix", metric="matrix_share", value=share))
        for kind, cols in (("tissue", tissue_cols), ("matrix", matrix_cols)):
            for c in cols:
                g = grid(df, c)
                vals = g[interior]
                row = dict(section=label, ion=c, kind=kind)
                metrics += [dict(row, metric="lag1_corr_x", value=lag1(g, interior, 1)),
                            dict(row, metric="lag1_corr_y", value=lag1(g, interior, 0)),
                            dict(row, metric="local_cv", value=local_cv(g, interior)),
                            dict(row, metric="zero_frac", value=float(np.mean(vals == 0))),
                            dict(row, metric="median_nonzero", value=float(np.median(vals[vals > 0])) if (vals > 0).any() else 0.0),
                            dict(row, metric="rim_ratio", value=float(np.nanmean(g[rim]) / np.nanmean(vals)) if np.nanmean(vals) > 0 else np.nan)]
                if kind == "matrix":
                    gi_ = np.where(interior, g, np.nan)
                    colm = np.nanmean(gi_, axis=0); rowm = np.nanmean(gi_, axis=1)
                    xs = np.arange(len(colm)); ys = np.arange(len(rowm))
                    okc, okr = ~np.isnan(colm), ~np.isnan(rowm)
                    metrics += [dict(row, metric="band_cv_x", value=float(np.std(colm[okc]) / np.mean(colm[okc]))),
                                dict(row, metric="band_cv_y", value=float(np.std(rowm[okr]) / np.mean(rowm[okr])))]
                    profiles += [dict(section=label, ion=c, axis="x", pos_um=(xs[i] - xs[okc].min()) * a.pixel_um, mean=colm[i]) for i in np.where(okc)[0]]
                    profiles += [dict(section=label, ion=c, axis="y", pos_um=(ys[i] - ys[okr].min()) * a.pixel_um, mean=rowm[i]) for i in np.where(okr)[0]]
                if c in MAP_IONS:
                    pixels.append(pd.DataFrame({"section": label, "ion": c, "x_um": df.x_um, "y_um": df.y_um,
                                                "value": df[c].values,
                                                "tissue": mask[df.y.values, df.x.values]}))
        print(f"{label}: acquired {n_acq:,} px, tissue {n_tis:,} ({100*n_tis/n_acq:.1f}%), matrix share {share:.3f}")
    M = pd.DataFrame(metrics); M.to_csv(out / "matrix_texture_metrics.csv", index=False)
    pd.DataFrame(profiles).to_csv(out / "matrix_texture_profiles.csv", index=False)
    pd.concat(pixels).to_csv(out / "matrix_texture_pixels.csv", index=False)
    piv = M[M.metric.isin(["lag1_corr_x", "lag1_corr_y", "local_cv", "zero_frac", "rim_ratio"])].pivot_table(
        index=["kind", "ion"], columns=["metric", "section"], values="value")
    pd.set_option("display.width", 200); print(piv.round(3).to_string())
    print(f"\nwrote {out}/matrix_texture_{{metrics,profiles,pixels}}.csv")


if __name__ == "__main__":
    main()
