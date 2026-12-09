#!/usr/bin/env python3
"""QC — is there real pixel-to-pixel bleedthrough, or is the halo a rendering artefact?

THE OBSERVATION. Zoomed into the matrix-ion panels, isolated interior detections look
like soft horizontally-elongated blobs rather than single hard pixels. Two completely
different explanations:

  RENDERING   the PNG was rasterised at 300 dpi and then magnified by an image viewer
              using smooth interpolation. Soft edges and colour haloes are what that
              always looks like, and it says nothing about the data.

  REAL        analyte or matrix physically spread during application, or the instrument
              carried signal between adjacent acquisitions. This one matters: it would
              blur every ion image in the dataset, not just these.

A picture cannot separate them. This measures the DATA.

THE TEST. Find ISOLATED detections -- a pixel above threshold whose four neighbours are
all below it -- and ask what its neighbours actually hold, relative to background pixels
matched for distance-from-edge. No bleed means neighbours look like background.

THE DIRECTIONAL TEST, which is the informative one. The stage rasters line by line, so
carryover between consecutive acquisitions lands on the LEFT/RIGHT neighbour, while the
UP/DOWN neighbour is a different raster line acquired much earlier or later. Physical
spreading of a droplet is isotropic and has no reason to prefer an axis. So:

    horizontal >> vertical   ->  acquisition carryover along the scan direction
    horizontal ~= vertical   ->  physical delocalisation
    both ~= background       ->  no bleed; the halo was the renderer

Bleed is an INSTRUMENT/PREPARATION property, so it must be measured per acquisition
rather than assumed to transfer: the two stroke runs differ in m/z window, shot count
(350 vs 300) and collision RF, any of which could change the answer.

Run:
  PYTHONPATH=. venv/bin/python shared/scripts/onboarding/qc_matrix_pixel_bleed.py \
      --root outputs/acquisitions/<acq>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

BLANK_REGION = "matrix"


def analyse(df, col, thr, region):
    """Neighbour statistics around isolated above-threshold pixels."""
    sub = df[df.region == region]
    c0, r0 = sub.col.min(), sub.row.min()
    w, h = sub.col.max() - c0 + 1, sub.row.max() - r0 + 1
    grid = np.full((h, w), np.nan, dtype=np.float32)
    grid[sub.row.values - r0, sub.col.values - c0] = sub[col].values

    hot = grid > thr
    # a detection is ISOLATED if none of its 4-neighbours is also above threshold
    pad = np.pad(hot, 1, constant_values=False)
    nbr_hot = (pad[:-2, 1:-1] | pad[2:, 1:-1] | pad[1:-1, :-2] | pad[1:-1, 2:])
    iso = hot & ~nbr_hot & ~np.isnan(grid)

    g = np.pad(grid, 1, constant_values=np.nan)
    up, dn = g[:-2, 1:-1], g[2:, 1:-1]
    lf, rt = g[1:-1, :-2], g[1:-1, 2:]

    ys, xs = np.where(iso)
    if len(ys) < 50:
        return None
    horiz = np.nanmean(np.stack([lf[ys, xs], rt[ys, xs]]), axis=0)
    vert = np.nanmean(np.stack([up[ys, xs], dn[ys, xs]]), axis=0)

    # background: interior pixels that are NOT hot and have no hot neighbour
    bg = (~hot) & (~nbr_hot) & ~np.isnan(grid)
    bys, bxs = np.where(bg)
    if len(bys) > 200000:
        sel = np.random.default_rng(0).choice(len(bys), 200000, replace=False)
        bys, bxs = bys[sel], bxs[sel]
    bg_mean = float(np.nanmean(grid[bys, bxs]))

    return {
        "region": region,
        "n_isolated": int(len(ys)),
        "isolated_value": round(float(np.nanmean(grid[ys, xs])), 1),
        "horiz_nbr": round(float(np.nanmean(horiz)), 2),
        "vert_nbr": round(float(np.nanmean(vert)), 2),
        "background": round(bg_mean, 2),
        "h_over_bg": round(float(np.nanmean(horiz)) / bg_mean, 2) if bg_mean > 0 else np.nan,
        "v_over_bg": round(float(np.nanmean(vert)) / bg_mean, 2) if bg_mean > 0 else np.nan,
        "h_over_v": round(float(np.nanmean(horiz)) / float(np.nanmean(vert)), 2)
                    if np.nanmean(vert) > 0 else np.inf,
    }


def main():
    ap = argparse.ArgumentParser()
    # REQUIRED: which acquisition. Bleed does not transfer between runs, so there is
    # deliberately no default that would answer for the slide you did not name.
    ap.add_argument("--root", required=True,
                    help="acquisition directory, e.g. outputs/acquisitions/<acq>")
    ap.add_argument("--n-ions", type=int, default=6)
    a = ap.parse_args()

    root = Path(a.root)
    px = pd.read_csv(root / "data" / "qc_matrix_family_pixels.csv")
    thr = pd.read_csv(root / "data" / "qc_matrix_ion_thresholds.csv")
    spec = pd.read_csv(root / "data" / "qc_matrix_specificity.csv")
    # sections come from the data, so the section NAMES cannot be inherited either
    regions = [r for r in px.region.unique() if r != BLANK_REGION]
    print(f"{root.name}: sections {regions}, top {a.n_ions} ions by deep-tissue purity\n")

    # Sort on (purity, m/z), not purity alone. detect_rate_deep is rounded to 3 dp and
    # ties (0.009, 0.010 on SLIDE_A); pandas' default quicksort is UNSTABLE, so tied ions
    # came out in a different order run to run and the CSV was not reproducible.
    fam_csv = root / "data" / "qc_matrix_family.csv"
    if fam_csv.exists():
        # revised QC_06 (2026-10-25): family members ranked by their mean realised deep-interior
        # detection rate; thresholds are per section (qc_matrix_ion_thresholds.csv, long form)
        fam = pd.read_csv(fam_csv)
        fam = fam[fam.family].copy()
        fam["deep_rate"] = fam[[c for c in fam.columns if c.startswith("deep_fdr_")]].mean(axis=1)
        order = fam.sort_values(["deep_rate", "mz"], kind="stable").mz.head(a.n_ions).values
    else:
        order = (spec[spec.matrix_specific]
                 .sort_values(["detect_rate_deep", "mz"], kind="stable")
                 .mz.head(a.n_ions).values)
    per_section = "section" in thr.columns

    rows = []
    for mz in order:
        col = f"mz_{mz:.4f}"
        if col not in px.columns:
            continue
        for region in regions:
            sel = np.isclose(thr.mz, mz) & ((thr.section == region) if per_section else True)
            t = float(thr.loc[sel, "deep_p99_threshold"].iloc[0])
            r = analyse(px, col, t, region)
            if r:
                r["mz"] = round(float(mz), 4)
                rows.append(r)

    cols = ["mz", "region", "n_isolated", "isolated_value", "background",
            "horiz_nbr", "vert_nbr", "h_over_bg", "v_over_bg", "h_over_v"]
    out = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    out.to_csv(root / "data" / "qc_matrix_pixel_bleed.csv", index=False)
    # Emptiness has two distinct causes and they are NOT the same finding, so they are
    # not collapsed into one message. Previously both fell through to out[cols] and
    # died with a KeyError that named neither.
    if not len(out):
        if not len(order):
            print("*** NO MATRIX-SPECIFIC ION on this slide, so there is no family whose")
            print("*** bleed could be measured. This is a result, not a failure: bleed is")
            print("*** UNMEASURED here, which is not the same as measured-and-absent.")
        else:
            print(f"*** {len(order)} matrix-specific ion(s) selected, but none yielded an")
            print("*** ISOLATED above-threshold detection with a full neighbourhood, so")
            print("*** there is nothing to compare against background. Bleed is UNMEASURED.")
        print(f"*** wrote an empty {root / 'data' / 'qc_matrix_pixel_bleed.csv'} "
              f"(schema only).")
        return

    pd.set_option("display.width", 220)
    print("Neighbours of ISOLATED above-threshold detections, vs matched background.")
    print("h_over_bg / v_over_bg = 1.0 means the neighbour looks exactly like background")
    print("(i.e. NO bleed). h_over_v >> 1 would mean carryover along the scan direction.\n")
    print(out.to_string(index=False))
    print("\n=== pooled across ions and sections ===")
    h_bg, v_bg = out.h_over_bg.mean(), out.v_over_bg.mean()
    print(f"  horizontal neighbour / background : {h_bg:.2f}")
    print(f"  vertical   neighbour / background : {v_bg:.2f}")
    # ⚠️ This line used to print `out.h_over_v.mean()`, which was `inf` on EVERY slide,
    # including SLIDE_A: one row with a zero vertical neighbour makes h_over_v infinite and
    # a single inf poisons the mean. The anisotropy is the headline of this block -- an
    # inf there reads as "infinite carryover along the scan direction" when the truth is
    # ~1.0 (no anisotropy). Reported as the ratio of the two pooled quantities above,
    # which is well defined, plus the robust median of the per-row ratios.
    n_bad = int((~np.isfinite(out.h_over_v)).sum())
    med = out.h_over_v.replace([np.inf, -np.inf], np.nan).median()
    print(f"  horizontal / vertical             : {h_bg / v_bg:.2f} "
          f"(ratio of the two pooled values above)")
    print(f"  median per-row horizontal/vertical : {med:.2f}"
          + (f"   [{n_bad} of {len(out)} rows had a zero vertical neighbour and are "
             f"excluded from this median]" if n_bad else ""))


if __name__ == "__main__":
    main()
