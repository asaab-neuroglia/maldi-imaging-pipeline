#!/usr/bin/env python3
"""QC — which signals on a slide are MATRIX, and which only look like it?

WHY THIS EXISTS
The developmental pipeline strips "matrix-rich border" pixels using an Otsu threshold
on m/z 254.78. Rendered on this slide, that filter deletes a broad territory on the
left of section A and part of B -- which is the STROKE LESION, not
matrix. The developmental slides carried no lesion, so 254.78 was never tested against
damaged tissue. A marker that cannot tell matrix from infarct is not a matrix marker
here, whatever it was elsewhere.

WHAT THIS DOES INSTEAD
Nothing is inherited. Candidate matrix signals are derived from THAT SLIDE'S OWN bare
matrix square -- the only place on a slide where the answer is known by construction,
because there is no tissue under it. Which acquisition holds the square, how many frames
it has and what m/z window it was acquired over are all derived from the slide (SLIDE_A:
`run_2` R1, 726 px, 70-600; SLIDE_B: `run_3` R0, 208 px, 50-900). Every candidate
is then scored on three axes, and a real matrix marker has to pass all three:

  1. ENRICHMENT   square median / tissue median. Matrix should be far higher in the
                  blank than in tissue.
  2. RIM LOCALISED  Spearman(intensity, distance-to-tissue-edge). Matrix accumulates at
                  margins, so this should be strongly NEGATIVE.
  3. FOLLOWS THE MATRIX  Spearman(intensity, matrix load) computed WITHIN distance-to-edge
                  strata, in EVERY tissue section. The matrix load is built from the ions
                  most enriched in this slide's own bare-matrix square (matrix_load.py), so
                  the reference is the matrix itself. A matrix ion follows it everywhere;
                  an ion reporting tissue state (lesion, genotype) decouples from it or
                  follows it with opposite signs in different sections.

Until 2026-10-22 the third axis was Spearman(intensity, NAA). It was replaced
because NAA changes with genotype and with lesions, the very differences these
slides carry, so a tissue ion can never be the reference (see matrix_load.py).

Outputs (the SLIDE's own results dir -- never a hardcoded one):
  data/qc_matrix_signal_survey.csv    one row per candidate, all three scores
  data/qc_matrix_survey_pixels.csv    tidy per-pixel values for the R figure

Both are written only after every candidate has been scored. An earlier version wrote
the first CSV before building the second, so a failure downstream left a complete-looking
survey next to no pixel table -- and on a rerun for a different slide, left one slide's
survey beside another's pixels.

Run: PYTHONPATH=. venv/bin/python shared/scripts/onboarding/qc_matrix_signal_survey.py --slide SLIDE_B
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[3]
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    SLIDES, blank_dataset, blank_pixels, datasets, mz_range, results_dir,
    tissue_sections)
sys.path.insert(0, str(PROJECT))

from shared.lib.core.config_loader import load_extraction_config          # noqa: E402
from shared.lib.core.imzml_reader import ImzMLDataset                     # noqa: E402
from shared.lib.core.ion_image import extract_ion_images                  # noqa: E402
from shared.lib.spatial.build_feature_matrix import extract_section_pixels  # noqa: E402
from shared.scripts.onboarding.matrix_load import score_matrix_load, section_ranks, matrix_load, MIN_POSITIVE  # noqa: E402

# ⚠️ No OUTDIR / DATASETS module constants. Both used to name the SLIDE_A slide, so
# `--slide SLIDE_B` measured SLIDE_A and wrote the answer into SLIDE_A's tree. Everything
# slide-specific is derived from --slide inside main().
MATRIX_REGION = "matrix"   # extraction_config's lowercase name for the blank
REF_MZ = 254.78            # the inherited marker, carried through as a control
PIXEL_UM = 20.0


def aggregate_square_spectrum(imzml_path, mapping, mz_lo, mz_hi, bin_ppm=5.0):
    """Sum the bare-matrix square's centroid spectra into fine m/z bins.

    `mz_lo`/`mz_hi` are REQUIRED, not defaulted. They used to default to 70/600,
    so binning a 50-900 acquisition silently discarded everything below 70 and
    above 600 -- on SLIDE_B that is a large part of the acquired range, and the
    discard was invisible because the survey still returned a full candidate list.

    Summing N spectra grows a real peak as N and noise as sqrt(N), so binning the whole
    square and ranking by summed intensity surfaces what is chemically present in the
    blank rather than what is loud in any one frame.
    """
    from pyimzml.ImzMLParser import ImzMLParser

    ds = ImzMLDataset(str(imzml_path), mapping)
    if MATRIX_REGION not in ds.sections:
        raise SystemExit(f"no '{MATRIX_REGION}' region in {imzml_path}")
    mask = ds.get_section_mask(MATRIX_REGION)
    rows, cols = np.where(mask)
    wanted = set(zip(cols.tolist(), rows.tolist()))

    # Logarithmic bin edges give a constant-ppm bin width across the whole range.
    n_bins = int(np.log(mz_hi / mz_lo) / np.log1p(bin_ppm * 1e-6))
    edges = mz_lo * (1 + bin_ppm * 1e-6) ** np.arange(n_bins + 1)
    acc = np.zeros(n_bins, dtype=np.float64)

    p = ImzMLParser(str(imzml_path))
    n_used = 0
    for i, (x, y, _z) in enumerate(p.coordinates):
        # imzML coordinates are 1-based; the dataset masks are 0-based.
        if (x - 1, y - 1) not in wanted:
            continue
        mzs, ints = p.getspectrum(i)
        mzs = np.asarray(mzs)
        ints = np.asarray(ints, dtype=np.float64)
        sel = (mzs >= mz_lo) & (mzs < mz_hi)
        if sel.any():
            idx = np.searchsorted(edges, mzs[sel], side="right") - 1
            ok = (idx >= 0) & (idx < n_bins)
            np.add.at(acc, idx[ok], ints[sel][ok])
        n_used += 1
    centres = np.sqrt(edges[:-1] * edges[1:])
    return centres, acc, n_used


def top_peaks(centres, acc, n_peaks, min_sep_ppm=50.0):
    """Greedy top-N by summed intensity, refusing peaks inside one peak width.

    Measured resolving power on this instrument puts peaks at 34-57 ppm FWHM
   , so two 'peaks' closer than ~50 ppm are one peak counted twice.
    """
    order = np.argsort(acc)[::-1]
    picked = []
    for i in order:
        if acc[i] <= 0:
            break
        mz = centres[i]
        if all(abs(mz - m) / m * 1e6 > min_sep_ppm for m in picked):
            picked.append(mz)
        if len(picked) >= n_peaks:
            break
    return np.array(sorted(picked))


def distance_to_edge_um(mask):
    """Euclidean distance from each in-section pixel to the nearest non-section pixel."""
    d = ndimage.distance_transform_edt(mask)
    return d * PIXEL_UM


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--n-peaks", type=int, default=30,
                    help="candidate matrix ions taken from the blank's own spectrum")
    ap.add_argument("--tolerance-ppm", type=float, default=10.0)
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))

    out = Path(a.outdir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    cfg = load_extraction_config()

    ds_keys = datasets(a.slide)
    blank_key = blank_dataset(a.slide)
    mz_lo, mz_hi = mz_range(a.slide)
    print(f"slide {a.slide}: datasets={ds_keys}  blank={blank_key}  "
          f"m/z {mz_lo:g}-{mz_hi:g}")

    # --- candidates, from the blank alone -------------------------------------
    # The blank is wherever THIS slide put it: SLIDE_A's is in run_2 (section A's
    # run has none at all); SLIDE_B's shares the single acquisition with its sections.
    blank_path = cfg["datasets"][blank_key]["imzml_path"]
    blank_map = cfg["section_mapping"][blank_key]
    n_expected = blank_pixels(a.slide)
    print(f"Aggregating the bare-matrix square's spectra from {blank_key}...")
    centres, acc, n_used = aggregate_square_spectrum(
        blank_path, blank_map, mz_lo, mz_hi)
    print(f"  summed {n_used} bare-matrix frames into {len(centres):,} 5-ppm bins")
    if n_used != n_expected:
        raise SystemExit(f"blank has {n_used} frames but {a.slide}'s pinned region "
                         f"table says {n_expected} -- wrong region or wrong file")

    cand = top_peaks(centres, acc, a.n_peaks)
    # Carry the inherited marker through the same pipeline as a control.
    if not np.any(np.abs(cand - REF_MZ) / REF_MZ * 1e6 < 50.0):
        cand = np.sort(np.append(cand, REF_MZ))
    print(f"  {len(cand)} candidates (incl. m/z {REF_MZ} as a control)")

    # --- extract every candidate across the whole slide ------------------------
    per_section = []
    for ds_name in ds_keys:
        mapping = cfg["section_mapping"][ds_name]
        ds = ImzMLDataset(str(cfg["datasets"][ds_name]["imzml_path"]), mapping)
        print(f"Extracting {len(cand)} ions from {ds_name}...")
        imgs, _ = extract_ion_images(ds, cand, a.tolerance_ppm, progress_interval=500000)

        for sec in ds.sections:
            mask = ds.get_section_mask(sec)
            rows, cols = np.where(mask)
            dist = extract_section_pixels(distance_to_edge_um(mask), mask)
            d = {"region": sec, "col": cols, "row": rows, "dist_um": dist}
            for k, mz in enumerate(cand):
                d[f"mz_{mz:.4f}"] = extract_section_pixels(imgs[k], mask)
            per_section.append(pd.DataFrame(d))

    px = pd.concat(per_section, ignore_index=True)
    ref_col = f"mz_{cand[np.argmin(np.abs(cand - REF_MZ))]:.4f}"
    print(f"  inherited marker: {ref_col}")

    tissue = px[px.region != MATRIX_REGION].copy()
    square = px[px.region == MATRIX_REGION]
    # 100 um distance bands; matrix falls off over a few hundred um.
    tissue["dist_bin"] = np.minimum((tissue.dist_um // 100).astype(int), 9)

    # --- score every candidate -------------------------------------------------
    rows_out = []
    for mz in cand:
        c = f"mz_{mz:.4f}"
        t_med = float(np.median(tissue[c]))
        s_med = float(np.median(square[c]))
        r_dist, _ = spearmanr(tissue[c], tissue.dist_um)
        rec = {
            "mz": round(float(mz), 4),
            "square_median": round(s_med, 1),
            "tissue_median": round(t_med, 1),
            "enrichment": round(s_med / t_med, 3) if t_med > 0 else np.inf,
            "rho_distance": round(float(r_dist), 3),
        }
        rows_out.append(rec)

    df = pd.DataFrame(rows_out)
    sections = tuple(tissue_sections(a.slide))
    cols = [f"mz_{mz:.4f}" for mz in cand]
    ml, ref_cols = score_matrix_load(tissue, cols, pd.Series(df.enrichment.values, index=cols), sections)
    df = df.join(ml.reset_index(drop=True))
    print(f"  matrix-load reference (blank-enriched): {[c[3:] for c in ref_cols[:-1]]}")
    df = df.sort_values("enrichment", ascending=False)

    # A matrix marker: enriched in the blank, falls off away from the margin, and follows
    # the blank-defined matrix load at constant distance IN EVERY SECTION SEPARATELY.
    #
    # The per-section test is not pedantry. On SLIDE_A the pooled association of m/z 254.78
    # with a tissue covariate looked harmless while its per-section values ran with
    # opposite signs (strongly so in the lesioned section); the pooled mean averaged
    # opposite signs into a small number and passed an ion that deletes the infarct.
    sec_cols = [f"rho_mload_{s}" for s in sections]
    df["matrix_marker"] = ((df.enrichment > 2.0)
                           & (df.rho_distance < -0.2)
                           & df.mload_pass)

    px_out = px[["region", "col", "row", "dist_um", ref_col]].copy()
    px_out = px_out.rename(columns={ref_col: "mz254"})
    # The blank-defined matrix load per tissue pixel (no candidate excluded), for the figure.
    ranks = section_ranks(tissue, ref_cols)
    px_out["matrix_load"] = np.nan
    px_out.loc[tissue.index, "matrix_load"] = matrix_load(ranks, ref_cols, exclude=None)
    # carry the strongest passing marker so the figure can show a real one
    passing = df[df.matrix_marker].sort_values("enrichment", ascending=False)
    if len(passing):
        best = f"mz_{passing.iloc[0].mz:.4f}"
        px_out["best_matrix_ion"] = px[best].values
        px_out.attrs["best_matrix_mz"] = passing.iloc[0].mz
        print(f"  best passing matrix marker: m/z {passing.iloc[0].mz}")
    else:
        px_out["best_matrix_ion"] = np.nan
        print("  WARNING: no candidate passed all three criteria")

    # Both CSVs land together, after every candidate is scored and the pixel table
    # is built. Writing the survey earlier left a complete-looking survey beside a
    # missing or stale pixel table whenever anything below it raised.
    df.to_csv(out / "data" / "qc_matrix_signal_survey.csv", index=False)
    px_out.to_csv(out / "data" / "qc_matrix_survey_pixels.csv", index=False)

    pd.set_option("display.width", 250)
    print(f"\n=== candidates, ranked by enrichment in the blank "
          f"({blank_key}, {n_used} frames) ===")
    print(df[["mz", "square_median", "tissue_median", "enrichment", "rho_distance"]
             + sec_cols
             + ["rho_mload_min", "rho_mload_sign_flip", "matrix_marker"]
             ].to_string(index=False))
    print(f"\n{int(df.matrix_marker.sum())}/{len(df)} pass all three criteria")
    flipped = df[df.rho_mload_sign_flip]
    if len(flipped):
        print(f"REJECTED for opposite-signed matrix-load association across sections "
              f"(tissue-state confounding): {sorted(flipped.mz.tolist())}")
    print(f"wrote {out / 'data' / 'qc_matrix_signal_survey.csv'}")


if __name__ == "__main__":
    main()
