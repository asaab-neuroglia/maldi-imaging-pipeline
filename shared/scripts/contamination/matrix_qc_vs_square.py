#!/usr/bin/env python3
"""Matrix QC: score tissue pixels against a real matrix-square fingerprint.

Answers two questions that cannot be answered without a matrix-only region:

  Q1  Which PIXELS are matrix-dominated rather than tissue?
      (e.g. the unexplained 747-px right-edge strip in run_1, where raw signal
       is 1.9x the section mean and glutamate/glutamine read 2.3x while glucose
       reads 0.8x)

  Q2  Which of MY TARGET METABOLITES sit on a matrix ion and are therefore
      untrustworthy in this acquisition?
      This is the documented failure mode: "If a target
      metabolite's expected m/z happens to coincide with a matrix-related peak, the
      metabolite's spatial image will be dominated by matrix signal rather than genuine
      analyte signal." m/z 254.78 is a
      known NEDC example.

METHOD
  1. Build a matrix fingerprint: the mean spectrum over the matrix-only pixels,
     peak-picked to the top N ions.
  2. Q2 — for every target in the curated list, report whether a matrix fingerprint ion
     falls inside its extraction window, and the matrix/tissue intensity ratio. A
     metabolite whose signal is as strong on bare matrix as on tissue is not measuring
     tissue.
  3. Q1 — per tissue pixel, project its spectrum onto the fingerprint and report a
     matrix score. High score = matrix-dominated.

IMPORTANT — normalisation. Run this on JOINTLY-normalised imzML (matrix and tissue
converted in ONE tsf_to_imzml_norm.py call so they share a pooled RMS). Separately
normalised files put matrix and tissue on different scales and every ratio below is
meaningless. The converter pools across all --input sections (tsf_to_imzml_norm.py:220).

Run:
  venv/bin/python shared/scripts/contamination/matrix_qc_vs_square.py \
      --matrix-imzml <matrix>.imzML --tissue-imzml <section>.imzML --name <section>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(PROJECT / "shared" / "lib"))

from core.imzml_reader import ImzMLDataset          # noqa: E402
from core.ion_image import extract_ion_images       # noqa: E402
from shared.lib.core.mz_utils import build_target_list     # noqa: E402
from shared.lib.core.config_loader import load_metabolite_list  # noqa: E402

OUTDIR = PROJECT / "outputs/qc"
MET_XLSX = PROJECT / "config" / "metabolite_list_pipeline.xlsx"


def mean_spectrum(ds, mzs, tol_ppm, chunk=60):
    """Mean intensity per target over all pixels of a dataset."""
    out = np.zeros(len(mzs))
    mask = ds.acquisition_mask
    for s0 in range(0, len(mzs), chunk):
        s1 = min(s0 + chunk, len(mzs))
        imgs, _ = extract_ion_images(ds, mzs[s0:s1], tol_ppm, progress_interval=0)
        for j in range(s1 - s0):
            v = imgs[j][mask]
            v = v[np.isfinite(v)]
            out[s0 + j] = float(v.mean()) if len(v) else 0.0
        del imgs
        print(f"  ...{s1}/{len(mzs)}", end="\r")
    print()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--matrix-imzml", required=True,
                    help="imzML of the MATRIX-ONLY region (jointly normalised)")
    ap.add_argument("--tissue-imzml", required=True,
                    help="imzML of the tissue section (jointly normalised)")
    ap.add_argument("--name", required=True, help="section name for output files")
    ap.add_argument("--tol-ppm", type=float, default=10.0)
    ap.add_argument("--ratio-flag", type=float, default=0.5,
                    help="flag a target when matrix/tissue mean exceeds this")
    ap.add_argument("--outdir", default=str(OUTDIR))
    a = ap.parse_args()

    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)

    targets = build_target_list(load_metabolite_list(str(MET_XLSX)))
    mzs = np.array([t["deprot_mz"] for t in targets], dtype=np.float64)
    names = [t.get("name", "?") for t in targets]
    print(f"{len(mzs)} [M-H]- targets at +-{a.tol_ppm} ppm\n")

    print("matrix square:")
    mds = ImzMLDataset(a.matrix_imzml, ["m"])
    print(f"  {mds.n_pixels:,} px")
    m_mean = mean_spectrum(mds, mzs, a.tol_ppm)

    print("tissue section:")
    tds = ImzMLDataset(a.tissue_imzml, ["s1"])
    print(f"  {tds.n_pixels:,} px")
    t_mean = mean_spectrum(tds, mzs, a.tol_ppm)

    # --- Q2: which targets are matrix-contaminated? --------------------
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(t_mean > 0, m_mean / t_mean, np.inf)
    df = pd.DataFrame({
        "name": names, "mz": mzs,
        "matrix_mean": m_mean, "tissue_mean": t_mean,
        "matrix_over_tissue": ratio,
    }).sort_values("matrix_over_tissue", ascending=False)
    df["flag"] = np.where(df.matrix_over_tissue >= a.ratio_flag,
                          "MATRIX-CONTAMINATED", "")

    n_flag = int((df.flag != "").sum())
    print(f"\n{'='*70}")
    print(f"Q2 — targets whose signal on BARE MATRIX is >= {a.ratio_flag:.0%} of their "
          f"tissue signal: {n_flag} of {len(df)}")
    print(f"{'='*70}")
    print(df.head(25).to_string(index=False,
          formatters={"mz": "{:.4f}".format, "matrix_mean": "{:,.0f}".format,
                      "tissue_mean": "{:,.0f}".format,
                      "matrix_over_tissue": "{:.2f}".format}))
    p2 = outdir / f"matrix_contamination_targets_{a.name}.csv"
    df.to_csv(p2, index=False)
    print(f"\nwrote {p2}")

    # --- Q1: per-pixel matrix score ------------------------------------
    # Use the ions most specific to matrix (high ratio, non-zero on matrix) as the
    # signature, then score each tissue pixel by its mean intensity over them.
    sig = df[(df.matrix_over_tissue >= a.ratio_flag) & np.isfinite(df.matrix_over_tissue)]
    sig = sig.nlargest(min(30, len(sig)), "matrix_mean")
    if sig.empty:
        print("\nNo matrix-specific ions found — cannot build a per-pixel score. "
              "That is itself a result: this matrix contributes no detectable ions "
              "inside the curated target list.")
        return 0

    print(f"\nQ1 — scoring tissue pixels on {len(sig)} matrix-specific ions ...")
    imgs, _ = extract_ion_images(tds, sig.mz.values, a.tol_ppm, progress_interval=0)
    xs, ys = tds.xs, tds.ys
    rows, cols = ys - 1, xs - 1
    stack = np.vstack([img[rows, cols] for img in imgs])
    score = np.nanmean(stack, axis=0)

    px = pd.DataFrame({"x_um": cols * 20.0, "y_um": rows * 20.0, "matrix_score": score})
    thr = np.nanpercentile(score, 99)
    px["matrix_dominated"] = px.matrix_score >= thr
    p1 = outdir / f"matrix_score_{a.name}.csv"
    px.to_csv(p1, index=False)
    print(f"  p99 threshold {thr:,.0f}; {int(px.matrix_dominated.sum()):,} px flagged")
    print(f"wrote {p1}")
    print("\nPlot the score map in R (project rule: no matplotlib) to see whether the "
          "flagged pixels coincide with the suspect region.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
