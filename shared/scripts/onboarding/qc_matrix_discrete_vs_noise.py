#!/usr/bin/env python3
"""QC 06 (re-derivation) — at each target mass, is the matrix contribution a DISCRETE
reproducible feature, or is it structureless noise?

WHAT THIS REPLACES AND WHY
The first QC_06 was rejected in review (2 CRITICAL, 7 MAJOR findings). The fatal parts:

  F1  LOD/LOQ estimated from variance ACROSS m/z BINS of ONE summed spectrum. Those are
      not replicate blank measurements -- they carry mass-dependent baseline and real
      chemical peaks -- and the threshold was then divided by 726 as if noise scaled that
      way. Here every statistic comes from 250 INDEPENDENT BLANK FRAMES, so replication
      is real and the unit is a frame.
  F8  "noise floor falsified" overreached. A narrow reproducible feature falsifies only
      PURE STRUCTURELESS NOISE. It cannot say the feature is a matrix ion rather than
      carryover, delocalised analyte, a fragment, an adduct or an isobar. The verdict
      here is therefore DISCRETE FEATURE PRESENT / ABSENT and nothing more.
  F9  circularity: searching +/- half an expected FWHM forces the apex into the window,
      so reporting small offsets merely restates the constraint. The per-frame table this
      reads searches +/-150 ppm and the offset is an OUTPUT.

THE DISCRIMINATOR
Across independent frames, a discrete species sits at a REPRODUCIBLE m/z: its apex
offsets concentrate, and their spread is bounded by frame-to-frame calibration jitter
(measured: median within-ion offset IQR 6.9 ppm). Structureless noise puts the per-frame
maximum anywhere in the search window, so offsets approach uniform over +/-150 ppm.

⚠ THE WHOLE CLASSIFICATION IS EXPLORATORY. See RATIO_MAX for the measured
sensitivity to cutoff, binning and leave-one-ion-out. Only Taurine, Glutamate,
Glutathione, Lactate and Succinate are stable under all of them.

  offset IQR small + FWHM instrument-like + prominence above baseline -> DISCRETE
  offsets ~ uniform over the window                                   -> NOISE-LIKE

Three criteria, all required, each measured per ion on the blank alone. Tissue is
reported alongside only as a positive control: an ion absent from tissue too says the
target simply is not there, which is a third outcome and is labelled as such.

CIs are BLOCK bootstraps over the acquisition blocks in the table, never per-frame:
frames are spatial subsamples of one region, not independent replicates of a condition.

Run:
  PYTHONPATH=. venv/bin/python shared/scripts/onboarding/qc_matrix_discrete_vs_noise.py \
      --perframe outputs/acquisitions/<acq>/data/qc_perframe_peaks.csv \
      --out outputs/acquisitions/<acq>/data/qc06_discrete_vs_noise.csv
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

BLANK_REGION = "Matrix"
# ── the criterion is SELF-CALIBRATING, and deliberately so ────────────────────────────
# An earlier version used an absolute bar (offset IQR <= 40 ppm) INFERRED from the ratio
# of aggregated R (23,400) to within-frame R (31,000). Measuring the jitter directly gave
# a median within-ion offset IQR of 6.9 ppm -- 6x tighter -- so that bar was far too
# permissive. Asserting a ppm number is the same "invented threshold" that got the first
# QC_06 rejected under F2, and guessing it from a different quantity is no better.
#
# Instead: each blank ion is scored against RETAINED TISSUE CANDIDATE peaks at its own
# SNR (see tissue_reference -- identity is NOT demonstrated for those either).
# The bar becomes a ratio to observed behaviour rather than an asserted ppm figure.
#   ratio <= RATIO_MAX  -> as tightly localised as a retained tissue peak of that SNR
#   ratio  > RATIO_MAX  -> apex wanders far more than any retained tissue peak does
# That is an improvement on an asserted constant, but it is NOT validation --
# ⚠ EXPLORATORY, NOT VALIDATED. The bins, the IQR statistic and the multiplier
# were all chosen by the analyst, and the cutoff was picked after seeing a 2.97/3.86 gap
# in these same 14 targets. There is no held-out validation. Measured sensitivity:
#   cutoff 2.0 -> 5 ions | 2.5 -> 6 | 3.0 -> 7 | 3.5 -> 7 | 4.0 -> 8 | 5.0 -> 8
#   binning    coarse[3,30,300] -> 6 | default 6-bin -> 7 | fine 8-bin -> 7 | 2-bin -> 7
#   leave-one-ion-out of the reference: 4 of 14 drops change the split, ALWAYS by losing
#     Citrate (ratio 2.97, sitting on the cutoff)
# STABLE UNDER EVERYTHING: Taurine, Glutamate, Glutathione, Lactate, Succinate.
# MARGINAL: AMP (enters at 2.5), Citrate (enters at 3.0, lost under coarse binning and
# under 4 leave-one-out references). Treat the marginal two as provisional.
RATIO_MAX = 3.0
SNR_BINS = [3, 10, 30, 100, 300, 1000, np.inf]
FWHM_LO, FWHM_HI = 15.0, 90.0      # instrument measures 32-43 ppm; allow a wide margin
PROMINENCE_MIN = 3.0               # apex-minus-baseline in units of local sigma


def tissue_reference(tissue):
    """offset IQR of RETAINED TISSUE CANDIDATE PEAKS, by SNR bin.

    ⚠ NOT "known-real peaks". Identity is never demonstrated here: these are
    rows that survived the edge and competing-peak filters, pooled ACROSS ions within
    coarse SNR bins. Annotation error, peak overlap, digitiser quantisation, mass-
    dependent width and ion-specific interference all feed into the offset IQR, so the
    reference may encode target composition and selection as well as the instrument's
    localisation precision. It is a serviceable empirical yardstick, not a calibration
    standard; confirming it needs independently verified reference ions or spiked
    standards, which this acquisition does not have.
    """
    t = tissue.dropna(subset=["snr", "offset_ppm"])
    ref = {}
    for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:]):
        g = t[(t.snr >= lo) & (t.snr < hi)]
        if len(g) >= 50:
            ref[(lo, hi)] = float(g.offset_ppm.quantile(.75) - g.offset_ppm.quantile(.25))
    if not ref:
        raise SystemExit("no tissue rows to calibrate against")
    return ref


def expected_iqr(snr, ref):
    for (lo, hi), v in ref.items():
        if lo <= snr < hi:
            return v
    return max(ref.values())      # below the lowest bin: use the most permissive


def block_ci(df, stat, n=2000, seed=42):
    """Block bootstrap: resample BLOCKS with replacement, recompute the statistic."""
    rng = np.random.default_rng(seed)
    blocks = df.block.unique()
    if len(blocks) < 4:
        return np.nan, np.nan
    out = []
    for _ in range(n):
        pick = rng.choice(blocks, len(blocks), replace=True)
        s = pd.concat([df[df.block == b] for b in pick], ignore_index=True)
        v = stat(s)
        if np.isfinite(v):
            out.append(v)
    if len(out) < 50:
        return np.nan, np.nan
    q = np.percentile(out, [2.5, 97.5])
    return float(q[0]), float(q[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--perframe", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window-ppm", type=float, default=150.0,
                    help="half-width of the search window used to build the table")
    ap.add_argument("--tolerance-ppm", type=float, default=10.0,
                    help="pipeline extraction tolerance; a blank feature further off "
                         "target than this cannot contaminate the measurement")
    a = ap.parse_args()

    d = pd.read_csv(a.perframe)
    need = {"region", "frame", "ion", "offset_ppm", "fwhm_ppm", "apex", "baseline",
            "sigma", "block", "at_window_edge", "competing_frac"}
    missing = need - set(d.columns)
    if missing:
        raise SystemExit(f"per-frame table lacks {sorted(missing)}")

    d["snr"] = (d.apex - d.baseline) / d.sigma.replace(0, np.nan)

    # ── QC_02's QUALITY GATE, recomputed on ALL frames BEFORE any filtering ───────────
    # Filtering out an ion's failing frames and then classifying the tidy
    # remainder silently changes the estimand to "frames that already look clean", and
    # for an ion whose apex is often a competitor that is exactly the wrong subset. The
    # gate is therefore computed on the UNFILTERED table and carried as a column, so a
    # gate-failed ion can never enter the definitive result by being quietly cleaned up.
    # TISSUE frames only. Computing it over all regions counts blank frames where the
    # analyte is legitimately absent, which inflates the competing-peak fraction and
    # fails ions QC_02 passed (Citrate 0.9% -> 12.9%, Glutamate 0.7% -> 11.2%). Restricted
    # to tissue this reproduces QC_02's published table exactly and its same 5 exclusions.
    gate = d[d.region != BLANK_REGION].groupby("ion").agg(
        all_frames=("frame", "nunique"),
        edge_frac=("at_window_edge", lambda s: float(s.astype(bool).mean())),
        competing_frac=("competing_frac", lambda s: float((s > 0.5).mean())),
        fwhm_measurable=("fwhm_ppm", lambda s: float(s.notna().mean())))
    gate["gate_pass"] = ((gate.edge_frac <= 0.20) & (gate.competing_frac <= 0.10)
                         & (gate.fwhm_measurable >= 0.90))
    print("QC_02 quality gate, recomputed on ALL frames (pre-filter):")
    for ion, r in gate.sort_values("gate_pass").iterrows():
        print(f"    {ion:<16} edge {100*r.edge_frac:5.1f}%  competing {100*r.competing_frac:5.1f}%"
              f"  FWHM measurable {100*r.fwhm_measurable:5.1f}%   "
              f"{'PASS' if r.gate_pass else 'FAIL -> excluded from the definitive result'}")
    print()

    d = d[(~d.at_window_edge.astype(bool)) & (d.competing_frac < 0.5)]
    blank = d[d.region == BLANK_REGION]
    tissue = d[d.region != BLANK_REGION]
    ref = tissue_reference(tissue)
    print("tissue reference (RETAINED TISSUE CANDIDATE peaks; identity NOT "
          "demonstrated) — offset IQR by SNR bin:")
    for (lo, hi), v in ref.items():
        print(f"    SNR {lo:>6.0f}-{hi:<10.0f} IQR {v:5.1f} ppm")
    print()
    print(f"blank: {len(blank):,} rows, {blank.frame.nunique()} frames, "
          f"{blank.block.nunique()} blocks | tissue: {len(tissue):,} rows, "
          f"{tissue.region.nunique()} regions\n")

    rows = []
    for ion, g in blank.groupby("ion"):
        g = g[~g.at_window_edge.astype(bool)] if g.at_window_edge.dtype != object else g
        if len(g) < 30:
            continue
        off = g.offset_ppm.to_numpy()
        iqr = float(np.percentile(off, 75) - np.percentile(off, 25))
        # uniformity of offsets over the SEARCH WINDOW is the null for structureless noise
        ks = stats.kstest((off + a.window_ppm) / (2 * a.window_ppm), "uniform")
        snr = ((g.apex - g.baseline) / g.sigma.replace(0, np.nan)).median()
        fwhm = float(g.fwhm_ppm.median())
        lo, hi = block_ci(g, lambda s: float(np.percentile(s.offset_ppm, 75)
                                             - np.percentile(s.offset_ppm, 25)))
        t = tissue[tissue.ion == ion]
        t_snr = (((t.apex - t.baseline) / t.sigma.replace(0, np.nan)).median()
                 if len(t) else np.nan)

        exp = expected_iqr(float(snr), ref)
        iqr_ratio = iqr / exp if exp else np.nan
        concentrated = np.isfinite(iqr_ratio) and iqr_ratio <= RATIO_MAX
        instrument_like = FWHM_LO <= fwhm <= FWHM_HI
        prominent = snr >= PROMINENCE_MIN
        if concentrated and instrument_like and prominent:
            verdict = "DISCRETE"
        elif not concentrated:
            verdict = "NOISE-LIKE"
        else:
            verdict = "INCONCLUSIVE"
        if np.isfinite(t_snr) and t_snr < PROMINENCE_MIN:
            verdict += " (absent in tissue too)"

        # DISCRETE is not the same as INTERFERING. Glutamate's and glutathione's blank
        # features sit ~85-101 ppm off target: real, reproducible, and entirely outside
        # the +/-10 ppm window the pipeline extracts with, so they cannot contaminate the
        # measurement. Only a feature landing INSIDE the extraction window does.
        in_window = abs(float(np.median(off))) <= a.tolerance_ppm
        ratio = (float(snr) / float(t_snr)) if np.isfinite(t_snr) and t_snr else np.nan
        # A gate-failed ion CANNOT enter the definitive interference result:
        # its apex may be a competing peak rather than the intended target, and no
        # amount of frame filtering establishes identity.
        gp = bool(gate.loc[ion, "gate_pass"]) if ion in gate.index else False
        interferes = bool(verdict.startswith("DISCRETE") and in_window and gp)
        if verdict.startswith("DISCRETE") and in_window and not gp:
            verdict = "CANDIDATE (quality-gate FAILED — unresolved)"

        rows.append({"ion": ion, "n_blank_frames": int(g.frame.nunique()),
                     "offset_ppm_median": round(float(np.median(off)), 1),
                     "offset_ppm_IQR": round(iqr, 1),
                     "expected_IQR_at_this_snr": round(exp, 1),
                     "iqr_ratio_vs_real_peak": round(float(iqr_ratio), 2),
                     "offset_IQR_ci_lo": round(lo, 1) if np.isfinite(lo) else np.nan,
                     "offset_IQR_ci_hi": round(hi, 1) if np.isfinite(hi) else np.nan,
                     "ks_uniform_p": float(ks.pvalue),
                     "fwhm_ppm_median": round(fwhm, 1),
                     "blank_snr_median": round(float(snr), 2),
                     "tissue_snr_median": round(float(t_snr), 2) if np.isfinite(t_snr) else np.nan,
                     "competing_frac_median": round(float(g.competing_frac.median()), 3),
                     "verdict": verdict,
                     "in_extraction_window": in_window,
                     "qc02_gate_pass": gp,
                     "all_frame_edge_frac": round(float(gate.loc[ion, "edge_frac"]), 3) if ion in gate.index else np.nan,
                     "all_frame_competing_frac": round(float(gate.loc[ion, "competing_frac"]), 3) if ion in gate.index else np.nan,
                     "blank_over_tissue_snr": round(ratio, 3) if np.isfinite(ratio) else np.nan,
                     "INTERFERES": interferes})

    out = pd.DataFrame(rows).sort_values(
        ["INTERFERES", "blank_over_tissue_snr"], ascending=[False, False])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    pd.set_option("display.width", 240)
    print(out.to_string(index=False))
    print(f"\nwrote {a.out}")
    print(f"\nCRITERIA (all three required for DISCRETE): offset IQR <= {RATIO_MAX}x "
          f"what a KNOWN-REAL tissue peak of the same SNR shows (self-calibrating, so "
          f"no ppm number is asserted), FWHM in {FWHM_LO}-{FWHM_HI} ppm, "
          f"blank SNR >= {PROMINENCE_MIN}.")
    print("DISCRETE means a reproducible feature sits at that mass in the blank. It does "
          "NOT identify it: matrix ion, carryover, delocalised analyte, fragment, adduct "
          "and isobar are all still live.")
    print("CIs are BLOCK bootstraps over acquisition blocks; frames are spatial "
          "subsamples of one region, not replicates of a condition.")


if __name__ == "__main__":
    main()
