#!/usr/bin/env python3
"""Measure two or more acquisitions IDENTICALLY, from their aggregated profile spectra.

WHY THIS EXISTS
The 70-600 and 50-900 stroke runs are close to a controlled parameter experiment -- same
slide, same brain, serial sections, same matrix application -- differing in m/z range,
shots (350 vs 300), Collision_RF (400 vs 800) and calibration. But nothing could be
compared between them, because the two acquisitions had been measured by different code
paths: qc_blank_snr_lod.csv has per-section columns on one slide and blank-only on the
other, and 13 of the 14 QC analyses exist for one slide only.

This computes every quantity the same way for every acquisition given, so a difference in
the output is a difference in the data rather than in the method.

WHAT IT GUARDS AGAINST
  n MISMATCH        the blanks are aggregated over 726 frames (SLIDE_A) and 208 (SLIDE_B).
                    Noise in an aggregate falls as 1/sqrt(n), so a raw comparison of
                    blank sigma would report a 1.87x instrument difference that is purely
                    sample size. Everything is PER FRAME, and blank statistics are
                    additionally computed on an n-MATCHED basis (see --match-blank-n).
                    This is the QC_08 failure -- "a 460x sample-size gap, not
                    normalisation" -- which is why it is handled explicitly here.
  RANGE MISMATCH    70-600 vs 50-900 do not overlap fully. Head-to-head numbers are
                    computed ONLY on the shared window; what the wider window bought is
                    reported separately rather than mixed in.
  NON-ROBUST STATS  medians and MAD throughout. A single saturated peak moves a mean.

WHAT IT CANNOT DO
The aggregated spectra are one vector per section, so there is no frame-level replication
here and NO confidence interval on a per-section quantity is available from this file
alone. Bootstrap CIs reported here resample m/z WINDOWS, so they describe "how much does
this estimate vary across the spectrum", NOT "how reproducible is this section". Anything
needing the latter has to go back to per-frame profile extraction. Stated in the output.

Run:
  PYTHONPATH=. venv/bin/python shared/scripts/onboarding/qc_acquisition_comparability.py \
      --acquisitions outputs/acquisitions/<slide results dir> \
                     outputs/acquisitions/<other results dir> \
      --out outputs/acquisitions/_comparisons/data/qc_acquisition_comparability.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

BLANK_KEY = "Matrix"
RNG = np.random.default_rng(42)


def robust_noise(mz, y, lo, hi, win_da=1.0):
    """Per-frame noise floor: median over windows of each window's MAD.

    MAD not sd: a real peak inside a window would inflate an sd but barely moves a MAD,
    and we want the BASELINE, not the signal. Windows rather than one global estimate
    because the floor is m/z dependent.
    """
    sel = (mz >= lo) & (mz < hi)
    m, v = mz[sel], y[sel]
    if not len(v):
        return np.nan, 0
    edges = np.arange(lo, hi + win_da, win_da)
    mads = []
    for a, b in zip(edges[:-1], edges[1:]):
        w = v[(m >= a) & (m < b)]
        if len(w) >= 50:
            mads.append(np.median(np.abs(w - np.median(w))) * 1.4826)
    return (float(np.median(mads)) if mads else np.nan), len(mads)


def peak_table(mz, y, noise, snr_min=10.0, max_peaks=4000):
    """DO NOT USE FOR RESOLVING POWER. Retained only for peak COUNTS above a threshold.

    ⛔ An earlier version of this script derived resolving power from these peaks and was
    WRONG BY 4-8x. It takes every local maximum above noise*snr_min and walks each flank
    to half of the RAW apex -- no baseline subtraction, no isolation test -- so on any
    peak sitting in a cluster the walk crosses into a neighbour and never comes back up,
    returning an FWHM several times too wide. It reported R = 2,850 for the 70-600 slide
    and 12,500-15,800 for 50-900, i.e. a 4-5x instrument difference between the two runs
    that DOES NOT EXIST: the targeted-ion measurement in qc_resolving_power.csv gives
    22,876 / 23,998 / 23,421 for the three acquisitions, all at 42-44 ppm FWHM with 6
    points across the peak.

    Resolving power is now read from qc_resolving_power.csv, which fits 14 KNOWN ions per
    section over m/z 89-506 by the same code for every acquisition, and is therefore both
    correct and comparable. Peak counts here are still crude -- near the threshold they
    include noise maxima -- so they are reported only as an order-of-magnitude figure and
    never as a headline.
    """
    thr = noise * snr_min
    hi = np.where((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]) & (y[1:-1] > thr))[0] + 1
    if not len(hi):
        return pd.DataFrame(columns=["mz", "apex", "fwhm_da", "R", "pts_fwhm", "flat_top"])
    if len(hi) > max_peaks:                      # deterministic thinning: brightest first
        hi = hi[np.argsort(y[hi])[-max_peaks:]]
        hi.sort()
    rows = []
    for i in hi:
        half = y[i] / 2.0
        L = i
        while L > 0 and y[L] > half:
            L -= 1
        R = i
        while R < len(y) - 1 and y[R] > half:
            R += 1
        if L == i or R == i:
            continue
        # linear interpolation to the half-max crossing on each flank
        xl = np.interp(half, [y[L], y[L + 1]], [mz[L], mz[L + 1]])
        xr = np.interp(half, [y[R], y[R - 1]], [mz[R], mz[R - 1]])
        fw = xr - xl
        if fw <= 0:
            continue
        # flat top = apex plateau of >=3 identical samples, the digitiser's clipping mark
        flat = bool(y[i] == y[i - 1] == y[i + 1])
        rows.append({"mz": float(mz[i]), "apex": float(y[i]), "fwhm_da": float(fw),
                     "R": float(mz[i] / fw), "pts_fwhm": int(R - L),
                     "flat_top": flat})
    return pd.DataFrame(rows)


def boot_median(x, n=2000):
    """CI on a median by resampling the SPECTRAL WINDOWS it was computed over."""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 5:
        return np.nan, np.nan
    s = RNG.choice(x, (n, len(x)), replace=True)
    q = np.percentile(np.median(s, axis=1), [2.5, 97.5])
    return float(q[0]), float(q[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acquisitions", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snr-min", type=float, default=10.0)
    ap.add_argument("--match-blank-n", action="store_true", default=True,
                    help="scale blank noise to a common frame count before comparing")
    # Not every .d contains a bare-matrix region. run_1 is section A alone; it is one
    # half of the SLIDE_A experiment (run_1 + run_2 were pooled-converted together, share
    # one plate frame and one RMS), so run_2's blank legitimately serves it -- but the
    # borrowing is declared, never inferred, and travels into the output column.
    ap.add_argument("--blank-from", nargs="+", default=None,
                    help="ACQ=DONOR pairs for acquisitions with no bare-matrix region")
    a = ap.parse_args()
    donors = dict(kv.split("=", 1) for kv in (a.blank_from or []))

    loaded = []
    roots = {}          # acquisition name -> the root the caller actually gave us
    for root in a.acquisitions:
        root = Path(root)
        z = np.load(root / "data" / "qc_aggregated_profiles.npz")
        nf = json.loads(str(z["n_frames"]))
        loaded.append((root.name, z, nf))
        roots[root.name] = root
        print(f"{root.name}: {len(z['mz']):,} pts, m/z {z['mz'].min():.2f}-"
              f"{z['mz'].max():.2f}, frames {nf}")

    by_name = {n: (z, nf) for n, z, nf in loaded}
    blank_of = {}
    for name, z, nf in loaded:
        if BLANK_KEY in nf:
            blank_of[name] = name
        elif name in donors and BLANK_KEY in by_name[donors[name]][1]:
            blank_of[name] = donors[name]
            print(f"{name}: no bare-matrix region -> blank borrowed from "
                  f"{donors[name]} (declared)")
        else:
            raise SystemExit(
                f"{name} has no '{BLANK_KEY}' region and no --blank-from donor. "
                f"Blank-derived LOD cannot be invented; give a donor or drop it.")

    lo = max(z["mz"].min() for _, z, _ in loaded)
    hi = min(z["mz"].max() for _, z, _ in loaded)
    print(f"\nSHARED m/z window for all head-to-head numbers: {lo:.2f}-{hi:.2f}")
    n_common = min(by_name[b][1][BLANK_KEY] for b in set(blank_of.values()))
    print(f"blank frames: "
          f"{ {b: by_name[b][1][BLANK_KEY] for b in set(blank_of.values())} } -> "
          f"n-matched to {n_common} (noise scaled by sqrt(n/n_common))\n")

    rows = []
    for name, z, nf in loaded:
        mz = z["mz"]
        bz, bnf = by_name[blank_of[name]]
        blank = bz[f"spec_{BLANK_KEY}"] / bnf[BLANK_KEY]        # per frame
        secs = [k[5:] for k in z.files
                if k.startswith("spec_") and k[5:] != BLANK_KEY]
        # noise on the blank, per frame, then scaled to the common frame count so the
        # two acquisitions' blanks are compared at equal statistical precision
        nz, nwin = robust_noise(bz["mz"], blank, lo, hi)
        scale = np.sqrt(bnf[BLANK_KEY] / n_common)
        # Resolving power from the TARGETED-ion table, not from peak picking. Same 14
        # ions, same code, every acquisition -> comparable. See peak_table's docstring.
        # Read the resolving-power table from the root the CALLER gave us. This used
        # to rebuild the path as outputs/acquisitions/<name>/data/..., which silently
        # missed it once QC_01 began writing per acquisition under <slide>/qc01/<run>/
        # -- the stage still ran and reported R_n_ions 0 / R_median NaN for every
        # section, i.e. the headline comparability metric was quietly absent.
        rp_path = roots[name] / "data" / "qc_resolving_power.csv"
        rp = pd.read_csv(rp_path) if rp_path.exists() else None

        for sec in secs:
            y = z[f"spec_{sec}"] / nf[sec]
            sn, _ = robust_noise(mz, y, lo, hi)
            pk = peak_table(mz, y, sn, a.snr_min)
            shared = pk[(pk.mz >= lo) & (pk.mz < hi)]
            capped = len(pk) >= 4000        # never let a silent truncation read as a count
            r_sec = (rp[(rp.group == sec) & rp.resolving_power.notna()]
                     if rp is not None else None)
            rows.append({
                "acquisition": name, "section": sec, "n_frames": nf[sec],
                "mz_lo": float(mz.min()), "mz_hi": float(mz.max()),
                "blank_noise_per_frame": nz,
                "blank_noise_n_matched": nz * scale,
                "blank_noise_windows": nwin,
                "blank_frames": bnf[BLANK_KEY], "blank_source": blank_of[name],
                "tissue_noise_per_frame": sn,
                "LOD_3sigma": 3 * nz * scale, "LOQ_10sigma": 10 * nz * scale,
                "n_peaks_shared": int(len(shared)),
                "n_peaks_capped": capped,
                # --- targeted-ion resolving power (the trustworthy one) ---
                "R_n_ions": int(len(r_sec)) if r_sec is not None else 0,
                "R_median": float(r_sec.resolving_power.median()) if r_sec is not None and len(r_sec) else np.nan,
                "R_q25": float(r_sec.resolving_power.quantile(.25)) if r_sec is not None and len(r_sec) else np.nan,
                "R_q75": float(r_sec.resolving_power.quantile(.75)) if r_sec is not None and len(r_sec) else np.nan,
                "fwhm_ppm_median": float(1e6 * (r_sec.fwhm_da / r_sec.target_mz).median()) if r_sec is not None and len(r_sec) else np.nan,
                "pts_across_fwhm_median": float(r_sec.pts_across_fwhm.median()) if r_sec is not None and len(r_sec) else np.nan,
                # NOT "dynamic range". p99.99 is a sample-dependent order
                # statistic of THIS tissue spectrum -- it depends on which ions are
                # present and on the anatomy of the sections in this run -- while the
                # denominator is a different region's blank MAD. The ratio therefore
                # mixes acquisition response, biology, matrix background and parameter
                # settings, and cannot be read as an instrument specification or as the
                # cost of any one acquisition parameter.
                "spec_p9999": float(np.percentile(y[(mz >= lo) & (mz < hi)], 99.99)),
                "spectrum_to_blank_contrast": float(np.percentile(y[(mz >= lo) & (mz < hi)], 99.99) / nz) if nz else np.nan,
                "flat_top_frac": float(shared.flat_top.mean()) if len(shared) else np.nan,
                # what the wider window bought: peaks OUTSIDE the shared range
                "n_peaks_below_shared": int((pk.mz < lo).sum()),
                "n_peaks_above_shared": int((pk.mz >= hi).sum()),
            })
            if r_sec is not None and len(r_sec):
                lo95, hi95 = boot_median(r_sec.resolving_power.values)
                rows[-1]["R_ci_lo"], rows[-1]["R_ci_hi"] = lo95, hi95

    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250)
    show = ["acquisition", "section", "blank_source", "blank_noise_n_matched",
            "LOD_3sigma", "tissue_noise_per_frame", "R_n_ions", "R_median",
            "R_ci_lo", "R_ci_hi", "fwhm_ppm_median", "pts_across_fwhm_median",
            "spectrum_to_blank_contrast", "flat_top_frac", "n_peaks_above_shared"]
    # R_ci_lo/R_ci_hi are only created when a per-section resolving-power table was
    # matched, so they can legitimately be absent. Do not let one missing OPTIONAL
    # display column kill a stage that has already done all its work.
    absent = [c for c in show if c not in df.columns]
    show = [c for c in show if c in df.columns]
    if absent:
        print(f"  (columns not produced for this input set: {', '.join(absent)})")
    print(df[show].to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"\nwrote {out}")
    print("\nCIs on R_median resample TARGETED IONS within one run: they describe "
          "spread across ions, NOT run-to-run reproducibility, and overlapping CIs are "
          "NOT an equivalence test.")
    print("spectrum_to_blank_contrast is an EMPIRICAL CONTRAST, not dynamic range: its "
          "numerator depends on ion population and anatomy.")
    print("These acquisitions differ SIMULTANEOUSLY in m/z window, shots, Collision_RF, "
          "calibration and section composition. No parameter was varied independently, "
          "so NO difference here is attributable to any one of them.")


if __name__ == "__main__":
    main()
