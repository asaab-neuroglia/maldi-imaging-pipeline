#!/usr/bin/env python3
"""QC 06 — is the bare-matrix contribution a NOISE FLOOR or a discrete interferent?

THE QUESTION. `matrix_interference_mz.csv` reported that matrix ppm-error spreads are
broad while tissue spreads are tight, and that was read as evidence for a noise floor.
A review refused it twice: that script takes the
MAX-INTENSITY PEAK PER PIXEL in a +/-25 ppm window, which produces a broad distribution
from random noise OR from a real interferent at low SNR. The two hypotheses were not
separated. It also left the ion-dependent matrix coverage (lactate 66.7%, glutamate
77.3%, xanthine 5.6%) unexplained -- which is positively compatible with ion-specific
interferents.

WHY IT IS ANSWERABLE NOW. A review asked for aggregated raw/profile spectra, stable modal
peaks, intensity-conditioned mass errors and measured peak widths. `HasProfileSpectra
= 1`, so all of that exists. qc_profile_spectra.py already summed the profile spectra
over all 726 bare-matrix frames and over 1,500 frames per tissue section.

THE DISCRIMINATOR. Summing N independent spectra grows a REAL PEAK linearly in N while
NOISE grows as sqrt(N). So in a 726-frame sum:
  - a discrete interferent appears as a NARROW peak, of comparable width to a tissue
    peak (~34-57 ppm FWHM as measured), sitting at a STABLE m/z
  - a noise floor appears as broad, structureless baseline with no peak resembling the
    instrument response function

That is a shape test on aggregated data, not a summary statistic on per-pixel maxima,
and it is what makes the two hypotheses separable at all.

FALSIFIER, stated in advance: a narrow reproducible matrix peak at a target mass, of
width comparable to the measured tissue FWHM, KILLS the noise-floor reading for that
ion. This script is built so that outcome is visible rather than smoothed away.

Run: venv/bin/python shared/scripts/onboarding/qc_matrix_noise_floor.py
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    SLIDES, acquisitions, results_dir, tissue_sections)
OUTDIR = PROJECT / "outputs/qc"


def local_stats(mz, spec, target, win_ppm=400.0):
    """Return a WIDE window around a target -- used ONLY for the local baseline.

    ⚠️ This window must NEVER be used to locate the peak. It spans ~8 peak widths at
    m/z 215, so argmax over it finds whichever neighbouring ion happens to be biggest.
    That bug reported an unrelated matrix ion 234 ppm from glucose as "the matrix peak
    at glucose" and produced a tissue/matrix ratio of 1.7 instead of the true 42.3.
    Peak location is done in `peak_shape` inside +/- half a MEASURED FWHM."""
    lo, hi = target * (1 - win_ppm / 1e6), target * (1 + win_ppm / 1e6)
    i0, i1 = np.searchsorted(mz, [lo, hi])
    return mz[i0:i1], spec[i0:i1]


def peak_shape(mzw, sw, target, expect_fwhm_ppm):
    """Characterise whatever sits at `target`.

    Returns apex m/z, apex height, measured FWHM in ppm, the ratio of that width to
    the EXPECTED instrument width, and prominence over the local baseline. A discrete
    ion has width_ratio ~ 1 and high prominence; noise has neither.
    """
    if len(sw) < 9:
        return {}
    # local baseline from the outer thirds of the window, robustly
    n = len(sw)
    edge = np.concatenate([sw[: n // 3], sw[-n // 3:]])
    base = float(np.median(edge))
    rsd = 1.4826 * float(np.median(np.abs(edge - base)))

    # Locate the apex ONLY within +/- half a measured peak width of the target. Any
    # wider and this finds a different compound (see local_stats).
    half_w = expect_fwhm_ppm / 2.0
    lo, hi = target * (1 - half_w / 1e6), target * (1 + half_w / 1e6)
    j0, j1 = np.searchsorted(mzw, [lo, hi])
    if j1 <= j0:
        return {}
    k = j0 + int(np.argmax(sw[j0:j1]))
    apex = float(sw[k])
    if apex <= base:
        return {"apex_mz": np.nan, "apex": apex, "baseline": base, "sigma": rsd,
                "fwhm_ppm": np.nan, "width_ratio": np.nan, "prominence": 0.0}

    half = base + (apex - base) / 2.0
    l = k
    while l > 0 and sw[l] > half:
        l -= 1
    r = k
    while r < n - 1 and sw[r] > half:
        r += 1
    if sw[l] > half or sw[r] > half:
        fw_ppm = np.nan
    else:
        def interp(i, j):
            y0, y1 = sw[i], sw[j]
            return mzw[i] if y1 == y0 else mzw[i] + (half - y0) * (mzw[j] - mzw[i]) / (y1 - y0)
        fw_ppm = abs(interp(r, r - 1) - interp(l, l + 1)) / target * 1e6

    return {"apex_mz": float(mzw[k]),
            "apex_offset_ppm": (float(mzw[k]) - target) / target * 1e6,
            "apex": apex, "baseline": base, "sigma": rsd,
            "fwhm_ppm": fw_ppm,
            "width_ratio": fw_ppm / expect_fwhm_ppm if np.isfinite(fw_ppm) else np.nan,
            "prominence": (apex - base) / rsd if rsd > 0 else np.inf}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    # NINTH form: this defaulted to acquisition "run_2" AND the SLIDE_A outdir,
    # so an SLIDE_B run read SLIDE_A's blank. The blank-bearing acquisition is derivable --
    # it is the one whose region map contains "Matrix".
    ap.add_argument("--qc01-dir", default=None,
                    help="QC_01 output dir of the acquisition that HOLDS THE BLANK; "
                         "defaults to whichever acquisition of --slide has one")
    ap.add_argument("--width-tol", type=float, default=2.0,
                    help="a matrix feature narrower than this multiple of the expected "
                         "instrument width counts as PEAK-LIKE")
    ap.add_argument("--min-prominence", type=float, default=5.0,
                    help="apex must exceed local baseline by this many robust sigma")
    a = ap.parse_args()
    if a.qc01_dir is None:
        _blank = [x for x in acquisitions(a.slide)
                  if 'Matrix' in x['regions'].values()]
        if not _blank:
            raise SystemExit(f'slide {a.slide} has no acquisition with a '
                             f'bare-matrix region; --qc01-dir must be given')
        a.qc01_dir = str(results_dir(a.slide) / 'qc01'
                            / _blank[0]['key'] / 'data')
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))

    out = Path(a.outdir)
    # QC_01 is now per-acquisition (qc01/<run>/). The matrix noise floor is a
    # question about the BLANK, which exists in exactly one run, so read that run's
    # profiles rather than a slide-level average that would mix in a run with no blank.
    qc01 = Path(a.qc01_dir) if getattr(a, "qc01_dir", None) else out / "data"
    npz = qc01 / "qc_aggregated_profiles.npz"
    if not npz.exists():
        sys.exit(f"missing {npz} — run qc_profile_spectra.py first")
    z = np.load(npz, allow_pickle=True)
    mz = z["mz"]
    nfr = json.loads(str(z["n_frames"]))
    groups = {k[5:]: z[k] for k in z.files if k.startswith("spec_")}

    fw = pd.read_csv(qc01 / "qc_resolving_power.csv")
    tis = fw[fw.group.isin(tissue_sections(a.slide))].groupby("ion").agg(
        mz=("target_mz", "first"), R=("resolving_power", "median")).dropna()
    tis["fwhm_ppm"] = 1e6 / tis.R

    recs = []
    for ion, r in tis.iterrows():
        for gname, spec in groups.items():
            mzw, sw = local_stats(mz, spec, r.mz)
            st = peak_shape(mzw, sw, r.mz, r.fwhm_ppm)
            if not st:
                continue
            st.update({"ion": ion, "group": gname, "target_mz": r.mz,
                       "expected_fwhm_ppm": r.fwhm_ppm, "n_frames": nfr.get(gname, np.nan)})
            recs.append(st)
    df = pd.DataFrame(recs)
    df["per_frame_apex"] = df.apex / df.n_frames
    df.to_csv(out / "data" / "qc_matrix_peak_shape.csv", index=False)

    m = df[df.group == "Matrix"].set_index("ion")
    t = df[df.group.isin(tissue_sections(a.slide))].groupby("ion").agg(
        tissue_fwhm_ppm=("fwhm_ppm", "median"),
        tissue_prom=("prominence", "median"),
        tissue_per_frame=("per_frame_apex", "median"))
    j = t.join(m[["fwhm_ppm", "width_ratio", "prominence", "per_frame_apex",
                  "apex_mz", "target_mz", "expected_fwhm_ppm"]].add_prefix("matrix_"))
    j["VERDICT"] = np.where(
        (j.matrix_prominence >= a.min_prominence) &
        (j.matrix_width_ratio <= a.width_tol),
        "DISCRETE PEAK", "noise-floor-like")
    j = j.sort_values("matrix_prominence", ascending=False)

    L = ["# QC 06 — matrix contribution: noise floor or discrete interferent?", "",
         "Generated by `shared/scripts/onboarding/qc_matrix_noise_floor.py` from the",
         "AGGREGATED PROFILE spectra (`HasProfileSpectra = 1`).", "",
         "## Why this supersedes the earlier attempt", "",
         "The earlier attempt took the max-intensity peak per pixel in a",
         "+/-25 ppm window. That yields a broad ppm distribution under random noise",
         "OR under a low-SNR discrete interferent, so it could not separate the two.",
         "The noise-floor reading was refused in review on exactly that basis.", "",
         "**The discriminator used here:** summing N spectra grows a real peak as N and",
         "noise as sqrt(N). In the 726-frame bare-matrix sum, a discrete interferent",
         "must therefore appear as a NARROW peak of width comparable to the measured",
         "instrument response (34-57 ppm FWHM), at a stable m/z. A noise floor cannot.",
         "",
         f"**Decision rule, fixed before reading the result:** a matrix feature counts as",
         f"a DISCRETE PEAK if its prominence over local baseline is >= {a.min_prominence} robust",
         f"sigma AND its width is <= {a.width_tol}x the expected instrument width at that mass.",
         "", "## Result", "",
         "| ion | matrix apex/frame | matrix FWHM (ppm) | expected (ppm) | width ratio | prominence (sigma) | verdict |",
         "|---|---|---|---|---|---|---|"]
    for ion, r in j.iterrows():
        fwv = f"{r.matrix_fwhm_ppm:.1f}" if np.isfinite(r.matrix_fwhm_ppm) else "—"
        wr = f"{r.matrix_width_ratio:.2f}" if np.isfinite(r.matrix_width_ratio) else "—"
        L.append(f"| {ion} | {r.matrix_per_frame_apex:,.1f} | {fwv} | "
                 f"{r.matrix_expected_fwhm_ppm:.1f} | {wr} | "
                 f"{r.matrix_prominence:,.1f} | **{r.VERDICT}** |")

    nd = int((j.VERDICT == "DISCRETE PEAK").sum())
    L += ["", "## Interpretation", "",
          f"- **{nd} of {len(j)}** target masses show a DISCRETE peak in bare matrix.",
          f"- **{len(j)-nd} of {len(j)}** are noise-floor-like: no peak of instrument-like",
          "  width rises meaningfully above local baseline.", ""]
    if nd:
        L += ["**The noise-floor reading is FALSIFIED for the ions listed as DISCRETE",
              "PEAK.** For those, the matrix carries a real co-eluting ion, and more laser",
              "power will NOT improve their tissue-to-matrix ratio — the prespecified",
              "falsifier fired.", ""]
    else:
        L += ["**No discrete matrix peak was found at any target mass.** The noise-floor",
              "reading survives its prespecified falsifier. It is still an inference from",
              "absence and should be stated as 'no discrete interferent detectable at",
              "these masses in a 726-frame sum', not as proof that none exists.", ""]
    L += ["## Caveats that must travel with this",
          "",
          "- ONE 726-pixel matrix patch: these are spatial subsamples, not",
          "  replicates. A second bare-matrix region would test reproducibility.",
          "- Absence of a peak at THESE 14 target masses says nothing about the rest of",
          "  the spectrum. This is a targeted test, not a survey.",
          "- Matrix spectra were summed over 726 frames and tissue over 1,500; the",
          "  per-frame columns are the comparable ones.",
          ""]
    p = out / "notes" / "QC_06_matrix_noise_floor.md"
    p.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\nwrote {p}")
    print(f"wrote {out/'data'/'qc_matrix_peak_shape.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
