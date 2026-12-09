#!/usr/bin/env python3
"""QC 03 — separate CALIBRATION motion from APEX-LOCATION noise.

THE PROBLEM. QC_02 reported per-frame apex-offset scatter of 0.34 ppm (taurine) to
17.5 ppm (hypoxanthine), which could be read as calibration drift. That reading
does not hold: the apex is chosen as the maximum in each frame, so its position
also moves with digitizer sampling, weak signal and interference. Frame-to-frame apex
scatter is an UPPER BOUND on calibration motion and nothing more.

THE DISCRIMINATOR, and why it works.
If the m/z calibration wobbles between frames, EVERY ion in that frame shifts in the
SAME DIRECTION by a similar amount -- it is a common-mode effect. If instead the
scatter is apex-location noise, each ion moves INDEPENDENTLY, because the noise that
displaces one weak peak's apex says nothing about another peak 200 Da away.

So decompose the signed offset of ion j in frame i:

    offset_ij  =  common_i  +  residual_ij

  common_i    = robust centre across ions within that frame -> CALIBRATION motion
  residual_ij = what is left                                -> APEX-LOCATION noise

Two independent checks that the decomposition is real rather than imposed:
  (a) CROSS-ION CORRELATION of raw offsets. Common-mode motion makes ions positively
      correlated across frames. Independent apex noise does not.
  (b) INTENSITY SCALING of the residual. Apex-location noise should shrink as signal
      grows; calibration motion should not care about intensity at all.

If (a) shows near-zero correlation, there is no detectable common-mode component and
the honest answer is "calibration motion is below what this measurement can resolve",
NOT "calibration is stable at X ppm".

Run: venv/bin/python shared/scripts/onboarding/qc_calibration_commonmode.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
OUTDIR = PROJECT / "outputs/qc"
# TISSUE comes from the slide, not a literal: see slide.tissue_sections().
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import SLIDES, tissue_sections, results_dir# noqa: E402
# gate-passing ions from QC_02; excluded ones would inject their own apex noise
KEEP = ["ADP", "AMP", "Citrate", "Glucose [M+Cl]-", "Glutamate", "Glutathione",
        "Hypoxanthine", "NAA", "Taurine"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    ap.add_argument("--min-ions", type=int, default=6,
                    help="frames must carry at least this many gate-passing ions")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))

    out = Path(a.outdir)
    df = pd.read_csv(out / "data" / "qc_perframe_peaks.csv")
    TISSUE = tissue_sections(a.slide)
    df = df[df.region.isin(TISSUE) & df.ion.isin(KEEP)]

    # frame ids RESTART per acquisition, so "frame" alone is not a key. (region, frame)
    # is unique for SLIDE_A only because each section sits in exactly one run -- keying on
    # run as well makes that independent of the slide layout.
    idx = ["run", "region", "frame"] if "run" in df.columns else ["region", "frame"]
    piv = df.pivot_table(index=idx, columns="ion", values="offset_ppm")
    amp = df.pivot_table(index=idx, columns="ion",
                         values="apex")            # for the intensity check
    piv = piv.dropna(thresh=a.min_ions)
    amp = amp.loc[piv.index]
    print(f"{len(piv):,} frames x {piv.shape[1]} ions")

    L = []
    def emit(s=""):
        print(s); L.append(s)

    emit("# QC 03 — calibration motion vs apex-location noise")
    emit()
    emit(f"{len(piv):,} tissue frames carrying at least {a.min_ions} of the "
         f"{len(KEEP)} gate-passing ions.")
    emit()
    emit("Signed per-frame offset decomposed as `offset_ij = common_i + residual_ij`,")
    emit("where `common_i` is the robust centre across ions within a frame. Calibration")
    emit("motion is COMMON-MODE (all ions shift together); apex-location noise is not.")
    emit()

    # ---- (a) cross-ion correlation --------------------------------------
    # The correlation below pools both acquisitions. Different
    # baselines or noise regimes could be masked by one summary, so the per-run
    # medians are reported first and the verdict is constrained to the pooled
    # sampled-frame estimand rather than presented as a slide-wide instrument claim.
    if "run" in df.columns and df.run.nunique() > 1:
        emit("**Per-run offset medians (this analysis POOLS both acquisitions).**")
        emit("")
        emit("| run | frames | median offset (ppm) | IQR |")
        emit("|---|---|---|---|")
        for run, g in df.groupby("run"):
            o = g.offset_ppm.dropna()
            emit(f"| {run} | {g.frame.nunique():,} | {o.median():+.2f} | "
                 f"[{o.quantile(.25):+.2f}, {o.quantile(.75):+.2f}] |")
        emit("")
        emit("The correlation and common-shift statistics below are computed over the")
        emit("POOLED frames. Their verdict applies to that pooled estimand, NOT as a")
        emit("per-run instrument claim. Between-section temporal drift WITHIN a run is a")
        emit("different question and is measured by `qc_acquisition_drift.py` — which")
        emit("reports NOT MEASURABLE for any run holding a single tissue section.")
        emit("")

    emit("## (a) Cross-ion correlation of raw offsets")
    emit()
    emit("If the calibration wobbles, ions move TOGETHER and correlate positively.")
    emit("Independent apex noise gives correlations near zero.")
    emit()
    C = piv.corr(min_periods=50)
    iu = np.triu_indices_from(C.values, 1)
    r = C.values[iu]
    r = r[np.isfinite(r)]
    emit(f"- pairwise correlations: median **{np.median(r):+.3f}**, "
         f"IQR [{np.percentile(r,25):+.3f}, {np.percentile(r,75):+.3f}], "
         f"range [{r.min():+.3f}, {r.max():+.3f}]")
    emit(f"- fraction of pairs with r > 0.3: **{np.mean(r > 0.3):.0%}** "
         f"({int(np.sum(r > 0.3))} of {len(r)})")
    emit()

    # ---- (b) decomposition ----------------------------------------------
    common = piv.median(axis=1)
    resid = piv.sub(common, axis=0)
    sd_common = float(common.std())
    emit("## (b) Variance decomposition")
    emit()
    emit(f"- SD of the per-frame COMMON shift: **{sd_common:.2f} ppm**")
    emit(f"- median |common shift|: {common.abs().median():.2f} ppm; "
         f"range [{common.min():+.2f}, {common.max():+.2f}] ppm")
    emit()
    emit("| ion | raw offset SD | residual SD | median apex (raw counts) |")
    emit("|---|---|---|---|")
    rows = []
    for ion in piv.columns:
        raw_sd = float(piv[ion].std())
        res_sd = float(resid[ion].std())
        med_amp = float(amp[ion].median()) if ion in amp else np.nan
        rows.append({"ion": ion, "raw_sd_ppm": raw_sd, "resid_sd_ppm": res_sd,
                     "median_apex": med_amp})
        emit(f"| {ion} | {raw_sd:.2f} | **{res_sd:.2f}** | {med_amp:,.0f} |")
    rdf = pd.DataFrame(rows).sort_values("median_apex")
    emit()

    # ---- (c) does residual scatter scale with intensity? ------------------
    emit("## (c) Does the residual scale with signal?")
    emit()
    emit("Apex-location noise should SHRINK as signal grows. Calibration motion should")
    emit("be indifferent to intensity.")
    emit()
    x = np.log10(rdf.median_apex.values)
    y = np.log10(rdf.resid_sd_ppm.values)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() >= 4:
        slope, icept = np.polyfit(x[ok], y[ok], 1)
        rr = np.corrcoef(x[ok], y[ok])[0, 1]
        emit(f"- log-log fit of residual SD against median apex intensity:")
        emit(f"  **slope {slope:+.2f}**, r = {rr:+.3f}")
        emit(f"- shot-noise-limited apex location would give a slope near **-0.5**.")
        emit()
        if rr < -0.6:
            emit("**The residual scatter is strongly intensity-dependent**, which is the")
            emit("signature of apex-location noise rather than calibration motion.")
        else:
            emit("The residual does not track intensity strongly; apex-location noise is")
            emit("not obviously the dominant term.")
    emit()

    # ---- verdict ---------------------------------------------------------
    emit("## Verdict")
    emit()
    strong = rdf.nlargest(2, "median_apex")
    emit(f"- Frame-to-frame apex scatter on the two most intense ions "
         f"({', '.join(strong.ion)}) is "
         f"{', '.join(f'{v:.2f}' for v in strong.raw_sd_ppm)} ppm.")
    emit(f"- The estimated COMMON-MODE component is **{sd_common:.2f} ppm**.")
    emit()
    if np.median(r) < 0.15:
        emit("**Cross-ion correlation is near zero, so no common-mode calibration motion")
        emit("is detectable.** The correct statement is that calibration motion is BELOW")
        emit("what this measurement resolves — not that it equals any particular value.")
        emit("The large scatter on weak ions is apex-location noise.")
    else:
        emit(f"**A common-mode component IS detectable** (median pairwise r "
             f"{np.median(r):+.3f}), so the {sd_common:.2f} ppm figure is a genuine")
        emit("estimate of frame-to-frame calibration motion.")
    emit()
    emit("**Still not established**: none of this is validated against a known")
    emit("calibrant or lock-mass feature. No calibrant spots were acquired in this run,")
    emit("so the decomposition rests on the assumption that the 9 target masses have no")
    emit("shared chemical reason to move together. That is a REQUEST TO FGCZ: repeated")
    emit("calibrant or lock-mass spots distributed through the acquisition.")
    emit()

    rdf.to_csv(out / "data" / "qc03_calibration_decomposition.csv", index=False)
    C.to_csv(out / "data" / "qc03_offset_correlation.csv")
    p = out / "notes" / "QC_03_calibration_commonmode.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
