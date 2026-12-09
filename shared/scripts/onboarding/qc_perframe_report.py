#!/usr/bin/env python3
"""QC 02 report — analyse the per-frame measurements. Rebuilt after the summed-spectrum QC was rejected in review.

Reports, in this order, because a quality gate that runs last is decoration:
  0  QUALITY FLAGS. Fraction of measurements that hit the search-window edge or had a
     competing maximum. Any ion failing here is EXCLUDED, not caveated.
  1  WITHIN-FRAME resolving power, each frame on its OWN calibration, median with a
     spatial BLOCK bootstrap CI, reported to 2 s.f..
  2  CALIBRATION DRIFT measured directly as the spread of per-frame apex m/z, and the
     drift contribution to the summed peak recovered by width-squared difference.
  3  BLANK-REFERENCED DETECTION. The same per-frame statistic in blank and tissue
     frames; detection = fraction of tissue frames exceeding a blank quantile, with a
     block-bootstrap CI.
No interpretability verdicts, no "compromised", no "co-eluting".

Run: venv/bin/python shared/scripts/onboarding/qc_perframe_report.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import SECTION_ORDER, SLIDES, results_dir, tissue_sections# noqa: E402

OUTDIR = PROJECT / "outputs/qc"
BLANK = "Matrix"


def tissue_sections(slide):
    """Every section of the slide except the blank.

    This was hardcoded to ["B", "C", "D"] -- run_2's sections -- so
    section A (run_1) was sampled into the table and then silently dropped from
    the quality gate, resolving power, apex scatter and tissue/blank exceedance.
    The tissue estimand is the SLIDE, not whichever acquisition the script defaulted to.
    """
    return [s for s in SECTION_ORDER[slide] if s != BLANK]


def boot_median(vals, blocks, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    vals = np.asarray(vals, float); blocks = np.asarray(blocks)
    ok = np.isfinite(vals)
    vals, blocks = vals[ok], blocks[ok]
    ub = np.unique(blocks)
    if len(vals) < 5 or len(ub) < 3:
        return (np.nan, np.nan)
    out = []
    for _ in range(n):
        pick = rng.choice(ub, size=len(ub), replace=True)
        v = np.concatenate([vals[blocks == b] for b in pick])
        if len(v):
            out.append(np.median(v))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def boot_frac(mask, blocks, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    mask = np.asarray(mask, bool); blocks = np.asarray(blocks)
    ub = np.unique(blocks)
    if len(ub) < 3:
        return (np.nan, np.nan)
    out = []
    for _ in range(n):
        pick = rng.choice(ub, size=len(ub), replace=True)
        v = np.concatenate([mask[blocks == b] for b in pick])
        if len(v):
            out.append(v.mean())
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5)))


def sf2(x):
    """two significant figures"""
    if not np.isfinite(x) or x == 0:
        return "—"
    from math import floor, log10
    d = -int(floor(log10(abs(x)))) + 1
    return f"{round(x, d):,.0f}" if abs(x) >= 100 else f"{round(x, d):g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    ap.add_argument("--max-edge", type=float, default=0.10,
                    help="exclude an ion if more than this fraction of TISSUE frames "
                         "put the apex at the search-window edge")
    ap.add_argument("--max-competing", type=float, default=0.10,
                    help="exclude if more than this fraction have a competing maximum "
                         "above half the apex")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))

    out = Path(a.outdir)
    df = pd.read_csv(out / "data" / "qc_perframe_peaks.csv")
    sat = pd.read_csv(out / "data" / "qc_saturation_traces.csv")
    L = []
    def emit(s=""):
        print(s); L.append(s)

    emit("# QC 02 — per-frame profile QC")
    emit()
    emit("Every frame measured on **its own** index->m/z calibration. Search window is")
    emit(f"WIDE (+/-150 ppm) and the apex offset is an OUTPUT, not a constraint.")
    nfr = (df["run"] + ":" + df["frame"].astype(str)).nunique() if "run" in df else df.frame.nunique()
    emit(f"{len(df):,} measurements over {nfr:,} frames, sections "
         f"{', '.join(sorted(df.region.unique()))}.")
    emit()
    emit("**Unit of replication:** frames are spatial/acquisition subsamples of ONE")
    emit("section; sections are anatomical levels of ONE animal. CIs are spatial BLOCK")
    emit("bootstraps over contiguous acquisition blocks, not per-pixel. Frames are NOT")
    emit("biological replicates.")
    emit()
    runs = sorted(df["run"].unique()) if "run" in df else []
    if len(runs) > 1:
        emit(f"**Slide {a.slide}: {len(runs)} acquisitions, ONE experiment** "
             f"({', '.join(runs)}). Section A comes from a different `.d` than B/C/D, so")
        emit("**section identity is completely confounded with acquisition** across that")
        emit("boundary. These values are RAW PROFILE COUNTS read from each `.d`, NOT the")
        emit("pooled-RMS-normalised imzML — the pooled normalisation does not license")
        emit("cross-run intensity comparison here.")
    emit()

    TISSUE = tissue_sections(a.slide)
    tis = df[df.region.isin(TISSUE)]
    blk = df[df.region == BLANK]

    # ---- 0. quality gate FIRST -----------------------------------------
    emit("## 0. Quality gate (runs first — failures are EXCLUDED, not caveated)")
    emit()
    emit("| ion | at window edge | competing max >0.5 | FWHM measurable | verdict |")
    emit("|---|---|---|---|---|")
    keep = []
    for ion, g in tis.groupby("ion"):
        edge = g.at_window_edge.mean()
        comp = (g.competing_frac > 0.5).mean()
        meas = np.isfinite(g.fwhm_ppm).mean()
        ok = (edge <= a.max_edge) and (comp <= a.max_competing) and meas > 0.5
        if ok:
            keep.append(ion)
        emit(f"| {ion} | {edge:.1%} | {comp:.1%} | {meas:.1%} | "
             f"{'**PASS**' if ok else '**EXCLUDED**'} |")
    emit()

    # Shows what including section A CHANGED, not merely
    # that it is present. Recomputed here rather than asserted, so it stays true.
    runs = sorted(df["run"].unique()) if "run" in df else []
    if len(runs) > 1:
        first = sorted(tis[tis.run == runs[0]].region.unique())
        prior = tis[tis.run != runs[0]]
        emit(f"### Supersession check — what changed by adding {', '.join(first)}")
        emit()
        emit(f"The earlier round scoped this gate to {runs[-1]} alone. Same gate, "
             f"recomputed both ways:")
        emit()
        emit("| ion | edge before → after | competing before → after | verdict |")
        emit("|---|---|---|---|")
        flips = 0
        for ion in sorted(tis.ion.unique()):
            a_, b_ = prior[prior.ion == ion], tis[tis.ion == ion]
            def g(x):
                return (x.at_window_edge.mean(), (x.competing_frac > 0.5).mean(),
                        np.isfinite(x.fwhm_ppm).mean())
            e0, c0, m0 = g(a_)
            e1, c1, m1 = g(b_)
            ok0 = (e0 <= a.max_edge) and (c0 <= a.max_competing) and m0 > 0.5
            ok1 = (e1 <= a.max_edge) and (c1 <= a.max_competing) and m1 > 0.5
            mark = "" if ok0 == ok1 else " **FLIPPED**"
            flips += ok0 != ok1
            emit(f"| {ion} | {e0:.1%} → {e1:.1%} | {c0:.1%} → {c1:.1%} | "
                 f"{'PASS' if ok0 else 'EXCL'} → {'PASS' if ok1 else 'EXCL'}{mark} |")
        emit()
        emit(f"**{flips} verdict change(s).** "
             + ("The gate's conclusions are EXTENDED to the whole slide, not retracted — "
                "the earlier ion set stands and now rests on every section."
                if flips == 0 else
                "**The earlier ion set is RETRACTED**; the exclusions above supersede it."))
    emit()
    # DERIVED, never typed: the count and the list were hardcoded SLIDE_A literals
    # ("5 FAILED", "Excluded: ATP, Lactate, ...") and shipped verbatim in SLIDE_B's
    # note beside a table that said 6 EXCLUDED incl. Glucose and Hypoxanthine
    # (found 2026-08-10 during report assembly — same defect family as 8edb083).
    excl = sorted(set(tis.ion.unique()) - set(keep))
    emit(f"**{len(keep)} of {tis.ion.nunique()} ions pass — {len(excl)} FAILED.** Every number")
    emit("below is CONDITIONAL ON THIS POST HOC GATE. The gate preferentially")
    emit("removes weak and spectrally complex targets, so the surviving figures describe")
    emit("the easy subset and NOT general instrument performance across the panel.")
    emit(f"Excluded: {', '.join(excl)}.")
    emit()

    kt = tis[tis.ion.isin(keep)]

    # ---- 1. within-frame resolving power ---------------------------------
    emit("## 1. Within-frame resolving power")
    emit()
    emit("| ion | m/z | FWHM ppm (median) | **R** | 95% CI | pts across FWHM | n frames |")
    emit("|---|---|---|---|---|---|---|")
    rrows = []
    for ion, g in kt.groupby("ion"):
        f = g.fwhm_ppm.dropna()
        if not len(f):
            continue
        med = float(f.median())
        R = 1e6 / med
        lo, hi = boot_median(g.fwhm_ppm.values, g.block.values)
        Rlo, Rhi = (1e6 / hi if np.isfinite(hi) else np.nan,
                    1e6 / lo if np.isfinite(lo) else np.nan)
        npts = float(g.npts_fwhm.median())
        rrows.append({"ion": ion, "mz": g.target_mz.iloc[0], "fwhm_ppm": med,
                      "R": R, "R_lo": Rlo, "R_hi": Rhi, "npts": npts, "n": len(f)})
        emit(f"| {ion} | {g.target_mz.iloc[0]:.4f} | {med:.1f} | **{sf2(R)}** | "
             f"{sf2(Rlo)}–{sf2(Rhi)} | {npts:.0f} | {len(f):,} |")
    rdf = pd.DataFrame(rrows)
    emit()

    # ---- 2. calibration drift -------------------------------------------
    emit("## 2. Frame-to-frame APEX-POSITION SCATTER (not calibration drift)")
    emit()
    emit("Spread of the per-frame apex offset. **This is NOT a measurement of")
    emit("calibration drift**: the apex is chosen independently as the")
    emit("maximum in each frame, so its position also moves with digitizer sampling,")
    emit("low signal and interference, and applying each frame's stored calibration is")
    emit("not an independent check ON that calibration. Separating true common-mode")
    emit("calibration motion needs a per-frame common shift estimated from several")
    emit("strong reference peaks, or a lock-mass feature. Not done here.")
    emit()
    emit("| ion | median offset (ppm) | SD across frames (ppm) | drift as % of FWHM |")
    emit("|---|---|---|---|")
    for ion, g in kt.groupby("ion"):
        o = g.offset_ppm.dropna()
        fw = g.fwhm_ppm.median()
        emit(f"| {ion} | {o.median():+.2f} | **{o.std():.2f}** | "
             f"{100*o.std()/fw:.0f}% |" if np.isfinite(fw) else
             f"| {ion} | {o.median():+.2f} | {o.std():.2f} | — |")
    emit()
    allsd = kt.groupby("ion").offset_ppm.std().median()
    emit(f"Median across ions: **{allsd:.2f} ppm** frame-to-frame apex scatter.")
    emit()

    # ---- 3. blank-referenced detection -----------------------------------
    emit("## 3. Tissue-blank exceedance at the empirical blank p99")
    emit()
    emit("The SAME per-frame statistic in blank frames and tissue frames: **peak height")
    emit("above local baseline, in raw counts**. Threshold = 99th percentile of the BLANK")
    emit("distribution for that ion. This replaces the invalid LOD of QC_01.")
    emit()
    emit("> **Why height and not prominence.** An earlier version of this table used")
    emit("> prominence = (apex - baseline)/local sigma, and returned 2-3% detection for")
    emit("> NAA, taurine and glutamate — the three STRONGEST ions on the slide. The")
    emit("> statistic was at fault, not the data: in bare matrix the baseline is low and")
    emit("> flat so sigma is tiny and any bump scores a large prominence, while in tissue")
    emit("> the baseline is high and chemically noisy so sigma is large and even a huge")
    emit("> peak scores modestly. Prominence is a signal-to-LOCAL-noise ratio and the")
    emit("> local noise is precisely what differs between blank and tissue, so it is not")
    emit("> comparable across them.")
    emit()
    emit("| ion | blank p99 height | tissue median height | **% tissue frames above blank p99** | 95% CI |")
    emit("|---|---|---|---|---|")
    drows = []
    for ion in keep:
        bg = blk[blk.ion == ion]
        tg = kt[kt.ion == ion]
        if not len(bg) or not len(tg):
            continue
        bh = (bg.apex - bg.baseline).replace([np.inf, -np.inf], np.nan).dropna()
        th = (tg.apex - tg.baseline).values
        if not len(bh):
            continue
        thr = float(np.percentile(bh, 99))
        above = (th > thr)
        lo, hi = boot_frac(above, tg.block.values)
        drows.append({"ion": ion, "blank_p99_height": thr,
                      "tissue_med_height": float(np.median(th)),
                      "frac_above": float(above.mean())})
        emit(f"| {ion} | {thr:,.0f} | {np.median(th):,.0f} | "
             f"**{100*above.mean():.1f}%** | {100*lo:.1f}–{100*hi:.1f}% |")
    emit()

    # ---- 4. saturation ---------------------------------------------------
    emit("## 4. Saturation — from actual profile traces")
    emit()
    emit(f"The {len(sat)} highest-intensity frames were read and their raw profile traces")
    emit("inspected for runs of consecutive samples pinned at the ceiling, which is what")
    emit("clipping actually looks like. `Frames.MaxIntensity` cannot show this.")
    emit()
    emit(f"- longest flat run at ceiling across all {len(sat)} frames: "
         f"**{int(sat.longest_flat_run.max())} samples** (median "
         f"{sat.longest_flat_run.median():.0f})")
    emit(f"- frames with a flat run longer than 2 samples: "
         f"**{int((sat.longest_flat_run>2).sum())} of {len(sat)}**")
    emit()
    emit("A single-sample maximum is a normally-sampled peak apex. A flat top spanning"
         " several samples is clipping.")
    emit()

    rdf.to_csv(out / "data" / "qc02_resolving_power.csv", index=False)
    pd.DataFrame(drows).to_csv(out / "data" / "qc02_detection.csv", index=False)
    p = out / "notes" / "QC_02_perframe.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
