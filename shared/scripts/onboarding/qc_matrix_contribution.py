#!/usr/bin/env python3
"""QC 06 (REDO) — what does the bare matrix contribute AT each target mass?

SUPERSEDES qc_matrix_noise_floor.py, which was rejected in review. Two errors there:
  - a +/-400 ppm search window with argmax over the whole of it, which at m/z 215
    spans ~6 peak widths and reported an unrelated matrix ion 234 ppm away as "the
    matrix peak at glucose" (tissue/matrix 1.7 instead of 42)
  - the "fix" of searching +/- half a FWHM was CIRCULAR: it forces the apex inside
    the window, so reporting that offsets are small merely restates the constraint

THIS VERSION USES A WIDE (+/-150 ppm) WINDOW AND TREATS THE OFFSET AS AN OUTPUT.
It runs on the per-frame measurements already produced by qc_profile_perframe.py.

THE DISCRIMINATOR, with its null stated in advance
--------------------------------------------------
For each ion, look at WHERE the apex lands in the bare-matrix frames.

  * A real spectral feature at the target mass pins the apex near zero offset in
    frame after frame -> TIGHT offset distribution.
  * Pure noise puts the apex wherever the tallest noise sample happens to be ->
    offsets spread roughly UNIFORMLY across the search window.

Under the uniform-noise null on a +/-150 ppm window:
    SD  ~ 300/sqrt(12) = 86.6 ppm
    P(|offset| < half a ~40 ppm FWHM) ~ 40/300 = 13%
Those are computed from the window width alone, BEFORE looking at any matrix data,
so they are a genuine prior expectation and not a threshold fitted to the answer.

The TISSUE frames act as the positive control: we know a real peak exists there, so
the tissue offset distribution shows what "pinned" looks like for that ion.

NO interpretability verdicts, no "co-eluting" (there is no
chromatography), no claim about molecular identity from accurate mass alone.

Run: venv/bin/python shared/scripts/onboarding/qc_matrix_contribution.py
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
BLANK = "Matrix"
SEARCH_PPM = 150.0          # must match qc_profile_perframe.py
GATE_FAILED = ["ATP", "Lactate", "Succinate", "Xanthine", "Carnosine"]


def joint_boot(blank_h, blank_blk, tis_h, tis_blk, n=2000, seed=0):
    """Bootstrap the blank quantile AND the tissue statistic together.
    Resampling only the tissue while holding the blank threshold fixed understates
    the uncertainty, because the threshold is itself estimated from 250 frames."""
    rng = np.random.default_rng(seed)
    ub_b, ub_t = np.unique(blank_blk), np.unique(tis_blk)
    if len(ub_b) < 3 or len(ub_t) < 3:
        return (np.nan, np.nan)
    out = []
    for _ in range(n):
        pb = rng.choice(ub_b, size=len(ub_b), replace=True)
        bh = np.concatenate([blank_h[blank_blk == b] for b in pb])
        pt = rng.choice(ub_t, size=len(ub_t), replace=True)
        th = np.concatenate([tis_h[tis_blk == b] for b in pt])
        if len(bh) and len(th):
            out.append(np.median(th) / max(np.median(bh), 1e-9))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))
    TISSUE = tissue_sections(a.slide)
    out = Path(a.outdir)
    df = pd.read_csv(out / "data" / "qc_perframe_peaks.csv")
    df["height"] = df.apex - df.baseline

    # prior expectations under the uniform-noise null, from the window alone
    null_sd = 2 * SEARCH_PPM / np.sqrt(12)

    L = []
    def emit(s=""):
        print(s); L.append(s)

    emit("# QC 06 (REDO) — bare-matrix contribution at each target mass")
    emit()
    emit("Supersedes `qc_matrix_noise_floor.py`, rejected in review for using a")
    emit("+/-400 ppm window with argmax (found a different compound 234 ppm from")
    emit("glucose) and then for a +/-half-FWHM 'fix' that was circular.")
    emit()
    emit(f"Search window is **+/-{SEARCH_PPM:.0f} ppm** and the apex offset is an")
    emit("**OUTPUT**. Run on the per-frame measurements from `qc_profile_perframe.py`.")
    emit()
    emit("## The test, and its null stated in advance")
    emit()
    emit("Where does the apex land in BARE-MATRIX frames?")
    emit()
    emit("- a real feature at the target pins the apex near zero offset, frame after")
    emit("  frame -> TIGHT distribution")
    emit("- pure noise puts the apex at whichever noise sample is tallest -> offsets")
    emit("  spread roughly UNIFORMLY across the window")
    emit()
    emit(f"Under the uniform-noise null on this window: **SD ~ {null_sd:.0f} ppm**, and")
    emit(f"**~13%** of frames would fall within +/-20 ppm of the target by chance.")
    emit("Both come from the window width alone, computed before looking at the matrix")
    emit("data, so they are a prior expectation and not a threshold fitted to the answer.")
    emit()
    emit("**Tissue frames are the positive control** — a real peak is known to exist")
    emit("there, so tissue shows what 'pinned' looks like for that ion.")
    emit()

    emit("## Result")
    emit()
    emit("| ion | matrix offset SD (ppm) | matrix within ±20 ppm | tissue offset SD | tissue within ±20 ppm | matrix feature? |")
    emit("|---|---|---|---|---|---|")
    rows = []
    for ion, g in df.groupby("ion"):
        b = g[g.region == BLANK]
        t = g[g.region.isin(TISSUE)]
        if len(b) < 50 or len(t) < 50:
            continue
        bsd, tsd = float(b.offset_ppm.std()), float(t.offset_ppm.std())
        bin20 = float((b.offset_ppm.abs() < 20).mean())
        tin20 = float((t.offset_ppm.abs() < 20).mean())
        # pinned = far tighter than the uniform-noise null AND well above chance
        pinned = (bsd < 0.5 * null_sd) and (bin20 > 0.40)
        rows.append({"ion": ion, "matrix_sd": bsd, "matrix_in20": bin20,
                     "tissue_sd": tsd, "tissue_in20": tin20, "pinned": pinned})
        emit(f"| {ion} | {bsd:.0f} | {bin20:.0%} | {tsd:.0f} | {tin20:.0%} | "
             f"{'**YES**' if pinned else 'no — noise-like'} |")
    rdf = pd.DataFrame(rows)
    emit()
    npin = int(rdf.pinned.sum())
    emit(f"**{npin} of {len(rdf)}** target masses show an apex pinned at the target in")
    emit("bare matrix, i.e. a reproducible spectral feature rather than wandering noise.")
    emit()

    # ---- height contrast, only where a matrix feature exists --------------
    emit("## Height contrast")
    emit()
    emit("Tissue median height divided by matrix median height, with a bootstrap that")
    emit("resamples BLANK AND TISSUE blocks JOINTLY — holding the blank")
    emit("fixed would understate the uncertainty, since it is itself estimated from")
    emit("250 frames.")
    emit()
    emit("Where the matrix apex is NOT pinned, the matrix 'height' is the tallest noise")
    emit("sample in a 300 ppm window, which OVERSTATES the true contribution at the")
    emit("target. Those rows are marked.")
    emit()
    emit("| ion | tissue height | matrix height | ratio | 95% CI (joint) | matrix feature? |")
    emit("|---|---|---|---|---|---|")
    hrows = []
    for _, r in rdf.iterrows():
        ion = r.ion
        g = df[df.ion == ion]
        b, t = g[g.region == BLANK], g[g.region.isin(TISSUE)]
        bh, th = b.height.values, t.height.values
        mh = float(np.median(bh))
        # A median matrix height of ~0 makes the ratio explode to a meaningless
        # number (ATP produced 2.2e10 with a CI spanning 10 orders of magnitude).
        # Report the state instead of the artefact.
        if mh < 1.0:
            ratio, lo, hi = np.nan, np.nan, np.nan
            cell = "matrix height ~0 — ratio undefined"
        else:
            ratio = float(np.median(th)) / mh
            lo, hi = joint_boot(bh, b.block.values, th, t.block.values)
            cell = f"**{ratio:,.1f}** | {lo:,.1f}–{hi:,.1f}"
        hrows.append({"ion": ion, "tissue_h": np.median(th), "matrix_h": mh,
                      "ratio": ratio, "lo": lo, "hi": hi, "pinned": r.pinned})
        if mh < 1.0:
            emit(f"| {ion} | {np.median(th):,.0f} | {mh:,.1f} | "
                 f"— | — | {cell} |")
        else:
            emit(f"| {ion} | {np.median(th):,.0f} | {mh:,.0f} | {cell} | "
                 f"{'yes' if r.pinned else 'no (ratio is a LOWER bound)'} |")
    emit()

    emit("## Interpretation, and its limits")
    emit()
    emit("- A pinned apex shows **a reproducible spectral feature at the target nominal")
    emit("  mass in this matrix patch**. It does NOT identify what that feature is:")
    emit("  matrix ion, adduct, fragment, isobar, or analyte redistributed during")
    emit("  spraying are all consistent with it.")
    emit("- No interpretability verdict is issued. There is no validated cutoff linking")
    emit("  a tissue/matrix ratio to whether an image can be interpreted.")
    emit("- ONE matrix patch, on the SAME slide as tissue. It is a **same-slide local")
    emit("  matrix control**, not an independent blank. Uniform redistribution")
    emit("  during spraying is untestable from this slide.")
    emit(f"- Gate-failed ions are shown for completeness but their apex is unreliable by")
    emit(f"  construction: {', '.join(GATE_FAILED)}.")
    emit()

    rdf.to_csv(out / "data" / "qc06_matrix_pinning.csv", index=False)
    pd.DataFrame(hrows).to_csv(out / "data" / "qc06_height_contrast.csv", index=False)
    # ---- supersession: what did adding the first run's sections change? --------
    # The first version of this block claimed these tissue
    # statistics were "what the matrix-feature call is made against". That is FALSE.
    # `pinned` is (bsd < 0.5*null_sd) and (bin20 > 0.40) -- BOTH computed from BLANK
    # frames only. The YES/no matrix-feature verdict is therefore INVARIANT to tissue
    # scope. What genuinely moves is the tissue height and the tissue/matrix ratio,
    # so that is what is compared here.
    runs = sorted(df["run"].unique()) if "run" in df.columns else []
    if len(runs) > 1:
        prior_sec = [x for x in sorted(df[df.run != runs[0]].region.unique())
                     if x != BLANK]
        emit("")
        emit(f"### Supersession check — adding {runs[0]}'s sections")
        emit("")
        emit("**The matrix-feature verdict is INVARIANT here.** It is computed purely "
             "from blank frames (`bsd < 0.5*null_sd` and `bin20 > 0.40`), and the blank "
             "exists in one acquisition only, so widening the tissue scope cannot move "
             "it. What changes is the tissue height and the tissue/matrix ratio:")
        emit("")
        emit(f"The superseded round scoped tissue to {', '.join(prior_sec)}.")
        emit("")
        emit("| ion | tissue height prior → slide | ratio prior → slide | ratio change |")
        emit("|---|---|---|---|")
        for ion, g in df.groupby("ion"):
            b = g[g.region == BLANK]
            tp = g[g.region.isin(prior_sec)]
            tn = g[g.region.isin(TISSUE)]
            if len(b) < 50 or len(tp) < 50 or len(tn) < 50:
                continue
            mh = float(np.median(b.apex.values))
            hp, hn = float(np.median(tp.apex.values)), float(np.median(tn.apex.values))
            if mh <= 0:
                emit(f"| {ion} | {hp:,.0f} → {hn:,.0f} | matrix height ~0 — undefined | — |")
                continue
            rp, rn = hp / mh, hn / mh
            emit(f"| {ion} | {hp:,.0f} → {hn:,.0f} | {rp:,.1f} → {rn:,.1f} | "
                 f"{100*(rn/rp - 1):+.1f}% |")
        emit("")
        emit("These are DESCRIPTIVE positive-control quantities, not the verdict. A")
        emit("change here supersedes the earlier tissue/ratio numbers; it does not")
        emit("change which ions are called matrix features.")
        emit("")

    p = out / "notes" / "QC_06_matrix_contribution_REDO.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
