#!/usr/bin/env python3
"""QC 08 — normalisation validity: how much does the choice change the answer?

The QC plan review was explicit: pooling A and B/C/D under one global RMS
factor does NOT make them technically exchangeable, and the correct response is to
report results under raw, per-run AND pooled normalisation and quantify the
sensitivity — not to declare one of them corrective.

THE SETUP THAT MAKES THIS MATTER (slide SLIDE_A; SLIDE_B differs, see below)
  A  = run_1, a SEPARATE 3 h acquisition
  B, D, C = run_2, one 7.97 h acquisition, in that acquisition order
Both were converted in ONE call so they share a pooled median RMS. A shared conversion
scale preserves numerical comparability. It cannot remove run-specific sensitivity,
source condition, matrix age or spatial composition, because nothing was acquired in
BOTH runs to estimate a run effect from.

⚠️ NOTHING SLIDE-SPECIFIC IS A CONSTANT HERE ANY MORE. This script used to read
`run_2.d`/`run_1.d` by name, map regions through a literal
{0:"B",1:"Matrix",2:"D",3:"C"}, quote 442,977 frames and divide by a hardcoded RMS of
6927.2671. Run against SLIDE_B it therefore measured SLIDE_A. The RMS in particular is not
a shared property of the instrument: MEASURED from the imzML, SLIDE_A is 6927.267 and
SLIDE_B is 2079.250 -- a factor of 3.33. Every one of those is now derived from --slide,
and the RMS is re-measured from the slide's own imzML rather than quoted.

WHAT THIS SCRIPT DOES
  1. Total-signal (TIC) distributions per region, per run, RAW. If the runs differ
     here, every normalised comparison inherits that difference in some form.
  2. The per-region scaling that pooled-RMS normalisation actually applies.
  3. SENSITIVITY: the same between-section contrast computed three ways — raw,
     TIC-normalised, pooled-RMS — so the reader can see how much of any reported
     difference is chemistry and how much is the normalisation choice.

Run: venv/bin/python shared/scripts/onboarding/qc_normalisation.py
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    SLIDES, acquisitions, datasets, expected_frames, frame_table, keep_slide_regions, results_dir)
from shared.lib.core.config_loader import load_extraction_config          # noqa: E402
RMS_SAMPLE = 120                  # spectra sampled to re-measure the RMS constant


def q(tsf, sql):
    r = subprocess.run(["sqlite3", "-readonly", "-separator", "|", str(tsf), sql],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf8", "replace"))
    return [ln.split("|") for ln in r.stdout.decode("utf8", "replace").strip().splitlines() if ln]


def frames(acq):
    d, regions = acq["d_path"], acq["regions"]
    tsf = Path(d) / "analysis.tsf"
    rows = q(tsf, "SELECT f.Id, f.SummedIntensities, f.NumPeaks, m.RegionNumber "
                  "FROM Frames f JOIN MaldiFrameInfo m ON m.Frame=f.Id;")
    df = pd.DataFrame(rows, columns=["frame", "tic", "npeaks", "region"]).astype(float)
    unmapped = sorted(set(df.region.astype(int)) - set(regions) - set(acq["excluded"]))
    if unmapped:
        raise SystemExit(f"{d}: RegionNumber(s) {unmapped} not in the pinned map "
                         f"{regions} -- refusing to label them 'R?' and average on")
    if acq["excluded"]:
        # the sibling slide unit's frames on this .d (declared region subset) are not this slide
        df = df[keep_slide_regions(df.region, acq)].reset_index(drop=True)
    df["name"] = df.region.astype(int).map(regions)
    return df


def measure_pooled_rms(imzml_path, n=RMS_SAMPLE):
    """Re-measure the normalisation constant from the imzML the slide actually has.

    RMS normalisation divides each spectrum by its own RMS and rescales to the run's
    median, so every output spectrum carries that median -- reading it back is a
    measurement, not an assumption. Returns (median, cv_percent, n_used); a CV that
    is not ~0 means the file is NOT RMS-normalised and the caller must say so.
    """
    from pyimzml.ImzMLParser import ImzMLParser
    p = ImzMLParser(str(imzml_path))
    total = len(p.coordinates)
    vals = []
    for i in np.linspace(0, total - 1, min(n, total)).astype(int):
        _, ints = p.getspectrum(int(i))
        ints = np.asarray(ints, dtype=np.float64)
        if ints.size:
            vals.append(np.sqrt(np.mean(ints ** 2)))
    v = np.asarray(vals)
    cv = 100.0 * v.std() / v.mean() if len(v) and v.mean() else np.nan
    return float(np.median(v)), float(cv), len(v)


def contrast_pair(slide):
    """The two tissue regions giving the largest WITHIN-RUN acquisition-time gap.

    SLIDE_A's B-vs-C was written as a literal. Derived instead: take the run holding the
    most tissue regions (a cross-run pair would confound run with time, which is the
    very thing section 3 is trying to isolate), then its first and last regions by
    median frame time. On SLIDE_A this returns exactly ("B", "C") -- B 85 min,
    C 399 min -- so the historical choice is reproduced, not overridden. On SLIDE_B it
    returns ("A_2", "D_2"), 83 vs 557 min.
    """
    ft = frame_table(slide)
    tis = ft[ft.name != "Matrix"]
    counts = tis.groupby("run").name.nunique()
    run = counts.idxmax()
    med = tis[tis.run == run].groupby("name", observed=True).time.median().dropna()
    med = med.sort_values()
    if len(med) < 2:
        return None, None, run
    return str(med.index[0]), str(med.index[-1]), run


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))
    out = Path(a.outdir)

    # Every acquisition of the slide, through its OWN pinned region map. No .d is
    # named here and no region map is written as a literal.
    cfg = load_extraction_config()
    acqs = acquisitions(a.slide)
    parts = []
    for acq in acqs:
        f = frames(acq)
        f["run"] = acq["key"]
        parts.append(f)
    fr = pd.concat(parts, ignore_index=True)
    if len(fr) != expected_frames(a.slide):
        raise SystemExit(f"QC_08: {len(fr):,} frames but slide {a.slide} has "
                         f"{expected_frames(a.slide):,} -- this is NOT joint")

    L = []
    def emit(s=""):
        print(s); L.append(s)

    emit(f"# QC 08 — normalisation validity — slide {a.slide}")
    emit()
    emit(f"Every acquisition of the slide in one pass: "
         f"{', '.join('`' + x['key'] + '.d`' for x in acqs)}, {len(fr):,} frames.")
    emit()
    emit("A shared conversion scale does not make two runs exchangeable.")
    emit("Reported under raw, TIC-normalised AND pooled-RMS, with the sensitivity")
    emit("quantified rather than one of them declared corrective.")
    emit()

    # ---- 1. raw total signal, per run ------------------------------------
    emit("## 1. Raw total signal per region")
    emit()
    emit("| run | region | frames | TIC median | IQR | peaks/frame |")
    emit("|---|---|---|---|---|---|")
    for (run, name), g in fr.groupby(["run", "name"], sort=False):
        emit(f"| {run} | {name} | {len(g):,} | {g.tic.median():,.0f} | "
             f"{g.tic.quantile(.25):,.0f}–{g.tic.quantile(.75):,.0f} | "
             f"{g.npeaks.median():,.0f} |")
    emit()
    # DELIBERATE cross-run contrast (the note below states the confound). The two
    # groups are derived from the slide, not written as literals, so a change in
    # slide membership cannot leave this silently comparing the wrong sections.
    acqs = acquisitions(a.slide)
    first_run = [n for n in acqs[0]["regions"].values() if n != "Matrix"]
    later_runs = [n for x in acqs[1:] for n in x["regions"].values() if n != "Matrix"]
    if not later_runs:
        # A single-acquisition slide has no cross-run contrast. Absence of a
        # comparison is not a finding of equivalence -- say so and skip it, rather
        # than emit an empty table (cf. the drift axis's NOT MEASURABLE).
        emit(f"**NOT MEASURABLE — slide has ONE acquisition ({acqs[0]['key']}).** The")
        emit("cross-run TIC contrast below exists only where a slide spans two or more")
        emit("runs. This is not evidence that no run effect exists; there is simply no")
        emit("second run to contrast against.")
        emit("")
        first_run = later_runs = None
    if later_runs:
        a_tic = fr[fr.name.isin(first_run)].tic.median()
        bcd_tic = fr[fr.name.isin(later_runs)].tic.median()
        emit(f"**Section {'/'.join(first_run)} ({acqs[0]['key']}) vs "
         f"{'/'.join(later_runs)} ({acqs[1]['key']}): raw TIC medians "
         f"{a_tic:,.0f} vs {bcd_tic:,.0f} = {a_tic/bcd_tic:.2f}x.**")
    emit()
    emit("Nothing was acquired in BOTH runs, so this difference cannot be split into")
    emit("run effect versus tissue difference. It is a run-plus-section contrast and")
    emit("no normalisation can separate the two.")
    emit()

    # ---- 2. what pooled-RMS actually does --------------------------------
    emit("## 2. What the pooled normalisation applies")
    emit()
    emit("RMS normalisation divides each spectrum by its own RMS and rescales to the")
    emit("run's median. That constant is MEASURED back off each imzML here rather than")
    emit("quoted, because it is a property of the run and not of the instrument:")
    emit()
    emit("| dataset | measured median RMS | CV over sampled spectra | spectra sampled |")
    emit("|---|---|---|---|")
    rms_seen = {}
    for ds_name in datasets(a.slide):
        med, cv, nused = measure_pooled_rms(cfg["datasets"][ds_name]["imzml_path"])
        rms_seen[ds_name] = med
        flag = "" if (np.isfinite(cv) and cv < 0.5) else "  ⚠️ **NOT RMS-NORMALISED**"
        emit(f"| {ds_name} | **{med:,.4f}** | {cv:.3f}% |{nused}{flag} |")
    emit()
    if len(rms_seen) > 1:
        spread = max(rms_seen.values()) - min(rms_seen.values())
        if spread / max(rms_seen.values()) < 1e-5:
            emit(f"**The acquisitions share one constant ({max(rms_seen.values()):,.4f}).** "
                 "That is the empirical signature of a single pooled conversion call, and "
                 "it is why the slide sits on one intensity scale.")
            emit()
            emit("⚠️ **Corroboration, NOT proof**. RMS normalisation drives every "
                 "spectrum to the invocation's median, so a matching constant is consistent "
                 "with one pooled call but cannot by itself identify which call wrote the "
                 "file. The primary evidence for the joint conversion is documentary.")
        else:
            emit(f"⚠️ **The acquisitions do NOT share a constant** (spread {spread:,.4f}). "
                 "They were not converted in one pooled call and are not on one scale.")
    else:
        emit(f"One acquisition, one constant (**{list(rms_seen.values())[0]:,.4f}**). "
             "There is no cross-run scale question on this slide — which is not the same "
             "as having shown the scale is correct.")
    emit()
    emit("Using TIC as a per-frame total-signal proxy, the implied per-region rescaling is:")
    emit()
    emit("| region | median TIC | implied scaling vs pooled median TIC |")
    emit("|---|---|---|")
    pooled_tic = fr.tic.median()
    for name, g in fr.groupby("name", sort=False):
        emit(f"| {name} | {g.tic.median():,.0f} | **{pooled_tic/g.tic.median():.3f}x** |")
    emit()
    # Measured on THIS slide. "matrix TIC 4.8x tissue" was SLIDE_A's QC_04 number and was
    # being printed under every slide's heading.
    blank_tic = fr[fr.name == "Matrix"].tic.median()
    tissue_tic = fr[fr.name != "Matrix"].tic.median()
    if np.isfinite(blank_tic) and tissue_tic > 0:
        ratio_bt = blank_tic / tissue_tic
        emit(f"On this slide the bare-matrix square carries **{ratio_bt:.1f}x** the median "
             f"raw TIC of tissue ({blank_tic:,.0f} vs {tissue_tic:,.0f}), so it is scaled "
             "DOWN hardest. That is why RMS-normalised matrix/tissue ratios UNDERSTATE "
             "the raw matrix contribution — a caveat recorded earlier, which QC_04 measures "
             "directly.")
    else:
        emit("This slide has no bare-matrix region, so the blank-vs-tissue scaling "
             "contrast is NOT MEASURABLE here.")
    emit()

    # ---- 3. sensitivity of a between-section contrast --------------------
    emit("## 3. Sensitivity — the same contrast, three normalisations")
    emit()
    # The pair is DERIVED, not written down: first and last tissue region by median
    # acquisition time inside the run holding the most tissue regions. On SLIDE_A that
    # reproduces the historical B-vs-C exactly; on SLIDE_B it gives A_2 vs D_2.
    SEC_HI, SEC_LO, pair_run = contrast_pair(a.slide)
    if SEC_HI is None:
        emit(f"**NOT MEASURABLE — run `{pair_run}` has fewer than two tissue regions,**")
        emit("so there is no within-run section contrast to compute. Nothing is emitted")
        emit("here rather than a table of one column.")
        emit()
        sdf = pd.DataFrame(columns=["ion", "raw", "tic", "pooled", "spread", "sign_flip"])
    else:
        t = frame_table(a.slide)
        t = t[(t.run == pair_run) & (t.name.isin([SEC_HI, SEC_LO]))]
        gap = t.groupby("name", observed=True).time.median() / 60
        emit(f"For each ion, the **{SEC_HI}-vs-{SEC_LO}** section contrast computed three "
             f"ways. Both are in `{pair_run}`, and they are that run's FIRST and LAST "
             f"tissue regions by acquisition time "
             f"({gap.get(SEC_HI, np.nan):.0f} min vs {gap.get(SEC_LO, np.nan):.0f} min), "
             f"so this is the largest acquisition-time separation the slide offers.")
        emit()

        per = pd.read_csv(out / "data" / "qc_perframe_peaks.csv")
        per["height"] = per.apex - per.baseline
        # ⚠️ Frame ids RESTART per acquisition, so a frame->tic map keyed on `frame`
        # alone silently mixes runs. Key on (run, frame).
        tic_map = dict(zip(zip(fr.run, fr.frame), fr.tic))
        per["tic"] = [tic_map.get((r, f), np.nan)
                      for r, f in zip(per.run, per.frame.astype(float))]
        if per.tic.isna().all():
            raise SystemExit("QC_08: no (run, frame) in qc_perframe_peaks.csv matched "
                             "the frame table -- the two are not the same slide")
        med_tic = np.nanmedian(per.tic)
        per["height_ticnorm"] = per.height * med_tic / per.tic

        panel = pd.read_csv(out / "data" / "ion_panel_slide.csv")
        ions_panel = [c for c in panel.columns if c not in ("section", "x_um", "y_um")]

        emit(f"| ion | raw {SEC_HI}/{SEC_LO} | TIC-norm {SEC_HI}/{SEC_LO} | "
             f"pooled-RMS {SEC_HI}/{SEC_LO} | spread |")
        emit("|---|---|---|---|---|")
        rows = []
        for ion in sorted(per.ion.unique()):
            g = per[per.ion == ion]
            b, c = g[g.region == SEC_HI], g[g.region == SEC_LO]
            if not len(b) or not len(c):
                continue
            # ⚠️ NO EPSILON. `max(denominator, 1e-9)` used to turn "this ion's median
            # height is zero in this section" into a finite ratio of 0.000, and then
            # into a spread of 300%. An epsilon converts absence-of-signal into a
            # number, and numbers get read. A non-positive median on either side means
            # the ratio is undefined, and it is reported as undefined.
            def ratio(num, den):
                n, d = num.median(), den.median()
                return float(n / d) if (n > 0 and d > 0) else np.nan
            raw = ratio(b.height, c.height)
            tn = ratio(b.height_ticnorm, c.height_ticnorm)
            pr = np.nan
            if ion in ions_panel:
                pb = panel[panel.section == SEC_HI][ion]
                pc = panel[panel.section == SEC_LO][ion]
                pb, pc = pb[pb > 0], pc[pc > 0]
                if len(pb) and len(pc):
                    pr = float(pb.median() / pc.median())
            vals = [v for v in (raw, tn, pr) if np.isfinite(v)]
            spread = (max(vals) - min(vals)) / np.mean(vals) if len(vals) > 1 else np.nan
            rows.append({"ion": ion, "raw": raw, "tic": tn, "pooled": pr,
                         "spread": spread})
            def f3(v):
                return f"{v:.3f}" if np.isfinite(v) else "—"
            emit(f"| {ion} | {f3(raw)} | {f3(tn)} | {f3(pr)} | "
                 + (f"**{spread:.1%}**" if np.isfinite(spread) else "—") + " |")
        sdf = pd.DataFrame(rows)
    emit()

    # ── RETRACTED 2026-07-31 ──────────────────────────────────────────────────
    # This block used to compute sign_flip from the three POINT ESTIMATES and emit
    # "N of 14 ions change the DIRECTION of the B-vs-C contrast depending on
    # normalisation". That inference was invalid and the claim is withdrawn.
    #
    #   (a) The three columns are not the same measurement. raw/tic are medians
    #       over the 250 SAMPLED frames per region in qc_perframe_peaks.csv;
    #       `pooled` is over ALL ~115k/107k pixels from ion_panel_slide.csv,
    #       filtered to non-zero. Differences between them are dominated by the
    #       460x sample-size gap, not by the normalisation.
    #   (b) No uncertainty was attached. Block-bootstrapped over the 10 blocks per
    #       region, 13 of 14 ions include parity under BOTH raw and TIC, and ZERO
    #       change verdict. Sign changes between point estimates that each carry a
    #       10-30% CI are noise, not a finding.
    #
    # A sign_flip column is still written for provenance of the retraction, but it
    # is NOT interpretable and nothing downstream may branch on it.
    #
    # ⚠️ The BOOTSTRAP RESULT below is SLIDE_A's, measured on SLIDE_A, and is NOT a general
    # fact about normalisation. Reprinting it under another slide's heading would
    # manufacture a result that was never computed -- the precise class of error this
    # rebuild exists to stop. It is therefore keyed by slide and withheld otherwise.
    # ──────────────────────────────────────────────────────────────────────────
    BOOTSTRAP = {
        "SLIDE_A": "**13 of 14 ions include parity under BOTH raw and TIC, and 0 of 14 "
                "change verdict with normalisation.** Only Glutamate resolves, under "
                "both. There is no direction to flip.",
    }

    def crosses_parity(r):
        v = [x for x in (r.raw, r.tic, r.pooled) if np.isfinite(x)]
        return len(v) > 1 and (min(v) < 1.0 < max(v))
    if len(sdf):
        sdf["sign_flip"] = sdf.apply(crosses_parity, axis=1)
    elif "sign_flip" not in sdf.columns:
        sdf["sign_flip"] = pd.Series(dtype=bool)

    emit("> **The direction claim that stood here is RETRACTED (2026-07-31).**")
    emit("> The three columns are not measured on the same pixels — raw/TIC use the")
    emit("> sampled frames per region in `qc_perframe_peaks.csv`, pooled-RMS uses every")
    emit("> pixel in `ion_panel_slide.csv` — so their 'spread' is mostly a sample-size")
    emit("> gap, not a normalisation effect.")
    emit(">")
    emit("> Frames are also drawn from the acquisition ROI with NO TISSUE MASK, so")
    emit("> matrix-only margin is inside both regions.")
    if a.slide in BOOTSTRAP:
        emit(">")
        emit(f"> With a spatial block bootstrap over the 10 blocks per region, "
             f"{BOOTSTRAP[a.slide]}")
        emit(">")
        emit(f"> **Conclusion: the between-section {SEC_HI}-vs-{SEC_LO} contrast has no")
        emit("> resolving power at this sampling.**")
    else:
        emit(">")
        emit(f"> ⚠️ **No block bootstrap has been run on slide {a.slide}.** The")
        emit("> sample-size and tissue-mask objections above are structural and apply")
        emit("> here regardless, so the point estimates are equally uninterpretable —")
        emit("> but the quantified 'no resolving power' verdict was measured on SLIDE_A")
        emit("> and is NOT carried over. This axis is UNRESOLVED for this slide.")
    if SEC_HI is not None:
        w = frame_table(a.slide)
        w = w[w.run == pair_run]
        lo = w[w.name == SEC_HI].time / 60
        hi = w[w.name == SEC_LO].time / 60
        emit(">")
        emit(f"> The contrast is additionally confounded with acquisition time "
             f"({SEC_HI} {lo.min():.0f}–{lo.max():.0f} min, "
             f"{SEC_LO} {hi.min():.0f}–{hi.max():.0f} min), which no normalisation "
             f"or sample size fixes.")
    emit()
    emit("The point estimates in the table above are retained for the record only.")
    emit("Do not read a direction off them.")
    emit()

    fr.to_csv(out / "data" / "qc08_frame_tic.csv", index=False)
    sdf.to_csv(out / "data" / "qc08_norm_sensitivity.csv", index=False)
    p = out / "notes" / "QC_08_normalisation.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
