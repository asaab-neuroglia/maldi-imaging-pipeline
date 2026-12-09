#!/usr/bin/env python3
"""QC 04 — acquisition integrity: completeness, striping, tilt, timing.

QC dimension 1. Everything here is a DIRECT read of the Bruker `.tsf` — no peak
picking, no windows, no derived reference. That matters: the three method errors this
QC has already produced (a +/-400 ppm search window, a +/-half-FWHM window, an
own-maximum "ceiling") all shared one shape — letting the data define its own
reference so the comparison could only confirm itself. Nothing in this script has that
degree of freedom.

WHAT IS AND IS NOT ESTABLISHED HERE
  - Coordinate occupancy is NOT proof that every spectrum is good. Completeness,
    empty spectra and quality outliers are reported as THREE SEPARATE checks.
  - Striping and tilt are descriptive spatial statistics for THIS acquisition. They
    are not attributed to a cause.
  - Per-region timing is reported because acquisition time is COMPLETELY CONFOUNDED
    with section identity in this run (B 0-170 min, Matrix 170-171, D 171-318,
    C 318-478). Any B-vs-C difference carries that confound; an earlier
    analysis wrongly declared it tested-and-absent.

Run: venv/bin/python shared/scripts/onboarding/qc_acquisition_integrity.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    SLIDES, acquisitions, check_coverage, frame_table, results_dir)

OUTDIR = PROJECT / "outputs/qc"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # A SLIDE, never a single .d. SLIDE_A is run_1 + run_2 and analysing
    # either alone is the defect this argument exists to prevent.
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))

    df = frame_table(a.slide)
    check_coverage(df, a.slide, "QC_04 frame table")
    acqs = acquisitions(a.slide)
    out = Path(a.outdir)
    (out / "notes").mkdir(parents=True, exist_ok=True)
    (out / "data").mkdir(parents=True, exist_ok=True)

    L = []
    def emit(s=""):
        print(s); L.append(s)

    emit(f"# QC 04 — acquisition integrity — slide {a.slide} (JOINT)")
    emit()
    srcs = ", ".join(f"`{x['key']}.d`" for x in acqs)
    emit(f"Direct read of {srcs} — **the whole slide in one pass**. "
         f"{len(df):,} frames.")
    emit("No peak picking, no search windows, no derived reference.")
    emit()
    if len(acqs) > 1:
        emit(f"⚠️ **{a.slide} is {len(acqs)} acquisitions and ONE experiment.** They were "
             "converted in a single pooled call and share one RMS constant, so they sit "
             "on a common intensity scale. RegionNumber COLLIDES between them (0 is A in "
             "`run_1` and B in `run_2`); sections are named through each "
             "acquisition's own map in `config/acquisition_regions.yaml`.")
        emit()

    # ---- 1. completeness, THREE separate checks ---------------
    emit("## 1. Completeness — reported as three separate checks")
    emit()
    emit("Coordinate occupancy is not proof of spectrum quality. These are distinct:")
    emit()
    emit("| region | frames | empty (NumPeaks=0) | zero TIC | NumPeaks < 10% of region median |")
    emit("|---|---|---|---|---|")
    for name, g in df.groupby("name", observed=True, sort=True):
        med = g.npeaks.median()
        emit(f"| {name} | {len(g):,} | {int((g.npeaks == 0).sum()):,} | "
             f"{int((g.tic == 0).sum()):,} | {int((g.npeaks < 0.1 * med).sum()):,} |")
    emit()

    # ---- 2. signal per region -------------------------------------------
    emit("## 2. Signal per region")
    emit()
    emit("| region | run | peaks/frame (median) | IQR | TIC (median) | window (within run) |")
    emit("|---|---|---|---|---|---|")
    for name, g in df.groupby("name", observed=True, sort=True):
        run = "/".join(sorted(g.run.unique()))
        t0, t1 = g.time.min() / 60, g.time.max() / 60
        emit(f"| {name} | {run} | {g.npeaks.median():,.0f} | "
             f"{g.npeaks.quantile(.25):,.0f}–{g.npeaks.quantile(.75):,.0f} | "
             f"{g.tic.median():,.0f} | {t0:.0f}–{t1:.0f} min |")
    emit()
    if len(acqs) > 1:
        emit("**⚠️ `window` IS PER-RUN AND THE RUNS HAVE INDEPENDENT CLOCKS.** Each")
        emit("acquisition's `Time` restarts at its own origin, so A's window is NOT")
        emit("comparable to B/C/D's on a single timeline and none is constructed here.")
        emit()
    emit("**⚠️ Acquisition time is COMPLETELY CONFOUNDED with section identity.** Any")
    emit("B-vs-C difference is also a first-vs-last-of-a-7.97-h-run difference. There")
    emit("are no repeated calibrant or QC spots to separate them, which is why this")
    emit("confound is unresolvable in the current data rather than merely unmeasured.")
    emit()

    # ---- 3. odd/even row striping ----------------------------------------
    emit("## 3. Odd/even row striping")
    emit()
    emit("The raster alternates direction between rows. A systematic odd-vs-even")
    emit("difference indicates a direction-dependent effect (stage settling, ablation")
    emit("overlap). Reported as a ratio so it is comparable across regions.")
    emit()
    emit("| region | odd rows | even rows | ratio | TIC ratio |")
    emit("|---|---|---|---|---|")
    strip = []
    for name, g in df.groupby("name", observed=True, sort=True):
        odd = g[g.y % 2 == 1]
        even = g[g.y % 2 == 0]
        if not len(odd) or not len(even):
            continue
        rp = odd.npeaks.median() / even.npeaks.median()
        rt = odd.tic.median() / even.tic.median()
        strip.append({"region": name, "peaks_ratio": rp, "tic_ratio": rt})
        emit(f"| {name} | {odd.npeaks.median():,.0f} | {even.npeaks.median():,.0f} | "
             f"**{rp:.4f}** | {rt:.4f} |")
    emit()
    worst = max(abs(s["peaks_ratio"] - 1) for s in strip) if strip else 0
    emit(f"Largest deviation from unity: **{100*worst:.2f}%**. "
         + ("No meaningful striping." if worst < 0.02 else
            "**Striping present — carry this into any row-wise analysis.**"))
    emit()

    # ---- 4. spatial tilt / footprint --------------------------------------
    emit("## 4. Spatial trend (tilt)")
    emit()
    emit("Spearman correlation of peaks-per-frame against raster x and y within each")
    emit("region. A systematic gradient can be sample thickness, matrix deposition, or")
    emit("source-condition change over the acquisition — this does NOT distinguish them.")
    emit()
    emit("| region | rho(x) | rho(y) | rho(time) |")
    emit("|---|---|---|---|")
    from scipy import stats
    for name, g in df.groupby("name", observed=True, sort=True):
        if len(g) < 50:
            emit(f"| {name} | — | — | — |")
            continue
        rx = stats.spearmanr(g.x, g.npeaks).statistic
        ry = stats.spearmanr(g.y, g.npeaks).statistic
        rt = stats.spearmanr(g.time, g.npeaks).statistic
        emit(f"| {name} | {rx:+.3f} | {ry:+.3f} | **{rt:+.3f}** |")
    emit()
    emit("`rho(time)` inside a region is largely `rho` against raster position, because")
    emit("acquisition sweeps space in order. It is NOT an independent drift measurement.")
    emit()

    # ---- 5. what this does not establish ---------------------------------
    emit("## 5. What this section does NOT establish")
    emit()
    emit("- Coordinate occupancy and non-zero TIC do not confirm spectrum quality; a")
    emit("  populated frame can still be truncated or anomalous.")
    emit("- Spatial gradients are described, not attributed. Thickness, matrix and")
    emit("  source condition are confounded with each other and with time.")
    emit("- Nothing here is a biological replicate: one animal, one acquisition,")
    emit("  frames are spatial subsamples.")
    emit()

    df.to_csv(out / "data" / "qc04_frame_table.csv", index=False)
    p = out / "notes" / "QC_04_acquisition_integrity.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
