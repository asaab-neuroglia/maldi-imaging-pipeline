#!/usr/bin/env python3
"""QC 07b — the matrix margin around each section: delocalisation, measured.

RAISED BY THE USER, and it corrects an error in QC_07. The acquisition ROI carries a
MATRIX-ONLY MARGIN around each section. QC_07 built its distance transform on the
ACQUISITION mask and called it the tissue mask, so what it reported as a severe "rim
effect" (0.05-0.13x interior signal in the outermost 100 um) was largely just pixels
with no tissue in them. That part of QC_07 is superseded here.

The user's second observation is the substantive one: real analyte signals show
structure in that margin. This script measures it.

WHY THE MARGIN IS THE RIGHT PLACE TO ASK ABOUT DELOCALISATION
QC_06 tested for delocalisation using the 726-px bare-matrix SQUARE, 1-1.5 mm away,
and found no proximity gradient. But that square is far from any tissue and small. The
margin is immediately adjacent to the tissue on all sides and is thousands of pixels.
If analyte migrates during matrix application, this is where it must show.

THE DISCRIMINATOR IS THE LENGTH SCALE, and it is stated before looking:
  - PARTIAL VOLUME / finite spot size: a pixel straddling the tissue edge contains
    some tissue. The raster is 20 um and the ablation spot is of that order, so this
    can only produce a transition over roughly ONE TO TWO PIXELS (20-40 um).
  - DELOCALISATION: analyte carried outward in solvent during spraying spreads over
    tens to hundreds of micrometres, i.e. MANY pixels.
So a decay length beyond ~100 um cannot be explained by instrument resolution and is
evidence of migration. A decay confined to 20-40 um is just the edge pixel.

The far-field reference is the bare-matrix square: whatever the margin decays TOWARD
should approach that level if the margin is otherwise ordinary matrix.

Run: venv/bin/python shared/scripts/onboarding/qc_margin_delocalisation.py
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage

PROJECT = Path(__file__).resolve().parents[3]
OUTDIR = PROJECT / "outputs/qc"
UM = 20.0
# SECTIONS is derived from the slide, never a literal: ["A","B","C","D"] is
# complete for SLIDE_A but silently empty for any other slide (SLIDE_B is A_2..D_2).
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import SLIDES, tissue_sections, results_dir# noqa: E402
BANDS = [(0, 20), (20, 40), (40, 60), (60, 100), (100, 150), (150, 200),
         (200, 300), (300, 500)]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))
    SECTIONS = tissue_sections(a.slide)
    out = Path(a.outdir)
    d = pd.read_csv(out / "data" / "ion_panel_slide.csv")
    ions = [c for c in d.columns if c not in ("section", "x_um", "y_um")]
    mat = d[d.section == "Matrix"]

    L = []
    def emit(s=""):
        print(s); L.append(s)

    emit("# QC 07b — the matrix margin around each section")
    emit()
    emit("**Supersedes QC_07 section 1.** That analysis built its distance transform on")
    emit("the ACQUISITION mask and treated it as the tissue mask. The ROI carries a")
    emit("matrix-only margin, so the reported 'rim effect' was largely pixels containing")
    emit("no tissue. Corrected here by segmenting tissue first.")
    emit()
    # ---- the tissue boundary: OPTICAL, from QC_07c ------------------------------
    # Until 2026-10-22 this stage segmented tissue by Otsu on log10(NAA). That boundary was
    # circular (the signal under test defined the edge) and biologically confounded: NAA
    # changes with genotype and with lesions, so the edge moved with the very differences
    # the slides carry. NAA was ruled out (2026-10-22). The boundary is now the
    # optical tissue edge that QC_07c derives from the slide image, which knows nothing
    # about any ion; QC_07c therefore runs before this stage (run_qc_stack.py).
    emit("## Method")
    emit()
    emit("Tissue is the **optical** tissue area of each section, from QC_07c (the slide")
    emit("image under the acquisition polygon); no ion defines the boundary. Distance is")
    emit("measured OUTWARD from that boundary into the matrix margin.")
    emit()
    emit("**The discriminator is the LENGTH SCALE, fixed before looking:**")
    emit()
    emit("- **partial volume / spot size** — an edge pixel containing some tissue. The")
    emit("  raster is 20 um and the spot is of that order, so this can only span")
    emit("  **one to two pixels (20-40 um)**.")
    emit("- **delocalisation** — analyte carried outward in solvent during spraying,")
    emit("  spreading over **tens to hundreds of um**, i.e. many pixels.")
    emit()
    emit("A decay extending beyond ~100 um cannot be instrument resolution.")
    emit()

    seg = {}
    emit("| section | optical tissue px | margin px |")
    emit("|---|---|---|")
    for s in SECTIONS:
        f = out / "data" / f"qc07c_pixels_{s}.csv"
        if not f.exists():
            raise SystemExit(f"{f} missing: run QC_07c (qc_optical_registration.py) for section {s} first")
        sub = pd.read_csv(f)
        sub["is_tissue"] = sub.in_optical_tissue.astype(bool)
        sub["dout"] = np.where(sub.is_tissue, 0.0, sub.d_optical)
        seg[s] = sub
        emit(f"| {s} | {int(sub.is_tissue.sum()):,} | {int((~sub.is_tissue).sum()):,} |")
    emit()
    ions = [i_ for i_ in ions if all(i_ in seg[s].columns for s in SECTIONS)]

    # ---- the profile ------------------------------------------------------
    emit("## Signal in the margin versus distance from the tissue edge")
    emit()
    emit("Median signal in each outward band, as a fraction of that section's tissue")
    emit("median. The far-field reference is the bare-matrix square.")
    emit()
    rows = []
    for ion in ions:
        emit(f"### {ion}")
        emit()
        emit("| section | " + " | ".join(f"{lo}–{hi} um" for lo, hi in BANDS) +
             " | matrix square |")
        emit("|---" * (len(BANDS) + 2) + "|")
        mref = float(mat[ion].median())
        for s in SECTIONS:
            sub = seg[s]
            tis_med = float(sub[sub.is_tissue][ion].median())
            if tis_med <= 0:
                continue
            cells = []
            for lo, hi in BANDS:
                m = (~sub.is_tissue) & (sub.dout >= lo) & (sub.dout < hi)
                cells.append(float(sub[m][ion].median()) / tis_med if m.sum() >= 20 else np.nan)
            rows.append({"ion": ion, "section": s, "tissue_median": tis_med,
                         **{f"{lo}-{hi}": c for (lo, hi), c in zip(BANDS, cells)},
                         "matrix_square_frac": mref / tis_med})
            emit(f"| {s} | " + " | ".join("—" if not np.isfinite(c) else f"{c:.3f}"
                                          for c in cells) +
                 f" | {mref/tis_med:.4f} |")
        emit()

    rdf = pd.DataFrame(rows)

    # ---- decay length -----------------------------------------------------
    emit("## Decay length")
    emit()
    emit("Distance at which the margin signal falls to half the value it has in the")
    emit("first band (0–20 um). Beyond ~40 um this cannot be partial volume.")
    emit()
    emit("| ion | section | 0–20 um | half-decay reaches | verdict |")
    emit("|---|---|---|---|---|")
    for _, r in rdf.iterrows():
        first = r.get("0-20", np.nan)
        if not np.isfinite(first) or first <= 0:
            continue
        half = first / 2
        reach = None
        for lo, hi in BANDS:
            v = r.get(f"{lo}-{hi}", np.nan)
            if np.isfinite(v) and v < half:
                reach = hi
                break
        verdict = ("partial volume only" if reach is not None and reach <= 40 else
                   f"**DELOCALISATION — extends past {reach} um**" if reach else
                   "**still above half at 500 um**")
        emit(f"| {r.ion} | {r.section} | {first:.3f} | "
             f"{reach if reach else '>500'} um | {verdict} |")
    emit()

    emit("## What this means for QC_06")
    emit()
    emit("QC_06 tested delocalisation using the bare-matrix SQUARE 1–1.5 mm away and")
    emit("found no proximity gradient. That result stands for the square, but the square")
    emit("was the wrong place to look. The margin is adjacent to tissue on all sides and")
    emit("is thousands of pixels, so it is far more sensitive. Any decay measured here")
    emit("over hundreds of micrometres is direct evidence that analyte moves during")
    emit("preparation — which is the alternative explanation QC_06 could not exclude for")
    emit("the pinned matrix features at lactate, succinate and taurine.")
    emit()

    rdf.to_csv(out / "data" / "qc07b_margin_profile.csv", index=False)
    p = out / "notes" / "QC_07b_margin_delocalisation.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
