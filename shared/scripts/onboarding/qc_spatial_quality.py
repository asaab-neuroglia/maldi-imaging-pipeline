#!/usr/bin/env python3
"""QC 07 — spatial quality: rim effects, and right-vs-left edge asymmetry per section.

TWO QUESTIONS, one of them outstanding since 2026-07-30.

1. RIM EFFECT. Section edges are known to behave differently (drying, matrix pooling,
   ablation at a tissue boundary). Quantified here as signal versus distance from the
   tissue boundary, computed with a distance transform on the acquisition mask — so
   "edge" is a measured geometric quantity, not a bounding-box heuristic.

2. RIGHT-VS-LEFT EDGE ASYMMETRY, PER SECTION. The project log records an unexplained
   right-edge strip in run_1 (= section A): "raw signal 1.9x the section,
   glutamate/glutamine 2.3x but glucose 0.8x -- treat those pixels as excluded from
   statistics until identified."

   THE DISCRIMINATOR: if this is a generic edge effect, the LEFT edge of the same
   section must show it too. If it is right-edge-specific, it is not an edge effect
   and needs a different explanation. The left edge is the control, and it costs
   nothing to look at.

   ⚠️ THE SCREEN RUNS ON EVERY TISSUE SECTION, not only on the section carrying the
   documented anomaly. It used to select `section == "A"` as a literal, which both
   crashed on slides with no section called "A" AND left the section-A finding
   without controls -- B/C/D were never asked the same question. They are now, and
   on SLIDE_A that changes how the section-A result should be read (see the note).

WHAT THIS CANNOT DO (QC plan review)
   Effective spatial resolution and analyte delocalisation are UNAVAILABLE from these
   files. They need an optical or histological reference, or a manufactured sharp
   edge. Edge-spread measured off an ion image is an APPARENT spatial response that
   convolves true resolution with real biological gradients at the tissue boundary,
   and is reported as such or not at all.

Run: venv/bin/python shared/scripts/onboarding/qc_spatial_quality.py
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

# Anomalies that are RECORDED for a specific slide+section. Keyed, not printed
# unconditionally: the 747-px strip is SLIDE_A section A's, and narrating it under
# another slide's heading would describe a feature nobody has observed there.
DOCUMENTED_STRIP = {
    "SLIDE_A": ("A", "The project log records an unexplained right-edge strip of 747 px in "
                  "`run_1` (section A): raw signal 1.9x the section, "
                  "glutamate/glutamine 2.3x but glucose 0.8x. It is plainly visible "
                  "as a bright band in the ion panels."),
}


def grid(sub):
    cx = ((sub.x_um - sub.x_um.min()) / UM).round().astype(int).values
    cy = ((sub.y_um - sub.y_um.min()) / UM).round().astype(int).values
    H, W = cy.max() + 1, cx.max() + 1
    mask = np.zeros((H, W), bool)
    mask[cy, cx] = True
    return cx, cy, mask


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    ap.add_argument("--strip-px", type=int, default=15,
                    help="width in pixels of the edge band examined (15 px = 300 um)")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))
    SECTIONS = tissue_sections(a.slide)
    out = Path(a.outdir)
    d = pd.read_csv(out / "data" / "ion_panel_slide.csv")
    ions = [c for c in d.columns if c not in ("section", "x_um", "y_um")]

    L = []
    def emit(s=""):
        print(s); L.append(s)

    emit(f"# QC 07 — spatial quality: rim effects and edge asymmetry — slide {a.slide}")
    emit()

    # ---- 1. rim effect ---------------------------------------------------
    emit("## 1. Rim effect — signal versus distance from the tissue boundary")
    emit()
    emit("Distance computed with a distance transform on the acquisition mask, so")
    emit("'edge' is measured geometry rather than a bounding-box heuristic.")
    emit()
    # No single ion is the reference (2026-10-22: never NAA; any one ion can differ by
    # genotype or lesion). Each panel ion is normalised to its own deep interior, and the
    # table reports the MEDIAN over panel ions; the per-ion values are in the CSV.
    emit("Per ion, median signal by distance band normalised to that ion's own deep")
    emit("interior (>500 um from any edge); the table gives the median over the panel's")
    emit(f"{len(ions)} ions (no single ion is the reference). Per-ion values: qc07_rim_by_ion.csv.")
    emit()
    emit("| section | 0–100 um | 100–200 | 200–300 | 300–500 | >500 (ref) |")
    emit("|---|---|---|---|---|---|")
    rim_rows, rim_ion_rows = [], []
    bands = [(0, 100), (100, 200), (200, 300), (300, 500)]
    for s in SECTIONS:
        sub = d[d.section == s]
        cx, cy, mask = grid(sub)
        dist = ndimage.distance_transform_edt(mask) * UM
        pxd = dist[cy, cx]
        per_ion = []
        for ion in ions:
            v = sub[ion].values
            ref = np.median(v[pxd > 500]) if (pxd > 500).any() else np.nan
            if not (np.isfinite(ref) and ref > 0):
                continue
            cells = [np.median(v[(pxd >= lo) & (pxd < hi)]) / ref
                     if ((pxd >= lo) & (pxd < hi)).any() else np.nan for lo, hi in bands]
            per_ion.append(cells)
            rim_ion_rows.append({"section": s, "ion": ion, **{f"{lo}-{hi}": c for (lo, hi), c in zip(bands, cells)}})
        cells = list(np.nanmedian(np.array(per_ion), axis=0)) if per_ion else [np.nan] * len(bands)
        rim_rows.append({"section": s, "n_ions": len(per_ion),
                         **{f"{lo}-{hi}": c for (lo, hi), c in zip(bands, cells)}})
        emit(f"| {s} | " + " | ".join(f"{c:.2f}" for c in cells) + " | 1.00 |")
    emit()
    emit("A value below 1 means the rim carries LESS signal than the interior.")
    emit()

    # ---- 2. right-vs-left edge asymmetry, EVERY tissue section -------------
    # This was written as `d[d.section == "A"]` -- one hardcoded section, because it
    # began as an investigation of ONE documented anomaly. That made it crash on any
    # slide without a section called "A", and, worse, it left SLIDE_A's section-A finding
    # with no controls: B/C/D were never asked the same question. Run over every
    # tissue section of the slide, the anomaly becomes a screen with its own controls.
    emit("## 2. Right-vs-left edge asymmetry, every tissue section")
    emit()
    emit(f"Comparing the outermost {a.strip_px} px ({a.strip_px*UM:.0f} um) of the RIGHT")
    emit("edge against the SAME band on the LEFT edge of the SAME section. The left edge")
    emit("is the control: a generic edge effect must appear on both.")
    emit()
    doc = DOCUMENTED_STRIP.get(a.slide)
    if doc:
        emit(f"> **Documented anomaly on this slide — section {doc[0]}.** {doc[1]}")
        emit(">")
        emit("> The other sections below are its controls, which it previously lacked.")
        emit()

    per_section, all_rows = [], []
    for s in tissue_sections(a.slide):
        sub = d[d.section == s]
        if not len(sub):
            emit(f"- **{s}**: no pixels in the panel — SKIPPED")
            continue
        cx, cy, mask = grid(sub)
        # per-row, the extreme occupied columns -> a true tissue edge, not a bbox edge
        right_lim = np.full(mask.shape[0], -1)
        left_lim = np.full(mask.shape[0], 10**6)
        for r in range(mask.shape[0]):
            occ = np.where(mask[r])[0]
            if occ.size:
                right_lim[r], left_lim[r] = occ.max(), occ.min()
        in_right = cx >= (right_lim[cy] - a.strip_px)
        in_left = cx <= (left_lim[cy] + a.strip_px)
        interior = ~in_right & ~in_left
        if not interior.any():
            emit(f"- **{s}**: section is narrower than two {a.strip_px}px bands — SKIPPED")
            continue

        rows = []
        for ion in ions:
            v = sub[ion].values
            vi = np.median(v[interior])
            if vi <= 0:
                continue
            rr = np.median(v[in_right]) / vi
            ll = np.median(v[in_left]) / vi
            rl = rr / ll if ll > 0 else np.nan
            rows.append({"section": s, "ion": ion, "right": rr, "left": ll,
                         "right_over_left": rl})
        sec_df = pd.DataFrame(rows)
        all_rows.append(sec_df)
        n_asym = int(((sec_df.right_over_left > 1.4)
                      | (sec_df.right_over_left < 0.7)).sum()) if len(sec_df) else 0

        # per-row extent, to see whether any excess is a coherent strip or scatter
        # "hot" = a right-band pixel where at least half of the panel ions exceed 1.5x their
        # own interior median; no single ion decides (formerly NAA alone).
        votes, n_vote = np.zeros(len(sub), int), 0
        for ion in ions:
            v = sub[ion].values
            vi_ = np.median(v[interior])
            if vi_ > 0:
                votes += (v > 1.5 * vi_)
                n_vote += 1
        hot = in_right & (votes >= max(1, (n_vote + 1) // 2))
        rows_hit = np.unique(cy[hot])
        per_section.append({
            "section": s, "right_px": int(in_right.sum()),
            "left_px": int(in_left.sum()), "interior_px": int(interior.sum()),
            "n_ions": len(sec_df), "n_right_specific": n_asym,
            "hot_px": int(hot.sum()), "rows_spanned": len(rows_hit),
            "section_rows": int(mask.shape[0])})

    emit("| section | right band | left band | interior | ions right-specific | "
         "hot px (half the ions >1.5x interior) | raster rows spanned |")
    emit("|---|---|---|---|---|---|---|")
    for r in per_section:
        emit(f"| {r['section']} | {r['right_px']:,} | {r['left_px']:,} | "
             f"{r['interior_px']:,} | **{r['n_right_specific']}/{r['n_ions']}** | "
             f"{r['hot_px']:,} | {r['rows_spanned']} of {r['section_rows']} |")
    emit()
    emit("A generic edge effect (drying, matrix pooling, boundary ablation) is SYMMETRIC —")
    emit("it has no way to know left from right — so right/left ~ 1. An ion outside")
    emit("0.7–1.4 is right-specific and therefore NOT explained as an edge effect.")
    emit("Candidates this data cannot distinguish: matrix pooling on one side from spray")
    emit("direction or slide tilt, contact/smearing during handling, a section fold, or")
    emit("genuine anatomy at that margin.")
    emit()
    emit("A coherent band spanning many contiguous raster rows is a physical feature of")
    emit("the specimen or preparation; scattered pixels would indicate noise.")
    emit()

    sdf = pd.concat(all_rows, ignore_index=True) if all_rows else pd.DataFrame(
        columns=["section", "ion", "right", "left", "right_over_left"])

    # Per-ion detail only where there is something to explain, so the note stays
    # readable; the full per-section x per-ion table is always in the CSV.
    flagged = [r["section"] for r in per_section if r["n_right_specific"]]
    for s in flagged:
        emit(f"### {s} — per-ion detail")
        emit()
        emit("| ion | right/interior | left/interior | right/left | verdict |")
        emit("|---|---|---|---|---|")
        for _, r in sdf[sdf.section == s].iterrows():
            v = ("symmetric — edge effect" if 0.7 < r.right_over_left < 1.4
                 else "**RIGHT-SPECIFIC**")
            emit(f"| {r.ion} | {r.right:.2f} | {r.left:.2f} | "
                 f"**{r.right_over_left:.2f}** | {v} |")
        emit()
    if not flagged:
        emit("**No section shows a right-specific ion.** Every edge behaves symmetrically,")
        emit("consistent with a generic edge effect and with no strip on this slide.")
        emit()

    emit("## 3. What this section does NOT establish")
    emit()
    emit("- **Effective spatial resolution and delocalisation are NOT measured.** They")
    emit("  require an optical/histological reference or a manufactured sharp edge.")
    emit("  Edge-spread taken off an ion image convolves true instrument response with")
    emit("  real biological gradients at the tissue margin.")
    emit("- The strip's CAUSE is not identified here, only its symmetry. Identifying it")
    emit("  needs the optical image of the slide. That image EXISTS and is now pinned")
    emit("  (config/acquisition_regions.yaml, 2026-08-06); QC_07c registers all four")
    emit("  sections against it. This section still does not identify the strip's cause,")
    emit("  but the reason is no longer a missing reference.")
    emit()

    sdf.to_csv(out / "data" / "qc07_strip_asymmetry.csv", index=False)
    pd.DataFrame(rim_rows).to_csv(out / "data" / "qc07_rim_profile.csv", index=False)
    pd.DataFrame(rim_ion_rows).to_csv(out / "data" / "qc07_rim_by_ion.csv", index=False)
    p = out / "notes" / "QC_07_spatial_quality.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
