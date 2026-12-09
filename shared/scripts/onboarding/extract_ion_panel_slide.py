#!/usr/bin/env python3
"""Extract an ion panel across the WHOLE slide -- A, B, C, D and the matrix square.

All five regions came out of one jointly-normalised conversion (pooled median RMS
6927.2671 across 442,977 spectra from run_1.d + run_2.d), so their
intensities are directly comparable. That is the entire reason the pooled conversion
was done: two independently normalised runs each carry their OWN global factor, and
any cross-section ratio then measures the ratio of those factors as much as the
chemistry.

WHAT THIS EMITS
One row per pixel with a composite (x_um, y_um) that places the sections in a tidy
2x2 with the matrix square in the central gutter, plus one column per ion. The
per-section geometry is untouched -- sections are TRANSLATED only, never rescaled,
rotated or resampled, and every section keeps the same um/pixel -- so the arrangement
is a layout choice and not a transformation of the data.

OFFSET IS MEASURED PER REGION, ON THIS RUN. Never inherited in either direction.
Measured on run_2 this is about -1 ppm with correlation(offset, m/z) = +0.06,
i.e. flat, so the correction is near zero -- but it is still measured rather than
assumed, because a stale constant is what once rendered NAA 29% covered.

Output: outputs/acquisitions/<slide results dir>/data/ion_panel_slide.csv           (wide)
        outputs/acquisitions/<slide results dir>/data/ion_panel_slide_coverage.csv
Usage:
  venv/bin/python shared/scripts/onboarding/extract_ion_panel_slide.py
  venv/bin/python shared/scripts/onboarding/extract_ion_panel_slide.py --ions Glucose,NAA
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "shared" / "lib"))

from core.imzml_reader import ImzMLDataset          # noqa: E402
from core.ion_image import extract_ion_images       # noqa: E402

REGION_DIR = Path("data/raw/example_slide/regions")
OUTDIR = PROJECT / "outputs/qc"
MET_XLSX = PROJECT / "config" / "metabolite_list_pipeline.xlsx"

PIXEL_UM = 20.0
TOL_PPM = 10.0
WIDE_PPM = 30.0
MIN_PX = 200
PROTON = 1.007276
CL = 34.969402

# Tissue sections in a 2x2; the matrix square goes in the middle. Order is plate
# order left->right (A, B, then C, D), which is also acquisition order for A and B
# but NOT for C and D -- see config/acquisition_regions.yaml, where R2 = D and
# R3 = C are transposed relative to the plate.
GRID = {"A": (0, 0), "B": (1, 0), "C": (0, 1), "D": (1, 1)}
MATRIX = "Matrix"
GUTTER_PX = 90          # index units; also the room the matrix square sits in

# The classic ischemic signature, as it presented on the reference slide cluster 11 and was
# replicated unsupervised on a different slide: NAA down, GSH down, glucose down with
# glycolytic intermediates up, purine catabolites up, excitatory amino acids up.
# EVERY name here is the exact string in metabolite_list_pipeline.xlsx -- looked up,
# not remembered. An invented name is a KeyError at best and the wrong m/z at worst.
REQUESTED = [
    ("Glucose [M+Cl]-", "Glucose", "Cl"),
    # [M-H]- = 89.024, BELOW the lowest RedP anchor (92.92) i.e. extrapolated mass
    # range -- the exact region that sat -22.43 ppm out on run_0 and rendered
    # blank. This panel is the direct test that the calibration fix rescued it.
    ("Lactate", "Lactate", "H"),
    ("NAA", "N-Acetylaspartic acid", "H"),
    ("Glutamate", "Glutamate / L-Glutamic acid / N-Acetyl-L-serine", "H"),
    ("Xanthine", "Xanthine", "H"),
    ("Glutathione", "Glutathione", "H"),
    # Citrate and isocitrate are POSITIONAL ISOMERS with the same formula (C6H8O7),
    # so this image is their sum and cannot separate them. The list name says so.
    ("Citrate", "Isocitric acid / Citric acid / Citrate / Isocitrate", "H"),
]


def resolve_masses(only=None, extra=None, only_extra=False):
    """Resolve panel labels to m/z. `extra` pulls any ion from the metabolite list
    by substring, so exploring a new ion needs no code edit.

    An ambiguous substring is a HARD ERROR listing the candidates rather than a
    silent first-match: picking the wrong row here yields a plausible image at the
    wrong m/z, which is indistinguishable from a real result.
    """
    df = pd.read_excel(MET_XLSX)
    lut = dict(zip(df["Name"].astype(str), df["mz"].astype(float)))

    requested = [] if only_extra else list(REQUESTED)
    for token in (extra or []):
        # optional "Label=SearchString" — several list names are 40+ chars of isomer
        # notation (e.g. "LysoPE(0:0/22:6(4Z,7Z,10Z,13Z,16Z,19Z))") and would
        # otherwise become the column name and the figure title verbatim.
        label, _, needle = token.partition("=")
        if not needle:
            label, needle = token, token
        hits = [n for n in lut if needle.lower() in n.lower()]
        if not hits:
            raise SystemExit(f"--extra {token!r}: no metabolite matches in {MET_XLSX.name}")
        exact = [n for n in hits if n.lower() == needle.lower()]
        if len(hits) > 1 and not exact:
            raise SystemExit(
                f"--extra {token!r} is ambiguous, {len(hits)} matches — "
                f"use a longer substring or the exact name:\n  " + "\n  ".join(hits))
        name = exact[0] if exact else hits[0]
        if any(r[1] == name for r in requested):
            continue                                  # already in the panel
        requested.append((label, name, "H"))

    out = []
    for label, name, adduct in requested:
        if only and not any(o.lower() in label.lower() for o in only):
            continue
        if name not in lut:
            raise KeyError(f"{name!r} not in {MET_XLSX}")
        neutral = lut[name]
        out.append((label, name, neutral, adduct,
                    neutral + CL if adduct == "Cl" else neutral - PROTON))
    if not out:
        raise SystemExit("no ions selected")
    return out


def extract_region(imzml, targets, tol_ppm, wide_ppm, min_px, label,
                   allow_uncorrected=False):
    """Measure this region's offset, then re-extract at the corrected m/z.

    allow_uncorrected: for a BACKGROUND reference only (the bare-matrix square).
    A region with no signal has no offset to measure, and on a tissue-specific
    panel -- lipids, say -- that absence IS the result. Such a region is then
    extracted at theoretical m/z. It is never given a neighbouring region's
    offset: importing a correction measured somewhere else is how a measurement
    quietly becomes an assumption, which is the failure this panel exists to
    avoid. A tissue section with no measurable offset still hard-fails.
    """
    ds = ImzMLDataset(str(imzml), ["s1"])
    theo = np.array([t[4] for t in targets], dtype=np.float64)
    tissue = ds.acquisition_mask

    _imgs, ppm = extract_ion_images(ds, theo, wide_ppm, progress_interval=0)
    offsets = []
    for j in range(len(targets)):
        pe = ppm[j][tissue]
        pe = pe[np.isfinite(pe)]
        offsets.append(float(np.median(pe)) if len(pe) >= min_px else np.nan)
    del _imgs, ppm
    measured = [o for o in offsets if np.isfinite(o)]
    if not measured:
        if not allow_uncorrected:
            raise SystemExit(f"{label}: no target reached min_px -- cannot set an offset")
        print(f"  {label:<7} {ds.n_pixels:>8,} px   NO target reached min_px "
              f"({min_px}) -> extracted UNCORRECTED at theoretical m/z. On a "
              f"tissue-specific panel this absence is the result.")
        offsets = [0.0] * len(targets)
        fallback = 0.0
    else:
        fallback = float(np.median(measured))
        offsets = [o if np.isfinite(o) else fallback for o in offsets]

    corrected = np.array([t[4] * (1.0 + o / 1e6) for t, o in zip(targets, offsets)])
    images, _ = extract_ion_images(ds, corrected, tolerance_ppm=tol_ppm)
    if measured:
        print(f"  {label:<7} {ds.n_pixels:>8,} px   run offset {fallback:+5.2f} ppm")
    return ds, images, offsets, fallback


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--region-dir", default=str(REGION_DIR))
    ap.add_argument("--outdir", default=str(OUTDIR))
    ap.add_argument("--ions", default=None,
                    help="comma-separated substrings of the panel labels")
    ap.add_argument("--extra", default=None,
                    help="comma-separated metabolite names to ADD to the panel, "
                         "matched against config/metabolite_list_pipeline.xlsx by "
                         "substring. [M-H]-. An ambiguous match is an error.")
    ap.add_argument("--only-extra", action="store_true",
                    help="use ONLY --extra ions, dropping the default panel")
    ap.add_argument("--prefix", default="",
                    help="filename prefix, e.g. 'lipid_' -> lipid_ion_panel_slide.csv. "
                         "Keeps a second panel in the SAME flat directory instead of "
                         "overwriting the first or nesting a subdirectory.")
    ap.add_argument("--tol-ppm", type=float, default=TOL_PPM)
    ap.add_argument("--wide-ppm", type=float, default=WIDE_PPM)
    ap.add_argument("--min-px", type=int, default=MIN_PX)
    ap.add_argument("--pattern", default="slide_{s}.imzML",
                    help="filename pattern for one segmented region, {s} = section "
                         "name. segment_regions_by_recorded_id.py emits "
                         "'<acquisition>_{s}.imzML', e.g. 'run_3_{s}.imzML'.")
    ap.add_argument("--sections", default=None,
                    help="comma-separated tissue section names in 2x2 layout order "
                         "(top-left, bottom-left, top-right, bottom-right). Default "
                         "A,B,C,D. run_3 names them A_2,B_2,C_2,D_2 — DIFFERENT "
                         "sections on the same slide, not a second pass over A-D.")
    ap.add_argument("--acquisition", default=None,
                    help="key in config/acquisition_regions.yaml. Takes section names "
                         "and plate order FROM THE DATA rather than from this file's "
                         "defaults, and sets --pattern to '<acquisition>_{s}.imzML' to "
                         "match segment_regions_by_recorded_id.py. Preferred over "
                         "--sections: a dataset must not inherit another's layout.")
    a = ap.parse_args()

    only  = [s.strip() for s in a.ions.split(",")] if a.ions else None
    extra = [s.strip() for s in a.extra.split(",")] if a.extra else None
    targets = resolve_masses(only, extra, a.only_extra)
    print("masses from " + MET_XLSX.name + ":")
    for label, _n, neutral, adduct, mz in targets:
        sign = f"+{CL:.6f}" if adduct == "Cl" else f"-{PROTON:.6f}"
        print(f"  {label:18s} {neutral:10.6f} {sign} -> {mz:10.6f}")

    rdir = Path(a.region_dir)

    # ---- section names: FROM THE DATASET, never inherited --------------------
    # GRID's *positions* are a layout choice and are reusable; its *keys* are one
    # acquisition's section names and are not. A run whose sections are named
    # differently must supply its own names, or the panel silently renders another
    # acquisition's sections under this one's title.
    pattern = a.pattern
    if a.acquisition:
        import yaml
        ypath = PROJECT / "config" / "acquisition_regions.yaml"
        doc = yaml.safe_load(ypath.read_text())["acquisitions"]
        if a.acquisition not in doc:
            raise SystemExit(f"{a.acquisition!r} not in {ypath.name}; "
                             f"known: {', '.join(doc)}")
        entry = doc[a.acquisition]
        order = entry.get("plate_order_left_to_right")
        if not order:
            raise SystemExit(f"{a.acquisition}: no plate_order_left_to_right in "
                             f"{ypath.name} — cannot place sections without it")
        names = [s for s in order if s != MATRIX]
        if a.pattern == ap.get_default("pattern"):
            pattern = a.acquisition + "_{s}.imzML"
        print(f"sections from {ypath.name} [{a.acquisition}]: "
              f"{', '.join(names)} (plate order)")
    elif a.sections:
        names = [s.strip() for s in a.sections.split(",") if s.strip()]
    else:
        names = list(GRID)

    # One to four tissue sections (most slides have four; one has two). The layout positions
    # are only a plotting offset; every QC stage works per section.
    if not 1 <= len(names) <= len(GRID) or len(set(names)) != len(names):
        raise SystemExit(f"need 1 to {len(GRID)} unique tissue section names, got {names}")
    if "{s}" not in pattern:
        raise SystemExit(f"--pattern must contain '{{s}}', got {pattern!r}")
    # Reuse the 2x2 positions in the given order: TL, BL, TR, BR.
    grid = dict(zip(names, list(GRID.values())[:len(names)]))

    sections = list(grid) + [MATRIX]
    print(f"\nextracting {len(targets)} ions from {len(sections)} regions "
          f"(offset measured per region):")

    got = {}
    for s in sections:
        p = rdir / pattern.format(s=s)
        if not p.exists():
            raise SystemExit(f"missing {p}")
        got[s] = extract_region(p, targets, a.tol_ppm, a.wide_ppm, a.min_px, s,
                                allow_uncorrected=(s == MATRIX))

    # ---- composite layout ---------------------------------------------------
    # TRANSLATION ONLY. Each section keeps its own pixel grid and the same um scale;
    # nothing is rescaled or resampled, so this is presentation, not transformation.
    span = {s: (got[s][0].xs.max() - got[s][0].xs.min() + 1,
                got[s][0].ys.max() - got[s][0].ys.min() + 1) for s in sections}
    cw = max(span[s][0] for s in grid)
    ch = max(span[s][1] for s in grid)
    total_w = 2 * cw + GUTTER_PX
    total_h = 2 * ch + GUTTER_PX

    frames = []
    for s in sections:
        ds, images, offsets, _fb = got[s]
        if s in grid:
            gx, gy = grid[s]
            # centre each section inside its cell so the grid reads evenly
            ox = gx * (cw + GUTTER_PX) + (cw - span[s][0]) / 2
            oy = gy * (ch + GUTTER_PX) + (ch - span[s][1]) / 2
        else:
            ox = (total_w - span[s][0]) / 2      # dead centre, in the gutter cross
            oy = (total_h - span[s][1]) / 2
        x = (ds.xs - ds.xs.min()) + ox
        y = (ds.ys - ds.ys.min()) + oy
        rows, cols = ds.ys - 1, ds.xs - 1        # same indexing as the run_roi script
        d = {"section": s, "x_um": x * PIXEL_UM, "y_um": y * PIXEL_UM}
        for j, (label, *_r) in enumerate(targets):
            d[label] = images[j][rows, cols].astype(np.float64)
        frames.append(pd.DataFrame(d))

    out = pd.concat(frames, ignore_index=True)
    outdir = Path(a.outdir) / "data"
    outdir.mkdir(parents=True, exist_ok=True)
    csv = outdir / f"{a.prefix}ion_panel_slide.csv"
    out.to_csv(csv, index=False)
    print(f"\nwrote {csv}  ({len(out):,} px x {len(targets)} ions)")

    cov = []
    for s in sections:
        sub = out[out.section == s]
        for label, *_r in targets:
            v = sub[label].values
            cov.append({"section": s, "ion": label, "n_px": len(v),
                        "pct_detected": 100.0 * np.mean(v > 0),
                        "median_signal": float(np.median(v[v > 0])) if (v > 0).any() else 0.0})
    cdf = pd.DataFrame(cov)
    ccsv = outdir / f"{a.prefix}ion_panel_slide_coverage.csv"
    cdf.to_csv(ccsv, index=False)
    print(f"wrote {ccsv}\n")
    print(cdf.pivot(index="ion", columns="section", values="pct_detected")
          .round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
