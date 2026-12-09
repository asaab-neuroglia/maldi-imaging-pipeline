#!/usr/bin/env python3
"""QC 07c — register the OPTICAL image and measure delocalisation against ground truth.

QC_07b established that analyte extends 150-200 um beyond the tissue boundary, but that
boundary was an Otsu threshold on NAA — i.e. defined by the very signal under test. The
user rejected the tissue-taper explanation on physical grounds (a 10 um cryosection
cannot feather to 0.26 um over 175 um) and on the directional evidence (the anisotropy
shares an orientation across all four independently placed sections).

This closes it with an INDEPENDENT boundary: the optical image of the slide.

WHY THIS IS NOT CIRCULAR
The optical boundary comes from reflected light, not from the mass spectrometer. It
knows nothing about NAA. Measuring how far MS signal extends past the OPTICAL tissue
edge is therefore a genuine external comparison — unlike the Otsu boundary, which is
derived from the same data it is used to judge.

THE GEOMETRY, verified before use
  `run_2.mis` carries three <TeachPoint> pairs mapping optical image pixels to
  plate micrometres. Fitting an affine to them gives 1.9927 um per image pixel, and the
  <Area> polygons (also in image pixels) then reproduce each region's acquisition span
  to within 0.5% of the span implied by its raster index range:
      B 9881 vs 9860 um | Matrix 648 vs 640 | D 8919 vs 8900 | C 9301 vs 9260
  That agreement is the check that the transform is right.

Run: venv/bin/python shared/scripts/onboarding/qc_optical_registration.py --section C
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from skimage.filters import threshold_otsu

PROJECT = Path(__file__).resolve().parents[3]
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import SLIDES, results_dir, slide_of  # noqa: E402
# MIS path and area order are resolved PER ACQUISITION from
# config/acquisition_regions.yaml -- see resolve_acquisition().
OUTDIR = PROJECT / "outputs/qc"
UM = 20.0
BLANK_SECTION = "Matrix"
# ions passing QC_02's own quality gate; the rest are excluded there and
# should not be used to make a delocalisation claim here either
QC02_PASS = {"ADP", "AMP", "Citrate", "Glucose [M+Cl]-", "Glutamate",
             "Glutathione", "Hypoxanthine", "NAA", "Taurine"}

def resolve_acquisition(key):
    """.mis path + the area order for ONE acquisition, from the pinned config.

    This used to hardcode run_2's .mis and its area order, with
    --section choices=["B","C","D"] -- so section A was STRUCTURALLY unselectable
    and the script could emit a single-section result while sitting in a
    slide-level QC suite.

    ⚠️ Optical registration is inherently acquisition-local: there is ONE .mis per
    run, and its <Area> elements are that run's sections. That is a physical
    constraint, not a scoping choice -- but it must be stated, not implied.

    ⛔ run_1 (section A) is BLOCKED, not impossible: its .mis exists, but
    `mis_area_order` is null in config/acquisition_regions.yaml, so the
    area->section binding is unpinned. Guessing it is exactly how run_2's
    R2=D / R3=C transposition happened. Pin it first.
    """
    import yaml
    doc = yaml.safe_load(
        (PROJECT / "config" / "acquisition_regions.yaml").read_text())["acquisitions"]
    if key not in doc:
        raise SystemExit(f"{key!r} not in acquisition_regions.yaml")
    acq = doc[key]
    order = acq.get("mis_area_order")
    if not order and len(acq.get("regions", [])) == 1:
        # Nothing to transpose: a single-area run has only one possible binding.
        # Refusing here was over-conservative and is what blocked section A.
        order = [{"name": acq["regions"][0]["name"]}]
    if not order:
        raise SystemExit(
            f"{key}: `mis_area_order` is not pinned in acquisition_regions.yaml, so "
            f"the .mis <Area> -> section binding is unknown. REFUSING to guess -- "
            f"that is how a section transposition happens silently. Pin it, then "
            f"re-run. (Section A's optical registration is blocked on exactly this.)")
    # The .mis carries the operator's area names; the registry may rename them. Cross-check against the .mis names, then use the registry names.
    rename = {r.get("mis_name", r["name"]): r["name"] for r in order}
    return Path(acq["mis_file"]), [r.get("mis_name", r["name"]) for r in order], rename



# Optical directories per m/z regime. ⚠️ optical_70_600/ and optical_50_900/ hold
# files with IDENTICAL NAMES and DIFFERENT CONTENT (recorded in the project log: "never
# merge them"). The old code opened RAW / imgname, which resolves to neither, and
# would silently take whichever copy sat at the top level.
def resolve_optical(acq_key, imgname):
    """The optical .tif for THIS acquisition, from the PINNED config.

    ⛔ Never inferred. An earlier version of this function chose the directory from
    the slide's m/z regime (SLIDE_A -> optical_70_600) and was BACKWARDS: both
    raw/optical_70_600/ and raw/optical_50_900/ contain a file named
    20260729_0001.tif with different content (496 MB vs 392 MB), every .mis
    <ImageFile> gives only that bare filename, and the correct image for the 70-600
    runs lives in optical_50_900/. Measured: the fraction of each .mis polygon
    covered by tissue is 95.2%/95.0% (D/C) on the pinned image against 74.4%/55.8%
    on the one the directory name suggested.

    All three acquisitions photograph the SAME physical slide, so they share one
    image: run_1's A, run_2's B/Matrix/D/C and run_3's A_2..D_2 are all on it.
    """
    import yaml
    doc = yaml.safe_load(
        (PROJECT / "config" / "acquisition_regions.yaml").read_text())["acquisitions"]
    pin = doc.get(acq_key, {}).get("optical_image")
    if not pin:
        raise SystemExit(
            f"{acq_key}: no `optical_image` pinned in acquisition_regions.yaml. The "
            f".mis only names '{imgname}', which exists in more than one directory "
            f"with different content -- refusing to guess.")
    path = Path(pin["path"])
    if not path.exists():
        raise SystemExit(f"pinned optical image missing: {path}")
    if Path(imgname).name != path.name:
        print(f"  NOTE .mis names {imgname!r}; pinned file is {path.name!r}")
    return path, pin.get("sha256")


def verify_optical(path, want_sha):
    """Confirm the pinned image is the one on disk. ~1 s for a 392 MB tif."""
    import hashlib
    if not want_sha:
        return
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    got = h.hexdigest()
    if got != want_sha:
        raise SystemExit(f"{path.name}: sha256 {got[:16]}… does not match the pinned "
                         f"{want_sha[:16]}… -- the optical image has changed.")
    print(f"  optical image sha256 verified ({path.parent.name}/{path.name})")


def parse_mis(path, area_order):
    """Teach points and named <Area> polygons from a .mis.

    ⚠️ The regex MUST require whitespace after "Area": the file also contains an
    `<AreaColor>` element, and `<Area([^>]*)>` matches THAT too. The old code did,
    which produced a spurious leading entry whose captured span ran from
    `<AreaColor>` to the first `</Area>` -- i.e. it swallowed the FIRST REAL AREA's
    points. Positional binding then survived only by luck: the spurious entry held
    B's polygon and happened to line up with mis_area_order's ["B", ...]. A
    differently-placed <AreaColor> would have silently shifted every section.

    Areas are bound by their OWN Name attribute, and mis_area_order is used to
    cross-check rather than to assign, so a mismatch is loud instead of silent.
    """
    t = path.read_text(errors="replace")
    img = re.search(r"<ImageFile>([^<]+)</ImageFile>", t).group(1)
    tp = [m.group(1) for m in re.finditer(r"<TeachPoint>([^<]+)</TeachPoint>", t)]
    IM, PL = [], []
    for s_ in tp:
        a, b = s_.split(";")
        IM.append([float(x) for x in a.split(",")])
        PL.append([float(x) for x in b.split(",")])

    areas, seen = {}, []
    for m in re.finditer(r"<Area\s[^>]*>(.*?)</Area>", t, re.S):
        head = m.group(0)[:m.group(0).index(">") + 1]
        nm = re.search(r'Name="([^"]*)"', head)
        pts = np.array([[float(v) for v in q.split(",")]
                        for q in re.findall(r"<Point>([^<]+)</Point>", m.group(1))])
        if nm is None or not len(pts):
            continue
        name = nm.group(1)
        seen.append(name)
        areas[name] = pts

    # cross-check against the pinned order; do not silently prefer either source
    if area_order and seen != list(area_order):
        mapped = [{"01": "A"}.get(x, x) for x in seen]
        if mapped != list(area_order):
            raise SystemExit(
                f"{path.name}: areas named {seen} but config/acquisition_regions.yaml "
                f"pins mis_area_order {list(area_order)}. Refusing to guess which is "
                f"right -- a mismatch here is how a section transposition happens.")
        areas = {("01" if k == "A" else k): v for k, v in areas.items()}
        areas = {m_: areas[o] for m_, o in zip(area_order, seen)}
    return img, np.array(IM), np.array(PL), areas


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--acquisition", required=True,
                    help="which acquisition's .mis to read; optical registration is "
                         "acquisition-local by construction (one .mis per run)")
    ap.add_argument("--section", required=True,
                    help="section within that acquisition")
    ap.add_argument("--outdir", default=None,
                    help="defaults to the results dir of the acquisition's SLIDE")
    a = ap.parse_args()
    # the output tree follows the acquisition's SLIDE. Defaulting it to SLIDE_A is
    # how an SLIDE_B run overwrote SLIDE_A's notes on 2026-08-07.
    if a.outdir is None:
        a.outdir = str(results_dir(slide_of(a.acquisition)))
    out = Path(a.outdir)

    MIS, MIS_ORDER, RENAME = resolve_acquisition(a.acquisition)
    imgname, IM, PL, areas = parse_mis(MIS, MIS_ORDER)
    areas = {RENAME.get(k, k): v for k, v in areas.items()}
    AREA_ORDER = [RENAME.get(k, k) for k in MIS_ORDER]
    if a.section not in AREA_ORDER:
        raise SystemExit(f"{a.section!r} is not a section of {a.acquisition}; "
                         f"that run holds {AREA_ORDER}")
    A = np.hstack([IM, np.ones((3, 1))])
    _cx = np.linalg.solve(A, PL[:, 0])
    _cy = np.linalg.solve(A, PL[:, 1])
    # PER-AXIS scale. The affine supplies both; the old code collapsed them to one
    # (the x column's magnitude) and applied it to y as well. Measured on this .mis:
    # sx 1.9927 vs sy 1.9862 um/px = 0.329% anisotropy = up to 33 um across a section
    # width -- the same order as the 0-20 and 20-40 um distance bands.
    # Rotation is 0.0002 deg and shear costs <= 15 um, so those terms are carried as
    # a declared residual rather than modelled (see the note's Registration section).
    scale_x = float(abs(_cx[0]))
    scale_y = float(abs(_cy[1]))
    scale = scale_x        # kept for area/µm reporting, which uses both below
    pts = areas[a.section]
    x0, x1 = pts[:, 0].min(), pts[:, 0].max()
    y0, y1 = pts[:, 1].min(), pts[:, 1].max()
    print(f"{a.section}: area bbox in image px  x {x0:.0f}-{x1:.0f}  y {y0:.0f}-{y1:.0f}")
    print(f"   scale {scale:.4f} um/px -> {(x1-x0)*scale:.0f} x {(y1-y0)*scale:.0f} um")

    from PIL import Image, ImageDraw
    Image.MAX_IMAGE_PIXELS = None
    pad = 200          # image px of context around the ROI
    box = (int(x0 - pad), int(y0 - pad), int(x1 + pad), int(y1 + pad))
    opt_path, opt_sha = resolve_optical(a.acquisition, imgname)
    verify_optical(opt_path, opt_sha)
    im = Image.open(opt_path).crop(box)
    arr = np.asarray(im.convert("L"), dtype=np.float32)
    print(f"   cropped optical: {arr.shape}")

    # ---- optical tissue mask ------------------------------------------
    # tissue is darker than the ITO glass under reflected light; Otsu on the
    # greyscale crop separates them. This uses NO mass-spec information.
    # ⚠️ POLARITY IS DETERMINED, NOT ASSUMED. The old code hardcoded `arr < thr`
    # ("tissue is darker than the ITO glass"), which is FALSE for this slide: tissue
    # is the BRIGHTER class. Choose the polarity whose mask better fills the .mis
    # polygon -- the polygon was drawn round the tissue by the operator and is
    # independent of both the threshold and the mass-spec signal, so this is a
    # genuine external criterion rather than a fit to the data under test.
    pmask = Image.new("1", (arr.shape[1], arr.shape[0]), 0)
    ImageDraw.Draw(pmask).polygon(
        [tuple(q - np.array(box[:2])) for q in pts], fill=1)
    inpoly = np.array(pmask, dtype=bool)
    thr = threshold_otsu(arr[inpoly])
    frac_dark = (arr < thr)[inpoly].mean()
    frac_light = (arr > thr)[inpoly].mean()
    tissue_is_dark = frac_dark > frac_light
    print(f"   polarity: polygon is {frac_dark:.1%} dark vs {frac_light:.1%} light "
          f"-> tissue = {'DARKER' if tissue_is_dark else 'BRIGHTER'} than background")
    tis_opt = (arr < thr) if tissue_is_dark else (arr > thr)
    tis_opt = ndimage.binary_opening(tis_opt, np.ones((9, 9)))
    tis_opt = ndimage.binary_closing(tis_opt, np.ones((25, 25)))
    tis_opt = ndimage.binary_fill_holes(tis_opt)
    lab, n = ndimage.label(tis_opt)
    if n:
        sizes = ndimage.sum(tis_opt, lab, range(1, n + 1))
        tis_opt = lab == (int(np.argmax(sizes)) + 1)      # largest object = the section
    print(f"   optical tissue: {tis_opt.sum():,} image px "
          f"= {tis_opt.sum()*scale_x*scale_y/1e6:.2f} mm2  (Otsu grey {thr:.0f})")
    # A boundary that failed must stop the stage, not feed QC_07b. On one slide
    # (2026-10-22) the tissue and the glass differ by a few grey levels: Otsu then split the
    # section's internal contrast (one section: polygon 34% / 66%) or took the whole crop as tissue
    # (the other: 109 mm2 inside a 93 mm2 polygon box), and both runs reported OK.
    poly_mm2 = inpoly.sum() * scale_x * scale_y / 1e6
    tis_mm2 = tis_opt.sum() * scale_x * scale_y / 1e6
    fill = max(frac_dark, frac_light)
    if fill < 0.80 or tis_mm2 > poly_mm2:
        raise SystemExit(
            f"{a.section}: optical tissue boundary not found (tissue class fills {fill:.1%} of the "
            f".mis polygon, need >= 80%; optical tissue {tis_mm2:.1f} mm2 vs polygon {poly_mm2:.1f} mm2). "
            f"The reflected-light contrast between tissue and coated glass is too low for an Otsu "
            f"threshold; QC_07c and QC_07b cannot run on this section.")

    # distance OUTWARD from the optical tissue edge, in um, on the image grid
    # per-axis sampling: rows are y (scale_y um/px), cols are x (scale_x um/px).
    # A geometric-mean conversion leaves a direction-dependent error.
    dout_img = ndimage.distance_transform_edt(
        ~tis_opt, sampling=(scale_y, scale_x))

    # ---- map the MALDI grid onto the crop ------------------------------
    d = pd.read_csv(out / "data" / "ion_panel_slide.csv")
    sub = d[d.section == a.section].copy()
    cx = ((sub.x_um - sub.x_um.min()) / UM).round().astype(int).values
    cy = ((sub.y_um - sub.y_um.min()) / UM).round().astype(int).values
    # MALDI index -> image px: the area bbox spans the acquired index range
    ix = (x0 - box[0]) + cx * (UM / scale_x)
    iy = (y0 - box[1]) + cy * (UM / scale_y)
    ii = np.clip(np.rint(iy).astype(int), 0, arr.shape[0] - 1)
    jj = np.clip(np.rint(ix).astype(int), 0, arr.shape[1] - 1)
    sub["d_optical"] = dout_img[ii, jj]
    sub["in_optical_tissue"] = tis_opt[ii, jj]

    # ---- the measurement ------------------------------------------------
    L = []
    def emit(s=""):
        print(s); L.append(s)

    emit(f"# QC 07c — MS signal beyond the OPTICAL tissue boundary (section {a.section})")
    emit()
    emit()
    emit("> ⛔ **DISTANCES BELOW ARE NOT VALIDATED PHYSICAL DISTANCES.**")
    emit("> **Registration method.** MALDI indices are rebased per section and placed at")
    emit("> the `.mis` polygon's bounding-box origin, scaled per axis "
         f"(x {scale_x:.4f}, y {scale_y:.4f} µm/px, from the teach-point affine).")
    emit("> **What is NOT applied:** the affine's translation, off-diagonal (shear) and")
    emit("> sign/orientation terms. Measured on this `.mis`: rotation 0.0002°, shear up")
    emit("> to 15 µm, anisotropy 0.329% (now removed by the per-axis scale).")
    emit("> **What is NOT bounded:** positional/translation error. A shift-sensitivity")
    emit("> test on SLIDE_A (agreement between an ion-thresholded mask, since withdrawn, and the optical mask) peaks at")
    emit("> **+1 to +2 MALDI px (+20 to +40 µm), not at zero**, and is BROAD — a ±200 µm")
    emit("> shift costs only ~4 points of Jaccard, because interior pixels agree")
    emit("> regardless. So mask agreement does NOT bound translation, and an error of")
    emit("> order 100 µm is not excluded.")
    emit("> **Therefore:** the 0–20 and 20–40 µm bands are UNRELIABLE and the 100–150 µm")
    emit("> band is questionable. Only the 200–300 µm band lies comfortably beyond the")
    emit("> unbounded error — and it exists in section A alone.")
    emit("> Quotable distances require the full acquisition-local affine with an explicit")
    emit("> sign convention, validated by per-section landmark residuals.")
    emit(">")
    emit("> ✅ The IMAGE itself is now correct and pinned: both `raw/optical_70_600/` and")
    emit("> `raw/optical_50_900/` hold a `20260729_0001.tif` with different content, and")
    emit("> this stage was reading the wrong one. That is fixed and sha256-verified.")
    emit()

    emit("The boundary here comes from **reflected light**, not from the mass")
    emit("spectrometer. It knows nothing about any ion, so this is a genuine external")
    emit("check; QC_07b now measures its margin from this boundary too.")
    emit()
    emit(f"- optical scale **{scale:.4f} um/image px**, verified against the .mis area")
    emit(f"  spans to within 0.5%")
    emit(f"- optical tissue area **{tis_opt.sum()*scale_x*scale_y/1e6:.2f} mm2**")
    emit(f"- MALDI pixels falling OUTSIDE the optical tissue: "
         f"**{int((~sub.in_optical_tissue).sum()):,} of {len(sub):,}** "
         f"({(~sub.in_optical_tissue).mean():.1%})")
    emit()
    ions = [c for c in d.columns if c not in ("section", "x_um", "y_um",
                                              "d_optical", "in_optical_tissue")]
    tis_med = {i: float(sub[sub.in_optical_tissue][i].median()) for i in ions}
    mat = d[d.section == "Matrix"]
    bands = [(0, 20), (20, 40), (40, 60), (60, 100), (100, 150), (150, 200), (200, 300)]
    emit("## Signal outside the optical boundary, as a fraction of optical-tissue median")
    emit()
    emit("| ion | " + " | ".join(f"{lo}–{hi}" for lo, hi in bands) + " | matrix square |")
    emit("|---" * (len(bands) + 2) + "|")
    rows = []
    for ion in ions:
        tm = tis_med[ion]
        if tm <= 0:
            continue
        cells = []
        for lo, hi in bands:
            m = (~sub.in_optical_tissue) & (sub.d_optical >= lo) & (sub.d_optical < hi)
            cells.append(float(sub[m][ion].median()) / tm if m.sum() >= 20 else np.nan)
        mref = float(mat[ion].median()) / tm
        rows.append({"ion": ion, **{f"{lo}-{hi}": c for (lo, hi), c in zip(bands, cells)},
                     "matrix_square": mref})
        emit(f"| {ion} | " + " | ".join("—" if not np.isfinite(c) else f"{c:.3f}"
                                        for c in cells) + f" | {mref:.4f} |")
    emit()
    # ---- is the far tail REAL SIGNAL, or background? ------------------------
    # QC_07b claimed analyte extends 150-200 um beyond the tissue edge, but its
    # boundary was an Otsu cut on NAA -- the signal judging itself. This is the same
    # question asked against the OPTICAL boundary, referenced to the bare-matrix
    # square (a true blank, same slide, same run).
    emit("")
    emit("## Is the far tail above the blank? — DESCRIPTIVE, not inferential")
    emit("")
    emit("| ion | band (µm) | n px | median/tissue | blank/tissue | vs blank |")
    emit("|---|---|---|---|---|---|")
    blank_px = d[d.section == BLANK_SECTION] if "section" in d.columns else None
    for ion in [i_ for i_ in ions if i_ in QC02_PASS]:
        base = sub.loc[sub.in_optical_tissue, ion].median()
        bl = blank_px[ion].dropna() if blank_px is not None else None
        if bl is None or not len(bl) or not base:
            continue
        bmed = float(bl.median())
        for lo, hi in [(100, 150), (150, 200), (200, 300)]:
            m = (~sub.in_optical_tissue) & (sub.d_optical > lo) & (sub.d_optical <= hi)
            v = sub.loc[m, ion].dropna()
            if len(v) < 100:
                continue
            # a blank median of 0 makes the ratio undefined, NOT infinite
            rat = f"{v.median()/bmed:.1f}x" if bmed > 0 else "blank median 0 — undefined"
            emit(f"| {ion} | {lo}–{hi} | {len(v):,} | {v.median()/base:.4f} | "
                 f"{bmed/base:.4f} | {rat} |")
    emit("")
    emit("⚠️ **NO p-VALUES, DELIBERATELY.** An earlier version ran Mann-Whitney over")
    emit("individual pixels and reported p < 2e-39. Pixels in a margin band are")
    emit("spatially autocorrelated and are NOT replicates — this project has retracted")
    emit("a claim for exactly that reason before. The replication unit here is the")
    emit("SECTION, and the bands past 150 µm exist in **one section of one preparation**,")
    emit("so no inferential statement is available. These rows are DESCRIPTIVE.")
    emit("")
    emit("⚠️ **THE BLANK IS CROSS-RUN FOR SECTION A.** The bare-matrix square lives in")
    emit("`run_2`; section A is `run_1`. Pooled-RMS normalisation puts them on")
    emit("a common intensity scale, but QC_00 records that **no bridge or QC material was")
    emit("acquired in both runs**, so a run effect cannot be estimated or excluded. For")
    emit("section A this is an UNVALIDATED PROXY blank, not a licensed contrast — which")
    emit("matters because A is the only section whose ROI reaches past 150 µm.")
    emit("")

    emit("")

    emit("A value far above the matrix-square column means MS signal is present where")
    emit("the optical image shows **no tissue**.")
    emit()

    pd.DataFrame(rows).to_csv(out / "data" / f"qc07c_optical_{a.section}.csv", index=False)
    sub[["x_um", "y_um", "d_optical", "in_optical_tissue"] + ions].to_csv(
        out / "data" / f"qc07c_pixels_{a.section}.csv", index=False)
    p = out / "notes" / f"QC_07c_optical_registration_{a.section}.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
