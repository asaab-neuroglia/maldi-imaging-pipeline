#!/usr/bin/env python3
"""Re-derive which FEATURES are matrix-derived on the SLIDE_A slide.

WHAT THIS REPLACES
`build_feature_matrix.py --compute-matrix-ratio` flags a feature when its MEAN in the
bare-matrix square exceeds 0.5x its MEAN across ALL tissue. On SLIDE_A that flags 59 of 438.
Those flags are not trustworthy, for the same structural reason m/z 254.78 passed as a
matrix marker:

  POOLED ACROSS SECTIONS   a feature contaminated only where matrix is thick is
                           indistinguishable from one contaminated everywhere. Pooling is
                           what hid 254.78's sign flip (A -0.218, D +0.261 -> +0.108).

  LESION BIASES IT BOTH WAYS  a metabolite DEPLETED in the lesion has a lowered tissue
                           mean, so its ratio inflates and it is over-flagged as
                           contaminated when it is only sick tissue. One ELEVATED in the
                           lesion is under-flagged.

  TISSUE INCLUDES THE RIM  the rim IS matrix, so every feature is partly being compared
                           against itself.

  MEANS, NOT MEDIANS       a handful of hot rim pixels can carry a feature over 0.5.

WHAT THIS DOES INSTEAD
  - tissue MEANS computed PER SECTION, on MASK-CLEANED pixels (matrix_flag == False in the
    slide's qc_matrix_proposed_mask.csv; the rule that built it is in the mask's rule.json --
    the >=2-of-3-above-500 rule is SLIDE_A's history, and from 2026-10-25 new masks use the revised
    QC_06 rule: family isotope-group votes, k from a deep-interior target, edge rule), so the rim
    is excluded from the tissue reference
  - a feature is contaminated only if the ratio clears the bar in ALL FOUR sections.
    Consistency is what protects against the lesion: a lesion-depleted metabolite fails
    the bar in C and D, where there is no lesion.

WHY MEANS AND NOT MEDIANS. Medians were the obvious robustness upgrade and they are
WRONG here. Most features sit below 50% coverage, so their median is 0 by construction,
and a ratio of medians is undefined for exactly the sparse features that dominate the
list -- a first pass using them flagged 310 of 435, almost all with square 0.0 AND tissue
0.0 scoring an "infinite" ratio. 0/0 is no information, not infinite contamination.
Means are also the statistic the question actually asks about: contamination is about how
much SIGNAL comes from matrix, which is the project's own coverage-is-not-contribution
lesson (citrate is in 30.3% of matrix pixels at 1.22% of tissue level).

A feature with NO signal in the blank cannot be matrix-derived, whatever its tissue value
does, so a zero square mean is a hard exclusion rather than a division.

The prune is deliberately generous rather than defended feature by feature. Wrongly
dropping a feature costs 0.3% of tissue signal; wrongly KEEPING a contaminated one
injects a spatially structured artefact into every pixel of a joint clustering, and
matrix deposition is structured exactly like anatomy.

NB the contamination is not fixable downstream: measured resolving power is 34-57 ppm
FWHM against a +/-10 ppm window, and matrix-vs-tissue apex separations are 0.05-1.64 ppm,
so the two species merge into one centroid BEFORE extraction.

Run: PYTHONPATH=. venv/bin/python shared/scripts/onboarding/qc_feature_contamination.py
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    SLIDES, acquisitions, results_dir, section_datasets)
sys.path.insert(0, str(PROJECT))

from shared.lib.core.config_loader import load_extraction_config          # noqa: E402
from shared.lib.core.imzml_reader import ImzMLDataset                     # noqa: E402

FM = PROJECT / "shared/outputs/feature_matrices"
OUTDIR = PROJECT / "outputs/qc"
MASK_CSV = OUTDIR / "data" / "qc_matrix_proposed_mask.csv"
# Derived from the slide (dict keys were the SIXTH hardcoded
# section-membership form and passed every earlier guard).
# resolved from --slide in main(); a module-level "SLIDE_A" would silently
# return the wrong sections for any other slide
SECTION_FILE = None
# ELEVENTH form: this was BLANK_DS = "dataset_a2", a hardcoded feature-matrix
# dataset, so an SLIDE_B run went looking for SLIDE_A's blank dataset. Resolved in main()
# from whichever acquisition of the slide actually holds a bare-matrix region.
BLANK_DS = None
TOL_PPM = 10.0


def square_medians(cfg, names, mzs, blank_ds=None):
    """Per-feature MEAN and coverage over the 726 bare-matrix frames, from imzML.

    Reads only the square's spectra rather than extracting whole-slide ion images: 726
    spectra against 438 windows is seconds, and this needs the per-pixel values that the
    feature matrix does not store for the blank.
    """
    from pyimzml.ImzMLParser import ImzMLParser

    path = cfg["datasets"][blank_ds]["imzml_path"]
    ds = ImzMLDataset(str(path), cfg["section_mapping"][blank_ds])
    mask = ds.get_section_mask("matrix")
    rows, cols = np.where(mask)
    wanted = set(zip(cols.tolist(), rows.tolist()))

    lo = mzs * (1 - TOL_PPM * 1e-6)
    hi = mzs * (1 + TOL_PPM * 1e-6)

    p = ImzMLParser(str(path))
    vals = []
    for i, (x, y, _z) in enumerate(p.coordinates):
        if (x - 1, y - 1) not in wanted:
            continue
        mz, it = p.getspectrum(i)
        mz = np.asarray(mz); it = np.asarray(it, dtype=np.float64)
        left = np.searchsorted(mz, lo, side="left")
        right = np.searchsorted(mz, hi, side="right")
        row = np.zeros(len(mzs))
        for k in range(len(mzs)):           # MAX in window, matching the extractor
            if right[k] > left[k]:
                row[k] = it[left[k]:right[k]].max()
        vals.append(row)
    v = np.array(vals)
    print(f"  bare-matrix square: {len(v)} frames x {v.shape[1]} features")
    return v.mean(axis=0), (v > 0).mean(axis=0)


def main():
    # declared before argparse touches them: a `global` statement must precede any use
    # of the name in the function, and OUTDIR appears in a default
    global SECTION_FILE, OUTDIR, MASK_CSV, FEAT_CSV
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--ratio", type=float, default=0.5,
                    help="square/tissue mean ratio bar (pipeline default 0.5)")
    ap.add_argument("--section-file", nargs="+", default=None,
                    help="SECTION=dataset pairs, e.g. A_2=dataset_b1")
    ap.add_argument("--blank-dataset", default=None,
                    help="defaults to the slide's blank-bearing dataset")
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))
    global SECTION_FILE
    SECTION_FILE = section_datasets(a.slide)
    if a.blank_dataset is None:
        _b = [x for x in acquisitions(a.slide)
              if 'Matrix' in x['regions'].values()]
        if not _b:
            raise SystemExit(f'slide {a.slide} has no bare-matrix region')
        a.blank_dataset = _b[0]['dataset']   # per-slide dataset when declared (slide.feature_dataset)
    if a.section_file:
        SECTION_FILE = dict(kv.split("=", 1) for kv in a.section_file)
    OUTDIR = Path(a.outdir)
    MASK_CSV = OUTDIR / "data" / "qc_matrix_proposed_mask.csv"
    S_ALL = tuple(SECTION_FILE)

    cfg = load_extraction_config()
    mask = pd.read_csv(MASK_CSV)
    keep = {s: set(zip(g.col[~g.matrix_flag], g.row[~g.matrix_flag]))
            for s, g in mask.groupby("region") if s != "matrix"}
    blank_ds = a.blank_dataset

    # feature names + per-section mask-cleaned medians
    per_section, names_by_ds = {}, {}
    for ds_name in sorted(set(SECTION_FILE.values())):
        with h5py.File(FM / f"{ds_name}_feature_matrix.h5", "r") as f:
            g = f["features"]
            nm = np.array([x.decode() if isinstance(x, bytes) else str(x)
                           for x in g["names"][:]])
            mz = g["mz"][:]
            names_by_ds[ds_name] = (nm, mz)
            for sec in [k for k in f.keys() if k != "features"]:
                if SECTION_FILE.get(sec) != ds_name:
                    continue
                coords = f[sec]["coordinates"][:]      # (rows, cols)
                inten = f[sec]["intensities"][:]
                ok = np.array([(int(c), int(r)) in keep[sec]
                               for r, c in coords], dtype=bool)
                print(f"  {sec}: {ok.sum():,}/{len(ok):,} pixels kept after the matrix mask")
                per_section[sec] = pd.Series(inten[ok].mean(axis=0), index=nm)

    # the blank, on the union feature list of the two matrices
    nmB, mzB = names_by_ds[a.blank_dataset]
    print("Reading the bare-matrix square...")
    sq_med, sq_cov = square_medians(cfg, nmB, mzB, a.blank_dataset)
    sq = pd.Series(sq_med, index=nmB)
    sqc = pd.Series(sq_cov, index=nmB)

    feats = sorted(set(nmB) & set.intersection(*[set(v.index) for v in per_section.values()]))
    rows = []
    for name in feats:
        sqm = float(sq[name])
        rec = {"feature": name, "square_mean": round(sqm, 1),
               "square_coverage": round(float(sqc[name]), 3)}
        ratios = {}
        for s in S_ALL:
            tm = float(per_section[s][name])
            rec[f"tissue_{s}"] = round(tm, 1)
            # No signal in the blank -> cannot be matrix-derived, whatever tissue does.
            # Signal in the blank and none in tissue -> all of it is matrix.
            if sqm <= 0:
                ratios[s] = 0.0
            elif tm > 0:
                ratios[s] = sqm / tm
            else:
                ratios[s] = np.inf
            rec[f"ratio_{s}"] = round(float(ratios[s]), 3)
        r = np.array([ratios[s] for s in S_ALL], dtype=float)
        rec["ratio_min"] = round(float(np.nanmin(r)), 3)
        rec["ratio_max"] = round(float(np.nanmax(r)), 3)
        # CONSISTENCY is the lesion protection: a lesion-depleted metabolite inflates
        # its ratio only in A, and fails the bar in C and D where there is no lesion.
        rec["contaminated"] = bool(np.all(r > a.ratio))
        rec["inconsistent"] = bool((np.nanmin(r) <= a.ratio) and (np.nanmax(r) > a.ratio))
        rows.append(rec)

    df = pd.DataFrame(rows).sort_values("ratio_min", ascending=False)
    df["no_blank_signal"] = df.square_mean <= 0

    # --- remove the slide's global intensity gradient -----------------------
    # Tissue signal declines monotonically across the plate: A 1.000, B 0.940, C 0.869,
    # D 0.787 measured as the median over all features of (tissue_s / tissue_A). The
    # blank is a constant, so that gradient alone drags every borderline feature's ratio
    # upward from A to D and pushes it across a fixed bar -- 10 of the 11 "inconsistent"
    # features were strictly monotone A<B<C<D, which is a property of the yardstick, not
    # of the features.
    #
    # NB the gradient follows PLATE POSITION, not acquisition order (B ran first, then D,
    # then C), so it is spatial -- matrix thickness or handling -- not time drift.
    S = S_ALL
    tis = df[[f"tissue_{s}" for s in S]].to_numpy()
    usable = (tis > 0).all(axis=1)
    # reference section is the FIRST one, whatever it is called -- "A" is not a
    # universal section name (the 50-900 slide has A_2/B_2/C_2/D_2)
    ref = S[0]
    scale = {s: float(np.median(df.loc[usable, f"tissue_{s}"]
                                / df.loc[usable, f"tissue_{ref}"])) for s in S}
    print("\nglobal section intensity factor (median over "
          f"{int(usable.sum())} features, relative to {ref}):")
    for s in S:
        print(f"    {s}: {scale[s]:.3f}")
    for s in S:
        df[f"adj_{s}"] = (df[f"ratio_{s}"] * scale[s]).round(3)
    adj = df[[f"adj_{s}" for s in S]].to_numpy()

    # Three states, and "borderline" is a real answer rather than a failure to decide:
    # a feature whose adjusted ratio sits ON the bar in every section cannot be
    # classified by any sharp threshold, and saying so beats an arbitrary call.
    df["contaminated"] = (adj > a.ratio).all(axis=1)
    df["clean"] = (adj <= a.ratio).all(axis=1)
    df["borderline"] = ~df.contaminated & ~df.clean
    df["adj_ratio_min"] = adj.min(axis=1).round(3)
    df["adj_ratio_max"] = adj.max(axis=1).round(3)
    df["section_scale"] = str({k: round(v, 3) for k, v in scale.items()})
    df.to_csv(OUTDIR / "data" / "qc_feature_contamination.csv", index=False)

    # what the old pooled flag said, for comparison
    # The old pooled flag is only there for comparison, and only exists where the
    # matrix was built with --compute-matrix-ratio. The 50-900 matrix was not -- which
    # is precisely the gap this screen fills -- so its absence is expected, not an error.
    with h5py.File(FM / f"{a.blank_dataset}_feature_matrix.h5", "r") as f:
        g = f["features"]
        if "is_matrix_contaminated" in g:
            old = pd.Series(g["is_matrix_contaminated"][:],
                            index=[x.decode() if isinstance(x, bytes) else str(x)
                                   for x in g["names"][:]])
            df["old_flag"] = df.feature.map(old).fillna(False).astype(bool)
        else:
            print(f"  (no pooled flag in {a.blank_dataset}: never built with "
                  f"--compute-matrix-ratio, so no comparison is possible)")
            df["old_flag"] = False

    n_new = int(df.contaminated.sum())
    print(f"  after removing the gradient: contaminated {n_new}, "
          f"clean {int(df.clean.sum())}, borderline {int(df.borderline.sum())}")
    n_old = int(df.old_flag.sum())
    both = int((df.contaminated & df.old_flag).sum())
    print(f"\n{'='*70}")
    print(f"  contaminated in ALL FOUR sections (new)     : {n_new}/{len(df)}")
    print(f"  flagged by the pooled mean rule (old)       : {n_old}/{len(df)}")
    print(f"  agreed by both                              : {both}")
    print(f"  old-only (pooling or lesion artefacts)      : {n_old - both}")
    print(f"  new-only (missed by pooling)                : {n_new - both}")
    print(f"  INCONSISTENT across sections (never prune)  : {int(df.inconsistent.sum())}")

    pd.set_option("display.width", 240)
    print("\n=== contaminated in all four sections ===")
    cols_show = ["feature", "square_mean", "square_coverage"] + \
                [f"ratio_{s}" for s in S_ALL] + ["old_flag"]
    print(df[df.contaminated][cols_show].head(30).to_string(index=False))
    print("\n=== flagged by the OLD rule but INCONSISTENT across sections ===")
    print("   (these are what pooling and the lesion produced)")
    print(df[df.old_flag & ~df.contaminated][
        ["feature", "square_mean"] + [f"ratio_{s}" for s in S_ALL]]
        .head(20).to_string(index=False))
    print(f"\nwrote {OUTDIR / 'data' / 'qc_feature_contamination.csv'}")


if __name__ == "__main__":
    main()
