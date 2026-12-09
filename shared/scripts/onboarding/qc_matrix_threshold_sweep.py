#!/usr/bin/env python3
"""Per-ion intensity-threshold sweep for one acquisition's matrix family.

THE QUESTION THIS ANSWERS
An ion is usable as a matrix marker only if some cut separates "bare matrix" from "deep
tissue" with the rim still visible. Three quantities move in opposite directions as the
cut rises, and no single one of them decides:

  SQUARE RETENTION  % of the bare-matrix region still above the cut. Sensitivity to
                    matrix that is matrix by construction. Falls as the cut rises.
  RIM COVERAGE      % of near-edge tissue above the cut. What the mask can actually
                    reach. Falls as the cut rises.
  DEEP FALSE POS    % of deep-interior tissue above the cut. Must reach ~0, and this is
                    the only one that IMPROVES as the cut rises.

WHY PER ION AND NOT JUST FOR THE RULE
On the 70-600 slide the three rule ions have near-identical deep statistics -- detect
2.8/2.8/2.5%, nonzero median 188/188/187, p99 441/441/414. That uniformity is the
evidence for a shared quantisation floor, which is what justifies an ABSOLUTE cut. On
50-900 they are heterogeneous (12.3/6.2/5.4%, median 169/183/146, p99 532/539/386), so
the same justification does not hold and each ion needs its own curve before a common
threshold can be defended.

The headline number is SEPARATION: the ratio of square retention to deep false positives
at a given cut. An ion that keeps the blank while emptying deep tissue has a large one.

Run: PYTHONPATH=. venv/bin/python shared/scripts/onboarding/qc_matrix_threshold_sweep.py \
         --root outputs/acquisitions/<acq>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

BLANK_REGION = "matrix"
DEEP_UM = 1000.0          # same definition as qc_matrix_specificity_survey.py
RIM_UM = 200.0            # matrix floors within ~200 um of the margin on both slides


def main():
    ap = argparse.ArgumentParser()
    # REQUIRED: the two acquisitions have different families and different floors, so a
    # default here would sweep one slide's ions against the other slide's pixels.
    ap.add_argument("--root", required=True,
                    help="acquisition directory, e.g. outputs/acquisitions/<acq>")
    ap.add_argument("--thresholds", nargs="+", type=float,
                    default=[0, 200, 300, 400, 500, 600, 800, 1000, 1500, 2000])
    a = ap.parse_args()

    root = Path(a.root)
    px = pd.read_csv(root / "data" / "qc_matrix_family_pixels.csv")
    spec = pd.read_csv(root / "data" / "qc_matrix_specificity.csv")

    blank = (px.region == BLANK_REGION).to_numpy()
    tissue = ~blank
    deep = tissue & (px.dist_um > DEEP_UM).to_numpy()
    rim = tissue & (px.dist_um <= RIM_UM).to_numpy()
    print(f"{root.name}: {blank.sum()} blank px | {tissue.sum():,} tissue "
          f"({rim.sum():,} rim <= {RIM_UM:.0f} um, {deep.sum():,} deep > {DEEP_UM:.0f} um)")

    ion_cols = [c for c in px.columns if c.startswith("mz_")]
    meta = spec.set_index(spec.mz.round(4))
    fam_csv = root / "data" / "qc_matrix_family.csv"
    if fam_csv.exists():
        # revised QC_06 (2026-10-25): membership comes from the family test; the sweep stays a
        # report of single-ion absolute cuts (the mask itself uses per-section deep p99 and group votes)
        fam = pd.read_csv(fam_csv)
        member = set(fam.mz[fam.family].round(4))
        meta = meta.assign(matrix_specific=[m in member for m in meta.index])

    rows = []
    for c in ion_cols:
        mz = round(float(c[3:]), 4)
        v = px[c].to_numpy()
        m = meta.loc[mz] if mz in meta.index else None
        for t in a.thresholds:
            hot = v > t
            sq = 100 * hot[blank].mean()
            dp = 100 * hot[deep].mean()
            rows.append({
                "mz": mz,
                "threshold": t,
                "square_retained_pct": round(sq, 3),
                "rim_coverage_pct": round(100 * hot[rim].mean(), 3),
                "deep_fp_pct": round(dp, 5),
                "tissue_pct": round(100 * hot[tissue].mean(), 3),
                # separation: sensitivity bought per unit of deep contamination. inf when
                # deep tissue is completely empty, which is the outcome we want.
                "separation": round(sq / dp, 1) if dp > 0 else np.inf,
                "matrix_specific": bool(m.matrix_specific) if m is not None else False,
                "square_median": float(m.square_median) if m is not None else np.nan,
                "mass_defect": float(m.mass_defect) if m is not None else np.nan,
            })
    df = pd.DataFrame(rows)
    out = root / "data" / "qc_matrix_threshold_sweep.csv"
    df.to_csv(out, index=False)

    # --- the operating point: cheapest cut that empties deep tissue -------------------
    print("\n=== per ion: lowest threshold reaching deep FP == 0, and what it costs ===")
    fam = df[df.matrix_specific]
    # An empty family is a RESULT ("no ion on this slide is matrix-specific"), not an
    # error. It used to fall through to pd.DataFrame([]).sort_values("thr_clean") and
    # die with KeyError, which reads like a broken script rather than a finding.
    if not len(fam):
        n_ions = df.mz.nunique()
        print(f"\n*** NO MATRIX-SPECIFIC ION on this slide. {n_ions} candidate ions were "
              f"swept and none is flagged `matrix_specific` in "
              f"{root / 'data' / 'qc_matrix_specificity.csv'}.")
        print("*** There is therefore NO operating point to choose, and no threshold")
        print("*** recommendation can be made for this slide. The full sweep is still")
        print(f"*** written to {out} for inspection.")
        pd.DataFrame(columns=["mz", "thr_clean", "square_at_clean", "rim_at_clean",
                              "sq500"]).to_csv(
            root / "data" / "qc_matrix_threshold_operating_point.csv", index=False)
        return
    recs = []
    for mz, g in fam.groupby("mz"):
        clean = g[g.deep_fp_pct == 0].sort_values("threshold")
        if not len(clean):
            recs.append({"mz": mz, "thr_clean": np.inf, "square_at_clean": 0.0,
                         "rim_at_clean": 0.0, "sq500": float(g[g.threshold == 500]
                                                             .square_retained_pct.iloc[0])})
            continue
        r = clean.iloc[0]
        recs.append({"mz": mz, "thr_clean": r.threshold,
                     "square_at_clean": r.square_retained_pct,
                     "rim_at_clean": r.rim_coverage_pct,
                     "sq500": float(g[g.threshold == 500].square_retained_pct.iloc[0])})
    r = pd.DataFrame(recs).sort_values(["thr_clean", "square_at_clean"],
                                       ascending=[True, False])
    pd.set_option("display.width", 200)
    print(r.to_string(index=False))
    print(f"\nwrote {out}")
    print("thr_clean = lowest swept cut with ZERO deep-interior detections; "
          "square/rim_at_clean = what the blank and the rim retain there; "
          "sq500 = blank retention at the current 500 cut.")


if __name__ == "__main__":
    main()
