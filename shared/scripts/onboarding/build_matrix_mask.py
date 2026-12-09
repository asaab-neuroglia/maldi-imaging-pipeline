#!/usr/bin/env python3
"""Build a matrix mask table from an acquisition's family-ion pixels.

DEFAULT (2026-10-25): THE REVISED QC_06 RULE
With no rule flags, the mask is built from the family written by qc_matrix_specificity_survey.py
(qc_matrix_family.csv + qc_matrix_family_pixels.parquet), by shared/scripts/onboarding/
matrix_family_test.py: one vote per family ISOTOPE GROUP (a group fires when any member exceeds that
section's deep-interior p99; square pixels against the p99 pooled over the square's run), k = the
smallest vote count whose raw deep-interior flag rate is <= T in every section (--deep-target, default
0.005, set 2026-10-25), then the edge rule. The rule.json sidecar records the family, the
per-section thresholds, k, T, the raw deep rates and the sha256 of the family and pixel tables, and
qc_matrix_mask_report.csv carries the mask metrics plus sensitivity rows (T = 0.1 % and
1 %, per-isotopologue votes). --k, --exclude-mz and --votes are overrides and are recorded as such.
An existing mask is never overwritten: if the file exists and its rule.json names the current family
table and settings, the run is a no-op; otherwise it refuses (write to a new dated results directory).
FLAGs for review (k < 3, fewer than 8 groups, organic positive-defect members) are printed and recorded.

LEGACY FORMS (explicit only; kept so earlier masks stay reproducible)

WHY THIS EXISTS
`qc_matrix_proposed_mask.csv` had NO generator. Four scripts read it, none wrote it, and
it is the table that defines obs.matrix_flag in eight h5ads and fed the joint Leiden. The
rule was exactly reproducible from qc_matrix_family_pixels.csv -- verified 442,977/442,977
pixels on SLIDE_A and 446,661/446,661 on SLIDE_B -- but nothing in the repo did it, so the mask
could not be regenerated, varied, or compared against an alternative.

TWO RULE FORMS, because the two slides need different ones
    ABSOLUTE   one cut for every ion, e.g. --ions 330.8413 236.8139 238.8103 --threshold 500
               Correct when the ions share a quantisation floor. On SLIDE_A they do: deep p99
               441/441/414, family max/median 1.34x.
    PER-ION    a cut per ion, e.g. --rule 330.8420:1500 332.8380:800 236.8132:800
               Correct when they do not. On SLIDE_B deep p99 is 532/539/386 (1.63x), so one
               number cannot serve all three -- 500 is ~3x too low for m/z 330.8420, which
               is the only ion on that slide holding a complete rim out to 2000.

--k is how many ions must fire. k=1 is a UNION: each ion contributes only above its own
verified deep-FP-zero cut, so no member can inject a false positive and they add reach
instead of intersecting it.

Run:
  venv/bin/python shared/scripts/onboarding/build_matrix_mask.py \
      --root outputs/acquisitions/<acq> --rule <mz>:<thr> [<mz>:<thr> ...] --k 1 \
      --out qc_matrix_proposed_mask_<name>.csv
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding import matrix_family_test as MF  # noqa: E402

BLANK_REGION = "matrix"
DEEP_UM = 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--rule", nargs="+", default=None,
                    help="per-ion cuts as MZ:THRESHOLD pairs")
    ap.add_argument("--ions", nargs="+", type=float, default=None,
                    help="absolute form: ions, used with --threshold")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--per-ion-p99", action="store_true",
                    help="VOTE form: every matrix_specific ion is thresholded at ITS OWN "
                         "deep-interior p99, and --k of them must agree. Each ion then "
                         "carries 1%% deep false positives by construction, but requiring "
                         "k to coincide collapses that while the UNION of their coverage "
                         "grows -- which is how the dim-but-clean members (m/z 450.7915, "
                         "278.7935, 248.8466, 181.8391 at square medians 145-404) "
                         "contribute. They cannot carry a mask alone: at any cut that "
                         "empties deep tissue they retain <0.5%% of the bare square.")
    ap.add_argument("--exclude-mz", nargs="+", type=float, default=None,
                    help="drop family members by m/z, e.g. 267.0808 whose +0.081 mass "
                         "defect is organic rather than a halide cluster")
    ap.add_argument("--k", type=int, default=None,
                    help="legacy forms: how many ions must fire (required; 1 is a union). "
                         "Family form: an explicit override of k-from-T, recorded in rule.json")
    ap.add_argument("--deep-target", type=float, default=MF.PROVISIONAL["deep_target"],
                    help="family form: T, the largest raw deep-interior flag rate allowed in any section")
    ap.add_argument("--votes", choices=["group", "isotopologue"], default="group",
                    help="family form: one vote per isotope group (rule) or per isotopologue (sensitivity only)")
    ap.add_argument("--lesion-ref", default=None,
                    help="family form, report only: CSV of lesion-core pixels (section, spatial_x, spatial_y) "
                         "for the lesion-neutrality metric A4. Report, not a requirement (2026-10-25)")
    ap.add_argument("--min-neighbours", type=int, default=0,
                    help="drop flagged pixels with fewer than this many flagged "
                         "8-neighbours. This is a MORPHOLOGICAL PRIOR -- that matrix "
                         "deposits contiguously -- and it is NOT VALIDATED here. "
                         "Sparse genuine matrix would look identical to a chance "
                         "coincidence of k votes, and this rule would remove it. At k=3 "
                         "on the 50-900 slide 98%% of deep-interior flagged pixels are "
                         "singletons; requiring 1 neighbour removes 700 of 760 for 0.27 "
                         "points of edge coverage. ALWAYS write the unpruned mask too "
                         "and check downstream sensitivity to both.")
    ap.add_argument("--no-edge-connected", action="store_true",
                    help="disable the edge rule (2026-10-22): by default a flagged tissue pixel "
                         "stays flagged only if it lies in an 8-connected component of flagged pixels "
                         "that touches the edge of the acquired raster (edge distance <= 2 px). Matrix "
                         "signal inside the tissue is a ventricle or other real opening and is kept, "
                         "because there could be real signal there.")
    ap.add_argument("--out", default="qc_matrix_proposed_mask.csv")
    ap.add_argument("--compare", default=None,
                    help="existing mask CSV to diff against, for regression")
    a = ap.parse_args()

    root = Path(a.root)
    if not (a.per_ion_p99 or a.rule or a.ions):
        return family_mode(a, root)
    if a.k is None:
        raise SystemExit("legacy rule forms need --k")
    px = pd.read_csv(root / "data" / "qc_matrix_family_pixels.csv")

    if a.per_ion_p99:
        spec_df = pd.read_csv(root / "data" / "qc_matrix_specificity.csv")
        fam = spec_df[spec_df.matrix_specific]
        drop = set(round(m, 4) for m in (a.exclude_mz or []))
        keep = [m for m in fam.mz if round(m, 4) not in drop]
        tis = (px.region != BLANK_REGION).to_numpy()
        deep = tis & (px.dist_um > DEEP_UM).to_numpy()
        spec = {float(m): float(np.percentile(px[f"mz_{m:.4f}"].to_numpy()[deep], 99))
                for m in keep}
        if drop:
            print(f"excluded {sorted(drop)}")
    elif a.rule:
        spec = {float(k): float(v) for k, v in (p.split(":") for p in a.rule)}
    elif a.ions and a.threshold is not None:
        spec = {m: a.threshold for m in a.ions}
    else:
        raise SystemExit("give --per-ion-p99, --rule MZ:THR ..., or --ions ... --threshold ...")
    if a.k > len(spec):
        raise SystemExit(f"--k {a.k} exceeds the {len(spec)} ions given")

    counts = np.zeros(len(px), dtype=np.int8)
    for mz, thr in spec.items():
        col = f"mz_{mz:.4f}"
        if col not in px.columns:
            raise SystemExit(f"{col} is not in this acquisition's family table; "
                             f"the rule belongs to a different slide")
        counts += (px[col].to_numpy() > thr).astype(np.int8)
    flag = counts >= a.k

    if a.min_neighbours > 0:
        # Per REGION, never across the plate: sections are separated by bare plate, so a
        # single grid over all of them would let one section's rim count as another's
        # neighbour.
        from scipy import ndimage
        kern = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], np.int8)
        kept = np.zeros(len(px), bool)
        for _, g in px.groupby("region", observed=True):
            idx = g.index.to_numpy()
            sel = flag[idx]
            R = g.row.to_numpy() - g.row.min()
            C = g.col.to_numpy() - g.col.min()
            img = np.zeros((R.max() + 1, C.max() + 1), bool)
            img[R[sel], C[sel]] = True
            nb = ndimage.convolve(img.astype(np.int8), kern, mode="constant")
            kept[idx] = img[R, C] & (nb[R, C] >= a.min_neighbours)
        dropped = int(flag.sum() - kept.sum())
        print(f"isolated-pixel prune: dropped {dropped:,} flagged pixels with "
              f"<{a.min_neighbours} flagged neighbour(s)")
        flag = kept

    candidate = flag.copy()
    if not a.no_edge_connected:
        # Per tissue REGION, on that region's own grid. Components are 8-connected; a component
        # is rim only if one of its pixels is within 2 px of the raster edge (dist_um <= 40).
        from scipy import ndimage
        edge_um = 2 * 20.0
        kept = flag.copy()
        for r, g in px.groupby("region", observed=True):
            if r == BLANK_REGION:
                continue
            idx = g.index.to_numpy()
            R = g.row.to_numpy() - g.row.min()
            C = g.col.to_numpy() - g.col.min()
            img = np.zeros((R.max() + 1, C.max() + 1), bool)
            img[R[flag[idx]], C[flag[idx]]] = True
            lab, _ = ndimage.label(img, structure=np.ones((3, 3), int))
            near_edge = flag[idx] & (g.dist_um.to_numpy() <= edge_um)
            edge_labels = np.unique(lab[R[near_edge], C[near_edge]])
            edge_labels = edge_labels[edge_labels > 0]
            kept[idx] = flag[idx] & np.isin(lab[R, C], edge_labels)
        print(f"edge rule: kept {int(kept.sum()):,} of {int(flag.sum()):,} flagged pixels; "
              f"{int((flag & ~kept).sum()):,} interior candidates returned to tissue")
        flag = kept

    out = pd.DataFrame({"region": px.region, "col": px.col, "row": px.row,
                        "dist_um": px.dist_um,
                        "matrix_n_detected": counts, "matrix_candidate": candidate,
                        "matrix_flag": flag})
    dest = root / "data" / a.out
    out.to_csv(dest, index=False)

    # Sidecar so the EXACT rule travels with the mask. Without it a per-ion rule is not
    # recoverable from the CSV -- the counts are there but not the 27 thresholds that
    # produced them -- and a downstream script would have to be told the rule
    # a second time by hand, which is the duplication that started this whole strand.
    import json
    rule_json = {
        "form": ("per_ion_deep_p99" if a.per_ion_p99
                 else "per_ion_explicit" if a.rule else "absolute"),
        "min_ions_k": a.k,
        "min_neighbours": a.min_neighbours,
        "edge_connected": not a.no_edge_connected,
        "n_ions": len(spec),
        "ion_thresholds": {f"{m:.4f}": round(t, 2) for m, t in sorted(spec.items())},
        "excluded_mz": sorted(round(m, 4) for m in (a.exclude_mz or [])),
        "generator": "shared/scripts/onboarding/build_matrix_mask.py",
    }
    (dest.with_suffix(".rule.json")).write_text(json.dumps(rule_json, indent=2) + "\n")

    blank = (out.region == BLANK_REGION).to_numpy()
    tis = ~blank
    # "deep-interior flagged fraction", NOT "false-positive rate". Deep tissue
    # is not ground truth: it can hold genuine sparse matrix, and the SAME deep pixels
    # define every ion's p99 threshold and then score the result -- so a ~1%-per-ion
    # flagged fraction is there by construction, not measured.
    deep = tis & (out.dist_um > DEEP_UM).to_numpy()
    rule_txt = (f"{len(spec)} ions, each above its OWN deep-interior p99"
                if a.per_ion_p99 else
                " , ".join(f"{m:.4f}>{t:g}" for m, t in spec.items()))
    print(f"{root.name}: >={a.k} of {{ {rule_txt} }}")
    print(f"  bare square    {100 * flag[blank].mean():7.3f}%  of {blank.sum()} px")
    print(f"  deep interior  {100 * flag[deep].mean():7.5f}%  "
          f"({int(flag[deep].sum())} of {int(deep.sum()):,})")
    print(f"  tissue         {100 * flag[tis].mean():7.3f}%")
    print(f"  median depth   {np.median(out.dist_um.to_numpy()[flag & tis]):.0f} um")
    for r, g in out[tis].groupby("region", observed=True):
        print(f"      {r:>5}: {100 * g.matrix_flag.mean():.3f}%")

    if a.compare:
        ref = pd.read_csv(root / "data" / a.compare)
        key = ["region", "col", "row"]
        m = ref.merge(out, on=key, suffixes=("_ref", "_new"))
        if len(m) != len(ref):
            raise SystemExit(f"coordinate join lost rows: {len(m)} vs {len(ref)}")
        same_f = int((m.matrix_flag_ref.to_numpy().astype(bool)
                      == m.matrix_flag_new.to_numpy().astype(bool)).sum())
        same_n = int((m.matrix_n_detected_ref.to_numpy()
                      == m.matrix_n_detected_new.to_numpy()).sum())
        print(f"\n  vs {a.compare}: flag identical {same_f:,}/{len(ref):,} "
              f"({100 * same_f / len(ref):.4f}%) | "
              f"n_detected identical {same_n:,}/{len(ref):,}")
    print(f"\nwrote {dest}")
    return 0


def family_mode(a, root):
    """The revised QC_06 mask (default form)."""
    data = root / "data"
    fam_csv = data / "qc_matrix_family.csv"
    pix = data / "qc_matrix_family_pixels.parquet"
    for f in (fam_csv, pix):
        if not f.exists():
            raise SystemExit(f"{f} is missing: run qc_matrix_specificity_survey.py (revised QC_06) first")
    fam_sha = MF.sha256_file(fam_csv)
    dest = data / a.out
    rule_path = dest.with_suffix(".rule.json")
    settings = {"deep_target": a.deep_target, "votes": a.votes, "k_override": a.k,
                "excluded_mz": sorted(round(m, 4) for m in (a.exclude_mz or []))}
    if dest.exists():
        old = json.loads(rule_path.read_text()) if rule_path.exists() else {}
        if old.get("family_table_sha256") == fam_sha and old.get("settings") == settings:
            print(f"{dest.name} is current (family table {fam_sha[:12]}, same settings); not rebuilt")
            return 0
        raise SystemExit(
            f"REFUSING: {dest} exists and was built from "
            + ("an earlier rule (no family hash)" if "family_table_sha256" not in old
               else "another family table or other settings")
            + ". An existing mask is never overwritten; build the revised mask in a new dated results "
              "directory.")
    fam = pd.read_csv(fam_csv)
    px = pd.read_parquet(pix)
    pt = MF.PixelTable(px, fam.mz)
    mask = MF.build_mask(pt, fam, deep_target=a.deep_target, votes=a.votes, k=a.k, exclude_mz=a.exclude_mz)
    flag, cnt = mask["flag"], mask["counts"]
    out = pd.DataFrame({"region": px.region, "col": px.col, "row": px.row, "dist_um": px.dist_um,
                        "matrix_n_detected": cnt, "matrix_candidate": mask["raw"], "matrix_flag": flag})
    out.to_csv(dest, index=False)

    members = mask["members"]
    grp = fam.grp.to_numpy()
    flags = []
    if mask["k"] < MF.PROVISIONAL["flag_min_k"]:
        flags.append(f"k = {mask['k']} < {MF.PROVISIONAL['flag_min_k']}")
    if mask["n_votes"] < MF.PROVISIONAL["flag_min_groups"]:
        flags.append(f"{mask['n_votes']} vote units < {MF.PROVISIONAL['flag_min_groups']}")
    organic = fam.mz[fam.get("organic_defect_flag", pd.Series(False, index=fam.index)).astype(bool)
                     & fam.family].round(4).tolist()
    if organic:
        flags.append(f"organic positive-defect members for review: {organic}")
    rule_json = {
        "form": "family_group_vote",
        "rule": ("one vote per family isotope group (any member above its section's deep-interior p99; "
                 "square pixels against the p99 pooled over the square's run); k = smallest vote count "
                 "with raw deep-interior flag rate <= T in every section; edge rule"),
        "settings": settings,
        "min_ions_k": mask["k"], "k_from_target": not mask["k_given"],
        "deep_target": a.deep_target, "votes": a.votes, "n_vote_units": mask["n_votes"],
        "edge_connected": True, "edge_um": MF.EDGE_UM, "min_neighbours": 0,
        "n_ions": int(len(members)),
        "family": [{"mz": round(float(fam.mz[i]), 4), "grp": int(grp[i])} for i in members],
        "ion_thresholds": {f"{fam.mz[i]:.4f}": {**{s: round(float(pt.thr[s][i]), 2) for s in pt.secs},
                                                "matrix": round(float(pt.sq_thr[i]), 2)} for i in members},
        "raw_deep_flag_rate": {s: round(v, 6) for s, v in mask["raw_deep_rate"].items()},
        "excluded_mz": mask["excluded_mz"],
        "review_flags": flags,
        "family_table_sha256": fam_sha,
        "pixel_table_sha256": MF.sha256_file(pix),
        "provisional_constants": MF.PROVISIONAL,
        "code": MF.code_version(),
        "generator": "shared/scripts/onboarding/build_matrix_mask.py (family form)",
    }
    MF.write_json(rule_path, rule_json)

    # report: mask metrics for the rule and the sensitivity rows
    ts = MF.tissue_score(pt, fam.control.to_numpy())
    lesion = None
    if a.lesion_ref:
        L = pd.read_csv(a.lesion_ref).rename(columns={"section": "region", "spatial_x": "col", "spatial_y": "row"})
        j = px[["region", "col", "row"]].merge(L[["region", "col", "row"]].assign(les=True),
                                              on=["region", "col", "row"], how="left")
        lesion = j.les.fillna(False).astype(bool).to_numpy()
    reports = []
    variants = [("rule", mask)]
    for label, kw in (("T=0.001", {"deep_target": 0.001}), ("T=0.01", {"deep_target": 0.01}),
                      ("isotopologue_votes", {"votes": "isotopologue"})):
        try:
            variants.append((label, MF.build_mask(pt, fam, exclude_mz=a.exclude_mz,
                                                  **{"deep_target": a.deep_target, **kw})))
        except ValueError as e:
            print(f"sensitivity {label}: {e}")
    for label, mk in variants:
        m = MF.mask_metrics(pt, mk, ts, lesion)
        m.insert(0, "variant", label)
        m.insert(1, "k", mk["k"])
        m.insert(2, "n_vote_units", mk["n_votes"])
        reports.append(m)
    rep = pd.concat(reports, ignore_index=True)
    rep.to_csv(data / "qc_matrix_mask_report.csv", index=False)

    blank = (out.region == BLANK_REGION).to_numpy()
    print(f"{root.name}: family {len(members)} ions in {mask['n_votes']} groups; k = {mask['k']} "
          f"({'from T = ' + str(a.deep_target) if not mask['k_given'] else 'OVERRIDE'})")
    print(f"  bare square flagged {100 * flag[blank].mean():.2f} %; raw deep rate per section "
          f"{ {s: round(100 * v, 3) for s, v in mask['raw_deep_rate'].items()} } %")
    print(rep[rep.variant == "rule"].to_string(index=False))
    for f in flags:
        print(f"FLAG for review: {f}")
    print(f"\nwrote {dest} and {rule_path.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
