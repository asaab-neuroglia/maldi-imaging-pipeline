#!/usr/bin/env python3
"""QC_06 — spectrum-wide search for MATRIX-SPECIFIC signals, and the matrix-family test.

WHY A SECOND, DEEPER PASS
qc_matrix_signal_survey.py took the 30 most INTENSE peaks in the bare-matrix square.
That finds ions that are loud in matrix, which is not the same as ions that are ONLY in
matrix -- the most abundant matrix peaks are often abundant in tissue too, which is
exactly how m/z 254.78 (square 169,753, deep tissue 26,967) got mistaken for a marker
and went on to delete two-thirds of the lesion in section A.

This pass ranks by SPECIFICITY instead, and it needs a second reference to do that:

    bare-matrix square (726 px)          what matrix looks like with no tissue under it
    deep interior tissue (>1000 um)      what tissue looks like with no matrix on it

Both are aggregated into the same constant-ppm bins, so every bin in the spectrum gets
a square/deep-tissue ratio. Candidates are then the most SPECIFIC bins above a noise
floor -- not the loudest.

MEMBERSHIP IS DECIDED BY THE FAMILY TEST (revised rule, 2026-10-25)
The ion set is the calibration's: the blank candidates above, 10 'mixed' bins (square/deep 2-20) and
80 'tissue' bins that serve as negative controls. All are extracted at +-tolerance into one pixel table,
and shared/scripts/onboarding/matrix_family_test.py decides the family (co-detection score B against
the bare-square partners, q90 null over the tissue controls, specificity gate; see that module).
The four axes that used to decide -- specificity (median ratio), rim localisation, matrix load
(matrix_load.py) and coherence with the other candidates -- are still computed and written as
REPORTED columns; they no longer decide membership (their rank statistics are bounded by the
detection rate, calibration 2026-10-23). `matrix_specific` in qc_matrix_specificity.csv is now an
alias of the family decision. No ROI is produced and nothing is deleted.

Outputs, under <outdir>/data/ (default: the slide's results dir):
  qc_matrix_spectrum_ratio.csv        every bin above the floor: square, tissue, ratio
  qc_matrix_family_pixels.parquet     region, run, col, row, dist_um, one column per ion (every pixel)
  qc_matrix_family_ions.csv           the ion list with class (blank / mixed / tissue)
  qc_matrix_family.csv                every ion: groups, detection, spec_px, sq_det, B, nulls, family,
                                      screens (report-only) and the legacy axes
  qc_matrix_ion_thresholds.csv        per ion and section: deep-interior p99 (square: pooled over the
                                      square's run)
  qc_matrix_family_summary.json       counts, nulls, leave-one-control-out, sensitivity rows, hashes
  qc_matrix_specificity.csv           blank candidates, legacy axes, matrix_specific = family
  qc_matrix_family_pixels.csv         wide family-member table for figures and the sweep
  qc_matrix_module_pixels.csv         per pixel: raw count of firing family groups (not deep-clean)
The survey refuses to write into a directory that already holds a mask built from another family.

Run: PYTHONPATH=. venv/bin/python shared/scripts/onboarding/qc_matrix_specificity_survey.py
"""
import argparse
import hashlib
import json
import zlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import spearmanr

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

from shared.lib.core.config_loader import load_extraction_config          # noqa: E402
from shared.lib.core.imzml_reader import ImzMLDataset                     # noqa: E402
from shared.lib.core.ion_image import extract_ion_images                  # noqa: E402
from shared.lib.spatial.build_feature_matrix import extract_section_pixels  # noqa: E402
from shared.scripts.onboarding.matrix_load import score_matrix_load  # noqa: E402
from shared.scripts.onboarding import matrix_family_test as MF  # noqa: E402
from shared.scripts.onboarding.matrix_spectrum_annotate import library  # noqa: E402

# ⚠️ NOTHING acquisition-specific is a module constant any more. Making the flags
# *default* to SLIDE_A's values was not a fix -- `--slide SLIDE_B` then ran a 70-600
# analysis of SLIDE_A's two datasets and wrote it out labelled SLIDE_B. It never raised,
# which is worse than the stages that did: it PASSED for the wrong reason.
# Every one of these now defaults to None and is resolved from --slide after parsing.
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    SLIDES, blank_dataset, datasets, mz_range, results_dir, tissue_sections)
REF_MZ = 254.78
PIXEL_UM = 20.0
MZ_LO, MZ_HI = None, None   # set from the slide in main(); never a default window
BIN_PPM = 5.0
DEEP_UM = 1000.0


def bin_edges():
    n = int(np.log(MZ_HI / MZ_LO) / np.log1p(BIN_PPM * 1e-6))
    e = MZ_LO * (1 + BIN_PPM * 1e-6) ** np.arange(n + 1)
    return e, np.sqrt(e[:-1] * e[1:])


def dist_um(mask):
    return ndimage.distance_transform_edt(mask) * PIXEL_UM


def aggregate(imzml_path, wanted_by_index, edges):
    """Sum centroid spectra for a chosen set of spectrum indices into m/z bins."""
    from pyimzml.ImzMLParser import ImzMLParser
    acc = np.zeros(len(edges) - 1, dtype=np.float64)
    p = ImzMLParser(str(imzml_path))
    n = 0
    for i in wanted_by_index:
        mzs, ints = p.getspectrum(int(i))
        mzs = np.asarray(mzs)
        ints = np.asarray(ints, dtype=np.float64)
        sel = (mzs >= MZ_LO) & (mzs < MZ_HI)
        if sel.any():
            idx = np.searchsorted(edges, mzs[sel], side="right") - 1
            ok = (idx >= 0) & (idx < len(acc))
            np.add.at(acc, idx[ok], ints[sel][ok])
        n += 1
    return acc, n


def spectrum_indices(ds, imzml_path, region, deep_only=False, sample=None, seed=0):
    """imzML spectrum indices belonging to a region, optionally deep-interior only."""
    from pyimzml.ImzMLParser import ImzMLParser
    mask = ds.get_section_mask(region)
    keep = mask
    if deep_only:
        keep = mask & (dist_um(mask) > DEEP_UM)
    rows, cols = np.where(keep)
    wanted = set(zip(cols.tolist(), rows.tolist()))
    p = ImzMLParser(str(imzml_path))
    idx = [i for i, (x, y, _z) in enumerate(p.coordinates) if (x - 1, y - 1) in wanted]
    if sample and len(idx) > sample:
        idx = list(np.random.default_rng(seed).choice(idx, sample, replace=False))
    return idx


QC06_OUTPUTS = ("qc_matrix_specificity.csv", "qc_matrix_family.csv", "qc_matrix_proposed_mask.csv",
                "qc_matrix_module_pixels.csv", "qc_matrix_family_pixels.csv")


def refuse_existing_outputs(data, fam_sha=None):
    """Never overwrite another rule's QC_06 outputs or the family behind an existing mask.

    A directory holding QC_06 outputs is written to only when it already holds THIS family table
    (same sha256) and any mask there was built from it. Called once before the computation (fam_sha
    None: refuses any directory with earlier-rule outputs) and once before writing.
    """
    present = [f for f in QC06_OUTPUTS if (data / f).exists()]
    if not present:
        return
    fam_file = data / "qc_matrix_family.csv"
    have = hashlib.sha256(fam_file.read_bytes()).hexdigest() if fam_file.exists() else None
    rule = data / "qc_matrix_proposed_mask.rule.json"
    mask_sha = (json.loads(rule.read_text()).get("family_table_sha256") if rule.exists() else None)
    mask_ok = not (data / "qc_matrix_proposed_mask.csv").exists() or mask_sha == have
    same = have is not None and (fam_sha is None or fam_sha == have)
    if same and mask_ok:
        return
    raise SystemExit(
        f"REFUSING TO WRITE: {data} already holds QC_06 outputs ({', '.join(present)}) from "
        + ("an earlier rule" if have is None else "a different family table" if not same
           else "a family whose mask was built from another table")
        + ". Write the revised QC_06 into a NEW dated results directory (--outdir, or a new "
          "results_dir in config/slides.yaml); existing results and masks are never overwritten.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--n-candidates", type=int, default=60)
    ap.add_argument("--tissue-sample", type=int, default=2500,
                    help="deep-interior spectra sampled per section for the reference")
    ap.add_argument("--min-square-frac", type=float, default=1e-4,
                    help="bin must hold this fraction of the square's total ion current")
    ap.add_argument("--tolerance-ppm", type=float, default=10.0)
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    ap.add_argument("--datasets", nargs="+", default=None,
                    help="config dataset ids holding the tissue sections "
                         "(defaults to the slide's own datasets)")
    # default resolved AFTER parse_args: it depends on --slide, so it cannot
    # be an argparse default (that is evaluated before the args exist).
    ap.add_argument("--sections", nargs="+", default=None,
                    help="tissue section names, per-section screening is done over these")
    ap.add_argument("--blank-dataset", default=None,
                    help="dataset whose section_mapping contains the bare-matrix square "
                         "(defaults to the slide's own blank-bearing acquisition)")
    ap.add_argument("--mz-lo", type=float, default=None,
                    help="lower m/z bound; defaults to the slide's acquired window")
    ap.add_argument("--mz-hi", type=float, default=None,
                    help="upper m/z bound; defaults to the slide's acquired window")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))
    if a.sections is None:
        a.sections = tissue_sections(a.slide)
    if a.datasets is None:
        a.datasets = datasets(a.slide)
    # The blank is derived, not "the last dataset given". On SLIDE_A that guess happened
    # to land on dataset_a2; it is a coincidence of ordering, not a rule.
    blank_ds = a.blank_dataset or blank_dataset(a.slide)

    # A dataset from another slide would otherwise be measured happily
    # and reported under this slide's name -- the exact failure that made this stage
    # "pass" for SLIDE_B while reading SLIDE_A.
    foreign = sorted(set(a.datasets) - set(datasets(a.slide)))
    if foreign:
        raise SystemExit(f"--datasets {foreign} do not belong to slide {a.slide} "
                         f"(its datasets are {datasets(a.slide)})")
    if blank_ds not in datasets(a.slide):
        raise SystemExit(f"--blank-dataset {blank_ds!r} is not on slide {a.slide}; "
                         f"a blank cannot be borrowed across runs")

    global MZ_HI, MZ_LO
    slide_lo, slide_hi = mz_range(a.slide)
    MZ_LO = a.mz_lo if a.mz_lo else slide_lo
    MZ_HI = a.mz_hi if a.mz_hi else slide_hi
    if (MZ_LO, MZ_HI) != (slide_lo, slide_hi):
        print(f"⚠️ analysing m/z {MZ_LO:g}-{MZ_HI:g} but slide {a.slide} was acquired "
              f"over {slide_lo:g}-{slide_hi:g} -- this is a SUBSET, stated on purpose")
    SECS = tuple(a.sections)
    print(f"slide {a.slide}: datasets={a.datasets}  blank={blank_ds}  "
          f"sections={list(SECS)}  m/z {MZ_LO:g}-{MZ_HI:g}")

    out = Path(a.outdir)
    refuse_existing_outputs(out / "data")      # before any computation
    (out / "data").mkdir(parents=True, exist_ok=True)
    cfg = load_extraction_config()
    edges, centres = bin_edges()

    # --- the two reference spectra -------------------------------------------
    bcd_path = cfg["datasets"][blank_ds]["imzml_path"]
    bcd_map = cfg["section_mapping"][blank_ds]
    ds_bcd = ImzMLDataset(str(bcd_path), bcd_map)

    print("Aggregating the bare-matrix square...")
    sq_idx = spectrum_indices(ds_bcd, bcd_path, "matrix")
    sq_spec, n_sq = aggregate(bcd_path, sq_idx, edges)
    print(f"  {n_sq} bare-matrix frames")

    print(f"Aggregating deep-interior tissue (>{DEEP_UM:.0f} um), "
          f"{a.tissue_sample} px per section...")
    tis_spec = np.zeros_like(sq_spec)
    n_tis = 0
    for ds_name in a.datasets:
        path = cfg["datasets"][ds_name]["imzml_path"]
        dsx = ImzMLDataset(str(path), cfg["section_mapping"][ds_name])
        for sec in dsx.sections:
            if sec == "matrix" or sec not in SECS:
                continue
            idx = spectrum_indices(dsx, path, sec, deep_only=True,
                                   sample=a.tissue_sample, seed=zlib.crc32(sec.encode()))  # hash() is salted per process; crc32 is stable
            s, n = aggregate(path, idx, edges)
            tis_spec += s
            n_tis += n
            print(f"  {sec}: {n} deep frames")

    # Per-frame means make the two references comparable despite different n.
    sq_mean = sq_spec / max(n_sq, 1)
    tis_mean = tis_spec / max(n_tis, 1)

    floor = a.min_square_frac * sq_mean.sum()
    live = sq_mean > floor
    eps = np.nanmax(tis_mean[live]) * 1e-6 if live.any() else 1.0
    ratio = sq_mean / np.maximum(tis_mean, eps)

    spec_df = pd.DataFrame({
        "mz": np.round(centres[live], 4),
        "square_per_frame": np.round(sq_mean[live], 2),
        "deep_tissue_per_frame": np.round(tis_mean[live], 2),
        "ratio": np.round(ratio[live], 2),
        "mass_defect": np.round(centres[live] - np.round(centres[live]), 4),
    }).sort_values("ratio", ascending=False)
    print(f"\n{live.sum():,} bins above the floor")

    # --- candidates: blank, mixed and tissue-control bins (calibration selection) ------
    # The blank candidates are the n most blank-specific bins, 50-ppm de-duplicated, plus
    # m/z 254.78 as a control, as before. The mixed and tissue bins are new (2026-10-25):
    # the family test needs negative controls measured in the same pixel table.
    inorganic = [m for pat in library().values() for m, _ in pat]
    ions = MF.select_ions(sq_mean, tis_mean, centres, n_blank=a.n_candidates, library_mz=inorganic)
    b = np.clip(np.searchsorted(edges, ions.mz.values, side="right") - 1, 0, len(sq_mean) - 1)
    ions["square_per_frame"] = sq_mean[b].round(2)
    ions["deep_per_frame"] = tis_mean[b].round(2)
    ions["ratio"] = (sq_mean[b] / np.maximum(tis_mean[b], eps)).round(3)
    cand = ions.mz[ions.cls == "blank"].to_numpy()
    print(f"{len(ions)} ions: {ions.cls.value_counts().to_dict()} (incl. {REF_MZ} among the blank)")

    # --- extract every ion across the slide, +-tolerance, every acquired pixel --------
    parts = []
    for ds_name in a.datasets:
        path = cfg["datasets"][ds_name]["imzml_path"]
        dsx = ImzMLDataset(str(path), cfg["section_mapping"][ds_name])
        print(f"Extracting {len(ions)} ions from {ds_name}...")
        imgs, _ = extract_ion_images(dsx, ions.mz.values, a.tolerance_ppm, progress_interval=500000)
        for sec in dsx.sections:
            if sec != "matrix" and sec not in SECS:
                continue
            mask = dsx.get_section_mask(sec)
            rows, cols = np.where(mask)
            d = {"run": ds_name, "region": sec, "col": cols, "row": rows,
                 "dist_um": extract_section_pixels(dist_um(mask), mask)}
            for k, mz in enumerate(ions.mz.values):
                d[f"mz_{mz:.4f}"] = extract_section_pixels(imgs[k], mask).astype(np.float32)
            parts.append(pd.DataFrame(d))
    px = pd.concat(parts, ignore_index=True)

    ref_c = f"mz_{cand[np.argmin(np.abs(cand - REF_MZ))]:.4f}"
    tissue = px[px.region != "matrix"].copy()
    square = px[px.region == "matrix"]
    tissue["dist_bin"] = np.minimum((tissue.dist_um // 100).astype(int), 9)
    deep = tissue[tissue.dist_um > DEEP_UM]

    # --- legacy axes, REPORTED ONLY (no longer decide membership) -----------------------
    recs = []
    for mz in cand:
        c = f"mz_{mz:.4f}"
        dm = float(np.median(deep[c]))
        sm = float(np.median(square[c]))
        r_d, _ = spearmanr(tissue[c], tissue.dist_um)
        recs.append({"mz": round(float(mz), 4),
                     "mass_defect": round(float(mz - round(mz)), 4),
                     "square_median": round(sm, 1),
                     "deep_tissue_median": round(dm, 1),
                     "specificity": round(sm / dm, 2) if dm > 0 else np.inf,
                     "rho_distance": round(float(r_d), 3),
                     "detect_rate_deep": round(float((deep[c] > 0).mean()), 3)})
    df = pd.DataFrame(recs)
    cand_cols = [f"mz_{mz:.4f}" for mz in cand]
    ml, ref_cols = score_matrix_load(tissue, cand_cols, pd.Series(df.specificity.values, index=cand_cols), SECS)
    df = df.join(ml.reset_index(drop=True))
    sub = tissue.sample(min(60000, len(tissue)), random_state=42)
    cc = np.corrcoef(sub[cand_cols].rank().to_numpy(), rowvar=False)
    core_mask = (df.specificity > 20) & df.mload_pass
    core_idx = np.where(core_mask.values)[0]
    df["rho_to_core"] = (np.round([np.mean([cc[i, j] for j in core_idx if j != i]) for i in range(len(cand))], 3)
                         if len(core_idx) >= 3 else np.nan)
    base = core_mask & (df.rho_distance < -0.15)
    thr_coh = float(df.loc[base, "rho_to_core"].median()) if base.any() else np.inf
    df["coherence_threshold"] = round(thr_coh, 3)
    df["legacy_axes_pass"] = base & (df.rho_to_core >= thr_coh)

    # --- the family test (decides membership) -------------------------------------------
    pt = MF.PixelTable(px, ions.mz)
    fam, summ = MF.score_family(pt, ions, library=library())
    lo, hi = MF.leave_one_control_out(fam, pt.secs)
    summ["loo_family_size"] = [lo, hi]
    # sensitivity rows: reported, never used to pick a constant (2026-10-25)
    sens = {}
    for label, kw in (("spec_px_min=10", {"spec_min": 10.0}), ("spec_px_min=50", {"spec_min": 50.0}),
                      ("null=max", {"null_quantile": 1.0}),
                      ("strata_uncapped", {"strata_cap": 10 ** 6})):
        f2, s2 = MF.score_family(pt, ions, with_screens=False, **kw)
        sens[label] = {"family_n": s2["family_n"], "family_groups": s2["family_groups"],
                       "added": sorted(set(f2.mz[f2.family].round(4)) - set(fam.mz[fam.family].round(4))),
                       "removed": sorted(set(fam.mz[fam.family].round(4)) - set(f2.mz[f2.family].round(4)))}
    summ["sensitivity"] = sens
    if summ["family_groups"] < MF.PROVISIONAL["flag_min_groups"]:
        print(f"FLAG for review: the family has {summ['family_groups']} isotope groups "
              f"(< {MF.PROVISIONAL['flag_min_groups']})")
    for c in summ["library_group_conflicts"]:
        print(f"library envelope {c['envelope']} spans spacing groups {c['spacing_groups']} "
              f"(reported, not joined): {c['mz']}")

    legacy = df.rename(columns={"specificity": "specificity_median_ratio"})
    fam["mz_key"] = fam.mz.round(4)
    fam = (fam.merge(legacy.assign(mz_key=legacy.mz.round(4)).drop(columns="mz"), on="mz_key", how="left")
           .drop(columns="mz_key").sort_values("mz").reset_index(drop=True))

    # --- write: only into a fresh directory, or one holding exactly this family -----------
    data = out / "data"
    fam_csv = fam.to_csv(index=False).encode()
    fam_sha = hashlib.sha256(fam_csv).hexdigest()
    refuse_existing_outputs(data, fam_sha)
    data.mkdir(parents=True, exist_ok=True)
    spec_df.to_csv(data / "qc_matrix_spectrum_ratio.csv", index=False)
    (data / "qc_matrix_family.csv").write_bytes(fam_csv)
    ions.to_csv(data / "qc_matrix_family_ions.csv", index=False)
    px.to_parquet(data / "qc_matrix_family_pixels.parquet", index=False)
    thr_rows = []
    for _, r in fam.iterrows():
        for s in pt.secs:
            thr_rows.append({"mz": r.mz, "grp": r.grp, "family": r.family, "section": s,
                             "deep_p99_threshold": r[f"deep_p99_{s}"]})
        thr_rows.append({"mz": r.mz, "grp": r.grp, "family": r.family, "section": "matrix",
                         "deep_p99_threshold": r.square_p99_threshold})
    pd.DataFrame(thr_rows).to_csv(data / "qc_matrix_ion_thresholds.csv", index=False)

    # qc_matrix_specificity.csv keeps its readers: blank candidates, legacy axes, and
    # matrix_specific now an ALIAS of the family decision.
    spec_out = legacy.merge(fam[["mz", "family", "grp", "spec_px", "sq_det"]].assign(mz=fam.mz.round(4)),
                            on="mz", how="left")
    spec_out["matrix_specific"] = spec_out.family.fillna(False).astype(bool)
    spec_out.sort_values("specificity_median_ratio", ascending=False).rename(
        columns={"specificity_median_ratio": "specificity"}).to_csv(data / "qc_matrix_specificity.csv", index=False)

    members = np.flatnonzero(fam.family.to_numpy())
    px_out = px[["region", "col", "row", "dist_um", ref_c]].rename(columns={ref_c: "mz254"})
    if len(members):
        cnt, n_votes = MF.vote_counts(pt, members, fam.grp.to_numpy())
        # Raw count of firing family isotope GROUPS, before the edge rule; not deep-clean.
        px_out["matrix_n_detected"] = cnt
        px_out["matrix_n_ions"] = n_votes
        grid = px[["region", "col", "row", "dist_um"]].copy()
        for m in sorted(fam.mz[fam.family]):
            grid[f"mz_{m:.4f}"] = px[f"mz_{m:.4f}"].round(0).astype(np.int32)
        grid[f"REF_mz_{REF_MZ:.4f}"] = px[ref_c].round(0).astype(np.int32)
        grid.to_csv(data / "qc_matrix_family_pixels.csv", index=False)
    else:
        print("\nWARNING: the family is empty; no mask can be built for this slide")
    px_out.to_csv(data / "qc_matrix_module_pixels.csv", index=False)

    summ.update({"slide": a.slide, "mz_range": [MZ_LO, MZ_HI], "datasets": list(a.datasets),
                 "blank_dataset": blank_ds, "square_frames": n_sq, "deep_frames_sampled": n_tis,
                 "tolerance_ppm": a.tolerance_ppm, "provisional_constants": MF.PROVISIONAL,
                 "exclusions_sha256": MF.sha256_file(MF.EXCLUSIONS_YAML),
                 "family_table_sha256": fam_sha,
                 "pixel_table_sha256": MF.sha256_file(data / "qc_matrix_family_pixels.parquet"),
                 "code": MF.code_version()})
    MF.write_json(data / "qc_matrix_family_summary.json", summ)

    pd.set_option("display.width", 250)
    show = ["mz", "cls", "grp", "spec_px", "sq_det"] + [f"B_{s}" for s in pt.secs] + ["family"]
    print("\n=== core candidates ===")
    print(fam.loc[fam.core, show].to_string(index=False))
    print(f"\nfamily: {summ['family_n']} ions in {summ['family_groups']} isotope groups; nulls {summ['nulls']}; "
          f"leave-one-control-out size {lo}-{hi}")
    print("wrote", data / "qc_matrix_family.csv")


if __name__ == "__main__":
    main()
