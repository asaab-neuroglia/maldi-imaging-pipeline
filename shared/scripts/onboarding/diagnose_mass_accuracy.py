#!/usr/bin/env python3
"""Measure the m/z offset of ONE acquisition against ITS OWN calibration.

WHY THIS SCRIPT EXISTS
An earlier version of this script hardcoded a different acquisition's
calibration at module level:

    ANCHORS     = [92.92, 154.87, 278.76, 402.66, 526.55]
    TRIAL1_BINS = {...}                 # run_0 per-bin medians
    IMZML       = '.../run_roi.imzML'
    OUTDIR      = '.../2026-07-30_roi01'

Run against any other dataset it reports that dataset's measurements inside
another dataset's frame: wrong anchor list, wrong bin edges, wrong
'<- EXTRAPOLATED' labels, wrong verdict thresholds, and results written into a
different run's directory. On run_3 (RedP recalibrated 2026-07-31T09:55,
anchors 154.87 ... 898.24) it also stopped binning at 600 m/z, so 199 of 600
measured ions -- the entire lipid range the run was acquired for -- were computed
and then silently dropped from the report.

THE RULE: a dataset's calibration comes from that dataset. Nothing here is
inherited, defaulted from another run, or remembered. If this acquisition's
calibration cannot be read, the script FAILS rather than falling back.

WHAT IS AND IS NOT MEASURED
extract_ion_images() takes the MAX-INTENSITY peak inside a symmetric window
around each theoretical m/z. It applies no formula, isotope-pattern, standard or
MS/MS check, so a peak is a CANDIDATE, not an identification -- an unrelated
isobar or matrix peak produces an indistinguishable observation. These are
therefore descriptive offsets of max-intensity candidate peaks, NOT validated
instrument mass accuracy. Metabolites, not pixels, are the units summarised; all
come from one section of one acquisition.

SIGN CONVENTION: offset = observed - theoretical, in ppm. Positive = observed
peak sits ABOVE the theoretical m/z.

WINDOW CENSORING: |offset| can never exceed --wide-ppm, because a peak outside
the window is not returned. Targets close to that edge are censored, not
measured, so the report gives a per-bin edge-band count. A bin whose result
depends on the window is labelled indeterminate rather than reported.

Usage:
  venv/bin/python shared/scripts/onboarding/diagnose_mass_accuracy.py \
      --d-path  /path/to/<acq>.d \
      --imzml   /path/to/<acq>_<region>.imzML \
      --name    <acq>_<region> \
      --outdir  outputs/acquisitions/<date>_<target>
"""
import argparse
import hashlib
import sqlite3
import struct
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT))

from shared.lib.core.imzml_reader import ImzMLDataset          # noqa: E402
from shared.lib.core.ion_image import extract_ion_images       # noqa: E402
from shared.lib.core.mz_utils import build_target_list         # noqa: E402
from shared.lib.core.config_loader import load_metabolite_list  # noqa: E402

CHUNK = 60
MET_XLSX = PROJECT_ROOT / "config" / "metabolite_list_pipeline.xlsx"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_calibration(d_path):
    """Anchors + acquisition m/z range from THIS dataset's analysis.tsf.

    Fails closed. A missing or unreadable calibration is not a reason to fall
    back on another run's anchors -- it is a reason to stop.
    """
    tsf = Path(d_path) / "analysis.tsf"
    if not tsf.exists():
        raise SystemExit(f"no analysis.tsf under {d_path} -- cannot read this "
                         f"dataset's calibration, refusing to inherit one")
    con = sqlite3.connect(f"file:{tsf}?mode=ro", uri=True)
    try:
        cur = con.cursor()
        cur.execute("SELECT KeyName, Value FROM CalibrationInfo "
                    "WHERE KeyName IN ('ReferencePeakMasses','ReferenceMassList',"
                    "'CalibrationDateTime','MzStandardDeviationPPM')")
        cal = dict(cur.fetchall())
        cur.execute("SELECT Key, Value FROM GlobalMetadata "
                    "WHERE Key IN ('MzAcqRangeLower','MzAcqRangeUpper')")
        rng = dict(cur.fetchall())
    finally:
        con.close()

    blob = cal.get("ReferencePeakMasses")
    if not blob:
        raise SystemExit(f"{tsf}: CalibrationInfo has no ReferencePeakMasses -- "
                         f"this acquisition's anchors are unknown, refusing to "
                         f"substitute another run's")
    if isinstance(blob, str):
        blob = blob.encode("latin-1")
    n = len(blob) // 8
    anchors = sorted(struct.unpack(f"<{n}d", blob[:n * 8]))
    if not anchors:
        raise SystemExit(f"{tsf}: ReferencePeakMasses decoded to zero anchors")

    try:
        lo = float(rng["MzAcqRangeLower"]); hi = float(rng["MzAcqRangeUpper"])
    except (KeyError, TypeError, ValueError):
        raise SystemExit(f"{tsf}: MzAcqRangeLower/Upper missing -- cannot bound "
                         f"the analysed range")
    return anchors, (lo, hi), cal, sha256(tsf)


def strata(anchors, mz_lo, mz_hi):
    """Full cover of the ACQUIRED range: below-anchor, each gap, above-anchor."""
    edges = [mz_lo] + [a for a in anchors if mz_lo < a < mz_hi] + [mz_hi]
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        if hi <= anchors[0]:
            tag = "EXTRAPOLATED (below lowest anchor)"
        elif lo >= anchors[-1]:
            tag = "EXTRAPOLATED (above highest anchor)"
        else:
            tag = "bracketed"
        out.append((lo, hi, tag))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--d-path", required=True,
                   help="the .d whose calibration governs this imzML. REQUIRED: "
                        "there is no default, because a default is how one "
                        "dataset's calibration ends up describing another's data.")
    p.add_argument("--imzml", required=True)
    p.add_argument("--name", required=True, help="output is offset_{name}.csv")
    p.add_argument("--outdir", required=True,
                   help="REQUIRED -- a defaulted outdir writes this run's results "
                        "into whichever run the default was written for.")
    p.add_argument("--wide-ppm", type=float, default=40.0)
    p.add_argument("--min-px", type=int, default=500)
    p.add_argument("--edge-frac", type=float, default=0.875,
                   help="a target with |offset| >= edge-frac * wide-ppm is treated "
                        "as window-censored, not measured (default 0.875 = 35/40)")
    a = p.parse_args()

    anchors, (mz_lo, mz_hi), cal, tsf_hash = read_calibration(a.d_path)
    met_hash = sha256(MET_XLSX)

    print("=" * 78)
    print(f"CALIBRATION read from {Path(a.d_path).name}/analysis.tsf")
    print(f"  sha256              {tsf_hash}")
    print(f"  ReferenceMassList   {cal.get('ReferenceMassList','?')}")
    print(f"  CalibrationDateTime {cal.get('CalibrationDateTime','?')}")
    print(f"  MzStandardDevPPM    {cal.get('MzStandardDeviationPPM','?')}")
    print(f"  anchors ({len(anchors)})        "
          + "  ".join(f"{x:.4f}" for x in anchors))
    print(f"  acquired range      {mz_lo:.1f} - {mz_hi:.1f} m/z")
    print(f"  metabolite list     {MET_XLSX.name}  sha256 {met_hash}")
    print("=" * 78)

    ds = ImzMLDataset(a.imzml, ["s1"])
    print(f"grid {ds.width}x{ds.height}, {ds.n_pixels:,} px, "
          f"{ds.n_components} connected component(s)")
    tissue = ds.acquisition_mask

    targets = build_target_list(load_metabolite_list(str(MET_XLSX)))
    mzs = np.array([t["deprot_mz"] for t in targets], dtype=np.float64)
    names = [t.get("name", "?") for t in targets]
    n = len(mzs)
    print(f"{n} [M-H]- targets, wide window +-{a.wide_ppm} ppm, "
          f"min_px={a.min_px}\n")

    rows = []
    for s0 in range(0, n, CHUNK):
        s1 = min(s0 + CHUNK, n)
        imgs, ppm = extract_ion_images(ds, mzs[s0:s1], a.wide_ppm,
                                       progress_interval=0)
        for j in range(s1 - s0):
            pe = ppm[j][tissue]
            pe = pe[np.isfinite(pe)]
            if len(pe) >= a.min_px:
                rows.append((float(mzs[s0 + j]), names[s0 + j],
                             float(np.median(pe)), int(len(pe))))
        del imgs, ppm
        print(f"  ...{s1}/{n}", end="\r")

    if not rows:
        raise SystemExit("\nno metabolite reached the signal-pixel threshold")

    df = pd.DataFrame(rows, columns=["mz", "name", "median_ppm_offset",
                                     "n_signal_px"]).sort_values("mz")
    edge = a.edge_frac * a.wide_ppm
    df["window_censored"] = df.median_ppm_offset.abs() >= edge

    kept = df[~df.window_censored]
    print(f"\n\n{'=' * 78}")
    print(f"targets with >={a.min_px} signal px: {len(df)} of {n}")
    print(f"window-censored (|offset| >= {edge:.1f} ppm): {int(df.window_censored.sum())}"
          f"  -- censored, NOT measured; excluded from the medians below")
    print(f"median offset (observed - theoretical): "
          f"{kept.median_ppm_offset.median():+.2f} ppm   n={len(kept)}")
    print(f"  IQR [{kept.median_ppm_offset.quantile(.25):+.2f}, "
          f"{kept.median_ppm_offset.quantile(.75):+.2f}]")

    print(f"\noffset vs m/z, stratified by THIS acquisition's {len(anchors)} anchors")
    print(f"{'bin':>20} {'n':>5} {'cens':>5} {'median':>8} {'IQR':>18}  note")
    for lo, hi, tag in strata(anchors, mz_lo, mz_hi):
        sub = df[(df.mz >= lo) & (df.mz < hi)]
        k = sub[~sub.window_censored]
        ncen = int(sub.window_censored.sum())
        if len(k) == 0:
            print(f"  [{lo:7.2f},{hi:7.2f}) {len(sub):>5} {ncen:>5} {'--':>8} "
                  f"{'':>18}  {tag}")
            continue
        note = tag
        if ncen and ncen / max(len(sub), 1) >= 0.10:
            note += "  INDETERMINATE (>=10% censored)"
        print(f"  [{lo:7.2f},{hi:7.2f}) {len(sub):>5} {ncen:>5} "
              f"{k.median_ppm_offset.median():>+8.2f} "
              f"[{k.median_ppm_offset.quantile(.25):>+6.2f},"
              f"{k.median_ppm_offset.quantile(.75):>+6.2f}]  {note}")

    if len(kept) > 2:
        corr = np.corrcoef(kept.mz, kept.median_ppm_offset)[0, 1]
        print(f"\ncorrelation(offset, m/z) = {corr:+.3f}  "
              f"(uncensored targets only; no cross-run comparator -- compare only "
              f"against a run binned by ITS OWN anchors)")

    print("\nfraction of uncensored targets whose peak-centre falls inside a window:")
    o = kept.median_ppm_offset.values
    med = float(np.median(o))
    print(f"  {'half-width':>10} | {'symmetric@0':>12} | "
          f"{'recentred@' + format(med, '+.1f'):>16}")
    for half in (5, 7.5, 10, 15, 20):
        print(f"  {'+-' + str(half):>10} | {100 * np.mean(np.abs(o) <= half):>11.0f}% "
              f"| {100 * np.mean(np.abs(o - med) <= half):>15.0f}%")

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    out = outdir / f"offset_{a.name}.csv"
    df.to_csv(out, index=False)
    meta = outdir / f"offset_{a.name}.provenance.txt"
    meta.write_text(
        f"imzml={a.imzml}\nd_path={a.d_path}\n"
        f"analysis_tsf_sha256={tsf_hash}\n"
        f"metabolite_list={MET_XLSX}\nmetabolite_list_sha256={met_hash}\n"
        f"anchors={' '.join(f'{x:.4f}' for x in anchors)}\n"
        f"acq_mz_range={mz_lo}-{mz_hi}\n"
        f"wide_ppm={a.wide_ppm}\nmin_px={a.min_px}\nedge_ppm={edge}\n"
        f"sign_convention=observed_minus_theoretical\n"
        f"peak_selection=max_intensity_in_window_NO_identity_check\n")
    print(f"\nwrote {out}\nwrote {meta}")


if __name__ == "__main__":
    main()
