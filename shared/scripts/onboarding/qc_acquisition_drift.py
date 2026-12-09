#!/usr/bin/env python3
"""Did anything drift across an acquisition?

SCOPE: drift is a WITHIN-RUN property -- sections are acquired sequentially inside
ONE .d, so the confound only exists along that run's own clock. Slide SLIDE_A is two
acquisitions with independent time origins, so this is run PER ACQUISITION and the
results are NOT pooled; there is no slide-wide timeline to drift along.
⚠️ The calibration-offset axis needs offset_<acq>_<section>.csv from
diagnose_mass_accuracy.py. Those exist for run_2 only, so that axis is
currently unavailable for run_1 -- an honest gap, not a result.

WHY THIS EXISTS
Sections were acquired sequentially: B first (0-170 min), D next (171-318), C last
(318-478). Any time-dependent instrument change therefore loads unevenly onto the
sections, and would masquerade as a biological B-vs-C difference. That confound is
invisible in the imzML -- it only appears by joining Frames.Time -- so it has to be
measured explicitly before any cross-section claim.

It is a script and not inline analysis on purpose: this project retracted a
replicate-transfer figure whose numbers came from throwaway inline code.

TWO INDEPENDENT AXES

  mass calibration -- from the per-section offset CSVs written by
      diagnose_mass_accuracy_*. Compared PAIRED on the same metabolite in every
      section, which removes metabolite-specific effects that a median-of-medians
      comparison cannot.

  sensitivity -- raw SummedIntensities and NumPeaks per frame, straight from the .d.

A CAVEAT THAT KILLED ONE OF THESE METRICS
"First vs last decile of a section's frames" looks like a clean within-section drift
read, and is not: acquisition proceeds SPATIALLY across the tissue, so the first and
last frames are opposite edges of the section and differ in composition, not in time
alone. It is reported, but only to show it is non-monotonic across sections (one
section rises) and therefore cannot be read as decay.

Usage:
  venv/bin/python shared/scripts/onboarding/qc_acquisition_drift.py \
      --d-path <acquisition.d> --offset-dir outputs/acquisitions/<slide results dir>
"""
import argparse
import csv
import io
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import parse_region_map  # noqa: E402


def frames(d_path):
    out = subprocess.run(
        ["sqlite3", "-csv", "-header", str(Path(d_path) / "analysis.tsf"),
         "SELECT m.RegionNumber r, f.Time/60.0 t_min, f.SummedIntensities tic, "
         "f.NumPeaks np FROM MaldiFrameInfo m JOIN Frames f ON f.Id=m.Frame;"],
        capture_output=True, text=True, check=True).stdout
    return pd.read_csv(io.StringIO(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--d-path", required=True)
    ap.add_argument("--offset-dir", required=True)
    ap.add_argument("--acquisition", required=True,
                    help="key in config/acquisition_regions.yaml for THIS .d. No default: applying one run's region map to another silently mislabels "
                         "every section.")
    ap.add_argument("--map", default=str(PROJECT / "config/acquisition_regions.yaml"))
    ap.add_argument("--region-map", default=None,
                    help="RegionNumber=name pairs (e.g. 1=S1,3=Matrix) when this .d holds more than "
                         "one slide unit (declared region subset in config/slides.yaml); run_qc_stack.py "
                         "passes it. Frames of every other pinned region are dropped before any use.")
    a = ap.parse_args()

    acq = yaml.safe_load(Path(a.map).read_text())["acquisitions"][a.acquisition]
    name = {r["region_number"]: r["name"] for r in acq["regions"]}

    d = frames(a.d_path)
    if a.region_map:
        name, excluded = parse_region_map(a.region_map, name)
        unpinned = sorted(set(d.r.astype(int)) - set(name) - set(excluded))
        if unpinned:
            raise SystemExit(f"RegionNumber(s) {unpinned} in the .d are not pinned for {a.acquisition}")
        d = d[~d.r.astype(int).isin(excluded)].reset_index(drop=True)
        print(f"region subset (--region-map): {name}; frames of R{excluded} dropped (another slide unit)")
    d["name"] = d.r.map(name)
    # Chronological order, which is NOT plate order and NOT region number.
    chrono = (d.groupby("name").t_min.min().sort_values().index.tolist())
    tissue = [n for n in chrono if n != "Matrix"]

    print(f"{a.acquisition}: {len(d):,} frames over {d.t_min.max()/60:.2f} h\n")
    print("SENSITIVITY (raw, pre-normalisation), in acquisition order")
    print(f"  {'sec':<8}{'acquired':<16}{'n':>9}{'med peaks':>11}{'med TIC':>13}{'rel':>7}")
    ref = d[d.name == chrono[0]].tic.median()
    for nm in chrono:
        s = d[d.name == nm]
        print(f"  {nm:<8}{f'{s.t_min.min():.0f}-{s.t_min.max():.0f} min':<16}"
              f"{len(s):>9,}{s.np.median():>11.0f}{s.tic.median():>13,.0f}"
              f"{s.tic.median()/ref:>6.2f}x")

    print("\nWITHIN-SECTION first-vs-last decile  (CONFOUNDED BY ANATOMY -- see docstring)")
    ratios = {}
    for nm in tissue:
        s = d[d.name == nm].sort_values("t_min")
        k = max(1, len(s) // 10)
        r = s.tic.iloc[-k:].median() / s.tic.iloc[:k].median()
        ratios[nm] = r
        print(f"  {nm}: {r:.3f}")
    if max(ratios.values()) > 1.0 and min(ratios.values()) < 1.0:
        print("  -> NON-MONOTONIC (at least one section rises). Not instrument decay;")
        print("     acquisition sweeps across tissue, so this tracks anatomy.")

    print("\nMASS CALIBRATION, PAIRED on metabolites present in every section")
    off = {}
    for nm in tissue:
        # Canonical: offset_<short-run>_<section>.csv, e.g. offset_trial4_B.csv.
        # This used to build a path that did not exist for run_2 and survived only
        # via a fallback that HARDCODED run_2 -- so for any other acquisition it
        # went looking for run_2's file and reported that as the missing one.
        short = a.acquisition.replace("24h_", "")
        p = Path(a.offset_dir) / f"offset_{short}_{nm}.csv"
        if not p.exists():
            print(f"  missing {p.name} -- generate it with:\n"
                  f"    venv/bin/python shared/scripts/onboarding/diagnose_mass_accuracy.py \\\n"
                  f"      --d-path <{a.acquisition}.d> --imzml <{short}.imzML> \\\n"
                  f"      --name {short}_{nm} --outdir {a.offset_dir}")
            return 1
        off[nm] = pd.read_csv(p)[["name", "median_ppm_offset"]].rename(
            columns={"median_ppm_offset": nm})
    m = off[tissue[0]]
    for nm in tissue[1:]:
        m = m.merge(off[nm], on="name")
    m = m.dropna()
    print(f"  {len(m)} metabolites measured in all {len(tissue)} sections")
    for nm in tissue:
        x = off[nm][nm].dropna()
        print(f"    {nm}: median {x.median():+.2f} ppm  "
              f"IQR [{x.quantile(.25):+.2f}, {x.quantile(.75):+.2f}]")
    print("  pairwise, in acquisition order:")
    worst = 0.0
    for i in range(len(tissue)):
        for j in range(i + 1, len(tissue)):
            lo, hi = tissue[i], tissue[j]
            diff = (m[hi] - m[lo])
            worst = max(worst, abs(diff.median()))
            print(f"    {hi} - {lo}: median {diff.median():+.3f} ppm  "
                  f"IQR [{diff.quantile(.25):+.2f}, {diff.quantile(.75):+.2f}]")
    # A run with ONE tissue section has no pairs, so `worst` stays at its initial
    # 0.0 and the old code printed "NO meaningful calibration drift" -- a false
    # all-clear derived from zero comparisons. Absence of a measurement is not
    # absence of drift.
    if len(tissue) < 2:
        print(f"\n  NOT MEASURABLE — {a.acquisition} has {len(tissue)} tissue section(s). "
              f"Within-run calibration drift is a comparison BETWEEN sections acquired "
              f"at different times in the same run; with fewer than two there is nothing "
              f"to compare. This is NOT evidence that calibration was stable.")
        return 0
    print(f"\n  largest paired shift across the whole run: {worst:.3f} ppm")
    print("  " + ("NO meaningful calibration drift (< 0.5 ppm)." if worst < 0.5 else
                  "DRIFT PRESENT -- do not pool sections without correcting."))
    return 0


if __name__ == "__main__":
    sys.exit(main())
