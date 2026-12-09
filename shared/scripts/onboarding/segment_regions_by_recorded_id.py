#!/usr/bin/env python3
"""Split a jointly-normalised imzML into one file per NAMED acquisition region.

WHY NOT CONNECTED COMPONENTS
The instrument already recorded which region every frame belongs to, in
MaldiFrameInfo.RegionNumber. Re-deriving that with connected components would be
reconstructing a fact the file already states -- and would silently disagree the
first time two regions touch, or a section fragments. Assignment here is an exact
coordinate lookup against the .d, not a heuristic.

WHY NOT RENORMALISE
The pooled RMS median is a single multiplicative factor computed across ALL inputs.
Subsetting spectra afterwards changes nothing about that factor, so intensities are
copied VERBATIM. Renormalising per region would silently restore exactly the
per-section normalisation the joint conversion existed to remove, and every
matrix/tissue ratio across regions would become meaningless.

NAMES come from config/acquisition_regions.yaml. That file is also the verification:
per-region pixel counts are checked before anything is written, so a mapping that
does not describe this acquisition cannot put the wrong name on a section.

Usage:
  venv/bin/python shared/scripts/onboarding/segment_regions_by_recorded_id.py \
      --imzml <pooled.imzML> --d-path <acquisition.d> --acquisition run_2 \
      --outdir <dir> [--map config/acquisition_regions.yaml]

ONE .d, SEVERAL SLIDE UNITS (2026-11-06). With --slide, only the regions that slide key
declares for this acquisition are written, under the names the key gives them (its own
square as "Matrix"); the sibling unit's spectra are counted against the pinned table and
then skipped, never written. --combined-out writes that key's regions into ONE imzML
(its analysis file for the extraction dataset) instead of one file per region:
  venv/bin/python shared/scripts/onboarding/segment_regions_by_recorded_id.py \
      --imzml <pooled.imzML> --d-path <acquisition.d> --acquisition <acquisition key> \
      --slide <slide key> --outdir <dir> --combined-out <dir>/<name>.imzML
Exit: 0 ok, 2 mapping/verification failure.
"""
import argparse
import csv
import io
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from pyimzml.ImzMLParser import ImzMLParser
from pyimzml.ImzMLWriter import ImzMLWriter

PROJECT = Path(__file__).resolve().parents[3]


def region_lookup(d_path):
    """(x, y) -> RegionNumber, straight from the instrument's own record.

    Uses the sqlite3 CLI.
    """
    out = subprocess.run(
        ["sqlite3", "-csv", "-header", str(Path(d_path) / "analysis.tsf"),
         "SELECT XIndexPos x, YIndexPos y, RegionNumber r FROM MaldiFrameInfo;"],
        capture_output=True, text=True, check=True).stdout
    lut = {}
    for row in csv.DictReader(io.StringIO(out)):
        lut[(int(row["x"]), int(row["y"]))] = int(row["r"])
    return lut


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--imzml", required=True)
    ap.add_argument("--d-path", required=True)
    ap.add_argument("--acquisition", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--map", default=str(PROJECT / "config/acquisition_regions.yaml"))
    ap.add_argument("--slide", default=None,
                    help="write only this slide key's regions of the acquisition (declared region "
                         "subset in config/slides.yaml), under the key's names")
    ap.add_argument("--combined-out", default=None,
                    help="with --slide: write the key's regions into this ONE imzML instead of one "
                         "file per region; refuses to overwrite")
    a = ap.parse_args()
    if a.combined_out and not a.slide:
        print("--combined-out needs --slide", file=sys.stderr)
        return 2

    doc = yaml.safe_load(Path(a.map).read_text())
    acq = (doc.get("acquisitions") or {}).get(a.acquisition)
    if acq is None:
        print(f"no acquisition {a.acquisition!r} in {a.map}", file=sys.stderr)
        return 2
    names = {r["region_number"]: r["name"] for r in acq["regions"]}
    expect = {r["region_number"]: r["n_pixels"] for r in acq["regions"]}
    write_names = dict(names)
    if a.slide:
        sys.path.insert(0, str(PROJECT))
        from shared.scripts.onboarding.slide import acquisitions as slide_acquisitions
        mine = [x for x in slide_acquisitions(a.slide) if x["key"] == a.acquisition]
        if not mine:
            print(f"slide {a.slide!r} does not use acquisition {a.acquisition!r}", file=sys.stderr)
            return 2
        write_names = dict(mine[0]["regions"])         # the key's regions, its square as Matrix
        print(f"slide {a.slide}: writing R{sorted(write_names)} as {list(write_names.values())}; "
              f"R{mine[0]['excluded']} belong to another slide unit and are not written")

    lut = region_lookup(a.d_path)
    print(f"{len(lut):,} frames in the .d across {len(set(lut.values()))} regions")

    p = ImzMLParser(a.imzml)
    n = len(p.coordinates)
    print(f"{n:,} spectra in {Path(a.imzml).name}")

    # Assign first, verify, THEN write. Writing before verification would leave
    # partial mislabelled files behind on failure.
    assign, unknown = [], 0
    counts = {}
    for i, (x, y, _z) in enumerate(p.coordinates):
        r = lut.get((int(x), int(y)))
        assign.append(r)
        if r is None:
            unknown += 1
        else:
            counts[r] = counts.get(r, 0) + 1

    print("\n  region  name      expected   in imzML   delta")
    bad = False
    for rn in sorted(expect):
        got, exp = counts.get(rn, 0), expect[rn]
        d = got - exp
        flag = "" if d == 0 else "   <-- MISMATCH"
        if d != 0:
            bad = True
        print(f"  R{rn:<6} {names[rn]:<9} {exp:>8,}   {got:>8,}   {d:>+6,}{flag}")
    if unknown:
        print(f"  {unknown:,} spectra had coordinates absent from the .d")
        bad = True
    if bad:
        print("\nREFUSING to write. A count mismatch means this mapping does not "
              "describe this acquisition, or spectra were dropped during conversion "
              "(empty spectra are skipped by the converter). Reconcile before "
              "labelling — a wrong name on a section propagates silently.",
              file=sys.stderr)
        return 2

    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    writers, paths = {}, {}
    if a.combined_out:
        one = Path(a.combined_out)
        if one.exists() or one.with_suffix(".ibd").exists():
            print(f"refusing to overwrite {one}", file=sys.stderr)
            return 2
        w1 = ImzMLWriter(str(one), polarity="negative", mode="processed", spec_type="centroid",
                         mz_dtype=np.float64, intensity_dtype=np.float32)
        for rn in write_names:
            paths[rn], writers[rn] = one, w1
    else:
        for rn, nm in write_names.items():
            paths[rn] = outdir / f"{a.acquisition}_{nm}.imzML"
            writers[rn] = ImzMLWriter(str(paths[rn]),
                                      polarity="negative", mode="processed",
                                      spec_type="centroid",
                                      mz_dtype=np.float64, intensity_dtype=np.float32)
    written = 0
    try:
        for i, (x, y, z) in enumerate(p.coordinates):
            if assign[i] not in writers:
                continue                     # another slide unit's region (--slide): not read
            mz, inten = p.getspectrum(i)
            # VERBATIM. No rescaling: the pooled factor already applies.
            writers[assign[i]].addSpectrum(np.asarray(mz, dtype=np.float64),
                                           np.asarray(inten, dtype=np.float32),
                                           (int(x), int(y), int(z)))
            written += 1
            if (i + 1) % 50000 == 0:
                print(f"    [{i+1:,}/{n:,}]")
    finally:
        for w in {id(w): w for w in writers.values()}.values():
            w.close()
    want = sum(expect[rn] for rn in write_names)
    print(f"  {written:,} spectra written (pinned for the written regions: {want:,})")
    if written != want:
        print("written count differs from the pinned table", file=sys.stderr)
        return 2

    print()
    for pth in dict.fromkeys(paths[rn] for rn in sorted(paths)):
        sz = pth.stat().st_size / 1024**2
        ibd = pth.with_suffix(".ibd")
        isz = ibd.stat().st_size / 1024**3 if ibd.exists() else 0
        print(f"  wrote {pth.name:<34} {sz:7.1f} MB imzML + {isz:5.2f} GB ibd")
    return 0


if __name__ == "__main__":
    sys.exit(main())
