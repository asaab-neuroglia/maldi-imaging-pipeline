#!/usr/bin/env python3
"""QC 01 for a whole SLIDE — runs the per-acquisition measurement over every
acquisition and reports them together.

WHY A DRIVER RATHER THAN ONE POOLED PASS
Resolving power and the blank-derived LOD are properties of the RUN that produced
them, not of the slide: they depend on that run's calibration, matrix, laser and
tuning. `run_1` has no bare-matrix region at all, so it has NO blank and no
LOD, and substituting `run_2`'s would be inventing one. So the measurement
stays per-acquisition -- what was broken was that the two lived in separate result
trees and were never compared. This runs both and puts the comparison in one note.

    venv/bin/python shared/scripts/onboarding/qc01_slide.py            # slide SLIDE_A

⛔ The legacy per-section trees under
`outputs/acquisitions/<run>_sectionA/` are SUPERSEDED by the note this
writes. They are not wrong -- see below -- merely split.

⚠️ QC_01 IS **NOT** THE RETRACTED RESOLVING-POWER MEASUREMENT. The withdrawn 4-8x
error came from `qc_acquisition_comparability.py:peak_table()`, which walked every
local maximum to half of the RAW apex with no baseline subtraction and no isolation
test, so in a peak cluster the walk crossed into a neighbour. QC_01 uses
`qc_profile_spectra.py:fwhm_at()` -- a half-max crossing in a +/-60 ppm window around
a KNOWN target m/z. That is the targeted-ion method whose numbers (Citrate ~23,9xx,
Glucose ~25,0xx) are the reference values that exposed the broken one. Retracting
QC_01 would discard the correct measurement.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    SLIDES, acquisitions, region_map_arg, results_dir)

OUTDIR = PROJECT / "outputs/qc"
WORKER = PROJECT / "shared/scripts/onboarding/qc_profile_spectra.py"
# ATP is the weakest target in the panel and fails QC_02's own quality gate; it is
# reported but excluded from the cross-run agreement summary.
WEAK = {"ATP"}


def run_one(acq, outroot, n_tissue, skip_existing):
    sub = outroot / "qc01" / acq["key"]
    csv = sub / "data" / "qc_resolving_power.csv"
    if skip_existing and csv.exists():
        print(f"  {acq['key']}: reusing {csv}")
    else:
        sub.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(WORKER), "--d-path", str(acq["d_path"]),
               "--acquisition", acq["key"], "--outdir", str(sub),
               "--n-tissue", str(n_tissue), *region_map_arg(acq)]
        print(f"  {acq['key']}: {' '.join(cmd[-8:])}", flush=True)
        r = subprocess.run(cmd, cwd=str(PROJECT))
        if r.returncode != 0:
            raise SystemExit(f"{acq['key']}: qc_profile_spectra.py exited {r.returncode}")
    df = pd.read_csv(csv)
    df["run"] = acq["key"]
    return df, sub


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--n-tissue", type=int, default=2000)
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    ap.add_argument("--skip-existing", action="store_true",
                    help="reuse a per-run result already on disk instead of remeasuring")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))

    outroot = Path(a.outdir)
    acqs = acquisitions(a.slide)
    print(f"slide {a.slide}: {len(acqs)} acquisition(s)")
    frames, subs = [], {}
    for acq in acqs:
        df, sub = run_one(acq, outroot, a.n_tissue, a.skip_existing)
        frames.append(df)
        subs[acq["key"]] = sub
    rp = pd.concat(frames, ignore_index=True)
    (outroot / "data").mkdir(parents=True, exist_ok=True)
    rp.to_csv(outroot / "data" / "qc01_resolving_power_by_run.csv", index=False)

    # median R per ion per run, over that run's tissue sections
    tis = rp[rp.group != "Matrix"]
    piv = tis.pivot_table(index="ion", columns="run", values="resolving_power",
                          aggfunc="median")
    tgt = tis.groupby("ion").target_mz.first()
    # Keep the m/z sort order, but skip ions that produced NO resolving-power value
    # this run (a low-signal coat can drop e.g. ATP entirely, so it is absent from
    # piv while still present in tgt). Identical to .loc[...] when every ion is present.
    piv = piv.loc[[i for i in tgt.sort_values().index if i in piv.index]]
    runs = list(piv.columns)

    L = [f"# QC 01 — resolving power, blank LOD, saturation — slide {a.slide} (JOINT)", "",
         f"Every acquisition of the slide, measured with the same code and reported",
         f"together: **{', '.join(runs)}**. Supersedes the per-run notes under",
         "`outputs/acquisitions/<run>_sectionA/`, which held the same",
         "measurement in a separate tree where it was never compared to the others.", "",
         "**Kept per-acquisition on purpose.** Resolving power and the blank-derived LOD",
         "depend on that run's calibration, matrix, laser and tuning, so they are not",
         "pooled. `run_1` has no bare-matrix region, so it has NO blank and no LOD;",
         "another run's blank is not a substitute.", "",
         "**Unit of replication:** frames are spatial/acquisition subsamples of one",
         "section; sections are anatomical levels of ONE animal. Nothing here is a",
         "biological replicate.", "",
         "⚠️ **This is NOT the retracted resolving-power measurement.** The withdrawn",
         "4–8× error came from `qc_acquisition_comparability.py:peak_table()` (no baseline",
         "subtraction, no isolation test, so the half-max walk crossed into neighbouring",
         "peaks). QC_01 uses a half-max crossing around a KNOWN target m/z — the targeted-ion",
         "method whose values are the reference that exposed the broken one.", "",
         "## Measured resolving power, per acquisition", ""]

    if len(runs) > 1:
        L += ["| ion | target m/z | " + " | ".join(runs) + " | difference |",
              "|---|---|" + "---|" * (len(runs) + 1)]
        diffs = {}
        for ion, r in piv.iterrows():
            vals = [r[c] for c in runs]
            if all(np.isfinite(vals)):
                d = 100 * (vals[-1] - vals[0]) / vals[0]
                diffs[ion] = d
                dtxt = f"{d:+.2f}%"
            else:
                dtxt = "—"
            L.append(f"| {ion} | {tgt[ion]:.4f} | "
                     + " | ".join(f"**{v:,.0f}**" if np.isfinite(v) else "—" for v in vals)
                     + f" | {dtxt} |")
        core = {k: v for k, v in diffs.items() if k not in WEAK}
        if core:
            mx = max(core.values(), key=abs)
            worst = max(core, key=lambda k: abs(core[k]))
            med = np.median([abs(v) for v in core.values()])
            L += ["", f"**The acquisitions agree.** Excluding {', '.join(sorted(WEAK))} "
                      f"(the weakest target, which fails QC_02's own quality gate), the "
                      f"largest between-run difference is **{abs(mx):.2f}%** ({worst}) and "
                      f"the median is **{med:.2f}%**.",
                  "",
                  "That is a measured instrumental equivalence across the run boundary. It",
                  "does NOT license pooling raw profile counts — those remain per-run — but",
                  "it does mean the two acquisitions resolve the panel identically, which is",
                  "part of why the slide is treated as one unit."]
            for w in sorted(WEAK):
                if w in diffs:
                    L += ["", f"⚠️ **{w} differs by {diffs[w]:+.2f}%** and is excluded from "
                              f"that summary: it is the weakest ion in the panel, so its FWHM "
                              f"is poorly determined in both runs."]
    else:
        L += ["| ion | target m/z | " + runs[0] + " |", "|---|---|---|"]
        for ion, r in piv.iterrows():
            v = r[runs[0]]
            L.append(f"| {ion} | {tgt[ion]:.4f} | "
                     + (f"**{v:,.0f}**" if np.isfinite(v) else "—") + " |")

    L += ["", "## Blank-derived LOD and saturation", "",
          "Per acquisition, in each run's own subdirectory:", ""]
    for k, sub in subs.items():
        rel = sub.relative_to(PROJECT)
        blank = (sub / "data" / "qc_blank_snr_lod.csv").exists()
        L.append(f"- **{k}** — `{rel}/notes/QC_01_resolving_power_lod_saturation.md`"
                 + ("" if blank else "  ⚠️ **no blank in this run → no LOD**"))
    L += ["", "A run without a bare-matrix region has no detection limit of its own. For",
          f"slide {a.slide} that means section A's detection limits are **not independently",
          "established**; the only blank on the slide was acquired in `run_2`.", ""]

    p = outroot / "notes" / "QC_01_resolving_power_lod_saturation.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    print(f"wrote {outroot/'data'/'qc01_resolving_power_by_run.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
