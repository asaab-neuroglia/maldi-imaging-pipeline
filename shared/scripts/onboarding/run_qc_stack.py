#!/usr/bin/env python3
"""Run the whole QC stack for a slide — and refuse to silently skip a stage.

WHY THIS EXISTS
The per-script slide-coverage guards stop any single script covering part
of a slide. They do not stop the STACK covering part of the script inventory, and
that is exactly what happened: a hand-maintained shell list ran the numbered stages
and quietly omitted six `qc_*.py`, two of which had just had their section
membership edited. Same defect, one level up.

So the run list is DERIVED from the directory, not maintained by hand. Every
`scripts/onboarding/qc*.py` must be either in STAGES or in SKIP with a reason;
anything else makes this script exit non-zero before running a thing.

    venv/bin/python shared/scripts/onboarding/run_qc_stack.py            # slide SLIDE_A
    venv/bin/python shared/scripts/onboarding/run_qc_stack.py --list     # show the plan
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    RESULTS_DIR_ENV, SLIDES, acquisitions, blank_borrow_args, region_map_arg, results_dir,
    results_dir_override)

# NO local slide->directory map and NO local raw root. slide.results_dir() owns
# the former; each acquisition's pinned `d_path` in config/acquisition_regions.yaml
# owns the latter (a hardcoded RAW here silently ran every new slide's drift stage
# against another slide's tree).


def stages(slide):
    """(label, argv) for every stage, in dependency order."""
    out = results_dir(slide)
    data = out / "data"
    acqs = [a["key"] for a in acquisitions(slide)]
    tissue = [n for a in acquisitions(slide)
              for n in a["regions"].values() if n != "Matrix"]
    S = []
    add = lambda label, script, *args: S.append(
        (label, [sys.executable, str(PROJECT / "shared/scripts/onboarding" / script), *args]))

    add("QC_00 data availability",      "qc_data_availability.py", "--slide", slide, "--outdir", str(out))
    # --skip-existing REUSES per-run artefacts when present, so this stage's OK
    # means VALIDATED-EXISTING, not recomputed. The label
    # must say so; drop the flag to force a remeasure (~8 min per acquisition).
    add("QC_01 slide (both runs, skip-existing: OK may mean reused)",
        "qc01_slide.py", "--slide", slide,
        "--outdir", str(out), "--skip-existing")
    add("QC_02 per-frame collect",      "qc_profile_perframe.py", "--slide", slide)
    add("QC_02 report",                 "qc_perframe_report.py", "--slide", slide)
    add("QC_03 calibration commonmode", "qc_calibration_commonmode.py", "--slide", slide)
    add("QC_04 acquisition integrity",  "qc_acquisition_integrity.py", "--slide", slide)
    add("QC_05 coverage annotation",    "qc_coverage_annotation.py", "--slide", slide)
    add("QC_06 matrix contribution",    "qc_matrix_contribution.py", "--slide", slide)
    add("QC_06 discrete vs noise",      "qc_matrix_discrete_vs_noise.py",
        "--perframe", str(data / "qc_perframe_peaks.csv"),
        "--out", str(data / "qc06_discrete_vs_noise.csv"))
    add("QC_06 matrix noise floor",     "qc_matrix_noise_floor.py", "--slide", slide)
    add("QC_06 matrix signal survey",   "qc_matrix_signal_survey.py", "--slide", slide, "--outdir", str(out))
    add("QC_06 matrix specificity",     "qc_matrix_specificity_survey.py", "--slide", slide)
    add("QC_06 threshold sweep",        "qc_matrix_threshold_sweep.py", "--root", str(out))
    # The matrix pixels to prune, from THIS slide's family (revised QC_06, 2026-10-25): one vote
    # per family isotope group, k from the deep-interior target T = 0.5 %, edge rule. Always planned:
    # the builder is a no-op when the existing mask's rule.json names the current family table, and it
    # REFUSES (non-zero exit) when a mask built from another family or an earlier rule is present -- a
    # re-run goes to a new dated results directory (results_dir in config/slides.yaml), never over an
    # existing mask. (Until 2026-10-25 this stage was skipped silently whenever a mask existed.)
    S.append(("QC_06 matrix mask", [sys.executable,
              str(PROJECT / "shared/scripts/onboarding/build_matrix_mask.py"),
              "--root", str(out), "--out", "qc_matrix_proposed_mask.csv"]))
    add("QC_06 pixel bleed",            "qc_matrix_pixel_bleed.py", "--root", str(out))
    add("QC_06 feature contamination",  "qc_feature_contamination.py", "--slide", slide, "--outdir", str(out))
    add("QC_07 spatial quality",        "qc_spatial_quality.py", "--slide", slide, "--outdir", str(out))
    for acq in acquisitions(slide):
        for name in acq["regions"].values():
            if name == "Matrix":
                continue
            add(f"QC_07c optical {name}", "qc_optical_registration.py",
                "--acquisition", acq["key"], "--section", name,
                "--outdir", str(out))
    # QC_07b measures the margin from QC_07c's OPTICAL boundary (qc07c_pixels_<section>.csv),
    # so it runs after every QC_07c stage. Its earlier NAA-Otsu boundary was withdrawn 2026-10-22.
    add("QC_07b margin delocalisation", "qc_margin_delocalisation.py", "--slide", slide, "--outdir", str(out))
    add("QC_08 normalisation",          "qc_normalisation.py", "--slide", slide, "--outdir", str(out))
    # --acquisitions takes RESULT DIRECTORIES, not acquisition keys, and each must
    # contain data/qc_aggregated_profiles.npz -- which QC_01 now writes per run under
    # <slide>/qc01/<run>/. Comparing the slide's own acquisitions asks: were these two
    # runs measured comparably? QC_01 already says they resolve the panel to within
    # 1.04%; this measures it with one code path over the aggregated spectra.
    add("QC_09 comparability",          "qc_acquisition_comparability.py",
        "--acquisitions", *[str(out / "qc01" / k) for k in acqs],
        # Blank borrowing (e.g. SLIDE_A: run_1 has no bare-matrix region) is
        # DECLARED per slide in config/slides.yaml, never inferred here, and travels
        # into the output column. (QC_01 refuses the same substitution because
        # there it would be silent.)
        *blank_borrow_args(slide),
        "--out", str(data / "qc09_comparability.csv"))
    for a in acquisitions(slide):
        add(f"drift {a['key']}", "qc_acquisition_drift.py",
            "--d-path", str(a["d_path"]),
            "--offset-dir", str(data), "--acquisition", a["key"],
            # a .d holding another slide unit too (declared region subset): only this
            # unit's regions; [] for every other slide, whose argv is unchanged
            *region_map_arg(a))
    return S


# Scripts deliberately NOT in the stack, each with the reason it is exempt.
# An entry here is a DECLARED exemption; the alternative is a silent omission.
SKIP = {
    "qc_profile_spectra.py":
        "driven per acquisition by qc01_slide.py, which is in the stack",
    # Manual cross-section comparison tools: they take explicit --section LABEL=csv:csv[:imzML]
    # specs plus a reference section (e.g. SLIDE_A A) and pre-extracted panels, and have no
    # --slide interface, so they cannot run in the automated per-slide stack. Run standalone
    # (matrix-rim / salt-halo / humidity analyses).
    "qc_offtissue_matrix.py":
        "manual comparison tool (--section, needs a reference + panels); run standalone",
    "qc_salt_halo_profile.py":
        "manual comparison tool (--section, needs a reference + panels); run standalone",
    "qc_on_tissue_water.py":
        "manual comparison tool (--section, needs a reference + panels); run standalone",
    "qc_matrix_texture_compare.py":
        "manual comparison tool (--section, needs a reference + panels); run standalone",
}


def check_slide_passed(planned):
    """Every stage that ACCEPTS --slide must be GIVEN it.

    TENTH form of the same defect. The scripts were all slide-aware and the guards
    all passed, but the RUNNER invoked six of them without --slide, so an SLIDE_B sweep
    silently ran them as SLIDE_A -- reading SLIDE_A data and reporting OK. A script being
    slide-aware is worth nothing if its caller does not say which slide.
    """
    bad = []
    for label, argv in planned:
        script = Path(argv[1])
        if '"--slide"' in script.read_text() and "--slide" not in argv:
            bad.append((label, script.name))
    if bad:
        print("REFUSING TO RUN — these stages accept --slide but are not given it, "
              "so they would run as the DEFAULT slide:", file=sys.stderr)
        for label, name in bad:
            print(f"    {label}  ({name})", file=sys.stderr)
        return False
    return True


def check_inventory(planned):
    """Every qc*.py must be planned or declared-skipped. Otherwise: stop."""
    on_disk = {p.name for p in (PROJECT / "shared/scripts/onboarding").glob("qc*.py")}
    named = {Path(argv[1]).name for _, argv in planned}
    missing = sorted(on_disk - named - set(SKIP))
    if missing:
        print("REFUSING TO RUN — these qc scripts are neither in the stack nor "
              "declared in SKIP:", file=sys.stderr)
        for m in missing:
            print(f"    {m}", file=sys.stderr)
        print("\nAdd each to stages() or to SKIP with a reason. A stack that "
              "quietly omits a stage is the defect this check exists to prevent.",
              file=sys.stderr)
        return False
    for k in SKIP:
        if k not in on_disk:
            print(f"  note: SKIP names {k}, which is not on disk (stale entry)")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--list", action="store_true", help="print the plan and exit")
    ap.add_argument("--continue-on-error", action="store_true")
    a = ap.parse_args()

    plan = stages(a.slide)
    if not check_inventory(plan):
        return 2
    if not check_slide_passed(plan):
        return 2
    # Say where the stack writes, so the log records it (an override from the environment
    # replaces the registered results_dir for every stage; see slide.results_dir_override).
    src = (f"override from {RESULTS_DIR_ENV}" if results_dir_override() is not None
           else "registered in config/slides.yaml")
    print(f"results dir: {results_dir(a.slide)} ({src})")
    print(f"slide {a.slide}: {len(plan)} stages, inventory complete "
          f"({len(SKIP)} declared exemptions)\n")
    if a.list:
        for label, argv in plan:
            print(f"  {label:<34s} {Path(argv[1]).name}")
        return 0

    failed = []
    for label, argv in plan:
        t0 = time.time()
        print(f"=== {label}", flush=True)
        r = subprocess.run(argv, cwd=str(PROJECT),
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        dt = time.time() - t0
        if r.returncode == 0:
            print(f"    OK  ({dt:.0f}s)", flush=True)
        else:
            failed.append(label)
            tail = r.stderr.decode("utf8", "replace").strip().splitlines()[-3:]
            print(f"    FAILED (exit {r.returncode}, {dt:.0f}s)", flush=True)
            for ln in tail:
                print(f"      {ln}", flush=True)
            if not a.continue_on_error:
                print(f"\nstopping. re-run with --continue-on-error to complete the sweep")
                return 1
    print(f"\n{len(plan)-len(failed)}/{len(plan)} stages OK")
    if failed:
        print("FAILED: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
