#!/usr/bin/env python3
"""Pre-flight QC gate for a raw Bruker .d acquisition — run BEFORE converting.

Reads analysis.tsf (and the method files) and answers "is this section good?" in
seconds, so a bad 3-hour acquisition is caught before any conversion or analysis.

Everything here is measured from the run itself and compared against recorded
references; nothing is inherited. References (peaks/frame):
    reference slide   1,819   external reference acquisition
    run_roi      1,679   2026-07-30 polygon ROI
    run_0   1,076   2026-07-29 full section
    07-02 re-runs   731 / 619
    07-01 24h       215
    Sham (dead)     3.5

IMPORTANT on comparing to these: a small hand-placed ROI is NOT comparable to a
whole-section mean, which is dragged down by weak edges. run_0's best
4,761 frames average 1,808 while its whole-section mean is 1,076. This script
therefore reports the DISTRIBUTION, not just the mean, and prints the top-decile
mean so like-for-like comparison is possible.

Also logs the as-run laser power. 2026-07-29 established that PowerUV must be
recorded, because the value is a setpoint and cannot be recovered later from
anything else in the .d.

NOTE: the four `info.txt` "Performed ..." setup flags are NOT diagnostic — the
best run to date had them all zero (hypothesis retired 2026-07-29). They are
printed for the record and deliberately not gated on.

Uses the sqlite3 CLI rather than Python's sqlite3 module.

Exit codes: 0 = pass, 1 = usage/IO error, 2 = QC gate failed.
Run: venv/bin/python shared/scripts/onboarding/preflight_qc.py --d-path /path/to/run.d
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

# Gate thresholds — deliberately loose; this catches DEAD runs, not mediocre ones.
MIN_MEAN_PEAKS = 300.0
MAX_EMPTY_FRAC = 0.05
# (label, window, peaks/frame). Peaks/frame scale with the acquisition window
# (SLIDE_B at 50-900 counts 2.5x the 70-600 runs), so compare within ONE window only.
REFERENCES = [("SLIDE_B run_3", "50-900", 4459),
              ("reference slide", "70-600", 1819), ("run_roi ROI", "70-600", 1679),
              ("SLIDE_A run_1", "70-600", 1904), ("SLIDE_A run_2", "70-600", 1752),
              ("run_0", "70-600", 1076), ("07-02 re-runs", "70-600", 731),
              ("07-01 24h", "70-600", 215)]


def q(tsf, sql):
    """Query analysis.tsf via the sqlite3 CLI, read-only."""
    r = subprocess.run(["sqlite3", "-readonly", "-separator", "|", str(tsf), sql],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"sqlite3 failed: {r.stderr.strip()}")
    return [ln.split("|") for ln in r.stdout.strip().split("\n") if ln]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--d-path", required=True, help="path to the .d directory")
    ap.add_argument("--min-mean-peaks", type=float, default=MIN_MEAN_PEAKS)
    ap.add_argument("--max-empty-frac", type=float, default=MAX_EMPTY_FRAC)
    a = ap.parse_args()

    d = Path(a.d_path)
    tsf = d / "analysis.tsf"
    if not tsf.exists():
        print(f"ERROR: {tsf} not found", file=sys.stderr)
        return 1

    print("=" * 72)
    print(f"PRE-FLIGHT QC  {d.name}")
    print("=" * 72)

    # --- signal ---------------------------------------------------------
    n, mean, mn, mx, empty, maxint, summed = q(tsf, (
        "SELECT COUNT(*), AVG(NumPeaks), MIN(NumPeaks), MAX(NumPeaks), "
        "SUM(NumPeaks=0), AVG(MaxIntensity), AVG(SummedIntensities) FROM Frames;"))[0]
    n, empty = int(n), int(empty)
    mean, mn, mx = float(mean), int(mn), int(mx)
    empty_frac = empty / n if n else 1.0

    # top-decile mean, for like-for-like comparison against small ROIs
    k = max(1, n // 10)
    top = float(q(tsf, f"SELECT AVG(NumPeaks) FROM (SELECT NumPeaks FROM Frames "
                       f"ORDER BY NumPeaks DESC LIMIT {k});")[0][0])

    print(f"\nframes                {n:,}")
    print(f"mean peaks/frame      {mean:,.1f}   (min {mn:,}  max {mx:,})")
    print(f"top-decile mean       {top:,.1f}   <- compare small ROIs against THIS")
    print(f"empty frames          {empty:,}  ({100*empty_frac:.2f}%)")
    print(f"avg MaxIntensity      {float(maxint):,.0f}")
    print(f"avg SummedIntensities {float(summed):,.0f}")

    lo = q(tsf, "SELECT Value FROM GlobalMetadata WHERE Key='MzAcqRangeLower';")
    hi = q(tsf, "SELECT Value FROM GlobalMetadata WHERE Key='MzAcqRangeUpper';")
    pol = q(tsf, "SELECT DISTINCT Polarity FROM Frames;")
    window = f"{float(lo[0][0]):.0f}-{float(hi[0][0]):.0f}" if lo and hi else "?"
    print(f"\nacquisition window    m/z {window}   polarity {','.join(r[0] for r in pol) if pol else '?'}")
    print("  (comparable only with runs acquired over the SAME window: SLIDE_A = 70-600,")
    print("   SLIDE_B = 50-900 -- the window is decided BEFORE acquisition, per series)")
    print("\nreference means (whole-section unless noted):")
    for label, win, val in REFERENCES:
        bar = "#" * max(1, int(30 * val / 1900))
        same = "" if win == window else "   (other window -- not comparable)"
        print(f"  {label:<18}{win:<8}{val:>6}  {bar}{same}")
    print(f"  {'THIS RUN':<18}{window:<8}{mean:>6.0f}  {'#' * max(1, int(30 * mean / 1900))}")

    # --- calibration ----------------------------------------------------
    ncal = int(q(tsf, "SELECT COUNT(*) FROM MzCalibration;")[0][0])
    cal = q(tsf, "SELECT C0,C1,C2,C4 FROM MzCalibration LIMIT 1;")[0]
    print(f"\ncalibration entries   {ncal}")
    print(f"  C0={float(cal[0]):.6f}  C1={float(cal[1]):.4f}")
    print(f"  C2={float(cal[2]):+.8f}  C4={float(cal[3]):+.8f}")
    print("  (C2/C4 are the mass-curvature terms. On 2026-07-30 they shrank 2.3x")
    print("   and 4.6x vs 07-29 and the m/z offset went -8.86 -> -0.41 ppm. Large")
    print("   |C2|,|C4| predict a mass-dependent offset — but MEASURE it after")
    print("   conversion with diagnose_mass_accuracy; never assume from these.)")

    # --- geometry -------------------------------------------------------
    x0, x1, y0, y1, npx = q(tsf, (
        "SELECT MIN(XIndexPos),MAX(XIndexPos),MIN(YIndexPos),MAX(YIndexPos),COUNT(*) "
        "FROM MaldiFrameInfo;"))[0]
    w, h = int(x1) - int(x0) + 1, int(y1) - int(y0) + 1
    fill = 100.0 * int(npx) / (w * h)
    print(f"\ngeometry              {w} x {h} bbox, {int(npx):,} acquired ({fill:.0f}% fill)")

    # --- as-run laser (the 2026-07-29 lesson) ---------------------------
    print("\nas-run laser (LOG THIS — setpoint is unrecoverable later):")
    found = False
    for m in sorted(d.glob("*.m/Maldi.method")):
        txt = m.read_text(errors="ignore")
        vals = {k: re.search(rf"<{k}>([^<]+)</{k}>", txt) for k in
                ("PowerUV", "Shots", "Frequency")}
        if vals["PowerUV"]:
            found = True
            print(f"  {m.parent.name}")
            for k, v in vals.items():
                print(f"    {k:<12}{v.group(1) if v else '?'}")
            pi = re.search(r"<PostIonization>.*?<Enable>(\d)</Enable>", txt, re.S)
            print(f"    MALDI-2     {'ON' if pi and pi.group(1) == '1' else 'off'}")
            break
    if not found:
        print("  WARNING: no Maldi.method found — as-run laser power NOT recorded")

    # --- info.txt flags, printed but NOT gated --------------------------
    info = next(iter(d.parent.glob(f"{d.stem}_info.txt")), None)
    if info:
        flags = [l for l in info.read_text(errors="ignore").splitlines()
                 if l.startswith("Performed")]
        if flags:
            print("\ninfo.txt setup flags (NOT diagnostic — hypothesis retired 2026-07-29):")
            for f in flags:
                print(f"  {f}")

    # --- instrument readbacks (the 2026-11-23 lesson) --------------------
    # timsControl logs, per frame, every set value and the voltage actually read back. On the night of
    # 2026-11-23 the capillary exit read +0.19 V against its set value of -200 V for the whole run and the
    # signal fell 20- to 600-fold with m/z; every other archived run read -199.7 V. Compare each *_Act with
    # its *_SetValue on a sample of frames and FAIL on a mismatch.
    step = max(1, n // 200)
    rb = q(tsf, ("SELECT d.PermanentName, AVG(f.Value) FROM FrameProperties f JOIN PropertyDefinitions d "
                 f"ON d.Id = f.Property WHERE f.Frame % {step} = 1 AND (d.PermanentName LIKE '%\\_Act' ESCAPE '\\' "
                 "OR d.PermanentName LIKE '%\\_SetValue' ESCAPE '\\') GROUP BY d.PermanentName;"))
    vals = {k: float(v) for k, v in rb}
    bad_rb = []
    print("\ninstrument readbacks (actual against set value, mean over sampled frames):")
    for k in sorted(vals):
        if not k.endswith("_Act"):
            continue
        s = k[:-4] + "_SetValue"
        if s not in vals:
            continue
        act, setv = vals[k], vals[s]
        tol = max(5.0, 0.10 * abs(setv))
        flag = abs(act - setv) > tol
        if flag or "CapillaryExit" in k:
            print(f"  {k[:-4]:<45} set {setv:>9.2f}  actual {act:>9.2f}{'   <-- MISMATCH' if flag else ''}")
        if flag:
            bad_rb.append(f"{k[:-4]} reads {act:.2f} against its set value {setv:.2f}")
    if not bad_rb:
        print("  every logged voltage reads within 5 V or 10 % of its set value")

    # --- red phosphorus calibration intensity (reported, not gated) --------
    for m in sorted(d.glob("*.m/microTOFQImpacTemAcquisition.method")):
        txt = m.read_text(errors="ignore")
        txt = txt[:txt.find("IMS_Calibration")] if "IMS_Calibration" in txt else txt
        def vec(name):
            mm = re.search(rf'permname="{name}">(.*?)</para_vec_double>', txt, re.S)
            return [float(x) for x in re.findall(r'value="([^"]+)"', mm.group(1))] if mm else []
        ref, inten = vec("Calibration_LastCalibrationReferenceMass"), vec("Calibration_LastCalibrationMassIntensity")
        date = re.search(r'permname="Calibration_LastCalibrationDate" value="([^"]+)"', txt)
        if ref and inten:
            print(f"\nlast calibration {date.group(1) if date else '?'}: calibrant intensity by m/z")
            print("  " + "  ".join(f"{r:.1f}: {i:,.0f}" for r, i in zip(ref, inten)))
            print("  (red phosphorus, negative mode, Oct to early Nov 2026: about 1 to 2 million at m/z 154.9;")
            print("   23 Nov, the failed run: 37,049. Low values also depend on the spot, so not gated.)")
        break

    # --- verdict --------------------------------------------------------
    fails = list(bad_rb)
    if mean < a.min_mean_peaks:
        fails.append(f"mean peaks/frame {mean:.1f} < {a.min_mean_peaks}")
    if empty_frac > a.max_empty_frac:
        fails.append(f"empty-frame fraction {100*empty_frac:.2f}% > {100*a.max_empty_frac:.1f}%")

    print("\n" + "=" * 72)
    if fails:
        print("VERDICT: FAIL")
        for f in fails:
            print(f"  - {f}")
        print("\nDo not spend time processing this until the cause is understood.")
        return 2
    print("VERDICT: PASS — proceed to conversion")
    print("\nNext: convert, then MEASURE the m/z offset on this run (never inherit):")
    print(f"  venv/bin/python shared/scripts/onboarding/tsf_to_imzml_norm.py \\")
    print(f"    --input {d} --output <outdir>/<name> --norm rms --mode centroid")
    print(f"  venv/bin/python shared/scripts/onboarding/diagnose_mass_accuracy.py \\")
    print(f"    --imzml <outdir>/<name>.imzML --name <name>")
    return 0


if __name__ == "__main__":
    sys.exit(main())
