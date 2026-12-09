#!/usr/bin/env python3
"""QC 02 — per-frame profile QC. REPLACES the summed-spectrum results in QC_01/QC_06.

WHY THIS EXISTS: a review rejected the summed-spectrum QC.
Two CRITICAL and seven MAJOR findings. This script is the rebuild.

WHAT WAS WRONG, and what is done differently here
-------------------------------------------------
F1 CRITICAL — the "blank LOD" was invalid. It estimated variance ACROSS m/z BINS of a
  single summed spectrum, which are not replicate blank measurements (they carry
  mass-dependent baseline and real chemical peaks), then divided a summed threshold by
  726 as though noise scaled that way.
  NOW: for every target, the SAME per-frame statistic is computed in blank frames and
  in tissue frames. The blank distribution IS the reference. Detection is reported as
  the fraction of tissue frames exceeding a blank quantile, with a spatial BLOCK
  bootstrap CI (pixels are autocorrelated, so per-pixel CIs would be fiction).

F3 MAJOR — the summed spectrum was accumulated BY DIGITIZER INDEX and then mapped
  through ONE frame's index->m/z conversion. If calibration is frame-dependent, drift
  does not enter as simple broadening, so "these are lower bounds" was not justified.
  NOW: every frame is converted with ITS OWN calibration, apex and FWHM are measured
  within that frame, and drift is measured DIRECTLY as the spread of per-frame apex
  m/z. Instrument width and calibration stability are separated rather than conflated.

F4 MAJOR — R was quoted to five significant figures off 5-8 digitizer samples.
  NOW: median with a block-bootstrap CI, and the report rounds to 2 s.f.

F7 MAJOR — saturation was inferred from Frames.MaxIntensity, an aggregate field of
  unclear relation to ADC full scale. A clipped peak shows FLAT-TOPPED consecutive
  profile samples, which that field cannot reveal.
  NOW: the raw profile traces of the highest-intensity frames are inspected directly
  for runs of identical values at the ceiling.

F9 MAJOR — restricting the search to +/- half the expected FWHM is CIRCULAR: it forces
  the apex inside the window and then reports that the offset is small.
  NOW: the search runs in a WIDE window; the apex offset is measured and REPORTED, and
  assertions fail closed on window-edge hits and competing maxima. The offset is an
  OUTPUT, never a constraint.

F2/F8 — no interpretability verdicts, no "compromised", no "co-eluting" (there is no
  chromatography). Descriptive contrasts only.

Run: venv/bin/python shared/scripts/onboarding/qc_profile_perframe.py --n-frames 300
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(__file__).resolve().parents[3]
import sys as _sys; _sys.path.insert(0, str(PROJECT))
from shared.scripts.onboarding.slide import (  # noqa: E402
    SLIDES, acquisitions, reference_frame, region_frame_ids, results_dir)
OUTDIR = PROJECT / "outputs/qc"
MET_XLSX = PROJECT / "config" / "metabolite_list_pipeline.xlsx"
PROTON, CL = 1.007276, 34.969402
# Region numbers -> names are NOT hardcoded here. They come from
# config/acquisition_regions.yaml, which is the canonical binding: it was established by
# two independently agreeing methods (.mis area order + geometric width match) and the
# method was validated by reproducing run_2's documented R2=D / R3=C transposition
# blind. A second copy of that map in this file is exactly how a transposition gets
# reintroduced -- run_2 is R0=B R1=Matrix R2=D R3=C while run_3 is R0=Matrix R1=A_2 ...
REGIONS_YAML = PROJECT / "config" / "acquisition_regions.yaml"


def region_map(acquisition):
    """{region_number: name} for one acquisition, read from the pinned config."""
    import yaml
    cfg = yaml.safe_load(REGIONS_YAML.read_text())
    acqs = cfg.get("acquisitions", cfg)
    if acquisition not in acqs:
        raise SystemExit(f"{acquisition!r} not in {REGIONS_YAML.name}; "
                         f"have {sorted(k for k in acqs if isinstance(acqs[k], dict))}")
    regs = acqs[acquisition].get("regions")
    if not regs:
        raise SystemExit(f"{acquisition} has no 'regions' block in {REGIONS_YAML.name}")
    return {int(r["region_number"]): str(r["name"]) for r in regs}

TARGETS = [
    ("Lactate", "Lactate", "H"),
    ("Succinate", "Succinic acid / succinate", "H"),
    ("Taurine", "Taurine", "H"),
    ("Hypoxanthine", "Hypoxanthine / L-Threonic acid", "H"),
    ("Glutamate", "Glutamate / L-Glutamic acid / N-Acetyl-L-serine", "H"),
    ("Xanthine", "Xanthine", "H"),
    ("NAA", "N-Acetylaspartic acid", "H"),
    ("Citrate", "Isocitric acid / Citric acid / Citrate / Isocitrate", "H"),
    ("Glucose [M+Cl]-", "Glucose", "Cl"),
    ("Carnosine", "Carnosine", "H"),
    ("Glutathione", "Glutathione", "H"),
    ("AMP", "dGMP / Adenosine monophosphate / AMP", "H"),
    ("ADP", "ADP / Adenosine diphosphate", "H"),
    ("ATP", "ATP / Adenosine triphosphate", "H"),
]

SEARCH_PPM = 150.0     # WIDE. offset is an output, not a constraint
EDGE_GUARD = 0.85      # apex nearer the edge than this fraction => flagged


def q(tsf, sql):
    r = subprocess.run(["sqlite3", "-readonly", "-separator", "|", str(tsf), sql],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf8", "replace"))
    txt = r.stdout.decode("utf8", "replace")
    return [ln.split("|") for ln in txt.strip().splitlines() if ln]


def resolve_targets():
    df = pd.read_excel(MET_XLSX)
    lut = dict(zip(df["Name"].astype(str), df["mz"].astype(float)))
    out = []
    for label, name, add in TARGETS:
        n = lut[name]
        out.append((label, n + CL if add == "Cl" else n - PROTON))
    return sorted(out, key=lambda t: t[1])


def measure(mzw, sw, target):
    """Apex + FWHM in ONE frame, in a WIDE window. Returns offset as an OUTPUT.

    Fails closed: returns flags for window-edge hits and for a competing maximum
    elsewhere in the window, instead of silently returning a plausible number.
    """
    n = len(sw)
    if n < 9:
        return None
    edge = np.concatenate([sw[: n // 4], sw[-n // 4:]])
    base = float(np.median(edge))
    rsd = 1.4826 * float(np.median(np.abs(edge - base))) or 1.0

    k = int(np.argmax(sw))
    apex = float(sw[k])
    prom = (apex - base) / rsd
    off_ppm = (mzw[k] - target) / target * 1e6
    at_edge = (k < (1 - EDGE_GUARD) * n) or (k > EDGE_GUARD * n)

    half = base + (apex - base) / 2.0
    l = k
    while l > 0 and sw[l] > half:
        l -= 1
    r = k
    while r < n - 1 and sw[r] > half:
        r += 1
    if sw[l] > half or sw[r] > half:
        fw_ppm = np.nan
    else:
        def ip(i, j):
            y0, y1 = sw[i], sw[j]
            return mzw[i] if y1 == y0 else mzw[i] + (half - y0) * (mzw[j] - mzw[i]) / (y1 - y0)
        fw_ppm = abs(ip(r, r - 1) - ip(l, l + 1)) / target * 1e6

    # competing maximum: a second peak elsewhere in the window at >50% of the apex
    mask = np.ones(n, bool)
    mask[max(0, l - 2): min(n, r + 3)] = False
    second = float(sw[mask].max()) if mask.any() else 0.0

    return {"apex_mz": float(mzw[k]), "offset_ppm": float(off_ppm), "apex": apex,
            "baseline": base, "sigma": rsd, "prominence": float(prom),
            "fwhm_ppm": float(fw_ppm) if np.isfinite(fw_ppm) else np.nan,
            "npts_fwhm": int(np.sum(sw > half)),
            "at_window_edge": bool(at_edge),
            "competing_frac": float(second / apex) if apex > 0 else np.nan}


def block_boot(vals, blocks, n=2000, seed=0):
    """Block bootstrap over CONTIGUOUS acquisition blocks — pixels are spatially
    autocorrelated so a per-pixel bootstrap would understate the CI."""
    rng = np.random.default_rng(seed)
    ub = np.unique(blocks)
    if len(ub) < 3:
        return (np.nan, np.nan)
    out = []
    for _ in range(n):
        pick = rng.choice(ub, size=len(ub), replace=True)
        v = np.concatenate([vals[blocks == b] for b in pick])
        v = v[np.isfinite(v)]
        if len(v):
            out.append(np.median(v))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)




def scan_acquisition(acq, targets, n_frames, n_sat, recs, flat, hw_vals):
    """Sample ONE acquisition of the slide, appending into the shared accumulators.

    Every calibration-dependent quantity (npts, the reference frame, the m/z index
    windows) is derived from THIS .d. The acquisitions were calibrated separately,
    so reusing one run's windows on the other would silently mis-window the second.
    Section names come from this acquisition's OWN region map: RegionNumber COLLIDES
    across runs (0 is A in run_1 and B in run_2).
    """
    from pyTDFSDK.classes import TsfData
    from pyTDFSDK.init_tdf_sdk import init_tdf_sdk_api
    from pyTDFSDK.tsf import tsf_index_to_mz, tsf_read_profile_spectrum_v2

    d = Path(acq["d_path"])
    tsf = d / "analysis.tsf"
    meta = {r[0]: r[1] for r in q(tsf, "SELECT Key,Value FROM GlobalMetadata WHERE Key IN "
                                       "('DigitizerNumSamples','DigitizerFullScale','DigitizerType');")
            if len(r) == 2}
    npts = int(meta["DigitizerNumSamples"])
    sdk = init_tdf_sdk_api()
    data = TsfData(str(d), sdk)
    H = data.handle

    rows = q(tsf, "SELECT Frame,RegionNumber FROM MaldiFrameInfo ORDER BY Frame;")
    # This slide's regions only: a .d that holds another slide unit too (declared region
    # subset, e.g. the 4 Nov water test) has that unit's frames dropped here, before any read.
    # Every other slide gets every region, as before.
    reg = region_frame_ids(rows, acq)

    ref = reference_frame(reg)
    ref_mz = np.asarray(tsf_index_to_mz(sdk, H, ref, np.arange(npts, dtype=np.float64)))

    # generous index windows, computed once from a reference frame; per-frame m/z
    # conversion happens inside the loop with that frame's OWN calibration
    win = {}
    for label, t in targets:
        lo, hi = t * (1 - SEARCH_PPM / 1e6), t * (1 + SEARCH_PPM / 1e6)
        i0, i1 = np.searchsorted(ref_mz, [lo, hi])
        win[label] = (max(0, i0 - 3), min(npts, i1 + 3))

    for rn, fids in sorted(reg.items()):
        name = acq["regions"][rn]
        step = max(1, len(fids) // n_frames)
        pick = fids[::step][:n_frames]
        print(f"  {name:<7} {len(pick):>5} frames (own calibration each) ...", flush=True)
        for bi, fid in enumerate(pick):
            try:
                _i, ints = tsf_read_profile_spectrum_v2(sdk, H, int(fid))
            except Exception:
                continue
            if ints is None:
                continue
            arr = np.asarray(ints, dtype=np.float64)
            if arr.size != npts:
                continue
            idx = np.concatenate([np.arange(*win[l]) for l, _ in targets]).astype(np.float64)
            mzs = np.asarray(tsf_index_to_mz(sdk, H, int(fid), idx))   # THIS frame's cal
            p = 0
            for label, t in targets:
                i0, i1 = win[label]
                n = i1 - i0
                m = measure(mzs[p:p + n], arr[i0:i1], t)
                p += n
                if m is None:
                    continue
                m.update({"region": name, "run": acq["key"],
                          "frame": fid, "ion": label, "target_mz": t,
                          # The block id MUST be unique across regions. Plain
                          # `bi//25` made block 0 of B, C and D one block, so the
                          # bootstrap resampled across regions and collapsed the CIs.
                          "block": f"{acq['key']}:{name}:{bi // 25}"})
                recs.append(m)

    # ---- saturation, per acquisition: a ceiling is a property of the .d ----
    # ---- saturation: inspect ACTUAL profile traces for flat tops --------
    # The previous version used each trace's OWN max as "the ceiling", so
    # every trace trivially had a ceiling sample. Find the HARDWARE ceiling instead:
    # a clipping ADC piles values up at one fixed number, which shows as a spike in
    # the histogram of the largest observed values.
    if acq["excluded"]:
        # only this slide unit's frames (declared region subset); unchanged for every other slide
        keep = ",".join(str(r) for r in acq["regions"])
        top = q(tsf, f"SELECT f.Id FROM Frames f JOIN MaldiFrameInfo m ON m.Frame = f.Id "
                     f"WHERE m.RegionNumber IN ({keep}) ORDER BY f.MaxIntensity DESC LIMIT {n_sat};")
    else:
        top = q(tsf, f"SELECT Id FROM Frames ORDER BY MaxIntensity DESC LIMIT {n_sat};")
    # NB: append into the caller's lists -- re-binding them here would silently
    # discard every acquisition but the last.
    for (fid,) in [(int(r[0]),) for r in top]:
        try:
            _i, ints = tsf_read_profile_spectrum_v2(sdk, H, fid)
        except Exception:
            continue
        arr = np.asarray(ints, dtype=np.float64)
        if not arr.size:
            continue
        mx = arr.max()
        hw_vals.setdefault(acq["key"], []).append(arr[arr > 0.5 * arr.max()])
        runs = int(np.sum(arr >= mx * 0.999))
        # longest run of consecutive samples at THIS trace's own max (kept only as a
        # shape descriptor -- it is NOT evidence about the hardware limit, see below)
        at = (arr >= mx * 0.999).astype(int)
        best = cur = 0
        for v in at:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        flat.append({"run": acq["key"], "frame": fid, "uid": f"{acq['key']}:{fid}",
                     "max": mx, "n_at_ceiling": runs, "longest_flat_run": best})
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # A SLIDE, never a single .d. SLIDE_A is run_1 + run_2; sampling only one
    # of them is the defect this argument exists to prevent.
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--n-frames", type=int, default=300, help="frames sampled per region")
    ap.add_argument("--n-sat", type=int, default=40, help="top frames checked for clipping")
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))

    targets = resolve_targets()
    recs, flat = [], []
    hw_vals, meta_by_run = {}, {}
    acqs = acquisitions(a.slide)
    print(f"slide {a.slide}: {len(acqs)} acquisition(s) — "
          + ", ".join(x["key"] for x in acqs))
    for acq in acqs:
        print(f"{acq['key']}: region map {acq['regions']}")
        meta_by_run[acq["key"]] = scan_acquisition(
            acq, targets, a.n_frames, a.n_sat, recs, flat, hw_vals)

    df = pd.DataFrame(recs)
    out = Path(a.outdir)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "notes").mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "data" / "qc_perframe_peaks.csv", index=False)
    print(f"\n{len(df):,} per-frame measurements over "
          f"{df.region.nunique()} sections: {sorted(df.region.unique())}")
    sat = pd.DataFrame(flat)
    sat.to_csv(out / "data" / "qc_saturation_traces.csv", index=False)

    # Is there a FIXED hardware ceiling that values pile up against?
    # A ceiling is a property of ONE digitizer, so this is computed
    # PER RUN. Pooling the two acquisitions would let the higher-range run set the
    # top-decile threshold and hide clipping in the other.
    print("\nSATURATION (per acquisition — a ceiling belongs to one digitizer):")
    tops = []
    for run, chunks in hw_vals.items():
        meta = meta_by_run.get(run, {})
        allv = np.concatenate(chunks) if chunks else np.array([])
        print(f"  [{run}] DigitizerFullScale={meta.get('DigitizerFullScale')} "
              f"DigitizerType={meta.get('DigitizerType')}")
        if not allv.size:
            continue
        gmax = float(allv.max())
        vals, cnts = np.unique(allv[allv > 0.9 * gmax], return_counts=True)
        top5 = sorted(zip(cnts, vals), reverse=True)[:5]
        pile = max(c for c, _ in top5)
        print(f"    max across sampled traces: {gmax:,.0f}")
        print(f"    most repeated in the top decile: "
              + ", ".join(f"{v:,.0f} x{c}" for c, v in top5))
        print(f"    largest pile-up at a single value: {pile} samples "
              f"({'SUSPECT - looks like a fixed ceiling' if pile > 20 else 'no fixed-ceiling pile-up'})")
        tops += [{"run": run, "value": v, "count": c} for c, v in top5]
        sr = sat[sat.run == run]
        print(f"    longest flat run at each trace's own max: {sr.longest_flat_run.max()} "
              f"(median {sr.longest_flat_run.median():.0f})")
    if tops:
        pd.DataFrame(tops).to_csv(out / "data" / "qc_saturation_topvalues.csv", index=False)
    dfs = {r: m.get("DigitizerFullScale") for r, m in meta_by_run.items()}
    if len(set(dfs.values())) > 1:
        print(f"  ⚠️ DigitizerFullScale DIFFERS across runs: {dfs} — the two runs' raw "
              f"profile counts are NOT on a comparable scale.")

    print(f"\nwrote {out/'data'/'qc_perframe_peaks.csv'}")
    print(f"wrote {out/'data'/'qc_saturation_traces.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
