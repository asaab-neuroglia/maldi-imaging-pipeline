#!/usr/bin/env python3
"""QC step 1 — measured resolving power, blank-derived LOD, and saturation.

WHY THIS EXISTS
`HasProfileSpectra = 1` in both acquisitions: the raw .d has held profile spectra all
along, and only our imzML export discarded them (`MS:1000127` centroid,
`HasLineSpectraPeakWidth = 0`). Three things the project could not previously measure
therefore become measurable, and all three were raised in review:

  F4/dim-3  Resolving power. Every "ISOBARIC at this resolution -- window cannot help"
            verdict in matrix_interference_mz.csv was asserted with NO measurement of
            resolving power behind it. This measures it.
  F9        Blank-derived raw SNR / LOD. Ranked in review as the single most useful
            metric for the FGCZ conversation, ahead of peaks/frame. The 726-pixel bare
            matrix square IS the blank.
  F5        "ATP is effectively absent" is not supportable from coverage alone. With a
            blank-derived detection threshold it becomes "below/above LOD", which is a
            defensible statement.

EVERYTHING HERE IS RAW. No RMS normalisation, no TIC scaling. A detection limit
expressed on a normalised scale is meaningless, and raw must be
reported alongside any normalised figure.

UNIT OF REPLICATION. Frames are spatial subsamples of ONE section; sections
are anatomical levels of ONE animal; there are TWO acquisition units. Nothing here is
a biological replicate and no output should be read as one.

Run: venv/bin/python shared/scripts/onboarding/qc_profile_spectra.py
     venv/bin/python shared/scripts/onboarding/qc_profile_spectra.py --n-tissue 4000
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
from shared.scripts.onboarding.slide import parse_region_map, results_dir, slide_of  # noqa: E402
OUTDIR = PROJECT / "outputs/qc"
MET_XLSX = PROJECT / "config" / "metabolite_list_pipeline.xlsx"
PROTON = 1.007276
CL = 34.969402

# run_2 region numbers -> names. R2=D and R3=C are TRANSPOSED vs plate order; this
# is pinned in config/acquisition_regions.yaml and verified against the .mis.
TRIAL4_REGIONS = {0: "B", 1: "Matrix", 2: "D", 3: "C"}

# Targets spanning mass AND abundance -- a small
# prespecified panel, not everything. (label, metabolite-list name, adduct)
TARGETS = [
    ("Lactate", "Lactate", "H"),                       # 89.0  weak, below RedP anchor
    ("Taurine", "Taurine", "H"),                       # 124.0 very abundant
    ("Succinate", "Succinic acid / succinate", "H"),   # 117.0 weak
    ("Hypoxanthine", "Hypoxanthine / L-Threonic acid", "H"),  # 135.0
    ("Glutamate", "Glutamate / L-Glutamic acid / N-Acetyl-L-serine", "H"),  # 146.0
    ("Xanthine", "Xanthine", "H"),                     # 151.0 weak
    ("NAA", "N-Acetylaspartic acid", "H"),             # 174.0 very abundant
    ("Citrate", "Isocitric acid / Citric acid / Citrate / Isocitrate", "H"),  # 191.0
    ("Glucose [M+Cl]-", "Glucose", "Cl"),              # 215.0
    ("Carnosine", "Carnosine", "H"),                   # 225.1
    ("AMP", "dGMP / Adenosine monophosphate / AMP", "H"),   # 346.1
    ("Glutathione", "Glutathione", "H"),               # 306.1
    ("ADP", "ADP / Adenosine diphosphate", "H"),       # 426.0
    ("ATP", "ATP / Adenosine triphosphate", "H"),      # 506.0 the F5 question
]


def q(tsf, sql):
    """sqlite3 CLI, read-only."""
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
        if name not in lut:
            raise KeyError(f"{name!r} not in {MET_XLSX.name}")
        n = lut[name]
        out.append((label, n + CL if add == "Cl" else n - PROTON))
    return sorted(out, key=lambda t: t[1])


def aggregate(sdk, handle, frame_ids, n_points):
    """SUM profile spectra over frames. Summing (not averaging) is deliberate: the
    noise estimate below needs the same statistics as the signal it gates."""
    from pyTDFSDK.tsf import tsf_read_profile_spectrum_v2
    acc = np.zeros(n_points, dtype=np.float64)
    used = 0
    for fid in frame_ids:
        try:
            _idx, ints = tsf_read_profile_spectrum_v2(sdk, handle, int(fid))
        except Exception:
            continue
        if ints is None:
            continue
        a = np.asarray(ints, dtype=np.float64)
        if a.size != n_points:
            continue
        acc[:a.size] += a
        used += 1
    return acc, used


def fwhm_at(mz_axis, spec, target, win_ppm=60.0):
    """Measured FWHM by half-max crossing with linear interpolation.

    Returns (apex_mz, fwhm_da, resolving_power, apex_intensity, n_points_across_fwhm).
    n_points matters: with ~1.7 mDa digitizer bins, a narrow peak may be sampled by
    only a few points, and an FWHM from 2-3 points should not be quoted as if it were
    well determined.
    """
    lo, hi = target * (1 - win_ppm / 1e6), target * (1 + win_ppm / 1e6)
    i0, i1 = np.searchsorted(mz_axis, [lo, hi])
    if i1 - i0 < 5:
        return (np.nan,) * 5
    seg, msg = spec[i0:i1], mz_axis[i0:i1]
    k = int(np.argmax(seg))
    apex = seg[k]
    if apex <= 0:
        return (np.nan,) * 5
    half = apex / 2.0

    # walk left/right to the half-max crossing
    l = k
    while l > 0 and seg[l] > half:
        l -= 1
    r = k
    while r < len(seg) - 1 and seg[r] > half:
        r += 1
    if seg[l] > half or seg[r] > half:
        return (np.nan,) * 5          # never crossed inside the window

    def interp(i, j):
        y0, y1 = seg[i], seg[j]
        if y1 == y0:
            return msg[i]
        return msg[i] + (half - y0) * (msg[j] - msg[i]) / (y1 - y0)

    mz_l = interp(l, l + 1)
    mz_r = interp(r, r - 1)
    fw = abs(mz_r - mz_l)
    if fw <= 0:
        return (np.nan,) * 5
    npts = int(np.sum(seg > half))
    return msg[k], fw, msg[k] / fw, apex, npts


def noise_lod(spec, mz_axis, exclude_mz, exclude_ppm=200.0):
    """Blank noise from the matrix spectrum, away from any target.

    Uses the MEDIAN and a robust sigma (1.4826*MAD) of the excluded-region baseline.
    LOD = median + 3*sigma, LOQ = median + 10*sigma -- the standard blank-derived
    convention, stated explicitly so the number is auditable.
    """
    mask = np.ones(len(spec), bool)
    for t in exclude_mz:
        lo, hi = t * (1 - exclude_ppm / 1e6), t * (1 + exclude_ppm / 1e6)
        i0, i1 = np.searchsorted(mz_axis, [lo, hi])
        mask[i0:i1] = False
    base = spec[mask]
    med = float(np.median(base))
    mad = float(np.median(np.abs(base - med)))
    sigma = 1.4826 * mad
    return med, sigma, med + 3 * sigma, med + 10 * sigma


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    # NO DEFAULT .d. This measures ONE acquisition -- resolving power and the
    # blank-derived LOD are properties of the run that produced them -- but a default
    # of run_2 is what let the SLIDE_A slide be QC'd with section A missing. Drive
    # the whole slide with shared/scripts/onboarding/qc01_slide.py, which runs this once per
    # acquisition and reports them together.
    ap.add_argument("--d-path", required=True)
    ap.add_argument("--n-tissue", type=int, default=2000,
                    help="frames sampled per tissue region (evenly spaced, so the "
                         "sample spans the whole acquisition rather than one corner)")
    # per-acquisition by design, so the caller normally supplies this
    # (qc01_slide.py does). Defaulting it to a NAMED slide is what let an
    # SLIDE_B run write into the SLIDE_A tree.
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--acquisition", required=True,
                    help="key in config/acquisition_regions.yaml supplying this "
                         "dataset's RegionNumber->name map. The matrix square sits "
                         "at a DIFFERENT RegionNumber in different acquisitions, so "
                         "applying one run's map to another silently mislabels the "
                         "blank and every LOD/SNR below it.")
    ap.add_argument("--region-map", default=None,
                    help="RegionNumber=name pairs (e.g. 0=S1,2=Matrix) when this .d holds more than "
                         "one slide unit (declared region subset in config/slides.yaml); qc01_slide.py "
                         "passes it. Frames of every other pinned region are dropped before any read.")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(slide_of(a.acquisition))
                         / 'qc01' / a.acquisition)

    from pyTDFSDK.classes import TsfData
    from pyTDFSDK.init_tdf_sdk import init_tdf_sdk_api
    from pyTDFSDK.tsf import tsf_index_to_mz

    d = Path(a.d_path)
    tsf = d / "analysis.tsf"
    # Targeted, and length-guarded: DigitizerSaturationHandling holds a MULTI-LINE
    # JSON blob, so a blanket "SELECT Key,Value" yields continuation lines that are
    # not key/value pairs and blow up dict().
    meta = {r[0]: r[1] for r in q(
        tsf, "SELECT Key,Value FROM GlobalMetadata WHERE Key IN "
             "('DigitizerNumSamples','DigitizerFullScale','DigitizerType',"
             "'MzAcqRangeLower','MzAcqRangeUpper');") if len(r) == 2}
    n_points = int(meta["DigitizerNumSamples"])
    full_scale = meta.get("DigitizerFullScale", "?")

    print(f"{d.name}: {n_points:,} profile points/frame, DigitizerFullScale={full_scale}")

    sdk = init_tdf_sdk_api()
    data = TsfData(str(d), sdk)
    handle = data.handle

    # frame ids by region
    rows = q(tsf, "SELECT Frame,RegionNumber FROM MaldiFrameInfo ORDER BY Frame;")
    reg = {}
    for fr, rn in rows:
        reg.setdefault(int(rn), []).append(int(fr))
    ref_frame = int(reg[0][0]) if 0 in reg else None

    outdir = Path(a.outdir)
    (outdir / "data").mkdir(parents=True, exist_ok=True)
    (outdir / "notes").mkdir(parents=True, exist_ok=True)

    targets = resolve_targets()
    tmz = np.array([t[1] for t in targets])

    # ---- RegionNumber -> name, FROM THIS DATASET ------------------------
    # TRIAL4_REGIONS is run_2's map and belongs to run_2 alone. The
    # matrix square is R1 there but R0 on run_3, so applying it to another
    # acquisition silently nominates a 119,442-pixel TISSUE section as "the
    # blank" and every LOD/SNR below it becomes meaningless. Resolve from
    # config/acquisition_regions.yaml instead, and fail if this acquisition is
    # not described there.
    if a.acquisition:
        import yaml
        ypath = PROJECT / "config" / "acquisition_regions.yaml"
        doc = yaml.safe_load(ypath.read_text())["acquisitions"]
        if a.acquisition not in doc:
            raise SystemExit(f"{a.acquisition!r} not in {ypath.name}; "
                             f"known: {', '.join(doc)}")
        region_names = {r["region_number"]: r["name"]
                        for r in doc[a.acquisition]["regions"]}
        print(f"regions from {ypath.name} [{a.acquisition}]: "
              + ", ".join(f"R{k}={v}" for k, v in sorted(region_names.items())))
        if a.region_map:
            # This .d holds more than one slide unit. Keep this unit's regions under the
            # names its slide key gives them (its own square as "Matrix") and drop the
            # sibling unit's frames before anything is summed or used as a reference.
            region_names, excluded = parse_region_map(a.region_map, region_names)
            reg = {rn: f for rn, f in reg.items() if rn not in excluded}
            unpinned = sorted(set(reg) - set(region_names))
            if unpinned:
                raise SystemExit(f"RegionNumber(s) {unpinned} in the .d are not pinned for {a.acquisition}")
            ref_frame = int(reg[min(reg)][0])
            print(f"region subset (--region-map): "
                  + ", ".join(f"R{k}={v}" for k, v in sorted(region_names.items()))
                  + f"; frames of R{excluded} dropped (another slide unit)")
    else:
        region_names = TRIAL4_REGIONS
        print("WARNING: no --acquisition given; falling back to the run_2 "
              "region map. This is correct ONLY for run_2.")
    # A single-section acquisition (run_1 = section A alone) has no matrix
    # square. Resolving power and the aggregated profiles are still measurable and
    # still useful; only the blank-derived LOD/SNR is not. Skip that block rather
    # than refuse the whole run, and never substitute another acquisition's blank.
    has_blank = "Matrix" in region_names.values()
    if not has_blank:
        print("NOTE: no 'Matrix' region in this acquisition -- resolving power and "
              "aggregated profiles will be written, blank-derived LOD/SNR SKIPPED "
              "(no blank exists here; another run's blank is not a substitute).")

    # ---- aggregate profile spectra -------------------------------------
    groups = {}
    for rn, fids in sorted(reg.items()):
        name = region_names.get(rn, f"R{rn}")
        if name == "Matrix":
            pick = fids                                   # all 726, it is the blank
        else:
            step = max(1, len(fids) // a.n_tissue)
            pick = fids[::step][:a.n_tissue]
        print(f"  {name:<7} summing {len(pick):,} of {len(fids):,} frames ...", flush=True)
        spec, used = aggregate(sdk, handle, pick, n_points)
        groups[name] = {"spec": spec, "n": used}
        print(f"          used {used:,}")

    mz_axis = np.asarray(tsf_index_to_mz(sdk, handle, ref_frame,
                                         np.arange(n_points, dtype=np.float64)))

    # ---- resolving power -------------------------------------------------
    recs = []
    for gname, g in groups.items():
        for label, t in targets:
            apex, fw, R, inten, npts = fwhm_at(mz_axis, g["spec"], t)
            recs.append({"group": gname, "ion": label, "target_mz": t,
                         "apex_mz": apex, "fwhm_da": fw, "resolving_power": R,
                         "apex_intensity": inten, "pts_across_fwhm": npts,
                         "n_frames": g["n"]})
    fw_df = pd.DataFrame(recs)
    fw_df.to_csv(outdir / "data" / "qc_resolving_power.csv", index=False)

    # Tissue groups are whatever this acquisition HAS, minus the blank. A literal
    # ["A","B","C","D"] silently matches nothing on a run whose sections are named
    # otherwise (run_3: A_2..D_2), and every tissue intensity then averages to
    # 0.0 -- which does not error, it just reports "nothing is above LOD" for ions
    # whose apex is 15,000,000 counts.
    tissue_groups = [g for g in groups if g != "Matrix"]
    if not tissue_groups:
        raise SystemExit("no tissue regions found -- only a blank; nothing to compare")

    # ---- blank-derived LOD (only where a blank actually exists) ----------
    if has_blank:
        mspec = groups["Matrix"]["spec"]
        med, sigma, lod, loq = noise_lod(mspec, mz_axis, tmz)
        nmat = groups["Matrix"]["n"]
        print(f"\nBLANK (bare matrix, {nmat} frames summed): baseline median={med:,.0f}, "
              f"sigma={sigma:,.0f}, LOD(3s)={lod:,.0f}, LOQ(10s)={loq:,.0f}")

        # per-target raw SNR in tissue, on a PER-FRAME basis so the blank and the
        # tissue sums are comparable despite different frame counts
        snr = []
        for label, t in targets:
            row = {"ion": label, "target_mz": t}
            _a, _f, _R, m_int, _n = fwhm_at(mz_axis, mspec, t)
            m_per = (m_int / nmat) if np.isfinite(m_int) else 0.0
            for gname in tissue_groups:
                _a2, _f2, _R2, i2, _n2 = fwhm_at(mz_axis, groups[gname]["spec"], t)
                row[f"{gname}_per_frame"] = (i2 / groups[gname]["n"]) if np.isfinite(i2) else 0.0
            row["matrix_per_frame"] = m_per
            row["blank_sigma_per_frame"] = sigma / nmat
            tis = np.mean([row.get(f"{g}_per_frame", 0.0) for g in tissue_groups])
            row["tissue_per_frame"] = tis
            row["snr_vs_blank"] = tis / (sigma / nmat) if sigma > 0 else np.nan
            row["above_LOD"] = tis > (lod / nmat)
            snr.append(row)
        snr_df = pd.DataFrame(snr).sort_values("snr_vs_blank", ascending=False)
        snr_df.to_csv(outdir / "data" / "qc_blank_snr_lod.csv", index=False)

    # ---- saturation ------------------------------------------------------
    sat = q(tsf, "SELECT COUNT(*), MAX(MaxIntensity), "
                 "SUM(CASE WHEN MaxIntensity >= (SELECT MAX(MaxIntensity)*0.999 "
                 "FROM Frames) THEN 1 ELSE 0 END) FROM Frames;")[0]
    n_fr, max_int, at_max = int(sat[0]), float(sat[1]), int(sat[2])
    print(f"\nSATURATION SCREEN: {n_fr:,} frames, max MaxIntensity={max_int:,.0f}, "
          f"{at_max:,} frames ({100*at_max/n_fr:.3f}%) within 0.1% of it")

    # ---- report ----------------------------------------------------------
    L = ["# QC 01 — measured resolving power, blank LOD, saturation", "",
         "Generated by `shared/scripts/onboarding/qc_profile_spectra.py` from PROFILE spectra",
         f"in `{d.name}` (`HasProfileSpectra = 1`). All values RAW — no RMS, no TIC.", "",
         "**Unit of replication:** frames are spatial subsamples of one",
         "section; sections are anatomical levels of ONE animal; two acquisition units.",
         "Nothing here is a biological replicate.", "",
         "## Measured resolving power", "",
         "`pts_across_fwhm` is the number of digitizer bins above half-max. The bin",
         f"spacing is ~1.7 mDa at m/z 300, so a peak sampled by <4 points has an FWHM",
         "that is poorly determined and should not be quoted as precise.", ""]
    # tissue_groups, not a literal section list -- see the note above; a hardcoded
    # ["A","B","C","D"] yields an EMPTY table on any differently-named acquisition.
    t4 = fw_df[fw_df.group.isin(tissue_groups)].groupby("ion").agg(
        target_mz=("target_mz", "first"),
        fwhm_da=("fwhm_da", "median"),
        R=("resolving_power", "median"),
        pts=("pts_across_fwhm", "median")).sort_values("target_mz")
    L.append("| ion | target m/z | FWHM (Da) | resolving power | pts across FWHM |")
    L.append("|---|---|---|---|---|")
    for ion, r in t4.iterrows():
        L.append(f"| {ion} | {r.target_mz:.4f} | "
                 f"{r.fwhm_da:.5f} | **{r.R:,.0f}** | {r.pts:.0f} |"
                 if np.isfinite(r.R) else
                 f"| {ion} | {r.target_mz:.4f} | not measurable | — | — |")
    if has_blank:
        L += ["", "## Blank-derived detection limit", "",
              f"Blank = the {nmat}-frame bare-matrix square, summed.", "",
              f"- baseline median **{med:,.0f}**, robust sigma (1.4826*MAD) **{sigma:,.0f}**",
              f"- **LOD = median + 3 sigma = {lod:,.0f}** (summed); per frame {lod/nmat:,.1f}",
              f"- **LOQ = median + 10 sigma = {loq:,.0f}** (summed); per frame {loq/nmat:,.1f}",
              "", "| ion | tissue/frame | matrix/frame | SNR vs blank | above LOD |",
              "|---|---|---|---|---|"]
        for _, r in snr_df.iterrows():
            L.append(f"| {r.ion} | {r.tissue_per_frame:,.0f} | {r.matrix_per_frame:,.0f} | "
                     f"**{r.snr_vs_blank:,.1f}** | {'yes' if r.above_LOD else '**NO**'} |")
    else:
        L += ["", "## Blank-derived detection limit", "",
              "NOT COMPUTED — this acquisition has no bare-matrix region, so no blank",
              "exists. Another acquisition's blank is not a valid substitute: the LOD",
              "depends on this run's matrix, laser and tuning.", ""]
    L += ["", "## Saturation", "",
          f"- `DigitizerFullScale` = {full_scale}; `DigitizerType` = {meta.get('DigitizerType','?')}",
          f"- {n_fr:,} frames; max `MaxIntensity` = {max_int:,.0f}",
          f"- {at_max:,} frames ({100*at_max/n_fr:.3f}%) sit within 0.1% of that maximum",
          "",
          "A cluster of frames pinned at an identical maximum indicates clipping; a",
          "smooth tail does not. This is a screen on the recorded maximum, and the",
          "instrument also applies its own `DigitizerSaturationHandling` correction.", ""]
    p = outdir / "notes" / "QC_01_resolving_power_lod_saturation.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    print(f"wrote {outdir/'data'/'qc_resolving_power.csv'}")
    if has_blank:
        print(f"wrote {outdir/'data'/'qc_blank_snr_lod.csv'}")

    np.savez_compressed(outdir / "data" / "qc_aggregated_profiles.npz",
                        mz=mz_axis, **{f"spec_{k}": v["spec"] for k, v in groups.items()},
                        n_frames=json.dumps({k: v["n"] for k, v in groups.items()}))
    print(f"wrote {outdir/'data'/'qc_aggregated_profiles.npz'} "
          "(aggregated profile spectra, for the matrix noise-floor question)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
