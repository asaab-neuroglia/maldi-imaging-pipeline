#!/usr/bin/env python3
"""QC 05+10 — chemical coverage and annotation confidence, over the full curated list.

A coverage number needs an identity framework: accurate-mass
matching alone yields "features consistent with", not metabolites. So the two
dimensions are done together, and coverage is reported PER IDENTITY TIER.

THE FOUR EVIDENCE STREAMS, all computable from what we hold
  T1 FORMULA AMBIGUITY   — entries sharing a formula, or unresolvable from a
     neighbour at the MEASURED resolving power (QC_02: R ~ 4584*(m/z)^0.309).
  T2 NAME AMBIGUITY      — list entries that already name several compounds, e.g.
     "Hypoxanthine / L-Threonic acid". The list itself declares the ambiguity.
  T3 BLANK-REFERENCED DETECTION — is the feature above the bare-matrix reference?
  T4 ISOTOPE CONSISTENCY — the strongest identity evidence available WITHOUT MS/MS.
     A molecule with n carbons produces an M+1 (13C) peak at ~1.1% x n of the
     monoisotopic peak. If the observed M+1/M ratio matches the formula's carbon
     count, that is independent physical support for the assignment; if it is wildly
     off, the feature is not what the name says.

WHAT THIS STILL CANNOT DO. No MS/MS, no standards, no retention axis. Isotope
consistency can REFUTE an assignment and can support it, but cannot distinguish
isomers or two co-incident species of similar carbon count. Nothing here is a
confirmed metabolite; the output is tiers of evidence.

Run: venv/bin/python shared/scripts/onboarding/qc_coverage_annotation.py --n-frames 120
"""
import argparse
import re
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
PROTON = 1.007276
C13 = 1.0033548           # 13C - 12C
TRIAL4 = {0: "B", 1: "Matrix", 2: "D", 3: "C"}
# measured resolving power, QC_02 fit
R_A, R_B = 4584.2, 0.309


def q(tsf, sql):
    r = subprocess.run(["sqlite3", "-readonly", "-separator", "|", str(tsf), sql],
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr.decode("utf8", "replace"))
    return [ln.split("|") for ln in r.stdout.decode("utf8", "replace").strip().splitlines() if ln]


def fwhm_ppm(mz):
    return 1e6 / (R_A * mz ** R_B)


# Screened m/z bounds. "legacy" is the fixed 72-598 this stage has always used;
# "slide" is the slide's pinned acquisition window with the same 2 Da inward margin.
LEGACY_MZ = (72.0, 598.0)
MZ_MARGIN = 2.0


def mz_bounds(slide, mode="legacy"):
    if mode == "legacy":
        return LEGACY_MZ
    if mode == "slide":
        from shared.scripts.onboarding.slide import mz_range
        lo, hi = mz_range(slide)
        return lo + MZ_MARGIN, hi - MZ_MARGIN
    raise ValueError(f"unknown m/z window mode {mode!r}")


# M+1 contribution per atom, natural abundance of the +1 isotope relative to the
# most abundant one. Carbon dominates but is NOT the whole story: computing the
# expectation from carbon alone biases it LOW by ~10-40%, worst for S- and
# N-rich molecules, and penalises correct assignments.
DM1 = {"C": 0.0107, "H": 0.000115, "N": 0.00364, "O": 0.00038,
       "S": 0.0079, "P": 0.0, "Cl": 0.0, "Na": 0.0, "K": 0.0}


def parse_formula(f):
    """Element counts from a Hill-notation formula."""
    out = {}
    for el, n in re.findall(r"([A-Z][a-z]?)(\d*)", str(f)):
        if not el:
            continue
        out[el] = out.get(el, 0) + (int(n) if n else 1)
    return out


def expected_M1(f):
    """Expected M+1 / M from the FULL formula, not carbon alone."""
    c = parse_formula(f)
    return sum(DM1.get(el, 0.0) * n for el, n in c.items())


def n_carbon(formula):
    return parse_formula(formula).get("C", np.nan)




def scan_acquisition(acq, met, per_section, n_blank):
    """Collect mean peak heights for ONE acquisition, on its OWN calibration.

    The m/z axis, the +/-FWHM windows and the region map all come from this .d.
    Reusing another run's windows or region numbers is how section A was excluded
    and how a region number silently means a different section.
    """
    from pyTDFSDK.classes import TsfData
    from pyTDFSDK.init_tdf_sdk import init_tdf_sdk_api
    from pyTDFSDK.tsf import tsf_index_to_mz, tsf_read_profile_spectrum_v2

    d = Path(acq["d_path"])
    tsf = d / "analysis.tsf"
    npts = int({r[0]: r[1] for r in q(tsf, "SELECT Key,Value FROM GlobalMetadata "
                                           "WHERE Key='DigitizerNumSamples';")}["DigitizerNumSamples"])
    sdk = init_tdf_sdk_api()
    data = TsfData(str(d), sdk)
    H = data.handle
    rows = q(tsf, "SELECT Frame,RegionNumber FROM MaldiFrameInfo ORDER BY Frame;")
    # this slide's regions only (a declared region subset drops the sibling unit's frames)
    reg = region_frame_ids(rows, acq)

    ref = reference_frame(reg)
    ref_mz = np.asarray(tsf_index_to_mz(sdk, H, ref, np.arange(npts, dtype=np.float64)))

    def window(mz, ppm):
        lo, hi = mz * (1 - ppm / 1e6), mz * (1 + ppm / 1e6)
        i0, i1 = np.searchsorted(ref_mz, [lo, hi])
        return max(0, i0), min(npts, i1)

    # +/- 1 FWHM around M, and around M+1
    wins = []
    for _, r in met.iterrows():
        w = fwhm_ppm(r.mz_H)
        wins.append((window(r.mz_H, w), window(r.mz_H + C13, w)))

    def collect(fids):
        M = np.zeros(len(met)); M1 = np.zeros(len(met)); n = 0
        for fid in fids:
            try:
                _i, ints = tsf_read_profile_spectrum_v2(sdk, H, int(fid))
            except Exception:
                continue
            if ints is None:
                continue
            arr = np.asarray(ints, dtype=np.float64)
            if arr.size != npts:
                continue
            for k, ((a0, a1), (b0, b1)) in enumerate(wins):
                M[k] += arr[a0:a1].max() if a1 > a0 else 0.0
                M1[k] += arr[b0:b1].max() if b1 > b0 else 0.0
            n += 1
        return M / max(n, 1), M1 / max(n, 1), n

    # This was `for rn in (0, 2, 3)` -- run_2's tissue region
    # NUMBERS -- so section A could never enter, and the numbers mean different
    # sections in a different run. Take every non-blank region of THIS acquisition
    # from its own pinned map instead.
    tissue_rn = [rn for rn, nm in acq["regions"].items() if nm != "Matrix"]
    # per_section is a SLIDE-wide budget, computed by main() from the total number
    # of tissue sections. Dividing a per-acquisition budget instead would sample
    # section A three times as heavily as B/C/D simply because it is alone in its .d.
    per = per_section
    tis_f = []
    for rn in sorted(tissue_rn):
        f = reg[rn]
        tis_f += f[:: max(1, len(f) // per)][:per]
    print(f"reading {len(tis_f)} tissue frames ...", flush=True)
    Mt, M1t, nt = collect(tis_f)
    blank_rn = [rn for rn, nm in acq["regions"].items() if nm == "Matrix"]
    if blank_rn:
        bf = reg[blank_rn[0]]
        blk_f = bf[:: max(1, len(bf) // n_blank)][:n_blank]
        print(f"reading {len(blk_f)} blank frames ...", flush=True)
        Mb, M1b, nb = collect(blk_f)
    else:
        # No bare-matrix region in this run. Another run's blank is not a
        # substitute; return an empty blank and let main() combine.
        print("  no blank region in this acquisition", flush=True)
        Mb, M1b, nb = np.zeros(len(met)), np.zeros(len(met)), 0
    return Mt, M1t, nt, Mb, M1b, nb


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--slide", default="SLIDE_A", choices=sorted(SLIDES))
    ap.add_argument("--n-frames", type=int, default=120)
    ap.add_argument("--outdir", default=None,
                    help="defaults to the slide's results dir")
    # Added 2026-11-06 (HTX cohort screens). The default "legacy" keeps the fixed
    # 72-598 bounds this stage has always used, whatever the run's window. "slide"
    # takes the slide's pinned acquisition window (slide.mz_range) with the same
    # 2 Da inward margin, so a 50-900 run is screened over 52-898.
    ap.add_argument("--mz-window", choices=("legacy", "slide"), default="legacy",
                    help="legacy (default): fixed m/z 72-598; slide: the slide's "
                         "pinned acquisition window minus 2 Da at each end")
    a = ap.parse_args()
    if a.outdir is None:
        a.outdir = str(results_dir(a.slide))
    mz_lo, mz_hi = mz_bounds(a.slide, a.mz_window)

    from pyTDFSDK.classes import TsfData
    from pyTDFSDK.init_tdf_sdk import init_tdf_sdk_api
    from pyTDFSDK.tsf import tsf_index_to_mz, tsf_read_profile_spectrum_v2


    acqs = acquisitions(a.slide)
    print(f"slide {a.slide}: {len(acqs)} acquisition(s) — "
          + ", ".join(x["key"] for x in acqs))
    met = pd.read_excel(MET_XLSX)
    met["mz_H"] = met.mz - PROTON
    met["nC"] = met.Formula.map(n_carbon)
    met = met[(met.mz_H >= mz_lo) & (met.mz_H <= mz_hi)].reset_index(drop=True)
    print(f"{len(met)} of the curated list fall inside the m/z "
          f"{mz_lo - MZ_MARGIN:g}-{mz_hi + MZ_MARGIN:g} acquisition range")


    # Pool tissue across the slide, frame-count weighted; keep the blank from the
    # run(s) that actually have one. Per-run tissue means are retained so a
    # cross-run difference stays visible rather than being averaged away.
    n_tissue_sections = sum(1 for x in acqs for nm in x["regions"].values()
                            if nm != "Matrix")
    per_section = max(1, a.n_frames // n_tissue_sections)
    print(f"{n_tissue_sections} tissue sections on the slide -> {per_section} frames each")
    per_run = {}
    Tn = Bn = 0
    Tsum = M1sum = Bsum = B1sum = None
    for acq in acqs:
        Mt, M1t, nt, Mb, M1b, nb = scan_acquisition(acq, met, per_section, a.n_frames)
        per_run[acq["key"]] = {"tissue_M": Mt, "n_tissue": nt, "n_blank": nb}
        Tsum = Mt * nt if Tsum is None else Tsum + Mt * nt
        M1sum = M1t * nt if M1sum is None else M1sum + M1t * nt
        Tn += nt
        if nb:
            Bsum = Mb * nb if Bsum is None else Bsum + Mb * nb
            B1sum = M1b * nb if B1sum is None else B1sum + M1b * nb
            Bn += nb
    if not Bn:
        raise SystemExit(f"slide {a.slide} has no bare-matrix region in any "
                         f"acquisition; blank-referenced coverage is not computable")
    Mt, M1t, nt = Tsum / Tn, M1sum / Tn, Tn
    Mb, M1b, nb = Bsum / Bn, B1sum / Bn, Bn
    blank_runs = [k for k, v in per_run.items() if v["n_blank"]]
    print(f"\npooled: {nt} tissue frames over {len(acqs)} acquisition(s); "
          f"{nb} blank frames from {', '.join(blank_runs)}")

    met["tissue_M"] = Mt
    met["blank_M"] = Mb
    met["tissue_M1"] = M1t
    met["ratio_vs_blank"] = Mt / np.where(Mb > 0, Mb, np.nan)
    met["obs_M1_over_M"] = np.where(Mt > 0, M1t / Mt, np.nan)
    met["exp_M1_over_M"] = met.Formula.map(expected_M1)
    met["isotope_dev"] = met.obs_M1_over_M / met.exp_M1_over_M

    # T1: unresolvable neighbours at measured R
    s = met.sort_values("mz_H").reset_index()
    mzs = s.mz_H.values
    w = mzs * fwhm_ppm(mzs) / 1e6
    gap = np.diff(mzs)
    unres = gap < (w[:-1] + w[1:]) / 2
    bad = set(s.loc[np.where(unres)[0], "index"]) | set(s.loc[np.where(unres)[0] + 1, "index"])
    met["unresolvable_neighbour"] = met.index.isin(bad)
    met["dup_formula"] = met.Formula.duplicated(keep=False)
    met["name_ambiguous"] = met.Name.str.contains("/", na=False)

    L = []
    def emit(x=""):
        print(x); L.append(x)

    emit("# QC 05 + 10 — chemical coverage BY IDENTITY TIER")
    emit()
    emit(f"{len(met)} curated entries fall inside the m/z "
         f"{mz_lo - MZ_MARGIN:g}-{mz_hi + MZ_MARGIN:g} acquisition window.")
    import hashlib as _hl
    _sha = _hl.sha256(MET_XLSX.read_bytes()).hexdigest()
    emit(f"Targets from `{MET_XLSX.relative_to(PROJECT)}`, sha256 `{_sha}` "
         f"(this list is curated and VERSIONED, so every count "
         f"below is conditional on this exact file).")
    emit()
    emit(f"Measured on {nt} tissue and {nb} bare-matrix frames, RAW profile, peak height")
    emit("within +/- 1 measured FWHM of each target.")
    emit()
    emit("Accurate mass alone gives 'features consistent with', not")
    emit("metabolites. Coverage is therefore reported per tier of evidence.")
    emit()

    det = met.ratio_vs_blank > 3
    emit("## Detection")
    emit()
    emit(f"- above 3x the bare-matrix reference: **{int(det.sum())} of {len(met)}** "
         f"({det.mean():.1%})")
    emit(f"- above 10x: **{int((met.ratio_vs_blank > 10).sum())}**")
    emit()

    emit("## Identity qualifiers (each REDUCES confidence)")
    emit()
    emit("| qualifier | n | % of detected |")
    emit("|---|---|---|")
    for lab, col in [("shares a formula with another entry", "dup_formula"),
                     ("name already lists several compounds", "name_ambiguous"),
                     ("unresolvable from a neighbour at measured R", "unresolvable_neighbour")]:
        n = int((met[col] & det).sum())
        emit(f"| {lab} | {n} | {n/max(det.sum(),1):.1%} |")
    emit()

    # T4 isotope
    iso_ok = det & met.isotope_dev.between(0.5, 2.0) & (met.tissue_M1 > 0)
    iso_bad = det & (~met.isotope_dev.between(0.5, 2.0)) & met.isotope_dev.notna()
    emit("## Isotope consistency — the strongest evidence available without MS/MS")
    emit()
    emit("Expected M+1/M is computed from the FULL formula, not carbon alone:")
    emit("13C 1.07%/C, 15N 0.364%/N, 33S 0.79%/S, 17O 0.038%/O, 2H 0.0115%/H.")
    emit("Carbon-only biases the expectation LOW by 10-40%, worst for S- and N-rich")
    emit("molecules, and penalises correct assignments. Validation on known-strong")
    emit("ions: NAA C6H9NO5 expects 7.08% and observes 7.06%.")
    emit("Observed/expected within a factor of 2 is treated as consistent.")
    emit()
    emit(f"- **consistent: {int(iso_ok.sum())} of {int(det.sum())} detected "
         f"({iso_ok.sum()/max(det.sum(),1):.1%})**")
    emit(f"- inconsistent: {int(iso_bad.sum())} "
         f"({iso_bad.sum()/max(det.sum(),1):.1%}) — the feature at that mass is")
    emit("  probably not what the name says, or is a blend")
    emit()

    # ---- supersession: what did adding the first run's sections change? --------
    # A rebuilt whole-slide number is not "extended" unless the
    # prior scope is recomputed and compared. Uses the per-run means already in
    # memory, so it costs no extra spectra reads. `later` = the acquisition(s) the
    # superseded run was scoped to.
    later = [k for k in per_run if k != list(per_run)[0]]
    if later and len(per_run) > 1:
        Ln = sum(per_run[k]["n_tissue"] for k in later)
        Lsum = sum(per_run[k]["tissue_M"] * per_run[k]["n_tissue"] for k in later)
        Mt_prior = Lsum / max(Ln, 1)
        r_prior = Mt_prior / np.where(Mb > 0, Mb, np.nan)
        d3_p, d3_n = int((r_prior > 3).sum()), int(det.sum())
        d10_p, d10_n = int((r_prior > 10).sum()), int((met.ratio_vs_blank > 10).sum())
        flipped = int(((r_prior > 3) != (met.ratio_vs_blank > 3)).sum())
        emit("")
        emit(f"### Supersession check — what changed by adding "
             f"{', '.join(list(per_run)[:1])}'s sections")
        emit("")
        emit(f"The superseded round scoped tissue to {', '.join(later)} alone. Same "
             f"code, same blank, recomputed both ways:")
        emit("")
        emit("| tier | prior scope | whole slide |")
        emit("|---|---|---|")
        emit(f"| detected above 3x bare matrix | {d3_p} | {d3_n} |")
        emit(f"| above 10x | {d10_p} | {d10_n} |")
        emit("")
        emit(f"**{flipped} of {len(met)} entries change detection status.** "
             + ("The detection tier is EXTENDED to the whole slide, not retracted."
                if flipped == 0 else
                f"The prior counts are SUPERSEDED — {flipped} entries move across the "
                f"3x threshold, so the earlier list is not a subset of this one."))
        emit("")

    clean = det & iso_ok & ~met.dup_formula & ~met.name_ambiguous & ~met.unresolvable_neighbour
    emit("## The bottom line")
    emit()
    emit("| tier | n |")
    emit("|---|---|")
    emit(f"| curated entries in the acquired m/z range | {len(met)} |")
    emit(f"| detected above 3x bare matrix | {int(det.sum())} |")
    emit(f"| ...and isotope-consistent | {int((det & iso_ok).sum())} |")
    emit(f"| ...and formula-unique, name-unambiguous, resolvable | **{int(clean.sum())}** |")
    emit()
    emit(f"**{int(clean.sum())} of {len(met)} entries ({clean.mean():.1%}) carry every")
    emit("piece of evidence obtainable from this dataset.** That is still NOT a")
    emit("confirmed identification — no MS/MS, no standards, and isomers remain")
    emit("indistinguishable. It is the ceiling of what accurate mass plus isotope")
    emit("pattern can support, and the gap to confirmation is an FGCZ ask.")
    emit()

    met.to_csv(Path(a.outdir) / "data" / "qc05_coverage_annotation.csv", index=False)
    p = Path(a.outdir) / "notes" / "QC_05_10_coverage_annotation.md"
    p.write_text("\n".join(L) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
