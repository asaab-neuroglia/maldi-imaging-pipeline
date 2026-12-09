#!/usr/bin/env python3
"""Annotate the matrix-only (off-tissue) mean spectrum: what is the NEDC background made of?

For each section: pool the centroid peaks of the off-tissue pixels (matrix on bare ITO), build
a peak table (intensity-weighted m/z, mean intensity, pixel frequency), and test a library of
candidate anions -- metal chlorides (the 2-Da-spaced clusters are chlorine isotope patterns),
inorganic anions, NEDC-derived ions -- by exact mass (+-tol ppm on the base peak) AND by the
cosine similarity between the predicted and observed isotope pattern. An assignment is reported
only when both agree. Compute only; figure = plot_matrix_spectra.R.

OUTPUT <outdir>/matrix_spectrum_<label>.csv       binned mean spectrum (0.002 Da) for plotting
       <outdir>/matrix_peaks_annotated.csv        section, mz, mean, freq, assignment, ppm, pattern_cos
"""
import argparse, itertools, sys
from pathlib import Path
import numpy as np
import pandas as pd
from pyimzml.ImzMLParser import ImzMLParser

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shared" / "scripts" / "onboarding"))
from qc_matrix_texture_compare import tissue_mask  # noqa: E402

E = 0.000548580
ISO = {  # (mass, abundance)
    "H": [(1.007825, 0.99988), (2.014102, 0.00012)], "C": [(12.0, 0.9893), (13.003355, 0.0107)],
    "N": [(14.003074, 0.99636), (15.000109, 0.00364)], "O": [(15.994915, 0.99757), (16.999132, 0.00038), (17.999160, 0.00205)],
    "S": [(31.972071, 0.9499), (32.971459, 0.0075), (33.967867, 0.0425), (35.967081, 0.0001)], "P": [(30.973762, 1.0)],
    "Cl": [(34.968853, 0.7576), (36.965903, 0.2424)], "Na": [(22.989769, 1.0)], "K": [(38.963707, 0.9326), (40.961826, 0.0673)],
    "In": [(112.904062, 0.0429), (114.903878, 0.9571)], "Sn": [(111.904825, 0.0097), (113.902780, 0.0066), (114.903345, 0.0034),
           (115.901743, 0.1454), (116.902954, 0.0768), (117.901607, 0.2422), (118.903311, 0.0859), (119.902202, 0.3258),
           (121.903444, 0.0463), (123.905277, 0.0579)],
    "Fe": [(53.939609, 0.05845), (55.934936, 0.91754), (56.935393, 0.02119), (57.933274, 0.00282)],
    "Cu": [(62.929598, 0.6915), (64.927790, 0.3085)], "Zn": [(63.929142, 0.4917), (65.926034, 0.2773), (66.927128, 0.0404), (67.924845, 0.1845), (69.925319, 0.0061)],
    "Ni": [(57.935342, 0.6808), (59.930786, 0.2622), (60.931056, 0.0114), (61.928345, 0.0363), (63.927967, 0.0093)],
    "Al": [(26.981539, 1.0)], "Ca": [(39.962591, 0.9694), (41.958618, 0.0065), (43.955482, 0.0209)], "Mg": [(23.985042, 0.7899), (24.985837, 0.1000), (25.982593, 0.1101)],
}


def pattern(formula, charge=-1, keep=1e-3):
    """Isotopologue list [(mz, rel)] for a formula dict, by convolution; rel to the most abundant."""
    dist = {0.0: 1.0}
    for el, n in formula.items():
        for _ in range(n):
            new = {}
            for m, p in dist.items():
                for im, ip in ISO[el]:
                    k = round(m + im, 4); new[k] = new.get(k, 0) + p * ip
            # merge within 0.002 and prune
            items = sorted(new.items()); dist = {}
            for m, p in items:            # isotopologues closer than 6 mDa are one peak at this resolution:
                if dist and abs(m - list(dist)[-1]) < 0.006:   # merge at the intensity-weighted m/z
                    last = list(dist)[-1]; pl = dist.pop(last)
                    dist[(last * pl + m * p) / (pl + p)] = pl + p
                else:
                    dist[m] = p
            mx = max(dist.values()); dist = {m: p for m, p in dist.items() if p > keep * mx}
    mx = max(dist.values())
    return sorted(((m + E * (-charge), p / mx) for m, p in dist.items()), key=lambda t: t[0])


def library():
    L = {}
    metals = ["In", "Fe", "Sn", "Cu", "Zn", "Ni", "Al", "Ca", "Mg"]
    for M in metals:
        for n in (2, 3, 4):
            L[f"[{M}Cl{n}]-"] = {M: 1, "Cl": n}
        L[f"[{M}Cl3+HCl]-"] = {M: 1, "Cl": 4, "H": 1}
        L[f"[{M}OCl2]-"] = {M: 1, "O": 1, "Cl": 2}
        L[f"[{M}OHCl3]-"] = {M: 1, "O": 1, "H": 1, "Cl": 3}
        L[f"[{M}Cl3+C2H2]-"] = {M: 1, "Cl": 3, "C": 2, "H": 2}
        L[f"[{M}Cl4+C2H2]-"] = {M: 1, "Cl": 4, "C": 2, "H": 2}
        L[f"[{M}Cl4+HCl]-"] = {M: 1, "Cl": 5, "H": 1}
    for A in ("Na", "K"):
        L[f"[{A}Cl2]-"] = {A: 1, "Cl": 2}; L[f"[{A}2Cl3]-"] = {A: 2, "Cl": 3}
    L["[NaKCl3]-"] = {"Na": 1, "K": 1, "Cl": 3}
    L["HSO4-"] = {"H": 1, "S": 1, "O": 4}; L["H2PO4-"] = {"H": 2, "P": 1, "O": 4}; L["Cl3-"] = {"Cl": 3}
    L["[NEDC-H]- C12H13N2"] = {"C": 12, "H": 13, "N": 2}; L["[NEDC+Cl]- C12H14N2Cl"] = {"C": 12, "H": 14, "N": 2, "Cl": 1}
    L["[NEDC+HCl+Cl]-"] = {"C": 12, "H": 15, "N": 2, "Cl": 2}; L["[2NEDC-H]-"] = {"C": 24, "H": 27, "N": 4}
    L["[naphthylamine-H]- C10H8N"] = {"C": 10, "H": 8, "N": 1}
    return {k: pattern(v) for k, v in L.items()}


def peak_table(parser, idx, lo=70.0, hi=600.0, binw=0.003):
    nb = int((hi - lo) / binw) + 1
    acc = np.zeros(nb); wmz = np.zeros(nb); cnt = np.zeros(nb)
    for i in idx:
        mz, it = parser.getspectrum(i); mz = np.asarray(mz); it = np.asarray(it, float)
        b = ((mz - lo) / binw).astype(int); ok = (b >= 0) & (b < nb)
        np.add.at(acc, b[ok], it[ok]); np.add.at(wmz, b[ok], it[ok] * mz[ok]); np.add.at(cnt, b[ok], 1)
    mean = acc / len(idx)
    # peaks = local maxima over +-2 bins, m/z = intensity-weighted centre of the +-1 window
    peaks = []
    for b in np.where(mean > 0)[0]:
        w = mean[max(0, b - 2):b + 3]
        if mean[b] == w.max() and mean[b] > 0:
            sl = slice(max(0, b - 1), b + 2)
            m = wmz[sl].sum() / max(acc[sl].sum(), 1e-9); f = cnt[sl].max() / len(idx)
            peaks.append((m, mean[sl].sum(), f))
    P = pd.DataFrame(peaks, columns=["mz", "mean", "freq"]).sort_values("mean", ascending=False)
    spec = pd.DataFrame({"mz": lo + np.arange(nb) * binw, "mean": mean})
    return P, spec


def annotate(P, lib, tol_ppm=10.0):
    mz = P.mz.values; inten = P["mean"].values
    def obs_at(m):
        d = np.abs(mz - m) / m * 1e6; j = int(np.argmin(d))
        return (inten[j], mz[j]) if d[j] <= tol_ppm else (0.0, np.nan)
    out = []
    for name, pat in lib.items():
        base_mz = max(pat, key=lambda t: t[1])[0]
        ob, om = obs_at(base_mz)
        if ob <= 0:
            continue
        pred = np.array([p for _, p in pat]); obs = np.array([obs_at(m)[0] for m, _ in pat])
        cos = float(obs @ pred / (np.linalg.norm(obs) * np.linalg.norm(pred) + 1e-12))
        out.append(dict(assignment=name, base_mz_theory=base_mz, base_mz_obs=om, ppm=(om - base_mz) / base_mz * 1e6,
                        base_intensity=ob, pattern_cos=cos, n_isotopologues=len(pat)))
    return pd.DataFrame(out).sort_values("base_intensity", ascending=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--section", action="append", required=True, help="LABEL=<panel.csv>:<imzML>")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--tol-ppm", type=float, default=10.0)
    ap.add_argument("--min-cos", type=float, default=0.90)
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    lib = library(); rows = []
    for spec_ in a.section:
        label, files = spec_.split("=", 1); pf, imz = files.split(":", 1)
        df = pd.read_csv(pf); tcols = [c for c in df.columns if c not in ("x", "y", "x_um", "y_um")]
        acq, mask, _, _ = tissue_mask(df, tcols)
        parser = ImzMLParser(imz); coords = np.array([(c[0], c[1]) for c in parser.coordinates])
        off = np.where(~mask[coords[:, 1], coords[:, 0]])[0]
        P, spec = peak_table(parser, off)
        tag = label.replace(" ", "_").replace("(", "").replace(")", "")
        spec.to_csv(out / f"matrix_spectrum_{tag}.csv", index=False)
        A = annotate(P, lib, a.tol_ppm)
        good = A[A.pattern_cos >= a.min_cos]
        print(f"\n=== {label}: {len(off):,} off-tissue px; {len(P)} peaks; assignments with |ppm|<={a.tol_ppm} and pattern cos>={a.min_cos}:")
        for r in good.itertuples():
            print(f"  {r.assignment:28s} {r.base_mz_obs:9.4f} ({r.ppm:+5.1f} ppm)  cos {r.pattern_cos:.3f}  I {r.base_intensity:9.0f}")
        top = P.head(40).copy(); top["section"] = label
        # attach best assignment per top peak
        def best(m):
            d = A[(np.abs(A.base_mz_obs - m) < 1e-6)]
            return (d.iloc[0].assignment, d.iloc[0].pattern_cos, d.iloc[0].ppm) if len(d) else ("", np.nan, np.nan)
        top[["assignment", "pattern_cos", "ppm"]] = [best(m) for m in top.mz]
        rows.append(top)
        print("  top-15 peaks:")
        for r in top.head(15).itertuples():
            print(f"    {r.mz:9.4f}  I {r.mean:9.0f}  freq {r.freq:4.2f}  {r.assignment} {'' if np.isnan(r.pattern_cos) else f'cos {r.pattern_cos:.2f}'}")
    pd.concat(rows).to_csv(out / "matrix_peaks_annotated.csv", index=False)
    print(f"\nwrote {out}/matrix_peaks_annotated.csv + matrix_spectrum_<label>.csv")


if __name__ == "__main__":
    main()
