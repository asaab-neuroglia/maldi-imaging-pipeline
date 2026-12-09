#!/usr/bin/env python3
"""Ion-image panel for ONE imzML (a single-section slide or one converted run).

Generic replacement for the per-run hardwired extractors (one script per run):
takes the imzML, the run's MEASURED median m/z offset (from diagnose_mass_accuracy.py --
never inherited from another run) and a panel of metabolite names from
config/metabolite_list_pipeline.xlsx, extracts each at the offset-recentred m/z with a
+-tol window in one pass (shared/lib/core/ion_image.extract_ion_images), and writes one wide CSV
(x, y, x_um, y_um, one column per ion) for scripts/onboarding/plot_ion_panel_single.R.

    venv/bin/python shared/scripts/onboarding/extract_ion_panel_single.py \
        --imzml <run>_rms.imzML --offset-ppm -5.61 --outdir outputs/acquisitions/<id>/data \
        --ions "Lactate,Taurine,Glutamate,N-Acetylaspartic acid,Glucose+Cl,Glutathione,Inosine,Citrate"

Ion syntax: an exact Name from the list, else a distinctive substring/regex (case-insensitive);
append "+Cl" for the
[M+Cl]- adduct, otherwise [M-H]-. A name matching no row or several rows is an error, not a
guess. Compute only; the figure is made in R.
"""
import argparse, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from pyimzml.ImzMLParser import ImzMLParser

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT / "shared" / "lib"))
from core.ion_image import extract_ion_images  # noqa: E402

PROTON, CL = 1.007276, 34.969402
DEFAULT_IONS = ("Glucose+Cl,Lactate,Pyruvate,Isocitric acid / Citric acid / Citrate / Isocitrate,"
                "Succinic acid / succinate,Malic acid / malate,a-ketoglutarate / \u03b1-Ketoglutaric acid,"
                "Glutamate / L-Glutamic acid / N-Acetyl-L-serine,Glutamine / L-Glutamine,Dimethylglycine / GABA,"
                "Aspartate / L-Aspartic acid,N-Acetylaspartic acid,Taurine,Glutathione,"
                "dGMP / Adenosine monophosphate / AMP,Creatine")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--imzml", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--offset-ppm", type=float, required=True,
                    help="median (observed - theoretical) ppm of THIS run, from diagnose_mass_accuracy.py")
    ap.add_argument("--tol-ppm", type=float, default=10.0)
    ap.add_argument("--pixel-um", type=float, default=20.0)
    ap.add_argument("--ions", default=DEFAULT_IONS)
    ap.add_argument("--name", default=None, help="output stem (default: imzML stem)")
    ap.add_argument("--extra-mz", default=None,
                    help="comma list of label=mz for ions NOT in the pipeline list (e.g. matrix ions "
                         "'nedc_185=185.1084'); extracted as given (already an ion m/z), same offset/window")
    a = ap.parse_args()

    mlist = pd.read_excel(PROJECT / "config/metabolite_list_pipeline.xlsx")
    panel = []
    for tok in [t.strip() for t in a.ions.split(",") if t.strip()]:
        chloride = tok.endswith("+Cl")
        rgx = tok[:-3] if chloride else tok
        names = mlist["Name"].astype(str)
        hit = mlist[names.str.lower() == rgx.lower()]            # exact name first
        if len(hit) == 0:                                         # else a distinctive substring/regex
            hit = mlist[names.str.contains(rgx, case=False, regex=True, na=False)]
        if len(hit) != 1:
            sys.exit(f"ion {tok!r}: {len(hit)} rows match {rgx!r} in the pipeline list -> "
                     f"{list(hit['Name'])[:5]}; refine the name")
        neutral = float(hit.iloc[0]["mz"])
        mz = neutral + CL if chloride else neutral - PROTON
        col = re.sub(r"[^a-z0-9]+", "_", hit.iloc[0]["Name"].lower()).strip("_") + ("_mcl" if chloride else "_mh")
        panel.append((col, hit.iloc[0]["Name"], "[M+Cl]-" if chloride else "[M-H]-", mz))

    for tok in [t.strip() for t in (a.extra_mz or "").split(",") if t.strip()]:
        label, mz = tok.split("=", 1)
        col = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        panel.append((col, label, "(as given)", float(mz)))

    parser = ImzMLParser(a.imzml)
    coords = parser.coordinates
    xs = np.array([c[0] for c in coords]); ys = np.array([c[1] for c in coords])

    class _DS:
        pass
    ds = _DS(); ds.parser = parser; ds.xs = xs; ds.ys = ys
    ds.n_pixels = len(coords); ds.height = int(ys.max()); ds.width = int(xs.max())

    targets = [mz * (1 + a.offset_ppm / 1e6) for *_, mz in panel]
    print(f"{len(coords):,} pixels; extracting {len(panel)} ions at offset {a.offset_ppm:+.2f} ppm, +-{a.tol_ppm} ppm:")
    for (col, name, adduct, mz), t in zip(panel, targets):
        print(f"  {name:24s} {adduct:8s} theo {mz:.4f} -> extract @ {t:.4f}")
    images, _ = extract_ion_images(ds, targets, tolerance_ppm=a.tol_ppm)

    out = pd.DataFrame({"x": xs, "y": ys,
                        "x_um": (xs - xs.min()) * a.pixel_um, "y_um": (ys - ys.min()) * a.pixel_um})
    rows, cols = ys - 1, xs - 1
    for i, (col, *_) in enumerate(panel):
        out[col] = images[i, rows, cols]
    outdir = Path(a.outdir); outdir.mkdir(parents=True, exist_ok=True)
    stem = a.name or Path(a.imzml).stem
    csv = outdir / f"ion_panel_{stem}.csv"
    out.to_csv(csv, index=False)
    meta = pd.DataFrame([{"column": c, "name": n, "adduct": ad, "theoretical_mz": mz,
                          "extracted_mz": t, "offset_ppm": a.offset_ppm, "tol_ppm": a.tol_ppm,
                          "coverage_pct": 100 * float(np.mean(out[c] > 0)),
                          "median_nonzero": float(np.median(out[c][out[c] > 0])) if (out[c] > 0).any() else 0.0}
                         for (c, n, ad, mz), t in zip(panel, targets)])
    meta.to_csv(outdir / f"ion_panel_{stem}.ions.csv", index=False)
    print(f"\nwrote {csv} ({len(out):,} px) + .ions.csv")
    for r in meta.itertuples():
        print(f"  {r.name:24s} coverage {r.coverage_pct:5.1f}%  median(>0) {r.median_nonzero:8.0f}")


if __name__ == "__main__":
    main()
