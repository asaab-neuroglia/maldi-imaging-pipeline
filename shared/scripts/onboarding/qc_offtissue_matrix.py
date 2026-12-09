#!/usr/bin/env python3
"""Matrix-only QC: the acquired pixels OUTSIDE the tissue are matrix on bare ITO — a direct
read of the sprayer's output with no tissue in the way. Compute only; figure = R
(plot_offtissue_matrix.R). Also the natural tool for a blank-slide spray test (all pixels
are off-tissue then; pass --all-off-tissue).

INPUT  per section: the tissue-ion panel CSV (for the tissue mask) and the matrix-ion CSV from
       extract_ion_panel_single.py, plus the imzML (per-pixel peak count and TIC are read here).
OUTPUT <outdir>/offtissue_pixels.csv   section, x, y, x_um, y_um, off_tissue, npeaks, tic, <matrix ions>
       <outdir>/offtissue_metrics.csv  section, quantity, metric, value
       <outdir>/offtissue_crops.csv    section, x0, x1, y0, y1  (1:1 crop windows where the ring is widest)
METRICS on off-tissue pixels: median / IQR / CV of npeaks, TIC and each matrix ion; 3x3 local CV;
lag-1 correlation to the right/lower neighbour where both are off-tissue.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage
from pyimzml.ImzMLParser import ImzMLParser

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_matrix_texture_compare import grid, tissue_mask, lag1, local_cv  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--section", action="append", required=True, help="LABEL=<panel.csv>:<matrix.csv>:<imzML>")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--pixel-um", type=float, default=20.0)
    ap.add_argument("--all-off-tissue", action="store_true", help="blank slide: every pixel is matrix-only")
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    pixels, metrics, crops = [], [], []
    for spec in a.section:
        label, files = spec.split("=", 1); pf, mf, imz = files.split(":", 2)
        p = pd.read_csv(pf); m = pd.read_csv(mf)
        df = p.merge(m, on=["x", "y", "x_um", "y_um"], how="inner")
        tcols = [c for c in p.columns if c not in ("x", "y", "x_um", "y_um")]
        mcols = [c for c in m.columns if c not in ("x", "y", "x_um", "y_um")]
        acq, mask, interior, rim = tissue_mask(df, tcols)
        if a.all_off_tissue:
            mask = np.zeros_like(mask)
        off = acq & ~mask
        # per-pixel peak count and TIC from the imzML (one pass)
        parser = ImzMLParser(imz)
        coords = np.array([(c[0], c[1]) for c in parser.coordinates])
        npk = np.zeros(len(coords), int); tic = np.zeros(len(coords))
        for i in range(len(coords)):
            mz, it = parser.getspectrum(i); npk[i] = len(mz); tic[i] = float(np.asarray(it, float).sum())
        px = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1], "npeaks": npk, "tic": tic})
        df = df.merge(px, on=["x", "y"], how="inner")
        df["off_tissue"] = off[df.y.values, df.x.values]
        df["section"] = label
        pixels.append(df[["section", "x", "y", "x_um", "y_um", "off_tissue", "npeaks", "tic", *mcols]])
        # metrics on off-tissue pixels
        for q in ["npeaks", "tic", *mcols]:
            g = grid(df, q); v = g[off]
            metrics += [dict(section=label, quantity=q, metric="median", value=float(np.median(v))),
                        dict(section=label, quantity=q, metric="iqr_lo", value=float(np.percentile(v, 25))),
                        dict(section=label, quantity=q, metric="iqr_hi", value=float(np.percentile(v, 75))),
                        dict(section=label, quantity=q, metric="cv", value=float(np.std(v) / np.mean(v))),
                        dict(section=label, quantity=q, metric="local_cv", value=local_cv(g, off)),
                        dict(section=label, quantity=q, metric="lag1_corr_x", value=lag1(g, off, 1)),
                        dict(section=label, quantity=q, metric="lag1_corr_y", value=lag1(g, off, 0))]
        n_off = int(off.sum())
        metrics.append(dict(section=label, quantity="(pixels)", metric="n_off_tissue", value=n_off))
        # crop windows: the widest off-tissue patches (distance-to-tissue maxima), 60x60 px
        dist = ndimage.distance_transform_edt(~mask) * acq
        for k in range(2):
            yy, xx = np.unravel_index(int(np.argmax(dist)), dist.shape)
            crops.append(dict(section=label, rank=k + 1, x0=int(max(0, xx - 30)), x1=int(xx + 30), y0=int(max(0, yy - 30)), y1=int(yy + 30),
                              width_px=float(dist[yy, xx])))
            dist[max(0, yy - 60):yy + 60, max(0, xx - 60):xx + 60] = 0
        print(f"{label}: off-tissue {n_off:,} px; npeaks median {np.median(grid(df,'npeaks')[off]):.0f}; "
              f"widest ring {crops[-2]['width_px']:.0f} px at ({crops[-2]['x0']+30},{crops[-2]['y0']+30})")
    pd.concat(pixels).to_csv(out / "offtissue_pixels.csv", index=False)
    M = pd.DataFrame(metrics); M.to_csv(out / "offtissue_metrics.csv", index=False)
    pd.DataFrame(crops).to_csv(out / "offtissue_crops.csv", index=False)
    piv = M[M.metric.isin(["median", "cv", "local_cv", "lag1_corr_x"])].pivot_table(index="quantity", columns=["metric", "section"], values="value")
    pd.set_option("display.width", 200); print(piv.round(3).to_string())


if __name__ == "__main__":
    main()
