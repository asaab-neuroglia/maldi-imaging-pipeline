#!/usr/bin/env python3
"""Salt-halo profile: alkali-chloride signal versus distance from the tissue edge.

Distinguishes liquid spread from the section (a decaying profile with the tissue's own K/Na
ratio) from surface contamination (flat, Na-rich). Compute only.
INPUT  per section: the tissue-ion panel CSV (mask) and a salts CSV from extract_ion_panel_single.py
       --extra-mz "kcl2=108.9021,nacl2=92.9282,hso4=96.9601,..." (same offset as the run)
OUTPUT <outdir>/salt_halo_profile.csv  section, zone, dist_px, n, K_per_HSO4, Na_per_HSO4, K_over_Na
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_matrix_texture_compare import tissue_mask, grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--section", action="append", required=True, help="LABEL=<panel.csv>:<salts.csv>")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--pixel-um", type=float, default=20.0)
    a = ap.parse_args()
    rows = []
    for spec in a.section:
        label, files = spec.split("=", 1); pf, sf = files.split(":", 1)
        p = pd.read_csv(pf); m = pd.read_csv(sf); df = p.merge(m, on=["x", "y", "x_um", "y_um"])
        tcols = [c for c in p.columns if c not in ("x", "y", "x_um", "y_um")]
        acq, mask, _, _ = tissue_mask(df, tcols)
        d_out = ndimage.distance_transform_edt(~mask); d_in = ndimage.distance_transform_edt(mask)
        K, Na, H = grid(df, "kcl2"), grid(df, "nacl2"), grid(df, "hso4")
        # signed distance: negative = inside the tissue, positive = outside; 1-px bins
        sd = np.where(mask, -d_in, d_out)
        for lo in range(-10, 16):
            sel = acq & (sd >= lo) & (sd < lo + 1)
            n = int(sel.sum())
            if n < 30:
                continue
            rows.append(dict(section=label, dist_px=lo + 0.5, dist_um=(lo + 0.5) * a.pixel_um, n=n,
                             K_per_HSO4=1e3 * np.nanmedian(K[sel]) / np.nanmedian(H[sel]),
                             Na_per_HSO4=1e3 * np.nanmedian(Na[sel]) / np.nanmedian(H[sel]),
                             K_over_Na=np.nanmedian(K[sel]) / np.nanmedian(Na[sel])))
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    T = pd.DataFrame(rows); T.to_csv(out / "salt_halo_profile.csv", index=False)
    print(T.pivot(index="dist_px", columns="section", values="K_per_HSO4").round(1).to_string())


if __name__ == "__main__":
    main()
