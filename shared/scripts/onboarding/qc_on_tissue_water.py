#!/usr/bin/env python3
"""On-tissue tests of the water hypothesis.

Per section (one 16-ion panel CSV + one salts CSV from extract_ion_panel_single.py):
  masks     tissue (Otsu on log panel sum, components >= min_section), white matter by LEAVE-ONE-ION-OUT
            consensus (>= 3 of the other marker ions in their lower Otsu class inside tissue), cortex = grey
            matter within 3-40 px of the outer tissue edge, interior = tissue eroded 2 px.
  E-A       leaching distance: outside the section edge, distance (um) where the ion falls to 10 % of its value
            in the first ring inside the edge; fixed 1-px (20 um) rings; per ion.
  E-B       boundary sharpness: profile of the scored ion vs signed distance to the WM/GM boundary (mask built
            without that ion); 10-90 % rise distance (um) between the WM plateau (-8..-4 px) and the GM plateau
            (+4..+8 px).
  S1        GM/WM contrast ratio (median GM / median WM) per ion, leave-one-ion-out mask.
  S2        salt-signal coupling in the cortex: slope of log(ion residual) on log(KCl2- residual), residuals =
            pixel / 7x7 median-smoothed image (anatomy removed); Spearman rho reported too.
  S3        on-tissue salt: interior median KCl2-/HSO4- (permille), K/Na, and the correlation of KCl2- with
            peaks per pixel if npeaks is present.
Outputs <outdir>/on_tissue_metrics.csv (long), on_tissue_profiles.csv (E-B profiles), on_tissue_pixels_<label>.csv
(x, y, tissue, wm, cortex flags for overlays). Compute only.
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage, stats
from skimage.filters import threshold_otsu

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qc_matrix_texture_compare import grid  # noqa: E402

MARK = ["n_acetylaspartic_acid_mh", "glutamate_l_glutamic_acid_o_acetyl_l_serine_mh", "dimethylglycine_gaba_mh",
        "glutamine_l_glutamine_mh", "aspartate_l_aspartic_acid_mh", "taurine_mh"]          # WM-low markers
SCORE = {"taurine": "taurine_mh", "NAA": "n_acetylaspartic_acid_mh", "glutamate": "glutamate_l_glutamic_acid_o_acetyl_l_serine_mh",
         "GABA": "dimethylglycine_gaba_mh", "GSH": "glutathione_mh", "AMP": "dgmp_adenosine_monophosphate_amp_mh",
         "lactate": "lactate_mh", "glucose_mcl": "glucose_mcl"}


def otsu_low(g, mask):
    v = np.log1p(g[mask]); thr = threshold_otsu(v); out = np.zeros_like(mask); out[mask] = v < thr; return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--section", action="append", required=True, help="SLIDE/LABEL=<panel.csv>:<salts.csv>")
    ap.add_argument("--outdir", required=True); ap.add_argument("--pixel-um", type=float, default=20.0)
    ap.add_argument("--min-section", type=int, default=3000)
    a = ap.parse_args(); out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    M, P = [], []
    for spec in a.section:
        slab, files = spec.split("=", 1); slide, label = slab.split("/", 1); pf, sf = files.split(":", 1)
        p = pd.read_csv(pf); s = pd.read_csv(sf); df = p.merge(s, on=["x", "y", "x_um", "y_um"])
        pcols = [c for c in p.columns if c not in ("x", "y", "x_um", "y_um")]
        G = {c: grid(df, c) for c in pcols + ["kcl2", "nacl2", "hso4"] + (["incl4"] if "incl4" in df.columns else [])}
        acq = ~np.isnan(G["hso4"])
        ssum = np.log1p(np.nansum([G[c] for c in pcols], axis=0)); ssum[~acq] = np.nan
        thr = threshold_otsu(ssum[acq]); t = np.zeros_like(acq); t[acq] = ssum[acq] > thr
        lab, n = ndimage.label(t); sizes = ndimage.sum(t, lab, range(1, n + 1))
        tissue = ndimage.binary_fill_holes(np.isin(lab, [i + 1 for i, sz in enumerate(sizes) if sz >= a.min_section]))
        interior = ndimage.binary_erosion(tissue, iterations=2)
        d_in = ndimage.distance_transform_edt(tissue); d_out = ndimage.distance_transform_edt(~tissue)
        sd = np.where(tissue, -d_in, d_out)
        rec = dict(slide=slide, section=label)
        def med(gx, m): v = gx[m]; return float(np.nanmedian(v)) if m.any() else np.nan
        def ratio(a, b): return a / b if (b is not None and not np.isnan(b) and b > 0 and not np.isnan(a)) else np.nan
        # ---- S3 on-tissue salt
        M.append(dict(rec, endpoint="S3_kcl2_per_hso4_interior", ion="KCl2", value=1e3 * ratio(med(G["kcl2"], interior), med(G["hso4"], interior))))
        M.append(dict(rec, endpoint="S3_k_over_na_interior", ion="K/Na", value=ratio(med(G["kcl2"], interior), med(G["nacl2"], interior))))
        if "incl4" in G:   # site-independent denominator (bisulfate is FGCZ-specific)
            M.append(dict(rec, endpoint="S3_kcl2_per_incl4_interior", ion="KCl2", value=1e3 * ratio(med(G["kcl2"], interior), med(G["incl4"], interior))))
        # ---- E-A leaching per ion (fixed rings), 10 % of the first inner ring
        for ion, col in SCORE.items():
            g = G[col]; edge = med(g, acq & (sd >= -1) & (sd < 0))
            prof = [(k + 0.5, med(g, acq & (sd >= k) & (sd < k + 1))) for k in range(0, 16)]
            prof = [(d, v) for d, v in prof if not np.isnan(v)]
            if not (edge > 0):
                M.append(dict(rec, endpoint="EA_leach_10pct_um", ion=ion, value=np.nan)); M.append(dict(rec, endpoint="EA_frac_at_50um", ion=ion, value=np.nan)); continue
            below = [d for d, v in prof if v < 0.1 * edge]
            M.append(dict(rec, endpoint="EA_leach_10pct_um", ion=ion, value=(min(below) if below else (max(d for d, _ in prof) if prof else np.nan)) * a.pixel_um))
            at3 = next((ratio(v, edge) for d, v in prof if d == 2.5), np.nan)
            M.append(dict(rec, endpoint="EA_frac_at_50um", ion=ion, value=at3))
        # ---- E-B boundary sharpness and S1 contrast, leave-one-ion-out WM mask
        for ion, col in SCORE.items():
            others = [c for c in MARK if c != col]
            votes = np.sum([otsu_low(G[c], interior) for c in others], axis=0)
            wm = interior & (votes >= 3); gm = interior & (votes <= 1)
            wm = ndimage.binary_opening(wm, iterations=1); gm = ndimage.binary_opening(gm, iterations=1)
            if wm.sum() < 500 or gm.sum() < 500:
                M.append(dict(rec, endpoint="EB_rise_10_90_um", ion=ion, value=np.nan)); continue
            g = G[col]
            M.append(dict(rec, endpoint="S1_gm_over_wm", ion=ion, value=ratio(med(g, gm), med(g, wm))))
            dwm = ndimage.distance_transform_edt(~wm); dgm = ndimage.distance_transform_edt(wm)
            sb = np.where(wm, -dgm, dwm)                        # signed distance to the WM boundary (negative inside WM)
            prof = []
            for k in range(-10, 11):
                sel = interior & (sb >= k) & (sb < k + 1) & ~(gm & (sb < 0)) 
                if sel.sum() >= 50: prof.append((k + 0.5, med(g, sel), int(sel.sum())))
            for d, v, nn in prof: P.append(dict(slide=slide, section=label, ion=ion, dist_px=d, dist_um=d * a.pixel_um, value=v, n=nn))
            lo = np.nanmedian([v for d, v, _ in prof if -8 <= d <= -4]); hi = np.nanmedian([v for d, v, _ in prof if 4 <= d <= 8])
            rise = np.nan
            if not np.isnan(lo) and not np.isnan(hi) and hi > lo:
                ds = np.array([d for d, _, _ in prof]); vs = np.array([v for _, v, _ in prof]); order = np.argsort(ds)
                ds, vs = ds[order], vs[order]; f = (vs - lo) / (hi - lo)
                try:
                    d10 = np.interp(0.1, f[np.argsort(f)], ds[np.argsort(f)]); d90 = np.interp(0.9, f[np.argsort(f)], ds[np.argsort(f)])
                    rise = abs(d90 - d10) * a.pixel_um
                except Exception:
                    pass
            M.append(dict(rec, endpoint="EB_rise_10_90_um", ion=ion, value=rise))
        # ---- S2 salt-signal coupling in the cortex (GM within 3-40 px of the outer edge), anatomy removed
        votes_all = np.sum([otsu_low(G[c], interior) for c in MARK], axis=0)
        gm_all = interior & (votes_all <= 1); cortex = gm_all & (d_in >= 3) & (d_in <= 40)
        def resid(gx):
            f = np.where(np.isnan(gx), 0, gx); sm = ndimage.median_filter(f, size=7)
            with np.errstate(divide="ignore", invalid="ignore"): r = np.log(f / sm)
            return r
        rk = resid(G["kcl2"])
        for ion, col in SCORE.items():
            ri = resid(G[col]); ok = cortex & np.isfinite(rk) & np.isfinite(ri)
            if ok.sum() < 500:
                M.append(dict(rec, endpoint="S2_slope_log_ion_on_log_kcl2", ion=ion, value=np.nan)); continue
            x, y = rk[ok], ri[ok]; slope = float(np.polyfit(x, y, 1)[0]); rho = float(stats.spearmanr(x, y).correlation)
            M.append(dict(rec, endpoint="S2_slope_log_ion_on_log_kcl2", ion=ion, value=slope))
            M.append(dict(rec, endpoint="S2_spearman", ion=ion, value=rho))
        M.append(dict(rec, endpoint="n_tissue_px", ion="", value=int(tissue.sum())))
        M.append(dict(rec, endpoint="n_cortex_px", ion="", value=int(cortex.sum())))
        M.append(dict(rec, endpoint="n_wm_px_consensus", ion="", value=int((interior & (votes_all >= 3)).sum())))
        px = df[["x", "y", "x_um", "y_um"]].copy()
        px["tissue"] = tissue[df.y.values, df.x.values]; px["wm"] = (interior & (votes_all >= 3))[df.y.values, df.x.values]
        px["cortex"] = cortex[df.y.values, df.x.values]; px["kcl2_per_hso4"] = 1e3 * df["kcl2"] / df["hso4"].replace(0, np.nan)
        px.to_csv(out / f"on_tissue_pixels_{slide}_{label}.csv", index=False)
        print(f"{slide}/{label}: tissue {int(tissue.sum()):,}, WM {int((interior & (votes_all >= 3)).sum()):,}, cortex {int(cortex.sum()):,}", flush=True)
    pd.DataFrame(M).to_csv(out / "on_tissue_metrics.csv", index=False); pd.DataFrame(P).to_csv(out / "on_tissue_profiles.csv", index=False)
    T = pd.DataFrame(M)
    piv = T[T.endpoint.isin(["EA_leach_10pct_um", "EB_rise_10_90_um", "S1_gm_over_wm", "S2_slope_log_ion_on_log_kcl2"]) & T.ion.isin(["taurine", "NAA", "GSH"])]
    pd.set_option("display.width", 220); print(piv.pivot_table(index=["endpoint", "ion"], columns=["slide", "section"], values="value").round(2).to_string())
    print(T[T.endpoint.str.startswith("S3")].pivot_table(index="endpoint", columns=["slide", "section"], values="value").round(2).to_string())


if __name__ == "__main__":
    main()
