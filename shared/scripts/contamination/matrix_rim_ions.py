#!/usr/bin/env python3
"""
Empirical matrix-rim detection from the matrix ions themselves (the 254.78 Otsu border
filter generalised): extract a negative-mode matrix panel
(InCl4- and isotopologues, InCl2-, FeCl3-/FeCl4-, HSO4-, KCl2-/NaCl2-) plus NEDC-H for
every tissue pixel of a dataset, profile each ion against distance from the section edge,
and Otsu the rim-marking ions per section.

Outputs (outputs/analysis/nedc_matrix/):
  <ds>_matrix_rim_ions.csv     per pixel: section, x, y, dist_to_edge, tic, npeaks, <ions>, rim_score, rim_otsu
  <ds>_matrix_rim_profile.csv  per section x ion x distance: mean intensity
  <ds>_matrix_rim_summary.csv  per section x ion: ring(0)/interior(>=6) ratio, Otsu threshold, % dropped
Usage:
    venv/bin/python shared/scripts/contamination/matrix_rim_ions.py --dataset dataset_e
"""
import argparse
import sys
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from pyimzml.ImzMLParser import ImzMLParser

PROJECT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_DIR))
from shared.lib.core.config_loader import load_extraction_config, get_dataset_imzml_path, get_extraction_defaults  # noqa

LEIDEN_DIR = PROJECT_DIR / 'outputs' / 'leiden'
OUT_DIR = PROJECT_DIR / 'outputs' / 'analysis' / 'nedc_matrix'
IONS = {"hso4": 96.9601, "nacl2": 92.9282, "kcl2": 108.9021, "fecl3": 160.8422, "incl2": 184.8419,
        "nedc_h": 185.1084, "fecl4": 197.8080, "incl4_a": 254.7795, "incl4": 256.7766, "incl4_b": 258.7736}
MAX_D = 8


def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def distance_to_edge(xs, ys, max_d):
    alive = set(zip(xs, ys)); dist = {}
    for d in range(max_d):
        edge = {k for k in alive if any((k[0] + dx, k[1] + dy) not in alive for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))}
        if not edge: break
        for k in edge: dist[k] = d
        alive -= edge
    return np.array([dist.get(k, max_d) for k in zip(xs, ys)])


def otsu(v):
    hist, edges = np.histogram(v, bins=256); c = edges[:-1] + np.diff(edges) / 2
    w1 = np.cumsum(hist); w2 = w1[-1] - w1
    m1 = np.cumsum(hist * c) / np.maximum(w1, 1); m2 = np.cumsum((hist * c)[::-1])[::-1] / np.maximum(w2, 1)
    return c[np.argmax(w1[:-1] * w2[:-1] * (m1[:-1] - m2[1:]) ** 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='dataset_e')
    ap.add_argument('--ages', nargs='+', default=['P5', 'P10', 'P21', 'P60'])
    ap.add_argument('--rim-ions', nargs='+', default=None,
                    help='ions summed into rim_score for the Otsu (default: chosen from ring/interior ratios)')
    args = ap.parse_args()
    cfg = load_extraction_config()
    imz = get_dataset_imzml_path(cfg, args.dataset)
    tol = cfg['datasets'][args.dataset].get('tolerance_ppm', get_extraction_defaults(cfg)['tolerance_ppm'])
    log(f"{args.dataset}: {imz} at {tol} ppm")

    rows = []
    for age in args.ages:
        a = ad.read_h5ad(LEIDEN_DIR / args.dataset / age / 'detrended' / f'{age}_res1.0.h5ad')
        xs = a.obsm['spatial'][:, 0].astype(int); ys = a.obsm['spatial'][:, 1].astype(int)
        rows.append(pd.DataFrame({'section': f'{args.dataset}_{age}', 'x': xs, 'y': ys,
                                  'dist_to_edge': distance_to_edge(xs, ys, MAX_D)}))
    px = pd.concat(rows, ignore_index=True)
    log(f"{len(px):,} tissue pixels from {len(args.ages)} sections")

    p = ImzMLParser(str(imz))
    lookup = {(c[0], c[1]): i for i, c in enumerate(p.coordinates)}
    names = list(IONS); mz = np.array([IONS[n] for n in names])
    lo = mz * (1 - tol * 1e-6); hi = mz * (1 + tol * 1e-6)
    vals = np.zeros((len(px), len(names)), dtype=np.float32); tic = np.zeros(len(px)); npk = np.zeros(len(px), dtype=np.int32)
    miss = 0
    for i, (x, y) in enumerate(zip(px['x'].values, px['y'].values)):
        idx = lookup.get((int(x) + 1, int(y) + 1))   # h5ad spatial = (col,row), imzML 1-indexed
        if idx is None: miss += 1; continue
        mzs, ints = p.getspectrum(idx)
        tic[i] = ints.sum(); npk[i] = len(mzs)
        for j in range(len(names)):
            s = np.searchsorted(mzs, lo[j]); e = np.searchsorted(mzs, hi[j], side='right')
            if e > s: vals[i, j] = ints[s:e].max()
        if i % 20000 == 0: log(f"  {i:,} / {len(px):,}")
    log(f"extracted; {miss} pixels without a spectrum")
    for j, n in enumerate(names): px[n] = vals[:, j]
    px['tic'] = tic; px['npeaks'] = npk

    prof = px.groupby(['section', 'dist_to_edge'])[names].mean().reset_index()
    prof.to_csv(OUT_DIR / f'{args.dataset}_matrix_rim_profile.csv', index=False)
    summ = []
    for sec, g in px.groupby('section'):
        ring = g[g.dist_to_edge == 0]; inner = g[g.dist_to_edge >= 6]
        for n in names:
            summ.append({'section': sec, 'ion': n, 'ring_mean': ring[n].mean(), 'interior_mean': inner[n].mean(),
                         'ring_over_interior': (ring[n].mean() + 1e-6) / (inner[n].mean() + 1e-6),
                         'interior_frac_nonzero': float((inner[n] > 0).mean())})
    summ = pd.DataFrame(summ)
    pd.set_option('display.width', 200)
    piv = summ.pivot(index='ion', columns='section', values='ring_over_interior').round(1)
    log("ring(0)/interior(>=6) ratio per ion:\n" + piv.to_string())

    rim_ions = args.rim_ions
    if rim_ions is None:   # ions with ratio >= 3 in every section
        ok = summ.groupby('ion')['ring_over_interior'].min()
        rim_ions = [n for n in names if ok[n] >= 3]
    log(f"rim_score ions: {rim_ions}")
    # LINEAR sum: the rim ions are near-binary (bright outer rows, zero inside); log compresses the rim
    # into the gradient tail and pulls the Otsu threshold far too deep.
    px['rim_score'] = px[rim_ions].sum(axis=1) if rim_ions else 0.0
    px['rim_otsu'] = False
    for sec, g in px.groupby('section'):
        thr = otsu(g['rim_score'].values); drop = g['rim_score'].values > thr
        px.loc[g.index, 'rim_otsu'] = drop
        d = g['dist_to_edge'].values[drop]
        by_d = g.assign(drop=drop).groupby('dist_to_edge')['drop'].mean().round(2).to_dict()
        log(f"  {sec}: Otsu {thr:.2f}, drop {drop.sum():,} / {len(g):,} ({100*drop.mean():.1f}%), "
            f"median dist {np.median(d) if len(d) else float('nan'):.0f}, by distance {by_d}")
        for n in rim_ions:
            summ.loc[(summ.section == sec) & (summ.ion == n), 'otsu_threshold_score'] = thr
        summ.loc[summ.section == sec, 'pct_dropped'] = 100 * drop.mean()
    summ.to_csv(OUT_DIR / f'{args.dataset}_matrix_rim_summary.csv', index=False)
    px.to_csv(OUT_DIR / f'{args.dataset}_matrix_rim_ions.csv', index=False)
    log("done")


if __name__ == '__main__':
    main()
