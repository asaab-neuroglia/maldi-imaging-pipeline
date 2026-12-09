"""One pool of brain pixels, agnostic to runs: every public METASPACE brain dataset and every slide of ours, in one
format, for models that receive no run, slide, lab or dataset identity (decision of 2026-11-28).

A pixel is a set of signals (m/z, value). Nothing here depends on an annotation being right: a public ion image is the
image of its m/z, and our slides contribute every untargeted peak, annotated or not.
Public datasets (all brain datasets of the catalogue, any organism and polarity; organism, polarity and lab are kept
in the table of blocks for testing afterwards, never as model input): ion images annotated at FDR <= 10 % without
neutral loss or chemical modification; of several ions within 3 ppm of each other the one with the highest MSM is kept;
tissue = acquisition-mask pixels where the number of detected ions exceeds an Otsu threshold, holes filled (whole mask
when that leaves < 20 %); 3,000 random tissue pixels.
Our slides (peak cubes of build_own_peak_cubes.py, both mass windows, slides with a blank-defined mask): tissue pixels
only (matrix square and flagged matrix pixels removed); the slide's median mass offset against the public negative-mode
ion masses (nearest peak within 20 ppm, ions seen in >= 30 public datasets) is removed; peaks within 5 ppm of gentisic
acid, hydroquinone or uric acid ([M-H]- and [M+Cl]-, not real in NEDC negative mode) are dropped; 40,000 random tissue
pixels (all pixels are embedded later from the cubes).
Version 2 of the pool adds the surroundings of each pixel (Vn below). Reason: on one annotated slide, regions
found without labels isolated the annotated structures only when each pixel was described together with its
surroundings (hippocampal formation, best of 30 regions, Dice 0.24 with the pixel alone
and 0.84 with a window of radius 5 pixels; observed 2026-11-28, one slide). The window is a square of half-width
100 um, i.e. round(100 / pixel size) pixels, at least 1 and at most 5 (2 when the pixel size is unknown or recorded
below 5 um; a dataset of 150 to 200 um pixels therefore gets a wider window than 100 um; our slides
are 20 um, hence 5), over the tissue pixels of the same dataset (our slides: of the same tissue section).
Three values are stored per pixel and signal, so that models can be compared on them:
  Vp  within-pixel value: log(1 + intensity / median of the pixel's nonzero intensities); needs nothing but the pixel;
  Vq  rank quantile of the TIC-normalized intensity among the tissue pixels of the same dataset (our slides: of the
      same tissue section), stored as 0 to 255.
  Vn  mean of Vq over the tissue pixels of the window around the pixel, stored as 0 to 255.
Output in <out>: blocks_<task>.npz or blocks_own_<slide>.npz with <id>__mz, <id>__names, <id>__Vp (float16),
<id>__Vq (uint8), <id>__Vn (uint8), <id>__xy (int32; our slides also <id>__region), and blocks_<task>.csv /
blocks_own_<slide>.csv (id, kind, polarity, organism, lab, pixels, signals, mass offset removed, window radius).
Run public: python -I build_pixel_pool_v2.py public <catalogue_std.csv> <npz_dir> <ions.csv.gz> <out> <task> <n>
Run own:                         python -I build_pixel_pool_v2.py own <cube.npz> <ions.csv.gz> <out> [pixel size in um = 20]
Public acquisitions with full spectra (added 2026-11-29; cubes of build_public_raw_cubes.py: the lipid brain atlas and
the Don sections, which had been left out): every peak enters, as for our
slides. Tissue pixels only (the cube holds no others); the median mass offset against the public ion masses of the
same polarity is removed (nearest peak within 20 ppm, ions seen in >= 30 public datasets); Vq is the rank quantile of
intensity / total ion count within the section; 10,000 random tissue pixels per section; kind = "public raw", with the
lab and the animal given on the command line and kept in the table of blocks for testing only.
Run raw public:                  python -I build_pixel_pool_v2.py rawpublic <cube.npz> <ions.csv.gz> <out> <pixel um>
                                 <POSITIVE|NEGATIVE> <lab> <animal>
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.stats import rankdata

MODE = sys.argv[1]
rng = np.random.default_rng(0)
ARTIFACT_MZ = [153.01933, 188.99601, 109.02950, 145.00618, 167.02106, 202.99774]   # [M-H]-, [M+Cl]- of the three


def otsu(v, bins=256):
    h, e = np.histogram(v, bins=bins)
    c = (e[:-1] + e[1:]) / 2
    w0 = np.cumsum(h); w1 = w0[-1] - w0
    m0 = np.cumsum(h * c) / np.maximum(w0, 1); m1 = (np.sum(h * c) - np.cumsum(h * c)) / np.maximum(w1, 1)
    return c[int(np.argmax(w0 * w1 * (m0 - m1) ** 2))]


def radius(pixel_um):
    return int(np.clip(round(100.0 / pixel_um), 1, 5)) if np.isfinite(pixel_um) and pixel_um >= 5 else 2


def window_mean(Q, yy, xx, shape, take, rad, chunk=32):
    """Q (pixels x signals, uint8) lies at grid positions (yy, xx). Mean of Q over the occupied positions of the square
    window of radius rad around each pixel of `take` (indices into the pixels). Returns uint8 (len(take) x signals)."""
    Mk = np.zeros(shape, np.float32); Mk[yy, xx] = 1
    den = np.maximum(ndimage.uniform_filter(Mk, size=2 * rad + 1, mode="constant")[yy[take], xx[take]], 1e-6)
    out = np.zeros((len(take), Q.shape[1]), np.uint8)
    for c0 in range(0, Q.shape[1], chunk):
        G = np.zeros(shape + (min(chunk, Q.shape[1] - c0),), np.float32); G[yy, xx] = Q[:, c0:c0 + chunk]
        num = ndimage.uniform_filter(G, size=(2 * rad + 1, 2 * rad + 1, 1), mode="constant")[yy[take], xx[take]]
        out[:, c0:c0 + chunk] = np.clip(np.round(num / den[:, None]), 0, 255).astype(np.uint8)
    return out


def within_pixel(X):
    """X pixels x signals, non-negative. log1p(intensity / median of the pixel's nonzero intensities)."""
    Xn = np.where(X > 0, X, np.nan)
    med = np.nanmedian(Xn, 1) if X.shape[1] else np.ones(len(X))
    med = np.where(np.isfinite(med) & (med > 0), med, 1.0)
    return np.log1p(X / med[:, None]).astype(np.float16)


if MODE == "public":
    CAT, NPZ, IONS, OUT = sys.argv[2:6]
    task, n_tasks = int(sys.argv[6]), int(sys.argv[7])
    os.makedirs(OUT, exist_ok=True)
    cat = pd.read_csv(CAT, low_memory=False)
    cat = cat[cat.corpus == "public"].sort_values("dataset_id").iloc[task::n_tasks]
    blocks, rows = {}, []
    for _, r in cat.iterrows():
        p = os.path.join(NPZ, f"{r.dataset_id}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=False)
        ions, imgs, tic, mask = z["ions"], z["images"], z["tic"], z["mask"].astype(bool)
        ann = np.array([f <= 0.1 and nl == "" and cm == "" for f, nl, cm in
                        zip(ions["best_fdr"], ions["neutral_loss"], ions["chem_mod"])], bool)
        if ann.sum() < 10 or mask.sum() < 500:
            continue
        ions, imgs = ions[ann], imgs[ann]
        o = np.argsort(ions["mz"]); ions, imgs = ions[o], imgs[o]
        keep = np.ones(len(ions), bool); last = 0
        for i in range(1, len(ions)):                           # one signal per 3 ppm: the highest MSM
            if ions["mz"][i] - ions["mz"][last] <= ions["mz"][last] * 3e-6:
                if ions["best_msm"][i] > ions["best_msm"][last]:
                    keep[last] = False; last = i
                else:
                    keep[i] = False
            else:
                last = i
        ions, imgs = ions[keep], imgs[keep].astype(np.float32)
        cnt = (imgs > 0).sum(0).astype(np.float32)
        tis = ndimage.binary_fill_holes(mask & (cnt > otsu(cnt[mask]))) & mask
        if tis.sum() < 0.2 * mask.sum():
            tis = mask.copy()
        if tis.sum() < 500:
            continue
        X = imgs[:, tis].T                                      # pixels x signals
        n = len(X)
        if not np.isfinite(tic).all() or (tic[tis] <= 0).mean() > 0.5:
            t = X.sum(1)
        else:
            t = tic[tis]
        Xt = X / np.where(t > 0, t, np.nan)[:, None]
        Vq = np.round(rankdata(np.nan_to_num(Xt, nan=0.0), axis=0) / n * 255).astype(np.uint8)
        px = np.sort(rng.choice(n, min(n, 3000), replace=False))
        ys, xs = np.where(tis)
        rad = radius(float(r.pixel_um))
        k = r.dataset_id
        blocks[f"{k}__mz"] = ions["mz"].astype(np.float64)
        blocks[f"{k}__names"] = np.array([f + a for f, a in zip(ions["formula"], ions["adduct"])])
        blocks[f"{k}__Vp"] = within_pixel(X[px]); blocks[f"{k}__Vq"] = Vq[px]
        blocks[f"{k}__Vn"] = window_mean(Vq, ys, xs, tis.shape, px, rad)
        blocks[f"{k}__xy"] = np.stack([xs[px], ys[px]], 1).astype(np.int32)
        rows.append(dict(id=k, kind="public", polarity=r.polarity, organism=r.organism_std, lab=r.lab, pixels=len(px),
                         tissue_pixels=int(n), signals=len(ions), mass_offset_ppm=0.0, window_radius=rad))
    np.savez_compressed(os.path.join(OUT, f"blocks_{task}.npz"), **blocks)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"blocks_{task}.csv"), index=False)
    print(f"task {task}: {len(rows)} datasets, {sum(r_['pixels'] for r_ in rows):,} pixels", flush=True)
elif MODE == "own":
    CUBE, IONS, OUT = sys.argv[2:5]
    rad = radius(float(sys.argv[5]) if len(sys.argv) > 5 else 20.0)
    os.makedirs(OUT, exist_ok=True)
    sl = os.path.basename(os.path.dirname(CUBE))
    z = np.load(CUBE, allow_pickle=False)
    if not bool(z["has_mask"]):
        print(f"{sl}: no blank-defined mask, not pooled", flush=True); sys.exit(0)
    reg, mf, pmz = z["region"], z["matrix_flag"], z["mz"].astype(np.float64)
    tis = (reg != "matrix") & (reg != "unmasked") & ~mf
    io = pd.read_csv(IONS)
    anchors = np.sort(io[(io.adduct.isin(["-H", "+Cl"])) & io.neutral_loss.isna() & io.chem_mod.isna()
                         & (io.n_datasets >= 30)].mz.to_numpy())
    j = np.clip(np.searchsorted(pmz, anchors), 1, len(pmz) - 1)
    j = np.where(np.abs(anchors - pmz[j - 1]) < np.abs(anchors - pmz[j]), j - 1, j)
    off = (pmz[j] - anchors) / anchors * 1e6
    shift = float(np.median(off[np.abs(off) <= 20])) if (np.abs(off) <= 20).sum() >= 20 else 0.0
    pmz = pmz / (1 + shift * 1e-6)
    drop = np.zeros(len(pmz), bool)
    for a in ARTIFACT_MZ:
        drop |= np.abs(pmz - a) <= a * 5e-6
    X = z["X"][tis][:, ~drop]; pmz = pmz[~drop]
    rg = reg[tis]; x, y = z["x"][tis].astype(int), z["y"][tis].astype(int)
    n = len(X)
    px = np.sort(rng.choice(n, min(n, 40000), replace=False))
    Vq = np.zeros((len(px), X.shape[1]), np.uint8); Vn = np.zeros_like(Vq)
    for r_ in np.unique(rg):
        m = np.where(rg == r_)[0]
        q = np.round(rankdata(X[m], axis=0) / len(m) * 255).astype(np.uint8)
        inpx = np.isin(m, px)
        Vq[np.searchsorted(px, m[inpx])] = q[inpx]
        if inpx.any():
            yy, xx = y[m] - y[m].min(), x[m] - x[m].min()
            Vn[np.searchsorted(px, m[inpx])] = window_mean(q, yy, xx, (int(yy.max()) + 1, int(xx.max()) + 1),
                                                           np.where(inpx)[0], rad)
    blocks = {f"{sl}__mz": pmz, f"{sl}__names": np.array([""] * len(pmz)), f"{sl}__Vp": within_pixel(X[px]),
              f"{sl}__Vq": Vq, f"{sl}__Vn": Vn, f"{sl}__xy": np.stack([x[px], y[px]], 1).astype(np.int32), f"{sl}__region": rg[px].astype(str)}
    np.savez_compressed(os.path.join(OUT, f"blocks_own_{sl}.npz"), **blocks)
    pd.DataFrame([dict(id=sl, kind="own", polarity="NEGATIVE", organism="mouse", lab="own", pixels=len(px),
                       tissue_pixels=int(n), signals=len(pmz), mass_offset_ppm=shift, window_radius=rad)]).to_csv(
        os.path.join(OUT, f"blocks_own_{sl}.csv"), index=False)
    print(f"{sl}: {len(px):,} of {n:,} tissue pixels, {len(pmz)} signals ({int(drop.sum())} artifact peaks dropped), "
          f"mass offset {shift:+.1f} ppm removed", flush=True)

if MODE == "rawpublic":
    CUBE, IONS, OUT = sys.argv[2:5]
    pixel_um, POL, LAB, ANIMAL = float(sys.argv[5]), sys.argv[6], sys.argv[7], sys.argv[8]
    assert POL in ("POSITIVE", "NEGATIVE")
    rad = radius(pixel_um)
    os.makedirs(OUT, exist_ok=True)
    sl = os.path.basename(os.path.dirname(CUBE))
    z = np.load(CUBE, allow_pickle=False)
    pmz = z["mz"].astype(np.float64)
    io = pd.read_csv(IONS)
    io = io[io.neutral_loss.isna() & io.chem_mod.isna() & (io.n_datasets >= 30)]
    neg = io.adduct.astype(str).str.startswith("-") | (io.adduct == "+Cl")
    anchors = np.sort(io[neg if POL == "NEGATIVE" else ~neg].mz.to_numpy())
    anchors = anchors[(anchors >= pmz.min()) & (anchors <= pmz.max())]
    j = np.clip(np.searchsorted(pmz, anchors), 1, len(pmz) - 1)
    j = np.where(np.abs(anchors - pmz[j - 1]) < np.abs(anchors - pmz[j]), j - 1, j)
    off = (pmz[j] - anchors) / anchors * 1e6
    near = np.abs(off) <= 20
    shift = float(np.median(off[near])) if near.sum() >= 20 else 0.0
    pmz = pmz / (1 + shift * 1e-6)
    X = z["X"]; x, y = z["x"].astype(int), z["y"].astype(int); n = len(X)
    ox, oy = (int(v) for v in z["origin"]) if "origin" in z.files else (0, 0)
    t = z["tic"].astype(np.float64)
    q = np.round(rankdata(X / np.where(t > 0, t, np.nan)[:, None], axis=0, nan_policy="omit") / n * 255)
    q = np.nan_to_num(q, nan=0.0).astype(np.uint8)
    px = np.sort(rng.choice(n, min(n, 10000), replace=False))
    yy, xx = y - y.min(), x - x.min()
    Vn = window_mean(q, yy, xx, (int(yy.max()) + 1, int(xx.max()) + 1), px, rad)
    blocks = {f"{sl}__mz": pmz, f"{sl}__names": np.array([""] * len(pmz)), f"{sl}__Vp": within_pixel(X[px]),
              f"{sl}__Vq": q[px], f"{sl}__Vn": Vn, f"{sl}__xy": np.stack([x[px] + ox, y[px] + oy], 1).astype(np.int32)}
    np.savez_compressed(os.path.join(OUT, f"blocks_raw_{sl}.npz"), **blocks)
    pd.DataFrame([dict(id=sl, kind="public raw", polarity=POL, organism="mouse", lab=LAB, animal=ANIMAL, pixels=len(px),
                       tissue_pixels=int(n), signals=len(pmz), mass_offset_ppm=shift, window_radius=rad)]).to_csv(
        os.path.join(OUT, f"blocks_raw_{sl}.csv"), index=False)
    print(f"{sl}: {len(px):,} of {n:,} tissue pixels, {len(pmz)} signals, mass offset {shift:+.2f} ppm removed "
          f"({int(near.sum())} of {len(anchors)} public ion masses within 20 ppm of a peak), window radius {rad}", flush=True)
