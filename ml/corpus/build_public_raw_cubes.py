"""Untargeted peak cube of one public raw acquisition (imzML with full centroided spectra), for the pool of pixels.

Until 2026-11-29 the pool held public data only as METASPACE ion images of annotated ions. Two public sets with full
spectra had been left out: the lipid brain atlas (Fusar Bassini et al., Nature 2026;
142 acquisitions, Q Exactive HF, AP-SMALDI, DHB, positive mode, m/z 400-1600, 25 um) and the deuterated-water imaging
of the Don laboratory (Zenodo 17504677; 16 sections, positive mode, m/z 250-1500, 30 um). This script turns one such
acquisition into the same cube format as build_own_peak_cubes.py, so that every peak enters, annotated or not.

Differences from build_own_peak_cubes.py, all forced by the data and none tuned on a result:
  tissue      there is no blank-defined mask. Every pixel is summarized as a coarse spectrum (1 Da bins, scaled to the
              pixel's total, square root), the pixels are split in two groups (2-means on the first 10 principal
              components, 5 starts), and the group with the larger share of its signal between m/z 700 and 900 (the
              phosphatidylcholine and sphingomyelin range of positive-mode brain tissue) is called tissue; holes are
              filled and pieces below 0.5 % of the tissue are dropped. The mask is written as mask.png and the two
              groups' shares are logged, so that a wrong split can be seen; no acquisition is excluded here.
  mass axis   the two sets come from different instrument classes, so the builder takes the class as an argument.
              "orbitrap" (lipid brain atlas; true centroids, constant relative width): mean spectrum binned at
              0.5 ppm, summed over 5 bins, peaks >= 3 ppm apart, a pixel's value for a peak = maximum within +-5 ppm.
              "tof" (Don sections; observed 2026-11-29: centroids snapped to a 5 ppm lattice, neighbouring points
              >= 20 ppm apart, the same lipid scattered over +-12 ppm between pixels, 7,000 to 20,000 points per
              pixel including noise): bins of 1 ppm, summed over 21 bins, peaks >= 20 ppm apart, maximum within
              +-10 ppm (the project's rule for our timsTOF data). In both, each m/z point goes to its nearest peak.
  presence    a peak must be present in >= 5 % of the tissue pixels BEYOND the local chance rate, which is the median
              presence over the surrounding 1,000 ppm of the axis. In noise-free centroid data the chance rate is
              zero and the rule is the project's 5 % rule; in the Don data a random 21 ppm window holds a noise point
              in about one pixel of five, so the unmodified rule would keep every bin (first test: 152,145 peaks).
  kept as is  mean spectrum of 6,000 random tissue pixels; prominence above the median of the nonzero sums; 13C
              isotopes removed (1.003355 above a stronger peak within 3 ppm, or within 10 ppm for "tof", below 0.6 of
              its height). An acquisition with more than 30,000 peaks stops without a cube.
Only tissue pixels are stored. Output in <out>/<id>/: cube.npz (X tissue pixels x peaks float32; x, y 0-based;
region = "tissue"; matrix_flag all False; mz; has_mask True; grid = (rows, columns); origin = the 0-based imzML
position of x = 0, y = 0; tic), peaks.csv, mask.png, log.txt.
Run: python3 -I build_public_raw_cubes.py <file.imzML> <out> <id> <mz_low> <mz_high> <orbitrap|tof>
"""
import os, sys
import numpy as np
import pandas as pd
from pyimzml.ImzMLParser import ImzMLParser
from scipy import ndimage
from scipy.signal import find_peaks

IMZ, OUT, ID = sys.argv[1:4]
LO, HI = float(sys.argv[4]), float(sys.argv[5])
KIND = sys.argv[6]
assert KIND in ("orbitrap", "tof")
od = os.path.join(OUT, ID)
os.makedirs(od, exist_ok=False)
logf = open(os.path.join(od, "log.txt"), "w")
N_TISSUE, C13 = 6000, 1.003355
PPM_BIN, WIN, DIST, TOL, ISO_PPM = (0.5e-6, 5, 6, 5.0, 3.0) if KIND == "orbitrap" else (1e-6, 21, 20, 10.0, 10.0)
BLOCK = int(round(1000e-6 / PPM_BIN))                          # bins in 1,000 ppm, for the local chance rate of presence
rng = np.random.default_rng(1)


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()


p = ImzMLParser(IMZ)
coords = np.array([c[:2] for c in p.coordinates]) - 1
origin = coords.min(0).copy()                                   # kept, so that pixels can be joined to outside tables
coords -= origin
n = len(coords); shape = (int(coords[:, 1].max()) + 1, int(coords[:, 0].max()) + 1)
say(f"{ID}: {n:,} pixels on a grid of {shape[0]} rows x {shape[1]} columns; m/z {LO:g}-{HI:g}")

# ---- pass 1: coarse spectrum of every pixel
nc = int(HI - LO) + 1
C = np.zeros((n, nc), np.float32); npts = np.zeros(n, np.int32)
for i in range(n):
    mz, it = p.getspectrum(i)
    ok = (mz >= LO) & (mz < HI) & (it > 0)
    npts[i] = int(ok.sum())
    if npts[i]:
        C[i] = np.bincount((mz[ok] - LO).astype(np.int64), weights=it[ok], minlength=nc)[:nc]
    if i % 20000 == 0:
        say(f"  coarse spectra {i:,} / {n:,}")
tic = C.sum(1)
lip = C[:, int(700 - LO):int(900 - LO)].sum(1) / np.maximum(tic, 1e-9)
F = np.sqrt(C / np.maximum(tic, 1e-9)[:, None]); F -= F.mean(0)
U, S_, _ = np.linalg.svd(F[rng.choice(n, min(n, 20000), replace=False)], full_matrices=False)
Z = F @ _[:10].T
best = None
for s in range(5):                                             # 2-means, 5 starts
    cen = Z[rng.choice(n, 2, replace=False)]
    for _it in range(50):
        lab = np.argmin(((Z[:, None, :] - cen[None]) ** 2).sum(2), 1)
        new = np.vstack([Z[lab == g].mean(0) if (lab == g).any() else cen[g] for g in (0, 1)])
        if np.allclose(new, cen):
            break
        cen = new
    cost = float(((Z - cen[lab]) ** 2).sum())
    if best is None or cost < best[0]:
        best = (cost, lab.copy())
lab = best[1]
share = [float(np.median(lip[lab == g])) if (lab == g).any() else 0.0 for g in (0, 1)]
tg = int(np.argmax(share))
G = np.zeros(shape, bool); G[coords[:, 1], coords[:, 0]] = lab == tg
G = ndimage.binary_fill_holes(G)
L, nl = ndimage.label(G)
if nl:
    sz = ndimage.sum(G, L, np.arange(1, nl + 1))
    G = np.isin(L, 1 + np.where(sz >= 0.005 * G.sum())[0])
acq = np.zeros(shape, bool); acq[coords[:, 1], coords[:, 0]] = True
G &= acq
tmask = G[coords[:, 1], coords[:, 0]]
tis = np.where(tmask)[0]
edge = np.zeros(shape, bool); edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
say(f"two groups of pixels: {int((lab == 0).sum()):,} and {int((lab == 1).sum()):,}; median share of the signal in m/z 700-900: "
    f"{share[0]:.3f} and {share[1]:.3f}; tissue = group {tg}; after filling holes and dropping small pieces {len(tis):,} tissue "
    f"pixels ({100 * len(tis) / n:.1f} % of the acquisition); share of the grid's border pixels that are tissue {G[edge].mean():.2f}; "
    f"median points per spectrum, tissue {int(np.median(npts[tmask])) if len(tis) else 0}, rest "
    f"{int(np.median(npts[~tmask])) if (~tmask).any() else 0}")
try:
    from PIL import Image
    img = np.zeros(shape, np.uint8); img[acq] = 90; img[G] = 255
    Image.fromarray(img).save(os.path.join(od, "mask.png"))
except Exception as e:                                         # the picture is for inspection only
    say("mask.png not written:", repr(e))
del C, F, Z
if len(tis) < 500:
    say("fewer than 500 tissue pixels, no cube"); sys.exit(0)

# ---- pass 2: mean spectrum of random tissue pixels on a grid of constant relative width
nb = int(np.log(HI / LO) / PPM_BIN) + 1
ts = np.zeros(nb); tc = np.zeros(nb)
ti = np.sort(rng.choice(tis, min(N_TISSUE, len(tis)), replace=False))
for i in ti:
    mz, it = p.getspectrum(int(i))
    ok = (mz >= LO) & (mz < HI) & (it > 0)
    k = (np.log(mz[ok] / LO) / PPM_BIN).astype(np.int64)
    np.add.at(ts, k, it[ok]); np.add.at(tc, k, 1)
ts /= len(ti); tc /= len(ti)
w = np.ones(WIN); h = WIN // 2
tsum = np.convolve(ts, w, "same"); tfrac = np.minimum(np.convolve(tc, w, "same"), 1.0)
chance = np.zeros(nb)
for b0 in range(0, nb, BLOCK):
    chance[b0:b0 + BLOCK] = np.median(tfrac[b0:b0 + BLOCK])
pk, _ = find_peaks(tsum, distance=DIST, prominence=np.percentile(tsum[tsum > 0], 50))
mzc = LO * np.exp((np.arange(nb) + 0.5) * PPM_BIN)
rows = []
for i in pk:
    if tfrac[i] - chance[i] < 0.05 or i < h or i + h + 1 > nb:
        continue
    sl = slice(i - h, i + h + 1)
    rows.append(dict(mz=float(np.average(mzc[sl], weights=ts[sl] + 1e-12)), tissue_mean=tsum[i], pixel_fraction=tfrac[i],
                     chance_fraction=chance[i]))
pkd = pd.DataFrame(rows).sort_values("mz").reset_index(drop=True)
mzv = pkd.mz.to_numpy(); hv = pkd.tissue_mean.to_numpy(); iso = np.zeros(len(pkd), bool)
for j_ in range(len(pkd)):
    a, b = np.searchsorted(mzv, [(mzv[j_] - C13) * (1 - ISO_PPM * 1e-6), (mzv[j_] - C13) * (1 + ISO_PPM * 1e-6)])
    if b > a and hv[j_] < 0.6 * hv[a:b].max():
        iso[j_] = True
pkd = pkd[~iso].reset_index(drop=True)
say(f"peaks kept {len(pkd):,} (13C isotopes removed {int(iso.sum()):,}; local maxima before the presence rule {len(pk):,}; "
    f"median chance rate of presence {float(np.median(chance)):.3f})")
pkd.to_csv(os.path.join(od, "peaks.csv"), index=False)
if len(pkd) > 30000 or len(pkd) < 20:
    say("number of peaks outside 20 to 30,000, no cube"); sys.exit(1)

# ---- pass 3: every tissue pixel
t = pkd.mz.to_numpy()
X = np.zeros((len(tis), len(t)), np.float32)
for a_, i in enumerate(tis):
    mz, it = p.getspectrum(int(i))
    k = np.clip(np.searchsorted(t, mz), 1, len(t) - 1)
    k = np.where(np.abs(mz - t[k - 1]) < np.abs(mz - t[k]), k - 1, k)
    ok = (np.abs(mz - t[k]) <= t[k] * TOL * 1e-6) & (it > 0)
    np.maximum.at(X[a_], k[ok], it[ok].astype(np.float32))
    if a_ % 20000 == 0:
        say(f"  extracted {a_:,} / {len(tis):,}")
pkd["coverage_tissue"] = (X > 0).mean(0)
pkd.to_csv(os.path.join(od, "peaks.csv"), index=False)
np.savez_compressed(os.path.join(od, "cube.npz"), X=X, x=coords[tis, 0], y=coords[tis, 1],
                    region=np.array(["tissue"] * len(tis)), matrix_flag=np.zeros(len(tis), bool), mz=t, has_mask=True,
                    grid=np.array(shape), tic=tic[tis].astype(np.float32), origin=origin)
say(f"cube: {X.shape[0]:,} tissue pixels x {X.shape[1]:,} peaks; median peaks detected per pixel {int(np.median((X > 0).sum(1)))}")
say("done")
