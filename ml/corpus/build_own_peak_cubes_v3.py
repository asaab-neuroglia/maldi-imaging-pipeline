"""VERSION 3 (2026-12-01): every brain acquisition, every pixel, every ion; matrix pixels stay in.
Changes from version 1: the mean spectrum is taken over EVERY pixel of the run (not 6,000 sampled tissue pixels); a
peak is kept when present in at least MIN_PRESENCE = 0.1 % of all pixels (not 5 % of tissue pixels); matrix pixels
are part of every step and only flagged; 13C isotopes are KEPT and flagged (is_13c), not removed; the cube is stored
sparse (scipy CSR, cube_X.npz) because most peaks are absent from most pixels. Everything else as below.

Untargeted peak cubes of our own timsTOF slides, input for spectral factorization, coat signatures and regional
discovery. The mass window is that of the run: 70-600 by default; the lipid-tuned runs
are built with 50-900 from manifest_50_900.tsv (added 2026-11-28; they had been left out).

Peaks are mined from the raw spectra, beyond the METASPACE annotations. The peak method is the one of record
for untargeted work in this project (adopted
2026-11-18): mean spectrum of 6,000 random tissue pixels and of the bare-matrix square, centroided spectra binned at
0.5 mDa, 7-bin sums, local maxima with prominence above the median; a peak is kept when present in >= 5 % of tissue
pixels; 13C isotopes removed (a peak 1.00336 above a stronger peak, within 3 ppm, below 0.6 of its height). Unlike the
first use of the method, peaks with tissue/matrix ratio < 3 are KEPT and flagged (tissue_over_matrix), because matrix and
background peaks are part of the coat signature; factorization of tissue uses the flag.
Tissue and matrix pixels come from the slide's blank-defined mask (qc_matrix_proposed_mask.csv: region, col, row,
matrix_flag), joined to imzML coordinates with x - 1, y - 1 (checked per slide; the join rate is logged). A slide
without a mask (failed slides) uses every pixel as tissue and has no square; this is logged.
Every pixel of the slide (tissue, flagged matrix pixels and square) is extracted as the maximum within +-10 ppm of each
peak (the project's extraction rule), vectorized: each m/z point goes to its nearest peak if within the window.
Output in <out>/<slide>/: cube.npz (X: pixels x peaks float32; x, y 0-based; region; matrix_flag; mz), peaks.csv, log.txt
Run: python3 -I build_own_peak_cubes_v3.py <own_spectra_dir> <out> <task> [manifest] [mz_low] [mz_high]
(task = manifest row)
"""
import os, sys
import numpy as np
import pandas as pd
from pyimzml.ImzMLParser import ImzMLParser
from scipy.signal import find_peaks

ROOT, OUT, TASK = sys.argv[1], sys.argv[2], int(sys.argv[3])
MANIFEST = sys.argv[4] if len(sys.argv) > 4 else "manifest.tsv"
man = pd.read_csv(os.path.join(ROOT, MANIFEST), sep="\t", header=None)
man.columns = ["slide", "imzml", "mask", "mark", "lo", "hi"][:man.shape[1]]          # optional per-row mass window (2026-12-01)
row = man.iloc[TASK]
SL = row.slide
od = os.path.join(OUT, SL)
os.makedirs(od, exist_ok=False)
logf = open(os.path.join(od, "log.txt"), "w")
BIN, TOL, MIN_PRESENCE = 0.0005, 10.0, 0.001
LO = float(sys.argv[5]) if len(sys.argv) > 5 else 70.0     # acquisition window of the run
HI = float(sys.argv[6]) if len(sys.argv) > 6 else 600.0
if "lo" in man.columns and pd.notna(row.lo):
    LO, HI = float(row.lo), float(row.hi)
C13 = 1.003355


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()


imz = os.path.join(ROOT, SL, os.path.basename(row.imzml))
p = ImzMLParser(imz)
coords = np.array([c[:2] for c in p.coordinates]) - 1
n = len(coords)
region = np.array(["tissue"] * n, dtype=object); mflag = np.zeros(n, bool)
mk = os.path.join(ROOT, SL, "matrix_mask.csv")
has_mask = os.path.exists(mk)
if has_mask:
    m = pd.read_csv(mk)
    where = pd.Series(np.arange(n), index=pd.MultiIndex.from_arrays([coords[:, 0], coords[:, 1]]))
    j = where.reindex(pd.MultiIndex.from_arrays([m.col.to_numpy(), m.row.to_numpy()]))
    ok = j.notna().to_numpy()
    say(f"{SL} ({row.mark}): {n:,} pixels; mask rows {len(m):,}, joined {ok.sum():,} ({100 * ok.mean():.1f} % of mask rows); "
        f"imzML pixels covered {100 * ok.sum() / n:.1f} %")
    jj = j[ok].astype(int).to_numpy()
    region[:] = "unmasked"
    region[jj] = m.region.to_numpy()[ok]
    mflag[jj] = m.matrix_flag.to_numpy(bool)[ok]
    tis = np.where((region != "matrix") & (region != "unmasked") & ~mflag)[0]
    sq = np.where(region == "matrix")[0]
else:
    say(f"{SL} ({row.mark}): {n:,} pixels; NO MASK, all pixels treated as tissue, no square")
    tis, sq = np.arange(n), np.array([], int)
say(f"tissue pixels {len(tis):,}; square pixels {len(sq)}; regions {pd.Series(region).value_counts().to_dict()}")


def accumulate(idx):
    nb = int((HI - LO) / BIN) + 1
    s = np.zeros(nb); c = np.zeros(nb)
    for i in idx:
        mz, it = p.getspectrum(int(i))
        k = ((mz - LO) / BIN).astype(np.int64); ok = (k >= 0) & (k < nb) & (it > 0)
        np.add.at(s, k[ok], it[ok]); np.add.at(c, k[ok], 1)
    return s / max(len(idx), 1), c / max(len(idx), 1)


ts, tc = accumulate(np.arange(n))                       # every pixel of the run, matrix included
ms = accumulate(sq)[0] if len(sq) else np.zeros_like(ts)
w = np.ones(7)
tsum = np.convolve(ts, w, "same"); msum = np.convolve(ms, w, "same"); tfrac = np.minimum(np.convolve(tc, w, "same"), 1.0)
pk, _ = find_peaks(tsum, distance=8, prominence=np.percentile(tsum[tsum > 0], 50))
mzc = LO + (np.arange(len(ts)) + 0.5) * BIN
rows = []
for i in pk:
    if tfrac[i] < MIN_PRESENCE or i < 3 or i + 4 > len(ts):
        continue
    sl = slice(i - 3, i + 4)
    rows.append(dict(mz=float(np.average(mzc[sl], weights=ts[sl] + 1e-12)), tissue_mean=tsum[i], pixel_fraction=tfrac[i],
                     matrix_mean=msum[i], tissue_over_matrix=tsum[i] / max(msum[i], 1e-9) if len(sq) else np.nan))
pkd = pd.DataFrame(rows).sort_values("mz").reset_index(drop=True)
iso = np.zeros(len(pkd), bool)
for j_, r in pkd.iterrows():
    par = pkd[np.abs(pkd.mz - (r.mz - C13)) <= r.mz * 3e-6]
    if len(par) and r.tissue_mean < 0.6 * par.tissue_mean.max():
        iso[j_] = True
pkd["is_13c"] = iso
say(f"peaks kept {len(pkd)} (13C isotopes flagged, kept: {iso.sum()}); tissue/matrix >= 3: "
    f"{int((pkd.tissue_over_matrix >= 3).sum()) if len(sq) else 'n/a'}")

t = pkd.mz.to_numpy()
from scipy import sparse
indptr = [0]; cols, vals = [], []
for i in range(n):
    mz, it = p.getspectrum(i)
    k = np.clip(np.searchsorted(t, mz), 1, len(t) - 1)
    k = np.where(np.abs(mz - t[k - 1]) < np.abs(mz - t[k]), k - 1, k)
    ok = (np.abs(mz - t[k]) <= t[k] * TOL * 1e-6) & (it > 0)
    kk, vv = k[ok], it[ok].astype(np.float32)
    if len(kk):                                           # the maximum within the window, per peak
        o = np.lexsort((-vv, kk)); kk, vv = kk[o], vv[o]; first = np.r_[True, kk[1:] != kk[:-1]]; kk, vv = kk[first], vv[first]
    cols.append(kk.astype(np.int32)); vals.append(vv); indptr.append(indptr[-1] + len(kk))
    if i % 50000 == 0:
        say(f"  extracted {i:,} / {n:,}")
X = sparse.csr_matrix((np.concatenate(vals), np.concatenate(cols), np.array(indptr, np.int64)), shape=(n, len(t)))
pkd["coverage_all_pixels"] = np.asarray((X > 0).mean(0)).ravel(); pkd["coverage_tissue"] = np.asarray((X[tis] > 0).mean(0)).ravel()
pkd.to_csv(os.path.join(od, "peaks.csv"), index=False)
sparse.save_npz(os.path.join(od, "cube_X.npz"), X)
np.savez_compressed(os.path.join(od, "cube_meta.npz"), x=coords[:, 0], y=coords[:, 1], region=region.astype(str),
                    matrix_flag=mflag, mz=t, has_mask=has_mask)
say(f"stored: {n:,} pixels x {len(t):,} peaks, {X.nnz:,} nonzero values ({100 * X.nnz / max(n * len(t), 1):.1f} %)")
say("done")
