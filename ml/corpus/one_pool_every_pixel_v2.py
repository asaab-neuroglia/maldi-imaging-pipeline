"""VERSION 2 (2026-12-01) of the ONE pool of EVERY pixel and EVERY peak of the group's brain slides. Version 1
(not part of this repository) was never run to the end.

Rules (decisions of 2026-11-28 and 2026-12-01): no external labels, no annotations, no slide, run, lab or group
identity given to the model; identities serve only the tests afterwards. Every pixel of every slide trains the model.

Corrections of version 1 (review of 2026-12-01):
1. No presence mask in the input. Version 1 gave the encoder, beside the values, the slide's list of present peaks,
   which is constant within a slide and therefore names the slide. Here a peak the slide does not have enters at the
   middle of the scale (0.5) and is left out of the loss only. Because the 50-900 runs have peaks the 70-600 runs lack,
   peaks outside the shared window (70 to 600) are set to 0.5 in the input of half of the training pixels at random, so
   that the code of a pixel does not depend on whether its run reached above 600.
2. Values as in version 1: the rank quantile of the pixel's ratio within its slide, absent pixels tied at their average
   rank, so that each peak has the same uniform scale in every slide and a run's sensitivity (its detection rate) drops
   out. (The review of 2026-12-01 had proposed a fixed value for absent pixels; the synthetic test of the same day showed
   that this lets the detection rate through: a run with planted low sensitivity then formed its own regions. Corrected.)
   Stored sparse: detected values, and per slide and peak the value of the tied absent pixels.
3. Held-out validation. Besides the model on all pixels (maps), two models are trained on one fold each, New York 2025
   or Zurich 2026, and their regions are assigned to the pixels of the other fold. Markers are measured only on the
   held-out slides, so a peak cannot pass because it built the regions. A REPRODUCIBLE MARKER passes in both directions
   (trained on Zurich and tested on New York, and the reverse) for regions matched between the two models.
4. Peak matching. Peaks are matched across slides within TOL_PPM; a slide's systematic mass offset is measured on the
   peaks most slides share and removed before the final matching; a chain longer than TOL_PPM or holding two peaks of one
   slide is split at its largest gap until neither holds (version 1 let a second peak of a slide overwrite the first).
5. Peaks enter the model when they occur in slides of at least MIN_GROUPS cohort groups (default 2). A peak of one slide
   or one cohort only can carry nothing but that slide's or cohort's identity in a pooled model; version 1 required 5
   slides, which could exclude real peaks of 2 to 4 slides of different cohorts. Every excluded peak is listed.
6. Leak test. The share of the code's variance explained by slide, by cohort group, by matrix and by mass window, over
   all pixels and within each region, and per region the largest share of its pixels from one slide and one group.

Input: the version 3 peak tables (build_own_peak_cubes_v3.py: cube_X.npz sparse, cube_meta.npz, peaks.csv) and
pool_manifest_v3.json (names, group, fold, matrix, mark; make_synthetic_pool_test.py writes one for a test).
Matrix pixels: the slide's blank-defined mask (matrix_flag) where it exists; in every slide the named non-tissue groups
of acquired pixels (bare-matrix squares, reference spots, blanks). A slide without a blank-defined mask keeps its
off-tissue pixels inside the acquired area; slides.csv names each slide's mask.
Settings (environment): TOL_PPM 5, MIN_GROUPS 2, EPOCHS 12, EXCLUDE_FAILED 0 (1 leaves out slides marked failed),
MATCH_ONLY 0 (1: stop after the peak matching), TIMING 0 (1: prepare the data, train ONE pass of the model on all pixels, log time per batch, memory and the projected
time of the full run, then stop).
Run: python one_pool_every_pixel_v2.py <pool_manifest.json> <out> <polarity> <K>
"""
import json, os, sys, time
import numpy as np
import pandas as pd
from scipy import ndimage, sparse
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

MAN, OUT, POL, K = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
E = os.environ.get
TOL = float(E("TOL_PPM", "5")); MIN_GROUPS = int(E("MIN_GROUPS", "2")); EPOCHS = int(E("EPOCHS", "12"))
EXCL_FAILED = E("EXCLUDE_FAILED", "0") == "1"; CORE = (70.0, 600.0); TIMING = E("TIMING", "0") == "1"
if TIMING:
    EPOCHS = 1
import resource
T_START = time.time()


def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6      # GB (Linux reports kB)
SEED = 20261201; BS = 2048; HIDE_P = 0.5; DROP_P = 0.15; NPERM = 20
DROP = {"matrix", "Matrix", "ref_spot", "NEDC_blank", "9AA_blank"}
os.makedirs(OUT, exist_ok=False)
for d in ("labels_full", "labels_heldout"):
    os.makedirs(os.path.join(OUT, d))
logf = open(os.path.join(OUT, "log.txt"), "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()


cubes = [c for c in json.load(open(MAN))["cubes"] if c["lab"] == "own" and c["polarity"] == POL and c.get("tissue", "brain") == "brain"
         and not (EXCL_FAILED and c.get("mark") == "failed")]
S = len(cubes); say(f"{S} brain slides of polarity {POL}; settings TOL_PPM {TOL}, MIN_GROUPS {MIN_GROUPS}, EPOCHS {EPOCHS}, K {K}, "
                     f"EXCLUDE_FAILED {EXCL_FAILED}")
GROUP = np.array([c["group"] for c in cubes]); FOLD = np.array([c["fold"] for c in cubes]); MATRIX = np.array([c["matrix"] for c in cubes])


# ---------------------------------------------------------------- pixels of tissue
def tissue(c, meta):
    x = meta["x"].astype(int); y = meta["y"].astype(int); keep = ~meta["matrix_flag"].astype(bool)
    H, W = y.max() + 1, x.max() + 1; acq = np.zeros((H, W), bool); acq[y, x] = True; lab, n = ndimage.label(acq)
    names = c.get("names") or []
    if n != len(names):
        sz = ndimage.sum(acq, lab, range(1, n + 1)); acq[np.isin(lab, [i + 1 for i, s in enumerate(sz) if s < 50])] = False; lab, n = ndimage.label(acq)
    if n == len(names) and n > 0:
        cen = ndimage.center_of_mass(acq, lab, range(1, n + 1)); order = sorted(range(1, n + 1), key=lambda l: cen[l - 1][1])
        bad = [l for nm, l in zip(names, order) if nm in DROP]; sec = {l: nm for nm, l in zip(names, order)}; how = "named"
    else:                                                 # names do not fit: groups below 2 % of the pixels are not tissue
        sz = ndimage.sum(acq, lab, range(1, n + 1)); bad = [i + 1 for i, s in enumerate(sz) if s < 0.02 * acq.sum()]; sec = {}
        how = f"{n} groups for {len(names)} names; groups < 2 % dropped"
    pl = lab[y, x]
    return keep & ~np.isin(pl, bad) & (pl > 0), np.array([sec.get(l, "") for l in pl], dtype=object), how


# ---------------------------------------------------------------- peak matching
mzs = [pd.read_csv(os.path.join(c["cube"], "peaks.csv")).mz.to_numpy(float) for c in cubes]
own = np.concatenate([np.full(len(m), i) for i, m in enumerate(mzs)]); raw = np.concatenate(mzs)


def match(off):
    mz = raw * (1 - off[own] * 1e-6); o = np.argsort(mz, kind="stable"); ms = mz[o]; so = own[o]
    st = np.where(np.r_[True, np.diff(ms) > ms[1:] * TOL * 1e-6])[0]; stack = list(zip(st, np.r_[st[1:], len(ms)])); groups = []; nsplit = 0
    while stack:
        a, b = stack.pop()
        if b - a == 1 or ((ms[b - 1] - ms[a]) / ms[a] * 1e6 <= TOL and len(np.unique(so[a:b])) == b - a):
            groups.append((a, b)); continue
        cut = a + 1 + int(np.argmax(np.diff(ms[a:b]))); stack += [(a, cut), (cut, b)]; nsplit += 1
    groups.sort(); gid = np.empty(len(ms), int)
    for g, (a, b) in enumerate(groups):
        gid[o[a:b]] = g
    return gid, mz, len(groups), nsplit


# Slide mass offsets, estimated without the grouping (the iterative estimate of 1 Dec afternoon did not converge: the
# shared-peak set it used changed with every pass). Each pair of slides is compared on its 400 strongest peaks
# (13C isotopes left out): the mode of the ppm differences to the nearest strong peak of the other slide within 15 ppm,
# refined as the median within 1 ppm of the mode, needs >= 15 such peaks; one offset per slide is then fitted to all
# pairs by weighted least squares (mean offset 0). Matching runs once on the corrected masses.
def strong(i):
    pk = pd.read_csv(os.path.join(cubes[i]["cube"], "peaks.csv"))
    if "is_13c" in pk:
        pk = pk[~pk.is_13c.astype(bool)]
    return np.sort(pk.nlargest(400, "tissue_mean").mz.to_numpy(float)) if "tissue_mean" in pk else np.sort(pk.mz.to_numpy(float))


ST = [strong(i) for i in range(S)]; pairs_d = []
for i in range(S):
    for j in range(i + 1, S):
        a, b = ST[i], ST[j]; k = np.clip(np.searchsorted(b, a), 1, len(b) - 1); k = np.where(np.abs(a - b[k - 1]) < np.abs(a - b[k]), k - 1, k)
        d = (a - b[k]) / b[k] * 1e6; d = d[np.abs(d) < 15]
        if len(d) < 15:
            continue
        h, e = np.histogram(d, bins=np.arange(-15, 15.25, 0.25)); mode = e[h.argmax()] + 0.125; dd = d[np.abs(d - mode) <= 1]
        if len(dd) >= 15:
            pairs_d.append((i, j, float(np.median(dd)), len(dd)))
L = np.zeros((S, S)); rhs = np.zeros(S)
for i, j, d, n in pairs_d:                               # minimise sum n (o_i - o_j - d)^2
    L[i, i] += n; L[j, j] += n; L[i, j] -= n; L[j, i] -= n; rhs[i] += n * d; rhs[j] -= n * d
A = np.vstack([L, np.ones(S)]); off = np.linalg.lstsq(A, np.r_[rhs, 0.0], rcond=None)[0]
res = np.array([abs(off[i] - off[j] - d) for i, j, d, n in pairs_d]); npair = np.bincount([p[0] for p in pairs_d] + [p[1] for p in pairs_d], minlength=S)
say(f"slide offsets from {len(pairs_d)} slide pairs (of {S * (S - 1) // 2}); disagreement of a pair with the fitted offsets: median {np.median(res):.2f} ppm, "
    f"90th percentile {np.percentile(res, 90):.2f} ppm; slides without any usable pair: {[cubes[i]['slide'] for i in range(S) if npair[i] == 0]}")
gid, mzc, G, nsplit = match(off)
med = pd.Series(mzc).groupby(gid).median().to_numpy(); cnt = np.bincount(gid, minlength=G); common = cnt >= max(2, S // 2)
dev = (mzc - med[gid]) / med[gid] * 1e6; nc = np.array([((own == i) & common[gid]).sum() for i in range(S)])
step = np.array([np.median(dev[(own == i) & common[gid]]) if nc[i] >= 20 else np.nan for i in range(S)])
say(f"matching: {G:,} global peaks, {nsplit} chains split; peaks shared by >= half of the slides {int(common.sum())}; remaining offset of a slide "
    f"on those peaks: largest {np.nanmax(np.abs(step)):.2f} ppm, median {np.nanmedian(np.abs(step)):.2f} ppm")
if E("MATCH_ONLY", "0") == "1":
    pd.DataFrame(dict(slide=[c["slide"] for c in cubes], offset_ppm=off, pairs=npair, shared_peaks=nc, remaining_ppm=step)).to_csv(
        os.path.join(OUT, "slide_offsets_match_only.csv"), index=False, float_format="%.3f")
    say("done (matching only)"); sys.exit(0)
gmz = pd.Series(raw).groupby(gid).median().to_numpy()      # uncorrected median m/z of each global peak
gs = [set() for _ in range(G)]; nsl = np.zeros(G, int)
for i in range(S):
    u = np.unique(gid[own == i]); nsl[u] += 1
    for g in u:
        gs[g].add(GROUP[i])
ngr = np.array([len(s) for s in gs]); inmodel = ngr >= MIN_GROUPS
col = -np.ones(G, int); col[inmodel] = np.arange(inmodel.sum()); P = int(inmodel.sum()); MZ = gmz[inmodel]
pd.DataFrame(dict(global_peak=np.arange(G), mz=gmz, slides=nsl, groups=ngr, cohort_groups=[";".join(sorted(s)) for s in gs],
                  in_model=inmodel, model_column=col)).to_csv(os.path.join(OUT, "peaks_global.csv"), index=False, float_format="%.6f")
pd.DataFrame(dict(slide=[c["slide"] for c in cubes], offset_ppm_removed=off)).to_csv(os.path.join(OUT, "slide_offsets.csv"), index=False, float_format="%.3f")
say(f"global peaks {G:,}; in slides of >= {MIN_GROUPS} cohort groups: {P:,} enter the model; {G - P:,} excluded (listed in peaks_global.csv)")
say("mass offsets removed before matching (ppm): " + ", ".join(f"{c['slide']} {o:+.2f}" for c, o in zip(cubes, off)))
EXTRA = (MZ < CORE[0]) | (MZ > CORE[1])

# ---------------------------------------------------------------- values per slide
Q, OBS, Z0, XY, SEC, rows = [], [], [], [], [], []
for i, c in enumerate(cubes):
    meta = np.load(os.path.join(c["cube"], "cube_meta.npz"), allow_pickle=False)
    X = sparse.load_npz(os.path.join(c["cube"], "cube_X.npz")).tocsr(); pmz = pd.read_csv(os.path.join(c["cube"], "peaks.csv")).mz.to_numpy(float)
    assert X.shape[1] == len(pmz), f"{c['slide']}: cube and peak list disagree"
    use, secname, how = tissue(c, meta); X = X[np.where(use)[0]]; n = X.shape[0]
    core = (pmz >= CORE[0]) & (pmz <= CORE[1]); tic = np.asarray(X[:, core].sum(1)).ravel().astype(np.float64)
    inv = np.where(tic > 0, 1.0 / np.where(tic > 0, tic, 1.0), 0.0)
    cj = col[gid[own == i]]; sel = np.where(cj >= 0)[0]; assert len(np.unique(cj[sel])) == len(sel), "two peaks of one slide in one model column"
    R = sparse.csc_matrix(sparse.diags(inv) @ X[:, sel])
    R.sort_indices(); data = np.empty(R.nnz, np.uint8); z0 = np.full(P, 0.5, np.float32)
    for j in range(R.shape[1]):
        a, b = R.indptr[j], R.indptr[j + 1]; n0 = n - (b - a); z0[cj[sel][j]] = (n0 + 1) / 2 / n if n0 else 0.0
        if b > a:                                         # detected pixels rank above every absent pixel
            data[a:b] = np.maximum(1, np.round((n0 + rankdata(R.data[a:b])) / n * 255)).astype(np.uint8)
    Qi = sparse.csc_matrix((data, R.indices.copy(), R.indptr.copy()), shape=R.shape)
    co = Qi.tocoo(); Qi = sparse.csr_matrix((co.data, (co.row, cj[sel][co.col])), shape=(n, P), dtype=np.uint8); del co
    ob = np.zeros(P, bool); ob[cj[sel]] = True
    Q.append(Qi); OBS.append(ob); Z0.append(z0); XY.append(np.stack([meta["x"][use], meta["y"][use]], 1).astype(np.int32)); SEC.append(secname[use].astype(str))
    hm = bool(meta["has_mask"]) if "has_mask" in meta.files else False
    rows.append(dict(slide=c["slide"], group=c["group"], fold=c["fold"], matrix=c["matrix"], mark=c.get("mark", ""), pixels=n,
                     matrix_mask="blank-defined" if hm else "none (off-tissue pixels inside the acquired area remain)", sections=how,
                     peaks=len(pmz), model_peaks_observed=int(ob.sum()), highest_peak_mz=float(pmz.max()), nonzero=int(Qi.nnz)))
    say(f"{c['slide']}: {n:,} pixels ({rows[-1]['matrix_mask']}; {how}); {int(ob.sum()):,} of its {len(pmz):,} peaks are model peaks; nonzero {Qi.nnz:,}")
    del X, R
SL = pd.DataFrame(rows); SL["window"] = np.where(SL.highest_peak_mz > 650, "above_600", "to_600"); SL.to_csv(os.path.join(OUT, "slides.csv"), index=False)
WINDOW = SL.window.to_numpy()
say(f"pixels {SL.pixels.sum():,}; nonzero values {SL.nonzero.sum():,} (about {SL.nonzero.sum() * 5 / 1e9:.1f} GB in memory)")

# ---------------------------------------------------------------- model
import torch
import torch.nn as nn
torch.manual_seed(SEED); dev = "cuda" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(int(E("SLURM_CPUS_PER_TASK", "4")))
OBS_T = torch.from_numpy(np.stack(OBS)); EXTRA_T = torch.from_numpy(EXTRA); Z0_A = np.stack(Z0)


def dense(Xs, sids):
    """Rows of the sparse store as values 0 to 1: absent pixels at their slide's tied value, missing peaks at 0.5."""
    x = Z0_A[sids].copy(); co = Xs.tocoo(); x[co.row, co.col] = co.data / 255.0; return torch.from_numpy(x)


class AE(nn.Module):
    def __init__(s, p, d=32):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(p, 512), nn.GELU(), nn.Linear(512, 256), nn.GELU(), nn.Linear(256, d))
        s.dec = nn.Sequential(nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 512), nn.GELU(), nn.Linear(512, p), nn.Sigmoid())

    def forward(s, x):
        return s.dec(s.enc(x))


def train(slides, tag):
    Xtr = sparse.vstack([Q[i] for i in slides]).tocsr(); sid = np.concatenate([np.full(Q[i].shape[0], i) for i in slides]); N = Xtr.shape[0]
    torch.manual_seed(SEED); net = AE(P).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * (N // BS + 1)); rng = np.random.default_rng(SEED)
    say(f"[{tag}] training on every pixel of {len(slides)} slides: {N:,} pixels x {P:,} peaks; device {dev}")
    for ep in range(EPOCHS):
        perm = rng.permutation(N); tot = 0.0; t0 = time.time(); nb = N // BS + 1
        for bi, a in enumerate(range(0, N, BS)):
            if bi in (50, 500) or (bi and bi % 2000 == 0):
                el = time.time() - t0; say(f"[{tag}] batch {bi:,}/{nb:,}: {el / bi:.3f} s per batch; epoch projected {el / bi * nb / 60:.0f} min; "
                                           f"peak memory {rss():.1f} GB")
            b = np.sort(perm[a:a + BS]); x = dense(Xtr[b], sid[b]).to(dev); m = OBS_T[torch.from_numpy(sid[b])].to(dev)
            hide = (torch.rand(len(b), 1, device=dev) < HIDE_P) & EXTRA_T.to(dev)[None, :]
            xin = x.masked_fill(hide | ((torch.rand_like(x) < DROP_P) & m), 0.5)
            loss = (((net(xin) - x) ** 2) * m).sum() / m.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item() * len(b)
        say(f"[{tag}] epoch {ep + 1}/{EPOCHS}: reconstruction error {tot / N:.4f} ({time.time() - t0:.0f} s)")
    torch.save(net.state_dict(), os.path.join(OUT, f"model_{tag}.pt")); net.eval(); return net


def encode(net, i):
    out = []
    with torch.no_grad():
        for a in range(0, Q[i].shape[0], 20000):
            blk = Q[i][a:a + 20000]; out.append(net.enc(dense(blk, np.full(blk.shape[0], i)).to(dev)).cpu().numpy())
    return np.vstack(out) if out else np.zeros((0, 32), np.float32)


def auc_table(i, lab):
    """Per region k (>= 1 % of the slide's pixels): AUC of region against the rest for every model peak the slide holds
    (NaN for peaks it lacks), and the share of the region's pixels with the peak. Exact, ties counted half."""
    Qc = Q[i].tocsc(); n = len(lab); cnt = np.bincount(lab, minlength=K); ks = [k for k in range(K) if cnt[k] >= 0.01 * n and cnt[k] < n]
    A = {k: np.full(P, np.nan, np.float32) for k in ks}; F = {k: np.full(P, np.nan, np.float32) for k in ks}
    for j in np.where(OBS[i])[0]:
        a, b = Qc.indptr[j], Qc.indptr[j + 1]; r = Qc.indices[a:b]; v = Qc.data[a:b].astype(np.int64)
        h = np.bincount(lab[r] * 256 + v, minlength=K * 256).reshape(K, 256).astype(np.float64); h[:, 0] += cnt - h.sum(1)
        tot = h.sum(0)
        for k in ks:
            hin = h[k]; hout = tot - hin; below = np.cumsum(hout) - hout
            A[k][j] = float((hin * (below + 0.5 * hout)).sum() / (cnt[k] * (n - cnt[k]))); F[k][j] = float(1 - hin[0] / cnt[k])
    return A, F


def eta2(Z, labels):
    """Share of the variance of the code explained by a grouping of the pixels (mean over the code's dimensions)."""
    mu = Z.mean(0); tot = ((Z - mu) ** 2).sum(0); bet = np.zeros(Z.shape[1])
    for g in np.unique(labels):
        m = labels == g; bet += m.sum() * (Z[m].mean(0) - mu) ** 2
    return float(np.mean(bet / np.maximum(tot, 1e-12)))


def leak(Z, sid, lab, tag):
    sid = np.asarray(sid); res = dict(model=tag, slide=eta2(Z, sid), cohort_group=eta2(Z, GROUP[sid]), matrix=eta2(Z, MATRIX[sid]),
                                      window=eta2(Z, WINDOW[sid]))
    w = []; v = []
    for k in np.unique(lab):
        m = lab == k
        if len(np.unique(sid[m])) > 1:
            w.append(m.sum()); v.append(eta2(Z[m], sid[m]))
    res["slide_within_region"] = float(np.average(v, weights=w)) if w else np.nan
    return res


def region_table(sid, lab, tag):
    sid = np.asarray(sid); out = []; ns = np.bincount(sid, minlength=S); share_slide = ns / len(sid)
    for k in range(K):
        m = lab == k; n1 = int(m.sum())
        if n1 == 0:
            continue
        bs = np.bincount(sid[m], minlength=S); bg = pd.Series(GROUP[sid[m]]).value_counts()
        top = int(bs.argmax())
        out.append(dict(model=tag, region=k, pixels=n1, slides_holding=int(((bs >= 0.01 * ns) & (ns > 0)).sum()),
                        groups_holding=int((bg >= 0.01 * n1).sum()), largest_slide=cubes[top]["slide"], largest_slide_share=round(bs[top] / n1, 3),
                        that_slide_share_of_all=round(float(share_slide[top]), 3),
                        largest_group=bg.index[0], largest_group_share=round(bg.iloc[0] / n1, 3)))
    return out


say(f"data prepared in {(time.time() - T_START) / 60:.1f} min; peak memory {rss():.1f} GB")
from sklearn.cluster import KMeans
ALL = list(range(S)); LEAK, REG = [], []
if TIMING:
    t0 = time.time(); train(ALL, "timing"); ep = (time.time() - t0) / 60
    tr = [sum(Q[i].shape[0] for i in ALL if FOLD[i] != f) for f in sorted(set(FOLD))]
    say(f"TIMING: one pass over {sum(Q[i].shape[0] for i in ALL):,} pixels took {ep:.1f} min; peak memory {rss():.1f} GB. Projected training "
        f"with {int(E('EPOCHS_FULL', '12'))} passes: all pixels {ep * int(E('EPOCHS_FULL', '12')) / 60:.1f} h, the two fold models "
        f"{ep * int(E('EPOCHS_FULL', '12')) * sum(tr) / sum(Q[i].shape[0] for i in ALL) / 60:.1f} h together, plus encoding, k-means and AUCs")
    say("done (timing only)"); sys.exit(0)

# ---- model on every pixel of every slide: the maps
net = train(ALL, "all"); Zs = [encode(net, i) for i in ALL]; Z = np.vstack(Zs); sid = np.concatenate([np.full(len(z), i) for i, z in enumerate(Zs)])
km = KMeans(n_clusters=K, n_init=4, random_state=SEED).fit(Z); lab_all = km.labels_
for i in ALL:
    pd.DataFrame(dict(x=XY[i][:, 0], y=XY[i][:, 1], section=SEC[i], region=lab_all[sid == i])).to_csv(
        os.path.join(OUT, "labels_full", f"{cubes[i]['slide']}.csv.gz"), index=False)
LEAK.append(leak(Z, sid, lab_all, "all")); REG += region_table(sid, lab_all, "all")
FULL = {}
for i in ALL:
    A, F = auc_table(i, lab_all[sid == i])
    for k in A:
        FULL.setdefault(k, []).append(A[k])
full_med = {k: np.nanmedian(np.stack(v), 0) for k, v in FULL.items() if len(v) >= 2}
del Z, Zs

# ---- held-out folds: train on one fold, assign and measure on the other
folds = sorted(set(FOLD)); HO = {}
if len(folds) != 2:
    say(f"folds {folds}: the held-out test needs exactly two; skipped")
else:
    for test in folds:
        tr = [i for i in ALL if FOLD[i] != test]; te = [i for i in ALL if FOLD[i] == test]; tag = f"train_{'_'.join(sorted(set(FOLD[tr])))}"
        netf = train(tr, tag); Ztr = np.vstack([encode(netf, i) for i in tr])
        kmf = KMeans(n_clusters=K, n_init=4, random_state=SEED).fit(Ztr)
        sid_tr = np.concatenate([np.full(Q[i].shape[0], i) for i in tr]); REG += region_table(sid_tr, kmf.labels_, tag + "_training")
        LEAK.append(leak(Ztr, sid_tr, kmf.labels_, tag + "_training")); del Ztr
        Ate, Fte = {}, {}; Zte, sid_te, lab_te = [], [], []
        for i in te:
            z = encode(netf, i); lab = kmf.predict(z); Zte.append(z); sid_te.append(np.full(len(z), i)); lab_te.append(lab)
            pd.DataFrame(dict(x=XY[i][:, 0], y=XY[i][:, 1], section=SEC[i], region=lab)).to_csv(
                os.path.join(OUT, "labels_heldout", f"{cubes[i]['slide']}__{tag}.csv.gz"), index=False)
            A, F = auc_table(i, lab)
            for k in A:
                Ate.setdefault(k, {})[i] = A[k]; Fte.setdefault(k, {})[i] = F[k]
        Zte = np.vstack(Zte); sid_te = np.concatenate(sid_te); lab_te = np.concatenate(lab_te)
        LEAK.append(leak(Zte, sid_te, lab_te, tag + "_heldout_" + test)); REG += region_table(sid_te, lab_te, tag + "_heldout_" + test)
        HO[test] = dict(tag=tag, A=Ate, F=Fte)
        say(f"[{tag}] held-out {test}: {len(te)} slides, {len(lab_te):,} pixels assigned")
pd.DataFrame(LEAK).to_csv(os.path.join(OUT, "leak_test.csv"), index=False, float_format="%.4f")
pd.DataFrame(REG).to_csv(os.path.join(OUT, "regions.csv"), index=False)
say("\nleak test (share of the code's variance explained):\n" + pd.DataFrame(LEAK).round(3).to_string(index=False))


def summarise(Ad, perm_rng=None):
    """Per region: median held-out AUC per peak over the held-out slides holding the region, presence among them."""
    out = {}
    for k, d in Ad.items():
        if len(d) < 2:
            continue
        M = []
        for i, v in d.items():
            if perm_rng is not None:
                v = v.copy(); o = np.where(~np.isnan(v))[0]; v[o] = v[perm_rng.permutation(o)]
            M.append(v)
        M = np.stack(M)
        with np.errstate(all="ignore"):
            out[k] = (np.nanmedian(M, 0), (~np.isnan(M)).mean(0), len(d))
    return out


if len(HO) == 2:
    f1, f2 = folds; s1, s2 = summarise(HO[f1]["A"]), summarise(HO[f2]["A"])
    k1, k2 = sorted(s1), sorted(s2); C = np.zeros((len(k1), len(k2)))
    for a, ka in enumerate(k1):
        for b, kb in enumerate(k2):
            x, y = s1[ka][0] - 0.5, s2[kb][0] - 0.5; ok = ~np.isnan(x) & ~np.isnan(y)
            C[a, b] = np.corrcoef(x[ok], y[ok])[0, 1] if ok.sum() >= 20 else 0.0
    ra, rb = linear_sum_assignment(-np.nan_to_num(C)); pairs = [(k1[a], k2[b], C[a, b]) for a, b in zip(ra, rb) if C[a, b] >= 0.5]
    say(f"\nregions matched between the two held-out tests (r of held-out AUC profiles >= 0.5): {len(pairs)} of {min(len(k1), len(k2))}")

    def passing(t1, t2):
        up = np.zeros((len(pairs), P), bool); dn = np.zeros_like(up)
        for p, (ka, kb, r) in enumerate(pairs):
            (m1, pr1, _), (m2, pr2, _) = t1[ka], t2[kb]; ok = (pr1 >= 0.6) & (pr2 >= 0.6)
            with np.errstate(invalid="ignore"):
                up[p] = ok & (m1 >= 0.75) & (m2 >= 0.75); dn[p] = ok & (m1 <= 0.25) & (m2 <= 0.25)
        return up, dn
    up, dn = passing(s1, s2)
    null = [int(sum(x.sum() for x in passing(summarise(HO[f1]["A"], np.random.default_rng(SEED + t)), summarise(HO[f2]["A"], np.random.default_rng(SEED + 100 + t)))))
            for t in range(NPERM)]
    rows, summ = [], []
    for p, (ka, kb, r) in enumerate(pairs):
        best = max(full_med, key=lambda kf: np.corrcoef(*[np.nan_to_num(v - 0.5) for v in (full_med[kf], s1[ka][0])])[0, 1]) if full_med else -1
        summ.append({"pair": p, f"region_heldout_{f1}": ka, f"region_heldout_{f2}": kb, "match_r": round(r, 3),
                     f"heldout_slides_{f1}": s1[ka][2], f"heldout_slides_{f2}": s2[kb][2], "full_model_region": best,
                     "markers_higher": int(up[p].sum()), "markers_lower": int(dn[p].sum())})
        for j in np.where(up[p] | dn[p])[0]:
            rows.append({"pair": p, "full_model_region": best, "mz": float(MZ[j]), "direction": "higher" if up[p, j] else "lower",
                         f"auc_heldout_{f1}": float(s1[ka][0][j]), f"auc_heldout_{f2}": float(s2[kb][0][j]),
                         f"presence_{f1}": float(s1[ka][1][j]), f"presence_{f2}": float(s2[kb][1][j]),
                         "auc_full_model_in_sample": float(full_med[best][j]) if best in full_med else np.nan})
    allrows = []
    for p, (ka, kb, r) in enumerate(pairs):
        (m1, pr1, _), (m2, pr2, _) = s1[ka], s2[kb]
        allrows.append(pd.DataFrame({"pair": p, "mz": MZ, f"auc_heldout_{f1}": m1, f"auc_heldout_{f2}": m2, f"presence_{f1}": pr1, f"presence_{f2}": pr2}))
    if allrows:
        pd.concat(allrows).to_csv(os.path.join(OUT, "markers_all.csv.gz"), index=False, float_format="%.5f")
    SM = pd.DataFrame(summ); SM.to_csv(os.path.join(OUT, "marker_summary.csv"), index=False)
    RP = pd.DataFrame(rows); RP.to_csv(os.path.join(OUT, "reproducible_markers.csv"), index=False, float_format="%.6f")
    say(f"first held-out fold = {f1}, second = {f2}\n" + SM.to_string(index=False))
    say(f"reproducible markers (pass on held-out {f1} AND held-out {f2}): {int(up.sum() + dn.sum())}; "
        f"with peak identities permuted within each held-out slide ({NPERM} times): mean {np.mean(null):.1f}, max {max(null)}")
    if len(RP):
        with pd.option_context("display.width", 200, "display.max_rows", 400):
            say(RP.sort_values(["pair", "direction", f"auc_heldout_{f1}"], ascending=[True, True, False]).round(4).to_string(index=False))
say("done")
