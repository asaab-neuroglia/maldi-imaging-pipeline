"""Evaluation of an ion-image encoder on held-out labs, version 2 (revised after a review of version 1, 2026-11-28).

Changes from version 1 (not part of this repository):
- Controls: image-only 8 x 8, mask-only 8 x 8, image + mask 8 x 8 (the version 1 baseline), PCA of the image (64
  components fitted on 50,000 train images), and optionally a random-weight encoder (embed_random_encoder.py), so that
  outline and acquisition geometry (mask-only) are separated from the ion pattern (image-only).
- Ion-identity retrieval is reported per held-out lab and macro-averaged over labs, with a 95 % interval from 2,000
  bootstrap resamples of labs (labs are the independent units), next to the pooled value; also with the gallery
  restricted to the query's polarity, and by native pixel size when the library is a patch library.
- Coverage: the held-out labs and datasets present in this library, compared with a reference split (the whole-section
  run), by polarity and native pixel size, so that labs lost to patch filtering are visible.
Test 2 (linear probes of m/z band and polarity) is kept, with the controls added.
Output in <out>: eval_summary.csv, eval_retrieval_by_lab.csv, eval_coverage.csv, eval_log.txt
Run: python -I eval_ion_encoder_v2.py <encoder_dir> <library_dir> <catalogue_std.csv> <out> [random_encoder_dir|-]
     [reference_split.csv]
"""
import glob, os, sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ENC, LIB, CAT, OUT = sys.argv[1:5]
RND = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else ""
REFS = sys.argv[6] if len(sys.argv) > 6 else ""
os.makedirs(OUT, exist_ok=True)
logf = open(os.path.join(OUT, "eval_log.txt"), "w")


def say(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n")


def unit(v):
    v = v.astype(np.float32)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-8)


idx = pd.read_csv(os.path.join(ENC, "embeddings_index.csv.gz"))
PATCH = bool(glob.glob(os.path.join(LIB, "patches_*.npz")))
pat = "patches_*.npz" if PATCH else "lib_*.npz"
imgs, masks = [], []
for f in sorted(glob.glob(os.path.join(LIB, pat)), key=lambda p: int(p.split("_")[-1].split(".")[0])):
    z = np.load(f)
    if len(z["images"]):
        imgs.append(z["images"]); masks.append(z["masks"])
imgs = np.concatenate(imgs); masks = np.concatenate(masks)
N = len(imgs)
assert N == len(idx)
GM = idx.g_mask.to_numpy()
rng = np.random.default_rng(0)


def block8(a):
    out = np.zeros((len(a), 64), np.float32)
    for s in range(0, len(a), 50000):
        out[s:s + 50000] = a[s:s + 50000].reshape(-1, 8, 8, 8, 8).mean((2, 4)).reshape(-1, 64) / 255
    return out


I8 = block8(imgs)
M8 = np.zeros((N, 64), np.float32)
for s in range(0, N, 50000):
    M8[s:s + 50000] = block8(masks[GM[s:s + 50000]])
REPS = {"encoder": unit(np.load(os.path.join(ENC, "embeddings.npy")))}
if RND:
    REPS["random_encoder"] = unit(np.load(os.path.join(RND, "embeddings.npy")))
REPS["image+mask_8x8"] = unit(np.concatenate([I8, M8], 1))
REPS["image_8x8"] = unit(I8)
REPS["mask_8x8"] = unit(M8)
tr, te = (idx.split == "train").to_numpy(), (idx.split == "test").to_numpy()
fit = rng.choice(np.where(tr)[0], min(50000, tr.sum()), replace=False)
pca = PCA(64, random_state=0).fit(imgs[fit].reshape(len(fit), -1).astype(np.float32) / 255)
P = np.zeros((N, 64), np.float32)
for s in range(0, N, 50000):
    P[s:s + 50000] = pca.transform(imgs[s:s + 50000].reshape(-1, imgs.shape[1] * imgs.shape[2]).astype(np.float32) / 255)
REPS["pca64_image"] = unit(P)
del I8, M8, P
idx["ion"] = idx.formula.astype(str) + idx.adduct.astype(str)
idx["band"] = pd.cut(idx.mz, [0, 300, 600, 1e5], right=False, labels=["<300", "300-600", ">=600"]).astype(str)
say(f"layout {'patch' if PATCH else 'whole-section'}; images: train {tr.sum()}, held-out {te.sum()}, "
    f"own {(idx.split == 'own').sum()}; labs train {idx[tr].lab.nunique()}, held-out {idx[te].lab.nunique()}")

# ---- coverage against a reference split
if REFS:
    ref = pd.read_csv(REFS)
    cat = pd.read_csv(CAT, usecols=["dataset_id", "polarity", "pixel_um_x"])
    ref = ref.merge(cat, on="dataset_id", how="left")
    ref["in_library"] = ref.dataset_id.isin(set(idx.dataset_id))
    ref["um_bin"] = pd.cut(ref.pixel_um_x, [0, 10, 20, 30, 50, 100, 1e4], right=False).astype(str)
    cov = ref.groupby(["split", "polarity", "um_bin"]).agg(datasets=("dataset_id", "size"),
                                                          in_library=("in_library", "sum")).reset_index()
    cov.to_csv(os.path.join(OUT, "eval_coverage.csv"), index=False)
    for sp in ["train", "test", "own"]:
        h = ref[ref.split == sp]
        if len(h):
            say(f"coverage {sp}: datasets {h.in_library.sum()}/{len(h)}, labs {h[h.in_library].lab.nunique()}/"
                f"{h.lab.nunique()}")
    lost = sorted(set(ref[ref.split == "test"].lab) - set(ref[(ref.split == "test") & ref.in_library].lab))
    say(f"held-out labs absent from this library: {len(lost)} {lost}")
    say(cov[cov.split != "own"].to_string(index=False))

# ---- test 1: ion identity retrieval, pooled and per held-out lab
labs_per_ion = idx[tr].groupby("ion").lab.nunique()
ions = set(labs_per_ion[labs_per_ion >= 5].index)
q = np.where(te & idx.ion.isin(ions).to_numpy())[0]
g = np.where(tr & idx.ion.isin(ions).to_numpy())[0]
if len(q) > 20000:
    q = np.sort(rng.choice(q, 20000, replace=False))
ion_a, pol_a, lab_a = idx.ion.to_numpy(), idx.polarity.astype(str).to_numpy(), idx.lab.astype(str).to_numpy()
gi, gp = ion_a[g], pol_a[g]
freq_all = pd.Series(gi).value_counts(normalize=True)
say(f"test 1: {len(q)} queries from {len(set(lab_a[q]))} held-out labs, {len(g)} gallery images, {len(ions)} ions")
rows, perq = [], pd.DataFrame({"row": q, "lab": lab_a[q], "polarity": pol_a[q]})
perq["chance"] = pd.Series(ion_a[q]).map(freq_all).fillna(0).to_numpy()
if PATCH:
    perq["native_um"] = idx.native_um.to_numpy()[q]
CH = max(100, int(2e8 // len(g)))
for name, R in REPS.items():
    Rg = np.ascontiguousarray(R[g].T)
    for scope in ["all", "same polarity"]:
        h1 = np.zeros(len(q), bool); h10 = np.zeros(len(q), bool)
        for s in range(0, len(q), CH):
            qq = q[s:s + CH]
            sim = R[qq] @ Rg
            if scope == "same polarity":
                sim[pol_a[qq][:, None] != gp[None, :]] = -9
            top = np.argpartition(-sim, 10, axis=1)[:, :10]
            best = top[np.arange(len(qq)), np.argmax(np.take_along_axis(sim, top, 1), 1)]
            truth = ion_a[qq]
            h1[s:s + CH] = gi[best] == truth
            h10[s:s + CH] = (gi[top] == truth[:, None]).any(1)
        perq[f"{name}|{scope}|top1"] = h1; perq[f"{name}|{scope}|top10"] = h10
        bylab = perq.groupby("lab")[[f"{name}|{scope}|top1", f"{name}|{scope}|top10"]].mean()
        labs = bylab.index.to_numpy()
        boot = np.array([bylab.loc[rng.choice(labs, len(labs))].mean().to_numpy() for _ in range(2000)])
        for k, col in enumerate(bylab.columns):
            lo, hi = np.percentile(boot[:, k], [2.5, 97.5])
            rows.append(dict(test=f"ion identity {col.split('|')[2]}", scope=scope, rep=name,
                             pooled=perq[col].mean(), lab_macro=bylab[col].mean(), ci_lo=lo, ci_hi=hi,
                             chance_pooled=perq.chance.mean() if col.endswith("top1") else np.nan))
        say(f"  {name} [{scope}]: top-1 pooled {h1.mean():.4f}, lab-macro {bylab.iloc[:, 0].mean():.4f} "
            f"(95 % CI {np.percentile(boot[:, 0], 2.5):.4f} to {np.percentile(boot[:, 0], 97.5):.4f}); "
            f"top-10 lab-macro {bylab.iloc[:, 1].mean():.4f}")
say(f"chance top-1 pooled {perq.chance.mean():.4f}, lab-macro {perq.groupby('lab').chance.mean().mean():.4f}")
perq.groupby("lab").mean(numeric_only=True).assign(queries=perq.groupby("lab").size()).to_csv(
    os.path.join(OUT, "eval_retrieval_by_lab.csv"))
if PATCH:
    perq["um_bin"] = pd.cut(perq.native_um, [0, 15, 25, 40, 1e4], right=False).astype(str)
    cols = [c for c in perq.columns if c.endswith("|all|top1")]
    say("top-1 by native pixel size (pooled):\n" + perq.groupby("um_bin")[cols].mean().assign(
        queries=perq.groupby("um_bin").size()).round(4).to_string())

# ---- test 2: linear probes
for target in ["band", "polarity"]:
    ok = (idx[target].notna() & (idx[target].astype(str) != "nan")).to_numpy()
    a, b = np.where(tr & ok)[0], np.where(te & ok)[0]
    if len(a) > 200000:
        a = rng.choice(a, 200000, replace=False)
    for name, R in REPS.items():
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(R[a], idx[target].to_numpy()[a])
        pred = clf.predict(R[b])
        ba = balanced_accuracy_score(idx[target].to_numpy()[b], pred)
        lb = pd.DataFrame({"lab": lab_a[b], "y": idx[target].to_numpy()[b], "p": pred})
        lm = lb.groupby("lab").apply(lambda h: balanced_accuracy_score(h.y, h.p) if h.y.nunique() > 1 else np.nan)
        rows.append(dict(test=f"probe {target}", scope="all", rep=name, pooled=ba, lab_macro=float(np.nanmean(lm)),
                         chance_pooled=1 / idx[target][ok].nunique()))
        say(f"test 2 {target}: {name} balanced accuracy pooled {ba:.3f}, lab-macro {np.nanmean(lm):.3f}")
pd.DataFrame(rows).to_csv(os.path.join(OUT, "eval_summary.csv"), index=False)
say("done")
