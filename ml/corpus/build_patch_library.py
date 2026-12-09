"""Physical-size patch library for the ion-image encoder.

Every dataset is resampled to one physical grid of GRID um per pixel (default 25 um): area averaging when its native
pixel is finer, bilinear interpolation when coarser (the native pixel size is kept in the index, so that upsampled,
information-poor patches can be identified). Per ion image (FDR <= 10 %, no neutral loss or chemical modification):
divided by the TIC pixel by pixel inside the acquisition mask, resampled, scaled by the 99.5th percentile of its positive
pixels over the whole image (so intensities stay comparable between patches of one image), clipped to [0, 1], uint8.
Patches: P x P pixels (default 64, i.e. 1.6 mm), on a grid of non-overlapping positions whose mask coverage is >= 50 %;
up to K positions per dataset are drawn at random (seeded) and every ion image is cut at those positions, so that all
ions of a dataset share positions (needed for co-localization and region transfer). The mask patch is stored alongside.
Datasets without a pixel size, or whose mask holds no full patch, are listed in skipped_<task>.csv.
Output per shard: <out>/patches_<task>.npz (images, masks: (N, P, P) uint8) and <out>/pindex_<task>.csv.gz
(dataset_id, img_row, formula, adduct, mz, best_fdr, best_msm, py, px, native_um, mask_cov).
Run: python -I build_patch_library.py <ids.txt> <npz_dir>[,<dir2>] <catalogue_std.csv> <out> <task> <n> [GRID=25] [P=64] [K=6]
"""
import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ids_f, dirs, CAT, out = sys.argv[1], sys.argv[2].split(","), sys.argv[3], sys.argv[4]
task, n_tasks = int(sys.argv[5]), int(sys.argv[6])
GRID = float(sys.argv[7]) if len(sys.argv) > 7 else 25.0
P = int(sys.argv[8]) if len(sys.argv) > 8 else 64
K = int(sys.argv[9]) if len(sys.argv) > 9 else 6
os.makedirs(out, exist_ok=True)
px_um = pd.read_csv(CAT, usecols=["dataset_id", "pixel_um_x"]).set_index("dataset_id").pixel_um_x


def find(ds_id):
    for d in dirs:
        for p in (os.path.join(d, f"{ds_id}.npz"), os.path.join(d, ds_id[:4], f"{ds_id}.npz")):
            if os.path.exists(p):
                return p
    return None


def resample(stack, f):
    """stack (n, h, w) -> scale factor f = native_um / GRID (f < 1: coarser grid, area average; f > 1: bilinear)."""
    n, h, w = stack.shape
    th, tw = max(1, round(h * f)), max(1, round(w * f))
    t = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32))[:, None]
    t = F.adaptive_avg_pool2d(t, (th, tw)) if f < 1 else F.interpolate(t, size=(th, tw), mode="bilinear",
                                                                      align_corners=False)
    return t[:, 0].numpy()


ids = [l.strip() for l in open(ids_f) if l.strip()][task::n_tasks]
rng = np.random.default_rng(1000 + task)
imgs, masks, rows, skipped = [], [], [], []
nimg = 0
for k, ds_id in enumerate(ids):
    um = px_um.get(ds_id, np.nan)
    p = find(ds_id)
    if p is None or not np.isfinite(um) or um <= 0:
        skipped.append((ds_id, "no npz or pixel size")); continue
    z = np.load(p, allow_pickle=False)
    ions, im, tic, mask = z["ions"], z["images"], z["tic"], z["mask"].astype(bool)
    keep = np.array([(nl == "" and cm == "" and fd <= 0.1) for nl, cm, fd in
                     zip(ions["neutral_loss"], ions["chem_mod"], ions["best_fdr"])], bool)
    if im.shape[0] == 0 or keep.sum() == 0 or mask.sum() < 50:
        skipped.append((ds_id, "no usable ions")); continue
    ions = ions[keep]
    sel = np.where(keep)[0]
    if not np.isfinite(tic).all() or (tic[mask] <= 0).mean() > 0.5:
        tic = np.zeros(mask.shape, np.float64)
        for j in sel:
            tic += im[j]
    t = np.where(mask & (tic > 0), tic, np.nan).astype(np.float32)
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    m = mask[y0:y1, x0:x1]
    tc = t[y0:y1, x0:x1]
    f = um / GRID
    try:
        rm = resample(m[None].astype(np.float32), f)[0]
    except Exception as e:
        skipped.append((ds_id, f"resample failed {e!r}")); continue
    H, W = rm.shape
    pos = [(y, x) for y in range(0, H - P + 1, P) for x in range(0, W - P + 1, P) if rm[y:y + P, x:x + P].mean() >= 0.5]
    if not pos:
        skipped.append((ds_id, f"no full patch ({H}x{W} at {GRID} um)")); continue
    if len(pos) > K:
        pos = [pos[i] for i in rng.choice(len(pos), K, replace=False)]
    # ions in chunks of 32, so that memory stays bounded for large acquisitions
    pp = {q: [] for q in pos}
    for c0 in range(0, len(sel), 32):
        ch = im[sel[c0:c0 + 32], y0:y1, x0:x1].astype(np.float32)
        ch = np.where(np.isfinite(tc)[None], ch / tc[None], 0).astype(np.float32)
        ch[:, ~m] = 0
        r = resample(ch, f)
        scale = np.array([np.percentile(x[x > 0], 99.5) if (x > 0).any() else 1.0 for x in r], np.float32)
        u8 = np.round(255 * np.clip(r / scale[:, None, None], 0, 1)).astype(np.uint8)
        for (y, x) in pos:
            pp[(y, x)].append(u8[:, y:y + P, x:x + P])
        del ch, r, u8
    mu8 = np.round(255 * np.clip(rm, 0, 1)).astype(np.uint8)
    for (y, x) in pos:
        u = np.concatenate(pp[(y, x)])
        imgs.append(u); masks.append(np.repeat(mu8[None, y:y + P, x:x + P], len(u), 0))
        rows.append(pd.DataFrame({"dataset_id": ds_id, "img_row": np.arange(len(u)) + nimg, "formula": ions["formula"],
                                  "adduct": ions["adduct"], "mz": ions["mz"], "best_fdr": ions["best_fdr"],
                                  "best_msm": ions["best_msm"], "py": y, "px": x, "native_um": um,
                                  "mask_cov": float(rm[y:y + P, x:x + P].mean())}))
        nimg += len(u)
    del im, pp
    if k % 20 == 0:
        print(f"{k + 1}/{len(ids)} {ds_id}: {len(sel)} ions x {len(pos)} patches ({H}x{W} at {GRID} um, native {um} um)",
              flush=True)
I = np.concatenate(imgs) if imgs else np.zeros((0, P, P), np.uint8)
M = np.concatenate(masks) if masks else np.zeros((0, P, P), np.uint8)
tmp = os.path.join(out, f"patches_{task}.part.npz")
np.savez(tmp, images=I, masks=M)
os.replace(tmp, os.path.join(out, f"patches_{task}.npz"))
(pd.concat(rows) if rows else pd.DataFrame()).to_csv(os.path.join(out, f"pindex_{task}.csv.gz"), index=False)
pd.DataFrame(skipped, columns=["dataset_id", "reason"]).to_csv(os.path.join(out, f"skipped_{task}.csv"), index=False)
print(f"task {task}: {len(set(r.dataset_id.iloc[0] for r in rows))} datasets, {len(I)} patches, {len(skipped)} skipped",
      flush=True)
