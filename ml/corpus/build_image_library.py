"""Ion-image library for machine learning: every annotated ion image (FDR <= 10 %, no neutral loss or chemical
modification) of the harvested METASPACE brain datasets and our own uploads, standardized to one format.

Per ion image: divided by the dataset's TIC pixel by pixel (TIC from METASPACE; the sum of the dataset's annotated ion
images when the TIC is missing), set to 0 outside the acquisition mask, cropped to the mask's bounding box, padded to a
square (aspect kept, tissue centred), area-averaged to S x S pixels, then scaled by the 99.5th percentile of its
positive pixels and clipped to [0, 1], stored as uint8 (0 to 255). The mask, treated the same way, is stored once per
dataset. Scale-free by construction: intensities are not comparable between datasets (our uploads are RMS-normalized,
public ones are not), so only the pattern is kept.

Output per shard: <out>/lib_<task>.npz with images (N, S, S) uint8, masks (D, S, S) uint8, and index arrays;
<out>/index_<task>.csv.gz (one row per image: dataset_id, row in shard, mask row, formula, adduct, mz, best_fdr,
best_msm, frac_pos = fraction of mask pixels with signal, raw shape).
Run: python -I build_image_library.py <ids.txt> <npz_dir>[,<npz_dir2>] <out> <task> <n_tasks> [S=64]
"""
import os, sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F


def find(ds_id, dirs):
    for d in dirs:
        for p in (os.path.join(d, f"{ds_id}.npz"), os.path.join(d, ds_id[:4], f"{ds_id}.npz")):
            if os.path.exists(p):
                return p
    return None


def square(stack, S):
    """stack (n, h, w) float32 -> (n, S, S) by zero padding to a centred square, then area averaging."""
    # resize first (longest side to S, aspect kept), then pad: never builds a large padded array (a 1 x 44,496 pixel
    # acquisition would otherwise need a 44,496 x 44,496 square)
    n, h, w = stack.shape
    m = max(h, w)
    th, tw = max(1, round(h * S / m)), max(1, round(w * S / m))
    t = torch.from_numpy(np.ascontiguousarray(stack, dtype=np.float32))[:, None]
    if m >= S:
        t = F.adaptive_avg_pool2d(t, (th, tw))
    else:
        t = F.interpolate(t, size=(th, tw), mode="bilinear", align_corners=False)
    out = np.zeros((n, S, S), np.float32)
    y0, x0 = (S - th) // 2, (S - tw) // 2
    out[:, y0:y0 + th, x0:x0 + tw] = t[:, 0].numpy()
    return out


def one(path, S):
    z = np.load(path, allow_pickle=False)
    ions, imgs, tic, mask = z["ions"], z["images"], z["tic"], z["mask"].astype(bool)
    keep = np.array([(nl == "" and cm == "" and f <= 0.1) for nl, cm, f in
                     zip(ions["neutral_loss"], ions["chem_mod"], ions["best_fdr"])], bool)
    if imgs.shape[0] == 0 or keep.sum() == 0 or mask.sum() < 50:
        return None
    ions, imgs = ions[keep], imgs[keep].astype(np.float32)
    if not np.isfinite(tic).all() or (tic[mask] <= 0).mean() > 0.5:
        tic = imgs.sum(0)
    tic = np.where(mask & (tic > 0), tic, np.nan)
    norm = np.where(np.isfinite(tic)[None], imgs / tic[None], 0).astype(np.float32)
    norm[:, ~mask] = 0
    ys, xs = np.where(mask)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    norm, m = norm[:, y0:y1, x0:x1], mask[y0:y1, x0:x1].astype(np.float32)
    frac = (norm[:, m > 0] > 0).mean(1)
    sq = square(norm, S)
    out = np.zeros_like(sq, dtype=np.uint8)
    for i in range(sq.shape[0]):
        pos = sq[i][sq[i] > 0]
        if pos.size:
            out[i] = np.round(255 * np.clip(sq[i] / np.percentile(pos, 99.5), 0, 1)).astype(np.uint8)
    msq = np.round(255 * square(m[None], S)[0]).astype(np.uint8)
    meta = pd.DataFrame({"formula": ions["formula"], "adduct": ions["adduct"], "mz": ions["mz"],
                         "best_fdr": ions["best_fdr"], "best_msm": ions["best_msm"], "frac_pos": frac,
                         "raw_h": y1 - y0, "raw_w": x1 - x0})
    return out, msq, meta


def main():
    ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
    dirs = sys.argv[2].split(",")
    out = sys.argv[3]
    task, n_tasks = int(sys.argv[4]), int(sys.argv[5])
    S = int(sys.argv[6]) if len(sys.argv) > 6 else 64
    os.makedirs(out, exist_ok=True)
    mine = ids[task::n_tasks]
    images, masks, rows = [], [], []
    for k, ds_id in enumerate(mine):
        p = find(ds_id, dirs)
        if p is None:
            print(f"{ds_id}: no npz", flush=True); continue
        try:
            r = one(p, S)
        except Exception as e:
            print(f"{ds_id}: failed {e!r}", flush=True); continue
        if r is None:
            print(f"{ds_id}: no usable ions", flush=True); continue
        im, msq, meta = r
        meta.insert(0, "mask_row", len(masks)); meta.insert(0, "dataset_id", ds_id)
        meta.insert(2, "img_row", np.arange(len(meta)) + sum(len(x) for x in images))
        images.append(im); masks.append(msq); rows.append(meta)
        if k % 20 == 0:
            print(f"{k + 1}/{len(mine)} {ds_id}: {len(meta)} images", flush=True)
    imgs = np.concatenate(images) if images else np.zeros((0, S, S), np.uint8)
    tmp = os.path.join(out, f"lib_{task}.part.npz")
    np.savez(tmp, images=imgs, masks=np.stack(masks) if masks else np.zeros((0, S, S), np.uint8))
    os.replace(tmp, os.path.join(out, f"lib_{task}.npz"))
    pd.concat(rows).to_csv(os.path.join(out, f"index_{task}.csv.gz"), index=False)
    print(f"task {task}: {len(masks)} datasets, {len(imgs)} images", flush=True)


if __name__ == "__main__":
    main()
