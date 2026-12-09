"""Self-supervised encoder of ion images (SimCLR), trained on the public METASPACE brain ion-image library.

Input per image: 2 channels, 64 x 64: the ion image (library uint8 / 255) and its dataset's acquisition mask, so the
network knows where tissue was acquired (mask-aware). Two random views per image (90-degree rotations and flips,
random resized crop of 55 to 100 % of the side, gamma 0.6 to 1.6 on intensity, Gaussian noise, random dropout of 0 to
20 % of pixels); a ResNet-style CNN maps each view to 256-d, a projection head to 128-d, trained with the NT-Xent loss
(temperature 0.2) so that two views of one image match and views of other images do not.

Validation design against the lab confound: labs are split, not images. About 20 % of public labs (seeded, stratified
by size) are held out entirely; our own datasets are never used in training. The split is written to split.csv.
Outputs in <out>: encoder.pt, split.csv, train_log.csv, embeddings.npy (256-d for every library image, float16) and
embeddings_index.csv.gz (library index + split).
Run on a GPU node: python -I train_ion_encoder.py <library_dir> <catalogue_std.csv> <out> [epochs=40] [max_train=0]
    [split.csv of an earlier run]. <library_dir> may hold the whole-section library or the physical-size patch library
    (build_patch_library.py); the layout is detected from the file names.
"""
import glob, os, sys, time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

LIB, CAT, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
EPOCHS = int(sys.argv[4]) if len(sys.argv) > 4 else 40
MAX_TRAIN = int(sys.argv[5]) if len(sys.argv) > 5 else 0
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0); np.random.seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"

# ---- load library shards into one array, with a global index. Two layouts: whole-section library (lib_*.npz with
# one mask per dataset) or physical-size patch library (patches_*.npz with one mask patch per image).
PATCH = bool(glob.glob(os.path.join(LIB, "patches_*.npz")))
imgs, masks, idx, moff = [], [], [], 0
ioff = 0
pat, ipat = ("patches_*.npz", "pindex_{}.csv.gz") if PATCH else ("lib_*.npz", "index_{}.csv.gz")
for f in sorted(glob.glob(os.path.join(LIB, pat)), key=lambda p: int(p.split("_")[-1].split(".")[0])):
    t = f.split("_")[-1].split(".")[0]
    z = np.load(f)
    if len(z["images"]) == 0:
        continue
    ix = pd.read_csv(os.path.join(LIB, ipat.format(t)))
    ix["g_img"] = ix.img_row + ioff
    ix["g_mask"] = (ix.img_row if PATCH else ix.mask_row) + moff
    imgs.append(z["images"]); masks.append(z["masks"]); idx.append(ix)
    ioff += len(z["images"]); moff += len(z["masks"])
imgs = np.concatenate(imgs); masks = np.concatenate(masks); idx = pd.concat(idx, ignore_index=True)
cat = pd.read_csv(CAT, usecols=["dataset_id", "lab", "corpus", "polarity", "matrix_std", "analyzer_std", "source_std"])
idx = idx.merge(cat, on="dataset_id", how="left")
print(f"library: {len(imgs)} images, {len(masks)} datasets, device {dev}", flush=True)

# ---- split by lab (or reuse the held-out labs of an earlier run, so that runs are compared on the same labs)
SPLIT = sys.argv[6] if len(sys.argv) > 6 else ""
labs = idx[idx.corpus == "public"].groupby("lab").dataset_id.nunique().sort_values(ascending=False)
rng = np.random.default_rng(42)
held = []
if SPLIT:
    sp = pd.read_csv(SPLIT)
    held = sorted(set(sp.loc[sp.split == "test", "lab"]))
else:
    for i in range(0, len(labs), 5):  # one lab in every block of five, by size: stratified ~20 %
        block = labs.index[i:i + 5].tolist()
        held.append(block[rng.integers(len(block))])
idx["split"] = np.where(idx.corpus != "public", "own", np.where(idx.lab.isin(held), "test", "train"))
idx[["dataset_id", "lab", "split"]].drop_duplicates().to_csv(os.path.join(OUT, "split.csv"), index=False)
tr = idx.loc[idx.split == "train", "g_img"].to_numpy()
if MAX_TRAIN and len(tr) > MAX_TRAIN:
    tr = rng.choice(tr, MAX_TRAIN, replace=False)
print(f"train images {len(tr)}; held-out labs {len(held)}; test images {(idx.split == 'test').sum()}; "
      f"own images {(idx.split == 'own').sum()}", flush=True)

IM = torch.from_numpy(imgs)            # uint8, CPU
MK = torch.from_numpy(masks)
GM = torch.from_numpy(idx.g_mask.to_numpy())


def batch(rows):
    x = IM[rows].float() / 255
    m = MK[GM[rows]].float() / 255
    return torch.stack([x, m], 1)


def augment(x):
    n, c, s, _ = x.shape
    k = np.random.randint(4)
    x = torch.rot90(x, k, (2, 3))
    if np.random.rand() < 0.5:
        x = torch.flip(x, (3,))
    # random resized crop, one scale per batch, random position per image via affine grid
    sc = torch.empty(n, device=x.device).uniform_(0.55, 1.0)
    tx = (1 - sc) * torch.empty(n, device=x.device).uniform_(-1, 1)
    ty = (1 - sc) * torch.empty(n, device=x.device).uniform_(-1, 1)
    theta = torch.zeros(n, 2, 3, device=x.device)
    theta[:, 0, 0] = sc; theta[:, 1, 1] = sc; theta[:, 0, 2] = tx; theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False)
    g = torch.empty(n, 1, 1, device=x.device).uniform_(0.6, 1.6)
    ion = x[:, 0].clamp(0, 1) ** g
    ion = ion + 0.03 * torch.randn_like(ion)
    keep = (torch.rand_like(ion) > torch.empty(n, 1, 1, device=x.device).uniform_(0, 0.2)).float()
    ion = (ion * keep).clamp(0, 1)
    return torch.stack([ion, x[:, 1]], 1)


class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False); self.b1 = nn.BatchNorm2d(cout)
        self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(cout)
        self.sk = nn.Sequential() if stride == 1 and cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sk(x))


class Encoder(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(2, 32, 3, 1, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU())
        self.body = nn.Sequential(Block(32, 64, 2), Block(64, 64, 1), Block(64, 128, 2), Block(128, 128, 1),
                                  Block(128, 256, 2), Block(256, 256, 1))
        self.fc = nn.Linear(256, d)

    def forward(self, x):
        return self.fc(F.adaptive_avg_pool2d(self.body(self.stem(x)), 1).flatten(1))


enc = Encoder().to(dev)
head = nn.Sequential(nn.Linear(256, 256), nn.ReLU(), nn.Linear(256, 128)).to(dev)
opt = torch.optim.AdamW(list(enc.parameters()) + list(head.parameters()), lr=1e-3, weight_decay=1e-4)
BS = 512
steps = EPOCHS * (len(tr) // BS)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=max(steps, 1), pct_start=0.05)


def ntxent(z1, z2, t=0.2):
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    s = z @ z.T / t
    n = z1.shape[0]
    s.fill_diagonal_(-1e9)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(s, target)


log = []
t0 = time.time()
for ep in range(EPOCHS):
    enc.train(); head.train()
    perm = np.random.permutation(tr)
    tot, nb = 0.0, 0
    for b in range(len(perm) // BS):
        x = batch(perm[b * BS:(b + 1) * BS]).to(dev, non_blocking=True)
        loss = ntxent(head(enc(augment(x))), head(enc(augment(x))))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
        tot += loss.item(); nb += 1
    log.append(dict(epoch=ep, loss=tot / max(nb, 1), minutes=(time.time() - t0) / 60))
    print(f"epoch {ep}: loss {tot / max(nb, 1):.4f}, {(time.time() - t0) / 60:.1f} min", flush=True)
    pd.DataFrame(log).to_csv(os.path.join(OUT, "train_log.csv"), index=False)
    torch.save({"enc": enc.state_dict(), "head": head.state_dict(), "epoch": ep}, os.path.join(OUT, "encoder.pt"))

# ---- embed every library image (no augmentation)
enc.eval()
E = np.zeros((len(imgs), 256), np.float16)
with torch.no_grad():
    for b in range(0, len(imgs), 2048):
        rows = np.arange(b, min(b + 2048, len(imgs)))
        E[rows] = enc(batch(rows).to(dev)).cpu().numpy().astype(np.float16)
np.save(os.path.join(OUT, "embeddings.npy"), E)
idx.to_csv(os.path.join(OUT, "embeddings_index.csv.gz"), index=False)
print("done", flush=True)
