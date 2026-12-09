"""Random-weight control for the ion-image encoders.

The same network as train_ion_encoder.py, with seeded random weights and no training, embeds every image of a library.
Whatever retrieval or probe accuracy this control reaches comes from the architecture and the input alone, so a trained
encoder is credited only with its gain over it. The embedding index of a trained encoder on the same library is copied,
so that eval_ion_encoder_v2.py can compare both on identical rows.
Output in <out>: embeddings.npy (float16), embeddings_index.csv.gz
Run on a GPU node: python -I embed_random_encoder.py <library_dir> <trained_encoder_dir_same_library> <out>
"""
import glob, os, shutil, sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LIB, REF, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(0)
dev = "cuda" if torch.cuda.is_available() else "cpu"
PATCH = bool(glob.glob(os.path.join(LIB, "patches_*.npz")))
pat = "patches_*.npz" if PATCH else "lib_*.npz"
imgs, masks = [], []
for f in sorted(glob.glob(os.path.join(LIB, pat)), key=lambda p: int(p.split("_")[-1].split(".")[0])):
    z = np.load(f)
    if len(z["images"]):
        imgs.append(z["images"]); masks.append(z["masks"])
imgs = np.concatenate(imgs); masks = np.concatenate(masks)
import pandas as pd
idx = pd.read_csv(os.path.join(REF, "embeddings_index.csv.gz"), usecols=["g_mask"])
assert len(idx) == len(imgs)
GM = idx.g_mask.to_numpy()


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


enc = Encoder().to(dev).eval()
E = np.zeros((len(imgs), 256), np.float16)
with torch.no_grad():
    for b in range(0, len(imgs), 4096):
        r = np.arange(b, min(b + 4096, len(imgs)))
        x = torch.stack([torch.from_numpy(imgs[r]).float() / 255, torch.from_numpy(masks[GM[r]]).float() / 255], 1)
        E[r] = enc(x.to(dev)).cpu().numpy().astype(np.float16)
np.save(os.path.join(OUT, "embeddings.npy"), E)
shutil.copy(os.path.join(REF, "embeddings_index.csv.gz"), os.path.join(OUT, "embeddings_index.csv.gz"))
print(f"done: {len(E)} images, device {dev}", flush=True)
