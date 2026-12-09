"""Synthetic slides in the version 3 peak-table format, to test one_pool_every_pixel_v2.py before any real run (2026-12-01).

Six slides of one section (60 x 40 pixels) and a bare-matrix square, three in fold new_york (one cohort group) and three
in fold zurich (three groups). Each section has two halves, left (A) and right (B). Planted, and what the test must show:
- 5 peaks higher in A on every slide and 5 higher in B: reproducible markers in both held-out directions.
- 60 peaks without regional pattern: not markers.
- slide z1 has every intensity x5: no effect, because values are ranked within the slide.
- slide z2 has every mass shifted by +3 ppm: the offset is measured (about +3) and removed before matching.
- slide n2 has one peak no other slide has: excluded from the model (one cohort group).
- slides n0 and z0 reach m/z 900 (peaks above 600), the others stop at 600.
- slide n1 has a peak that is regional in that slide only: excluded from the model (one cohort group).
- slide z1 detects 20 of the patternless peaks in only 20 % of pixels (a run's loss of sensitivity): the leak test must
  show a share of the code's variance explained by slide clearly above the other slides' level.
The planted regional peaks are detected in 95 % of pixels of their own half and 70 % elsewhere.
Run: venv/bin/python make_synthetic_pool_test.py <out_dir>   (writes cubes_v3/<slide>/ and pool_manifest.json)
"""
import json, os, sys
import numpy as np
import pandas as pd
from scipy import sparse

out = sys.argv[1]; os.makedirs(out, exist_ok=False); rng = np.random.default_rng(1)
A_UP = [124.0074, 146.0459, 174.0408, 215.0328, 306.0765]; B_UP = [478.2942, 506.3255, 281.2486, 309.2799, 255.2330]
NOISE = list(np.round(rng.uniform(80, 590, 60), 4)); HIGH = [744.5538, 766.5381, 885.5499]; SOLO = 333.3333; LOCAL = 400.1234
slides = [("n0", "new_york", "ny", True), ("n1", "new_york", "ny", False), ("n2", "new_york", "ny", False),
          ("z0", "zurich", "z_a", True), ("z1", "zurich", "z_b", False), ("z2", "zurich", "z_c", False)]
cubes = []
for s, fold, grp, high in slides:
    H, W = 40, 60; yy, xx = np.mgrid[0:H, 0:W]; sec = np.c_[xx.ravel(), yy.ravel()]
    sq = np.array([(x, y) for x in range(70, 76) for y in range(0, 6)])          # bare-matrix square, right of the section
    xy = np.vstack([sec, sq]); n = len(xy); inA = (xy[:, 0] < 30) & (xy[:, 0] < 60); isq = xy[:, 0] >= 70
    peaks = A_UP + B_UP + NOISE + (HIGH if high else []) + ([SOLO] if s == "n2" else []) + ([LOCAL] if s == "n1" else [])
    peaks = np.array(sorted(peaks)); X = np.zeros((n, len(peaks)), np.float32)
    for j, mz in enumerate(peaks):
        base = rng.lognormal(0, 0.6, n); det = rng.random(n) < 0.7
        if mz in A_UP:
            det = rng.random(n) < np.where(inA, 0.95, 0.7)
        if mz in B_UP:
            det = rng.random(n) < np.where(~inA, 0.95, 0.7)
        if s == "z1" and mz in NOISE[:20]:
            det = rng.random(n) < 0.2
        if mz in A_UP:
            base *= np.where(inA, 4.0, 1.0)
        if mz in B_UP:
            base *= np.where(~inA, 4.0, 1.0)
        if mz == LOCAL:
            base *= np.where(inA, 6.0, 1.0)
        X[:, j] = np.where(det & ~isq, base, 0) + np.where(isq, rng.lognormal(-2, 0.3, n) * (rng.random(n) < 0.3), 0)
    if s == "z1":
        X *= 5
    mzs = peaks * (1 + 3e-6) if s == "z2" else peaks
    d = os.path.join(out, "cubes_v3", s); os.makedirs(d)
    pd.DataFrame(dict(mz=mzs)).to_csv(os.path.join(d, "peaks.csv"), index=False, float_format="%.6f")
    sparse.save_npz(os.path.join(d, "cube_X.npz"), sparse.csr_matrix(X))
    np.savez_compressed(os.path.join(d, "cube_meta.npz"), x=xy[:, 0], y=xy[:, 1], region=np.where(isq, "matrix", "tissue"),
                        matrix_flag=isq, mz=mzs, has_mask=True)
    cubes.append(dict(slide=s, cube=d, names=["brain", "matrix"], lab="own", tissue="brain", polarity="negative", matrix="NEDC",
                      mark="worked", group=grp, fold=fold))
json.dump(dict(cubes=cubes), open(os.path.join(out, "pool_manifest.json"), "w"), indent=1)
print("written", out)
