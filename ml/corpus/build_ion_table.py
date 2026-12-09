"""Joint ion space of the harvested METASPACE brain datasets and our own uploads (first-pass .npz files).

Two modes, run on a compute cluster:

  stats <ids.txt> <npz_dir>[,<npz_dir2>...] <outdir> <task> <n_tasks>
      For each dataset of this shard, reads one .npz (arrays loaded one at a time; images ion by ion) and writes
      <outdir>/shards/dataset_ions_<task>.csv.gz   one row per dataset x ion: formula, adduct, neutral loss, chem mod,
                                                   m/z, best FDR, best MSM, databases; pixels inside the acquisition
                                                   mask, pixels > 0, fraction > 0, mean, median and 99th percentile of
                                                   the pixels > 0, sum, Pearson correlation with the TIC
      <outdir>/shards/datasets_<task>.csv.gz       one row per dataset: grid, pixels in mask, ions, TIC median, file
  merge <outdir> <catalogue.csv>[,<own_catalogue.csv>] [own_ids.txt]
      Assigns one global id per ion (formula|adduct|neutral_loss|chem_mod), writes
      <outdir>/ions.csv.gz            global ion id, key fields, m/z, number of datasets, median best FDR
      <outdir>/dataset_ions.csv.gz    shard rows with ion_id
      <outdir>/datasets.csv.gz        per-dataset row joined with the METASPACE catalogue; corpus = public or own

The per-pixel matrix (one row per pixel, one column per global ion) is read on demand with load_pixels(), from the
.npz files and ions.csv.gz, so the 108 M pixels are not copied a second time.
Standard library, numpy and pandas only.
"""
import gzip, os, sys
import numpy as np
import pandas as pd

KEY = ["formula", "adduct", "neutral_loss", "chem_mod"]


def find(ds_id, dirs):
    for d in dirs:
        for p in (os.path.join(d, f"{ds_id}.npz"), os.path.join(d, ds_id[:4], f"{ds_id}.npz")):
            if os.path.exists(p):
                return p
    return None


def stats_one(path, ds_id):
    z = np.load(path, allow_pickle=False)
    ions = z["ions"]
    mask = z["mask"].astype(bool)
    tic = z["tic"].astype(np.float64)
    m = mask.ravel()
    t = tic.ravel()[m]
    t_ok = np.isfinite(t).all() and t.std() > 0
    rows = []
    imgs = z["images"]          # (n, h, w) float32; the largest first-pass file is under 1 GB in memory
    for i in range(len(ions)):
        x = imgs[i].ravel()[m].astype(np.float64)
        pos = x[x > 0]
        r = dict(dataset_id=ds_id, **{k: str(ions[k][i]) for k in KEY}, mz=float(ions["mz"][i]),
                 best_fdr=float(ions["best_fdr"][i]), best_msm=float(ions["best_msm"][i]),
                 databases=str(ions["databases"][i]), n_mask=int(m.sum()), n_pos=int(pos.size),
                 frac_pos=pos.size / max(int(m.sum()), 1), sum=float(x.sum()))
        if pos.size:
            r.update(mean_pos=float(pos.mean()), median_pos=float(np.median(pos)),
                     p99_pos=float(np.percentile(pos, 99)))
        r["r_tic"] = float(np.corrcoef(x, t)[0, 1]) if (t_ok and x.std() > 0) else np.nan
        rows.append(r)
    del imgs
    ds = dict(dataset_id=ds_id, grid_h=mask.shape[0], grid_w=mask.shape[1], n_mask=int(m.sum()), n_ions=len(ions),
              tic_median=float(np.nanmedian(t)) if t.size and np.isfinite(t).any() else np.nan, file=path)
    return rows, ds


def stats(ids_file, dirs, outdir, task, n_tasks):
    ids = [l.strip() for l in open(ids_file) if l.strip()][task::n_tasks]
    os.makedirs(os.path.join(outdir, "shards"), exist_ok=True)
    allrows, dss, missing = [], [], []
    for k, d in enumerate(ids):
        p = find(d, dirs)
        if p is None:
            missing.append(d); continue
        rows, ds = stats_one(p, d)
        allrows += rows; dss.append(ds)
        print(f"[{task}] {k+1}/{len(ids)} {d} {ds['n_ions']} ions {ds['n_mask']} px", flush=True)
    for name, data in (("dataset_ions", allrows), ("datasets", dss)):
        tmp = os.path.join(outdir, "shards", f"{name}_{task}.part.csv.gz")
        pd.DataFrame(data).to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, tmp.replace(".part.csv.gz", ".csv.gz"))
    if missing:
        print(f"[{task}] MISSING {len(missing)}: {' '.join(missing)}", flush=True)


def merge(outdir, catalogue, own_ids=None):
    sh = os.path.join(outdir, "shards")
    di = pd.concat([pd.read_csv(os.path.join(sh, f), keep_default_na=False, na_values=[""])
                    for f in sorted(os.listdir(sh)) if f.startswith("dataset_ions_") and f.endswith(".csv.gz")
                    and ".part" not in f], ignore_index=True)
    ds = pd.concat([pd.read_csv(os.path.join(sh, f)) for f in sorted(os.listdir(sh))
                    if f.startswith("datasets_") and f.endswith(".csv.gz") and ".part" not in f], ignore_index=True)
    for k in KEY:
        di[k] = di[k].fillna("").astype(str)
    di["key"] = di[KEY].agg("|".join, axis=1)
    ions = (di.groupby("key").agg(formula=("formula", "first"), adduct=("adduct", "first"),
                                  neutral_loss=("neutral_loss", "first"), chem_mod=("chem_mod", "first"),
                                  mz=("mz", "median"), n_datasets=("dataset_id", "nunique"),
                                  median_best_fdr=("best_fdr", "median"))
            .sort_values(["n_datasets", "mz"], ascending=[False, True]).reset_index())
    ions.insert(0, "ion_id", np.arange(len(ions)))
    di = di.merge(ions[["key", "ion_id"]], on="key").drop(columns="key")
    cat = pd.concat([pd.read_csv(c) for c in catalogue.split(",")], ignore_index=True)  # public catalogue, own rows
    ds = ds.merge(cat, on="dataset_id", how="left", suffixes=("", "_catalogue"))
    own = set(l.strip() for l in open(own_ids)) if own_ids else set()
    ds.insert(1, "corpus", np.where(ds["dataset_id"].isin(own), "own", "public"))
    for name, df in (("ions", ions), ("dataset_ions", di), ("datasets", ds)):
        tmp = os.path.join(outdir, f"{name}.part.csv.gz")
        df.to_csv(tmp, index=False, compression="gzip")
        os.replace(tmp, os.path.join(outdir, f"{name}.csv.gz"))
    print(f"ions {len(ions)}, dataset x ion rows {len(di)}, datasets {len(ds)} "
          f"(own {int((ds['corpus'] == 'own').sum())}), pixels in mask {int(ds['n_mask'].sum())}")


def load_pixels(ds_id, path, ions_table):
    """Pixels inside the mask of one dataset as (row, col) coordinates, TIC and a dense float32 matrix
    (pixels x len(ions_table)) on the global ion ids of ions_table (columns absent from the dataset are 0)."""
    z = np.load(path, allow_pickle=False)
    mask = z["mask"].astype(bool)
    rr, cc = np.nonzero(mask)
    keys = ["|".join(str(z["ions"][k][i]) for k in KEY) for i in range(len(z["ions"]))]
    col = pd.Series(np.arange(len(ions_table)), index=ions_table[KEY].fillna("").astype(str).agg("|".join, axis=1))
    X = np.zeros((rr.size, len(ions_table)), np.float32)
    imgs = z["images"]
    for i, k in enumerate(keys):
        if k in col.index:
            X[:, col[k]] = imgs[i][rr, cc]
    return dict(row=rr, col=cc, tic=z["tic"][rr, cc], X=X)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "stats":
        stats(sys.argv[2], sys.argv[3].split(","), sys.argv[4], int(sys.argv[5]), int(sys.argv[6]))
    elif mode == "merge":
        merge(sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
    else:
        sys.exit(f"unknown mode {mode}")
