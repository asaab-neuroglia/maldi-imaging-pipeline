#!/usr/bin/env python3
# Requires the CellTransformer package (https://github.com/abbasilab/celltransformer), which is not included in this repository.
"""Quick diagnostic: train CellTransformer for a few hundred steps,
extract embeddings on dataset_a_P60, cluster, and save for R visualization.

Compares random init vs trained embeddings to verify the model
learns spatially meaningful patterns.
"""

import numpy as np
import pandas as pd
import anndata as ad
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from celltransformer.data import CenterMaskSampler, collate
from scvi.distributions import ZeroInflatedNegativeBinomial
import tqdm
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
OUTPUT = PROJECT_DIR / "outputs" / "celltransformer"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N_TRAIN_STEPS = 500
BATCH_SIZE = 32
K_CLUSTERS = [15, 30, 50]

print(f"Device: {DEVICE}")
print(f"Training for {N_TRAIN_STEPS} steps, then extracting embeddings\n")

# --- Load config and model ---
config = OmegaConf.load(PROJECT_DIR / "config" / "celltransformer" / "model" / "maldi.yaml")
config.put_device = DEVICE
model = instantiate(config)
model = model.to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"Model: {n_params:,} parameters")

# --- Load data ---
print("Loading data...")
adata = ad.read_h5ad(OUTPUT / "maldi_expression.h5ad")
metadata = pd.read_csv(OUTPUT / "maldi_metadata.csv")
metadata["cell_label"] = metadata["cell_label"].astype(str)
metadata["cell_type"] = metadata["cell_type"].astype(int)
adata.obs.index = metadata["cell_label"].values
metadata = metadata.reset_index(drop=True)
print(f"  {adata.n_obs:,} pixels, {adata.n_vars} features")

# --- Extract RANDOM embeddings on dataset_a_P60 first (baseline) ---
print("\n=== Phase 1: Random init embeddings (baseline) ===")
cc1p60_mask = metadata["brain_section_label"] == "dataset_a_P60"
cc1p60_indices = list(np.where(cc1p60_mask)[0])
print(f"dataset_a_P60: {len(cc1p60_indices):,} pixels")

eval_sampler = CenterMaskSampler(
    metadata=metadata, adata=adata, patch_size=[11, 11],
    cell_id_colname="cell_label", cell_type_colname="cell_type",
    tissue_section_colname="brain_section_label", max_num_cells=150,
    indices=cc1p60_indices,
)
eval_loader = torch.utils.data.DataLoader(
    eval_sampler, batch_size=BATCH_SIZE, shuffle=False,
    collate_fn=collate, num_workers=0,
)

def extract_embeddings(model, loader, max_batches=None):
    model.eval()
    embeds = []
    with torch.no_grad():
        for i, batch in enumerate(tqdm.tqdm(loader, desc="Extracting")):
            output = model(batch)
            embeds.append(output["neighborhood_repr"].detach().cpu())
            if max_batches and i + 1 >= max_batches:
                break
    return torch.cat(embeds).numpy()

# Use subset for speed (first 5000 pixels)
n_eval = min(5000, len(cc1p60_indices))
eval_subset_sampler = CenterMaskSampler(
    metadata=metadata, adata=adata, patch_size=[11, 11],
    cell_id_colname="cell_label", cell_type_colname="cell_type",
    tissue_section_colname="brain_section_label", max_num_cells=150,
    indices=cc1p60_indices[:n_eval],
)
eval_subset_loader = torch.utils.data.DataLoader(
    eval_subset_sampler, batch_size=BATCH_SIZE, shuffle=False,
    collate_fn=collate, num_workers=0,
)

random_embeds = extract_embeddings(model, eval_subset_loader)
print(f"Random embeddings: {random_embeds.shape}")

# Cluster random embeddings
for k in K_CLUSTERS:
    km = KMeans(n_clusters=k, n_init=3, random_state=42)
    labels = km.fit_predict(random_embeds)
    print(f"  k={k}: {len(np.unique(labels))} clusters")

# Save random clusters for comparison
random_km = KMeans(n_clusters=30, n_init=3, random_state=42)
random_labels = random_km.fit_predict(random_embeds)

cc1p60_meta_subset = metadata.iloc[cc1p60_indices[:n_eval]]
random_df = pd.DataFrame({
    "cell_label": cc1p60_meta_subset["cell_label"].values,
    "x": cc1p60_meta_subset["x"].values,
    "y": cc1p60_meta_subset["y"].values,
    "cluster": random_labels,
    "phase": "random",
})

# --- Train for N steps ---
print(f"\n=== Phase 2: Training for {N_TRAIN_STEPS} steps ===")
model.train()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-9)

train_indices, _ = train_test_split(range(len(adata)), train_size=0.8, random_state=42)
train_sampler = CenterMaskSampler(
    metadata=metadata, adata=adata, patch_size=[11, 11],
    cell_id_colname="cell_label", cell_type_colname="cell_type",
    tissue_section_colname="brain_section_label", max_num_cells=150,
    indices=train_indices,
)
train_loader = torch.utils.data.DataLoader(
    train_sampler, batch_size=BATCH_SIZE, shuffle=True,
    collate_fn=collate, num_workers=4, prefetch_factor=4,
)

losses = []
train_iter = iter(train_loader)
for step in tqdm.tqdm(range(N_TRAIN_STEPS), desc="Training"):
    try:
        batch = next(train_iter)
    except StopIteration:
        train_iter = iter(train_loader)
        batch = next(train_iter)

    output = model(batch)
    zinb = ZeroInflatedNegativeBinomial(**output["zinb_params"])
    h_expr = torch.expm1(output["hidden_expression"])
    loss = -zinb.log_prob(h_expr).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    losses.append(loss.item())
    if (step + 1) % 100 == 0:
        recent = np.mean(losses[-100:])
        print(f"  Step {step+1}: loss={recent:.3f}")

print(f"Final loss: {np.mean(losses[-50:]):.3f} (was {np.mean(losses[:50]):.3f} at start)")

# --- Extract TRAINED embeddings ---
print(f"\n=== Phase 3: Trained embeddings ===")
trained_embeds = extract_embeddings(model, eval_subset_loader)
print(f"Trained embeddings: {trained_embeds.shape}")

trained_km = KMeans(n_clusters=30, n_init=3, random_state=42)
trained_labels = trained_km.fit_predict(trained_embeds)

trained_df = pd.DataFrame({
    "cell_label": cc1p60_meta_subset["cell_label"].values,
    "x": cc1p60_meta_subset["x"].values,
    "y": cc1p60_meta_subset["y"].values,
    "cluster": trained_labels,
    "phase": "trained",
})

# --- Save combined results ---
combined = pd.concat([random_df, trained_df], ignore_index=True)
out_csv = OUTPUT / "quick_test_clusters.csv"
combined.to_csv(out_csv, index=False)
print(f"\nSaved: {out_csv}")
print(f"  {len(combined)} rows ({n_eval} random + {n_eval} trained)")

# Also save loss curve
loss_df = pd.DataFrame({"step": range(len(losses)), "loss": losses})
loss_csv = OUTPUT / "quick_test_loss.csv"
loss_df.to_csv(loss_csv, index=False)
print(f"Saved: {loss_csv}")

print("\nDone! Run the R visualization script to compare random vs trained spatial domains.")
