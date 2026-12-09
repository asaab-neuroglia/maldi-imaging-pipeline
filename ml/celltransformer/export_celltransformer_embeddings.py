#!/usr/bin/env python3
# Requires the CellTransformer package (https://github.com/abbasilab/celltransformer), which is not included in this repository.
"""Export per-pixel CellTransformer neighbourhood embeddings for every section.

The training-time callback clusters embeddings with KMeans and keeps only the
labels, for one section. Downstream supervised region segmentation needs the
embedding vectors themselves, for all sections, so this reloads a trained
checkpoint and dumps them.

Usage:
    python export_celltransformer_embeddings.py \
        --checkpoint-dir <run directory> \
        --ckpt model-19-1.234.ckpt \
        --out <run directory>/embeddings
"""

import argparse
import pathlib
import sys

import anndata as ad
import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_celltransformer_maldi import MALDITrainer  # noqa: E402

from celltransformer.data import CenterMaskSampler, collate  # noqa: E402


def export(checkpoint_dir, ckpt_name, out_dir, batch_size, device):
    checkpoint_dir = pathlib.Path(checkpoint_dir)
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    config = OmegaConf.load(checkpoint_dir / "config.yaml")
    ckpt_path = checkpoint_dir / ckpt_name

    print(f"Config:     {checkpoint_dir / 'config.yaml'}")
    print(f"Checkpoint: {ckpt_path}")

    model = MALDITrainer(config)
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(state["state_dict"], strict=False)
    if missing:
        print(f"  WARNING missing keys: {len(missing)} (first: {missing[:3]})")
    if unexpected:
        print(f"  WARNING unexpected keys: {len(unexpected)} (first: {unexpected[:3]})")
    model.to(device).eval()
    model.model.put_device = str(device).split(":")[0]

    adata = ad.read_h5ad(config.data.adata_path)
    metadata = pd.read_csv(config.data.metadata_path)
    metadata["cell_label"] = metadata["cell_label"].astype(str)
    metadata["cell_type"] = metadata["cell_type"].astype(int)
    adata.obs.index = metadata["cell_label"].values
    metadata = metadata.reset_index(drop=True)

    sections = sorted(metadata[config.data.tissue_section_colname].unique())
    print(f"Sections: {sections}")

    for section in sections:
        mask = metadata[config.data.tissue_section_colname] == section
        indices = list(np.where(mask)[0])
        meta = metadata.iloc[indices].reset_index(drop=True)

        sampler = CenterMaskSampler(
            metadata=metadata,
            adata=adata,
            patch_size=config.data.patch_size,
            cell_id_colname=config.data.cell_id_colname,
            cell_type_colname="cell_type",
            tissue_section_colname=config.data.tissue_section_colname,
            max_num_cells=config.data.neighborhood_max_num_cells,
            indices=indices,
        )
        loader = torch.utils.data.DataLoader(
            sampler, batch_size=batch_size, shuffle=False,
            collate_fn=collate, num_workers=4,
        )

        embeds = []
        with torch.no_grad():
            for i, batch in enumerate(loader):
                out = model.model(batch)
                embeds.append(out["neighborhood_repr"].detach().float().cpu())
                if i % 200 == 0:
                    print(f"  {section}: batch {i}/{len(loader)}", flush=True)
        embeds = torch.cat(embeds).numpy().astype(np.float32)

        assert len(embeds) == len(meta), f"{section}: {len(embeds)} embeds vs {len(meta)} pixels"

        out_path = out_dir / f"{section}_embeddings.npz"
        np.savez_compressed(
            out_path,
            embeddings=embeds,
            cell_label=meta["cell_label"].values.astype(str),
            x=meta["x"].values,
            y=meta["y"].values,
        )
        print(f"  Saved {section}: {embeds.shape} -> {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint-dir", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    export(args.checkpoint_dir, args.ckpt, args.out, args.batch_size, args.device)


if __name__ == "__main__":
    main()
