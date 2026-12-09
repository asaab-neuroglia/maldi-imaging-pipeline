#!/usr/bin/env python3
# Requires the CellTransformer package (https://github.com/abbasilab/celltransformer), which is not included in this repository.
"""Train CellTransformer on MALDI metabolite imaging data.

Adapts CellTransformer's self-supervised neighborhood prediction
for MALDI pixels: each pixel's metabolite profile is predicted from
its spatial neighbors' profiles and Leiden cluster identities.

Usage:
  # Direct (CPU or if GPU already available):
  python ml/celltransformer/train_celltransformer_maldi.py

  # Override config parameters:
  python ml/celltransformer/train_celltransformer_maldi.py optimization.epochs=10 data.batch_size=64
"""

import pathlib
from typing import Dict, Optional

import anndata as ad
import hydra
import lightning as L
import numpy as np
import pandas as pd
import torch
from jaxtyping import Float
from omegaconf import DictConfig, OmegaConf
from scvi.distributions import ZeroInflatedNegativeBinomial
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

from celltransformer.analysis_utils.crosscorr import corr_predictions
from celltransformer.data import CenterMaskSampler, collate
from celltransformer.training.scheduler import get_inverse_sqrt_schedule_with_plateau


class MALDITrainer(L.LightningModule):
    """CellTransformer trainer adapted for MALDI metabolite imaging data.

    Differences from the original AIBSTrainer:
    - No Blank probe filtering (MALDI has curated metabolites)
    - No coordinate scaling (pixel coords used directly)
    - No LabelEncoder (cluster IDs already globally offset integers)
    - Single GPU support (no FSDP)
    - WandB optional (supports offline/disabled mode)
    """

    def __init__(self, config: DictConfig, checkpoint: str | None = None):
        super().__init__()
        model = hydra.utils.instantiate(config.model)
        self.model = model
        self.global_config = config

        if checkpoint not in (None, "", "null", "None"):
            self._load_checkpoint(checkpoint)

    def on_fit_start(self):
        # Sync model's put_device with Lightning's actual device
        device_type = str(self.device).split(":")[0]  # "cuda" or "cpu"
        self.model.put_device = device_type

    def forward(self, x):
        return self.model(x)

    def _zinb_loss(
        self,
        zinb_obj: ZeroInflatedNegativeBinomial,
        expression: Float[torch.Tensor, "n_cells n_genes"],  # noqa: F722
        return_expression: Optional[bool] = False,
    ):
        # Recover raw intensities from log1p: expm1(log1p(x)) = x
        h_expr_counts = torch.expm1(expression)
        loss = -zinb_obj.log_prob(h_expr_counts)
        if return_expression:
            return loss, h_expr_counts
        return loss

    def training_step(self, data_dict: dict):
        fwd = self.forward(data_dict)
        zinb_params: Dict[str, Float[torch.Tensor, "n_cells n_genes"]] = fwd[  # noqa: F722
            "zinb_params"
        ]
        zinb = ZeroInflatedNegativeBinomial(**zinb_params)
        loss = self._zinb_loss(zinb, fwd["hidden_expression"]).mean()
        self.log(
            "train/nll", loss,
            batch_size=data_dict["bs"],
            prog_bar=True, on_epoch=True, on_step=True, sync_dist=True,
        )
        return loss

    def validation_step(self, data_dict: dict):
        fwd = self.forward(data_dict)
        zinb_params = fwd["zinb_params"]
        zinb = ZeroInflatedNegativeBinomial(**zinb_params)
        loss, expr_counts = self._zinb_loss(
            zinb, fwd["hidden_expression"], return_expression=True
        )
        loss = loss.mean()

        cross_corr = corr_predictions(expr_counts, zinb.mean).mean()

        self.log_dict(
            {"valid/nll": loss.item(), "valid/crosscorr": cross_corr},
            batch_size=data_dict["bs"],
            prog_bar=True, on_epoch=True, on_step=True, sync_dist=True,
        )
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.Adam(
            lr=self.global_config.optimization.lr,
            weight_decay=self.global_config.optimization.wd,
            params=self.parameters(),
        )
        scheduler = get_inverse_sqrt_schedule_with_plateau(
            optimizer,
            self.global_config.optimization.schedule_warmup,
            timescale=self.global_config.optimization.schedule_timescale,
            plateau_length=self.global_config.optimization.schedule_plateau,
        )
        return [optimizer], [dict(scheduler=scheduler, frequency=1, interval="step")]

    def _load_checkpoint(self, checkpoint_path: str):
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, weights_only=False)
        model_state_dict = self.model.state_dict()
        state_dict = {}
        for key, wt in checkpoint["state_dict"].items():
            key_wo_model = key.replace("model.", "")
            if key_wo_model in model_state_dict:
                if wt.shape != model_state_dict[key_wo_model].shape:
                    print(f"  Shape mismatch for {key_wo_model}, using random init")
                    state_dict[key_wo_model] = model_state_dict[key_wo_model]
                else:
                    state_dict[key_wo_model] = wt
        for key in model_state_dict.keys():
            if key not in state_dict:
                state_dict[key] = model_state_dict[key]
        self.model.load_state_dict(state_dict, strict=True)
        print("Checkpoint loaded.")

    def load_data(self, config: DictConfig, inference: bool = False,
                  adata: ad.AnnData = None, metadata: pd.DataFrame = None):
        """Load MALDI h5ad + metadata and create data loaders."""
        if adata is None or metadata is None:
            print(f"Loading h5ad from {config.data.adata_path}")
            adata = ad.read_h5ad(config.data.adata_path)
            print(f"Loading metadata from {config.data.metadata_path}")
            metadata = pd.read_csv(config.data.metadata_path)
            metadata["cell_label"] = metadata["cell_label"].astype(str)
            metadata["cell_type"] = metadata["cell_type"].astype(int)
            adata.obs.index = metadata["cell_label"].values
            metadata = metadata.reset_index(drop=True)

        assert len(metadata) == adata.n_obs, (
            f"Metadata length {len(metadata)} != adata {adata.n_obs}"
        )

        print(f"  Pixels: {adata.n_obs:,}, Features: {adata.n_vars}")
        print(f"  Sections: {metadata['brain_section_label'].nunique()}")
        print(f"  Cluster IDs: {metadata['cell_type'].min()}-{metadata['cell_type'].max()}")

        if inference:
            sampler = CenterMaskSampler(
                metadata=metadata,
                adata=adata,
                patch_size=config.data.patch_size,
                cell_id_colname=config.data.cell_id_colname,
                cell_type_colname="cell_type",
                tissue_section_colname=config.data.tissue_section_colname,
                max_num_cells=config.data.neighborhood_max_num_cells,
            )
            inf_kwargs = dict(
                num_workers=config.data.num_workers,
                pin_memory=True,
                collate_fn=collate,
            )
            if config.data.num_workers > 0:
                inf_kwargs["prefetch_factor"] = 4
            loader = torch.utils.data.DataLoader(
                sampler,
                batch_size=config.data.batch_size,
                shuffle=False,
                **inf_kwargs,
            )
            return loader

        # Train/valid split
        train_indices, valid_indices = train_test_split(
            range(len(adata)), train_size=config.data.train_pct, random_state=42
        )
        print(f"  Train: {len(train_indices):,}, Valid: {len(valid_indices):,}")

        train_sampler = CenterMaskSampler(
            metadata=metadata,
            adata=adata,
            patch_size=config.data.patch_size,
            cell_id_colname=config.data.cell_id_colname,
            cell_type_colname="cell_type",
            tissue_section_colname=config.data.tissue_section_colname,
            max_num_cells=config.data.neighborhood_max_num_cells,
            indices=train_indices,
        )
        valid_sampler = CenterMaskSampler(
            metadata=metadata,
            adata=adata,
            patch_size=config.data.patch_size,
            cell_id_colname=config.data.cell_id_colname,
            cell_type_colname="cell_type",
            tissue_section_colname=config.data.tissue_section_colname,
            max_num_cells=config.data.neighborhood_max_num_cells,
            indices=valid_indices,
        )

        dl_kwargs = dict(
            num_workers=config.data.num_workers,
            pin_memory=True,
            collate_fn=collate,
        )
        if config.data.num_workers > 0:
            dl_kwargs["prefetch_factor"] = 4

        train_loader = torch.utils.data.DataLoader(
            train_sampler,
            batch_size=config.data.batch_size,
            shuffle=True,
            **dl_kwargs,
        )
        valid_loader = torch.utils.data.DataLoader(
            valid_sampler,
            batch_size=config.data.batch_size,
            shuffle=False,
            **dl_kwargs,
        )
        return train_loader, valid_loader


# ---------------------------------------------------------------------------
# Epoch-end embedding extraction callback
# ---------------------------------------------------------------------------

class EpochEmbeddingCallback(L.Callback):
    """Extract embeddings on dataset_a_P60 after each epoch, cluster, and save CSV."""

    def __init__(self, metadata, adata, output_dir, config,
                 section="dataset_a_P60", k_clusters=30):
        super().__init__()
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.k_clusters = k_clusters

        # Build eval sampler for full section
        mask = metadata["brain_section_label"] == section
        self.eval_indices = list(np.where(mask)[0])
        self.eval_meta = metadata.iloc[self.eval_indices].copy().reset_index(drop=True)

        self.eval_sampler = CenterMaskSampler(
            metadata=metadata, adata=adata,
            patch_size=config.data.patch_size,
            cell_id_colname=config.data.cell_id_colname,
            cell_type_colname="cell_type",
            tissue_section_colname=config.data.tissue_section_colname,
            max_num_cells=config.data.neighborhood_max_num_cells,
            indices=self.eval_indices,
        )
        self.eval_loader = torch.utils.data.DataLoader(
            self.eval_sampler, batch_size=32, shuffle=False,
            collate_fn=collate, num_workers=0,
        )
        print(f"  EpochEmbeddingCallback: {section}, {len(self.eval_indices)} pixels, k={k_clusters}")

    def _extract_and_save(self, pl_module, label: str, epoch_val: int):
        pl_module.model.eval()
        embeds = []
        with torch.no_grad():
            for batch in self.eval_loader:
                output = pl_module.model(batch)
                embeds.append(output["neighborhood_repr"].detach().cpu())
        embeds = torch.cat(embeds).numpy()

        km = KMeans(n_clusters=self.k_clusters, n_init=3, random_state=42)
        labels = km.fit_predict(embeds)

        df = pd.DataFrame({
            "cell_label": self.eval_meta["cell_label"].values,
            "x": self.eval_meta["x"].values,
            "y": self.eval_meta["y"].values,
            "cluster": labels,
            "epoch": epoch_val,
        })
        out_path = self.output_dir / f"{label}_clusters.csv"
        df.to_csv(out_path, index=False)
        print(f"  Saved {label} embeddings → {out_path}")
        pl_module.model.train()

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking:
            self._extract_and_save(pl_module, "random_init", epoch_val=-1)
            return
        epoch = trainer.current_epoch
        self._extract_and_save(pl_module, f"epoch_{epoch:02d}", epoch_val=epoch)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

CONFIG_DIR = str(pathlib.Path(__file__).resolve().parents[2] / "config" / "celltransformer")


@hydra.main(config_path=CONFIG_DIR, config_name="maldi.yaml", version_base=None)
def main(config: DictConfig):
    print("=" * 60)
    print("MALDI CellTransformer Training")
    print("=" * 60)
    print(OmegaConf.to_yaml(config))

    L.seed_everything(42)
    torch.set_float32_matmul_precision("high")

    # Initialize model
    lightning_model = MALDITrainer(config)
    print(f"\nModel parameters: {sum(p.numel() for p in lightning_model.parameters()):,}")

    # Load data once, share with callback
    print("Loading data...")
    adata = ad.read_h5ad(config.data.adata_path)
    metadata = pd.read_csv(config.data.metadata_path)
    metadata["cell_label"] = metadata["cell_label"].astype(str)
    metadata["cell_type"] = metadata["cell_type"].astype(int)
    adata.obs.index = metadata["cell_label"].values
    metadata = metadata.reset_index(drop=True)

    train_loader, valid_loader = lightning_model.load_data(
        config, adata=adata, metadata=metadata
    )

    # Checkpoint directory
    from datetime import datetime
    timestamp = datetime.now().strftime("%Y-%m-%d-%H%M")
    checkpoint_dir = pathlib.Path(config.checkpoint_dir) / timestamp
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Save config
    with open(checkpoint_dir / "config.yaml", "w") as f:
        OmegaConf.save(config, f)

    # Logger — use CSV by default, WandB if WANDB_MODE is set
    import os
    if os.environ.get("WANDB_MODE", "disabled") != "disabled":
        logger = L.pytorch.loggers.wandb.WandbLogger(
            project=config.wandb_project,
            save_dir=str(checkpoint_dir),
        )
    else:
        print("Using CSV logger (set WANDB_MODE=online to enable WandB)")
        logger = L.pytorch.loggers.CSVLogger(
            save_dir=str(checkpoint_dir),
            name="maldi_ct",
        )

    # Callbacks
    lr_monitor = L.pytorch.callbacks.LearningRateMonitor(logging_interval="step")
    checkpoint_cb = L.pytorch.callbacks.ModelCheckpoint(
        monitor="valid/nll_epoch",
        dirpath=str(checkpoint_dir),
        filename="model-{epoch:02d}-{valid_nll_epoch:.3f}",
        save_top_k=2,
        mode="min",
        auto_insert_metric_name=False,
    )

    # Epoch-end embedding extraction
    embed_dir = checkpoint_dir / "epoch_embeddings"
    embed_cb = EpochEmbeddingCallback(
        metadata=metadata, adata=adata, output_dir=embed_dir, config=config,
    )

    # Trainer — single GPU, no FSDP
    trainer = L.Trainer(
        log_every_n_steps=100,
        max_epochs=config.optimization.epochs,
        accumulate_grad_batches=config.optimization.accumulation_steps,
        precision=config.optimization.precision,
        accelerator="auto",
        devices=1,
        callbacks=[lr_monitor, checkpoint_cb, embed_cb],
        logger=logger,
        deterministic=True,
    )

    print(f"\nStarting training for {config.optimization.epochs} epochs...")
    print(f"Checkpoints: {checkpoint_dir}")

    trainer.fit(lightning_model, train_loader, valid_loader)

    print(f"\nTraining complete! Best model: {checkpoint_cb.best_model_path}")


if __name__ == "__main__":
    main()
