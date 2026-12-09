#!/usr/bin/env Rscript
# Plot CellTransformer spatial domains across training epochs
# Usage: Rscript ml/celltransformer/plot_celltransformer_epochs.R [checkpoint_dir]
#   e.g. Rscript ml/celltransformer/plot_celltransformer_epochs.R outputs/celltransformer/checkpoints/<run>

library(ggplot2)
library(patchwork)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) == 0) {
  # Find most recent checkpoint dir
  dirs <- list.dirs("outputs/celltransformer/checkpoints", recursive = FALSE)
  if (length(dirs) == 0) stop("No checkpoint dirs found")
  ckpt_dir <- sort(dirs, decreasing = TRUE)[1]
} else {
  ckpt_dir <- args[1]
}

embed_dir <- file.path(ckpt_dir, "epoch_embeddings")
csvs <- sort(list.files(embed_dir, pattern = ".*_clusters\\.csv", full.names = TRUE))
if (length(csvs) == 0) stop(paste("No cluster CSVs in", embed_dir))

cat("Found", length(csvs), "files in", embed_dir, "\n")

all_data <- do.call(rbind, lapply(csvs, read.csv))
all_data$cluster <- factor(all_data$cluster)
all_data$epoch_label <- ifelse(all_data$epoch == -1, "Random Init",
                                paste0("Epoch ", all_data$epoch))
ordered_levels <- c(
  if (any(all_data$epoch == -1)) "Random Init",
  paste0("Epoch ", sort(unique(all_data$epoch[all_data$epoch >= 0])))
)
all_data$epoch_label <- factor(all_data$epoch_label, levels = ordered_levels)

n_colors <- length(unique(all_data$cluster))
palette <- c(
  "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
  "#999999", "#000000", "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00",
  "#A65628", "#F781BF", "#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3",
  "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3", "#1B9E77", "#D95F02",
  "#7570B3", "#E7298A", "#66A61E", "#E6AB02"
)

p <- ggplot(all_data, aes(x = x, y = -y, color = cluster)) +
  geom_point(size = 0.2, alpha = 0.7) +
  scale_color_manual(values = palette) +
  coord_equal() +
  facet_wrap(~epoch_label, ncol = min(3, length(csvs))) +
  labs(title = "CellTransformer Spatial Domains: dataset_a_P60 by Epoch",
       subtitle = "k=30 clusters on 384-dim neighborhood embeddings",
       x = "x (pixels)", y = "y (pixels)") +
  theme_minimal() +
  theme(legend.position = "none",
        strip.text = element_text(face = "bold", size = 11))

n_epochs <- length(unique(all_data$epoch))
n_cols <- min(3, n_epochs)
n_rows <- ceiling(n_epochs / n_cols)
w <- 5 * n_cols
h <- 4 * n_rows + 1

out_path <- file.path(ckpt_dir, "epoch_progression.png")
ggsave(out_path, p, width = w, height = h, dpi = 300, bg = "white", limitsize = FALSE)
cat("Saved:", out_path, "\n")
