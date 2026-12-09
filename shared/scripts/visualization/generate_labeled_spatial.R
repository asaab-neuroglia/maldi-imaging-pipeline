#!/usr/bin/env Rscript
# Generate spatial cluster map with cluster ID labels at centroids.
# Style matched to Clarke et al. 2025 Fig. 3B/E
#
# Usage:
#   Rscript generate_labeled_spatial.R <cluster_data_csv> <output_dir> <section> <dataset>

library(ggplot2)

# Same palette as generate_cluster_plots.R
cluster_palette <- c(
  "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2",
  "#D55E00", "#CC79A7", "#44AA99", "#882255", "#332288",
  "#DDCC77", "#117733", "#88CCEE", "#AA4499", "#661100",
  "#6699CC", "#CC6677", "#1B9E77", "#D95F02", "#7570B3",
  "#E7298A", "#66A61E", "#E6AB02", "#A6761D", "#1F78B4",
  "#33A02C", "#FB9A99", "#B2DF8A", "#CAB2D6", "#FF7F00",
  "#A65628"
)

# Parse args
args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) {
  cat("Usage: Rscript generate_labeled_spatial.R <csv> <output_dir> <section> <dataset>\n")
  quit(status = 1)
}

csv_path   <- args[1]
output_dir <- args[2]
section    <- args[3]
dataset    <- args[4]

# Read data
df <- read.csv(csv_path, stringsAsFactors = FALSE)
df$cluster <- factor(df$cluster, levels = sort(unique(df$cluster)))
n_clusters <- nlevels(df$cluster)
n_pixels   <- nrow(df)

# Palette
pal <- rep_len(cluster_palette, n_clusters)
names(pal) <- levels(df$cluster)

# Compute cluster centroids
centroids <- aggregate(cbind(spatial_x, spatial_y) ~ cluster, data = df, FUN = median)

# Spatial plot with labels
p <- ggplot(df, aes(x = spatial_x, y = spatial_y, fill = cluster)) +
  geom_tile(width = 1.05, height = 1.05) +
  scale_fill_manual(values = pal, name = NULL) +
  scale_y_reverse() +
  coord_fixed() +
  # Cluster ID labels at centroids
  geom_label(
    data = centroids,
    aes(x = spatial_x, y = spatial_y, label = cluster),
    inherit.aes = FALSE,
    size = 3.5, fontface = "bold",
    fill = "white", alpha = 0.85,
    label.padding = unit(0.15, "lines"),
    label.size = 0.3
  ) +
  labs(title = "Spatial Clustering") +
  theme_void(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5,
                              margin = margin(b = 5)),
    legend.position = "right",
    legend.key.size = unit(0.35, "cm"),
    legend.text = element_text(size = 9),
    legend.spacing.y = unit(1, "pt"),
    plot.margin = margin(5, 5, 5, 5)
  ) +
  guides(fill = guide_legend(ncol = 2, override.aes = list(size = 4)))

ggsave(
  file.path(output_dir, sprintf("%s_res1.0_spatial_labeled.png", section)),
  plot = p, width = 10, height = 9, dpi = 300, bg = "white"
)

cat(sprintf("  %s %s: labeled spatial saved (%d clusters)\n", dataset, section, n_clusters))
