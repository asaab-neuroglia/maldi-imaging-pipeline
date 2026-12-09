#!/usr/bin/env Rscript
# Generate spatial cluster map and UMAP plot using R/ggplot2.
# Style matched to Clarke et al. 2025 (Nature Communications) Fig. 3
#
# Usage:
#   Rscript generate_cluster_plots.R <cluster_data_csv> <output_dir> <section> <dataset>
#
# Input: CSV with columns: spatial_x, spatial_y, umap_1, umap_2, cluster
# Output: {section}_res1.0_spatial.png, {section}_res1.0_umap.png, {section}_res1.0_combined.png

library(ggplot2)
library(patchwork)

# Vivid saturated palette — no black, white, or grays.
# Matches the dense, colorful style of Clarke et al. Fig. 3B/E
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
  cat("Usage: Rscript generate_cluster_plots.R <csv> <output_dir> <section> <dataset>\n")
  quit(status = 1)
}

csv_path    <- args[1]
output_dir  <- args[2]
section     <- args[3]
dataset     <- args[4]

# Read data
df <- read.csv(csv_path, stringsAsFactors = FALSE)
df$cluster <- factor(df$cluster, levels = sort(unique(df$cluster)))
n_clusters <- nlevels(df$cluster)
n_pixels   <- nrow(df)

# Use enough palette colors
pal <- rep_len(cluster_palette, n_clusters)
names(pal) <- levels(df$cluster)

# --- Spatial cluster map (Clarke Fig. 3B/E style) ---
# White background, geom_tile for pixel-perfect fill, minimal chrome
p_spatial <- ggplot(df, aes(x = spatial_x, y = spatial_y, fill = cluster)) +
  geom_tile(width = 1.05, height = 1.05) +
  scale_fill_manual(values = pal, name = NULL) +
  scale_y_reverse() +
  coord_fixed() +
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

# --- UMAP plot (Clarke Fig. 3A/D style) ---
# White background, dense opaque points, minimal axes
p_umap <- ggplot(df, aes(x = umap_1, y = umap_2, color = cluster)) +
  geom_point(size = 0.6, stroke = 0, shape = 16, alpha = 1.0) +
  scale_color_manual(values = pal, name = NULL) +
  labs(
    title = "UMAP Clustering",
    x = "UMAP1",
    y = "UMAP2"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 14, hjust = 0.5,
                              margin = margin(b = 5)),
    axis.title = element_text(size = 11),
    axis.text = element_text(size = 9),
    panel.grid.major = element_blank(),
    panel.grid.minor = element_blank(),
    axis.line = element_line(color = "black", linewidth = 0.4),
    legend.position = "right",
    legend.key.size = unit(0.35, "cm"),
    legend.text = element_text(size = 9),
    legend.spacing.y = unit(1, "pt"),
    plot.margin = margin(5, 5, 5, 5)
  ) +
  guides(color = guide_legend(override.aes = list(size = 3), ncol = 2))

# --- Save individual plots ---
ggsave(
  file.path(output_dir, sprintf("%s_res1.0_spatial.png", section)),
  plot = p_spatial, width = 10, height = 9, dpi = 300, bg = "white"
)

ggsave(
  file.path(output_dir, sprintf("%s_res1.0_umap.png", section)),
  plot = p_umap, width = 10, height = 9, dpi = 300, bg = "white"
)

# --- Combined spatial + UMAP (Clarke Fig. 3 side-by-side layout) ---
p_combined <- p_spatial + p_umap +
  plot_layout(guides = "collect") +
  plot_annotation(
    title = sprintf("%s %s \u2014 Leiden Clustering (res=1.0)", dataset, section),
    subtitle = sprintf("%s pixels, %d clusters",
                       format(n_pixels, big.mark = ","), n_clusters),
    theme = theme(
      plot.title    = element_text(face = "bold", size = 15, hjust = 0.5),
      plot.subtitle = element_text(size = 11, hjust = 0.5, color = "grey40")
    )
  ) &
  theme(legend.position = "right")

ggsave(
  file.path(output_dir, sprintf("%s_res1.0_combined.png", section)),
  plot = p_combined, width = 20, height = 10, dpi = 300, bg = "white"
)

cat(sprintf("  %s %s: spatial + UMAP + combined saved (%d clusters, %s pixels)\n",
            dataset, section, n_clusters, format(n_pixels, big.mark = ",")))
