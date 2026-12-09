#!/usr/bin/env Rscript
# Visualize CellTransformer quick test: random vs trained spatial domains on dataset_a_P60

library(ggplot2)
library(patchwork)

base <- "outputs/celltransformer"

clusters <- read.csv(file.path(base, "quick_test_clusters.csv"))
loss <- read.csv(file.path(base, "quick_test_loss.csv"))

clusters$cluster <- factor(clusters$cluster)

# Use a large qualitative palette
n_colors <- length(unique(clusters$cluster))
palette <- c(
  "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
  "#999999", "#000000", "#E41A1C", "#377EB8", "#4DAF4A", "#984EA3", "#FF7F00",
  "#A65628", "#F781BF", "#66C2A5", "#FC8D62", "#8DA0CB", "#E78AC3",
  "#A6D854", "#FFD92F", "#E5C494", "#B3B3B3", "#1B9E77", "#D95F02",
  "#7570B3", "#E7298A", "#66A61E", "#E6AB02"
)

# Spatial domain plots
p_random <- ggplot(clusters[clusters$phase == "random", ],
                   aes(x = x, y = -y, color = cluster)) +
  geom_point(size = 0.3, alpha = 0.7) +
  scale_color_manual(values = palette) +
  coord_equal() +
  labs(title = "Random Init (untrained)", x = "x (pixels)", y = "y (pixels)") +
  theme_minimal() +
  theme(legend.position = "none")

p_trained <- ggplot(clusters[clusters$phase == "trained", ],
                    aes(x = x, y = -y, color = cluster)) +
  geom_point(size = 0.3, alpha = 0.7) +
  scale_color_manual(values = palette) +
  coord_equal() +
  labs(title = "After 500 Steps Training", x = "x (pixels)", y = "y (pixels)") +
  theme_minimal() +
  theme(legend.position = "none")

# Loss curve
p_loss <- ggplot(loss, aes(x = step, y = loss)) +
  geom_line(alpha = 0.3, color = "grey50") +
  geom_smooth(method = "loess", span = 0.2, se = FALSE, color = "#0072B2") +
  labs(title = "Training Loss (ZINB NLL)", x = "Step", y = "Loss") +
  theme_minimal()

# Combine
combined <- (p_random | p_trained) / p_loss +
  plot_annotation(
    title = "CellTransformer Quick Test: dataset_a_P60 Spatial Domains",
    subtitle = "Do trained embeddings show spatially coherent regions vs random noise?",
    theme = theme(plot.title = element_text(face = "bold", size = 14))
  )

out_path <- file.path(base, "quick_test_comparison.png")
ggsave(out_path, combined, width = 14, height = 10, dpi = 300, bg = "white")
cat("Saved:", out_path, "\n")
