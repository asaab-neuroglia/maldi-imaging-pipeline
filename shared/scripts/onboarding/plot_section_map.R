#!/usr/bin/env Rscript
# Generic raw-slide TIC section map for onboarding a new MALDI .d.
# Renders TIC morphology in the RAW slide layout (no anatomical rotation) so it
# matches the physical slide photo — a diagnostic aid to count/identify tissue
# sections segmented by connected components from the raw TSF.
#
# Usage:
#   Rscript shared/scripts/onboarding/plot_section_map.R <pixels_csv> <sections_csv> <out_png> "<title>"
#   pixels_csv   : x,y,tic,section_id
#   sections_csv : section_id,centroid_x,centroid_y,is_matrix,...
#
# Computation is upstream (Python segmentation); this script only visualizes (R).

source("shared/R/ggplot_helpers.R")  # run from the repository root
suppressPackageStartupMessages(library(readr))

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("need: <pixels_csv> <sections_csv> <out_png> [title]")
px_csv <- args[1]; sec_csv <- args[2]; out_png <- args[3]
title  <- if (length(args) >= 4) args[4] else "Slide TIC — sections from raw .d"

px  <- read_csv(px_csv,  show_col_types = FALSE)
sec <- read_csv(sec_csv, show_col_types = FALSE)

# One-sided [0, p99] clip for vibrant viridis (MALDI ion-image convention).
p99 <- as.numeric(quantile(px$tic, 0.99, na.rm = TRUE))
px$tic_c <- pmin(px$tic, p99)

# Label only real tissue components (drop tiny matrix/noise specks).
tissue <- sec[!sec$is_matrix, , drop = FALSE]

aspect <- (max(px$x) - min(px$x) + 1) / (max(px$y) - min(px$y) + 1)
h <- 10
w <- min(14, max(7, h * aspect + 2.5))   # room for legend

p <- ggplot(px, aes(x = x, y = y)) +
  geom_raster(aes(fill = tic_c)) +
  scale_fill_viridis_c(name = "TIC\n(raw, [0,p99])", option = "viridis") +
  geom_label(data = tissue, aes(x = centroid_x, y = centroid_y, label = section_id),
             inherit.aes = FALSE, fill = "white", color = "black",
             fontface = "bold", size = 5, label.size = 0.3, alpha = 0.9) +
  scale_y_reverse() +
  coord_fixed(expand = FALSE, clip = "off") +
  labs(title = title,
       subtitle = "TIC of tissue segmented from the RAW .d (connected components). Numbered = tissue section(s); tiny matrix/noise specks dropped.",
       x = "x (pixels, 20 µm)", y = "y (pixels, 20 µm)") +
  theme(legend.position = "right",
        plot.subtitle = element_text(size = 9, color = "grey25"))

ggsave_pub(out_png, plot = p, width = w, height = h, dpi = 300)
message(sprintf("wrote %s  (%.1f x %.1f in, aspect %.2f)", out_png, w, h, aspect))
