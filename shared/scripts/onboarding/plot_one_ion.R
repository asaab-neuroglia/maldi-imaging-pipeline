#!/usr/bin/env Rscript
# Single-metabolite ion image (raw RMS-normalized intensity, one-sided [0,p99]
# viridis, physical um coords, raw slide orientation). MALDI ion-image conventions.
# Usage: Rscript plot_one_ion.R <csv x_um,y_um,intensity> <out_png> "<title>"

source("shared/R/ggplot_helpers.R")  # run from the repository root
suppressPackageStartupMessages(library(readr))

args <- commandArgs(trailingOnly = TRUE)
csv <- args[1]; out <- args[2]
title <- if (length(args) >= 3) args[3] else "Ion image"

d <- read_csv(csv, show_col_types = FALSE)
p99 <- as.numeric(quantile(d$intensity[d$intensity > 0], 0.99, na.rm = TRUE))
if (!is.finite(p99) || p99 <= 0) p99 <- max(d$intensity, na.rm = TRUE)
d$ic <- pmin(d$intensity, p99)

aspect <- (max(d$x_um) - min(d$x_um) + 1) / (max(d$y_um) - min(d$y_um) + 1)
h <- 9; w <- min(11, max(6, h * aspect + 2))

p <- ggplot(d, aes(x_um, y_um, fill = ic)) +
  geom_raster() +
  scale_fill_viridis_c(name = "intensity\n(raw, [0,p99])", option = "viridis") +
  coord_fixed() + scale_y_reverse() +
  labs(title = title, x = "x (um)", y = "y (um)") +
  theme_void(base_size = 12, base_family = "Arial") +
  theme(plot.title = element_text(face = "bold", size = 14, family = "Arial"),
        legend.position = "right",
        plot.background = element_rect(fill = "white", color = NA))

ggsave_pub(out, plot = p, width = w, height = h, dpi = 300, also_pdf = FALSE)
message("wrote ", out)
