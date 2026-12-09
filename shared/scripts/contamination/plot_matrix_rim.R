#!/usr/bin/env Rscript
# Verification figure for the empirical matrix rim (shared/scripts/contamination/matrix_rim_ions.py):
# per section, the rim-marker ion map and the pixels the rule removes.
# Usage: Rscript shared/scripts/contamination/plot_matrix_rim.R dataset_e [ion]
suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(readr); library(patchwork); library(ggrastr) })
source("shared/R/ggplot_helpers.R")  # run from the repository root
args <- commandArgs(trailingOnly = TRUE)
ds <- if (length(args) >= 1) args[1] else "dataset_e"
ion <- if (length(args) >= 2) args[2] else "fecl4"
dir <- "outputs/analysis/nedc_matrix"
FULL_W <- 180 / 25.4
px <- read_csv(file.path(dir, sprintf("%s_matrix_rim_ions.csv", ds)), show_col_types = FALSE) %>%
  mutate(age = factor(sub(".*_", "", section), c("P5", "P10", "P21", "P60"))) %>%
  group_by(section) %>% mutate(x0 = x - min(x), y0 = y - min(y)) %>% ungroup() %>%
  mutate(ion_log = log10(1 + .data[[ion]]), removed = ifelse(rim_otsu, "removed (matrix rim)", "kept"))
base_theme <- theme_paper() +
  theme(axis.text = element_blank(), axis.ticks = element_blank(), axis.title = element_blank(),
        axis.line = element_blank(), panel.border = element_rect(fill = NA, colour = "grey60", linewidth = PT_LW))
p1 <- ggplot(px, aes(x0, y0, fill = ion_log)) +
  rasterise(geom_tile(width = 1, height = 1), dpi = 600, dev = "ragg") +
  scale_fill_viridis_c(name = sprintf("log10(1 + %s)", ion)) +
  facet_wrap(~ age, nrow = 1) + coord_fixed() + scale_y_reverse() +
  labs(title = sprintf("%s: rim-marker ion %s (m/z from qc_matrix_ring_survey panel)", ds, ion)) + base_theme
p2 <- ggplot(px, aes(x0, y0, fill = removed)) +
  rasterise(geom_tile(width = 1, height = 1), dpi = 600, dev = "ragg") +
  scale_fill_manual(values = c(kept = "grey85", `removed (matrix rim)` = okabe_ito[6]), name = NULL) +
  facet_wrap(~ age, nrow = 1) + coord_fixed() + scale_y_reverse() +
  labs(title = "Pixels removed by the per-section threshold on the rim score") + base_theme
prof <- px %>% group_by(age, dist_to_edge) %>% summarise(v = median(.data[[ion]]), .groups = "drop")
p3 <- ggplot(prof, aes(dist_to_edge, v + 1, colour = age)) +
  geom_line(linewidth = PT_LW * 2) + geom_point(size = 1.2) +
  scale_y_log10() + scale_colour_oi(name = "Age") +
  labs(x = "Distance from section edge (pixels of 40 um)", y = sprintf("median %s + 1", ion),
       title = "Decay of the rim marker into the tissue") + theme_paper() + theme(legend.position = "right")
p <- (p1 / p2 / p3) + plot_layout(heights = c(1, 1, 0.7))
ggsave_pub(file.path(dir, sprintf("%s_matrix_rim.png", ds)), p, width = FULL_W, height = 7.5, dpi = 600)
cat("written", file.path(dir, sprintf("%s_matrix_rim.png", ds)), "\n")
