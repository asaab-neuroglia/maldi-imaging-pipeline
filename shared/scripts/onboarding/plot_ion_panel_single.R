#!/usr/bin/env Rscript
# plot_ion_panel_single.R — ion-image panel for ONE section/run, from the wide CSV
# written by shared/scripts/onboarding/extract_ion_panel_single.py (+ its .ions.csv).
# Usage: Rscript shared/scripts/onboarding/plot_ion_panel_single.R <ion_panel_*.csv> <out.png> "<title>"
#
# Conventions (same as every ion-image script in this project): one-sided viridis
# [0, p99] per ion, geom_raster on the even 20 um lattice, zeros are zeros (bottom of the
# scale), black panel background, as-acquired orientation (y down), true print size
# (180 mm wide, 7 pt Arial via shared/R/ggplot_helpers.R), coverage in each panel subtitle.
source("shared/R/ggplot_helpers.R")  # run from the repository root
suppressPackageStartupMessages({ library(readr); library(patchwork) })

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop("usage: plot_ion_panel_single.R <ion_panel.csv> <out.png> [title]")
CSV <- args[1]; OUT <- args[2]
TITLE <- if (length(args) >= 3) args[3] else tools::file_path_sans_ext(basename(CSV))
d    <- read_csv(CSV, show_col_types = FALSE)
ions <- read_csv(sub("\\.csv$", ".ions.csv", CSV), show_col_types = FALSE)
xlim <- range(d$x_um); ylim <- range(d$y_um)

short <- function(name) {                              # shortest alias of a "A / B / C" list name
  toks <- trimws(strsplit(name, " / ", fixed = TRUE)[[1]])
  t <- toks[which.min(nchar(toks))]
  if (t == "N-Acetylaspartic acid") return("NAA")
  if (grepl("^a-keto", t)) return("\u03b1-Ketoglutarate")
  paste0(toupper(substring(t, 1, 1)), substring(t, 2))
}
panel <- function(col, name, adduct, mz, cov) {
  v <- d[[col]]; p99 <- as.numeric(quantile(v, 0.99, na.rm = TRUE))
  ggplot(d, aes(x = x_um, y = y_um, fill = .data[[col]])) +
    geom_raster() +
    scale_fill_viridis_c(limits = c(0, p99), oob = scales::squish, na.value = "transparent",
                         name = NULL, breaks = c(0, p99), labels = c("0", "p99")) +
    scale_x_continuous(limits = xlim, expand = c(0, 0)) +
    scale_y_reverse(limits = rev(ylim), expand = c(0, 0)) +
    coord_fixed(clip = "off") +
    labs(title = short(name),
         subtitle = sprintf("%s  m/z %.4f  \u00b7  %.0f%% of pixels", adduct, mz, cov), x = NULL, y = NULL) +
    theme_paper() +
    theme(panel.background = element_rect(fill = "black", color = NA),
          panel.grid = element_blank(), axis.text = element_blank(), axis.ticks = element_blank(),
          plot.title = element_text(size = 7, face = "plain", margin = margin(b = 1)),
          plot.subtitle = element_text(size = 6, colour = "grey30", margin = margin(b = 2)),
          legend.position = "right", legend.key.height = unit(3.2, "mm"), legend.key.width = unit(1.5, "mm"),
          legend.justification = "center",
          legend.text = element_text(size = 6), plot.margin = margin(2, 2, 2, 2))
}
plots <- Map(panel, ions$column, ions$name, ions$adduct, ions$theoretical_mz, ions$coverage_pct)
ncol   <- if (length(plots) <= 4) 2 else if (length(plots) <= 9) 3 else 4
nrow   <- ceiling(length(plots) / ncol)
aspect <- diff(ylim) / diff(xlim)                      # section height / width
w_in   <- 7.09                                         # 180 mm, full-width A4 figure
panel_w <- (w_in - 0.1 * ncol) / ncol - 0.35           # minus margins and the colour bar
h_in   <- nrow * (panel_w * aspect + 0.42) + 0.55      # + title/subtitle per row + figure title
fig <- wrap_plots(plots, ncol = ncol) +
  plot_annotation(title = TITLE,
                  subtitle = sprintf("extracted at the run's own median offset %+.2f ppm, \u00b1%g ppm window; colour = [0, p99] per ion",
                                     ions$offset_ppm[1], ions$tol_ppm[1]),
                  theme = theme(plot.title = element_text(size = 7, face = "plain"),
                                plot.subtitle = element_text(size = 6, colour = "grey30")))
ggsave_pub(OUT, fig, width = w_in, height = h_in)
cat("wrote", OUT, "\n")
