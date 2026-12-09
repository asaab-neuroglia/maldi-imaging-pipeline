#!/usr/bin/env Rscript
# Matrix marker survey for one slide: the blank-defined matrix load, the inherited marker
# m/z 254.78, and the best marker derived from THIS slide's own bare-matrix square.
#
# The survey (qc_matrix_signal_survey.py) scores each candidate on its association with the
# matrix load WITHIN distance-to-edge strata, per section; subtitles are read from its table.
# Until 2026-10-22 the reference was NAA; it was withdrawn (a tissue ion changes with
# genotype and lesion), so no tissue ion appears here.
#
# Usage: Rscript shared/scripts/onboarding/plot_matrix_signal_survey.R [results_root] [out_base]

source("shared/R/ggplot_helpers.R")  # run from the repository root

suppressPackageStartupMessages({
  library(ggplot2)
  library(data.table)
  library(patchwork)
  library(ggrastr)
})

args <- commandArgs(trailingOnly = TRUE)
ROOT <- if (length(args) >= 1) args[1] else
  "outputs/qc"
OUT_BASE <- if (length(args) >= 2) args[2] else "matrix_signal_survey"
OUT  <- file.path(ROOT, "figures")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

d <- fread(file.path(ROOT, "data", "qc_matrix_survey_pixels.csv"))
s <- fread(file.path(ROOT, "data", "qc_matrix_signal_survey.csv"))

best_mz <- s[matrix_marker == TRUE][order(-rho_distance)][1]$mz
best_mz <- s[matrix_marker == TRUE][which.max(s[matrix_marker == TRUE]$enrichment)]$mz
if (length(best_mz) == 0 || is.na(best_mz)) stop("no candidate passed the survey; nothing to show")
rho_txt <- function(mz_) {
  r <- s[abs(mz - mz_) < 1e-3]
  cols <- grep("^rho_mload_", names(r), value = TRUE)
  cols <- setdiff(cols, c("rho_mload_min", "rho_mload_sign_flip"))
  paste(sprintf("%s %+.3f", sub("rho_mload_", "", cols), unlist(r[, ..cols])), collapse = "  ")
}
ref_mz <- s[which.min(abs(mz - 254.78))]$mz

xr <- range(d$col); yr <- range(d$row)
lab <- d[, .(col = mean(range(col)), row = min(row) - 18), by = region]

panel <- function(value, title, sub, legend_name) {
  dd <- copy(d)
  dd[, v := get(value)]
  # One-sided [0, p99] clip — the canonical convention. Two-sided lifts the whole
  # image into the middle of the colormap and reads as hazy.
  p99 <- quantile(dd$v, 0.99, na.rm = TRUE)
  dd[, v := pmin(v, p99)]
  ggplot(dd, aes(col, row)) +
    rasterise(geom_tile(aes(fill = v), width = 1, height = 1), dpi = 600, dev = "ragg") +
    geom_text_safe(data = lab, aes(label = region), size = 3.6, fontface = "bold") +
    scale_fill_viridis_c(name = legend_name, limits = c(0, p99), labels = scales::comma) +
    scale_y_reverse(limits = c(yr[2] + 8, yr[1] - 34)) +
    scale_x_continuous(limits = c(xr[1] - 8, xr[2] + 8)) +
    coord_fixed() +
    labs(title = title, subtitle = sub,
         x = "plate column (px, 20 um/px)", y = "plate row (px)") +
    theme_pub() +
    theme(legend.position = "right")
}

p_load <- panel(
  "matrix_load", "Matrix load — from the slide's own bare-matrix square",
  "Mean within-section rank of the ions most enriched in the blank (tissue pixels only).",
  "matrix load\n(rank)")

p_254 <- panel(
  "mz254", "m/z 254.78 — the marker inherited from the developmental pipeline",
  paste("Association with the matrix load within distance strata:", rho_txt(ref_mz)),
  "m/z 254.78\n(pooled-RMS)")

p_best <- panel(
  "best_matrix_ion", sprintf("m/z %.4f — derived from THIS slide's bare-matrix square", best_mz),
  paste("Association with the matrix load within distance strata:", rho_txt(best_mz)),
  sprintf("m/z %.4f\n(pooled-RMS)", best_mz))

fig <- p_load / p_254 / p_best +
  plot_annotation(
    title = "A matrix marker follows the matrix in every section",
    subtitle = sprintf(paste0(
      "Candidates from the bare-matrix square's own spectrum, scored on association with the ",
      "blank-defined matrix load within distance-to-edge strata, per section. %d of %d passed."),
      sum(s$matrix_marker), nrow(s)),
    theme = theme_pub()
  )

ggsave_pub(file.path(OUT, paste0(OUT_BASE, ".png")), fig,
           width = 22, height = 17, dpi = 300)
ggsave_pub(file.path(OUT, paste0(OUT_BASE, ".pdf")), fig,
           width = 22, height = 17, dpi = 300)

cat("wrote:", file.path(OUT, paste0(OUT_BASE, ".png")), "\n")
