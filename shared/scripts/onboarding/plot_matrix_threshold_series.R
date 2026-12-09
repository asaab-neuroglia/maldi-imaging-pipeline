#!/usr/bin/env Rscript
# What the matrix ions look like at a series of INTENSITY thresholds.
#
# Rows = ion, columns = threshold. Each panel shows ONLY the pixels above that
# threshold (yellow); everything else is background. Reading left to right shows the
# scattered interior detections dropping out and the rim thinning.
#
# The first column is ">0" -- any detection at all. That is the hole-punching case:
# 19.3% of deep-interior pixels fire on at least one of the 23 ions, because each ion
# was thresholded at its own deep-interior p99 (1% false positives per ion, 23 ions).
#
# Deep-interior non-zero values sit at ~180 for every one of these ions despite their
# bare-square medians spanning 299-854, so that floor is the quantisation limit rather
# than signal -- which is why an ABSOLUTE cut works and a per-ion relative one does not.
#
# ONE ACQUISITION PER RUN. The two slides need DIFFERENT cuts, which is the whole point:
# 70-600's ions reach zero deep-interior detections by 800-1000, while 50-900's best ion
# needs 1500. A shared threshold series would make one of them look arbitrary.
#
# Usage:
#   Rscript shared/scripts/onboarding/plot_matrix_threshold_series.R \
#       <root> <out_base> <label> <thresholds,comma> [ions,comma]
#   ions default to the two purest + two brightest of the family.

source("shared/R/ggplot_helpers.R")  # run from the repository root

suppressPackageStartupMessages({
  library(ggplot2)
  library(data.table)
  library(ggrastr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4) stop("Usage: <root> <out_base> <label> <thresholds> [ions]")
ROOT     <- args[1]
OUT_BASE <- args[2]
LABEL    <- args[3]
THRESH   <- as.numeric(strsplit(args[4], ",")[[1]])
ION_ARG  <- if (length(args) >= 5 && nzchar(args[5]))
              as.numeric(strsplit(args[5], ",")[[1]]) else NULL
OUT  <- file.path(ROOT, "figures")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

d <- fread(file.path(ROOT, "data", "qc_matrix_family_pixels.csv"))
s <- fread(file.path(ROOT, "data", "qc_matrix_specificity.csv"))

# Default spans the family: the two purest and the two brightest. Override to inspect a
# specific candidate set -- on 50-900 the interesting question is which ions still hold
# the blank at 1500, which is not answered by either extreme of the default.
if (is.null(ION_ARG)) {
  pure   <- s[matrix_specific == TRUE][order(detect_rate_deep)][1:2]$mz
  bright <- s[matrix_specific == TRUE][order(-square_median)][1:2]$mz
  ions   <- unique(c(pure, bright))
} else {
  ions <- ION_ARG
}

cols <- sprintf("mz_%.4f", ions)
long <- melt(d, id.vars = c("region", "col", "row"), measure.vars = cols,
             variable.name = "ion", value.name = "v")
long[, mz := as.numeric(sub("mz_", "", as.character(ion)))]

# one row per (pixel, threshold): above-threshold pixels only are drawn
series <- rbindlist(lapply(THRESH, function(th) {
  x <- long[v > th]
  x[, thr := th]
  x
}))

lab_ion <- s[, .(mz = round(mz, 4),
                 ion_lab = sprintf("m/z %.4f\nsquare %s | deep %.1f%%",
                                   mz, format(round(square_median), big.mark = ","),
                                   100 * detect_rate_deep))]
series[, mz := round(mz, 4)]
series <- merge(series, lab_ion, by = "mz", all.x = TRUE)
series[, ion_lab := factor(ion_lab, levels = unique(ion_lab[order(mz)]))]
series[, thr_lab := factor(sprintf("intensity > %d", thr),
                           levels = sprintf("intensity > %d", THRESH))]

# counts for the strip labels: how much of each section survives
xr <- range(d$col); yr <- range(d$row)

p <- ggplot(series, aes(col, row)) +
  rasterise(geom_tile(width = 1, height = 1, fill = "#F0E442"),
            dpi = 600, dev = "ragg") +
  facet_grid(ion_lab ~ thr_lab, switch = "y") +
  scale_y_reverse(limits = c(yr[2] + 6, yr[1] - 6)) +
  scale_x_continuous(limits = c(xr[1] - 6, xr[2] + 6)) +
  coord_fixed() +
  labs(
    title = sprintf("%s — matrix ions at increasing intensity cuts; only pixels ABOVE the cut are drawn",
                    LABEL),
    # The caption must describe the cuts ACTUALLY drawn. It previously asserted the left
    # column was ">0" unconditionally, which is false for any series that starts higher.
    subtitle = paste0(
      if (min(THRESH) <= 0)
        paste0("Left column is any detection at all, which punches holes through every ",
               "section. Interior specks are floor-level single-count events. ")
      else
        sprintf(paste0("Series starts at %d, above the floor — every panel here is ",
                       "already past the hole-punching regime. "), min(THRESH)),
      "The cut at which the specks clear while the rim survives is the ion's operating ",
      "point, and it is NOT the same for every ion. Row labels give bare-square median ",
      "and deep-tissue detection rate."),
    x = "plate column (px, 20 um/px)", y = NULL) +
  theme_pub(base_size = 11) +
  theme(panel.background = element_rect(fill = "#141414", colour = NA),
        panel.grid = element_blank(),
        strip.text.y.left = element_text(angle = 0, size = 8, face = "bold"),
        strip.text.x = element_text(size = 10, face = "bold"),
        axis.text.y = element_blank(), axis.ticks.y = element_blank(),
        panel.spacing = unit(4, "pt"))

# Height derived: rows = ions, and the plate aspect differs between slides.
asp    <- diff(range(d$row)) / diff(range(d$col))
WIDTH  <- 26
HEIGHT <- length(ions) * (WIDTH / length(THRESH) * asp + 0.35) + 2.0

ggsave_pub(file.path(OUT, paste0(OUT_BASE, ".png")), p,
           width = WIDTH, height = HEIGHT, dpi = 400)

cat(sprintf("wrote: %s  (%d ions x %d cuts, %.1f x %.1f in)\n",
            file.path(OUT, paste0(OUT_BASE, ".png")), length(ions), length(THRESH),
            WIDTH, HEIGHT))
