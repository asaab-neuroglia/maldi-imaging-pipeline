#!/usr/bin/env Rscript
# The full matrix-specific ion family, one panel per ion, whole slide.
#
# ONE ACQUISITION PER RUN, named by argument. The two stroke slides have DIFFERENT
# families -- 21 of 28 members are shared within 0.05 Da but the rest are not, and the
# 50-900 family additionally contains at least one ion whose mass defect (+0.081) puts it
# outside the halide-cluster band the rest occupy. That is precisely what this figure is
# for: seeing which members do not belong.
#
# For picking by eye. Panels are ordered by detection rate in deep-interior tissue
# (cleanest first) and m/z 254.78 is appended last as the REJECTED reference, so the
# contrast is on the same page.
#
# EACH PANEL IS SCALED TO ITS OWN p99. Absolute intensities across these ions span two
# orders of magnitude (square medians ~300 to ~7,000), so a shared absolute scale would
# render the faint ones black regardless of how clean their pattern is. The comparison
# here is SPATIAL PATTERN, not abundance -- abundance is in the printed table.
#
# Usage: Rscript shared/scripts/onboarding/plot_matrix_family_grid.R <root> <out_base> <label>

source("shared/R/ggplot_helpers.R")  # run from the repository root

suppressPackageStartupMessages({
  library(ggplot2)
  library(data.table)
  library(ggrastr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop("Usage: <root> <out_base> <label>")
ROOT     <- args[1]
OUT_BASE <- args[2]
LABEL    <- args[3]
OUT  <- file.path(ROOT, "figures")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

d <- fread(file.path(ROOT, "data", "qc_matrix_family_pixels.csv"))
s <- fread(file.path(ROOT, "data", "qc_matrix_specificity.csv"))

ion_cols <- grep("^mz_", names(d), value = TRUE)
ref_col  <- grep("^REF_mz_", names(d), value = TRUE)

long <- melt(d, id.vars = c("region", "col", "row"),
             measure.vars = c(ion_cols, ref_col),
             variable.name = "ion", value.name = "v")

long[, mz := as.numeric(sub("^(REF_)?mz_", "", as.character(ion)))]
long[, rejected := grepl("^REF_", as.character(ion))]

# Per-ion [0, p99] normalisation -> one shared 0-1 fill scale, so facets are legal.
long[, rel := pmin(v / quantile(v, 0.99), 1), by = ion]

stats <- s[, .(mz = round(mz, 4), detect_rate_deep, square_median, rho_distance)]
long[, mz := round(mz, 4)]
long <- merge(long, stats, by = "mz", all.x = TRUE)

long[, lab := sprintf("m/z %.4f   |  in deep tissue %.1f%%   |  square %s",
                      mz, 100 * detect_rate_deep,
                      format(round(square_median), big.mark = ","))]
long[rejected == TRUE, lab := sprintf("REJECTED  m/z %.4f   |  in deep tissue %.0f%%   |  square %s",
                                      mz, 100 * detect_rate_deep,
                                      format(round(square_median), big.mark = ","))]

# cleanest first; the rejected reference forced last
ord <- unique(long[, .(lab, detect_rate_deep, rejected)])[
  order(rejected, detect_rate_deep)]
long[, lab := factor(lab, levels = ord$lab)]

p <- ggplot(long, aes(col, row, fill = rel)) +
  # dpi 600, not 300. The rim is a 1-2 px feature; rasterising the tile layer at the
  # output dpi anti-aliases it into a smear. Two columns rather than three so each
  # panel is ~4,000 px wide for 2,081 data columns -- roughly 2x oversampled, which is
  # what keeps a single-pixel rim crisp.
  rasterise(geom_tile(width = 1, height = 1), dpi = 600, dev = "ragg") +
  facet_wrap(~ lab, ncol = 2) +
  scale_fill_viridis_c(name = "intensity /\nown p99", limits = c(0, 1)) +
  scale_y_reverse() +
  coord_fixed() +
  labs(
    title = sprintf("Every matrix-specific ion on the %s slide — pick by spatial pattern",
                    LABEL),
    subtitle = sprintf(paste0(
      "%d ions passing specificity + rim localisation + per-section lesion screening, ",
      "ordered by detection rate in deep-interior tissue (cleanest first). ",
      "m/z 254.78 appended last as the rejected reference. ",
      "Each panel is scaled to ITS OWN p99 — compare pattern, not brightness."),
      length(ion_cols)),
    x = "plate column (px, 20 um/px)", y = "plate row (px)") +
  theme_pub(base_size = 10) +
  theme(legend.position = "right",
        strip.text = element_text(size = 8, face = "bold"),
        panel.spacing = unit(6, "pt"))

# 2 columns. Each panel is ~10 in wide; at 400 dpi that is ~4,000 image px against
# ~2,100-2,400 data columns, roughly 2x oversampled, so a 1-px rim survives magnification.
# The PDF keeps the raster embedded at 600 dpi -- zoom into that one rather than the PNG,
# which any viewer will smooth-interpolate the moment you magnify past 1:1.
#
# Height is DERIVED: the two slides have different family sizes and different plate
# aspect ratios, so a fixed 26 in strands one of them in white space.
n_panels <- length(levels(long$lab))
n_rows   <- ceiling(n_panels / 2)
asp      <- diff(range(long$row)) / diff(range(long$col))
HEIGHT   <- n_rows * (10 * asp + 0.55) + 1.6

ggsave_pub(file.path(OUT, paste0(OUT_BASE, ".png")), p,
           width = 20, height = HEIGHT, dpi = 400)
ggsave_pub(file.path(OUT, paste0(OUT_BASE, ".pdf")), p,
           width = 20, height = HEIGHT, dpi = 400)

cat(sprintf("wrote: %s  (%d ions, %d rows, %.1f x %.1f in)\n",
            file.path(OUT, paste0(OUT_BASE, ".png")), n_panels, n_rows, 20, HEIGHT))
