#!/usr/bin/env Rscript
# The matrix mask for one acquisition: what it flags, and what survives.
#
# NOTHING ABOUT A SLIDE IS HARDCODED HERE. The two stroke acquisitions have different
# matrix families, different section names, different plate geometry, and gradients that
# run in OPPOSITE directions, so an SLIDE_A constant left in this script would render a
# figure that silently describes the wrong slide.
#
# The reported percentages are COMPUTED FROM THE PLOTTED DATA rather than passed in, so
# the caption cannot disagree with the panel underneath it. That is exactly the failure
# this strand exists to correct: the 50-900 h5ads shipped SLIDE_A's bare-square percentage
# and SLIDE_A's lesion cost because those were literals sitting beside a parameterised rule.
#
# No tissue ion appears (2026-10-22: never NAA; a tissue ion changes with genotype and
# lesion). Until then row 1 showed NAA as "where the lesion is".
#
# Rows: the matrix evidence (how many blank-defined family ions fire per pixel), what the mask
# flags, and the footprint that survives. The optional bottom row zooms one flank.
#
# Usage:
#   Rscript shared/scripts/onboarding/plot_matrix_proposed_mask.R \
#       <root> <out_base> <title> <rule_text> [x1,x2,y1,y2] [zoom_section]

source("shared/R/ggplot_helpers.R")  # run from the repository root

suppressPackageStartupMessages({
  library(ggplot2)
  library(data.table)
  library(patchwork)
  library(ggrastr)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4)
  stop("Usage: <root> <out_base> <title> <rule_text> [x1,x2,y1,y2] [zoom_section]")

ROOT     <- args[1]
OUT_BASE <- args[2]
TITLE    <- args[3]
RULE     <- args[4]
ZOOM     <- if (length(args) >= 5 && nzchar(args[5]) && args[5] != "none")
              as.numeric(strsplit(args[5], ",")[[1]]) else NULL
ZOOM_SEC <- if (length(args) >= 6) args[6] else ""
# 7th arg: which mask table to draw. Lets a CANDIDATE rule be rendered side by side with
# the one in force without overwriting it -- a rule change has to be looked at on tissue
# before it is applied, and the metrics alone cannot settle rim completeness.
MASK_FILE <- if (length(args) >= 7 && nzchar(args[7])) args[7] else
             "qc_matrix_proposed_mask.csv"
if (!is.null(ZOOM) && length(ZOOM) != 4) stop("zoom must be x1,x2,y1,y2")

OUT <- file.path(ROOT, "figures")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

# --- data ------------------------------------------------------------------------
# Flag and evidence both come from the MASK table. The module table also carries a
# matrix_n_detected, which is NOT the same quantity (whole family vs the rule ions), so it is
# not read here.
d <- fread(file.path(ROOT, "data", MASK_FILE),
           select = c("region", "col", "row", "dist_um",
                      "matrix_n_detected", "matrix_flag"))

BLANK <- "matrix"
secs  <- setdiff(unique(d$region), BLANK)
xr <- range(d$col); yr <- range(d$row)
lab <- d[, .(col = mean(range(col)), row = min(row) - 16), by = region]


# --- measured, from the data being plotted ---------------------------------------
per_sec <- d[region != BLANK, .(pct = 100 * mean(matrix_flag)), by = region][order(region)]
per_sec_txt <- paste(sprintf("%s %.1f%%", per_sec$region, per_sec$pct), collapse = " | ")
blank_pct <- 100 * mean(d[region == BLANK]$matrix_flag)
deep_pct  <- 100 * mean(d[region != BLANK & dist_um > 1000]$matrix_flag)
depth_med <- median(d[matrix_flag == TRUE & region != BLANK]$dist_um)

base <- function(p, zoom = NULL) {
  if (is.null(zoom)) {
    p <- p + scale_y_reverse(limits = c(yr[2] + 8, yr[1] - 30)) +
      scale_x_continuous(limits = c(xr[1] - 8, xr[2] + 8))
  } else {
    p <- p + scale_y_reverse(limits = c(zoom[4], zoom[3])) +
      scale_x_continuous(limits = c(zoom[1], zoom[2]))
  }
  p + coord_fixed() + theme_pub() +
    theme(legend.position = "right", panel.grid = element_blank())
}

lay <- function(dat, zoom = NULL) if (is.null(zoom)) dat else
  dat[col >= zoom[1] & col <= zoom[2] & row >= zoom[3] & row <= zoom[4]]

p_evidence <- function(zoom = NULL, ttl, sub) {
  base(ggplot(lay(d, zoom), aes(col, row)) +
    rasterise(geom_tile(aes(fill = matrix_n_detected), width = 1, height = 1), dpi = 600, dev = "ragg") +
    { if (is.null(zoom)) geom_text_safe(data = lab, aes(label = region), size = 3.4,
                                        fontface = "bold") else NULL } +
    scale_fill_viridis_c(name = "family ions\ndetected") +
    labs(title = ttl, subtitle = sub, x = NULL, y = "plate row (px)"), zoom)
}

p_mask <- function(zoom = NULL, ttl, sub) {
  base(ggplot(lay(d, zoom), aes(col, row)) +
    rasterise(geom_tile(aes(fill = matrix_flag), width = 1, height = 1),
              dpi = 600, dev = "ragg") +
    { if (is.null(zoom)) geom_text_safe(data = lab, aes(label = region), size = 3.4,
                                        fontface = "bold") else NULL } +
    scale_fill_manual(values = c("FALSE" = "#1a1a1a", "TRUE" = "#D55E00"),
                      labels = c("kept", "flagged as matrix"), name = NULL) +
    labs(title = ttl, subtitle = sub, x = NULL, y = "plate row (px)"), zoom)
}

p_after <- function(zoom = NULL, ttl, sub) {
  dd <- copy(lay(d, zoom))[, kept := ifelse(matrix_flag, "removed", "kept")]
  base(ggplot(dd, aes(col, row)) +
    rasterise(geom_tile(aes(fill = kept), width = 1, height = 1), dpi = 600, dev = "ragg") +
    { if (is.null(zoom)) geom_text_safe(data = lab, aes(label = region), size = 3.4,
                                        fontface = "bold") else NULL } +
    scale_fill_manual(values = c(kept = "#bdbdbd", removed = "#1a1a1a"), name = NULL) +
    labs(title = ttl, subtitle = sub, x = "plate column (px, 20 um/px)",
         y = "plate row (px)"), zoom)
}

fig <- (
  p_evidence(NULL, "1. Matrix evidence",
             "Blank-defined family ions above their deep-interior p99, per pixel.") /
  p_mask(NULL, "2. The matrix mask",
         sprintf("%s. Per section: %s; median depth %.0f um.",
                 RULE, per_sec_txt, depth_med)) /
  p_after(NULL, "3. What survives",
          "Pixels kept for analysis (grey) and removed as matrix (black).")
)
if (!is.null(ZOOM)) {
  fig <- fig / (
    p_mask(ZOOM, sprintf("4. %s flank — the mask", ZOOM_SEC),
           "the mask at the rim") |
    p_after(ZOOM, sprintf("5. %s flank — what survives", ZOOM_SEC),
            "pixels kept at the rim")
  )
}
# ROW HEIGHTS FROM THE DATA'S OWN ASPECT RATIO. coord_fixed() panels cannot stretch to
# fill their band, so equal-height rows leave a void under whichever row is widest
# relative to its height. SLIDE_A's sections are ~5.9:1, SLIDE_B's ~4.2:1, so a height that
# suits one slide strands the other -- a hardcoded 26in is itself an inherited constant.
asp_full <- diff(range(d$row)) / diff(range(d$col))
heights <- rep(asp_full, 3)
if (!is.null(ZOOM))                       # two zoom panels side by side share the width
  heights <- c(heights, (ZOOM[4] - ZOOM[3]) / ((ZOOM[2] - ZOOM[1]) * 2))

fig <- fig + plot_layout(heights = heights) + plot_annotation(
  title = TITLE,
  subtitle = sprintf("Bare-matrix square %.1f%% flagged; deep-interior tissue %.4f%%.",
                     blank_pct, deep_pct),
  theme = theme_pub())

WIDTH <- 20
# 0.74 = share of the width the panels get once the legend column is taken; the additive
# term is the title/subtitle block above each row plus the figure annotation.
HEIGHT <- WIDTH * 0.74 * sum(heights) + 1.1 * length(heights) + 1.2

ggsave_pub(file.path(OUT, paste0(OUT_BASE, ".png")), fig,
           width = WIDTH, height = HEIGHT, dpi = 350)
cat(sprintf("  aspect %.3f -> heights %s -> %.1f x %.1f in\n",
            asp_full, paste(round(heights, 3), collapse = ","), WIDTH, HEIGHT))

cat("wrote:", file.path(OUT, paste0(OUT_BASE, ".png")), "\n")
cat(sprintf("  sections: %s\n  bare square %.1f%% | deep interior %.4f%% | per section %s\n",
            paste(secs, collapse = ", "), blank_pct, deep_pct, per_sec_txt))
