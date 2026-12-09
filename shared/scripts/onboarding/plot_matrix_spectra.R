#!/usr/bin/env Rscript
# plot_matrix_spectra.R — mean matrix-only (off-tissue) spectra of two sections as a mirror
# plot, with zooms on the assigned ion families. For sharing with the facility: plain labels.
# Input : <dir>/matrix_spectrum_<A>.csv, <dir>/matrix_spectrum_<B>.csv, <dir>/matrix_peaks_annotated.csv
# Usage : Rscript plot_matrix_spectra.R <dir> <labelA> <labelB> <out.png> "<title>"
source("shared/R/ggplot_helpers.R")  # run from the repository root
suppressPackageStartupMessages({ library(readr); library(dplyr); library(patchwork); library(ggrepel) })
args <- commandArgs(trailingOnly = TRUE)
DIR <- args[1]; A <- args[2]; B <- args[3]; OUT <- args[4]; TITLE <- args[5]
tag <- function(s) gsub("[()]", "", gsub(" ", "_", s))
sa <- read_csv(file.path(DIR, sprintf("matrix_spectrum_%s.csv", tag(A))), show_col_types = FALSE) %>% mutate(section = A)
sb <- read_csv(file.path(DIR, sprintf("matrix_spectrum_%s.csv", tag(B))), show_col_types = FALSE) %>% mutate(section = B, mean = -mean)
COLS <- setNames(c("#D55E00", "#0072B2"), c(A, B))
sp <- bind_rows(sa, sb)
# labels: assigned peaks in the top table, plus the chlorine-cluster families named by hand
lab <- tribble(~mz, ~text,
  96.960, "HSO4-", 92.928, "[NaCl2]-", 108.902, "[KCl2]-", 130.889, "[MgCl3]-", 144.870, "[CaCl3]-",
  160.842, "[FeCl3]-", 197.808, "[FeCl4]-", 184.842, "[InCl2]-", 219.811, "[InCl3]-", 256.777, "[InCl4]-",
  185.108, "[NEDC-H]-", 142.066, "[C10H8N]- (naphthylamine)", 124.007, "taurine", 78.959, "PO3-")
peak_h <- function(mz, s) { w <- s %>% filter(abs(mz - !!mz) < 0.02); if (nrow(w)) max(abs(w$mean)) else 0 }
lab$ya <- sapply(lab$mz, peak_h, s = sa); lab$yb <- -sapply(lab$mz, peak_h, s = sb)

lab_full <- lab %>% filter(text %in% c("HSO4-", "[InCl4]-", "[FeCl4]-", "[FeCl3]-", "[KCl2]-", "[NEDC-H]-")) %>%
  mutate(y = pmax(ya, 0.06 * max(sa$mean)) + 0.03 * max(sa$mean))
full <- ggplot(sp, aes(mz, mean, colour = section)) + geom_line(linewidth = 0.25) +
  geom_hline(yintercept = 0, linewidth = 0.235, colour = "grey40") +
  geom_text_safe(data = lab_full, aes(mz, y, label = text), inherit.aes = FALSE, size = 2.3, vjust = 0, direction = "x",
                 min.segment.length = Inf, colour = "grey20") +
  scale_colour_manual(values = COLS) + scale_x_continuous(breaks = seq(100, 600, 50), expand = c(0.01, 0)) +
  scale_y_continuous(labels = function(v) scales::label_number(scale_cut = scales::cut_short_scale())(abs(v)),
                     expand = expansion(mult = c(0.05, 0.35))) +
  labs(x = "m/z", y = "mean intensity (RMS-normalised)", colour = NULL,
       title = "Mean spectrum of the matrix-only pixels (acquired area outside the tissue)",
       subtitle = sprintf("%s plotted upward, %s downward; the ion families are enlarged below", A, B)) +
  theme_paper() + theme(legend.position = "top")

zoom <- function(lo, hi, what, only = NULL) {
  d <- sp %>% filter(mz >= lo, mz <= hi)
  l <- lab %>% filter(mz >= lo, mz <= hi); if (!is.null(only)) l <- l %>% filter(text %in% only)
  top <- max(abs(d$mean)); l <- l %>% arrange(mz) %>% mutate(y = pmax(ya, 0.08 * top) + 0.04 * top + (row_number() %% 2) * 0.26 * top)
  ggplot(d, aes(mz, mean, colour = section)) + geom_line(linewidth = 0.3) + geom_hline(yintercept = 0, linewidth = 0.235, colour = "grey40") +
    geom_text_safe(data = l, aes(mz, y, label = text), inherit.aes = FALSE, size = 2.1, vjust = 0, direction = "x",
                   min.segment.length = Inf, colour = "grey20") +
    scale_colour_manual(values = COLS, guide = "none") +
    scale_y_continuous(labels = function(v) scales::label_number(scale_cut = scales::cut_short_scale())(abs(v)), expand = expansion(mult = c(0.05, 0.3))) +
    labs(x = "m/z", y = NULL, title = what) + theme_paper()
}
z1 <- zoom(90, 112, "bisulfate / alkali chlorides")
z2 <- zoom(158, 202, "Fe chlorides (Cl isotope pattern)", only = c("[FeCl3]-", "[FeCl4]-"))
z3 <- zoom(216, 262, "In chlorides (from the ITO)")
z4 <- zoom(140, 146, "naphthylamine fragment / [CaCl3]-")
lab <- bind_rows(lab, tibble(mz = 186.856, text = "[FeCl3+C2H2]-", ya = peak_h(186.856, sa), yb = -peak_h(186.856, sb)))
z5 <- zoom(183, 189, "[NEDC-H]-, [InCl2]-, [FeCl3+C2H2]-")
fig <- full / (z1 | z2 | z3) / (z4 | z5 | plot_spacer()) + plot_layout(heights = c(1.5, 1, 1)) +
  plot_annotation(title = TITLE, theme = theme(plot.title = element_text(size = 7, face = "plain")))
ggsave_pub(OUT, fig, width = 7.09, height = 8.0)
cat("wrote", OUT, "\n")
