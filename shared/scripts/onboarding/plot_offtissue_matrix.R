#!/usr/bin/env Rscript
# plot_offtissue_matrix.R — the matrix-only pixels (acquired area OUTSIDE the tissue) of each
# section: where the ring is, 1:1 crops of the widest part (matrix ion and peak count), the
# off-tissue distributions of both sections overlaid, and the texture metrics.
# Input : <dir>/offtissue_{pixels,metrics,crops}.csv from qc_offtissue_matrix.py
# Usage : Rscript plot_offtissue_matrix.R <dir> <out.png> "<title>"
source("shared/R/ggplot_helpers.R")  # run from the repository root
suppressPackageStartupMessages({ library(readr); library(dplyr); library(tidyr); library(patchwork) })
args <- commandArgs(trailingOnly = TRUE); DIR <- args[1]; OUT <- args[2]
TITLE <- if (length(args) >= 3) args[3] else "matrix-only (off-tissue) pixels"
X <- read_csv(file.path(DIR, "offtissue_pixels.csv"), show_col_types = FALSE)
M <- read_csv(file.path(DIR, "offtissue_metrics.csv"), show_col_types = FALSE)
C <- read_csv(file.path(DIR, "offtissue_crops.csv"), show_col_types = FALSE)
secs <- unique(X$section); COLS <- setNames(c("#D55E00", "#0072B2", "#009E73", "#CC79A7")[seq_along(secs)], secs)   # Okabe-Ito
black <- theme(panel.background = element_rect(fill = "black", colour = NA), panel.grid = element_blank(),
               axis.text = element_blank(), axis.ticks = element_blank(),
               legend.key.height = unit(3, "mm"), legend.key.width = unit(1.5, "mm"), plot.margin = margin(1, 1, 1, 1))
# shared colour limits across sections so the two rings are on ONE scale (both RMS-normalised)
lim_mx <- quantile(X$mx_257[X$off_tissue], 0.99); lim_np <- quantile(X$npeaks[X$off_tissue], 0.99)

ring_map <- function(sec) {
  d <- X %>% filter(section == sec) %>% mutate(v = ifelse(off_tissue, mx_257, NA))
  ggplot(d, aes(x_um, y_um)) + geom_raster(fill = "grey25") +
    geom_tile(data = filter(d, off_tissue), aes(fill = v), width = 20, height = 20) +
    scale_fill_viridis_c(limits = c(0, lim_mx), oob = scales::squish, breaks = c(0, lim_mx), labels = c("0", "p99"), name = NULL) +
    scale_x_continuous(expand = c(0, 0)) + scale_y_reverse(expand = c(0, 0)) + coord_fixed() +
    labs(title = sprintf("%s · matrix 256.777 off-tissue (tissue grey)", sub(" \\(24h\\)", "", sec)), x = NULL, y = NULL) + theme_paper() + black
}
crop_map <- function(sec, what, lim, lab) {
  cr <- C %>% filter(section == sec, rank == 1)
  d <- X %>% filter(section == sec, x >= cr$x0, x <= cr$x1, y >= cr$y0, y <= cr$y1) %>%
    mutate(v = ifelse(off_tissue, .data[[what]], NA))
  ggplot(d, aes(x, y)) + geom_tile(fill = "grey25", width = 1, height = 1) + geom_tile(data = filter(d, off_tissue), aes(fill = v), width = 1, height = 1) +
    scale_fill_viridis_c(limits = c(0, lim), oob = scales::squish, breaks = c(0, lim), labels = c("0", "p99"), name = NULL) +
    scale_x_continuous(expand = c(0, 0)) + scale_y_reverse(expand = c(0, 0)) + coord_fixed() +
    labs(title = sprintf("%s · %s\n%d px ring, 1:1", sub(" \\(24h\\)", "", sec), lab, round(cr$width_px)), x = NULL, y = NULL) + theme_paper() + black
}
maps  <- wrap_plots(lapply(secs, ring_map), ncol = 2)
crops <- wrap_plots(c(lapply(secs, crop_map, what = "mx_257", lim = lim_mx, lab = "matrix 256.777"),
                      lapply(secs, crop_map, what = "npeaks", lim = lim_np, lab = "peaks/pixel")), ncol = 4)

L <- X %>% filter(off_tissue) %>% select(section, npeaks, tic, mx_257, mx_097) %>%
  pivot_longer(-section, names_to = "q", values_to = "v") %>%
  mutate(q = recode(q, npeaks = "peaks per pixel", tic = "TIC (RMS-norm)", mx_257 = "matrix 256.777", mx_097 = "matrix 96.960"))
dens <- ggplot(L, aes(v, colour = section)) + geom_density(linewidth = 0.4, adjust = 1.2, key_glyph = "path") +
  facet_wrap(~q, scales = "free", nrow = 1) + scale_colour_manual(values = COLS) +
  scale_x_continuous(labels = scales::label_number(scale_cut = scales::cut_short_scale()), n.breaks = 4) +
  labs(x = NULL, y = "density", colour = NULL, title = "Off-tissue pixel distributions (matrix on bare ITO)") +
  theme_paper() + theme(legend.position = "top", axis.text.y = element_blank())

met <- M %>% filter(metric %in% c("cv", "local_cv", "lag1_corr_x"), quantity != "(pixels)") %>%
  mutate(metric = recode(metric, cv = "CV over ring", local_cv = "local CV (3×3)", lag1_corr_x = "lag-1 correlation"),
         quantity = recode(quantity, npeaks = "peaks", tic = "TIC", mx_097 = "matrix 96.960", mx_163 = "matrix 162.839",
                           mx_198 = "matrix 197.808", mx_257 = "matrix 256.777", mx_259 = "matrix 258.774"))
dots <- ggplot(met, aes(value, quantity, colour = section)) + geom_point(size = 1.6) + facet_wrap(~metric, scales = "free_x") +
  scale_colour_manual(values = COLS) + scale_x_continuous(n.breaks = 4, expand = expansion(mult = 0.12)) +
  labs(x = NULL, y = NULL, colour = NULL, title = "Texture of the matrix-only pixels") +
  theme_paper() + theme(legend.position = "none", panel.spacing.x = unit(5, "mm"),
                        panel.grid.major.y = element_line(linewidth = 0.1, colour = "grey85"))
n_off <- M %>% filter(metric == "n_off_tissue") %>% mutate(s = sprintf("%s: %s off-tissue px", section, format(value, big.mark = ","))) %>% pull(s)
# row heights from the panels' own aspect ratios (fixed-aspect panels cannot fill a taller row)
w_map  <- 7.09 / 2 - 0.45                                   # map panel width (in), minus colour bar
asp    <- X %>% group_by(section) %>% summarise(a = (max(y_um) - min(y_um)) / (max(x_um) - min(x_um))) %>% pull(a) %>% max()
h_maps <- w_map * asp + 0.35                                # + title
w_crop <- 7.09 / 4 - 0.45; h_crop <- w_crop + 0.45          # crops are 60 x 60 px squares (+ 2-line title)
h_dens <- 1.7; h_dots <- 2.3
fig <- maps / crops / dens / dots + plot_layout(heights = c(h_maps, h_crop, h_dens, h_dots)) +
  plot_annotation(title = TITLE, caption = paste(n_off, collapse = " · "),
                  theme = theme(plot.title = element_text(size = 7, face = "plain"), plot.caption = element_text(size = 6, hjust = 0)))
ggsave_pub(OUT, fig, width = 7.09, height = h_maps + h_crop + h_dens + h_dots + 0.5)
cat("wrote", OUT, "\n")
