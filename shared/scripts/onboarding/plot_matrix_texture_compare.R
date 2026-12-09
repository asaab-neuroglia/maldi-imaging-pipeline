#!/usr/bin/env Rscript
# plot_matrix_texture_compare.R — one-page matrix-coating comparison between sections.
# Input : <dir>/matrix_texture_{metrics,profiles,pixels}.csv from qc_matrix_texture_compare.py
# Output: <out.png/.pdf> — row 1: matrix-ion + glutamate maps per section (whole acquired
#         area, so the coating pattern off tissue is visible); row 2: matrix-ion column/row
#         profiles (spray banding); row 3: lag-1 autocorrelation and local CV per tissue ion.
# Usage : Rscript plot_matrix_texture_compare.R <dir> <out.png> "<title>"
source("shared/R/ggplot_helpers.R")  # run from the repository root
suppressPackageStartupMessages({ library(readr); library(dplyr); library(patchwork) })

args <- commandArgs(trailingOnly = TRUE)
DIR <- args[1]; OUT <- args[2]; TITLE <- if (length(args) >= 3) args[3] else "matrix texture"
M <- read_csv(file.path(DIR, "matrix_texture_metrics.csv"), show_col_types = FALSE)
P <- read_csv(file.path(DIR, "matrix_texture_profiles.csv"), show_col_types = FALSE)
X <- read_csv(file.path(DIR, "matrix_texture_pixels.csv"), show_col_types = FALSE)
secs <- unique(M$section)
COLS <- setNames(c("#D55E00", "#0072B2", "#009E73", "#CC79A7")[seq_along(secs)], secs)   # Okabe-Ito
short <- c(glutamate_l_glutamic_acid_o_acetyl_l_serine_mh = "Glutamate", n_acetylaspartic_acid_mh = "NAA",
           glucose_mcl = "Glucose [M+Cl]-", mx_257 = "matrix 256.775", mx_097 = "matrix 96.955",
           mx_163 = "matrix 162.835", mx_198 = "matrix 197.805", mx_259 = "matrix 258.770",
           lactate_mh = "Lactate", pyruvate_mh = "Pyruvate", taurine_mh = "Taurine", glutathione_mh = "GSH",
           glutamine_l_glutamine_mh = "Glutamine", dimethylglycine_gaba_mh = "GABA",
           aspartate_l_aspartic_acid_mh = "Aspartate", creatine_mh = "Creatine",
           malic_acid_malate_mh = "Malate", succinic_acid_succinate_mh = "Succinate",
           pyruvate_mh = "Pyruvate", dgmp_adenosine_monophosphate_amp_mh = "AMP",
           isocitric_acid_citric_acid_citrate_isocitrate_mh = "Citrate",
           a_ketoglutarate_ketoglutaric_acid_mh = "α-KG")
lab <- function(x) ifelse(is.na(short[x]), x, short[x])

map_panel <- function(sec, ion) {
  d <- X %>% filter(section == sec, ion == !!ion)
  p99 <- quantile(d$value, 0.99, na.rm = TRUE)
  ggplot(d, aes(x_um, y_um, fill = value)) + geom_raster() +
    scale_fill_viridis_c(limits = c(0, p99), oob = scales::squish, breaks = c(0, p99), labels = c("0", "p99"), name = NULL) +
    scale_x_continuous(expand = c(0, 0)) + scale_y_reverse(expand = c(0, 0)) + coord_fixed() +
    labs(title = sprintf("%s — %s", sec, lab(ion)), x = NULL, y = NULL) +
    theme_paper() +
    theme(panel.background = element_rect(fill = "black", colour = NA), panel.grid = element_blank(),
          axis.text = element_blank(), axis.ticks = element_blank(),
          legend.key.height = unit(3, "mm"), legend.key.width = unit(1.5, "mm"), plot.margin = margin(1, 1, 1, 1))
}
maps <- wrap_plots(c(lapply(secs, map_panel, ion = "mx_257"), lapply(secs, map_panel, ion = "glutamate_l_glutamic_acid_o_acetyl_l_serine_mh")),
                   ncol = 2 * length(secs))

prof <- P %>% filter(ion == "mx_257") %>% group_by(section, axis) %>% mutate(rel = mean / mean(mean)) %>% ungroup()
p_prof <- ggplot(prof, aes(pos_um, rel, colour = section)) +
  geom_line(linewidth = 0.3) + facet_wrap(~axis, scales = "free_x", labeller = as_labeller(c(x = "column means (along x)", y = "row means (along y)"))) +
  scale_colour_manual(values = COLS) + geom_hline(yintercept = 1, linewidth = 0.235, colour = "grey50") +
  labs(x = "position (µm)", y = "matrix 256.775, mean / grand mean", colour = NULL,
       title = "Spray banding: matrix-ion profile across the tissue interior") +
  theme_paper() + theme(legend.position = "top")

met <- M %>% filter(kind == "tissue", metric %in% c("lag1_corr_x", "lag1_corr_y", "local_cv")) %>%
  mutate(ion = lab(ion), metric = recode(metric, lag1_corr_x = "lag-1 correlation, x", lag1_corr_y = "lag-1 correlation, y", local_cv = "local CV (3×3)"))
ord <- met %>% filter(metric == "local CV (3×3)") %>% group_by(ion) %>% summarise(v = mean(value)) %>% arrange(v) %>% pull(ion)
met$ion <- factor(met$ion, levels = ord)
p_met <- ggplot(met, aes(value, ion, colour = section)) + geom_point(size = 1.6) +
  facet_wrap(~metric, scales = "free_x") + scale_colour_manual(values = COLS) +
  labs(x = NULL, y = NULL, colour = NULL, title = "Per-ion texture on tissue (interior pixels): 1 = smooth, 0 = speckle") +
  theme_paper() + theme(legend.position = "top", panel.grid.major.y = element_line(linewidth = 0.1, colour = "grey85"))

sec_tab <- M %>% filter(metric %in% c("off_tissue_frac", "matrix_share")) %>% select(section, metric, value) %>%
  tidyr::pivot_wider(names_from = metric, values_from = value)
cap <- paste(sprintf("%s: off-tissue %.0f%% of acquired px, matrix-ion share of interior signal %.2f", sec_tab$section, 100 * sec_tab$off_tissue_frac, sec_tab$matrix_share), collapse = " · ")
fig <- maps / p_prof / p_met + plot_layout(heights = c(0.55, 0.8, 1.7)) +
  plot_annotation(title = TITLE, caption = cap,
                  theme = theme(plot.title = element_text(size = 7, face = "plain"), plot.caption = element_text(size = 6, hjust = 0)))
ggsave_pub(OUT, fig, width = 7.09, height = 8.3)
cat("wrote", OUT, "\n")
