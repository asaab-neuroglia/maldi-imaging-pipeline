# ggplot_helpers.R: plot helpers used by the R figure scripts of this repository.
#
#   source("shared/R/ggplot_helpers.R")     # run the scripts from the repository root
#
# Provides the publication themes (theme_pub, theme_paper), the Okabe-Ito colour scale, a repel-label wrapper
# (geom_text_safe) and a ggsave wrapper (ggsave_pub) that requires explicit dimensions, floors the dpi at 300 and
# writes a companion PDF. Sourcing it loads the packages below, sets the seed and sets theme_pub() as the default theme.

suppressPackageStartupMessages({
  library(ggplot2)
  library(dplyr)
  library(forcats)
  library(scales)
  library(ggrepel)
  library(patchwork)
  library(stringr)
  # ggrastr provides rasterise() — essential for dense scatters (UMAPs, n > 50k)
  if (requireNamespace("ggrastr", quietly = TRUE)) {
    library(ggrastr)
  }
})

set.seed(42)   # Stable jitter and repel placement across re-renders.

# ─── Okabe-Ito qualitative palette (CVD-safe, ≤ 8 categories) ────────────────
okabe_ito <- c(
  "#E69F00",  # orange
  "#56B4E9",  # sky blue
  "#009E73",  # bluish green
  "#F0E442",  # yellow
  "#0072B2",  # blue
  "#D55E00",  # vermilion
  "#CC79A7",  # reddish purple
  "#000000"   # black
)
pal_okabe_ito <- function(n = 8) okabe_ito[seq_len(min(n, 8L))]

scale_color_oi  <- function(..., n = NULL) {
  vals <- if (is.null(n)) okabe_ito else pal_okabe_ito(n)
  scale_color_manual(values = vals, ...)
}
scale_colour_oi <- scale_color_oi   # UK spelling alias

# ─── Publication theme ───────────────────────────────────────────────────────
# base_family defaults to "Arial".
# Real Microsoft Arial is installed (msttcorefonts); ragg + cairo_pdf resolve and
# EMBED it by family name. See the Arial block below theme_set().
theme_pub <- function(base_size = 12, base_family = "Arial") {
  theme_minimal(base_size = base_size, base_family = base_family) +
    theme(
      plot.title            = element_text(face = "bold"),
      plot.title.position   = "plot",
      plot.subtitle         = element_text(color = "grey25"),
      plot.caption          = element_text(size = rel(0.8), color = "grey40"),
      plot.caption.position = "plot",
      plot.margin           = margin(15, 18, 15, 15),      # generous; survives most labels
      panel.grid.minor      = element_blank(),
      panel.grid.major      = element_blank(),   # publication style: NO panel-spanning
                                                 # gridlines by default — use axis TICK MARKS instead.
                                                 # Add a single light gridline back ONLY for a specific dense
                                                 # figure that genuinely needs value-reading across the panel.
      axis.ticks            = element_line(colour = "grey35", linewidth = 0.4),
      axis.ticks.length     = unit(3.5, "pt"),
      axis.line             = element_line(colour = "grey35", linewidth = 0.4),
      strip.text            = element_text(face = "bold"),
      strip.background      = element_rect(fill = "grey95", color = NA),
      panel.spacing         = unit(1.5, "lines"),
      legend.background     = element_rect(fill = "white", color = NA),
      legend.key            = element_rect(fill = "white", color = NA)
    )
}
theme_set(theme_pub())

PT_TXT    <- 7                    # pt — every text element, exactly
PT_LW     <- 0.5 * 25.4 / 72.27 / 0.75   # 0.5 pt in linewidth units (= 0.2341)
theme_paper <- function(base_size = PT_TXT, base_family = "Arial") {
  theme_minimal(base_size = base_size, base_family = base_family) +
    theme(
      # ONE size, no hierarchy, no bold — the plot.title/strip.text bolds of
      # theme_pub() are deliberately ABSENT here.
      text              = element_text(size = base_size, face = "plain"),
      plot.title        = element_text(size = base_size, face = "plain"),
      plot.subtitle     = element_text(size = base_size, face = "plain"),
      plot.caption      = element_text(size = base_size, face = "plain"),
      axis.text         = element_text(size = base_size, colour = "black"),
      axis.title        = element_text(size = base_size, colour = "black"),
      legend.text       = element_text(size = base_size),
      legend.title      = element_text(size = base_size),
      strip.text        = element_text(size = base_size, face = "plain"),
      plot.tag          = element_text(size = base_size, face = "plain"),
      # 0.5 pt black axes + ticks; no grid
      panel.grid        = element_blank(),
      axis.line         = element_line(colour = "black", linewidth = PT_LW),
      axis.ticks        = element_line(colour = "black", linewidth = PT_LW),
      axis.ticks.length = unit(2, "pt"),
      strip.background  = element_blank(),
      legend.background = element_rect(fill = "white", color = NA),
      legend.key        = element_rect(fill = NA, colour = NA),
      plot.margin       = margin(4, 4, 4, 4, unit = "pt")
    )
}

# ─── Arial for text geoms ────────────────────────────────────────────────────
# theme_pub() routes titles/axes/legends through Arial. The text/label *geoms*
# carry their own default family, so set those too — otherwise annotate(),
# geom_text(), scale-bar labels, etc. would silently revert to the device default.
# If Arial is somehow absent (a machine without msttcorefonts), warn loudly and
# fall back to a metric-compatible substitute rather than mislabel the font.
.pub_font <- "Arial"
if (!any(grepl("^Arial$", systemfonts::system_fonts()$family, ignore.case = TRUE))) {
  .pub_font <- if (any(grepl("Liberation Sans", systemfonts::system_fonts()$family)))
                 "Liberation Sans" else ""
  warning("ggplot_helpers.R: Arial not found on this system; falling back to '",
          .pub_font, "'. Install msttcorefonts for true Arial.", call. = FALSE)
}
for (g in c("text", "label", "text_repel", "label_repel")) {
  try(update_geom_defaults(g, list(family = .pub_font)), silent = TRUE)
}

# ─── ggsave wrapper — floors dpi at 300 for 4K-era displays ─────────────────
# Updated 2026-05-14:
#   - dpi floor raised from 200 to 300 (4K monitor is primary viewing surface).
#   - No upper pixel cap by default (8400×3600 px at 14×6 in @ 600 dpi is fine).
#   - max_px stays available for callers who want it (e.g. small embeds).
# Companion PDF: if filename ends in .png, also save a vector .pdf at the same
# physical dimensions — text stays crisp at any zoom in Word / LaTeX.
ggsave_pub <- function(filename, plot = last_plot(),
                       width, height, dpi = 300,
                       bg = "white", limitsize = FALSE,
                       max_px = NULL, min_dpi = 300,
                       also_pdf = TRUE, wrap_labs = TRUE,
                       check_overflow = TRUE, ...) {
  if (missing(width) || missing(height)) {
    stop("ggsave_pub() requires explicit width and height. Use dim_*() helpers if unsure.",
         call. = FALSE)
  }
  # Auto-wrap over-width title/subtitle/caption (ggplot does NOT wrap these:
  # an over-width string runs straight off the PNG edge and clips). chars/line ~
  # width(in) * factor (8.5 title / 11 subtitle / 12 caption; conservative). Respects
  # existing manual "\n". Disable with wrap_labs = FALSE.
  #
  # PATCHWORK-AWARE: a patchwork inherits "ggplot" but stores its
  # plot_annotation() text in $patches$annotation and its panels in $patches$plots[[i]]
  # (the LAST panel lives in the top-level $labels). The old code only touched the
  # top-level $labels — i.e. the last panel at full width — so plot_annotation titles
  # and every other panel's subtitle silently clipped off the page. We now wrap the
  # annotation at full width and each panel at an estimated per-panel width.
  .wrap1 <- function(x, n) {
    if (is.null(x) || !is.character(x) || length(x) != 1 || !nzchar(x)) return(x)
    segs <- strsplit(x, "\n", fixed = TRUE)[[1]]
    paste(vapply(segs, function(s) paste(strwrap(s, width = max(1, n)), collapse = "\n"),
                 character(1)), collapse = "\n")
  }
  # estimate columns to size per-panel wrap width. layout$ncol is set only when the
  # caller passes plot_layout(ncol=); for auto-layout patchwork approximates a square,
  # so ceiling(sqrt(n_panels)) is a good guess. Biased to OVER-wrap (safe: a subtitle
  # that wraps a line early is ugly; one that runs off the page is the bug we're killing).
  .ncol_est <- function(p) {
    nc <- tryCatch(p$patches$layout$ncol, error = function(e) NULL)
    np <- length(p$patches$plots) + 1L
    if (is.null(nc) || !is.numeric(nc) || nc < 1) nc <- ceiling(sqrt(np))
    max(1L, as.integer(nc))
  }
  if (wrap_labs && inherits(plot, "ggplot")) {
    if (inherits(plot, "patchwork")) {
      a <- plot$patches$annotation                       # plot_annotation: full figure width
      if (!is.null(a$title))    plot$patches$annotation$title    <- .wrap1(a$title,    floor(width * 8.5))
      if (!is.null(a$subtitle)) plot$patches$annotation$subtitle <- .wrap1(a$subtitle, floor(width * 11))
      if (!is.null(a$caption))  plot$patches$annotation$caption  <- .wrap1(a$caption,  floor(width * 12))
      wpan <- width / .ncol_est(plot)                    # per-panel width
      Lb <- plot$labels                                  # the last panel
      if (!is.null(Lb$title))    plot$labels$title    <- .wrap1(Lb$title,    floor(wpan * 8.5))
      if (!is.null(Lb$subtitle)) plot$labels$subtitle <- .wrap1(Lb$subtitle, floor(wpan * 11))
      if (!is.null(Lb$caption))  plot$labels$caption  <- .wrap1(Lb$caption,  floor(wpan * 12))
      for (i in seq_along(plot$patches$plots)) {         # the other panels
        pl <- plot$patches$plots[[i]]
        if (!inherits(pl, "ggplot")) next
        Lp <- pl$labels
        if (!is.null(Lp$title))    plot$patches$plots[[i]]$labels$title    <- .wrap1(Lp$title,    floor(wpan * 8.5))
        if (!is.null(Lp$subtitle)) plot$patches$plots[[i]]$labels$subtitle <- .wrap1(Lp$subtitle, floor(wpan * 11))
        if (!is.null(Lp$caption))  plot$patches$plots[[i]]$labels$caption  <- .wrap1(Lp$caption,  floor(wpan * 12))
      }
    } else {
      L <- plot$labels                                   # single ggplot: full width
      if (!is.null(L$title))    plot$labels$title    <- .wrap1(L$title,    floor(width * 8.5))
      if (!is.null(L$subtitle)) plot$labels$subtitle <- .wrap1(L$subtitle, floor(width * 11))
      if (!is.null(L$caption))  plot$labels$caption  <- .wrap1(L$caption,  floor(width * 12))
    }
    plot <- plot + ggplot2::theme(plot.title.position = "plot",
                                  plot.caption.position = "plot")
  }
  # Crude post-wrap overflow check — turns a SILENT clip into a LOUD warning. Same
  # char-budget heuristic as the wrap; flags any line still over budget (an unbreakable
  # long token, a label the wrap couldn't reach, or a layout the per-panel estimate
  # under-sized). Disable with check_overflow = FALSE.
  if (check_overflow && inherits(plot, "ggplot")) {
    .scan <- function(L, w, ctx) {
      if (is.null(L)) return(character(0))
      one <- function(s, fac, what) {
        if (is.null(s) || !is.character(s) || !nzchar(paste(s, collapse = ""))) return(NULL)
        lines <- unlist(strsplit(paste(s, collapse = "\n"), "\n", fixed = TRUE))
        bud <- floor(w * fac); bad <- lines[nchar(lines) > bud]
        if (length(bad)) sprintf("  [%s %s] %d>%d chars: \"%s\"",
                                 ctx, what, nchar(bad), bud, substr(bad, 1, 48)) else NULL
      }
      c(one(L$title, 8.5, "title"), one(L$subtitle, 11, "subtitle"), one(L$caption, 12, "caption"))
    }
    rep <- character(0)
    if (inherits(plot, "patchwork")) {
      rep <- c(rep, .scan(plot$patches$annotation, width, "annotation"))
      wpan <- width / .ncol_est(plot)
      rep <- c(rep, .scan(plot$labels, wpan, "panel"))
      for (i in seq_along(plot$patches$plots))
        rep <- c(rep, .scan(plot$patches$plots[[i]]$labels, wpan, paste0("panel", i)))
    } else {
      rep <- c(rep, .scan(plot$labels, width, "plot"))
    }
    if (length(rep))
      warning("ggsave_pub(): title/subtitle/caption likely overflows the figure edge ",
              "and will clip off the PNG — shorten or hand-wrap:\n",
              paste(rep, collapse = "\n"), call. = FALSE)
  }
  if (dpi < min_dpi) {
    message("ggsave_pub(): dpi = ", dpi, " < ", min_dpi,
            ", raising to ", min_dpi, ".")
    dpi <- min_dpi
  }
  if (!is.null(max_px)) {
    max_dim <- max(width, height)
    if (max_dim * dpi > max_px) {
      target_dpi <- max(min_dpi, floor(max_px / max_dim))
      message("ggsave_pub(): capping dpi at ", target_dpi,
              " so max pixel dim stays ≤ ", max_px, ".")
      dpi <- target_dpi
    }
  }
  # PNG via ragg (agg_png) so the system Arial is resolved by family name.
  png_device <- if (grepl("\\.png$", filename, ignore.case = TRUE) &&
                    requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else NULL
  # A .pdf filename must go to cairo_pdf too. The default pdf() device
  # does not know Arial; under R 4.6 it stops drawing at the first text with only the
  # warning "Killing locked device" and leaves a PDF with no data panels. A later explicit .pdf call also
  # overwrote the good companion PDF of the .png call.
  if (grepl("\\.pdf$", filename, ignore.case = TRUE) && capabilities("cairo"))
    png_device <- cairo_pdf
  ggsave(filename, plot = plot, width = width, height = height,
         dpi = dpi, bg = bg, limitsize = limitsize, device = png_device, ...)
  # Companion PDF — vector graphics survive any zoom. cairo_pdf reads system
  # fonts and EMBEDS them, so the .pdf carries true Arial (the base pdf() device
  # only knows the 14 PostScript fonts and would substitute Helvetica).
  if (also_pdf && grepl("\\.png$", filename, ignore.case = TRUE)) {
    pdf_file <- sub("\\.png$", ".pdf", filename, ignore.case = TRUE)
    pdf_device <- if (capabilities("cairo")) cairo_pdf else NULL
    suppressMessages(ggsave(pdf_file, plot = plot,
                            width = width, height = height,
                            bg = bg, limitsize = limitsize, device = pdf_device))
  }
  invisible(filename)
}

# ─── Defensive label helpers (set seed, cap overlaps, sensible padding) ─────
geom_text_safe <- function(...,
                           max.overlaps = 12,
                           box.padding  = 0.5,
                           point.padding = 0.3,
                           segment.color = "grey50",
                           seed = 42) {
  geom_text_repel(..., max.overlaps = max.overlaps,
                  box.padding = box.padding,
                  point.padding = point.padding,
                  segment.color = segment.color, seed = seed)
}
