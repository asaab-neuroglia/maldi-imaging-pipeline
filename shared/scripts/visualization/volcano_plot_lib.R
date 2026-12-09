# Shared Volcano Plot Function Library
# Created: 2026-02-04
# Purpose: Eliminate code duplication between standalone and combined volcano scripts
#
# This library is sourced by:
# - generate_volcano_plots.R (standalone volcano plots)
# - generate_combined_mask_volcano.R (combined mask + volcano)

library(ggplot2)
library(ggrepel)
library(dplyr)

#' Create a volcano plot for cluster marker analysis
#'
#' @param markers_df Data frame with columns: cluster, feature, adj_pvalue, avg_log2FC, abs_avg_log2FC
#' @param cluster_id Integer cluster ID to plot
#' @param section_name Optional section name for subtitle (e.g., "dataset_a P5")
#' @param point_size Size of scatter points (default: 2.5)
#' @param point_alpha Alpha transparency of points (default: 0.7)
#' @param label_size Text size for feature labels (default: 3.5)
#' @param box_padding ggrepel box padding (default: 0.6)
#' @param point_padding ggrepel point padding (default: 0.4)
#' @param segment_size ggrepel segment line width (default: 0.5)
#' @param max_overlaps Maximum label overlaps allowed (default: 30)
#' @param force ggrepel force parameter (default: 3)
#' @param force_pull ggrepel force_pull parameter (default: 1)
#' @param title_size Title text size (default: 13)
#' @param base_size Base theme font size (default: 12)
#'
#' @return ggplot object
#'
#' @details
#' Default parameters are optimized for combined mask+volcano plots.
#' For standalone plots, consider reducing sizes slightly if needed.
#' Labels the top 3 upregulated and top 3 downregulated features.
create_volcano_plot <- function(markers_df,
                                cluster_id,
                                section_name = NULL,
                                pvalue_col = "adj_pvalue",
                                point_size = 2.5,
                                point_alpha = 0.7,
                                label_size = 3.5,
                                box_padding = 0.6,
                                point_padding = 0.4,
                                segment_size = 0.5,
                                max_overlaps = 30,
                                force = 3,
                                force_pull = 1,
                                title_size = 13,
                                base_size = 12) {

  # Filter for this cluster and prepare data
  cluster_data <- markers_df %>%
    filter(cluster == cluster_id) %>%
    mutate(
      neg_log10_adjp = -log10(.data[[pvalue_col]]),
      significant = .data[[pvalue_col]] <= 0.05,
      direction = case_when(
        !significant ~ "Not Significant",
        avg_log2FC > 0 ~ "Up",
        avg_log2FC < 0 ~ "Down"
      ),
      # Clean feature names (remove adduct notation)
      label = gsub(" \\[M-H\\]-", "", feature),
      label = gsub(" \\[M\\+Cl\\]-", "", label)
    )

  # Select top features to label (top 3 up + top 3 down by abs_log2FC)
  top_up <- cluster_data %>%
    filter(significant, avg_log2FC > 0) %>%
    arrange(desc(abs_avg_log2FC)) %>%
    head(3)

  top_down <- cluster_data %>%
    filter(significant, avg_log2FC < 0) %>%
    arrange(desc(abs_avg_log2FC)) %>%
    head(3)

  to_label <- bind_rows(top_up, top_down)

  # Build subtitle
  n_markers <- nrow(cluster_data)
  if (is.null(section_name)) {
    subtitle <- sprintf("%d markers", n_markers)
  } else {
    subtitle <- sprintf("%s (%d markers, top 6 labeled)", section_name, n_markers)
  }

  # Create plot
  p <- ggplot(cluster_data, aes(x = avg_log2FC, y = neg_log10_adjp)) +
    # Points colored by direction
    geom_point(aes(color = direction), size = point_size, alpha = point_alpha) +
    # Okabe-Ito palette: colorblind-accessible with strong contrast
    scale_color_manual(
      values = c("Up" = "#D55E00", "Down" = "#0072B2", "Not Significant" = "#999999"),
      name = NULL
    ) +
    # Threshold lines
    geom_hline(yintercept = -log10(0.05), linetype = "dashed", color = "gray40", alpha = 0.5) +
    geom_vline(xintercept = 0, linetype = "solid", color = "black", alpha = 0.3) +
    # Labels with ggrepel (automatic positioning)
    geom_text_repel(
      data = to_label,
      aes(label = label),
      size = label_size,
      fontface = "bold",
      box.padding = box_padding,
      point.padding = point_padding,
      segment.color = "black",
      segment.size = segment_size,
      max.overlaps = max_overlaps,
      min.segment.length = 0,
      force = force,
      force_pull = force_pull
    ) +
    # Expand y-axis to prevent label clipping (25% extra at top)
    scale_y_continuous(expand = expansion(mult = c(0.05, 0.25))) +
    coord_cartesian(clip = "off") +  # Allow drawing outside plot area
    # Theme and labels
    labs(
      title = sprintf("Cluster %d Volcano Plot", cluster_id),
      subtitle = subtitle,
      x = "Average log2 Fold Change",
      y = "-log10(Adjusted P-value)"
    ) +
    theme_classic(base_size = base_size) +
    theme(
      plot.title = element_text(face = "bold", size = title_size),
      plot.subtitle = element_text(size = 10),
      axis.title = element_text(size = 11),
      legend.position = "top",
      legend.text = element_text(size = 9),
      panel.grid.major = element_line(color = "gray95", linewidth = 0.3),
      plot.margin = margin(t = 25, r = 10, b = 10, l = 10, unit = "pt")
    )

  return(p)
}
