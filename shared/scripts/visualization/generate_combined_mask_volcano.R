#!/usr/bin/env Rscript
# Generate combined cluster mask + volcano plot figures
# Mask data provided by Python, volcano plot created in R
#
# Modified 2026-02-04: Now sources shared volcano_plot_lib.R to eliminate duplication

# Load shared volcano plot function (works under both Rscript and RStudio)
.script_dir <- tryCatch(
  dirname(sys.frame(1)$ofile),
  error = function(e) {
    dirname(sub("--file=", "", grep("--file=", commandArgs(trailingOnly = FALSE), value = TRUE)))
  }
)
source(file.path(.script_dir, "volcano_plot_lib.R"))

library(gridExtra)
library(grid)
library(png)

# Create mask plot from CSV data
create_mask_plot <- function(mask_csv_path, cluster_id) {
  mask_data <- read.csv(mask_csv_path, stringsAsFactors = FALSE)

  n_pixels <- sum(mask_data$in_cluster)
  total_pixels <- nrow(mask_data)

  # Create binary mask plot (geom_tile for pixel-perfect fill)
  p <- ggplot(mask_data, aes(x = x, y = y, fill = factor(in_cluster))) +
    geom_tile(width = 1.05, height = 1.05) +
    scale_fill_manual(
      values = c("0" = "#E0E0E0", "1" = "#FF0000"),
      guide = "none"
    ) +
    scale_y_reverse() +  # Invert y-axis for image coordinates
    coord_fixed() +  # CRITICAL: maintain aspect ratio
    labs(
      title = sprintf("Cluster %d Mask", cluster_id),
      subtitle = sprintf("%s / %s pixels (%.1f%%)",
                        format(n_pixels, big.mark=","),
                        format(total_pixels, big.mark=","),
                        100 * n_pixels / total_pixels)
    ) +
    theme_void() +
    theme(
      plot.title = element_text(face = "bold", size = 13, hjust = 0.5),
      plot.subtitle = element_text(size = 10, hjust = 0.5),
      plot.margin = margin(t = 10, r = 5, b = 10, l = 5, unit = "pt")
    )

  return(p)
}

# Combine mask and volcano into single figure
create_combined_figure <- function(mask_csv, markers_csv, cluster_id, output_file, section_name, dataset_name) {
  # Read markers
  markers <- read.csv(markers_csv, stringsAsFactors = FALSE)

  # Create plots
  mask_plot <- create_mask_plot(mask_csv, cluster_id)
  volcano_plot <- create_volcano_plot(markers, cluster_id)

  # Combine with proper sizing
  combined <- grid.arrange(
    mask_plot, volcano_plot,
    ncol = 2,
    widths = c(1, 1.2),
    top = textGrob(sprintf("%s %s - Cluster %d", dataset_name, section_name, cluster_id),
                   gp = gpar(fontsize = 15, fontface = "bold"))
  )

  # Save
  ggsave(
    output_file,
    plot = combined,
    width = 16,
    height = 7,
    dpi = 300,
    bg = "white"
  )
}

# Parse command line arguments
args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 6) {
  cat("Usage: Rscript script.R <mask_csv> <markers_csv> <cluster_id> <output_file> <section> <dataset>\n")
  quit(status = 1)
}

mask_csv <- args[1]
markers_csv <- args[2]
cluster_id <- as.integer(args[3])
output_file <- args[4]
section_name <- args[5]
dataset_name <- args[6]

create_combined_figure(mask_csv, markers_csv, cluster_id, output_file, section_name, dataset_name)
