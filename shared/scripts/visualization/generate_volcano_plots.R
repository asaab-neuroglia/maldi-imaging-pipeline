#!/usr/bin/env Rscript
# Generate volcano plots with proper label positioning using ggplot2 + ggrepel
# Called from Python after marker analysis is complete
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
library(png)

# Main function to process all clusters for a section
generate_all_volcano_plots <- function(markers_csv, output_dir, section_name, dataset_name) {
  # Read markers
  markers <- read.csv(markers_csv, stringsAsFactors = FALSE)

  # Get unique clusters
  clusters <- unique(markers$cluster)

  cat(sprintf("Generating volcano plots for %s %s (%d clusters)...\n",
              dataset_name, section_name, length(clusters)))

  # Generate plot for each cluster
  for (cluster_id in clusters) {
    # Create volcano plot
    volcano_plot <- create_volcano_plot(markers, cluster_id, sprintf("%s %s", dataset_name, section_name))

    # Save
    output_file <- file.path(output_dir, sprintf("%s_cluster%d_volcano_R.png", section_name, cluster_id))
    ggsave(
      output_file,
      plot = volcano_plot,
      width = 10,
      height = 8,
      dpi = 300,
      bg = "white"
    )
  }

  cat(sprintf("  Created %d volcano plots\n", length(clusters)))
}

# Parse command line arguments
args <- commandArgs(trailingOnly = TRUE)

if (length(args) < 4) {
  cat("Usage: Rscript generate_volcano_plots.R <markers_csv> <output_dir> <section_name> <dataset_name>\n")
  quit(status = 1)
}

markers_csv <- args[1]
output_dir <- args[2]
section_name <- args[3]
dataset_name <- args[4]

# Run
generate_all_volcano_plots(markers_csv, output_dir, section_name, dataset_name)
