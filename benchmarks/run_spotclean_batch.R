# Batch wrapper for the maintained R implementation.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 4) {
  stop(paste(
    "Usage: Rscript run_spotclean_batch.R",
    "<data_dir> <out_prefix> <max_iter> <tolerance>"
  ))
}
data_dir <- args[1]
out_prefix <- args[2]
max_iter <- as.integer(args[3])
tolerance <- as.numeric(args[4])

library(SpotClean)
library(Matrix)

# 1. Load data
cat("Reading 10x raw data...\n")
matrix_dir <- file.path(data_dir, "raw_feature_bc_matrix")
h5_file <- file.path(data_dir, "raw_feature_bc_matrix.h5")
if (dir.exists(matrix_dir)) {
  count_mat <- read10xRaw(matrix_dir)
} else if (file.exists(h5_file)) {
  count_mat <- read10xRawH5(h5_file)
} else {
  stop("No raw_feature_bc_matrix directory or raw_feature_bc_matrix.h5 found")
}

legacy_positions <- file.path(data_dir, "spatial", "tissue_positions_list.csv")
current_positions <- file.path(data_dir, "spatial", "tissue_positions.csv")
if (file.exists(legacy_positions)) {
  positions_file <- legacy_positions
} else if (file.exists(current_positions)) {
  positions_file <- current_positions
} else {
  stop("No tissue_positions_list.csv or tissue_positions.csv found")
}
slide_info <- read10xSlide(tissue_csv_file = positions_file)

slide_obj <- createSlide(count_mat, slide_info)

# 2. Run SpotClean
cat("Running SpotClean...\n")
started <- proc.time()[["elapsed"]]
decont_obj <- spotclean(
  slide_obj,
  maxit = max_iter,
  tol = tolerance,
  candidate_radius = c(5, 10, 15, 20, 25, 30),
  verbose = FALSE
)
algorithm_seconds <- proc.time()[["elapsed"]] - started
cat(sprintf("SpotClean model time: %.3f seconds\n", algorithm_seconds))

# 3. Save matrix to MTX format
decont_mat <- SummarizedExperiment::assay(decont_obj, "decont")
cat("Saving results to MTX...\n")
writeMM(decont_mat, paste0(out_prefix, "_matrix.mtx"))
write.table(rownames(decont_mat), paste0(out_prefix, "_genes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)
write.table(colnames(decont_mat), paste0(out_prefix, "_barcodes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)

timing <- data.frame(
  implementation = "Original R SpotClean",
  algorithm_seconds = algorithm_seconds,
  max_iter = max_iter,
  tolerance = tolerance,
  n_genes = nrow(count_mat),
  n_spots = ncol(count_mat)
)
write.csv(timing, paste0(out_prefix, "_timing.csv"), row.names = FALSE)

cat("Saving params...\n")
params_file <- paste0(out_prefix, "_params.txt")
model_metadata <- S4Vectors::metadata(decont_obj)
write(paste("bleed_rate", model_metadata$bleed_rate, sep=","), file=params_file)
write(paste("distal_rate", model_metadata$distal_rate, sep=","), file=params_file, append=TRUE)

cat("Done.\n")
