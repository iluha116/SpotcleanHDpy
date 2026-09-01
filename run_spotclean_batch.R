args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2) {
  stop("Usage: Rscript run_spotclean_batch.R <data_dir> <out_prefix>")
}
data_dir <- args[1]
out_prefix <- args[2]

library(SpotClean)
library(Matrix)

# 1. Load data
cat("Reading 10x raw data...\n")
count_mat <- read10xRaw(file.path(data_dir, "raw_feature_bc_matrix"))
slide_info <- read10xSlide(tissue_csv_file = file.path(data_dir, "spatial", "tissue_positions_list.csv"))

slide_obj <- createSlide(count_mat, slide_info)

# 2. Run SpotClean
cat("Running SpotClean...\n")
decont_obj <- spotclean(slide_obj)

# 3. Save matrix to MTX format
decont_mat <- decont_obj@assays@data$decont
cat("Saving results to MTX...\n")
writeMM(decont_mat, paste0(out_prefix, "_matrix.mtx"))
write.table(rownames(decont_mat), paste0(out_prefix, "_genes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)
write.table(colnames(decont_mat), paste0(out_prefix, "_barcodes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)

cat("Saving params...\n")
params_file <- paste0(out_prefix, "_params.txt")
write(paste("bleed_rate", decont_obj@metadata$bleed_rate, sep=","), file=params_file)
write(paste("distal_rate", decont_obj@metadata$distal_rate, sep=","), file=params_file, append=TRUE)

cat("Done.\n")
