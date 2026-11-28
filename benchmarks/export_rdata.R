# Export an upstream R workspace to interoperable files.
library(SpotClean)
library(Matrix)

args <- commandArgs(trailingOnly = TRUE)
dataset_name <- args[1]
rdata_path <- args[2]
out_dir <- args[3]

dir.create(out_dir, showWarnings = FALSE, recursive = TRUE)

cat("Loading", rdata_path, "\n")
load(rdata_path)

# Extract raw matrix and metadata from slide_obj
cat("Exporting raw data...\n")
raw_mat <- slide_obj@assays@data$raw
writeMM(raw_mat, file.path(out_dir, "raw_matrix.mtx"))
write.table(rownames(raw_mat), file.path(out_dir, "raw_genes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)
write.table(colnames(raw_mat), file.path(out_dir, "raw_barcodes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)

# Extract metadata (spatial coords)
meta <- slide_obj@metadata$slide
write.csv(meta, file.path(out_dir, "tissue_positions.csv"), quote=FALSE, row.names=FALSE)

# Extract decontaminated data (if available)
if(exists("decont_obj")) {
    cat("Exporting R decontaminated data...\n")
    decont_mat <- decont_obj@assays@data$decont
    writeMM(decont_mat, file.path(out_dir, "r_decont_matrix.mtx"))
    write.table(rownames(decont_mat), file.path(out_dir, "r_decont_genes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)
    write.table(colnames(decont_mat), file.path(out_dir, "r_decont_barcodes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)
} else {
    cat("No decont_obj found.\n")
}

cat("Done!\n")
