# Export an upstream R workspace to Matrix Market files.
args <- commandArgs(trailingOnly = TRUE)
rdata_path <- args[1]
out_prefix <- args[2]

library(SpotClean)
library(Matrix)
library(SummarizedExperiment)

# Load RData
env <- new.env()
load(rdata_path, envir=env)

# Find decont_obj
if ("decont_obj" %in% ls(envir=env)) {
    decont_obj <- env$decont_obj
} else {
    stop("No decont_obj found")
}

# Assays
print(names(assays(decont_obj)))
if (length(assays(decont_obj)) >= 2) {
    raw_mat <- assays(decont_obj)[[1]]
    decont_mat <- assays(decont_obj)[[2]]
} else if ("count" %in% names(assays(decont_obj))) {
    raw_mat <- assay(decont_obj, "count")
    decont_mat <- assay(decont_obj, "decont")
} else {
    raw_mat <- assays(decont_obj)[[1]]
    decont_mat <- assays(decont_obj)[[1]]
}

# Spatial coordinates
slide_info <- decont_obj@metadata$slide
write.csv(slide_info, paste0(out_prefix, "_spatial.csv"), row.names=FALSE)

# Write raw
writeMM(raw_mat, paste0(out_prefix, "_raw_matrix.mtx"))
write.table(rownames(raw_mat), paste0(out_prefix, "_raw_genes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)
write.table(colnames(raw_mat), paste0(out_prefix, "_raw_barcodes.tsv"), sep="\t", quote=FALSE, row.names=FALSE, col.names=FALSE)

# Write decont
writeMM(decont_mat, paste0(out_prefix, "_decont_matrix.mtx"))
