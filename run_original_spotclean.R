library(SpotClean)

cat("Reading 10x raw data...\n")
data_dir <- "reference/original_spotclean_with_data/human_mouse chimeric data/1_S1_manual"
count_mat <- read10xRaw(file.path(data_dir, "raw_feature_bc_matrix"))

cat("Creating slide object...\n")
# Spatial positions
slide_info <- read10xSlide(tissue_csv_file = file.path(data_dir, "spatial", "tissue_positions_list.csv"))
slide_obj <- createSlide(count_mat, slide_info)

cat("Running spotclean...\n")
decont_obj <- spotclean(slide_obj, maxit=50, tol=1.0)

cat("ARC Score:\n")
print(arcScore(slide_obj))

cat("SpotClean Parameters:\n")
cat(sprintf("Bleed rate: %f\n", decont_obj@metadata$bleed_rate))
cat(sprintf("Distal rate: %f\n", decont_obj@metadata$distal_rate))
cat(sprintf("Radius: %f\n", decont_obj@metadata$radius))
