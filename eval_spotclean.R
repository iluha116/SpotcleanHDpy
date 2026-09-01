source("run_original_spotclean.R")
decont_mat <- decont_obj@assays@data$decont

species_df <- read.csv('reference/original_spotclean_with_data/human_mouse chimeric data/1_S1_manual/species.csv')
rownames(species_df) <- species_df$Barcode
valid_bcs <- intersect(colnames(decont_mat), species_df$Barcode)

human_bcs <- valid_bcs[species_df[valid_bcs, 'species'] == 'human']
mouse_bcs <- valid_bcs[species_df[valid_bcs, 'species'] == 'mouse']

human_genes <- grep('^GRCh38_', rownames(decont_mat), value=TRUE)
mouse_genes <- grep('^mm10_', rownames(decont_mat), value=TRUE)

human_in_mouse <- sum(decont_mat[human_genes, mouse_bcs])
mouse_in_human <- sum(decont_mat[mouse_genes, human_bcs])
total_umis <- sum(decont_mat[, valid_bcs])

lpss <- (human_in_mouse + mouse_in_human) / total_umis
cat(sprintf('R SpotClean LPSS: %f\n', lpss))
