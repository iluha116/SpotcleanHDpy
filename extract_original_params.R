load('reference/original_spotclean_with_data/preprocess/1_S1_manual/1_S1_manual.RData')

cat("Original SpotClean Parameters:\n")
# Look for spotclean object parameters inside analysis_out or if there is a spotclean object
# In the previous output `ls()` we saw `analysis_out`. `analysis_out` was a list of 6 containing S_obj, etc.
# Wait, let's see if there is another .RData file that contains the actual SpotClean object.
# The README says: "- RData files for reproducing the analyses of chimeric data"
# which might be in the root of that folder or something.
# For now, let's just print anything related to ARCScore or contamination rate from `analysis_out`.
if (!is.null(analysis_out$S_obj)) {
    meta <- analysis_out$S_obj@meta.data
    if ("spotclean_contamination_rate" %in% colnames(meta)) {
        cat("Mean contamination rate: ", mean(meta$spotclean_contamination_rate, na.rm=TRUE), "\n")
    }
}
