import os
import time
import logging
from pathlib import Path

import anndata as ad
import scanpy as sc
import numpy as np
import spatial_clean_github
import spatial_clean_opus
from preprocessing import load_spatial_data

# Setup basic logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger("SpotCleanHD_Full")


def main():
    model = "github"

    spatial_clean = spatial_clean_github if model == "github" else spatial_clean_opus
    # ref_path = Path("../data/reference/CZ_human_islet_pancreas_reference.h5ad")
    data_dir = Path("data/FFPE-4.0.1/binned_outputs/square_008um")
    # splotclean_dir = f"{data_dir}/spotclean_patches/2026-04-27"
    input_path = data_dir / "raw_feature_bc_matrix.h5"
    output_path = f"results/pancreas_8um_cleaned_strict_config_{model}.h5ad"

    if not os.path.exists(input_path):
        logger.error(f"Input file not found at {input_path}")
        return

    logger.info(f"Loading data from {input_path}...")
    start_time = time.time()

    try:
        # adata = sc.read_h5ad(input_path)
        # adata = sc.read_10x_h5(input_path)
        adata = load_spatial_data(input_path, data_dir=data_dir)
    except Exception as e:
        logger.error(f"Failed to load data: {e}")
        return

    logger.info(f"Loaded AnnData with shape: {adata.shape}")

    # Ensure required fields exist
    if 'spatial' not in adata.obsm:
        logger.error("Spatial coordinates missing from adata.obsm['spatial']")
        return

    if 'in_tissue' not in adata.obs:
        logger.warning("'in_tissue' column missing from adata.obs. Generating from total counts (count > 0).")
        total_counts = np.asarray(adata.X.sum(axis=1)).ravel()
        adata.obs['in_tissue'] = (total_counts > 0).astype(int)

    logger.info("Configuring SpotCleanHD pipeline...")
    # --- Aggressive decontamination settings ---
    # Previous run: only 38 genes passed filter (top 100 fallback),
    # EM stopped at iter 10 with max_diff=1.75 (not converged),
    # radii only (5,10,15). Result: PNLIP still visible in islets.
    #
    # Fixes:
    #   1. mean_expr_cutoff 1.0 → 0.05: include lowly-expressed genes like PNLIP
    #   2. min_genes 100 → 2000: ensure many more genes get full EM decontamination
    #   3. max_iter 10 → 30: let EM converge properly
    #   4. tol 1.0 → 0.1: tighter convergence criterion
    #   5. candidate_radii: full default (5–30) to find true contamination spread
    #   6. gene_chunk_size 500 → 200: smaller chunks since more genes will enter EM

    config = spatial_clean.SpotCleanConfig(
        candidate_radii=(5, 10, 15),
        max_iter=10,
        tol=1.0,
        gene_chunk_size=500,
        verbose=True
    )

    config_visium_hd = spatial_clean.SpotCleanConfig(
        candidate_radii=(5, 10, 15, 20, 25, 30),
        max_iter=30,
        tol=0.1,
        mean_expr_cutoff=0.05,
        min_genes=2000,
        gene_chunk_size=200,
        verbose=True
    )
    visium_config = spatial_clean.SpotCleanConfig(
    candidate_radii=(5, 10, 15, 20, 25, 30),
    max_iter=50,
    tol=1.0,
    mean_expr_cutoff=1.0,
    min_genes=2000,
    gene_chunk_size=5000,
    verbose=True
)
    model = spatial_clean.SpotCleanHD(config_visium_hd)

    logger.info("Running SpotCleanHD fit_transform on full dataset...")
    try:
        adata_clean = model.fit_transform(adata)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        return

    # Spatial clean's output contains only tissue spots
    logger.info(f"Decontamination complete. Output shape: {adata_clean.shape}")

    # Restore missing attributes like spatial coordinates and names for downstream tasks
    tissue_mask = adata.obs['in_tissue'].values.astype(bool)
    adata_clean.obs_names = adata.obs_names[tissue_mask]
    adata_clean.var_names = adata.var_names
    adata_clean.obsm['spatial'] = adata.obsm['spatial'][tissue_mask]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    logger.info(f"Saving decontaminated output to {output_path}...")
    adata_clean.write_h5ad(output_path)

    elapsed = time.time() - start_time
    logger.info(f"Done! Full pipeline completed in {elapsed:.1f} seconds.")


if __name__ == "__main__":
    main()