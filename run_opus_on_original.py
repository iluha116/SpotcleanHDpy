import os
import sys
from pathlib import Path
import anndata as ad
import scanpy as sc
import spatial_clean_opus

def main():
    data_dir = Path("reference/original_spotclean_with_data/human_mouse chimeric data/1_S1_manual")
    input_path = data_dir / "raw_feature_bc_matrix.h5"
    
    # Load raw matrix
    adata = sc.read_10x_h5(input_path)
    
    # Load spatial coordinates
    spatial_dir = data_dir / "spatial"
    import pandas as pd
    import numpy as np
    
    tissue_positions_file = spatial_dir / "tissue_positions_list.csv"
    if not tissue_positions_file.exists():
        tissue_positions_file = spatial_dir / "tissue_positions.csv"
        
    positions = pd.read_csv(tissue_positions_file, header=None if "list" in tissue_positions_file.name else 0)
    
    if "list" in tissue_positions_file.name:
        positions.columns = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres']
        
    positions.set_index('barcode', inplace=True)
    adata.obs = adata.obs.join(positions)
    
    # Fill NA for missing barcodes if any
    adata.obs['in_tissue'] = adata.obs['in_tissue'].fillna(0).astype(int)
    
    # Add spatial coordinates
    adata.obsm['spatial'] = adata.obs[['pxl_row_in_fullres', 'pxl_col_in_fullres']].values
    
    # Use standard config for visium
    config = spatial_clean_opus.SpotCleanConfig(
        candidate_radii=(5, 10, 15, 20, 25, 30),
        max_iter=50,
        tol=1.0,
        mean_expr_cutoff=1.0,
        min_genes=2000,
        gene_chunk_size=5000,
        verbose=True
    )
    
    model = spatial_clean_opus.SpotCleanHD(config)
    print("Running SpotClean on Opus implementation...")
    adata_clean = model.fit_transform(adata)
    
    if "spotclean" in adata_clean.uns:
        print("Opus Parameters:")
        print(adata_clean.uns["spotclean"])
    elif "spotclean_hd_params" in adata_clean.uns:
        print("Opus Parameters:")
        print(adata_clean.uns["spotclean_hd_params"])
    else:
        print("Opus Parameters not found in uns.")
        print(adata_clean.uns.keys())

if __name__ == "__main__":
    main()
