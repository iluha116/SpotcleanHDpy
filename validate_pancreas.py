import os
import anndata as ad
import scanpy as sc
import numpy as np
import matplotlib.pyplot as plt
import spatial_clean_opus
import pandas as pd

def load_and_crop():
    h5_path = "data/visiumHD_FFPE-4.0.1/binned_outputs/square_008um/raw_feature_bc_matrix.h5"
    if not os.path.exists(h5_path):
        raise FileNotFoundError(f"Could not find {h5_path}")

    print(f"Loading data from {h5_path}...")
    adata = sc.read_10x_h5(h5_path)
    adata.var_names_make_unique()
    
    # Extract coordinates from Visium HD binned barcodes: s_008um_{row}_{col}-1
    if 'spatial' not in adata.obsm:
        coords = []
        for bc in adata.obs_names:
            parts = bc.split('_')
            # Extract row and column (parts[2] is row, parts[3] is col-1)
            row = float(parts[2])
            col = float(parts[3].split('-')[0])
            coords.append([col, row])
        adata.obsm['spatial'] = np.array(coords)

    # Add dummy 'in_tissue' if missing. We'll threshold at 10 total counts.
    if 'in_tissue' not in adata.obs:
        total_counts = np.asarray(adata.X.sum(axis=1)).ravel()
        adata.obs['in_tissue'] = (total_counts > 10).astype(int)

    coords = adata.obsm['spatial']
    tissue_mask = adata.obs['in_tissue'].values.astype(bool)
    tissue_coords = coords[tissue_mask]

    if len(tissue_coords) == 0:
        raise ValueError("No tissue spots found (total counts > 10).")

    # Pick a center where there is tissue
    center_x = np.median(tissue_coords[:, 0])
    center_y = np.median(tissue_coords[:, 1])

    # Crop to 150x150 bins
    crop_size = 150
    mask_x = (coords[:, 0] >= center_x - crop_size//2) & (coords[:, 0] <= center_x + crop_size//2)
    mask_y = (coords[:, 1] >= center_y - crop_size//2) & (coords[:, 1] <= center_y + crop_size//2)
    roi_mask = mask_x & mask_y

    adata_roi = adata[roi_mask].copy()
    print(f"Cropped ROI shape: {adata_roi.shape}")
    
    # Pre-filter genes to speed up testing
    sc.pp.filter_genes(adata_roi, min_counts=1)
    return adata_roi

def main():
    adata_roi = load_and_crop()

    target_genes = ['INS', 'GCG', 'SST']
    available_genes = [g for g in target_genes if g in adata_roi.var_names]
    print(f"Target genes in ROI: {available_genes}")
    if not available_genes:
        print("Warning: None of the target endocrine markers are expressed in this ROI.")

    # 2. Execute Pipeline
    print("Running SpotCleanHD...")
    config = spatial_clean_opus.SpotCleanConfig(
        candidate_radii=(5, 10, 15),
        max_iter=10,
        tol=1.0,
        gene_chunk_size=100,
        verbose=True
    )
    model = spatial_clean_opus.SpotCleanHD(config)
    adata_clean = model.fit_transform(adata_roi)

    # Reconstruct proper AnnData attributes for clean object
    tissue_roi_mask = adata_roi.obs['in_tissue'].values.astype(bool)
    adata_clean.obs_names = adata_roi.obs_names[tissue_roi_mask]
    adata_clean.var_names = adata_roi.var_names
    adata_clean.obsm['spatial'] = adata_roi.obsm['spatial'][tissue_roi_mask]
    
    out_dir = "./results"
    os.makedirs(out_dir, exist_ok=True)
    
    # Save the decontaminated object
    adata_clean.write_h5ad(os.path.join(out_dir, "adata_clean_roi.h5ad"))

    # 3. Validation Plots
    print("Generating plots...")
    # Add tissue mask for spatial plotting of raw data (to make it look comparable)
    adata_roi_tissue = adata_roi[tissue_roi_mask].copy()

    for gene in available_genes:
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        
        # We use sc.pl.spatial with spot_size for Visium HD (needs to be adjusted based on coordinate scale)
        sc.pl.spatial(adata_roi_tissue, color=gene, ax=axes[0], show=False, spot_size=1.5, title=f"Raw {gene}")
        sc.pl.spatial(adata_clean, color=gene, ax=axes[1], show=False, spot_size=1.5, title=f"SpotCleanHD {gene}")
        
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"{gene}_comparison.png"), dpi=300)
        plt.close()

    # 4. Diagnostic Plot
    fig, ax = plt.subplots(figsize=(6, 5))
    sc.pl.spatial(adata_clean, color="per_spot_contamination", ax=ax, show=False, spot_size=1.5, title="Contamination Rate")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "contamination_rate.png"), dpi=300)
    plt.close()
    
    print("Done! Check the ./results/ folder for output.")

if __name__ == "__main__":
    main()
