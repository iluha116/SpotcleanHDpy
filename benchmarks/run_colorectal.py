"""Reproduce the colorectal R/Python comparison."""

import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import scipy.io
import os
import matplotlib.pyplot as plt

import spotcleanhd

os.makedirs("plots/paper_reproductions", exist_ok=True)
os.makedirs("results", exist_ok=True)

def load_exported_data(data_dir):
    # Load raw
    raw_mat = scipy.io.mmread(f"{data_dir}/raw_matrix.mtx").tocsr()
    raw_genes = pd.read_csv(f"{data_dir}/raw_genes.tsv", header=None)[0].values
    raw_bcs = pd.read_csv(f"{data_dir}/raw_barcodes.tsv", header=None)[0].values
    
    if raw_mat.shape == (len(raw_genes), len(raw_bcs)):
        raw_mat = raw_mat.T.tocsr()
        
    raw_adata = ad.AnnData(X=raw_mat)
    raw_adata.var_names = raw_genes
    raw_adata.obs_names = raw_bcs
    
    # Load spatial
    meta = pd.read_csv(f"{data_dir}/tissue_positions.csv")
    meta.set_index("barcode", inplace=True)
    raw_adata.obs = raw_adata.obs.join(meta, how="left")
    raw_adata.obs['in_tissue'] = raw_adata.obs['tissue'].fillna(0).astype(int)
    raw_adata.obsm['spatial'] = raw_adata.obs[['col', 'row']].values.astype(float)
    
    # Load R decont
    r_mat = scipy.io.mmread(f"{data_dir}/r_decont_matrix.mtx").tocsr()
    r_genes = pd.read_csv(f"{data_dir}/r_decont_genes.tsv", header=None)[0].values
    r_bcs = pd.read_csv(f"{data_dir}/r_decont_barcodes.tsv", header=None)[0].values
    
    # Reverse make.names for R genes
    import re
    r_to_orig = {re.sub(r"[^a-zA-Z0-9._]", ".", orig): orig for orig in raw_adata.var_names}
    r_genes = [r_to_orig.get(g, g) for g in r_genes]
    
    if r_mat.shape == (len(r_genes), len(r_bcs)):
        r_mat = r_mat.T.tocsr()
        
    r_adata = ad.AnnData(X=r_mat)
    r_adata.var_names = pd.Index(r_genes)
    r_adata.obs_names = pd.Index(r_bcs)
    
    r_adata.obs = r_adata.obs.join(meta, how="left")
    r_adata.obsm['spatial'] = r_adata.obs[['col', 'row']].values.astype(float)
    
    return raw_adata, r_adata

def run_spotcleanhd(raw_adata, h5ad_out):
    if os.path.exists(h5ad_out):
        print(f"Loading cached SpotCleanHD results from {h5ad_out}")
        return sc.read_h5ad(h5ad_out)

    legacy_h5ad = h5ad_out.replace("_SpotCleanHD_", "_PythonOpus_")
    if os.path.exists(legacy_h5ad):
        print(f"Loading legacy cached SpotCleanHD results from {legacy_h5ad}")
        return sc.read_h5ad(legacy_h5ad)
        
    print("Running SpotCleanHD...")
    config = spotcleanhd.SpotCleanConfig(
        candidate_radii=(5, 10, 15, 20, 25, 30),
        max_iter=50,
        tol=1.0,
        mean_expr_cutoff=0.1,
        min_genes=200,
        gene_chunk_size=5000,
        verbose=True
    )
    model = spotcleanhd.SpotCleanHD(config)
    
    spotcleanhd_adata = model.fit_transform(raw_adata)
    spotcleanhd_adata.write(h5ad_out)
    return spotcleanhd_adata

def plot_colorectal(raw_adata, r_adata, spotcleanhd_adata):
    print("Plotting colorectal markers...")
    
    # Align barcodes
    common_bcs = sorted(
        set(raw_adata.obs_names)
        & set(r_adata.obs_names)
        & set(spotcleanhd_adata.obs_names)
    )
    raw = raw_adata[common_bcs].copy()
    r = r_adata[common_bcs].copy()
    spotcleanhd_result = spotcleanhd_adata[common_bcs].copy()
    
    # Markers from paper Fig 7
    markers = ["IGHG4", "IGHG3", "IGHG1"]
    
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list("custom_bgy", ["blue", "green", "yellow"])
    cmap.set_under("lightgray")
    
    for ad_obj in [raw, r, spotcleanhd_result]:
        sc.pp.log1p(ad_obj)
        # Rotate 180 degrees from previous configuration -> [row, col]
        orig_sp = ad_obj.obsm["spatial"]
        ad_obj.obsm["spatial"] = np.column_stack([orig_sp[:, 1], orig_sp[:, 0]])

    panels = [
        ("Raw", raw),
        ("R SpotClean", r),
        ("SpotCleanHD", spotcleanhd_result),
    ]
    
    for marker in markers:
        if marker not in raw.var_names:
            print(f"Marker {marker} not found!")
            continue
            
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Get consistent color limits
        all_vals = []
        for label, ad_obj in panels:
            if marker in ad_obj.var_names:
                v = ad_obj[:, marker].X
                if hasattr(v, "toarray"): v = v.toarray()
                all_vals.append(v.ravel())
                
        if all_vals:
            combined = np.concatenate(all_vals)
            vmin = np.log1p(1)
            vmax = float(np.percentile(combined[combined > 0], 99)) if np.any(combined > 0) else np.log1p(1)
            # Ensure vmax is at least vmin
            vmax = max(vmin + 1e-6, vmax)
        else:
            vmin, vmax = np.log1p(1), np.log1p(1) + 1e-6
            
        for ax, (label, ad_obj) in zip(axes, panels):
            if marker in ad_obj.var_names:
                sc.pl.embedding(
                    ad_obj,
                    basis="spatial",
                    color=marker,
                    ax=ax,
                    show=False,
                    title=f"{label}\n{marker}",
                    vmin=vmin,
                    vmax=vmax,
                    size=400,
                    color_map=cmap,
                )
            else:
                ax.set_title(f"{label}\n{marker}\n(Not found)")
                
        fig.suptitle(f"Colorectal Cancer — {marker}", fontsize=16, fontweight="bold", y=1.05)
        plt.tight_layout()
        plt.savefig(f"plots/paper_reproductions/colorectal_{marker}_comparison.png", dpi=200, bbox_inches="tight")
        plt.close()
        print(f"Saved plot for {marker}")

if __name__ == "__main__":
    data_dir = "data/colorectal_cancer_exported"
    raw_adata, r_adata = load_exported_data(data_dir)
    print(f"Loaded raw: {raw_adata.shape}, R: {r_adata.shape}")
    
    h5ad_out = "results/colorectal_SpotCleanHD_clean.h5ad"
    spotcleanhd_adata = run_spotcleanhd(raw_adata, h5ad_out)
    
    plot_colorectal(raw_adata, r_adata, spotcleanhd_adata)
    print("Done!")
