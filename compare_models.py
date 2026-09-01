import os
import sys
import subprocess
from pathlib import Path
import anndata as ad
import scanpy as sc
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy.io

import spatial_clean_opus_reviewed
import validate_spotcleanpy_results


def load_r_results(prefix, original_adata):
    mtx_path = f"{prefix}_matrix.mtx"
    genes_path = f"{prefix}_genes.tsv"
    bcs_path = f"{prefix}_barcodes.tsv"
    
    if not os.path.exists(mtx_path):
        return None
        
    mat = scipy.io.mmread(mtx_path).tocsr()
    genes_r = pd.read_csv(genes_path, header=None)[0].values
    bcs = pd.read_csv(bcs_path, header=None)[0].values
    
    # R's make.names() converts dashes and other special chars to dots.
    # Build a mapping from R-mangled names back to the original gene names.
    # For each original gene name, compute what R would call it, then map back.
    orig_names = np.array(original_adata.var_names)
    r_mangled_to_orig = {}
    for orig in orig_names:
        # Replicate R's make.names: replace non-alphanumeric/dot/underscore with dot
        import re
        r_name = re.sub(r'[^a-zA-Z0-9._]', '.', orig)
        r_mangled_to_orig[r_name] = orig
    
    # Map R gene names back to original names
    genes_mapped = []
    for g in genes_r:
        if g in r_mangled_to_orig:
            genes_mapped.append(r_mangled_to_orig[g])
        else:
            genes_mapped.append(g)  # keep as-is if no mapping found
    genes_mapped = np.array(genes_mapped)
    
    n_mapped = sum(g in set(orig_names) for g in genes_mapped)
    n_total = len(genes_mapped)
    print(f"R gene name mapping: {n_mapped}/{n_total} genes mapped back to original names.")
    
    if mat.shape == (len(genes_r), len(bcs)):
        mat = mat.T.tocsr()
        
    adata = ad.AnnData(X=mat)
    adata.var_names = pd.Index(genes_mapped)
    adata.obs_names = pd.Index(bcs)
    
    # Re-align to original_adata barcodes
    common_bcs = adata.obs_names.intersection(original_adata.obs_names)
    adata = adata[common_bcs, :].copy()
    
    # For genes not decontaminated by R SpotClean, use the RAW expression
    # (not zeros) — SpotClean didn't touch those genes so they should
    # retain their original counts.
    import scipy.sparse as sp
    r_gene_set = set(adata.var_names)
    missing_genes = [g for g in original_adata.var_names if g not in r_gene_set]
    if missing_genes:
        print(f"Filling {len(missing_genes)} non-decontaminated genes with raw expression.")
        raw_subset = original_adata[common_bcs, :][:, missing_genes].X
        if not sp.issparse(raw_subset):
            raw_subset = sp.csr_matrix(raw_subset)
        combined_mat = sp.hstack([adata.X, raw_subset]).tocsr()
        combined_names = list(adata.var_names) + missing_genes
        adata = ad.AnnData(
            X=combined_mat, obs=adata.obs,
            var=pd.DataFrame(index=combined_names),
        )
    
    return adata


def main():
    base_dir = Path("reference/original_spotclean_with_data/human_mouse chimeric data")
    datasets = ["1_S1_manual", "2_S2_manual", "3_S3_manual"]
    
    os.makedirs("results", exist_ok=True)
    os.makedirs("plots", exist_ok=True)

    all_results = []
    
    for dataset in datasets:
        print(f"\n{'='*50}\nProcessing dataset: {dataset}\n{'='*50}", flush=True)
        data_dir = base_dir / dataset
        input_path = data_dir / "raw_feature_bc_matrix.h5"
        
        if not input_path.exists():
            print(f"File not found: {input_path}")
            continue
            
        print("Loading data...", flush=True)
        adata = sc.read_10x_h5(input_path)
        adata.var_names_make_unique()

        spatial_dir = data_dir / "spatial"
        tissue_positions_file = spatial_dir / "tissue_positions_list.csv"
        if not tissue_positions_file.exists():
            tissue_positions_file = spatial_dir / "tissue_positions.csv"

        positions = pd.read_csv(tissue_positions_file, header=None if "list" in tissue_positions_file.name else 0)
        if "list" in tissue_positions_file.name:
            positions.columns = ['barcode', 'in_tissue', 'array_row', 'array_col', 'pxl_row_in_fullres', 'pxl_col_in_fullres']
        positions.set_index('barcode', inplace=True)
        
        adata.obs = adata.obs.join(positions)
        adata.obs['in_tissue'] = adata.obs['in_tissue'].fillna(0).astype(int)
        adata.obsm['spatial'] = adata.obs[['pxl_row_in_fullres', 'pxl_col_in_fullres']].values

        # Load Species mapping
        species_file = data_dir / "species.csv"
        species_info = {}
        if species_file.exists():
            species_df = pd.read_csv(species_file)
            species_info = dict(zip(species_df['Barcode'], species_df['species']))
            
        # 1. Raw Data Metrics
        raw_lpss = validate_spotcleanpy_results.evaluate_lpss(adata, species_info, "Raw Data")
        raw_logfc = validate_spotcleanpy_results.evaluate_de_logfc(adata, species_info, "Raw Data")
        raw_ari = validate_spotcleanpy_results.evaluate_ari(adata, species_info, "Raw Data")
        raw_mse = validate_spotcleanpy_results.evaluate_mse(adata, species_info, "Raw Data")
        
        all_results.append({
            "Dataset": dataset,
            "Model": "Raw Data",
            "LPSS": raw_lpss["LPSS"],
            "MeanAbsLogFC": raw_logfc["Mean_Abs_LogFC"],
            "ARI": raw_ari["ARI"],
            "MSE": raw_mse["MSE"]
        })
        
        # 2. Run Original R SpotClean
        r_prefix = f"results/{dataset}_R"
        r_h5ad = f"results/{dataset}_R_clean.h5ad"
        
        if not os.path.exists(f"{r_prefix}_matrix.mtx"):
            print("Running Original R SpotClean (this may take a while)...", flush=True)
            subprocess.run(["Rscript", "run_spotclean_batch.R", str(data_dir), r_prefix], check=True)
            
        print("Loading Original R SpotClean results...", flush=True)
        r_adata = load_r_results(r_prefix, adata)
        if r_adata is not None:
            r_adata.write(r_h5ad)
            r_lpss = validate_spotcleanpy_results.evaluate_lpss(r_adata, species_info, "R SpotClean")
            r_logfc = validate_spotcleanpy_results.evaluate_de_logfc(r_adata, species_info, "R SpotClean")
            r_ari = validate_spotcleanpy_results.evaluate_ari(r_adata, species_info, "R SpotClean")
            r_mse = validate_spotcleanpy_results.evaluate_mse(r_adata, species_info, "R SpotClean")
            
            all_results.append({
                "Dataset": dataset,
                "Model": "Original R SpotClean",
                "LPSS": r_lpss["LPSS"],
                "MeanAbsLogFC": r_logfc["Mean_Abs_LogFC"],
                "ARI": r_ari["ARI"],
                "MSE": r_mse["MSE"]
            })
            print(f"R SpotClean on {dataset}: LPSS={r_lpss['LPSS']:.4f}", flush=True)

        # 3. Run Python Opus SpotClean (Original config)
        py_h5ad = f"results/{dataset}_PythonOpus_clean.h5ad"
        print("Running Python Opus SpotClean...", flush=True)
        
        config = spatial_clean_opus_reviewed.SpotCleanConfig(
            candidate_radii=(5, 10, 15, 20, 25, 30),
            max_iter=50,
            tol=1.0, # Using default
            mean_expr_cutoff=0.1,
            min_genes=2000,
            gene_chunk_size=5000,
            verbose=False
        )
        model = spatial_clean_opus_reviewed.SpotCleanHD(config)
        
        if os.path.exists(py_h5ad):
            py_adata = sc.read_h5ad(py_h5ad)
        else:
            py_adata = model.fit_transform(adata.copy())
            py_adata.write(py_h5ad)
            
        py_lpss = validate_spotcleanpy_results.evaluate_lpss(py_adata, species_info, "Python Opus SpotClean")
        py_logfc = validate_spotcleanpy_results.evaluate_de_logfc(py_adata, species_info, "Python Opus SpotClean")
        py_ari = validate_spotcleanpy_results.evaluate_ari(py_adata, species_info, "Python Opus SpotClean")
        py_mse = validate_spotcleanpy_results.evaluate_mse(py_adata, species_info, "Python Opus SpotClean")
        
        all_results.append({
            "Dataset": dataset,
            "Model": "Python Opus SpotClean",
            "LPSS": py_lpss["LPSS"],
            "MeanAbsLogFC": py_logfc["Mean_Abs_LogFC"],
            "ARI": py_ari["ARI"],
            "MSE": py_mse["MSE"]
        })
        print(f"Python Opus on {dataset}: LPSS={py_lpss['LPSS']:.4f}", flush=True)

    # 4. Compile Results & Plot
    df = pd.DataFrame(all_results)
    print("\n=== Final Comparison Across All Datasets ===", flush=True)
    print(df.to_string(index=False), flush=True)
    df.to_csv("results/all_datasets_comparison.csv", index=False)
    
    # Plotting
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    metrics = [
        ('LPSS', 'Cross-Species Contamination (LPSS)\nLower is better', axes[0, 0]),
        ('MeanAbsLogFC', 'Mean Absolute Log Fold-Change\nHigher is better', axes[0, 1]),
        ('ARI', 'Adjusted Rand Index (Clustering)\nHigher is better', axes[1, 0]),
        ('MSE', 'Mean Squared Error (Cross-Species)\nLower is better', axes[1, 1])
    ]
    
    for metric, title, ax in metrics:
        if metric in df.columns and not df[metric].isna().all():
            sns.barplot(data=df, x='Dataset', y=metric, hue='Model', ax=ax, palette="viridis")
            ax.set_title(title)
            ax.set_ylabel(metric)
            ax.tick_params(axis='x', rotation=45)
            # Only put legend on the first plot
            if ax != axes[0, 0]:
                ax.get_legend().remove()
                
    plt.tight_layout()
    plot_path = "plots/cross_dataset_comparison.png"
    plt.savefig(plot_path, dpi=300)
    print(f"\nSaved comparison plot to {plot_path}", flush=True)

if __name__ == "__main__":
    main()
