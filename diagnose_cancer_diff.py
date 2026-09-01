"""Quick diagnostic: are R and Opus results actually different on the cancer datasets?"""
import scanpy as sc
import anndata as ad
import pandas as pd
import numpy as np
import scipy.io
import scipy.sparse as sp
import os, re

def load_exported_data(data_dir):
    """Same loader as run_pancreatic.py"""
    raw_mat = scipy.io.mmread(f"{data_dir}/raw_matrix.mtx").tocsr()
    raw_genes = pd.read_csv(f"{data_dir}/raw_genes.tsv", header=None)[0].values
    raw_bcs = pd.read_csv(f"{data_dir}/raw_barcodes.tsv", header=None)[0].values
    if raw_mat.shape == (len(raw_genes), len(raw_bcs)):
        raw_mat = raw_mat.T.tocsr()
    raw_adata = ad.AnnData(X=raw_mat)
    raw_adata.var_names = raw_genes
    raw_adata.obs_names = raw_bcs

    meta = pd.read_csv(f"{data_dir}/tissue_positions.csv")
    meta.set_index("barcode", inplace=True)
    raw_adata.obs = raw_adata.obs.join(meta, how="left")
    raw_adata.obs['in_tissue'] = raw_adata.obs['tissue'].fillna(0).astype(int)

    # R decont
    r_mat = scipy.io.mmread(f"{data_dir}/r_decont_matrix.mtx").tocsr()
    r_genes = pd.read_csv(f"{data_dir}/r_decont_genes.tsv", header=None)[0].values
    r_bcs = pd.read_csv(f"{data_dir}/r_decont_barcodes.tsv", header=None)[0].values
    r_to_orig = {re.sub(r"[^a-zA-Z0-9._]", ".", orig): orig for orig in raw_adata.var_names}
    r_genes = [r_to_orig.get(g, g) for g in r_genes]
    if r_mat.shape == (len(r_genes), len(r_bcs)):
        r_mat = r_mat.T.tocsr()
    r_adata = ad.AnnData(X=r_mat)
    r_adata.var_names = pd.Index(r_genes)
    r_adata.obs_names = pd.Index(r_bcs)
    return raw_adata, r_adata

def diagnose(name, data_dir, opus_h5ad, markers):
    print(f"\n{'='*60}")
    print(f"DIAGNOSING: {name}")
    print(f"{'='*60}")

    raw_adata, r_adata = load_exported_data(data_dir)
    print(f"Raw shape: {raw_adata.shape}")
    print(f"R decont shape: {r_adata.shape}")

    if not os.path.exists(opus_h5ad):
        print(f"Opus results not found at {opus_h5ad}")
        return
    opus_adata = sc.read_h5ad(opus_h5ad)
    print(f"Opus shape: {opus_adata.shape}")

    # Align barcodes
    common_bcs = sorted(set(raw_adata.obs_names) & set(r_adata.obs_names) & set(opus_adata.obs_names))
    print(f"Common barcodes: {len(common_bcs)}")

    raw = raw_adata[common_bcs].copy()
    r = r_adata[common_bcs].copy()
    opus = opus_adata[common_bcs].copy()

    # Align genes
    common_genes = sorted(set(raw.var_names) & set(r.var_names) & set(opus.var_names))
    print(f"Common genes: {len(common_genes)}")

    raw = raw[:, common_genes].copy()
    r = r[:, common_genes].copy()
    opus = opus[:, common_genes].copy()

    def to_dense(X):
        if sp.issparse(X):
            return X.toarray()
        return np.asarray(X)

    raw_X = to_dense(raw.X)
    r_X = to_dense(r.X)
    opus_X = to_dense(opus.X)

    # 1. Global stats
    print(f"\n--- Global Matrix Stats ---")
    print(f"Raw  total UMIs: {raw_X.sum():.0f}")
    print(f"R    total UMIs: {r_X.sum():.0f}")
    print(f"Opus total UMIs: {opus_X.sum():.0f}")

    # 2. Are R and Opus matrices identical?
    diff_r_opus = np.abs(r_X - opus_X)
    print(f"\n--- R vs Opus difference ---")
    print(f"Max absolute diff: {diff_r_opus.max():.6f}")
    print(f"Mean absolute diff: {diff_r_opus.mean():.6f}")
    print(f"Fraction of entries that differ (>1e-6): {(diff_r_opus > 1e-6).mean():.4%}")
    print(f"Fraction of entries that differ (>0.01): {(diff_r_opus > 0.01).mean():.4%}")
    print(f"Fraction of entries that differ (>1.0):  {(diff_r_opus > 1.0).mean():.4%}")

    # 3. Are R and Raw matrices identical? (sanity check)
    diff_r_raw = np.abs(r_X - raw_X)
    print(f"\n--- R vs Raw difference (sanity check) ---")
    print(f"Max absolute diff: {diff_r_raw.max():.6f}")
    print(f"Mean absolute diff: {diff_r_raw.mean():.6f}")
    print(f"Fraction of entries that differ (>1e-6): {(diff_r_raw > 1e-6).mean():.4%}")

    # 4. Per-marker comparison
    print(f"\n--- Per-Marker Comparison ---")
    for marker in markers:
        if marker not in common_genes:
            print(f"  {marker}: NOT FOUND")
            continue
        gi = list(common_genes).index(marker)
        raw_v = raw_X[:, gi]
        r_v = r_X[:, gi]
        opus_v = opus_X[:, gi]
        
        corr_r_opus = np.corrcoef(r_v, opus_v)[0, 1] if np.std(r_v) > 0 and np.std(opus_v) > 0 else float('nan')
        corr_raw_r = np.corrcoef(raw_v, r_v)[0, 1] if np.std(raw_v) > 0 and np.std(r_v) > 0 else float('nan')
        corr_raw_opus = np.corrcoef(raw_v, opus_v)[0, 1] if np.std(raw_v) > 0 and np.std(opus_v) > 0 else float('nan')
        
        print(f"  {marker}:")
        print(f"    Raw   sum={raw_v.sum():.1f}, mean={raw_v.mean():.3f}, nonzero={np.count_nonzero(raw_v)}")
        print(f"    R     sum={r_v.sum():.1f},  mean={r_v.mean():.3f},  nonzero={np.count_nonzero(r_v)}")
        print(f"    Opus  sum={opus_v.sum():.1f}, mean={opus_v.mean():.3f}, nonzero={np.count_nonzero(opus_v)}")
        print(f"    R-Opus MAD={np.abs(r_v - opus_v).mean():.4f}, max_diff={np.abs(r_v - opus_v).max():.4f}")
        print(f"    Corr(R,Opus)={corr_r_opus:.6f}, Corr(Raw,R)={corr_raw_r:.6f}, Corr(Raw,Opus)={corr_raw_opus:.6f}")

    # 5. Correlation across all genes (per-spot)
    per_spot_corr = [np.corrcoef(r_X[i], opus_X[i])[0,1] for i in range(len(common_bcs)) 
                     if np.std(r_X[i]) > 0 and np.std(opus_X[i]) > 0]
    print(f"\n--- Per-spot correlation (R vs Opus, all genes) ---")
    print(f"  Mean corr: {np.mean(per_spot_corr):.6f}")
    print(f"  Min corr:  {np.min(per_spot_corr):.6f}")
    print(f"  Median:    {np.median(per_spot_corr):.6f}")


if __name__ == "__main__":
    diagnose(
        "Pancreatic Cancer",
        "data/pancreatic_cancer_exported",
        "results/pancreatic_PythonOpus_clean.h5ad",
        ["TM4SF1", "PRSS1"]
    )
    diagnose(
        "Colorectal Cancer",
        "data/colorectal_cancer_exported",
        "results/colorectal_PythonOpus_clean.h5ad",
        ["IGHG4", "IGHG3", "IGHG1"]
    )
