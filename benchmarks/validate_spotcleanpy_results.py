"""Validation metrics used by the R/Python comparison scripts."""

import numpy as np
import pandas as pd
import scanpy as sc
from scipy.spatial import KDTree


def calculate_cross_contamination(adata_before, adata_after, endocrine_adata, config_name):
    """
    Evaluates a SpotClean configuration by measuring the cross-contamination
    ratios of mutually exclusive tissue markers.
    """

    # 1. Define Spatial Masks (Ground Truth)
    # Islet spots defined by your cluster 10 annotation
    islet_spots = endocrine_adata.obs_names

    # Acinar spots defined as the remainder of the tissue
    # (Assuming adata_before has already had empty background spots filtered out)
    acinar_spots = adata_before.obs_names.difference(islet_spots)

    # 2. Define Highly Expressed, Mutually Exclusive Marker Genes
    acinar_markers = ['PNLIP', 'PRSS1', 'AMY2A']
    islet_markers = ['INS', 'GCG', 'SST']

    def get_expression_ratio(adata, genes, numerator_spots, denominator_spots):
        # Filter for genes that actually exist in the matrix
        valid_genes = [g for g in genes if g in adata.var_names]
        if not valid_genes:
            return np.nan

        # Extract expression DataFrames (automatically handles sparse matrices)
        expr_df = sc.get.obs_df(adata, keys=valid_genes)

        # Calculate the mean of the summed marker expression in both regions
        num_mean = expr_df.loc[numerator_spots].sum(axis=1).mean()
        den_mean = expr_df.loc[denominator_spots].sum(axis=1).mean()

        if den_mean == 0:
            return 0.0

        return num_mean / den_mean

    # 3. Metric A: Acinar Contamination IN Islets (Primary Target)
    # We want this ratio to drop significantly after cleaning
    acinar_in_islet_before = get_expression_ratio(
        adata_before, acinar_markers, numerator_spots=islet_spots, denominator_spots=acinar_spots
    )
    acinar_in_islet_after = get_expression_ratio(
        adata_after, acinar_markers, numerator_spots=islet_spots, denominator_spots=acinar_spots
    )

    # 4. Metric B: Islet Contamination IN Acinar Tissue (Secondary Target)
    # We want this ratio to drop, proving we didn't just smear INS everywhere
    islet_in_acinar_before = get_expression_ratio(
        adata_before, islet_markers, numerator_spots=acinar_spots, denominator_spots=islet_spots
    )
    islet_in_acinar_after = get_expression_ratio(
        adata_after, islet_markers, numerator_spots=acinar_spots, denominator_spots=islet_spots
    )

    # 5. Compile Results
    results = {
        'Configuration': config_name,
        'Acinar_in_Islet_Ratio (Before)': acinar_in_islet_before,
        'Acinar_in_Islet_Ratio (After)': acinar_in_islet_after,
        'Acinar_Cleanup_Factor': acinar_in_islet_before / acinar_in_islet_after if acinar_in_islet_after > 0 else np.nan,
        'Islet_in_Acinar_Ratio (Before)': islet_in_acinar_before,
        'Islet_in_Acinar_Ratio (After)': islet_in_acinar_after,
        'Islet_Cleanup_Factor': islet_in_acinar_before / islet_in_acinar_after if islet_in_acinar_after > 0 else np.nan
    }

    return pd.Series(results)

# --- Execution Example ---
# Assuming you have a dictionary or list of your post-SpotClean anndata objects
# spotclean_results = {'Config_1': adata_after_1, 'Config_2': adata_after_2}

# evaluation_metrics = []
# for config_name, adata_after in spotclean_results.items():
#     metrics = calculate_cross_contamination(adata_before, adata_after, endocrine_adata, config_name)
#     evaluation_metrics.append(metrics)
#
# results_df = pd.DataFrame(evaluation_metrics)
# print(results_df)


def gini_fast(x):
    """
    Computes the Gini coefficient for a 1D array of values.
    Returns a value between 0 (perfect uniform distribution)
    and 1 (perfect sparsity/inequality).
    """
    # Ensure numpy array and convert to float64 to avoid overflow
    x = np.asarray(x, dtype=np.float64).flatten()

    # Gini requires positive values
    if np.amin(x) < 0:
        x -= np.amin(x)

    # Sort the array (required for this fast cumulative sum method)
    sorted_x = np.sort(x)
    n = len(x)

    # Calculate cumulative sums
    cumx = np.cumsum(sorted_x, dtype=float)

    # Prevent division by zero if the gene is completely absent
    if cumx[-1] == 0:
        return 0.0

    # The simplified fast Gini formula for equal weights
    return (n + 1 - 2 * np.sum(cumx) / cumx[-1]) / n


def evaluate_sparsity_gini(adata_before, adata_after, config_name, genes_of_interest):
    """
    Evaluates a SpotClean configuration by calculating the Gini coefficient
    for target genes before and after decontamination.
    """
    results = {'Configuration': config_name}

    for gene in genes_of_interest:
        # Check if gene exists in both datasets to avoid KeyError
        if gene in adata_before.var_names and gene in adata_after.var_names:

            # Extract expression vectors (automatically handles sparse matrices)
            expr_before = sc.get.obs_df(adata_before, keys=[gene])[gene].values
            expr_after = sc.get.obs_df(adata_after, keys=[gene])[gene].values

            gini_before = gini_fast(expr_before)
            gini_after = gini_fast(expr_after)

            results[f'{gene}_Gini (Before)'] = gini_before
            results[f'{gene}_Gini (After)'] = gini_after

            # Calculate the delta (positive delta means improved sparsity)
            results[f'{gene}_Sparsity_Gain'] = gini_after - gini_before

        else:
            print(f"Warning: {gene} not found in objects.")

    return pd.Series(results)

# --- Execution Example ---
# Define the strict markers that should be highly concentrated
# target_markers = ['INS', 'GCG', 'PNLIP', 'PRSS1']
#
# evaluation_metrics = []
# for config_name, adata_after in spotclean_results.items():
#     metrics = evaluate_sparsity_gini(adata_before, adata_after, config_name, target_markers)
#     evaluation_metrics.append(metrics)
#
# results_df = pd.DataFrame(evaluation_metrics)
# print(results_df)




def get_empty_background_bins(adata, bottom_percentile=5):
    """
    Helper function to identify 'empty' or stromal bins based on total UMI counts.
    Assumes adata.obs['total_counts'] exists (standard Scanpy QC metric).
    """
    if 'total_counts' not in adata.obs:
        sc.pp.calculate_qc_metrics(adata, inplace=True)

    # Define threshold for the bottom Nth percentile of total counts
    threshold = np.percentile(adata.obs['total_counts'], bottom_percentile)

    # Filter for spots strictly below this threshold
    empty_barcodes = adata.obs[adata.obs['total_counts'] < threshold].index
    return empty_barcodes


def evaluate_empty_bin_residuals(adata_before, adata_after, empty_barcodes, config_name, marker_genes):
    """
    Evaluates a SpotClean configuration by measuring the absolute UMI counts
    of tissue-specific markers in definitively empty or non-cellular bins.
    """
    results = {'Configuration': config_name}

    # Ensure we only use barcodes that exist in both datasets
    valid_barcodes = empty_barcodes.intersection(adata_after.obs_names)
    results['N_Empty_Bins_Evaluated'] = len(valid_barcodes)

    if len(valid_barcodes) == 0:
        print("Warning: No valid empty barcodes found in the provided datasets.")
        return pd.Series(results)

    for gene in marker_genes:
        if gene in adata_before.var_names and gene in adata_after.var_names:

            # Extract expression for the empty bins
            expr_before = sc.get.obs_df(adata_before, keys=[gene]).loc[valid_barcodes, gene]
            expr_after = sc.get.obs_df(adata_after, keys=[gene]).loc[valid_barcodes, gene]

            # Calculate the Mean Residual UMI per bin
            mean_before = expr_before.mean()
            mean_after = expr_after.mean()

            results[f'{gene}_Residual_Mean (Before)'] = mean_before
            results[f'{gene}_Residual_Mean (After)'] = mean_after

            # Calculate Absolute Clearance (Total UMI removed from background)
            results[f'{gene}_Total_UMIs_Removed'] = expr_before.sum() - expr_after.sum()

            # Calculate Clearance Percentage
            if mean_before > 0:
                clearance_pct = ((mean_before - mean_after) / mean_before) * 100
            else:
                clearance_pct = np.nan

            results[f'{gene}_Clearance_%'] = clearance_pct

        else:
            print(f"Warning: {gene} not found in objects.")

    return pd.Series(results)

# --- Execution Example ---
# 1. Define the genes that create the worst ambient blur in your pancreas dataset
# top_ambient_markers = ['INS', 'GCG', 'PNLIP', 'PRSS1']

# 2. Identify the empty bins using the rawest data you have
# empty_spots_mask = get_empty_background_bins(adata_before, bottom_percentile=5)

# 3. Evaluate across configurations
# evaluation_metrics = []
# for config_name, adata_after in spotclean_results.items():
#     metrics = evaluate_empty_bin_residuals(
#         adata_before,
#         adata_after,
#         empty_spots_mask,
#         config_name,
#         top_ambient_markers
#     )
#     evaluation_metrics.append(metrics)
#
# results_df = pd.DataFrame(evaluation_metrics)
# print(results_df)



def evaluate_boundary_sharpness(adata_before, adata_after, endocrine_adata, config_name, marker_genes,
                                search_radius=10.0):
    """
    Evaluates a SpotClean configuration by measuring the expression gradient
    (sharpness) across the exact physical boundaries of Islet and Acinar tissues.

    Parameters:
    - search_radius: Float. The distance to consider spots as adjacent.
      For Visium HD (8µm bins), 10.0 ensures immediate horizontal/vertical
      and some diagonal neighbors are captured.
    """
    results = {'Configuration': config_name}

    # 1. Define the Islet spots mask
    islet_spots = set(endocrine_adata.obs_names)

    # 2. Extract spatial coordinates (assuming standard Scanpy obsm key)
    # Ensure both datasets have the same spatial orientation and barcodes
    coords = adata_before.obsm['spatial']
    barcodes = adata_before.obs_names

    # 3. Build a spatial KDTree to find physically adjacent bins
    tree = KDTree(coords)
    # query_pairs returns a set of index pairs (i, j) within the given radius
    adjacent_pairs = tree.query_pairs(r=search_radius)

    # 4. Identify exact Boundary Edges (one bin is Islet, the adjacent is Acinar)
    boundary_edges_islet = []
    boundary_edges_acinar = []

    for i, j in adjacent_pairs:
        bc_i, bc_j = barcodes[i], barcodes[j]
        in_i = bc_i in islet_spots
        in_j = bc_j in islet_spots

        # If they belong to different tissue types, it's a boundary edge
        if in_i != in_j:
            if in_i:
                boundary_edges_islet.append(bc_i)
                boundary_edges_acinar.append(bc_j)
            else:
                boundary_edges_islet.append(bc_j)
                boundary_edges_acinar.append(bc_i)

    results['N_Boundary_Edges'] = len(boundary_edges_islet)

    if len(boundary_edges_islet) == 0:
        print("Warning: No boundary edges found. Check spatial coordinates or search_radius.")
        return pd.Series(results)

    # 5. Calculate the gradient (drop-off) for each marker gene across the boundary
    for gene in marker_genes:
        if gene in adata_before.var_names and gene in adata_after.var_names:

            # Extract expression data
            expr_before = sc.get.obs_df(adata_before, keys=[gene])[gene]
            expr_after = sc.get.obs_df(adata_after, keys=[gene])[gene]

            # Get paired expression values at the boundaries
            islet_vals_before = expr_before.loc[boundary_edges_islet].values
            acinar_vals_before = expr_before.loc[boundary_edges_acinar].values

            islet_vals_after = expr_after.loc[boundary_edges_islet].values
            acinar_vals_after = expr_after.loc[boundary_edges_acinar].values

            # Calculate the mean absolute gradient (sharpness)
            gradient_before = np.mean(np.abs(islet_vals_before - acinar_vals_before))
            gradient_after = np.mean(np.abs(islet_vals_after - acinar_vals_after))

            results[f'{gene}_Gradient (Before)'] = gradient_before
            results[f'{gene}_Gradient (After)'] = gradient_after

            # Calculate Sharpness Gain
            results[f'{gene}_Sharpness_Gain'] = gradient_after - gradient_before

        else:
            print(f"Warning: {gene} not found in objects.")

    return pd.Series(results)

# --- Execution Example ---
# target_markers = ['INS', 'GCG', 'PNLIP']
#
# evaluation_metrics = []
# for config_name, adata_after in spotclean_results.items():
#     # Using search_radius=10.0 for Visium HD 8-micron bins
#     metrics = evaluate_boundary_sharpness(
#         adata_before,
#         adata_after,
#         endocrine_adata,
#         config_name,
#         target_markers,
#         search_radius=10.0
#     )
#     evaluation_metrics.append(metrics)
#
# results_df = pd.DataFrame(evaluation_metrics)
# print(results_df)

def evaluate_lpss(adata, species_info, config_name, human_prefix="GRCh38_", mouse_prefix="mm10_"):
    """
    Calculates the Lower Bound on the Proportion of Spot-Swapped Reads (LPSS).
    It identifies human UMIs in mouse spots and mouse UMIs in human spots.
    
    species_info: A pandas Series or dictionary mapping barcode -> 'human' or 'mouse'.
    """
    human_genes = [g for g in adata.var_names if g.startswith(human_prefix)]
    mouse_genes = [g for g in adata.var_names if g.startswith(mouse_prefix)]
    
    # Subset to barcodes we have species info for
    valid_barcodes = [bc for bc in adata.obs_names if bc in species_info]
    
    if not valid_barcodes:
        return pd.Series({'Configuration': config_name, 'LPSS': np.nan})
        
    human_spots = [bc for bc in valid_barcodes if species_info[bc] == 'human']
    mouse_spots = [bc for bc in valid_barcodes if species_info[bc] == 'mouse']
    
    # Total UMIs
    total_umis = adata[valid_barcodes, :].X.sum()
    
    # Misclassified UMIs: human genes in mouse spots
    if mouse_spots and human_genes:
        human_in_mouse_umis = adata[mouse_spots, :][:, human_genes].X.sum()
    else:
        human_in_mouse_umis = 0
        
    # Misclassified UMIs: mouse genes in human spots
    if human_spots and mouse_genes:
        mouse_in_human_umis = adata[human_spots, :][:, mouse_genes].X.sum()
    else:
        mouse_in_human_umis = 0
        
    total_misclassified = human_in_mouse_umis + mouse_in_human_umis
    lpss = total_misclassified / total_umis if total_umis > 0 else np.nan
    
    return pd.Series({
        'Configuration': config_name,
        'Total_UMIs': total_umis,
        'Misclassified_UMIs': total_misclassified,
        'LPSS': lpss
    })

def evaluate_de_logfc(adata, group_labels, config_name, test_genes=None):
    """
    Evaluates the mean absolute Log Fold Change (LogFC) of genes between
    two groups. Higher LogFC indicates better separation and cleaner data.
    """
    import numpy as np
    import scanpy as sc
    
    bdata = adata.copy()
    bdata.obs['group'] = bdata.obs_names.map(group_labels)
    # Exclude 'border' spots and NaN
    bdata = bdata[bdata.obs['group'].isin(['human', 'mouse'])].copy()
    
    if len(bdata.obs['group'].unique()) != 2:
        return pd.Series({'Configuration': config_name, 'Mean_Abs_LogFC': np.nan})
        
    group1, group2 = bdata.obs['group'].unique()
    
    # Normalize
    sc.pp.normalize_total(bdata, target_sum=1e4)
    sc.pp.log1p(bdata)
    
    if test_genes is not None:
        valid_genes = [g for g in test_genes if g in bdata.var_names]
        bdata = bdata[:, valid_genes]
        
    mask1 = bdata.obs['group'] == group1
    mask2 = bdata.obs['group'] == group2
    
    mean1 = np.asarray(bdata[mask1].X.mean(axis=0)).ravel()
    mean2 = np.asarray(bdata[mask2].X.mean(axis=0)).ravel()
    
    # Calculate log2 fold change
    logfc = mean1 - mean2
    mean_abs_logfc = np.mean(np.abs(logfc))
    
    return pd.Series({
        'Configuration': config_name,
        'Mean_Abs_LogFC': mean_abs_logfc
    })

def evaluate_ari(adata, species_info, config_name):
    """
    Calculates the Adjusted Rand Index (ARI) by clustering the data and
    comparing it to the ground truth species labels (human vs mouse).
    Higher ARI means the expression profiles cluster better according to species.
    """
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score
    import numpy as np
    
    bdata = adata.copy()
    bdata.obs['species'] = bdata.obs_names.map(species_info)
    bdata = bdata[bdata.obs['species'].isin(['human', 'mouse'])].copy()
    
    if len(bdata) == 0:
        return pd.Series({'Configuration': config_name, 'ARI': np.nan})
        
    sc.pp.normalize_total(bdata, target_sum=1e4)
    sc.pp.log1p(bdata)
    sc.pp.pca(bdata)
    sc.pp.neighbors(bdata, n_neighbors=15, n_pcs=40)
    sc.tl.leiden(bdata, resolution=0.5, flavor='igraph')
    
    ari = adjusted_rand_score(bdata.obs['species'], bdata.obs['leiden'])
    return pd.Series({'Configuration': config_name, 'ARI': ari})

def evaluate_mse(adata, species_info, config_name, human_prefix="GRCh38_", mouse_prefix="mm10_"):
    """
    Calculates Mean Squared Error (MSE) on cross-species genes.
    Since true expression for cross-species genes is exactly 0, 
    MSE is simply the mean of the squared expression of misclassified genes.
    Lower MSE is better.
    """
    import numpy as np
    
    human_genes = [g for g in adata.var_names if g.startswith(human_prefix)]
    mouse_genes = [g for g in adata.var_names if g.startswith(mouse_prefix)]
    
    valid_barcodes = [bc for bc in adata.obs_names if bc in species_info and species_info[bc] in ['human', 'mouse']]
    if not valid_barcodes:
        return pd.Series({'Configuration': config_name, 'MSE': np.nan})
        
    human_spots = [bc for bc in valid_barcodes if species_info[bc] == 'human']
    mouse_spots = [bc for bc in valid_barcodes if species_info[bc] == 'mouse']
    
    mse_human_in_mouse = 0
    if mouse_spots and human_genes:
        x = adata[mouse_spots, :][:, human_genes].X
        mse_human_in_mouse = (x.power(2)).mean() if hasattr(x, 'power') else np.mean(x**2)
        
    mse_mouse_in_human = 0
    if human_spots and mouse_genes:
        x = adata[human_spots, :][:, mouse_genes].X
        mse_mouse_in_human = (x.power(2)).mean() if hasattr(x, 'power') else np.mean(x**2)
        
    # Average MSE
    mean_mse = (mse_human_in_mouse + mse_mouse_in_human) / 2
    return pd.Series({'Configuration': config_name, 'MSE': mean_mse})
