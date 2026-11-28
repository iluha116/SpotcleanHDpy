"""Space Ranger loading and exploratory preprocessing helpers for examples."""

from datetime import date
from pathlib import Path

import pandas as pd

import scanpy as sc
import numpy as np
import scipy.sparse
from sklearn.neighbors import NearestNeighbors

acinar_blocklist = [
    "PRSS1", "PNLIP", "CPA1", "CPxA2", "CLPS", "CELA3A", "CELA3B",
    "CTRC", "CTRB1", "CTRB2", "AMY2A", "AMY2B", "REG1A", "REG1B",
    "SPINK1", "GP2", "SYCN", 'KLK1',
]
stroma_blocklist = [
    "COL1A1", "COL1A2", "COL3A1", "COL6A1", "COL6A2", "COL6A3",
    "VIM", "DCN", "LUM", "FN1", "FAP", "THY1", "PDPN", "C7",
    "ENG", "PECAM1", "VWF", "CDH5", "CD34", "FLT1", "KDR",
    "RGS5", "ACTA2", "PDGFRB", "CSPG4",
    "TMSB4X", "IGFBP7", "IGFBP4", "TIMP3", "SPARC"
]

LIBRARY_ID = "Visium_HD_Slide"
CURRENT_PCA_FIELD= 'X_pca'
PCA_COMPONENTS = 5
def filter_mitochondrial_noise(adata, max_mt_percent=10.0):
    """
    Filters out cells/spots with a high percentage of mitochondrial counts.
    """
    # 1. Identify mitochondrial genes
    # Based on your output, your genes start with 'MT-' (human nomenclature)
    adata.var['mt'] = adata.var_names.str.startswith('MT-')

    # 2. Calculate quality control metrics
    # This creates a new column in adata.obs called 'pct_counts_mt'
    sc.pp.calculate_qc_metrics(
        adata,
        qc_vars=['mt'],
        percent_top=None,
        log1p=False,
        inplace=True
    )
    # plot_mitochondrial_distribution(adata)
    # 3. Filter the object
    cells_before = adata.n_obs
    adata = adata[adata.obs['pct_counts_mt'] < max_mt_percent].copy()
    cells_after = adata.n_obs

    print(f"Removed {cells_before - cells_after} cells with >{max_mt_percent}% mitochondrial counts.")

    return adata

def cluster_PCA(adata):
    # 2. Initialize and fit K-Means for exactly 3 clusters
    # random_state ensures you get the exact same clusters if you run it twice
    # kmeans = KMeans(n_clusters=3, random_state=42)
    # cluster_labels = kmeans.fit_predict(pca_coords)
    # adata.obs['cluster'] = cluster_labels.astype(str)
    # Fit a GMM for exactly 3 clusters

    # gmm = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
    # cluster_labels = gmm.fit_predict(pca_coords)
    # dbscan = DBSCAN(eps=3, min_samples=100)
    # cluster_labels = dbscan.fit_predict(pca_coords)
    # 'nearest_neighbors' is the critical parameter here for elongated shapes
    # spectral = SpectralClustering(
    #     n_clusters=3,
    #     # assign_labels="discretize",
    #     affinity='nearest_neighbors',
    #     n_neighbors=50,  # You can tweak this; 10-30 is usually good
    #     random_state=42
    # )

    # Fit and assign labels
    # cluster_labels = spectral.fit_predict(pca_coords)
    # adata.obs['cluster'] = pd.Categorical(cluster_labels.astype(str))
    n_pcs = min(PCA_COMPONENTS, adata.obsm[CURRENT_PCA_FIELD].shape[1])
    sc.pp.neighbors(adata, n_neighbors=15, n_pcs=n_pcs)

    # 2. Run Leiden
    # Tweak the resolution until you get exactly 3 major clusters
    # Lower resolution = fewer clusters
    sc.tl.leiden(adata, resolution=0.001, key_added='cluster')
    # 3. Assign the cluster labels back to each cell in adata.obs
    # We convert them to strings/categorical data so plotting tools treat them as distinct groups, not continuous numbers





def PCA_processing(adata):
    # adata = remove_blocklisted_noise_genes(adata, acinar_blocklist)
    # adata = remove_blocklisted_noise_genes(adata, stroma_blocklist)
    adata.layers["z_scaled"] = sc.pp.scale(adata.X, max_value=10, copy=True)
    sc.pp.pca(adata, mask_var="highly_variable", n_comps=PCA_COMPONENTS)
    adata.obsm["X_pca_no_acinar"] = adata.obsm["X_pca"][:, 1:4]
    adata.obsm[CURRENT_PCA_FIELD] = adata.obsm["X_pca"][:, :3].copy()
    cluster_PCA(adata)
    return adata

def plot_mitochondrial_distribution(adata):
    try:
        import plotnine as pn
    except ImportError as exc:
        raise ImportError(
            "plot_mitochondrial_distribution requires plotnine."
        ) from exc

    output_folder = Path("plots") / str(date.today())
    output_folder.mkdir(parents=True, exist_ok=True)
    p_mt = (pn.ggplot(adata.obs, pn.aes(x='pct_counts_mt'))
            + pn.geom_histogram(bins=100, fill="#4C72B0", color="black", alpha=0.8)
            + pn.geom_vline(xintercept=[5,6,7, 10], linetype="dashed", color="red", size=1)
            + pn.theme_minimal()
            + pn.labs(
                title="Distribution of Mitochondrial Reads per Spot",
                x="Percentage of Mitochondrial Counts (%)",
                y="Number of Spots"
            )
            )

    # Save the plot
    p_mt.save(output_folder / "mt_distribution_check.png", width=8, height=4, dpi=300)


def filter_and_run_scrublet(adata):
    cells_before = adata.n_obs

    # 1. Remove completely empty spots (Fixes the zero-count warning)
    # You can increase min_counts to 50 or 100 to remove low-quality background
    sc.pp.filter_cells(adata, min_counts=1)

    cells_after_empty = adata.n_obs
    print(f"Removed {cells_before - cells_after_empty} empty background spots.")

    # 2. Now run Scrublet on the cleaned data
    print("Running Scrublet... (This may still take a while)")
    sc.pp.scrublet(adata)

    # 3. Filter out the predicted doublets
    adata = adata[adata.obs['predicted_doublet'] == False].copy()

    print(f"Removed {cells_after_empty - adata.n_obs} predicted doublets.")
    return adata

def filter_islets_data(adata):
    # 1. Define a library ID (arbitrary name for your slide)


    # 2. Create the dictionary structure Squidpy expects
    adata.uns["spatial"] = {
        LIBRARY_ID: {
            "images": {
                # We leave these None for now since we aren't loading the TIF image yet
                "hires": None,
                "lowres": None
            },
            "scalefactors": {
                # These keys are required by Squidpy
                "tissue_hires_scalef": 1.0,
                "tissue_lowres_scalef": 1.0,
                "spot_diameter_fullres": 10.0,  # Adjust this if dots look too small/big
            },
            "metadata": {
                "chemistry_description": "Visium HD",
                "software_version": "Space Ranger 3.0"  # Example
            }
        }
    }
    islet_genes = ['INS', 'GCG', 'SST']
    # Check which genes actually exist in your data
    valid_genes = [g for g in islet_genes if g in adata.var_names]

    if valid_genes:
    #     # Calculate score: Average expression of these genes per spot
        sc.tl.score_genes(adata, gene_list=valid_genes, score_name='Islet_Score')
        adata = filter_duct_and_digestive_cells(adata)
        adata = clean_dust(adata)
    return adata


def clean_dust(adata_subset, min_neighbors=3):
    """
    Filters out isolated spots ('dust') that don't have enough close neighbors.
    """
    # 1. Extract Spatial Coordinates
    coords = adata_subset.obsm['spatial']

    # 2. Fit the Neighbor Model
    # We look for up to 10 neighbors to check density
    nbrs = NearestNeighbors(n_neighbors=10).fit(coords)
    distances, _ = nbrs.kneighbors(coords)

    # 3. Auto-Detect the Grid Size (Distance to the closest neighbor)
    # We take the median of the closest neighbor distances to find the standard 'step size'
    # indices[:, 1] is the closest neighbor (index 0 is the spot itself)
    grid_step = np.median(distances[:, 1])

    # Define 'Touch' Radius: slightly larger than 1 step (to include diagonals)
    # 1.5x allows for diagonal neighbors in a grid
    radius = grid_step * 1.5
    print(f"Grid Step detected: {grid_step:.2f} pixels")
    print(f"Searching for neighbors within radius: {radius:.2f} pixels")

    # 4. Count Neighbors within this Radius
    # This creates a sparse matrix of who is close to whom
    adj_matrix = nbrs.radius_neighbors_graph(coords, radius=radius, mode='connectivity')

    # Sum across rows to get neighbor count for each spot
    # Note: This count includes the spot itself, so '1' means 'Isolated'
    neighbor_counts = np.array(adj_matrix.sum(axis=1)).flatten()

    # 5. Filter
    # We keep spots that have at least 'min_neighbors' (including themselves)
    # e.g. min_neighbors=4 means "Me + 3 friends"
    mask = neighbor_counts >= min_neighbors
    adata_clean = adata_subset[mask].copy()

    print("Dust Cleaning Report:")
    print(f" - Started with: {adata_subset.n_obs} spots")
    print(f" - Removed (Dust): {adata_subset.n_obs - adata_clean.n_obs} spots")
    print(f" - Remaining (Islets): {adata_clean.n_obs} spots")

    return adata_clean

def standard_preprocessing(adata):
    sc.pp.filter_genes(adata, min_cells=10)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    return adata

def filter_duct_and_digestive_cells(adata):
    # Helper function to safely get a 1D boolean mask for a gene
    def get_gene_mask(gene, threshold=1.0):
        if gene not in adata.var_names:
            print(f"Warning: Gene {gene} not found. Assuming all False.")
            return np.zeros(adata.n_obs, dtype=bool)

        # 1. Extract the column
        data = adata[:, gene].X

        # 2. If it's sparse (common), convert to dense
        if scipy.sparse.issparse(data):
            data = data.toarray()

        # 3. Flatten to 1D array (shape: [n_cells,]) instead of 2D (shape: [n_cells, 1])
        data = data.flatten()

        # 4. Create Boolean Mask
        return data > threshold

    # Generate masks using the helper
    # is_exocrine = (adata[:, 'PNLIP'].X > adata[:, 'INS'].X).toarray().flatten()
    # is_exocrine = adata[:, 'PNLIP'].X > adata.obs['Islet_Score']
    # is_exocrine = get_gene_mask('PNLIP', 5.0)
    # is_ductal = get_gene_mask('MUC6', 1.0)
    # is_alpha = get_gene_mask('GCG', 1.0)
    # is_delta = get_gene_mask('SST', 1.0)

    # We likely also want to ENSURE it IS a beta cell (has Insulin)
    is_islet = (adata.obs['Islet_Score'] > 3.0)


    # Combine using standard logic (Now works because they are numpy arrays)
    mask_pure_beta = (
            is_islet
            # &
            # (~is_exocrine) &  # MUST NOT be Exocrine
            # (~is_ductal)   # MUST NOT be Ductal
            # &(~is_alpha) &  # MUST NOT be Alpha
            # (~is_delta)  # MUST NOT be Delta
    )


    # Subset
    adata_beta_only = adata[mask_pure_beta].copy()

    print("Filtering Report:")
    print(f" - Original Cells: {adata.n_obs}")
    print(f" - Pure Beta Cells: {adata_beta_only.n_obs}")

    return adata_beta_only

def remove_blocklisted_noise_genes(adata, blocklist):
    # 1. Check which blocklist genes are actually in your data
    genes_to_block = [g for g in blocklist if g in adata.var_names]

    if len(genes_to_block) > 0:
        # 2. Force them to be ignored by PCA
        # We assume you already ran sc.pp.highly_variable_genes(adata)
        adata.var.loc[genes_to_block, 'highly_variable'] = False

        print(f"Blocked {len(genes_to_block)} acinar genes from PCA analysis.")
        print(f"Examples: {genes_to_block[:3]}")
    else:
        print("No acinar genes found in var_names.")

    return adata

def align_spatial_with_counts(adata, positions):
    # Set barcode as index for easy matching
    positions = positions.set_index("barcode")

    # Filter to keep only barcodes present in both
    common_barcodes = adata.obs_names.intersection(positions.index)
    adata = adata[common_barcodes].copy()
    positions = positions.loc[common_barcodes]

    # Assign spatial coordinates to adata.obsm
    # Visium HD plots better with pixel coordinates
    adata.obsm["spatial"] = positions[["pxl_row_in_fullres", "pxl_col_in_fullres"]].values
    #
    # # Add metadata to obs
    adata.obs["in_tissue"] = positions["in_tissue"].values
    adata.obs["x"] = positions["x"].values
    adata.obs["y"] = positions["y"].values
    return adata

def load_spatial_data(matrix_path, data_dir):
    # 1. Load the Counts (H5 file) directly
    # We use read_10x_h5 instead of read_visium to avoid the OSError
    matrix_path = Path(matrix_path)
    data_dir = Path(data_dir)
    adata = (
        sc.read_10x_h5(matrix_path)
        if matrix_path.suffix == ".h5"
        else sc.read_h5ad(matrix_path)
    )
    adata.var_names_make_unique()
    positions = get_spatial_data(data_dir)
    adata = align_spatial_with_counts(adata, positions)
    return adata

def get_spatial_data(data_dir):
    # 2. Load the Spatial Coordinates (Parquet) manually
    data_dir = Path(data_dir)
    spatial_path = data_dir / "spatial/tissue_positions.parquet"

    # Check if parquet exists, otherwise look for csv
    if spatial_path.exists():
        positions = pd.read_parquet(spatial_path)
        positions = positions.rename(
            columns={"array_row": "x", "array_col": "y"}
        )
    else:
        csv_path = data_dir / "spatial/tissue_positions.csv"
        if csv_path.exists():
            positions = pd.read_csv(csv_path).rename(
                columns={"array_row": "x", "array_col": "y"}
            )
        else:
            # Legacy Space Ranger format without a header.
            csv_path = data_dir / "spatial/tissue_positions_list.csv"
            positions = pd.read_csv(csv_path, header=None)
            positions.columns = [
                "barcode",
                "in_tissue",
                "x",
                "y",
                "pxl_row_in_fullres",
                "pxl_col_in_fullres",
            ]

    required = {
        "barcode",
        "in_tissue",
        "x",
        "y",
        "pxl_row_in_fullres",
        "pxl_col_in_fullres",
    }
    missing = required.difference(positions.columns)
    if missing:
        raise ValueError(
            f"Spatial positions file is missing columns: {sorted(missing)}"
        )
    return positions
