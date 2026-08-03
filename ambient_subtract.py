"""Post-hoc ambient RNA subtraction for large structures missed by SpotClean.

SpotClean's proximal decontamination model fails for spots deep inside large
islets because no acinar source spots fall within the contamination radius.
The distal term (r·c/N) is negligible at Visium HD scale (N ≈ 700K).

This script estimates the ambient RNA profile from background spots and
subtracts it from every tissue spot proportionally, catching contamination
that SpotClean's spatial model could not attribute to any source.

Usage:
    python ambient_subtract.py
"""

import os
import logging
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import anndata as ad

from preprocessing import load_spatial_data

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("AmbientSubtract")


def estimate_ambient_profile(
    raw_counts: sp.spmatrix,
    background_mask: np.ndarray,
) -> np.ndarray:
    """Estimate the fractional ambient RNA profile from background spots.

    Parameters
    ----------
    raw_counts : sparse matrix (N_total x G)
        Original raw count matrix (all spots, all genes).
    background_mask : bool array (N_total,)
        True for background (non-tissue) spots.

    Returns
    -------
    profile : ndarray (G,)
        Fractional ambient profile -- sums to 1.0.
        profile[g] = (total background UMI for gene g) / (total background UMI).
    """
    bg_counts = raw_counts[background_mask, :]
    # Sum across all background spots -> per-gene total
    gene_totals = np.asarray(bg_counts.sum(axis=0)).ravel().astype(np.float64)
    total = gene_totals.sum()
    if total <= 0:
        raise ValueError("No UMIs detected in background spots.")
    profile = gene_totals / total
    logger.info(
        "Ambient profile: %d background spots, %.0f total UMI, "
        "top gene fraction=%.4f",
        background_mask.sum(), total, profile.max(),
    )
    return profile


def estimate_contamination_fraction(
    raw_tissue: sp.spmatrix | np.ndarray,
    decontaminated: sp.spmatrix | np.ndarray,
) -> np.ndarray:
    """Estimate per-spot contamination fraction from raw vs decontaminated.

    contamination_fraction_i = 1 - sum(decontaminated_i) / sum(raw_i)

    This measures how much total UMI SpotClean already removed.
    For spots where SpotClean couldn't remove anything (large islet centers),
    this fraction will be ~0 -- those are exactly the spots that need the
    ambient subtraction.

    Parameters
    ----------
    raw_tissue : sparse/dense (S x G)
        Raw counts for tissue spots only.
    decontaminated : sparse/dense (S x G)
        SpotClean output for tissue spots.

    Returns
    -------
    fraction : ndarray (S,)
        Estimated contamination fraction per tissue spot (0 to 1).
    """
    raw_total = np.asarray(raw_tissue.sum(axis=1)).ravel().astype(np.float64)
    clean_total = np.asarray(decontaminated.sum(axis=1)).ravel().astype(np.float64)
    # Fraction of UMI that SpotClean attributed to contamination
    spotclean_removed = np.divide(
        raw_total - clean_total, raw_total,
        out=np.zeros_like(raw_total),
        where=raw_total > 0,
    )
    return np.clip(spotclean_removed, 0.0, 1.0)


def subtract_ambient(
    decontaminated: sp.spmatrix | np.ndarray,
    ambient_profile: np.ndarray,
    raw_tissue: sp.spmatrix | np.ndarray,
    contamination_frac: np.ndarray,
    aggressiveness: float = 1.0,
) -> sp.csc_matrix:
    """Subtract ambient RNA profile from decontaminated counts.

    For each tissue spot i and gene g:
        correction[i,g] = aggressiveness * cont_frac[i] * raw_UMI[i] * ambient[g]
        result[i,g]     = max(0, decontaminated[i,g] - correction[i,g])

    Parameters
    ----------
    decontaminated : sparse/dense (S x G)
        SpotClean output.
    ambient_profile : ndarray (G,)
        Fractional ambient profile (sums to 1).
    raw_tissue : sparse/dense (S x G)
        Raw counts for tissue spots.
    contamination_frac : ndarray (S,)
        Per-spot residual contamination fraction.
    aggressiveness : float
        Multiplier (1.0 = full correction, 0.5 = half, etc.).

    Returns
    -------
    corrected : csc_matrix (S x G)
        Ambient-corrected expression matrix.
    """
    n_spots, n_genes = decontaminated.shape

    # Get dense arrays for arithmetic
    if sp.issparse(decontaminated):
        clean_dense = decontaminated.toarray()
    else:
        clean_dense = np.array(decontaminated, dtype=np.float64)

    raw_total = np.asarray(raw_tissue.sum(axis=1)).ravel().astype(np.float64)

    # Per-spot correction: each spot gets its own scaling
    # correction[i, g] = aggressiveness * frac[i] * raw_UMI[i] * ambient[g]
    spot_scale = aggressiveness * contamination_frac * raw_total  # (S,)

    # Subtract: process in chunks to avoid (S x G) temporary if G is large
    chunk_size = 1000
    for g_start in range(0, n_genes, chunk_size):
        g_end = min(g_start + chunk_size, n_genes)
        correction = spot_scale[:, np.newaxis] * ambient_profile[np.newaxis, g_start:g_end]
        clean_dense[:, g_start:g_end] -= correction
        del correction

    # Floor at zero -- can't have negative expression
    np.maximum(clean_dense, 0.0, out=clean_dense)

    logger.info(
        "Ambient subtraction: mean correction per spot=%.1f UMI, "
        "%.1f%% of spots had >0 correction",
        spot_scale.mean(),
        (spot_scale > 0).mean() * 100,
    )

    return sp.csc_matrix(clean_dense)


def main():
    # ---- Paths ----
    data_dir = Path("data/visiumHD_FFPE-4.0.1/binned_outputs/square_008um")
    raw_path = data_dir / "raw_feature_bc_matrix.h5"
    clean_path = Path("results/pancreas_8um_cleaned.h5ad")
    output_path = Path("results/pancreas_8um_cleaned_ambient.h5ad")

    start_time = time.time()

    # ---- Load original raw data (all spots, for background profile) ----
    logger.info("Loading raw data from %s...", raw_path)
    adata_raw = load_spatial_data(raw_path, data_dir=data_dir)
    adata_raw.var_names_make_unique()
    logger.info("Raw data: %s", adata_raw.shape)

    # ---- Load SpotClean output (tissue spots only) ----
    logger.info("Loading SpotClean output from %s...", clean_path)
    adata_clean = ad.read_h5ad(clean_path)
    logger.info("SpotClean output: %s", adata_clean.shape)

    # ---- Identify background spots ----
    if "in_tissue" not in adata_raw.obs:
        total_counts = np.asarray(adata_raw.X.sum(axis=1)).ravel()
        adata_raw.obs["in_tissue"] = (total_counts > 0).astype(int)

    tissue_mask = adata_raw.obs["in_tissue"].values.astype(bool)
    background_mask = ~tissue_mask
    logger.info(
        "Spots: %d tissue, %d background",
        tissue_mask.sum(), background_mask.sum(),
    )

    # ---- Step 1: Estimate ambient profile from background ----
    ambient_profile = estimate_ambient_profile(adata_raw.X, background_mask)

    # ---- Step 2: Align gene ordering ----
    raw_tissue = adata_raw.X[tissue_mask, :]
    assert adata_clean.shape[0] == tissue_mask.sum(), (
        f"Tissue spot count mismatch: clean={adata_clean.shape[0]} vs "
        f"raw tissue={tissue_mask.sum()}"
    )
    assert adata_clean.shape[1] == adata_raw.shape[1], (
        f"Gene count mismatch: clean={adata_clean.shape[1]} vs "
        f"raw={adata_raw.shape[1]}"
    )

    # ---- Step 3: Estimate residual contamination per spot ----
    # SpotClean already removed some contamination. We want the RESIDUAL:
    # the gap between expected ambient contamination and what was removed.
    spotclean_removed = estimate_contamination_fraction(raw_tissue, adata_clean.X)

    # Expected contamination from ambient RNA:
    # ARC = mean_bg_UMI / mean_tissue_UMI  (a lower bound)
    bg_total = np.asarray(adata_raw.X[background_mask].sum(axis=1)).ravel()
    tissue_total = np.asarray(raw_tissue.sum(axis=1)).ravel()
    arc_score = (bg_total.sum() / adata_raw.shape[0]) / tissue_total.mean()
    logger.info("ARC score (expected ambient fraction): %.4f", arc_score)

    # Residual = expected - removed.  Clip to [0, 1].
    # For spots where SpotClean fully cleaned (removed >= ARC), residual = 0.
    # For large islet centers (removed ~ 0), residual ~ ARC.
    residual_frac = np.clip(arc_score - spotclean_removed, 0.0, 1.0)
    logger.info(
        "Residual contamination: mean=%.4f, max=%.4f, "
        "spots needing correction=%d (%.1f%%)",
        residual_frac.mean(), residual_frac.max(),
        (residual_frac > 0.001).sum(),
        (residual_frac > 0.001).mean() * 100,
    )

    # ---- Step 4: Subtract ambient ----
    corrected_X = subtract_ambient(
        decontaminated=adata_clean.X,
        ambient_profile=ambient_profile,
        raw_tissue=raw_tissue,
        contamination_frac=residual_frac,
        aggressiveness=1.0,  # full correction; reduce to 0.5 if over-cleaning
    )

    # ---- Step 5: Build output ----
    adata_out = adata_clean.copy()
    adata_out.X = corrected_X
    adata_out.obs["ambient_residual_frac"] = residual_frac
    adata_out.obs["spotclean_removed_frac"] = spotclean_removed
    if adata_out.uns is None:
        adata_out.uns = {}
    adata_out.uns["ambient_subtraction"] = {
        "arc_score": float(arc_score),
        "aggressiveness": 1.0,
        "mean_residual_frac": float(residual_frac.mean()),
        "n_spots_corrected": int((residual_frac > 0.001).sum()),
    }

    os.makedirs(output_path.parent, exist_ok=True)
    logger.info("Saving ambient-corrected output to %s...", output_path)
    adata_out.write_h5ad(output_path)

    elapsed = time.time() - start_time
    logger.info("Done! Ambient subtraction completed in %.1f seconds.", elapsed)


if __name__ == "__main__":
    main()
