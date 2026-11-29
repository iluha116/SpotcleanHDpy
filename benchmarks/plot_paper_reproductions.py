"""Reproduce paper-style spatial plots comparing raw, R, and Python results.

Fixes applied:
1. Markers are now dataset-appropriate (top-expressed species-specific genes),
   not hard-coded pancreas markers.
2. R gene-name mapping corrected (R's make.names → dots, not underscores).
3. Added cross-species contamination summary per-spot overlay.
4. Consistent color scales (vmin/vmax) across all three panels.
"""

import re
import os
from pathlib import Path

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc

os.makedirs("plots/paper_reproductions", exist_ok=True)


def _map_r_gene_names(r_adata: ad.AnnData, ref_adata: ad.AnnData) -> ad.AnnData:
    """Map R-mangled gene names back to original names in-place."""
    orig_names = np.array(ref_adata.var_names)
    r_to_orig = {}
    for orig in orig_names:
        r_name = re.sub(r"[^a-zA-Z0-9._]", ".", orig)
        r_to_orig[r_name] = orig

    mapped = [r_to_orig.get(g, g) for g in r_adata.var_names]
    r_adata.var_names = pd.Index(mapped)
    return r_adata


def _find_top_markers(
    adata: ad.AnnData,
    species_info: dict,
    human_prefix: str = "GRCh38_",
    mouse_prefix: str = "mm10___",
    n_per_species: int = 3,
) -> list[str]:
    """Find the top-expressed species-specific markers.

    Returns markers that are good for visualising cross-species contamination:
    - Top human genes (should be concentrated in human spots)
    - Top mouse genes (should be concentrated in mouse spots)
    """
    human_bcs = [b for b in adata.obs_names if species_info.get(b) == "human"]
    mouse_bcs = [b for b in adata.obs_names if species_info.get(b) == "mouse"]

    markers = []

    for prefix, correct_spots, label in [
        (human_prefix, human_bcs, "human"),
        (mouse_prefix, mouse_bcs, "mouse"),
    ]:
        gene_idx = [i for i, g in enumerate(adata.var_names) if g.startswith(prefix)]
        if not gene_idx:
            continue

        # Rank by expression in the CORRECT species spots (not total)
        # This picks markers that are highly expressed in their home species,
        # making contamination in the other species visually obvious.
        correct_expr = np.asarray(
            adata[correct_spots, :].X[:, gene_idx].sum(axis=0)
        ).ravel()
        top = np.argsort(-correct_expr)[:n_per_species]
        for t in top:
            markers.append(adata.var_names[gene_idx[t]])

    return markers


def plot_chimeric(dataset: str):
    print(f"\n{'='*60}\nPlotting {dataset}\n{'='*60}")

    base_dir = Path(
        "reference/original_spotclean_with_data/human_mouse chimeric data"
    )
    data_dir = base_dir / dataset

    # ---- Load raw data ----
    raw_path = data_dir / "raw_feature_bc_matrix.h5"
    if not raw_path.exists():
        print(f"  Raw data not found: {raw_path}")
        return
    raw_adata = sc.read_10x_h5(str(raw_path))
    raw_adata.var_names_make_unique()

    # ---- Load spatial positions ----
    spatial_dir = data_dir / "spatial"
    tissue_file = spatial_dir / "tissue_positions_list.csv"
    if not tissue_file.exists():
        tissue_file = spatial_dir / "tissue_positions.csv"

    positions = pd.read_csv(
        tissue_file,
        header=None,
        index_col=0,
        names=[
            "barcode", "in_tissue", "array_row", "array_col",
            "pxl_row_in_fullres", "pxl_col_in_fullres",
        ],
    )

    # ---- Load species labels ----
    species_file = data_dir / "species.csv"
    species_info = {}
    if species_file.exists():
        sp_df = pd.read_csv(species_file)
        species_info = dict(zip(sp_df.iloc[:, 0], sp_df.iloc[:, 1]))

    # ---- Load R and SpotCleanHD results ----
    r_path = Path(f"results/{dataset}_R_clean.h5ad")
    spotcleanhd_path = Path(f"results/{dataset}_SpotCleanHD_clean.h5ad")
    legacy_path = Path(f"results/{dataset}_PythonOpus_clean.h5ad")
    if not spotcleanhd_path.exists() and legacy_path.exists():
        spotcleanhd_path = legacy_path

    r_adata = sc.read_h5ad(str(r_path)) if r_path.exists() else None
    spotcleanhd_adata = (
        sc.read_h5ad(str(spotcleanhd_path)) if spotcleanhd_path.exists() else None
    )

    if r_adata is None and spotcleanhd_adata is None:
        print("  No results found for either model.")
        return

    # ---- Fix R gene names ----
    if r_adata is not None:
        _map_r_gene_names(r_adata, raw_adata)

    # ---- Align to common barcodes ----
    all_obs = [raw_adata.obs_names]
    if r_adata is not None:
        all_obs.append(r_adata.obs_names)
    if spotcleanhd_adata is not None:
        all_obs.append(spotcleanhd_adata.obs_names)

    common_bcs = sorted(set.intersection(*[set(o) for o in all_obs]))
    print(f"  Common barcodes: {len(common_bcs)}")

    raw_adata = raw_adata[common_bcs].copy()
    if r_adata is not None:
        r_adata = r_adata[common_bcs].copy()
    if spotcleanhd_adata is not None:
        spotcleanhd_adata = spotcleanhd_adata[common_bcs].copy()

    # ---- Assign spatial coordinates ----
    for ad_obj in [raw_adata, r_adata, spotcleanhd_adata]:
        if ad_obj is None:
            continue
        overlap_cols = [c for c in positions.columns if c in ad_obj.obs.columns]
        if overlap_cols:
            ad_obj.obs = ad_obj.obs.drop(columns=overlap_cols)
        ad_obj.obs = ad_obj.obs.join(positions, how="left")
    
    raw_adata.obsm['spatial'] = raw_adata.obs[['pxl_col_in_fullres', 'pxl_row_in_fullres']].values
    

        
    if r_adata is not None:
        r_adata.obsm['spatial'] = raw_adata.obsm['spatial'].copy()
    if spotcleanhd_adata is not None:
        spotcleanhd_adata.obsm['spatial'] = raw_adata.obsm['spatial'].copy()

    # ---- Find appropriate markers ----
    markers = _find_top_markers(raw_adata, species_info, n_per_species=3)
    
    # ---- Add total species UMIs ----
    human_prefix = "GRCh38_"
    mouse_prefix = "mm10___"
    for ad_obj in [raw_adata, r_adata, spotcleanhd_adata]:
        if ad_obj is not None:
            human_genes = [g for g in ad_obj.var_names if g.startswith(human_prefix)]
            mouse_genes = [g for g in ad_obj.var_names if g.startswith(mouse_prefix)]
            ad_obj.obs["Total_Human_UMIs"] = np.asarray(ad_obj[:, human_genes].X.sum(axis=1)).ravel()
            ad_obj.obs["Total_Mouse_UMIs"] = np.asarray(ad_obj[:, mouse_genes].X.sum(axis=1)).ravel()
            # Log1p scale for better visualization
            ad_obj.obs["Total_Human_UMIs_log1p"] = np.log1p(ad_obj.obs["Total_Human_UMIs"])
            ad_obj.obs["Total_Mouse_UMIs_log1p"] = np.log1p(ad_obj.obs["Total_Mouse_UMIs"])
            
            # Apply log1p to the expression matrix for marker genes
            sc.pp.log1p(ad_obj)
            orig_sp = ad_obj.obsm["spatial"]
            if dataset == '2_S2_manual':
                # Rotate 90 deg CCW from the (flipped X, flipped Y) + (swapped X, Y) state.
                # Final calculation leads to: X = original X, Y = max_y - original Y.
                max_y = orig_sp[:, 1].max()
                ad_obj.obsm["spatial"] = np.column_stack([orig_sp[:, 0], max_y - orig_sp[:, 1]])
            else:
                # Rotate 180 degrees -> [row, col]
                ad_obj.obsm["spatial"] = np.column_stack([orig_sp[:, 1], orig_sp[:, 0]])
    
    import matplotlib.colors as mcolors
    cmap = mcolors.LinearSegmentedColormap.from_list("custom_bgy", ["blue", "green", "yellow"])
    cmap.set_under("lightgray")
    
    markers = ["Total_Human_UMIs_log1p", "Total_Mouse_UMIs_log1p"] + markers
    print(f"  Selected markers: {markers}")

    # ---- Plot each marker ----
    for marker in markers:
        print(f"  Plotting: {marker}")

        panels = [("Raw", raw_adata)]
        if r_adata is not None:
            panels.append(("R SpotClean", r_adata))
        if spotcleanhd_adata is not None:
            panels.append(("SpotCleanHD", spotcleanhd_adata))

        n_panels = len(panels)
        fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
        if n_panels == 1:
            axes = [axes]

        # Compute consistent color scale across all panels
        all_vals = []
        for label, adata in panels:
            if marker in adata.var_names:
                v = adata[:, marker].X
                if hasattr(v, "toarray"):
                    v = v.toarray()
                all_vals.append(v.ravel())
            elif marker in adata.obs:
                all_vals.append(adata.obs[marker].values)
        if all_vals:
            combined = np.concatenate(all_vals)
            vmin = np.log1p(1)
            vmax = float(np.percentile(combined[combined > 0], 99)) if np.any(combined > 0) else np.log1p(1)
            vmax = max(vmin + 1e-6, vmax)
        else:
            vmin, vmax = np.log1p(1), np.log1p(1) + 1e-6

        for ax, (label, adata) in zip(axes, panels):
            if marker in adata.var_names or marker in adata.obs:
                sc.pl.embedding(
                    adata,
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
                ax.set_title(f"{label}\n{marker}\n(Not found in output)")
                ax.text(
                    0.5, 0.5,
                    f"Gene not in output\n({adata.shape[1]} genes available)",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=12, color="red",
                )

        fig.suptitle(f"{dataset} — {marker}", fontsize=14, fontweight="bold", y=1.02)
        plt.tight_layout()
        safe_marker = marker.replace("/", "_")
        plt.savefig(
            f"plots/paper_reproductions/{dataset}_{safe_marker}_comparison.png",
            dpi=200, bbox_inches="tight",
        )
        plt.close()

    # ---- Cross-species contamination summary plot ----
    _plot_contamination_summary(
        dataset, raw_adata, r_adata, spotcleanhd_adata, species_info, positions,
    )


def _plot_contamination_summary(
    dataset, raw_adata, r_adata, spotcleanhd_adata, species_info, positions,
):
    """Per-spot cross-species contamination rate spatial overlay."""
    human_prefix = "GRCh38_"
    mouse_prefix = "mm10___"

    def per_spot_contamination(adata):
        """Fraction of UMIs from the wrong species per spot."""
        human_genes = [g for g in adata.var_names if g.startswith(human_prefix)]
        mouse_genes = [g for g in adata.var_names if g.startswith(mouse_prefix)]

        human_umis = np.asarray(adata[:, human_genes].X.sum(axis=1)).ravel()
        mouse_umis = np.asarray(adata[:, mouse_genes].X.sum(axis=1)).ravel()
        total = human_umis + mouse_umis
        total = np.maximum(total, 1.0)  # avoid div/0

        cont = np.zeros(adata.n_obs)
        for i, bc in enumerate(adata.obs_names):
            sp = species_info.get(bc)
            if sp == "human":
                cont[i] = mouse_umis[i] / total[i]
            elif sp == "mouse":
                cont[i] = human_umis[i] / total[i]
            else:
                cont[i] = np.nan  # border/unknown — skip
        return cont

    panels = [("Raw", raw_adata)]
    if r_adata is not None:
        panels.append(("R SpotClean", r_adata))
    if spotcleanhd_adata is not None:
        panels.append(("SpotCleanHD", spotcleanhd_adata))

    n_panels = len(panels)
    fig, axes = plt.subplots(1, n_panels, figsize=(6 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]

    for ax, (label, adata) in zip(axes, panels):
        cont = per_spot_contamination(adata)
        adata.obs["_cross_contam"] = cont

        median_c = np.nanmedian(cont)
        mean_c = np.nanmean(cont)

        sc.pl.embedding(
            adata,
            basis="spatial",
            color="_cross_contam",
            ax=ax,
            show=False,
            title=f"{label}\nMedian={median_c:.3f}, Mean={mean_c:.3f}",
            vmin=0.0,
            vmax=0.5,
            size=400,
            color_map="RdYlGn_r",
            na_color="lightgray",
        )

    fig.suptitle(
        f"{dataset} — Per-Spot Cross-Species Contamination Rate",
        fontsize=14, fontweight="bold", y=1.02,
    )
    plt.tight_layout()
    plt.savefig(
        f"plots/paper_reproductions/{dataset}_contamination_rate.png",
        dpi=200, bbox_inches="tight",
    )
    plt.close()
    print(f"  Saved contamination rate plot for {dataset}")


if __name__ == "__main__":
    for ds in ["1_S1_manual", "2_S2_manual", "3_S3_manual"]:
        plot_chimeric(ds)
    print("\nDone! Check plots/paper_reproductions/")
