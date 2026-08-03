from datetime import date

import numpy as np

# import polars as pl
from scipy.spatial import ConvexHull
from scipy.stats import chi2
import scipy.sparse
from anndata import AnnData

import os
import plotly.graph_objects as go


def get_plot_folder():
    today_plots_folder = f"plots/{date.today()}"

    if not os.path.exists(today_plots_folder):
        os.makedirs(today_plots_folder)  # creates the folder (and parents if needed)
    return today_plots_folder


def plot_interactive_archetypes(
        adata,
        arch_n,
        # arc,
        error_matrices=None,
        label_key="cell_type",
        confidence=0.95,
        output_html=None
):
    """
    Generate an interactive 3D Plotly PCA plot with archetypes and error ellipsoids.

    Parameters
    ----------
    adata : AnnData
        AnnData object containing PCA coordinates in adata.obsm['X_pca'].
    arc : np.ndarray
        Archetype coordinates (n_archetypes × 3).
    error_matrices : np.ndarray, optional
        Covariance matrices per archetype (n_archetypes × 3 × 3).
    label_key : str, default='cell_type'
        Column in adata.obs used for coloring points.
    confidence : float, default=0.95
        Confidence level for error ellipsoids.
    output_html : str, optional
        Path to save the interactive HTML plot.
    """

    # === Color palette for archetypes ===
    ARCHETYPE_PALETTE = {
        1: "#FFB3B3",  # pastel red
        2: "#B3FFB3",  # pastel green
        3: "#B3CCFF",  # pastel blue
        4: "#E0B3FF",  # pastel purple
    }
    GENERALIST_COLOR = "#cccccc"

    # === Extract data ===
    pca_coords = adata.obsm["X_pca"][:, :3]
    arc = get_arch_coordinates(adata, arch_n)
    error_matrices = get_covariance_error_matrix(adata, arch_n=arch_n)
    # cell_labels = adata.obs[label_key].astype(str)
    # unique_labels = np.unique(cell_labels)

    # Get explained variance ratios for axis labels
    if 'pca' in adata.uns and 'variance_ratio' in adata.uns['pca']:
        var_ratio = adata.uns['pca']['variance_ratio']
        pc1_var = var_ratio[0] * 100
        pc2_var = var_ratio[1] * 100
        pc3_var = var_ratio[2] * 100
    else:
        pc1_var = pc2_var = pc3_var = 0.0

    genes_to_show = ["INS", "GCG", "SST", "PNLIP", "PRSS1"]
    gene_values = {}

    for gene in genes_to_show:
        if gene in adata.var_names:
            # Extract data safely (handles sparse or dense matrices)
            data = adata[:, gene].X
            if scipy.sparse.issparse(data):
                data = data.toarray()
            gene_values[gene] = data.flatten()
        else:
            # Fill with zeros or NaNs if gene is missing
            gene_values[gene] = np.zeros(adata.n_obs)

    # === Create figure ===
    fig = go.Figure()
    hover_text = [
        f"<b>Cell {i}</b><br>" +
        f"INS: {gene_values['INS'][i]:.2f}<br>" +
        f"GCG: {gene_values['GCG'][i]:.2f}<br>" +
        f"SST: {gene_values['SST'][i]:.2f}<br>" +
        f"PNLIP: {gene_values['PNLIP'][i]:.2f}<br>" +
        f"PRSS1: {gene_values['PRSS1'][i]:.2f}"
        for i in range(adata.n_obs)
    ]
    # Plot each cell type with Plotly's default colors
    # for label in unique_labels:
    #     mask = cell_labels == label
    fig.add_trace(go.Scatter3d(
        x=pca_coords[:, 0],
        y=pca_coords[:, 1],
        z=pca_coords[:, 2],
        mode='markers',
        # name=label,
        marker=dict(size=3, opacity=0.60),
        text=hover_text,  # Pass our custom text list
        hoverinfo='text',
    ))
        # )

    # === Convex hull around archetypes ===
    if arc.shape[0] > 3:
    # if False:
        try:
            hull = ConvexHull(arc[:, :3])

            # Draw bright edges for all faces
            for simplex in hull.simplices:
                vertices = arc[simplex, :3]
                vertices = np.vstack([vertices, vertices[0]])  # close the loop
                fig.add_trace(go.Scatter3d(
                    x=vertices[:, 0],
                    y=vertices[:, 1],
                    z=vertices[:, 2],
                    mode='lines',
                    line=dict(color='#FF6B6B', width=5),  # Bright red/coral color, thick line
                    hoverinfo='skip',
                    showlegend=False,
                    opacity=1.0
                ))

            # Add semi-transparent mesh surface between vertices
            fig.add_trace(go.Mesh3d(
                x=arc[:, 0],
                y=arc[:, 1],
                z=arc[:, 2],
                i=hull.simplices[:, 0],
                j=hull.simplices[:, 1],
                k=hull.simplices[:, 2],
                opacity=0.2,
                color='#FFD93D',  # Bright yellow/gold for shaded area
                hoverinfo='skip',
                showlegend=False,
                flatshading=True,
                name='Archetype Hull'
            ))
        except Exception:
            pass

    # === Plot error ellipsoids (if provided) ===
    if error_matrices is not None:
        print(f"Drawing {len(error_matrices)} error ellipsoids...")
        for i, cov in enumerate(error_matrices):
            if cov.size == 0:
                print(f"  Skipping ellipsoid {i + 1}: empty covariance matrix")
                continue

            mean = arc[i, :3]
            eigvals, eigvecs = np.linalg.eigh(cov)
            eigvals = np.maximum(eigvals, 0)

            # Check if eigenvalues are too small
            if np.all(eigvals < 1e-10):
                print(f"  Skipping ellipsoid {i + 1}: eigenvalues too small")
                continue

            radii = np.sqrt(chi2.ppf(confidence, 3)) * np.sqrt(eigvals)
            print(f"  Ellipsoid {i + 1}: center={mean}, radii={radii}")

            # Generate sphere mesh with proper parametrization
            u = np.linspace(0, 2 * np.pi, 30)
            v = np.linspace(0, np.pi, 20)

            # Create unit sphere
            x_sphere = np.outer(np.cos(u), np.sin(v))
            y_sphere = np.outer(np.sin(u), np.sin(v))
            z_sphere = np.outer(np.ones_like(u), np.cos(v))

            # Scale by radii to get ellipsoid
            xyz = np.zeros((*x_sphere.shape, 3))
            xyz[..., 0] = x_sphere * radii[0]
            xyz[..., 1] = y_sphere * radii[1]
            xyz[..., 2] = z_sphere * radii[2]

            # Rotate by eigenvectors and translate to mean
            xyz_rotated = np.dot(xyz.reshape(-1, 3), eigvecs.T).reshape(xyz.shape) + mean
            x, y, z = xyz_rotated[..., 0], xyz_rotated[..., 1], xyz_rotated[..., 2]

            # Get color for this archetype
            arch_color = ARCHETYPE_PALETTE.get(i + 1, GENERALIST_COLOR)
            # Convert hex to rgba with transparency
            r = int(arch_color[1:3], 16)
            g = int(arch_color[3:5], 16)
            b = int(arch_color[5:7], 16)
            rgba_color = f'rgba({r},{g},{b},0.25)'

            fig.add_trace(go.Surface(
                x=x, y=y, z=z,
                opacity=0.25,
                showscale=False,
                surfacecolor=np.ones_like(x),
                colorscale=[[0, rgba_color], [1, rgba_color]],
                hoverinfo='skip',
                showlegend=False,
                name=f'Ellipsoid {i + 1}',
                lighting=dict(ambient=0.95, diffuse=0.3, specular=0.05, roughness=0.8),
                contours=dict(
                    x=dict(show=False),
                    y=dict(show=False),
                    z=dict(show=False)
                )
            ))

            # Add wireframe border around ellipsoid for better visibility
            # Sample points more sparsely for the border
            u_border = np.linspace(0, 2 * np.pi, 20)
            v_border = np.linspace(0, np.pi, 10)

            # Draw longitude lines
            for v_val in v_border:
                x_line = radii[0] * np.cos(u_border) * np.sin(v_val)
                y_line = radii[1] * np.sin(u_border) * np.sin(v_val)
                z_line = radii[2] * np.cos(v_val) * np.ones_like(u_border)

                xyz_line = np.column_stack([x_line, y_line, z_line])
                xyz_line_rot = np.dot(xyz_line, eigvecs.T) + mean

                fig.add_trace(go.Scatter3d(
                    x=xyz_line_rot[:, 0],
                    y=xyz_line_rot[:, 1],
                    z=xyz_line_rot[:, 2],
                    mode='lines',
                    line=dict(color=arch_color, width=3),
                    hoverinfo='skip',
                    showlegend=False
                ))

            # Draw latitude lines
            for u_val in u_border[::2]:  # Every other line to avoid clutter
                x_line = radii[0] * np.cos(u_val) * np.sin(v_border)
                y_line = radii[1] * np.sin(u_val) * np.sin(v_border)
                z_line = radii[2] * np.cos(v_border)

                xyz_line = np.column_stack([x_line, y_line, z_line])
                xyz_line_rot = np.dot(xyz_line, eigvecs.T) + mean

                fig.add_trace(go.Scatter3d(
                    x=xyz_line_rot[:, 0],
                    y=xyz_line_rot[:, 1],
                    z=xyz_line_rot[:, 2],
                    mode='lines',
                    line=dict(color=arch_color, width=3),
                    hoverinfo='skip',
                    showlegend=False
                ))
        print("Done drawing ellipsoids.")

    # === Plot archetypes ===
    n_archetypes = arc.shape[0]
    for i in range(n_archetypes):
        arch_color = ARCHETYPE_PALETTE.get(i + 1, GENERALIST_COLOR)
        fig.add_trace(go.Scatter3d(
            x=[arc[i, 0]], y=[arc[i, 1]], z=[arc[i, 2]],
            mode='markers+text',
            text=[f"A{i + 1}"],
            textposition="top center",
            name=f"Archetype {i + 1}",
            marker=dict(
                size=6,
                color=arch_color,
                line=dict(color='black', width=1.5)
            ),
            textfont=dict(color='black')
        ))

    # === Layout settings ===
    fig.update_layout(
        title=dict(
            text="Interactive 3D PCA with Archetypes",
            font=dict(color='black')
        ),
        paper_bgcolor='white',
        plot_bgcolor='white',
        scene=dict(
            xaxis=dict(
                title=dict(text=f'PC1 ({pc1_var:.1f}%)', font=dict(color='black')),
                backgroundcolor='white',
                gridcolor='lightgray',
                showbackground=True,
                tickfont=dict(color='black')
            ),
            yaxis=dict(
                title=dict(text=f'PC2 ({pc2_var:.1f}%)', font=dict(color='black')),
                backgroundcolor='white',
                gridcolor='lightgray',
                showbackground=True,
                tickfont=dict(color='black')
            ),
            zaxis=dict(
                title=dict(text=f'PC3 ({pc3_var:.1f}%)', font=dict(color='black')),
                backgroundcolor='white',
                gridcolor='lightgray',
                showbackground=True,
                tickfont=dict(color='black')
            ),
            camera=dict(eye=dict(x=1.5, y=1.5, z=1.5))
        ),
        width=1400,
        height=1000,
        legend=dict(
            x=1.02,
            y=0.5,
            font=dict(size=14, color='black'),
            bgcolor='white',
            bordercolor='black',
            borderwidth=2,
            itemsizing='constant',
            tracegroupgap=5
        ),
        font=dict(color='black')
    )

    # === Export or show ===
    if output_html:
        fig.write_html(output_html)
        print(f"Saved interactive plot to {output_html}")
    else:
        fig.show()

def get_covariance_error_matrix(adata, arch_n):
    bootstrap_result = adata.uns["AA_bootstrap"][[model for model in adata.uns["AA_bootstrap"].keys() if model.n_archetypes == arch_n][0]].values
    reshaped_data = np.swapaxes(bootstrap_result[:, :3].reshape(int(bootstrap_result.shape[0]/arch_n), arch_n, 3), 0, 1)
    # 2. Split into Archetypes

    # Reshape to (4_archetypes, 51_bootstraps, 3_dims)
    # This assumes the list is ordered like: [Arch1_run1, Arch1_run2... Arch2_run1...]
    # If it's ordered [Arch1_run1, Arch2_run1...], you'll need to swap axes (see note below).
    # 3. Compute Covariance Matrices
    cov_matrices = []

    for i in range(arch_n):
        # Extract the (51, 3) points for this archetype
        arch_points = np.array(reshaped_data[i], dtype=float)

        # Calculate covariance (rowvar=False because rows are observations/runs)
        # Result is a 3x3 matrix representing the error shape (ellipsoid)
        cov = np.cov(arch_points, rowvar=False)
        cov_matrices.append(cov)
    return cov_matrices
    # cov_matrices is now a list of four 3x3 matrices
    print(f"Computed {len(cov_matrices)} covariance matrices of shape {cov_matrices[0].shape}")
def get_arch_coordinates(adata, n_arch):
    return adata.uns["AA_results"][[model for model in adata.uns["AA_results"].keys() if model.n_archetypes == n_arch][0]]['Z']