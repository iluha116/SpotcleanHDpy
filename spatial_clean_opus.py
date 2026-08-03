"""
SpotCleanHD — Scalable spot-swapping decontamination for 10x Visium HD.

Port of the SpotClean R package (Ni et al., Nat Commun 13, 2971, 2022) to
Python, re-engineered around sparse data structures for Visium HD's millions
of spatial bins.

Key architectural decisions vs. the original R implementation:
    1.  AnnData / scverse integration — raw counts extracted as scipy.sparse.
    2.  cKDTree radius query — never materialise the full n×n distance matrix.
    3.  J·μ refactored to scalar sum(μ) broadcast — no dense ones-matrices.
    4.  B_{g,t,j} 3D tensor collapsed — M-step via 2D sparse matmuls.
"""

from __future__ import annotations

import gc
import logging
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Literal, Optional, Sequence

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.spatial import cKDTree

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1.  Enums & constants
# ---------------------------------------------------------------------------

class KernelType(Enum):
    """Supported spatial kernels for proximal bleeding weights."""
    GAUSSIAN = "gaussian"
    LINEAR   = "linear"
    LAPLACE  = "laplace"
    CAUCHY   = "cauchy"


# Default candidate radii (in units of spot-spacing).  Mirrors
# `candidate_radius = 5 * seq_len(6)` in the R package.
_DEFAULT_CANDIDATE_RADII: tuple[int, ...] = (5, 10, 15, 20, 25, 30)


# ---------------------------------------------------------------------------
# 2.  Configuration dataclass
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SpotCleanConfig:
    """Immutable run-time configuration for :class:`SpotCleanHD`.

    Parameters
    ----------
    candidate_radii : tuple[int, ...]
        Candidate contamination radii to evaluate (in units of inter-spot
        distance). The radius minimising the RSS objective is selected.
    kernel : KernelType
        Spatial kernel applied to pairwise distances before radius cutoff.
    max_iter : int
        Maximum EM iterations.
    tol : float
        Convergence tolerance — max absolute element-wise difference between
        consecutive decontaminated expression matrices.
    gene_cutoff : float
        Quantile threshold on mean tissue-spot expression for gene filtering.
        Set to 0.0 to disable.
    top_high_genes : int
        Maximum number of top-expressed genes considered for variable-gene
        selection before EM.
    mean_expr_cutoff : float
        Genes with mean tissue expression >= this value are always retained.
    n_optim_inits : int
        Number of random restarts for the L-BFGS-B contamination-parameter
        estimator.
    optim_max_iter : int
        Max L-BFGS-B iterations per restart.
    min_genes : int
        Hard floor — raise if fewer genes survive filtering.
    verbose : bool
        Emit progress messages via the ``logging`` module.
    """

    candidate_radii: tuple[int, ...] = _DEFAULT_CANDIDATE_RADII
    kernel: KernelType = KernelType.GAUSSIAN
    max_iter: int = 30
    tol: float = 1.0
    gene_cutoff: float = 0.1
    top_high_genes: int = 5000
    mean_expr_cutoff: float = 1.0
    n_optim_inits: int = 3
    optim_max_iter: int = 100
    min_genes: int = 100
    gene_chunk_size: int = 500
    verbose: bool = True


# ---------------------------------------------------------------------------
# 3.  Result containers
# ---------------------------------------------------------------------------

@dataclass
class ContaminationEstimate:
    """Holds the output of the contamination-parameter estimation step.

    Attributes
    ----------
    bleed_rate : float
        Estimated global bleeding rate *r* ∈ (0, 1].
    distal_rate : float
        Estimated distal fraction *c* ∈ [0.1, 1] of bled-out reads that
        spread uniformly.
    best_radius : int
        Selected contamination radius (spot-distance units).
    sigma : float
        Gaussian bandwidth in the same coordinate units as the input spatial
        coordinates (pixels / µm).
    spot_distance : float
        Estimated inter-spot spacing used to convert radius → σ.
    mu_init : np.ndarray
        1-D initial per-tissue-spot intensity vector (length S).
    rss : float
        Residual sum-of-squares at the optimum.
    """

    bleed_rate: float
    distal_rate: float
    best_radius: int
    sigma: float
    spot_distance: float
    mu_init: np.ndarray
    rss: float


@dataclass
class ProximalGraph:
    """Sparse proximal-bleeding graph built from a cKDTree radius query.

    Attributes
    ----------
    weight_matrix : sp.csc_matrix
        Shape ``(n_tissue, n_total)`` — column-compressed, row-normalised
        Gaussian kernel weights.  Only entries within the radius cutoff are
        stored.  Self-connections (diagonal) are kept, matching the original
        R SpotClean model: bled RNA can return to its origin spot.
    sigma : float
        Bandwidth used for the kernel.
    radius_pixels : float
        Cutoff radius in coordinate units (pixels / µm).
    n_tissue : int
        Number of tissue spots (rows of ``weight_matrix``).
    n_total : int
        Total spots including background (columns of ``weight_matrix``).
    tissue_indices : np.ndarray
        Integer index array mapping row *i* of the weight matrix to the
        global spot index.
    """

    weight_matrix: sp.csc_matrix
    sigma: float
    radius_pixels: float
    n_tissue: int
    n_total: int
    tissue_indices: np.ndarray


@dataclass
class SpotCleanResult:
    """Container returned by :meth:`SpotCleanHD.transform`.

    Attributes
    ----------
    decontaminated : sp.csc_matrix
        Gene × tissue-spot decontaminated expression matrix (sparse).
    bleed_rate : float
        Estimated global bleeding rate.
    distal_rate : float
        Estimated distal contamination fraction.
    contamination_radius : int
        Selected radius (spot-distance units).
    per_spot_contamination : np.ndarray
        Per-tissue-spot estimated contamination fraction.
    arc_score : float
        Ambient RNA Contamination score (model-free lower bound).
    log_likelihoods : list[float]
        Poisson log-likelihood at each EM iteration.
    genes_decontaminated : np.ndarray
        Gene names / indices that went through the EM.
    """

    decontaminated: sp.csc_matrix
    bleed_rate: float
    distal_rate: float
    contamination_radius: int
    per_spot_contamination: np.ndarray
    arc_score: float
    log_likelihoods: list[float] = field(default_factory=list)
    genes_decontaminated: np.ndarray = field(default_factory=lambda: np.array([]))


# ---------------------------------------------------------------------------
# 4.  Kernel functions
# ---------------------------------------------------------------------------

def _gaussian_kernel(distances: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian kernel: exp(-d² / 2σ²)."""
    return np.exp(distances ** 2 / (-2.0 * sigma ** 2))


def _linear_kernel(distances: np.ndarray, sigma: float) -> np.ndarray:
    """Linear kernel: max(0, σ − d).  Bandwidth is doubled internally."""
    s = 2.0 * sigma
    return np.abs(s - np.minimum(distances, s))


def _laplace_kernel(distances: np.ndarray, sigma: float) -> np.ndarray:
    """Laplace kernel: exp(−|d| / σ)."""
    return np.exp(-np.abs(distances) / sigma)


def _cauchy_kernel(distances: np.ndarray, sigma: float) -> np.ndarray:
    """Cauchy kernel: 1 / (1 + d²/σ²)."""
    return 1.0 / (1.0 + distances ** 2 / sigma ** 2)


_KERNEL_DISPATCH: dict = {
    KernelType.GAUSSIAN: _gaussian_kernel,
    KernelType.LINEAR:   _linear_kernel,
    KernelType.LAPLACE:  _laplace_kernel,
    KernelType.CAUCHY:   _cauchy_kernel,
}


# ---------------------------------------------------------------------------
# 5.  SpotCleanHD — main class
# ---------------------------------------------------------------------------

class SpotCleanHD:
    """Decontaminate 10x Visium HD spatial transcriptomics data.

    Implements the SpotClean model (Ni et al. 2022) with sparse-only data
    structures suitable for >1 M spatial bins.

    Follows an **sklearn-style** API:

    .. code-block:: python

        model = SpotCleanHD()
        model.fit(adata)
        adata_clean = model.transform(adata)
        # — or —
        adata_clean = model.fit_transform(adata)

    Parameters
    ----------
    config : SpotCleanConfig, optional
        Run-time configuration.  Defaults to :class:`SpotCleanConfig` with
        all defaults.

    Notes
    -----
    **Algebraic substitutions for Visium HD scalability**

    *Constraint 3 — Distal contamination (J·μ refactoring):*
    The R code instantiates ``I1_yy = matrix(1, S, S)`` and ``I1_y =
    matrix(1, n, S)`` to compute the distal term ``λ₂/N · J · μ``.  For
    Visium HD (S ~ 500k, n ~ 1M) these are catastrophic.  The product
    ``J · μ`` where J is an all-ones matrix simply equals ``sum(μ)``
    broadcast to every row.  We therefore replace every occurrence of
    ``I1_yy @ μ`` with ``np.sum(μ) * np.ones_like(…)`` — or, even better,
    never materialise the ones-vector at all and fold the scalar
    ``distal_rate / n_spots * sum(μ)`` directly into the arithmetic that
    needs it.  In the AᵀA Hessian (used by the RSS optimizer), the term
    ``r·c·(2 − r·c)/N · I1_yy`` becomes a rank-1 update
    ``(r·c·(2−r·c)/N) · 1·1ᵀ`` which can be applied via the matrix-vector
    identity ``(1·1ᵀ)x = sum(x) · 1`` without forming the S×S dense matrix.

    *Constraint 4 — 3D tensor collapse (B_{g,t,j}):*
    The E-step conceptually defines a G×S×n tensor B where B[g,t,j] is the
    expected reads of gene g at spot j originating from tissue spot t.  The
    R code avoids the full tensor by looping over genes, but still forms
    S×n intermediates per gene.  We collapse further: the M-step only needs
    the *marginals* of B.  Specifically, ``μ_new = S_ + C_`` where
    ``S_ = (1−r)·Y_tissue·μ / η_tissue`` (element-wise, G×S) and
    ``C_ = μ · r · [(1−c)·(Y/η)·Wᵀ + (c/N)·rowSums(Y/η)]``.  Both are
    computed as 2-D sparse matrix products across *all genes at once* —
    ``(Y/η) @ Wᵀ`` is a (G×n) × (n×S) sparse matmul, and
    ``rowSums(Y/η)`` is a G-length vector broadcast.  No 3-D object is
    ever instantiated.
    """

    # ---- construction ----

    def __init__(self, config: SpotCleanConfig | None = None) -> None:
        self.config: SpotCleanConfig = config or SpotCleanConfig()

        # Populated by fit()
        self._is_fitted: bool = False
        self._contamination: ContaminationEstimate | None = None
        self._proximal_graph: ProximalGraph | None = None
        self._gene_mask: np.ndarray | None = None       # bool mask, length G
        self._gene_names: np.ndarray | None = None       # str array, length G_kept
        self._arc_score: float | None = None

    # ---- public API ----

    def fit(self, adata: "anndata.AnnData") -> "SpotCleanHD":
        """Estimate contamination parameters from *adata*.

        Steps:
            1. Validate the AnnData object and extract sparse counts.
            2. Build the proximal graph via cKDTree for each candidate radius.
            3. Estimate (r, c, radius) by minimising RSS on total counts.

        Parameters
        ----------
        adata : anndata.AnnData
            Must contain:
            -   ``adata.X`` or ``adata.raw.X`` — raw UMI counts (sparse).
            -   ``adata.obsm['spatial']`` — 2-D spatial coordinates.
            -   ``adata.obs['in_tissue']`` — boolean tissue / background flag.

        Returns
        -------
        self
        """
        # Step 1: validate + extract
        counts, coords, tissue_mask = self._validate_and_extract(adata)

        n_total = counts.shape[0]   # spots
        n_genes = counts.shape[1]   # genes
        tissue_idx = np.flatnonzero(tissue_mask)

        if self.config.verbose:
            logger.info(
                "Input: %d spots (%d tissue, %d background), %d genes",
                n_total, tissue_idx.size, n_total - tissue_idx.size, n_genes,
            )

        # Step 2: gene filtering
        self._gene_mask, self._gene_names = self._filter_genes(
            counts, tissue_idx, adata.var_names.to_numpy(),
        )

        # Step 3: ARC score
        self._arc_score = self._compute_arc_score(counts, tissue_mask)

        # Step 4: estimate inter-spot distance
        spot_distance = self._estimate_spot_distance(coords)

        # Step 5: for each candidate radius, build proximal graph & estimate
        #         contamination parameters, keep the best.
        self._contamination, self._proximal_graph = (
            self._estimate_contamination_parameters(
                counts, coords, tissue_idx, spot_distance,
            )
        )

        self._is_fitted = True
        return self

    def transform(self, adata: "anndata.AnnData") -> "anndata.AnnData":
        """Decontaminate *adata* using parameters learned by :meth:`fit`.

        Parameters
        ----------
        adata : anndata.AnnData
            Same object (or compatible) as passed to :meth:`fit`.

        Returns
        -------
        anndata.AnnData
            A *new* AnnData containing only tissue spots with
            decontaminated expression in ``.X``.

        Raises
        ------
        RuntimeError
            If :meth:`fit` has not been called.
        """
        if not self._is_fitted:
            raise RuntimeError("Call .fit(adata) before .transform(adata).")

        counts, _, tissue_mask = self._validate_and_extract(adata)
        tissue_idx = np.flatnonzero(tissue_mask)

        # Run EM decontamination
        result = self._run_em(counts, tissue_idx)
        return result

    def fit_transform(self, adata: "anndata.AnnData") -> "anndata.AnnData":
        """Convenience: ``fit`` then ``transform`` on the same data."""
        return self.fit(adata).transform(adata)

    # ------------------------------------------------------------------
    # 6.  Input validation & sparse extraction (IMPLEMENTED)
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_and_extract(
        adata: "anndata.AnnData",
    ) -> tuple[sp.csc_matrix, np.ndarray, np.ndarray]:
        """Validate an AnnData object and extract core arrays.

        Returns
        -------
        counts : scipy.sparse.csc_matrix
            Raw UMI counts, shape ``(n_spots, n_genes)``, in CSC format for
            efficient column (gene) slicing.
        coords : np.ndarray
            2-D spatial coordinates, shape ``(n_spots, 2)``, float64.
        tissue_mask : np.ndarray
            Boolean array, shape ``(n_spots,)``.  ``True`` ⇒ tissue spot.

        Raises
        ------
        TypeError / ValueError
            On missing or malformed inputs.
        """
        try:
            import anndata  # noqa: F811 — deferred import
        except ImportError as exc:
            raise ImportError(
                "SpotCleanHD requires `anndata`.  Install via: "
                "pip install anndata"
            ) from exc

        if not isinstance(adata, anndata.AnnData):
            raise TypeError(
                f"Expected anndata.AnnData, got {type(adata).__name__}."
            )

        # --- counts -------------------------------------------------------
        raw_X = adata.raw.X if adata.raw is not None else adata.X
        if raw_X is None:
            raise ValueError(
                "No count matrix found.  Provide counts in `adata.X` or "
                "`adata.raw.X`."
            )

        # Coerce to CSC sparse regardless of input format.
        if sp.issparse(raw_X):
            counts = sp.csc_matrix(raw_X)
        elif isinstance(raw_X, np.ndarray):
            warnings.warn(
                "Dense count matrix detected — converting to sparse CSC.  "
                "For Visium HD datasets this may use significant memory.",
                UserWarning,
                stacklevel=2,
            )
            counts = sp.csc_matrix(raw_X)
        else:
            raise TypeError(
                f"Unsupported count matrix type: {type(raw_X).__name__}.  "
                "Expected scipy.sparse or numpy.ndarray."
            )

        if counts.shape[0] == 0 or counts.shape[1] == 0:
            raise ValueError(
                f"Count matrix is empty: shape {counts.shape}."
            )

        # Ensure integer or float (anndata sometimes stores float32).
        if not np.issubdtype(counts.dtype, np.number):
            raise TypeError(
                f"Count matrix dtype {counts.dtype} is not numeric."
            )

        # --- spatial coordinates ------------------------------------------
        if "spatial" not in adata.obsm:
            raise ValueError(
                "`adata.obsm['spatial']` is required.  Provide a 2-D array "
                "of spatial coordinates (e.g., pixel positions)."
            )
        coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
        if coords.ndim != 2 or coords.shape[1] != 2:
            raise ValueError(
                f"Spatial coordinates must be (n_spots, 2), got "
                f"{coords.shape}."
            )
        if coords.shape[0] != counts.shape[0]:
            raise ValueError(
                f"Coordinate rows ({coords.shape[0]}) ≠ count matrix rows "
                f"({counts.shape[0]})."
            )

        # --- tissue mask --------------------------------------------------
        if "in_tissue" not in adata.obs.columns:
            raise ValueError(
                "`adata.obs['in_tissue']` column is required.  Must be "
                "boolean or 0/1 integer indicating tissue spots."
            )
        tissue_raw = adata.obs["in_tissue"].values
        # Accept bool, int (0/1), or categorical
        tissue_mask = np.asarray(tissue_raw, dtype=bool)

        n_tissue = tissue_mask.sum()
        n_bg = (~tissue_mask).sum()
        if n_tissue == 0:
            raise ValueError("No tissue spots found (all in_tissue == False).")
        if n_bg == 0:
            raise ValueError(
                "No background spots found.  SpotClean requires background "
                "spots to estimate contamination parameters."
            )
        bg_frac = n_bg / tissue_mask.size
        if bg_frac < 0.05:
            warnings.warn(
                f"Only {bg_frac:.1%} of spots are background.  SpotClean "
                "works best with ≥25% background spots.",
                UserWarning,
                stacklevel=2,
            )

        return counts, coords, tissue_mask

    # ------------------------------------------------------------------
    # 7.  cKDTree proximal graph builder (IMPLEMENTED)
    # ------------------------------------------------------------------

    def _build_proximal_graph(
        self,
        coords: np.ndarray,
        tissue_idx: np.ndarray,
        radius_pixels: float,
        sigma: float,
    ) -> ProximalGraph:
        """Build a sparse proximal-bleeding weight matrix via cKDTree.

        This replaces the R code's catastrophic ``dist()`` + dense Gaussian
        matrix with a radius-bounded spatial query.

        Algorithm
        ---------
        1.  Build a cKDTree over *all* spot coordinates.
        2.  For each tissue spot, ``query_ball_point`` within
            ``radius_pixels`` returns only nearby indices.
        3.  Apply the kernel function to computed distances.
        4.  Assemble a sparse CSC matrix ``W`` of shape
            ``(n_tissue, n_total)``.
        5.  (Self-connections kept — matches original R SpotClean.)
        6.  Row-normalise so each tissue spot's outgoing weights sum to 1.

        Parameters
        ----------
        coords : ndarray, shape (n_total, 2)
        tissue_idx : ndarray of int
            Global indices of tissue spots.
        radius_pixels : float
            Cutoff radius in coordinate units.
        sigma : float
            Kernel bandwidth in coordinate units.

        Returns
        -------
        ProximalGraph
        """
        n_total = coords.shape[0]
        n_tissue = tissue_idx.size
        kernel_fn = _KERNEL_DISPATCH[self.config.kernel]

        # 1.  Spatial index over ALL spots
        tree = cKDTree(coords)

        # 2.  Query: for each tissue spot, find neighbours within radius
        tissue_coords = coords[tissue_idx]  # (n_tissue, 2)

        # query_ball_point returns list-of-lists; switch to
        # query_ball_tree for potentially better performance on large n.
        tissue_tree = cKDTree(tissue_coords)
        # We query the *full* tree from tissue coordinates.
        neighbour_lists = tree.query_ball_point(tissue_coords, r=radius_pixels)

        # 3-4.  Build COO arrays for sparse matrix
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        data: list[np.ndarray] = []

        for i, (nbrs, t_coord) in enumerate(
            zip(neighbour_lists, tissue_coords)
        ):
            nbrs = np.asarray(nbrs, dtype=np.intp)
            if nbrs.size == 0:
                continue

            # Euclidean distances to remaining neighbours
            dists = np.linalg.norm(coords[nbrs] - t_coord, axis=1)

            # Apply kernel
            weights = kernel_fn(dists, sigma)

            rows.append(np.full(nbrs.size, i, dtype=np.intp))
            cols.append(nbrs)
            data.append(weights)

        if len(rows) == 0:
            warnings.warn(
                f"Proximal graph is empty at radius={radius_pixels:.1f}, "
                f"sigma={sigma:.1f}.  All weights are zero.",
                UserWarning,
                stacklevel=2,
            )
            W = sp.csc_matrix((n_tissue, n_total), dtype=np.float64)
            return ProximalGraph(
                weight_matrix=W,
                sigma=sigma,
                radius_pixels=radius_pixels,
                n_tissue=n_tissue,
                n_total=n_total,
                tissue_indices=tissue_idx,
            )

        row_arr = np.concatenate(rows)
        col_arr = np.concatenate(cols)
        data_arr = np.concatenate(data)

        # 5.  Assemble sparse matrix (CSR first for efficient row ops)
        W_csr = sp.csr_matrix(
            (data_arr, (row_arr, col_arr)),
            shape=(n_tissue, n_total),
            dtype=np.float64,
        )

        # 6.  Row-normalise (each tissue spot's outgoing weights sum to 1)
        row_sums = np.asarray(W_csr.sum(axis=1)).ravel()
        row_sums[row_sums == 0] = 1.0  # guard against isolated spots
        # Efficient in-place row scaling for CSR
        W_csr = sp.diags(1.0 / row_sums) @ W_csr

        # Convert to CSC for downstream column-oriented operations
        W_csc = W_csr.tocsc()

        if self.config.verbose:
            nnz = W_csc.nnz
            density = nnz / (n_tissue * n_total) if n_total > 0 else 0
            logger.info(
                "Proximal graph: %d tissue → %d total, nnz=%d (%.2e density), "
                "radius=%.1f, σ=%.1f",
                n_tissue, n_total, nnz, density, radius_pixels, sigma,
            )

        return ProximalGraph(
            weight_matrix=W_csc,
            sigma=sigma,
            radius_pixels=radius_pixels,
            n_tissue=n_tissue,
            n_total=n_total,
            tissue_indices=tissue_idx,
        )

    # ------------------------------------------------------------------
    # 8.  Helper — inter-spot distance estimator
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_spot_distance(coords: np.ndarray) -> float:
        """Estimate the median nearest-neighbour distance.

        Uses a cKDTree for O(n log n) performance instead of the R code's
        full distance matrix.

        Parameters
        ----------
        coords : ndarray, shape (n, 2)

        Returns
        -------
        float
            Median nearest-neighbour Euclidean distance.
        """
        tree = cKDTree(coords)
        # k=2: first neighbour is self (distance 0), second is true NN
        dists, _ = tree.query(coords, k=2)
        nn_dists = dists[:, 1]  # second column = nearest non-self neighbour
        return float(np.median(nn_dists))

    # ------------------------------------------------------------------
    # 9.  Helper — gene filtering
    # ------------------------------------------------------------------

    def _filter_genes(
        self,
        counts: sp.csc_matrix,
        tissue_idx: np.ndarray,
        var_names: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select genes for EM decontamination.

        Mirrors ``keepHighGene()`` from the R package:
            1. Rank by mean expression in tissue spots.
            2. Keep top ``top_high_genes``.
            3. Among those, retain genes with mean ≥ ``mean_expr_cutoff``.
            4. Ensure at least ``min_genes`` survive.

        Parameters
        ----------
        counts : csc_matrix, shape (n_spots, n_genes)
        tissue_idx : ndarray of int
        var_names : ndarray of str, length n_genes

        Returns
        -------
        gene_mask : ndarray of bool, shape (n_genes,)
            ``True`` for genes entering EM.
        gene_names : ndarray of str
            Names of selected genes.
        """
        n_genes = counts.shape[1]

        # Mean expression per gene across tissue spots only
        tissue_counts = counts[tissue_idx, :]  # (n_tissue, n_genes)
        mean_expr = np.asarray(tissue_counts.mean(axis=0)).ravel()

        # Rank descending
        rank_order = np.argsort(-mean_expr)
        top_k = min(self.config.top_high_genes, n_genes)
        top_idx = rank_order[:top_k]

        # Within top-k, keep genes above mean cutoff
        mask = np.zeros(n_genes, dtype=bool)
        above_cutoff = mean_expr[top_idx] >= self.config.mean_expr_cutoff
        mask[top_idx[above_cutoff]] = True

        # Fallback: if too few pass, just take the top min_genes
        if mask.sum() < self.config.min_genes:
            n_take = min(self.config.min_genes, n_genes)
            mask[:] = False
            mask[rank_order[:n_take]] = True
            if self.config.verbose:
                logger.warning(
                    "Only %d genes passed filter; falling back to top %d.",
                    above_cutoff.sum(), n_take,
                )

        if self.config.verbose:
            logger.info(
                "Gene filtering: %d / %d genes selected for EM.",
                mask.sum(), n_genes,
            )

        return mask, var_names[mask]

    # ------------------------------------------------------------------
    # 10.  Helper — ARC score
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_arc_score(
        counts: sp.csc_matrix,
        tissue_mask: np.ndarray,
    ) -> float:
        """Compute the Ambient RNA Contamination (ARC) score.

        ARC = (total_bg_UMI / n_total_spots) / mean_tissue_UMI

        This is a model-free lower bound on the fraction of observed reads
        attributable to contamination.
        """
        total_per_spot = np.asarray(counts.sum(axis=1)).ravel()
        bg_total = total_per_spot[~tissue_mask].sum()
        tissue_mean = total_per_spot[tissue_mask].mean()
        n_total = counts.shape[0]

        arc = (bg_total / n_total) / tissue_mean if tissue_mean > 0 else 0.0
        logger.info("ARC score (ambient RNA contamination): %.4f", arc)
        return float(arc)

    # ------------------------------------------------------------------
    # 11.  Contamination parameter estimation (SKELETON)
    # ------------------------------------------------------------------

    def _estimate_contamination_parameters(
        self,
        counts: sp.csc_matrix,
        coords: np.ndarray,
        tissue_idx: np.ndarray,
        spot_distance: float,
    ) -> tuple[ContaminationEstimate, ProximalGraph]:
        """Estimate (bleed_rate, distal_rate, radius) via RSS minimisation.

        For each candidate radius we:
            1.  Convert radius → σ = radius × spot_distance / 2.
            2.  Build the sparse proximal graph via cKDTree.
            3.  Pre-compute WᵀW, Wᵧᵧ + Wᵧᵧᵀ, Wᵀz, and the scalar I1ᵀz
                (the J·μ refactoring — see Notes).
            4.  Solve the RSS objective with L-BFGS-B (3 random restarts).
        The radius yielding the minimum RSS is selected.

        Notes — J·μ refactoring
        -----------------------
        The R code pre-computes ``I1_yy = matrix(1, S, S)`` and
        ``I1tZ = crossprod(I1_y, obs_exp)`` which both scale as O(S²) or
        O(S·N).  We observe:

        *   ``I1_yy @ x = sum(x) · 1``  (the all-ones matrix times a
            vector equals the sum broadcast).  So every occurrence of
            ``I1_yy[nz, nz] @ x_coef`` becomes
            ``np.sum(x_coef) * np.ones(len(nz))``.

        *   ``I1tZ = crossprod(matrix(1, N, S), obs_exp)`` yields a
            length-S vector where every element equals ``sum(obs_exp)``.
            We store this as a scalar and broadcast.

        Returns
        -------
        ContaminationEstimate, ProximalGraph
        """
        n_total: int = counts.shape[0]
        n_tissue: int = tissue_idx.size

        # 1. Total counts per spot across filtered genes (1-D observation)
        gene_mask = self._gene_mask
        assert gene_mask is not None
        counts_filtered = counts[:, gene_mask]  # (n_total, G_kept)
        obs_exp: np.ndarray = np.asarray(
            counts_filtered.sum(axis=1)
        ).ravel().astype(np.float64)             # length n_total

        bg_idx = np.setdiff1d(np.arange(n_total), tissue_idx)
        obs_ts: np.ndarray = obs_exp[tissue_idx]            # length S
        nonzero_pos: np.ndarray = np.flatnonzero(obs_ts > 0)  # indices into obs_ts
        S_nz: int = nonzero_pos.size

        # ---- scalar I1tZ: every element is sum(obs_exp) ----
        sum_obs: float = float(obs_exp.sum())
        I1tZ_scalar: float = sum_obs  # replaces crossprod(I1_y, obs_exp)[k] ∀ k

        # ---- initial value estimation ----
        bg_counts: np.ndarray = obs_exp[bg_idx]
        bleed_rate_init: float = float(
            bg_counts.sum() / bg_counts.size * n_total / sum_obs
        ) if sum_obs > 0 else 0.3

        q25, q50 = np.percentile(bg_counts, [25, 50]) if bg_counts.size > 0 else (0.0, 0.0)
        bg_trim_mask = (bg_counts >= q25) & (bg_counts <= q50)
        uniform_cont: float = float(bg_counts[bg_trim_mask].mean()) if bg_trim_mask.any() else 0.0
        bg_sum: float = float(bg_counts.sum())
        distal_rate_init: float = min(
            uniform_cont / bg_sum * bg_counts.size if bg_sum > 0 else 0.3,
            0.5,
        )

        bleed_lower: float = float(bg_sum / sum_obs) if sum_obs > 0 else 0.01

        mu_init_full: np.ndarray = obs_ts[nonzero_pos].copy()
        if mu_init_full.sum() > 0:
            mu_init_full *= sum_obs / mu_init_full.sum()

        candidate_inits: list[tuple[float, float]] = [
            (max(bleed_rate_init, 0.1), max(distal_rate_init, 0.1)),
            (0.3, 0.3),
            (0.5, 0.3),
        ]

        # ================================================================
        # Helper closures — fully sparse matvec (HD-safe)
        # ================================================================
        # Instead of pre-computing the dense S'×S' matrices WtW and
        # Wyy+Wyy.T (which OOM at HD scale), we decompose every
        # Hessian-vector product into successive sparse matvecs:
        #
        #   (WᵀW)μ  =  W @ (Wᵀ @ μ_full)     — two sparse matvecs
        #   (Wᵧᵧ+Wᵧᵧᵀ)μ  =  Wᵧᵧ@μ_full + Wᵧᵧᵀ@μ_full
        #
        # where μ_full is the S-length vector with zeros at zero-count
        # spots and the optimisation variable at nonzero_pos.
        #
        # The closures capture: obs_ts, nonzero_pos, n_total, n_tissue,
        # I1tZ_scalar, and the per-radius sparse matrices W_csr, W_yy_csr,
        # W_yy_T_csr, and the dense WtZ_nz vector.

        def _sparse_WtW_matvec(
            mu_nz: np.ndarray,
            W_csr: sp.csr_matrix,
        ) -> np.ndarray:
            """Compute (WᵀW)μ = W·(Wᵀ·μ_full) as two sparse matvecs.

            Avoids forming the S×S dense WᵀW entirely.
            """
            mu_full = np.zeros(n_tissue, dtype=np.float64)
            mu_full[nonzero_pos] = mu_nz
            Wt_mu = W_csr.T @ mu_full     # (N,)  sparse matvec
            WtW_mu = W_csr @ Wt_mu        # (S,)  sparse matvec
            return WtW_mu[nonzero_pos]

        def _sparse_Wyy_sym_matvec(
            mu_nz: np.ndarray,
            W_yy_csr: sp.csr_matrix,
            W_yy_T_csr: sp.csr_matrix,
        ) -> np.ndarray:
            """Compute (Wᵧᵧ + Wᵧᵧᵀ)μ as two sparse matvecs."""
            mu_full = np.zeros(n_tissue, dtype=np.float64)
            mu_full[nonzero_pos] = mu_nz
            return (
                (W_yy_csr @ mu_full)[nonzero_pos]
                + (W_yy_T_csr @ mu_full)[nonzero_pos]
            )

        def _ata_matvec(
            r: float, c: float, mu: np.ndarray,
            W_csr: sp.csr_matrix,
            W_yy_csr: sp.csr_matrix,
            W_yy_T_csr: sp.csr_matrix,
        ) -> np.ndarray:
            """Compute (AᵀA) @ μ  without any S×S dense matrix.

            AᵀA = (1−r)²·I + r²(1−c)²·WᵀW + r(1−r)(1−c)·(Wᵧᵧ+Wᵧᵧᵀ)
                  + r·c·(2−r·c)/N · 1·1ᵀ
            """
            result = (1 - r) ** 2 * mu                                       # I term
            result += r ** 2 * (1 - c) ** 2 * _sparse_WtW_matvec(mu, W_csr)  # WᵀW term
            result += r * (1 - r) * (1 - c) * _sparse_Wyy_sym_matvec(
                mu, W_yy_csr, W_yy_T_csr,
            )                                                                # Wᵧᵧ term
            result += r * c * (2 - r * c) / n_total * np.sum(mu)             # J term
            return result

        def _atz_vec(
            r: float, c: float, WtZ_nz: np.ndarray,
        ) -> np.ndarray:
            """Compute Aᵀz without I1_y.

            Aᵀz = (1−r)·z_tissue + r(1−c)·Wᵀz + r·c/N · sum(z)
            """
            result = (1 - r) * obs_ts[nonzero_pos]
            result += r * (1 - c) * WtZ_nz
            result += r * c / n_total * I1tZ_scalar
            return result

        def _fn(
            x: np.ndarray,
            W_csr: sp.csr_matrix,
            W_yy_csr: sp.csr_matrix,
            W_yy_T_csr: sp.csr_matrix,
            WtZ_nz: np.ndarray,
        ) -> float:
            """RSS objective: μᵀ(AᵀA)μ − 2(Aᵀz)ᵀμ."""
            r, c = x[0], x[1]
            mu = x[2:]
            ata_mu = _ata_matvec(r, c, mu, W_csr, W_yy_csr, W_yy_T_csr)
            atz = _atz_vec(r, c, WtZ_nz)
            return float(mu @ ata_mu - 2.0 * atz @ mu)

        def _grad(
            x: np.ndarray,
            W_csr: sp.csr_matrix,
            W_yy_csr: sp.csr_matrix,
            W_yy_T_csr: sp.csr_matrix,
            WtZ_nz: np.ndarray,
        ) -> np.ndarray:
            """Analytical gradient of the RSS objective."""
            r, c = x[0], x[1]
            mu = x[2:]
            sum_mu = np.sum(mu)
            obs_nz = obs_ts[nonzero_pos]

            # Pre-compute the two expensive matvecs (reused in objective
            # gradient and the parameter gradients)
            WtW_mu = _sparse_WtW_matvec(mu, W_csr)
            Wyy_sym_mu = _sparse_Wyy_sym_matvec(
                mu, W_yy_csr, W_yy_T_csr,
            )

            # ∂f/∂μ = 2·(AᵀA)·μ − 2·Aᵀz
            ata_mu = (
                (1 - r) ** 2 * mu
                + r ** 2 * (1 - c) ** 2 * WtW_mu
                + r * (1 - r) * (1 - c) * Wyy_sym_mu
                + r * c * (2 - r * c) / n_total * sum_mu
            )
            g_mu = 2.0 * ata_mu - 2.0 * _atz_vec(r, c, WtZ_nz)

            # ∂(AᵀA)/∂r · μ
            dAtA_dr_mu = (
                2.0 * (r - 1) * mu
                + 2.0 * r * (1 - c) ** 2 * WtW_mu
                + (1 - 2 * r) * (1 - c) * Wyy_sym_mu
                + 2.0 * (c - r * c ** 2) / n_total * sum_mu
            )
            dAtZ_dr = (1 - c) * WtZ_nz + c / n_total * I1tZ_scalar - obs_nz
            g_r = float(mu @ dAtA_dr_mu - 2.0 * dAtZ_dr @ mu)

            # ∂(AᵀA)/∂c · μ
            dAtA_dc_mu = (
                2.0 * r ** 2 * (c - 1) * WtW_mu
                + r * (r - 1) * Wyy_sym_mu
                + 2.0 * (r - r ** 2 * c) / n_total * sum_mu
            )
            dAtZ_dc = r / n_total * I1tZ_scalar - r * WtZ_nz
            g_c = float(mu @ dAtA_dc_mu - 2.0 * dAtZ_dc @ mu)

            return np.concatenate([[g_r, g_c], g_mu])

        # ================================================================
        # Iterate over candidate radii
        # ================================================================
        best_rss: float = np.inf
        best_params: tuple[float, float, np.ndarray] | None = None
        best_radius_val: int = 0
        best_graph: ProximalGraph | None = None
        best_sigma: float = 0.0

        for radius in self.config.candidate_radii:
            sigma = radius * spot_distance / 2.0
            radius_pixels = radius * spot_distance

            # Build sparse proximal graph for this radius
            graph = self._build_proximal_graph(
                coords, tissue_idx, radius_pixels, sigma,
            )
            W = graph.weight_matrix  # (n_tissue × n_total) CSC, row-normalised

            # W_y in R is (n_total × n_tissue) = Wᵀ here.
            # Our W is already (n_tissue × n_total), so:
            #   W_y (R style, n_total × n_tissue) = W.T
            #   W_yy (R style, n_tissue × n_tissue) = W_y[ts_idx, :] = W.T[ts_idx, :]
            # But W.T[ts_idx, :] = W[:, ts_idx].T — let's just work in sparse.

            # WtW = W_y.T @ W_y = W @ W.T — but that's (n_tissue × n_tissue)
            # Wait, let me re-derive:
            # R: W_y shape (N × S). W_y = t(slide_weight[ts_idx,]/rowSums(...))
            #    So W_y[j, t] = normalised weight from tissue t to spot j.
            # R: WtW = crossprod(W_y) = W_y^T @ W_y, shape (S × S).
            # Our W shape (S × N) where W[t, j] = normalised weight from t to j.
            # So W_y (R) = W.T (ours).  WtW (R) = W_y^T @ W_y = W @ W^T.

            # W_yy (R) = W_y[ts_idx, :], shape (S × S).
            # W_y[ts_idx, :] means: for each tissue spot j (as a receiver),
            # the weight from tissue spot t (as a source).
            # W_y[ts_idx, t] = W[t, ts_idx[j]]... Actually W_yy is the
            # tissue-to-tissue submatrix of W_y.
            # W_yy = W_y[tissue_idx, :] = W.T[tissue_idx, :] = W[:, tissue_idx].T
            # Equivalently: W_yy[j, t] = W[t, tissue_idx[j]]

            W_csr = W.tocsr()  # for efficient matvec
            # W_yy: shape (S × S) sparse.  Stays sparse — never densified.
            W_yy_csr = W_csr[:, tissue_idx].T.tocsr()
            W_yy_T_csr = W_yy_csr.T.tocsr()

            # NOTE: We no longer form the S×S products WtW or Wyy+Wyy.T.
            # Every Hessian-vector product is decomposed into successive
            # sparse matvecs inside the closures (see _sparse_WtW_matvec).

            # WtZ = W_y^T @ obs_exp = W @ obs_exp, shape (S,)
            WtZ = np.asarray(W_csr @ obs_exp).ravel()
            WtZ_nz = WtZ[nonzero_pos]

            # ---- L-BFGS-B with multiple restarts ----
            lower = np.zeros(S_nz + 2)
            lower[0] = max(bleed_lower, 1e-6)
            lower[1] = 0.1
            # mu lower = 0

            upper = np.full(S_nz + 2, np.inf)
            upper[0] = 1.0
            upper[1] = 1.0

            radius_best_rss = np.inf
            radius_best_result = None

            for r_init, c_init in candidate_inits:
                x0 = np.concatenate([[r_init, c_init], mu_init_full])
                try:
                    res = minimize(
                        _fn, x0,
                        jac=_grad,
                        method="L-BFGS-B",
                        bounds=list(zip(lower, upper)),
                        args=(W_csr, W_yy_csr, W_yy_T_csr, WtZ_nz),
                        options={"maxiter": self.config.optim_max_iter},
                    )
                    if res.fun < radius_best_rss:
                        radius_best_rss = res.fun
                        radius_best_result = res
                except Exception as exc:
                    logger.debug(
                        "L-BFGS-B failed for radius=%d, init=(%.2f, %.2f): %s",
                        radius, r_init, c_init, exc,
                    )

            if radius_best_result is not None and radius_best_rss < best_rss:
                best_rss = radius_best_rss
                best_params = (
                    radius_best_result.x[0],   # bleed_rate
                    radius_best_result.x[1],   # distal_rate
                    radius_best_result.x[2:],  # mu (nonzero subset)
                )
                best_radius_val = radius
                best_graph = graph
                best_sigma = sigma

            if self.config.verbose:
                rss_str = f"{radius_best_rss:.2f}" if radius_best_result else "FAILED"
                logger.info(
                    "  Radius %2d (σ=%.1f): RSS=%s", radius, sigma, rss_str,
                )

            # Free per-radius sparse matrices
            del W_csr, W_yy_csr, W_yy_T_csr, WtZ_nz
            gc.collect()

        if best_params is None:
            raise RuntimeError(
                "All L-BFGS-B optimisations failed across all candidate radii."
            )

        bleed_rate, distal_rate, mu_nz = best_params

        # Expand μ back to full tissue-spot vector
        mu_full = np.zeros(n_tissue, dtype=np.float64)
        mu_full[nonzero_pos] = mu_nz

        if self.config.verbose:
            logger.info(
                "Selected radius=%d, bleed_rate=%.4f, distal_rate=%.4f, RSS=%.2f",
                best_radius_val, bleed_rate, distal_rate, best_rss,
            )

        estimate = ContaminationEstimate(
            bleed_rate=float(bleed_rate),
            distal_rate=float(distal_rate),
            best_radius=best_radius_val,
            sigma=best_sigma,
            spot_distance=spot_distance,
            mu_init=mu_full,
            rss=float(best_rss),
        )

        assert best_graph is not None
        return estimate, best_graph

    # ------------------------------------------------------------------
    # 12.  EM decontamination loop (IMPLEMENTED)
    # ------------------------------------------------------------------

    def _run_em(
        self,
        counts: sp.csc_matrix,
        tissue_idx: np.ndarray,
    ) -> "anndata.AnnData":
        """Run the chunked EM decontamination loop.

        Processes genes in batches of ``config.gene_chunk_size`` to bound
        peak memory at O(chunk_size × n_total) dense.

        3D tensor avoidance
        --------------------
        B_{g,t,j} is never instantiated.  The M-step update is:

            μ_new = S_ + C_

        where (all shapes are chunk_G × S, computed as 2-D operations):

        *   S_ = (1−r) · Y_tissue ⊙ μ / η_tissue   (element-wise)
        *   C_ = μ ⊙ [r(1−c) · (Y/η) @ Wᵀ + r·c/N · ∑ⱼ(Y/η)]
                      ↑ sparse matmul ↑       ↑ scalar broadcast ↑

        Returns
        -------
        anndata.AnnData
            Tissue-only AnnData with decontaminated counts in ``.X``.
        """
        import anndata as ad

        assert self._contamination is not None
        assert self._proximal_graph is not None
        assert self._gene_mask is not None

        r: float = self._contamination.bleed_rate
        c: float = self._contamination.distal_rate
        W: sp.csc_matrix = self._proximal_graph.weight_matrix  # (S × N) row-normalised

        n_total: int = counts.shape[0]
        n_genes_all: int = counts.shape[1]
        n_tissue: int = tissue_idx.size
        gene_mask: np.ndarray = self._gene_mask

        gene_keep_idx: np.ndarray = np.flatnonzero(gene_mask)
        gene_notkeep_idx: np.ndarray = np.flatnonzero(~gene_mask)
        G_keep: int = gene_keep_idx.size

        # ---- Pre-compute the bleed weight matrix (sparse) ----
        # bleed_weight_mat = r * (c/N + (1-c)*W)
        # Shape: (S × N).  The c/N term adds a uniform baseline to every
        # entry of W, but we keep W sparse and add the dense part only
        # when computing η (via scalar broadcast), to avoid densifying W.
        #
        # Instead of forming bleed_weight_mat explicitly (which would be
        # dense due to the c/N floor), we decompose η computation:
        #
        #   η = μ @ [r*(1-c)*W]  +  r*c/N * sum_over_tissue(μ, axis=0→broadcast)
        #       ↑ sparse matmul ↑    ↑ scalar per gene, broadcast to N ↑
        #
        # This keeps the core matmul sparse.

        r_prox: float = r * (1.0 - c)     # proximal bleeding coefficient
        r_dist_over_N: float = r * c / n_total  # distal coefficient per spot

        # Sparse proximal weight scaled by r*(1-c): shape (S × N)
        W_scaled_csr: sp.csr_matrix = (r_prox * W).tocsr()
        # W transposed for the C_ computation: (N × S)
        W_T_csc: sp.csc_matrix = W.T.tocsc()

        # ---- Chunk gene indices ----
        chunk_size: int = self.config.gene_chunk_size
        n_chunks: int = int(np.ceil(G_keep / chunk_size))

        # Pre-allocate the output container in LIL for efficient row assignment
        # Final output shape: (n_tissue, n_genes_all) — all genes, tissue spots only
        result_lil: sp.lil_matrix = sp.lil_matrix(
            (n_tissue, n_genes_all), dtype=np.float64,
        )

        all_loglh: list[float] = []

        if self.config.verbose:
            logger.info(
                "EM: %d genes in %d chunks of ≤%d, %d tissue spots, "
                "r=%.4f, c=%.4f, max_iter=%d, tol=%.2f",
                G_keep, n_chunks, chunk_size, n_tissue,
                r, c, self.config.max_iter, self.config.tol,
            )

        for chunk_i in range(n_chunks):
            g_start: int = chunk_i * chunk_size
            g_end: int = min(g_start + chunk_size, G_keep)
            chunk_gene_idx: np.ndarray = gene_keep_idx[g_start:g_end]
            G_chunk: int = chunk_gene_idx.size

            if self.config.verbose:
                logger.info(
                    "  Chunk %d/%d: genes %d–%d (%d genes)",
                    chunk_i + 1, n_chunks, g_start, g_end - 1, G_chunk,
                )

            # ---- Extract raw data for this chunk ----
            # raw_data: (G_chunk × N) — sparse, then convert to dense for
            # element-wise ops.  Shape bounded by (chunk_size × N).
            raw_chunk_sp: sp.csc_matrix = counts[:, chunk_gene_idx].T.tocsc()
            # raw_chunk_sp shape: (G_chunk × N)

            raw_chunk: np.ndarray = raw_chunk_sp.toarray()  # (G_chunk × N) dense
            raw_ts_chunk: np.ndarray = raw_chunk[:, tissue_idx]  # (G_chunk × S)

            # ---- Initialise μ (decont_data) ----
            # scale_factor = rowSums(raw_all) / rowSums(raw_tissue)
            total_all: np.ndarray = raw_chunk.sum(axis=1)       # (G_chunk,)
            total_ts: np.ndarray = raw_ts_chunk.sum(axis=1)     # (G_chunk,)
            scale_factor: np.ndarray = np.divide(
                total_all, total_ts,
                out=np.ones_like(total_all),
                where=total_ts > 0,
            )
            decont: np.ndarray = raw_ts_chunk * scale_factor[:, np.newaxis]
            # decont shape: (G_chunk × S) — the current μ estimate

            # ---- EM iterations ----
            for it in range(1, self.config.max_iter + 1):
                # === E-step ===
                # η[g, j] = sum_t μ[g,t] * bleed_weight[t,j]  +  (1-r)*μ[g,j]*I(tissue)
                #
                # Decomposed to avoid densifying W:
                #   η_proximal = μ @ W_scaled_csr     (G_chunk×S @ S×N = G_chunk×N, sparse→dense)
                #   η_distal   = r_dist_over_N * sum_t μ[g,t]  (broadcast to N columns)
                #   η[:, tissue] += (1-r) * μ

                # Proximal: sparse matmul then densify
                eta: np.ndarray = (
                    sp.csr_matrix(decont) @ W_scaled_csr
                ).toarray()  # (G_chunk × N)

                # Distal: sum(μ) per gene, broadcast
                mu_gene_sums: np.ndarray = decont.sum(axis=1)  # (G_chunk,)
                eta += r_dist_over_N * mu_gene_sums[:, np.newaxis]

                # Stayed component (tissue spots only)
                eta[:, tissue_idx] += (1.0 - r) * decont

                # Guard against zero η (would cause 0/0)
                np.maximum(eta, 1e-10, out=eta)

                # === Posterior fractional assignments (collapsed to 2-D) ===

                # S_ = (1-r) * Y_tissue * μ / η_tissue
                eta_tissue: np.ndarray = eta[:, tissue_idx]  # (G_chunk × S)
                S_: np.ndarray = (1.0 - r) * raw_ts_chunk * decont / eta_tissue

                # C_ = μ * r * [(1-c) * (Y/η) @ W^T + c/N * rowSums(Y/η)]
                # (Y/η) is (G_chunk × N) dense;  W^T is (N × S) sparse
                Y_over_eta: np.ndarray = raw_chunk / eta  # (G_chunk × N)

                # Term 1: (Y/η) @ W^T  →  (G_chunk × N) @ (N × S) sparse matmul
                Y_eta_Wt: np.ndarray = (
                    sp.csr_matrix(Y_over_eta) @ W_T_csc
                ).toarray()  # (G_chunk × S)

                # Term 2: rowSums(Y/η) — scalar broadcast
                row_sums_Y_eta: np.ndarray = Y_over_eta.sum(axis=1)  # (G_chunk,)

                C_: np.ndarray = decont * (
                    r_prox * Y_eta_Wt
                    + r_dist_over_N * row_sums_Y_eta[:, np.newaxis]
                )

                # === M-step ===
                decont_new: np.ndarray = S_ + C_

                # Handle NaN (from 0/0 in sparse regions)
                np.nan_to_num(decont_new, nan=0.0, posinf=0.0, neginf=0.0, copy=False)

                # === Convergence check ===
                max_diff: float = float(np.max(np.abs(decont_new - decont)))

                # === Log-likelihood (Poisson) ===
                # ℓ = Σ [Y·log(η) − η]
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_eta = np.log(eta)
                    log_eta[~np.isfinite(log_eta)] = 0.0
                loglh: float = float(
                    np.sum(raw_chunk * log_eta - eta)
                )

                decont = decont_new

                # Free intermediates within the iteration
                del eta, eta_tissue, S_, C_, Y_over_eta, Y_eta_Wt, decont_new

                if it > 1 and max_diff < self.config.tol:
                    if self.config.verbose:
                        logger.info(
                            "    Converged at iteration %d (max_diff=%.4f, "
                            "loglik=%.2f)", it, max_diff, loglh,
                        )
                    all_loglh.append(loglh)
                    break

                if self.config.verbose and (it % 5 == 0 or it == 1):
                    logger.info(
                        "    Iter %2d: max_diff=%.4f, loglik=%.2f",
                        it, max_diff, loglh,
                    )
                all_loglh.append(loglh)

            # ---- Write chunk result into the pre-allocated output ----
            # decont is (G_chunk × S).  We need to write rows (genes) into
            # the output which is (S × n_genes_all) transposed.
            # result_lil is (n_tissue × n_genes_all).
            for local_g, global_g in enumerate(chunk_gene_idx):
                row_data = decont[local_g, :]
                result_lil[:, global_g] = row_data[:, np.newaxis]

            # Free the chunk arrays
            del raw_chunk, raw_chunk_sp, raw_ts_chunk, decont
            gc.collect()

        # ---- Handle non-decontaminated genes (sparse chunked scaling) ----
        # For genes that didn't go through EM, we just scale:
        #   result[g, :] = Y[g, tissue] * (sum_all(Y[g,:]) / sum_tissue(Y[g,:]))
        # We compute scale factors via sparse sums (no dense allocation)
        # and process genes in bounded chunks to stay under memory limits.
        if gene_notkeep_idx.size > 0:
            nk_total = gene_notkeep_idx.size
            nk_chunks = int(np.ceil(nk_total / chunk_size))

            if self.config.verbose:
                logger.info(
                    "Scaling %d non-decontaminated genes in %d chunks...",
                    nk_total, nk_chunks,
                )

            for nk_i in range(nk_chunks):
                nk_start = nk_i * chunk_size
                nk_end = min(nk_start + chunk_size, nk_total)
                nk_gene_idx = gene_notkeep_idx[nk_start:nk_end]

                # Sparse slice — never densified at full scale
                nk_sp = counts[:, nk_gene_idx]             # (N × chunk) CSC

                # Scale factors via sparse sums
                total_all_nk = np.asarray(
                    nk_sp.sum(axis=0)
                ).ravel().astype(np.float64)                # (chunk,)
                ts_nk_sp = nk_sp[tissue_idx, :]             # (S × chunk) sparse
                total_ts_nk = np.asarray(
                    ts_nk_sp.sum(axis=0)
                ).ravel().astype(np.float64)                # (chunk,)

                scale_nk = np.divide(
                    total_all_nk, total_ts_nk,
                    out=np.ones(len(nk_gene_idx), dtype=np.float64),
                    where=total_ts_nk > 0,
                )

                # Densify only the tissue chunk (chunk × S, bounded)
                ts_dense = ts_nk_sp.toarray()               # (S × chunk)
                scaled = ts_dense * scale_nk[np.newaxis, :]  # broadcast scale

                for local_g, global_g in enumerate(nk_gene_idx):
                    result_lil[:, global_g] = scaled[:, local_g][:, np.newaxis]

                del nk_sp, ts_nk_sp, ts_dense, scaled
            gc.collect()

        # ---- Convert to CSC for final output ----
        result_csc: sp.csc_matrix = result_lil.tocsc()
        del result_lil
        gc.collect()

        # ---- Per-spot contamination rate ----
        per_spot_cont = self._compute_per_spot_contamination(
            result_csc, tissue_idx, r, c, W, n_total,
        )

        # ---- Build output AnnData ----
        # result_csc is (n_tissue × n_genes_all)
        adata_out = ad.AnnData(
            X=result_csc,
            var={"gene_index": np.arange(n_genes_all)},
        )
        adata_out.obs["per_spot_contamination"] = per_spot_cont
        adata_out.uns["spotclean"] = {
            "bleed_rate": r,
            "distal_rate": c,
            "contamination_radius": self._contamination.best_radius,
            "arc_score": self._arc_score,
            "log_likelihoods": all_loglh,
            "n_genes_decontaminated": int(gene_mask.sum()),
        }

        if self.config.verbose:
            logger.info(
                "EM complete. Output: %d tissue spots × %d genes.",
                result_csc.shape[0], result_csc.shape[1],
            )

        return adata_out

    # ------------------------------------------------------------------
    # 13.  Per-spot contamination rate
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_per_spot_contamination(
        decont_csc: sp.csc_matrix,
        tissue_idx: np.ndarray,
        r: float,
        c: float,
        W: sp.csc_matrix,
        n_total: int,
    ) -> np.ndarray:
        """Estimate contamination fraction at each tissue spot.

        stayed_t   = μ_t·(1−r) + μ_t·r·[c/N + (1−c)·W[t,t]]
        fitted_t   = μ_t·(1−r) + (μ·r)@weight_mat[:, t]
        received_t = fitted_t − stayed_t
        cont_rate_t= received_t / fitted_t

        Parameters
        ----------
        decont_csc : csc_matrix, shape (n_tissue, n_genes)
        tissue_idx : ndarray of int
        r, c : float
        W : csc_matrix, shape (n_tissue, n_total), row-normalised
        n_total : int

        Returns
        -------
        ndarray, shape (n_tissue,)
        """
        n_tissue = tissue_idx.size

        # Total decontaminated counts per tissue spot
        mu_total: np.ndarray = np.asarray(decont_csc.sum(axis=1)).ravel()

        # weight_mat = c/N + (1-c)*W  (combined proximal+distal)
        # Self-weight: weight_mat[t, tissue_idx[t]] = c/N + (1-c)*W[t, tissue_idx[t]]
        W_csr = W.tocsr()
        # Vectorised diagonal extraction: W[i, tissue_idx[i]] for all i
        self_weights: np.ndarray = np.asarray(
            W_csr[np.arange(n_tissue), tissue_idx]
        ).ravel()
        combined_self = c / n_total + (1.0 - c) * self_weights

        # stayed = μ_t*(1-r) + μ_t*r*combined_self[t]
        stayed = mu_total * (1.0 - r) + mu_total * r * combined_self

        # fitted = μ_t*(1-r) + sum_t'(μ_t' * r * weight_mat[t', t])
        # The second term: (μ*r) @ weight_mat evaluated at tissue columns
        # weight_mat @ ... wait. weight_mat is (S × N).
        # fitted[t] = μ[t]*(1-r) + sum_t'( μ[t']*r*weight_mat[t', tissue_idx[t]] )
        # = μ[t]*(1-r) + r * [μ^T @ weight_mat[:, tissue_idx[t]]]
        # = μ[t]*(1-r) + r * [(1-c)*(μ^T @ W[:, tissue_idx]) + c/N * sum(μ)]

        # μ^T @ W[:, tissue_idx] = (1 × S) @ (S × S) → (1 × S)
        _sparse_result = sp.csr_matrix(mu_total[np.newaxis, :]) @ W_csr[:, tissue_idx]
        mu_W_tissue: np.ndarray = _sparse_result.toarray().ravel()  # (S,) dense

        sum_mu: float = float(mu_total.sum())
        fitted: np.ndarray = (
            mu_total * (1.0 - r)
            + r * ((1.0 - c) * mu_W_tissue + c / n_total * sum_mu)
        )

        received = fitted - stayed
        cont_rate = np.divide(
            received, fitted,
            out=np.zeros_like(received),
            where=fitted > 0,
        )

        return cont_rate
