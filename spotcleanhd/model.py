"""SpotCleanHD — scalable spot-swapping decontamination for 10x Visium HD.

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

import logging
import warnings
from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    import anndata

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1.  Enums & constants
# ---------------------------------------------------------------------------

class KernelType(str, Enum):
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
    top_high_genes : int
        Maximum number of top-expressed genes considered for variable-gene
        selection during contamination-parameter fitting.
    mean_expr_cutoff : float
        Genes with mean tissue expression >= this value are always retained.
    n_optim_inits : int
        Number of deterministic initializations for the L-BFGS-B
        contamination-parameter estimator.
    optim_max_iter : int
        Max L-BFGS-B iterations per restart.
    min_genes : int
        Minimum number of genes used for contamination-parameter fitting.
    gene_chunk_size : int
        Maximum number of genes processed together during EM. Lower this to
        reduce peak memory use.
    counts_layer : str, optional
        AnnData layer containing raw counts. By default, ``adata.X`` is used.
    verbose : bool
        Emit progress messages via the ``logging`` module.
    """

    candidate_radii: tuple[int, ...] = _DEFAULT_CANDIDATE_RADII
    kernel: KernelType = KernelType.GAUSSIAN
    max_iter: int = 30
    tol: float = 1.0
    top_high_genes: int = 5000
    mean_expr_cutoff: float = 1.0
    n_optim_inits: int = 3
    optim_max_iter: int = 100
    min_genes: int = 100
    gene_chunk_size: int = 100
    counts_layer: str | None = None
    verbose: bool = True

    def __post_init__(self) -> None:
        """Validate configuration early and normalize string kernels."""
        if isinstance(self.kernel, str):
            try:
                object.__setattr__(self, "kernel", KernelType(self.kernel.lower()))
            except ValueError as exc:
                choices = ", ".join(kernel.value for kernel in KernelType)
                raise ValueError(f"kernel must be one of: {choices}.") from exc
        elif not isinstance(self.kernel, KernelType):
            raise TypeError("kernel must be a KernelType or its string value.")

        if not self.candidate_radii:
            raise ValueError("candidate_radii must contain at least one radius.")
        if any(
            isinstance(radius, bool)
            or not isinstance(radius, (int, np.integer))
            or radius <= 0
            for radius in self.candidate_radii
        ):
            raise ValueError("candidate_radii must contain positive integers.")

        for name in (
            "max_iter",
            "top_high_genes",
            "n_optim_inits",
            "optim_max_iter",
            "min_genes",
            "gene_chunk_size",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{name} must be a positive integer.")

        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be a positive finite number.")
        if not np.isfinite(self.mean_expr_cutoff) or self.mean_expr_cutoff < 0:
            raise ValueError("mean_expr_cutoff must be a non-negative finite number.")
        if self.counts_layer is not None:
            if not isinstance(self.counts_layer, str):
                raise TypeError("counts_layer must be a string or None.")
            if not self.counts_layer:
                raise ValueError("counts_layer cannot be an empty string.")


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
        Optimized RSS objective. Like the R implementation, this omits the
        constant ``z.T @ z`` term, which does not affect optimization or
        candidate-radius selection.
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
        self._fit_obs_names: np.ndarray | None = None
        self._fit_var_names: np.ndarray | None = None
        self._fit_tissue_mask: np.ndarray | None = None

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
            -   ``adata.X`` (or the configured layer) — raw UMI counts.
            -   ``adata.obsm['spatial']`` — 2-D spatial coordinates.
            -   ``adata.obs['in_tissue']`` — boolean tissue / background flag.

        Returns
        -------
        self
        """
        self._is_fitted = False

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

        self._fit_obs_names = adata.obs_names.to_numpy(copy=True)
        self._fit_var_names = adata.var_names.to_numpy(copy=True)
        self._fit_tissue_mask = tissue_mask.copy()
        self._is_fitted = True
        return self

    def transform(self, adata: "anndata.AnnData") -> "anndata.AnnData":
        """Decontaminate *adata* using parameters learned by :meth:`fit`.

        Parameters
        ----------
        adata : anndata.AnnData
            The same observations, variables, and tissue mask passed to
            :meth:`fit`. A copy with identical names is accepted.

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
        if not np.array_equal(adata.obs_names.to_numpy(), self._fit_obs_names):
            raise ValueError(
                "Observation names or ordering differ from the fitted data. "
                "Call fit_transform() on this AnnData object instead."
            )
        if not np.array_equal(adata.var_names.to_numpy(), self._fit_var_names):
            raise ValueError(
                "Variable names or ordering differ from the fitted data. "
                "Call fit_transform() on this AnnData object instead."
            )
        if not np.array_equal(tissue_mask, self._fit_tissue_mask):
            raise ValueError("The in_tissue mask differs from the fitted data.")
        tissue_idx = np.flatnonzero(tissue_mask)

        # Run EM decontamination
        result_csc, per_spot_cont, all_loglh, n_genes = self._run_em(
            counts, tissue_idx, self._proximal_graph.weight_matrix
        )

        # Build output AnnData
        adata_out = adata[tissue_mask].copy()
        adata_out.X = result_csc
        adata_out.obs["per_spot_contamination"] = per_spot_cont
        adata_out.uns["spotclean"] = {
            "bleed_rate": self._contamination.bleed_rate,
            "distal_rate": self._contamination.distal_rate,
            "contamination_radius": self._contamination.best_radius,
            "arc_score": self._arc_score,
            "log_likelihoods": all_loglh,
            "n_genes_decontaminated": n_genes,
            "n_genes_parameter_fit": int(self._gene_mask.sum()),
            "config": {
                "candidate_radii": list(self.config.candidate_radii),
                "kernel": self.config.kernel.value,
                "max_iter": self.config.max_iter,
                "tol": self.config.tol,
                "top_high_genes": self.config.top_high_genes,
                "mean_expr_cutoff": self.config.mean_expr_cutoff,
                "n_optim_inits": self.config.n_optim_inits,
                "optim_max_iter": self.config.optim_max_iter,
                "min_genes": self.config.min_genes,
                "gene_chunk_size": self.config.gene_chunk_size,
                "counts_source": self.config.counts_layer or "X",
            },
        }

        return adata_out

    def fit_transform(self, adata: "anndata.AnnData") -> "anndata.AnnData":
        """Convenience: ``fit`` then ``transform`` on the same data."""
        return self.fit(adata).transform(adata)

    # ------------------------------------------------------------------
    # 6.  Input validation & sparse extraction (IMPLEMENTED)
    # ------------------------------------------------------------------

    def _validate_and_extract(
        self,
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
        if not adata.obs_names.is_unique:
            raise ValueError(
                "Observation names must be unique. Call "
                "adata.obs_names_make_unique() before fitting."
            )
        if not adata.var_names.is_unique:
            raise ValueError(
                "Variable names must be unique. Call "
                "adata.var_names_make_unique() before fitting."
            )

        # --- counts -------------------------------------------------------
        if self.config.counts_layer is None:
            raw_X = adata.X
            source = "adata.X"
        else:
            if self.config.counts_layer not in adata.layers:
                raise ValueError(
                    f"Counts layer {self.config.counts_layer!r} was not found "
                    "in adata.layers."
                )
            raw_X = adata.layers[self.config.counts_layer]
            source = f"adata.layers[{self.config.counts_layer!r}]"
        if raw_X is None:
            raise ValueError(
                f"No count matrix found in {source}."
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
        if counts.data.size and not np.isfinite(counts.data).all():
            raise ValueError("Count matrix contains NaN or infinite values.")
        if counts.data.size and np.min(counts.data) < 0:
            raise ValueError("Count matrix contains negative values.")
        if counts.nnz == 0:
            raise ValueError("Count matrix contains no non-zero counts.")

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
        if not np.isfinite(coords).all():
            raise ValueError("Spatial coordinates contain NaN or infinite values.")

        # --- tissue mask --------------------------------------------------
        if "in_tissue" not in adata.obs.columns:
            raise ValueError(
                "`adata.obs['in_tissue']` column is required.  Must be "
                "boolean or 0/1 integer indicating tissue spots."
            )
        tissue_raw = np.asarray(adata.obs["in_tissue"].values)
        if np.issubdtype(tissue_raw.dtype, np.bool_):
            tissue_mask = tissue_raw.astype(bool, copy=False)
        elif np.issubdtype(tissue_raw.dtype, np.number):
            if not np.isfinite(tissue_raw).all() or not np.isin(tissue_raw, [0, 1]).all():
                raise ValueError("in_tissue must contain only boolean or 0/1 values.")
            tissue_mask = tissue_raw.astype(bool)
        else:
            normalized = np.char.lower(np.char.strip(tissue_raw.astype(str)))
            if not np.isin(normalized, ["0", "1", "false", "true"]).all():
                raise ValueError("in_tissue must contain only boolean or 0/1 values.")
            tissue_mask = np.isin(normalized, ["1", "true"])

        n_tissue = tissue_mask.sum()
        n_bg = (~tissue_mask).sum()
        if n_tissue == 0:
            raise ValueError("No tissue spots found (all in_tissue == False).")
        if n_bg == 0:
            raise ValueError(
                "No background spots found.  SpotClean requires background "
                "spots to estimate contamination parameters."
            )
        if np.asarray(counts[tissue_mask, :].sum()).item() <= 0:
            raise ValueError("Tissue spots contain no counts.")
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

        # query_ball_point returns list-of-lists.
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
        unique_coords = np.unique(coords, axis=0)
        if unique_coords.shape[0] < 2:
            raise ValueError(
                "At least two distinct spatial coordinates are required."
            )
        if unique_coords.shape[0] != coords.shape[0]:
            warnings.warn(
                "Duplicate spatial coordinates detected; spot spacing is "
                "estimated from unique coordinates.",
                UserWarning,
                stacklevel=2,
            )

        tree = cKDTree(unique_coords)
        # k=2: first neighbour is self (distance 0), second is true NN
        dists, _ = tree.query(unique_coords, k=2)
        nn_dists = dists[:, 1]  # second column = nearest non-self neighbour
        spot_distance = float(np.median(nn_dists))
        if not np.isfinite(spot_distance) or spot_distance <= 0:
            raise ValueError("Could not estimate a positive inter-spot distance.")
        return spot_distance

    # ------------------------------------------------------------------
    # 9.  Helper — gene filtering
    # ------------------------------------------------------------------

    def _filter_genes(
        self,
        counts: sp.csc_matrix,
        tissue_idx: np.ndarray,
        var_names: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Select genes for contamination-parameter fitting.

        Mirrors ``keepHighGene()`` from the R package with an added
        variance-based criterion (analogous to Seurat's
        ``FindVariableFeatures(method='mvp')``):

            1. Rank by mean expression in tissue spots.
            2. Keep top ``top_high_genes``.
            3. Among those, retain genes with mean >= ``mean_expr_cutoff``
               **or** high variance (dispersion above median).
            4. Ensure at least ``min_genes`` survive.

        The variance criterion catches lowly-expressed but highly-variable
        genes (e.g., SST in delta cells) that would otherwise be excluded
        by the mean-expression cutoff alone.

        Parameters
        ----------
        counts : csc_matrix, shape (n_spots, n_genes)
        tissue_idx : ndarray of int
        var_names : ndarray of str, length n_genes

        Returns
        -------
        gene_mask : ndarray of bool, shape (n_genes,)
            ``True`` for genes entering the contamination-parameter fit.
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

        # --- Variance-based criterion (catches SST-like genes) ---
        # Compute variance-to-mean ratio (index of dispersion) for
        # each gene within the top-k.  Genes with dispersion above the
        # median of all top-k genes are flagged as highly variable,
        # even if their mean expression is below the cutoff.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            # Variance across tissue spots (sparse-safe via E[X²] - E[X]²)
            mean_sq = np.asarray(
                tissue_counts[:, top_idx].multiply(
                    tissue_counts[:, top_idx]
                ).mean(axis=0)
            ).ravel()
            var_expr = mean_sq - mean_expr[top_idx] ** 2
            var_expr = np.maximum(var_expr, 0.0)  # guard float rounding

            # Index of dispersion = var / mean  (Fano factor)
            dispersion = np.divide(
                var_expr, mean_expr[top_idx],
                out=np.zeros_like(var_expr),
                where=mean_expr[top_idx] > 0,
            )

        if dispersion.size > 0:
            disp_median = float(np.median(dispersion[dispersion > 0])) \
                if np.any(dispersion > 0) else 0.0
            high_var = dispersion > disp_median
            n_var_added = int((high_var & ~above_cutoff).sum())
            mask[top_idx[high_var]] = True
            if self.config.verbose and n_var_added > 0:
                logger.info(
                    "Variance filter added %d highly variable genes "
                    "below mean cutoff.", n_var_added,
                )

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
                "Gene filtering: %d / %d genes selected for parameter fitting.",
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
    # 11.  Contamination parameter estimation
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

        bleed_bound = max(bleed_lower, 1e-6)
        seed_initializations = [
            (bleed_rate_init, distal_rate_init),
            (0.3, 0.3),
            (0.5, 0.3),
        ]
        initializations = [
            (
                float(np.clip(r_init, bleed_bound, 1.0)),
                float(np.clip(c_init, 0.1, 1.0)),
            )
            for r_init, c_init in seed_initializations
        ]
        if self.config.n_optim_inits > len(initializations):
            rng = np.random.default_rng(0)
            for _ in range(self.config.n_optim_inits - len(initializations)):
                initializations.append(
                    (
                        float(rng.uniform(bleed_bound, 1.0)),
                        float(rng.uniform(0.1, 1.0)),
                    )
                )
        initializations = initializations[: self.config.n_optim_inits]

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
            """RSS objective minus constant z.T @ z."""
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

            for r_init, c_init in initializations:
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
                    if np.isfinite(res.fun) and res.fun < radius_best_rss:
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

            # Per-radius sparse matrices freed by reference counting
            del W_csr, W_yy_csr, W_yy_T_csr, WtZ_nz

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
        W: sp.csc_matrix,
    ) -> tuple[sp.csc_matrix, np.ndarray, list[float], int]:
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
        result_csc : sp.csc_matrix
        per_spot_cont : np.ndarray
        all_loglh : list[float]
        n_genes_decontaminated : int
        """
        assert self._contamination is not None

        r: float = self._contamination.bleed_rate
        c: float = self._contamination.distal_rate

        n_total: int = counts.shape[0]
        n_genes_all: int = counts.shape[1]
        n_tissue: int = tissue_idx.size

        # Run EM on ALL genes
        gene_keep_idx: np.ndarray = np.arange(n_genes_all)
        G_keep: int = n_genes_all

        # ---- Pre-compute the bleed weight matrix (sparse) ----
        r_prox: float = r * (1.0 - c)     # proximal bleeding coefficient
        r_dist_over_N: float = r * c / n_total  # distal coefficient per spot

        # Sparse proximal weight scaled by r*(1-c): shape (S × N)
        W_scaled_csr: sp.csr_matrix = (r_prox * W).tocsr()
        # W transposed for the C_ computation: (N × S)
        W_T_csc: sp.csc_matrix = W.T.tocsc()

        # ---- Chunk gene indices ----
        chunk_size: int = self.config.gene_chunk_size
        n_chunks: int = int(np.ceil(G_keep / chunk_size))

        # Collect chunk results as COO triplets for vectorised assembly.
        _coo_rows: list[np.ndarray] = []
        _coo_cols: list[np.ndarray] = []
        _coo_data: list[np.ndarray] = []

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
            raw_chunk_sp: sp.csc_matrix = counts[:, chunk_gene_idx].T.tocsc()
            raw_chunk: np.ndarray = raw_chunk_sp.toarray()  # (G_chunk × N) dense
            raw_ts_chunk: np.ndarray = raw_chunk[:, tissue_idx]  # (G_chunk × S)

            # ---- Initialise μ (decont_data) ----
            total_all: np.ndarray = raw_chunk.sum(axis=1)       # (G_chunk,)
            total_ts: np.ndarray = raw_ts_chunk.sum(axis=1)     # (G_chunk,)
            scale_factor: np.ndarray = np.divide(
                total_all, total_ts,
                out=np.ones_like(total_all, dtype=np.float64),
                where=total_ts > 0,
            )
            decont: np.ndarray = raw_ts_chunk * scale_factor[:, np.newaxis]
            # decont shape: (G_chunk × S) — the current μ estimate

            # ---- EM iterations ----
            for it in range(1, self.config.max_iter + 1):
                # === E-step ===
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

                # === Posterior fractional assignments ===
                eta_tissue: np.ndarray = eta[:, tissue_idx]  # (G_chunk × S)
                S_: np.ndarray = (1.0 - r) * raw_ts_chunk * decont / eta_tissue

                # C_ = μ * r * [(1-c) * (Y/η) @ W^T + c/N * rowSums(Y/η)]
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

                # Handle NaN
                np.nan_to_num(decont_new, nan=0.0, posinf=0.0, neginf=0.0, copy=False)

                # === Convergence check ===
                max_diff: float = float(np.max(np.abs(decont_new - decont)))

                # === Log-likelihood (Poisson) ===
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_eta = np.log(eta)
                    log_eta[~np.isfinite(log_eta)] = 0.0
                loglh: float = float(
                    np.sum(raw_chunk * log_eta - eta)
                )

                decont = decont_new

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

            chunk_coo = sp.coo_matrix(decont.T)  # (S × G_chunk)
            _coo_rows.append(chunk_coo.row)
            _coo_cols.append(chunk_gene_idx[chunk_coo.col])
            _coo_data.append(chunk_coo.data)

            del raw_chunk, raw_chunk_sp, raw_ts_chunk, decont, chunk_coo


        # ---- Assemble final sparse matrix from COO triplets ----
        if _coo_rows:
            all_rows = np.concatenate(_coo_rows)
            all_cols = np.concatenate(_coo_cols)
            all_data = np.concatenate(_coo_data)
            result_csc: sp.csc_matrix = sp.csc_matrix(
                (all_data, (all_rows, all_cols)),
                shape=(n_tissue, n_genes_all),
                dtype=np.float64,
            )
        else:
            result_csc = sp.csc_matrix(
                (n_tissue, n_genes_all), dtype=np.float64,
            )
        del _coo_rows, _coo_cols, _coo_data

        # ---- Per-spot contamination rate ----
        per_spot_cont = self._compute_per_spot_contamination(
            result_csc, tissue_idx, r, c, W, n_total,
        )

        return result_csc, per_spot_cont, all_loglh, n_genes_all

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
        np.clip(cont_rate, 0.0, 1.0, out=cont_rate)

        return cont_rate


__all__ = [
    "KernelType",
    "SpotCleanConfig",
    "ContaminationEstimate",
    "ProximalGraph",
    "SpotCleanHD",
]
