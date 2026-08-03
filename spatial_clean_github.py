"""Sparse-aware SpotClean port for 10x Visium HD.

This module is a design skeleton for the Python port of SpotClean. It is
structured around two non-negotiable implementation constraints for very large
Visium HD datasets:

1. Proximal contamination must be represented only with sparse data structures
   (e.g. ``scipy.sparse.csr_matrix`` or radius-limited neighbor graphs).
2. Distal contamination must remain a separate scalar/vector term and must not
   be materialized inside the sparse contamination matrix.

Planned implementation flow
---------------------------
1. Validate an ``AnnData`` input and extract counts, tissue/background masks,
   and spatial coordinates.
2. Build a sparse local contamination graph from a strict radius cutoff.
3. Estimate contamination parameters by scanning candidate radii and fitting
   the RSS objective with gradient-based optimization.
4. Refit the final contamination weights using the best radius.
5. Run the EM routine for gene-wise decontamination while keeping proximal and
   distal terms separate in every update.
6. Write the decontaminated matrix and diagnostics back to AnnData.

The names used below mirror the original R implementation to make porting the
math easier:

- RSS objective stage: ``_rss_objective`` and ``_rss_gradient`` correspond to
  the supplementary derivation of the gradient descent fit.
- EM stage: ``_e_step`` and ``_m_step`` correspond to the Poisson mixture
  derivation of the true-expression updates.

No computational logic is implemented yet; every algorithmic method raises
``NotImplementedError``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence


KernelName = Literal["gaussian", "linear", "laplace", "cauchy"]
ArrayLike = Any
SparseMatrixLike = Any
AnnData = Any


def _np():
    return __import__("numpy")


def _sp_sparse():
    return __import__("scipy", fromlist=["sparse"]).sparse


def _cKDTree():
    return __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree


def _optimize():
    return __import__("scipy", fromlist=["optimize"]).optimize


@dataclass(slots=True)
class SpatialContext:
    """Preprocessed spatial metadata extracted from an AnnData object.

    Attributes
    ----------
    tissue_mask:
        Boolean mask selecting tissue bins/spots.
    background_mask:
        Boolean mask selecting background bins/spots.
    coordinates:
        Two-dimensional spatial coordinates used for nearest-neighbor graph
        construction.
    spot_spacing:
        Estimated distance between neighboring bins/spots in the chosen unit.
    obs_names:
        Observation identifiers in the same order as the extracted matrices.
    var_names:
        Gene identifiers in the same order as the extracted matrices.
    proximal_graph:
        Sparse, row-normalized local contamination matrix for proximal spread.
    """

    tissue_mask: ArrayLike
    background_mask: ArrayLike
    coordinates: ArrayLike
    spot_spacing: float
    obs_names: ArrayLike
    var_names: ArrayLike
    proximal_graph: Any = None


@dataclass(slots=True)
class CandidateFit:
    """Single candidate-radius fit from the RSS stage."""

    radius: float
    bleeding_rate: float
    distal_rate: float
    rss_value: float
    proximal_graph: Any = None
    optimizer_result: Mapping[str, Any] | None = None


@dataclass(slots=True)
class SpotCleanFit:
    """Best-fit contamination model and downstream decontamination outputs."""

    bleeding_rate: float
    distal_rate: float
    contamination_radius: float
    proximal_weight_matrix: Any
    log_likelihood_trace: ArrayLike
    contamination_rate: ArrayLike
    arc_score: float
    decontaminated_genes: ArrayLike
    candidate_fits: list[CandidateFit] = field(default_factory=list)
    em_iterations: int = 0


from enum import Enum

class KernelType(str, Enum):
    GAUSSIAN = "gaussian"
    LINEAR   = "linear"
    LAPLACE  = "laplace"
    CAUCHY   = "cauchy"

_DEFAULT_CANDIDATE_RADII: tuple[int, ...] = (5, 10, 15, 20, 25, 30)

@dataclass(frozen=True)
class SpotCleanConfig:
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



class SpotCleanHD:
    """Sparse-aware SpotClean estimator for AnnData-based spatial data.

    The public API is intentionally sklearn-like:

    - :meth:`fit` estimates contamination parameters and stores the model.
    - :meth:`transform` applies the fitted model to produce decontaminated data.
    - :meth:`fit_transform` performs both steps in one call.

    The implementation plan is to keep proximal contamination in a sparse graph
    and to treat distal contamination as a separate scalar/vector background
    contribution during optimization and EM updates.
    """

    def __init__(self, config: SpotCleanConfig | None = None) -> None:
        self.config = config or SpotCleanConfig()
        self.is_fitted_: bool = False
        self.context_: SpatialContext | None = None
        self.fit_: SpotCleanFit | None = None

    def fit(
        self,
        adata: AnnData,
        *,
        gene_keep: Sequence[str] | None = None,
        candidate_radii: Sequence[float] | None = None,
        max_iter: int | None = None,
        tol: float | None = None,
        kernel: KernelName | None = None,
        radius_cutoff: float | None = None,
        counts_layer: str | None = None,
        spatial_key: str | None = None,
    ) -> "SpotCleanHD":
        """Estimate contamination parameters from an AnnData object.

        Parameters
        ----------
        adata:
            Spatial transcriptomics data with counts stored in a layer or X and
            spatial coordinates available in ``obsm``.
        gene_keep:
            Optional subset of genes to include in the RSS and EM stages.
        candidate_radii:
            Candidate contamination radii to scan when fitting the RSS model.
        max_iter:
            Maximum number of EM iterations.
        tol:
            Convergence tolerance for EM updates.
        kernel:
            Local contamination kernel name.
        radius_cutoff:
            Strict local cutoff for the sparse proximal graph. This is the key
            Visium HD safeguard against dense O(N^2) contamination matrices.
        counts_layer:
            Name of the AnnData layer holding raw counts.
        spatial_key:
            Name of the spatial coordinate container in ``obsm``.

        Returns
        -------
        SpotCleanHD
            The fitted estimator.
        """
        np = _np()


        counts = self._extract_counts(adata, counts_layer=None)
        context = self._extract_spatial_context(
            adata,
            spatial_key='spatial',
            radius_cutoff=None,
        )
        self.context_ = context

        gene_mask = self._select_genes(
            counts=counts,
            gene_keep=None,
            var_names=context.var_names,
            tissue_mask=context.tissue_mask,
        )
        gene_mask = np.asarray(gene_mask, dtype=bool).ravel()
        if gene_mask.shape[0] != counts.shape[1]:
            raise ValueError("Selected gene mask has incompatible length.")
        if not gene_mask.any():
            raise ValueError("No genes were selected for contamination fitting.")

        obs_exp = np.asarray(counts[:, gene_mask].sum(axis=1)).ravel()
        candidate_radii = self.config.candidate_radii
        kernel_name = self.config.kernel
        best_fit = self._estimate_contamination_parameters(obs_exp, context, candidate_radii, kernel_name)

        best_weight = best_fit.proximal_graph.copy() if hasattr(best_fit.proximal_graph, "copy") else best_fit.proximal_graph
        if best_weight is not None:
            try:
                setattr(best_weight, "distal_rate", float(best_fit.distal_rate))
            except Exception:
                pass

        selected_gene_names = np.asarray(context.var_names[gene_mask], dtype=object)

        tissue_totals = np.asarray(counts.sum(axis=1)).ravel()
        background_mask = np.asarray(context.background_mask, dtype=bool)
        tissue_mask = np.asarray(context.tissue_mask, dtype=bool)
        background_totals = tissue_totals[background_mask]
        tissue_totals_sel = tissue_totals[tissue_mask]
        if tissue_totals_sel.size > 0 and background_totals.size > 0:
            arc_score = (float(np.sum(background_totals)) / float(tissue_totals.shape[0])) / float(np.mean(tissue_totals_sel))
        elif tissue_totals_sel.size > 0:
            arc_score = 0.0
        else:
            arc_score = 0.0

        self.fit_ = SpotCleanFit(
            bleeding_rate=float(best_fit.bleeding_rate),
            distal_rate=float(best_fit.distal_rate),
            contamination_radius=float(best_fit.radius),
            proximal_weight_matrix=best_weight,
            log_likelihood_trace=np.asarray([], dtype=float),
            contamination_rate=np.asarray([], dtype=float),
            arc_score=float(arc_score),
            decontaminated_genes=selected_gene_names,
            candidate_fits=best_fit.optimizer_result and [best_fit] or [best_fit],
            em_iterations=0,
        )
        self.is_fitted_ = True
        return self

    def transform(self, adata: AnnData, *, copy: bool | None = None, chunk_size: int | None = None) -> AnnData:
        """Apply the fitted SpotClean model to new data.

        The output convention should store the decontaminated matrix in
        ``adata.layers['decont']`` and model diagnostics in
        ``adata.uns['spotclean_hd']`` or equivalent scverse-friendly metadata.
        """
        np = _np()
        sp = _sp_sparse()
        import gc

        if not self.is_fitted_ or self.fit_ is None or self.context_ is None:
            raise ValueError("SpotCleanHD must be fitted before calling transform().")

        do_copy = True if copy is None else bool(copy)
        adata_out = adata.copy() if do_copy and hasattr(adata, "copy") else adata
        chunk_size = self.config.gene_chunk_size if chunk_size is None else int(chunk_size)
        if chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer.")

        counts = self._extract_counts(adata_out, counts_layer=None)
        var_names = np.asarray(getattr(adata_out, "var_names"), dtype=object)
        selected_gene_names = np.asarray(self.fit_.decontaminated_genes, dtype=object)
        selected_mask = np.isin(var_names, selected_gene_names)
        if not selected_mask.any():
            raise ValueError("Selected genes from the fitted model were not found in the input AnnData object.")

        tissue_mask = np.asarray(self.context_.tissue_mask, dtype=bool)
        if tissue_mask.shape[0] != counts.shape[0]:
            raise ValueError("Input AnnData does not match the fitted spatial context.")
        tissue_idx = np.flatnonzero(tissue_mask)
        background_idx = np.flatnonzero(~tissue_mask)
        selected_idx = np.flatnonzero(selected_mask)

        decont_total_counts = np.zeros(tissue_idx.size, dtype=float)
        loglh_trace_all: list[float] = []
        em_iterations_total = 0

        decont_full = counts.astype(float).tolil() if sp.issparse(counts) else np.asarray(counts, dtype=float).copy()
        if sp.issparse(counts):
            if background_idx.size > 0:
                decont_full[background_idx, :] = 0
        else:
            if background_idx.size > 0:
                decont_full[background_idx, :] = 0.0

        for start in range(0, selected_idx.size, chunk_size):
            stop = min(start + chunk_size, selected_idx.size)
            chunk_selected_idx = selected_idx[start:stop]

            raw_selected_chunk = counts[:, chunk_selected_idx].T
            mu_chunk, loglh_trace, em_iterations = self._run_em(
                raw_counts=raw_selected_chunk,
                decont_init=None,
                bleeding_rate=float(self.fit_.bleeding_rate),
                distal_rate=float(self.fit_.distal_rate),
                proximal_graph=self.fit_.proximal_weight_matrix,
                tissue_mask=tissue_mask,
                max_iter=int(self.config.max_iter),
                tol=float(self.config.tol),
            )

            mu_chunk = np.asarray(mu_chunk, dtype=float)
            decont_total_counts += np.sum(mu_chunk, axis=0)
            loglh_trace_all.extend(np.asarray(loglh_trace, dtype=float).tolist())
            em_iterations_total += int(em_iterations)

            if sp.issparse(decont_full):
                decont_full[np.ix_(tissue_idx, chunk_selected_idx)] = mu_chunk.T
            else:
                decont_full[np.ix_(tissue_idx, chunk_selected_idx)] = mu_chunk.T

            del mu_chunk
            del raw_selected_chunk
            gc.collect()

        contamination_rate = self._compute_contamination_rate(
            decont_total_counts=decont_total_counts,
            bleeding_rate=float(self.fit_.bleeding_rate),
            distal_rate=float(self.fit_.distal_rate),
            proximal_weight_matrix=self.fit_.proximal_weight_matrix,
        )

        self.fit_.log_likelihood_trace = np.asarray(loglh_trace_all, dtype=float)
        self.fit_.contamination_rate = np.asarray(contamination_rate, dtype=float)
        self.fit_.em_iterations = int(em_iterations_total)

        if sp.issparse(decont_full):
            decont_full = decont_full.tocsr()

        return self._assemble_result(adata_out, self.fit_, decont_full)

    def fit_transform(
        self,
        adata: AnnData,
        **kwargs: Any,
    ) -> AnnData:
        """Convenience wrapper for ``fit`` followed by ``transform``."""
        copy = kwargs.pop("copy", None)
        chunk_size = kwargs.pop("chunk_size", None)
        self.fit(adata, **kwargs)
        return self.transform(adata, copy=copy, chunk_size=chunk_size)

    def _validate_input(self, adata: AnnData) -> None:
        """Validate AnnData structure, shapes, and required spatial fields."""
        np = _np()

        counts = self._extract_counts(adata, counts_layer=None)
        if getattr(counts, "ndim", 2) != 2:
            raise ValueError("Raw counts must be two-dimensional.")

        n_obs, n_vars = counts.shape
        if n_obs == 0 or n_vars == 0:
            raise ValueError("Raw counts must contain at least one observation and one gene.")

        obs = getattr(adata, "obs", None)
        if obs is None or 'in_tissue' not in obs:
            raise ValueError(f"Missing tissue annotation column '{'in_tissue'}'.")

        tissue_raw = np.asarray(obs['in_tissue'])
        if tissue_raw.shape[0] != n_obs:
            raise ValueError("Tissue mask length does not match the number of observations.")
        if tissue_raw.dtype.kind in "biuf":
            tissue_mask = tissue_raw.astype(bool)
        else:
            tissue_mask = np.array(
                [str(value).strip().lower() in {"1", "true", "t", "yes", "in_tissue"} for value in tissue_raw],
                dtype=bool,
            )

        if not tissue_mask.any():
            raise ValueError("At least one tissue observation is required.")
        if not (~tissue_mask).any():
            raise ValueError("At least one background observation is required.")

        obsm = getattr(adata, "obsm", None)
        if obsm is None or 'spatial' not in obsm:
            raise ValueError(f"Missing spatial coordinate entry '{'spatial'}'.")

        coordinates = np.asarray(obsm['spatial'], dtype=float)
        if coordinates.ndim != 2 or coordinates.shape[0] != n_obs or coordinates.shape[1] < 2:
            raise ValueError("Spatial coordinates must be an (n_obs, >=2) array.")
        coordinates = coordinates[:, :2]
        if not np.isfinite(coordinates).all():
            raise ValueError("Spatial coordinates contain non-finite values.")

        obs_names = np.asarray(getattr(adata, "obs_names", np.arange(n_obs)), dtype=object)
        var_names = np.asarray(getattr(adata, "var_names", np.arange(n_vars)), dtype=object)
        if obs_names.shape[0] != n_obs or var_names.shape[0] != n_vars:
            raise ValueError("Observation or gene labels do not match matrix dimensions.")

        counts_data = counts.data if hasattr(counts, "data") else counts
        if np.size(counts_data) and np.any(np.asarray(counts_data) < 0):
            raise ValueError("Raw counts must be non-negative.")

    def _extract_counts(
        self,
        adata: AnnData,
        *,
        counts_layer: str,
    ) -> Any:
        """Return raw counts as a sparse matrix when possible.

        For Visium HD scale, this should preserve sparsity and avoid densifying
        the matrix.
        """
        sp = _sp_sparse()

        layers = getattr(adata, "layers", {})
        counts_obj = None
        if counts_layer and counts_layer in layers:
            counts_obj = layers[counts_layer]
        if counts_obj is None:
            counts_obj = getattr(adata, "X", None)
        if counts_obj is None:
            raise ValueError("Cannot find raw count matrix in AnnData.")

        if sp.issparse(counts_obj):
            return counts_obj.tocsr(copy=False)
        return sp.csr_matrix(counts_obj)

    def _extract_spatial_context(
        self,
        adata: AnnData,
        *,
        spatial_key: str,
        radius_cutoff: float | None,
    ) -> SpatialContext:
        """Build tissue/background masks and sparse spatial neighborhood data."""
        np = _np()

        self._validate_input(adata)
        counts = self._extract_counts(adata, counts_layer=None)
        n_obs, _ = counts.shape

        obs = getattr(adata, "obs")
        tissue_raw = np.asarray(obs['in_tissue'])
        if tissue_raw.dtype.kind in "biuf":
            tissue_mask = tissue_raw.astype(bool)
        else:
            tissue_mask = np.array(
                [str(value).strip().lower() in {"1", "true", "t", "yes", "in_tissue"} for value in tissue_raw],
                dtype=bool,
            )
        background_mask = ~tissue_mask

        coordinates = np.asarray(getattr(adata, "obsm")[spatial_key], dtype=float)
        coordinates = coordinates[:, :2]
        spot_spacing = self._estimate_spot_spacing(coordinates)

        proximal_graph = None
        # We do not have radius_cutoff in the new config API, default is None
        if radius_cutoff is not None:
            proximal_graph = self._build_proximal_graph(
                coordinates,
                radius=float(radius_cutoff),
                kernel=self.config.kernel,
                tissue_mask=tissue_mask,
            )

        return SpatialContext(
            tissue_mask=tissue_mask,
            background_mask=background_mask,
            coordinates=coordinates,
            spot_spacing=spot_spacing,
            obs_names=np.asarray(getattr(adata, "obs_names"), dtype=object),
            var_names=np.asarray(getattr(adata, "var_names"), dtype=object),
            proximal_graph=proximal_graph,
        )

    def _estimate_spot_spacing(self, coordinates: ArrayLike) -> float:
        """Estimate the characteristic spacing between adjacent bins/spots."""
        np = _np()
        cKDTree = _cKDTree()

        coords = np.asarray(coordinates, dtype=float)
        if coords.ndim != 2 or coords.shape[1] < 2:
            raise ValueError("coordinates must be a two-dimensional array with at least two columns.")
        coords = coords[:, :2]
        if coords.shape[0] < 2:
            raise ValueError("At least two coordinates are required to estimate spot spacing.")

        sample_size = min(coords.shape[0], 2048)
        sample_idx = np.linspace(0, coords.shape[0] - 1, num=sample_size, dtype=int)
        tree = cKDTree(coords)
        distances, _ = tree.query(coords[sample_idx], k=2)
        distances = np.asarray(distances)
        if distances.ndim == 1:
            distances = distances.reshape(1, -1)
        nn_dist = distances[:, 1]
        nn_dist = nn_dist[np.isfinite(nn_dist)]
        if nn_dist.size == 0:
            raise ValueError("Unable to estimate spot spacing from the supplied coordinates.")

        positive = nn_dist[nn_dist > 0]
        if positive.size:
            nn_dist = positive
        return float(np.median(nn_dist))

    def _select_genes(
        self,
        counts: Any,
        gene_keep: Sequence[str] | None,
        var_names: ArrayLike,
        tissue_mask: ArrayLike,
    ) -> ArrayLike:
        """Select the genes to include in contamination estimation."""
        np = _np()

        var_names = np.asarray(var_names, dtype=object)
        counts_mat = counts
        if hasattr(counts_mat, "sum"):
            gene_sums = np.asarray(counts_mat.sum(axis=0)).ravel()
        else:
            gene_sums = np.sum(np.asarray(counts_mat, dtype=float), axis=0)

        if gene_keep is None:
            return gene_sums > float(self.config.gene_cutoff)

        requested = np.asarray(list(gene_keep), dtype=object)
        selected_mask = np.isin(var_names, requested)
        if not selected_mask.any():
            raise ValueError("Specified genes not found in raw data.")
        return selected_mask

    def _prepare_rss_system(
        self,
        obs_exp: ArrayLike,
        proximal_graph: Any,
        tissue_mask: ArrayLike,
    ) -> dict[str, Any]:
        """Build the sparse matrices and vectors needed by the RSS stage."""
        np = _np()

        obs = np.asarray(obs_exp, dtype=float).ravel()
        tissue_mask = np.asarray(tissue_mask, dtype=bool).ravel()
        if obs.ndim != 1:
            raise ValueError("obs_exp must be one-dimensional.")
        if tissue_mask.shape[0] != obs.shape[0]:
            raise ValueError("tissue_mask must have the same length as obs_exp.")

        tissue_idx = np.flatnonzero(tissue_mask)
        if tissue_idx.size == 0:
            raise ValueError("At least one tissue spot is required for RSS fitting.")

        tissue_obs = obs[tissue_idx]
        active_rel = np.flatnonzero(tissue_obs > 0)
        if active_rel.size == 0:
            active_rel = np.arange(tissue_idx.size)
        active_idx = tissue_idx[active_rel]

        graph = proximal_graph.tocsr()
        tissue_rows = graph[tissue_idx, :].tocsr()
        active_rows = tissue_rows[active_rel, :].tocsr()

        # HD-safe: do NOT form S'×S' products (would be >1 TiB at 421K spots).
        # Store the sparse factors and compute matvecs on-the-fly.
        w_yy = active_rows[:, tissue_idx].T[active_rel, :].tocsr()
        wt_z = np.asarray(active_rows @ obs, dtype=float).ravel()

        return {
            "obs": obs,
            "tissue_mask": tissue_mask,
            "tissue_idx": tissue_idx,
            "active_rel": active_rel,
            "active_idx": active_idx,
            "obs_tissue": tissue_obs,
            "obs_active": obs[active_idx],
            "obs_total": float(np.sum(obs)),
            "n_spots": int(obs.shape[0]),
            "n_tissue": int(tissue_idx.size),
            "n_active": int(active_rel.size),
            "active_rows": active_rows,
            "w_yy": w_yy,
            "wt_z": wt_z,
        }

    def _build_proximal_graph(
        self,
        coordinates: ArrayLike,
        *,
        radius: float,
        kernel: KernelName,
        tissue_mask: ArrayLike,
    ) -> Any:
        """Construct a sparse, local contamination graph.

        This method is the core Visium HD safeguard: it must only connect
        neighbors within the local radius cutoff and should return a sparse
        row-normalized matrix.
        """
        np = _np()
        sp = _sp_sparse()
        cKDTree = _cKDTree()

        coords = np.asarray(coordinates, dtype=float)
        if coords.ndim != 2 or coords.shape[1] < 2:
            raise ValueError("coordinates must be an (n_obs, >=2) array.")
        coords = coords[:, :2]

        tissue_mask = np.asarray(tissue_mask, dtype=bool)
        if tissue_mask.shape[0] != coords.shape[0]:
            raise ValueError("tissue_mask must have the same length as coordinates.")

        if not np.isfinite(radius) or radius <= 0:
            raise ValueError("radius must be a positive finite number.")

        tree = cKDTree(coords)
        neighborhoods = tree.query_ball_point(coords, r=float(radius))

        rows: list[int] = []
        cols: list[int] = []
        data: list[float] = []
        eps = np.finfo(float).eps
        gaussian_sigma = max(float(radius) / 2.0, eps)

        for row_idx, neighbors in enumerate(neighborhoods):
            neighbor_idx = np.asarray(neighbors, dtype=int)
            if neighbor_idx.size == 0:
                neighbor_idx = np.array([row_idx], dtype=int)

            deltas = coords[neighbor_idx] - coords[row_idx]
            dists = np.sqrt(np.sum(deltas * deltas, axis=1))

            kernel_weights = {
                "gaussian": np.exp(-(dists * dists) / (2.0 * gaussian_sigma * gaussian_sigma)),
                "linear": np.clip(float(radius) - dists, 0.0, None),
                "laplace": np.exp(-dists / gaussian_sigma),
                "cauchy": 1.0 / (1.0 + (dists / gaussian_sigma) ** 2),
            }
            weights = kernel_weights.get(kernel)
            if weights is None:
                raise ValueError(f"Unsupported kernel '{kernel}'.")

            weight_sum = float(np.sum(weights))
            if not np.isfinite(weight_sum) or weight_sum <= 0:
                neighbor_idx = np.array([row_idx], dtype=int)
                weights = np.array([1.0], dtype=float)
                weight_sum = 1.0

            rows.extend([row_idx] * neighbor_idx.size)
            cols.extend(neighbor_idx.tolist())
            data.extend((weights / weight_sum).tolist())

        return sp.coo_matrix((data, (rows, cols)), shape=(coords.shape[0], coords.shape[0])).tocsr()

    def _scan_candidate_radii(
        self,
        obs_exp: ArrayLike,
        context: SpatialContext,
        candidate_radii: Sequence[float],
        kernel: KernelName,
    ) -> list[CandidateFit]:
        """Fit the RSS objective for each candidate radius."""
        np = _np()
        optimize = _optimize()

        obs = np.asarray(obs_exp, dtype=float).ravel()
        tissue_mask = np.asarray(context.tissue_mask, dtype=bool).ravel()
        if obs.shape[0] != tissue_mask.shape[0]:
            raise ValueError("obs_exp and tissue_mask must have the same length.")

        tissue_idx = np.flatnonzero(tissue_mask)
        bg_idx = np.flatnonzero(~tissue_mask)
        total_sum = float(np.sum(obs))
        total_sum = total_sum if np.isfinite(total_sum) and total_sum > 0 else 1.0
        eps = np.finfo(float).eps

        tissue_obs = obs[tissue_idx]
        active_rel = np.flatnonzero(tissue_obs > 0)
        if active_rel.size == 0:
            active_rel = np.arange(tissue_idx.size)
        active_obs = tissue_obs[active_rel]
        if active_obs.sum() > 0:
            mu_init = active_obs / float(np.sum(active_obs)) * total_sum
        else:
            mu_init = np.full(active_rel.size, total_sum / max(active_rel.size, 1), dtype=float)

        if bg_idx.size > 0:
            bg_obs = obs[bg_idx]
            bleed_rate_init = (float(np.sum(bg_obs)) / max(bg_idx.size, 1)) * (obs.shape[0] / total_sum)
            bleed_rate_init = float(np.clip(bleed_rate_init, 1e-6, 1 - 1e-6))

            q25, q50 = np.quantile(bg_obs, [0.25, 0.5])
            bg_trim = bg_obs[(bg_obs >= q25) & (bg_obs <= q50)]
            uniform_cont = float(np.mean(bg_trim)) if bg_trim.size > 0 else float(np.mean(bg_obs))
            if not np.isfinite(uniform_cont):
                uniform_cont = 0.0
            distal_rate_init = uniform_cont / max(float(np.sum(bg_obs)), eps) * bg_idx.size
            distal_rate_init = float(np.clip(distal_rate_init, 0.1, 1.0))
        else:
            bleed_rate_init = 0.1
            distal_rate_init = 0.1

        candidate_fits: list[CandidateFit] = []
        bounds = [(0.0, 1.0), (0.0, 1.0)] + [(0.0, None)] * int(mu_init.size)
        starts = [
            np.concatenate(([bleed_rate_init, distal_rate_init], mu_init)),
            np.concatenate(([0.3, 0.3], mu_init)),
            np.concatenate(([0.5, 0.3], mu_init)),
        ]

        for candidate_radius in candidate_radii:
            if not np.isfinite(candidate_radius) or candidate_radius <= 0:
                raise ValueError("candidate_radii must contain positive finite values.")

            search_radius = float(candidate_radius) * float(context.spot_spacing)
            proximal_graph = self._build_proximal_graph(
                context.coordinates,
                radius=search_radius,
                kernel=kernel,
                tissue_mask=tissue_mask,
            )
            system = self._prepare_rss_system(obs, proximal_graph, tissue_mask)

            def objective(x: ArrayLike, _sys=system) -> float:
                return self._rss_objective(x, _sys)

            def gradient(x: ArrayLike, _sys=system) -> ArrayLike:
                return self._rss_gradient(x, _sys)

            opt_results = []
            for start in starts:
                start = np.asarray(start, dtype=float)
                if start.shape[0] != 2 + mu_init.size:
                    raise ValueError("Invalid initialization length for RSS optimization.")
                start[0] = float(np.clip(start[0], 1e-6, 1 - 1e-6))
                start[1] = float(np.clip(start[1], 1e-6, 1 - 1e-6))
                result = optimize.minimize(
                    objective,
                    start,
                    method="L-BFGS-B",
                    jac=gradient,
                    bounds=bounds,
                    options={"maxiter": 100},
                )
                opt_results.append(result)

            best_result = min(opt_results, key=lambda res: float(res.fun) if np.isfinite(res.fun) else np.inf)
            candidate_fits.append(
                CandidateFit(
                    radius=float(candidate_radius),
                    bleeding_rate=float(best_result.x[0]),
                    distal_rate=float(best_result.x[1]),
                    rss_value=float(best_result.fun),
                    proximal_graph=proximal_graph,
                    optimizer_result=best_result,
                )
            )

        return candidate_fits

    def _estimate_contamination_parameters(
        self,
        obs_exp: ArrayLike,
        context: SpatialContext,
        candidate_radii: Sequence[float],
        kernel: KernelName,
    ) -> CandidateFit:
        """Choose the best contamination parameters from the candidate scan."""
        candidate_fits = self._scan_candidate_radii(obs_exp, context, candidate_radii, kernel)
        if not candidate_fits:
            raise ValueError("No candidate radii were provided for contamination fitting.")
        return min(candidate_fits, key=lambda fit: float(fit.rss_value))

    def _rss_objective(
        self,
        params: Any,
        system: dict[str, Any],
    ) -> float:
        """Residual-sum-of-squares objective from the supplementary derivation."""
        np = _np()

        x = np.asarray(params, dtype=float).ravel()
        if x.size != 2 + system["n_active"]:
            raise ValueError("Parameter vector has incompatible length for the RSS objective.")

        bleed_rate = float(x[0])
        distal_rate = float(x[1])
        mu = x[2:]
        n_spots = system["n_spots"]
        obs_total = system["obs_total"]
        obs_active = system["obs_active"]
        active_rows = system["active_rows"]  # (S' × N) sparse
        w_yy = system["w_yy"]                # (S' × S') sparse
        wt_z = system["wt_z"]

        # Sparse matvec decomposition (HD-safe):
        # wt_w @ mu = active_rows @ (active_rows.T @ mu)
        At_mu = active_rows.T @ mu            # (N,)  sparse matvec
        WtW_mu = active_rows @ At_mu          # (S',) sparse matvec
        mu_dot_WtW_mu = float(mu @ WtW_mu)

        # wyy_t_wyy @ mu = w_yy @ mu + w_yy.T @ mu
        wyy_mu = w_yy @ mu + w_yy.T @ mu     # (S',) two sparse matvecs
        mu_dot_wyy_mu = float(mu @ wyy_mu)

        sum_mu = float(np.sum(mu))
        quad = (1.0 - bleed_rate) ** 2 * float(np.dot(mu, mu))
        quad += bleed_rate**2 * (1.0 - distal_rate) ** 2 * mu_dot_WtW_mu
        quad += bleed_rate * (1.0 - bleed_rate) * (1.0 - distal_rate) * mu_dot_wyy_mu
        quad += bleed_rate * distal_rate * (2.0 - bleed_rate * distal_rate) / float(n_spots) * (sum_mu**2)

        atz = (1.0 - bleed_rate) * obs_active
        atz = atz + bleed_rate * (1.0 - distal_rate) * wt_z
        atz = atz + bleed_rate * distal_rate / float(n_spots) * obs_total

        rss = float(np.dot(obs_active, obs_active)) + quad - 2.0 * float(np.dot(atz, mu))
        return float(rss)

    def _rss_gradient(
        self,
        params: Any,
        system: dict[str, Any],
    ) -> Any:
        """Gradient of the RSS objective.

        The implementation should follow the derived gradients for bleeding
        rate, distal rate, and latent tissue expression coefficients.
        """
        np = _np()

        x = np.asarray(params, dtype=float).ravel()
        if x.size != 2 + system["n_active"]:
            raise ValueError("Parameter vector has incompatible length for the RSS gradient.")

        bleed_rate = float(x[0])
        distal_rate = float(x[1])
        mu = x[2:]
        n_spots = system["n_spots"]
        obs_total = system["obs_total"]
        obs_active = system["obs_active"]
        active_rows = system["active_rows"]
        w_yy = system["w_yy"]
        wt_z = system["wt_z"]

        sum_mu = float(np.sum(mu))

        # Sparse matvec decomposition
        At_mu = active_rows.T @ mu
        wt_w_mu = active_rows @ At_mu
        wyy_mu = w_yy @ mu + w_yy.T @ mu

        at_a_mu = (1.0 - bleed_rate) ** 2 * mu
        at_a_mu = at_a_mu + bleed_rate**2 * (1.0 - distal_rate) ** 2 * wt_w_mu
        at_a_mu = at_a_mu + bleed_rate * (1.0 - bleed_rate) * (1.0 - distal_rate) * wyy_mu
        at_a_mu = at_a_mu + bleed_rate * distal_rate * (2.0 - bleed_rate * distal_rate) / float(n_spots) * sum_mu

        at_z = (1.0 - bleed_rate) * obs_active
        at_z = at_z + bleed_rate * (1.0 - distal_rate) * wt_z
        at_z = at_z + bleed_rate * distal_rate / float(n_spots) * obs_total

        g_mu = 2.0 * at_a_mu - 2.0 * at_z

        mu_dot_wt_w_mu = float(mu @ wt_w_mu)
        mu_dot_wyy_mu = float(mu @ wyy_mu)
        mu_dot_mu = float(np.dot(mu, mu))
        mu_sum_sq = sum_mu**2

        d_at_a_dr = 2.0 * (bleed_rate - 1.0) * mu_dot_mu
        d_at_a_dr += 2.0 * bleed_rate * (1.0 - distal_rate) ** 2 * mu_dot_wt_w_mu
        d_at_a_dr += (1.0 - 2.0 * bleed_rate) * (1.0 - distal_rate) * mu_dot_wyy_mu
        d_at_a_dr += 2.0 * (distal_rate - bleed_rate * distal_rate**2) / float(n_spots) * mu_sum_sq

        d_at_z_dr = float(np.dot(mu, (1.0 - distal_rate) * wt_z + distal_rate / float(n_spots) * obs_total - obs_active))
        g_bleed = d_at_a_dr - 2.0 * d_at_z_dr

        d_at_a_dc = 2.0 * bleed_rate**2 * (distal_rate - 1.0) * mu_dot_wt_w_mu
        d_at_a_dc += bleed_rate * (bleed_rate - 1.0) * mu_dot_wyy_mu
        d_at_a_dc += 2.0 * (bleed_rate - bleed_rate**2 * distal_rate) / float(n_spots) * mu_sum_sq

        d_at_z_dc = float(np.dot(mu, bleed_rate / float(n_spots) * obs_total - bleed_rate * wt_z))
        g_distal = d_at_a_dc - 2.0 * d_at_z_dc

        return np.concatenate(([g_bleed, g_distal], g_mu))

    def _run_em(
        self,
        raw_counts: Any,
        decont_init: Any,
        *,
        bleeding_rate: float,
        distal_rate: float,
        proximal_graph: Any,
        tissue_mask: Any,
        max_iter: int,
        tol: float,
    ) -> tuple[Any, Any, int]:
        """Run the EM loop for true-expression estimation.

        The E-step should compute the expected stayed and contaminated counts,
        while the M-step should update the latent decontaminated expression
        matrix. Distal contamination must remain an explicit scalar/vector term.
        """
        np = _np()

        if max_iter <= 0:
            raise ValueError("max_iter must be a positive integer.")
        if tol < 0:
            raise ValueError("tol must be non-negative.")

        tissue_mask = np.asarray(tissue_mask, dtype=bool).ravel()
        tissue_idx = np.flatnonzero(tissue_mask)
        if tissue_idx.size == 0:
            raise ValueError("At least one tissue spot is required for EM fitting.")

        X = raw_counts.toarray() if hasattr(raw_counts, "toarray") else raw_counts
        X = np.asarray(X, dtype=float)
        if X.ndim != 2:
            raise ValueError("raw_counts must be a two-dimensional gene-by-spot matrix.")
        if X.shape[1] != tissue_mask.shape[0]:
            raise ValueError("raw_counts and tissue_mask must have compatible dimensions.")

        X_tissue = X[:, tissue_idx]
        if decont_init is not None:
            init_arr = np.asarray(decont_init, dtype=float)
            if init_arr.shape != X_tissue.shape:
                raise ValueError("decont_init has incompatible shape for the tissue subset.")

        tissue_sum = float(np.sum(X_tissue))
        total_sum = float(np.sum(X))
        scale_factor = total_sum / tissue_sum if tissue_sum > 0 else 1.0
        mu = np.asarray(X_tissue * scale_factor, dtype=float)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        mu = np.clip(mu, 0.0, None)

        loglh_trace: list[float] = []
        n_it = 1
        while n_it <= max_iter:
            stayed_state, contam_state, loglh = self._e_step(
                raw_counts=raw_counts,
                decont_current=mu,
                bleeding_rate=bleeding_rate,
                distal_rate=distal_rate,
                proximal_graph=proximal_graph,
                tissue_mask=tissue_mask,
            )
            mu_new = self._m_step(stayed_state, contam_state)

            denom = np.maximum(np.abs(mu), 1e-12)
            rel_change = float(np.max(np.abs(mu_new - mu) / denom))
            loglh_trace.append(float(loglh))
            mu = np.asarray(mu_new, dtype=float)

            if rel_change < tol:
                break

            n_it += 1

        return mu, np.asarray(loglh_trace, dtype=float), len(loglh_trace)

    def _e_step(
        self,
        raw_counts: Any,
        decont_current: Any,
        bleeding_rate: float,
        distal_rate: float,
        proximal_graph: Any,
        tissue_mask: Any,
    ) -> tuple[Any, Any, float]:
        """Compute the expected latent stayed and contaminated counts."""
        np = _np()

        X = raw_counts.toarray() if hasattr(raw_counts, "toarray") else raw_counts
        X = np.asarray(X, dtype=float)
        mu = np.asarray(decont_current, dtype=float)
        tissue_mask = np.asarray(tissue_mask, dtype=bool).ravel()
        tissue_idx = np.flatnonzero(tissue_mask)
        if X.ndim != 2 or mu.ndim != 2:
            raise ValueError("raw_counts and decont_current must both be two-dimensional.")
        if X.shape[1] != tissue_mask.shape[0]:
            raise ValueError("raw_counts and tissue_mask must have compatible dimensions.")
        if mu.shape[1] != tissue_idx.size:
            raise ValueError("decont_current must have one column per tissue spot.")

        n_spots = X.shape[1]
        eps = np.finfo(float).eps
        W_tissue = proximal_graph[tissue_idx, :].tocsr()

        stayed = mu * (1.0 - bleeding_rate)
        proximal_bleed = (mu * bleeding_rate * (1.0 - distal_rate)) @ W_tissue
        distal_bleed = (mu.sum(axis=1, keepdims=True) * bleeding_rate * distal_rate) / float(n_spots)
        eta = proximal_bleed + distal_bleed
        eta[:, tissue_idx] += stayed

        eta_safe = np.maximum(eta, eps)
        expected_stayed = X[:, tissue_idx] * (stayed / eta_safe[:, tissue_idx])
        R = np.divide(X, eta_safe, out=np.zeros_like(X, dtype=float), where=eta_safe > 0)

        loglh = float(np.sum(np.where(X > 0, X * np.log(eta_safe), 0.0) - eta_safe))

        stayed_state = {
            "expected_stayed": expected_stayed,
        }
        contam_state = {
            "R": R,
            "mu": mu,
            "W_tissue": W_tissue,
            "bleeding_rate": float(bleeding_rate),
            "distal_rate": float(distal_rate),
            "n_spots": int(n_spots),
        }
        return stayed_state, contam_state, loglh

    def _m_step(
        self,
        stayed_expectation: Any,
        contaminated_expectation: Any,
    ) -> Any:
        """Update the latent decontaminated expression matrix."""
        np = _np()

        expected_stayed = np.asarray(stayed_expectation["expected_stayed"], dtype=float)
        R = np.asarray(contaminated_expectation["R"], dtype=float)
        mu = np.asarray(contaminated_expectation["mu"], dtype=float)
        W_tissue = contaminated_expectation["W_tissue"]
        bleeding_rate = float(contaminated_expectation["bleeding_rate"])
        distal_rate = float(contaminated_expectation["distal_rate"])
        n_spots = int(contaminated_expectation["n_spots"])

        prox_term = np.asarray(R @ W_tissue.T, dtype=float)
        distal_term = np.sum(R, axis=1, keepdims=True)
        sum_B = mu * bleeding_rate * (
            (1.0 - distal_rate) * prox_term + (distal_rate / float(n_spots)) * distal_term
        )

        mu_new = expected_stayed + sum_B
        mu_new = np.where(np.isfinite(mu_new), mu_new, 0.0)
        mu_new = np.clip(mu_new, 0.0, None)
        return mu_new

    def _compute_contamination_rate(
        self,
        decont_total_counts: Any,
        bleeding_rate: float,
        distal_rate: float,
        proximal_weight_matrix: Any,
    ) -> Any:
        """Estimate contamination proportion per tissue bin/spot."""
        np = _np()

        if self.context_ is None:
            raise ValueError("Spatial context is not available for contamination-rate calculation.")

        decont_total_counts = np.asarray(decont_total_counts, dtype=float).ravel()
        tissue_mask = np.asarray(self.context_.tissue_mask, dtype=bool)
        tissue_idx = np.flatnonzero(tissue_mask)
        if decont_total_counts.shape[0] != tissue_idx.size:
            raise ValueError("decont_total_counts must have one value per tissue spot.")

        W = proximal_weight_matrix.tocsr() if hasattr(proximal_weight_matrix, "tocsr") else proximal_weight_matrix
        W_tissue = W[tissue_idx, :][:, tissue_idx]
        n_spots = tissue_mask.shape[0]
        distal_weight = float(getattr(proximal_weight_matrix, "distal_rate", 0.0))

        stayed_counts = decont_total_counts * (1.0 - bleeding_rate)
        if W_tissue.shape[0] > 0:
            stayed_counts = stayed_counts + decont_total_counts * bleeding_rate * np.asarray(W_tissue.diagonal()).ravel()

        proximal_received = np.asarray((decont_total_counts * bleeding_rate * (1.0 - distal_weight)) @ W_tissue, dtype=float).ravel()
        distal_received = np.full(
            decont_total_counts.shape[0],
            float(np.sum(decont_total_counts * bleeding_rate) * distal_weight / max(n_spots, 1)),
            dtype=float,
        )
        fitted_total_counts = decont_total_counts * (1.0 - bleeding_rate) + proximal_received + distal_received

        received_counts = fitted_total_counts - stayed_counts
        denom = np.maximum(fitted_total_counts, np.finfo(float).eps)
        contamination_rate = np.divide(received_counts, denom, out=np.zeros_like(received_counts), where=denom > 0)
        contamination_rate = np.clip(contamination_rate, 0.0, 1.0)
        return contamination_rate

    def _assemble_result(
        self,
        adata: AnnData,
        fit: SpotCleanFit,
        decont_matrix: Any,
    ) -> AnnData:
        """Write the fitted result back into an AnnData object."""
        np = _np()
        sp = _sp_sparse()

        if self.context_ is None:
            raise ValueError("Spatial context is not available for result assembly.")

        adata_out = adata
        if decont_matrix is None:
            raise ValueError("decont_matrix cannot be None.")

        decont_matrix = decont_matrix.copy() if hasattr(decont_matrix, "copy") else np.asarray(decont_matrix)
        target_shape = getattr(adata_out, "shape", None)
        if target_shape is None:
            raw = getattr(adata_out, "X", None)
            target_shape = getattr(raw, "shape", None)
        if target_shape is None:
            raise ValueError("Unable to determine the AnnData shape for result assembly.")

        if getattr(decont_matrix, "shape", None) != target_shape:
            tissue_mask = np.asarray(self.context_.tissue_mask, dtype=bool)
            tissue_idx = np.flatnonzero(tissue_mask)
            selected_names = np.asarray(fit.decontaminated_genes, dtype=object)
            var_names = np.asarray(getattr(adata_out, "var_names"), dtype=object)
            selected_idx = np.flatnonzero(np.isin(var_names, selected_names))

            if hasattr(decont_matrix, "shape") and decont_matrix.shape == (selected_idx.size, tissue_idx.size):
                if sp.issparse(decont_matrix):
                    full = sp.lil_matrix(target_shape, dtype=decont_matrix.dtype)
                    if tissue_idx.size > 0 and selected_idx.size > 0:
                        full[np.ix_(tissue_idx, selected_idx)] = decont_matrix.T
                    decont_matrix = full.tocsr()
                else:
                    full = np.zeros(target_shape, dtype=float)
                    if tissue_idx.size > 0 and selected_idx.size > 0:
                        full[np.ix_(tissue_idx, selected_idx)] = np.asarray(decont_matrix, dtype=float).T
                    decont_matrix = full
            else:
                raise ValueError("decont_matrix must match the AnnData shape or the fitted tissue/selected-gene shape.")

        if getattr(adata_out, "layers", None) is None:
            adata_out.layers = {}
        adata_out.layers['decont'] = decont_matrix

        contamination_full = np.zeros(target_shape[0], dtype=float)
        contamination_rate = np.asarray(fit.contamination_rate, dtype=float).ravel()
        tissue_idx = np.flatnonzero(np.asarray(self.context_.tissue_mask, dtype=bool))
        if contamination_rate.size > 0:
            contamination_full[tissue_idx[: contamination_rate.size]] = contamination_rate

        obs = getattr(adata_out, "obs", None)
        if obs is None:
            raise ValueError("AnnData object is missing obs metadata.")
        obs["spotclean_contamination_rate"] = contamination_full

        if getattr(adata_out, "uns", None) is None:
            adata_out.uns = {}
        adata_out.uns["spotclean_hd_params"] = {
            "bleeding_rate": float(fit.bleeding_rate),
            "distal_rate": float(fit.distal_rate),
            "contamination_radius": float(fit.contamination_radius),
        }

        return adata_out


def spotclean_hd(adata: AnnData, **kwargs: Any) -> AnnData:
    """Functional convenience wrapper around :class:`SpotCleanHD`."""
    config = kwargs.pop("config", None)
    return SpotCleanHD(config=config).fit_transform(adata, **kwargs)


__all__ = [
    "CandidateFit",
    "KernelName",
    "SpatialContext",
    "SpotCleanConfig",
    "SpotCleanFit",
    "SpotCleanHD",
    "spotclean_hd",
]




