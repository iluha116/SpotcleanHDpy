from __future__ import annotations

import anndata as ad
import numpy as np
import pytest
import scipy.sparse as sp

import spotcleanhd.model as model_module
from spotcleanhd import KernelType, SpotCleanConfig, SpotCleanHD
from spotcleanhd.cli import _parse_radii


def make_small_adata() -> ad.AnnData:
    """Create a deterministic slide with tissue and background bins."""
    rng = np.random.default_rng(42)
    y, x = np.mgrid[:5, :5]
    coords = np.column_stack([x.ravel(), y.ravel()]).astype(float)
    tissue = (
        (x.ravel() >= 1)
        & (x.ravel() <= 3)
        & (y.ravel() >= 1)
        & (y.ravel() <= 3)
    )
    tissue_means = np.array([8.0, 4.0, 2.0, 1.0, 0.5, 0.2])
    background_means = np.array([1.0, 0.5, 0.2, 0.1, 0.05, 0.02])
    means = np.where(tissue[:, None], tissue_means, background_means)
    counts = rng.poisson(means)

    adata = ad.AnnData(X=sp.csr_matrix(counts))
    adata.obs_names = [f"spot-{i}" for i in range(adata.n_obs)]
    adata.var_names = [f"gene-{i}" for i in range(adata.n_vars)]
    adata.obs["in_tissue"] = tissue.astype(int)
    adata.obsm["spatial"] = coords
    return adata


def small_config(**overrides) -> SpotCleanConfig:
    values = {
        "candidate_radii": (1, 2),
        "max_iter": 3,
        "tol": 0.01,
        "top_high_genes": 4,
        "mean_expr_cutoff": 0.1,
        "min_genes": 2,
        "n_optim_inits": 1,
        "optim_max_iter": 20,
        "gene_chunk_size": 2,
        "verbose": False,
    }
    values.update(overrides)
    return SpotCleanConfig(**values)


def test_fit_transform_preserves_identity_and_emits_diagnostics(tmp_path) -> None:
    adata = make_small_adata()
    original = adata.X.copy()

    model = SpotCleanHD(small_config())
    cleaned = model.fit_transform(adata)

    tissue_mask = adata.obs["in_tissue"].to_numpy(dtype=bool)
    assert cleaned.shape == (int(tissue_mask.sum()), adata.n_vars)
    assert cleaned.obs_names.tolist() == adata.obs_names[tissue_mask].tolist()
    assert cleaned.var_names.tolist() == adata.var_names.tolist()
    assert sp.issparse(cleaned.X)
    assert np.isfinite(cleaned.X.data).all()
    assert np.all(cleaned.X.data >= 0)
    assert (adata.X != original).nnz == 0

    contamination = cleaned.obs["per_spot_contamination"].to_numpy()
    assert np.isfinite(contamination).all()
    assert np.all((0 <= contamination) & (contamination <= 1))

    metadata = cleaned.uns["spotclean"]
    assert metadata["n_genes_decontaminated"] == adata.n_vars
    assert 0 < metadata["n_genes_parameter_fit"] <= adata.n_vars
    assert metadata["contamination_radius"] in small_config().candidate_radii
    assert 0 < metadata["bleed_rate"] <= 1
    assert 0.1 <= metadata["distal_rate"] <= 1
    assert metadata["config"]["counts_source"] == "X"

    graph = model._proximal_graph.weight_matrix
    np.testing.assert_allclose(np.asarray(graph.sum(axis=1)).ravel(), 1.0)

    output_path = tmp_path / "cleaned.h5ad"
    cleaned.write_h5ad(output_path)
    reloaded = ad.read_h5ad(output_path)
    assert reloaded.shape == cleaned.shape
    assert reloaded.uns["spotclean"]["config"]["kernel"] == "gaussian"


def test_transform_rejects_reordered_observations() -> None:
    adata = make_small_adata()
    model = SpotCleanHD(small_config()).fit(adata)

    reordered = adata[adata.obs_names[::-1]].copy()
    with pytest.raises(ValueError, match="Observation names or ordering"):
        model.transform(reordered)


def test_optimizer_initialization_count_is_honored(monkeypatch) -> None:
    calls = []
    original_minimize = model_module.minimize

    def counting_minimize(*args, **kwargs):
        calls.append(1)
        return original_minimize(*args, **kwargs)

    monkeypatch.setattr(model_module, "minimize", counting_minimize)
    config = small_config(candidate_radii=(1,), n_optim_inits=2)
    SpotCleanHD(config).fit(make_small_adata())

    assert len(calls) == 2


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("candidate_radii", (), "at least one"),
        ("candidate_radii", (0, 2), "positive integers"),
        ("max_iter", 0, "max_iter"),
        ("tol", 0, "tol"),
        ("gene_chunk_size", -1, "gene_chunk_size"),
    ],
)
def test_config_rejects_invalid_values(field, value, message) -> None:
    with pytest.raises(ValueError, match=message):
        SpotCleanConfig(**{field: value})


def test_config_accepts_kernel_string() -> None:
    assert SpotCleanConfig(kernel="laplace").kernel is KernelType.LAPLACE


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        (
            lambda adata: adata.obs.__setitem__(
                "in_tissue", [2] * adata.n_obs
            ),
            "only boolean or 0/1",
        ),
        (
            lambda adata: adata.obsm.__setitem__(
                "spatial",
                np.full((adata.n_obs, 2), np.nan),
            ),
            "Spatial coordinates contain",
        ),
    ],
)
def test_input_validation(mutator, message) -> None:
    adata = make_small_adata()
    mutator(adata)
    with pytest.raises(ValueError, match=message):
        SpotCleanHD(small_config()).fit(adata)


def test_counts_layer_is_used_when_configured() -> None:
    adata = make_small_adata()
    adata.layers["counts"] = adata.X.copy()
    adata.X = sp.csr_matrix(np.zeros(adata.shape))

    cleaned = SpotCleanHD(small_config(counts_layer="counts")).fit_transform(adata)
    assert cleaned.X.nnz > 0


def test_cli_radius_parser() -> None:
    assert _parse_radii("5, 10,15") == (5, 10, 15)
    with pytest.raises(Exception, match="positive integers"):
        _parse_radii("5,0")
