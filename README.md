# SpotCleanHD

Sparse Python reimplementation of [SpotClean](https://github.com/zijianni/SpotClean)
for spatial transcriptomics, with an AnnData interface and memory-conscious
changes for large 10x Visium HD slides.

> **Status: alpha research software.** This is an independent Python port and
> is not affiliated with or endorsed by the original SpotClean authors. Validate
> its output on your assay before drawing biological conclusions.

SpotClean models “spot swapping”: RNA captured away from its source through a
combination of local spatial bleeding and slide-wide distal contamination. This
port follows the published model while replacing dense operations that do not
scale to HD data.

## Motivation: Visium HD without the memory failure

The original R package was designed around standard Visium data. When it was
applied to the much larger number of capture bins in a Visium HD slide, the
motivating analysis exhausted the available memory before cleaning completed.
SpotCleanHD was created to preserve the SpotClean model while removing that
scaling bottleneck. It completed the motivating Visium HD workflow and remains
usable on standard Visium data.

The main scalability changes are:

- radius-limited `cKDTree` queries instead of a dense all-pairs distance matrix;
- sparse proximal-contamination graphs;
- a rank-one calculation for distal contamination instead of a dense all-ones
  matrix;
- two-dimensional EM marginals instead of a gene × source × receiver tensor;
- configurable gene chunks, so peak EM memory can be traded for runtime.

The chimeric validation below shows comparable cleaning behaviour to the R
implementation: expression contrast is similar, cross-species contamination is
reduced on all three datasets, and the Python result is close to the R result
while not being numerically identical. During development, SpotCleanHD was also
observed to run faster on standard Visium. A reproducible matched timing
benchmark is now included; exact runtime numbers will be added after it is run
on the official datasets and the machine details are recorded.

## Installation

After the first PyPI release, users will be able to install the package with:

```bash
python -m pip install spotcleanhd
```

Until then, install it from the repository:

```bash
git clone https://github.com/iluha116/SpotcleanHDpy.git
cd SpotcleanHDpy
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Python 3.10 or newer is required. The runtime depends only on NumPy, SciPy, and
AnnData. Contributors can install `.[dev]`; the reproducibility scripts require
`.[validation]`.

## Quick start

```python
import anndata as ad

from spotcleanhd import SpotCleanConfig, SpotCleanHD

adata = ad.read_h5ad("slide_with_raw_counts.h5ad")

config = SpotCleanConfig(
    candidate_radii=(5, 10, 15, 20, 25, 30),
    max_iter=30,
    tol=1.0,
    gene_chunk_size=100,
    verbose=True,
)

cleaned = SpotCleanHD(config).fit_transform(adata)
cleaned.write_h5ad("slide_spotcleanhd.h5ad")
```

If raw counts are stored in a layer, use
`SpotCleanConfig(counts_layer="counts")`.

### Input contract

The AnnData object must contain:

- raw, non-negative UMI counts in `adata.X`, or in `counts_layer`;
- finite two-dimensional coordinates in `adata.obsm["spatial"]`;
- a boolean or `0`/`1` tissue mask in `adata.obs["in_tissue"]`;
- at least one tissue bin and one background bin.

Do not pass normalized or log-transformed expression. Background bins identify
the contamination process and therefore cannot be omitted.

The result contains tissue bins only. Decontaminated expression is in
`cleaned.X`, per-bin contamination is in
`cleaned.obs["per_spot_contamination"]`, and fitted parameters and diagnostics
are in `cleaned.uns["spotclean"]`. A fitted model is tied to one slide and its
observation/gene ordering; use a separate model for each slide.

## Command line

For a prepared `.h5ad` file satisfying the input contract:

```bash
spotcleanhd input.h5ad output.h5ad \
  --radii 5,10,15,20,25,30 \
  --gene-chunk-size 100
```

Run `spotcleanhd --help` for all options.

## Configuration and scaling

| Setting | Default | Meaning |
| --- | ---: | --- |
| `candidate_radii` | `5, 10, 15, 20, 25, 30` | Candidate contamination radii in estimated inter-bin spacings |
| `kernel` | `gaussian` | Proximal kernel: `gaussian`, `linear`, `laplace`, or `cauchy` |
| `max_iter` | `30` | Maximum EM iterations per gene chunk |
| `tol` | `1.0` | Maximum absolute change used for EM convergence |
| `gene_chunk_size` | `100` | Genes processed together; lower values reduce peak memory |
| `top_high_genes` | `5000` | Upper limit for genes used to fit global parameters |
| `min_genes` | `100` | Minimum genes used to fit global parameters |
| `counts_layer` | `None` | Optional AnnData layer containing raw counts |

The spatial graph remains sparse, but EM uses dense arrays approximately
`gene_chunk_size × n_bins` in size. For very large slides, begin with a chunk
size of 25–100 and monitor memory. Radii are measured in estimated bin spacings,
not micrometres; tune them to the bin size and expected contamination range.

## Validation results

The repository includes a comparison with the original R SpotClean
implementation on the three human/mouse chimeric datasets used by the upstream
project. The benchmark used radii `(5, 10, 15, 20, 25, 30)`, 50 EM iterations,
tolerance `1.0`, a `0.1` mean-expression cutoff, and at least 2,000 genes for
parameter fitting.

![Raw, R SpotClean, and Python comparison across three chimeric datasets](https://raw.githubusercontent.com/iluha116/SpotcleanHDpy/master/docs/assets/cross_dataset_comparison.png)

| Metric | Observed result for this Python port |
| --- | --- |
| LPSS cross-species contamination (lower is better) | Lower than raw on all three datasets; lower than R SpotClean on S1 and S2, slightly higher than R on S3 |
| Mean absolute log fold-change (higher is better) | Similar to raw and R; best on S1, between raw and R on S2 and S3 |
| Adjusted Rand index (higher is better) | Mixed: improved over raw on S2, lower on S1, approximately unchanged on S3 |
| Cross-species MSE (lower is better) | Worse than raw and close to the R output, showing a cleanup/fidelity trade-off |

The results support reduction of the primary cross-species contamination
signal; they do not show universal improvement in every downstream metric.
Large datasets and generated outputs are excluded. The workflow is documented
under [`benchmarks/`](https://github.com/iluha116/SpotcleanHDpy/tree/master/benchmarks).

### Runtime comparison

`benchmarks/compare_models.py` now times the model call in each language using
the same datasets, candidate radii, iteration limit, and tolerance. It excludes
data loading, result serialization, metric calculation, and plotting from both
measurements. The comparison is conservative for SpotCleanHD because its timed
call validates and decontaminates all genes, while R's preceding `createSlide()`
filtering is outside the R timer. A forced run avoids accidentally reporting
cached-output times:

```bash
python benchmarks/compare_models.py --force --repeats 3 \
  --gene-chunk-size 100
```

The command creates detailed and summary CSV files, a README-ready Markdown
table at `results/runtime_comparison.md`, and
`results/benchmark_environment.json` with the machine and software versions.
Timing data are not checked in yet because the external benchmark archive is
not present in this repository. Download instructions are in
[`benchmarks/README.md`](https://github.com/iluha116/SpotcleanHDpy/blob/master/benchmarks/README.md).

## Package and repository layout

```text
spotcleanhd/      installed library and CLI
tests/            fast synthetic regression tests
examples/         optional Space Ranger loading examples
benchmarks/       optional R/Python reproducibility scripts
docs/             review, publishing guide, and README asset
pyproject.toml    build metadata and dependencies
```

Only `spotcleanhd` is installed. Data, generated plots/results, prototype
implementations, caches, build directories, and one-off diagnostics have been
removed or ignored. The detailed engineering review is in
[`docs/REVIEW.md`](https://github.com/iluha116/SpotcleanHDpy/blob/master/docs/REVIEW.md).

Run the local release checks with:

```bash
pytest -q
python -m build
python -m twine check dist/*
```

## Existing Python ports and project name

Prior-art and package-name checks were performed on 2026-11-28. The maintained
original remains an R/Bioconductor package, and no Python translation of that
package was found on PyPI or in public GitHub search. Neither `spotclean` nor
`spotcleanhd` was registered on PyPI at the time of the check. The similarly
named public Python projects that did appear—[PrachiDPatel/spotclean](https://github.com/PrachiDPatel/spotclean)
and [jalbino0/SpotClean](https://github.com/jalbino0/SpotClean)—are Spotify
playlist-cleaning tools, unrelated to spatial transcriptomics. Other Python
spatial decontamination methods exist, but they implement different algorithms
rather than a SpotClean port.

This is a best-effort public search, not a guarantee of uniqueness. The
`spotcleanhd` name is not reserved until the first successful PyPI upload.

## Publishing

The repository now builds both a source distribution and a universal wheel.
Follow [`docs/PUBLISHING.md`](https://github.com/iluha116/SpotcleanHDpy/blob/master/docs/PUBLISHING.md)
for TestPyPI testing, the recommended PyPI trusted-publishing setup, versioning,
tagging, and post-upload verification. Configure the PyPI publisher first;
publishing a GitHub Release then triggers the included workflow.

## Citation

This work is based on:

> Ni Z, Prasad A, Chen S, et al. SpotClean adjusts for spot swapping in spatial
> transcriptomics data. *Nature Communications*. 2022;13:2971.
> [doi:10.1038/s41467-022-30587-y](https://doi.org/10.1038/s41467-022-30587-y)

Please cite the original SpotClean paper when using this port. The maintained R
package is available through
[Bioconductor](https://bioconductor.org/packages/SpotClean/).

## License

GNU General Public License v3.0, matching the upstream SpotClean package. See
[LICENSE](LICENSE).
