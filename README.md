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
while not being numerically identical. On the same three standard-Visium
examples, the matched benchmark below measured SpotCleanHD at 1.57×–2.53× the
speed of the original R model call. The original implementation failed with an
out-of-memory error on the motivating Visium HD analysis; SpotCleanHD completed
that workflow using its sparse, chunked implementation.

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

![Raw, R SpotClean, and SpotCleanHD comparison across three chimeric datasets](https://raw.githubusercontent.com/iluha116/SpotcleanHDpy/master/docs/assets/cross_dataset_comparison.png)

| Dataset | Model | LPSS ↓ | MeanAbsLogFC ↑ | ARI ↑ | MSE ↓ |
| --- | --- | ---: | ---: | ---: | ---: |
| S1 | Raw | 0.127742 | 0.016039 | 0.116443 | 1.831805 |
| S1 | Original R SpotClean | 0.103672 | 0.016444 | 0.132108 | 2.641911 |
| S1 | SpotCleanHD | **0.097747** | **0.016619** | 0.123963 | 2.522138 |
| S2 | Raw | 0.224479 | **0.028018** | 0.206104 | **0.342442** |
| S2 | Original R SpotClean | 0.191539 | 0.026481 | **0.224476** | 0.614343 |
| S2 | SpotCleanHD | **0.178348** | 0.027798 | 0.178136 | 0.610166 |
| S3 | Raw | 0.159658 | **0.018917** | 0.369630 | **0.047844** |
| S3 | Original R SpotClean | **0.138323** | 0.017921 | **0.436693** | 0.068662 |
| S3 | SpotCleanHD | 0.145159 | 0.018614 | 0.436388 | 0.075758 |

LPSS, the primary cross-species contamination measure, decreased from raw data
on all three slides. SpotCleanHD had the lowest LPSS on S1 and S2; R SpotClean
was lower on S3. Expression contrast stayed close to both the raw and R values.
ARI improved over raw on S1 and S3, was lower on S2, and nearly matched R on
S3. MSE remained close to the R result but was higher than raw, illustrating the
same cleanup/fidelity trade-off seen with the original method.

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
  --max-iter 50 --tol 1.0 \
  --gene-chunk-size 100
```

| Dataset | Original R SpotClean, median (range) | SpotCleanHD, median (range) | Speedup |
| --- | ---: | ---: | ---: |
| S1 | 128.65 s (125.87–130.83) | 82.15 s (78.53–83.50) | **1.57×** |
| S2 | 407.19 s (334.87–517.96) | 161.24 s (149.35–173.82) | **2.53×** |
| S3 | 347.77 s (275.87–434.10) | 146.12 s (140.26–166.06) | **2.38×** |

Each value summarizes three forced runs on one Apple-silicon MacBook with 8
logical CPUs, macOS 15.7.9, Python 3.13.5, and R 4.5.3. These are single-machine
measurements, not universal performance guarantees. The command also creates
detailed CSV reports and `results/benchmark_environment.json`; generated
outputs stay untracked because they depend on the external benchmark archive.
Download and reproduction instructions are in
[`benchmarks/README.md`](https://github.com/iluha116/SpotcleanHDpy/blob/master/benchmarks/README.md).

### Spatial visual checks

The exploratory paper-style panels place **Raw**, **R SpotClean**, and
**SpotCleanHD** side by side with a shared color scale. Visual review of the
pancreatic-cancer markers `TM4SF1` and `PRSS1`, and colorectal-cancer
immunoglobulin markers including `IGHG1`, showed SpotCleanHD preserving the
broad spatial patterns visible in both the raw and R-cleaned data. This is a
qualitative sanity check rather than a quantitative performance claim. The
panels can be regenerated with `benchmarks/run_pancreatic.py` and
`benchmarks/run_colorectal.py`; their large source data and generated outputs
are not included in the package.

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
