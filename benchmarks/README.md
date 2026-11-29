# Reproducibility benchmarks

This directory contains the optional scripts used to compare SpotCleanHD with
the original R SpotClean implementation. They are not imported by the package
and are not needed by end users.

The comparison requires the official external datasets, R with the `SpotClean`
package, and the Python `validation` dependencies.

## Download the original examples

Download only **human_mouse chimeric data.zip** from the paper's
[Zenodo record](https://zenodo.org/records/6478458). The archive is 758.7 MB;
its published MD5 is `ff05a30c5d7703d3cd818a219d384cff`. It contains all three
standard-Visium examples used by the comparison.

From the repository root:

```bash
mkdir -p reference/original_spotclean_with_data
curl -L \
  'https://zenodo.org/records/6478458/files/human_mouse%20chimeric%20data.zip?download=1' \
  -o /tmp/spotclean-chimeric.zip
unzip /tmp/spotclean-chimeric.zip \
  -d reference/original_spotclean_with_data
```

The expected layout is:

```text
reference/original_spotclean_with_data/
└── human_mouse chimeric data/
    ├── 1_S1_manual/
    ├── 2_S2_manual/
    └── 3_S3_manual/
```

The `reference/` directory is ignored by Git and must not be committed.

## Install benchmark dependencies

Install the maintained R package and the optional Python dependencies:

```bash
Rscript -e 'if (!requireNamespace("BiocManager", quietly=TRUE)) install.packages("BiocManager"); BiocManager::install("SpotClean")'
python -m pip install -e ".[validation]"
```

## Run the comparison

Start with one dataset and one timed run:

```bash
python benchmarks/compare_models.py \
  --datasets 1_S1_manual \
  --force --repeats 1
```

For the publishable three-dataset comparison, use three repetitions:

```bash
python benchmarks/compare_models.py \
  --force --repeats 3 \
  --max-iter 50 --tol 1.0 \
  --gene-chunk-size 100
```

`--force` is essential for timing: without it, existing outputs are reused and
no new runtime is claimed. The script measures only `spotclean()` in R and
`SpotCleanHD.fit_transform()` in Python. Both runs use radii
`(5, 10, 15, 20, 25, 30)` and the same iteration limit and tolerance.

This is a conservative comparison for SpotCleanHD: the R timer starts after
`createSlide()` has filtered low-expression genes, whereas the Python timer
includes validation, graph construction, parameter fitting, and decontamination
of all genes. The report therefore compares the supported model calls, not an
identical count of low-level operations.

Generated outputs include:

- `results/all_datasets_comparison.csv`: cleaning-quality metrics;
- `results/runtime_comparison.csv`: every timed repetition;
- `results/runtime_comparison_summary.csv`: median/min/max time;
- `results/runtime_speedups.csv`: R time divided by SpotCleanHD time;
- `results/runtime_comparison.md`: table ready to add to the root README;
- `results/benchmark_environment.json`: machine and software versions;
- `plots/cross_dataset_comparison.png`: cleaning-quality plot.

The main entry points are:

- `compare_models.py`: compare cleaning quality and matched model runtime on
  the three human/mouse chimeric datasets;
- `run_spotclean_batch.R`: run the upstream R implementation for one dataset;
- `validate_spotcleanpy_results.py`: compute validation metrics;
- `plot_paper_reproductions.py`: generate detailed spatial plots;
- `run_pancreatic.py` and `run_colorectal.py`: exploratory tissue comparisons.

The measured three-run summary and cleaning-quality table are reported in the
root README. Figures use the panel labels **Raw**, **R SpotClean**, and
**SpotCleanHD**.

Large source data, generated `.h5ad`/Matrix Market files, and generated plots
are deliberately excluded from version control. The compact summary figure
used by the project README is stored in `docs/assets/`.

The default paths match the extraction commands above. Use `--base-dir`,
`--results-dir`, or `--plots-dir` to override them.
