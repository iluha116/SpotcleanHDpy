# SpotCleanHDpy code review and public-release refactor

Review date: 2026-11-28

## Outcome

The repository now has one supported implementation, an installable Python package, a CLI, a documented AnnData contract, and automated regression tests. The previously checked-in `spatial_clean_opus_reviewed.py` implementation was promoted to `spotcleanhd/model.py`; obsolete top-level implementation modules were removed before publication.

The refactor intentionally preserves the reviewed model equations and the behavior used to generate the checked-in comparison plots. Changes to mathematical behavior were limited to validation, deterministic use of the configured optimizer initializations, and clipping the reported contamination fraction to its meaningful `[0, 1]` range.

## Findings and changes

### Public API and repository structure

The repository contained three large, overlapping SpotClean ports plus a generated refactoring script. The default full-slide runner selected an older `spatial_clean_github` variant, while validation scripts used different implementations. This made it difficult for an external user to know which code was supported.

Actions taken:

- established `spotcleanhd.SpotCleanHD` and `spotcleanhd.SpotCleanConfig` as the canonical API;
- removed the obsolete prototype modules and their one-off rewrite script;
- updated runners and comparisons to import the package;
- removed the unpublished compatibility shim so the distribution exposes one unambiguous import path;
- added `pyproject.toml`, a console entry point, package metadata, dependencies, and GPL-3.0 licensing consistent with upstream SpotClean.
- repaired the Space Ranger position loader for both current headered CSV/parquet files and the legacy six-column CSV format.

### Correctness and API behavior

The core sparse algebra was reviewed against the equations documented in the previous implementation:

- `W @ W.T` is evaluated through successive sparse matrix-vector products, avoiding a dense tissue-by-tissue product;
- the distal all-ones matrix is represented as a scalar sum/rank-one contribution;
- the tissue-to-tissue weight orientation matches the R formulation;
- the EM M-step uses two-dimensional marginals instead of a gene-by-source-by-receiver tensor;
- the output is a tissue-only AnnData object and preserves names, annotations, layers, and spatial coordinates.

Issues corrected:

- `n_optim_inits` was documented but ignored; it now controls deterministic optimizer initializations.
- EM runs on every gene, but metadata reported only the smaller parameter-fitting subset as “genes decontaminated.” The output now reports both `n_genes_decontaminated` and `n_genes_parameter_fit` correctly.
- An unused `SpotCleanResult` dataclass claimed to be returned even though the API returns AnnData; it was removed.
- `gene_cutoff` was an unused configuration field; it was removed rather than presenting a setting with no effect.
- `transform()` appeared to support arbitrary new data even though the learned graph is tied to one slide. It now rejects changed observation names, variable names, ordering, or tissue masks.
- Raw counts are now selected explicitly from `adata.X` or `counts_layer`; the presence of `adata.raw` no longer silently changes the matrix being processed.
- Output contamination fractions are constrained to `[0, 1]`.

### Input safety

Validation now fails early for:

- empty, negative, NaN, or infinite count matrices;
- missing or malformed spatial coordinates;
- non-boolean/non-binary tissue masks;
- slides without both tissue and background bins;
- slides without positive tissue counts;
- configurations with empty/non-positive radii, non-positive iteration/chunk settings, or invalid thresholds;
- fitted/transform slide mismatches.

Duplicate coordinates are supported with a warning; spot spacing is estimated from unique coordinates.

### Scalability

The most important HD-safe properties are retained: there is no dense all-pairs distance matrix, no dense all-ones matrix, and no three-dimensional EM tensor. Sparse COO assembly replaces repeated sparse-column assignment.

The principal remaining memory limit is explicit and unavoidable in the current implementation: each EM chunk creates several dense `gene_chunk_size × n_bins` arrays. The default chunk size was reduced to 100 and the README recommends 25–100 for very large slides. A future version could process receiver bins in blocks to reduce this bound further.

### Verification

The new test suite covers:

- end-to-end fit/transform on a deterministic synthetic slide;
- preservation of names and immutability of the input matrix;
- sparse, finite, non-negative output;
- normalized proximal-graph rows;
- finite, bounded per-bin contamination diagnostics;
- correct gene-count metadata;
- fitted-slide identity checks;
- configuration and AnnData validation;
- explicit count-layer selection;
- CLI radius parsing.

The package compiles, all 13 tests pass, the CLI help path runs, and a wheel builds successfully without fetching dependencies.

## Validation interpretation

The checked-in chimeric comparison shows a consistent reduction in LPSS cross-species contamination relative to raw data. The Python port is better than the R result on two of the three datasets and slightly worse on the third. Expression contrast is broadly preserved, while ARI is mixed and MSE is worse than raw, much like the R output. This is evidence of useful contamination removal, not proof that every downstream analysis improves.

The benchmark data are excluded from version control, so the numerical comparison is not part of the fast automated test suite. For a stronger release gate, publish a small redistributable fixture with frozen R outputs and add element-wise or tolerance-based R/Python parity tests.

## Remaining limitations

1. The project is alpha research software and has not been validated across instruments, tissue types, or Space Ranger versions.
2. Exact numerical parity with current Bioconductor SpotClean is not automatically tested.
3. The default candidate radii reproduce the original spot-spacing convention; Visium HD users should tune them for physical bin size.
4. EM peak memory remains proportional to `gene_chunk_size × n_bins` with multiple dense arrays alive per iteration.
5. The CLI expects a prepared AnnData file; importing a raw Space Ranger directory remains an example/preprocessing concern.
6. The comparison scripts require optional Scanpy/plotting dependencies and external datasets.
