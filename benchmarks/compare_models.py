"""Compare cleaning quality and runtime for R SpotClean and SpotCleanHD.

The benchmark uses the three human/mouse chimeric Visium datasets published
with the SpotClean paper. Model time is measured around ``spotclean()`` in R
and ``SpotCleanHD.fit_transform()`` in Python. Input loading, output writing,
metric calculation, and plotting are deliberately excluded from those times.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Scanpy/Numba/Matplotlib normally cache under the user's home directory.
# Benchmark jobs often run in containers or schedulers with a read-only home,
# so provide a writable fallback before importing those libraries.
_CACHE_ROOT = Path(tempfile.gettempdir()) / "spotcleanhd-benchmark-cache"
_CACHE_ROOT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_CACHE_ROOT / "matplotlib"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(_CACHE_ROOT / "numba"))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))

# Allow the documented ``python benchmarks/compare_models.py`` command to use
# the source checkout even before an editable install has been created.
_REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(_REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPOSITORY_ROOT))

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import scipy
import scipy.io
import scipy.sparse as sp
import seaborn as sns

import spotcleanhd
from benchmarks import validate_spotcleanpy_results


DEFAULT_BASE_DIR = Path(
    "reference/original_spotclean_with_data/human_mouse chimeric data"
)
DEFAULT_DATASETS = ("1_S1_manual", "2_S2_manual", "3_S3_manual")
R_RUNNER = Path(__file__).with_name("run_spotclean_batch.R")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare cleaning metrics and matched algorithm runtime for the "
            "original R SpotClean and SpotCleanHD implementations."
        )
    )
    parser.add_argument(
        "--base-dir",
        type=Path,
        default=DEFAULT_BASE_DIR,
        help="Directory containing the three extracted chimeric datasets.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASETS),
        help="Dataset subdirectories to benchmark.",
    )
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--plots-dir", type=Path, default=Path("plots"))
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run both implementations even when cached outputs exist.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Timed repetitions per implementation (requires --force for cached outputs).",
    )
    parser.add_argument("--max-iter", type=int, default=50)
    parser.add_argument("--tol", type=float, default=1.0)
    parser.add_argument("--gene-chunk-size", type=int, default=100)
    parser.add_argument(
        "--skip-r",
        action="store_true",
        help="Do not run R; cached R output can still be evaluated.",
    )
    parser.add_argument(
        "--skip-python",
        action="store_true",
        help="Do not run Python; cached Python output can still be evaluated.",
    )
    args = parser.parse_args(argv)

    if args.repeats <= 0:
        parser.error("--repeats must be a positive integer")
    if args.max_iter <= 0:
        parser.error("--max-iter must be a positive integer")
    if args.tol <= 0:
        parser.error("--tol must be positive")
    if args.gene_chunk_size <= 0:
        parser.error("--gene-chunk-size must be a positive integer")
    return args


def load_slide(data_dir: Path) -> ad.AnnData:
    """Load raw Space Ranger counts and attach the tissue/spatial metadata."""
    h5_path = data_dir / "raw_feature_bc_matrix.h5"
    matrix_dir = data_dir / "raw_feature_bc_matrix"
    if h5_path.exists():
        adata = sc.read_10x_h5(h5_path)
    elif matrix_dir.exists():
        adata = sc.read_10x_mtx(matrix_dir)
    else:
        raise FileNotFoundError(
            f"Expected {h5_path} or the directory {matrix_dir}. "
            "See benchmarks/README.md for the dataset download."
        )
    adata.var_names_make_unique()

    spatial_dir = data_dir / "spatial"
    legacy_positions = spatial_dir / "tissue_positions_list.csv"
    current_positions = spatial_dir / "tissue_positions.csv"
    if legacy_positions.exists():
        positions = pd.read_csv(legacy_positions, header=None)
        positions.columns = [
            "barcode",
            "in_tissue",
            "array_row",
            "array_col",
            "pxl_row_in_fullres",
            "pxl_col_in_fullres",
        ]
    elif current_positions.exists():
        positions = pd.read_csv(current_positions)
    else:
        raise FileNotFoundError(
            f"No tissue_positions_list.csv or tissue_positions.csv in {spatial_dir}"
        )

    positions = positions.set_index("barcode")
    adata.obs = adata.obs.join(positions)
    adata.obs["in_tissue"] = adata.obs["in_tissue"].fillna(0).astype(int)
    adata.obsm["spatial"] = adata.obs[
        ["pxl_row_in_fullres", "pxl_col_in_fullres"]
    ].to_numpy(dtype=float)
    return adata


def load_species(data_dir: Path) -> dict[str, str]:
    species_path = data_dir / "species.csv"
    if not species_path.exists():
        raise FileNotFoundError(f"Missing species labels: {species_path}")
    species_df = pd.read_csv(species_path)
    return dict(zip(species_df["Barcode"], species_df["species"]))


def load_r_results(prefix: Path, original_adata: ad.AnnData) -> ad.AnnData | None:
    """Load the Matrix Market output produced by ``run_spotclean_batch.R``."""
    mtx_path = Path(f"{prefix}_matrix.mtx")
    genes_path = Path(f"{prefix}_genes.tsv")
    barcodes_path = Path(f"{prefix}_barcodes.tsv")
    if not mtx_path.exists():
        return None

    matrix = scipy.io.mmread(mtx_path).tocsr()
    genes_r = pd.read_csv(genes_path, header=None)[0].to_numpy()
    barcodes = pd.read_csv(barcodes_path, header=None)[0].to_numpy()

    # R's make.names() converts punctuation to dots. Map those names back to
    # the original feature names before aligning the matrices.
    import re

    original_names = np.asarray(original_adata.var_names)
    original_name_set = set(original_names)
    r_to_original = {
        re.sub(r"[^a-zA-Z0-9._]", ".", original): original
        for original in original_names
    }
    mapped_genes = np.asarray([r_to_original.get(gene, gene) for gene in genes_r])
    print(
        "R gene-name mapping: "
        f"{sum(gene in original_name_set for gene in mapped_genes)}/"
        f"{len(mapped_genes)} mapped to original names.",
        flush=True,
    )

    if matrix.shape == (len(genes_r), len(barcodes)):
        matrix = matrix.T.tocsr()

    result = ad.AnnData(
        X=matrix,
        obs=pd.DataFrame(index=pd.Index(barcodes)),
        var=pd.DataFrame(index=pd.Index(mapped_genes)),
    )
    common_barcodes = result.obs_names.intersection(original_adata.obs_names)
    result = result[common_barcodes, :].copy()

    # SpotClean leaves filtered genes unchanged. Add their raw counts so both
    # outputs have a common feature space for the quality metrics.
    r_gene_set = set(result.var_names)
    missing_genes = [
        gene for gene in original_adata.var_names if gene not in r_gene_set
    ]
    if missing_genes:
        raw_subset = original_adata[common_barcodes, missing_genes].X
        if not sp.issparse(raw_subset):
            raw_subset = sp.csr_matrix(raw_subset)
        result = ad.AnnData(
            X=sp.hstack([result.X, raw_subset]).tocsr(),
            obs=result.obs.copy(),
            var=pd.DataFrame(index=list(result.var_names) + missing_genes),
        )
    return result


def quality_row(
    dataset: str,
    model_name: str,
    adata: ad.AnnData,
    species_info: dict[str, str],
) -> dict[str, float | str]:
    lpss = validate_spotcleanpy_results.evaluate_lpss(
        adata, species_info, model_name
    )
    logfc = validate_spotcleanpy_results.evaluate_de_logfc(
        adata, species_info, model_name
    )
    ari = validate_spotcleanpy_results.evaluate_ari(
        adata, species_info, model_name
    )
    mse = validate_spotcleanpy_results.evaluate_mse(
        adata, species_info, model_name
    )
    return {
        "Dataset": dataset,
        "Model": model_name,
        "LPSS": lpss["LPSS"],
        "MeanAbsLogFC": logfc["Mean_Abs_LogFC"],
        "ARI": ari["ARI"],
        "MSE": mse["MSE"],
    }


def run_r_spotclean(
    data_dir: Path,
    prefix: Path,
    dataset: str,
    args: argparse.Namespace,
) -> list[dict[str, float | int | str]]:
    """Run R SpotClean and collect its self-reported algorithm time."""
    timing_path = Path(f"{prefix}_timing.csv")
    records: list[dict[str, float | int | str]] = []
    for repeat in range(1, args.repeats + 1):
        command = [
            "Rscript",
            str(R_RUNNER),
            str(data_dir),
            str(prefix),
            str(args.max_iter),
            str(args.tol),
        ]
        print(
            f"Running original R SpotClean ({dataset}, repeat {repeat}/"
            f"{args.repeats})...",
            flush=True,
        )
        subprocess.run(command, check=True)
        timing = pd.read_csv(timing_path).iloc[0]
        records.append(
            {
                "Dataset": dataset,
                "Implementation": "Original R SpotClean",
                "Repeat": repeat,
                "AlgorithmSeconds": float(timing["algorithm_seconds"]),
                "MaxIter": args.max_iter,
                "Tolerance": args.tol,
                "GeneChunkSize": np.nan,
            }
        )
    return records


def run_python_spotclean(
    adata: ad.AnnData,
    output_path: Path,
    dataset: str,
    args: argparse.Namespace,
) -> tuple[ad.AnnData, list[dict[str, float | int | str]]]:
    """Run SpotCleanHD and time only ``fit_transform``."""
    records: list[dict[str, float | int | str]] = []
    cleaned: ad.AnnData | None = None
    for repeat in range(1, args.repeats + 1):
        if cleaned is not None:
            cleaned = None
            gc.collect()
        config = spotcleanhd.SpotCleanConfig(
            candidate_radii=(5, 10, 15, 20, 25, 30),
            max_iter=args.max_iter,
            tol=args.tol,
            mean_expr_cutoff=0.1,
            min_genes=2000,
            gene_chunk_size=args.gene_chunk_size,
            verbose=False,
        )
        model = spotcleanhd.SpotCleanHD(config)
        run_input = adata.copy()
        print(
            f"Running SpotCleanHD ({dataset}, repeat {repeat}/{args.repeats})...",
            flush=True,
        )
        started = time.perf_counter()
        cleaned = model.fit_transform(run_input)
        algorithm_seconds = time.perf_counter() - started
        records.append(
            {
                "Dataset": dataset,
                "Implementation": "SpotCleanHD",
                "Repeat": repeat,
                "AlgorithmSeconds": algorithm_seconds,
                "MaxIter": args.max_iter,
                "Tolerance": args.tol,
                "GeneChunkSize": args.gene_chunk_size,
            }
        )
    assert cleaned is not None
    cleaned.write_h5ad(output_path)
    return cleaned, records


def write_environment(results_dir: Path) -> None:
    """Record enough system information to interpret runtime measurements."""
    try:
        r_version = subprocess.run(
            ["Rscript", "--version"],
            check=False,
            capture_output=True,
            text=True,
        )
        r_text = (r_version.stdout or r_version.stderr).strip()
    except FileNotFoundError:
        r_text = "Rscript not found"

    environment = {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "python": sys.version,
        "r": r_text,
        "spotcleanhd": spotcleanhd.__version__,
        "anndata": importlib.metadata.version("anndata"),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scanpy": importlib.metadata.version("scanpy"),
    }
    (results_dir / "benchmark_environment.json").write_text(
        json.dumps(environment, indent=2) + "\n", encoding="utf-8"
    )


def write_runtime_reports(
    timing_records: list[dict[str, float | int | str]],
    results_dir: Path,
) -> None:
    """Write detailed, summary, speedup, and README-ready runtime reports."""
    if not timing_records:
        print(
            "No new timing records were produced. Use --force to time cached runs.",
            flush=True,
        )
        return

    timing = pd.DataFrame(timing_records)
    timing.to_csv(results_dir / "runtime_comparison.csv", index=False)
    summary = (
        timing.groupby(["Dataset", "Implementation"], as_index=False)
        .agg(
            Runs=("AlgorithmSeconds", "count"),
            MedianSeconds=("AlgorithmSeconds", "median"),
            MinSeconds=("AlgorithmSeconds", "min"),
            MaxSeconds=("AlgorithmSeconds", "max"),
        )
        .sort_values(["Dataset", "Implementation"])
    )
    summary.to_csv(results_dir / "runtime_comparison_summary.csv", index=False)

    speedup_rows: list[dict[str, float | str]] = []
    for dataset, group in summary.groupby("Dataset"):
        times = dict(zip(group["Implementation"], group["MedianSeconds"]))
        if "Original R SpotClean" in times and "SpotCleanHD" in times:
            speedup_rows.append(
                {
                    "Dataset": dataset,
                    "RMedianSeconds": times["Original R SpotClean"],
                    "PythonMedianSeconds": times["SpotCleanHD"],
                    "PythonSpeedup": (
                        times["Original R SpotClean"] / times["SpotCleanHD"]
                    ),
                }
            )
    speedups = pd.DataFrame(speedup_rows)
    if not speedups.empty:
        speedups.to_csv(results_dir / "runtime_speedups.csv", index=False)

    lines = [
        "# SpotClean runtime benchmark",
        "",
        "Model-only elapsed time; input loading, output writing, metrics, and "
        "plotting are excluded.",
        "",
        "| Dataset | Implementation | Runs | Median (s) | Min (s) | Max (s) |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.Dataset} | {row.Implementation} | {row.Runs} | "
            f"{row.MedianSeconds:.2f} | {row.MinSeconds:.2f} | "
            f"{row.MaxSeconds:.2f} |"
        )
    if not speedups.empty:
        lines.extend(
            [
                "",
                "| Dataset | R median (s) | SpotCleanHD median (s) | "
                "SpotCleanHD speedup |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for row in speedups.itertuples(index=False):
            lines.append(
                f"| {row.Dataset} | {row.RMedianSeconds:.2f} | "
                f"{row.PythonMedianSeconds:.2f} | {row.PythonSpeedup:.2f}× |"
            )
    lines.extend(
        [
            "",
            "See `benchmark_environment.json` for the machine and software "
            "versions used.",
        ]
    )
    markdown_path = results_dir / "runtime_comparison.md"
    markdown_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved runtime reports under {results_dir}", flush=True)


def plot_quality(results: pd.DataFrame, output_path: Path) -> None:
    sns.set_theme(style="whitegrid")
    figure, axes = plt.subplots(2, 2, figsize=(16, 12))
    metrics = [
        ("LPSS", "Cross-Species Contamination (LPSS)\nLower is better"),
        ("MeanAbsLogFC", "Mean Absolute Log Fold-Change\nHigher is better"),
        ("ARI", "Adjusted Rand Index (Clustering)\nHigher is better"),
        ("MSE", "Mean Squared Error (Cross-Species)\nLower is better"),
    ]
    for (metric, title), axis in zip(metrics, axes.flat):
        if metric in results and not results[metric].isna().all():
            sns.barplot(
                data=results,
                x="Dataset",
                y=metric,
                hue="Model",
                ax=axis,
                palette="viridis",
            )
            axis.set_title(title)
            axis.set_ylabel(metric)
            axis.tick_params(axis="x", rotation=45)
            if axis is not axes[0, 0]:
                axis.get_legend().remove()
    figure.tight_layout()
    figure.savefig(output_path, dpi=300)
    plt.close(figure)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.plots_dir.mkdir(parents=True, exist_ok=True)

    missing = [
        dataset
        for dataset in args.datasets
        if not (args.base_dir / dataset).exists()
    ]
    if missing:
        print(
            f"Missing dataset directories under {args.base_dir}: "
            f"{', '.join(missing)}\n"
            "Download and extract the official chimeric-data archive as "
            "described in benchmarks/README.md.",
            file=sys.stderr,
        )
        return 2

    quality_records: list[dict[str, float | str]] = []
    timing_records: list[dict[str, float | int | str]] = []

    for dataset in args.datasets:
        print(f"\n{'=' * 60}\nDataset: {dataset}\n{'=' * 60}", flush=True)
        data_dir = args.base_dir / dataset
        adata = load_slide(data_dir)
        species_info = load_species(data_dir)
        quality_records.append(quality_row(dataset, "Raw Data", adata, species_info))

        r_prefix = args.results_dir / f"{dataset}_R"
        r_matrix = Path(f"{r_prefix}_matrix.mtx")
        r_timing = Path(f"{r_prefix}_timing.csv")
        if not args.skip_r and (args.force or not r_matrix.exists() or not r_timing.exists()):
            timing_records.extend(
                run_r_spotclean(data_dir, r_prefix, dataset, args)
            )
        elif r_matrix.exists():
            print(
                f"Using cached R output for {dataset}; use --force to benchmark it.",
                flush=True,
            )

        r_adata = load_r_results(r_prefix, adata)
        if r_adata is not None:
            r_adata.write_h5ad(args.results_dir / f"{dataset}_R_clean.h5ad")
            quality_records.append(
                quality_row(
                    dataset, "Original R SpotClean", r_adata, species_info
                )
            )

        python_path = args.results_dir / f"{dataset}_SpotCleanHD_clean.h5ad"
        if not args.skip_python and (args.force or not python_path.exists()):
            python_adata, new_timing = run_python_spotclean(
                adata, python_path, dataset, args
            )
            timing_records.extend(new_timing)
        elif python_path.exists():
            print(
                f"Using cached SpotCleanHD output for {dataset}; use --force "
                "to benchmark it.",
                flush=True,
            )
            python_adata = sc.read_h5ad(python_path)
        else:
            python_adata = None

        if python_adata is not None:
            quality_records.append(
                quality_row(dataset, "SpotCleanHD", python_adata, species_info)
            )

    quality = pd.DataFrame(quality_records)
    print("\n=== Cleaning-quality comparison ===", flush=True)
    print(quality.to_string(index=False), flush=True)
    quality.to_csv(args.results_dir / "all_datasets_comparison.csv", index=False)
    plot_path = args.plots_dir / "cross_dataset_comparison.png"
    plot_quality(quality, plot_path)
    print(f"Saved cleaning-quality plot to {plot_path}", flush=True)

    write_runtime_reports(timing_records, args.results_dir)
    write_environment(args.results_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
