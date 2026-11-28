"""Command-line entry point for decontaminating prepared AnnData files."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

import anndata as ad

from .model import KernelType, SpotCleanConfig, SpotCleanHD


def _parse_radii(value: str) -> tuple[int, ...]:
    try:
        radii = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "radii must be comma-separated positive integers"
        ) from exc
    if not radii or any(radius <= 0 for radius in radii):
        raise argparse.ArgumentTypeError(
            "radii must be comma-separated positive integers"
        )
    return radii


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="spotcleanhd",
        description=(
            "Decontaminate a prepared AnnData file. The input must contain "
            "raw counts, obsm['spatial'], and obs['in_tissue']."
        ),
    )
    parser.add_argument("input", type=Path, help="Input .h5ad file")
    parser.add_argument("output", type=Path, help="Output .h5ad file")
    parser.add_argument(
        "--radii",
        type=_parse_radii,
        default=(5, 10, 15, 20, 25, 30),
        help="Candidate radii in spot-spacing units (default: %(default)s)",
    )
    parser.add_argument(
        "--kernel",
        choices=[kernel.value for kernel in KernelType],
        default=KernelType.GAUSSIAN.value,
    )
    parser.add_argument("--max-iter", type=int, default=30)
    parser.add_argument("--tol", type=float, default=1.0)
    parser.add_argument("--gene-chunk-size", type=int, default=100)
    parser.add_argument(
        "--counts-layer",
        default=None,
        help="AnnData layer containing raw counts (default: use X)",
    )
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING if args.quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    adata = ad.read_h5ad(args.input)
    config = SpotCleanConfig(
        candidate_radii=args.radii,
        kernel=args.kernel,
        max_iter=args.max_iter,
        tol=args.tol,
        gene_chunk_size=args.gene_chunk_size,
        counts_layer=args.counts_layer,
        verbose=not args.quiet,
    )
    cleaned = SpotCleanHD(config).fit_transform(adata)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cleaned.write_h5ad(args.output)

    metadata = cleaned.uns["spotclean"]
    print(
        f"Wrote {cleaned.n_obs:,} tissue spots x {cleaned.n_vars:,} genes "
        f"to {args.output} (bleed_rate={metadata['bleed_rate']:.4f}, "
        f"radius={metadata['contamination_radius']})."
    )
    return 0
