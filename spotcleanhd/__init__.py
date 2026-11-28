"""Public package interface for SpotCleanHD."""

from .model import (
    ContaminationEstimate,
    KernelType,
    ProximalGraph,
    SpotCleanConfig,
    SpotCleanHD,
)

__version__ = "0.1.0"

__all__ = [
    "ContaminationEstimate",
    "KernelType",
    "ProximalGraph",
    "SpotCleanConfig",
    "SpotCleanHD",
    "__version__",
]
