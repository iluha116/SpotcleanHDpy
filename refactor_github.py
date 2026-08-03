import re

with open("spatial_clean_github.py", "r") as f:
    content = f.read()

# Replace the Config class
new_config = """from enum import Enum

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
"""

# Find and replace SpotCleanConfig definition
content = re.sub(r"@dataclass\(slots=True\)\nclass SpotCleanConfig:.*?copy: bool = True", new_config, content, flags=re.DOTALL)

# Fix fit() signature
old_fit_sig = """    def fit(
        self,
        adata: AnnData,
        \*,
        gene_keep: Sequence\[str\] \| None = None,
        candidate_radii: Sequence\[float\] \| None = None,
        max_iter: int \| None = None,
        tol: float \| None = None,
        kernel: KernelName \| None = None,
        radius_cutoff: float \| None = None,
        counts_layer: str \| None = None,
        spatial_key: str \| None = None,
    ) -> "SpotCleanHD":"""

new_fit_sig = """    def fit(self, adata: AnnData) -> "SpotCleanHD":"""
content = re.sub(old_fit_sig, new_fit_sig, content)

# Remove mutable config assignments in fit()
content = re.sub(r"        if max_iter is not None:\n            self.config.max_iter = int\(max_iter\)\n", "", content)
content = re.sub(r"        if tol is not None:\n            self.config.tol = float\(tol\)\n", "", content)

# Fix counts_layer references
content = re.sub(r"counts_layer=counts_layer or self\.config\.counts_layer", "counts_layer=None", content)
content = re.sub(r"counts_layer=self\.config\.counts_layer", "counts_layer=None", content)

# Fix spatial_key and radius_cutoff
content = re.sub(r"spatial_key=spatial_key or self\.config\.spatial_key,", "spatial_key='spatial',", content)
content = re.sub(r"radius_cutoff=radius_cutoff,", "radius_cutoff=None,", content)

# Fix gene_keep
content = re.sub(r"gene_keep=gene_keep if gene_keep is not None else self\.config\.gene_keep,", "gene_keep=None,", content)

# Fix kernel and radii
content = re.sub(r"candidate_radii = self\.config\.candidate_radii if candidate_radii is None else candidate_radii", "candidate_radii = self.config.candidate_radii", content)
content = re.sub(r"kernel_name: KernelName = self\.config\.kernel if kernel is None else kernel", "kernel_name = self.config.kernel", content)

# Replace config.chunk_size -> config.gene_chunk_size
content = content.replace("self.config.chunk_size", "self.config.gene_chunk_size")

# Replace config.tissue_key -> "in_tissue"
content = content.replace("self.config.tissue_key", "'in_tissue'")

# Replace config.spatial_key -> "spatial"
content = content.replace("self.config.spatial_key", "'spatial'")

# Replace config.decont_layer -> "decont"
content = content.replace("self.config.decont_layer", "'decont'")

with open("spatial_clean_github.py", "w") as f:
    f.write(content)
print("Done")
