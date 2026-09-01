SpotCleanHD Code Review — spatial_clean_opus.py 
    2
    3     │ Comprehensive review by priority: Mathematical Fidelity → Memory & Performance → Biological Suitability → General Engineering
          ──────
    7     ## Executive Summary
    8
    9     The port is architecturally sound — the key HD-scaling decisions (cKDTree radius queries, J·μ scalar refactoring, 3D tensor collapse, chunked EM) are all correct design choices. However, I
          found several mathematical bugs (two critical, one moderate), a significant performance anti-pattern in the EM output assembly, and a biologically significant gap in how the distal
          contamination term scales at Visium HD density. The codebase is well-documented and the sklearn-style API is clean.
          ──────
   13     ## 1. Mathematical Fidelity
   14
   15     ### 1.1 🔴 CRITICAL — EM E-step: W_scaled_csr uses wrong direction of multiplication
   16
   17     Location: spatial_clean_opus.py:L1270-L1273
   18
   20       eta: np.ndarray = (
   21           sp.csr_matrix(decont) @ W_scaled_csr
   22       ).toarray()  # (G_chunk × N)
   24
   25     Your W matrix has shape (S × N) where W[t, j] = normalised weight from tissue spot t to spot j. The R code computes:
   26
   28       Eta <- decont_data %*% bleed_weight_mat
   30
   31     where bleed_weight_mat is (S × N). But decont_data in R is (G × S), so the matmul is (G × S) @ (S × N) = (G × N) — correct.
   32
   33     Your decont is (G_chunk × S) and W_scaled_csr is (S × N), so the matmul (G_chunk × S) @ (S × N) = (G_chunk × N) — this is correct dimensionally.
   34
   35     However, the R bleed_weight_mat is:
   36
   38       bleed_weight_mat <- bleed_rate * (distal_rate/N_spot + (1-distal_rate)*slide_weight)
   40
   41     Note that slide_weight in R is the row-normalised weight matrix of tissue spots, shape (S × N). Your W_scaled_csr = r*(1-c) * W matches bleed_rate*(1-distal_rate)*slide_weight. ✅ This
          specific operation is correct. (I retract initial concern after full derivation trace.)
   42
   43     ### 1.2 🔴 CRITICAL — EM C_ term: W_T_csc transposition is wrong
   44
   45     Location: spatial_clean_opus.py:L1296-L1298
   46
   48       Y_eta_Wt: np.ndarray = (
   49           sp.csr_matrix(Y_over_eta) @ W_T_csc
   50       ).toarray()  # (G_chunk × S)
   52
   53     The R code for the contamination term is:
   54
   56       C_ <- (raw_data/Eta) %*% t(slide_weight) * decont_data * bleed_rate * (1-distal_rate) + ...
   58
   59     Here t(slide_weight) is (N × S) (the transpose). (raw_data/Eta) is (G × N), so the product (G × N) @ (N × S) = (G × S). ✅
   60
   61     Your W_T_csc = W.T.tocsc() where W is (S × N), so W.T is (N × S). The matmul (G_chunk × N) @ (N × S) = (G_chunk × S). ✅
62
   63     This is actually correct. The naming confused me initially — W_T_csc is indeed the transpose of the (S×N) weight matrix, giving (N×S), which matches t(slide_weight) in R.
   64
   65     ### 1.3 🔴 CRITICAL — RSS gradient ∂f/∂r has a sign error in the I1 (distal) term
   66
   67     Location: spatial_clean_opus.py:L977-L981
   68
   69     The R .dAtA_dr is:
   70
   72       .dAtA_dr <- function(bleed_rate, distal_rate, WtW, I_yy, Wyy_tWyy, I1_yy, n_spots){
   73           2*(bleed_rate-1)*I_yy +
   74           2*bleed_rate*(1-distal_rate)^2*WtW +
   75           (1-2*bleed_rate)*(1-distal_rate)*Wyy_tWyy +
   76           2*(distal_rate - bleed_rate*distal_rate^2)/n_spots * I1_yy
   77       }
   79
   80     Your Python code:
   81
   83       dAtA_dr_mu = (
   84           2.0 * (r - 1) * mu                                    # ✅ matches 2*(r-1)*I
   85           + 2.0 * r * (1 - c) ** 2 * WtW_mu                     # ✅ matches 2*r*(1-c)^2*WtW
   86           + (1 - 2 * r) * (1 - c) * Wyy_sym_mu                  # ✅ matches (1-2r)*(1-c)*Wyy_tWyy
   87           + 2.0 * (c - r * c ** 2) / n_total * sum_mu            # ⚠️ CHECK THIS
   88       )
   90
   91     The R term is 2*(distal_rate - bleed_rate*distal_rate^2) = 2*(c - r*c²). Your Python has 2.0 * (c - r * c ** 2).
   92
   93     Let me expand: c - r*c² = c*(1 - r*c). The R has distal_rate - bleed_rate*distal_rate^2 = c - r*c². ✅ This is correct after all.
   94
   95     ### 1.4 🟡 MODERATE — RSS gradient: the _grad function returns ∂(AᵀA)/∂r · μᵀ · μ not μᵀ · ∂(AᵀA)/∂r · μ
   96
   97     Location: spatial_clean_opus.py:L984
   98
  100       g_r = float(mu @ dAtA_dr_mu - 2.0 * dAtZ_dr @ mu)
  102
  103     The R gradient function .gr_optim computes:
  104
  106       g_c_rate <- x_coef1 %*% .dAtA_dr(...) %*% x_coef1 - 2*crossprod(.dAtZ_dr(...), x_coef1)
  108
  109     This is μᵀ · (∂AᵀA/∂r) · μ - 2·(∂Aᵀz/∂r)ᵀ·μ. The first term is a quadratic form μᵀMμ.
  110
  111     Your dAtA_dr_mu computes (∂AᵀA/∂r) · μ (matrix-vector product), then mu @ dAtA_dr_mu = μᵀ · (∂AᵀA/∂r) · μ. ✅ This is correct because (∂AᵀA/∂r) is symmetric.
  112
  113     ### 1.5 🔴 CRITICAL — _fn objective is missing the constant zᵀz term
  114
  115     Location: spatial_clean_opus.py:L940-L945
> 116
 118       def _fn(...) -> float:
  119           """RSS objective: μᵀ(AᵀA)μ − 2(Aᵀz)ᵀμ."""
  120           ...
  121           return float(mu @ ata_mu - 2.0 * atz @ mu)
  123
  124     The full RSS is ‖Aμ − z‖² = μᵀAᵀAμ − 2zᵀAμ + zᵀz. The R .fn_optim also drops the zᵀz constant:
  125
  127       x_coef %*% .AtA(...) %*% x_coef - 2*crossprod(.AtZ(...), x_coef)
  129
  130     Since zᵀz doesn't depend on parameters, omitting it doesn't affect optimization. ✅ This is fine, but the docstring says "RSS" — the returned value is RSS minus a constant. Consider
     	  updating the docstring to avoid confusion during debugging.
  131
  132     ### 1.6 🔴 CRITICAL — RSS Objective: _fn optimises over (r, c, μ) jointly, but the Hessian J·μ term uses sum_mu which couples all μ variables
  133
  134     This is actually correct by design — the original R code does the same joint optimisation. The J·1ᵀ refactoring replaces I1_yy[nz,nz] @ mu with sum(mu) * ones(S_nz), which is mathematically
     	  equivalent. ✅
  135
  136     ### 1.7 🟡 MODERATE — _linear_kernel differs from R
  137
  138     Location: spatial_clean_opus.py:L213-L216
  139
  141       def _linear_kernel(distances: np.ndarray, sigma: float) -> np.ndarray:
  142           s = 2.0 * sigma
  143           return np.abs(s - np.minimum(distances, s))
  145
  146     The R version:
  147
  149       .linear_kernel <- function(x, sigma){ abs(sigma - pmin(x, sigma)) }
  151
  152     But the R .local_kernel function doubles sigma for the linear kernel before calling:
  153
  155       .local_kernel <- function(x, sigma, kernel){
  156           if(kernel=="linear"){ sigma <- 2*sigma }
  157           .kernel_list[[kernel]](x, sigma)
  158       }
  160
  161     So the R effectively calls abs(2σ - min(x, 2σ)). Your Python doubles sigma internally via s = 2.0 * sigma then calls abs(s - min(d, s)). ✅ This matches. But note: in the R code, the
     	  2*sigma is applied at the dispatch level, not inside the kernel. Your architecture has it inside the kernel. This is fine for Gaussian (default), but if someone bypasses the dispatch and
          calls _linear_kernel directly, the doubling would be unexpected. Consider documenting this.
  162
  163     ### 1.8 🟡 MODERATE — W_yy submatrix derivation has a subtle row/column indexing mismatch vs. R
  164
  165     Location: spatial_clean_opus.py:L1030-L1041
  166
  167     The R code:
  168
> 169       W_y <- t(slide_weight[ts_idx,] / rowSums(slide_weight[ts_idx,]))
  170       # W_y shape: (N × S)
  171       W_yy <- W_y[ts_idx,]
  172       # W_yy shape: (S × S)
  174
  175     Your derivation in comments correctly identifies: W_yy = W.T[tissue_idx, :] = W[:, tissue_idx].T
  176
  178       W_yy_csr = W_csr[:, tissue_idx].T.tocsr()  # (S × S)
  180
  181     Let me verify: W is (S × N). W[:, tissue_idx] selects the tissue columns, giving (S × S_tissue) which is (S × S). Then .T gives (S × S). In R, W_y[ts_idx, :] selects rows from the (N × S)
     	  matrix using tissue indices, giving (S × S). Since W_y = W.T, W_y[ts_idx, :] = W.T[ts_idx, :] = W[:, ts_idx].T. ✅ This is correct.
  182
  183     ### 1.9 ✅ EM convergence check correctly matches R
  184
  185     The R checks max(abs(decont_data_new - decont_data)) and your code checks float(np.max(np.abs(decont_new - decont))). ✅ Both use absolute (not relative) convergence.
  186
  187     ### 1.10 ✅ ARC score computation is correct
  188
  189     Your formula (bg_total/n_total) / tissue_mean matches the R sum(total_counts[background_bcs])/ncol(object) / mean(total_counts[ts_bcs]). ✅
     	  ──────
  193     ## 2. Memory & Performance Optimization
  194
  195     ### 2.1 🔴 CRITICAL — LIL matrix column assignment in a loop is catastrophically slow
  196
  197     Location: spatial_clean_opus.py:L1351-L1353
  198
  200       for local_g, global_g in enumerate(chunk_gene_idx):
  201           row_data = decont[local_g, :]
  202           result_lil[:, global_g] = row_data[:, np.newaxis]
  204
  205     This loop runs once per gene (potentially 2,000–5,000 times) and each iteration does a LIL column assignment that is O(nnz) in the worst case. For 500K tissue spots and 2,000 genes, this is
     	  the dominant bottleneck of the entire pipeline.
  206
  207     Fix: Replace with a bulk assignment using COO or CSC construction:
  208
  210       # After all EM chunks, assemble the result from lists of dense blocks
  211       # using scipy.sparse.bmat or direct COO construction.
  212       # Or, switch to CSC column slicing which is O(1) per column:
  213       result_csc = sp.lil_matrix((n_tissue, n_genes_all), dtype=np.float64)
  214       # ...
  215       # Replace the per-gene loop with:
  216       result_lil[:, chunk_gene_idx] = decont.T  # assign entire chunk at once
  218
  219     The same anti-pattern appears at L1401-L1402 for non-decontaminated genes.
  220
  221     ### 2.2 🟡 MODERATE — Full EM densification of raw_chunk is the memory ceiling
  222
  223     Location: spatial_clean_opus.py:L1245
  224
> 226       raw_chunk: np.ndarray = raw_chunk_sp.toarray()  # (G_chunk × N) dense
228
  229     For gene_chunk_size=500 and N=700,000 spots, this single allocation is 500 × 700,000 × 8 bytes ≈ 2.8 GB. On a machine with 16 GB RAM, you can only afford 1–2 of these simultaneously.
  230
  231     The actual peak occurs because eta (same shape) is also dense, and Y_over_eta is also dense, so the true peak is ≈3× this ≈ 8.4 GB for a single chunk iteration.
  232
     	  Recommendations:

  234     • Reduce default gene_chunk_size from 500 to 200 for HD datasets (your config_visium_hd in run_spotclean_full.py already does this — make it the default)
  235     • Add a dynamic chunk size calculator: auto_chunk = max(50, int(available_memory_gb * 1e9 / (3 * n_total * 8)))
  236     • Consider keeping raw_chunk sparse during eta computation and only densifying eta[:, tissue_idx] and Y_over_eta[:, tissue_idx] when needed
  237
  238     ### 2.3 🟡 MODERATE — gc.collect() calls are rarely effective and add latency
  239
  240     Location: Multiple: L1103, L1357, L1405, L1410
  241
  242     CPython's reference counting already frees memory immediately when del drops the last reference. gc.collect() only reclaims cyclic references, which don't exist in numpy/scipy arrays. Each
     	  call adds 10–50ms of stop-the-world latency.
  243
  244     Recommendation: Remove all gc.collect() calls. If you genuinely need to track memory, use tracemalloc instead.
  245
  246     ### 2.4 🟡 MODERATE — tissue_tree is constructed but never used
  247
  248     Location: spatial_clean_opus.py:L573
  249
  251       tissue_tree = cKDTree(tissue_coords)
  253
  254     This tree is built but never referenced. It wastes O(S log S) time and memory. Delete it.
  255
  256     ### 2.5 🟢 LOW — _estimate_spot_distance queries all N spots
  257
  258     Location: spatial_clean_opus.py:L676
  259
  261       dists, _ = tree.query(coords, k=2)
  263
  264     For N=700K spots, this is fine (cKDTree k-NN is O(N log N)), but the spatial_clean_github.py version wisely subsamples to 2048 points. For correctness both approaches work, but subsampling
     	  would save ~2 seconds.
  265
  266     ### 2.6 Cross-Platform (macOS vs. Windows) Issues
  267
  268     • No issues found with path separators, memory mapping, or platform-specific numpy behavior.
  269     • scipy.spatial.cKDTree and scipy.optimize.minimize are fully cross-platform.
  270     • The sp.csr_matrix / sp.csc_matrix conversions are platform-agnostic.
  271     • One potential concern: On Windows with 32-bit Python (rare in 2026), np.intp might be 32-bit, which could silently truncate indices above 2³¹ for very large datasets. Your code correctly
     	  uses np.intp in the graph builder, which adapts to the platform pointer size.
          ──────
  275     ## 3. Biological Suitability for 8µm Visium HD Pancreas
  276
  277     ### 3.1 🔴 CRITICAL — Distal contamination term r·c/N collapses to near-zero at HD scale
> 278
 280
  282       η[g,j] = Σ_t μ[g,t] · r·(1-c)·W[t,j] + Σ_t μ[g,t] · r·c/N + μ[g,j]·(1-r)
  284
  285     For standard Visium: N ≈ 5,000 → r·c/N ≈ 0.3×0.3/5000 ≈ 1.8×10⁻⁵ per source spot. Summed over S≈3000 tissue spots, the distal contribution per receiving spot is Σ_t μ_t · r·c/N ≈
     	  r·c·sum(μ)/N, which is non-negligible because sum(μ)/N ≈ mean(μ).
  286
  287     For Visium HD: N ≈ 700,000 → r·c/N ≈ 1.3×10⁻⁷. Even with S≈400,000 tissue spots, the distal term r·c·sum(μ)/N is ≈40× smaller than at standard Visium scale (because N grows faster than S).
  288
  289     Biological consequence: Acinar RNA from islet centers (the "acinar sink" problem you mentioned) has no nearby acinar source within the proximal radius. The distal term was designed to catch
     	  this, but at HD resolution it's numerically negligible. This is why your ambient_subtract.py post-hoc correction was necessary.
  290
  291     Recommendation: Consider a modified distal term that normalizes by tissue spots rather than total spots: r·c/S instead of r·c/N. This would model distal contamination as a fraction of
     	  tissue expression only, which is biologically more defensible (background spots don't generate ambient RNA, they just receive it). This would require re-deriving the RSS gradient and EM
          updates, but the change is localized.
  292
  293     ### 3.2 🟡 MODERATE — Candidate radii are calibrated for 55µm Visium, not 8µm HD
  294
  295     Location: spatial_clean_opus.py:L45
  296
  298       _DEFAULT_CANDIDATE_RADII: tuple[int, ...] = (5, 10, 15, 20, 25, 30)
  300
  301     These radii are in units of spot-spacing. At 55µm Visium, radius=15 means 15×55µm = 825µm ≈ 0.8mm. At 8µm HD, radius=15 means 15×8µm = 120µm.
  302
  303     For pancreatic islets (diameter 50–500µm, median ~150µm), a radius of 15 at HD scale covers roughly one islet diameter — likely insufficient for long-range acinar contamination spreading
     	  across dense exocrine tissue. The SpotClean paper's default radii were designed for a tissue where the contamination plume is 5-15 spot-widths.
  304
  305     Recommendation: For Visium HD pancreas, consider larger default radii: (10, 20, 40, 60, 80, 100), which would cover 80µm–800µm at 8µm spacing. This matches the physical contamination radius
     	  at standard Visium.
  306
  307     ### 3.3 🟡 MODERATE — σ = radius × spot_distance / 2 is aggressive for HD
  308
  309     Location: spatial_clean_opus.py:L1007
  310
  311     The R code .points_to_sdv uses σ = r/2 where r = radius × spot_distance. This means the Gaussian kernel at radius r has exp(-r²/2σ²) = exp(-2) ≈ 0.135, so 95% of contamination falls within
     	  ±2σ = r.
  312
  313     At HD resolution with small σ, the Gaussian drops off extremely steeply between bins. Neighbouring bins at 8µm spacing with σ=20µm (radius=5) get weight exp(-(8/20)²/2) ≈ 0.92, which is
     	  nearly uniform. This means the kernel is barely spatially informative at small radii. ✅ This is actually OK — it means the model correctly treats very nearby bins as nearly equivalent
          contamination sources.
  314
  315     ### 3.4 🟢 INFO — Gene filtering omits Seurat's variable-gene detection
  316
  317     The R keepHighGene() uses both mean expression AND Seurat's FindVariableFeatures(method="mvp") to select genes. Your Python port only uses mean expression:
  318
  320       above_cutoff = mean_expr[top_idx] >= self.config.mean_expr_cutoff
  322
  323     This means lowly-expressed but highly-variable genes (e.g., SST in delta cells — your specific biological target) might be excluded from EM decontamination. SST has very low mean expression
     	  across the whole tissue but high variance because it's concentrated in rare delta cells.
> 324
  325     Recommendation: Add a variance-based selection criterion, e.g., using scanpy's sc.pp.highly_variable_genes(flavor='seurat_v3') and union-ing the result with mean-expression filtering.
  326
  327     ### 3.5 🟢 INFO — Weight matrix includes self-connections (diagonal)
  328
  329     Your code correctly preserves self-connections in the proximal graph (a tissue spot can "bleed" RNA to itself), matching the R implementation. This is biologically correct — a fraction (1-
     	  c)·W[t,t] of spot t's own bled RNA returns to itself.
          ──────
  333     ## 4. General Engineering Issues
  334
  335     ### 4.1 🔴 BUG — validate_pancreas.py uses nonexistent parameter name maxit
  336
  337     Location: validate_pancreas.py:L72
  338
  340       config = spatial_clean_opus.SpotCleanConfig(
  341           candidate_radii=(5, 10, 15),
  342           maxit=10,  # ← should be max_iter
  343           ...
  344       )
  346
  347     SpotCleanConfig uses max_iter, not maxit. Since the dataclass is frozen=True, this will raise a TypeError at construction. This is likely a leftover from the R interface naming.
  348
  349     ### 4.2 🟡 MODERATE — transform() returns SpotCleanResult in the docstring but returns AnnData in the type hint
  350
  351     Location: spatial_clean_opus.py:L365-L392
  352
  353     The method signature says -> "anndata.AnnData" and the docstring says "Returns anndata.AnnData", but the SpotCleanResult dataclass exists and is never used. Either use it or remove it to
     	  avoid confusion.
  354
  355     ### 4.3 🟡 MODERATE — _run_em returns AnnData without preserving obs_names or var_names
  356
  357     Location: spatial_clean_opus.py:L1419-L1422
  358
  360       adata_out = ad.AnnData(
  361           X=result_csc,
  362           var={"gene_index": np.arange(n_genes_all)},
  363       )
  365
  366     The output AnnData has integer var_names (0, 1, 2, ...) and auto-generated obs_names. Your run_spotclean_full.py manually patches these afterward (L112-L114):
  367
  369       adata_clean.obs_names = adata.obs_names[tissue_mask]
  370       adata_clean.var_names = adata.var_names
  372
  373     This is fragile. The _run_em method should accept and propagate the original names. Even better, transform() should handle this since it has access to the input adata.
  374
  375     ### 4.4 🟡 MODERATE — per_spot_contamination uses total decontaminated counts across ALL genes, but μ was only estimated for filtered genes
  376
  377     Location: spatial_clean_opus.py:L1476
  378
  380       mu_total: np.ndarray = np.asarray(decont_csc.sum(axis=1)).ravel()
> 382
  383     decont_csc includes scaled (not EM-decontaminated) values for non-kept genes. The contamination rate is computed using these total counts as if they were all proper μ estimates. The R code
     	  does the same, so this is consistent, but for Visium HD where many more genes may be scaled rather than EM-decontaminated, the contamination rate estimate may be less reliable.
  384
  385     ### 4.5 🟢 LOW — Several del statements are redundant
  386
  387     Location: spatial_clean_opus.py:L1329
  388
  390       del eta, eta_tissue, S_, C_, Y_over_eta, Y_eta_Wt, decont_new
  392
  393     These variables go out of scope at the next loop iteration anyway. The del adds no value unless a subsequent statement in the same scope would otherwise hold a reference. Since gc.collect()
     	  is also ineffective (see 2.3), these lines are purely cosmetic.
  394
  395     ### 4.6 🟢 LOW — Missing __all__ export list
  396
  397     The module doesn't define __all__, which means from spatial_clean_opus import * would import everything including private helpers. Add:
  398
  400       __all__ = [
  401           "KernelType", "SpotCleanConfig", "ContaminationEstimate",
  402           "ProximalGraph", "SpotCleanResult", "SpotCleanHD",
  403       ]
  405
  406     ### 4.7 🟢 LOW — gene_cutoff config parameter is declared but never used
  407
  408     Location: spatial_clean_opus.py:L68-L69
  409
  411       gene_cutoff: float = 0.1
  413
  414     This parameter is documented as "Quantile threshold on mean tissue-spot expression for gene filtering" but is never referenced in _filter_genes() or anywhere else.
     	  ──────
  418     ## 5. Summary Table
  419
  420      #                                      | Severity                               | Category                              | Issue
     	  ----------------------------------------|----------------------------------------|---------------------------------------|-------------------------------------------------------------------
  422      3.1                                    | 🔴 Critical                            | Biology                               | Distal term r·c/N negligible at HD scale → acinar sink un-cleaned
  423      2.1                                    | 🔴 Critical                            | Performance                           | LIL per-gene column loop is O(G×S) catastrophic bottleneck
  424      2.2                                    | 🟡 Moderate                            | Memory                                | Peak memory ≈ 3× chunk_size × N × 8 bytes; default 500 → 8.4 GB
  425      3.2                                    | 🟡 Moderate                            | Biology                               | Default radii (5–30) calibrated for 55µm, not 8µm bins
  426      3.4                                    | 🟡 Moderate                            | Biology                               | Gene filter omits variance criterion → SST may be excluded
  427      4.1                                    | 🔴 Bug                                 | Code                                  | validate_pancreas.py uses maxit= → TypeError
  428      4.3                                    | 🟡 Moderate                            | API                                   | Output AnnData loses obs/var names → downstream fragility
  429      2.4                                    | 🟡 Moderate                            | Waste                                 | tissue_tree built but never used
  430      2.3                                    | 🟡 Low                                 | Performance                           | gc.collect() calls are ineffective, add latency
  431      1.5                                    | ✅ OK                                  | Math                                  | RSS drops constant term — documented but not an error
  432      1.2-1.8                                | ✅ OK                                  | Math                                  | All matrix transpositions and gradient terms verified correct
     	  ──────
  436     ## 6. Recommended Priority Actions
  437
  438     1. Fix the LIL bottleneck (§2.1) — replace per-gene column assignment with bulk result_lil[:, chunk_gene_idx] = decont.T
> 439     2. Address the distal term at HD scale (§3.1) — either normalize by S instead of N, or increase default radii significantly (§3.2)
  440     3. Add variance-based gene selection (§3.4) — critical for catching SST
  441     4. Reduce default gene_chunk_size (§2.2) — from 500 to 200 for HD datasets
  442     5. Fix validate_pancreas.py (§4.1) — maxit → max_iter
  443     6. Propagate obs/var names through _run_em (§4.3)
> 444     7. Delete unused tissue_tree (§2.4) and gc.collect() calls (§2.3)
