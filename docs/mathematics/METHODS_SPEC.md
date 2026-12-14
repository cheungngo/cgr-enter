# CGR-Enter v6.0.0 Mathematical & Statistical Methods Specification

## 1. Lifted Arithmetic & Epistemic Governance (`lifted.py`)
- Every scalar statistical output is represented in $\mathbb{R} \cup \{\perp_{\text{MISS}}(R)\}$ where $R \subseteq \text{MissingReason}$ is non-empty whenever the value is missing.
- `check_h1_to_h2_promotion` implements a fail-closed monotone gate: missing/unprovided `association_passed` resolves to `H0_NO_EVIDENCE` (`UNDETERMINED`); `is_experimental=True` is always quarantined; non-empty `replication_policy` requires an explicit `gene` and independent `ReplicationEvidence`.

## 2. Spatial Voronoi Regression & Low-Rank Exact CR2 (`spatial.py`)
- Given tissue polygon $\Omega$ and spot coordinates $\{x_i\}_{i=1}^n$, Voronoi cell areas $a_i = \text{Area}(V_i \cap \Omega)$ are audited against $\text{Area}(\Omega)$ via `area_relative_error`.
- Weighted Huber IRLS solves $\min_\beta \sum_i w_i \rho_\delta(y_i - x_i^\top \beta)$ using QR/SVD weighted least squares and refuses inference when IRLS fails to converge (`require_convergence=True`).
- For cluster $g$ of size $n_g$ with $p$ covariates, let $B_g = W_g^{1/2} X_g (X^\top W X)^{-1/2} \in \mathbb{R}^{n_g \times p}$. The leverage matrix is $H_{gg} = B_g B_g^\top$ (rank $\le p$). Instead of forming $I_{n_g} - H_{gg}$ in $O(n_g^2)$ memory, the exact CR2 adjustment $(I_{n_g} - H_{gg})^{-1/2} v$ is computed via thin SVD $B_g = U_g \Sigma_g V_g^\top$ in $O(n_g p^2 + p^3)$ time:
  $$(I_{n_g} - H_{gg})^{-1/2} v = v + U_g \operatorname{diag}\!\left((1 - \sigma_k^2)^{-1/2} - 1\right) U_g^\top v.$$
- Paired donor wild bootstrap uses exact Rademacher enumeration over all $2^G$ sign vectors when $G \le 12$ and SHA-256 order-invariant seeds (`stable_seed`) for Monte Carlo streams. Zero-variance inputs return `MissingReason.ZERO_STANDARD_ERROR` with no artificial SE floor.

## 3. Meta-Analysis, Residualization & Deletion Stability (`meta.py`)
- **ACAT:** Computes $T = \sum_i w_i \tan((0.5 - p_i)\pi)$ in log space for extreme tails ($|z| > 38$), reporting authoritative `log_p_meta` and `ordinary_scale_underflow`.
- **Steiger Dependent-r Test:** Validates that the $3 \times 3$ joint correlation matrix has $\det(R) > 0$ before computing Steiger's $Z$.
- **Confounder Residualization:** Supports `"ols"` and `"huber"` fits, strictly separating `original_values`, `adjusted_values`, and `adjustment_mask` so unadjusted features are never mixed into `residualized_z`.
- **Leave-One-Gene-Out Jackknife:** Evaluates ALL $n$ deletion sums in $O(n)$ via sufficient statistics and reports `n_sign_reversals`, `all_signs_consistent`, and `single_feature_deletion_stable`.

## 4. Hierarchical Selective Inference (`hierarchical.py`)
- `two_level_bb_select` separates `WithinFamilyDependence` and `BetweenFamilyDependence` and validates $q_1, q_2 \in (0, 1)$.
- `compute_hierarchical_fdr_metrics` reports all three distinct estimands: `family_selection_fdp`, `pooled_hypothesis_fdp`, and `average_selected_family_fdp`.

## 5. Spectral Rank, Entropy & LD Geometry (`geometry.py`)
- `gavish_donoho_effective_rank` distinguishes invalid matrices (`RANK_UNIDENTIFIABLE`) from valid rank-0 matrices (`LiftedValue.observed(0.0)`), alongside algebraic, numerical, stable ($\|X\|_F^2 / \sigma_1^2$), and Roy-Vetterli entropy ($\exp(H)$) ranks.
- `normalized_fragmentation_entropy` supports `FULL_DIMENSION` ($H/\log K$), `POSITIVE_SUPPORT`, and `UNNORMALIZED` modes.
- `relative_ld_difference` validates $r^2 \in [0, 1]$ and preserves negative differences.
