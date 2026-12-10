"""M4: Gene-level two-null cross-ancestry Jaccard framework (fixes S9) and noise-aware rank-1 factorization."""

from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from cgr_enter.lifted import LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token


def _psd_sqrt(mat: np.ndarray, tol: float = 1e-8) -> np.ndarray:
    """Symmetric PSD square root via eigendecomposition clipping (safer than fixed Cholesky jitter)."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    clipped = np.maximum(eigvals, tol)
    return (eigvecs * np.sqrt(clipped)) @ eigvecs.T


def _top_k_jaccard(z_a: np.ndarray, z_b: np.ndarray, k: int) -> float:
    idx_a = set(np.argsort(np.abs(z_a))[::-1][:k].tolist())
    idx_b = set(np.argsort(np.abs(z_b))[::-1][:k].tolist())
    union = idx_a | idx_b
    return len(idx_a & idx_b) / len(union) if union else 0.0


def cross_ancestry_jaccard_nulls(
    gene_weights: np.ndarray,
    ld_by_ancestry: Mapping[str, np.ndarray],
    observed_z_by_ancestry: Mapping[str, np.ndarray],
    k: int = 10,
    signal_sd: float = 0.05,
    n_by_ancestry: Optional[Mapping[str, float]] = None,
    n_sim: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Gene-level two-null cross-ancestry TWAS Jaccard test (fixes S9).

    Generative model for G genes with shared Stage-1 weight matrix W (shape G x P) and ancestry LD R_a (P x P):
      z_snp^(a) = sqrt(N_a) * R_a * beta^(a) + eps^(a),   eps^(a) ~ N(0, R_a)
      z_gene^(a)_g = (W_g^T z_snp^(a)) / sqrt(W_g^T R_a W_g)

    Evaluates TWO complementary hypotheses against the observed top-k Jaccard computed internally:
      - Null A (r_beta = 0, independent causal effects): upper tail p_sharing tests evidence of
        cross-ancestry sharing beyond shared eQTL weights and LD.
      - Null B (r_beta = 1, identical shared causal effects): lower tail p_divergence tests whether
        observed overlap is significantly lower than full sharing predicts.
    """
    W = np.asarray(gene_weights, dtype=float)
    if W.ndim != 2:
        raise ValueError("gene_weights must have shape (n_genes, n_snps).")
    n_genes, n_snps = W.shape
    ancestries = list(ld_by_ancestry.keys())
    if len(ancestries) != 2:
        raise ValueError("Provide exactly 2 ancestries for pairwise Jaccard comparison.")
    a1, a2 = ancestries[0], ancestries[1]
    z_obs_1 = np.asarray(observed_z_by_ancestry[a1], dtype=float)
    z_obs_2 = np.asarray(observed_z_by_ancestry[a2], dtype=float)
    if len(z_obs_1) != n_genes or len(z_obs_2) != n_genes:
        raise ValueError("observed_z_by_ancestry vectors must have length n_genes.")
    if k <= 0 or k > n_genes:
        raise ValueError("k must lie in [1, n_genes].")

    obs_j = _top_k_jaccard(z_obs_1, z_obs_2, k)

    R1 = np.asarray(ld_by_ancestry[a1], dtype=float)
    R2 = np.asarray(ld_by_ancestry[a2], dtype=float)
    L1 = _psd_sqrt(R1)
    L2 = _psd_sqrt(R2)

    # Precompute per-gene denominators sqrt(w_g^T R_a w_g)
    var1 = np.einsum("ij,jk,ik->i", W, R1, W)
    var2 = np.einsum("ij,jk,ik->i", W, R2, W)
    if np.any(var1 <= 0.0) or np.any(var2 <= 0.0):
        raise ValueError("Non-positive gene variance w_g^T R_a w_g.")
    W1_norm = W / np.sqrt(var1)[:, None]
    W2_norm = W / np.sqrt(var2)[:, None]

    scale1 = math.sqrt(float(n_by_ancestry[a1])) if n_by_ancestry and a1 in n_by_ancestry else 10.0
    scale2 = math.sqrt(float(n_by_ancestry[a2])) if n_by_ancestry and a2 in n_by_ancestry else 10.0

    rng = np.random.default_rng(seed)
    j_null_a = np.empty(n_sim, dtype=float)
    j_null_b = np.empty(n_sim, dtype=float)

    for s in range(n_sim):
        eps1 = L1 @ rng.normal(size=n_snps)
        eps2 = L2 @ rng.normal(size=n_snps)

        # Null A: independent SNP effects (r_beta = 0)
        b1_ind = rng.normal(scale=signal_sd, size=n_snps)
        b2_ind = rng.normal(scale=signal_sd, size=n_snps)
        zg1_a = W1_norm @ (scale1 * (R1 @ b1_ind) + eps1)
        zg2_a = W2_norm @ (scale2 * (R2 @ b2_ind) + eps2)
        j_null_a[s] = _top_k_jaccard(zg1_a, zg2_a, k)

        # Null B: fully shared SNP effects (r_beta = 1)
        b_shared = rng.normal(scale=signal_sd, size=n_snps)
        zg1_b = W1_norm @ (scale1 * (R1 @ b_shared) + eps1)
        zg2_b = W2_norm @ (scale2 * (R2 @ b_shared) + eps2)
        j_null_b[s] = _top_k_jaccard(zg1_b, zg2_b, k)

    p_sharing = float((1 + np.sum(j_null_a >= obs_j)) / (n_sim + 1))
    p_divergence = float((1 + np.sum(j_null_b <= obs_j)) / (n_sim + 1))

    rubric = DocumentaryRubric(
        observed_metric=f"J_obs={obs_j:.3f},p_share={p_sharing:.4f},p_div={p_divergence:.4f}",
        basis_id="M4.NULL@v3",
        refusal_id="M4.R1@v3",
        separation_token=non_transfer_token("M4", "TWO_NULL_JACCARD"),
    )

    return {
        "observed_jaccard": obs_j,
        "null_a_independent_mean": float(np.mean(j_null_a)),
        "null_a_independent_sd": (
            LiftedValue.observed(float(np.std(j_null_a, ddof=1)))
            if n_sim > 1
            else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ),
        "p_evidence_of_sharing": p_sharing,
        "null_b_shared_mean": float(np.mean(j_null_b)),
        "null_b_shared_sd": (
            LiftedValue.observed(float(np.std(j_null_b, ddof=1)))
            if n_sim > 1
            else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ),
        "p_divergence_from_full_sharing": p_divergence,
        "n_sim": n_sim,
        "rubric": rubric.to_dict(),
    }


def rank1_effect_factorization_test(
    ancestry_trait_matrix: np.ndarray,
    se_matrix: Optional[np.ndarray] = None,
    n_boot: int = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """Noise-aware SVD rank-1 residual fraction test (replaces decorative 'Segre' label).

    Returns bot_MISS on zero matrix instead of misleading 0.0. When `se_matrix` is supplied,
    runs a parametric bootstrap under the rank-1 fitted mean to test excess rank > 1 structure.
    """
    A = np.asarray(ancestry_trait_matrix, dtype=float)
    frob = float(np.linalg.norm(A, ord="fro"))
    if frob <= 0.0 or not math.isfinite(frob):
        return {
            "rank1_residual_ratio": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "rank1_variance_frac": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "p_excess_rank": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "regime": "DEGENERATE_ZERO_MATRIX",
        }

    u, s, vt = np.linalg.svd(A, full_matrices=False)
    a_rank1 = s[0] * np.outer(u[:, 0], vt[0, :])
    resid_ratio = float(np.linalg.norm(A - a_rank1, ord="fro") / frob)
    var_frac = float((s[0] ** 2) / np.sum(s ** 2))

    if se_matrix is None:
        p_lv = LiftedValue.missing(MissingReason.NOT_COMPUTED)
        regime = "POINT_ESTIMATE_ONLY"
    else:
        SE = np.asarray(se_matrix, dtype=float)
        if SE.shape != A.shape or np.any(SE <= 0.0):
            raise ValueError("se_matrix must match ancestry_trait_matrix shape with positive finite SEs.")
        rng = np.random.default_rng(seed)
        null_ratios = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            sim = a_rank1 + rng.normal(scale=SE)
            sb = np.linalg.svd(sim, compute_uv=False)
            fb = float(np.linalg.norm(sim, ord="fro"))
            null_ratios[b] = float(math.sqrt(max(0.0, 1.0 - (sb[0] ** 2) / (fb ** 2)))) if fb > 0.0 else 0.0
        p_val = float((1 + np.sum(null_ratios >= resid_ratio)) / (n_boot + 1))
        p_lv = LiftedValue.observed(p_val)
        regime = "EXCESS_RANK_DETECTED" if p_val < 0.05 else "CONSISTENT_WITH_RANK1"

    return {
        "rank1_residual_ratio": LiftedValue.observed(resid_ratio),
        "rank1_variance_frac": LiftedValue.observed(var_frac),
        "p_excess_rank": p_lv,
        "regime": regime,
    }
