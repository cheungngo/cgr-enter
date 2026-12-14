"""M4 (v6.0.0): Calibrated gene-level two-null cross-ancestry Jaccard framework,
SE-weighted rank-1 ALS test, full-precision spectral rank & fragmentation entropy,
and bounded relative LD difference.
"""

from __future__ import annotations

from enum import Enum
import math
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from cgr_enter.lifted import BAR_INCREMENT, LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token


class EntropyNormalization(str, Enum):
    """Explicit denominator policy for spectral fragmentation entropy."""

    FULL_DIMENSION = "full_dimension"
    POSITIVE_SUPPORT = "positive_support"
    UNNORMALIZED = "unnormalized"


def _psd_sqrt_flagged(mat: np.ndarray, tol: float = 1e-8) -> Tuple[np.ndarray, bool, float]:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    lam_min = float(np.min(eigvals))
    clipped = lam_min < tol
    return (eigvecs * np.sqrt(np.maximum(eigvals, tol))) @ eigvecs.T, clipped, lam_min


def _top_k_jaccard(z_a: np.ndarray, z_b: np.ndarray, k: int) -> LiftedValue:
    idx_a = set(np.argsort(np.abs(z_a))[::-1][:k].tolist())
    idx_b = set(np.argsort(np.abs(z_b))[::-1][:k].tolist())
    union = idx_a | idx_b
    if not union:
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    return LiftedValue.observed(len(idx_a & idx_b) / len(union))


def _calibrate_signal_sd(
    W_norm: np.ndarray, R: np.ndarray, scale_n: float, obs_z: np.ndarray
) -> float:
    """Calibrate per-SNP signal SD so expected gene mean chi^2 matches observed mean(obs_z^2)."""
    obs_chi2 = float(np.mean(obs_z ** 2))
    excess = max(0.0, obs_chi2 - 1.0)
    if excess <= 0.0:
        return 0.0
    WR = W_norm @ R
    mean_gain = float(np.mean(np.sum(WR ** 2, axis=1))) * (scale_n ** 2)
    return math.sqrt(excess / mean_gain) if mean_gain > 0.0 else 0.0


def cross_ancestry_jaccard_nulls(
    gene_weights: np.ndarray,
    ld_by_ancestry: Mapping[str, np.ndarray],
    observed_z_by_ancestry: Mapping[str, np.ndarray],
    n_by_ancestry: Mapping[str, float],
    k: int = 10,
    signal_sd: Optional[float] = None,
    n_sim: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Calibrated gene-level two-null cross-ancestry Jaccard test."""
    W = np.asarray(gene_weights, dtype=float)
    if W.ndim != 2:
        raise ValueError("gene_weights must have shape (n_genes, n_snps).")
    n_genes, n_snps = W.shape
    ancestries = list(ld_by_ancestry.keys())
    if len(ancestries) != 2:
        raise ValueError("Provide exactly 2 ancestries for pairwise Jaccard comparison.")
    a1, a2 = ancestries[0], ancestries[1]
    if a1 not in n_by_ancestry or a2 not in n_by_ancestry:
        raise ValueError("n_by_ancestry must supply explicit sample sizes for both ancestries (no silent fallback).")
    if float(n_by_ancestry[a1]) <= 0.0 or float(n_by_ancestry[a2]) <= 0.0:
        raise ValueError("Sample sizes in n_by_ancestry must be strictly positive.")

    z_obs_1 = np.asarray(observed_z_by_ancestry[a1], dtype=float)
    z_obs_2 = np.asarray(observed_z_by_ancestry[a2], dtype=float)
    if len(z_obs_1) != n_genes or len(z_obs_2) != n_genes:
        raise ValueError("observed_z_by_ancestry vectors must have length n_genes.")
    if k <= 0 or k > n_genes:
        raise ValueError("k must lie in [1, n_genes].")

    obs_j_lv = _top_k_jaccard(z_obs_1, z_obs_2, k)
    assert obs_j_lv.value is not None
    obs_j = obs_j_lv.value

    R1 = np.asarray(ld_by_ancestry[a1], dtype=float)
    R2 = np.asarray(ld_by_ancestry[a2], dtype=float)
    L1, clip1, lam1 = _psd_sqrt_flagged(R1)
    L2, clip2, lam2 = _psd_sqrt_flagged(R2)

    var1 = np.einsum("ij,jk,ik->i", W, R1, W)
    var2 = np.einsum("ij,jk,ik->i", W, R2, W)
    if np.any(var1 <= 0.0) or np.any(var2 <= 0.0):
        raise ValueError("Non-positive gene variance w_g^T R_a w_g.")
    W1_norm = W / np.sqrt(var1)[:, None]
    W2_norm = W / np.sqrt(var2)[:, None]

    s1 = math.sqrt(float(n_by_ancestry[a1]))
    s2 = math.sqrt(float(n_by_ancestry[a2]))

    if signal_sd is None:
        sd1 = _calibrate_signal_sd(W1_norm, R1, s1, z_obs_1)
        sd2 = _calibrate_signal_sd(W2_norm, R2, s2, z_obs_2)
    else:
        sd1 = sd2 = float(signal_sd)

    rng = np.random.default_rng(seed)
    j_null_a = np.empty(n_sim, dtype=float)
    j_null_b = np.empty(n_sim, dtype=float)

    for s in range(n_sim):
        eps1 = L1 @ rng.normal(size=n_snps)
        eps2 = L2 @ rng.normal(size=n_snps)

        b1_ind = rng.normal(scale=sd1, size=n_snps)
        b2_ind = rng.normal(scale=sd2, size=n_snps)
        zg1_a = W1_norm @ (s1 * (R1 @ b1_ind) + eps1)
        zg2_a = W2_norm @ (s2 * (R2 @ b2_ind) + eps2)
        j_null_a[s] = float(_top_k_jaccard(zg1_a, zg2_a, k).value)

        z_base = rng.normal(size=n_snps)
        zg1_b = W1_norm @ (s1 * (R1 @ (sd1 * z_base)) + eps1)
        zg2_b = W2_norm @ (s2 * (R2 @ (sd2 * z_base)) + eps2)
        j_null_b[s] = float(_top_k_jaccard(zg1_b, zg2_b, k).value)

    p_sharing = float((1 + np.sum(j_null_a >= obs_j)) / (n_sim + 1))
    p_divergence = float((1 + np.sum(j_null_b <= obs_j)) / (n_sim + 1))

    rubric = DocumentaryRubric(
        observed_metric=f"J={obs_j:.3f},p_share={p_sharing:.4f},p_div={p_divergence:.4f}",
        basis_id="M4.NULL@v6",
        refusal_id="M4.R1@v6",
        separation_token=non_transfer_token("M4", "CALIBRATED_TWO_NULL"),
    )

    return {
        "observed_jaccard": obs_j,
        "calibrated_signal_sd": {a1: sd1, a2: sd2},
        "ld_clipped": {a1: clip1, a2: clip2},
        "ld_lambda_min": {a1: lam1, a2: lam2},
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


def _weighted_rank1_als(A: np.ndarray, W: np.ndarray, max_iter: int = 50) -> np.ndarray:
    """Inverse-variance weighted rank-1 alternating least squares fit."""
    u, s, vt = np.linalg.svd(A, full_matrices=False)
    u_vec = u[:, 0] * math.sqrt(max(float(s[0]), 1e-12))
    v_vec = vt[0, :] * math.sqrt(max(float(s[0]), 1e-12))
    for _ in range(max_iter):
        denom_u = W @ (v_vec ** 2)
        u_new = np.where(denom_u > 1e-15, (W * A) @ v_vec / np.maximum(denom_u, 1e-15), u_vec)
        denom_v = (u_new ** 2) @ W
        v_new = np.where(denom_v > 1e-15, u_new @ (W * A) / np.maximum(denom_v, 1e-15), v_vec)
        if float(np.max(np.abs(np.outer(u_new, v_new) - np.outer(u_vec, v_vec)))) < 1e-8:
            u_vec, v_vec = u_new, v_new
            break
        u_vec, v_vec = u_new, v_new
    return np.outer(u_vec, v_vec)


def rank1_effect_factorization_test(
    ancestry_trait_matrix: np.ndarray,
    se_matrix: Optional[np.ndarray] = None,
    n_boot: int = 500,
    seed: int = 0,
) -> Dict[str, Any]:
    """SE-weighted rank-1 factorization test via weighted ALS + parametric bootstrap."""
    A = np.asarray(ancestry_trait_matrix, dtype=float)
    frob = float(np.linalg.norm(A, ord="fro"))
    if frob <= 0.0 or not math.isfinite(frob):
        return {
            "rank1_residual_ratio": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "rank1_variance_frac": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "p_excess_rank": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "regime": "DEGENERATE_ZERO_MATRIX",
        }

    if se_matrix is None:
        u, s, vt = np.linalg.svd(A, full_matrices=False)
        a_rank1 = s[0] * np.outer(u[:, 0], vt[0, :])
        resid_ratio = float(np.linalg.norm(A - a_rank1, ord="fro") / frob)
        var_frac = float((s[0] ** 2) / np.sum(s ** 2))
        return {
            "rank1_residual_ratio": LiftedValue.observed(resid_ratio),
            "rank1_variance_frac": LiftedValue.observed(var_frac),
            "p_excess_rank": LiftedValue.missing(MissingReason.NOT_COMPUTED),
            "regime": "POINT_ESTIMATE_ONLY",
        }

    SE = np.asarray(se_matrix, dtype=float)
    if SE.shape != A.shape or np.any(~np.isfinite(SE)) or np.any(SE <= 0.0):
        raise ValueError("se_matrix must match ancestry_trait_matrix shape with positive finite SEs.")

    W = 1.0 / (SE ** 2)
    a_rank1 = _weighted_rank1_als(A, W)
    obs_chi2 = float(np.sum(W * ((A - a_rank1) ** 2)))
    tot_w_sq = float(np.sum(W * (A ** 2)))
    resid_ratio = math.sqrt(obs_chi2 / tot_w_sq) if tot_w_sq > 0.0 else float("nan")
    var_frac = max(0.0, 1.0 - (obs_chi2 / tot_w_sq)) if tot_w_sq > 0.0 else float("nan")

    rng = np.random.default_rng(seed)
    null_chi2 = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        sim = a_rank1 + rng.normal(scale=SE)
        sim_r1 = _weighted_rank1_als(sim, W, max_iter=20)
        null_chi2[b] = float(np.sum(W * ((sim - sim_r1) ** 2)))

    p_val = float((1 + np.sum(null_chi2 >= obs_chi2)) / (n_boot + 1))
    return {
        "rank1_residual_ratio": LiftedValue.observed(resid_ratio),
        "rank1_variance_frac": LiftedValue.observed(var_frac),
        "weighted_chi2_residual": LiftedValue.observed(obs_chi2),
        "p_excess_rank": LiftedValue.observed(p_val),
        "regime": "EXCESS_RANK_DETECTED" if p_val < 0.05 else "CONSISTENT_WITH_RANK1",
    }


def normalized_fragmentation_entropy(
    weights: Sequence[float] | np.ndarray,
    *,
    normalization: EntropyNormalization | str = EntropyNormalization.FULL_DIMENSION,
    zero_tol: float = 0.0,
) -> LiftedValue:
    """Shannon fragmentation entropy of a non-negative variance spectrum (v6.0.0).

    - Rejects negative or non-finite weights cleanly via ``MissingReason.INVALID_WEIGHT_SPECTRUM``.
    - Preserves zero-weight components under ``FULL_DIMENSION`` normalization (``H / log(K)``),
      so a rank-1 spectrum ``[1.0, 0.0, 0.0]`` yields ``0.0`` rather than dropping zeros.
    - Returns full IEEE-754 precision without internal rounding.
    """
    norm_mode = (
        normalization
        if isinstance(normalization, EntropyNormalization)
        else EntropyNormalization(str(normalization))
    )
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or w.size == 0:
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    if not np.all(np.isfinite(w)) or bool(np.any(w < 0.0)):
        return LiftedValue.missing(MissingReason.INVALID_WEIGHT_SPECTRUM)

    total = float(np.sum(w))
    if total <= 0.0:
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)

    pos = w[w > float(zero_tol)]
    if pos.size == 0:
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)

    p = pos / float(np.sum(pos))
    entropy = float(-np.sum(p * np.log(p)))
    # Clamp tiny floating-point negatives (e.g. -0.0)
    if entropy < 0.0 and abs(entropy) < 1e-15:
        entropy = 0.0

    if norm_mode == EntropyNormalization.UNNORMALIZED:
        return LiftedValue.observed(entropy)
    if norm_mode == EntropyNormalization.FULL_DIMENSION:
        if w.size < 2:
            return LiftedValue.missing(MissingReason.LOW_COVERAGE)
        return LiftedValue.observed(float(entropy / math.log(float(w.size))))
    if norm_mode == EntropyNormalization.POSITIVE_SUPPORT:
        if pos.size < 2:
            return LiftedValue.missing(MissingReason.LOW_COVERAGE)
        return LiftedValue.observed(float(entropy / math.log(float(pos.size))))
    raise ValueError(f"Unsupported normalization mode: {norm_mode}")


def gavish_donoho_effective_rank(matrix: np.ndarray) -> Dict[str, Any]:
    """Gavish-Donoho (2014) optimal singular-value threshold effective rank (v6.0.0).

    Distinguishes invalid/unidentifiable matrices (``LiftedValue.missing(RANK_UNIDENTIFIABLE)``)
    from valid all-zero or below-threshold matrices (``LiftedValue.observed(0.0)`` with
    ``status='NO_COMPONENT_ABOVE_THRESHOLD'``). Also reports algebraic rank, numerical rank,
    stable rank, and Roy-Vetterli entropy effective rank at full precision.
    """
    X = np.asarray(matrix, dtype=float)
    if X.ndim != 2 or min(X.shape) < 2 or not np.all(np.isfinite(X)):
        return {
            "status": "INVALID_MATRIX",
            "effective_rank": LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE),
            "omega_beta": LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE),
            "threshold": LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE),
            "top_variance_explained": LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE),
            "algebraic_rank": LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE),
            "numerical_rank": LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE),
            "stable_rank": LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE),
            "entropy_effective_rank": LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE),
            "fragmentation_entropy": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "bar_increment": BAR_INCREMENT,
        }

    m, n = X.shape
    beta = float(min(m, n)) / float(max(m, n))
    omega = 0.56 * (beta ** 3) - 0.95 * (beta ** 2) + 1.82 * beta + 1.43
    svals = np.linalg.svd(X, compute_uv=False)
    thr = float(omega * float(np.median(svals)))
    var = np.square(svals)
    tot = float(np.sum(var))

    if tot <= 0.0:
        return {
            "status": "NO_COMPONENT_ABOVE_THRESHOLD",
            "effective_rank": LiftedValue.observed(0.0),
            "omega_beta": float(omega),
            "threshold": thr,
            "top_variance_explained": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "algebraic_rank": 0,
            "numerical_rank": 0,
            "stable_rank": LiftedValue.observed(0.0),
            "entropy_effective_rank": LiftedValue.observed(0.0),
            "fragmentation_entropy": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "bar_increment": BAR_INCREMENT,
        }

    eff_rank = int(np.sum(svals > thr))
    num_tol = float(max(m, n) * np.finfo(float).eps * float(svals[0]))
    num_rank = int(np.sum(svals > num_tol))
    alg_rank = int(np.linalg.matrix_rank(X))
    stable_rank = float(tot / float(var[0]))
    h_unnorm = normalized_fragmentation_entropy(var, normalization=EntropyNormalization.UNNORMALIZED)
    ent_eff_rank = (
        LiftedValue.observed(float(math.exp(float(h_unnorm.value))))
        if not h_unnorm.is_missing and h_unnorm.value is not None
        else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    )
    return {
        "status": "OK" if eff_rank > 0 else "NO_COMPONENT_ABOVE_THRESHOLD",
        "effective_rank": LiftedValue.observed(float(eff_rank)),
        "omega_beta": float(omega),
        "threshold": thr,
        "top_variance_explained": LiftedValue.observed(float(var[0] / tot)),
        "algebraic_rank": alg_rank,
        "numerical_rank": num_rank,
        "stable_rank": LiftedValue.observed(stable_rank),
        "entropy_effective_rank": ent_eff_rank,
        "fragmentation_entropy": normalized_fragmentation_entropy(
            var, normalization=EntropyNormalization.FULL_DIMENSION
        ),
        "bar_increment": BAR_INCREMENT,
    }


def relative_ld_difference(
    r2_reference: float,
    r2_target: float,
    *,
    min_reference_r2: float = 0.05,
) -> LiftedValue:
    """Compute signed relative LD difference ``1 - r2_target / r2_reference`` (v6.0.0).

    Validates that both ``r2_reference`` and ``r2_target`` lie in ``[0, 1]`` and are finite.
    Preserves negative values when target LD exceeds reference LD. Full precision.
    """
    if not (math.isfinite(r2_reference) and math.isfinite(r2_target)):
        return LiftedValue.missing(MissingReason.INVALID_CORRELATION_DOMAIN)
    if not (0.0 <= r2_reference <= 1.0 and 0.0 <= r2_target <= 1.0):
        return LiftedValue.missing(MissingReason.INVALID_CORRELATION_DOMAIN)
    if r2_reference < min_reference_r2:
        return LiftedValue.missing(MissingReason.LOW_COVERAGE)
    return LiftedValue.observed(float(1.0 - r2_target / r2_reference))


def afr_ld_decoupling_index(
    r2_eur: float,
    r2_afr: float,
    *,
    min_eur_r2: float = 0.05,
) -> LiftedValue:
    """Quantify EUR->AFR relative LD difference (``1 - r2_AFR / r2_EUR``).

    Delegates to :func:`relative_ld_difference` with strict ``[0, 1]`` domain validation.
    """
    return relative_ld_difference(r2_eur, r2_afr, min_reference_r2=min_eur_r2)
