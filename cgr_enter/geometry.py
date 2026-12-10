"""
M4: Shared-Prior Parametric Bootstrap LD Null, Segre Rank-1 Test, and Descriptive CAT(0) Helper.

Fixes all v1.0 defects:
- Operationalizes T_LD^(a) via `shared_prior_jaccard_null` (primary M4 test) implementing
  VPVNP-HostCoupling-A (separating shared receptor-occupancy host from ancestry LD).
- Adds P2-Segre-NEC-A rank-1 product test on ancestry x trait effect matrices.
- Fixes the inverted CAT(0) interpretation: kappa_anc > 0 is labeled `ORTHANT_DISCORDANT`
  (never `STRICT_CAT0_REFINEMENT`), zero Euclidean median returns `DEGENERATE_COMPARISON`,
  and kappa < -1e-9 raises ValueError (`INVALID_GEOMETRY`) instead of silently clamping.
"""
from __future__ import annotations

import itertools
import math
from typing import Any, Dict, Mapping

import numpy as np

from .rubric import DocumentaryRubric, non_transfer_token


def shared_prior_jaccard_null(
    w_shared: np.ndarray,
    ld_by_ancestry: Mapping[str, np.ndarray],
    observed_top_k_jaccard: float,
    k: int = 10,
    n_sim: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Primary M4 replication test (VPVNP-HostCoupling-A):
    Simulates z^(a) ~ N(R_a w_shared, R_a) under each ancestry's own LD matrix R_a.
    An observed cross-ancestry top-k Jaccard is evidence beyond the shared prior + LD
    ONLY if it exceeds this parametric-bootstrap null distribution.
    """
    w = np.asarray(w_shared, dtype=float).ravel()
    p = len(w)
    if len(ld_by_ancestry) < 2:
        raise ValueError("ld_by_ancestry must contain at least 2 ancestries")
    if k <= 0 or k > p:
        raise ValueError("k must satisfy 1 <= k <= len(w_shared)")

    anc_names = sorted(ld_by_ancestry.keys())
    chol: Dict[str, np.ndarray] = {}
    means: Dict[str, np.ndarray] = {}
    for a in anc_names:
        R = 0.5 * (np.asarray(ld_by_ancestry[a], dtype=float) + np.asarray(ld_by_ancestry[a], dtype=float).T)
        if R.shape != (p, p):
            raise ValueError(f"LD matrix for {a} must have shape ({p}, {p})")
        chol[a] = np.linalg.cholesky(R + 1e-6 * np.eye(p))
        means[a] = R @ w

    rng = np.random.default_rng(seed)
    null_jacc = np.empty(n_sim, dtype=float)
    for s in range(n_sim):
        tops = []
        for a in anc_names:
            z = means[a] + chol[a] @ rng.standard_normal(p)
            tops.append(set(np.argsort(-np.abs(z))[:k].tolist()))
        pair_j = [len(x & y) / len(x | y) for x, y in itertools.combinations(tops, 2)]
        null_jacc[s] = float(np.mean(pair_j))

    exceed = int(np.sum(null_jacc >= observed_top_k_jaccard))
    p_emp = float((exceed + 1) / (n_sim + 1))

    rubric = DocumentaryRubric(
        observed_metric=f"Jaccard_obs={observed_top_k_jaccard:.3f}, null_mean={np.mean(null_jacc):.3f}, p={p_emp:.4g}",
        declared_basis="M4 Parametric-Bootstrap Shared-Prior LD Null (VPVNP-HostCoupling-A)",
        refusal_phrase="Exceeding the shared-prior LD null is necessary but not sufficient for independent cohort replication.",
        separation_edge=non_transfer_token("M4", "Finite ancestry panel != independent clinical replication"),
    )
    return {
        "observed_jaccard": float(observed_top_k_jaccard),
        "null_mean_jaccard": float(np.mean(null_jacc)),
        "null_sd_jaccard": float(np.std(null_jacc, ddof=1)) if n_sim > 1 else 0.0,
        "p_beyond_shared_prior": p_emp,
        "n_sim": n_sim,
        "rubric": rubric.to_dict(),
    }


def segre_rank1_product_test(ancestry_trait_matrix: np.ndarray) -> Dict[str, Any]:
    """
    P2-Segre-NEC-A rank-1 Segre product diagnostic on an (A ancestries x T traits) matrix.
    Measures residual Frobenius fraction rho_Segre = ||M - sigma_1 u_1 v_1^T||_F / ||M||_F.
    Near-zero rho_Segre flags shared-prior rank-1 collapse.
    """
    M = np.asarray(ancestry_trait_matrix, dtype=float)
    if M.ndim != 2 or min(M.shape) < 2 or not np.all(np.isfinite(M)):
        raise ValueError("ancestry_trait_matrix must be finite 2D with shape >= (2, 2)")
    svals = np.linalg.svd(M, compute_uv=False)
    frob = float(np.linalg.norm(svals))
    if frob <= 1e-15:
        return {"rho_segre": 0.0, "rank1_variance_frac": 1.0, "regime": "ZERO_MATRIX"}
    rank1_frac = float((svals[0] ** 2) / (frob ** 2))
    rho_segre = float(math.sqrt(max(0.0, 1.0 - rank1_frac)))
    return {
        "rho_segre": rho_segre,
        "rank1_variance_frac": rank1_frac,
        "regime": "RANK1_SHARED_PRIOR_DOMINATED" if rho_segre < 0.15 else "MULTI_RANK_STRUCTURE",
    }


def cat0_excess_contraction(
    d_ref_a: float,
    d_ref_b: float,
    d_a_b: float,
    d_ref_mid: float,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """
    Descriptive CAT(0) comparison-midpoint contraction helper.
    - Validates finite non-negative distances and triangle inequality.
    - Zero Euclidean comparison median -> DEGENERATE_COMPARISON (not FLAT).
    - d_ref_mid > d_euc_mid + tol -> raises ValueError (INVALID_GEOMETRY; never silently clipped).
    - kappa_anc > 1e-6 -> ORTHANT_DISCORDANT (indicates topological disagreement, NOT replication).
    """
    vals = [d_ref_a, d_ref_b, d_a_b, d_ref_mid]
    if not all(math.isfinite(float(v)) and float(v) >= 0.0 for v in vals):
        raise ValueError("All CAT(0) distances must be finite and non-negative")
    a, b, c, m = (float(v) for v in vals)
    if a + b + tol < c or a + c + tol < b or b + c + tol < a:
        raise ValueError(f"Triangle inequality violated: ({a}, {b}, {c})")

    euc_sq = 0.5 * (a ** 2 + b ** 2) - 0.25 * (c ** 2)
    if euc_sq <= tol:
        return {
            "kappa_anc": None,
            "d_euc_mid": 0.0,
            "regime": "DEGENERATE_COMPARISON",
            "note": "Comparison midpoint coincides with reference; contraction ratio undefined.",
        }
    d_euc_mid = math.sqrt(euc_sq)
    raw_kappa = 1.0 - m / d_euc_mid
    if raw_kappa < -tol:
        raise ValueError(
            f"INVALID_GEOMETRY: d_ref_mid ({m}) exceeds CAT(0) Euclidean bound ({d_euc_mid}); "
            f"upstream distances violate CAT(0) inequality."
        )
    kappa = max(0.0, min(1.0, raw_kappa))
    regime = "ORTHANT_DISCORDANT" if kappa > 1e-6 else "SAME_ORTHANT_FLAT"
    return {
        "kappa_anc": float(kappa),
        "d_euc_mid": float(d_euc_mid),
        "regime": regime,
        "note": "Descriptive geometric diagnostic only; kappa > 0 signals topological disagreement, not replication.",
    }
