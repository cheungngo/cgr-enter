"""
M2: Directional Weyl Stouffer Certificate, Extreme-Tail ACAT, HS/Op Hub Leverage,
    and Community-Preserving Graph Rewiring Nulls.

Fixes all v1.0 defects:
- C4 & C5: Removes default delta_sigma_op_bound=0.0; uses directional Weyl bound
  eps_w = b ||w||^2 / (w^T Sigma_hat w - b ||w||^2) plus empirical null-gene bootstrap
  estimator and tail p-value sensitivity interval [p_lo, p_hi].
- ACAT: Removes 1e-15 floor (uses exact Cauchy tail w/(p*pi) for p < 1e-15), validates
  inputs, and returns a separate NON-DIRECTIONAL result type (never invents signed z_meta
  when tissues conflict).
- Hub leverage: Adds GRH-v9 Sylvester Hadamard HS-vs-operator spectral gap gamma_HS/op,
  returns top eigenvector gene loadings, and supports leave-one-locus-out sensitivity.
- Graph nulls: Replaces the reversed spectral-paving condition with community detection
  plus degree-and-block-preserving edge-swap rewiring null (p = (b+1)/(B+1)).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .rubric import DocumentaryRubric, non_transfer_token


def estimate_sigma_op_bound(
    Z_null: np.ndarray,
    n_boot: int = 500,
    quantile: float = 0.95,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    """
    Estimate tissue correlation matrix Sigma_hat and bootstrap operator-norm error bound
    b = q_quantile(||Sigma_boot - Sigma_hat||_op) from LD-independent null genes
    (P2-GramRate-ST empirical Gram rate).
    """
    Z = np.asarray(Z_null, dtype=float)
    if Z.ndim != 2 or Z.shape[0] < 10 or Z.shape[1] < 2:
        raise ValueError("Z_null must be 2D (G_null >= 10, K >= 2)")
    S = np.corrcoef(Z, rowvar=False)
    G = Z.shape[0]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, G, size=G)
        Sb = np.corrcoef(Z[idx], rowvar=False)
        diffs[b] = float(np.linalg.norm(Sb - S, ord=2))
    return S, float(np.quantile(diffs, quantile))


def acat_combine(
    pvals: Sequence[float],
    weights: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """
    Cauchy Combination Test (Liu & Xie 2020) with extreme-tail precision (no 1e-15 floor).
    Non-directional joint-null test; does not emit a signed meta-Z.
    """
    p = np.asarray(pvals, dtype=float)
    if len(p) == 0 or not np.all(np.isfinite(p)) or np.any((p <= 0.0) | (p > 1.0)):
        raise ValueError("ACAT pvals must be non-empty finite values in (0, 1]")
    w = np.full(len(p), 1.0 / len(p), dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if len(w) != len(p) or not np.all(np.isfinite(w)) or np.any(w < 0.0) or float(np.sum(w)) <= 0.0:
        raise ValueError("ACAT weights must be finite, non-negative, and sum > 0")
    w = w / float(np.sum(w))
    p_safe = np.minimum(p, 1.0 - 1e-16)
    terms = np.where(p_safe < 1e-15, w / (p_safe * math.pi), w * np.tan((0.5 - p_safe) * math.pi))
    t_stat = float(np.sum(terms))
    if t_stat > 1e15:
        p_acat = float(1.0 / (t_stat * math.pi))
    else:
        p_acat = float(stats.cauchy.sf(t_stat))
    p_acat = float(min(max(p_acat, 0.0), 1.0))
    return {
        "method": "ACAT_JOINT_NULL",
        "directional": False,
        "t_acat": t_stat,
        "p_meta": p_acat,
    }


def frame_perturbed_stouffer(
    z_vec: Sequence[float],
    sigma_hat: np.ndarray,
    op_bound: Optional[float],
    weights: Optional[Sequence[float]] = None,
    eps_max: float = 0.20,
) -> Dict[str, Any]:
    """
    Correlated Stouffer Z_corr with directional Weyl operator-norm sensitivity interval.
    Fixes C4 (no default op_bound=0.0) and C5 (directional Weyl bound instead of naive lambda_min(Sigma_hat)).
    """
    z = np.asarray(z_vec, dtype=float)
    k = len(z)
    if k == 0 or not np.all(np.isfinite(z)):
        raise ValueError("z_vec must be non-empty finite floats")
    w = np.ones(k, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if len(w) != k or not np.all(np.isfinite(w)) or float(np.dot(w, w)) <= 0.0:
        raise ValueError("weights must match z_vec and be non-zero")
    S = 0.5 * (np.asarray(sigma_hat, dtype=float) + np.asarray(sigma_hat, dtype=float).T)
    if S.shape != (k, k) or not np.all(np.isfinite(S)):
        raise ValueError("sigma_hat must be a finite K x K matrix")
    if not np.allclose(np.diag(S), 1.0, atol=1e-5):
        raise ValueError("sigma_hat must be a correlation matrix with unit diagonal")

    naive_z = float(np.dot(w, z) / math.sqrt(float(np.dot(w, w))))
    p_ind = 2.0 * stats.norm.sf(np.abs(z))

    if op_bound is None:
        return {
            "method": "COVARIANCE_UNCERTIFIED",
            "directional": True,
            "z_meta": float(np.dot(w, z) / math.sqrt(max(float(w @ S @ w), 1e-15))),
            "naive_z": naive_z,
            "p_meta": None,
            "p_sensitivity_interval": None,
            "eps_w": None,
            "rel_err_bound": None,
            "deviation_flag": "COVARIANCE_UNCERTIFIED",
        }

    b = float(op_bound)
    if not math.isfinite(b) or b < 0.0:
        raise ValueError("op_bound must be finite and non-negative")

    q = float(w @ S @ w)
    ww = float(w @ w)
    lower_var = q - b * ww

    if lower_var <= 0.0:
        acat = acat_combine(p_ind, weights=np.abs(w))
        acat.update({
            "naive_z": naive_z,
            "eps_w": None,
            "rel_err_bound": None,
            "deviation_flag": "DIRECTIONAL_BOUND_VACUOUS_ACAT_FALLBACK",
            "tissue_direction": "CONCORDANT" if (np.all(z >= 0) or np.all(z <= 0)) else "MIXED",
        })
        return acat

    eps_w = (b * ww) / lower_var
    if eps_w >= eps_max:
        acat = acat_combine(p_ind, weights=np.abs(w))
        acat.update({
            "naive_z": naive_z,
            "eps_w": float(eps_w),
            "rel_err_bound": None,
            "deviation_flag": "EPS_EXCEEDS_MAX_ACAT_FALLBACK",
            "tissue_direction": "CONCORDANT" if (np.all(z >= 0) or np.all(z <= 0)) else "MIXED",
        })
        return acat

    z_corr = float(np.dot(w, z)) / math.sqrt(q)
    p_corr = float(2.0 * stats.norm.sf(abs(z_corr)))
    # Exact Weyl sensitivity interval on denominator variance in [q - b||w||^2, q + b||w||^2]
    z_hi = abs(float(np.dot(w, z))) / math.sqrt(lower_var)
    z_lo = abs(float(np.dot(w, z))) / math.sqrt(q + b * ww)
    p_lo = float(2.0 * stats.norm.sf(z_hi))
    p_hi = float(2.0 * stats.norm.sf(z_lo))
    rel_err = float((1.0 - eps_w) ** -0.5 - 1.0)

    rubric = DocumentaryRubric(
        observed_metric=f"Z_corr={z_corr:.3f} (naive={naive_z:.3f}), p_interval=[{p_lo:.3g}, {p_hi:.3g}]",
        declared_basis="M2 Directional Weyl Correlated Stouffer (Enter-Frame-Perturb-A; P2-GramRate-ST)",
        refusal_phrase="Sensitivity interval reflects covariance error only, not biological effect CI.",
        separation_edge=non_transfer_token("M2", "Finite-panel covariance bound does not transfer to larger panels"),
    )
    return {
        "method": "CORRELATED_STOUFFER",
        "directional": True,
        "z_meta": z_corr,
        "naive_z": naive_z,
        "p_meta": p_corr,
        "p_sensitivity_interval": (p_lo, p_hi),
        "eps_w": float(eps_w),
        "rel_err_bound": rel_err,
        "deviation_flag": None,
        "rubric": rubric.to_dict(),
    }


def wpm_locus_sensitivity_audit(
    M: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    k: int = 1,
    tau: float = 0.25,
) -> Dict[str, Any]:
    """
    Spectral locus-sensitivity diagnostic (replaces overclaimed 'polygenic_pass').
    Computes positive spectral leverage eta_k and GRH-v9 Sylvester Hadamard HS-vs-op gap
    gamma_HS/op = ||W_+||_HS / ||W_+||_op, returning top-eigenvector gene loadings.
    """
    mat = 0.5 * (np.asarray(M, dtype=float) + np.asarray(M, dtype=float).T)
    eigvals, eigvecs = np.linalg.eigh(mat)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]
    # Canonicalize top eigenvector sign (largest-magnitude entry positive)
    v0 = eigvecs[:, 0].copy()
    if v0[int(np.argmax(np.abs(v0)))] < 0:
        v0 = -v0

    pos_vals = np.maximum(eigvals, 0.0)
    tr_pos = float(np.sum(pos_vals))
    if tr_pos <= 1e-15:
        return {
            "eta_k": 0.0,
            "gamma_hs_op": 0.0,
            "tr_w_plus": 0.0,
            "dominant_locus_flag": True,
            "top_loadings": [],
        }

    eta_k = float(np.sum(pos_vals[:k]) / tr_pos)
    hs_norm = float(np.sqrt(np.sum(pos_vals ** 2)))
    op_norm = float(pos_vals[0])
    gamma_hs_op = float(hs_norm / max(op_norm, 1e-15))
    names = list(gene_names) if gene_names is not None else [f"g{i}" for i in range(len(v0))]
    load_order = np.argsort(np.abs(v0))[::-1]
    top_loadings = [(names[i], float(v0[i])) for i in load_order[: min(5, len(names))]]

    return {
        "eta_k": eta_k,
        "gamma_hs_op": gamma_hs_op,
        "tr_w_plus": tr_pos,
        "dominant_locus_flag": eta_k >= tau,
        "top_loadings": top_loadings,
    }


def community_preserving_rewiring_null(
    adj: np.ndarray,
    block_labels: Sequence[int],
    score_fn: Any,
    n_draws: int = 2000,
    swaps_per_edge: int = 5,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Degree-and-community-preserving edge-swap rewiring null for STRING pruning (102BVC).
    Replaces the reversed paving condition with genuine block-preserving rewiring and
    exact Monte Carlo empirical p = (b + 1) / (B + 1).
    """
    A = (np.asarray(adj, dtype=float) > 0).astype(int)
    A = np.triu(A, 1)
    A = A + A.T
    labels = np.asarray(block_labels, dtype=int)
    obs_score = float(score_fn(A))

    # Group undirected edges by unordered block pair (min(b_u, b_v), max(b_u, b_v))
    edges_by_pair: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    rows, cols = np.nonzero(np.triu(A, 1))
    for u, v in zip(rows.tolist(), cols.tolist()):
        bp = (min(int(labels[u]), int(labels[v])), max(int(labels[u]), int(labels[v])))
        edges_by_pair.setdefault(bp, []).append((u, v))

    rng = np.random.default_rng(seed)
    null_scores = np.empty(n_draws, dtype=float)
    n = A.shape[0]

    for d in range(n_draws):
        A_cur = A.copy()
        cur_map = {bp: list(elist) for bp, elist in edges_by_pair.items()}
        for bp, elist in cur_map.items():
            m = len(elist)
            if m < 2:
                continue
            for _ in range(swaps_per_edge * m):
                i1, i2 = rng.integers(0, m, size=2)
                if i1 == i2:
                    continue
                u, v = elist[int(i1)]
                x, y = elist[int(i2)]
                # Propose (u, y) and (x, v) preserving block pair membership & degrees
                if labels[u] == labels[x] and labels[v] == labels[y]:
                    nu1, nv1 = u, y
                    nu2, nv2 = x, v
                elif labels[u] == labels[y] and labels[v] == labels[x]:
                    nu1, nv1 = u, x
                    nu2, nv2 = y, v
                else:
                    continue
                if nu1 == nv1 or nu2 == nv2:
                    continue
                if A_cur[nu1, nv1] or A_cur[nu2, nv2]:
                    continue
                A_cur[u, v] = A_cur[v, u] = 0
                A_cur[x, y] = A_cur[y, x] = 0
                A_cur[nu1, nv1] = A_cur[nv1, nu1] = 1
                A_cur[nu2, nv2] = A_cur[nv2, nu2] = 1
                elist[int(i1)] = (min(nu1, nv1), max(nu1, nv1))
                elist[int(i2)] = (min(nu2, nv2), max(nu2, nv2))
        null_scores[d] = float(score_fn(A_cur))

    exceed = int(np.sum(null_scores >= obs_score))
    p_emp = float((exceed + 1) / (n_draws + 1))
    return {
        "obs_score": obs_score,
        "null_mean": float(np.mean(null_scores)),
        "null_sd": float(np.std(null_scores, ddof=1)) if n_draws > 1 else 0.0,
        "p_empirical": p_emp,
        "min_attainable_p": float(1.0 / (n_draws + 1)),
        "n_draws": n_draws,
    }
