"""M2: Analytic tissue correlation, directional Weyl correlated Stouffer, capped extreme-tail ACAT,
stable-rank locus audit, and sparse community-preserving rewiring null.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import norm

from cgr_enter.lifted import LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token


def _ensure_psd(mat: np.ndarray, tol: float = 1e-8) -> Tuple[np.ndarray, bool]:
    """Check PSD; if slightly indefinite, project to nearest PSD correlation matrix and flag."""
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) >= -tol:
        return sym, False
    clipped = np.maximum(eigvals, tol)
    proj = (eigvecs * clipped) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(proj), tol))
    proj = proj / np.outer(d, d)
    np.fill_diagonal(proj, 1.0)
    return proj, True


def analytic_tissue_correlation(
    weights_by_tissue: Mapping[str, np.ndarray],
    ld_matrix: np.ndarray,
) -> Dict[str, Any]:
    """Compute exact gene-specific multi-tissue TWAS Z-score correlation matrix Sigma_g (S-MultiXcan/UTMOST).

    Sigma_g[s, t] = (w_s^T R w_t) / sqrt((w_s^T R w_s) * (w_t^T R w_t)).
    """
    R, projected = _ensure_psd(np.asarray(ld_matrix, dtype=float))
    tissues = list(weights_by_tissue.keys())
    k = len(tissues)
    W = np.column_stack([np.asarray(weights_by_tissue[t], dtype=float) for t in tissues])
    G = W.T @ R @ W
    diag = np.diag(G)
    if np.any(diag <= 0.0):
        raise ValueError("Zero or negative genetic variance w_s^T R w_s in analytic_tissue_correlation.")
    sd = np.sqrt(diag)
    sigma_g = G / np.outer(sd, sd)
    np.fill_diagonal(sigma_g, 1.0)
    sigma_g = np.clip(sigma_g, -1.0, 1.0)
    return {
        "tissues": tissues,
        "sigma_g": sigma_g,
        "ld_projected_psd": projected,
    }


def estimate_sigma_op_bound(
    Z_null: np.ndarray,
    n_boot: int = 500,
    quantile: float = 0.95,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    """Estimate empirical correlation matrix Sigma_hat and bootstrap operator-norm bound b at `quantile`.

    Note: The bound ||Sigma_hat - Sigma||_op <= b holds with approximately `quantile` confidence.
    """
    Z = np.asarray(Z_null, dtype=float)
    if Z.ndim != 2 or Z.shape[0] < 10:
        raise ValueError("Z_null must be a 2D array with at least 10 null rows.")
    sigma_hat = np.corrcoef(Z, rowvar=False)
    sigma_hat, _ = _ensure_psd(sigma_hat)
    n_rows = Z.shape[0]
    rng = np.random.default_rng(seed)
    op_errs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_rows, size=n_rows)
        s_b = np.corrcoef(Z[idx], rowvar=False)
        op_errs[b] = float(np.linalg.norm(s_b - sigma_hat, ord=2))
    return sigma_hat, float(np.quantile(op_errs, quantile))


def acat_combine(
    pvals: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    p_max: float = 0.999,
) -> Dict[str, Any]:
    """Non-directional ACAT combination with pre-registered p_max cap (fixes S4) and exact extreme tails.

    Asymptotic switch aligned at p < 1e-15 and T > 1e15.
    """
    p_arr = np.asarray(pvals, dtype=float)
    if p_arr.ndim != 1 or len(p_arr) == 0:
        raise ValueError("pvals must be a non-empty 1D sequence.")
    if np.any(~np.isfinite(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("All p-values must be finite and in [0, 1].")
    if not (0.5 < p_max < 1.0):
        raise ValueError("p_max must lie strictly in (0.5, 1.0).")

    k = len(p_arr)
    w = np.full(k, 1.0 / k, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    w = w / float(np.sum(w))

    # Cap p near 1.0 to prevent tan((0.5 - p)*pi) -> -inf from erasing strong signals (S4)
    n_capped_high = int(np.sum(p_arr > p_max))
    p_eff = np.minimum(p_arr, p_max)

    terms = np.empty(k, dtype=float)
    for i, pi in enumerate(p_eff):
        if pi == 0.0:
            return {
                "method": "ACAT",
                "directional": False,
                "t_acat": float("inf"),
                "p_meta": 0.0,
                "p_max": p_max,
                "n_capped_high": n_capped_high,
            }
        if pi < 1e-15:
            terms[i] = w[i] / (math.pi * pi)
        else:
            terms[i] = w[i] * math.tan((0.5 - pi) * math.pi)

    t_stat = float(np.sum(terms))
    if t_stat > 1e15:
        p_meta = float(1.0 / (math.pi * t_stat))
    else:
        p_meta = float(0.5 - math.atan(t_stat) / math.pi)
    p_meta = min(max(p_meta, 0.0), 1.0)

    return {
        "method": "ACAT",
        "directional": False,
        "t_acat": t_stat,
        "p_meta": p_meta,
        "p_max": p_max,
        "n_capped_high": n_capped_high,
    }


def frame_perturbed_stouffer(
    z_vec: Sequence[float],
    sigma_hat: np.ndarray,
    op_bound: Optional[float],
    weights: Optional[Sequence[float]] = None,
    eps_max: float = 0.20,
    acat_p_max: float = 0.999,
) -> Dict[str, Any]:
    """Directional Weyl-perturbed correlated Stouffer meta-analysis (exact Prop. 3.1 bound).

    Matches Proposition 3.1 exactly:
      eps_w = (b * ||w||^2) / (w^T Sigma_hat w - b * ||w||^2)
      rel_err_bound = sqrt(1 + eps_w) - 1
    Falls back to capped ACAT (directional=False) if eps_w > eps_max or denominator is non-positive.
    """
    z = np.asarray(z_vec, dtype=float)
    k = len(z)
    w = np.ones(k, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    S, psd_projected = _ensure_psd(np.asarray(sigma_hat, dtype=float))

    naive_z = float(np.dot(w, z) / math.sqrt(float(np.dot(w, w))))
    q = float(w @ S @ w)
    b = 0.0 if op_bound is None else float(op_bound)
    w_norm2 = float(np.dot(w, w))
    lower_var = q - b * w_norm2
    upper_var = q + b * w_norm2

    if lower_var <= 0.0 or b < 0.0:
        pvals = [float(2.0 * norm.sf(abs(zi))) for zi in z]
        ac = acat_combine(pvals, weights=np.abs(w), p_max=acat_p_max)
        ac["naive_z"] = naive_z
        ac["eps_w"] = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ac["rel_err_bound"] = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ac["deviation_flag"] = "WEYL_DENOMINATOR_NONPOSITIVE_FALLBACK_ACAT"
        ac["psd_projected"] = psd_projected
        return ac

    eps_w = float((b * w_norm2) / lower_var)
    # Exact Prop. 3.1 relative SE bound: sqrt(1 + eps_w) - 1 (fixes v2 paper-code mismatch)
    rel_err_bound = float(math.sqrt(1.0 + eps_w) - 1.0)

    if eps_w > eps_max:
        pvals = [float(2.0 * norm.sf(abs(zi))) for zi in z]
        ac = acat_combine(pvals, weights=np.abs(w), p_max=acat_p_max)
        ac["naive_z"] = naive_z
        ac["eps_w"] = eps_w
        ac["rel_err_bound"] = rel_err_bound
        ac["deviation_flag"] = f"EPS_W_EXCEEDED_{eps_max}_FALLBACK_ACAT"
        ac["psd_projected"] = psd_projected
        return ac

    num = float(np.dot(w, z))
    z_meta = float(num / math.sqrt(q))
    p_meta = float(2.0 * norm.sf(abs(z_meta)))
    z_hi = float(abs(num) / math.sqrt(lower_var))
    z_lo = float(abs(num) / math.sqrt(upper_var))
    p_lo = float(2.0 * norm.sf(z_hi))
    p_hi = float(2.0 * norm.sf(z_lo))

    rubric = DocumentaryRubric(
        observed_metric=f"Z={z_meta:.3f},p=[{p_lo:.2e},{p_hi:.2e}],eps_w={eps_w:.3f}",
        basis_id="M2.WEYL@v3",
        refusal_id="M2.R1@v3",
        separation_token=non_transfer_token("M2", "CONDITIONAL_95PCT_BOUND"),
    )

    return {
        "method": "CORRELATED_STOUFFER",
        "directional": True,
        "z_meta": z_meta,
        "naive_z": naive_z,
        "p_meta": p_meta,
        "p_sensitivity_interval": (p_lo, p_hi),
        "eps_w": eps_w,
        "rel_err_bound": rel_err_bound,
        "psd_projected": psd_projected,
        "deviation_flag": "SIGMA_PROJECTED_PSD" if psd_projected else None,
        "rubric": rubric.to_dict(),
    }


def wpm_locus_sensitivity_audit(
    M: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    k: int = 1,
    tau: float = 0.25,
) -> Dict[str, Any]:
    """Spectral locus-dominance audit using stable rank ||W_+||_HS^2 / ||W_+||_op^2 and leave-one-locus-out delta.

    Aligns code and paper: gamma_op_hs = ||W_+||_op / ||W_+||_HS in (0, 1], stable_rank = 1 / gamma_op_hs^2.
    Returns bot_MISS on zero positive trace instead of contradictory zero/True placeholders.
    """
    A = 0.5 * (np.asarray(M, dtype=float) + np.asarray(M, dtype=float).T)
    n = A.shape[0]
    names = list(gene_names) if gene_names is not None else [f"L{i}" for i in range(n)]
    eigvals, eigvecs = np.linalg.eigh(A)
    pos = np.maximum(eigvals, 0.0)
    tr_pos = float(np.sum(pos))

    if tr_pos <= 0.0:
        return {
            "eta_k": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "gamma_op_hs": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "stable_rank": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "tr_w_plus": 0.0,
            "dominant_locus_flag": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "top_loadings": [],
            "lolo_max_delta": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "lolo_top_locus": None,
            "remove_top_eta_k": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
        }

    order = np.argsort(pos)[::-1]
    pos_sorted = pos[order]
    top_k_sum = float(np.sum(pos_sorted[:k]))
    eta_k = top_k_sum / tr_pos

    op_norm = float(pos_sorted[0])
    hs_norm = float(math.sqrt(np.sum(pos_sorted ** 2)))
    gamma_op_hs = op_norm / hs_norm
    stable_rank = (hs_norm ** 2) / (op_norm ** 2)

    v1 = eigvecs[:, order[0]]
    loadings = sorted(
        [(names[i], float(v1[i] ** 2)) for i in range(n)],
        key=lambda x: x[1],
        reverse=True,
    )

    # Actual leave-one-locus-out sensitivity on eta_k
    lolo_deltas: List[Tuple[str, float]] = []
    for drop_idx in range(n):
        if n <= 1:
            break
        sub = np.delete(np.delete(A, drop_idx, axis=0), drop_idx, axis=1)
        sub_pos = np.maximum(np.linalg.eigvalsh(sub), 0.0)
        sub_tr = float(np.sum(sub_pos))
        if sub_tr > 0.0:
            sub_eta = float(np.sum(np.sort(sub_pos)[::-1][:k]) / sub_tr)
            lolo_deltas.append((names[drop_idx], abs(eta_k - sub_eta)))

    if lolo_deltas:
        top_lolo_gene, lolo_max = max(lolo_deltas, key=lambda x: x[1])
        lolo_lv = LiftedValue.observed(lolo_max)
    else:
        top_lolo_gene = None
        lolo_lv = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)

    # Remove-top-loading-gene re-test
    top_gene_idx = int(np.argmax(v1 ** 2))
    if n > 1:
        sub_top = np.delete(np.delete(A, top_gene_idx, axis=0), top_gene_idx, axis=1)
        sub_top_pos = np.maximum(np.linalg.eigvalsh(sub_top), 0.0)
        rem_eta = (
            LiftedValue.observed(float(np.sum(np.sort(sub_top_pos)[::-1][:k]) / np.sum(sub_top_pos)))
            if float(np.sum(sub_top_pos)) > 0.0
            else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        )
    else:
        rem_eta = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)

    return {
        "eta_k": LiftedValue.observed(eta_k),
        "gamma_op_hs": LiftedValue.observed(gamma_op_hs),
        "stable_rank": LiftedValue.observed(stable_rank),
        "tr_w_plus": tr_pos,
        "dominant_locus_flag": bool(eta_k > tau),
        "top_loadings": loadings[: min(5, n)],
        "lolo_max_delta": lolo_lv,
        "lolo_top_locus": top_lolo_gene,
        "remove_top_eta_k": rem_eta,
    }


def community_preserving_rewiring_null(
    edges: Sequence[Tuple[int, int]],
    block_labels: Sequence[int],
    score_fn: Callable[[List[Tuple[int, int]]], float],
    n_draws: int = 200,
    swaps_per_edge: float = 1.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Sparse O(|E|) community-preserving double-edge-swap rewiring null (fixes S8 for 10k+ node graphs).

    Preserves exact node degrees and block-pair edge counts without allocating any dense n x n matrix.
    Reports swap acceptance rate and lag-1 mixing autocorrelation.
    """
    labels = np.asarray(block_labels, dtype=int)
    # Canonical undirected simple edge set
    edge_set = set()
    for u, v in edges:
        if u == v:
            continue
        a, b = (int(u), int(v)) if u < v else (int(v), int(u))
        edge_set.add((a, b))

    edge_list = sorted(edge_set)
    obs_score = float(score_fn(edge_list))

    # Partition edges by unordered block pair (min(c_u, c_v), max(c_u, c_v))
    by_pair: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for u, v in edge_list:
        cu, cv = int(labels[u]), int(labels[v])
        key = (cu, cv) if cu <= cv else (cv, cu)
        # Store oriented so first endpoint belongs to key[0] when cu != cv
        e_ord = (u, v) if cu <= cv else (v, u)
        by_pair.setdefault(key, []).append(e_ord)

    active_keys = [k for k, lst in by_pair.items() if len(lst) >= 2]
    rng = np.random.default_rng(seed)

    null_scores = np.empty(n_draws, dtype=float)
    total_attempts = 0
    total_accepted = 0

    for d in range(n_draws):
        for key in active_keys:
            elist = by_pair[key]
            m = len(elist)
            n_swaps = max(1, int(round(swaps_per_edge * m)))
            same_block = key[0] == key[1]
            for _ in range(n_swaps):
                total_attempts += 1
                i = int(rng.integers(0, m))
                j = int(rng.integers(0, m - 1))
                if j >= i:
                    j += 1
                u1, v1 = elist[i]
                u2, v2 = elist[j]
                if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                    continue
                if same_block and rng.random() < 0.5:
                    nu1, nv1 = (u1, u2) if u1 < u2 else (u2, u1)
                    nu2, nv2 = (v1, v2) if v1 < v2 else (v2, v1)
                    ne1 = (nu1, nv1)
                    ne2 = (nu2, nv2)
                else:
                    # Cross endpoints preserving block membership
                    ne1 = (u1, v2)
                    ne2 = (u2, v1)
                c1 = (ne1[0], ne1[1]) if ne1[0] < ne1[1] else (ne1[1], ne1[0])
                c2 = (ne2[0], ne2[1]) if ne2[0] < ne2[1] else (ne2[1], ne2[0])
                if c1 == c2 or c1 in edge_set or c2 in edge_set:
                    continue
                old1 = (u1, v1) if u1 < v1 else (v1, u1)
                old2 = (u2, v2) if u2 < v2 else (v2, u2)
                edge_set.remove(old1)
                edge_set.remove(old2)
                edge_set.add(c1)
                edge_set.add(c2)
                elist[i] = ne1
                elist[j] = ne2
                total_accepted += 1

        null_scores[d] = float(score_fn(list(edge_set)))

    p_emp = float((1 + np.sum(null_scores >= obs_score)) / (n_draws + 1))
    acc_rate = float(total_accepted / total_attempts) if total_attempts > 0 else 0.0
    if n_draws > 2 and float(np.std(null_scores)) > 0.0:
        lag1 = LiftedValue.observed(float(np.corrcoef(null_scores[:-1], null_scores[1:])[0, 1]))
    else:
        lag1 = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)

    return {
        "obs_score": obs_score,
        "null_mean": float(np.mean(null_scores)),
        "null_sd": (
            LiftedValue.observed(float(np.std(null_scores, ddof=1)))
            if n_draws > 1
            else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ),
        "p_empirical": p_emp,
        "min_attainable_p": 1.0 / (n_draws + 1),
        "n_draws": n_draws,
        "n_edges": len(edge_list),
        "swap_acceptance_rate": acc_rate,
        "mixing_lag1_autocorr": lag1,
    }
