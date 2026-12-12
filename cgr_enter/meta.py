"""M2 (v4.0.0): Exact-identity & log-p ACAT (A1-A4), Higham nearest-PSD correlation, analytic Sigma_g,
directional Weyl Stouffer, excess-over-1/n locus audit, and Besag-Clifford parallel sparse rewiring.
"""

from __future__ import annotations

import math
from typing import Mapping, Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.special import logsumexp
from scipy.stats import norm

from cgr_enter._compat import ENTER_CORE_WIRED
from cgr_enter.lifted import BAR_INCREMENT, LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token


def _higham_nearest_corr(mat: np.ndarray, tol: float = 1e-8, max_iter: int = 50) -> Tuple[np.ndarray, bool, float]:
    """Higham (2002) alternating-projection nearest PSD correlation matrix; returns (S, projected, lambda_min_before)."""
    sym = 0.5 * (mat + mat.T)
    eigvals = np.linalg.eigvalsh(sym)
    lam_min = float(np.min(eigvals))
    if lam_min >= -tol and np.allclose(np.diag(sym), 1.0, atol=1e-6):
        return sym, False, lam_min

    Y = sym.copy()
    dS = np.zeros_like(Y)
    for _ in range(max_iter):
        R = Y - dS
        vals, vecs = np.linalg.eigh(0.5 * (R + R.T))
        X = (vecs * np.maximum(vals, tol)) @ vecs.T
        dS = X - R
        Y = X.copy()
        np.fill_diagonal(Y, 1.0)
        if float(np.linalg.norm(Y - X, ord="fro")) < 1e-8:
            break
    Y = 0.5 * (Y + Y.T)
    np.fill_diagonal(Y, 1.0)
    return Y, True, lam_min


def _validate_acat_weights(weights: Optional[Sequence[float]], k: int) -> np.ndarray:
    """Validate strictly non-negative, finite, positive-sum ACAT weights (fixes A3)."""
    if weights is None:
        return np.full(k, 1.0 / k, dtype=float)
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != k:
        raise ValueError("weights must be a 1D sequence matching input length.")
    if np.any(~np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("ACAT weights must be finite and non-negative (fixes A3).")
    s = float(np.sum(w))
    if s <= 0.0:
        raise ValueError("ACAT weights must have strictly positive sum (fixes A3).")
    return w / s


def analytic_tissue_correlation(
    weights_by_tissue: Mapping[str, np.ndarray],
    ld_matrix: np.ndarray,
) -> Dict[str, Any]:
    """Compute gene-specific multi-tissue TWAS correlation Sigma_g (S-MultiXcan/UTMOST)."""
    R, projected, lam_min = _higham_nearest_corr(np.asarray(ld_matrix, dtype=float))
    tissues = list(weights_by_tissue.keys())
    W = np.column_stack([np.asarray(weights_by_tissue[t], dtype=float) for t in tissues])
    G = W.T @ R @ W
    diag = np.diag(G)
    if np.any(diag <= 0.0):
        raise ValueError("Zero or negative genetic variance w_s^T R w_s in analytic_tissue_correlation.")
    sd = np.sqrt(diag)
    sigma_g = np.clip(G / np.outer(sd, sd), -1.0, 1.0)
    np.fill_diagonal(sigma_g, 1.0)
    return {
        "tissues": tissues,
        "sigma_g": sigma_g,
        "ld_projected_psd": projected,
        "ld_lambda_min_before": lam_min,
    }


def estimate_sigma_op_bound(
    Z_null: np.ndarray,
    n_boot: int = 500,
    quantile: float = 0.95,
    block_ids: Optional[Sequence[Any]] = None,
    seed: int = 0,
) -> Tuple[np.ndarray, float]:
    """Estimate empirical correlation Sigma_hat and block-bootstrap operator-norm bound b at `quantile`.

    Supports LD-block resampling via `block_ids` to avoid underestimating b under nearby-gene LD.
    """
    Z = np.asarray(Z_null, dtype=float)
    if Z.ndim != 2 or Z.shape[0] < 10:
        raise ValueError("Z_null must be a 2D array with at least 10 null rows.")
    sigma_hat, _, _ = _higham_nearest_corr(np.corrcoef(Z, rowvar=False))
    n_rows = Z.shape[0]
    rng = np.random.default_rng(seed)
    op_errs = np.empty(n_boot, dtype=float)

    if block_ids is not None:
        b_arr = np.asarray(block_ids)
        uniq = list(dict.fromkeys(b_arr.tolist()))
        groups = [np.flatnonzero(b_arr == b) for b in uniq]
        n_g = len(groups)
        for i in range(n_boot):
            chosen = rng.integers(0, n_g, size=n_g)
            idx = np.concatenate([groups[c] for c in chosen])
            s_b = np.corrcoef(Z[idx], rowvar=False)
            op_errs[i] = float(np.linalg.norm(s_b - sigma_hat, ord=2))
    else:
        for i in range(n_boot):
            idx = rng.integers(0, n_rows, size=n_rows)
            s_b = np.corrcoef(Z[idx], rowvar=False)
            op_errs[i] = float(np.linalg.norm(s_b - sigma_hat, ord=2))
    return sigma_hat, float(np.quantile(op_errs, quantile))


def acat_from_logp(
    log_pvals: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    p_max: float = 0.999,
) -> Dict[str, Any]:
    """Exact log-space ACAT preventing p=0 underflow / JSON inf crash for extreme |z| > 38 (fixes A1-A4)."""
    lp = np.asarray(log_pvals, dtype=float)
    if lp.ndim != 1 or len(lp) == 0:
        raise ValueError("log_pvals must be a non-empty 1D sequence.")
    if np.any(~np.isfinite(lp)) or np.any(lp > 0.0):
        raise ValueError("log_pvals must be finite and <= 0.")
    if not (0.5 < p_max < 1.0):
        raise ValueError("p_max must lie strictly in (0.5, 1.0).")

    w = _validate_acat_weights(weights, len(lp))
    log_pmax = math.log(p_max)
    n_capped_high = int(np.sum(lp > log_pmax))
    lp_eff = np.minimum(lp, log_pmax)

    # Extreme tail regime (min log_p < -35, i.e., p < 6e-16): compute log(p_meta) directly in log space!
    # Since tan((0.5 - p)*pi) = 1/(pi*p) * (1 + O(p^2)), T = sum w_i / (pi * p_i), so
    # log(p_meta) = -log(pi * T) = -logsumexp(log(w_i) - log(p_i)).
    if float(np.min(lp_eff)) < -35.0:
        pos_w = w > 0.0
        log_t = float(logsumexp(np.log(w[pos_w]) - lp_eff[pos_w]) - math.log(math.pi))
        log_p_meta = float(-math.log(math.pi) - log_t)
        p_meta = float(math.exp(log_p_meta)) if log_p_meta > -700.0 else 0.0
        t_finite = float(math.exp(log_t)) if log_t < 700.0 else None
        rubric = DocumentaryRubric(
            observed_metric=f"log10_p={log_p_meta/math.log(10):.2f},capped={n_capped_high}",
            basis_id="M2.ACAT@v4",
            refusal_id="M2.R1@v4",
            separation_token=non_transfer_token("M2", "ACAT_LOG_TAIL"),
        )
        return {
            "method": "ACAT",
            "directional": False,
            "t_acat": LiftedValue.observed(t_finite) if t_finite is not None else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "log_t_acat": log_t,
            "log_p_meta": log_p_meta,
            "p_meta": p_meta,
            "p_max": p_max,
            "n_capped_high": n_capped_high,
            "rubric": rubric.to_dict(),
        }

    # Standard regime: exact trigonometric identities with asymptotically exact tail regime (min(log_p) < -35) (fixes A2)
    # tan((0.5 - p)*pi) == 1 / tan(pi * p), and sf(T) == arctan2(1.0, T) / pi
    p_eff = np.exp(lp_eff)
    t_stat = float(np.sum(w / np.tan(math.pi * p_eff)))
    p_meta = float(math.atan2(1.0, t_stat) / math.pi)
    log_p_meta = math.log(p_meta) if p_meta > 0.0 else float("-inf")
    rubric = DocumentaryRubric(
        observed_metric=f"p={p_meta:.3e},capped={n_capped_high}",
        basis_id="M2.ACAT@v4",
        refusal_id="M2.R1@v4",
        separation_token=non_transfer_token("M2", "ACAT_EXACT"),
    )
    return {
        "method": "ACAT",
        "directional": False,
        "t_acat": LiftedValue.observed(t_stat),
        "log_t_acat": math.log(t_stat) if t_stat > 0.0 else None,
        "log_p_meta": log_p_meta,
        "p_meta": p_meta,
        "p_max": p_max,
        "n_capped_high": n_capped_high,
        "rubric": rubric.to_dict(),
    }


def acat_from_z(
    z_vec: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    p_max: float = 0.999,
) -> Dict[str, Any]:
    """Compute ACAT directly from Z-scores via norm.logsf so |z| = 50 never underflows (fixes A1)."""
    z = np.asarray(z_vec, dtype=float)
    if np.any(~np.isfinite(z)):
        raise ValueError("z_vec must contain finite values.")
    log_p = np.minimum(0.0, math.log(2.0) + norm.logsf(np.abs(z)))
    return acat_from_logp(log_p, weights=weights, p_max=p_max)


def acat_combine(
    pvals: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    p_max: float = 0.999,
) -> Dict[str, Any]:
    """Exact-identity ACAT combination (fixes A1-A4). For |z|>38 where p underflows to 0, use acat_from_z/acat_from_logp."""
    p_arr = np.asarray(pvals, dtype=float)
    if p_arr.ndim != 1 or len(p_arr) == 0:
        raise ValueError("pvals must be a non-empty 1D sequence.")
    if np.any(~np.isfinite(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("All p-values must be finite and in [0, 1].")
    if np.any(p_arr == 0.0):
        raise ValueError(
            "Exact p=0.0 detected (underflow); pass Z-scores to acat_from_z() or log-p to acat_from_logp() (fixes A1)."
        )
    return acat_from_logp(np.log(p_arr), weights=weights, p_max=p_max)


def frame_perturbed_stouffer(
    z_vec: Sequence[float],
    sigma_hat: np.ndarray,
    op_bound: Optional[float],
    weights: Optional[Sequence[float]] = None,
    eps_max: float = 0.20,
    acat_p_max: float = 0.999,
) -> Dict[str, Any]:
    """Directional Weyl-perturbed correlated Stouffer sensitivity interval.

    Note: Uses `acat_from_z` on fallback so extreme |z| > 38 never underflows (fixes A1).
    When `op_bound is None`, explicitly emits `deviation_flag = "UNBOUNDED_SIGMA"` (§2.1).
    """
    z = np.asarray(z_vec, dtype=float)
    k = len(z)
    w = np.ones(k, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    S, psd_projected, lam_min = _higham_nearest_corr(np.asarray(sigma_hat, dtype=float))

    w_norm2 = float(np.dot(w, w))
    if w_norm2 <= 0.0:
        raise ValueError("Stouffer weights must have positive norm.")
    naive_z = float(np.dot(w, z) / math.sqrt(w_norm2))
    q = float(w @ S @ w)
    unbounded = op_bound is None
    b = 0.0 if unbounded else float(op_bound)
    lower_var = q - b * w_norm2
    upper_var = q + b * w_norm2

    if lower_var <= 0.0 or b < 0.0:
        ac = acat_from_z(z, weights=np.abs(w), p_max=acat_p_max)
        ac["naive_z"] = naive_z
        ac["eps_w"] = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ac["rel_err_bound"] = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ac["deviation_flag"] = "WEYL_DENOMINATOR_NONPOSITIVE_FALLBACK_ACAT"
        ac["psd_projected"] = psd_projected
        ac["lambda_min_before_proj"] = lam_min
        return ac

    eps_w = float((b * w_norm2) / lower_var)
    rel_err_bound = float(math.sqrt(1.0 + eps_w) - 1.0)

    if eps_w > eps_max:
        ac = acat_from_z(z, weights=np.abs(w), p_max=acat_p_max)
        ac["naive_z"] = naive_z
        ac["eps_w"] = eps_w
        ac["rel_err_bound"] = rel_err_bound
        ac["deviation_flag"] = f"EPS_W_EXCEEDED_{eps_max}_FALLBACK_ACAT"
        ac["psd_projected"] = psd_projected
        ac["lambda_min_before_proj"] = lam_min
        return ac

    num = float(np.dot(w, z))
    z_meta = float(num / math.sqrt(q))
    p_meta = float(2.0 * norm.sf(abs(z_meta)))
    z_hi = float(abs(num) / math.sqrt(lower_var))
    z_lo = float(abs(num) / math.sqrt(upper_var))
    p_lo = float(2.0 * norm.sf(z_hi))
    p_hi = float(2.0 * norm.sf(z_lo))

    flags = []
    if unbounded:
        flags.append("UNBOUNDED_SIGMA")
    if psd_projected:
        flags.append("SIGMA_PROJECTED_PSD")

    rubric = DocumentaryRubric(
        observed_metric=f"Z={z_meta:.3f},p=[{p_lo:.2e},{p_hi:.2e}],eps_w={eps_w:.3f}",
        basis_id="M2.WEYL@v4",
        refusal_id="M2.R1@v4",
        separation_token=non_transfer_token("M2", "SENSITIVITY_INTERVAL"),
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
        "lambda_min_before_proj": lam_min,
        "deviation_flag": ";".join(flags) if flags else None,
        "rubric": rubric.to_dict(),
    }


def wpm_locus_sensitivity_audit(
    M: np.ndarray,
    gene_names: Optional[Sequence[str]] = None,
    k: int = 1,
    lolo_top_m: int = 10,
) -> Dict[str, Any]:
    """Spectral locus-dominance audit reporting stable rank, excess eta_k over k/n, and top-m LOLO."""
    A = 0.5 * (np.asarray(M, dtype=float) + np.asarray(M, dtype=float).T)
    n = A.shape[0]
    names = list(gene_names) if gene_names is not None else [f"L{i}" for i in range(n)]
    eigvals, eigvecs = np.linalg.eigh(A)
    pos = np.maximum(eigvals, 0.0)
    tr_pos = float(np.sum(pos))

    if tr_pos <= 0.0:
        return {
            "eta_k": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "eta_k_excess_over_uniform": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "gamma_op_hs": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "stable_rank": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "tr_w_plus": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "top_loadings": [],
            "lolo_max_delta": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "lolo_top_locus": None,
        }

    order = np.argsort(pos)[::-1]
    pos_sorted = pos[order]
    eta_k = float(np.sum(pos_sorted[:k]) / tr_pos)
    excess = eta_k - (k / n)

    op_norm = float(pos_sorted[0])
    hs_norm = float(math.sqrt(np.sum(pos_sorted ** 2)))
    gamma_op_hs = op_norm / hs_norm
    stable_rank = (hs_norm ** 2) / (op_norm ** 2)

    v1 = eigvecs[:, order[0]]
    ranked_idx = np.argsort(v1 ** 2)[::-1]
    loadings = [(names[int(i)], float(v1[int(i)] ** 2)) for i in ranked_idx[: min(5, n)]]

    # Restrict LOLO to top-m highest-loading loci for O(m * n^3) instead of O(n^4)
    lolo_deltas: List[Tuple[str, float]] = []
    if n > 1:
        for drop_idx in ranked_idx[: min(lolo_top_m, n)]:
            sub = np.delete(np.delete(A, int(drop_idx), axis=0), int(drop_idx), axis=1)
            sub_pos = np.maximum(np.linalg.eigvalsh(sub), 0.0)
            sub_tr = float(np.sum(sub_pos))
            if sub_tr > 0.0:
                sub_eta = float(np.sum(np.sort(sub_pos)[::-1][:k]) / sub_tr)
                lolo_deltas.append((names[int(drop_idx)], abs(eta_k - sub_eta)))

    if lolo_deltas:
        top_lolo_gene, lolo_max = max(lolo_deltas, key=lambda x: x[1])
        lolo_lv = LiftedValue.observed(lolo_max)
    else:
        top_lolo_gene = None
        lolo_lv = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)

    return {
        "eta_k": LiftedValue.observed(eta_k),
        "eta_k_excess_over_uniform": LiftedValue.observed(excess),
        "gamma_op_hs": LiftedValue.observed(gamma_op_hs),
        "stable_rank": LiftedValue.observed(stable_rank),
        "tr_w_plus": LiftedValue.observed(tr_pos),
        "top_loadings": loadings,
        "lolo_max_delta": lolo_lv,
        "lolo_top_locus": top_lolo_gene,
    }


def _apply_block_swaps(
    edge_set: set[Tuple[int, int]],
    by_pair: Dict[Tuple[int, int], List[Tuple[int, int]]],
    active_keys: List[Tuple[int, int]],
    swaps_per_edge: float,
    rng: np.random.Generator,
) -> Tuple[int, int]:
    attempts = 0
    accepted = 0
    for key in active_keys:
        elist = by_pair[key]
        m = len(elist)
        n_swaps = max(1, int(round(swaps_per_edge * m)))
        same_block = key[0] == key[1]
        for _ in range(n_swaps):
            attempts += 1
            i = int(rng.integers(0, m))
            j = int(rng.integers(0, m - 1))
            if j >= i:
                j += 1
            u1, v1 = elist[i]
            u2, v2 = elist[j]
            if u1 == u2 or u1 == v2 or v1 == u2 or v1 == v2:
                continue
            if same_block and rng.random() < 0.5:
                ne1 = (u1, u2) if u1 < u2 else (u2, u1)
                ne2 = (v1, v2) if v1 < v2 else (v2, v1)
            else:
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
            accepted += 1
    return attempts, accepted


def community_preserving_rewiring_null(
    edges: Sequence[Tuple[int, int]],
    block_labels: Sequence[int],
    score_fn: Callable[[List[Tuple[int, int]]], float],
    n_draws: int = 200,
    swaps_per_edge: float = 10.0,
    seed: int = 0,
) -> Dict[str, Any]:
    """Besag-Clifford (1989) parallel-chain sparse community-preserving rewiring null (fixes §3.2).

    Runs `swaps_per_edge` backward from the observed graph to a central hub, then launches `n_draws`
    independent forward chains from the hub — yielding an exact exchangeable null p-value.
    Passes deterministically sorted edge lists to `score_fn`.
    """
    labels = np.asarray(block_labels, dtype=int)
    base_edge_set = set()
    for u, v in edges:
        if u == v:
            continue
        base_edge_set.add((int(u), int(v)) if u < v else (int(v), int(u)))

    base_sorted = sorted(base_edge_set)
    obs_score = float(score_fn(base_sorted))

    def _partition(es: set[Tuple[int, int]]) -> Tuple[Dict[Tuple[int, int], List[Tuple[int, int]]], List[Tuple[int, int]]]:
        bp: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        for u, v in sorted(es):
            cu, cv = int(labels[u]), int(labels[v])
            key = (cu, cv) if cu <= cv else (cv, cu)
            bp.setdefault(key, []).append((u, v) if cu <= cv else (v, u))
        ak = [k for k, lst in bp.items() if len(lst) >= 2]
        return bp, ak

    rng = np.random.default_rng(seed)

    # Step 1 (Besag-Clifford backward step to hub)
    hub_set = set(base_edge_set)
    hub_bp, hub_ak = _partition(hub_set)
    tot_att, tot_acc = _apply_block_swaps(hub_set, hub_bp, hub_ak, swaps_per_edge, rng)

    # Step 2 (Independent forward chains from hub)
    null_scores = np.empty(n_draws, dtype=float)
    for d in range(n_draws):
        d_set = set(hub_set)
        d_bp = {k: list(v) for k, v in hub_bp.items()}
        att, acc = _apply_block_swaps(d_set, d_bp, hub_ak, swaps_per_edge, rng)
        tot_att += att
        tot_acc += acc
        null_scores[d] = float(score_fn(sorted(d_set)))

    p_emp = float((1 + np.sum(null_scores >= obs_score)) / (n_draws + 1))
    acc_lv = (
        LiftedValue.observed(tot_acc / tot_att)
        if tot_att > 0
        else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    )
    return {
        "scheme": "besag_clifford_parallel",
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
        "n_edges": len(base_sorted),
        "swap_acceptance_rate": acc_lv,
    }


def leave_one_gene_out_jackknife(
    genes: Sequence[str],
    z_a: Sequence[float],
    z_b: Optional[Sequence[float]] = None,
    *,
    min_abs_threshold: float = 2.0,
) -> Dict[str, Any]:
    """Leave-One-Gene-Out (LOGO) polygenicity jackknife (Study 086SvE v4.0 & 086SvCp2 v5.0)."""
    if ENTER_CORE_WIRED:
        try:
            from enter_core.meta import leave_one_gene_out_jackknife as _ec_logo
            out = _ec_logo(genes, z_a, z_b, min_abs_threshold=min_abs_threshold)
            return {
                "n_genes": out.n_genes,
                "full_stat": LiftedValue.observed(out.full_stat.unwrap()) if not out.full_stat.is_missing else LiftedValue.missing(MissingReason.LOW_COVERAGE),
                "worst_logo_stat": LiftedValue.observed(out.worst_logo_stat.unwrap()) if not out.worst_logo_stat.is_missing else LiftedValue.missing(MissingReason.LOW_COVERAGE),
                "top_driver_gene": out.top_driver_gene,
                "polygenic_pass": out.polygenic_pass,
                "bar_increment": BAR_INCREMENT,
            }
        except Exception:
            pass
    g_list = [str(g) for g in genes]
    a_arr = np.asarray(z_a, dtype=float)
    if z_b is None:
        fin = np.isfinite(a_arr)
        g_ok, a_ok = [g_list[i] for i in range(len(g_list)) if fin[i]], a_arr[fin]
        if a_ok.size < 3:
            miss = LiftedValue.missing(MissingReason.LOW_COVERAGE)
            return {"n_genes": int(a_ok.size), "full_stat": miss, "worst_logo_stat": miss, "top_driver_gene": None, "polygenic_pass": False, "bar_increment": BAR_INCREMENT}
        full_s = float(np.sum(a_ok) / math.sqrt(a_ok.size))
        logo_s = [(g_ok[k], float(np.sum(np.delete(a_ok, k)) / math.sqrt(a_ok.size - 1))) for k in range(a_ok.size)]
    else:
        b_arr = np.asarray(z_b, dtype=float)
        fin = np.isfinite(a_arr) & np.isfinite(b_arr)
        g_ok, a_ok, b_ok = [g_list[i] for i in range(len(g_list)) if fin[i]], a_arr[fin], b_arr[fin]
        if a_ok.size < 3:
            miss = LiftedValue.missing(MissingReason.LOW_COVERAGE)
            return {"n_genes": int(a_ok.size), "full_stat": miss, "worst_logo_stat": miss, "top_driver_gene": None, "polygenic_pass": False, "bar_increment": BAR_INCREMENT}
        full_s = float(stats.ttest_rel(a_ok, b_ok).statistic)
        logo_s = [(g_ok[k], float(stats.ttest_rel(np.delete(a_ok, k), np.delete(b_ok, k)).statistic)) for k in range(a_ok.size)]
    worst_g, worst_s = min(logo_s, key=lambda kv: abs(kv[1]))
    return {
        "n_genes": len(g_ok),
        "full_stat": LiftedValue.observed(round(full_s, 4)),
        "worst_logo_stat": LiftedValue.observed(round(worst_s, 4)),
        "top_driver_gene": worst_g,
        "polygenic_pass": bool(abs(worst_s) >= min_abs_threshold and (full_s * worst_s > 0.0)),
        "bar_increment": BAR_INCREMENT,
    }


def residualize_confounder_signature(
    disease_z: Mapping[str, float],
    confounder_z: Mapping[str, float],
    *,
    target_genes: Sequence[str] = (),
    n_boot: int = 500,
    seed: int = 86052,
) -> Dict[str, Any]:
    """OLS confounder-signature residualization with bootstrap 95% CIs (Study 086SvCp2 v5.0)."""
    rng = np.random.default_rng(seed)
    if ENTER_CORE_WIRED:
        try:
            from enter_core.meta import residualize_confounder_signature as _ec_resid
            out = _ec_resid(disease_z, confounder_z, target_genes=target_genes, n_boot=n_boot, rng=rng)
            return {
                "n_shared": out.n_shared,
                "slope": LiftedValue.observed(out.slope.unwrap()) if not out.slope.is_missing else LiftedValue.missing(MissingReason.LOW_COVERAGE),
                "corr_r": LiftedValue.observed(out.corr_r.unwrap()) if not out.corr_r.is_missing else LiftedValue.missing(MissingReason.LOW_COVERAGE),
                "corr_p": LiftedValue.observed(out.corr_p.unwrap()) if not out.corr_p.is_missing else LiftedValue.missing(MissingReason.LOW_COVERAGE),
                "residualized_z": out.residualized_z,
                "target_ci95": out.target_ci95,
                "bar_increment": BAR_INCREMENT,
            }
        except Exception:
            pass
    shared = [g for g in confounder_z if g in disease_z and math.isfinite(float(disease_z[g])) and math.isfinite(float(confounder_z[g]))]
    if len(shared) < 6:
        miss = LiftedValue.missing(MissingReason.LOW_COVERAGE)
        return {"n_shared": len(shared), "slope": miss, "corr_r": miss, "corr_p": miss, "residualized_z": dict(disease_z), "target_ci95": {}, "bar_increment": BAR_INCREMENT}
    x = np.array([float(confounder_z[g]) for g in shared], dtype=float)
    y = np.array([float(disease_z[g]) for g in shared], dtype=float)
    lr = stats.linregress(x, y)
    slope, intercept, r_val, p_val = float(lr.slope), float(lr.intercept), float(lr.rvalue), float(lr.pvalue)
    resid = {str(k): float(v) for k, v in disease_z.items()}
    for g in shared:
        resid[g] = float(float(disease_z[g]) - (intercept + slope * float(confounder_z[g])))
    ci_map: Dict[str, Tuple[float, float]] = {}
    if target_genes and n_boot >= 50:
        bs, bi = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, len(shared), size=len(shared))
            if float(np.std(x[idx])) > 1e-8:
                lrb = stats.linregress(x[idx], y[idx])
                bs.append(float(lrb.slope))
                bi.append(float(lrb.intercept))
        if len(bs) >= 20:
            bs_a, bi_a = np.asarray(bs, dtype=float), np.asarray(bi, dtype=float)
            for tg in target_genes:
                if tg in disease_z and tg in confounder_z:
                    vals = float(disease_z[tg]) - (bi_a + bs_a * float(confounder_z[tg]))
                    ci_map[str(tg)] = (round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4))
    return {
        "n_shared": len(shared),
        "slope": LiftedValue.observed(round(slope, 5)),
        "corr_r": LiftedValue.observed(round(r_val, 5)),
        "corr_p": LiftedValue.observed(p_val),
        "residualized_z": resid,
        "target_ci95": ci_map,
        "bar_increment": BAR_INCREMENT,
    }


def steiger_dependent_r_test(r12: float, r13: float, r23: float, n: int) -> Dict[str, Any]:
    """Steiger (1980) Z-test for two dependent correlations sharing a common variable (Study 086SvDp3 v3.0)."""
    if ENTER_CORE_WIRED:
        try:
            from enter_core.meta import steiger_dependent_r_test as _ec_st
            out = _ec_st(r12, r13, r23, n)
            return {
                "n": out.n,
                "z_stat": LiftedValue.observed(out.z_stat.unwrap()) if not out.z_stat.is_missing else LiftedValue.missing(MissingReason.LOW_COVERAGE),
                "p_value": LiftedValue.observed(out.p_value.unwrap()) if not out.p_value.is_missing else LiftedValue.missing(MissingReason.LOW_COVERAGE),
                "bar_increment": BAR_INCREMENT,
            }
        except Exception:
            pass
    if n < 4 or not all(math.isfinite(v) and abs(v) < 1.0 for v in (r12, r13, r23)):
        miss = LiftedValue.missing(MissingReason.LOW_COVERAGE)
        return {"n": n, "z_stat": miss, "p_value": miss, "bar_increment": BAR_INCREMENT}
    z12, z13 = math.atanh(r12), math.atanh(r13)
    rm2 = 0.5 * (r12 * r12 + r13 * r13)
    denom = max(1.0 - rm2, 1e-12)
    f_val = min((1.0 - r23) / (2.0 * denom), 1.0 / denom)
    h_val = (1.0 - f_val * rm2) / (denom * denom)
    se = math.sqrt(max(2.0 * (1.0 - r23) * h_val / max(n - 3, 1), 1e-12))
    z_s = (z12 - z13) / se
    return {"n": n, "z_stat": LiftedValue.observed(round(z_s, 4)), "p_value": LiftedValue.observed(float(2.0 * stats.norm.sf(abs(z_s)))), "bar_increment": BAR_INCREMENT}
