"""M2 (v6.0.0): Authoritative log-p ACAT, covariance lifecycle, joint-PSD Steiger test,
non-mixing confounder residualization (OLS + Huber IRLS), all-sign LOGO deletion stability,
and Besag-Clifford sparse rewiring with degeneracy diagnostics (fixes CGR-015..CGR-019, CGR-030).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.special import logsumexp
from scipy.stats import norm

from cgr_enter._compat import ENTER_CORE_WIRED, translate_backend_missing_reason
from cgr_enter.lifted import BAR_INCREMENT, LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token


@dataclass(frozen=True)
class ProbabilityResult:
    """Authoritative log-probability representation (§17.4)."""

    log_p: float
    p_value: Optional[float]
    log10_p: float
    ordinary_scale_underflow: bool
    numerical_method: str
    approximation_used: bool


@dataclass(frozen=True)
class CovarianceEstimate:
    """Covariance lifecycle preserving raw and repaired matrices (§18.1)."""

    raw_matrix: np.ndarray
    validated_matrix: Optional[np.ndarray]
    projected_matrix: Optional[np.ndarray]
    source: str
    estimator: str
    n_dimensions: int
    effective_rank: float
    minimum_eigenvalue: float
    maximum_eigenvalue: float
    condition_number: LiftedValue
    projection_distance_fro: LiftedValue
    projection_distance_op: LiftedValue
    operator_error_bound: LiftedValue
    status: str


@dataclass(frozen=True)
class ResidualizedFeature:
    feature_id: str
    original_statistic: LiftedValue
    confounder_statistic: LiftedValue
    fitted_component: LiftedValue
    residual: LiftedValue
    adjustment_status: str


@dataclass(frozen=True)
class ResidualizationResult:
    original_values: Mapping[str, LiftedValue]
    adjusted_values: Mapping[str, LiftedValue]
    adjustment_mask: Mapping[str, bool]
    slope: LiftedValue
    intercept: LiftedValue
    correlation: LiftedValue
    n_original: int
    n_adjusted: int
    n_unadjusted: int
    model_status: str


@dataclass(frozen=True)
class DeletionStability:
    full_statistic: LiftedValue
    minimum_absolute_statistic: LiftedValue
    maximum_absolute_change: LiftedValue
    n_valid_deletions: int
    n_invalid_deletions: int
    n_sign_reversals: int
    most_influential_feature: Optional[str]
    weakest_deletion_feature: Optional[str]
    all_signs_consistent: Optional[bool]
    stability_status: str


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


def build_covariance_estimate(
    raw_matrix: np.ndarray,
    *,
    source: str = "empirical",
    estimator: str = "sample_correlation",
    operator_error_bound: Optional[float] = None,
) -> CovarianceEstimate:
    """Validate and optionally repair a correlation/covariance matrix while preserving the raw matrix (§18)."""
    raw = np.asarray(raw_matrix, dtype=float)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] == 0 or not np.all(np.isfinite(raw)):
        return CovarianceEstimate(
            raw_matrix=raw,
            validated_matrix=None,
            projected_matrix=None,
            source=source,
            estimator=estimator,
            n_dimensions=int(raw.shape[0]) if raw.ndim == 2 else 0,
            effective_rank=0.0,
            minimum_eigenvalue=float("nan"),
            maximum_eigenvalue=float("nan"),
            condition_number=LiftedValue.missing(MissingReason.INVALID_CORRELATION_MATRIX),
            projection_distance_fro=LiftedValue.missing(MissingReason.INVALID_CORRELATION_MATRIX),
            projection_distance_op=LiftedValue.missing(MissingReason.INVALID_CORRELATION_MATRIX),
            operator_error_bound=LiftedValue.missing(MissingReason.COVARIANCE_UNVERIFIED),
            status="INVALID_MATRIX",
        )
    sym = 0.5 * (raw + raw.T)
    eigs_raw = np.linalg.eigvalsh(sym)
    lam_min = float(np.min(eigs_raw))
    lam_max = float(np.max(eigs_raw))
    proj, was_proj, _ = _higham_nearest_corr(sym)
    d_fro = float(np.linalg.norm(proj - raw, ord="fro"))
    d_op = float(np.linalg.norm(proj - raw, ord=2))
    pos_eigs = np.maximum(np.linalg.eigvalsh(proj), 0.0)
    eff_rank = float(np.sum(pos_eigs) / np.max(pos_eigs)) if np.max(pos_eigs) > 0.0 else 0.0
    min_pos = float(np.min(pos_eigs))
    cond = (
        LiftedValue.observed(float(np.max(pos_eigs) / min_pos))
        if min_pos > 1e-12
        else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    )
    op_lv = (
        LiftedValue.observed(float(operator_error_bound))
        if (operator_error_bound is not None and math.isfinite(float(operator_error_bound)) and float(operator_error_bound) >= 0.0)
        else LiftedValue.missing(MissingReason.COVARIANCE_UNVERIFIED)
    )
    return CovarianceEstimate(
        raw_matrix=raw.copy(),
        validated_matrix=sym if not was_proj else None,
        projected_matrix=proj,
        source=source,
        estimator=estimator,
        n_dimensions=int(raw.shape[0]),
        effective_rank=eff_rank,
        minimum_eigenvalue=lam_min,
        maximum_eigenvalue=lam_max,
        condition_number=cond,
        projection_distance_fro=LiftedValue.observed(d_fro),
        projection_distance_op=LiftedValue.observed(d_op),
        operator_error_bound=op_lv,
        status="REPAIRED_PSD" if was_proj else "VALID_PSD",
    )


def _validate_acat_weights(weights: Optional[Sequence[float]], k: int) -> np.ndarray:
    if weights is None:
        return np.full(k, 1.0 / k, dtype=float)
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) != k:
        raise ValueError("weights must be a 1D sequence matching input length.")
    if np.any(~np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("ACAT weights must be finite and non-negative.")
    s = float(np.sum(w))
    if s <= 0.0:
        raise ValueError("ACAT weights must have strictly positive sum.")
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
    """Estimate empirical correlation Sigma_hat and block-bootstrap operator-norm bound b at `quantile`."""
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
    """Exact log-space ACAT preserving authoritative log_p_meta and underflow flags (§17)."""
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

    if float(np.min(lp_eff)) < -35.0:
        pos_w = w > 0.0
        log_t = float(logsumexp(np.log(w[pos_w]) - lp_eff[pos_w]) - math.log(math.pi))
        log_p_meta = float(-math.log(math.pi) - log_t)
        underflow = log_p_meta <= -700.0
        p_meta = float(math.exp(log_p_meta)) if not underflow else 0.0
        t_finite = float(math.exp(log_t)) if log_t < 700.0 else None
        prob_res = ProbabilityResult(
            log_p=log_p_meta,
            p_value=None if underflow else p_meta,
            log10_p=log_p_meta / math.log(10.0),
            ordinary_scale_underflow=underflow,
            numerical_method="acat_log_tail",
            approximation_used=True,
        )
        rubric = DocumentaryRubric(
            observed_metric=f"log10_p={prob_res.log10_p:.2f},capped={n_capped_high}",
            basis_id="M2.ACAT@v6",
            refusal_id="M2.R1@v6",
            separation_token=non_transfer_token("M2", "ACAT_LOG_TAIL"),
        )
        return {
            "method": "ACAT",
            "directional": False,
            "t_acat": LiftedValue.observed(t_finite) if t_finite is not None else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "log_t_acat": log_t,
            "log_p_meta": log_p_meta,
            "log10_p_meta": prob_res.log10_p,
            "p_meta": p_meta,
            "ordinary_scale_underflow": underflow,
            "probability_result": prob_res,
            "p_max": p_max,
            "n_capped_high": n_capped_high,
            "rubric": rubric.to_dict(),
        }

    p_eff = np.exp(lp_eff)
    t_stat = float(np.sum(w / np.tan(math.pi * p_eff)))
    p_meta = float(math.atan2(1.0, t_stat) / math.pi)
    log_p_meta = math.log(p_meta) if p_meta > 0.0 else float("-inf")
    prob_res = ProbabilityResult(
        log_p=log_p_meta,
        p_value=p_meta if p_meta > 0.0 else None,
        log10_p=log_p_meta / math.log(10.0) if math.isfinite(log_p_meta) else float("-inf"),
        ordinary_scale_underflow=(p_meta == 0.0),
        numerical_method="acat_exact_trig",
        approximation_used=False,
    )
    rubric = DocumentaryRubric(
        observed_metric=f"p={p_meta:.3e},capped={n_capped_high}",
        basis_id="M2.ACAT@v6",
        refusal_id="M2.R1@v6",
        separation_token=non_transfer_token("M2", "ACAT_EXACT"),
    )
    return {
        "method": "ACAT",
        "directional": False,
        "t_acat": LiftedValue.observed(t_stat),
        "log_t_acat": math.log(t_stat) if t_stat > 0.0 else None,
        "log_p_meta": log_p_meta,
        "log10_p_meta": prob_res.log10_p,
        "p_meta": p_meta,
        "ordinary_scale_underflow": prob_res.ordinary_scale_underflow,
        "probability_result": prob_res,
        "p_max": p_max,
        "n_capped_high": n_capped_high,
        "rubric": rubric.to_dict(),
    }


def acat_from_z(
    z_vec: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    p_max: float = 0.999,
) -> Dict[str, Any]:
    """Compute ACAT directly from Z-scores via norm.logsf so |z| = 50 never underflows."""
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
    """Exact-identity ACAT combination."""
    p_arr = np.asarray(pvals, dtype=float)
    if p_arr.ndim != 1 or len(p_arr) == 0:
        raise ValueError("pvals must be a non-empty 1D sequence.")
    if np.any(~np.isfinite(p_arr)) or np.any(p_arr < 0.0) or np.any(p_arr > 1.0):
        raise ValueError("All p-values must be finite and in [0, 1].")
    if np.any(p_arr == 0.0):
        raise ValueError(
            "Exact p=0.0 detected (underflow); pass Z-scores to acat_from_z() or log-p to acat_from_logp()."
        )
    return acat_from_logp(np.log(p_arr), weights=weights, p_max=p_max)


def frame_perturbed_stouffer(
    z_vec: Sequence[float],
    sigma_hat: np.ndarray,
    op_bound: Optional[float],
    weights: Optional[Sequence[float]] = None,
    eps_max: float = 0.20,
    acat_p_max: float = 0.999,
    *,
    operator_bound_status: Optional[str] = None,
) -> Dict[str, Any]:
    """Directional Weyl-perturbed correlated Stouffer sensitivity interval with covariance lifecycle."""
    z = np.asarray(z_vec, dtype=float)
    k = len(z)
    w = np.ones(k, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    cov_est = build_covariance_estimate(sigma_hat, operator_error_bound=op_bound)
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
    bound_interp = operator_bound_status or ("UNBOUNDED_SIGMA" if unbounded else "EMPIRICAL_PERTURBATION_ESTIMATE")

    if lower_var <= 0.0 or b < 0.0:
        ac = acat_from_z(z, weights=np.abs(w), p_max=acat_p_max)
        ac["naive_z"] = naive_z
        ac["eps_w"] = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ac["rel_err_bound"] = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        ac["deviation_flag"] = "WEYL_DENOMINATOR_NONPOSITIVE_FALLBACK_ACAT"
        ac["psd_projected"] = psd_projected
        ac["lambda_min_before_proj"] = lam_min
        ac["covariance_estimate"] = cov_est
        ac["operator_bound_status"] = bound_interp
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
        ac["covariance_estimate"] = cov_est
        ac["operator_bound_status"] = bound_interp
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
        basis_id="M2.WEYL@v6",
        refusal_id="M2.R1@v6",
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
        "covariance_estimate": cov_est,
        "operator_bound_status": bound_interp,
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
    """Besag-Clifford (1989) parallel-chain sparse community-preserving rewiring null with degeneracy diagnostics (§35)."""
    labels = np.asarray(block_labels, dtype=int)
    base_edge_set = set()
    for u, v in edges:
        if u == v:
            continue
        base_edge_set.add((int(u), int(v)) if u < v else (int(v), int(u)))

    base_sorted = sorted(base_edge_set)
    base_key = tuple(base_sorted)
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
    hub_set = set(base_edge_set)
    hub_bp, hub_ak = _partition(hub_set)
    tot_att, tot_acc = _apply_block_swaps(hub_set, hub_bp, hub_ak, swaps_per_edge, rng)

    null_scores = np.empty(n_draws, dtype=float)
    unique_graphs: set[Tuple[Tuple[int, int], ...]] = set()
    n_ident_obs = 0
    for d in range(n_draws):
        d_set = set(hub_set)
        d_bp = {k: list(v) for k, v in hub_bp.items()}
        att, acc = _apply_block_swaps(d_set, d_bp, hub_ak, swaps_per_edge, rng)
        tot_att += att
        tot_acc += acc
        d_sorted = sorted(d_set)
        d_key = tuple(d_sorted)
        unique_graphs.add(d_key)
        if d_key == base_key:
            n_ident_obs += 1
        null_scores[d] = float(score_fn(d_sorted))

    n_unique_scores = int(len(set(float(x) for x in null_scores)))
    deg_status = "DEGENERATE_NULL" if n_unique_scores <= 1 else "NON_DEGENERATE_NULL"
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
        "n_unique_null_graphs": len(unique_graphs),
        "n_unique_null_scores": n_unique_scores,
        "fraction_identical_to_observed": float(n_ident_obs / max(n_draws, 1)),
        "degenerate_null_status": deg_status,
        "swap_acceptance_rate": acc_lv,
    }


def leave_one_gene_out_jackknife(
    genes: Sequence[str],
    z_a: Sequence[float],
    z_b: Optional[Sequence[float]] = None,
    *,
    min_abs_threshold: float = 2.0,
    block_ids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Leave-One-Feature/Block-Out deletion stability (fixes CGR-018, CGR-019, CGR-030, §22, §44).

    - Checks sign consistency across ALL deletions (not only the minimum-absolute deletion).
    - Uses O(n) sufficient statistics for single-vector LOGO instead of O(n^2) np.delete copies.
    - Reports `single_feature_deletion_stable` and `stability_status` (keeping `polygenic_pass` as alias).
    - Full precision (no internal rounding).
    """
    g_list = [str(g) for g in genes]
    a_arr = np.asarray(z_a, dtype=float)
    if block_ids is not None and len(block_ids) != len(g_list):
        raise ValueError("block_ids length must match genes length.")

    if z_b is None:
        fin = np.isfinite(a_arr)
        g_ok = [g_list[i] for i in range(len(g_list)) if fin[i]]
        a_ok = a_arr[fin]
        b_ok_ids = [str(block_ids[i]) for i in range(len(g_list)) if fin[i]] if block_ids is not None else None
        if a_ok.size < 3:
            miss = LiftedValue.missing(MissingReason.LOW_COVERAGE)
            return {
                "n_genes": int(a_ok.size),
                "full_stat": miss,
                "worst_logo_stat": miss,
                "top_driver_gene": None,
                "most_influential_feature": None,
                "n_sign_reversals": 0,
                "all_signs_consistent": None,
                "single_feature_deletion_stable": False,
                "stability_status": "DELETION_UNCERTAINTY_UNAVAILABLE",
                "polygenic_pass": False,
                "bar_increment": BAR_INCREMENT,
            }
        n_ok = int(a_ok.size)
        total_sum = float(np.sum(a_ok))
        full_s = total_sum / math.sqrt(float(n_ok))
        if b_ok_ids is None:
            # O(n) sufficient-statistics deletion (§44)
            inv_denom = 1.0 / math.sqrt(float(n_ok - 1))
            del_vals = (total_sum - a_ok) * inv_denom
            logo_s = [(g_ok[k], float(del_vals[k])) for k in range(n_ok)]
        else:
            logo_s = []
            for blk in dict.fromkeys(b_ok_ids):
                keep = np.array([bid != blk for bid in b_ok_ids], dtype=bool)
                if int(np.sum(keep)) >= 2:
                    logo_s.append((blk, float(np.sum(a_ok[keep]) / math.sqrt(float(np.sum(keep))))))
    else:
        b_arr = np.asarray(z_b, dtype=float)
        fin = np.isfinite(a_arr) & np.isfinite(b_arr)
        g_ok = [g_list[i] for i in range(len(g_list)) if fin[i]]
        a_ok, b_ok = a_arr[fin], b_arr[fin]
        b_ok_ids = [str(block_ids[i]) for i in range(len(g_list)) if fin[i]] if block_ids is not None else None
        if a_ok.size < 3:
            miss = LiftedValue.missing(MissingReason.LOW_COVERAGE)
            return {
                "n_genes": int(a_ok.size),
                "full_stat": miss,
                "worst_logo_stat": miss,
                "top_driver_gene": None,
                "most_influential_feature": None,
                "n_sign_reversals": 0,
                "all_signs_consistent": None,
                "single_feature_deletion_stable": False,
                "stability_status": "DELETION_UNCERTAINTY_UNAVAILABLE",
                "polygenic_pass": False,
                "bar_increment": BAR_INCREMENT,
            }
        full_s = float(stats.ttest_rel(a_ok, b_ok).statistic)
        if not math.isfinite(full_s):
            miss = LiftedValue.missing(MissingReason.ZERO_STANDARD_ERROR)
            return {
                "n_genes": int(a_ok.size),
                "full_stat": miss,
                "worst_logo_stat": miss,
                "top_driver_gene": None,
                "most_influential_feature": None,
                "n_sign_reversals": 0,
                "all_signs_consistent": None,
                "single_feature_deletion_stable": False,
                "stability_status": "DELETION_UNCERTAINTY_UNAVAILABLE",
                "polygenic_pass": False,
                "bar_increment": BAR_INCREMENT,
            }
        if b_ok_ids is None:
            logo_s = []
            for k in range(a_ok.size):
                val = float(stats.ttest_rel(np.delete(a_ok, k), np.delete(b_ok, k)).statistic)
                if math.isfinite(val):
                    logo_s.append((g_ok[k], val))
        else:
            logo_s = []
            for blk in dict.fromkeys(b_ok_ids):
                keep = np.array([bid != blk for bid in b_ok_ids], dtype=bool)
                if int(np.sum(keep)) >= 2:
                    val = float(stats.ttest_rel(a_ok[keep], b_ok[keep]).statistic)
                    if math.isfinite(val):
                        logo_s.append((blk, val))

    if not logo_s:
        miss = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        return {
            "n_genes": len(g_ok),
            "full_stat": LiftedValue.observed(full_s),
            "worst_logo_stat": miss,
            "top_driver_gene": None,
            "most_influential_feature": None,
            "n_sign_reversals": 0,
            "all_signs_consistent": None,
            "single_feature_deletion_stable": False,
            "stability_status": "DELETION_UNCERTAINTY_UNAVAILABLE",
            "polygenic_pass": False,
            "bar_increment": BAR_INCREMENT,
        }

    weakest_g, worst_s = min(logo_s, key=lambda kv: abs(kv[1]))
    most_inf_g, most_inf_s = max(logo_s, key=lambda kv: abs(kv[1] - full_s))
    max_abs_change = abs(most_inf_s - full_s)

    # CGR-018: Check sign consistency across EVERY deletion, not just the minimum-absolute deletion!
    if full_s == 0.0:
        n_sign_reversals = sum(1 for _, s in logo_s if s != 0.0)
        all_signs_consistent = False
    else:
        n_sign_reversals = sum(1 for _, s in logo_s if (full_s * s) <= 0.0)
        all_signs_consistent = (n_sign_reversals == 0)

    stable = bool(all_signs_consistent and (abs(worst_s) >= min_abs_threshold))
    if n_sign_reversals > 0:
        stab_status = "SIGN_REVERSAL_DETECTED"
    elif stable:
        stab_status = "SINGLE_FEATURE_DELETION_STABLE"
    else:
        stab_status = "SINGLE_FEATURE_SENSITIVE"

    stability_record = DeletionStability(
        full_statistic=LiftedValue.observed(full_s),
        minimum_absolute_statistic=LiftedValue.observed(abs(worst_s)),
        maximum_absolute_change=LiftedValue.observed(max_abs_change),
        n_valid_deletions=len(logo_s),
        n_invalid_deletions=max(0, len(g_ok) - len(logo_s)) if block_ids is None else 0,
        n_sign_reversals=n_sign_reversals,
        most_influential_feature=most_inf_g,
        weakest_deletion_feature=weakest_g,
        all_signs_consistent=all_signs_consistent,
        stability_status=stab_status,
    )

    return {
        "n_genes": len(g_ok),
        "full_stat": LiftedValue.observed(full_s),
        "worst_logo_stat": LiftedValue.observed(worst_s),
        "top_driver_gene": weakest_g,
        "most_influential_feature": most_inf_g,
        "max_abs_change": LiftedValue.observed(max_abs_change),
        "n_sign_reversals": n_sign_reversals,
        "all_signs_consistent": all_signs_consistent,
        "single_feature_deletion_stable": stable,
        "stability_status": stab_status,
        "deletion_stability": stability_record,
        "polygenic_pass": stable,
        "bar_increment": BAR_INCREMENT,
    }


def _fit_huber_1d(x: np.ndarray, y: np.ndarray, delta: float = 1.345, max_iter: int = 30) -> Tuple[float, float]:
    """Simple 1D Huber IRLS for robust confounder residualization."""
    X = np.column_stack([np.ones(len(x), dtype=float), x])
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r0 = y - X @ beta
    mad = float(np.median(np.abs(r0 - np.median(r0)))) * 1.4826
    scale = mad if mad > 1e-12 else (float(np.std(r0)) if float(np.std(r0)) > 1e-12 else 1.0)
    k = delta * scale
    for _ in range(max_iter):
        r = y - X @ beta
        ar = np.abs(r)
        w = np.where(ar <= k, 1.0, k / np.maximum(ar, 1e-12))
        sw = np.sqrt(w)
        beta_new, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        if float(np.max(np.abs(beta_new - beta))) < 1e-8:
            beta = beta_new
            break
        beta = beta_new
    return float(beta[0]), float(beta[1])


def residualize_confounder_signature(
    disease_z: Mapping[str, float],
    confounder_z: Mapping[str, float],
    *,
    target_genes: Sequence[str] = (),
    n_boot: int = 500,
    seed: int = 86052,
    method: str = "ols",
) -> Dict[str, Any]:
    """Confounder-signature residualization strictly separating adjusted vs original values (fixes CGR-015, CGR-016, CGR-030).

    - Never returns unadjusted values under `residualized_z`.
    - Returns `original_values`, `adjusted_values` (with `LiftedValue.missing` for unadjusted genes),
      `adjustment_mask`, and `residualization_result`.
    """
    if method not in ("ols", "huber"):
        raise ValueError(f"method must be 'ols' or 'huber', got {method!r}.")
    rng = np.random.default_rng(seed)

    original_values: Dict[str, LiftedValue] = {
        str(k): LiftedValue.coerce(v, default_reason=MissingReason.INVALID_INPUT) for k, v in disease_z.items()
    }
    shared = [
        str(g)
        for g in confounder_z
        if g in disease_z and math.isfinite(float(disease_z[g])) and math.isfinite(float(confounder_z[g]))
    ]

    if len(shared) < 6:
        miss = LiftedValue.missing(MissingReason.RESIDUALIZATION_UNAVAILABLE)
        adj_map = {k: miss for k in original_values}
        mask_map = {k: False for k in original_values}
        res_obj = ResidualizationResult(
            original_values=original_values,
            adjusted_values=adj_map,
            adjustment_mask=mask_map,
            slope=miss,
            intercept=miss,
            correlation=miss,
            n_original=len(original_values),
            n_adjusted=0,
            n_unadjusted=len(original_values),
            model_status="INSUFFICIENT_OVERLAP",
        )
        return {
            "n_shared": len(shared),
            "slope": miss,
            "intercept": miss,
            "corr_r": miss,
            "corr_p": miss,
            "residualized_z": {},
            "original_values": original_values,
            "adjusted_values": adj_map,
            "adjustment_mask": mask_map,
            "model_status": "INSUFFICIENT_OVERLAP",
            "residualization_result": res_obj,
            "target_ci95": {},
            "bar_increment": BAR_INCREMENT,
        }

    x = np.array([float(confounder_z[g]) for g in shared], dtype=float)
    y = np.array([float(disease_z[g]) for g in shared], dtype=float)
    if float(np.std(x)) <= 1e-10:
        miss = LiftedValue.missing(MissingReason.RESIDUALIZATION_UNAVAILABLE)
        adj_map = {k: miss for k in original_values}
        mask_map = {k: False for k in original_values}
        res_obj = ResidualizationResult(
            original_values=original_values,
            adjusted_values=adj_map,
            adjustment_mask=mask_map,
            slope=miss,
            intercept=miss,
            correlation=miss,
            n_original=len(original_values),
            n_adjusted=0,
            n_unadjusted=len(original_values),
            model_status="MODEL_UNIDENTIFIABLE",
        )
        return {
            "n_shared": len(shared),
            "slope": miss,
            "intercept": miss,
            "corr_r": miss,
            "corr_p": miss,
            "residualized_z": {},
            "original_values": original_values,
            "adjusted_values": adj_map,
            "adjustment_mask": mask_map,
            "model_status": "MODEL_UNIDENTIFIABLE",
            "residualization_result": res_obj,
            "target_ci95": {},
            "bar_increment": BAR_INCREMENT,
        }

    lr = stats.linregress(x, y)
    r_val, p_val = float(lr.rvalue), float(lr.pvalue)
    if method == "huber":
        intercept, slope = _fit_huber_1d(x, y)
    else:
        slope, intercept = float(lr.slope), float(lr.intercept)

    # CGR-016: residualized_z contains ONLY adjusted genes; non-overlapping genes are explicitly missing!
    resid_only: Dict[str, float] = {}
    adj_map = {}
    mask_map = {}
    shared_set = set(shared)
    for k in original_values:
        if k in shared_set:
            r_val_g = float(float(disease_z[k]) - (intercept + slope * float(confounder_z[k])))
            resid_only[k] = r_val_g
            adj_map[k] = LiftedValue.observed(r_val_g)
            mask_map[k] = True
        else:
            adj_map[k] = LiftedValue.missing(MissingReason.CONFOUNDER_MISSING)
            mask_map[k] = False

    ci_map: Dict[str, Tuple[float, float]] = {}
    if target_genes and n_boot >= 50:
        bs, bi = [], []
        for _ in range(n_boot):
            idx = rng.integers(0, len(shared), size=len(shared))
            if float(np.std(x[idx])) > 1e-8:
                if method == "huber":
                    ib, sb = _fit_huber_1d(x[idx], y[idx])
                else:
                    lrb = stats.linregress(x[idx], y[idx])
                    sb, ib = float(lrb.slope), float(lrb.intercept)
                bs.append(sb)
                bi.append(ib)
        if len(bs) >= 20:
            bs_a, bi_a = np.asarray(bs, dtype=float), np.asarray(bi, dtype=float)
            for tg in target_genes:
                if tg in disease_z and tg in confounder_z:
                    vals = float(disease_z[tg]) - (bi_a + bs_a * float(confounder_z[tg]))
                    ci_map[str(tg)] = (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))

    res_obj = ResidualizationResult(
        original_values=original_values,
        adjusted_values=adj_map,
        adjustment_mask=mask_map,
        slope=LiftedValue.observed(slope),
        intercept=LiftedValue.observed(intercept),
        correlation=LiftedValue.observed(r_val),
        n_original=len(original_values),
        n_adjusted=len(resid_only),
        n_unadjusted=len(original_values) - len(resid_only),
        model_status="ADJUSTED",
    )
    return {
        "n_shared": len(shared),
        "slope": LiftedValue.observed(slope),
        "intercept": LiftedValue.observed(intercept),
        "corr_r": LiftedValue.observed(r_val),
        "corr_p": LiftedValue.observed(p_val),
        "residualized_z": resid_only,
        "original_values": original_values,
        "adjusted_values": adj_map,
        "adjustment_mask": mask_map,
        "model_status": "ADJUSTED",
        "method": method,
        "residualization_result": res_obj,
        "target_ci95": ci_map,
        "bar_increment": BAR_INCREMENT,
    }


def steiger_dependent_r_test(r12: float, r13: float, r23: float, n: int) -> Dict[str, Any]:
    """Steiger (1980) Z-test for two dependent correlations with joint-matrix PSD validation (fixes CGR-017, CGR-030)."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 4:
        miss = LiftedValue.missing(MissingReason.INVALID_INPUT)
        return {
            "n": n,
            "z_stat": miss,
            "p_value": miss,
            "det_R": LiftedValue.missing(MissingReason.INVALID_INPUT),
            "bar_increment": BAR_INCREMENT,
        }
    if not all(not isinstance(v, bool) and math.isfinite(float(v)) and abs(float(v)) < 1.0 for v in (r12, r13, r23)):
        miss = LiftedValue.missing(MissingReason.INVALID_INPUT)
        return {
            "n": n,
            "z_stat": miss,
            "p_value": miss,
            "det_R": LiftedValue.missing(MissingReason.INVALID_INPUT),
            "bar_increment": BAR_INCREMENT,
        }

    r12_f, r13_f, r23_f = float(r12), float(r13), float(r23)
    # CGR-017: Validate the 3x3 joint correlation matrix determinant > 0
    det_r = 1.0 + 2.0 * r12_f * r13_f * r23_f - (r12_f ** 2) - (r13_f ** 2) - (r23_f ** 2)
    if det_r <= 1e-12:
        miss = LiftedValue.missing(MissingReason.INVALID_CORRELATION_MATRIX)
        return {
            "n": n,
            "z_stat": miss,
            "p_value": miss,
            "det_R": LiftedValue.observed(det_r),
            "bar_increment": BAR_INCREMENT,
        }

    if ENTER_CORE_WIRED:
        try:
            from enter_core.meta import steiger_dependent_r_test as _ec_st
        except ImportError:
            _ec_st = None
        if _ec_st is not None:
            out = _ec_st(r12_f, r13_f, r23_f, n)
            z_lv = (
                LiftedValue.observed(out.z_stat.unwrap())
                if not out.z_stat.is_missing
                else LiftedValue.missing(MissingReason[translate_backend_missing_reason(getattr(out.z_stat, "reason", None))])
            )
            p_lv = (
                LiftedValue.observed(out.p_value.unwrap())
                if not out.p_value.is_missing
                else LiftedValue.missing(MissingReason[translate_backend_missing_reason(getattr(out.p_value, "reason", None))])
            )
            return {
                "n": out.n,
                "z_stat": z_lv,
                "p_value": p_lv,
                "det_R": LiftedValue.observed(det_r),
                "bar_increment": BAR_INCREMENT,
            }

    z12, z13 = math.atanh(r12_f), math.atanh(r13_f)
    rm2 = 0.5 * (r12_f * r12_f + r13_f * r13_f)
    denom = 1.0 - rm2
    if denom <= 1e-12:
        miss = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        return {"n": n, "z_stat": miss, "p_value": miss, "det_R": LiftedValue.observed(det_r), "bar_increment": BAR_INCREMENT}
    f_val = min((1.0 - r23_f) / (2.0 * denom), 1.0 / denom)
    h_val = (1.0 - f_val * rm2) / (denom * denom)
    var_est = 2.0 * (1.0 - r23_f) * h_val / float(n - 3)
    if not math.isfinite(var_est) or var_est <= 0.0:
        miss = LiftedValue.missing(MissingReason.ZERO_STANDARD_ERROR)
        return {"n": n, "z_stat": miss, "p_value": miss, "det_R": LiftedValue.observed(det_r), "bar_increment": BAR_INCREMENT}
    z_s = (z12 - z13) / math.sqrt(var_est)
    return {
        "n": n,
        "z_stat": LiftedValue.observed(z_s),
        "p_value": LiftedValue.observed(float(2.0 * stats.norm.sf(abs(z_s)))),
        "det_R": LiftedValue.observed(det_r),
        "bar_increment": BAR_INCREMENT,
    }
