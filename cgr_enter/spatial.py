"""M1 (v6.0.0): Ordered O(n log n) per-section Voronoi with area accounting, QR-stabilized Huber IRLS
with mandatory convergence, low-rank exact & dense-reference CR2 with Bell-McCaffrey df,
restricted wild cluster bootstrap-t, and statistically calibrated donor-level paired inference
(fixes CGR-006..CGR-014, CGR-030, §9-§16, §42-§43).
"""

from __future__ import annotations

import hashlib
import itertools
import math
import warnings
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import t as student_t

from cgr_enter.lifted import BAR_INCREMENT, LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token

DELTA_L1000: float = 2.0


class PairedInferenceMethod(str, Enum):
    PAIRED_T = "paired_t"
    EXACT_SIGN_RANDOMIZATION = "exact_sign_randomization"
    MONTE_CARLO_SIGN_RANDOMIZATION = "monte_carlo_sign_randomization"
    RESTRICTED_WILD_BOOTSTRAP = "restricted_wild_bootstrap"
    CENTERED_RESIDUAL_APPROXIMATION = "centered_residual_approximation"


class FitStatus(str, Enum):
    CONVERGED = "converged"
    NONCONVERGED = "nonconverged"
    RANK_DEFICIENT = "rank_deficient"
    DEGENERATE_SCALE = "degenerate_scale"
    INVALID_INPUT = "invalid_input"
    NUMERICAL_FAILURE = "numerical_failure"


class CR2Status(str, Enum):
    REFERENCE_FORMULATION = "reference_formulation"
    ROBUST_EXTENSION = "robust_extension"
    REGULARIZED = "regularized"
    HIGH_LEVERAGE = "high_leverage"
    UNIDENTIFIABLE = "unidentifiable"
    NOT_EVALUATED = "not_evaluated"


class CR2ComputationMode(str, Enum):
    DENSE_REFERENCE = "dense_reference"
    LOW_RANK_EXACT = "low_rank_exact"
    REGULARIZED_LOW_RANK = "regularized_low_rank"


class SpatialBootstrapMode(str, Enum):
    FULL_REFIT_REFERENCE = "full_refit_reference"
    FIXED_WEIGHT_APPROXIMATION = "fixed_weight_approximation"
    ONE_STEP_APPROXIMATION = "one_step_approximation"


@dataclass(frozen=True)
class SpatialEstimand:
    sampling_unit: str
    inferential_unit: str
    area_weighting: str
    section_weighting: str
    donor_weighting: str
    clipping_policy: str
    robust_loss: str
    target_description: str


@dataclass(frozen=True)
class SpatialObservation:
    observation_id: str
    donor_id: str
    section_id: str
    feature_id: str
    contrast_id: str
    coordinate_x: float
    coordinate_y: float
    measurement: LiftedValue
    source_id: str


@dataclass(frozen=True)
class SpatialFitDiagnostics:
    n_observations: int
    n_sections: int
    n_clusters: int
    n_parameters: int
    rank_design: int
    rank_estimating_equation: int
    condition_number: float
    huber_scale: float
    scale_method: str
    iterations: int
    converged: bool
    score_residual_norm: float
    fraction_downweighted: float
    maximum_leverage: float
    minimum_adjustment_eigenvalue: float
    regularization_applied: bool


@dataclass(frozen=True)
class FeatureInference:
    feature_id: str
    estimate: LiftedValue
    standard_error: LiftedValue
    p_value: LiftedValue
    adjusted_p_value: LiftedValue
    estimator: str
    uncertainty_method: str
    independent_unit: str
    n_independent_units: int
    hypothesis_family_id: str
    status: str


@dataclass(frozen=True)
class BootstrapResult:
    observed_statistic: LiftedValue
    p_value: LiftedValue
    n_requested: int
    n_executed: int
    n_valid: int
    n_degenerate: int
    n_failed: int
    exceedances: int
    minimum_attainable_p: LiftedValue
    monte_carlo_se: LiftedValue
    seed_manifest_id: str
    approximation_status: str


def stable_seed(
    master_seed: int,
    analysis_id: str,
    feature_id: str,
    stream: str = "paired_bootstrap",
) -> int:
    """Deterministic SHA-256 seed invariant to dictionary/feature iteration order (fixes CGR-009)."""
    payload = f"{int(master_seed)}|{analysis_id}|{feature_id}|{stream}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], "big")


def _require_shapely() -> Tuple[Any, Any, Any, Any]:
    try:
        from shapely import voronoi_polygons
        from shapely.geometry import MultiPoint, Point
        from shapely.ops import voronoi_diagram
    except ImportError as exc:
        raise ImportError(
            "Shapely>=2.1 is required for ordered Voronoi tessellation. Install via `pip install cgr-enter[spatial]`."
        ) from exc
    return MultiPoint, Point, voronoi_polygons, voronoi_diagram


@dataclass(frozen=True)
class VoronoiWeightsResult:
    weights: np.ndarray
    raw_areas: np.ndarray
    included_mask: np.ndarray
    n_used: int
    kish_efficiency: LiftedValue
    method: str
    cap_value: LiftedValue
    percolation_by_section: Dict[str, LiftedValue]
    edge_to_interior_weight_ratio: LiftedValue
    n_outside_polygon: int
    n_sections: int
    observed_area_sum: float = 0.0
    domain_area_sum: float = 0.0
    area_relative_error: LiftedValue = field(default_factory=lambda: LiftedValue.missing(MissingReason.NOT_COMPUTED))


def _section_percolation_frac(
    coords: np.ndarray, active_mask: Optional[np.ndarray], k_neighbors: int = 6
) -> LiftedValue:
    """Largest connected component fraction within a SINGLE section."""
    if active_mask is None:
        return LiftedValue.missing(MissingReason.NOT_COMPUTED)
    mask = np.asarray(active_mask, dtype=bool)
    active_idx = np.flatnonzero(mask)
    if len(active_idx) == 0:
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    if len(active_idx) == 1:
        return LiftedValue.observed(1.0)
    sub = coords[active_idx]
    k_eff = min(k_neighbors + 1, len(active_idx))
    tree = cKDTree(sub)
    dists, nbrs = tree.query(sub, k=k_eff)
    nn_dist = float(np.median(dists[:, 1])) if dists.shape[1] > 1 else 0.0
    cutoff = max(1.5 * nn_dist, 1e-12)
    adj: List[List[int]] = [[] for _ in range(len(active_idx))]
    for i in range(len(active_idx)):
        for j_pos in range(1, k_eff):
            if dists[i, j_pos] <= cutoff:
                j = int(nbrs[i, j_pos])
                adj[i].append(j)
                adj[j].append(i)
    visited = np.zeros(len(active_idx), dtype=bool)
    max_comp = 0
    for start in range(len(active_idx)):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        sz = 0
        while stack:
            u = stack.pop()
            sz += 1
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        max_comp = max(max_comp, sz)
    return LiftedValue.observed(max_comp / len(active_idx))


def _single_section_voronoi(
    coords: np.ndarray,
    tissue_polygon: Optional[Any] = None,
    a_max_quantile: float = 0.95,
    strict_polygon: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, float, int, float, float]:
    """O(n log n) ordered Voronoi tessellation for one section using Shapely 2.1+ with area accounting."""
    MultiPoint, Point, voronoi_polygons, _ = _require_shapely()
    n = coords.shape[0]
    if n < 4:
        raise ValueError(f"Section has only {n} spots (<4); cannot compute Voronoi estimand without mixing estimands.")

    tree = cKDTree(coords)
    nn_dists, _ = tree.query(coords, k=2)
    if float(np.min(nn_dists[:, 1])) <= 0.0:
        raise ValueError("Duplicate spatial coordinates detected (min nearest-neighbor distance == 0).")
    med_nn = float(np.median(nn_dists[:, 1]))

    pts_list = [Point(float(x), float(y)) for x, y in coords]
    mp = MultiPoint(pts_list)
    poly = mp.convex_hull.buffer(0.5 * med_nn) if tissue_polygon is None else tissue_polygon
    env = poly.envelope.buffer(2.0 * med_nn)
    domain_area = float(poly.area)

    vp = voronoi_polygons(mp, extend_to=env, ordered=True)
    cells = list(vp.geoms)
    raw_areas = np.full(n, np.nan, dtype=float)
    included = np.zeros(n, dtype=bool)
    n_outside = 0

    for i, (pt, cell) in enumerate(zip(pts_list, cells)):
        if tissue_polygon is not None and not (poly.contains(pt) or poly.touches(pt)):
            n_outside += 1
            if strict_polygon:
                raise ValueError(f"Spot index {i} lies outside supplied tissue_polygon.")
            continue
        clipped_area = float(cell.intersection(poly).area)
        if clipped_area > 0.0:
            raw_areas[i] = clipped_area
            included[i] = True

    if not np.any(included):
        raise ValueError("No valid clipped Voronoi areas computed.")

    obs_area = float(np.sum(raw_areas[included]))
    cap_val = float(np.quantile(raw_areas[included], a_max_quantile))
    capped = np.minimum(raw_areas[included], cap_val)
    weights = np.zeros(n, dtype=float)
    weights[included] = capped / float(np.sum(capped))

    boundary = poly.boundary
    b_dists = np.array([boundary.distance(pt) for pt in pts_list])
    edge_mask = included & (b_dists <= 1.1 * med_nn)
    int_mask = included & (~edge_mask)
    if np.any(edge_mask) and np.any(int_mask):
        e2i = float(np.mean(weights[edge_mask]) / np.mean(weights[int_mask]))
    else:
        e2i = float("nan")
    return weights, raw_areas, included, cap_val, e2i, n_outside, obs_area, domain_area


def clipped_voronoi_weights(
    coords: np.ndarray,
    section_ids: Sequence[Any],
    section_weight_mode: str = "proportional",
    tissue_polygon: Optional[Any] = None,
    tissue_polygons_by_section: Optional[Mapping[Any, Any]] = None,
    a_max_quantile: float = 0.95,
    active_mask: Optional[np.ndarray] = None,
    strict_polygon: bool = True,
) -> VoronoiWeightsResult:
    """Compute per-section ordered tissue-clipped Voronoi weights with area reconstruction accounting."""
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("coords must have shape (N, 2).")
    if not np.all(np.isfinite(pts)):
        raise ValueError("coords contains non-finite values.")
    if section_weight_mode not in ("proportional", "equal"):
        raise ValueError("section_weight_mode must be 'proportional' or 'equal'.")
    if section_ids is None:
        raise ValueError("section_ids is required for clipped_voronoi_weights.")

    sec_arr = np.asarray(section_ids)
    n = pts.shape[0]
    if len(sec_arr) != n:
        raise ValueError("section_ids length must match coords.")

    unique_secs = list(dict.fromkeys(sec_arr.tolist()))
    weights = np.zeros(n, dtype=float)
    raw_areas = np.full(n, np.nan, dtype=float)
    included_all = np.zeros(n, dtype=bool)
    caps: List[float] = []
    e2i_vals: List[float] = []
    perc_by_sec: Dict[str, LiftedValue] = {}
    total_outside = 0
    obs_area_sum = 0.0
    dom_area_sum = 0.0

    for sec in unique_secs:
        idx = np.flatnonzero(sec_arr == sec)
        poly = tissue_polygons_by_section.get(sec) if tissue_polygons_by_section is not None else tissue_polygon
        w_sec, a_sec, inc_sec, cap_sec, e2i_sec, n_out, oa_sec, da_sec = _single_section_voronoi(
            pts[idx], tissue_polygon=poly, a_max_quantile=a_max_quantile, strict_polygon=strict_polygon
        )
        n_inc_sec = int(np.sum(inc_sec))
        sec_scale = float(n_inc_sec) if section_weight_mode == "proportional" else 1.0
        weights[idx] = w_sec * sec_scale
        raw_areas[idx] = a_sec
        included_all[idx] = inc_sec
        obs_area_sum += oa_sec
        dom_area_sum += da_sec
        if math.isfinite(cap_sec):
            caps.append(cap_sec)
        if math.isfinite(e2i_sec):
            e2i_vals.append(e2i_sec)
        total_outside += n_out
        sec_mask = active_mask[idx] if active_mask is not None else None
        perc_by_sec[str(sec)] = _section_percolation_frac(pts[idx], sec_mask)

    w_sum = float(np.sum(weights[included_all]))
    if w_sum > 0.0:
        weights[included_all] /= w_sum

    n_used = int(np.sum(included_all))
    denom = float(n_used * np.sum(weights[included_all] ** 2))
    kish = LiftedValue.observed(1.0 / denom) if denom > 0.0 else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    cap_lv = LiftedValue.observed(float(np.mean(caps))) if caps else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    e2i_lv = LiftedValue.observed(float(np.mean(e2i_vals))) if e2i_vals else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    area_err = (
        LiftedValue.observed(abs(obs_area_sum - dom_area_sum) / dom_area_sum)
        if dom_area_sum > 0.0
        else LiftedValue.missing(MissingReason.INVALID_TISSUE_GEOMETRY)
    )

    return VoronoiWeightsResult(
        weights=weights,
        raw_areas=raw_areas,
        included_mask=included_all,
        n_used=n_used,
        kish_efficiency=kish,
        method="ordered_tissue_clipped_voronoi_per_section",
        cap_value=cap_lv,
        percolation_by_section=perc_by_sec,
        edge_to_interior_weight_ratio=e2i_lv,
        n_outside_polygon=total_outside,
        n_sections=len(unique_secs),
        observed_area_sum=obs_area_sum,
        domain_area_sum=dom_area_sum,
        area_relative_error=area_err,
    )


def morans_i_residuals(
    coords: np.ndarray,
    residuals: np.ndarray,
    section_ids: Optional[Sequence[Any]] = None,
    k_neighbors: int = 6,
    n_perm: int = 199,
    seed: int = 0,
) -> Dict[str, Any]:
    """Within-section kNN Moran's I with conditional permutation p-value; returns bot_MISS on degenerate input."""
    pts = np.asarray(coords, dtype=float)
    r = np.asarray(residuals, dtype=float)
    n = len(r)
    if n < 4 or not np.all(np.isfinite(pts)) or not np.all(np.isfinite(r)):
        return {
            "morans_i": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "p_perm": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
        }
    r_cent = r - float(np.mean(r))
    denom = float(np.sum(r_cent ** 2))
    if denom <= 0.0:
        return {
            "morans_i": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "p_perm": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
        }

    sec_arr = np.zeros(n, dtype=int) if section_ids is None else np.asarray(section_ids)
    rows: List[int] = []
    cols: List[int] = []
    for sec in dict.fromkeys(sec_arr.tolist()):
        idx = np.flatnonzero(sec_arr == sec)
        if len(idx) < 2:
            continue
        k_eff = min(k_neighbors + 1, len(idx))
        tree = cKDTree(pts[idx])
        _, nbrs = tree.query(pts[idx], k=k_eff)
        for local_i, global_i in enumerate(idx):
            for j_pos in range(1, k_eff):
                rows.append(int(global_i))
                cols.append(int(idx[nbrs[local_i, j_pos]]))

    s0 = float(len(rows))
    if s0 == 0.0:
        return {
            "morans_i": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "p_perm": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
        }

    rows_arr = np.asarray(rows, dtype=int)
    cols_arr = np.asarray(cols, dtype=int)

    def _calc(vec: np.ndarray) -> float:
        return float((n / s0) * np.sum(vec[rows_arr] * vec[cols_arr]) / np.sum(vec ** 2))

    obs_i = _calc(r_cent)
    rng = np.random.default_rng(seed)
    ge_count = 0
    for _ in range(n_perm):
        perm = r_cent.copy()
        for sec in dict.fromkeys(sec_arr.tolist()):
            idx = np.flatnonzero(sec_arr == sec)
            perm[idx] = rng.permutation(perm[idx])
        if _calc(perm) >= obs_i:
            ge_count += 1
    return {
        "morans_i": LiftedValue.observed(obs_i),
        "p_perm": LiftedValue.observed((1 + ge_count) / (n_perm + 1)),
    }


def _solve_wls_qr(X: np.ndarray, y: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, int, float]:
    """Numerically stable QR/SVD weighted least squares avoiding normal-equation squaring (§13.3)."""
    sw = np.sqrt(np.maximum(weights, 0.0))
    Xw = X * sw[:, None]
    yw = y * sw
    svals = np.linalg.svd(Xw, compute_uv=False)
    tol = max(Xw.shape) * np.finfo(float).eps * (float(svals[0]) if svals.size else 1.0)
    rank = int(np.sum(svals > tol))
    cond = float(svals[0] / svals[-1]) if (svals.size and svals[-1] > 0.0) else float("inf")
    if rank == X.shape[1]:
        q_mat, r_mat = np.linalg.qr(Xw, mode="reduced")
        try:
            beta = np.linalg.solve(r_mat, q_mat.T @ yw)
            return beta, rank, cond
        except np.linalg.LinAlgError:
            pass
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    return beta, rank, cond


def _lad_init(X: np.ndarray, y: np.ndarray, w: np.ndarray, max_iter: int = 25) -> np.ndarray:
    mad_y = float(np.median(np.abs(y - np.median(y))))
    eps = max(1e-6 * mad_y, 1e-12)
    beta, _, _ = _solve_wls_qr(X, y, w)
    for _ in range(max_iter):
        resid = y - X @ beta
        iw = w / np.maximum(np.abs(resid), eps)
        beta_new, _, _ = _solve_wls_qr(X, y, iw)
        if float(np.max(np.abs(beta_new - beta))) < 1e-7 * max(1.0, float(np.max(np.abs(beta)))):
            beta = beta_new
            break
        beta = beta_new
    return beta


def _weighted_mad(vals: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median absolute deviation (scale-consistent with weighted Huber IRLS)."""
    order = np.argsort(vals)
    v_s = vals[order]
    w_s = weights[order]
    cdf = np.cumsum(w_s) / float(np.sum(w_s))
    med = float(v_s[int(np.searchsorted(cdf, 0.5))])
    abs_dev = np.abs(vals - med)
    ord2 = np.argsort(abs_dev)
    ad_s = abs_dev[ord2]
    w2 = weights[ord2]
    cdf2 = np.cumsum(w2) / float(np.sum(w2))
    return float(1.4826 * ad_s[int(np.searchsorted(cdf2, 0.5))])


def _low_rank_cr2_apply(
    WX_g: np.ndarray,
    B_w_inv: np.ndarray,
    eig_floor: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray, float, float, bool]:
    """Low-rank exact action of A_g = (I - H_gg)^{-1/2} in O(n_g p^2 + p^3) time and O(n_g p) memory (§42.2).

    Since H_gg = WX_g B_w^{-1} WX_g^T has rank <= p, let U_g (n_g x r) be an orthonormal basis
    for the nonzero eigenspace of H_gg with eigenvalues lam_g in [0, 1]. Then:
      A_g v = v + U_g [ diag((1 - lam_g)^{-1/2} - 1) ] U_g^T v.
    Returns (U_g, alpha_g, min_adj_eig, max_leverage, regularized).
    """
    # Factor B_w^{-1} = C C^T via eigendecomposition (p x p)
    eb, vb = np.linalg.eigh(0.5 * (B_w_inv + B_w_inv.T))
    C = vb * np.sqrt(np.maximum(eb, 0.0))[None, :]
    Z_g = WX_g @ C  # n_g x p
    # SVD of Z_g: Z_g = U_g diag(s) V^T => H_gg = Z_g Z_g^T = U_g diag(s^2) U_g^T
    U_g, s_g, _ = np.linalg.svd(Z_g, full_matrices=False)
    h_eigs = np.square(s_g)  # eigenvalues of H_gg (length <= p)
    adj_eigs = 1.0 - h_eigs  # eigenvalues of (I - H_gg) on range(H_gg); orthogonal complement has eigenvalue 1.0
    min_adj = float(np.min(adj_eigs)) if adj_eigs.size else 1.0
    max_lev = float(np.max(h_eigs)) if h_eigs.size else 0.0
    regularized = bool(min_adj < eig_floor)
    clamped = np.maximum(adj_eigs, eig_floor)
    alpha_g = (1.0 / np.sqrt(clamped)) - 1.0
    return U_g, alpha_g, min_adj, max_lev, regularized


def _apply_low_rank_A(U_g: np.ndarray, alpha_g: np.ndarray, vec_or_mat: np.ndarray) -> np.ndarray:
    """Apply A_g = I + U_g diag(alpha_g) U_g^T to vector (n_g,) or matrix (n_g, k)."""
    proj = U_g.T @ vec_or_mat
    if proj.ndim == 1:
        return vec_or_mat + U_g @ (alpha_g * proj)
    return vec_or_mat + U_g @ (alpha_g[:, None] * proj)


def huber_voronoi_regression(
    coords: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    cluster_ids: Optional[Sequence[Any]] = None,
    section_ids: Optional[Sequence[Any]] = None,
    section_weight_mode: str = "proportional",
    use_voronoi_weights: bool = True,
    add_intercept: bool = True,
    allow_unclustered: bool = False,
    tissue_polygon: Optional[Any] = None,
    tissue_polygons_by_section: Optional[Mapping[Any, Any]] = None,
    a_max_quantile: float = 0.95,
    delta_huber: float = 1.345,
    n_wild_boot: int = 0,
    seed: int = 0,
    max_iter: int = 40,
    tol: float = 1e-7,
    *,
    require_convergence: bool = True,
    cr2_mode: CR2ComputationMode = CR2ComputationMode.LOW_RANK_EXACT,
    bootstrap_mode: SpatialBootstrapMode = SpatialBootstrapMode.FIXED_WEIGHT_APPROXIMATION,
) -> Dict[str, Any]:
    """Per-section ordered Voronoi + QR-stabilized Huber IRLS with low-rank/dense CR2 and Bell-McCaffrey df."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float)
    n_total = len(y_arr)

    if use_voronoi_weights:
        if section_ids is None:
            raise ValueError("section_ids is required when use_voronoi_weights=True.")
        vw = clipped_voronoi_weights(
            coords,
            section_ids=section_ids,
            section_weight_mode=section_weight_mode,
            tissue_polygon=tissue_polygon,
            tissue_polygons_by_section=tissue_polygons_by_section,
            a_max_quantile=a_max_quantile,
        )
        inc = vw.included_mask
        w_spatial = vw.weights[inc]
        kish_lv = vw.kish_efficiency
        e2i_lv = vw.edge_to_interior_weight_ratio
        vor_method = vw.method
        n_sections_obs = vw.n_sections
    else:
        inc = np.ones(n_total, dtype=bool)
        w_spatial = np.full(n_total, 1.0 / n_total, dtype=float)
        kish_lv = LiftedValue.observed(1.0)
        e2i_lv = LiftedValue.observed(1.0)
        vor_method = "uniform_unweighted_ablation"
        n_sections_obs = len(dict.fromkeys(np.asarray(section_ids).tolist())) if section_ids is not None else 1

    coords_use = np.asarray(coords, dtype=float)[inc]
    X_use = X_arr[inc]
    y_use = y_arr[inc]
    n = len(y_use)
    X_des = np.column_stack([np.ones(n, dtype=float), X_use]) if add_intercept else X_use.copy()
    p = X_des.shape[1]
    cl_use = np.asarray(cluster_ids)[inc] if cluster_ids is not None else None
    sec_use = np.asarray(section_ids)[inc] if section_ids is not None else None

    beta = _lad_init(X_des, y_use, w_spatial)
    r0 = y_use - X_des @ beta
    sigma_mad = _weighted_mad(r0, w_spatial)
    scale_method = "weighted_mad"
    if sigma_mad <= 0.0:
        std_r0 = float(np.std(r0))
        if std_r0 > 0.0:
            sigma_mad = std_r0
            scale_method = "fallback_std"
        else:
            sigma_mad = 1.0
            scale_method = "degenerate_unit_scale"

    k_thresh = delta_huber * sigma_mad
    converged = False
    n_iter = 0
    rank_design = p
    cond_design = 1.0
    for it in range(1, max_iter + 1):
        n_iter = it
        resid = y_use - X_des @ beta
        abs_r = np.abs(resid)
        h_w = np.where(abs_r <= k_thresh, 1.0, k_thresh / np.maximum(abs_r, 1e-12))
        tot_w = w_spatial * h_w
        beta_new, rank_design, cond_design = _solve_wls_qr(X_des, y_use, tot_w)
        if float(np.max(np.abs(beta_new - beta))) < tol * max(1.0, float(np.max(np.abs(beta)))):
            beta = beta_new
            converged = True
            break
        beta = beta_new

    resid = y_use - X_des @ beta
    psi_prime = (np.abs(resid) <= k_thresh).astype(float)
    psi = np.clip(resid, -k_thresh, k_thresh)
    abs_r = np.abs(resid)
    h_w = np.where(abs_r <= k_thresh, 1.0, k_thresh / np.maximum(abs_r, 1e-12))
    w_eff = w_spatial * h_w
    frac_downweighted = float(np.mean(abs_r > k_thresh))
    score_resid_norm = float(np.linalg.norm(X_des.T @ (w_spatial * psi)))

    bread = X_des.T @ (X_des * (w_spatial * psi_prime)[:, None])
    bread_svals = np.linalg.svd(bread, compute_uv=False)
    rank_ee = int(np.sum(bread_svals > max(bread.shape) * np.finfo(float).eps * (float(bread_svals[0]) if bread_svals.size else 1.0)))
    singular_flag = bool(np.sum(psi_prime) < p or rank_design < p or rank_ee < p or np.linalg.cond(bread) > 1e12)

    if singular_flag:
        fit_status = FitStatus.RANK_DEFICIENT
    elif not converged:
        fit_status = FitStatus.NONCONVERGED
    elif scale_method == "degenerate_unit_scale":
        fit_status = FitStatus.DEGENERATE_SCALE
    else:
        fit_status = FitStatus.CONVERGED

    cr2_low_eig_flag = False
    regularization_applied = False
    min_adj_eig = 1.0
    max_leverage = 0.0
    cr2_status = CR2Status.NOT_EVALUATED
    df_bm: Optional[List[float]] = None
    raw_df_bm: Optional[List[float]] = None
    n_clusters_obs = len(dict.fromkeys(cl_use.tolist())) if cl_use is not None else 0

    if singular_flag:
        se_lifted = [LiftedValue.missing(MissingReason.RANK_DEFICIENT) for _ in range(p)]
        t_lifted = [LiftedValue.missing(MissingReason.RANK_DEFICIENT) for _ in range(p)]
        p_lifted = [LiftedValue.missing(MissingReason.RANK_DEFICIENT) for _ in range(p)]
        inf_unit = "SINGULAR_HESSIAN"
        cr2_status = CR2Status.UNIDENTIFIABLE
    elif require_convergence and not converged:
        se_lifted = [LiftedValue.missing(MissingReason.NONCONVERGED) for _ in range(p)]
        t_lifted = [LiftedValue.missing(MissingReason.NONCONVERGED) for _ in range(p)]
        p_lifted = [LiftedValue.missing(MissingReason.NONCONVERGED) for _ in range(p)]
        inf_unit = "REFUSED_NONCONVERGED"
        cr2_status = CR2Status.NOT_EVALUATED
    elif cl_use is None and not allow_unclustered:
        se_lifted = [LiftedValue.missing(MissingReason.PSEUDOREPLICATION) for _ in range(p)]
        t_lifted = [LiftedValue.missing(MissingReason.PSEUDOREPLICATION) for _ in range(p)]
        p_lifted = [LiftedValue.missing(MissingReason.PSEUDOREPLICATION) for _ in range(p)]
        inf_unit = "REFUSED_UNCLUSTERED"
    else:
        bread_inv = np.linalg.inv(bread)
        if cl_use is None:
            scores = X_des * (w_spatial * psi)[:, None]
            meat = (n / max(n - p, 1)) * (scores.T @ scores)
            cov = bread_inv @ meat @ bread_inv
            raw_df_bm = [float(max(n - p, 1)) for _ in range(p)]
            df_bm = list(raw_df_bm)
            inf_unit = "spot_unclustered_hc1"
        else:
            uniq_cl = list(dict.fromkeys(cl_use.tolist()))
            G = len(uniq_cl)
            if G < 2:
                se_lifted = [LiftedValue.missing(MissingReason.INSUFFICIENT_CLUSTERS) for _ in range(p)]
                t_lifted = [LiftedValue.missing(MissingReason.INSUFFICIENT_CLUSTERS) for _ in range(p)]
                p_lifted = [LiftedValue.missing(MissingReason.INSUFFICIENT_CLUSTERS) for _ in range(p)]
                inf_unit = "SINGLE_CLUSTER_DEGENERATE"
                cr2_status = CR2Status.UNIDENTIFIABLE
            else:
                meat = np.zeros((p, p), dtype=float)
                g_mats: List[np.ndarray] = []
                B_w = X_des.T @ (X_des * w_eff[:, None])
                B_w_inv = np.linalg.inv(B_w)
                cl_indices_pre = [np.flatnonzero(cl_use == cl) for cl in uniq_cl]
                cl_WX_pre = [X_des[idx] * np.sqrt(np.maximum(w_eff[idx], 0.0))[:, None] for idx in cl_indices_pre]

                for idx, WX_g in zip(cl_indices_pre, cl_WX_pre):
                    sw_g = np.sqrt(np.maximum(w_eff[idx], 0.0))
                    wr_g = sw_g * resid[idx]
                    if cr2_mode == CR2ComputationMode.DENSE_REFERENCE:
                        H_gg = WX_g @ B_w_inv @ WX_g.T
                        eigvals, eigvecs = np.linalg.eigh(np.eye(len(idx)) - H_gg)
                        loc_min = float(np.min(eigvals))
                        min_adj_eig = min(min_adj_eig, loc_min)
                        max_leverage = max(max_leverage, 1.0 - loc_min)
                        if loc_min < 0.1:
                            cr2_low_eig_flag = True
                        if loc_min < 1e-4:
                            regularization_applied = True
                        inv_sqrt = (eigvecs * (1.0 / np.sqrt(np.maximum(eigvals, 1e-4)))) @ eigvecs.T
                        u_g = WX_g.T @ (inv_sqrt @ wr_g)
                        g_mats.append(inv_sqrt @ WX_g @ bread_inv)
                    else:
                        U_g, alpha_g, loc_min, loc_lev, reg_g = _low_rank_cr2_apply(WX_g, B_w_inv, eig_floor=1e-4)
                        min_adj_eig = min(min_adj_eig, loc_min)
                        max_leverage = max(max_leverage, loc_lev)
                        if loc_min < 0.1:
                            cr2_low_eig_flag = True
                        if reg_g:
                            regularization_applied = True
                        A_wr = _apply_low_rank_A(U_g, alpha_g, wr_g)
                        u_g = WX_g.T @ A_wr
                        g_mats.append(_apply_low_rank_A(U_g, alpha_g, WX_g @ bread_inv))
                    meat += np.outer(u_g, u_g)

                cov = bread_inv @ meat @ bread_inv
                if regularization_applied:
                    cr2_status = CR2Status.REGULARIZED
                elif cr2_low_eig_flag:
                    cr2_status = CR2Status.HIGH_LEVERAGE
                else:
                    cr2_status = CR2Status.ROBUST_EXTENSION

                raw_df_bm = []
                df_bm = []
                for j in range(p):
                    Q_j = np.vstack([cl_WX_pre[g].T @ g_mats[g][:, j] for g in range(G)])
                    norms_sq = np.array([float(np.sum(g_mats[g][:, j] ** 2)) for g in range(G)])
                    M_j = np.diag(norms_sq) - (Q_j @ B_w_inv @ Q_j.T)
                    M_j = 0.5 * (M_j + M_j.T)
                    tr_m = float(np.trace(M_j))
                    tr_m2 = float(np.sum(M_j * M_j))
                    df_raw = (tr_m * tr_m) / tr_m2 if tr_m2 > 1e-18 else float("nan")
                    raw_df_bm.append(df_raw)
                    df_rep = float(np.clip(df_raw, 1.0, float(G - 1))) if math.isfinite(df_raw) else float(G - 1)
                    df_bm.append(df_rep)
                inf_unit = f"cr2_bell_mccaffrey_G{G}"

        if df_bm is not None:
            se_vals = np.sqrt(np.maximum(np.diag(cov), 0.0))
            se_lifted, t_lifted, p_lifted = [], [], []
            for j in range(p):
                if se_vals[j] <= 0.0 or not math.isfinite(se_vals[j]):
                    se_lifted.append(LiftedValue.missing(MissingReason.ZERO_STANDARD_ERROR))
                    t_lifted.append(LiftedValue.missing(MissingReason.ZERO_STANDARD_ERROR))
                    p_lifted.append(LiftedValue.missing(MissingReason.ZERO_STANDARD_ERROR))
                else:
                    t_stat = float(beta[j] / se_vals[j])
                    pval = float(2.0 * student_t.sf(abs(t_stat), df=df_bm[j]))
                    se_lifted.append(LiftedValue.observed(float(se_vals[j])))
                    t_lifted.append(LiftedValue.observed(t_stat))
                    p_lifted.append(LiftedValue.observed(pval))

    wild_p: Optional[List[LiftedValue]] = None
    if n_wild_boot > 0 and cl_use is not None and df_bm is not None and not singular_flag and (converged or not require_convergence):
        rng = np.random.default_rng(seed)
        uniq_cl = list(dict.fromkeys(cl_use.tolist()))
        G = len(uniq_cl)
        webb_vals = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
        weight_pool = webb_vals if G < 12 else np.array([-1.0, 1.0])
        cl_indices = [np.flatnonzero(cl_use == cl) for cl in uniq_cl]
        sw_all = np.sqrt(np.maximum(w_eff, 0.0))
        B_w = X_des.T @ (X_des * w_eff[:, None])
        B_w_inv = np.linalg.inv(B_w)
        cl_WX = [X_des[idx] * sw_all[idx, None] for idx in cl_indices]
        cl_lr = [_low_rank_cr2_apply(WX_g, B_w_inv, eig_floor=1e-4) for WX_g in cl_WX]
        X_w_proj = B_w_inv @ (X_des * w_eff[:, None]).T

        def _cr2_t_for_col(b_vec: np.ndarray, r_vec: np.ndarray, col_j: int) -> Optional[float]:
            meat_b = np.zeros((p, p), dtype=float)
            for g_i, idx in enumerate(cl_indices):
                wr_g = sw_all[idx] * r_vec[idx]
                U_g, alpha_g = cl_lr[g_i][0], cl_lr[g_i][1]
                u_g = cl_WX[g_i].T @ _apply_low_rank_A(U_g, alpha_g, wr_g)
                meat_b += np.outer(u_g, u_g)
            cov_b = bread_inv @ meat_b @ bread_inv
            var_j = float(cov_b[col_j, col_j])
            if not math.isfinite(var_j) or var_j <= 0.0:
                return None
            return abs(float(b_vec[col_j]) / math.sqrt(var_j))

        wild_p = []
        for j in range(p):
            if t_lifted[j].is_missing:
                wild_p.append(LiftedValue.missing(MissingReason.DEGENERATE_BOOTSTRAP))
                continue
            t_obs = _cr2_t_for_col(beta, resid, j)
            if t_obs is None:
                wild_p.append(LiftedValue.missing(MissingReason.ZERO_STANDARD_ERROR))
                continue
            keep_cols = [c for c in range(p) if c != j]
            if keep_cols:
                Xr = X_des[:, keep_cols]
                br, _, _ = _solve_wls_qr(Xr, y_use, w_eff)
                yhat_r = Xr @ br
                er = y_use - yhat_r
            else:
                yhat_r = np.zeros(n, dtype=float)
                er = y_use.copy()
            valid_t: List[float] = []
            for _ in range(n_wild_boot):
                w_cl = rng.choice(weight_pool, size=G)
                w_vec = np.empty(n, dtype=float)
                for g_i, idx in enumerate(cl_indices):
                    w_vec[idx] = w_cl[g_i]
                y_star = yhat_r + er * w_vec
                if bootstrap_mode == SpatialBootstrapMode.FULL_REFIT_REFERENCE:
                    b_star = _lad_init(X_des, y_star, w_spatial, max_iter=10)
                    for _it in range(15):
                        r_tmp = y_star - X_des @ b_star
                        hw_tmp = np.where(np.abs(r_tmp) <= k_thresh, 1.0, k_thresh / np.maximum(np.abs(r_tmp), 1e-12))
                        b_next, _, _ = _solve_wls_qr(X_des, y_star, w_spatial * hw_tmp)
                        if float(np.max(np.abs(b_next - b_star))) < 1e-6:
                            b_star = b_next
                            break
                        b_star = b_next
                else:
                    b_star = X_w_proj @ y_star
                r_star = y_star - X_des @ b_star
                tb = _cr2_t_for_col(b_star, r_star, j)
                if tb is not None:
                    valid_t.append(tb)
            if not valid_t:
                wild_p.append(LiftedValue.missing(MissingReason.DEGENERATE_BOOTSTRAP))
            else:
                tb_arr = np.asarray(valid_t, dtype=float)
                p_wb = float((1 + int(np.sum(tb_arr >= t_obs))) / (len(valid_t) + 1))
                wild_p.append(LiftedValue.observed(p_wb))

    moran_res = morans_i_residuals(coords_use, resid, section_ids=sec_use, k_neighbors=6, n_perm=199, seed=seed)
    diagnostics = SpatialFitDiagnostics(
        n_observations=n,
        n_sections=n_sections_obs,
        n_clusters=n_clusters_obs,
        n_parameters=p,
        rank_design=rank_design,
        rank_estimating_equation=rank_ee,
        condition_number=cond_design,
        huber_scale=sigma_mad,
        scale_method=scale_method,
        iterations=n_iter,
        converged=converged,
        score_residual_norm=score_resid_norm,
        fraction_downweighted=frac_downweighted,
        maximum_leverage=max_leverage,
        minimum_adjustment_eigenvalue=min_adj_eig,
        regularization_applied=regularization_applied,
    )
    rubric = DocumentaryRubric(
        observed_metric="huber_voronoi_regression",
        basis_id="M1.HV@v6",
        refusal_id="M1.R1@v6",
        separation_token="spatial_area_weighted_association",
    )

    return {
        "theta_hv": beta,
        "se_hv": se_lifted,
        "t_hv": t_lifted,
        "p_hv": p_lifted,
        "p_wild_boot_t": wild_p,
        "df_bm": df_bm,
        "raw_df_bm": raw_df_bm,
        "n_used": n,
        "delta": delta_huber,
        "sigma_mad": sigma_mad,
        "converged": converged,
        "fit_status": fit_status.value,
        "singular_hessian": singular_flag,
        "cr2_low_eig_flag": cr2_low_eig_flag,
        "cr2_status": cr2_status.value,
        "cr2_computation_mode": cr2_mode.value,
        "bootstrap_mode": bootstrap_mode.value,
        "regularization_applied": regularization_applied,
        "n_iter": n_iter,
        "kish_efficiency": kish_lv,
        "edge_to_interior_weight_ratio": e2i_lv,
        "voronoi_method": vor_method,
        "morans_i_resid": moran_res["morans_i"],
        "morans_i_p": moran_res["p_perm"],
        "inference_unit": inf_unit,
        "residuals": resid,
        "diagnostics": diagnostics,
        "rubric": rubric.to_dict(),
    }


def huber_l1000_reversal(
    z_drug_by_gene: Mapping[str, Any],
    disease_signs_by_gene: Mapping[str, float],
    delta: float = DELTA_L1000,
    background_z: Optional[Sequence[float]] = None,
    compound_null_profiles: Optional[Sequence[Mapping[str, Any]]] = None,
    min_coverage: float = 0.50,
    min_n_obs: int = 5,
    n_perm: int = 2000,
    seed: int = 0,
    estimand: str = "sign_collapsed",
) -> Dict[str, Any]:
    """Gene-ID-aligned Huber L1000 reversal (negative = reversal, delta=2.0)."""
    if estimand not in ("sign_collapsed", "enter_core_adr003"):
        raise ValueError(f"Unsupported estimand {estimand!r}; expected 'sign_collapsed' or 'enter_core_adr003'.")
    if estimand == "enter_core_adr003":
        from cgr_enter._compat import ENTER_CORE_WIRED

        if not ENTER_CORE_WIRED:
            clean_s = {
                g: float(v)
                for g, v in disease_signs_by_gene.items()
                if v is not None and not isinstance(v, bool) and math.isfinite(float(v)) and float(v) != 0.0
            }
            clean_d = {}
            for g, v in z_drug_by_gene.items():
                lv = LiftedValue.coerce(v)
                if not lv.is_missing and lv.value is not None:
                    clean_d[g] = float(lv.value)
            shared_g = sorted(set(clean_s.keys()) & set(clean_d.keys()))
            n_al = len(shared_g)
            cov_r = (n_al / len(clean_s)) if clean_s else 0.0
            if n_al < min_n_obs or cov_r < min_coverage:
                return {
                    "score_hv": LiftedValue.missing(MissingReason.LOW_COVERAGE),
                    "p_perm": LiftedValue.missing(MissingReason.LOW_COVERAGE),
                    "null_type": "NONE",
                    "coverage": LiftedValue.observed(cov_r),
                    "n_obs": n_al,
                    "n_eligible": len(clean_s),
                    "delta": delta,
                    "estimand": "enter_core_adr003",
                    "sign_convention": "NEGATIVE_IS_REVERSAL",
                    "enter_core_result": None,
                }
            xs = np.clip(np.array([clean_s[g] for g in shared_g], dtype=float), -delta, delta)
            ys = np.clip(np.array([clean_d[g] for g in shared_g], dtype=float), -delta, delta)
            return {
                "score_hv": LiftedValue.observed(float(np.mean(xs * ys))),
                "p_perm": LiftedValue.missing(MissingReason.LOW_COVERAGE),
                "null_type": "STANDALONE_ADR003",
                "coverage": LiftedValue.observed(cov_r),
                "n_obs": n_al,
                "n_eligible": len(clean_s),
                "delta": delta,
                "estimand": "enter_core_adr003",
                "sign_convention": "NEGATIVE_IS_REVERSAL",
                "enter_core_result": None,
            }
        from enter_core.perturbation import score_l1000_reversal as _ec_l1000

        clean_sig: Dict[str, float] = {}
        for g, v in disease_signs_by_gene.items():
            if v is not None and not isinstance(v, bool):
                fv = float(v)
                if math.isfinite(fv) and fv != 0.0:
                    clean_sig[g] = fv
        clean_drug: Dict[str, float] = {}
        for g, v in z_drug_by_gene.items():
            lv = LiftedValue.coerce(v)
            if not lv.is_missing and lv.value is not None:
                clean_drug[g] = float(lv.value)
        bg_list = None
        if compound_null_profiles is not None:
            bg_list = []
            for prof in compound_null_profiles:
                p_clean: Dict[str, float] = {}
                for g, v in prof.items():
                    lv = LiftedValue.coerce(v)
                    if not lv.is_missing and lv.value is not None:
                        p_clean[g] = float(lv.value)
                bg_list.append(p_clean)
        ec_res = _ec_l1000(
            clean_sig,
            clean_drug,
            background_compounds=bg_list,
            delta=delta,
            min_n_obs=min_n_obs,
            min_coverage=min_coverage,
            rng=np.random.default_rng(seed),
            n_gene_perm=n_perm,
        )
        ec_out = ec_res.value
        score_lv = (
            LiftedValue.missing(MissingReason.LOW_COVERAGE)
            if ec_out.score.is_missing
            else LiftedValue.observed(ec_out.score.unwrap())
        )
        p_lv = (
            LiftedValue.observed(ec_out.p_compound_null.p)
            if ec_out.p_compound_null is not None
            else (
                LiftedValue.observed(ec_out.p_gene_vif_null.p)
                if ec_out.p_gene_vif_null is not None
                else LiftedValue.missing(MissingReason.LOW_COVERAGE)
            )
        )
        return {
            "score_hv": score_lv,
            "p_perm": p_lv,
            "null_type": "COMPOUND_NULL" if ec_out.p_compound_null is not None else "GENE_VIF_NULL",
            "coverage": LiftedValue.observed(ec_out.coverage),
            "n_obs": ec_out.n_aligned,
            "n_eligible": ec_out.n_signature,
            "delta": ec_out.delta,
            "estimand": "enter_core_adr003",
            "sign_convention": ec_out.sign_convention.value,
            "enter_core_result": ec_res,
        }

    n_eligible = 0
    n_unsigned_excluded = 0
    n_sign_missing = 0
    n_missing = 0
    obs_signed: List[float] = []
    obs_signs: List[float] = []
    obs_genes: List[str] = []

    for gene, raw_sgn in disease_signs_by_gene.items():
        if raw_sgn is None or isinstance(raw_sgn, bool):
            n_sign_missing += 1
            continue
        try:
            sgn = float(raw_sgn)
        except (TypeError, ValueError):
            n_sign_missing += 1
            continue
        if not math.isfinite(sgn):
            n_sign_missing += 1
            continue
        if sgn == 0.0:
            n_unsigned_excluded += 1
            continue
        n_eligible += 1
        s_unit = 1.0 if sgn > 0.0 else -1.0
        z_lv = LiftedValue.coerce(z_drug_by_gene.get(gene))
        if z_lv.is_missing:
            n_missing += 1
            continue
        assert z_lv.value is not None
        obs_signed.append(float(np.clip(s_unit * z_lv.value, -delta, delta)))
        obs_signs.append(s_unit)
        obs_genes.append(gene)

    n_obs = len(obs_signed)
    if n_eligible == 0:
        return {
            "score_hv": LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            "p_perm": LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            "null_type": "NONE",
            "coverage": LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            "n_obs": 0,
            "n_eligible": 0,
            "n_unsigned_excluded": n_unsigned_excluded,
            "n_sign_missing": n_sign_missing,
            "n_missing": n_missing,
            "delta": delta,
            "sign_convention": "negative_is_reversal_one_sided",
        }

    cov = n_obs / n_eligible
    cov_lv = LiftedValue.observed(cov)
    if n_obs < min_n_obs or cov < min_coverage:
        reason = MissingReason.LOW_COVERAGE if n_obs > 0 else MissingReason.MISSING_INSTRUMENT
        return {
            "score_hv": LiftedValue.missing(reason),
            "p_perm": LiftedValue.missing(reason),
            "null_type": "NONE",
            "coverage": cov_lv,
            "n_obs": n_obs,
            "n_eligible": n_eligible,
            "n_unsigned_excluded": n_unsigned_excluded,
            "n_sign_missing": n_sign_missing,
            "n_missing": n_missing,
            "delta": delta,
            "sign_convention": "negative_is_reversal_one_sided",
        }

    score_val = float(np.mean(obs_signed))
    score_lv = LiftedValue.observed(score_val)

    if compound_null_profiles is not None and len(compound_null_profiles) > 0:
        comp_scores = []
        for prof in compound_null_profiles:
            vals = []
            for g, s_unit in zip(obs_genes, obs_signs):
                lv = LiftedValue.coerce(prof.get(g))
                if not lv.is_missing:
                    assert lv.value is not None
                    vals.append(float(np.clip(s_unit * lv.value, -delta, delta)))
            if len(vals) >= min_n_obs:
                comp_scores.append(float(np.mean(vals)))
        if comp_scores:
            arr = np.asarray(comp_scores, dtype=float)
            p_perm_lv = LiftedValue.observed(float((1 + np.sum(arr <= score_val)) / (len(arr) + 1)))
            null_type = "compound_library_empirical"
        else:
            p_perm_lv = LiftedValue.missing(MissingReason.LOW_COVERAGE)
            null_type = "compound_library_insufficient"
    elif background_z is not None:
        bg = np.asarray(background_z, dtype=float)
        bg = bg[np.isfinite(bg)]
        if len(bg) < n_obs:
            p_perm_lv = LiftedValue.missing(MissingReason.LOW_COVERAGE)
            null_type = "gene_background_insufficient"
        else:
            rng = np.random.default_rng(seed)
            signs_arr = np.asarray(obs_signs, dtype=float)
            null_scores = np.empty(n_perm, dtype=float)
            for b in range(n_perm):
                draw = rng.choice(bg, size=n_obs, replace=False)
                null_scores[b] = float(np.mean(np.clip(draw * signs_arr, -delta, delta)))
            p_perm_lv = LiftedValue.observed(float((1 + np.sum(null_scores <= score_val)) / (n_perm + 1)))
            null_type = "gene_background_without_replacement"
    else:
        p_perm_lv = LiftedValue.missing(MissingReason.MISSING_INSTRUMENT)
        null_type = "NONE"

    return {
        "score_hv": score_lv,
        "p_perm": p_perm_lv,
        "null_type": null_type,
        "coverage": cov_lv,
        "n_obs": n_obs,
        "n_eligible": n_eligible,
        "n_unsigned_excluded": n_unsigned_excluded,
        "n_sign_missing": n_sign_missing,
        "n_missing": n_missing,
        "delta": delta,
        "sign_convention": "negative_is_reversal_one_sided",
    }


def wild_cluster_bootstrap_paired(
    diffs: Sequence[float] | np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 86052,
    method: PairedInferenceMethod = PairedInferenceMethod.MONTE_CARLO_SIGN_RANDOMIZATION,
    donor_ids: Optional[Sequence[str]] = None,
    sign_matrix: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Donor-level paired contrast inference with zero artificial SE floors (fixes CGR-006..CGR-010, CGR-030).

    - Removes `max(se_obs, 1e-12)`: zero variance preserves descriptive `mean_diff` but returns
      `t_stat = LiftedValue.missing(ZERO_STANDARD_ERROR)` and `p_boot = LiftedValue.missing(ZERO_STANDARD_ERROR)`.
    - Distinguishes exact sign randomization, Monte Carlo sign randomization, restricted wild bootstrap,
      centered residual approximation, and paired t-test.
    - Full floating-point precision (no internal rounding).
    """
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError(f"n_boot must be a positive integer, got {n_boot!r}.")
    d_raw = np.asarray(diffs, dtype=float)
    n_input = int(d_raw.size)

    if donor_ids is not None:
        if len(donor_ids) != n_input:
            raise ValueError("donor_ids length must match diffs length.")
        if any(did is None or not str(did).strip() for did in donor_ids):
            raise ValueError("Missing or empty donor_id detected.")
        if len(set(str(x) for x in donor_ids)) != n_input:
            raise ValueError("Duplicate donor_ids detected in paired contrast input.")

    fin_mask = np.isfinite(d_raw)
    d = d_raw[fin_mask]
    n = int(d.size)
    n_missing = n_input - n

    if n < 3:
        miss = LiftedValue.missing(MissingReason.INSUFFICIENT_CLUSTERS)
        return {
            "n_donors": n,
            "n_input_pairs": n_input,
            "n_missing_pairs": n_missing,
            "mean_diff": miss,
            "standard_error": miss,
            "t_stat": miss,
            "p_boot": miss,
            "uncertainty_status": "INSUFFICIENT_CLUSTERS",
            "bootstrap_method": method.value,
            "minimum_attainable_p": LiftedValue.missing(MissingReason.INSUFFICIENT_CLUSTERS),
            "n_requested_draws": n_boot,
            "n_valid_draws": 0,
            "n_degenerate_draws": 0,
            "monte_carlo_se": LiftedValue.missing(MissingReason.INSUFFICIENT_CLUSTERS),
            "lodo_sign_reversal": None,
            "bar_increment": BAR_INCREMENT,
        }

    mean_obs = float(np.mean(d))
    se_obs = float(np.std(d, ddof=1) / math.sqrt(n))
    min_p_exact = float(2.0 / (2 ** n)) if n <= 50 else 0.0

    # Leave-one-donor-out sensitivity
    lodo_means = [(float(np.sum(d)) - float(d[i])) / float(n - 1) for i in range(n)]
    lodo_max_delta = float(max(abs(m - mean_obs) for m in lodo_means))
    lodo_sign_rev = bool(any(m * mean_obs < 0.0 for m in lodo_means)) if mean_obs != 0.0 else False

    # CGR-006: Never replace zero SE with 1e-12!
    if not math.isfinite(se_obs) or se_obs <= 0.0:
        deg = LiftedValue.missing(MissingReason.ZERO_STANDARD_ERROR)
        return {
            "n_donors": n,
            "n_input_pairs": n_input,
            "n_missing_pairs": n_missing,
            "mean_diff": LiftedValue.observed(mean_obs),
            "standard_error": deg,
            "t_stat": deg,
            "p_boot": deg,
            "uncertainty_status": "DEGENERATE",
            "bootstrap_method": method.value,
            "minimum_attainable_p": LiftedValue.observed(min_p_exact),
            "n_requested_draws": n_boot,
            "n_valid_draws": 0,
            "n_degenerate_draws": n_boot,
            "monte_carlo_se": deg,
            "lodo_max_delta": lodo_max_delta,
            "lodo_sign_reversal": lodo_sign_rev,
            "bar_increment": BAR_INCREMENT,
        }

    t_obs = mean_obs / se_obs

    if method == PairedInferenceMethod.PAIRED_T:
        p_val = float(2.0 * student_t.sf(abs(t_obs), df=n - 1))
        return {
            "n_donors": n,
            "n_input_pairs": n_input,
            "n_missing_pairs": n_missing,
            "mean_diff": LiftedValue.observed(mean_obs),
            "standard_error": LiftedValue.observed(se_obs),
            "t_stat": LiftedValue.observed(t_obs),
            "p_boot": LiftedValue.observed(p_val),
            "uncertainty_status": "OBSERVED",
            "bootstrap_method": method.value,
            "minimum_attainable_p": LiftedValue.observed(0.0),
            "n_requested_draws": 0,
            "n_valid_draws": 0,
            "n_degenerate_draws": 0,
            "monte_carlo_se": LiftedValue.observed(0.0),
            "lodo_max_delta": lodo_max_delta,
            "lodo_sign_reversal": lodo_sign_rev,
            "bar_increment": BAR_INCREMENT,
        }

    if method == PairedInferenceMethod.EXACT_SIGN_RANDOMIZATION:
        if n > 16:
            raise ValueError(f"EXACT_SIGN_RANDOMIZATION supports n <= 16 (2^n combinations), got n={n}.")
        # Enumerate all 2^n sign assignments on raw paired differences under H0: symmetric around 0
        all_signs = np.array(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=float)
        boot_mat = all_signs * d[None, :]
        b_means = np.mean(boot_mat, axis=1)
        b_ses = np.std(boot_mat, axis=1, ddof=1) / math.sqrt(n)
        valid_mask = np.isfinite(b_ses) & (b_ses > 0.0)
        n_valid = int(np.sum(valid_mask))
        n_deg = int(all_signs.shape[0] - n_valid)
        if n_valid == 0:
            deg = LiftedValue.missing(MissingReason.DEGENERATE_BOOTSTRAP)
            return {
                "n_donors": n,
                "n_input_pairs": n_input,
                "n_missing_pairs": n_missing,
                "mean_diff": LiftedValue.observed(mean_obs),
                "standard_error": LiftedValue.observed(se_obs),
                "t_stat": LiftedValue.observed(t_obs),
                "p_boot": deg,
                "uncertainty_status": "DEGENERATE_BOOTSTRAP",
                "bootstrap_method": method.value,
                "minimum_attainable_p": LiftedValue.observed(min_p_exact),
                "n_requested_draws": int(all_signs.shape[0]),
                "n_valid_draws": 0,
                "n_degenerate_draws": n_deg,
                "monte_carlo_se": LiftedValue.observed(0.0),
                "lodo_max_delta": lodo_max_delta,
                "lodo_sign_reversal": lodo_sign_rev,
                "bar_increment": BAR_INCREMENT,
            }
        t_boot = np.abs(b_means[valid_mask] / b_ses[valid_mask])
        p_exact = float(np.sum(t_boot >= abs(t_obs) - 1e-12) / float(n_valid))
        return {
            "n_donors": n,
            "n_input_pairs": n_input,
            "n_missing_pairs": n_missing,
            "mean_diff": LiftedValue.observed(mean_obs),
            "standard_error": LiftedValue.observed(se_obs),
            "t_stat": LiftedValue.observed(t_obs),
            "p_boot": LiftedValue.observed(p_exact),
            "uncertainty_status": "EXACT_ENUMERATION",
            "bootstrap_method": method.value,
            "minimum_attainable_p": LiftedValue.observed(min_p_exact),
            "n_requested_draws": int(all_signs.shape[0]),
            "n_valid_draws": n_valid,
            "n_degenerate_draws": n_deg,
            "monte_carlo_se": LiftedValue.observed(0.0),
            "lodo_max_delta": lodo_max_delta,
            "lodo_sign_reversal": lodo_sign_rev,
            "bar_increment": BAR_INCREMENT,
        }

    # Monte Carlo methods: bounded-memory batching
    base_vec = (d - mean_obs) if method == PairedInferenceMethod.CENTERED_RESIDUAL_APPROXIMATION else d
    rng = np.random.default_rng(seed)
    batch_size = min(n_boot, 4096)
    exceedances = 0
    n_valid = 0
    n_deg = 0
    processed = 0
    while processed < n_boot:
        cur = min(batch_size, n_boot - processed)
        if sign_matrix is not None:
            signs = sign_matrix[processed : processed + cur, :n]
        else:
            signs = rng.choice(np.array([-1.0, 1.0]), size=(cur, n))
        boot_mat = signs * base_vec[None, :]
        b_means = np.mean(boot_mat, axis=1)
        b_ses = np.std(boot_mat, axis=1, ddof=1) / math.sqrt(n)
        valid_mask = np.isfinite(b_ses) & (b_ses > 0.0)
        cur_valid = int(np.sum(valid_mask))
        n_valid += cur_valid
        n_deg += cur - cur_valid
        if cur_valid > 0:
            t_boot = np.abs(b_means[valid_mask] / b_ses[valid_mask])
            exceedances += int(np.sum(t_boot >= abs(t_obs) - 1e-12))
        processed += cur

    if n_valid == 0:
        deg = LiftedValue.missing(MissingReason.DEGENERATE_BOOTSTRAP)
        return {
            "n_donors": n,
            "n_input_pairs": n_input,
            "n_missing_pairs": n_missing,
            "mean_diff": LiftedValue.observed(mean_obs),
            "standard_error": LiftedValue.observed(se_obs),
            "t_stat": LiftedValue.observed(t_obs),
            "p_boot": deg,
            "uncertainty_status": "DEGENERATE_BOOTSTRAP",
            "bootstrap_method": method.value,
            "minimum_attainable_p": LiftedValue.observed(min_p_exact),
            "n_requested_draws": n_boot,
            "n_valid_draws": 0,
            "n_degenerate_draws": n_deg,
            "monte_carlo_se": deg,
            "lodo_max_delta": lodo_max_delta,
            "lodo_sign_reversal": lodo_sign_rev,
            "bar_increment": BAR_INCREMENT,
        }

    p_boot = float((1 + exceedances) / (n_valid + 1))
    mc_se = math.sqrt(p_boot * (1.0 - p_boot) / float(n_valid))
    return {
        "n_donors": n,
        "n_input_pairs": n_input,
        "n_missing_pairs": n_missing,
        "mean_diff": LiftedValue.observed(mean_obs),
        "standard_error": LiftedValue.observed(se_obs),
        "t_stat": LiftedValue.observed(t_obs),
        "p_boot": LiftedValue.observed(p_boot),
        "uncertainty_status": "OBSERVED",
        "bootstrap_method": method.value,
        "minimum_attainable_p": LiftedValue.observed(max(min_p_exact, 1.0 / (n_valid + 1))),
        "n_requested_draws": n_boot,
        "n_valid_draws": n_valid,
        "n_degenerate_draws": n_deg,
        "monte_carlo_se": LiftedValue.observed(mc_se),
        "lodo_max_delta": lodo_max_delta,
        "lodo_sign_reversal": lodo_sign_rev,
        "bar_increment": BAR_INCREMENT,
    }


def paired_donor_bootstrap_fdr(
    feature_diffs: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 1000,
    seed: int = 86052,
    analysis_id: str = "paired_donor_contrast",
    method: PairedInferenceMethod = PairedInferenceMethod.MONTE_CARLO_SIGN_RANDOMIZATION,
    stream_policy: str = "INDEPENDENT_FEATURE_STREAMS",
    n_prespecified: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Run order-invariant paired donor bootstrap across features with prespecified BH-FDR (fixes CGR-008, CGR-009)."""
    if stream_policy not in ("INDEPENDENT_FEATURE_STREAMS", "SYNCHRONIZED_DONOR_STREAMS"):
        raise ValueError(f"Unsupported stream_policy: {stream_policy!r}")

    shared_signs: Optional[np.ndarray] = None
    if stream_policy == "SYNCHRONIZED_DONOR_STREAMS" and feature_diffs:
        max_n = max(len(v) for v in feature_diffs.values())
        if max_n > 0:
            sync_rng = np.random.default_rng(stable_seed(seed, analysis_id, "__SYNC__", "donor_signs"))
            shared_signs = sync_rng.choice(np.array([-1.0, 1.0]), size=(n_boot, max_n))

    rows: List[Dict[str, Any]] = []
    for feat, vals in feature_diffs.items():
        feat_str = str(feat)
        f_seed = stable_seed(seed, analysis_id, feat_str, "paired_bootstrap")
        res = wild_cluster_bootstrap_paired(
            vals,
            n_boot=n_boot,
            seed=f_seed,
            method=method,
            sign_matrix=shared_signs,
        )
        res["feature"] = feat_str
        res["uncertainty_method"] = f"paired_donor_{method.value}"
        res["stream_policy"] = stream_policy
        res["feature_seed"] = f_seed
        rows.append(res)

    valid_idx = [i for i, r in enumerate(rows) if not r["p_boot"].is_missing]
    m_obs = len(valid_idx)
    denom_m = int(n_prespecified) if (n_prespecified is not None and n_prespecified >= m_obs) else m_obs
    if m_obs > 0 and denom_m > 0:
        pvals = np.array([float(rows[i]["p_boot"].value) for i in valid_idx], dtype=float)
        order = np.argsort(pvals)
        qvals = np.empty(m_obs, dtype=float)
        running = 1.0
        for rank_rev in range(m_obs - 1, -1, -1):
            orig = int(order[rank_rev])
            q_i = min(running, float(pvals[orig]) * float(denom_m) / float(rank_rev + 1))
            running = q_i
            qvals[orig] = min(1.0, q_i)
        for k, row_i in enumerate(valid_idx):
            q_lv = LiftedValue.observed(float(qvals[k]))
            rows[row_i]["fdr_bh"] = q_lv
            rows[row_i]["fdr_cr2"] = q_lv  # compatibility key; uncertainty_method explicitly records paired bootstrap
            rows[row_i]["correction_denominator"] = denom_m
    for r in rows:
        if "fdr_bh" not in r:
            miss = LiftedValue.missing(MissingReason.NOT_EVALUATED)
            r["fdr_bh"] = miss
            r["fdr_cr2"] = miss
            r["correction_denominator"] = denom_m
    return rows


def donor_clustered_spatial_cr2_fdr(
    feature_diffs: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 1000,
    seed: int = 86052,
) -> List[Dict[str, Any]]:
    """Deprecated alias for `paired_donor_bootstrap_fdr` (fixes CGR-008 CR2 terminology mismatch)."""
    warnings.warn(
        "donor_clustered_spatial_cr2_fdr() runs paired donor bootstrap (not CR2); "
        "use paired_donor_bootstrap_fdr() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return paired_donor_bootstrap_fdr(feature_diffs, n_boot=n_boot, seed=seed)


def pivot_visium_spatiallibd_donor_contrast(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Pivot long-format spatialLIBD records into donor-level superficial - deep contrast (narrow ImportError delegation)."""
    try:
        from enter_core.spatial.visium_io import pivot_spatiallibd_long_to_donor_contrast as _core_piv
    except ImportError:
        _core_piv = None

    if _core_piv is not None:
        out = _core_piv(rows)
        return {
            "donors": list(out.donors),
            "delta_lam": out.delta_lam,
            "superficial_mean": out.superficial_mean,
            "deep_mean": out.deep_mean,
            "n_donors": out.n_donors,
            "n_rows_used": out.n_rows_used,
        }

    from collections import defaultdict

    sup_set = {"LAYER1", "LAYER2", "LAYER3", "L1", "L2", "L3", "L2/3"}
    deep_set = {"LAYER4", "LAYER5", "LAYER6", "L4", "L5", "L6", "L5/6"}
    sup_d: dict[str, list[float]] = defaultdict(list)
    deep_d: dict[str, list[float]] = defaultdict(list)
    used = 0
    for row in rows:
        donor = next((str(row[k]).strip() for k in ("BrNum", "donor_id", "donor", "sample_id") if k in row and row[k]), "")
        layer = next(
            (str(row[k]).strip().upper().replace(" ", "") for k in ("spatialLIBD", "layer", "layer_guess") if k in row and row[k]),
            "",
        )
        score = float("nan")
        for sk in ("score", "value", "expr", "z_score", "delta_lam"):
            if sk in row and row[sk] is not None:
                try:
                    score = float(row[sk])
                    break
                except (TypeError, ValueError):
                    pass
        if donor and math.isfinite(score):
            if layer in sup_set:
                sup_d[donor].append(score)
                used += 1
            elif layer in deep_set:
                deep_d[donor].append(score)
                used += 1
    donors = sorted(set(sup_d.keys()) & set(deep_d.keys()))
    sup_m = np.array([float(np.mean(sup_d[d])) for d in donors], dtype=float)
    deep_m = np.array([float(np.mean(deep_d[d])) for d in donors], dtype=float)
    return {
        "donors": donors,
        "delta_lam": sup_m - deep_m,
        "superficial_mean": sup_m,
        "deep_mean": deep_m,
        "n_donors": len(donors),
        "n_rows_used": used,
    }
