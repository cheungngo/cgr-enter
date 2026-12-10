"""M1: Tissue-clipped per-section Voronoi weighting, CR2/t_(G-1) Huber IRLS, Moran's I, and aligned L1000 reversal.

Shapely is imported lazily so governance-only installs (`pip install cgr-enter`) work without Shapely.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import norm, t as student_t

from cgr_enter.lifted import LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token

DELTA_L1000: float = 2.0


def _require_shapely() -> Tuple[Any, Any, Any]:
    try:
        from shapely.geometry import MultiPoint, Point
        from shapely.ops import voronoi_diagram
    except ImportError as exc:
        raise ImportError(
            "Shapely is required for Voronoi tessellation. Install via `pip install cgr-enter[spatial]`."
        ) from exc
    return MultiPoint, Point, voronoi_diagram


@dataclass(frozen=True)
class VoronoiWeightsResult:
    weights: np.ndarray
    raw_areas: np.ndarray
    kish_efficiency: LiftedValue
    method: str
    cap_value: LiftedValue
    percolation_largest_cluster_frac: LiftedValue
    edge_to_interior_weight_ratio: LiftedValue
    n_outside_polygon: int
    n_sections: int


def _voronoi_percolation_largest_cluster(
    coords: np.ndarray, active_mask: Optional[np.ndarray], k_neighbors: int = 6
) -> LiftedValue:
    """Largest connected component fraction among active spots (returns bot_MISS if uncomputed)."""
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
    # Connect spots within 1.5x median nearest-neighbor distance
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
) -> Tuple[np.ndarray, np.ndarray, float, float, int]:
    """Compute clipped Voronoi weights for one tissue section."""
    MultiPoint, Point, voronoi_diagram = _require_shapely()
    n = coords.shape[0]
    if n < 4:
        w = np.full(n, 1.0 / n, dtype=float)
        return w, np.full(n, np.nan), float("nan"), float("nan"), 0

    tree = cKDTree(coords)
    nn_dists, _ = tree.query(coords, k=2)
    med_nn = float(np.median(nn_dists[:, 1]))
    if med_nn <= 0.0 or not math.isfinite(med_nn):
        raise ValueError("Degenerate spatial coordinates (duplicate points or zero spacing).")

    mp = MultiPoint([Point(float(x), float(y)) for x, y in coords])
    if tissue_polygon is None:
        poly = mp.convex_hull.buffer(0.5 * med_nn)
    else:
        poly = tissue_polygon

    env = poly.envelope.buffer(2.0 * med_nn)
    diagram = voronoi_diagram(mp, envelope=env)
    cells = list(diagram.geoms)
    raw_areas = np.full(n, np.nan, dtype=float)
    n_outside = 0

    for i in range(n):
        pt = Point(float(coords[i, 0]), float(coords[i, 1]))
        if not poly.contains(pt) and not poly.touches(pt):
            n_outside += 1
            if strict_polygon and tissue_polygon is not None:
                raise ValueError(
                    f"Spot index {i} falls outside supplied tissue_polygon (set strict_polygon=False to flag)."
                )
            continue
        for cell in cells:
            if cell.contains(pt) or cell.touches(pt):
                clipped = cell.intersection(poly)
                raw_areas[i] = float(clipped.area)
                break

    valid = np.isfinite(raw_areas) & (raw_areas > 0.0)
    if not np.any(valid):
        raise ValueError("No valid clipped Voronoi areas could be computed.")
    cap_val = float(np.quantile(raw_areas[valid], a_max_quantile))
    capped = np.where(valid, np.minimum(raw_areas, cap_val), np.nan)
    # Spots outside polygon get NaN -> zero weight only when strict_polygon=False, flagged via n_outside
    valid_sum = float(np.nansum(capped))
    weights = np.where(valid, capped / valid_sum, 0.0)

    # Edge-to-interior weight ratio diagnostic (outer 15% convex-hull proximity vs interior)
    boundary = poly.boundary
    b_dists = np.array([boundary.distance(Point(float(x), float(y))) for x, y in coords])
    edge_mask = b_dists <= 1.1 * med_nn
    int_mask = valid & (~edge_mask)
    if np.any(edge_mask & valid) and np.any(int_mask):
        e2i = float(np.mean(weights[edge_mask & valid]) / np.mean(weights[int_mask]))
    else:
        e2i = float("nan")
    return weights, raw_areas, cap_val, e2i, n_outside


def clipped_voronoi_weights(
    coords: np.ndarray,
    section_ids: Optional[Sequence[Any]] = None,
    section_weight_mode: str = "proportional",
    tissue_polygon: Optional[Any] = None,
    tissue_polygons_by_section: Optional[Mapping[Any, Any]] = None,
    a_max_quantile: float = 0.95,
    active_mask: Optional[np.ndarray] = None,
    strict_polygon: bool = True,
) -> VoronoiWeightsResult:
    """Compute tissue-clipped Voronoi area weights, tessellating each section independently (fixes S1).

    Note: Area weighting shifts the estimand from a spot average to a tissue-area average.
    """
    pts = np.asarray(coords, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("coords must have shape (N, 2).")
    if not np.all(np.isfinite(pts)):
        raise ValueError("coords contains non-finite values; refusing silent fallback.")
    if section_weight_mode not in ("proportional", "equal"):
        raise ValueError("section_weight_mode must be 'proportional' or 'equal'.")

    n = pts.shape[0]
    if section_ids is None:
        sec_arr = np.zeros(n, dtype=int)
    else:
        sec_arr = np.asarray(section_ids)
        if len(sec_arr) != n:
            raise ValueError("section_ids length must match coords.")

    unique_secs = list(dict.fromkeys(sec_arr.tolist()))
    weights = np.zeros(n, dtype=float)
    raw_areas = np.full(n, np.nan, dtype=float)
    caps: List[float] = []
    e2i_vals: List[float] = []
    total_outside = 0

    for sec in unique_secs:
        idx = np.flatnonzero(sec_arr == sec)
        poly = (
            tissue_polygons_by_section.get(sec)
            if tissue_polygons_by_section is not None
            else tissue_polygon
        )
        w_sec, a_sec, cap_sec, e2i_sec, n_out = _single_section_voronoi(
            pts[idx], tissue_polygon=poly, a_max_quantile=a_max_quantile, strict_polygon=strict_polygon
        )
        sec_scale = (len(idx) / n) if section_weight_mode == "proportional" else (1.0 / len(unique_secs))
        weights[idx] = w_sec * sec_scale
        raw_areas[idx] = a_sec
        if math.isfinite(cap_sec):
            caps.append(cap_sec)
        if math.isfinite(e2i_sec):
            e2i_vals.append(e2i_sec)
        total_outside += n_out

    w_sum = float(np.sum(weights))
    if w_sum > 0.0:
        weights = weights / w_sum
    denom = float(n * np.sum(weights ** 2))
    kish = LiftedValue.observed(1.0 / denom) if denom > 0.0 else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    cap_lv = LiftedValue.observed(float(np.mean(caps))) if caps else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    e2i_lv = LiftedValue.observed(float(np.mean(e2i_vals))) if e2i_vals else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    perc_lv = _voronoi_percolation_largest_cluster(pts, active_mask)

    return VoronoiWeightsResult(
        weights=weights,
        raw_areas=raw_areas,
        kish_efficiency=kish,
        method="tissue_clipped_voronoi_per_section",
        cap_value=cap_lv,
        percolation_largest_cluster_frac=perc_lv,
        edge_to_interior_weight_ratio=e2i_lv,
        n_outside_polygon=total_outside,
        n_sections=len(unique_secs),
    )


def morans_i_residuals(
    coords: np.ndarray,
    residuals: np.ndarray,
    section_ids: Optional[Sequence[Any]] = None,
    k_neighbors: int = 6,
    n_perm: int = 199,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compute within-section kNN Moran's I and permutation p-value; returns bot_MISS on degenerate input."""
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
    p_perm = (1 + ge_count) / (n_perm + 1)
    return {
        "morans_i": LiftedValue.observed(obs_i),
        "p_perm": LiftedValue.observed(p_perm),
    }


def _lad_init(X: np.ndarray, y: np.ndarray, w: np.ndarray, max_iter: int = 25) -> np.ndarray:
    """Scale-invariant IRLS L1 initialization using relative floor 1e-6 * MAD(y)."""
    mad_y = float(np.median(np.abs(y - np.median(y))))
    eps = max(1e-6 * mad_y, 1e-12)
    beta, *_ = np.linalg.lstsq(X * np.sqrt(w)[:, None], y * np.sqrt(w), rcond=None)
    for _ in range(max_iter):
        resid = y - X @ beta
        iw = w / np.maximum(np.abs(resid), eps)
        lhs = X.T @ (X * iw[:, None])
        rhs = X.T @ (y * iw)
        try:
            beta_new = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            beta_new, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
        if float(np.max(np.abs(beta_new - beta))) < 1e-7 * max(1.0, float(np.max(np.abs(beta)))):
            beta = beta_new
            break
        beta = beta_new
    return beta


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
) -> Dict[str, Any]:
    """Per-section tissue-clipped Voronoi + LAD-initialized Huber IRLS with CR2/t_(G-1) cluster SE."""
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    y_arr = np.asarray(y, dtype=float)
    n = len(y_arr)
    if add_intercept:
        X_des = np.column_stack([np.ones(n, dtype=float), X_arr])
    else:
        X_des = X_arr.copy()
    p = X_des.shape[1]

    # Use section_ids (defaulting to cluster_ids if single-level sections) for Voronoi tessellation
    if use_voronoi_weights:
        eff_sections = section_ids if section_ids is not None else cluster_ids
        vw = clipped_voronoi_weights(
            coords,
            section_ids=eff_sections,
            section_weight_mode=section_weight_mode,
            tissue_polygon=tissue_polygon,
            tissue_polygons_by_section=tissue_polygons_by_section,
            a_max_quantile=a_max_quantile,
        )
        w_spatial = vw.weights
        kish_lv = vw.kish_efficiency
        e2i_lv = vw.edge_to_interior_weight_ratio
        vor_method = vw.method
    else:
        w_spatial = np.full(n, 1.0 / n, dtype=float)
        kish_lv = LiftedValue.observed(1.0)
        e2i_lv = LiftedValue.observed(1.0)
        vor_method = "uniform_unweighted_ablation"

    beta = _lad_init(X_des, y_arr, w_spatial)
    r0 = y_arr - X_des @ beta
    sigma_mad = float(1.4826 * np.median(np.abs(r0 - np.median(r0))))
    if sigma_mad <= 0.0:
        sigma_mad = float(np.std(r0)) if float(np.std(r0)) > 0.0 else 1.0

    k_thresh = delta_huber * sigma_mad
    converged = False
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        resid = y_arr - X_des @ beta
        abs_r = np.abs(resid)
        h_w = np.where(abs_r <= k_thresh, 1.0, k_thresh / np.maximum(abs_r, 1e-12))
        tot_w = w_spatial * h_w
        lhs = X_des.T @ (X_des * tot_w[:, None])
        rhs = X_des.T @ (y_arr * tot_w)
        try:
            beta_new = np.linalg.solve(lhs, rhs)
        except np.linalg.LinAlgError:
            beta_new, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
        if float(np.max(np.abs(beta_new - beta))) < tol * max(1.0, float(np.max(np.abs(beta)))):
            beta = beta_new
            converged = True
            break
        beta = beta_new

    resid = y_arr - X_des @ beta
    psi_prime = (np.abs(resid) <= k_thresh).astype(float)
    psi = np.clip(resid, -k_thresh, k_thresh)
    bread = X_des.T @ (X_des * (w_spatial * psi_prime)[:, None])
    singular_flag = bool(np.sum(psi_prime) < p or np.linalg.cond(bread) > 1e12)

    if singular_flag:
        se_lifted = [LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY) for _ in range(p)]
        z_lifted = [LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY) for _ in range(p)]
        p_lifted = [LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY) for _ in range(p)]
        df_t: Optional[int] = None
        inf_unit = "SINGULAR_HESSIAN"
    elif cluster_ids is None and not allow_unclustered:
        se_lifted = [LiftedValue.missing(MissingReason.PSEUDOREPLICATION) for _ in range(p)]
        z_lifted = [LiftedValue.missing(MissingReason.PSEUDOREPLICATION) for _ in range(p)]
        p_lifted = [LiftedValue.missing(MissingReason.PSEUDOREPLICATION) for _ in range(p)]
        df_t = None
        inf_unit = "REFUSED_UNCLUSTERED"
    else:
        bread_inv = np.linalg.inv(bread)
        if cluster_ids is None:
            # Explicit allow_unclustered=True HC1 fallback
            scores = X_des * (w_spatial * psi)[:, None]
            meat = (n / max(n - p, 1)) * (scores.T @ scores)
            cov = bread_inv @ meat @ bread_inv
            df_t = max(n - p, 1)
            inf_unit = "spot_unclustered_hc1"
        else:
            cl_arr = np.asarray(cluster_ids)
            uniq_cl = list(dict.fromkeys(cl_arr.tolist()))
            G = len(uniq_cl)
            if G < 2:
                se_lifted = [LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY) for _ in range(p)]
                z_lifted = [LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY) for _ in range(p)]
                p_lifted = [LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY) for _ in range(p)]
                df_t = None
                inf_unit = "SINGLE_CLUSTER_DEGENERATE"
            else:
                # CR2 leverage-adjusted Bell-McCaffrey cluster sandwich + t_(G-1) inference
                meat = np.zeros((p, p), dtype=float)
                w_eff = w_spatial * psi_prime
                for cl in uniq_cl:
                    idx = np.flatnonzero(cl_arr == cl)
                    X_g = X_des[idx]
                    w_g = w_eff[idx]
                    # Cluster leverage matrix H_gg = W_g^{1/2} X_g bread_inv X_g^T W_g^{1/2}
                    sw_g = np.sqrt(np.maximum(w_g, 0.0))
                    WX_g = X_g * sw_g[:, None]
                    H_gg = WX_g @ bread_inv @ WX_g.T
                    eye_g = np.eye(len(idx))
                    eigvals, eigvecs = np.linalg.eigh(eye_g - H_gg)
                    # Symmetric inverse square root (I - H_gg)^{-1/2}, floored for stability
                    inv_sqrt = (eigvecs * (1.0 / np.sqrt(np.maximum(eigvals, 0.1)))) @ eigvecs.T
                    adj_psi = inv_sqrt @ psi[idx]
                    u_g = X_g.T @ (w_spatial[idx] * adj_psi)
                    meat += np.outer(u_g, u_g)
                cov = bread_inv @ meat @ bread_inv
                df_t = G - 1
                inf_unit = f"cr2_cluster_t_df{df_t}"

        if df_t is not None:
            se_vals = np.sqrt(np.maximum(np.diag(cov), 0.0))
            se_lifted = []
            z_lifted = []
            p_lifted = []
            for j in range(p):
                if se_vals[j] <= 0.0 or not math.isfinite(se_vals[j]):
                    se_lifted.append(LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY))
                    z_lifted.append(LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY))
                    p_lifted.append(LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY))
                else:
                    t_stat = float(beta[j] / se_vals[j])
                    pval = float(2.0 * student_t.sf(abs(t_stat), df=df_t))
                    se_lifted.append(LiftedValue.observed(float(se_vals[j])))
                    z_lifted.append(LiftedValue.observed(t_stat))
                    p_lifted.append(LiftedValue.observed(pval))

    # Optional Rademacher wild cluster bootstrap p-values
    wild_p: Optional[List[LiftedValue]] = None
    if n_wild_boot > 0 and cluster_ids is not None and df_t is not None and not singular_flag:
        rng = np.random.default_rng(seed)
        cl_arr = np.asarray(cluster_ids)
        uniq_cl = list(dict.fromkeys(cl_arr.tolist()))
        bread_inv = np.linalg.inv(bread)
        boot_betas = np.zeros((n_wild_boot, p), dtype=float)
        for b_i in range(n_wild_boot):
            signs = rng.choice([-1.0, 1.0], size=len(uniq_cl))
            s_vec = np.empty(n, dtype=float)
            for s_val, cl in zip(signs, uniq_cl):
                s_vec[cl_arr == cl] = s_val
            # One-step score bootstrap around beta
            score_b = X_des.T @ (w_spatial * psi * s_vec)
            boot_betas[b_i] = bread_inv @ score_b
        wild_p = []
        for j in range(p):
            p_wb = float((1 + np.sum(np.abs(boot_betas[:, j]) >= abs(beta[j]))) / (n_wild_boot + 1))
            wild_p.append(LiftedValue.observed(p_wb))

    moran_res = morans_i_residuals(
        coords, resid, section_ids=(section_ids if section_ids is not None else cluster_ids), n_perm=99, seed=seed
    )

    rubric = DocumentaryRubric(
        observed_metric=f"n={n},p={p},kish={kish_lv.value if not kish_lv.is_missing else 'NA'}",
        basis_id="M1.HV@v3",
        refusal_id="M1.R1@v3",
        separation_token=non_transfer_token("M1", inf_unit),
    )

    return {
        "theta_hv": beta,
        "se_hv": se_lifted,
        "t_hv": z_lifted,
        "p_hv": p_lifted,
        "p_wild_boot": wild_p,
        "df_t": df_t,
        "delta": delta_huber,
        "sigma_mad": sigma_mad,
        "converged": converged,
        "singular_hessian": singular_flag,
        "n_iter": n_iter,
        "kish_efficiency": kish_lv,
        "edge_to_interior_weight_ratio": e2i_lv,
        "voronoi_method": vor_method,
        "morans_i_resid": moran_res["morans_i"],
        "morans_i_p": moran_res["p_perm"],
        "inference_unit": inf_unit,
        "residuals": resid,
        "rubric": rubric.to_dict(),
    }


def huber_l1000_reversal(
    z_drug_by_gene: Mapping[str, Any],
    disease_signs_by_gene: Mapping[str, float],
    delta: float = DELTA_L1000,
    background_z: Optional[Sequence[float]] = None,
    min_coverage: float = 0.0,
    min_n_obs: int = 1,
    n_perm: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Gene-ID-aligned Huber L1000 reversal score with true-sign one-sided permutation null (fixes S2/S3).

    Negative `score_hv` indicates transcriptional reversal of the disease signature.
    """
    n_eligible = 0
    n_unsigned_excluded = 0
    n_sign_missing = 0
    n_missing = 0
    obs_signed: List[float] = []
    obs_signs: List[float] = []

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

    n_obs = len(obs_signed)
    if n_eligible == 0:
        cov_lv = LiftedValue.missing(MissingReason.MISSING_INSTRUMENT)
        return {
            "score_hv": LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            "p_perm": LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            "coverage": cov_lv,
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

    if background_z is None:
        p_perm_lv = LiftedValue.missing(MissingReason.MISSING_INSTRUMENT)
    else:
        bg = np.asarray(background_z, dtype=float)
        bg = bg[np.isfinite(bg)]
        if len(bg) < n_obs:
            p_perm_lv = LiftedValue.missing(MissingReason.LOW_COVERAGE)
        else:
            rng = np.random.default_rng(seed)
            signs_arr = np.asarray(obs_signs, dtype=float)
            # Vectorized one-sided reversal null using the observed signature's actual sign composition
            idx = rng.integers(0, len(bg), size=(n_perm, n_obs))
            null_clipped = np.clip(bg[idx] * signs_arr[None, :], -delta, delta)
            null_scores = np.mean(null_clipped, axis=1)
            # One-sided test for reversal (more negative or equal)
            p_val = float((1 + np.sum(null_scores <= score_val)) / (n_perm + 1))
            p_perm_lv = LiftedValue.observed(p_val)

    return {
        "score_hv": score_lv,
        "p_perm": p_perm_lv,
        "coverage": cov_lv,
        "n_obs": n_obs,
        "n_eligible": n_eligible,
        "n_unsigned_excluded": n_unsigned_excluded,
        "n_sign_missing": n_sign_missing,
        "n_missing": n_missing,
        "delta": delta,
        "sign_convention": "negative_is_reversal_one_sided",
    }
