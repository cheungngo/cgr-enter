"""
M1: Tissue-Clipped Huber-Voronoi Spatial Regression & Pre-Registered L1000 Reversal.

Fixes all v1.0 defects:
- C1: Clips Voronoi cells to the tissue mask / buffered convex hull via Shapely so
  boundary spots do NOT receive maximum area weight.
- C2 & C3: Uses a single pre-registered DELTA_L1000 across all drugs, requires strict
  gene-ID alignment (no silent zip truncation), excludes unsigned (sigma=0) genes with
  logged omission counts, and computes a gene-set permutation null p-value.
- Replaces the invalid negative-Hessian diagnostic with Moran's I spatial residual
  autocorrelation and donor/section-clustered Huber sandwich standard errors (p_HV).
- Incorporates Oai-224 Voronoi percolation cluster-connectivity check and Kish design
  effect reporting.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
from shapely.geometry import MultiPoint, Polygon
from shapely.ops import voronoi_diagram

from .lifted import LiftedValue, MissingReason
from .rubric import DocumentaryRubric, non_transfer_token

DELTA_L1000: float = 2.0  # Pre-registered on L1000 Level-5 MODZ z-scale


@dataclass(frozen=True)
class VoronoiWeightsResult:
    weights: np.ndarray
    raw_areas: np.ndarray
    kish_efficiency: float
    method: str  # "SHAPELY_MASK_CLIPPED" or "UNIFORM_FALLBACK"
    cap_value: float
    percolation_largest_cluster_frac: float


def clipped_voronoi_weights(
    coords: np.ndarray,
    tissue_polygon: Optional[Polygon] = None,
    a_max_quantile: float = 0.95,
    spot_radius: Optional[float] = None,
    active_mask: Optional[np.ndarray] = None,
) -> VoronoiWeightsResult:
    """
    Compute tissue-clipped Voronoi area weights w_i^Vor.
    Fixes C1: unbounded hull cells are intersected with the tissue polygon rather than
    assigned the maximum area cap.
    """
    pts_arr = np.asarray(coords, dtype=float)
    n = len(pts_arr)
    if n == 0:
        return VoronoiWeightsResult(
            weights=np.array([], dtype=float),
            raw_areas=np.array([], dtype=float),
            kish_efficiency=0.0,
            method="UNIFORM_FALLBACK",
            cap_value=0.0,
            percolation_largest_cluster_frac=0.0,
        )
    if n < 4 or not np.all(np.isfinite(pts_arr)):
        w = np.full(n, 1.0 / n, dtype=float)
        return VoronoiWeightsResult(
            weights=w,
            raw_areas=np.ones(n, dtype=float),
            kish_efficiency=1.0,
            method="UNIFORM_FALLBACK",
            cap_value=1.0,
            percolation_largest_cluster_frac=1.0 if n > 0 else 0.0,
        )

    uniq, inv = np.unique(pts_arr, axis=0, return_inverse=True)
    if len(uniq) < 4:
        w = np.full(n, 1.0 / n, dtype=float)
        return VoronoiWeightsResult(
            weights=w,
            raw_areas=np.ones(n, dtype=float),
            kish_efficiency=1.0,
            method="UNIFORM_FALLBACK",
            cap_value=1.0,
            percolation_largest_cluster_frac=1.0,
        )

    tree = cKDTree(uniq)
    nn_dists = tree.query(uniq, k=2)[0][:, 1]
    med_nn = float(np.median(nn_dists))
    if med_nn <= 1e-12:
        w = np.full(n, 1.0 / n, dtype=float)
        return VoronoiWeightsResult(
            weights=w,
            raw_areas=np.ones(n, dtype=float),
            kish_efficiency=1.0,
            method="UNIFORM_FALLBACK",
            cap_value=1.0,
            percolation_largest_cluster_frac=1.0,
        )

    mp = MultiPoint([tuple(c) for c in uniq])
    if tissue_polygon is None:
        r = float(spot_radius) if spot_radius is not None else 0.5 * med_nn
        tissue = mp.convex_hull.buffer(r)
    else:
        tissue = tissue_polygon

    # Check collinearity (zero-area hull)
    if tissue.area <= 1e-12:
        w = np.full(n, 1.0 / n, dtype=float)
        return VoronoiWeightsResult(
            weights=w,
            raw_areas=np.ones(n, dtype=float),
            kish_efficiency=1.0,
            method="UNIFORM_FALLBACK",
            cap_value=1.0,
            percolation_largest_cluster_frac=1.0,
        )

    cells = voronoi_diagram(mp, envelope=tissue.buffer(med_nn))
    areas = np.full(len(uniq), np.nan, dtype=float)
    for cell in cells.geoms:
        clipped = cell.intersection(tissue)
        if clipped.is_empty:
            continue
        rep = np.asarray(clipped.representative_point().coords[0], dtype=float)
        idx = int(tree.query(rep)[1])
        areas[idx] = float(clipped.area)

    finite = areas[np.isfinite(areas) & (areas > 0)]
    if len(finite) == 0:
        w = np.full(n, 1.0 / n, dtype=float)
        return VoronoiWeightsResult(
            weights=w,
            raw_areas=np.ones(n, dtype=float),
            kish_efficiency=1.0,
            method="UNIFORM_FALLBACK",
            cap_value=1.0,
            percolation_largest_cluster_frac=1.0,
        )

    cap = max(float(np.quantile(finite, a_max_quantile)), 1e-12)
    filled = np.where(np.isfinite(areas) & (areas > 0), np.minimum(areas, cap), float(np.median(finite)))
    counts = np.bincount(inv)
    per_spot = filled[inv] / counts[inv]
    weights = per_spot / float(np.sum(per_spot))
    kish = float((np.sum(weights) ** 2) / (n * np.sum(weights ** 2)))

    # Oai-224 Voronoi percolation cluster connectivity on active spots
    perc_frac = _voronoi_percolation_largest_cluster(pts_arr, active_mask, 1.6 * med_nn)
    return VoronoiWeightsResult(
        weights=weights,
        raw_areas=per_spot,
        kish_efficiency=kish,
        method="SHAPELY_MASK_CLIPPED",
        cap_value=cap,
        percolation_largest_cluster_frac=perc_frac,
    )


def _voronoi_percolation_largest_cluster(
    coords: np.ndarray, active_mask: Optional[np.ndarray], radius: float
) -> float:
    """Compute largest connected component fraction among active spots (Oai-224 diagnostic)."""
    n = len(coords)
    if n == 0:
        return 0.0
    if active_mask is None:
        return 1.0
    idx = np.nonzero(np.asarray(active_mask, dtype=bool))[0]
    if len(idx) == 0:
        return 0.0
    sub_tree = cKDTree(coords[idx])
    pairs = sub_tree.query_pairs(r=radius)
    parent = list(range(len(idx)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    sizes: Dict[int, int] = {}
    for i in range(len(idx)):
        r = find(i)
        sizes[r] = sizes.get(r, 0) + 1
    return float(max(sizes.values()) / len(idx))


def morans_i_residuals(coords: np.ndarray, residuals: np.ndarray, k_neighbors: int = 6) -> float:
    """Compute Moran's I spatial autocorrelation of regression residuals (replaces invalid Q_obs)."""
    r = np.asarray(residuals, dtype=float).ravel()
    n = len(r)
    if n < 4:
        return 0.0
    r_centered = r - float(np.mean(r))
    denom = float(np.dot(r_centered, r_centered))
    if denom <= 1e-15:
        return 0.0
    tree = cKDTree(np.asarray(coords, dtype=float))
    k = min(k_neighbors + 1, n)
    _, nn = tree.query(coords, k=k)
    num = 0.0
    w_sum = 0.0
    for i in range(n):
        for j in nn[i, 1:]:
            num += r_centered[i] * r_centered[int(j)]
            w_sum += 1.0
    return float((n / max(w_sum, 1.0)) * (num / denom))


def huber_voronoi_regression(
    coords: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    cluster_ids: Optional[Sequence[Any]] = None,
    add_intercept: bool = True,
    tissue_polygon: Optional[Polygon] = None,
    a_max_quantile: float = 0.95,
    max_iter: int = 40,
    tol: float = 1e-7,
) -> Dict[str, Any]:
    """
    LAD-initialized Huber-Voronoi IRLS regression with fixed MAD scale and
    donor/section-clustered sandwich standard errors (p_HV).
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float).ravel()
    if X_arr.ndim == 1:
        X_arr = X_arr[:, None]
    if len(X_arr) != len(y_arr) or len(X_arr) != len(coords):
        raise ValueError("coords, X, and y must have identical row counts")
    if not (np.all(np.isfinite(X_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("X and y must contain only finite values")

    if add_intercept:
        design = np.column_stack([np.ones(len(y_arr), dtype=float), X_arr])
    else:
        design = X_arr

    vw = clipped_voronoi_weights(coords, tissue_polygon=tissue_polygon, a_max_quantile=a_max_quantile)
    w_vor = vw.weights

    # Robust LAD initialization via 10 steps of IRLS-L1 (resistant to 500-unit outliers)
    theta = np.linalg.lstsq(design * np.sqrt(w_vor[:, None]), y_arr * np.sqrt(w_vor), rcond=None)[0]
    for _ in range(10):
        r0 = y_arr - design @ theta
        w_l1 = w_vor / np.maximum(np.abs(r0), 1e-4)
        sw = np.sqrt(w_l1)
        theta = np.linalg.lstsq(design * sw[:, None], y_arr * sw, rcond=None)[0]

    # Fix scale sigma_MAD from initial LAD residuals (keeps objective strictly convex)
    resid0 = y_arr - design @ theta
    mad = float(np.median(np.abs(resid0 - np.median(resid0))))
    sigma_mad = max(1.4826 * mad, 1e-8)
    delta = 1.345 * sigma_mad

    converged = False
    n_iter = 0
    for it in range(1, max_iter + 1):
        n_iter = it
        resid = y_arr - design @ theta
        abs_r = np.abs(resid)
        psi_over_r = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-12))
        eff_w = w_vor * psi_over_r
        sw = np.sqrt(np.maximum(eff_w, 1e-15))
        theta_new = np.linalg.lstsq(design * sw[:, None], y_arr * sw, rcond=None)[0]
        if float(np.linalg.norm(theta_new - theta)) < tol:
            theta = theta_new
            converged = True
            break
        theta = theta_new

    resid = y_arr - design @ theta
    psi = np.clip(resid, -delta, delta)
    psi_prime = (np.abs(resid) <= delta).astype(float)

    # Sandwich variance M^{-1} B M^{-1} with donor/section clustering when supplied
    M_mat = (design.T * (w_vor * psi_prime)) @ design
    M_inv = np.linalg.pinv(M_mat)
    scores = design * (w_vor * psi)[:, None]

    if cluster_ids is not None:
        c_arr = np.asarray(cluster_ids)
        uniq_c = np.unique(c_arr)
        n_clusters = len(uniq_c)
        B_mat = np.zeros((design.shape[1], design.shape[1]), dtype=float)
        for c in uniq_c:
            sc = np.sum(scores[c_arr == c], axis=0)
            B_mat += np.outer(sc, sc)
        # Finite-cluster correction
        if n_clusters > 1:
            B_mat *= n_clusters / (n_clusters - 1)
        inference_unit = f"CLUSTERED({n_clusters})"
    else:
        n_clusters = len(y_arr)
        B_mat = scores.T @ scores
        if n_clusters > design.shape[1]:
            B_mat *= n_clusters / (n_clusters - design.shape[1])
        inference_unit = "SPOT_LEVEL_UNCLUSTERED"

    cov_theta = M_inv @ B_mat @ M_inv
    se_theta = np.sqrt(np.maximum(np.diag(cov_theta), 0.0))
    z_theta = np.where(se_theta > 1e-15, theta / se_theta, 0.0)
    p_theta = 2.0 * stats.norm.sf(np.abs(z_theta))
    moran_i = morans_i_residuals(coords, resid)

    rubric = DocumentaryRubric(
        observed_metric=f"theta={np.round(theta, 4).tolist()}, MoranI={moran_i:.3f}, Kish={vw.kish_efficiency:.3f}",
        declared_basis="M1 Tissue-Clipped Huber-Voronoi IRLS + Clustered Sandwich SE (Huber 1964; Oai-224)",
        refusal_phrase="Robust spot-level residuals do not create biological replicates beyond donor/section count.",
        separation_edge=non_transfer_token("M1", "Finite spatial Voronoi weights do not transfer to continuum limits"),
    )
    return {
        "theta_hv": theta,
        "se_hv": se_theta,
        "z_hv": z_theta,
        "p_hv": p_theta,
        "delta": delta,
        "sigma_mad": sigma_mad,
        "converged": converged,
        "n_iter": n_iter,
        "kish_efficiency": vw.kish_efficiency,
        "voronoi_method": vw.method,
        "morans_i_resid": moran_i,
        "inference_unit": inference_unit,
        "w_vor_max": float(np.max(w_vor)),
        "rubric": rubric.to_dict(),
    }


def huber_l1000_reversal(
    z_drug_by_gene: Mapping[str, Any],
    disease_signs_by_gene: Mapping[str, float],
    delta: float = DELTA_L1000,
    background_z: Optional[Sequence[float]] = None,
    n_perm: int = 2000,
    seed: int = 0,
) -> Dict[str, Any]:
    """
    Pre-registered fixed-delta Huber L1000 reversal score aligned strictly by gene ID.
    Reversal <=> score_hv < 0 (sigma_g * z_g < 0).
    Fixes C2 (fixed delta across drugs) and C3 (strict gene ID alignment; excludes sigma=0).
    """
    if not math.isfinite(delta) or delta <= 0.0:
        raise ValueError("delta must be finite and strictly positive")

    n_total = len(disease_signs_by_gene)
    signed_obs = []
    n_unsigned = 0
    n_missing = 0

    for gene, raw_sign in disease_signs_by_gene.items():
        sgn = float(np.sign(raw_sign))
        if sgn == 0.0:
            n_unsigned += 1
            continue
        if gene not in z_drug_by_gene:
            n_missing += 1
            continue
        lv = LiftedValue.coerce(z_drug_by_gene[gene])
        if lv.is_missing:
            n_missing += 1
            continue
        assert lv.value is not None
        signed_obs.append(sgn * lv.value)

    n_eligible = n_total - n_unsigned
    n_obs = len(signed_obs)
    cov = n_obs / n_eligible if n_eligible > 0 else 0.0

    if n_obs == 0:
        return {
            "score_hv": LiftedValue.missing(MissingReason.NOT_PROFILED),
            "p_perm": LiftedValue.missing(MissingReason.NOT_PROFILED),
            "coverage": 0.0,
            "n_obs": 0,
            "n_eligible": n_eligible,
            "n_unsigned_excluded": n_unsigned,
            "n_missing": n_missing,
            "delta": float(delta),
        }

    arr = np.asarray(signed_obs, dtype=float)
    score = float(np.mean(np.clip(arr, -delta, delta)))

    # Gene-set permutation null p-value (two-sided, (b+1)/(B+1))
    p_perm: LiftedValue
    if background_z is not None and len(background_z) >= n_obs and n_perm > 0:
        bg = np.asarray([float(v) for v in background_z if math.isfinite(float(v))], dtype=float)
        if len(bg) >= n_obs:
            rng = np.random.default_rng(seed)
            signs_vec = np.array([1.0 if i % 2 == 0 else -1.0 for i in range(n_obs)])
            exceed = 0
            for _ in range(n_perm):
                draw = rng.choice(bg, size=n_obs, replace=False)
                s_null = float(np.mean(np.clip(signs_vec * draw, -delta, delta)))
                if abs(s_null) >= abs(score):
                    exceed += 1
            p_perm = LiftedValue.observed((exceed + 1) / (n_perm + 1))
        else:
            p_perm = LiftedValue.missing(MissingReason.MISSING_INSTRUMENT)
    else:
        p_perm = LiftedValue.missing(MissingReason.MISSING_INSTRUMENT)

    return {
        "score_hv": LiftedValue.observed(score),
        "p_perm": p_perm,
        "coverage": float(cov),
        "n_obs": n_obs,
        "n_eligible": n_eligible,
        "n_unsigned_excluded": n_unsigned,
        "n_missing": n_missing,
        "delta": float(delta),
        "sign_convention": "reversal <=> score_hv < 0",
    }
