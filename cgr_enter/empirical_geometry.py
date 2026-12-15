"""Empirical-only multi-axis geometry and robust confounder-signature auditing (cgr-enter v7.0.0)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Mapping, Sequence

import numpy as np

from cgr_enter.lifted import LiftedValue, MissingReason


class RankVerdict(str, Enum):
    """Honest rank-verdict taxonomy preventing GD_Rank=0 from claiming rank-1 rejection."""

    RANK_ZERO_SUPPORTED = "RANK_ZERO_SUPPORTED"
    RANK_ONE_SUPPORTED = "RANK_ONE_SUPPORTED"
    MULTIPLE_AXES_SUPPORTED = "MULTIPLE_AXES_SUPPORTED"
    RANK_ONE_NOT_REJECTED = "RANK_ONE_NOT_REJECTED"
    RANK_UNIDENTIFIABLE = "RANK_UNIDENTIFIABLE"


@dataclass(frozen=True)
class EmpiricalMatrixAudit:
    """Mandatory pre-decomposition matrix audit refusing synthetic measurement columns (E097-02)."""

    n_requested_traits: int
    n_observed_traits: int
    n_missing_traits: int
    n_synthetic_cells: int
    observation_fraction: float
    complete_case_genes: int
    eligible_for_empirical_geometry: bool
    flags: tuple[str, ...] = ()


@dataclass(frozen=True)
class EmpiricalGeometryResult:
    """Empirical multi-axis spectral diagnostics with parallel-analysis rank."""

    matrix_audit: EmpiricalMatrixAudit
    singular_values: tuple[float, ...]
    effective_rank: float | LiftedValue
    stable_rank: float | LiftedValue
    parallel_analysis_rank: int
    rank_verdict: RankVerdict
    flags: tuple[str, ...] = ()


_EMPIRICAL_ORIGINS = frozenset({"EMPIRICAL_RAW", "EMPIRICAL_DERIVED", "EMPIRICAL_CACHE_VERIFIED"})


def audit_empirical_geometry(
    matrix: np.ndarray,
    trait_origins: Sequence[str],
    *,
    allow_synthetic: bool = False,
    n_parallel: int = 100,
    seed: int = 0,
) -> EmpiricalGeometryResult:
    """Audit and decompose an empirical gene-by-trait matrix (E097-02).

    Refuses any matrix containing SIMULATED/SYNTHETIC/HYBRID trait columns unless
    ``allow_synthetic=True`` (which is strictly disallowed for empirical inference).
    """
    arr = np.asarray(matrix, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix; got shape {arr.shape}")
    n_genes, n_traits = arr.shape
    if len(trait_origins) != n_traits:
        raise ValueError("len(trait_origins) must match number of matrix columns.")

    synth_cols = [
        i for i, o in enumerate(trait_origins)
        if str(o).upper() in {"SIMULATED", "SYNTHETIC", "HYBRID", "CURATED_BENCHMARK"}
    ]
    missing_cols = [i for i in range(n_traits) if np.all(~np.isfinite(arr[:, i]))]
    obs_cols = [i for i in range(n_traits) if i not in synth_cols and i not in missing_cols]
    n_synth_cells = int(len(synth_cols) * n_genes)

    finite_mask = np.isfinite(arr)
    obs_frac = float(np.mean(finite_mask)) if arr.size > 0 else 0.0
    complete_rows = np.all(finite_mask[:, obs_cols], axis=1) if obs_cols else np.zeros(n_genes, dtype=bool)
    n_complete = int(np.sum(complete_rows))

    flags: list[str] = []
    if synth_cols:
        flags.append(f"SYNTHETIC_TRAIT_COLUMNS_DETECTED:{len(synth_cols)}")
    if missing_cols:
        flags.append(f"ENTIRELY_MISSING_TRAIT_COLUMNS:{len(missing_cols)}")

    eligible = (len(synth_cols) == 0) and (len(obs_cols) >= 2) and (n_complete >= 3)
    m_audit = EmpiricalMatrixAudit(
        n_requested_traits=n_traits,
        n_observed_traits=len(obs_cols),
        n_missing_traits=len(missing_cols),
        n_synthetic_cells=n_synth_cells,
        observation_fraction=obs_frac,
        complete_case_genes=n_complete,
        eligible_for_empirical_geometry=eligible,
        flags=tuple(flags),
    )

    if synth_cols and not allow_synthetic:
        raise ValueError(
            f"Refusing empirical multi-axis geometry: {len(synth_cols)}/{n_traits} trait columns "
            "derive from synthetic/simulated provenance."
        )

    if not eligible:
        return EmpiricalGeometryResult(
            matrix_audit=m_audit,
            singular_values=(),
            effective_rank=LiftedValue.missing(MissingReason.INSUFFICIENT_OVERLAP),
            stable_rank=LiftedValue.missing(MissingReason.INSUFFICIENT_OVERLAP),
            parallel_analysis_rank=0,
            rank_verdict=RankVerdict.RANK_UNIDENTIFIABLE,
            flags=tuple(flags + ["INSUFFICIENT_EMPIRICAL_MATRIX"]),
        )

    sub = arr[complete_rows][:, obs_cols]
    sub_centered = sub - np.mean(sub, axis=0, keepdims=True)
    svals = np.linalg.svd(sub_centered, compute_uv=False)
    s_pos = svals[svals > 1e-12]
    if s_pos.size == 0:
        return EmpiricalGeometryResult(
            matrix_audit=m_audit,
            singular_values=tuple(float(x) for x in svals),
            effective_rank=0.0,
            stable_rank=0.0,
            parallel_analysis_rank=0,
            rank_verdict=RankVerdict.RANK_ZERO_SUPPORTED,
            flags=tuple(flags),
        )

    p = (s_pos ** 2) / float(np.sum(s_pos ** 2))
    entropy = -float(np.sum(p * np.log(p)))
    eff_rank = float(math.exp(entropy))
    stable_rank = float(np.sum(s_pos ** 2) / (s_pos[0] ** 2))

    # Horn's parallel analysis by independent column permutation
    rng = np.random.default_rng(seed)
    perm_svs = np.zeros((n_parallel, svals.size), dtype=float)
    for b in range(n_parallel):
        shuffled = np.column_stack([rng.permutation(sub_centered[:, j]) for j in range(sub_centered.shape[1])])
        perm_svs[b] = np.linalg.svd(shuffled, compute_uv=False)
    thresh = np.quantile(perm_svs, 0.95, axis=0)
    pa_rank = int(np.sum(svals > thresh))

    if pa_rank == 0:
        verdict = RankVerdict.RANK_ZERO_SUPPORTED
    elif pa_rank == 1:
        verdict = RankVerdict.RANK_ONE_SUPPORTED
    else:
        verdict = RankVerdict.MULTIPLE_AXES_SUPPORTED

    return EmpiricalGeometryResult(
        matrix_audit=m_audit,
        singular_values=tuple(float(x) for x in svals),
        effective_rank=eff_rank,
        stable_rank=stable_rank,
        parallel_analysis_rank=pa_rank,
        rank_verdict=verdict,
        flags=tuple(flags),
    )


class ConfounderOverlapState(str, Enum):
    """Replaces binary AP_Independent=True with graded linear-overlap classification."""

    LOW_LINEAR_OVERLAP = "LOW_LINEAR_OVERLAP"
    MATERIAL_LINEAR_OVERLAP = "MATERIAL_LINEAR_OVERLAP"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"
    CONFOUNDER_UNIDENTIFIABLE = "CONFOUNDER_UNIDENTIFIABLE"


@dataclass(frozen=True)
class ConfounderAuditResult:
    """Huber-robust confounder overlap audit with bootstrap uncertainty."""

    n_shared_genes: int
    slope: LiftedValue
    r_squared: LiftedValue
    r_squared_ci95: tuple[float, float] | None
    overlap_state: ConfounderOverlapState
    method: str


def _huber_slope_r2(x: np.ndarray, y: np.ndarray, *, delta: float = 1.345, n_iter: int = 25) -> tuple[float, float]:
    xc = x - np.mean(x)
    yc = y - np.mean(y)
    denom = float(np.dot(xc, xc))
    if denom <= 1e-12:
        return 0.0, 0.0
    slope = float(np.dot(xc, yc) / denom)
    intercept = float(np.mean(y) - slope * np.mean(x))
    for _ in range(n_iter):
        resid = y - (intercept + slope * x)
        scale = float(np.median(np.abs(resid))) * 1.4826
        if scale <= 1e-12:
            break
        u = np.abs(resid) / scale
        w = np.where(u <= delta, 1.0, delta / np.maximum(u, 1e-12))
        wsum = float(np.sum(w))
        xm = float(np.sum(w * x) / wsum)
        ym = float(np.sum(w * y) / wsum)
        d = float(np.sum(w * (x - xm) ** 2))
        if d <= 1e-12:
            break
        slope = float(np.sum(w * (x - xm) * (y - ym)) / d)
        intercept = ym - slope * xm
    pred = intercept + slope * x
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    ss_res = float(np.sum((y - pred) ** 2))
    r2 = max(0.0, min(1.0, 1.0 - ss_res / ss_tot)) if ss_tot > 1e-12 else 0.0
    return slope, r2


def audit_confounder_signature(
    target: Mapping[str, float],
    confounder: Mapping[str, float],
    *,
    method: str = "huber",
    min_shared: int = 6,
    material_r2_threshold: float = 0.10,
    n_boot: int = 100,
    seed: int = 0,
) -> ConfounderAuditResult:
    """Audit linear overlap between target and confounder signatures without claiming independence."""
    shared = sorted(
        k for k in (set(target.keys()) & set(confounder.keys()))
        if math.isfinite(target[k]) and math.isfinite(confounder[k])
    )
    if len(shared) < min_shared:
        return ConfounderAuditResult(
            n_shared_genes=len(shared),
            slope=LiftedValue.missing(MissingReason.INSUFFICIENT_OVERLAP),
            r_squared=LiftedValue.missing(MissingReason.INSUFFICIENT_OVERLAP),
            r_squared_ci95=None,
            overlap_state=ConfounderOverlapState.INSUFFICIENT_INFORMATION,
            method=method,
        )

    x = np.array([float(confounder[k]) for k in shared], dtype=float)
    y = np.array([float(target[k]) for k in shared], dtype=float)
    if float(np.std(x)) <= 1e-10 or float(np.std(y)) <= 1e-10:
        return ConfounderAuditResult(
            n_shared_genes=len(shared),
            slope=LiftedValue.missing(MissingReason.DEGENERATE_VARIANCE),
            r_squared=LiftedValue.missing(MissingReason.DEGENERATE_VARIANCE),
            r_squared_ci95=None,
            overlap_state=ConfounderOverlapState.CONFOUNDER_UNIDENTIFIABLE,
            method=method,
        )

    slope, r2 = _huber_slope_r2(x, y)
    rng = np.random.default_rng(seed)
    boot_r2 = np.zeros(n_boot, dtype=float)
    n = x.size
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        _, br2 = _huber_slope_r2(x[idx], y[idx], n_iter=10)
        boot_r2[b] = br2
    ci95 = (float(np.quantile(boot_r2, 0.025)), float(np.quantile(boot_r2, 0.975)))
    state = (
        ConfounderOverlapState.MATERIAL_LINEAR_OVERLAP
        if r2 >= material_r2_threshold
        else ConfounderOverlapState.LOW_LINEAR_OVERLAP
    )
    return ConfounderAuditResult(
        n_shared_genes=len(shared),
        slope=LiftedValue.observed(slope),
        r_squared=LiftedValue.observed(r2),
        r_squared_ci95=ci95,
        overlap_state=state,
        method=method,
    )
