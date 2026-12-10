"""M5: Exact Benjamini-Bogomolov (2014) two-level selective FDR and validated LD/coloc diagnostics."""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from cgr_enter.lifted import LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token


def simes_p(pvals: Sequence[float]) -> float:
    """Exact Simes combination p-value for a family of p-values in [0, 1]."""
    p = np.sort(np.asarray(pvals, dtype=float))
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("simes_p requires a non-empty 1D sequence.")
    if np.any(~np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("All p-values must be finite and in [0, 1].")
    m = len(p)
    ranks = np.arange(1, m + 1, dtype=float)
    return float(min(1.0, float(np.min((m / ranks) * p))))


def bh_reject_mask(pvals: Sequence[float], q: float) -> np.ndarray:
    """Benjamini-Hochberg (1995) step-up rejection mask at level q."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0 or q <= 0.0:
        return np.zeros(m, dtype=bool)
    order = np.argsort(p)
    p_sorted = p[order]
    thresh = (np.arange(1, m + 1, dtype=float) / m) * q
    passed = np.flatnonzero(p_sorted <= thresh)
    mask = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        k_max = int(passed[-1])
        mask[order[: k_max + 1]] = True
    return mask


def by_reject_mask(pvals: Sequence[float], q: float) -> np.ndarray:
    """Benjamini-Yekutieli (2001) step-up rejection mask under arbitrary dependence."""
    m = len(pvals)
    if m == 0:
        return np.zeros(0, dtype=bool)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=float)))
    return bh_reject_mask(pvals, q / c_m)


def two_level_bb_select(
    within_block_pvals: Mapping[str, Optional[Sequence[float]]],
    q1: float = 0.05,
    q2: float = 0.05,
    dependence: str = "PRDS",
    block_screen_pvals: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Benjamini-Bogomolov (2014) two-level selective inference.

    Validates `dependence` strictly in {"PRDS", "ARBITRARY"}.
    Note: Two-sided p-values from correlated Gaussians are not guaranteed PRDS; use
    dependence="ARBITRARY" (BY) when conservative finite-sample guarantee is required.
    """
    if dependence not in ("PRDS", "ARBITRARY"):
        raise ValueError(f"dependence must be 'PRDS' or 'ARBITRARY', got {dependence!r}.")

    blocks = list(within_block_pvals.keys())
    L = len(blocks)
    if L == 0:
        raise ValueError("within_block_pvals must be non-empty.")

    screen_p: List[float] = []
    for b in blocks:
        if block_screen_pvals is not None and b in block_screen_pvals:
            sp = float(block_screen_pvals[b])
            if not (0.0 <= sp <= 1.0):
                raise ValueError(f"Invalid block_screen_pvals[{b}] = {sp}")
            screen_p.append(sp)
        else:
            pv = within_block_pvals[b]
            if pv is None or len(pv) == 0:
                raise ValueError(f"Block {b} has no p-values for Level-1 Simes screen.")
            screen_p.append(simes_p(pv))

    sel_mask = bh_reject_mask(screen_p, q1) if dependence == "PRDS" else by_reject_mask(screen_p, q1)
    R = int(np.sum(sel_mask))
    q_within = float(q2 * (R / L)) if R > 0 else 0.0

    block_status: Dict[str, str] = {}
    discoveries: Dict[str, List[int]] = {}
    for b, is_sel in zip(blocks, sel_mask):
        if not is_sel:
            block_status[b] = "SCREENED_OUT"
            continue
        pv = within_block_pvals[b]
        if pv is None or len(pv) == 0:
            block_status[b] = "SELECTED_NOT_TESTED"
            continue
        mask2 = bh_reject_mask(pv, q_within) if dependence == "PRDS" else by_reject_mask(pv, q_within)
        idx = np.flatnonzero(mask2).tolist()
        if idx:
            block_status[b] = "DISCOVERED"
            discoveries[b] = idx
        else:
            block_status[b] = "TESTED_NO_REJECTIONS"

    rubric = DocumentaryRubric(
        observed_metric=f"R={R}/{L},q_within={q_within:.4f},dep={dependence}",
        basis_id="M5.BB14@v3",
        refusal_id="M5.R1@v3",
        separation_token=non_transfer_token("M5", dependence),
    )

    return {
        "n_blocks": L,
        "n_selected": R,
        "q1_blocks": q1,
        "q2_within": q_within,
        "dependence_assumption": dependence,
        "block_status": block_status,
        "discoveries": discoveries,
        "guarantee": "average_selective_fdr_over_selected_blocks",
        "rubric": rubric.to_dict(),
    }


def effective_num_tests_liji(ld_matrix: np.ndarray) -> Dict[str, Any]:
    """Li & Ji (2005) effective number of independent tests M_eff and LD condition number.

    Standard validated replacement for the exploratory spin-glass heuristic (moved to experimental).
    """
    R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
    m = R.shape[0]
    if m == 0:
        return {
            "m_eff": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "condition_number": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "n_variants": 0,
        }
    eigvals = np.linalg.eigvalsh(R)
    abs_eigs = np.abs(eigvals)
    m_eff = float(np.sum((abs_eigs >= 1.0).astype(float) + (abs_eigs - np.floor(abs_eigs))))
    min_pos = float(np.min(np.maximum(eigvals, 0.0)))
    cond = (
        LiftedValue.observed(float(np.max(abs_eigs) / min_pos))
        if min_pos > 1e-12
        else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    )
    return {
        "m_eff": LiftedValue.observed(m_eff),
        "condition_number": cond,
        "n_variants": m,
    }


def coloc_power_check(
    pp_h3: float,
    pp_h4: float,
    min_signal_mass: float = 0.80,
) -> Dict[str, Any]:
    """Standard coloc power check (PP.H3 + PP.H4 >= min_signal_mass).

    Validated replacement for the exploratory Holevo/Shannon heuristic (moved to experimental).
    """
    if not (0.0 <= pp_h3 <= 1.0 and 0.0 <= pp_h4 <= 1.0) or (pp_h3 + pp_h4 > 1.0 + 1e-9):
        raise ValueError("pp_h3 and pp_h4 must be valid probabilities summing to <= 1.")
    signal_mass = float(pp_h3 + pp_h4)
    powered = signal_mass >= min_signal_mass
    return {
        "pp_h3_plus_h4": signal_mass,
        "min_signal_mass": min_signal_mass,
        "adequately_powered": powered,
        "status": "COLOC_POWERED" if powered else "COLOC_UNDERPOWERED",
    }
