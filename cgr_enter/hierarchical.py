"""M5 (v6.0.0): Benjamini-Bogomolov (2014) selective inference with explicit within/between-family
dependence separation, triple-estimand FDR metrics (family, pooled, selective), prespecified family
audits, and validated Li-Ji effective test counts (fixes CGR-023, CGR-024, §23-§25).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set

import numpy as np

from cgr_enter.lifted import LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token


class WithinFamilyDependence(str, Enum):
    INDEPENDENT = "independent"
    PRDS = "prds"
    ARBITRARY = "arbitrary"
    UNKNOWN = "unknown"


class BetweenFamilyDependence(str, Enum):
    INDEPENDENT = "independent"
    DEPENDENT = "dependent"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class HypothesisFamilyAudit:
    family_id: str
    n_prespecified: int
    n_observed: int
    n_eligible: int
    n_tested: int
    n_missing: int
    n_invalid: int
    filtering_rule: str
    filtering_prespecified: bool
    correction_method: str
    correction_denominator: int
    hypothesis_universe_hash: str


def build_hypothesis_family_audit(
    family_id: str,
    hypothesis_ids: Sequence[str],
    *,
    observed_ids: Optional[Sequence[str]] = None,
    tested_ids: Optional[Sequence[str]] = None,
    n_invalid: int = 0,
    filtering_rule: str = "none",
    filtering_prespecified: bool = True,
    correction_method: str = "BH",
    correction_denominator: Optional[int] = None,
) -> HypothesisFamilyAudit:
    """Create a reproducible prespecified hypothesis-family audit record (§24.2)."""
    prespec = [str(h) for h in hypothesis_ids]
    obs = set(str(h) for h in (observed_ids if observed_ids is not None else prespec))
    tested = set(str(h) for h in (tested_ids if tested_ids is not None else obs))
    n_prespec = len(prespec)
    n_obs = len(obs & set(prespec))
    n_tested = len(tested & obs & set(prespec))
    n_missing = max(0, n_prespec - n_obs)
    denom = int(correction_denominator) if correction_denominator is not None else n_prespec
    h_hash = hashlib.sha256("\n".join(sorted(prespec)).encode("utf-8")).hexdigest()
    return HypothesisFamilyAudit(
        family_id=family_id,
        n_prespecified=n_prespec,
        n_observed=n_obs,
        n_eligible=n_obs,
        n_tested=n_tested,
        n_missing=n_missing,
        n_invalid=int(n_invalid),
        filtering_rule=filtering_rule,
        filtering_prespecified=bool(filtering_prespecified),
        correction_method=correction_method,
        correction_denominator=denom,
        hypothesis_universe_hash=h_hash,
    )


def _validate_q(name: str, q: float) -> float:
    if isinstance(q, bool) or not isinstance(q, (int, float)) or not math.isfinite(float(q)) or not (0.0 < float(q) <= 1.0):
        raise ValueError(f"{name} must be a finite float in (0, 1], got {q!r}.")
    return float(q)


def simes_p(pvals: Sequence[float]) -> float:
    """Simes (1986) combination p-value (valid under PRDS)."""
    p = np.sort(np.asarray(pvals, dtype=float))
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("simes_p requires a non-empty 1D sequence.")
    if np.any(~np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("All p-values must be finite and in [0, 1].")
    m = len(p)
    ranks = np.arange(1, m + 1, dtype=float)
    return float(min(1.0, float(np.min((m / ranks) * p))))


def bonferroni_family_p(pvals: Sequence[float]) -> float:
    """Bonferroni family p-value valid under arbitrary within-family dependence."""
    p = np.asarray(pvals, dtype=float)
    if p.ndim != 1 or len(p) == 0:
        raise ValueError("bonferroni_family_p requires a non-empty 1D sequence.")
    if np.any(~np.isfinite(p)) or np.any(p < 0.0) or np.any(p > 1.0):
        raise ValueError("All p-values must be finite and in [0, 1].")
    return float(min(1.0, len(p) * float(np.min(p))))


def bh_reject_mask(pvals: Sequence[float], q: float) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    if np.any(~np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("bh_reject_mask requires all p-values to be finite and in [0, 1].")
    m = len(p)
    if m == 0 or q <= 0.0:
        return np.zeros(m, dtype=bool)
    order = np.argsort(p)
    p_sorted = p[order]
    thresh = (np.arange(1, m + 1, dtype=float) / m) * q
    passed = np.flatnonzero(p_sorted <= thresh)
    mask = np.zeros(m, dtype=bool)
    if len(passed) > 0:
        mask[order[: int(passed[-1]) + 1]] = True
    return mask


def by_reject_mask(pvals: Sequence[float], q: float) -> np.ndarray:
    m = len(pvals)
    if m == 0:
        return np.zeros(0, dtype=bool)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1, dtype=float)))
    return bh_reject_mask(pvals, q / c_m)


def compute_hierarchical_fdr_metrics(
    discoveries: Mapping[str, Sequence[int]],
    true_signal_indices: Mapping[str, Sequence[int]],
    selected_blocks: Sequence[str],
) -> Dict[str, float]:
    """Compute all three hierarchical error estimands (§23.2, fixes CGR-024):
    - family_selection_fdp: V_family / max(R_family, 1)
    - pooled_hypothesis_fdp: (sum V_i) / max(sum R_i, 1)
    - average_selected_family_fdp: (1 / max(|S|, 1)) * sum_{i in S} (V_i / max(R_i, 1))
    """
    sel_list = list(selected_blocks)
    n_sel = len(sel_list)
    v_fam = 0
    for b in sel_list:
        if len(true_signal_indices.get(b, ())) == 0:
            v_fam += 1
    fam_fdp = float(v_fam) / float(max(n_sel, 1))

    tot_v = 0
    tot_r = 0
    sel_fdp_sum = 0.0
    for b in sel_list:
        disc_set: Set[int] = set(int(x) for x in discoveries.get(b, ()))
        true_set: Set[int] = set(int(x) for x in true_signal_indices.get(b, ()))
        r_i = len(disc_set)
        v_i = len(disc_set - true_set)
        tot_r += r_i
        tot_v += v_i
        sel_fdp_sum += float(v_i) / float(max(r_i, 1))

    pooled_fdp = float(tot_v) / float(max(tot_r, 1))
    selective_fdp = sel_fdp_sum / float(max(n_sel, 1))
    return {
        "family_selection_fdp": fam_fdp,
        "pooled_hypothesis_fdp": pooled_fdp,
        "average_selected_family_fdp": selective_fdp,
    }


def two_level_bb_select(
    within_block_pvals: Mapping[str, Optional[Sequence[float]]],
    q1: float = 0.05,
    q2: float = 0.05,
    dependence: str = "PRDS",
    block_screen_pvals: Optional[Mapping[str, float]] = None,
    *,
    between_family_dependence: BetweenFamilyDependence = BetweenFamilyDependence.INDEPENDENT,
) -> Dict[str, Any]:
    """Benjamini-Bogomolov (2014) two-level selective inference with explicit dependence separation (fixes CGR-023)."""
    q1_v = _validate_q("q1", q1)
    q2_v = _validate_q("q2", q2)
    if dependence not in ("PRDS", "ARBITRARY"):
        raise ValueError(f"dependence must be 'PRDS' or 'ARBITRARY', got {dependence!r}.")

    within_dep = WithinFamilyDependence.PRDS if dependence == "PRDS" else WithinFamilyDependence.ARBITRARY
    blocks = list(within_block_pvals.keys())
    L = len(blocks)
    if L == 0:
        raise ValueError("within_block_pvals must be non-empty.")

    if block_screen_pvals is not None:
        if set(block_screen_pvals.keys()) != set(blocks):
            raise ValueError(
                "block_screen_pvals must cover ALL blocks identically or be None (no mixed screen rules)."
            )

    screen_p: List[float] = []
    family_screen_method = "external" if block_screen_pvals is not None else (
        "simes" if dependence == "PRDS" else "bonferroni"
    )
    for b in blocks:
        if block_screen_pvals is not None:
            sp = float(block_screen_pvals[b])
            if not math.isfinite(sp) or not (0.0 <= sp <= 1.0):
                raise ValueError(f"Invalid block_screen_pvals[{b}] = {sp}")
            screen_p.append(sp)
        else:
            pv = within_block_pvals[b]
            if pv is None or len(pv) == 0:
                raise ValueError(f"Block {b} has no p-values for Level-1 screen.")
            screen_p.append(simes_p(pv) if dependence == "PRDS" else bonferroni_family_p(pv))

    sel_mask = bh_reject_mask(screen_p, q1_v) if dependence == "PRDS" else by_reject_mask(screen_p, q1_v)
    R = int(np.sum(sel_mask))
    q_within = float(q2_v * (R / L)) if R > 0 else 0.0

    block_status: Dict[str, str] = {}
    discoveries: Dict[str, List[int]] = {}
    selected_blocks: List[str] = []
    for b, is_sel in zip(blocks, sel_mask):
        if not is_sel:
            block_status[b] = "SCREENED_OUT"
            continue
        selected_blocks.append(b)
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

    guarantee = (
        "average_selective_fdr_assuming_independent_families"
        if between_family_dependence == BetweenFamilyDependence.INDEPENDENT
        else "unverified_under_between_family_dependence"
    )

    rubric = DocumentaryRubric(
        observed_metric=f"R={R}/{L},screen={family_screen_method},q_within={q_within:.4f}",
        basis_id="M5.BB14@v6",
        refusal_id="M5.R1@v6",
        separation_token=non_transfer_token("M5", dependence),
    )

    return {
        "n_blocks": L,
        "n_selected": R,
        "selected_blocks": selected_blocks,
        "q1_blocks": q1_v,
        "q2_within": q_within,
        "dependence_assumption": dependence,
        "within_family_dependence": within_dep.value,
        "between_family_dependence": between_family_dependence.value,
        "family_screen_method": family_screen_method,
        "block_status": block_status,
        "discoveries": discoveries,
        "guarantee": guarantee,
        "rubric": rubric.to_dict(),
    }


def effective_num_tests_liji(ld_matrix: np.ndarray, *, sym_tol: float = 1e-6) -> Dict[str, Any]:
    """Li & Ji (2005) effective number of tests with full matrix validation (§25)."""
    raw = np.asarray(ld_matrix, dtype=float)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] == 0 or not np.all(np.isfinite(raw)):
        miss = LiftedValue.missing(MissingReason.INVALID_CORRELATION_MATRIX)
        return {
            "m_eff": miss,
            "m_eff_raw": miss,
            "condition_number": miss,
            "minimum_eigenvalue": miss,
            "maximum_eigenvalue": miss,
            "indefinite_ld_flag": False,
            "matrix_valid": False,
            "interpretation_status": "INVALID_MATRIX",
            "n_variants": int(raw.shape[0]) if raw.ndim == 2 else 0,
        }
    m = raw.shape[0]
    asym = float(np.max(np.abs(raw - raw.T)))
    diag_err = float(np.max(np.abs(np.diag(raw) - 1.0)))
    R = 0.5 * (raw + raw.T)
    eigvals = np.linalg.eigvalsh(R)
    lam_min = float(np.min(eigvals))
    lam_max = float(np.max(eigvals))
    indef = bool(lam_min < -1e-8)
    matrix_valid = bool(asym <= sym_tol and diag_err <= 1e-3 and not indef)
    abs_eigs = np.abs(eigvals)
    m_eff_raw = float(np.sum((abs_eigs >= 1.0).astype(float) + (abs_eigs - np.floor(abs_eigs))))
    m_eff = min(float(m), m_eff_raw)
    min_pos = float(np.min(np.maximum(eigvals, 0.0)))
    cond = (
        LiftedValue.observed(float(np.max(abs_eigs) / min_pos))
        if min_pos > 1e-12
        else LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    )
    return {
        "m_eff": LiftedValue.observed(m_eff),
        "m_eff_raw": LiftedValue.observed(m_eff_raw),
        "condition_number": cond,
        "minimum_eigenvalue": LiftedValue.observed(lam_min),
        "maximum_eigenvalue": LiftedValue.observed(lam_max),
        "indefinite_ld_flag": indef,
        "matrix_valid": matrix_valid,
        "interpretation_status": "VALID_DIAGNOSTIC" if matrix_valid else "MATRIX_ASSUMPTIONS_VIOLATED",
        "n_variants": m,
    }


def coloc_power_check(
    pp_h3: float,
    pp_h4: float,
    min_signal_mass: float = 0.80,
    p1: float = 1e-4,
    p2: float = 1e-4,
    p12: float = 1e-5,
) -> Dict[str, Any]:
    """Coloc power check (PP.H3 + PP.H4 >= min_signal_mass) recording coloc priors (p1, p2, p12)."""
    if not (0.0 <= pp_h3 <= 1.0 and 0.0 <= pp_h4 <= 1.0) or (pp_h3 + pp_h4 > 1.0 + 1e-9):
        raise ValueError("pp_h3 and pp_h4 must be valid probabilities summing to <= 1.")
    signal_mass = float(pp_h3 + pp_h4)
    powered = signal_mass >= min_signal_mass
    return {
        "pp_h3_plus_h4": signal_mass,
        "min_signal_mass": min_signal_mass,
        "priors": {"p1": p1, "p2": p2, "p12": p12},
        "adequately_powered": powered,
        "status": "COLOC_POWERED" if powered else "COLOC_UNDERPOWERED",
    }
