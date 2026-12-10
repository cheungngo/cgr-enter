"""
M5: Two-Level Benjamini-Bogomolov (2014) Hierarchical FDR, Glassy-LD Jamming,
    and Holevo/Hellinger Colocalization Capacity Diagnostics.

Fixes all v1.0 defects (C6):
- Replaces uncorrected per-block Level-1 threshold with Simes block p-values + BH at q1.
- Removes false `amplification_factor` and `sfdr_upper_bound = alpha1 + alpha2`.
- Explicitly separates `SCREENED_OUT`, `SELECTED_NOT_TESTED`, and `TESTED_NO_REJECTIONS`.
- Keeps Bayesian posterior quantities (PIP, PP.H4) strictly outside frequentist BH testing.
- Adds exploratory Glassy-LD Jamming diagnostic (Oai227-A / Oai-234 / Oai-222) and
  finite-sample Holevo/Hellinger colocalization capacity diagnostic (Oai119-A / Oai276-A).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np

from .rubric import DocumentaryRubric, non_transfer_token


def simes_p(pvals: Sequence[float]) -> float:
    p = np.asarray(pvals, dtype=float)
    if len(p) == 0 or not np.all(np.isfinite(p)) or np.any((p < 0.0) | (p > 1.0)):
        raise ValueError("simes_p requires non-empty finite p-values in [0, 1]")
    p_sorted = np.sort(p)
    m = len(p_sorted)
    return float(min(1.0, np.min(m * p_sorted / np.arange(1, m + 1))))


def bh_reject_mask(pvals: Sequence[float], q: float) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=bool)
    order = np.argsort(p)
    ranked = p[order]
    thresh = (np.arange(1, m + 1) / m) * q
    passing = np.nonzero(ranked <= thresh)[0]
    mask = np.zeros(m, dtype=bool)
    if len(passing) > 0:
        mask[order[: int(passing[-1]) + 1]] = True
    return mask


def by_reject_mask(pvals: Sequence[float], q: float) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    if m == 0:
        return np.array([], dtype=bool)
    c_m = float(np.sum(1.0 / np.arange(1, m + 1)))
    return bh_reject_mask(p, q / c_m)


def two_level_bb_select(
    within_block_pvals: Mapping[str, Optional[Sequence[float]]],
    q1: float = 0.05,
    q2: float = 0.05,
    dependence: str = "PRDS",
    block_screen_pvals: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """
    Two-level Benjamini-Bogomolov (2014) hierarchical FDR selection on independent LD blocks.
    - Level 1: Simes block p-value (or explicit `block_screen_pvals`), selected by BH at q1.
    - Level 2: Within each selected block, apply BH (PRDS) or BY (arbitrary dependence) at
      q2_within = q2 * (|A1| / L).
    - Explicitly distinguishes SCREENED_OUT, SELECTED_NOT_TESTED, TESTED_NO_REJECTIONS, and DISCOVERED.
    """
    blocks = sorted(within_block_pvals.keys())
    L = len(blocks)
    if L == 0:
        return {
            "n_blocks": 0,
            "n_selected": 0,
            "q2_within": None,
            "block_status": {},
            "discoveries": {},
            "guarantee": "EMPTY_INPUT",
        }

    pb = np.empty(L, dtype=float)
    for idx, b in enumerate(blocks):
        if block_screen_pvals is not None and b in block_screen_pvals:
            val = float(block_screen_pvals[b])
            if not math.isfinite(val) or not (0.0 <= val <= 1.0):
                raise ValueError(f"Invalid block screen p-value for {b}: {val}")
            pb[idx] = val
        else:
            p_arr = within_block_pvals[b]
            if p_arr is None or len(p_arr) == 0:
                raise ValueError(f"Block {b} has no p-values for Level-1 Simes screen")
            pb[idx] = simes_p(p_arr)

    sel_mask = bh_reject_mask(pb, q1)
    R = int(np.sum(sel_mask))

    if R == 0:
        return {
            "n_blocks": L,
            "n_selected": 0,
            "q1_blocks": q1,
            "q2_within": None,
            "block_status": {b: "SCREENED_OUT" for b in blocks},
            "discoveries": {},
            "guarantee": "Block-level FDR <= q1; no blocks selected at Level 1.",
        }

    q2_within = float(q2 * (R / L))
    proc = bh_reject_mask if dependence.upper() == "PRDS" else by_reject_mask
    block_status: Dict[str, str] = {}
    discoveries: Dict[str, List[int]] = {}

    for b, selected in zip(blocks, sel_mask):
        if not selected:
            block_status[b] = "SCREENED_OUT"
            continue
        p_within = within_block_pvals[b]
        if p_within is None or len(p_within) == 0:
            block_status[b] = "SELECTED_NOT_TESTED"
            continue
        arr = np.asarray(p_within, dtype=float)
        if not np.all(np.isfinite(arr)) or np.any((arr < 0.0) | (arr > 1.0)):
            raise ValueError(f"Block {b} contains non-finite or out-of-range p-values")
        rej = np.nonzero(proc(arr, q2_within))[0].tolist()
        if rej:
            block_status[b] = "DISCOVERED"
            discoveries[b] = rej
        else:
            block_status[b] = "TESTED_NO_REJECTIONS"

    rubric = DocumentaryRubric(
        observed_metric=f"L={L}, selected={R}, q2_within={q2_within:.4g}, blocks_with_hits={len(discoveries)}",
        declared_basis="M5 Two-Level Benjamini-Bogomolov (2014) Hierarchical FDR",
        refusal_phrase="Guarantee applies ONLY to frequentist p-values under independent blocks; Bayesian PIP/PP.H4 are separate.",
        separation_edge=non_transfer_token("M5", "Hierarchical screening does not alter locus PP.H4"),
    )
    return {
        "n_blocks": L,
        "n_selected": R,
        "q1_blocks": q1,
        "q2_within": q2_within,
        "dependence_assumption": dependence.upper(),
        "block_status": block_status,
        "discoveries": discoveries,
        "guarantee": "Block-level FDR <= q1; E[avg selected-family FDP] <= q2 (BB2014, independent blocks).",
        "rubric": rubric.to_dict(),
    }


def glassy_ld_jamming_diagnostic(
    ld_matrix: np.ndarray,
    beta_sk_threshold: float = 1.0,
) -> Dict[str, Any]:
    """
    Exploratory Glassy-LD Jamming diagnostic inspired by Oai227-A (SK phase transition),
    Oai-234 (Ising spin-glass pressure), and Oai-222 (microscopic jamming).
    Computes normalized off-diagonal spectral excess beta_LD = lambda_max(R - I) / sqrt(m).
    """
    R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
    m = R.shape[0]
    if m < 2 or R.shape != (m, m):
        raise ValueError("ld_matrix must be square with m >= 2")
    eigvals = np.linalg.eigvalsh(R - np.eye(m))
    lam_max = float(np.max(eigvals))
    beta_ld = float(lam_max / math.sqrt(m))
    jammed = beta_ld > beta_sk_threshold
    return {
        "beta_ld": beta_ld,
        "beta_sk_threshold": beta_sk_threshold,
        "status": "GLASSY_LD_JAMMED" if jammed else "UNJAMMED_REGIME",
        "jammed": jammed,
        "note": "Exploratory spectral diagnostic flagging dense LD blocks (e.g., 6p21, 3p21) where credible sets fracture.",
    }


def holevo_coloc_capacity_diagnostic(
    n_eqtl: int,
    f_stat: float,
    h2_cis: float = 0.05,
) -> Dict[str, Any]:
    """
    Exploratory finite-sample colocalization information-capacity diagnostic inspired by
    Oai119-A (finite Hellinger) and Oai276-A (one-use Holevo capacity).
    Estimates Gaussian channel mutual-information ceiling 0.5 * log2(1 + F_eff) to distinguish
    information-starved eQTL panels from well-powered biological nulls.
    """
    if n_eqtl <= 0 or not math.isfinite(f_stat) or f_stat < 0.0:
        raise ValueError("n_eqtl must be > 0 and f_stat finite >= 0")
    cap_bits = float(0.5 * math.log2(1.0 + f_stat * min(1.0, max(h2_cis, 1e-4) * n_eqtl / 100.0)))
    starved = cap_bits < 1.0
    return {
        "capacity_bits": cap_bits,
        "status": "INFORMATION_STARVED" if starved else "ADEQUATE_CHANNEL_CAPACITY",
        "starved": starved,
    }
