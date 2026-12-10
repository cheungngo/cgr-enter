"""Quarantined experimental diagnostics (excluded from top-level cgr_enter.__all__).

Every function in this module emits ExperimentalWarning and is NOT validated for inferential claims.
Use validated replacements in cgr_enter.hierarchical (`effective_num_tests_liji`, `coloc_power_check`)
and cgr_enter.geometry (`cross_ancestry_jaccard_nulls`, `rank1_effect_factorization_test`).
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Dict

import numpy as np

from cgr_enter.lifted import LiftedValue, MissingReason


class ExperimentalWarning(UserWarning):
    """Warning emitted whenever an unvalidated exploratory diagnostic is invoked."""


def glassy_ld_jamming_diagnostic(
    ld_matrix: np.ndarray,
    beta_sk_threshold: float = 1.0,
) -> Dict[str, Any]:
    """Exploratory spectral heuristic (excluded from top-level API; use effective_num_tests_liji)."""
    warnings.warn(
        "glassy_ld_jamming_diagnostic is experimental and scales with sqrt(m); "
        "use cgr_enter.effective_num_tests_liji for validated LD effective-test diagnostics.",
        ExperimentalWarning,
        stacklevel=2,
    )
    R = np.asarray(ld_matrix, dtype=float)
    m = R.shape[0]
    if m < 2:
        return {
            "beta_ld": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "jammed": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "exploratory_only": True,
        }
    off = R - np.eye(m)
    lam_max = float(np.max(np.linalg.eigvalsh(0.5 * (off + off.T))))
    beta_ld = lam_max / math.sqrt(m)
    return {
        "beta_ld": beta_ld,
        "beta_sk_threshold": beta_sk_threshold,
        "jammed": bool(beta_ld >= beta_sk_threshold),
        "exploratory_only": True,
    }


def holevo_coloc_capacity_diagnostic(
    n_eqtl: int,
    f_stat: float,
    h2_cis: float = 0.05,
) -> Dict[str, Any]:
    """Exploratory AWGN-inspired heuristic (excluded from top-level API; use coloc_power_check)."""
    warnings.warn(
        "holevo_coloc_capacity_diagnostic is experimental; use cgr_enter.coloc_power_check.",
        ExperimentalWarning,
        stacklevel=2,
    )
    snr = max(0.0, float(f_stat) * float(h2_cis))
    cap = 0.5 * math.log2(1.0 + snr)
    return {
        "capacity_bits": cap,
        "n_eqtl": n_eqtl,
        "exploratory_only": True,
    }


def cat0_excess_contraction(
    d_ref_a: float,
    d_ref_b: float,
    d_a_b: float,
    d_ref_mid: float,
    tol: float = 1e-9,
) -> Dict[str, Any]:
    """Descriptive CAT(0) midpoint comparison; raises ValueError if kappa_anc < -tol."""
    warnings.warn(
        "cat0_excess_contraction is a descriptive geometric summary only; "
        "use cgr_enter.cross_ancestry_jaccard_nulls for inferential cross-ancestry tests.",
        ExperimentalWarning,
        stacklevel=2,
    )
    euc_sq = 0.5 * (d_ref_a ** 2 + d_ref_b ** 2) - 0.25 * (d_a_b ** 2)
    if euc_sq < 0.0:
        return {
            "kappa_anc": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "d_euc_mid": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "regime": "DEGENERATE_COMPARISON",
            "exploratory_only": True,
        }
    d_euc_mid = math.sqrt(euc_sq)
    kappa = d_euc_mid - d_ref_mid
    if kappa < -tol:
        raise ValueError(f"INVALID_GEOMETRY: CAT(0) midpoint inequality violated (kappa={kappa:.3e}).")
    return {
        "kappa_anc": LiftedValue.observed(max(0.0, kappa)),
        "d_euc_mid": LiftedValue.observed(d_euc_mid),
        "regime": "CAT0_CONTRACTIVE" if kappa > tol else "EUCLIDEAN_FLAT",
        "exploratory_only": True,
    }
