"""M7: O(n log n) Kendall distance, unique-validated finite-depth RBO, EPICv2 raw/unique manifest pins, and legend parity."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import kendalltau

from cgr_enter.lifted import LiftedValue, MissingReason

PLATFORM_RAW_PROBES: Dict[str, Dict[str, Any]] = {
    "450K": {
        "raw_probes": 485512,
        "unique_loci": 485512,
        "manifest_version": "HumanMethylation450_15017482_v1-2",
    },
    "EPICv1": {
        "raw_probes": 865859,
        "unique_loci": 865859,
        "manifest_version": "MethylationEPIC_v-1-0_B4",
    },
    "EPICv2": {
        "raw_probes": 936990,
        "unique_loci": 930000,
        "manifest_version": "EPIC-8v2-0_A1",
    },
}

_EPICV2_SUFFIX_RE = re.compile(r"_(?:TC|BC)\d+$")


def collapse_epicv2_probe_id(probe_id: str) -> str:
    """Strip EPICv2 replicate suffixes (e.g., cg00000029_TC21 -> cg00000029)."""
    return _EPICV2_SUFFIX_RE.sub("", probe_id)


def normalized_kendall_distance(rank_a: Sequence[float], rank_b: Sequence[float]) -> LiftedValue:
    """O(n log n) normalized Kendall distance (1 - tau_b)/2 via scipy.stats.kendalltau (fixes §1.7)."""
    a = np.asarray(rank_a, dtype=float)
    b = np.asarray(rank_b, dtype=float)
    if len(a) < 2 or len(b) != len(a):
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    tau, _ = kendalltau(a, b, variant="b")
    if not math.isfinite(float(tau)):
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    return LiftedValue.observed(float(0.5 * (1.0 - float(tau))))


def finite_depth_rbo(list_a: Sequence[str], list_b: Sequence[str], p: float = 0.85) -> LiftedValue:
    """Normalized finite-depth Rank-Biased Overlap (effective depth ~ 1/(1-p)); validates item uniqueness."""
    if not (0.0 < p < 1.0):
        raise ValueError("p must lie strictly in (0, 1).")
    if len(list_a) != len(set(list_a)) or len(list_b) != len(set(list_b)):
        raise ValueError("finite_depth_rbo requires unique items in both ranked lists.")
    depth = min(len(list_a), len(list_b))
    if depth == 0:
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    seen_a: set[str] = set()
    seen_b: set[str] = set()
    weighted_sum = 0.0
    weight_norm = 0.0
    for d in range(1, depth + 1):
        seen_a.add(list_a[d - 1])
        seen_b.add(list_b[d - 1])
        overlap = len(seen_a & seen_b) / d
        w = p ** (d - 1)
        weighted_sum += w * overlap
        weight_norm += w
    return LiftedValue.observed(weighted_sum / weight_norm)


def _jaccard_sets(a: set[str], b: set[str]) -> LiftedValue:
    union = a | b
    if not union:
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    return LiftedValue.observed(len(a & b) / len(union))


def compute_rvw_sensitivity(
    scores_nominal: Mapping[str, float],
    scores_low: Mapping[str, float],
    scores_high: Mapping[str, float],
    top_k: Optional[int] = None,
    sensitivity_thresh: float = 0.15,
    min_jaccard: float = 0.75,
    rbo_p: float = 0.85,
) -> Dict[str, Any]:
    """Evaluate ranking stability across cutoff perturbations, reporting tie counts explicitly."""
    common = sorted(set(scores_nominal) & set(scores_low) & set(scores_high))
    if len(common) < 2:
        return {
            "rvw": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "min_jaccard": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "min_rbo": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "n_ties_nominal": 0,
            "cutoff_sensitive": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "flags": ("INSUFFICIENT_COMMON_ITEMS",),
        }

    k_eff = min(top_k, len(common)) if top_k is not None else max(1, len(common) // 2)
    nom_vals = [scores_nominal[g] for g in common]
    n_ties_nom = len(nom_vals) - len(set(nom_vals))

    ord_nom = sorted(common, key=lambda g: scores_nominal[g], reverse=True)
    ord_low = sorted(common, key=lambda g: scores_low[g], reverse=True)
    ord_high = sorted(common, key=lambda g: scores_high[g], reverse=True)

    kd_low = normalized_kendall_distance(nom_vals, [scores_low[g] for g in common])
    kd_high = normalized_kendall_distance(nom_vals, [scores_high[g] for g in common])
    rbo_low = finite_depth_rbo(ord_nom, ord_low, p=rbo_p)
    rbo_high = finite_depth_rbo(ord_nom, ord_high, p=rbo_p)
    jac_low = _jaccard_sets(set(ord_nom[:k_eff]), set(ord_low[:k_eff]))
    jac_high = _jaccard_sets(set(ord_nom[:k_eff]), set(ord_high[:k_eff]))

    if kd_low.is_missing or kd_high.is_missing or rbo_low.is_missing or rbo_high.is_missing:
        return {
            "rvw": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "min_jaccard": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "min_rbo": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "n_ties_nominal": n_ties_nom,
            "cutoff_sensitive": LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            "flags": ("DEGENERATE_RANK_TIES",),
        }

    assert kd_low.value is not None and kd_high.value is not None
    assert rbo_low.value is not None and rbo_high.value is not None
    assert jac_low.value is not None and jac_high.value is not None

    rvw_val = max(kd_low.value, kd_high.value)
    min_rbo_val = min(rbo_low.value, rbo_high.value)
    min_jac_val = min(jac_low.value, jac_high.value)
    flags: List[str] = []
    if rvw_val > sensitivity_thresh:
        flags.append("RVW_EXCEEDS_THRESHOLD")
    if min_jac_val < min_jaccard:
        flags.append("JACCARD_BELOW_MIN")
    if n_ties_nom > 0:
        flags.append("SCORE_TIES_BROKEN_LEXICOGRAPHICALLY")

    return {
        "rvw": LiftedValue.observed(rvw_val),
        "min_jaccard": LiftedValue.observed(min_jac_val),
        "min_rbo": LiftedValue.observed(min_rbo_val),
        "n_ties_nominal": n_ties_nom,
        "effective_rbo_depth": round(1.0 / (1.0 - rbo_p), 2),
        "low": {"kendall": kd_low, "rbo": rbo_low, "jaccard": jac_low},
        "high": {"kendall": kd_high, "rbo": rbo_high, "jaccard": jac_high},
        "cutoff_sensitive": bool(rvw_val > sensitivity_thresh or min_jac_val < min_jaccard),
        "flags": tuple(flags),
    }


def run_cutoff_sweep(
    score_fn: Callable[[float], Mapping[str, float]],
    nominal_cutoff: float,
    low_cutoff: float,
    high_cutoff: float,
    **kwargs: Any,
) -> Dict[str, Any]:
    s_nom = score_fn(nominal_cutoff)
    s_low = score_fn(low_cutoff)
    s_high = score_fn(high_cutoff)
    res = compute_rvw_sensitivity(s_nom, s_low, s_high, **kwargs)
    res["cutoffs"] = {"low": low_cutoff, "nominal": nominal_cutoff, "high": high_cutoff}
    return res


def check_probe_manifest(
    observed_probe_ids: Optional[Sequence[str]] = None,
    n_probes: Optional[int] = None,
    platform: str = "450K",
    qc_exclusions: Optional[Mapping[str, int]] = None,
    expected_probe_ids: Optional[Sequence[str]] = None,
    tolerance: int = 5000,
    collapse_epicv2_replicates: bool = True,
) -> Dict[str, Any]:
    """Validate methylation array probes using separate raw_probes vs. unique_loci counts for EPICv2."""
    if platform not in PLATFORM_RAW_PROBES:
        raise ValueError(f"Unsupported platform {platform!r}; expected one of {sorted(PLATFORM_RAW_PROBES)}.")
    meta = PLATFORM_RAW_PROBES[platform]
    base_total = int(
        meta["unique_loci"] if (platform == "EPICv2" and collapse_epicv2_replicates and observed_probe_ids is not None)
        else meta["raw_probes"]
    )
    excl_total = sum(int(v) for v in qc_exclusions.values()) if qc_exclusions else 0
    expected_count = base_total - excl_total

    if observed_probe_ids is not None:
        ids = (
            [collapse_epicv2_probe_id(pid) for pid in observed_probe_ids]
            if (platform == "EPICv2" and collapse_epicv2_replicates)
            else list(observed_probe_ids)
        )
        obs_set = set(ids)
        n_obs = len(obs_set)
        if expected_probe_ids is not None:
            exp_set = set(expected_probe_ids)
            missing = len(exp_set - obs_set)
            extra = len(obs_set - exp_set)
            passed = missing == 0 and extra == 0
            return {
                "passed": passed,
                "status": "MANIFEST_EXACT_PASS" if passed else "MANIFEST_ID_MISMATCH",
                "platform": platform,
                "manifest_version": meta["manifest_version"],
                "n_observed": n_obs,
                "n_missing_expected": missing,
                "n_unexpected_extra": extra,
            }
    elif n_probes is not None:
        n_obs = int(n_probes)
    else:
        raise ValueError("Provide either observed_probe_ids or n_probes.")

    if qc_exclusions is not None:
        passed = abs(n_obs - expected_count) <= tolerance
    else:
        passed = int(0.75 * base_total) <= n_obs <= base_total

    return {
        "passed": passed,
        "status": "PROBE_COUNT_PASS" if passed else "PROBE_COUNT_FAIL",
        "platform": platform,
        "manifest_version": meta["manifest_version"],
        "n_observed": n_obs,
        "expected_count": expected_count,
        "base_reference_count": base_total,
        "qc_exclusions_total": excl_total,
    }


def check_legend_mapping_parity(
    legend_map: Mapping[str, Tuple[str, str]],
    canonical_map: Mapping[str, Tuple[str, str]],
    check_order: bool = True,
) -> Dict[str, Any]:
    """Verify exact color/marker mapping, style uniqueness, and key order between figure legend and table."""
    mismatches: Dict[str, Any] = {}
    for k in set(legend_map) | set(canonical_map):
        if legend_map.get(k) != canonical_map.get(k):
            mismatches[k] = {"legend": legend_map.get(k), "canonical": canonical_map.get(k)}

    vals = list(legend_map.values())
    duplicate_styles = len(vals) != len(set(vals))
    order_match = (list(legend_map.keys()) == list(canonical_map.keys())) if check_order else True
    passed = (not mismatches) and (not duplicate_styles) and order_match
    return {
        "passed": passed,
        "mismatches": mismatches,
        "duplicate_styles": duplicate_styles,
        "order_match": order_match,
    }


# Backwards-compatible alias
assert_legend_mapping_parity = check_legend_mapping_parity
