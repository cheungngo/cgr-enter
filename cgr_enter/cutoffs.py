"""
M7: Threshold Sensitivity (Jaccard, RBO, Attrition, Kendall tau) and Platform-Manifest Audits.

Fixes all v1.0 defects:
- Reports membership overlap (Jaccard), entrants/exits attrition, and Rank-Biased Overlap (RBO)
  alongside Kendall tau so high attrition with 2 shared genes can never masquerade as stability.
- Returns LiftedValue.missing(DEGENERATE_GEOMETRY) instead of 1.0 when Kendall tau is undefined.
- Replaces the hard 400,000 probe floor with platform-manifest + probe-ID reconciliation
  (450K, EPICv1, EPICv2) with documented QC exclusions.
- Validates full module_id -> (label, color) mapping parity and uniqueness.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Mapping, Optional, Sequence, Set, Tuple

from scipy import stats

from .lifted import LiftedValue, MissingReason

PLATFORM_RAW_PROBES: Dict[str, int] = {
    "450K": 485_512,
    "EPICv1": 865_918,
    "EPICv2": 937_690,
}

QC_EXPECTED_EXCLUSIONS: Dict[str, Dict[str, int]] = {
    "450K": {"raw": 0, "standard": 45_000},
    "EPICv1": {"raw": 0, "standard": 65_000},
    "EPICv2": {"raw": 0, "standard": 70_000},
}


def normalized_kendall_distance(rank_a: Sequence[float], rank_b: Sequence[float]) -> LiftedValue:
    """Normalized Kendall-tau distance 0.5 * (1 - tau); returns bot on undefined all-tied inputs."""
    if len(rank_a) < 2 or len(rank_a) != len(rank_b):
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    tau, _ = stats.kendalltau(rank_a, rank_b)
    if tau is None or math.isnan(float(tau)):
        return LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
    return LiftedValue.observed(float(0.5 * (1.0 - float(tau))))


def rank_biased_overlap(list_a: Sequence[str], list_b: Sequence[str], p: float = 0.85) -> float:
    """Finite-depth Rank-Biased Overlap (Webber et al. 2010) in [0, 1]."""
    k = min(len(list_a), len(list_b))
    if k == 0:
        return 0.0
    seen_a: Set[str] = set()
    seen_b: Set[str] = set()
    rbo = 0.0
    weight_sum = 0.0
    for d in range(1, k + 1):
        seen_a.add(list_a[d - 1])
        seen_b.add(list_b[d - 1])
        overlap = len(seen_a & seen_b) / d
        w = (1.0 - p) * (p ** (d - 1))
        rbo += w * overlap
        weight_sum += w
    return float(rbo / max(weight_sum, 1e-15))


def compute_rvw_sensitivity(
    scores_nominal: Mapping[str, float],
    scores_low: Mapping[str, float],
    scores_high: Mapping[str, float],
    sensitivity_thresh: float = 0.15,
    min_jaccard: float = 0.75,
    rbo_p: float = 0.85,
) -> Dict[str, Any]:
    """
    Comprehensive threshold sensitivity report combining Kendall-tau rank distance,
    Jaccard membership overlap, entrants/exits attrition, and RBO top-k stability.
    """
    nom_keys = set(scores_nominal.keys())
    nom_order = sorted(nom_keys, key=lambda g: (-scores_nominal[g], g))

    def _compare(other: Mapping[str, float]) -> Dict[str, Any]:
        oth_keys = set(other.keys())
        shared = sorted(nom_keys & oth_keys)
        union = nom_keys | oth_keys
        jacc = len(shared) / len(union) if union else 0.0
        entrants = len(oth_keys - nom_keys)
        exits = len(nom_keys - oth_keys)
        oth_order = sorted(oth_keys, key=lambda g: (-other[g], g))
        rbo = rank_biased_overlap(nom_order, oth_order, p=rbo_p)
        kdist = normalized_kendall_distance(
            [scores_nominal[g] for g in shared],
            [other[g] for g in shared],
        )
        return {
            "kendall_dist": kdist,
            "jaccard": float(jacc),
            "rbo": float(rbo),
            "n_shared": len(shared),
            "n_entrants": entrants,
            "n_exits": exits,
        }

    low_cmp = _compare(scores_low)
    high_cmp = _compare(scores_high)
    min_jacc_obs = min(low_cmp["jaccard"], high_cmp["jaccard"])
    min_rbo_obs = min(low_cmp["rbo"], high_cmp["rbo"])

    k_low = low_cmp["kendall_dist"]
    k_high = high_cmp["kendall_dist"]
    if k_low.is_missing or k_high.is_missing:
        rvw = LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY)
        rank_sensitive = True
    else:
        assert k_low.value is not None and k_high.value is not None
        rvw = LiftedValue.observed(max(k_low.value, k_high.value))
        rank_sensitive = rvw.value > sensitivity_thresh

    high_attrition = min_jacc_obs < min_jaccard
    flags = []
    if rank_sensitive:
        flags.append("RANK_SENSITIVE")
    if high_attrition:
        flags.append("HIGH_MEMBERSHIP_ATTRITION")

    return {
        "rvw": rvw.to_dict(),
        "min_jaccard": float(min_jacc_obs),
        "min_rbo": float(min_rbo_obs),
        "low": {**low_cmp, "kendall_dist": k_low.to_dict()},
        "high": {**high_cmp, "kendall_dist": k_high.to_dict()},
        "cutoff_sensitive": bool(flags),
        "flags": flags,
    }


def check_probe_manifest(
    observed_probe_ids: Optional[Sequence[str]] = None,
    n_probes: Optional[int] = None,
    platform: str = "450K",
    qc_profile: str = "standard",
    expected_probe_ids: Optional[Sequence[str]] = None,
    tolerance: int = 35_000,
) -> Dict[str, Any]:
    """
    Platform-manifest probe completeness audit (replaces blind 400k floor).
    When probe IDs are provided alongside a manifest, verifies exact ID membership and duplicates.
    """
    if platform not in PLATFORM_RAW_PROBES:
        raise ValueError(f"Unknown methylation platform '{platform}'")
    excl = QC_EXPECTED_EXCLUSIONS[platform].get(qc_profile, 0)
    expected_count = PLATFORM_RAW_PROBES[platform] - excl

    if observed_probe_ids is not None:
        obs_list = list(observed_probe_ids)
        n_obs = len(obs_list)
        n_unique = len(set(obs_list))
        n_dups = n_obs - n_unique
        if expected_probe_ids is not None:
            exp_set = set(expected_probe_ids)
            obs_set = set(obs_list)
            unexpected = len(obs_set - exp_set)
            missing = len(exp_set - obs_set)
            ok = (n_dups == 0) and (unexpected == 0) and (missing == 0)
            return {
                "passed": ok,
                "status": "PROBE_MANIFEST_VERIFIED" if ok else "PROBE_MANIFEST_MISMATCH",
                "platform": platform,
                "n_observed": n_obs,
                "n_duplicates": n_dups,
                "n_unexpected_ids": unexpected,
                "n_missing_ids": missing,
            }
        count_ok = (n_dups == 0) and (abs(n_obs - expected_count) <= tolerance)
        return {
            "passed": count_ok,
            "status": "PROBE_COUNT_PASS" if count_ok else "PROBE_COUNT_FAIL",
            "platform": platform,
            "qc_profile": qc_profile,
            "n_observed": n_obs,
            "expected_count": expected_count,
            "n_duplicates": n_dups,
        }

    if n_probes is None:
        raise ValueError("Provide either observed_probe_ids or n_probes")
    count_ok = abs(int(n_probes) - expected_count) <= tolerance
    return {
        "passed": count_ok,
        "status": "PROBE_COUNT_PASS" if count_ok else "PROBE_COUNT_FAIL",
        "platform": platform,
        "qc_profile": qc_profile,
        "n_observed": int(n_probes),
        "expected_count": expected_count,
        "note": "Count-only check; supply expected_probe_ids for full manifest reconciliation.",
    }


def assert_legend_mapping_parity(
    legend_map: Mapping[str, Tuple[str, str]],
    canonical_map: Mapping[str, Tuple[str, str]],
) -> Dict[str, Any]:
    """Check full module_id -> (label, color) mapping parity and uniqueness."""
    mismatches = {}
    for mid in sorted(set(legend_map.keys()) | set(canonical_map.keys())):
        if legend_map.get(mid) != canonical_map.get(mid):
            mismatches[mid] = {"legend": legend_map.get(mid), "canonical": canonical_map.get(mid)}
    dup_colors = len(legend_map) != len({v[1] for v in legend_map.values()})
    ok = (len(mismatches) == 0) and (not dup_colors)
    return {
        "passed": ok,
        "mismatches": mismatches,
        "duplicate_colors": dup_colors,
    }
