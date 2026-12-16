"""CGR-03: Donor-aware paired inference, exact sign-flip tests, influence diagnostics, and donor manifest audit (cgr-enter v8.0.0)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from cgr_enter.lifted import BAR_INCREMENT


@dataclass(frozen=True)
class DonorManifestRecord:
    """Single sample record enforcing Donor > Visit > Biopsy > Library hierarchy."""

    cohort_id: str
    donor_id: str
    visit_id: str
    biopsy_id: str
    library_id: str
    condition: str = "UNSPECIFIED"
    identity_status: str = "VERIFIED"  # VERIFIED | INFERRED_REGEX | GSM_FALLBACK


@dataclass(frozen=True)
class DonorManifestAudit:
    """CGR-03 / E103-13 reconciliation of Donor > Visit > Biopsy > Library hierarchy."""

    n_records: int
    n_libraries: int
    n_biopsies: int
    n_visits: int
    n_verified_donors: int
    n_unverified_records: int
    n_gsm_fallback_records: int
    repeated_measure_donors: tuple[str, ...]
    blocked_library_fallback_ids: tuple[str, ...]
    passed: bool
    violations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_records": self.n_records,
            "n_libraries": self.n_libraries,
            "n_biopsies": self.n_biopsies,
            "n_visits": self.n_visits,
            "n_verified_donors": self.n_verified_donors,
            "n_unverified_records": self.n_unverified_records,
            "n_gsm_fallback_records": self.n_gsm_fallback_records,
            "repeated_measure_donors": list(self.repeated_measure_donors),
            "blocked_library_fallback_ids": list(self.blocked_library_fallback_ids),
            "passed": self.passed,
            "violations": list(self.violations),
        }


def audit_donor_manifest(
    records: Sequence[DonorManifestRecord],
    *,
    expected_donors: int | None = None,
) -> DonorManifestAudit:
    """Audit Donor > Visit > Biopsy > Library hierarchy and block GSM/library fallback inflation (E103-13)."""
    if len(records) == 0:
        return DonorManifestAudit(
            n_records=0,
            n_libraries=0,
            n_biopsies=0,
            n_visits=0,
            n_verified_donors=0,
            n_unverified_records=0,
            n_gsm_fallback_records=0,
            repeated_measure_donors=(),
            blocked_library_fallback_ids=(),
            passed=False,
            violations=("EMPTY_MANIFEST",),
        )

    violations: list[str] = []
    blocked_fallbacks: list[str] = []
    verified_donors: set[str] = set()
    libraries: set[str] = set()
    biopsies: set[str] = set()
    visits: set[str] = set()
    donor_library_counts: dict[str, int] = {}
    n_unverified = 0
    n_gsm_fallback = 0

    for rec in records:
        libraries.add(rec.library_id)
        biopsies.add(rec.biopsy_id)
        visits.add(f"{rec.donor_id}::{rec.visit_id}")

        is_gsm_like = rec.donor_id.upper().startswith("GSM") or rec.identity_status.upper() == "GSM_FALLBACK"
        is_library_copy = rec.donor_id == rec.library_id
        is_unverified = rec.identity_status.upper() != "VERIFIED"

        if is_gsm_like or is_library_copy:
            n_gsm_fallback += 1
            blocked_fallbacks.append(rec.library_id)
            violations.append(
                f"LIBRARY_TO_DONOR_FALLBACK_BLOCKED:{rec.library_id}->{rec.donor_id}"
            )
            if is_unverified:
                n_unverified += 1
            continue

        if is_unverified:
            n_unverified += 1
            violations.append(f"UNVERIFIED_DONOR_IDENTITY:{rec.library_id}:{rec.identity_status}")
            continue

        verified_donors.add(rec.donor_id)
        prev = donor_library_counts[rec.donor_id] if rec.donor_id in donor_library_counts else 0
        donor_library_counts[rec.donor_id] = prev + 1

    repeated = tuple(sorted(d for d, cnt in donor_library_counts.items() if cnt > 1))

    if expected_donors is not None and len(verified_donors) != expected_donors:
        violations.append(
            f"DONOR_COUNT_MISMATCH:verified={len(verified_donors)},expected={expected_donors}"
        )

    return DonorManifestAudit(
        n_records=len(records),
        n_libraries=len(libraries),
        n_biopsies=len(biopsies),
        n_visits=len(visits),
        n_verified_donors=len(verified_donors),
        n_unverified_records=n_unverified,
        n_gsm_fallback_records=n_gsm_fallback,
        repeated_measure_donors=repeated,
        blocked_library_fallback_ids=tuple(sorted(blocked_fallbacks)),
        passed=(len(violations) == 0),
        violations=tuple(violations),
    )


def effective_cluster_count(
    donor_counts: Mapping[str, int] | Sequence[int],
) -> float:
    """Compute Kish effective cluster count D_eff = (sum n_d)^2 / sum(n_d^2)."""
    counts = np.asarray(
        list(donor_counts.values()) if isinstance(donor_counts, Mapping) else list(donor_counts),
        dtype=np.float64,
    )
    if counts.size == 0 or np.any(counts < 0.0) or not np.all(np.isfinite(counts)):
        raise ValueError("donor_counts must be a non-empty collection of finite non-negative counts.")
    total = float(np.sum(counts))
    if total <= 0.0:
        return 0.0
    denom = float(np.sum(counts * counts))
    return (total * total) / denom


@dataclass(frozen=True)
class ExactSignFlipResult:
    """Exact 2^D donor sign-flip permutation test result (floor = 1 / 2^D)."""

    n_donors: int
    n_nonzero_donors: int
    n_configurations: int
    min_attainable_p: float
    observed_stat: float
    p_value: float
    alternative: str
    exact: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_donors": self.n_donors,
            "n_nonzero_donors": self.n_nonzero_donors,
            "n_configurations": self.n_configurations,
            "min_attainable_p": self.min_attainable_p,
            "observed_stat": self.observed_stat,
            "p_value": self.p_value,
            "alternative": self.alternative,
            "exact": self.exact,
        }


def exact_donor_signflip_test(
    donor_diffs: Sequence[float] | np.ndarray,
    *,
    alternative: str = "greater",
    max_exact_donors: int = 20,
    n_mc: int = 10000,
    seed: int = 42,
) -> ExactSignFlipResult:
    """Exact 2^D donor sign-flip test with strict resolution floor 1/2^D (CGR-03 / E103-15)."""
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("alternative must be 'greater', 'less', or 'two-sided'.")

    arr = np.asarray(donor_diffs, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("donor_diffs must be a non-empty 1D array of finite numbers.")

    nz = arr[np.abs(arr) > 1e-15]
    d_total = int(arr.size)
    d_nz = int(nz.size)
    obs = float(np.mean(arr))

    if d_nz == 0:
        return ExactSignFlipResult(
            n_donors=d_total,
            n_nonzero_donors=0,
            n_configurations=1,
            min_attainable_p=1.0,
            observed_stat=0.0,
            p_value=1.0,
            alternative=alternative,
            exact=True,
        )

    if d_nz <= max_exact_donors:
        n_cfg = 1 << d_nz
        # Enumerate all 2^D sign configurations in vectorized form
        idx = np.arange(n_cfg, dtype=np.uint32)[:, None]
        bits = (idx >> np.arange(d_nz, dtype=np.uint32)[None, :]) & 1
        signs = np.where(bits == 1, 1.0, -1.0)
        stats = (signs @ nz) / float(d_total)
        tol = 1e-12
        if alternative == "greater":
            extreme = int(np.sum(stats >= obs - tol))
            min_p = 1.0 / float(n_cfg)
        elif alternative == "less":
            extreme = int(np.sum(stats <= obs + tol))
            min_p = 1.0 / float(n_cfg)
        else:
            extreme = int(np.sum(np.abs(stats) >= abs(obs) - tol))
            min_p = min(1.0, 2.0 / float(n_cfg))
        pval = max(min_p, float(extreme) / float(n_cfg))
        return ExactSignFlipResult(
            n_donors=d_total,
            n_nonzero_donors=d_nz,
            n_configurations=n_cfg,
            min_attainable_p=min_p,
            observed_stat=obs,
            p_value=pval,
            alternative=alternative,
            exact=True,
        )

    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_mc, d_nz))
    stats = (signs @ nz) / float(d_total)
    tol = 1e-12
    if alternative == "greater":
        extreme = int(np.sum(stats >= obs - tol))
    elif alternative == "less":
        extreme = int(np.sum(stats <= obs + tol))
    else:
        extreme = int(np.sum(np.abs(stats) >= abs(obs) - tol))
    min_p = 1.0 / float(n_mc + 1)
    pval = float(extreme + 1) / float(n_mc + 1)
    return ExactSignFlipResult(
        n_donors=d_total,
        n_nonzero_donors=d_nz,
        n_configurations=n_mc,
        min_attainable_p=min_p,
        observed_stat=obs,
        p_value=pval,
        alternative=alternative,
        exact=False,
    )


@dataclass(frozen=True)
class DonorClusterIntervalResult:
    """Cluster-bootstrap confidence interval, explicitly separated from null p-values (E103-15)."""

    point_estimate: float
    ci_low: float
    ci_high: float
    alpha: float
    weighting: str
    n_donors: int
    n_bootstrap: int
    bootstrap_tail_fraction: float
    min_attainable_signflip_p: float
    is_null_p_value: bool = False
    resolution_warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "point_estimate": self.point_estimate,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "alpha": self.alpha,
            "weighting": self.weighting,
            "n_donors": self.n_donors,
            "n_bootstrap": self.n_bootstrap,
            "bootstrap_tail_fraction": self.bootstrap_tail_fraction,
            "min_attainable_signflip_p": self.min_attainable_signflip_p,
            "is_null_p_value": self.is_null_p_value,
            "resolution_warning": self.resolution_warning,
        }


def donor_cluster_interval(
    donor_diffs: Sequence[float] | np.ndarray,
    *,
    donor_counts: Sequence[int] | np.ndarray | None = None,
    weighting: str = "equal_donor",
    n_bootstrap: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> DonorClusterIntervalResult:
    """Compute donor-cluster bootstrap interval, explicitly separated from null p-values."""
    if weighting not in {"equal_donor", "cell_weighted"}:
        raise ValueError("weighting must be 'equal_donor' or 'cell_weighted'.")

    diffs = np.asarray(donor_diffs, dtype=np.float64)
    if diffs.ndim != 1 or diffs.size == 0 or not np.all(np.isfinite(diffs)):
        raise ValueError("donor_diffs must be a non-empty 1D array of finite numbers.")

    d_n = int(diffs.size)
    if weighting == "cell_weighted":
        if donor_counts is None:
            raise ValueError("donor_counts is required when weighting='cell_weighted'.")
        weights = np.asarray(donor_counts, dtype=np.float64)
        if weights.shape != diffs.shape or np.any(weights <= 0.0):
            raise ValueError("donor_counts must match donor_diffs shape with positive counts.")
        point = float(np.sum(weights * diffs) / np.sum(weights))
    else:
        weights = np.ones(d_n, dtype=np.float64)
        point = float(np.mean(diffs))

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d_n, size=(n_bootstrap, d_n))
    sampled_diffs = diffs[idx]
    if weighting == "cell_weighted":
        sampled_w = weights[idx]
        boot_est = np.sum(sampled_w * sampled_diffs, axis=1) / np.sum(sampled_w, axis=1)
    else:
        boot_est = np.mean(sampled_diffs, axis=1)

    ci_low = float(np.quantile(boot_est, alpha / 2.0))
    ci_high = float(np.quantile(boot_est, 1.0 - alpha / 2.0))
    tail_frac = float(1 + int(np.sum(boot_est <= 0.0))) / float(n_bootstrap + 1)

    n_nz = int(np.sum(np.abs(diffs) > 1e-15))
    min_sf_p = 1.0 / float(1 << n_nz) if n_nz <= 30 else 0.0
    warning: str | None = None
    if tail_frac < min_sf_p:
        warning = (
            f"Bootstrap tail fraction ({tail_frac:.6g}) exceeds exact donor sign-flip resolution "
            f"(min p = {min_sf_p:.6g} for D={n_nz}); do not interpret bootstrap tail fraction as a null p-value."
        )

    return DonorClusterIntervalResult(
        point_estimate=point,
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        weighting=weighting,
        n_donors=d_n,
        n_bootstrap=n_bootstrap,
        bootstrap_tail_fraction=tail_frac,
        min_attainable_signflip_p=min_sf_p,
        is_null_p_value=False,
        resolution_warning=warning,
    )


@dataclass(frozen=True)
class DonorInfluenceDiagnostics:
    """Leave-one-donor-out (LODO) influence and dominance diagnostics (CGR-03)."""

    n_donors: int
    effective_clusters: float
    max_donor_weight: float
    dominant_donor_id: str
    equal_donor_estimate: float
    cell_weighted_estimate: float
    lodo_equal_min: float
    lodo_equal_max: float
    lodo_weighted_min: float
    lodo_weighted_max: float
    lodo_estimates: dict[str, float]
    sign_reversal_on_lodo: bool
    influence_flags: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_donors": self.n_donors,
            "effective_clusters": self.effective_clusters,
            "max_donor_weight": self.max_donor_weight,
            "dominant_donor_id": self.dominant_donor_id,
            "equal_donor_estimate": self.equal_donor_estimate,
            "cell_weighted_estimate": self.cell_weighted_estimate,
            "lodo_equal_min": self.lodo_equal_min,
            "lodo_equal_max": self.lodo_equal_max,
            "lodo_weighted_min": self.lodo_weighted_min,
            "lodo_weighted_max": self.lodo_weighted_max,
            "lodo_estimates": dict(self.lodo_estimates),
            "sign_reversal_on_lodo": self.sign_reversal_on_lodo,
            "influence_flags": list(self.influence_flags),
        }


def donor_influence_diagnostics(
    donor_effects: Mapping[str, float],
    *,
    donor_counts: Mapping[str, int] | None = None,
    dominance_threshold: float = 0.35,
) -> DonorInfluenceDiagnostics:
    """Compute LODO sensitivity, max donor weight, effective cluster count, and influence flags."""
    if len(donor_effects) < 2:
        raise ValueError("At least 2 donors are required for leave-one-donor-out diagnostics.")

    donor_ids = list(donor_effects.keys())
    eff = np.array([float(donor_effects[d]) for d in donor_ids], dtype=np.float64)
    if not np.all(np.isfinite(eff)):
        raise ValueError("All donor effects must be finite.")

    if donor_counts is None:
        counts = np.ones(len(donor_ids), dtype=np.float64)
    else:
        counts = np.array([float(donor_counts[d]) for d in donor_ids], dtype=np.float64)
        if np.any(counts <= 0.0):
            raise ValueError("All donor_counts must be strictly positive.")

    total_c = float(np.sum(counts))
    weights = counts / total_c
    max_idx = int(np.argmax(weights))
    max_w = float(weights[max_idx])
    dom_id = donor_ids[max_idx]

    eq_est = float(np.mean(eff))
    wt_est = float(np.sum(weights * eff))
    d_eff = effective_cluster_count([int(round(c)) for c in counts])

    lodo_eq: list[float] = []
    lodo_wt: list[float] = []
    lodo_map: dict[str, float] = {}
    for i, did in enumerate(donor_ids):
        mask = np.ones(len(donor_ids), dtype=bool)
        mask[i] = False
        e_i = float(np.mean(eff[mask]))
        w_i = float(np.sum(counts[mask] * eff[mask]) / np.sum(counts[mask]))
        lodo_eq.append(e_i)
        lodo_wt.append(w_i)
        lodo_map[did] = w_i

    sign_rev = False
    if abs(eq_est) > 1e-12:
        sign_rev = any((x * eq_est) < 0.0 for x in lodo_eq)
    if abs(wt_est) > 1e-12:
        sign_rev = sign_rev or any((x * wt_est) < 0.0 for x in lodo_wt)

    flags: list[str] = []
    if max_w > dominance_threshold:
        flags.append(f"SINGLE_DONOR_DOMINANCE:{dom_id}:{max_w:.3f}")
    if sign_rev:
        flags.append("LODO_SIGN_REVERSAL")
    if d_eff < 0.5 * float(len(donor_ids)):
        flags.append("SEVERE_CLUSTER_IMBALANCE")

    return DonorInfluenceDiagnostics(
        n_donors=len(donor_ids),
        effective_clusters=d_eff,
        max_donor_weight=max_w,
        dominant_donor_id=dom_id,
        equal_donor_estimate=eq_est,
        cell_weighted_estimate=wt_est,
        lodo_equal_min=float(min(lodo_eq)),
        lodo_equal_max=float(max(lodo_eq)),
        lodo_weighted_min=float(min(lodo_wt)),
        lodo_weighted_max=float(max(lodo_wt)),
        lodo_estimates=lodo_map,
        sign_reversal_on_lodo=sign_rev,
        influence_flags=tuple(flags),
    )


@dataclass(frozen=True)
class DonorContrastResult:
    """Complete CGR-03 donor-aware contrast result separating equal-donor and cell-weighted estimands."""

    n_donors: int
    effective_clusters: float
    equal_donor_estimate: float
    cell_weighted_estimate: float
    signflip_test: ExactSignFlipResult
    equal_donor_interval: DonorClusterIntervalResult
    cell_weighted_interval: DonorClusterIntervalResult | None
    influence: DonorInfluenceDiagnostics
    donor_supported: bool
    cell_level_p: float | None
    pseudoreplication_flag: bool
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_donors": self.n_donors,
            "effective_clusters": self.effective_clusters,
            "equal_donor_estimate": self.equal_donor_estimate,
            "cell_weighted_estimate": self.cell_weighted_estimate,
            "signflip_test": self.signflip_test.to_dict(),
            "equal_donor_interval": self.equal_donor_interval.to_dict(),
            "cell_weighted_interval": (
                self.cell_weighted_interval.to_dict() if self.cell_weighted_interval is not None else None
            ),
            "influence": self.influence.to_dict(),
            "donor_supported": self.donor_supported,
            "cell_level_p": self.cell_level_p,
            "pseudoreplication_flag": self.pseudoreplication_flag,
            "bar_increment": self.bar_increment,
        }


def donor_paired_contrast(
    donor_effects: Mapping[str, float],
    *,
    donor_counts: Mapping[str, int] | None = None,
    alternative: str = "greater",
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    seed: int = 42,
    cell_level_p: float | None = None,
) -> DonorContrastResult:
    """Equal-donor paired contrast with exact sign-flip test, bootstrap CI, and LODO diagnostics."""
    donor_ids = list(donor_effects.keys())
    diffs = np.array([float(donor_effects[d]) for d in donor_ids], dtype=np.float64)
    counts_seq = [int(donor_counts[d]) for d in donor_ids] if donor_counts is not None else None

    sf = exact_donor_signflip_test(diffs, alternative=alternative, seed=seed)
    eq_ci = donor_cluster_interval(
        diffs,
        weighting="equal_donor",
        n_bootstrap=n_bootstrap,
        alpha=alpha,
        seed=seed,
    )
    wt_ci = (
        donor_cluster_interval(
            diffs,
            donor_counts=counts_seq,
            weighting="cell_weighted",
            n_bootstrap=n_bootstrap,
            alpha=alpha,
            seed=seed,
        )
        if counts_seq is not None
        else None
    )
    infl = donor_influence_diagnostics(donor_effects, donor_counts=donor_counts)

    donor_supported = bool(sf.p_value < alpha)
    pseudorep = bool(cell_level_p is not None and cell_level_p < alpha and not donor_supported)

    return DonorContrastResult(
        n_donors=len(donor_ids),
        effective_clusters=infl.effective_clusters,
        equal_donor_estimate=infl.equal_donor_estimate,
        cell_weighted_estimate=infl.cell_weighted_estimate,
        signflip_test=sf,
        equal_donor_interval=eq_ci,
        cell_weighted_interval=wt_ci,
        influence=infl,
        donor_supported=donor_supported,
        cell_level_p=cell_level_p,
        pseudoreplication_flag=pseudorep,
        bar_increment=BAR_INCREMENT,
    )


def donor_weighted_contrast(
    donor_effects: Mapping[str, float],
    donor_counts: Mapping[str, int],
    *,
    alternative: str = "greater",
    alpha: float = 0.05,
    n_bootstrap: int = 2000,
    seed: int = 42,
    cell_level_p: float | None = None,
) -> DonorContrastResult:
    """Cell-count-weighted donor contrast alongside equal-donor estimate and exact sign-flip test."""
    return donor_paired_contrast(
        donor_effects,
        donor_counts=donor_counts,
        alternative=alternative,
        alpha=alpha,
        n_bootstrap=n_bootstrap,
        seed=seed,
        cell_level_p=cell_level_p,
    )
