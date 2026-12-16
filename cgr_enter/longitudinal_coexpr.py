"""CGR-04 & CGR-05: Longitudinal persistence, TOST equivalence, and donor-aware coexpression audit (cgr-enter v8.0.0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import stats

from cgr_enter.donor_inference import ExactSignFlipResult, exact_donor_signflip_test


class PersistenceEstimand(str, Enum):
    """Explicit persistence estimands preventing conflation of detection with stability or treatment causation (CGR-04)."""

    DETECTED_AT_FOLLOWUP = "detected"
    CROSS_SECTIONAL_DIFFERENCE = "cross_sectional"
    LONGITUDINAL_CHANGE = "longitudinal"
    EQUIVALENCE_WITHIN_MARGIN = "equivalence"
    TREATMENT_INTERACTION = "interaction"
    POST_TREATMENT_RECURRENCE = "recurrence"


@dataclass(frozen=True)
class TOSTEquivalenceResult:
    """Two One-Sided Tests (TOST) equivalence result enforcing ESI-006 / E103-18: nonsignificance is not stability."""

    n_units: int
    mean_diff: float
    se_diff: float
    lower_margin: float
    upper_margin: float
    p_lower: float
    p_upper: float
    tost_p: float
    diff_p: float
    alpha: float
    equivalent: bool
    status: str  # EQUIVALENT_WITHIN_MARGIN | DIFFERENT_BEYOND_ZERO | INCONCLUSIVE_NONSIGNIFICANT_NOT_STABLE

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_units": self.n_units,
            "mean_diff": self.mean_diff,
            "se_diff": self.se_diff,
            "lower_margin": self.lower_margin,
            "upper_margin": self.upper_margin,
            "p_lower": self.p_lower,
            "p_upper": self.p_upper,
            "tost_p": self.tost_p,
            "diff_p": self.diff_p,
            "alpha": self.alpha,
            "equivalent": self.equivalent,
            "status": self.status,
        }


def tost_equivalence_test(
    diffs: Sequence[float] | np.ndarray,
    *,
    lower_margin: float,
    upper_margin: float | None = None,
    alpha: float = 0.05,
) -> TOSTEquivalenceResult:
    """Perform paired donor-level TOST equivalence test.

    If standard difference test is nonsignificant (``diff_p >= alpha``) AND ``tost_p >= alpha``,
    returns ``status = 'INCONCLUSIVE_NONSIGNIFICANT_NOT_STABLE'`` and ``equivalent = False``
    (never promotes nonsignificance into stability; ESI-006 / E103-18).
    """
    arr = np.asarray(diffs, dtype=np.float64)
    if arr.ndim != 1 or arr.size < 2 or not np.all(np.isfinite(arr)):
        raise ValueError("diffs must be a 1D array of at least 2 finite values.")

    if upper_margin is None:
        if lower_margin <= 0.0:
            raise ValueError("When upper_margin is omitted, lower_margin must be a positive symmetric bound.")
        lo = -float(lower_margin)
        hi = float(lower_margin)
    else:
        lo = float(lower_margin)
        hi = float(upper_margin)
        if lo >= hi:
            raise ValueError("lower_margin must be strictly less than upper_margin.")

    n = int(arr.size)
    df = n - 1
    mean_d = float(np.mean(arr))
    sd_d = float(np.std(arr, ddof=1))
    se_d = sd_d / float(np.sqrt(n))

    if se_d <= 1e-15:
        inside = (lo < mean_d < hi)
        p_lo = 0.0 if mean_d > lo else 1.0
        p_hi = 0.0 if mean_d < hi else 1.0
        tost_p = max(p_lo, p_hi)
        diff_p = 1.0 if abs(mean_d) <= 1e-15 else 0.0
    else:
        t_lo = (mean_d - lo) / se_d
        t_hi = (mean_d - hi) / se_d
        p_lo = float(stats.t.sf(t_lo, df=df))
        p_hi = float(stats.t.cdf(t_hi, df=df))
        tost_p = max(p_lo, p_hi)
        t_diff = abs(mean_d) / se_d
        diff_p = float(2.0 * stats.t.sf(t_diff, df=df))
        inside = tost_p < alpha

    if inside and tost_p < alpha:
        status = "EQUIVALENT_WITHIN_MARGIN"
        equiv = True
    elif diff_p < alpha:
        status = "DIFFERENT_BEYOND_ZERO"
        equiv = False
    else:
        status = "INCONCLUSIVE_NONSIGNIFICANT_NOT_STABLE"
        equiv = False

    return TOSTEquivalenceResult(
        n_units=n,
        mean_diff=mean_d,
        se_diff=se_d,
        lower_margin=lo,
        upper_margin=hi,
        p_lower=p_lo,
        p_upper=p_hi,
        tost_p=tost_p,
        diff_p=diff_p,
        alpha=alpha,
        equivalent=equiv,
        status=status,
    )


@dataclass(frozen=True)
class PersistenceAssessment:
    """Structured persistence claim distinguishing detection, cross-sectional contrast, and equivalence."""

    estimand: PersistenceEstimand
    supported: bool
    stability_established: bool
    treatment_causation_established: bool
    tost_result: TOSTEquivalenceResult | None
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "estimand": self.estimand.value,
            "supported": self.supported,
            "stability_established": self.stability_established,
            "treatment_causation_established": self.treatment_causation_established,
            "tost_result": self.tost_result.to_dict() if self.tost_result is not None else None,
            "limitations": list(self.limitations),
        }


def evaluate_persistence(
    estimand: PersistenceEstimand,
    *,
    followup_detected: bool = False,
    tost_result: TOSTEquivalenceResult | None = None,
    has_longitudinal_pairing: bool = False,
    randomized_treatment: bool = False,
) -> PersistenceAssessment:
    """Evaluate a persistence claim without allowing detection or nonsignificance to claim stability/causation."""
    limitations: list[str] = []
    if not has_longitudinal_pairing:
        limitations.append("NO_LONGITUDINAL_DONOR_PAIRING")
    if not randomized_treatment:
        limitations.append("TREATMENT_CAUSATION_NOT_ESTABLISHED")

    if estimand is PersistenceEstimand.DETECTED_AT_FOLLOWUP:
        return PersistenceAssessment(
            estimand=estimand,
            supported=bool(followup_detected),
            stability_established=False,
            treatment_causation_established=False,
            tost_result=tost_result,
            limitations=tuple(limitations + ["DETECTION_DOES_NOT_ESTABLISH_STABILITY"]),
        )

    if estimand is PersistenceEstimand.EQUIVALENCE_WITHIN_MARGIN:
        if tost_result is None or not has_longitudinal_pairing:
            return PersistenceAssessment(
                estimand=estimand,
                supported=False,
                stability_established=False,
                treatment_causation_established=False,
                tost_result=tost_result,
                limitations=tuple(limitations + ["MISSING_TOST_OR_PAIRING"]),
            )
        return PersistenceAssessment(
            estimand=estimand,
            supported=tost_result.equivalent,
            stability_established=tost_result.equivalent,
            treatment_causation_established=False,
            tost_result=tost_result,
            limitations=tuple(limitations),
        )

    if estimand is PersistenceEstimand.TREATMENT_INTERACTION:
        supported = bool(randomized_treatment and has_longitudinal_pairing)
        return PersistenceAssessment(
            estimand=estimand,
            supported=supported,
            stability_established=False,
            treatment_causation_established=supported,
            tost_result=tost_result,
            limitations=tuple(limitations),
        )

    return PersistenceAssessment(
        estimand=estimand,
        supported=bool(followup_detected and has_longitudinal_pairing),
        stability_established=False,
        treatment_causation_established=False,
        tost_result=tost_result,
        limitations=tuple(limitations),
    )


class OrthogonalityClass(str, Enum):
    """CGR-05 classification of within-compartment gene coexpression."""

    DISJOINT_MARKER_DEFINITIONS = "DISJOINT_MARKER_DEFINITIONS"
    STATISTICAL_INDEPENDENCE = "STATISTICAL_INDEPENDENCE"
    CONDITIONAL_INDEPENDENCE = "CONDITIONAL_INDEPENDENCE"
    LOW_REDUNDANCY = "LOW_REDUNDANCY"
    POSITIVE_COEXPRESSION = "POSITIVE_COEXPRESSION"
    NEGATIVE_COEXPRESSION = "NEGATIVE_COEXPRESSION"
    FUNCTIONAL_INDEPENDENCE_NOT_TESTED = "FUNCTIONAL_INDEPENDENCE_NOT_TESTED"


@dataclass(frozen=True)
class DonorContingencyTable:
    """Donor-specific 2x2 detection contingency table."""

    donor_id: str
    n_both: int
    n_a_only: int
    n_b_only: int
    n_neither: int
    n_cells: int
    p_a: float
    p_b: float
    observed_joint: float
    expected_joint: float
    excess_joint: float
    odds_ratio: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "donor_id": self.donor_id,
            "n_both": self.n_both,
            "n_a_only": self.n_a_only,
            "n_b_only": self.n_b_only,
            "n_neither": self.n_neither,
            "n_cells": self.n_cells,
            "p_a": self.p_a,
            "p_b": self.p_b,
            "observed_joint": self.observed_joint,
            "expected_joint": self.expected_joint,
            "excess_joint": self.excess_joint,
            "odds_ratio": self.odds_ratio,
        }


@dataclass(frozen=True)
class CoexpressionAudit:
    """CGR-05 donor-aware within-compartment coexpression audit."""

    gene_a: str
    gene_b: str
    n_donors: int
    n_cells: int
    donor_specific_contingency_tables: tuple[DonorContingencyTable, ...]
    marginal_p_a: float
    marginal_p_b: float
    observed_joint_detection: float
    expected_joint_detection: float
    excess_joint_detection: float
    adjusted_odds_ratio: float
    donor_heterogeneity_i2: float
    depth_adjusted_association: float | None
    leave_one_donor_out_excess: tuple[float, float]
    donor_signflip_test: ExactSignFlipResult
    orthogonality_class: OrthogonalityClass
    functional_independence_status: str = OrthogonalityClass.FUNCTIONAL_INDEPENDENCE_NOT_TESTED.value

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_a": self.gene_a,
            "gene_b": self.gene_b,
            "n_donors": self.n_donors,
            "n_cells": self.n_cells,
            "donor_specific_contingency_tables": [
                t.to_dict() for t in self.donor_specific_contingency_tables
            ],
            "marginal_p_a": self.marginal_p_a,
            "marginal_p_b": self.marginal_p_b,
            "observed_joint_detection": self.observed_joint_detection,
            "expected_joint_detection": self.expected_joint_detection,
            "excess_joint_detection": self.excess_joint_detection,
            "adjusted_odds_ratio": self.adjusted_odds_ratio,
            "donor_heterogeneity_i2": self.donor_heterogeneity_i2,
            "depth_adjusted_association": self.depth_adjusted_association,
            "leave_one_donor_out_excess": list(self.leave_one_donor_out_excess),
            "donor_signflip_test": self.donor_signflip_test.to_dict(),
            "orthogonality_class": self.orthogonality_class.value,
            "functional_independence_status": self.functional_independence_status,
        }


def audit_coexpression(
    gene_a_pos: Sequence[bool] | np.ndarray,
    gene_b_pos: Sequence[bool] | np.ndarray,
    donor_ids: Sequence[str],
    *,
    gene_a_name: str = "GENE_A",
    gene_b_name: str = "GENE_B",
    depth: Sequence[float] | np.ndarray | None = None,
    alpha: float = 0.05,
) -> CoexpressionAudit:
    """Compute donor-specific 2x2 contingency tables, expected vs observed joint detection,
    excess joint detection, Mantel-Haenszel OR, heterogeneity, and orthogonality classification.
    """
    a = np.asarray(gene_a_pos, dtype=bool)
    b = np.asarray(gene_b_pos, dtype=bool)
    donors = list(donor_ids)
    n_cells = int(a.size)
    if b.size != n_cells or len(donors) != n_cells or n_cells == 0:
        raise ValueError("gene_a_pos, gene_b_pos, and donor_ids must have equal non-zero length.")

    unique_donors = sorted(set(donors))
    tables: list[DonorContingencyTable] = []
    mh_num = 0.0
    mh_den = 0.0
    log_ors: list[float] = []
    log_or_vars: list[float] = []
    donor_excess: list[float] = []

    for did in unique_donors:
        idx = np.array([d == did for d in donors], dtype=bool)
        ad = a[idx]
        bd = b[idx]
        nd = int(ad.size)
        n11 = int(np.sum(ad & bd))
        n10 = int(np.sum(ad & (~bd)))
        n01 = int(np.sum((~ad) & bd))
        n00 = int(np.sum((~ad) & (~bd)))

        pa = float(n11 + n10) / float(nd)
        pb = float(n11 + n01) / float(nd)
        obs_j = float(n11) / float(nd)
        exp_j = pa * pb
        exc_j = obs_j - exp_j

        # Haldane-Anscombe 0.5 continuity correction for per-donor log-OR variance
        or_val = float((n11 + 0.5) * (n00 + 0.5)) / float((n10 + 0.5) * (n01 + 0.5))
        var_lor = (1.0 / (n11 + 0.5)) + (1.0 / (n10 + 0.5)) + (1.0 / (n01 + 0.5)) + (1.0 / (n00 + 0.5))
        log_ors.append(float(np.log(or_val)))
        log_or_vars.append(float(var_lor))
        donor_excess.append(exc_j)

        mh_num += float(n11 * n00) / float(nd)
        mh_den += float(n10 * n01) / float(nd)

        tables.append(
            DonorContingencyTable(
                donor_id=did,
                n_both=n11,
                n_a_only=n10,
                n_b_only=n01,
                n_neither=n00,
                n_cells=nd,
                p_a=pa,
                p_b=pb,
                observed_joint=obs_j,
                expected_joint=exp_j,
                excess_joint=exc_j,
                odds_ratio=or_val,
            )
        )

    marg_a = float(np.mean(a))
    marg_b = float(np.mean(b))
    obs_joint = float(np.mean(a & b))
    exp_joint = marg_a * marg_b
    exc_joint = obs_joint - exp_joint

    if mh_den > 1e-12:
        adj_or = mh_num / mh_den
    else:
        adj_or = float(np.exp(np.mean(log_ors)))

    # Cochran's Q and I^2 across donor log-ORs
    k_d = len(tables)
    if k_d >= 2:
        w = np.array([1.0 / v for v in log_or_vars], dtype=np.float64)
        lor_arr = np.array(log_ors, dtype=np.float64)
        mu = float(np.sum(w * lor_arr) / np.sum(w))
        q_stat = float(np.sum(w * (lor_arr - mu) ** 2))
        df_q = float(k_d - 1)
        i2 = max(0.0, (q_stat - df_q) / q_stat) if q_stat > df_q else 0.0
    else:
        i2 = 0.0

    # Optional depth-adjusted partial correlation
    depth_adj: float | None = None
    if depth is not None:
        dep = np.asarray(depth, dtype=np.float64)
        if dep.shape[0] != n_cells or not np.all(np.isfinite(dep)):
            raise ValueError("depth must match cell count and contain finite values.")
        x_d = np.column_stack([np.ones(n_cells), dep])
        coef_a, _, _, _ = np.linalg.lstsq(x_d, a.astype(np.float64), rcond=None)
        coef_b, _, _, _ = np.linalg.lstsq(x_d, b.astype(np.float64), rcond=None)
        ra = a.astype(np.float64) - x_d @ coef_a
        rb = b.astype(np.float64) - x_d @ coef_b
        denom = float(np.linalg.norm(ra) * np.linalg.norm(rb))
        depth_adj = float(np.dot(ra, rb) / denom) if denom > 1e-12 else 0.0

    # Leave-one-donor-out excess range
    if k_d >= 2:
        lodo_vals = [
            float(np.mean([donor_excess[j] for j in range(k_d) if j != i]))
            for i in range(k_d)
        ]
        lodo_range = (float(min(lodo_vals)), float(max(lodo_vals)))
    else:
        lodo_range = (donor_excess[0], donor_excess[0])

    sf = exact_donor_signflip_test(donor_excess, alternative="two-sided")

    # Classify orthogonality
    if obs_joint == 0.0:
        ortho = OrthogonalityClass.DISJOINT_MARKER_DEFINITIONS
    elif sf.p_value < alpha and float(np.mean(donor_excess)) > 0.0:
        ortho = OrthogonalityClass.POSITIVE_COEXPRESSION
    elif sf.p_value < alpha and float(np.mean(donor_excess)) < 0.0:
        ortho = OrthogonalityClass.NEGATIVE_COEXPRESSION
    elif depth_adj is not None and abs(depth_adj) < 0.05:
        ortho = OrthogonalityClass.CONDITIONAL_INDEPENDENCE
    elif abs(exc_joint) < 0.02:
        ortho = OrthogonalityClass.STATISTICAL_INDEPENDENCE
    else:
        ortho = OrthogonalityClass.LOW_REDUNDANCY

    return CoexpressionAudit(
        gene_a=gene_a_name,
        gene_b=gene_b_name,
        n_donors=k_d,
        n_cells=n_cells,
        donor_specific_contingency_tables=tuple(tables),
        marginal_p_a=marg_a,
        marginal_p_b=marg_b,
        observed_joint_detection=obs_joint,
        expected_joint_detection=exp_joint,
        excess_joint_detection=exc_joint,
        adjusted_odds_ratio=adj_or,
        donor_heterogeneity_i2=i2,
        depth_adjusted_association=depth_adj,
        leave_one_donor_out_excess=lodo_range,
        donor_signflip_test=sf,
        orthogonality_class=ortho,
        functional_independence_status=OrthogonalityClass.FUNCTIONAL_INDEPENDENCE_NOT_TESTED.value,
    )
