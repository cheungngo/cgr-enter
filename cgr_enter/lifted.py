"""M6 (v6.0.0): Reason-preserving LiftedValue algebra, multidimensional H0/H1/H2 evidence model,
and strictly fail-closed promotion gate (fixes CGR-001, CGR-002, CGR-003, CGR-004, CGR-032).
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from enum import Enum
from typing import (
    Any,
    Collection,
    Dict,
    Final,
    FrozenSet,
    Generic,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
)

from cgr_enter._version import EVIDENCE_POLICY_VERSION
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token

T = TypeVar("T")

BAR_INCREMENT: Final[int] = 0
STANDING_LOCK_NOTE: Final[str] = (
    "BAR_INCREMENT=0: GeneticTier and ClinicalEvidenceRecord are separate types; "
    "Association != Colocalization != Causal Mechanism != Clinical Efficacy."
)


class MissingReason(str, Enum):
    DEGENERATE_VARIANCE = "DEGENERATE_VARIANCE"
    INSUFFICIENT_OVERLAP = "INSUFFICIENT_OVERLAP"
    MISSING_INSTRUMENT = "MISSING_INSTRUMENT"
    NOT_PROFILED = "NOT_PROFILED"
    UNINSTRUMENTED = "UNINSTRUMENTED"
    PENDING_EXTERNAL = "PENDING_EXTERNAL"
    LD_UNRESOLVED = "LD_UNRESOLVED"
    CONE_DISCORDANT = "CONE_DISCORDANT"
    DEGENERATE_GEOMETRY = "DEGENERATE_GEOMETRY"
    QC_FAIL = "QC_FAIL"
    INVALID_INPUT = "INVALID_INPUT"
    LOW_COVERAGE = "LOW_COVERAGE"
    NOT_COMPUTED = "NOT_COMPUTED"
    PSEUDOREPLICATION = "PSEUDOREPLICATION"
    DIVISION_BY_ZERO = "DIVISION_BY_ZERO"
    UNDERPOWERED_HEIDI = "UNDERPOWERED_HEIDI"
    # Harmonized cross-repo members/aliases (enter-twas parity)
    NOT_EVALUATED = "NOT_EVALUATED"
    LD_MISMATCH_QUARANTINED = "LD_MISMATCH_QUARANTINED"
    PALINDROMIC_DROPPED = "PALINDROMIC_DROPPED"
    WEIGHT_FIT_FAILED = "WEIGHT_FIT_FAILED"
    UNMEASURED_LAYER = "UNMEASURED_LAYER"
    UNDERPOWERED_REFERENCE = "UNDERPOWERED_REFERENCE"
    DELETION_TRACE_FAILURE = "DELETION_TRACE_FAILURE"
    GLASSY_LD_JAMMING = "GLASSY_LD_JAMMING"
    CAPACITY_REFUSAL = "CAPACITY_REFUSAL"
    INSUFFICIENT_INSTRUMENTS = "INSUFFICIENT_INSTRUMENTS"
    CONE_DISCORDANCE = "CONE_DISCORDANT"
    # v6.0.0 expanded taxonomy (§8.2)
    RANK_DEFICIENT = "RANK_DEFICIENT"
    NONCONVERGED = "NONCONVERGED"
    ZERO_STANDARD_ERROR = "ZERO_STANDARD_ERROR"
    DEGENERATE_BOOTSTRAP = "DEGENERATE_BOOTSTRAP"
    INSUFFICIENT_CLUSTERS = "INSUFFICIENT_CLUSTERS"
    HYPOTHESIS_FAMILY_INCOMPLETE = "HYPOTHESIS_FAMILY_INCOMPLETE"
    DONOR_ID_UNAVAILABLE = "DONOR_ID_UNAVAILABLE"
    SECTION_MAPPING_UNRESOLVED = "SECTION_MAPPING_UNRESOLVED"
    INVALID_TISSUE_GEOMETRY = "INVALID_TISSUE_GEOMETRY"
    COVARIANCE_UNVERIFIED = "COVARIANCE_UNVERIFIED"
    INVALID_CORRELATION_MATRIX = "INVALID_CORRELATION_MATRIX"
    RESIDUALIZATION_UNAVAILABLE = "RESIDUALIZATION_UNAVAILABLE"
    OVERLAP_UNKNOWN = "OVERLAP_UNKNOWN"
    RANK_UNIDENTIFIABLE = "RANK_UNIDENTIFIABLE"
    INVALID_WEIGHT_SPECTRUM = "INVALID_WEIGHT_SPECTRUM"
    INVALID_CORRELATION_DOMAIN = "INVALID_CORRELATION_DOMAIN"
    BACKEND_UNAVAILABLE = "BACKEND_UNAVAILABLE"
    BACKEND_INCOMPATIBLE = "BACKEND_INCOMPATIBLE"
    PROMOTION_POLICY_UNRESOLVED = "PROMOTION_POLICY_UNRESOLVED"
    REFERENCE_NOT_EVALUATED = "REFERENCE_NOT_EVALUATED"
    PANEL_COVERAGE_INSUFFICIENT = "PANEL_COVERAGE_INSUFFICIENT"
    CONFOUNDER_MISSING = "CONFOUNDER_MISSING"


class EvidenceStatus(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    UNKNOWN = "unknown"
    INVALID = "invalid"


class ReplicationRequirement(str, Enum):
    NOT_REQUIRED = "not_required"
    REQUIRED = "required"
    POLICY_UNAVAILABLE = "policy_unavailable"
    SUBJECT_UNRESOLVED = "subject_unresolved"


class ReplicationIndependence(str, Enum):
    INDEPENDENT_REPLICATION = "INDEPENDENT_REPLICATION"
    PARTIAL_OVERLAP = "PARTIAL_OVERLAP"
    OVERLAP_UNKNOWN = "OVERLAP_UNKNOWN"
    SAME_SOURCE_REANALYSIS = "SAME_SOURCE_REANALYSIS"
    TECHNICAL_REPLICATION = "TECHNICAL_REPLICATION"
    NONREPLICATION = "NONREPLICATION"


class StatisticalValidity(str, Enum):
    NOT_EVALUATED = "not_evaluated"
    INVALID = "invalid"
    ESTIMATED = "estimated"
    ESTIMATED_UNSTABLE = "estimated_unstable"
    CALIBRATED = "calibrated"


class MethodValidation(str, Enum):
    UNVALIDATED = "unvalidated"
    INTERNAL_TESTED = "internal_tested"
    REFERENCE_VERIFIED = "reference_verified"
    SIMULATION_CALIBRATED = "simulation_calibrated"
    EXTERNALLY_REPLICATED = "externally_replicated"


class EvidenceScope(str, Enum):
    DESCRIPTIVE = "descriptive"
    ASSOCIATION = "association"
    CONDITIONAL_ASSOCIATION = "conditional_association"
    COLOCALIZATION_CRITERIA = "colocalization_criteria"
    SPATIAL_CONTRAST = "spatial_contrast"
    COMPUTATIONAL_SIGNATURE = "computational_signature"
    EXPERIMENTAL_DIAGNOSTIC = "experimental_diagnostic"


class HeidiStatus(str, Enum):
    HEIDI_NOT_REJECTED = "HEIDI_NOT_REJECTED"
    HEIDI_REJECTED = "HEIDI_REJECTED"
    HEIDI_UNDERPOWERED = "HEIDI_UNDERPOWERED"
    HEIDI_UNAVAILABLE = "HEIDI_UNAVAILABLE"


class ResultStatus(str, Enum):
    OBSERVED = "OBSERVED"
    MISSING = "MISSING"
    INVALID = "INVALID"
    DEGENERATE = "DEGENERATE"
    NONCONVERGED = "NONCONVERGED"


class GeneticTier(str, Enum):
    H0_NO_EVIDENCE = "H0_NO_EVIDENCE"
    H1_ASSOCIATION = "H1_ASSOCIATION"
    H2_CRITERIA_MET = "H2_CRITERIA_MET"


class PromotionStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    UNDETERMINED = "UNDETERMINED"
    INVALID_INPUT = "INVALID_INPUT"


@dataclass(frozen=True)
class ClinicalEvidenceRecord:
    """Orthogonal clinical evidence record (structurally separate from GeneticTier)."""

    source_type: str
    summary: str
    provenance_ref: str
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(f"Standing lock violation: bar_increment must be 0, got {self.bar_increment}")


@dataclass(frozen=True)
class LiftedValue:
    """Reason-preserving lifted real number (R U {bot_MISS}).

    - Arithmetic accepts only LiftedValue or finite numeric scalars (raises TypeError on str/None/bool).
    - Ordering (<, <=, >, >=) involving bot_MISS raises TypeError.
    - Truthiness (__bool__) always raises TypeError.
    """

    value: Optional[float]
    reasons: FrozenSet[MissingReason] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.value is None and not self.reasons:
            raise ValueError("Missing LiftedValue must specify at least one MissingReason.")
        if self.value is not None:
            if isinstance(self.value, bool) or not isinstance(self.value, numbers.Real):
                raise TypeError(f"LiftedValue.value must be numeric or None, got {type(self.value)}")
            if not math.isfinite(float(self.value)):
                raise ValueError(f"LiftedValue.value must be finite, got {self.value}")

    @classmethod
    def observed(cls, val: float) -> "LiftedValue":
        if isinstance(val, bool) or not isinstance(val, numbers.Real):
            raise TypeError(f"LiftedValue.observed requires numeric scalar, got {type(val)}")
        v = float(val)
        if not math.isfinite(v):
            return cls.missing(MissingReason.INVALID_INPUT)
        return cls(value=v, reasons=frozenset())

    @classmethod
    def missing(cls, *reasons: MissingReason) -> "LiftedValue":
        r = frozenset(reasons) if reasons else frozenset({MissingReason.MISSING_INSTRUMENT})
        return cls(value=None, reasons=r)

    @classmethod
    def coerce(cls, x: Any, default_reason: MissingReason = MissingReason.MISSING_INSTRUMENT) -> "LiftedValue":
        if isinstance(x, LiftedValue):
            return x
        if x is None:
            return cls.missing(default_reason)
        if isinstance(x, bool):
            raise TypeError("Boolean cannot be coerced to LiftedValue.")
        try:
            v = float(x)
        except (TypeError, ValueError):
            return cls.missing(MissingReason.INVALID_INPUT)
        if not math.isfinite(v):
            return cls.missing(MissingReason.INVALID_INPUT)
        return cls.observed(v)

    @staticmethod
    def _strict_operand(other: Any) -> "LiftedValue":
        if isinstance(other, LiftedValue):
            return other
        if isinstance(other, bool) or not isinstance(other, numbers.Real):
            raise TypeError(f"LiftedValue arithmetic requires LiftedValue or numeric scalar, got {type(other)}")
        v = float(other)
        if not math.isfinite(v):
            return LiftedValue.missing(MissingReason.INVALID_INPUT)
        return LiftedValue.observed(v)

    @property
    def is_missing(self) -> bool:
        return self.value is None

    def same_missing_reasons(self, other: "LiftedValue") -> bool:
        return self.is_missing and other.is_missing and self.reasons == other.reasons

    def __bool__(self) -> bool:
        raise TypeError("Truthiness check forbidden on LiftedValue; inspect `.is_missing` explicitly.")

    def __float__(self) -> float:
        if self.value is None:
            raise TypeError(f"Cannot convert missing LiftedValue ({sorted(r.value for r in self.reasons)}) to float.")
        return float(self.value)

    def __neg__(self) -> "LiftedValue":
        if self.is_missing:
            return self
        assert self.value is not None
        return LiftedValue.observed(-self.value)

    def __abs__(self) -> "LiftedValue":
        if self.is_missing:
            return self
        assert self.value is not None
        return LiftedValue.observed(abs(self.value))

    __hash__ = None  # type: ignore[assignment]

    def __eq__(self, other: object) -> bool:
        if self.value is None:
            return False
        if isinstance(other, LiftedValue):
            if other.value is None:
                return False
            return float(self.value) == float(other.value)
        if isinstance(other, numbers.Real) and not isinstance(other, bool):
            return math.isfinite(float(other)) and float(self.value) == float(other)
        return NotImplemented

    def _combine(self, other: Any, op: Any) -> "LiftedValue":
        rhs = self._strict_operand(other)
        if self.is_missing or rhs.is_missing:
            return LiftedValue(value=None, reasons=self.reasons | rhs.reasons)
        assert self.value is not None and rhs.value is not None
        res = op(self.value, rhs.value)
        if not math.isfinite(res):
            return LiftedValue.missing(MissingReason.INVALID_INPUT)
        return LiftedValue.observed(res)

    def __add__(self, other: Any) -> "LiftedValue":
        return self._combine(other, lambda a, b: a + b)

    def __radd__(self, other: Any) -> "LiftedValue":
        return self._strict_operand(other).__add__(self)

    def __sub__(self, other: Any) -> "LiftedValue":
        return self._combine(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> "LiftedValue":
        return self._strict_operand(other).__sub__(self)

    def __mul__(self, other: Any) -> "LiftedValue":
        return self._combine(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> "LiftedValue":
        return self._strict_operand(other).__mul__(self)

    def __truediv__(self, other: Any) -> "LiftedValue":
        rhs = self._strict_operand(other)
        if self.is_missing or rhs.is_missing:
            return LiftedValue(value=None, reasons=self.reasons | rhs.reasons)
        assert self.value is not None and rhs.value is not None
        if rhs.value == 0.0:
            return LiftedValue.missing(MissingReason.DIVISION_BY_ZERO)
        res = self.value / rhs.value
        if not math.isfinite(res):
            return LiftedValue.missing(MissingReason.DIVISION_BY_ZERO)
        return LiftedValue.observed(res)

    def __rtruediv__(self, other: Any) -> "LiftedValue":
        return self._strict_operand(other).__truediv__(self)

    def _check_cmp(self, other: Any) -> Tuple[float, float]:
        rhs = self._strict_operand(other)
        if self.is_missing or rhs.is_missing:
            raise TypeError(
                f"Ordering comparison forbidden on missing LiftedValue: lhs={self.reasons}, rhs={rhs.reasons}"
            )
        assert self.value is not None and rhs.value is not None
        return float(self.value), float(rhs.value)

    def __lt__(self, other: Any) -> bool:
        a, b = self._check_cmp(other)
        return a < b

    def __le__(self, other: Any) -> bool:
        a, b = self._check_cmp(other)
        return a <= b

    def __gt__(self, other: Any) -> bool:
        a, b = self._check_cmp(other)
        return a > b

    def __ge__(self, other: Any) -> bool:
        a, b = self._check_cmp(other)
        return a >= b

    def to_dict(self) -> Dict[str, Any]:
        return {
            "value": self.value,
            "is_missing": self.is_missing,
            "reasons": sorted(r.value for r in self.reasons),
        }


LiftedValue.__hash__ = None  # type: ignore[assignment]


@dataclass(frozen=True)
class StatisticalResult(Generic[T]):
    """Generic reason-preserving statistical result envelope (§8.1)."""

    value: Optional[T]
    status: ResultStatus
    missing_reasons: Tuple[MissingReason, ...] = ()
    warnings: Tuple[str, ...] = ()
    method_id: str = ""
    method_version: str = "6.0.0"
    provenance_ref: str = ""
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(f"Standing lock violation: bar_increment must be 0, got {self.bar_increment}")
        if self.value is None and not self.missing_reasons:
            raise ValueError("Missing StatisticalResult must carry at least one MissingReason.")


@dataclass(frozen=True)
class AssociationEvidence:
    """Explicit association evidence record replacing undocumented booleans (§5.1)."""

    status: EvidenceStatus
    analysis_id: str
    hypothesis_id: str
    p_value: LiftedValue
    adjusted_p_value: LiftedValue
    correction_method: str
    hypothesis_family_id: str
    effect_direction: Optional[int] = None
    evidence_source: str = ""
    provenance_ref: str = ""


@dataclass(frozen=True)
class ReplicationEvidence:
    """Explicit replication independence record (§5.4)."""

    cohort_id: str
    study_id: str
    participant_overlap_status: ReplicationIndependence = ReplicationIndependence.OVERLAP_UNKNOWN
    data_source_overlap_status: ReplicationIndependence = ReplicationIndependence.OVERLAP_UNKNOWN
    hypothesis_compatibility: str = "unknown"
    tissue_compatibility: str = "unknown"
    direction_consistent: Optional[bool] = None
    analysis_independence: ReplicationIndependence = ReplicationIndependence.OVERLAP_UNKNOWN
    provenance_ref: str = ""

    @property
    def is_independent(self) -> bool:
        return (
            self.participant_overlap_status == ReplicationIndependence.INDEPENDENT_REPLICATION
            and self.data_source_overlap_status == ReplicationIndependence.INDEPENDENT_REPLICATION
            and self.analysis_independence == ReplicationIndependence.INDEPENDENT_REPLICATION
        )


@dataclass(frozen=True)
class EvidencePolicy:
    """Versioned, domain-validated promotion threshold policy (§5.5)."""

    policy_id: str = "cgr_enter_default"
    policy_version: str = EVIDENCE_POLICY_VERSION
    f_min: float = 10.0
    heidi_min: float = 0.05
    pph4_min: float = 0.80
    smr_fdr_max: float = 0.05
    min_heidi_snps: int = 3

    def validate(self) -> Tuple[str, ...]:
        errs = []
        if isinstance(self.f_min, bool) or not isinstance(self.f_min, numbers.Real) or not math.isfinite(float(self.f_min)) or float(self.f_min) < 0.0:
            errs.append("invalid_threshold:f_min")
        for name, val in (("heidi_min", self.heidi_min), ("pph4_min", self.pph4_min), ("smr_fdr_max", self.smr_fdr_max)):
            if isinstance(val, bool) or not isinstance(val, numbers.Real) or not math.isfinite(float(val)) or not (0.0 <= float(val) <= 1.0):
                errs.append(f"invalid_threshold:{name}")
        if isinstance(self.min_heidi_snps, bool) or not isinstance(self.min_heidi_snps, int) or self.min_heidi_snps < 1:
            errs.append("invalid_threshold:min_heidi_snps")
        return tuple(errs)


@dataclass(frozen=True)
class EvidentiaryStatus:
    """Multidimensional product-lattice status separating genetic criteria from clinical efficacy (§6)."""

    genetic_tier: GeneticTier
    promotion_status: PromotionStatus
    quarantine_reasons: Tuple[str, ...] = ()
    clinical_evidence: Optional[ClinicalEvidenceRecord] = None
    rubric: Optional[DocumentaryRubric] = None
    bar_increment: int = 0
    statistical_validity: StatisticalValidity = StatisticalValidity.ESTIMATED
    method_validation: MethodValidation = MethodValidation.INTERNAL_TESTED
    evidence_scope: EvidenceScope = EvidenceScope.ASSOCIATION
    heidi_status: HeidiStatus = HeidiStatus.HEIDI_UNAVAILABLE
    replication_requirement: ReplicationRequirement = ReplicationRequirement.NOT_REQUIRED
    clinical_efficacy_established: bool = False
    causal_mechanism_established: bool = False
    policy_version: str = EVIDENCE_POLICY_VERSION

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(f"Standing lock violation: bar_increment must be 0, got {self.bar_increment}")
        if self.clinical_efficacy_established:
            raise ValueError("Standing lock violation: genetic gate cannot establish clinical efficacy.")
        if self.causal_mechanism_established:
            raise ValueError("Standing lock violation: colocalization criteria cannot assert causal mechanism.")


@dataclass(frozen=True)
class LiftedMeanResult:
    mean: LiftedValue
    coverage: LiftedValue
    n_obs: int
    n_total: int
    omission_counts: Dict[str, int]
    min_coverage: float


def lifted_mean(values: Sequence[Any], min_coverage: float = 0.0) -> LiftedMeanResult:
    n_total = len(values)
    if n_total == 0:
        return LiftedMeanResult(
            mean=LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            coverage=LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            n_obs=0,
            n_total=0,
            omission_counts={},
            min_coverage=min_coverage,
        )
    obs = []
    omissions: Dict[str, int] = {}
    for x in values:
        lv = LiftedValue.coerce(x)
        if lv.is_missing:
            for r in lv.reasons:
                omissions[r.value] = (omissions[r.value] + 1) if r.value in omissions else 1
        else:
            assert lv.value is not None
            obs.append(lv.value)
    n_obs = len(obs)
    cov_lv = LiftedValue.observed(n_obs / n_total)
    if n_obs == 0 or (n_obs / n_total) < min_coverage:
        reason = MissingReason.LOW_COVERAGE if n_obs > 0 else MissingReason.MISSING_INSTRUMENT
        return LiftedMeanResult(
            mean=LiftedValue.missing(reason),
            coverage=cov_lv,
            n_obs=n_obs,
            n_total=n_total,
            omission_counts=omissions,
            min_coverage=min_coverage,
        )
    return LiftedMeanResult(
        mean=LiftedValue.observed(sum(obs) / n_obs),
        coverage=cov_lv,
        n_obs=n_obs,
        n_total=n_total,
        omission_counts=omissions,
        min_coverage=min_coverage,
    )


def _is_raw_nonfinite(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and not math.isfinite(float(x))


def check_h1_to_h2_promotion(
    f_stat: Any,
    p_heidi: Any,
    pp_h4: Any,
    cone_compatible: Optional[bool],
    p_smr_fdr: Any = None,
    association_passed: Optional[bool] = None,
    n_heidi_snps: Optional[int] = None,
    min_heidi_snps: int = 3,
    replicated_in: Optional[Collection[str]] = None,
    gene: Optional[str] = None,
    replication_policy: Optional[Mapping[str, str]] = None,
    f_min: float = 10.0,
    heidi_min: float = 0.05,
    pph4_min: float = 0.80,
    smr_fdr_max: float = 0.05,
    clinical_evidence: Optional[ClinicalEvidenceRecord] = None,
    *,
    association_evidence: Optional[AssociationEvidence] = None,
    replication_evidence: Optional[Sequence[ReplicationEvidence]] = None,
    policy: Optional[EvidencePolicy] = None,
    is_experimental: bool = False,
) -> EvidentiaryStatus:
    """Strictly fail-closed H0/H1/H2 evidence promotion gate (v6.0.0; fixes CGR-001..CGR-003).

    - CGR-001: `association_passed` defaults to `None` (never presumed True). Unknown association -> H0 UNDETERMINED.
    - CGR-002: Non-empty `replication_policy` with `gene=None` -> UNDETERMINED (`SUBJECT_UNRESOLVED`), never waived.
    - CGR-003: Validates all promotion thresholds (`f_min`, `heidi_min`, `pph4_min`, `smr_fdr_max`, `min_heidi_snps`).
    - CGR-032: Experimental-only evidence (`is_experimental=True`) can never promote to H2.
    """
    if cone_compatible is not None and not isinstance(cone_compatible, bool):
        raise TypeError(f"cone_compatible must be bool or None, got {type(cone_compatible)}.")
    if association_passed is not None and not isinstance(association_passed, bool):
        raise TypeError("association_passed must be bool or None.")
    if n_heidi_snps is not None and (isinstance(n_heidi_snps, bool) or not isinstance(n_heidi_snps, int)):
        raise TypeError("n_heidi_snps must be int or None (not bool).")

    active_policy = policy if policy is not None else EvidencePolicy(
        f_min=f_min,
        heidi_min=heidi_min,
        pph4_min=pph4_min,
        smr_fdr_max=smr_fdr_max,
        min_heidi_snps=min_heidi_snps,
    )
    policy_errors = list(active_policy.validate())

    invalid_reasons = list(policy_errors)
    if n_heidi_snps is not None and n_heidi_snps < 0:
        invalid_reasons.append("n_heidi_snps_negative")
    for label, raw in (("f_stat", f_stat), ("p_heidi", p_heidi), ("pp_h4", pp_h4), ("p_smr_fdr", p_smr_fdr)):
        if _is_raw_nonfinite(raw):
            invalid_reasons.append(f"{label}_nonfinite")

    f_lv = LiftedValue.coerce(f_stat)
    h_lv = LiftedValue.coerce(p_heidi)
    p4_lv = LiftedValue.coerce(pp_h4)
    fdr_lv = LiftedValue.coerce(p_smr_fdr)

    if not f_lv.is_missing and f_lv.value < 0.0:
        invalid_reasons.append("f_stat_negative")
    for label, lv in (("p_heidi", h_lv), ("pp_h4", p4_lv), ("p_smr_fdr", fdr_lv)):
        if not lv.is_missing and not (0.0 <= lv.value <= 1.0):
            invalid_reasons.append(f"{label}_out_of_bounds")

    if invalid_reasons:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H0_NO_EVIDENCE,
            promotion_status=PromotionStatus.INVALID_INPUT,
            quarantine_reasons=tuple(invalid_reasons),
            clinical_evidence=clinical_evidence,
            statistical_validity=StatisticalValidity.INVALID,
            evidence_scope=EvidenceScope.DESCRIPTIVE,
            heidi_status=HeidiStatus.HEIDI_UNAVAILABLE,
            rubric=DocumentaryRubric(
                observed_metric=f"invalid={','.join(invalid_reasons)}",
                basis_id="M6.GATE@v6",
                refusal_id="M6.INV@v6",
                separation_token=non_transfer_token("M6", "INVALID_INPUT"),
            ),
            bar_increment=0,
            policy_version=active_policy.policy_version,
        )

    # Resolve association status from explicit record or bool (never presumed True)
    assoc_state: EvidenceStatus
    if association_evidence is not None:
        assoc_state = association_evidence.status
    elif association_passed is True:
        assoc_state = EvidenceStatus.PASSED
    elif association_passed is False:
        assoc_state = EvidenceStatus.FAILED
    else:
        assoc_state = EvidenceStatus.UNKNOWN

    if assoc_state == EvidenceStatus.INVALID:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H0_NO_EVIDENCE,
            promotion_status=PromotionStatus.INVALID_INPUT,
            quarantine_reasons=("association_evidence_invalid",),
            clinical_evidence=clinical_evidence,
            statistical_validity=StatisticalValidity.INVALID,
            evidence_scope=EvidenceScope.ASSOCIATION,
            rubric=DocumentaryRubric(
                observed_metric="association_status=INVALID",
                basis_id="M6.GATE@v6",
                refusal_id="M6.INV@v6",
                separation_token=non_transfer_token("M6", "INVALID_INPUT"),
            ),
            bar_increment=0,
            policy_version=active_policy.policy_version,
        )

    if assoc_state == EvidenceStatus.UNKNOWN:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H0_NO_EVIDENCE,
            promotion_status=PromotionStatus.UNDETERMINED,
            quarantine_reasons=("association_status_unknown",),
            clinical_evidence=clinical_evidence,
            statistical_validity=StatisticalValidity.NOT_EVALUATED,
            evidence_scope=EvidenceScope.ASSOCIATION,
            rubric=DocumentaryRubric(
                observed_metric="association_status=UNKNOWN",
                basis_id="M6.GATE@v6",
                refusal_id="M6.R1@v6",
                separation_token=non_transfer_token("M6", "H0_ASSOCIATION_UNKNOWN"),
            ),
            bar_increment=0,
            policy_version=active_policy.policy_version,
        )

    if assoc_state == EvidenceStatus.FAILED:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H0_NO_EVIDENCE,
            promotion_status=PromotionStatus.FAILED,
            quarantine_reasons=("association_not_established",),
            clinical_evidence=clinical_evidence,
            statistical_validity=StatisticalValidity.ESTIMATED,
            evidence_scope=EvidenceScope.ASSOCIATION,
            rubric=DocumentaryRubric(
                observed_metric="association_passed=False",
                basis_id="M6.GATE@v6",
                refusal_id="M6.R1@v6",
                separation_token=non_transfer_token("M6", "H0_NO_ASSOCIATION"),
            ),
            bar_increment=0,
            policy_version=active_policy.policy_version,
        )

    if is_experimental:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.FAILED,
            quarantine_reasons=("experimental_evidence_quarantined",),
            clinical_evidence=clinical_evidence,
            statistical_validity=StatisticalValidity.ESTIMATED,
            evidence_scope=EvidenceScope.EXPERIMENTAL_DIAGNOSTIC,
            rubric=DocumentaryRubric(
                observed_metric="experimental_quarantined=True",
                basis_id="M6.GATE@v6",
                refusal_id="M6.EXP@v6",
                separation_token=non_transfer_token("M6", "EXPERIMENTAL_QUARANTINED"),
            ),
            bar_increment=0,
            policy_version=active_policy.policy_version,
        )

    # Determine HEIDI status explicitly (§6.3)
    if h_lv.is_missing or n_heidi_snps is None:
        heidi_st = HeidiStatus.HEIDI_UNAVAILABLE
    elif n_heidi_snps < active_policy.min_heidi_snps:
        heidi_st = HeidiStatus.HEIDI_UNDERPOWERED
    elif h_lv.value < active_policy.heidi_min:
        heidi_st = HeidiStatus.HEIDI_REJECTED
    else:
        heidi_st = HeidiStatus.HEIDI_NOT_REJECTED

    # Evaluate replication policy completeness (fixes CGR-002)
    req_cohort: Optional[str] = None
    rep_req = ReplicationRequirement.NOT_REQUIRED
    missing_reasons = []
    if replication_policy is not None and len(replication_policy) > 0:
        if gene is None or not str(gene).strip():
            rep_req = ReplicationRequirement.SUBJECT_UNRESOLVED
            missing_reasons.append("replication_policy_subject_unresolved")
        elif gene in replication_policy:
            req_cohort = replication_policy[gene]
            rep_req = ReplicationRequirement.REQUIRED
        else:
            rep_req = ReplicationRequirement.NOT_REQUIRED

    if f_lv.is_missing:
        missing_reasons.append("f_stat_missing")
    if h_lv.is_missing:
        missing_reasons.append("p_heidi_missing")
    if n_heidi_snps is None:
        missing_reasons.append("n_heidi_snps_missing_undetermined")
    elif n_heidi_snps < active_policy.min_heidi_snps:
        missing_reasons.append(f"underpowered_heidi_snps<{active_policy.min_heidi_snps}")
    if p4_lv.is_missing:
        missing_reasons.append("pp_h4_missing")
    if fdr_lv.is_missing:
        missing_reasons.append("p_smr_fdr_missing")
    if cone_compatible is None:
        missing_reasons.append("cone_compatible_unknown")
    if req_cohort is not None and replicated_in is None and replication_evidence is None:
        missing_reasons.append(f"replication_pending:{req_cohort}")

    if missing_reasons:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.UNDETERMINED,
            quarantine_reasons=tuple(missing_reasons),
            clinical_evidence=clinical_evidence,
            statistical_validity=StatisticalValidity.ESTIMATED,
            evidence_scope=EvidenceScope.ASSOCIATION,
            heidi_status=heidi_st,
            replication_requirement=rep_req,
            rubric=DocumentaryRubric(
                observed_metric=f"undetermined={','.join(missing_reasons)}",
                basis_id="M6.GATE@v6",
                refusal_id="M6.R1@v6",
                separation_token=non_transfer_token("M6", "UNDETERMINED"),
            ),
            bar_increment=0,
            policy_version=active_policy.policy_version,
        )

    assert f_lv.value is not None and h_lv.value is not None and p4_lv.value is not None and fdr_lv.value is not None
    fails = []
    if f_lv.value < active_policy.f_min:
        fails.append(f"f_stat<{active_policy.f_min}")
    if h_lv.value < active_policy.heidi_min:
        fails.append(f"p_heidi<{active_policy.heidi_min}")
    if p4_lv.value < active_policy.pph4_min:
        fails.append(f"pp_h4<{active_policy.pph4_min}")
    if fdr_lv.value > active_policy.smr_fdr_max:
        fails.append(f"p_smr_fdr>{active_policy.smr_fdr_max}")
    if not cone_compatible:
        fails.append("cone_incompatible")
    if req_cohort is not None:
        if replication_evidence is not None:
            matched = [r for r in replication_evidence if r.cohort_id == req_cohort]
            if not matched:
                fails.append(f"missing_required_cohort:{req_cohort}")
            elif not any(r.is_independent for r in matched):
                fails.append(f"non_independent_replication:{req_cohort}")
        elif replicated_in is not None and req_cohort not in set(replicated_in):
            fails.append(f"missing_required_cohort:{req_cohort}")

    if fails:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.FAILED,
            quarantine_reasons=tuple(fails),
            clinical_evidence=clinical_evidence,
            statistical_validity=StatisticalValidity.ESTIMATED,
            evidence_scope=EvidenceScope.ASSOCIATION,
            heidi_status=heidi_st,
            replication_requirement=rep_req,
            rubric=DocumentaryRubric(
                observed_metric=f"failed={','.join(fails)}",
                basis_id="M6.GATE@v6",
                refusal_id="M6.R1@v6",
                separation_token=non_transfer_token("M6", "H1_LOCKED"),
            ),
            bar_increment=0,
            policy_version=active_policy.policy_version,
        )

    return EvidentiaryStatus(
        genetic_tier=GeneticTier.H2_CRITERIA_MET,
        promotion_status=PromotionStatus.PASSED,
        quarantine_reasons=(),
        clinical_evidence=clinical_evidence,
        statistical_validity=StatisticalValidity.ESTIMATED,
        evidence_scope=EvidenceScope.COLOCALIZATION_CRITERIA,
        heidi_status=heidi_st,
        replication_requirement=rep_req,
        rubric=DocumentaryRubric(
            observed_metric=f"F={f_lv.value:.3g},HEIDI={h_lv.value:.4g},PPH4={p4_lv.value:.4g},FDR={fdr_lv.value:.3g}",
            basis_id="M6.GATE@v6",
            refusal_id="M6.R1@v6",
            separation_token=non_transfer_token("M6", "H2_GENETIC_CRITERIA_ONLY"),
        ),
        bar_increment=0,
        policy_version=active_policy.policy_version,
    )
