"""M6: Reason-preserving LiftedValue algebra, H0/H1/H2 genetic lattice, and fail-closed promotion gate (fixes L1-L6)."""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Collection, Dict, Final, FrozenSet, Mapping, Optional, Sequence, Tuple

from cgr_enter.rubric import DocumentaryRubric, non_transfer_token

BAR_INCREMENT: Final[int] = 0
STANDING_LOCK_NOTE: Final[str] = (
    "BAR_INCREMENT=0: GeneticTier and ClinicalEvidenceRecord are separate types; "
    "Association != Colocalization != Clinical Efficacy."
)


class MissingReason(str, Enum):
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
    # Harmonized cross-repo members/aliases (enter-twas v1.5.0 parity)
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
class EvidentiaryStatus:
    """Product-lattice status separating GeneticTier (H0/H1/H2) from ClinicalEvidenceRecord."""

    genetic_tier: GeneticTier
    promotion_status: PromotionStatus
    quarantine_reasons: Tuple[str, ...] = ()
    clinical_evidence: Optional[ClinicalEvidenceRecord] = None
    rubric: Optional[DocumentaryRubric] = None
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(f"Standing lock violation: bar_increment must be 0, got {self.bar_increment}")


@dataclass(frozen=True)
class LiftedValue:
    """Reason-preserving lifted real number (R U {bot_MISS}) (fixes L6).

    - Arithmetic accepts only LiftedValue or finite numeric scalars (raises TypeError on str/None/bool).
    - Ordering (<, <=, >, >=) involving bot_MISS raises TypeError.
    - Truthiness (__bool__) always raises TypeError.
    """

    value: Optional[float]
    reasons: FrozenSet[MissingReason] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.value is None and not self.reasons:
            raise ValueError('Missing LiftedValue must specify at least one MissingReason.')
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

    __hash__ = None  # type: ignore[assignment]  # NaN-like missing equality forbids dict/set hashing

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


LiftedValue.__hash__ = None  # type: ignore[assignment]


def check_h1_to_h2_promotion(
    f_stat: Any,
    p_heidi: Any,
    pp_h4: Any,
    cone_compatible: Optional[bool],
    p_smr_fdr: Any = None,
    association_passed: bool = True,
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
) -> EvidentiaryStatus:
    """Fail-closed H0/H1/H2 colocalization promotion gate (fixes L1-L4).

    - L1: `cone_compatible` accepts ONLY explicit `bool` or `None` (raises TypeError on float/int).
    - L2: Returns `H0_NO_EVIDENCE` on INVALID_INPUT or when `association_passed=False`.
    - L3: Checks `replicated_in` against the exact required cohort name in `replication_policy[gene]`.
    - L4: Requires `n_heidi_snps >= min_heidi_snps` when provided; underpowered HEIDI -> UNDETERMINED.
    """
    if cone_compatible is not None and not isinstance(cone_compatible, bool):
        raise TypeError(f"cone_compatible must be bool or None, got {type(cone_compatible)} (fixes L1).")
    if not isinstance(association_passed, bool):
        raise TypeError("association_passed must be bool.")

    invalid_reasons = []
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
            rubric=DocumentaryRubric(
                observed_metric=f"invalid={','.join(invalid_reasons)}",
                basis_id="M6.GATE@v4",
                refusal_id="M6.INV@v4",
                separation_token=non_transfer_token("M6", "INVALID_INPUT"),
            ),
            bar_increment=0,
        )

    if not association_passed:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H0_NO_EVIDENCE,
            promotion_status=PromotionStatus.FAILED,
            quarantine_reasons=("association_not_established",),
            clinical_evidence=clinical_evidence,
            rubric=DocumentaryRubric(
                observed_metric="association_passed=False",
                basis_id="M6.GATE@v4",
                refusal_id="M6.R1@v4",
                separation_token=non_transfer_token("M6", "H0_NO_ASSOCIATION"),
            ),
            bar_increment=0,
        )

    req_cohort = replication_policy.get(gene) if (gene is not None and replication_policy is not None) else None
    missing_reasons = []
    if f_lv.is_missing:
        missing_reasons.append("f_stat_missing")
    if h_lv.is_missing:
        missing_reasons.append("p_heidi_missing")
    if n_heidi_snps is None:
        missing_reasons.append("n_heidi_snps_missing_undetermined")
    elif n_heidi_snps < min_heidi_snps:
        missing_reasons.append(f"underpowered_heidi_snps<{min_heidi_snps}")
    if p4_lv.is_missing:
        missing_reasons.append("pp_h4_missing")
    if fdr_lv.is_missing:
        missing_reasons.append("p_smr_fdr_missing")
    if cone_compatible is None:
        missing_reasons.append("cone_compatible_unknown")
    if req_cohort is not None and replicated_in is None:
        missing_reasons.append(f"replication_pending:{req_cohort}")

    if missing_reasons:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.UNDETERMINED,
            quarantine_reasons=tuple(missing_reasons),
            clinical_evidence=clinical_evidence,
            rubric=DocumentaryRubric(
                observed_metric=f"undetermined={','.join(missing_reasons)}",
                basis_id="M6.GATE@v4",
                refusal_id="M6.R1@v4",
                separation_token=non_transfer_token("M6", "UNDETERMINED"),
            ),
            bar_increment=0,
        )

    assert f_lv.value is not None and h_lv.value is not None and p4_lv.value is not None and fdr_lv.value is not None
    fails = []
    if f_lv.value < f_min:
        fails.append(f"f_stat<{f_min}")
    if h_lv.value < heidi_min:
        fails.append(f"p_heidi<{heidi_min}")
    if p4_lv.value < pph4_min:
        fails.append(f"pp_h4<{pph4_min}")
    if fdr_lv.value > smr_fdr_max:
        fails.append(f"p_smr_fdr>{smr_fdr_max}")
    if not cone_compatible:
        fails.append("cone_incompatible")
    if req_cohort is not None and replicated_in is not None and req_cohort not in set(replicated_in):
        fails.append(f"missing_required_cohort:{req_cohort}")

    if fails:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.FAILED,
            quarantine_reasons=tuple(fails),
            clinical_evidence=clinical_evidence,
            rubric=DocumentaryRubric(
                observed_metric=f"failed={','.join(fails)}",
                basis_id="M6.GATE@v4",
                refusal_id="M6.R1@v4",
                separation_token=non_transfer_token("M6", "H1_LOCKED"),
            ),
            bar_increment=0,
        )

    return EvidentiaryStatus(
        genetic_tier=GeneticTier.H2_CRITERIA_MET,
        promotion_status=PromotionStatus.PASSED,
        quarantine_reasons=(),
        clinical_evidence=clinical_evidence,
        rubric=DocumentaryRubric(
            observed_metric=f"F={f_lv.value:.1f},HEIDI={h_lv.value:.3f},PPH4={p4_lv.value:.3f},FDR={fdr_lv.value:.3g}",
            basis_id="M6.GATE@v4",
            refusal_id="M6.R1@v4",
            separation_token=non_transfer_token("M6", "H2_GENETIC_ONLY"),
        ),
        bar_increment=0,
    )
