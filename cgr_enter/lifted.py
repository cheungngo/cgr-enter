"""M6: Reason-preserving LiftedValue algebra, orthogonal evidentiary lattice, and fail-closed H1->H2 gate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple, Union

from cgr_enter.rubric import DocumentaryRubric, non_transfer_token

BAR_INCREMENT: int = 0
STANDING_LOCK_NOTE: str = (
    "BAR_INCREMENT=0: Association != Colocalization != Clinical Efficacy."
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


class GeneticTier(str, Enum):
    H1_ASSOCIATION = "H1_ASSOCIATION"
    H2_CRITERIA_MET = "H2_CRITERIA_MET"


class PromotionStatus(str, Enum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    UNDETERMINED = "UNDETERMINED"
    INVALID_INPUT = "INVALID_INPUT"


@dataclass(frozen=True)
class ClinicalEvidenceRecord:
    """Orthogonal clinical evidence record; bar_increment is locked to 0."""

    source_type: str
    summary: str
    provenance_ref: str
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(
                f"Standing lock violation: ClinicalEvidenceRecord.bar_increment must be 0, got {self.bar_increment}"
            )


@dataclass(frozen=True)
class EvidentiaryStatus:
    """Product-lattice status separating GeneticTier from ClinicalEvidenceRecord."""

    genetic_tier: GeneticTier
    promotion_status: PromotionStatus
    quarantine_reasons: Tuple[str, ...] = ()
    clinical_evidence: Optional[ClinicalEvidenceRecord] = None
    rubric: Optional[DocumentaryRubric] = None
    bar_increment: int = 0

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(
                f"Standing lock violation: EvidentiaryStatus.bar_increment must be 0, got {self.bar_increment}"
            )


@dataclass(frozen=True)
class LiftedValue:
    """Reason-preserving lifted real number (R U {bot_MISS}).

    - Arithmetic propagates missingness and unions MissingReason sets.
    - Ordering (<, <=, >, >=) involving a missing value raises TypeError.
    - Truthiness (__bool__) always raises TypeError to forbid silent `if val:` on bot_MISS.
    - Equality against a missing value returns False (missing != missing numerically);
      observed LiftedValue compares numerically against another observed LiftedValue or finite float/int.
    """

    value: Optional[float]
    reasons: FrozenSet[MissingReason] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.value is not None:
            if not isinstance(self.value, (int, float)) or isinstance(self.value, bool):
                raise TypeError(f"LiftedValue.value must be numeric or None, got {type(self.value)}")
            if not math.isfinite(float(self.value)):
                raise ValueError(f"LiftedValue.value must be finite, got {self.value}")

    @classmethod
    def observed(cls, val: float) -> "LiftedValue":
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
        if x is None or isinstance(x, bool):
            return cls.missing(default_reason)
        try:
            v = float(x)
        except (TypeError, ValueError):
            return cls.missing(MissingReason.INVALID_INPUT)
        if not math.isfinite(v):
            return cls.missing(MissingReason.INVALID_INPUT)
        return cls.observed(v)

    @property
    def is_missing(self) -> bool:
        return self.value is None

    def same_missing_reasons(self, other: "LiftedValue") -> bool:
        return self.is_missing and other.is_missing and self.reasons == other.reasons

    def __bool__(self) -> bool:
        raise TypeError(
            "Truthiness check forbidden on LiftedValue; inspect `.is_missing` or `.value` explicitly."
        )

    def __float__(self) -> float:
        if self.value is None:
            raise TypeError(f"Cannot convert missing LiftedValue ({sorted(r.value for r in self.reasons)}) to float.")
        return float(self.value)

    def __eq__(self, other: object) -> bool:
        if self.value is None:
            return False
        if isinstance(other, LiftedValue):
            if other.value is None:
                return False
            return float(self.value) == float(other.value)
        if isinstance(other, (int, float)) and not isinstance(other, bool):
            return math.isfinite(float(other)) and float(self.value) == float(other)
        return NotImplemented

    def _combine(self, other: Any, op: Any) -> "LiftedValue":
        rhs = self.coerce(other)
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
        return self.coerce(other).__add__(self)

    def __sub__(self, other: Any) -> "LiftedValue":
        return self._combine(other, lambda a, b: a - b)

    def __rsub__(self, other: Any) -> "LiftedValue":
        return self.coerce(other).__sub__(self)

    def __mul__(self, other: Any) -> "LiftedValue":
        return self._combine(other, lambda a, b: a * b)

    def __rmul__(self, other: Any) -> "LiftedValue":
        return self.coerce(other).__mul__(self)

    def __truediv__(self, other: Any) -> "LiftedValue":
        rhs = self.coerce(other)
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
        return self.coerce(other).__truediv__(self)

    def _check_cmp(self, other: Any) -> Tuple[float, float]:
        rhs = self.coerce(other)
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
    """Compute a coverage-gated mean over LiftedValue/float inputs without zero-imputation."""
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
                omissions[r.value] = omissions.get(r.value, 0) + 1
        else:
            assert lv.value is not None
            obs.append(lv.value)
    n_obs = len(obs)
    cov = n_obs / n_total
    cov_lv = LiftedValue.observed(cov)
    if n_obs == 0 or cov < min_coverage:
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
    cone_compatible: Union[bool, LiftedValue, None],
    p_smr_fdr: Any = None,
    replicated: Optional[bool] = None,
    require_replication: bool = False,
    gene: Optional[str] = None,
    replication_policy: Optional[Mapping[str, Any]] = None,
    f_min: float = 10.0,
    heidi_min: float = 0.05,
    pph4_min: float = 0.80,
    smr_fdr_max: float = 0.05,
    clinical_evidence: Optional[ClinicalEvidenceRecord] = None,
) -> EvidentiaryStatus:
    """Fail-closed H1->H2 colocalization promotion gate.

    - Rejects non-finite or out-of-range numeric inputs as INVALID_INPUT (always attaches rubric).
    - Accepts tri-state `cone_compatible` (bool, LiftedValue, or None -> UNDETERMINED).
    - Automatically enforces per-gene replication requirements from `replication_policy`.
    - Orthogonal `clinical_evidence` never alters GeneticTier or BAR_INCREMENT (locked at 0).
    """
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
        rubric = DocumentaryRubric(
            observed_metric=f"invalid={','.join(invalid_reasons)}",
            basis_id="M6.GATE@v3",
            refusal_id="M6.INV@v3",
            separation_token=non_transfer_token("M6", "INVALID_INPUT"),
        )
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.INVALID_INPUT,
            quarantine_reasons=tuple(invalid_reasons),
            clinical_evidence=clinical_evidence,
            rubric=rubric,
            bar_increment=0,
        )

    # Resolve config-driven replication requirement
    must_replicate = require_replication or (
        gene is not None and replication_policy is not None and gene in replication_policy
    )

    # Resolve tri-state cone_compatible
    cone_state: Optional[bool]
    if isinstance(cone_compatible, bool):
        cone_state = cone_compatible
    elif isinstance(cone_compatible, LiftedValue):
        cone_state = None if cone_compatible.is_missing else bool(cone_compatible.value)
    else:
        cone_state = None

    missing_reasons = []
    if f_lv.is_missing:
        missing_reasons.append("f_stat_missing")
    if h_lv.is_missing:
        missing_reasons.append("p_heidi_missing")
    if p4_lv.is_missing:
        missing_reasons.append("pp_h4_missing")
    if fdr_lv.is_missing:
        missing_reasons.append("p_smr_fdr_missing")
    if cone_state is None:
        missing_reasons.append("cone_compatible_unknown")
    if must_replicate and replicated is None:
        missing_reasons.append("replication_pending")

    if missing_reasons:
        rubric = DocumentaryRubric(
            observed_metric=f"undetermined={','.join(missing_reasons)}",
            basis_id="M6.GATE@v3",
            refusal_id="M6.R1@v3",
            separation_token=non_transfer_token("M6", "UNDETERMINED"),
        )
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.UNDETERMINED,
            quarantine_reasons=tuple(missing_reasons),
            clinical_evidence=clinical_evidence,
            rubric=rubric,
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
    if not cone_state:
        fails.append("cone_incompatible")
    if must_replicate and not replicated:
        fails.append("replication_failed")

    if fails:
        rubric = DocumentaryRubric(
            observed_metric=f"failed={','.join(fails)}",
            basis_id="M6.GATE@v3",
            refusal_id="M6.R1@v3",
            separation_token=non_transfer_token("M6", "H1_LOCKED"),
        )
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.FAILED,
            quarantine_reasons=tuple(fails),
            clinical_evidence=clinical_evidence,
            rubric=rubric,
            bar_increment=0,
        )

    rubric = DocumentaryRubric(
        observed_metric=f"F={f_lv.value:.1f},HEIDI={h_lv.value:.3f},PPH4={p4_lv.value:.3f},FDR={fdr_lv.value:.3g}",
        basis_id="M6.GATE@v3",
        refusal_id="M6.R1@v3",
        separation_token=non_transfer_token("M6", "H2_GENETIC_ONLY"),
    )
    return EvidentiaryStatus(
        genetic_tier=GeneticTier.H2_CRITERIA_MET,
        promotion_status=PromotionStatus.PASSED,
        quarantine_reasons=(),
        clinical_evidence=clinical_evidence,
        rubric=rubric,
        bar_increment=0,
    )
