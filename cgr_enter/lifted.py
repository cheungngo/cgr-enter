"""
M6: Orthogonal Evidentiary Product Lattice & Reason-Preserving Lifted Algebra (R_bot).

Implements:
- Dual-Ledger-DM-Capacity-A v8 (observed-signature vs mechanistic-claim separation)
- Dual-Ledger-Selector-Quarantine-A v2 & En09-B v7 (bot_MISS != 0.0)
- Oai290-A (typed recovery certificate)

Standing Lock: BAR_INCREMENT = 0.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np

from .rubric import DocumentaryRubric, non_transfer_token

BAR_INCREMENT: int = 0
STANDING_LOCK_NOTE: str = (
    "BAR_INCREMENT = 0: Statistical calibration, outlier resistance, and typestate "
    "auditability never promote observational H1 associations into H2 causal "
    "colocalization or H3 clinical efficacy."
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
    """Orthogonal H3 axis: clinical trials, NMA, FAERS, and PK/safety records."""
    source_type: str  # e.g., "NMA", "FAERS", "PK_SAFETY"
    summary: str
    provenance_ref: str
    bar_increment: int = BAR_INCREMENT


@dataclass(frozen=True)
class EvidentiaryStatus:
    """Product lattice: (GeneticTier x Optional[ClinicalEvidenceRecord])."""
    genetic_tier: GeneticTier
    promotion_status: PromotionStatus
    quarantine_reasons: Tuple[str, ...] = ()
    clinical_evidence: Optional[ClinicalEvidenceRecord] = None
    rubric: Optional[DocumentaryRubric] = None
    bar_increment: int = BAR_INCREMENT


@dataclass(frozen=True)
class LiftedValue:
    """
    Value in the lifted real domain R_bot with reason-preserving sentinel sets.
    - bot absorbs +, -, *, / and preserves the union of all MissingReasons.
    - Ordering comparisons (<, <=, >, >=) involving bot raise TypeError so
      missing data can never silently evaluate as numeric evidence.
    """
    value: Optional[float]
    reasons: FrozenSet[MissingReason] = field(default_factory=frozenset)

    def __post_init__(self) -> None:
        if self.value is not None:
            v = float(self.value)
            if not math.isfinite(v):
                object.__setattr__(self, "value", None)
                object.__setattr__(
                    self, "reasons", self.reasons | frozenset({MissingReason.INVALID_INPUT})
                )
            else:
                object.__setattr__(self, "value", v)
        elif not self.reasons:
            object.__setattr__(self, "reasons", frozenset({MissingReason.MISSING_INSTRUMENT}))

    @property
    def is_missing(self) -> bool:
        return self.value is None

    @classmethod
    def observed(cls, x: float) -> "LiftedValue":
        return cls(value=float(x))

    @classmethod
    def missing(cls, *reasons: MissingReason) -> "LiftedValue":
        rs = frozenset(reasons) if reasons else frozenset({MissingReason.MISSING_INSTRUMENT})
        return cls(value=None, reasons=rs)

    @classmethod
    def coerce(cls, x: Any) -> "LiftedValue":
        if isinstance(x, LiftedValue):
            return x
        if isinstance(x, MissingReason):
            return cls.missing(x)
        if x is None:
            return cls.missing(MissingReason.MISSING_INSTRUMENT)
        v = float(x)
        if not math.isfinite(v):
            return cls.missing(MissingReason.INVALID_INPUT)
        return cls.observed(v)

    def _combine(self, other: Any, op: str) -> "LiftedValue":
        rhs = LiftedValue.coerce(other)
        if self.is_missing or rhs.is_missing:
            return LiftedValue(value=None, reasons=self.reasons | rhs.reasons)
        assert self.value is not None and rhs.value is not None
        if op == "+":
            return LiftedValue.observed(self.value + rhs.value)
        if op == "-":
            return LiftedValue.observed(self.value - rhs.value)
        if op == "*":
            return LiftedValue.observed(self.value * rhs.value)
        if op == "/":
            if abs(rhs.value) <= 1e-15:
                return LiftedValue.missing(MissingReason.INVALID_INPUT)
            return LiftedValue.observed(self.value / rhs.value)
        raise ValueError(f"Unsupported op {op}")

    def __add__(self, other: Any) -> "LiftedValue":
        return self._combine(other, "+")

    def __radd__(self, other: Any) -> "LiftedValue":
        return LiftedValue.coerce(other)._combine(self, "+")

    def __sub__(self, other: Any) -> "LiftedValue":
        return self._combine(other, "-")

    def __rsub__(self, other: Any) -> "LiftedValue":
        return LiftedValue.coerce(other)._combine(self, "-")

    def __mul__(self, other: Any) -> "LiftedValue":
        return self._combine(other, "*")

    def __rmul__(self, other: Any) -> "LiftedValue":
        return LiftedValue.coerce(other)._combine(self, "*")

    def __truediv__(self, other: Any) -> "LiftedValue":
        return self._combine(other, "/")

    def __rtruediv__(self, other: Any) -> "LiftedValue":
        return LiftedValue.coerce(other)._combine(self, "/")

    def _check_cmp(self, other: Any) -> Tuple[float, float]:
        rhs = LiftedValue.coerce(other)
        if self.is_missing or rhs.is_missing:
            raise TypeError(
                f"Ordering comparison forbidden on missing LiftedValue: "
                f"lhs={self.reasons}, rhs={rhs.reasons}"
            )
        assert self.value is not None and rhs.value is not None
        return self.value, rhs.value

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
            "status": "MISSING" if self.is_missing else "OBSERVED",
            "value": self.value,
            "reasons": sorted(r.value for r in self.reasons),
        }


@dataclass(frozen=True)
class LiftedMeanResult:
    mean: LiftedValue
    coverage: float
    n_obs: int
    n_total: int
    omission_counts: Dict[str, int]
    min_coverage: float


def lifted_mean(
    values: Sequence[Any],
    min_coverage: float = 0.0,
) -> LiftedMeanResult:
    """
    Support-conditioned marginal mean on R_bot.
    Never casts missing entries to 0.0; abstains with LOW_COVERAGE if coverage < min_coverage.
    """
    n_total = len(values)
    if n_total == 0:
        return LiftedMeanResult(
            mean=LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            coverage=0.0,
            n_obs=0,
            n_total=0,
            omission_counts={},
            min_coverage=min_coverage,
        )
    obs: List[float] = []
    omissions: Dict[str, int] = {}
    for raw in values:
        lv = LiftedValue.coerce(raw)
        if lv.is_missing:
            for r in lv.reasons:
                omissions[r.value] = omissions.get(r.value, 0) + 1
        else:
            assert lv.value is not None
            obs.append(lv.value)

    n_obs = len(obs)
    cov = n_obs / n_total
    if n_obs == 0:
        return LiftedMeanResult(
            mean=LiftedValue.missing(MissingReason.MISSING_INSTRUMENT),
            coverage=0.0,
            n_obs=0,
            n_total=n_total,
            omission_counts=omissions,
            min_coverage=min_coverage,
        )
    if cov < min_coverage:
        return LiftedMeanResult(
            mean=LiftedValue.missing(MissingReason.LOW_COVERAGE),
            coverage=cov,
            n_obs=n_obs,
            n_total=n_total,
            omission_counts=omissions,
            min_coverage=min_coverage,
        )
    return LiftedMeanResult(
        mean=LiftedValue.observed(float(np.mean(obs))),
        coverage=cov,
        n_obs=n_obs,
        n_total=n_total,
        omission_counts=omissions,
        min_coverage=min_coverage,
    )


def check_h1_to_h2_promotion(
    f_stat: Any,
    p_heidi: Any,
    pp_h4: Any,
    cone_compatible: bool,
    p_smr_fdr: Any = None,
    replicated: Optional[bool] = None,
    require_replication: bool = False,
    f_min: float = 10.0,
    heidi_min: float = 0.05,
    pph4_min: float = 0.80,
    smr_fdr_max: float = 0.05,
    clinical_evidence: Optional[ClinicalEvidenceRecord] = None,
) -> EvidentiaryStatus:
    """
    Fail-closed H1 -> H2_CRITERIA_MET gate (BAR_INCREMENT = 0).
    - Rejects non-finite numbers and out-of-bounds probabilities (p_HEIDI, PP.H4, p_SMR_FDR not in [0, 1]).
    - Separates INVALID_INPUT, UNDETERMINED (missing inputs), FAILED (below threshold), and PASSED.
    - Requires SMR significance (p_smr_fdr <= smr_fdr_max) and optional external replication.
    - Never promotes H1/H2 to H3 clinical efficacy; H3 sits on an orthogonal field.
    """
    invalid: List[str] = []
    missing: List[str] = []
    failed: List[str] = []

    def _validate_prob(name: str, raw: Any) -> Optional[float]:
        lv = LiftedValue.coerce(raw)
        if lv.is_missing:
            if MissingReason.INVALID_INPUT in lv.reasons:
                invalid.append(f"{name}=NON_FINITE")
            else:
                missing.append(f"{name}=MISSING")
            return None
        assert lv.value is not None
        if not (0.0 <= lv.value <= 1.0):
            invalid.append(f"{name}={lv.value}_OUT_OF_UNIT_INTERVAL")
            return None
        return lv.value

    f_lv = LiftedValue.coerce(f_stat)
    f_val: Optional[float] = None
    if f_lv.is_missing:
        if MissingReason.INVALID_INPUT in f_lv.reasons:
            invalid.append("F_stat=NON_FINITE")
        else:
            missing.append("F_stat=MISSING")
    else:
        assert f_lv.value is not None
        if f_lv.value < 0.0:
            invalid.append(f"F_stat={f_lv.value}_NEGATIVE")
        else:
            f_val = f_lv.value

    heidi_val = _validate_prob("p_HEIDI", p_heidi)
    pph4_val = _validate_prob("PP.H4", pp_h4)
    smr_val = _validate_prob("p_SMR_FDR", p_smr_fdr) if p_smr_fdr is not None else None

    if invalid:
        return EvidentiaryStatus(
            genetic_tier=GeneticTier.H1_ASSOCIATION,
            promotion_status=PromotionStatus.INVALID_INPUT,
            quarantine_reasons=tuple(invalid),
            clinical_evidence=clinical_evidence,
        )

    if not cone_compatible:
        failed.append("CONE_DISCORDANCE")
    if p_smr_fdr is None:
        missing.append("p_SMR_FDR=NOT_SUPPLIED")
    if require_replication and replicated is None:
        missing.append("EXTERNAL_REPLICATION=PENDING_EXTERNAL")
    elif require_replication and replicated is False:
        failed.append("EXTERNAL_REPLICATION=FAILED")

    if f_val is not None and f_val < f_min:
        failed.append(f"F_stat<{f_min}")
    if heidi_val is not None and heidi_val < heidi_min:
        failed.append(f"p_HEIDI<{heidi_min}")
    if pph4_val is not None and pph4_val < pph4_min:
        failed.append(f"PP.H4<{pph4_min}")
    if smr_val is not None and smr_val > smr_fdr_max:
        failed.append(f"p_SMR_FDR>{smr_fdr_max}")

    if failed:
        status = PromotionStatus.FAILED
        reasons = tuple(failed + missing)
        tier = GeneticTier.H1_ASSOCIATION
    elif missing:
        status = PromotionStatus.UNDETERMINED
        reasons = tuple(missing)
        tier = GeneticTier.H1_ASSOCIATION
    else:
        status = PromotionStatus.PASSED
        reasons = ()
        tier = GeneticTier.H2_CRITERIA_MET

    rubric = DocumentaryRubric(
        observed_metric=f"F={f_val}, p_HEIDI={heidi_val}, PP.H4={pph4_val}, p_SMR_FDR={smr_val}",
        declared_basis="M6 Orthogonal Product Lattice Gate (Dual-Ledger-DM-Capacity-A v8; En09-B)",
        refusal_phrase=(
            "H2_CRITERIA_MET is a molecular colocalization screen, not proof of biological "
            "causality or H3 clinical efficacy; HEIDI non-rejection is power-dependent."
        ),
        separation_edge=non_transfer_token("M6", "H1->H2 gate does not transfer to H3 clinical efficacy"),
    )
    return EvidentiaryStatus(
        genetic_tier=tier,
        promotion_status=status,
        quarantine_reasons=reasons,
        clinical_evidence=clinical_evidence,
        rubric=rubric,
    )
