"""ENTER-SIS 2.0 Declarative Hypothesis Compiler, Mutation Verifiers, Three-Ledger
Architecture, Replication Staging, Donor Effective Weight, Smoothed Log Ratio &
Scientific Obligation Ledger (Plan I CG-1..CG-4; Plan II CG-6..CG-15).
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence


# ---------------------------------------------------------------------------
# CG-1, CG-6, CG-7: Declarative Hypothesis Compiler & Mutation Verifiers
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class CriterionRule:
    criterion_id: str
    metric: str
    operator: str  # "greater_than", "less_than", "greater_equal", "less_equal", "equals"
    threshold: float


@dataclass(frozen=True)
class HypothesisSpec:
    hypothesis_id: str
    claim_type: str
    independent_unit: str
    interpretation_ceiling: str
    required: tuple[CriterionRule, ...]
    diagnostic_only: tuple[str, ...] = ()
    separate_claims: tuple[str, ...] = ()
    missing_required_outcome: str = "INCONCLUSIVE"

    @property
    def policy_digest(self) -> str:
        payload = {
            "hypothesis_id": self.hypothesis_id,
            "claim_type": self.claim_type,
            "required": [(r.criterion_id, r.metric, r.operator, r.threshold) for r in self.required],
            "diagnostic_only": list(self.diagnostic_only),
            "separate_claims": list(self.separate_claims),
        }
        return "sha256:" + hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class HypothesisEvaluation:
    hypothesis_id: str
    decision: str  # "SUPPORTED", "NOT_SUPPORTED", or "INCONCLUSIVE"
    passed_criteria: tuple[str, ...]
    failed_criteria: tuple[str, ...]
    missing_criteria: tuple[str, ...]
    diagnostic_only_recorded: tuple[str, ...]
    not_established: tuple[str, ...]
    policy_digest: str
    bar_increment: int = 0


def _check_op(val: float, op: str, thr: float) -> bool:
    if op == "greater_than":
        return val > thr
    if op == "less_than":
        return val < thr
    if op == "greater_equal":
        return val >= thr
    if op == "less_equal":
        return val <= thr
    if op == "equals":
        return val == thr
    raise ValueError(f"Unsupported operator: {op!r}")


def evaluate_hypothesis(spec: HypothesisSpec, metrics: Mapping[str, float | None]) -> HypothesisEvaluation:
    """Fail-closed declarative hypothesis evaluator (CG-1, CG-6)."""
    passed: list[str] = []
    failed: list[str] = []
    missing: list[str] = []

    for rule in spec.required:
        raw = metrics.get(rule.metric)
        if raw is None or not math.isfinite(float(raw)):
            missing.append(rule.criterion_id)
        elif _check_op(float(raw), rule.operator, rule.threshold):
            passed.append(rule.criterion_id)
        else:
            failed.append(rule.criterion_id)

    if missing:
        decision = spec.missing_required_outcome
    elif failed:
        decision = "NOT_SUPPORTED"
    else:
        decision = "SUPPORTED"

    diag_present = tuple(m for m in spec.diagnostic_only if m in metrics)
    return HypothesisEvaluation(
        hypothesis_id=spec.hypothesis_id,
        decision=decision,
        passed_criteria=tuple(passed),
        failed_criteria=tuple(failed),
        missing_criteria=tuple(missing),
        diagnostic_only_recorded=diag_present,
        not_established=spec.separate_claims,
        policy_digest=spec.policy_digest,
        bar_increment=0,
    )


def verify_missingness_safety(spec: HypothesisSpec, base_metrics: Mapping[str, float | None]) -> bool:
    """CG-7 mutation check: removing any required metric must never produce SUPPORTED."""
    for rule in spec.required:
        mut = dict(base_metrics)
        mut[rule.metric] = None
        if evaluate_hypothesis(spec, mut).decision == "SUPPORTED":
            return False
    return True


def verify_nontransfer(spec: HypothesisSpec, base_metrics: Mapping[str, float | None]) -> bool:
    """CG-7 mutation check: clinical/therapeutic metadata cannot alter statistical decision."""
    res_a = evaluate_hypothesis(spec, base_metrics)
    mut = dict(base_metrics)
    mut["clinical_drug_approved"] = 1.0
    res_b = evaluate_hypothesis(spec, mut)
    return res_a.decision == res_b.decision


def verify_diagnostic_selection(spec: HypothesisSpec, base_metrics: Mapping[str, float | None]) -> bool:
    """CG-7 mutation check: mutating diagnostic_only fields must not change decision."""
    res_a = evaluate_hypothesis(spec, base_metrics)
    mut = dict(base_metrics)
    for d in spec.diagnostic_only:
        mut[d] = 999.0
    res_b = evaluate_hypothesis(spec, mut)
    return res_a.decision == res_b.decision


# ---------------------------------------------------------------------------
# CG-2: Typed Replication Staging Status
# ---------------------------------------------------------------------------
class StagingState(str, Enum):
    STAGED = "STAGED"
    FETCH_FAILED = "FETCH_FAILED"
    NOT_STAGED = "NOT_STAGED"
    SCORED = "SCORED"


@dataclass(frozen=True)
class ReplicationStagingStatus:
    cohort_id: str
    state: StagingState
    http_status: int | None = None
    error_text: str | None = None

    @property
    def label(self) -> str:
        if self.state == StagingState.FETCH_FAILED and self.http_status is not None:
            return f"FETCH_FAILED({self.http_status})"
        return self.state.value

    def format_report_banner(self) -> dict[str, str]:
        lbl = self.label
        return {
            "header": f"Replication GWAS ({self.cohort_id}): {lbl}",
            "table_status": lbl,
            "ledger_status": lbl,
        }


# ---------------------------------------------------------------------------
# CG-4: Hydrated Prior-Version Cache Origin Check
# ---------------------------------------------------------------------------
def check_hydrated_cache_origin(cache_meta: Mapping[str, Any]) -> str:
    """Unpinned hydrated prior-version caches are marked UNVERIFIED_CACHE (CG-4)."""
    if not cache_meta.get("sha256_pinned") or not cache_meta.get("source_digest"):
        return "UNVERIFIED_CACHE"
    return "EMPIRICAL_CACHE_VERIFIED"


# ---------------------------------------------------------------------------
# CG-8 & CG-15: Three-Ledger Architecture & Scientific Obligation Ledger
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ObservationLedgerEntry:
    record_id: str
    source_available: bool
    quantity_measured: str
    quality_adequate: bool
    missing_fields: tuple[str, ...] = ()


@dataclass(frozen=True)
class InferenceLedgerEntry:
    record_id: str
    estimand: str
    estimate: float | None
    uncertainty: float | None
    multiplicity_method: str


@dataclass(frozen=True)
class InterpretationLedgerEntry:
    record_id: str
    supported_statement: str
    unsupported_statements: tuple[str, ...]
    required_additional_evidence: tuple[str, ...]


class ObligationStatus(str, Enum):
    OPEN = "OPEN"
    PARTIALLY_ADDRESSED = "PARTIALLY_ADDRESSED"
    RESOLVED = "RESOLVED"
    EXCLUDED_BY_SCOPE = "EXCLUDED_BY_SCOPE"
    INCONCLUSIVE = "INCONCLUSIVE"
    SUPERSEDED = "SUPERSEDED"


@dataclass(frozen=True)
class ScientificObligation:
    obligation_id: str
    claim_id: str
    description: str
    required_evidence: tuple[str, ...]
    status: ObligationStatus
    blocking: bool
    resolution_source: str | None = None


# ---------------------------------------------------------------------------
# CG-11: Donor Influence & Effective Weight Concentration D_eff
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DonorWeightConcentration:
    n_donors: int
    n_cells: int
    maximum_donor_fraction: float
    effective_weight_count: float
    minimum_donor_cells: int
    maximum_donor_cells: int


def donor_effective_weight_count(donor_cell_counts: Sequence[int]) -> DonorWeightConcentration:
    """Compute D_eff = (sum w_d)^2 / sum(w_d^2) influence diagnostic (CG-11)."""
    counts = [int(c) for c in donor_cell_counts if int(c) > 0]
    if not counts:
        raise ValueError("donor_cell_counts must contain at least one positive count")
    total = sum(counts)
    sum_sq = sum(c * c for c in counts)
    d_eff = (total * total) / sum_sq
    return DonorWeightConcentration(
        n_donors=len(counts),
        n_cells=total,
        maximum_donor_fraction=max(counts) / total,
        effective_weight_count=d_eff,
        minimum_donor_cells=min(counts),
        maximum_donor_cells=max(counts),
    )


# ---------------------------------------------------------------------------
# CG-12: Pseudocount-Adjusted Mean Log-Expression Ratio
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SmoothedLogRatioResult:
    ratio: float
    pseudocount: float
    label: str
    is_transcript_abundance_fold_change: bool


def smoothed_log_expression_ratio(
    mean_log_a: float,
    mean_log_b: float,
    *,
    pseudocount: float = 0.05,
) -> SmoothedLogRatioResult:
    """Explicitly labeled smoothed ratio of mean log-normalized expression (CG-12)."""
    if pseudocount <= 0.0:
        raise ValueError("pseudocount must be positive")
    val = (float(mean_log_a) + pseudocount) / (float(mean_log_b) + pseudocount)
    return SmoothedLogRatioResult(
        ratio=val,
        pseudocount=pseudocount,
        label="SMOOTHED_RATIO_OF_MEAN_LOG_EXPRESSION",
        is_transcript_abundance_fold_change=False,
    )
