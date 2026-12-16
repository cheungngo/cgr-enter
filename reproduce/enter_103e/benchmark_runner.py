"""ENTER-103E-R2 Integration Benchmark: three-mode replay & scientific diff classifier (Plan II Section 12)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class BenchmarkMode(str, Enum):
    HISTORICAL_REPLAY = "HISTORICAL_REPLAY"
    CONTRACT_PRESERVING_MIGRATION = "CONTRACT_PRESERVING_MIGRATION"
    CORRECTED_SCIENTIFIC_DESIGN = "CORRECTED_SCIENTIFIC_DESIGN"


class ScientificDiffReason(str, Enum):
    UNCHANGED = "UNCHANGED"
    DISPLAY_ONLY = "DISPLAY_ONLY"
    NUMERICAL_CORRECTION = "NUMERICAL_CORRECTION"
    BACKEND_CHANGE = "BACKEND_CHANGE"
    INPUT_CORRECTION = "INPUT_CORRECTION"
    MISSINGNESS_CORRECTION = "MISSINGNESS_CORRECTION"
    ELIGIBILITY_CHANGE = "ELIGIBILITY_CHANGE"
    ESTIMAND_CHANGE = "ESTIMAND_CHANGE"
    MULTIPLICITY_CORRECTION = "MULTIPLICITY_CORRECTION"
    DEPENDENCE_CORRECTION = "DEPENDENCE_CORRECTION"
    POLICY_CHANGE = "POLICY_CHANGE"
    NEW_DATA = "NEW_DATA"
    UNRESOLVED_DIFFERENCE = "UNRESOLVED_DIFFERENCE"


@dataclass(frozen=True)
class ScientificDiffEntry:
    item_id: str
    historical_status: str
    migrated_status: str
    reason: ScientificDiffReason
    explanation: str


def run_enter_103e_r2_fixture_diff(mode: BenchmarkMode) -> list[ScientificDiffEntry]:
    """Run frozen ENTER-103E-R2 synthetic/historical regression fixtures."""
    if mode == BenchmarkMode.HISTORICAL_REPLAY:
        return [
            ScientificDiffEntry("SPINK5_GTEx_Whole_Blood", "F=16_MASHR_MR", "F=16_MASHR_MR", ScientificDiffReason.UNCHANGED, "Historical replay preserves printed state for audit."),
            ScientificDiffEntry("103EvC_Replication_GCST90244787", "NONE_STAGED_404", "NONE_STAGED_404", ScientificDiffReason.UNCHANGED, "Historical HTTP 404 preserved."),
        ]
    return [
        ScientificDiffEntry(
            "SPINK5_GTEx_Whole_Blood",
            "F=16_MASHR_MR",
            "INVALID_INPUT_DOMAIN",
            ScientificDiffReason.ELIGIBILITY_CHANGE,
            "Prediction-model weights do not constitute marginal eQTL effects and uncertainty.",
        ),
        ScientificDiffEntry(
            "103EvA_26_NONE_Rows",
            "WEAK_IV_UNDERPOWERED",
            "SOURCE.UNAVAILABLE",
            ScientificDiffReason.MISSINGNESS_CORRECTION,
            "Absent eQTL sources are unavailable rather than measured weak instruments.",
        ),
        ScientificDiffEntry(
            "103EvC_Replication_GCST90244787",
            "TITLE_CLAIMS_REPLICATION",
            "FETCH_FAILED(404)",
            ScientificDiffReason.POLICY_CHANGE,
            "Failed fetch propagates FETCH_FAILED(404) into header, tables, and ledger.",
        ),
    ]
