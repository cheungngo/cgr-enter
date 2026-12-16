"""CGR-01 & CGR-02: Single-cell expression scale audit and operational compartment contracts (cgr-enter v8.0.0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

from cgr_enter.lifted import LiftedValue, MissingReason


RAW_LIBRARY_SIZE_MISSING: str = "MISSING"


class DetectedScale(str, Enum):
    """Empirically detected expression matrix scale."""

    RAW_COUNTS = "RAW_COUNTS"
    LOG_NORMALIZED = "LOG_NORMALIZED"
    DOUBLE_LOG_TRANSFORMED = "DOUBLE_LOG_TRANSFORMED"
    SCALED_OR_RESIDUALIZED = "SCALED_OR_RESIDUALIZED"
    UNKNOWN = "UNKNOWN"


class LibrarySizeStatus(str, Enum):
    """Availability status of raw UMI library sizes."""

    OBSERVED_RAW = "OBSERVED_RAW"
    MISSING = "MISSING"
    INVALID_RECONSTRUCTION_REFUSED = "INVALID_RECONSTRUCTION_REFUSED"


class ReferenceValidationStatus(str, Enum):
    """Validation tier for cell compartment assignments."""

    UNVALIDATED_OPERATIONAL = "UNVALIDATED_OPERATIONAL"
    MARKER_GATE_ONLY = "MARKER_GATE_ONLY"
    REFERENCE_VALIDATED = "REFERENCE_VALIDATED"


@dataclass(frozen=True)
class ExpressionScaleAudit:
    """CGR-01 audit of single-cell expression scale and raw library-size availability.

    Refuses ``np.expm1(sum_log)`` UMI reconstruction when raw counts are unavailable,
    recording ``library_size_status = LibrarySizeStatus.MISSING`` instead of a fabricated
    library size.
    """

    declared_scale: str
    detected_scale: DetectedScale
    detection_confidence: float
    original_counts_available: bool
    normalization_method: str
    library_size_status: LibrarySizeStatus
    raw_library_size: tuple[float, ...] | None
    double_transformation_risk: bool
    has_negative_values: bool
    negative_value_interpretation: str
    cross_cohort_comparable: bool
    non_integer_fraction: float
    observed_min: float
    observed_max: float
    warnings: tuple[str, ...] = ()

    @property
    def raw_library_size_label(self) -> str:
        if self.raw_library_size is None:
            return RAW_LIBRARY_SIZE_MISSING
        return "OBSERVED"

    def to_dict(self) -> dict[str, Any]:
        return {
            "declared_scale": self.declared_scale,
            "detected_scale": self.detected_scale.value,
            "detection_confidence": self.detection_confidence,
            "original_counts_available": self.original_counts_available,
            "normalization_method": self.normalization_method,
            "library_size_status": self.library_size_status.value,
            "raw_library_size_label": self.raw_library_size_label,
            "n_cells": len(self.raw_library_size) if self.raw_library_size is not None else None,
            "double_transformation_risk": self.double_transformation_risk,
            "has_negative_values": self.has_negative_values,
            "negative_value_interpretation": self.negative_value_interpretation,
            "cross_cohort_comparable": self.cross_cohort_comparable,
            "non_integer_fraction": self.non_integer_fraction,
            "observed_min": self.observed_min,
            "observed_max": self.observed_max,
            "warnings": list(self.warnings),
        }


def audit_expression_scale(
    matrix: np.ndarray | Sequence[Sequence[float]],
    *,
    declared_scale: str = "unknown",
    normalization_method: str = "unknown",
    original_counts_available: bool | None = None,
) -> ExpressionScaleAudit:
    """Inspect a cells x genes matrix and detect raw counts, log-normalized, double-log, or scaled values.

    Never reconstructs raw UMI counts via ``np.expm1(sum_log)``.
    """
    arr = np.asarray(matrix, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Expression matrix must be a non-empty 2D array (cells x genes).")

    finite_mask = np.isfinite(arr)
    if not np.any(finite_mask):
        raise ValueError("Expression matrix contains no finite values.")

    vals = arr[finite_mask]
    obs_min = float(np.min(vals))
    obs_max = float(np.max(vals))
    has_neg = bool(obs_min < -1e-12)

    nonzero = vals[np.abs(vals) > 1e-12]
    if nonzero.size == 0:
        non_int_frac = 0.0
    else:
        non_int_frac = float(np.mean(np.abs(nonzero - np.round(nonzero)) > 1e-6))

    warnings: list[str] = []
    double_risk = False
    neg_interp = "none"

    if has_neg:
        detected = DetectedScale.SCALED_OR_RESIDUALIZED
        confidence = 0.95
        neg_interp = "z_scored_or_residualized_expression"
    elif non_int_frac < 1e-4 and obs_max >= 1.0:
        detected = DetectedScale.RAW_COUNTS
        confidence = 0.95 if obs_max >= 5.0 else 0.75
    elif non_int_frac >= 0.05 and obs_max <= 3.2:
        # log1p(log1p(1e4)) ~= log1p(9.21) ~= 2.32; very compressed positive non-integer range
        detected = DetectedScale.DOUBLE_LOG_TRANSFORMED
        confidence = 0.80
        double_risk = True
        warnings.append(
            "Compressed positive non-integer range (max <= 3.2) indicates high double-log transformation risk."
        )
    elif non_int_frac >= 0.01 and obs_max <= 25.0:
        detected = DetectedScale.LOG_NORMALIZED
        confidence = 0.90
    else:
        detected = DetectedScale.UNKNOWN
        confidence = 0.50
        warnings.append("Unable to unambiguously classify expression scale from value distribution.")

    if declared_scale.lower() in {"raw", "raw_counts", "counts"} and detected is not DetectedScale.RAW_COUNTS:
        warnings.append(
            f"Declared scale '{declared_scale}' disagrees with detected scale '{detected.value}'."
        )
    if declared_scale.lower() in {"log", "log1p", "log_normalized"} and detected is DetectedScale.DOUBLE_LOG_TRANSFORMED:
        double_risk = True

    counts_avail = (
        bool(original_counts_available)
        if original_counts_available is not None
        else (detected is DetectedScale.RAW_COUNTS)
    )

    if detected is DetectedScale.RAW_COUNTS and counts_avail:
        lib_sizes = tuple(float(x) for x in np.sum(np.where(finite_mask, arr, 0.0), axis=1))
        lib_status = LibrarySizeStatus.OBSERVED_RAW
    else:
        lib_sizes = None
        lib_status = LibrarySizeStatus.MISSING
        warnings.append(
            "RAW_LIBRARY_SIZE = MISSING: raw counts unavailable; refusing expm1(sum_log) reconstruction."
        )

    comparable = (not double_risk) and (detected in {DetectedScale.RAW_COUNTS, DetectedScale.LOG_NORMALIZED})

    return ExpressionScaleAudit(
        declared_scale=declared_scale,
        detected_scale=detected,
        detection_confidence=confidence,
        original_counts_available=counts_avail,
        normalization_method=normalization_method,
        library_size_status=lib_status,
        raw_library_size=lib_sizes,
        double_transformation_risk=double_risk,
        has_negative_values=has_neg,
        negative_value_interpretation=neg_interp,
        cross_cohort_comparable=comparable,
        non_integer_fraction=non_int_frac,
        observed_min=obs_min,
        observed_max=obs_max,
        warnings=tuple(warnings),
    )


def reconstruct_library_size(
    matrix: np.ndarray | Sequence[Sequence[float]],
    *,
    scale_audit: ExpressionScaleAudit | None = None,
) -> tuple[LiftedValue, ...]:
    """Return per-cell raw UMI library sizes ONLY when the matrix is verified raw counts.

    Refuses ``np.expm1(sum_log)`` UMI reconstruction on log-normalized or double-transformed
    matrices and returns per-cell typed missing ``LiftedValue`` entries instead (CGR-01).
    """
    arr = np.asarray(matrix, dtype=np.float64)
    n_cells = int(arr.shape[0]) if arr.ndim == 2 else 0
    audit = scale_audit if scale_audit is not None else audit_expression_scale(matrix)
    if audit.detected_scale is not DetectedScale.RAW_COUNTS or not audit.original_counts_available:
        miss = LiftedValue.missing(MissingReason.NOT_PROFILED)
        return tuple(miss for _ in range(n_cells))
    if audit.raw_library_size is None:
        miss = LiftedValue.missing(MissingReason.NOT_PROFILED)
        return tuple(miss for _ in range(n_cells))
    return tuple(LiftedValue.observed(float(v)) for v in audit.raw_library_size)


@dataclass(frozen=True)
class CompartmentAssignment:
    """CGR-02 operational compartment assignment contract."""

    operational_label: str
    required_positive_markers: tuple[str, ...]
    required_negative_markers: tuple[str, ...]
    measured_marker_coverage: float
    missing_required_markers: tuple[str, ...]
    excluded_outcome_markers: tuple[str, ...]
    outcome_leakage_markers: tuple[str, ...]
    competing_labels: tuple[str, ...]
    classification_priority: int
    n_total_cells: int
    n_assigned_cells: int
    assigned_mask: tuple[bool, ...]
    assignment_confidence: float
    ambiguity_flags: tuple[str, ...]
    reference_validation_status: ReferenceValidationStatus
    valid: bool
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "operational_label": self.operational_label,
            "required_positive_markers": list(self.required_positive_markers),
            "required_negative_markers": list(self.required_negative_markers),
            "measured_marker_coverage": self.measured_marker_coverage,
            "missing_required_markers": list(self.missing_required_markers),
            "excluded_outcome_markers": list(self.excluded_outcome_markers),
            "outcome_leakage_markers": list(self.outcome_leakage_markers),
            "competing_labels": list(self.competing_labels),
            "classification_priority": self.classification_priority,
            "n_total_cells": self.n_total_cells,
            "n_assigned_cells": self.n_assigned_cells,
            "assignment_confidence": self.assignment_confidence,
            "ambiguity_flags": list(self.ambiguity_flags),
            "reference_validation_status": self.reference_validation_status.value,
            "valid": self.valid,
            "rejection_reasons": list(self.rejection_reasons),
        }


def _to_operational_label(base_label: str, validation: ReferenceValidationStatus) -> str:
    cleaned = base_label.strip().upper().replace(" ", "_")
    if validation is ReferenceValidationStatus.REFERENCE_VALIDATED:
        return cleaned
    if cleaned.startswith("MARKER_DEFINED_") and cleaned.endswith("_LIKE"):
        return cleaned
    return f"MARKER_DEFINED_{cleaned}_LIKE"


def assign_compartment_operational(
    expression_by_gene: Mapping[str, Sequence[float] | np.ndarray],
    *,
    compartment_name: str,
    required_positive_markers: Sequence[str],
    required_negative_markers: Sequence[str] = (),
    tested_outcome_genes: Sequence[str] = (),
    competing_gates: Mapping[str, Mapping[str, Sequence[str]]] | None = None,
    positive_threshold: float = 0.0,
    classification_priority: int = 1,
    reference_validation_status: ReferenceValidationStatus = ReferenceValidationStatus.UNVALIDATED_OPERATIONAL,
) -> CompartmentAssignment:
    """Assign cells to an operational marker-defined compartment with CGR-02 guards.

    Guards enforced:
    1. Rejects missing required markers (never zero-fills absent genes).
    2. Detects outcome leakage when tested outcome genes overlap gate markers.
    3. Detects competing cell-type gate matches on assigned cells.
    4. Uses operational phenotype labels (e.g. ``MARKER_DEFINED_ILC2_LIKE``) unless
       independently reference-validated.
    """
    pos_req = tuple(required_positive_markers)
    neg_req = tuple(required_negative_markers)
    all_req = pos_req + neg_req
    outcome_set = set(tested_outcome_genes)

    if len(all_req) == 0:
        raise ValueError("At least one required marker must be specified.")

    available_genes = set(expression_by_gene.keys())
    n_cells = 0
    for vec in expression_by_gene.values():
        n_cells = len(vec)
        break

    missing_markers = tuple(m for m in all_req if m not in available_genes)
    coverage = float(len(all_req) - len(missing_markers)) / float(len(all_req))
    leakage = tuple(sorted(set(all_req).intersection(outcome_set)))
    excluded_outcomes = tuple(sorted(outcome_set.difference(set(all_req))))

    rejection_reasons: list[str] = []
    ambiguity_flags: list[str] = []

    if len(missing_markers) > 0:
        rejection_reasons.append(f"MISSING_REQUIRED_MARKERS:{','.join(missing_markers)}")
        ambiguity_flags.append("MISSING_REQUIRED_MARKERS")

    if len(leakage) > 0:
        rejection_reasons.append(f"OUTCOME_LEAKAGE:{','.join(leakage)}")
        ambiguity_flags.append("OUTCOME_LEAKAGE_DETECTED")

    op_label = _to_operational_label(compartment_name, reference_validation_status)

    if len(rejection_reasons) > 0 or n_cells == 0:
        if n_cells == 0:
            rejection_reasons.append("NO_CELLS_PROVIDED")
        return CompartmentAssignment(
            operational_label=op_label,
            required_positive_markers=pos_req,
            required_negative_markers=neg_req,
            measured_marker_coverage=coverage,
            missing_required_markers=missing_markers,
            excluded_outcome_markers=excluded_outcomes,
            outcome_leakage_markers=leakage,
            competing_labels=(),
            classification_priority=classification_priority,
            n_total_cells=n_cells,
            n_assigned_cells=0,
            assigned_mask=tuple(False for _ in range(n_cells)),
            assignment_confidence=0.0,
            ambiguity_flags=tuple(ambiguity_flags),
            reference_validation_status=reference_validation_status,
            valid=False,
            rejection_reasons=tuple(rejection_reasons),
        )

    mask = np.ones(n_cells, dtype=bool)
    for m in pos_req:
        vals = np.asarray(expression_by_gene[m], dtype=np.float64)
        if vals.shape[0] != n_cells:
            raise ValueError(f"Marker '{m}' length {vals.shape[0]} != expected {n_cells}.")
        mask &= np.isfinite(vals) & (vals > positive_threshold)

    for m in neg_req:
        vals = np.asarray(expression_by_gene[m], dtype=np.float64)
        if vals.shape[0] != n_cells:
            raise ValueError(f"Marker '{m}' length {vals.shape[0]} != expected {n_cells}.")
        mask &= np.isfinite(vals) & (vals <= positive_threshold)

    competing_found: list[str] = []
    if competing_gates is not None and np.any(mask):
        for comp_name, gate_spec in competing_gates.items():
            comp_pos = tuple(gate_spec["positive"]) if "positive" in gate_spec else ()
            comp_neg = tuple(gate_spec["negative"]) if "negative" in gate_spec else ()
            if not all(g in available_genes for g in comp_pos + comp_neg):
                continue
            comp_mask = np.ones(n_cells, dtype=bool)
            for g in comp_pos:
                v = np.asarray(expression_by_gene[g], dtype=np.float64)
                comp_mask &= np.isfinite(v) & (v > positive_threshold)
            for g in comp_neg:
                v = np.asarray(expression_by_gene[g], dtype=np.float64)
                comp_mask &= np.isfinite(v) & (v <= positive_threshold)
            if np.any(mask & comp_mask):
                competing_found.append(comp_name)

    if len(competing_found) > 0:
        ambiguity_flags.append("COMPETING_LABEL_OVERLAP")
    if reference_validation_status is not ReferenceValidationStatus.REFERENCE_VALIDATED:
        ambiguity_flags.append("OPERATIONAL_PHENOTYPE_ONLY")

    n_assigned = int(np.sum(mask))
    confidence = 0.85 if reference_validation_status is ReferenceValidationStatus.REFERENCE_VALIDATED else 0.65
    if len(competing_found) > 0:
        confidence = max(0.25, confidence - 0.25)

    return CompartmentAssignment(
        operational_label=op_label,
        required_positive_markers=pos_req,
        required_negative_markers=neg_req,
        measured_marker_coverage=coverage,
        missing_required_markers=missing_markers,
        excluded_outcome_markers=excluded_outcomes,
        outcome_leakage_markers=leakage,
        competing_labels=tuple(sorted(competing_found)),
        classification_priority=classification_priority,
        n_total_cells=n_cells,
        n_assigned_cells=n_assigned,
        assigned_mask=tuple(bool(x) for x in mask),
        assignment_confidence=confidence,
        ambiguity_flags=tuple(ambiguity_flags),
        reference_validation_status=reference_validation_status,
        valid=True,
        rejection_reasons=(),
    )
