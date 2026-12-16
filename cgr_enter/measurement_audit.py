"""CGR-07: Cross-platform measurement validity audit — probes, reference versions, expression floors, and concordance (cgr-enter v8.0.0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np


class MeasurementClaimStatus(str, Enum):
    """Epistemic status for individual measurement-audit claims (CGR-07 / E103-12)."""

    OBSERVED = "OBSERVED"
    NOT_OBSERVED = "NOT_OBSERVED"
    SUPPORTED = "SUPPORTED"
    NOT_SUPPORTED = "NOT_SUPPORTED"
    UNVERIFIED = "UNVERIFIED"
    NOT_CONCLUSIVELY_ESTABLISHED = "NOT_CONCLUSIVELY_ESTABLISHED"


@dataclass(frozen=True)
class ProbeAnnotationAudit:
    """CGR-07 probe-to-gene multiplicity and sibling-probe concordance audit.

    Strictly separates observed probe ambiguity/discordance from unverified physical
    cross-hybridization claims (E103-12).
    """

    gene_symbol: str
    probe_mappings: dict[str, tuple[str, ...]]
    ambiguous_probes: tuple[str, ...]
    probe_ambiguity_observed: bool
    sibling_probe_correlation: float | None
    sibling_discordance_observed: bool
    exact_25mer_verified: bool
    cross_hybridization_status: MeasurementClaimStatus
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_symbol": self.gene_symbol,
            "probe_mappings": {k: list(v) for k, v in self.probe_mappings.items()},
            "ambiguous_probes": list(self.ambiguous_probes),
            "probe_ambiguity_observed": self.probe_ambiguity_observed,
            "sibling_probe_correlation": self.sibling_probe_correlation,
            "sibling_discordance_observed": self.sibling_discordance_observed,
            "exact_25mer_verified": self.exact_25mer_verified,
            "cross_hybridization_status": self.cross_hybridization_status.value,
            "notes": list(self.notes),
        }


def audit_probe_annotations(
    gene_symbol: str,
    probe_mappings: Mapping[str, Sequence[str]],
    *,
    sibling_probe_correlation: float | None = None,
    discordance_threshold: float = 0.30,
    exact_25mer_verified: bool = False,
) -> ProbeAnnotationAudit:
    """Audit probe-to-gene multiplicity and sibling-probe agreement without overclaiming cross-hybridization."""
    norm_map: dict[str, tuple[str, ...]] = {}
    ambiguous: list[str] = []
    for probe_id, targets in probe_mappings.items():
        cleaned = tuple(sorted(set(str(t).strip() for t in targets if str(t).strip())))
        norm_map[str(probe_id)] = cleaned
        if len(cleaned) > 1:
            ambiguous.append(str(probe_id))

    amb_obs = len(ambiguous) > 0
    sib_disc = (
        sibling_probe_correlation is not None
        and np.isfinite(sibling_probe_correlation)
        and float(sibling_probe_correlation) < discordance_threshold
    )

    notes: list[str] = []
    if exact_25mer_verified:
        xh_status = MeasurementClaimStatus.OBSERVED
    else:
        xh_status = MeasurementClaimStatus.UNVERIFIED
        if amb_obs or sib_disc:
            notes.append(
                "Probe multiplicity or sibling discordance is observed, but physical cross-hybridization "
                "remains UNVERIFIED without direct empirical 25-mer alignment."
            )

    return ProbeAnnotationAudit(
        gene_symbol=gene_symbol,
        probe_mappings=norm_map,
        ambiguous_probes=tuple(sorted(ambiguous)),
        probe_ambiguity_observed=amb_obs,
        sibling_probe_correlation=(
            float(sibling_probe_correlation) if sibling_probe_correlation is not None else None
        ),
        sibling_discordance_observed=sib_disc,
        exact_25mer_verified=bool(exact_25mer_verified),
        cross_hybridization_status=xh_status,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class ReferenceVersionAudit:
    """CGR-07 reference-genome / Ensembl stable ID audit (ESI-012 / E103-12).

    Identifier discrepancies across GENCODE/Ensembl releases NEVER prove Cell Ranger
    read-discard causation unless read-level assignment was directly audited.
    """

    gene_symbol: str
    version_to_ensembl_id: dict[str, str]
    unique_ensembl_ids: tuple[str, ...]
    identifier_discrepancy_observed: bool
    cell_ranger_read_audit_performed: bool
    read_discard_status: MeasurementClaimStatus
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_symbol": self.gene_symbol,
            "version_to_ensembl_id": dict(self.version_to_ensembl_id),
            "unique_ensembl_ids": list(self.unique_ensembl_ids),
            "identifier_discrepancy_observed": self.identifier_discrepancy_observed,
            "cell_ranger_read_audit_performed": self.cell_ranger_read_audit_performed,
            "read_discard_status": self.read_discard_status.value,
            "notes": list(self.notes),
        }


def audit_reference_versions(
    gene_symbol: str,
    version_to_ensembl_id: Mapping[str, str],
    *,
    cell_ranger_read_audit_performed: bool = False,
    read_discard_confirmed: bool = False,
) -> ReferenceVersionAudit:
    """Audit stable gene identifier consistency across reference releases (ESI-012)."""
    clean_map = {str(k): str(v).strip() for k, v in version_to_ensembl_id.items()}
    unique_ids = tuple(sorted(set(clean_map.values())))
    discrepancy = len(unique_ids) > 1

    notes: list[str] = []
    if cell_ranger_read_audit_performed:
        rd_status = (
            MeasurementClaimStatus.OBSERVED
            if read_discard_confirmed
            else MeasurementClaimStatus.NOT_OBSERVED
        )
    else:
        rd_status = MeasurementClaimStatus.UNVERIFIED
        if discrepancy:
            notes.append(
                "Stable Ensembl IDs differ across reference versions, but Cell Ranger read-discard "
                "mechanism remains UNVERIFIED without direct read-level quantification audit (ESI-012)."
            )

    return ReferenceVersionAudit(
        gene_symbol=gene_symbol,
        version_to_ensembl_id=clean_map,
        unique_ensembl_ids=unique_ids,
        identifier_discrepancy_observed=discrepancy,
        cell_ranger_read_audit_performed=bool(cell_ranger_read_audit_performed),
        read_discard_status=rd_status,
        notes=tuple(notes),
    )


@dataclass(frozen=True)
class ExpressionFloorAudit:
    """CGR-07 expression floor, zero-variance clamping, and low-abundance audit."""

    platform: str
    n_samples: int
    median_value: float
    max_value: float
    variance: float
    floor_clamped: bool
    low_abundance_supported: bool
    low_abundance_threshold: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "platform": self.platform,
            "n_samples": self.n_samples,
            "median_value": self.median_value,
            "max_value": self.max_value,
            "variance": self.variance,
            "floor_clamped": self.floor_clamped,
            "low_abundance_supported": self.low_abundance_supported,
            "low_abundance_threshold": self.low_abundance_threshold,
        }


def audit_expression_floor(
    values: Sequence[float] | np.ndarray,
    *,
    platform: str = "bulk_rnaseq",
    low_abundance_threshold: float = 1.0,
    variance_eps: float = 1e-12,
) -> ExpressionFloorAudit:
    """Detect zero-variance floor-clamped probes/features and low bulk abundance."""
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        raise ValueError("values must contain at least one finite observation.")
    med = float(np.median(finite))
    mx = float(np.max(finite))
    var = float(np.var(finite))
    clamped = bool(var <= variance_eps)
    low_abund = bool(med < low_abundance_threshold)

    return ExpressionFloorAudit(
        platform=platform,
        n_samples=int(finite.size),
        median_value=med,
        max_value=mx,
        variance=var,
        floor_clamped=clamped,
        low_abundance_supported=low_abund,
        low_abundance_threshold=float(low_abundance_threshold),
    )


@dataclass(frozen=True)
class MeasurementConcordanceReport:
    """CGR-07 cross-platform measurement concordance report (Study 103EvB / E103-12)."""

    gene_symbol: str
    measurement_state: str  # MEASUREMENT.VALID | MEASUREMENT.AMBIGUOUS | MEASUREMENT.INVALID
    probe_audit: ProbeAnnotationAudit | None
    reference_audit: ReferenceVersionAudit | None
    floor_audits: tuple[ExpressionFloorAudit, ...]
    claim_statuses: dict[str, str]
    platform_effects: dict[str, float]
    platform_conflict_detected: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "gene_symbol": self.gene_symbol,
            "measurement_state": self.measurement_state,
            "probe_audit": self.probe_audit.to_dict() if self.probe_audit is not None else None,
            "reference_audit": (
                self.reference_audit.to_dict() if self.reference_audit is not None else None
            ),
            "floor_audits": [f.to_dict() for f in self.floor_audits],
            "claim_statuses": dict(self.claim_statuses),
            "platform_effects": dict(self.platform_effects),
            "platform_conflict_detected": self.platform_conflict_detected,
        }


def build_measurement_concordance_report(
    gene_symbol: str,
    *,
    probe_audit: ProbeAnnotationAudit | None = None,
    reference_audit: ReferenceVersionAudit | None = None,
    floor_audits: Sequence[ExpressionFloorAudit] = (),
    platform_effects: Mapping[str, float] | None = None,
) -> MeasurementConcordanceReport:
    """Synthesize CGR-07 measurement validity report separating observed ambiguity from unverified artifacts."""
    claims: dict[str, str] = {}
    ambiguous = False

    if probe_audit is not None:
        claims["probe_annotations_ambiguous"] = (
            MeasurementClaimStatus.OBSERVED.value
            if probe_audit.probe_ambiguity_observed
            else MeasurementClaimStatus.NOT_OBSERVED.value
        )
        claims["sibling_probes_discordant"] = (
            MeasurementClaimStatus.OBSERVED.value
            if probe_audit.sibling_discordance_observed
            else MeasurementClaimStatus.NOT_OBSERVED.value
        )
        claims["cross_hybridization_explains_signal"] = probe_audit.cross_hybridization_status.value
        if probe_audit.probe_ambiguity_observed or probe_audit.sibling_discordance_observed:
            ambiguous = True
    else:
        claims["cross_hybridization_explains_signal"] = MeasurementClaimStatus.UNVERIFIED.value

    if reference_audit is not None:
        claims["stable_identifiers_differ"] = (
            MeasurementClaimStatus.OBSERVED.value
            if reference_audit.identifier_discrepancy_observed
            else MeasurementClaimStatus.NOT_OBSERVED.value
        )
        claims["cell_ranger_read_discard_mechanism"] = reference_audit.read_discard_status.value
        if reference_audit.identifier_discrepancy_observed:
            ambiguous = True
    else:
        claims["cell_ranger_read_discard_mechanism"] = MeasurementClaimStatus.UNVERIFIED.value

    any_clamped = any(f.floor_clamped for f in floor_audits)
    any_low = any(f.low_abundance_supported for f in floor_audits)
    claims["floor_clamping_observed"] = (
        MeasurementClaimStatus.OBSERVED.value
        if any_clamped
        else MeasurementClaimStatus.NOT_OBSERVED.value
    )
    claims["low_bulk_abundance"] = (
        MeasurementClaimStatus.SUPPORTED.value
        if any_low
        else MeasurementClaimStatus.NOT_SUPPORTED.value
    )
    claims["three_prime_dropout_excluded"] = MeasurementClaimStatus.NOT_CONCLUSIVELY_ESTABLISHED.value

    if any_clamped:
        ambiguous = True

    eff_map = {str(k): float(v) for k, v in platform_effects.items()} if platform_effects else {}
    conflict = False
    if len(eff_map) >= 2:
        vals = list(eff_map.values())
        if (max(vals) > 0.5 and min(vals) < 0.1) or (max(vals) > 0.0 and min(vals) < 0.0):
            conflict = True
            ambiguous = True

    state = "MEASUREMENT.AMBIGUOUS" if ambiguous else "MEASUREMENT.VALID"

    return MeasurementConcordanceReport(
        gene_symbol=gene_symbol,
        measurement_state=state,
        probe_audit=probe_audit,
        reference_audit=reference_audit,
        floor_audits=tuple(floor_audits),
        claim_statuses=claims,
        platform_effects=eff_map,
        platform_conflict_detected=conflict,
    )
