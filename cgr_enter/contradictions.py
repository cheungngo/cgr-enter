"""CGR-08 & Section 11: Cross-modal ContradictionEngine and fail-closed 8-axis adjudication (cgr-enter v8.0.0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Sequence

from cgr_enter.lifted import BAR_INCREMENT


class TensionCategory(str, Enum):
    """CGR-08 cross-modal tension classification."""

    DIRECTLY_CONTRADICTORY = "DIRECTLY_CONTRADICTORY"
    DIFFERENT_ESTIMANDS = "DIFFERENT_ESTIMANDS"
    DIFFERENT_POPULATIONS = "DIFFERENT_POPULATIONS"
    MEASUREMENT_CONFLICT = "MEASUREMENT_CONFLICT"
    MODEL_DEPENDENT = "MODEL_DEPENDENT"
    INSUFFICIENT_INFORMATION = "INSUFFICIENT_INFORMATION"


class GateCheckState(str, Enum):
    """Section 3.4 / 11 fail-closed validation gate states (ESI-002 / E103-23)."""

    PASS = "PASS"
    FAIL = "FAIL"
    MISSING = "MISSING"
    NOT_RUN = "NOT_RUN"
    UNDERPOWERED = "UNDERPOWERED"
    NOT_APPLICABLE = "NOT_APPLICABLE"
    INVALID = "INVALID"


@dataclass(frozen=True)
class ModalObservation:
    """Single cross-modal observation registered with the ContradictionEngine."""

    obs_id: str
    entity: str
    modality: str
    estimand: str
    population: str = "primary"
    compartment: str = "bulk"
    direction: int = 0  # +1, -1, or 0
    effect_size: float | None = None
    p_value: float | None = None
    supported: bool = False
    measurement_valid: bool = True
    model_family: str = "default"
    sufficient_information: bool = True
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "obs_id": self.obs_id,
            "entity": self.entity,
            "modality": self.modality,
            "estimand": self.estimand,
            "population": self.population,
            "compartment": self.compartment,
            "direction": self.direction,
            "effect_size": self.effect_size,
            "p_value": self.p_value,
            "supported": self.supported,
            "measurement_valid": self.measurement_valid,
            "model_family": self.model_family,
            "sufficient_information": self.sufficient_information,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ContradictionRecord:
    """Classified tension between two cross-modal observations (CGR-08)."""

    tension_id: str
    entity: str
    obs_a_id: str
    obs_b_id: str
    category: TensionCategory
    summary: str
    resolution_ceiling: str
    requires_open_problem: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "tension_id": self.tension_id,
            "entity": self.entity,
            "obs_a_id": self.obs_a_id,
            "obs_b_id": self.obs_b_id,
            "category": self.category.value,
            "summary": self.summary,
            "resolution_ceiling": self.resolution_ceiling,
            "requires_open_problem": self.requires_open_problem,
        }


class ContradictionEngine:
    """CGR-08 cross-modal contradiction and tension classifier.

    Preserves tensions across modalities without silently picking the more favorable result.
    """

    def __init__(self, observations: Sequence[ModalObservation] = ()) -> None:
        self._observations: list[ModalObservation] = list(observations)

    def register(self, observation: ModalObservation) -> None:
        self._observations.append(observation)

    @property
    def observations(self) -> tuple[ModalObservation, ...]:
        return tuple(self._observations)

    @staticmethod
    def classify_pair(
        a: ModalObservation,
        b: ModalObservation,
        *,
        tension_id: str = "T1",
    ) -> ContradictionRecord | None:
        """Classify whether two observations on the same entity represent a scientific tension."""
        if a.entity != b.entity:
            return None

        disagrees_support = a.supported != b.supported
        disagrees_direction = (a.direction != 0 and b.direction != 0 and a.direction != b.direction)
        if not disagrees_support and not disagrees_direction:
            return None

        if (not a.measurement_valid) or (not b.measurement_valid):
            return ContradictionRecord(
                tension_id=tension_id,
                entity=a.entity,
                obs_a_id=a.obs_id,
                obs_b_id=b.obs_id,
                category=TensionCategory.MEASUREMENT_CONFLICT,
                summary=(
                    f"{a.entity}: {a.modality} ({a.obs_id}) vs {b.modality} ({b.obs_id}) "
                    "disagree with compromised measurement validity."
                ),
                resolution_ceiling="MEASUREMENT_AUDIT_REQUIRED",
            )

        if (not a.sufficient_information) or (not b.sufficient_information):
            return ContradictionRecord(
                tension_id=tension_id,
                entity=a.entity,
                obs_a_id=a.obs_id,
                obs_b_id=b.obs_id,
                category=TensionCategory.INSUFFICIENT_INFORMATION,
                summary=(
                    f"{a.entity}: {a.obs_id} vs {b.obs_id} cannot be reconciled due to "
                    "insufficient coverage or power."
                ),
                resolution_ceiling="INSUFFICIENT_INFORMATION",
            )

        if a.estimand != b.estimand or a.compartment != b.compartment:
            return ContradictionRecord(
                tension_id=tension_id,
                entity=a.entity,
                obs_a_id=a.obs_id,
                obs_b_id=b.obs_id,
                category=TensionCategory.DIFFERENT_ESTIMANDS,
                summary=(
                    f"{a.entity}: {a.obs_id} ({a.estimand}/{a.compartment}) vs "
                    f"{b.obs_id} ({b.estimand}/{b.compartment}) target different estimands or compartments."
                ),
                resolution_ceiling="SEPARATE_ESTIMANDS_PRESERVED",
            )

        if a.population != b.population:
            return ContradictionRecord(
                tension_id=tension_id,
                entity=a.entity,
                obs_a_id=a.obs_id,
                obs_b_id=b.obs_id,
                category=TensionCategory.DIFFERENT_POPULATIONS,
                summary=(
                    f"{a.entity}: {a.obs_id} ({a.population}) vs {b.obs_id} ({b.population}) "
                    "reflect different study populations or treatment contexts."
                ),
                resolution_ceiling="POPULATION_CONTEXT_REQUIRED",
            )

        if a.model_family != b.model_family:
            return ContradictionRecord(
                tension_id=tension_id,
                entity=a.entity,
                obs_a_id=a.obs_id,
                obs_b_id=b.obs_id,
                category=TensionCategory.MODEL_DEPENDENT,
                summary=(
                    f"{a.entity}: {a.obs_id} ({a.model_family}) vs {b.obs_id} ({b.model_family}) "
                    "are sensitive to statistical model or adjustment choice."
                ),
                resolution_ceiling="MODEL_SENSITIVITY_CEILING",
            )

        return ContradictionRecord(
            tension_id=tension_id,
            entity=a.entity,
            obs_a_id=a.obs_id,
            obs_b_id=b.obs_id,
            category=TensionCategory.DIRECTLY_CONTRADICTORY,
            summary=(
                f"{a.entity}: {a.obs_id} and {b.obs_id} directly contradict on the same "
                f"estimand ({a.estimand}), population ({a.population}), and model ({a.model_family})."
            ),
            resolution_ceiling="BLOCKED_DIRECT_CONTRADICTION",
        )

    def analyze(self) -> tuple[ContradictionRecord, ...]:
        """Scan all registered observations and return classified cross-modal tensions."""
        records: list[ContradictionRecord] = []
        idx = 1
        n = len(self._observations)
        for i in range(n):
            for j in range(i + 1, n):
                rec = self.classify_pair(
                    self._observations[i],
                    self._observations[j],
                    tension_id=f"T{idx}",
                )
                if rec is not None:
                    records.append(rec)
                    idx += 1
        return tuple(records)


@dataclass(frozen=True)
class AxisStatus:
    """Single typed claim dimension in the Section 11.2 eight-axis adjudication."""

    axis: str
    status: str
    supported: bool
    gate_state: GateCheckState
    limitations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "axis": self.axis,
            "status": self.status,
            "supported": self.supported,
            "gate_state": self.gate_state.value,
            "limitations": list(self.limitations),
        }


@dataclass(frozen=True)
class EightAxisAdjudication:
    """Section 11.2 fail-closed 8-axis adjudication replacing mechanistic tiers (BAR_INCREMENT = 0).

    Enforces:
    - E103-23: Any required gate in {MISSING, NOT_RUN, UNDERPOWERED, INVALID, FAIL} blocks promotion.
    - E103-24: Clinical annotation is stored on the decoupled ``clinical`` axis and NEVER alters
      statistical evidence axes or promotion status.
    - ESI-007: ``mechanism`` is NEVER auto-derived from computational association/localization.
    """

    entity_id: str
    hypothesis_id: str
    measurement: AxisStatus
    association: AxisStatus
    localization: AxisStatus
    replication: AxisStatus
    robustness: AxisStatus
    temporal: AxisStatus
    mechanism: AxisStatus
    clinical: AxisStatus
    required_gates: dict[str, str]
    blocking_gates: tuple[str, ...]
    promotable: bool
    contradictions: tuple[ContradictionRecord, ...] = ()
    bar_increment: int = BAR_INCREMENT

    def __post_init__(self) -> None:
        if self.bar_increment != 0:
            raise ValueError(f"BAR_INCREMENT must be 0, got {self.bar_increment}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "entity_id": self.entity_id,
            "hypothesis_id": self.hypothesis_id,
            "bar_increment": self.bar_increment,
            "promotable": self.promotable,
            "required_gates": dict(self.required_gates),
            "blocking_gates": list(self.blocking_gates),
            "axes": {
                "measurement": self.measurement.to_dict(),
                "association": self.association.to_dict(),
                "localization": self.localization.to_dict(),
                "replication": self.replication.to_dict(),
                "robustness": self.robustness.to_dict(),
                "temporal": self.temporal.to_dict(),
                "mechanism": self.mechanism.to_dict(),
                "clinical": self.clinical.to_dict(),
            },
            "contradictions": [c.to_dict() for c in self.contradictions],
        }


def adjudicate_eight_axis(
    *,
    entity_id: str,
    hypothesis_id: str,
    required_gates: Mapping[str, GateCheckState],
    measurement_valid: bool = True,
    association_supported: bool = False,
    localization_supported: bool = False,
    independent_replications: int = 0,
    robustness_passed: bool = False,
    temporal_established: bool = False,
    experimental_mechanism_verified: bool = False,
    clinical_annotation: str | None = None,
    contradictions: Sequence[ContradictionRecord] = (),
) -> EightAxisAdjudication:
    """Fail-closed 8-axis evidence adjudication (Section 11.2, E103-23, E103-24, BAR_INCREMENT = 0)."""
    if len(required_gates) == 0:
        raise ValueError("required_gates must contain at least one explicit validation gate.")

    blocking: list[str] = []
    gate_strs: dict[str, str] = {}
    for gname, gstate in required_gates.items():
        gate_strs[str(gname)] = gstate.value
        if gstate is not GateCheckState.PASS:
            blocking.append(f"{gname}:{gstate.value}")

    if not measurement_valid:
        blocking.append("measurement:INVALID_OR_AMBIGUOUS")

    for c in contradictions:
        if c.category is TensionCategory.DIRECTLY_CONTRADICTORY:
            blocking.append(f"contradiction:{c.tension_id}:DIRECTLY_CONTRADICTORY")

    promotable = len(blocking) == 0 and association_supported

    ax_measurement = AxisStatus(
        axis="measurement",
        status="MEASUREMENT.VALID" if measurement_valid else "MEASUREMENT.AMBIGUOUS",
        supported=bool(measurement_valid),
        gate_state=GateCheckState.PASS if measurement_valid else GateCheckState.FAIL,
    )
    ax_association = AxisStatus(
        axis="association",
        status="ASSOCIATION.SUPPORTED" if association_supported else "ASSOCIATION.INCONCLUSIVE",
        supported=bool(association_supported),
        gate_state=GateCheckState.PASS if association_supported else GateCheckState.FAIL,
    )
    ax_localization = AxisStatus(
        axis="localization",
        status="LOCALIZATION.SUPPORTED" if localization_supported else "LOCALIZATION.UNRESOLVED",
        supported=bool(localization_supported),
        gate_state=GateCheckState.PASS if localization_supported else GateCheckState.NOT_RUN,
    )
    rep_ok = int(independent_replications) >= 1
    ax_replication = AxisStatus(
        axis="replication",
        status="REPLICATION.INDEPENDENT" if rep_ok else "REPLICATION.NOT_RUN",
        supported=rep_ok,
        gate_state=GateCheckState.PASS if rep_ok else GateCheckState.NOT_RUN,
        limitations=() if rep_ok else ("NO_INDEPENDENT_REPLICATION",),
    )
    ax_robustness = AxisStatus(
        axis="robustness",
        status="ROBUSTNESS.PASSED" if robustness_passed else "ROBUSTNESS.UNVERIFIED",
        supported=bool(robustness_passed),
        gate_state=GateCheckState.PASS if robustness_passed else GateCheckState.NOT_RUN,
    )
    ax_temporal = AxisStatus(
        axis="temporal",
        status="TEMPORAL.ESTABLISHED" if temporal_established else "TEMPORAL.NOT_ESTABLISHED",
        supported=bool(temporal_established),
        gate_state=GateCheckState.PASS if temporal_established else GateCheckState.NOT_RUN,
    )
    # Decoupled mechanism axis (never auto-derived from association/localization)
    ax_mechanism = AxisStatus(
        axis="mechanism",
        status=(
            "MECHANISM.EXPERIMENTAL_PERTURBATION_VERIFIED"
            if experimental_mechanism_verified
            else "MECHANISM.NOT_TESTED"
        ),
        supported=bool(experimental_mechanism_verified),
        gate_state=GateCheckState.PASS if experimental_mechanism_verified else GateCheckState.NOT_RUN,
        limitations=() if experimental_mechanism_verified else ("OBSERVATIONAL_ONLY_BAR_INCREMENT_0",),
    )
    # Decoupled clinical axis (E103-24: clinical annotation NEVER alters statistical evidence or promotion)
    ax_clinical = AxisStatus(
        axis="clinical",
        status=(
            f"CLINICAL.DOCUMENTARY_NOTE:{clinical_annotation}"
            if clinical_annotation is not None
            else "CLINICAL.NOT_EVALUATED"
        ),
        supported=False,
        gate_state=GateCheckState.NOT_APPLICABLE,
        limitations=("NON_TRANSFER_BAR_INCREMENT_0",),
    )

    return EightAxisAdjudication(
        entity_id=entity_id,
        hypothesis_id=hypothesis_id,
        measurement=ax_measurement,
        association=ax_association,
        localization=ax_localization,
        replication=ax_replication,
        robustness=ax_robustness,
        temporal=ax_temporal,
        mechanism=ax_mechanism,
        clinical=ax_clinical,
        required_gates=gate_strs,
        blocking_gates=tuple(blocking),
        promotable=promotable,
        contradictions=tuple(contradictions),
        bar_increment=BAR_INCREMENT,
    )
