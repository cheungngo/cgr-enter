"""Empirical-only perturbation frontiers, canonical intervention registry, SigCom validation, and rebuilt LOPO (cgr-enter v7.0.0)."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Sequence

import numpy as np

from cgr_enter.lifted import LiftedValue, MissingReason


class FrontierTier(str, Enum):
    """Three strictly separated perturbation frontiers."""

    EMPIRICAL_FRONTIER = "EMPIRICAL_FRONTIER"
    PARTIALLY_OBSERVED_FRONTIER = "PARTIALLY_OBSERVED_FRONTIER"
    BENCHMARK_FRONTIER = "BENCHMARK_FRONTIER"


class HazardStatus(str, Enum):
    """Explicit hazard state preventing unobserved hazards from being treated as safe."""

    HAZARD_ABSENT = "HAZARD_ABSENT"
    HAZARD_DETECTED = "HAZARD_DETECTED"
    HAZARD_UNKNOWN = "HAZARD_UNKNOWN"


class CombinationEvidenceKind(str, Enum):
    """Explicit classification of multi-component intervention evidence."""

    MEASURED_COMBINATION = "MEASURED_COMBINATION"
    MODEL_PREDICTED_COMBINATION = "MODEL_PREDICTED_COMBINATION"
    ADDITIVE_COMPONENT_PROXY = "ADDITIVE_COMPONENT_PROXY"
    PARTIAL_COMPONENT_PROXY = "PARTIAL_COMPONENT_PROXY"
    CURATED_BENCHMARK = "CURATED_BENCHMARK"


_EMPIRICAL_ORIGINS = frozenset({"EMPIRICAL_RAW", "EMPIRICAL_DERIVED", "EMPIRICAL_CACHE_VERIFIED"})


@dataclass(frozen=True)
class PerturbationEvidence:
    """Provenance-bearing perturbation record enforcing empirical vs benchmark separation."""

    agent_id: str
    neural_reversal: LiftedValue
    hepatic_signature: LiftedValue
    plasticity_signature: LiftedValue
    bioenergetic_signature: LiftedValue
    neural_signature_count: int
    hepatic_signature_count: int
    origin_by_axis: Mapping[str, str]
    measured_combination: bool = False
    empirical_component_fraction: float = 1.0
    combination_kind: CombinationEvidenceKind = CombinationEvidenceKind.ADDITIVE_COMPONENT_PROXY
    computational_only: bool = True

    @property
    def hazard_status(self) -> HazardStatus:
        """Unobserved hepatic/plasticity axes yield HAZARD_UNKNOWN, never HAZARD_ABSENT (E097-17)."""
        if self.hepatic_signature.is_missing or self.plasticity_signature.is_missing:
            return HazardStatus.HAZARD_UNKNOWN
        hep = float(self.hepatic_signature.value)
        pla = float(self.plasticity_signature.value)
        if hep > 0.0 or pla > 0.0:
            return HazardStatus.HAZARD_DETECTED
        return HazardStatus.HAZARD_ABSENT

    @property
    def all_axes_empirical(self) -> bool:
        if not self.origin_by_axis:
            return False
        return all(str(v).upper() in _EMPIRICAL_ORIGINS for v in self.origin_by_axis.values())

    @property
    def has_benchmark_or_synthetic(self) -> bool:
        return any(
            str(v).upper() in {"CURATED_BENCHMARK", "SIMULATED", "SYNTHETIC", "HYBRID"}
            for v in self.origin_by_axis.values()
        )


@dataclass(frozen=True)
class PartitionedFrontiers:
    """Strictly partitioned Pareto frontiers; an empty EMPIRICAL_FRONTIER is a valid outcome."""

    empirical_frontier: tuple[str, ...]
    partially_observed_frontier: tuple[str, ...]
    benchmark_frontier: tuple[str, ...]
    excluded_hazard_detected: tuple[str, ...]
    excluded_hazard_unknown: tuple[str, ...]
    hazard_status_by_agent: Mapping[str, HazardStatus]


def _pareto_nondominated(items: Sequence[tuple[str, float, float]]) -> tuple[str, ...]:
    """Return non-dominated IDs maximizing (efficacy, safety) where higher is better."""
    winners: list[str] = []
    for aid, eff_i, saf_i in items:
        dominated = False
        for o_id, eff_j, saf_j in items:
            if o_id == aid:
                continue
            if (eff_j >= eff_i and saf_j >= saf_i) and (eff_j > eff_i or saf_j > saf_i):
                dominated = True
                break
        if not dominated:
            winners.append(aid)
    return tuple(winners)


def partition_pareto_frontiers(evidences: Sequence[PerturbationEvidence]) -> PartitionedFrontiers:
    """Separate EMPIRICAL, PARTIALLY_OBSERVED, and BENCHMARK frontiers (E097-15, E097-17)."""
    emp_pool: list[tuple[str, float, float]] = []
    part_pool: list[tuple[str, float, float]] = []
    bench_pool: list[tuple[str, float, float]] = []
    excl_haz: list[str] = []
    excl_unk: list[str] = []
    haz_map: dict[str, HazardStatus] = {}

    for ev in evidences:
        hs = ev.hazard_status
        haz_map[ev.agent_id] = hs

        if ev.has_benchmark_or_synthetic or ev.combination_kind == CombinationEvidenceKind.CURATED_BENCHMARK:
            eff = float(ev.neural_reversal.value) if not ev.neural_reversal.is_missing else 0.0
            saf = -float(ev.hepatic_signature.value) if not ev.hepatic_signature.is_missing else 0.0
            bench_pool.append((ev.agent_id, eff, saf))
            continue

        if hs == HazardStatus.HAZARD_DETECTED:
            excl_haz.append(ev.agent_id)
            continue

        if ev.neural_reversal.is_missing:
            excl_unk.append(ev.agent_id)
            continue

        if hs == HazardStatus.HAZARD_UNKNOWN:
            excl_unk.append(ev.agent_id)
            if ev.all_axes_empirical:
                part_pool.append((ev.agent_id, float(ev.neural_reversal.value), 0.0))
            continue

        eff = float(ev.neural_reversal.value)
        saf = -(float(ev.hepatic_signature.value) + float(ev.plasticity_signature.value))
        if ev.all_axes_empirical and ev.empirical_component_fraction >= 1.0:
            emp_pool.append((ev.agent_id, eff, saf))
        else:
            part_pool.append((ev.agent_id, eff, saf))

    return PartitionedFrontiers(
        empirical_frontier=_pareto_nondominated(emp_pool),
        partially_observed_frontier=_pareto_nondominated(part_pool),
        benchmark_frontier=_pareto_nondominated(bench_pool),
        excluded_hazard_detected=tuple(excl_haz),
        excluded_hazard_unknown=tuple(excl_unk),
        hazard_status_by_agent=haz_map,
    )


@dataclass(frozen=True)
class InterventionSpec:
    """Canonical intervention identified by its sorted component SHA-256 hash (E097-16)."""

    intervention_id: str
    version: str
    components: tuple[str, ...]
    composition_sha256: str

    @classmethod
    def create(cls, intervention_id: str, version: str, components: Sequence[str]) -> "InterventionSpec":
        canon = tuple(sorted({str(c).strip().lower() for c in components if str(c).strip()}))
        if not canon:
            raise ValueError("Intervention must contain at least one component.")
        digest = hashlib.sha256(json.dumps(list(canon), separators=(",", ":")).encode("utf-8")).hexdigest()
        return cls(
            intervention_id=intervention_id,
            version=version,
            components=canon,
            composition_sha256=digest,
        )


class CanonicalInterventionRegistry:
    """Registry rejecting conflicting component compositions under the same intervention_id (E097-16)."""

    def __init__(self) -> None:
        self._specs: dict[str, InterventionSpec] = {}

    def register(self, spec: InterventionSpec) -> None:
        if spec.intervention_id in self._specs:
            existing = self._specs[spec.intervention_id]
            if existing.composition_sha256 != spec.composition_sha256:
                raise ValueError(
                    f"Registry conflict for {spec.intervention_id!r}: "
                    f"existing={existing.components} vs new={spec.components}"
                )
        self._specs[spec.intervention_id] = spec

    def get(self, intervention_id: str) -> InterventionSpec:
        return self._specs[intervention_id]


@dataclass(frozen=True)
class SigComQueryValidation:
    """Validated SigCom L1000 query contract rejecting overlapping up/down sets (E097-18)."""

    valid: bool
    query_content_hash: str
    n_up: int
    n_down: int
    overlap_genes: tuple[str, ...]
    query_derivation: str
    cell_context: str
    errors: tuple[str, ...] = ()


def validate_sigcom_query(
    up_genes: Sequence[str],
    down_genes: Sequence[str],
    *,
    query_derivation: str,
    cell_context: str,
) -> SigComQueryValidation:
    """Validate non-overlapping up/down gene lists and explicit cell-context provenance (E097-18)."""
    up_set = sorted({g.strip().upper() for g in up_genes if g.strip()})
    dn_set = sorted({g.strip().upper() for g in down_genes if g.strip()})
    overlap = tuple(sorted(set(up_set) & set(dn_set)))
    errors: list[str] = []
    if not up_set or not dn_set:
        errors.append("Both up_genes and down_genes must be non-empty.")
    if overlap:
        errors.append(f"Overlapping up/down genes forbidden: {len(overlap)} shared.")
    if not cell_context.strip():
        errors.append("Explicit cell_context metadata is required.")
    payload = {"up": up_set, "down": dn_set, "derivation": query_derivation, "cell_context": cell_context}
    qhash = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return SigComQueryValidation(
        valid=(len(errors) == 0),
        query_content_hash=qhash,
        n_up=len(up_set),
        n_down=len(dn_set),
        overlap_genes=overlap,
        query_derivation=query_derivation,
        cell_context=cell_context,
        errors=tuple(errors),
    )


@dataclass(frozen=True)
class EmpiricalPermutationResult:
    """Empirical matched perturbation permutation result with BH-adjusted q-values."""

    null_type: str
    n_replicates: int
    empirical_p_by_agent: Mapping[str, float]
    adjusted_q_by_agent: Mapping[str, float]
    monte_carlo_se_by_agent: Mapping[str, float]
    test_family: str


def empirical_perturbation_permutation(
    observed_scores: Mapping[str, float],
    empirical_background_pool: Sequence[float],
    *,
    n_replicates: int = 1000,
    seed: int = 0,
    test_family: str = "EMPIRICAL_SIGNATURE_POOL",
) -> EmpiricalPermutationResult:
    """Compute empirical P-values and BH-adjusted q-values from a real empirical signature pool."""
    bg = np.asarray([float(x) for x in empirical_background_pool if math.isfinite(x)], dtype=float)
    if bg.size < 10:
        raise ValueError("Empirical background pool must contain at least 10 finite signatures.")
    rng = np.random.default_rng(seed)
    null_draws = rng.choice(bg, size=n_replicates, replace=True)

    p_map: dict[str, float] = {}
    se_map: dict[str, float] = {}
    for aid, score in observed_scores.items():
        p = float((1 + int(np.sum(null_draws >= float(score)))) / (n_replicates + 1))
        p_map[aid] = p
        se_map[aid] = math.sqrt(p * (1.0 - p) / n_replicates)

    # Benjamini-Hochberg FDR adjustment
    agents = sorted(p_map.keys(), key=lambda a: p_map[a])
    m = len(agents)
    q_raw = [p_map[a] * m / (i + 1) for i, a in enumerate(agents)]
    q_adj = [0.0] * m
    running = 1.0
    for i in range(m - 1, -1, -1):
        running = min(running, q_raw[i])
        q_adj[i] = running
    q_map = {a: q_adj[i] for i, a in enumerate(agents)}

    return EmpiricalPermutationResult(
        null_type="EMPIRICAL_POOL_RESAMPLING",
        n_replicates=n_replicates,
        empirical_p_by_agent=p_map,
        adjusted_q_by_agent=q_map,
        monte_carlo_se_by_agent=se_map,
        test_family=test_family,
    )


@dataclass(frozen=True)
class RebuiltLOPOResult:
    """Leave-one-component-out sensitivity rebuilt directly from remaining component scores."""

    full_score: float
    reduced_scores_by_dropped_component: Mapping[str, float]
    evidence_kind: CombinationEvidenceKind
    synergy_claims_permitted: bool
    safety_claims_permitted: bool


def evaluate_lopo_rebuilt(
    component_scores: Mapping[str, float],
    *,
    evidence_kind: CombinationEvidenceKind = CombinationEvidenceKind.ADDITIVE_COMPONENT_PROXY,
) -> RebuiltLOPOResult:
    """Rebuild each leave-one-component-out score from remaining components rather than scaling a preset."""
    if len(component_scores) < 2:
        raise ValueError("LOPO requires at least 2 components.")
    full = float(np.mean(list(component_scores.values())))
    reduced: dict[str, float] = {}
    for drop_k in sorted(component_scores.keys()):
        rem = [v for k, v in component_scores.items() if k != drop_k]
        reduced[drop_k] = float(np.mean(rem))
    measured = evidence_kind == CombinationEvidenceKind.MEASURED_COMBINATION
    return RebuiltLOPOResult(
        full_score=full,
        reduced_scores_by_dropped_component=reduced,
        evidence_kind=evidence_kind,
        synergy_claims_permitted=measured,
        safety_claims_permitted=False,  # computational perturbation never establishes clinical safety
    )
