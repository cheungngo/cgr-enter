"""
M3: Ontology-Typed Biological Cones, Allele Harmonization, and Cascade Holonomy.

Fixes all v1.0 defects:
- Moves gene-equality, positive-SE, and allele-harmonization checks BEFORE any arithmetic.
- Replaces free-text strings with ontology-backed Enums (Compartment, Stage, Polarity, Layer).
- Uses the corrected opposite-sign cancellation shortfall 2 * min(|w_1 b_1|, |w_2 b_2|)
  strictly as a descriptive estimand-mismatch metric (never biases shared-estimand pooling).
- Supports k >= 2 effects with DerSimonian-Laird random effects when within-cone Q_het < 0.05.
- Adds P2-Holonomy-ST multi-hop cascade curl and Oai280-A/Oai282-A sector/Ward checks.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

from .lifted import LiftedValue, MissingReason
from .rubric import DocumentaryRubric, non_transfer_token


class Compartment(str, Enum):
    CNS_CORTEX = "UBERON:0001870"
    CNS_SUBCORTEX = "UBERON:0001898"
    CNS_ASTROCYTE = "CL:0000127"
    PERIPHERAL_BLOOD = "UBERON:0000178"
    ARTERIAL_PLAQUE = "UBERON:0001637"


class Stage(str, Enum):
    FETAL = "HsapDv:0000037"
    ADULT = "HsapDv:0000087"
    AGED = "HsapDv:0000227"


class Polarity(str, Enum):
    DISEASE_LIABILITY = "disease-liability"
    SYMPTOM_SLEEP = "symptom-sleep"
    SYMPTOM_MOOD = "symptom-mood"
    DRUG_REVERSAL = "drug-reversal"


class MolecularLayer(str, Enum):
    CAQTL = "caQTL"
    MQTL = "mQTL"
    SQTL_APA = "sQTL_APA"
    EQTL = "eQTL"
    PQTL = "pQTL"
    TWAS = "TWAS"


@dataclass(frozen=True)
class DomainCone:
    compartment: Compartment
    stage: Stage
    polarity: Polarity
    layer: MolecularLayer = MolecularLayer.TWAS


@dataclass(frozen=True)
class TypedEffect:
    gene: str
    beta: float
    se: float
    p: float
    cone: DomainCone
    effect_allele: str = "A"
    other_allele: str = "G"
    trait: str = "unspecified"
    ancestry: str = "EUR"
    genome_build: str = "GRCh38"


_PALINDROMES = {("A", "T"), ("T", "A"), ("C", "G"), ("G", "C")}


def harmonise_alleles(effects: Sequence[TypedEffect]) -> Tuple[List[TypedEffect], int]:
    """
    Harmonise effect alleles to effects[0]'s orientation BEFORE pooling or sign checks.
    Flips beta when (effect_allele, other_allele) are swapped; raises ValueError on
    ambiguous palindromic SNPs or incompatible allele pairs.
    """
    if not effects:
        raise ValueError("effects must be non-empty")
    ref = effects[0]
    ref_pair = (ref.effect_allele.upper(), ref.other_allele.upper())
    out: List[TypedEffect] = []
    n_flipped = 0
    for e in effects:
        ea, oa = e.effect_allele.upper(), e.other_allele.upper()
        if (ea, oa) == ref_pair:
            out.append(e)
        elif (oa, ea) == ref_pair:
            if (ea, oa) in _PALINDROMES:
                raise ValueError(f"Ambiguous palindromic allele flip for {e.gene}: {ea}/{oa}")
            n_flipped += 1
            out.append(
                TypedEffect(
                    gene=e.gene,
                    beta=-e.beta,
                    se=e.se,
                    p=e.p,
                    cone=e.cone,
                    effect_allele=ref_pair[0],
                    other_allele=ref_pair[1],
                    trait=e.trait,
                    ancestry=e.ancestry,
                    genome_build=e.genome_build,
                )
            )
        else:
            raise ValueError(f"Incompatible alleles for {e.gene}: {(ea, oa)} vs {ref_pair}")
    return out, n_flipped


@dataclass(frozen=True)
class PoolResult:
    cone_compatible: bool
    pooled_beta: LiftedValue
    pooled_se: LiftedValue
    pooled_p: LiftedValue
    model_used: str
    flags: Tuple[str, ...]
    cochran_q: LiftedValue
    p_het: LiftedValue
    sign_cancellation_shortfall: float
    n_alleles_flipped: int
    components: Tuple[float, ...]
    rubric: DocumentaryRubric


def pool_typed_effects(
    effects: Sequence[TypedEffect],
    allow_layer_cascade: bool = False,
    random_effects_het_p: float = 0.05,
) -> PoolResult:
    """
    Validate gene identity, positive finite SEs, allele orientation, and cone compatibility
    STRICTLY BEFORE any arithmetic. Blocks incompatible pooling without computing Cochran Q
    on incomparable estimands.
    """
    if len(effects) < 2:
        raise ValueError("pool_typed_effects requires at least 2 TypedEffect records")

    # 1. Validate gene identity and finite positive SEs before arithmetic
    genes = {e.gene for e in effects}
    if len(genes) > 1:
        raise ValueError(f"Cross-gene pooling forbidden: {sorted(genes)}")
    for e in effects:
        if not (math.isfinite(e.beta) and math.isfinite(e.se) and e.se > 0.0):
            raise ValueError(f"Invalid beta/se for {e.gene}: beta={e.beta}, se={e.se}")

    # 2. Allele harmonisation
    harm, n_flipped = harmonise_alleles(effects)

    # 3. Cone compatibility check (Oai280-A sector-label check)
    flags: List[str] = []
    if len({e.cone.compartment for e in harm}) > 1:
        flags.append("COMPARTMENT_MISMATCH")
    if len({e.cone.stage for e in harm}) > 1:
        flags.append("STAGE_FLIP")
    if len({e.cone.polarity for e in harm}) > 1:
        flags.append("POLARITY_FLIP")
    if not allow_layer_cascade and len({e.cone.layer for e in harm}) > 1:
        flags.append("LAYER_MISMATCH")

    betas = np.array([e.beta for e in harm], dtype=float)
    ses = np.array([e.se for e in harm], dtype=float)
    weights = 1.0 / (ses ** 2)
    alpha = weights / float(np.sum(weights))

    # Descriptive opposite-sign cancellation shortfall: |a| + |b| - |a + b| (= 2 min(|a|, |b|) for k=2)
    weighted_terms = alpha * betas
    shortfall = float(np.sum(np.abs(weighted_terms)) - abs(float(np.sum(weighted_terms))))

    if flags:
        rubric = DocumentaryRubric(
            observed_metric=f"gene={harm[0].gene}, betas={betas.tolist()}, shortfall={shortfall:.4f}",
            declared_basis="M3 Domain-Cone Quarantine (Pos-Split-A; Oai280-A sector-label invariant)",
            refusal_phrase="Incompatible biological cones are quarantined; Cochran Q is omitted across non-comparable estimands.",
            separation_edge=non_transfer_token("M3", "Cone quarantine on one stage does not transfer across stages"),
        )
        return PoolResult(
            cone_compatible=False,
            pooled_beta=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            pooled_se=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            pooled_p=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            model_used="QUARANTINED_NO_POOL",
            flags=tuple(flags),
            cochran_q=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            p_het=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            sign_cancellation_shortfall=shortfall,
            n_alleles_flipped=n_flipped,
            components=tuple(float(b) for b in betas),
            rubric=rubric,
        )

    # 4. Compatible cones: fixed-effect IVW + Cochran Q + DerSimonian-Laird random effects if heterogeneous
    beta_fe = float(np.sum(weights * betas) / np.sum(weights))
    q_stat = float(np.sum(weights * (betas - beta_fe) ** 2))
    df = len(harm) - 1
    p_het = float(stats.chi2.sf(q_stat, df=df))

    if p_het < random_effects_het_p and df >= 1:
        c_denom = float(np.sum(weights) - np.sum(weights ** 2) / np.sum(weights))
        tau2 = max(0.0, (q_stat - df) / max(c_denom, 1e-15))
        w_re = 1.0 / (ses ** 2 + tau2)
        beta_pool = float(np.sum(w_re * betas) / np.sum(w_re))
        se_pool = float(math.sqrt(1.0 / np.sum(w_re)))
        model_used = "DERSIMONIAN_LAIRD_RE"
        out_flags = ("WITHIN_CONE_HETEROGENEITY",)
    else:
        beta_pool = beta_fe
        se_pool = float(math.sqrt(1.0 / np.sum(weights)))
        model_used = "FIXED_EFFECT_IVW"
        out_flags = ()

    p_pool = float(2.0 * stats.norm.sf(abs(beta_pool) / max(se_pool, 1e-15)))
    rubric = DocumentaryRubric(
        observed_metric=f"gene={harm[0].gene}, beta={beta_pool:.4f}, SE={se_pool:.4f}, Q={q_stat:.2f}",
        declared_basis=f"M3 Compatible-Cone Pooling ({model_used})",
        refusal_phrase="Matching cone tags are necessary but not sufficient to guarantee identical causal estimands.",
        separation_edge=non_transfer_token("M3", "Pooled molecular estimate != clinical dosing direction"),
    )
    return PoolResult(
        cone_compatible=True,
        pooled_beta=LiftedValue.observed(beta_pool),
        pooled_se=LiftedValue.observed(se_pool),
        pooled_p=LiftedValue.observed(p_pool),
        model_used=model_used,
        flags=out_flags,
        cochran_q=LiftedValue.observed(q_stat),
        p_het=LiftedValue.observed(p_het),
        sign_cancellation_shortfall=shortfall,
        n_alleles_flipped=n_flipped,
        components=tuple(float(b) for b in betas),
        rubric=rubric,
    )


def cascade_holonomy_audit(edge_betas: Sequence[float]) -> Dict[str, Any]:
    """
    P2-Holonomy-ST multi-hop cycle sign-curl diagnostic across a closed regulatory loop
    (e.g., DNAm -> cis-eQTL -> TWAS -> DNAm). Negative product signals non-integrable
    sign curl requiring quarantine.
    """
    arr = np.asarray(edge_betas, dtype=float)
    if len(arr) < 3 or not np.all(np.isfinite(arr)):
        raise ValueError("edge_betas must contain >= 3 finite cycle edge estimates")
    signs = np.sign(arr)
    if np.any(signs == 0):
        return {"holonomy_sign": 0, "status": "DEGENERATE_ZERO_EDGE", "quarantined": True}
    prod = int(np.prod(signs))
    return {
        "holonomy_sign": prod,
        "status": "CONSISTENT_CYCLE" if prod > 0 else "CONE_HOLONOMY_QUARANTINE",
        "quarantined": prod < 0,
    }
