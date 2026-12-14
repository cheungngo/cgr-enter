"""M3 (v4.0.0): Strict variant/allele/palindrome harmonization (H1-H7), Paule-Mandel + HKSJ / GLS pooling,
ontology containment table, and expected-sign covariance-aware audit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import chi2, norm, t as student_t

from cgr_enter.lifted import LiftedValue, MissingReason
from cgr_enter.meta import acat_from_z
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token

ONTOLOGY_PIN = {"uberon_version": "2025-05-15", "cl_version": "2025-04-10", "hsapdv_version": "2025-03-01"}

_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


class Compartment(str, Enum):
    CNS_CORTEX = "UBERON:0000956"              # cerebral cortex
    CNS_FRONTAL_CORTEX = "UBERON:0001870"      # frontal cortex
    CNS_ANTERIOR_CINGULATE = "UBERON:0009835"  # anterior cingulate cortex
    CNS_HIPPOCAMPUS = "UBERON:0001954"         # hippocampus
    CNS_AMYGDALA = "UBERON:0001876"            # amygdala
    CNS_BASAL_GANGLIA = "UBERON:0002420"       # basal ganglion (subcortical)
    CNS_CAUDATE = "UBERON:0001873"             # caudate nucleus
    CNS_PUTAMEN = "UBERON:0001874"             # putamen
    CNS_NUCLEUS_ACCUMBENS = "UBERON:0001882"   # nucleus accumbens
    CNS_ASTROCYTE = "CL:0000127"               # astrocyte (cell type)
    CNS_MICROGLIA = "CL:0000129"               # microglial cell
    CNS_NEURON = "CL:0000540"                  # neuron
    CNS_OLIGODENDROCYTE = "CL:0000128"         # oligodendrocyte
    PERIPHERAL_BLOOD = "UBERON:0000178"        # blood
    ARTERIAL_WALL = "UBERON:0001637"           # artery


# Explicit versioned part_of containment pairs (child, parent)
COMPATIBLE_CONTAINMENT = frozenset({
    (Compartment.CNS_FRONTAL_CORTEX, Compartment.CNS_CORTEX),
    (Compartment.CNS_ANTERIOR_CINGULATE, Compartment.CNS_CORTEX),
    (Compartment.CNS_CAUDATE, Compartment.CNS_BASAL_GANGLIA),
    (Compartment.CNS_PUTAMEN, Compartment.CNS_BASAL_GANGLIA),
    (Compartment.CNS_NUCLEUS_ACCUMBENS, Compartment.CNS_BASAL_GANGLIA),
    (Compartment.CNS_ASTROCYTE, Compartment.CNS_CORTEX),
    (Compartment.CNS_ASTROCYTE, Compartment.CNS_FRONTAL_CORTEX),
    (Compartment.CNS_MICROGLIA, Compartment.CNS_CORTEX),
    (Compartment.CNS_MICROGLIA, Compartment.CNS_FRONTAL_CORTEX),
    (Compartment.CNS_NEURON, Compartment.CNS_CORTEX),
    (Compartment.CNS_NEURON, Compartment.CNS_FRONTAL_CORTEX),
    (Compartment.CNS_OLIGODENDROCYTE, Compartment.CNS_CORTEX),
    (Compartment.CNS_OLIGODENDROCYTE, Compartment.CNS_FRONTAL_CORTEX),
})


class Stage(str, Enum):
    FETAL = "HsapDv:0000037"
    ADULT = "HsapDv:0000087"
    AGED = "HsapDv:0000093"


class Polarity(str, Enum):
    DISEASE_LIABILITY = "DISEASE_LIABILITY"
    SYMPTOM_SLEEP = "SYMPTOM_SLEEP"
    SYMPTOM_MOOD = "SYMPTOM_MOOD"
    DRUG_REVERSAL = "DRUG_REVERSAL"


class MolecularLayer(str, Enum):
    CAQTL = "CAQTL"
    MQTL = "MQTL"
    SQTL_APA = "SQTL_APA"
    EQTL = "EQTL"
    PQTL = "PQTL"
    TWAS = "TWAS"


@dataclass(frozen=True)
class DomainCone:
    compartment: Compartment
    stage: Stage
    polarity: Polarity
    layer: MolecularLayer


def compartments_compatible(c1: Compartment, c2: Compartment, allow_containment: bool = False) -> bool:
    if c1 == c2:
        return True
    if allow_containment:
        return (c1, c2) in COMPATIBLE_CONTAINMENT or (c2, c1) in COMPATIBLE_CONTAINMENT
    return False


@dataclass(frozen=True)
class TypedEffect:
    """Typed effect with strict validation of variant_id, p, trait, ancestry, build, and alleles (fixes H3)."""

    gene: str
    beta: float
    se: float
    p: float
    cone: DomainCone
    trait: str
    ancestry: str
    genome_build: str
    variant_id: Optional[str] = None
    effect_allele: Optional[str] = None
    other_allele: Optional[str] = None
    eaf: Optional[float] = None
    effect_scale: str = "VARIANT_LEVEL"

    def __post_init__(self) -> None:
        if not self.gene or not self.trait or not self.ancestry or not self.genome_build:
            raise ValueError("gene, trait, ancestry, and genome_build must be non-empty strings.")
        if self.effect_scale not in ("VARIANT_LEVEL", "GENE_LEVEL"):
            raise ValueError("effect_scale must be 'VARIANT_LEVEL' or 'GENE_LEVEL'.")
        if not math.isfinite(self.beta) or not math.isfinite(self.se) or self.se <= 0.0:
            raise ValueError("TypedEffect requires finite beta and positive finite se.")
        if not math.isfinite(self.p) or not (0.0 <= self.p <= 1.0):
            raise ValueError("TypedEffect requires finite p in [0, 1].")
        if self.eaf is not None and (not math.isfinite(self.eaf) or not (0.0 <= self.eaf <= 1.0)):
            raise ValueError("eaf must be finite and in [0, 1].")
        if self.effect_scale == "VARIANT_LEVEL":
            if not self.variant_id:
                raise ValueError("VARIANT_LEVEL TypedEffect requires explicit variant_id (fixes H3).")
            if not self.effect_allele or not self.other_allele:
                raise ValueError("VARIANT_LEVEL TypedEffect requires explicit effect_allele and other_allele.")


def _allele_relation(ea: str, oa: str, r_ea: str, r_oa: str) -> str:
    """Validate allele-set match BEFORE palindrome check (fixes H1)."""
    s = {ea, oa}
    r = {r_ea, r_oa}
    comp = {_COMPLEMENT.get(ea), _COMPLEMENT.get(oa)}
    if s != r and comp != r:
        raise ValueError(f"Incompatible alleles {ea}/{oa} vs reference {r_ea}/{r_oa} (fixes H1).")
    return "PALINDROMIC" if s == comp else "RESOLVABLE"


def harmonise_alleles(
    effects: Sequence[TypedEffect],
    palindrome_maf_max: float = 0.42,
) -> Tuple[List[TypedEffect], int]:
    """Harmonize variant-level alleles against reference effect[0] (fixes H1/H2/H3).

    - Verifies matching variant_id across all VARIANT_LEVEL effects.
    - Checks allele-set equality BEFORE palindrome logic (rejects A/T vs A/G).
    - Flips EAF (1 - eaf) in EVERY swap branch.
    """
    if not effects:
        return [], 0
    scales = {e.effect_scale for e in effects}
    if len(scales) > 1:
        raise ValueError("Cannot mix VARIANT_LEVEL and GENE_LEVEL effects.")
    if next(iter(scales)) == "GENE_LEVEL":
        return list(effects), 0

    variants = {e.variant_id for e in effects}
    if len(variants) > 1:
        raise ValueError(f"Cannot harmonise distinct variants together: {sorted(v or '' for v in variants)} (fixes H3).")

    ref = effects[0]
    assert ref.effect_allele is not None and ref.other_allele is not None
    r_ea, r_oa = ref.effect_allele.upper(), ref.other_allele.upper()

    harmonised: List[TypedEffect] = [ref]
    n_flipped = 0

    for eff in effects[1:]:
        assert eff.effect_allele is not None and eff.other_allele is not None
        ea, oa = eff.effect_allele.upper(), eff.other_allele.upper()
        rel = _allele_relation(ea, oa, r_ea, r_oa)

        if rel == "PALINDROMIC":
            if ref.eaf is None or eff.eaf is None:
                raise ValueError(f"Ambiguous palindromic SNP ({ea}/{oa}) for {eff.variant_id}: EAF required.")
            if min(ref.eaf, 1.0 - ref.eaf) > palindrome_maf_max or min(eff.eaf, 1.0 - eff.eaf) > palindrome_maf_max:
                raise ValueError(f"Unresolvable palindromic SNP ({ea}/{oa}): MAF > {palindrome_maf_max}.")
            same_eaf = abs(eff.eaf - ref.eaf) < abs((1.0 - eff.eaf) - ref.eaf)
            if same_eaf:
                harmonised.append(replace(eff, effect_allele=r_ea, other_allele=r_oa))
            else:
                harmonised.append(
                    replace(eff, beta=-eff.beta, effect_allele=r_ea, other_allele=r_oa, eaf=1.0 - eff.eaf)
                )
                n_flipped += 1
            continue

        # Resolvable non-palindromic match/swap/complement
        comp_ea = _COMPLEMENT.get(ea)
        comp_oa = _COMPLEMENT.get(oa)
        if (ea, oa) == (r_ea, r_oa) or (comp_ea, comp_oa) == (r_ea, r_oa):
            harmonised.append(replace(eff, effect_allele=r_ea, other_allele=r_oa))
        else:
            # Swapped (direct or complemented): flip beta AND flip EAF if present (fixes H2)
            new_eaf = (1.0 - eff.eaf) if eff.eaf is not None else None
            harmonised.append(
                replace(eff, beta=-eff.beta, effect_allele=r_ea, other_allele=r_oa, eaf=new_eaf)
            )
            n_flipped += 1

    return harmonised, n_flipped


def _paule_mandel_tau2(betas: np.ndarray, vars_: np.ndarray, max_iter: int = 100) -> Tuple[float, bool]:
    """Paule-Mandel (1982) iterative tau^2 estimator returning (tau2, converged)."""
    k = len(betas)
    if k < 2:
        return 0.0, True
    tau2 = 0.0
    for _ in range(max_iter):
        w = 1.0 / (vars_ + tau2)
        mu = float(np.sum(w * betas) / np.sum(w))
        q = float(np.sum(w * (betas - mu) ** 2))
        diff = q - (k - 1)
        if abs(diff) < 1e-10 or (tau2 == 0.0 and diff <= 0.0):
            return float(tau2), True
        denom = float(np.sum((w ** 2) * (betas - mu) ** 2))
        if denom <= 0.0:
            return float(tau2), False
        tau2 = max(0.0, tau2 + diff / denom)
    return float(tau2), False


@dataclass(frozen=True)
class PoolResult:
    cone_compatible: bool
    pooled_beta: LiftedValue
    pooled_se: LiftedValue
    pooled_p: LiftedValue
    model_used: str
    flags: Tuple[str, ...]
    cochran_q: LiftedValue
    i_squared: LiftedValue
    tau_squared: LiftedValue
    p_het: LiftedValue
    prediction_interval: Optional[Tuple[float, float]]
    sign_cancellation_shortfall: float
    n_alleles_flipped: int
    components: Tuple[float, ...]
    rubric: DocumentaryRubric


def pool_typed_effects(
    effects: Sequence[TypedEffect],
    model: str = "RE_PM_MODIFIED_HKSJ",
    corr_matrix: Optional[np.ndarray] = None,
    allow_layer_cascade: bool = False,
    allow_compartment_containment: bool = False,
) -> PoolResult:
    """Pool typed effects with strict gene/variant/trait/ancestry/build checks and pre-specified PM-HKSJ or GLS (H3-H7).

    - H4: Passing `corr_matrix` with `model != "GLS"` raises ValueError (no silent model override).
    - H5: GLS computes generalized Q = (beta - mu)^T V^{-1} (beta - mu) and flags singular V.
    - H6: `allow_layer_cascade=True` refuses to pool cross-layer betas (different units) and combines Z-tests via ACAT.
    """
    if not effects:
        raise ValueError("effects must be non-empty.")
    if model not in ("RE_PM_MODIFIED_HKSJ", "FE_IVW", "GLS"):
        raise ValueError("model must be 'RE_PM_HKSJ', 'FE_IVW', or 'GLS'.")
    if corr_matrix is not None and model != "GLS":
        raise ValueError(f"corr_matrix supplied with model={model!r}; set model='GLS' explicitly (fixes H4).")
    if model == "GLS" and corr_matrix is None:
        raise ValueError("model='GLS' requires corr_matrix.")

    # H3: Require single gene, trait, ancestry, build
    if len({e.gene for e in effects}) > 1:
        raise ValueError(f"Cross-gene pooling forbidden: {sorted({e.gene for e in effects})}")
    if len({e.trait for e in effects}) > 1:
        raise ValueError(f"Cross-trait pooling forbidden: {sorted({e.trait for e in effects})}")
    if len({e.ancestry for e in effects}) > 1:
        raise ValueError(f"Cross-ancestry pooling forbidden without M4 model: {sorted({e.ancestry for e in effects})}")
    if len({e.genome_build for e in effects}) > 1:
        raise ValueError(f"Mixed genome builds forbidden: {sorted({e.genome_build for e in effects})}")

    harmonised, n_flipped = harmonise_alleles(effects)
    betas = np.array([e.beta for e in harmonised], dtype=float)
    ses = np.array([e.se for e in harmonised], dtype=float)
    vars_ = ses ** 2
    w_ivw = 1.0 / vars_
    alpha = w_ivw / float(np.sum(w_ivw))
    shortfall = float(np.sum(np.abs(alpha * betas)) - abs(float(np.sum(alpha * betas))))

    ref_cone = harmonised[0].cone
    same_base = all(
        compartments_compatible(e.cone.compartment, ref_cone.compartment, allow_compartment_containment)
        and e.cone.stage == ref_cone.stage
        and e.cone.polarity == ref_cone.polarity
        for e in harmonised
    )
    same_layer = all(e.cone.layer == ref_cone.layer for e in harmonised)

    # H6: Cross-layer cascade combines test-level Z-scores via ACAT; never pools betas across units!
    if same_base and not same_layer and allow_layer_cascade:
        ac = acat_from_z(betas / ses)
        return PoolResult(
            cone_compatible=True,
            pooled_beta=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            pooled_se=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            pooled_p=LiftedValue.observed(float(ac["p_meta"])),
            model_used="CROSS_LAYER_ACAT_TEST_ONLY",
            flags=("CROSS_LAYER_NO_POOLED_BETA",),
            cochran_q=LiftedValue.missing(MissingReason.NOT_COMPUTED),
            i_squared=LiftedValue.missing(MissingReason.NOT_COMPUTED),
            tau_squared=LiftedValue.missing(MissingReason.NOT_COMPUTED),
            p_het=LiftedValue.missing(MissingReason.NOT_COMPUTED),
            prediction_interval=None,
            sign_cancellation_shortfall=shortfall,
            n_alleles_flipped=n_flipped,
            components=tuple(float(b) for b in betas),
            rubric=DocumentaryRubric(
                observed_metric=f"cross_layer_acat_p={ac['p_meta']:.3e}",
                basis_id="M3.CONE@v4",
                refusal_id="M3.R1@v4",
                separation_token=non_transfer_token("M3", "CROSS_LAYER_TEST_ONLY"),
            ),
        )

    if not (same_base and same_layer):
        return PoolResult(
            cone_compatible=False,
            pooled_beta=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            pooled_se=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            pooled_p=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            model_used="REFUSED_CONE_DISCORDANT",
            flags=("CONE_DISCORDANT",),
            cochran_q=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            i_squared=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            tau_squared=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            p_het=LiftedValue.missing(MissingReason.CONE_DISCORDANT),
            prediction_interval=None,
            sign_cancellation_shortfall=shortfall,
            n_alleles_flipped=n_flipped,
            components=tuple(float(b) for b in betas),
            rubric=DocumentaryRubric(
                observed_metric=f"cone_discordant,shortfall={shortfall:.4f}",
                basis_id="M3.CONE@v4",
                refusal_id="M3.R1@v4",
                separation_token=non_transfer_token("M3", "CONE_DISCORDANT"),
            ),
        )

    k = len(harmonised)
    if k == 1:
        return PoolResult(
            cone_compatible=True,
            pooled_beta=LiftedValue.observed(float(betas[0])),
            pooled_se=LiftedValue.observed(float(ses[0])),
            pooled_p=LiftedValue.observed(float(2.0 * norm.sf(abs(betas[0] / ses[0])))),
            model_used="SINGLE_EFFECT",
            flags=(),
            cochran_q=LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            i_squared=LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            tau_squared=LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            p_het=LiftedValue.missing(MissingReason.DEGENERATE_GEOMETRY),
            prediction_interval=None,
            sign_cancellation_shortfall=0.0,
            n_alleles_flipped=n_flipped,
            components=(float(betas[0]),),
            rubric=DocumentaryRubric(
                observed_metric=f"single,beta={betas[0]:.4f}",
                basis_id="M3.CONE@v4",
                refusal_id="M3.R1@v4",
                separation_token=non_transfer_token("M3", "SINGLE_STUDY"),
            ),
        )

    flags: List[str] = []
    pred_int: Optional[Tuple[float, float]] = None

    if model == "GLS":
        assert corr_matrix is not None
        R = np.asarray(corr_matrix, dtype=float)
        V = np.outer(ses, ses) * R
        eigs_v = np.linalg.eigvalsh(0.5 * (V + V.T))
        if float(np.min(eigs_v)) <= 1e-12:
            flags.append("SINGULAR_GLS_COVARIANCE")
            V_inv = np.linalg.pinv(V)
        else:
            V_inv = np.linalg.inv(V)
        ones = np.ones(k, dtype=float)
        denom = float(ones @ V_inv @ ones)
        mu = float((ones @ V_inv @ betas) / denom)
        se = float(math.sqrt(1.0 / denom))
        pval = float(2.0 * norm.sf(abs(mu / se)))
        # H5: Generalized Q under correlated covariance V
        diff = betas - mu
        q_stat = float(diff @ V_inv @ diff)
        p_het = float(chi2.sf(q_stat, df=k - 1))
        i2 = max(0.0, (q_stat - (k - 1)) / q_stat) if q_stat > 0.0 else 0.0
        tau2_lv = LiftedValue.missing(MissingReason.NOT_COMPUTED)
        used = "GLS_CORRELATED_FE"
    else:
        mu_fe = float(np.sum(w_ivw * betas) / np.sum(w_ivw))
        q_stat = float(np.sum(w_ivw * (betas - mu_fe) ** 2))
        p_het = float(chi2.sf(q_stat, df=k - 1))
        i2 = max(0.0, (q_stat - (k - 1)) / q_stat) if q_stat > 0.0 else 0.0
        tau2, pm_conv = _paule_mandel_tau2(betas, vars_)
        if not pm_conv:
            flags.append("PM_TAU2_NOT_CONVERGED")
        tau2_lv = LiftedValue.observed(tau2)
        if model == "FE_IVW":
            mu = mu_fe
            se = float(math.sqrt(1.0 / float(np.sum(w_ivw))))
            pval = float(2.0 * norm.sf(abs(mu / se)))
            used = "FE_IVW"
        else:
            w_re = 1.0 / (vars_ + tau2)
            sum_w = float(np.sum(w_re))
            mu = float(np.sum(w_re * betas) / sum_w)
            q_re = float(np.sum(w_re * (betas - mu) ** 2))
            hksj_scale = max(1.0, q_re / (k - 1))
            se = float(math.sqrt(hksj_scale / sum_w))
            pval = float(2.0 * student_t.sf(abs(mu / se), df=k - 1))
            if k >= 3:
                t_crit = float(student_t.ppf(0.975, df=k - 2))
                pi_half = t_crit * math.sqrt(tau2 + se ** 2)
                pred_int = (mu - pi_half, mu + pi_half)
            used = "RE_PM_MODIFIED_HKSJ"

    return PoolResult(
        cone_compatible=True,
        pooled_beta=LiftedValue.observed(mu),
        pooled_se=LiftedValue.observed(se),
        pooled_p=LiftedValue.observed(pval),
        model_used=used,
        flags=tuple(flags),
        cochran_q=LiftedValue.observed(q_stat),
        i_squared=LiftedValue.observed(i2),
        tau_squared=tau2_lv,
        p_het=LiftedValue.observed(p_het),
        prediction_interval=pred_int,
        sign_cancellation_shortfall=shortfall,
        n_alleles_flipped=n_flipped,
        components=tuple(float(b) for b in betas),
        rubric=DocumentaryRubric(
            observed_metric=f"{used},beta={mu:.4f},se={se:.4f},I2={i2:.2f}",
            basis_id="M3.CONE@v4",
            refusal_id="M3.R1@v4",
            separation_token=non_transfer_token("M3", used),
        ),
    )


def sign_consistency_audit(
    edge_betas: Sequence[float],
    edge_ses: Sequence[float],
    expected_sign: int = 1,
    edge_cov: Optional[np.ndarray] = None,
    n_mc: int = 4000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Advisory SE/covariance-aware sign audit against an explicit `expected_sign` (+1 or -1) (fixes §3.3)."""
    if expected_sign not in (-1, 1):
        raise ValueError("expected_sign must be +1 or -1.")
    b = np.asarray(edge_betas, dtype=float)
    s = np.asarray(edge_ses, dtype=float)
    if len(b) == 0 or len(b) != len(s) or np.any(s <= 0.0):
        raise ValueError("edge_betas and positive edge_ses of matching non-empty length are required.")
    rng = np.random.default_rng(seed)
    if edge_cov is not None:
        draws = rng.multivariate_normal(mean=b, cov=np.asarray(edge_cov, dtype=float), size=n_mc)
    else:
        draws = rng.normal(loc=b[None, :], scale=s[None, :], size=(n_mc, len(b)))
    prods = np.prod(draws, axis=1)
    p_discord = float(np.mean(np.sign(prods) != expected_sign))
    obs_sign = -1 if float(np.prod(b)) < 0.0 else 1
    return {
        "expected_sign": expected_sign,
        "observed_sign_product": obs_sign,
        "prob_discordant_with_expected": p_discord,
        "flag": "SIGN_DISCORDANT_WITH_EXPECTED" if p_discord > 0.5 else "SIGN_CONSISTENT_WITH_EXPECTED",
        "advisory_only": True,
    }


class DomainCompatibility(str, Enum):
    """Operation-specific domain compatibility outcome (v6.0.0)."""

    COMPATIBLE = "compatible"
    COMPATIBLE_WITH_HARMONIZATION = "compatible_with_harmonization"
    TEST_LEVEL_ONLY = "test_level_only"
    INCOMPATIBLE = "incompatible"


@dataclass(frozen=True)
class VariantKey:
    """Canonical genomic variant key."""

    chrom: str
    pos: int
    ref: str
    alt: str
    genome_build: str = "GRCh38"

    def __post_init__(self) -> None:
        if not self.chrom or self.pos <= 0 or not self.ref or not self.alt or not self.genome_build:
            raise ValueError("VariantKey requires non-empty chrom, positive pos, ref, alt, and genome_build.")


@dataclass(frozen=True)
class EvidenceDomain:
    """Explicit biological, genetic, and statistical domain descriptor (v6.0.0)."""

    compartment: Compartment
    stage: Stage
    polarity: Polarity
    layer: MolecularLayer
    trait: str
    ancestry: str
    genome_build: str = "GRCh38"
    effect_scale: str = "VARIANT_LEVEL"
    unit: str = "SD"
    cohort_id: Optional[str] = None


def assess_operation_compatibility(
    left: EvidenceDomain,
    right: EvidenceDomain,
    operation: str,
    *,
    allow_compartment_containment: bool = False,
) -> Dict[str, Any]:
    """Assess operation-specific domain compatibility between two evidence domains (v6.0.0).

    Supported operations:
    - ``effect_pooling``: requires matching trait, ancestry, genome_build, scale, unit, layer,
      stage, polarity, and compatible compartment.
    - ``p_value_combination``: allows cross-layer or cross-unit combination at test level only
      (``TEST_LEVEL_ONLY``) when base biological domain matches.
    - ``sign_concordance``: requires matching trait, polarity, and compatible compartment/stage.
    - ``cross_ancestry_comparison``: explicitly permits different ancestries on same trait/layer/build.
    - ``replication_check``: requires distinct non-empty ``cohort_id`` alongside matching trait/layer/polarity.
    """
    valid_ops = {
        "effect_pooling",
        "p_value_combination",
        "sign_concordance",
        "cross_ancestry_comparison",
        "replication_check",
    }
    if operation not in valid_ops:
        raise ValueError(f"Unsupported operation {operation!r}; expected one of {sorted(valid_ops)}.")

    reasons: List[str] = []
    comp_ok = compartments_compatible(left.compartment, right.compartment, allow_compartment_containment)
    if not comp_ok:
        reasons.append(f"compartment_mismatch:{left.compartment.name}!={right.compartment.name}")
    if left.stage != right.stage:
        reasons.append(f"stage_mismatch:{left.stage.name}!={right.stage.name}")
    if left.polarity != right.polarity:
        reasons.append(f"polarity_mismatch:{left.polarity.name}!={right.polarity.name}")
    if left.trait != right.trait:
        reasons.append(f"trait_mismatch:{left.trait}!={right.trait}")
    if left.genome_build != right.genome_build:
        reasons.append(f"genome_build_mismatch:{left.genome_build}!={right.genome_build}")

    if operation == "effect_pooling":
        if left.ancestry != right.ancestry:
            reasons.append(f"ancestry_mismatch:{left.ancestry}!={right.ancestry}")
        if left.layer != right.layer:
            reasons.append(f"layer_mismatch:{left.layer.name}!={right.layer.name}")
        if left.effect_scale != right.effect_scale:
            reasons.append(f"effect_scale_mismatch:{left.effect_scale}!={right.effect_scale}")
        if left.unit != right.unit:
            reasons.append(f"unit_mismatch:{left.unit}!={right.unit}")
        status = DomainCompatibility.COMPATIBLE if not reasons else DomainCompatibility.INCOMPATIBLE
    elif operation == "p_value_combination":
        if reasons:
            status = DomainCompatibility.INCOMPATIBLE
        elif left.layer != right.layer or left.unit != right.unit or left.effect_scale != right.effect_scale:
            reasons.append("cross_layer_or_unit_test_level_only")
            status = DomainCompatibility.TEST_LEVEL_ONLY
        else:
            status = DomainCompatibility.COMPATIBLE
    elif operation == "sign_concordance":
        status = DomainCompatibility.COMPATIBLE if not reasons else DomainCompatibility.INCOMPATIBLE
    elif operation == "cross_ancestry_comparison":
        if left.layer != right.layer:
            reasons.append(f"layer_mismatch:{left.layer.name}!={right.layer.name}")
        if reasons:
            status = DomainCompatibility.INCOMPATIBLE
        elif left.ancestry != right.ancestry:
            status = DomainCompatibility.COMPATIBLE_WITH_HARMONIZATION
        else:
            status = DomainCompatibility.COMPATIBLE
    else:  # replication_check
        if left.layer != right.layer:
            reasons.append(f"layer_mismatch:{left.layer.name}!={right.layer.name}")
        if not left.cohort_id or not right.cohort_id:
            reasons.append("missing_cohort_id_for_independence_verification")
        elif left.cohort_id == right.cohort_id:
            reasons.append(f"non_independent_same_cohort:{left.cohort_id}")
        status = DomainCompatibility.COMPATIBLE if not reasons else DomainCompatibility.INCOMPATIBLE

    return {
        "operation": operation,
        "compatibility": status,
        "reasons": tuple(reasons),
        "compatible": status != DomainCompatibility.INCOMPATIBLE,
    }
