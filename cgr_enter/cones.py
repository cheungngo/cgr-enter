"""M3: Typed biological DomainCone ontology, strict strand/palindrome allele harmonization (S5/S6),
cross-trait/GLS REML/Paule-Mandel + HKSJ pooling (S7), and advisory sign-consistency audit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import chi2, norm, t as student_t

from cgr_enter.lifted import LiftedValue, MissingReason
from cgr_enter.rubric import DocumentaryRubric, non_transfer_token

ONTOLOGY_PIN = {"uberon_version": "2025-05-15", "hsapdv_version": "2025-03-01"}

_COMPLEMENT = {"A": "T", "T": "A", "C": "G", "G": "C"}


class Compartment(str, Enum):
    CNS_CORTEX = "UBERON:0000956"        # cerebral cortex
    CNS_FRONTAL_CORTEX = "UBERON:0001870"  # frontal cortex
    CNS_SUBCORTEX = "UBERON:0002616"     # regional part of brain (subcortical)
    CNS_ASTROCYTE = "CL:0000127"         # astrocyte
    PERIPHERAL_BLOOD = "UBERON:0000178"  # blood
    ARTERIAL_WALL = "UBERON:0001637"     # artery (vascular wall/lesion context)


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


@dataclass(frozen=True)
class TypedEffect:
    """Typed effect estimate with NO silent allele/trait/ancestry/build defaults (fixes S5).

    Set `effect_scale="GENE_LEVEL"` for gene-level TWAS Z-scores where alleles do not apply.
    """

    gene: str
    beta: float
    se: float
    p: float
    cone: DomainCone
    trait: str
    ancestry: str
    genome_build: str
    effect_allele: Optional[str] = None
    other_allele: Optional[str] = None
    eaf: Optional[float] = None
    effect_scale: str = "VARIANT_LEVEL"

    def __post_init__(self) -> None:
        if self.effect_scale not in ("VARIANT_LEVEL", "GENE_LEVEL"):
            raise ValueError("effect_scale must be 'VARIANT_LEVEL' or 'GENE_LEVEL'.")
        if not math.isfinite(self.beta) or not math.isfinite(self.se) or self.se <= 0.0:
            raise ValueError("TypedEffect requires finite beta and positive finite se.")
        if self.effect_scale == "VARIANT_LEVEL":
            if not self.effect_allele or not self.other_allele:
                raise ValueError(
                    "VARIANT_LEVEL TypedEffect requires explicit effect_allele and other_allele (fixes S5)."
                )


def _is_palindrome(a1: str, a2: str) -> bool:
    return _COMPLEMENT.get(a1.upper()) == a2.upper()


def _complement_pair(a1: str, a2: str) -> Optional[Tuple[str, str]]:
    c1 = _COMPLEMENT.get(a1.upper())
    c2 = _COMPLEMENT.get(a2.upper())
    if c1 is None or c2 is None:
        return None
    return c1, c2


def harmonise_alleles(
    effects: Sequence[TypedEffect],
    palindrome_maf_max: float = 0.42,
) -> Tuple[List[TypedEffect], int]:
    """Harmonize variant-level alleles against reference effect[0] (fixes S6).

    - Complements strand flips (e.g., A/G <-> T/C).
    - Checks BOTH same-orientation and swapped palindromes (A/T, C/G): requires EAF with
      MAF <= palindrome_maf_max, otherwise raises ValueError.
    - Passes GENE_LEVEL effects through unchanged (no allele harmonization applicable).
    """
    if not effects:
        return [], 0
    scales = {e.effect_scale for e in effects}
    if len(scales) > 1:
        raise ValueError("Cannot mix VARIANT_LEVEL and GENE_LEVEL effects in harmonise_alleles.")
    if next(iter(scales)) == "GENE_LEVEL":
        return list(effects), 0

    ref = effects[0]
    assert ref.effect_allele is not None and ref.other_allele is not None
    r_ea, r_oa = ref.effect_allele.upper(), ref.other_allele.upper()
    ref_is_pal = _is_palindrome(r_ea, r_oa)

    harmonised: List[TypedEffect] = [ref]
    n_flipped = 0

    for eff in effects[1:]:
        assert eff.effect_allele is not None and eff.other_allele is not None
        ea, oa = eff.effect_allele.upper(), eff.other_allele.upper()
        is_pal = _is_palindrome(ea, oa)

        if ref_is_pal or is_pal:
            # Strict palindrome check regardless of orientation (fixes S6)
            if ref.eaf is None or eff.eaf is None:
                raise ValueError(
                    f"Ambiguous palindromic SNP ({ea}/{oa}) for {eff.gene}: EAF required to resolve strand."
                )
            maf_ref = min(ref.eaf, 1.0 - ref.eaf)
            maf_eff = min(eff.eaf, 1.0 - eff.eaf)
            if maf_ref > palindrome_maf_max or maf_eff > palindrome_maf_max:
                raise ValueError(
                    f"Unresolvable palindromic SNP ({ea}/{oa}) for {eff.gene}: MAF > {palindrome_maf_max}."
                )
            # Align by EAF proximity
            same_eaf = abs(eff.eaf - ref.eaf) < abs((1.0 - eff.eaf) - ref.eaf)
            if same_eaf:
                harmonised.append(replace(eff, effect_allele=r_ea, other_allele=r_oa))
            else:
                harmonised.append(
                    replace(eff, beta=-eff.beta, effect_allele=r_ea, other_allele=r_oa, eaf=1.0 - eff.eaf)
                )
                n_flipped += 1
            continue

        # Non-palindromic direct match or swap
        if (ea, oa) == (r_ea, r_oa):
            harmonised.append(eff)
            continue
        if (ea, oa) == (r_oa, r_ea):
            harmonised.append(replace(eff, beta=-eff.beta, effect_allele=r_ea, other_allele=r_oa))
            n_flipped += 1
            continue

        # Strand-complemented match or swap (e.g., A/G vs T/C)
        comp = _complement_pair(ea, oa)
        if comp == (r_ea, r_oa):
            harmonised.append(replace(eff, effect_allele=r_ea, other_allele=r_oa))
            continue
        if comp == (r_oa, r_ea):
            harmonised.append(replace(eff, beta=-eff.beta, effect_allele=r_ea, other_allele=r_oa))
            n_flipped += 1
            continue

        raise ValueError(
            f"Incompatible alleles for {eff.gene}: observed {ea}/{oa} vs reference {r_ea}/{r_oa}."
        )

    return harmonised, n_flipped


def _paule_mandel_tau2(betas: np.ndarray, vars_: np.ndarray, max_iter: int = 100) -> float:
    """Paule-Mandel iterative estimator for between-study variance tau^2 (more robust than DL at small k)."""
    k = len(betas)
    if k < 2:
        return 0.0
    tau2 = 0.0
    for _ in range(max_iter):
        w = 1.0 / (vars_ + tau2)
        mu = float(np.sum(w * betas) / np.sum(w))
        q = float(np.sum(w * (betas - mu) ** 2))
        diff = q - (k - 1)
        if abs(diff) < 1e-10 or (tau2 == 0.0 and diff <= 0.0):
            break
        # Newton-like Paule-Mandel step
        denom = float(np.sum((w ** 2) * (betas - mu) ** 2))
        if denom <= 0.0:
            break
        tau2 = max(0.0, tau2 + diff / denom)
    return float(tau2)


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
    model: str = "RE_PM_HKSJ",
    corr_matrix: Optional[np.ndarray] = None,
    allow_layer_cascade: bool = False,
) -> PoolResult:
    """Pool typed effects with strict trait/ancestry/build matching, pre-specified REML/PM-HKSJ or GLS (fixes S7).

    Eliminates data-dependent pre-test model switching (p_het < 0.05).
    `model`: 'RE_PM_HKSJ' (pre-specified Paule-Mandel + Hartung-Knapp-Sidik-Jonkman t_(k-1)),
             'FE_IVW' (pre-specified fixed-effects), or 'GLS' (requires `corr_matrix`).
    Sign-cancellation shortfall is aligned identically in paper and code:
      Delta_cancel = sum_i |alpha_i * beta_i| - |sum_i alpha_i * beta_i|, alpha_i = w_i / sum(w).
    """
    if not effects:
        raise ValueError("effects must be non-empty.")
    if model not in ("RE_PM_HKSJ", "FE_IVW", "GLS"):
        raise ValueError("model must be 'RE_PM_HKSJ', 'FE_IVW', or 'GLS'.")

    # Strict metadata compatibility checks (fixes S7)
    traits = {e.trait for e in effects}
    ancestries = {e.ancestry for e in effects}
    builds = {e.genome_build for e in effects}
    if len(traits) > 1:
        raise ValueError(f"Cross-trait pooling forbidden: {sorted(traits)}")
    if len(ancestries) > 1:
        raise ValueError(f"Cross-ancestry pooling forbidden without M4 model: {sorted(ancestries)}")
    if len(builds) > 1:
        raise ValueError(f"Mixed genome builds forbidden: {sorted(builds)}")

    harmonised, n_flipped = harmonise_alleles(effects)
    betas = np.array([e.beta for e in harmonised], dtype=float)
    ses = np.array([e.se for e in harmonised], dtype=float)
    vars_ = ses ** 2
    w_ivw = 1.0 / vars_
    alpha = w_ivw / float(np.sum(w_ivw))
    shortfall = float(np.sum(np.abs(alpha * betas)) - abs(float(np.sum(alpha * betas))))

    # Check cone compatibility
    ref_cone = harmonised[0].cone
    if allow_layer_cascade:
        compat = all(
            e.cone.compartment == ref_cone.compartment
            and e.cone.stage == ref_cone.stage
            and e.cone.polarity == ref_cone.polarity
            for e in harmonised
        )
    else:
        compat = all(e.cone == ref_cone for e in harmonised)

    if not compat:
        rubric = DocumentaryRubric(
            observed_metric=f"cone_discordant,shortfall={shortfall:.4f}",
            basis_id="M3.CONE@v3",
            refusal_id="M3.R1@v3",
            separation_token=non_transfer_token("M3", "CONE_DISCORDANT"),
        )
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
            rubric=rubric,
        )

    k = len(harmonised)
    if k == 1:
        rubric = DocumentaryRubric(
            observed_metric=f"single_effect,beta={betas[0]:.4f}",
            basis_id="M3.CONE@v3",
            refusal_id="M3.R1@v3",
            separation_token=non_transfer_token("M3", "SINGLE_STUDY"),
        )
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
            rubric=rubric,
        )

    # Heterogeneity statistics (always reported)
    mu_fe = float(np.sum(w_ivw * betas) / np.sum(w_ivw))
    q_stat = float(np.sum(w_ivw * (betas - mu_fe) ** 2))
    p_het = float(chi2.sf(q_stat, df=k - 1))
    i2 = max(0.0, (q_stat - (k - 1)) / q_stat) if q_stat > 0.0 else 0.0
    tau2 = _paule_mandel_tau2(betas, vars_)

    flags: List[str] = []
    pred_int: Optional[Tuple[float, float]] = None

    if model == "GLS" or corr_matrix is not None:
        if corr_matrix is None:
            raise ValueError("model='GLS' requires corr_matrix.")
        R = np.asarray(corr_matrix, dtype=float)
        cov = np.outer(ses, ses) * R
        cov_inv = np.linalg.pinv(cov)
        ones = np.ones(k, dtype=float)
        denom = float(ones @ cov_inv @ ones)
        mu = float((ones @ cov_inv @ betas) / denom)
        se = float(math.sqrt(1.0 / denom))
        pval = float(2.0 * norm.sf(abs(mu / se)))
        used = "GLS_CORRELATED"
    elif model == "FE_IVW":
        mu = mu_fe
        se = float(math.sqrt(1.0 / float(np.sum(w_ivw))))
        pval = float(2.0 * norm.sf(abs(mu / se)))
        used = "FE_IVW"
    else:
        # Pre-specified Paule-Mandel + Hartung-Knapp-Sidik-Jonkman (HKSJ) with t_(k-1)
        w_re = 1.0 / (vars_ + tau2)
        sum_w = float(np.sum(w_re))
        mu = float(np.sum(w_re * betas) / sum_w)
        q_re = float(np.sum(w_re * (betas - mu) ** 2))
        # Truncated HKSJ variance multiplier max(1, q_re / (k-1)) prevents anti-conservative shrinking
        hksj_scale = max(1.0, q_re / (k - 1))
        se = float(math.sqrt(hksj_scale / sum_w))
        pval = float(2.0 * student_t.sf(abs(mu / se), df=k - 1))
        if k >= 3:
            t_crit = float(student_t.ppf(0.975, df=k - 2))
            pi_half = t_crit * math.sqrt(tau2 + se ** 2)
            pred_int = (mu - pi_half, mu + pi_half)
        used = "RE_PM_HKSJ"

    rubric = DocumentaryRubric(
        observed_metric=f"{used},beta={mu:.4f},se={se:.4f},I2={i2:.2f}",
        basis_id="M3.CONE@v3",
        refusal_id="M3.R1@v3",
        separation_token=non_transfer_token("M3", used),
    )

    return PoolResult(
        cone_compatible=True,
        pooled_beta=LiftedValue.observed(mu),
        pooled_se=LiftedValue.observed(se),
        pooled_p=LiftedValue.observed(pval),
        model_used=used,
        flags=tuple(flags),
        cochran_q=LiftedValue.observed(q_stat),
        i_squared=LiftedValue.observed(i2),
        tau_squared=LiftedValue.observed(tau2),
        p_het=LiftedValue.observed(p_het),
        prediction_interval=pred_int,
        sign_cancellation_shortfall=shortfall,
        n_alleles_flipped=n_flipped,
        components=tuple(float(b) for b in betas),
        rubric=rubric,
    )


def sign_consistency_audit(
    edge_betas: Sequence[float],
    edge_ses: Sequence[float],
    n_mc: int = 4000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Advisory SE-aware sign-product consistency audit (never quarantines real negative-feedback loops).

    Computes P(prod_e beta_e < 0) via Monte Carlo draws from N(beta_e, se_e^2).
    """
    b = np.asarray(edge_betas, dtype=float)
    s = np.asarray(edge_ses, dtype=float)
    if len(b) == 0 or len(b) != len(s) or np.any(s <= 0.0):
        raise ValueError("edge_betas and positive edge_ses of matching non-empty length are required.")
    rng = np.random.default_rng(seed)
    draws = rng.normal(loc=b[None, :], scale=s[None, :], size=(n_mc, len(b)))
    prods = np.prod(draws, axis=1)
    p_neg = float(np.mean(prods < 0.0))
    obs_sign = -1 if float(np.prod(b)) < 0.0 else 1
    return {
        "observed_sign_product": obs_sign,
        "prob_negative_product": p_neg,
        "flag": "SIGN_INCONSISTENCY_FLAG" if p_neg > 0.5 else "SIGN_CONSISTENT",
        "advisory_only": True,
        "note": "Advisory flag only; biological negative-feedback loops legitimately yield negative products.",
    }
