"""Compact versioned documentary rubric registry for cgr_enter v6.0.0.

DocumentaryRubric validates basis_id and refusal_id against RUBRIC_REGISTRY in __post_init__.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

from cgr_enter._version import __version__

RUBRIC_VERSION = __version__

RUBRIC_REGISTRY: Dict[str, str] = {
    # v4 legacy IDs (retained for backward compatibility)
    "M1.HV@v4": "Per-section ordered tissue-clipped Voronoi + LAD-Huber IRLS with symmetric CR2/Bell-McCaffrey df.",
    "M1.R1@v4": "Area-weighted estimand differs from spot average; finite spatial correlation != causality.",
    "M2.WEYL@v4": "Directional Weyl correlated Stouffer sensitivity interval (unconditional bound alpha + (1-conf)).",
    "M2.ACAT@v4": "Exact-identity non-directional ACAT (p_max cap is slightly anti-conservative; log-p safe for |z|>38).",
    "M2.R1@v4": "Sensitivity interval reflects covariance estimation error only, not biological effect CI.",
    "M3.CONE@v4": "4-field DomainCone with strict variant/allele/palindrome harmonization and pre-specified PM-HKSJ or GLS.",
    "M3.R1@v4": "Incompatible biological cones are never pooled; cross-layer cascades combine Z-tests only, never betas.",
    "M4.NULL@v4": "Calibrated gene-level two-null cross-ancestry Jaccard framework (Null A independent vs. Null B shared).",
    "M4.R1@v4": "Exceeding Null A is necessary but not sufficient for independent clinical replication.",
    "M5.BB14@v4": "Benjamini-Bogomolov (2014) two-level selective inference (Simes+BH under PRDS; Bonferroni+BY under ARBITRARY).",
    "M5.R1@v4": "Controls average selective FDR over selected families under family-level independence.",
    "M6.GATE@v4": "Fail-closed H0/H1/H2 genetic colocalization gate orthogonal to clinical evidence (BAR_INCREMENT=0).",
    "M6.R1@v4": "Association != colocalization != clinical efficacy (separate record types; BAR_INCREMENT=0).",
    "M6.INV@v4": "Invalid or non-finite input quarantined to H0_NO_EVIDENCE by fail-closed gate.",
    # v6.0.0 IDs
    "M1.HV@v6": "Per-section tissue-clipped Voronoi (area-audited) + QR/SVD LAD-Huber IRLS with low-rank exact CR2 and Bell-McCaffrey df.",
    "M1.R1@v6": "Area-weighted estimand differs from spot average; convergence required; finite spatial correlation != causality.",
    "M2.WEYL@v6": "Directional Weyl correlated Stouffer sensitivity interval with explicit CovarianceEstimate provenance.",
    "M2.ACAT@v6": "Exact-identity non-directional ACAT with authoritative log_p_meta and underflow reporting.",
    "M2.R1@v6": "Sensitivity interval reflects covariance estimation error only, not biological effect CI.",
    "M3.CONE@v6": "Operation-specific EvidenceDomain compatibility with strict variant/allele harmonization and PM-HKSJ/GLS.",
    "M3.R1@v6": "Incompatible biological cones are never pooled; cross-layer cascades combine Z-tests only, never betas.",
    "M4.NULL@v6": "Calibrated gene-level two-null cross-ancestry Jaccard framework and full-precision spectral rank diagnostics.",
    "M4.R1@v6": "Exceeding Null A is necessary but not sufficient for independent clinical replication.",
    "M5.BB14@v6": "Benjamini-Bogomolov (2014) two-level selective inference with separated within/between-family dependence and 3 FDR estimands.",
    "M5.R1@v6": "Controls average selective FDR over selected families; family-selection and pooled FDP reported separately.",
    "M6.GATE@v6": "Fail-closed H0/H1/H2/UNDETERMINED genetic colocalization gate requiring explicit association evidence (BAR_INCREMENT=0).",
    "M6.R1@v6": "Association != colocalization != causal mechanism != clinical efficacy (BAR_INCREMENT=0).",
    "M6.EXP@v6": "Experimental diagnostics are quarantined (ADR-005) and cannot gate H2 promotion.",
    "M6.INV@v6": "Invalid, non-finite, experimental, or unresolved-subject input quarantined by fail-closed gate.",
}


@dataclass(frozen=True)
class DocumentaryRubric:
    """Compact four-field documentary rubric validated against RUBRIC_REGISTRY."""

    observed_metric: str
    basis_id: str
    refusal_id: str
    separation_token: str

    def __post_init__(self) -> None:
        if self.basis_id not in RUBRIC_REGISTRY:
            raise ValueError(f"Unknown rubric basis_id: {self.basis_id!r}")
        if self.refusal_id not in RUBRIC_REGISTRY:
            raise ValueError(f"Unknown rubric refusal_id: {self.refusal_id!r}")

    def to_dict(self) -> Dict[str, str]:
        return {
            "observed_metric": self.observed_metric,
            "basis_id": self.basis_id,
            "refusal_id": self.refusal_id,
            "separation_token": self.separation_token,
        }


def non_transfer_token(method_id: str, scope_code: str) -> str:
    return f"NON_TRANSFER[{method_id}:{scope_code}:BAR_INCREMENT=0]"
