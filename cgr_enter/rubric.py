"""Compact versioned documentary rubric registry for cgr_enter v3.0.0.

Replaces verbose prose payloads with stable registry IDs so manifests and JSON
outputs stay compact while remaining auditable against a single versioned table.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

RUBRIC_VERSION = "v3.0.0"

RUBRIC_REGISTRY: Dict[str, str] = {
    "M1.HV@v3": "Tissue-clipped per-section Voronoi + LAD-Huber IRLS with CR2/t_(G-1) cluster SE.",
    "M1.R1@v3": "Area-weighted estimand differs from spot average; finite spatial correlation != causality.",
    "M2.WEYL@v3": "Directional Weyl correlated Stouffer (conditional on bootstrap covariance bound event).",
    "M2.ACAT@v3": "Non-directional ACAT combination with pre-registered p_max cap and exact extreme-tail evaluation.",
    "M2.R1@v3": "Sensitivity interval reflects covariance estimation error only, not biological effect CI.",
    "M3.CONE@v3": "4-field ontology DomainCone with pre-arithmetic strand/palindrome harmonization and REML/PM-HKSJ.",
    "M3.R1@v3": "Incompatible biological cones are never pooled; sign-cancellation shortfall is diagnostic only.",
    "M4.NULL@v3": "Gene-level two-null cross-ancestry Jaccard framework (Null A independent vs. Null B full sharing).",
    "M4.R1@v3": "Exceeding Null A is necessary but not sufficient for independent clinical replication.",
    "M5.BB14@v3": "Benjamini-Bogomolov (2014) two-level selective inference (Level-1 Simes+BH, Level-2 BH/BY at q2*R/L).",
    "M5.R1@v3": "Controls average selective FDR over selected blocks under PRDS/arbitrary dependence.",
    "M6.GATE@v3": "Fail-closed H1->H2 genetic colocalization gate orthogonal to clinical evidence (BAR_INCREMENT=0).",
    "M6.R1@v3": "Association != colocalization != clinical efficacy (BAR_INCREMENT=0).",
    "M6.INV@v3": "Invalid or non-finite input quarantined by fail-closed evidentiary gate.",
}


@dataclass(frozen=True)
class DocumentaryRubric:
    """Compact four-field documentary rubric referencing RUBRIC_REGISTRY."""

    observed_metric: str
    basis_id: str
    refusal_id: str
    separation_token: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "observed_metric": self.observed_metric,
            "basis_id": self.basis_id,
            "refusal_id": self.refusal_id,
            "separation_token": self.separation_token,
        }


def non_transfer_token(method_id: str, scope_code: str) -> str:
    """Emit a compact non-transfer token encoding the BAR_INCREMENT=0 lock."""
    return f"NON_TRANSFER[{method_id}:{scope_code}:BAR_INCREMENT=0]"
