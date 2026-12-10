"""
Cross-Cutting Documentary Four-Field Rubric & Non-Transfer Tokens.

Adapted from ISP-Lean-Comparator-0 / Enter-GRH-Lean-0 v4 and Dual-Ledger-DM-Capacity-A v8.
Ensures every exported result records what was computed, what basis it rests on,
what it explicitly refuses to claim, and its OpenAI / Enter separation edge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class DocumentaryRubric:
    observed_metric: str
    declared_basis: str
    refusal_phrase: str
    separation_edge: str

    def to_dict(self) -> Dict[str, str]:
        return {
            "observed_metric": self.observed_metric,
            "declared_basis": self.declared_basis,
            "refusal_phrase": self.refusal_phrase,
            "separation_edge": self.separation_edge,
        }


def non_transfer_token(method_id: str, scope_note: str) -> str:
    """Emit a canonical finite-to-limit non-transfer token (BAR_INCREMENT = 0)."""
    return f"NON_TRANSFER[{method_id}]: {scope_note}; finite flag != limit certificate (BAR_INCREMENT=0)."
