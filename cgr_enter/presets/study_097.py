"""Preset definitions for Study 097 (SCZ lipid-epigenetic-excitability pleiotropy)."""

from __future__ import annotations

STUDY_097_ID = "097_SCZ_epi"

STUDY_097_LOCI: tuple[dict[str, object], ...] = (
    {"locus": "3p21.1_CACNA1D", "gene": "CACNA1D", "is_mhc": False},
    {"locus": "12q14.1_CYP27B1", "gene": "CYP27B1", "is_mhc": False},
    {"locus": "20q13.12_SLC12A5_CD40", "gene": "SLC12A5", "is_mhc": False},
    {"locus": "11p11.2_SLC39A13_RAPSN", "gene": "RAPSN", "is_mhc": False},
    {"locus": "6p22.1_GABBR1_MHC", "gene": "GABBR1", "is_mhc": True},
    {"locus": "1p34.1_SLC6A9_GlyT1", "gene": "SLC6A9", "is_mhc": False},
)

STUDY_097_METABOLIC_SAFE_STACK: dict[str, list[str]] = {
    "CGR_v2_MetabolicSafe_Stack": ["Memantine", "Sulforaphane", "L-Theanine", "Omega3_EPA"],
}

STUDY_097_GUARDRAILS: tuple[str, ...] = ("Olanzapine", "Clozapine", "Haloperidol")
