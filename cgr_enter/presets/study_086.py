"""Study 086S / CGR v2 optional compound-to-pillar mapping preset.

Provenance note (T666U Decision D8): Study 086S is a package engineering provenance
label for originating notebooks, not a registered enter.grok.me manuscript.
"""

from __future__ import annotations

from typing import Dict

CGR_V2_PILLAR_MAP: Dict[str, str] = {
    "Memantine_NMDAR_Mod": "P1_Glutamate_NMDAR",
    "Sarcosine_GlyT1i": "P1_Glutamate_NMDAR",
    "Riluzole_Glu_Mod": "P1_Glutamate_NMDAR",
    "NAC_N_Acetylcysteine": "P2_Redox_GSH_NRF2",
    "Sulforaphane_NRF2_Act": "P2_Redox_GSH_NRF2",
    "Parthenolide_NFkB_Inh": "P3_NVU_Microglia_NFkB",
    "Minocycline_Microglia_Mod": "P3_NVU_Microglia_NFkB",
    "Citicoline_CDP_Choline": "P4_Myelin_Membrane_Oligo",
    "Lithium_GSK3b_Wnt_Stabilizer": "P4_Myelin_Membrane_Oligo",
    "XAV939_TNKS_Inhibitor": "P4_Myelin_Membrane_Oligo",
    "CGR_v2_Core_Memantine_NAC_Sarcosine": "P1+P2_CGRv2_Core",
    "CGR_v2_Plus_Lithium_Minocycline": "P1+P2+P3+P4_CGRv2_Full",
    "Sirolimus_Plus_Lithium_Rescue": "P4+Guard_Rescue_Ctrl",
    "Sirolimus_mTOR_Inh_BackfireCtrl": "Guard_mTOR_LTP_BackfireCtrl",
    "Haloperidol_D2_Antag_Ctrl": "Guard_D2_AP_Ctrl",
    "Clozapine_Atypical_Ctrl": "Guard_Atypical_AP_Ctrl",
    "Olanzapine_Atypical_Ctrl": "Guard_Atypical_AP_Ctrl",
    "LPS_ProInflammatory_NegCtrl": "Guard_Inflam_NegCtrl",
}
