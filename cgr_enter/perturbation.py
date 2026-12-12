"""CGR v2 Dual-Backfire Perturbation Screen, Efficacy-Gated Pareto & 5-Pillar Mapping.

Promoted from Study 086SvCp2 v5.0 & 086SvDp2 v3.0 (https://cgr-v2.grok.me/).
Delegates to ``enter_core.perturbation`` when wired onto ``enter-core>=0.4.0`` and
provides numerically equivalent standalone execution otherwise.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from cgr_enter._compat import ENTER_CORE_WIRED
from cgr_enter.lifted import BAR_INCREMENT, LiftedValue, MissingReason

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


def classify_neural_l1000_power(n_sigs_neural: int) -> str:
    """Classify LINCS L1000 neural cell-line (NPC/NEU/SHSY5Y) statistical power."""
    if n_sigs_neural >= 3:
        return "ADEQUATE_NEURAL"
    if n_sigs_neural >= 1:
        return "SPARSE_NEURAL"
    return "CANCER_LINE_ONLY"


def efficacy_gated_pareto_frontier(
    efficacies: Sequence[float],
    penalties: Sequence[float],
    net_scores: Sequence[float],
    backfire_flags: Sequence[bool],
) -> Tuple[bool, ...]:
    """Strict efficacy-gated Pareto optimality (requires efficacy > 0, net > 0, not backfire)."""
    if ENTER_CORE_WIRED:
        try:
            from enter_core.perturbation import efficacy_gated_pareto_frontier as _ec_pareto
            return tuple(_ec_pareto(efficacies, penalties, net_scores, backfire_flags))
        except Exception:
            pass
    n = len(efficacies)
    if not (len(penalties) == n and len(net_scores) == n and len(backfire_flags) == n):
        raise ValueError("Input sequences must have equal length.")
    out: List[bool] = []
    for i in range(n):
        ei, pi, ni, bfi = float(efficacies[i]), float(penalties[i]), float(net_scores[i]), bool(backfire_flags[i])
        if not (math.isfinite(ei) and math.isfinite(pi) and math.isfinite(ni)) or bfi or ei <= 0.0 or ni <= 0.0:
            out.append(False)
            continue
        dom = any(
            (float(efficacies[j]) >= ei and float(penalties[j]) <= pi)
            and (float(efficacies[j]) > ei or float(penalties[j]) < pi)
            for j in range(n)
            if j != i and math.isfinite(float(efficacies[j])) and math.isfinite(float(penalties[j]))
        )
        out.append(not dom)
    return tuple(out)


def score_dual_backfire_reversal(
    perturb_panel: Mapping[str, Mapping[str, float]],
    target_up_genes: Sequence[str],
    inflam_backfire_genes: Sequence[str],
    ltp_guard_genes: Sequence[str],
    *,
    penalty_weight: float = 1.5,
    backfire_z_threshold: float = 1.0,
    n_perm: int = 1000,
    seed: int = 86052,
) -> List[Dict[str, Any]]:
    """Score compound reversal with dual backfire guards, sign-flip perm-p, CGR v2 pillar, and gated Pareto."""
    rng = np.random.default_rng(seed)
    if ENTER_CORE_WIRED:
        try:
            from enter_core.perturbation import score_dual_backfire_reversal as _ec_score
            ec_rows = _ec_score(
                perturb_panel,
                target_up_genes,
                inflam_backfire_genes,
                ltp_guard_genes,
                penalty_weight=penalty_weight,
                backfire_z_threshold=backfire_z_threshold,
                n_perm=n_perm,
                rng=rng,
            )
            return [
                {
                    "compound": r.compound,
                    "cgr_v2_pillar": CGR_V2_PILLAR_MAP.get(r.compound, "Other"),
                    "n_target_genes": r.n_target_genes,
                    "efficacy_restore_z": LiftedValue.observed(r.efficacy_restore_z.unwrap()) if not r.efficacy_restore_z.is_missing else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "backfire_inflam_z": LiftedValue.observed(r.backfire_inflam_z.unwrap()) if not r.backfire_inflam_z.is_missing else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "backfire_ltp_suppress_z": LiftedValue.observed(r.backfire_ltp_suppress_z.unwrap()) if not r.backfire_ltp_suppress_z.is_missing else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "total_backfire_penalty": r.total_backfire_penalty,
                    "backfire_flag": r.backfire_flag,
                    "net_guarded_score": LiftedValue.observed(r.net_guarded_score.unwrap()) if not r.net_guarded_score.is_missing else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "perm_p_efficacy": LiftedValue.observed(r.perm_p_efficacy.unwrap()) if not r.perm_p_efficacy.is_missing else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "pareto_optimal": r.pareto_optimal,
                    "bar_increment": BAR_INCREMENT,
                }
                for r in ec_rows
            ]
        except Exception:
            pass

    rows: List[Dict[str, Any]] = []
    for comp, zmap in perturb_panel.items():
        up_vals = [float(zmap[g]) for g in target_up_genes if g in zmap and math.isfinite(float(zmap[g]))]
        inf_vals = [float(zmap[g]) for g in inflam_backfire_genes if g in zmap and math.isfinite(float(zmap[g]))]
        ltp_vals = [float(zmap[g]) for g in ltp_guard_genes if g in zmap and math.isfinite(float(zmap[g]))]
        if len(up_vals) < 3:
            continue
        eff_z = float(np.sum(up_vals) / math.sqrt(len(up_vals)))
        inf_z = float(np.sum(inf_vals) / math.sqrt(len(inf_vals))) if inf_vals else None
        ltp_bf = float(-np.sum(ltp_vals) / math.sqrt(len(ltp_vals))) if ltp_vals else None
        pen = (max(0.0, inf_z) if inf_z is not None else 0.0) + (max(0.0, ltp_bf) if ltp_bf is not None else 0.0)
        bf_flag = bool((inf_z is not None and inf_z > backfire_z_threshold) or (ltp_bf is not None and ltp_bf > backfire_z_threshold))
        net = eff_z - penalty_weight * pen
        if n_perm >= 50:
            signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(up_vals)))
            null_z = np.sum(signs * np.asarray(up_vals, dtype=float)[None, :], axis=1) / math.sqrt(len(up_vals))
            p_lv = LiftedValue.observed(round(float((1 + int(np.sum(null_z >= eff_z))) / (n_perm + 1)), 5))
        else:
            p_lv = LiftedValue.missing(MissingReason.NOT_EVALUATED)
        rows.append(
            {
                "compound": str(comp),
                "cgr_v2_pillar": CGR_V2_PILLAR_MAP.get(str(comp), "Other"),
                "n_target_genes": len(up_vals),
                "efficacy_restore_z": LiftedValue.observed(round(eff_z, 4)),
                "backfire_inflam_z": LiftedValue.observed(round(inf_z, 4)) if inf_z is not None else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                "backfire_ltp_suppress_z": LiftedValue.observed(round(ltp_bf, 4)) if ltp_bf is not None else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                "total_backfire_penalty": round(pen, 4),
                "backfire_flag": bf_flag,
                "net_guarded_score": LiftedValue.observed(round(net, 4)),
                "perm_p_efficacy": p_lv,
                "bar_increment": BAR_INCREMENT,
            }
        )
    if not rows:
        return []
    flags = efficacy_gated_pareto_frontier(
        [float(r["efficacy_restore_z"].value) for r in rows],
        [float(r["total_backfire_penalty"]) for r in rows],
        [float(r["net_guarded_score"].value) for r in rows],
        [bool(r["backfire_flag"]) for r in rows],
    )
    for r, fl in zip(rows, flags):
        r["pareto_optimal"] = bool(fl)
    rows.sort(key=lambda r: float(r["net_guarded_score"].value), reverse=True)
    return rows
