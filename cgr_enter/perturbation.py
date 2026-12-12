"""CGR v2 Dual-Backfire Perturbation Screen, Efficacy-Gated Pareto & 5-Pillar Mapping.

v5.3.0: Narrow ImportError delegation to ``enter_core.perturbation`` (>=0.5.0),
fail-closed missing backfire panels (MISS != 0.0), pre-filtered Pareto dominance,
and Study 086 pillar mapping factored into ``cgr_enter.presets.study_086``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from cgr_enter._compat import ENTER_CORE_WIRED
from cgr_enter.lifted import BAR_INCREMENT, LiftedValue, MissingReason
from cgr_enter.presets.study_086 import CGR_V2_PILLAR_MAP


def classify_neural_l1000_power(n_sigs_neural: int) -> str:
    """Classify LINCS L1000 neural cell-line (NPC/NEU/SHSY5Y) statistical power."""
    if n_sigs_neural >= 3:
        return "ADEQUATE_NEURAL"
    if n_sigs_neural >= 1:
        return "SPARSE_NEURAL"
    return "CANCER_LINE_ONLY"


def efficacy_gated_pareto_frontier(
    efficacies: Sequence[float],
    penalties: Sequence[Optional[float]],
    net_scores: Sequence[Optional[float]],
    backfire_flags: Sequence[bool],
) -> Tuple[bool, ...]:
    """Strict efficacy-gated Pareto optimality (requires efficacy > 0, net > 0, not backfire).

    Disqualified or toxic candidates are filtered out BEFORE dominance checks so
    they can never knock a safe candidate off the Pareto frontier.
    """
    if ENTER_CORE_WIRED:
        try:
            from enter_core.perturbation import efficacy_gated_pareto_frontier as _ec_pareto
        except ImportError:
            _ec_pareto = None
        if _ec_pareto is not None:
            return tuple(_ec_pareto(efficacies, penalties, net_scores, backfire_flags))

    n = len(efficacies)
    if not (len(penalties) == n and len(net_scores) == n and len(backfire_flags) == n):
        raise ValueError("Input sequences must have equal length.")

    eligible_idx: List[int] = []
    parsed: List[Tuple[float, float, float, bool]] = []
    for i in range(n):
        pi_raw, ni_raw = penalties[i], net_scores[i]
        if pi_raw is None or ni_raw is None:
            parsed.append((math.nan, math.nan, math.nan, True))
            continue
        ei, pi, ni, bfi = float(efficacies[i]), float(pi_raw), float(ni_raw), bool(backfire_flags[i])
        parsed.append((ei, pi, ni, bfi))
        if math.isfinite(ei) and math.isfinite(pi) and math.isfinite(ni) and (not bfi) and ei > 0.0 and ni > 0.0:
            eligible_idx.append(i)

    out = [False] * n
    for i in eligible_idx:
        ei, pi, _, _ = parsed[i]
        dom = any(
            (parsed[j][0] >= ei and parsed[j][1] <= pi) and (parsed[j][0] > ei or parsed[j][1] < pi)
            for j in eligible_idx
            if j != i
        )
        out[i] = not dom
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
    pillar_map: Optional[Mapping[str, str]] = None,
) -> List[Dict[str, Any]]:
    """Score compound reversal with dual backfire guards, sign-flip perm-p, and gated Pareto.

    When either backfire panel is unmeasured, ``total_backfire_penalty`` is ``None``,
    ``net_guarded_score`` is ``LiftedValue.missing(NOT_EVALUATED)``,
    ``backfire_screen_complete`` is ``False``, and ``pareto_optimal`` is ``False``
    (preserving MISS != 0.0).
    """
    pmap = CGR_V2_PILLAR_MAP if pillar_map is None else pillar_map
    rng = np.random.default_rng(seed)
    if ENTER_CORE_WIRED:
        try:
            from enter_core.perturbation import score_dual_backfire_reversal as _ec_score
        except ImportError:
            _ec_score = None
        if _ec_score is not None:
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
                    "cgr_v2_pillar": pmap.get(r.compound, "Other"),
                    "n_target_genes": r.n_target_genes,
                    "efficacy_restore_z": LiftedValue.observed(r.efficacy_restore_z.unwrap())
                    if not r.efficacy_restore_z.is_missing
                    else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "backfire_inflam_z": LiftedValue.observed(r.backfire_inflam_z.unwrap())
                    if not r.backfire_inflam_z.is_missing
                    else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "backfire_ltp_suppress_z": LiftedValue.observed(r.backfire_ltp_suppress_z.unwrap())
                    if not r.backfire_ltp_suppress_z.is_missing
                    else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "total_backfire_penalty": r.total_backfire_penalty,
                    "backfire_flag": r.backfire_flag,
                    "backfire_screen_complete": getattr(r, "backfire_screen_complete", True),
                    "net_guarded_score": LiftedValue.observed(r.net_guarded_score.unwrap())
                    if not r.net_guarded_score.is_missing
                    else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "perm_p_efficacy": LiftedValue.observed(r.perm_p_efficacy.unwrap())
                    if not r.perm_p_efficacy.is_missing
                    else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                    "pareto_optimal": r.pareto_optimal,
                    "bar_increment": BAR_INCREMENT,
                }
                for r in ec_rows
            ]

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
        screen_complete = (inf_z is not None) and (ltp_bf is not None)
        bf_flag = bool(
            (inf_z is not None and inf_z > backfire_z_threshold)
            or (ltp_bf is not None and ltp_bf > backfire_z_threshold)
        )
        if screen_complete:
            assert inf_z is not None and ltp_bf is not None
            pen: Optional[float] = round(max(0.0, inf_z) + max(0.0, ltp_bf), 4)
            net_val = round(eff_z - penalty_weight * pen, 4)
            net_lv = LiftedValue.observed(net_val)
            net_for_pareto: Optional[float] = net_val
        else:
            pen = None
            net_lv = LiftedValue.missing(MissingReason.NOT_EVALUATED)
            net_for_pareto = None

        if n_perm >= 50:
            signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(up_vals)))
            null_z = np.sum(signs * np.asarray(up_vals, dtype=float)[None, :], axis=1) / math.sqrt(len(up_vals))
            p_lv = LiftedValue.observed(round(float((1 + int(np.sum(null_z >= eff_z))) / (n_perm + 1)), 5))
        else:
            p_lv = LiftedValue.missing(MissingReason.NOT_EVALUATED)
        rows.append(
            {
                "compound": str(comp),
                "cgr_v2_pillar": pmap.get(str(comp), "Other"),
                "n_target_genes": len(up_vals),
                "efficacy_restore_z": LiftedValue.observed(round(eff_z, 4)),
                "backfire_inflam_z": LiftedValue.observed(round(inf_z, 4))
                if inf_z is not None
                else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                "backfire_ltp_suppress_z": LiftedValue.observed(round(ltp_bf, 4))
                if ltp_bf is not None
                else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                "total_backfire_penalty": pen,
                "backfire_flag": bf_flag,
                "backfire_screen_complete": screen_complete,
                "net_guarded_score": net_lv,
                "perm_p_efficacy": p_lv,
                "bar_increment": BAR_INCREMENT,
                "_net_for_pareto": net_for_pareto,
            }
        )
    if not rows:
        return []
    flags = efficacy_gated_pareto_frontier(
        [float(r["efficacy_restore_z"].value) for r in rows],
        [r["total_backfire_penalty"] for r in rows],
        [r["_net_for_pareto"] for r in rows],
        [bool(r["backfire_flag"]) or (not bool(r["backfire_screen_complete"])) for r in rows],
    )
    for r, fl in zip(rows, flags):
        r["pareto_optimal"] = bool(fl)
        del r["_net_for_pareto"]
    rows.sort(
        key=lambda r: float(r["net_guarded_score"].value) if not r["net_guarded_score"].is_missing else -math.inf,
        reverse=True,
    )
    return rows
