"""CGR v2 Dual-Backfire Perturbation Screen, Eligible Signature Pareto & 5-Pillar Mapping (v6.0.0).

v6.0.0 upgrades:
- Replaces power/coverage conflation with ``NeuralSignatureCoverage`` and
  ``classify_neural_signature_coverage`` (preserving deprecated ``classify_neural_l1000_power``).
- Enforces strict boolean validation on ``backfire_flags`` in ``eligible_signature_pareto_frontier``
  and ``efficacy_gated_pareto_frontier`` (rejecting strings like ``"False"``, ``None``, or ints).
- Removes internal rounding in ``score_dual_backfire_reversal`` and adds explicit computational
  non-claim scope fields (``clinical_efficacy_established=False``, etc.).
- Replaces broad ``except Exception`` with narrow ``ImportError`` delegation in
  ``score_cgr_v2_live_stacks``.
"""

from __future__ import annotations

from enum import Enum
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np

from cgr_enter._compat import ENTER_CORE_WIRED
from cgr_enter.lifted import BAR_INCREMENT, LiftedValue, MissingReason
from cgr_enter.presets.study_086 import CGR_V2_PILLAR_MAP


class NeuralSignatureCoverage(str, Enum):
    """Explicit signature-count coverage classification for LINCS L1000 neural cell lines."""

    ADEQUATE_NEURAL_COVERAGE = "ADEQUATE_NEURAL_COVERAGE"
    SPARSE_NEURAL_COVERAGE = "SPARSE_NEURAL_COVERAGE"
    NO_NEURAL_SIGNATURES = "NO_NEURAL_SIGNATURES"
    UNOBSERVED_COVERAGE = "UNOBSERVED_COVERAGE"


class ParetoDisposition(str, Enum):
    """Explicit per-candidate disposition for eligible-signature Pareto screening."""

    PARETO_OPTIMAL = "PARETO_OPTIMAL"
    DOMINATED = "DOMINATED"
    DISQUALIFIED_BACKFIRE = "DISQUALIFIED_BACKFIRE"
    DISQUALIFIED_NON_POSITIVE_REVERSAL = "DISQUALIFIED_NON_POSITIVE_REVERSAL"
    DISQUALIFIED_NON_POSITIVE_NET = "DISQUALIFIED_NON_POSITIVE_NET"
    INCOMPLETE_SCREEN = "INCOMPLETE_SCREEN"
    INVALID_INPUT = "INVALID_INPUT"


def classify_neural_signature_coverage(
    n_sigs_neural: Optional[int],
    *,
    adequate_threshold: int = 3,
) -> NeuralSignatureCoverage:
    """Classify LINCS L1000 neural cell-line signature coverage without conflating count with power."""
    if n_sigs_neural is None:
        return NeuralSignatureCoverage.UNOBSERVED_COVERAGE
    if isinstance(n_sigs_neural, bool) or not isinstance(n_sigs_neural, (int, np.integer)):
        raise TypeError(f"n_sigs_neural must be a non-negative integer or None, got {type(n_sigs_neural).__name__}.")
    n_val = int(n_sigs_neural)
    if n_val < 0:
        raise ValueError(f"n_sigs_neural must be non-negative, got {n_val}.")
    if adequate_threshold < 1:
        raise ValueError("adequate_threshold must be >= 1.")
    if n_val >= adequate_threshold:
        return NeuralSignatureCoverage.ADEQUATE_NEURAL_COVERAGE
    if n_val >= 1:
        return NeuralSignatureCoverage.SPARSE_NEURAL_COVERAGE
    return NeuralSignatureCoverage.NO_NEURAL_SIGNATURES


def classify_neural_l1000_power(n_sigs_neural: int) -> str:
    """Deprecated alias for :func:`classify_neural_signature_coverage`.

    Emits a ``DeprecationWarning`` because signature count measures coverage, not statistical power.
    """
    warnings.warn(
        "classify_neural_l1000_power is deprecated in v6.0.0; use classify_neural_signature_coverage instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    cov = classify_neural_signature_coverage(n_sigs_neural)
    if cov == NeuralSignatureCoverage.ADEQUATE_NEURAL_COVERAGE:
        return "ADEQUATE_NEURAL"
    if cov == NeuralSignatureCoverage.SPARSE_NEURAL_COVERAGE:
        return "SPARSE_NEURAL"
    return "NO_NEURAL_SIGNATURES"


def eligible_signature_pareto_frontier(
    reversal_scores: Sequence[float],
    penalties: Sequence[Optional[float]],
    net_scores: Sequence[Optional[float]],
    backfire_flags: Sequence[bool],
) -> Dict[str, Any]:
    """Strict computational signature-reversal Pareto frontier with explicit dispositions (v6.0.0).

    - Rejects non-boolean entries in ``backfire_flags`` (e.g. ``"False"``, ``None``, ``0``, ``1``).
    - Filters disqualified or incomplete candidates BEFORE dominance checks so they can never
      dominate an eligible candidate.
    """
    n = len(reversal_scores)
    if not (len(penalties) == n and len(net_scores) == n and len(backfire_flags) == n):
        raise ValueError("Input sequences must have equal length.")

    eligible_idx: List[int] = []
    parsed: List[Tuple[float, float, float, bool]] = []
    dispositions: List[ParetoDisposition] = [ParetoDisposition.INVALID_INPUT] * n

    for i in range(n):
        bf_raw = backfire_flags[i]
        if not isinstance(bf_raw, (bool, np.bool_)):
            raise TypeError(
                f"backfire_flags[{i}] must be a strict bool, got {type(bf_raw).__name__} ({bf_raw!r})."
            )
        bfi = bool(bf_raw)
        pi_raw, ni_raw = penalties[i], net_scores[i]
        if pi_raw is None or ni_raw is None:
            parsed.append((math.nan, math.nan, math.nan, True))
            dispositions[i] = ParetoDisposition.INCOMPLETE_SCREEN
            continue
        ei, pi, ni = float(reversal_scores[i]), float(pi_raw), float(ni_raw)
        parsed.append((ei, pi, ni, bfi))
        if not (math.isfinite(ei) and math.isfinite(pi) and math.isfinite(ni)):
            dispositions[i] = ParetoDisposition.INVALID_INPUT
            continue
        if bfi:
            dispositions[i] = ParetoDisposition.DISQUALIFIED_BACKFIRE
            continue
        if ei <= 0.0:
            dispositions[i] = ParetoDisposition.DISQUALIFIED_NON_POSITIVE_REVERSAL
            continue
        if ni <= 0.0:
            dispositions[i] = ParetoDisposition.DISQUALIFIED_NON_POSITIVE_NET
            continue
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
        dispositions[i] = ParetoDisposition.PARETO_OPTIMAL if out[i] else ParetoDisposition.DOMINATED

    return {
        "pareto_optimal": tuple(out),
        "dispositions": tuple(dispositions),
        "n_eligible": len(eligible_idx),
        "n_pareto_optimal": int(sum(out)),
        "bar_increment": BAR_INCREMENT,
    }


def efficacy_gated_pareto_frontier(
    efficacies: Sequence[float],
    penalties: Sequence[Optional[float]],
    net_scores: Sequence[Optional[float]],
    backfire_flags: Sequence[bool],
) -> Tuple[bool, ...]:
    """Strict gated Pareto optimality returning ``Tuple[bool, ...]`` (delegates to v6.0.0 engine)."""
    # Validate strict booleans before optional enter_core delegation
    for i, bf_raw in enumerate(backfire_flags):
        if not isinstance(bf_raw, (bool, np.bool_)):
            raise TypeError(
                f"backfire_flags[{i}] must be a strict bool, got {type(bf_raw).__name__} ({bf_raw!r})."
            )
    if ENTER_CORE_WIRED:
        try:
            from enter_core.perturbation import efficacy_gated_pareto_frontier as _ec_pareto
        except ImportError:
            _ec_pareto = None
        if _ec_pareto is not None:
            return tuple(_ec_pareto(efficacies, penalties, net_scores, backfire_flags))

    return eligible_signature_pareto_frontier(efficacies, penalties, net_scores, backfire_flags)["pareto_optimal"]


def _non_claim_metadata() -> Dict[str, Any]:
    return {
        "analysis_scope": "COMPUTATIONAL_SIGNATURE_SCREEN_ONLY",
        "clinical_efficacy_established": False,
        "clinical_safety_established": False,
        "causal_mechanism_established": False,
        "therapeutic_recommendation": False,
        "bar_increment": BAR_INCREMENT,
    }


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
    """Score compound transcriptional reversal with dual backfire guards and gated Pareto (v6.0.0).

    - Full IEEE-754 precision (no internal rounding).
    - Preserves ``MISS != 0.0`` when either backfire panel is unmeasured.
    - Explicitly tags every row with computational non-claim scope metadata.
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
                    "reversal_score_z": LiftedValue.observed(r.efficacy_restore_z.unwrap())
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
                    **_non_claim_metadata(),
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
            pen: Optional[float] = float(max(0.0, inf_z) + max(0.0, ltp_bf))
            net_val = float(eff_z - penalty_weight * pen)
            net_lv = LiftedValue.observed(net_val)
            net_for_pareto: Optional[float] = net_val
        else:
            pen = None
            net_lv = LiftedValue.missing(MissingReason.NOT_EVALUATED)
            net_for_pareto = None

        if n_perm >= 50:
            signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(up_vals)))
            null_z = np.sum(signs * np.asarray(up_vals, dtype=float)[None, :], axis=1) / math.sqrt(len(up_vals))
            p_lv = LiftedValue.observed(float((1 + int(np.sum(null_z >= eff_z))) / (n_perm + 1)))
        else:
            p_lv = LiftedValue.missing(MissingReason.NOT_EVALUATED)
        eff_lv = LiftedValue.observed(eff_z)
        rows.append(
            {
                "compound": str(comp),
                "cgr_v2_pillar": pmap.get(str(comp), "Other"),
                "n_target_genes": len(up_vals),
                "efficacy_restore_z": eff_lv,
                "reversal_score_z": eff_lv,
                "backfire_inflam_z": LiftedValue.observed(inf_z)
                if inf_z is not None
                else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                "backfire_ltp_suppress_z": LiftedValue.observed(ltp_bf)
                if ltp_bf is not None
                else LiftedValue.missing(MissingReason.NOT_EVALUATED),
                "total_backfire_penalty": pen,
                "backfire_flag": bf_flag,
                "backfire_screen_complete": screen_complete,
                "net_guarded_score": net_lv,
                "perm_p_efficacy": p_lv,
                "_net_for_pareto": net_for_pareto,
                **_non_claim_metadata(),
            }
        )
    if not rows:
        return []
    pareto_res = eligible_signature_pareto_frontier(
        [float(r["efficacy_restore_z"].value) for r in rows],
        [r["total_backfire_penalty"] for r in rows],
        [r["_net_for_pareto"] for r in rows],
        [bool(r["backfire_flag"]) or (not bool(r["backfire_screen_complete"])) for r in rows],
    )
    for r, fl, disp in zip(rows, pareto_res["pareto_optimal"], pareto_res["dispositions"]):
        r["pareto_optimal"] = bool(fl)
        r["pareto_disposition"] = disp.value
        del r["_net_for_pareto"]
    rows.sort(
        key=lambda r: float(r["net_guarded_score"].value) if not r["net_guarded_score"].is_missing else -math.inf,
        reverse=True,
    )
    return rows


def score_cgr_v2_live_stacks(
    *,
    pillar_aliases: dict[str, list[str]],
    cns_records: list[dict[str, Any]],
    hepatic_records: list[dict[str, Any]],
    stack_definitions: dict[str, list[str]],
    benchmark_profiles: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Score single agents and multi-pillar stacks with strict row-level provenance.

    Uses narrow ``ImportError`` delegation to ``enter_core.perturbation.sigcom_client`` when wired;
    runtime exceptions from ``enter_core`` are never silently swallowed.
    """
    _core_agg = None
    _core_match = None
    if ENTER_CORE_WIRED:
        try:
            from enter_core.perturbation.sigcom_client import (
                aggregate_stack_live_scores as _core_agg,
                match_pert_scores_to_agents as _core_match,
            )
        except ImportError:
            _core_agg = None
            _core_match = None

    if _core_match is not None and _core_agg is not None:
        matched = _core_match(
            pillar_aliases=pillar_aliases,
            cns_records=cns_records,
            hepatic_records=hepatic_records,
            benchmark_profiles=benchmark_profiles,
        )
        by_agent = {m.agent: m for m in matched}
        stacks = []
        for sname, comps in stack_definitions.items():
            fb = (
                benchmark_profiles[sname]
                if (benchmark_profiles is not None and sname in benchmark_profiles)
                else (float("nan"), float("nan"))
            )
            stacks.append(
                _core_agg(
                    stack_name=sname,
                    components=comps,
                    agent_scores=by_agent,
                    fallback_cns_z=fb[0],
                    fallback_hep_z=fb[1],
                )
            )
        return {
            "agents": [
                {
                    "agent": m.agent,
                    "cns_efficacy_z": m.cns_efficacy_z,
                    "hepatic_backfire_z": m.hepatic_backfire_z,
                    "n_cns_hits": m.n_cns_hits,
                    "n_neural_hits": m.n_neural_hits,
                    "n_hepatic_hits": m.n_hepatic_hits,
                    "provenance": m.provenance,
                    **_non_claim_metadata(),
                }
                for m in matched
            ],
            "stacks": [
                {
                    "agent": s.agent,
                    "cns_efficacy_z": s.cns_efficacy_z,
                    "hepatic_backfire_z": s.hepatic_backfire_z,
                    "n_cns_hits": s.n_cns_hits,
                    "n_neural_hits": s.n_neural_hits,
                    "n_hepatic_hits": s.n_hepatic_hits,
                    "provenance": s.provenance,
                    **_non_claim_metadata(),
                }
                for s in stacks
            ],
        }

    neural_lines = {"NPC", "NEU", "SHSY5Y", "SKNSH", "GI1", "LN229"}
    agents_out = []
    by_agent_dict: dict[str, dict[str, Any]] = {}
    for agent, aliases in pillar_aliases.items():
        aset = {a.strip().lower() for a in aliases if a.strip()} | {agent.strip().lower()}
        cns_vals, hep_vals = [], []
        n_neu = 0
        for r in cns_records:
            pn = str(r["pert_name"]).strip().lower() if "pert_name" in r else ""
            if pn and any(a in pn or pn in a for a in aset):
                sc = float(r["score"]) if "score" in r else float("nan")
                if math.isfinite(sc):
                    cns_vals.append(sc)
                    if "cell_line" in r and str(r["cell_line"]).upper() in neural_lines:
                        n_neu += 1
        for r in hepatic_records:
            pn = str(r["pert_name"]).strip().lower() if "pert_name" in r else ""
            if pn and any(a in pn or pn in a for a in aset):
                sc = float(r["score"]) if "score" in r else float("nan")
                if math.isfinite(sc):
                    hep_vals.append(sc)
        if cns_vals:
            cz = float(np.median(np.asarray(cns_vals, dtype=float)))
            hz = float(np.median(np.asarray(hep_vals, dtype=float))) if hep_vals else float("nan")
            prov = "LIVE_SIGCOM_L1000"
        elif benchmark_profiles is not None and agent in benchmark_profiles:
            cz, hz = benchmark_profiles[agent]
            prov = "BENCHMARK_FALLBACK"
        else:
            cz, hz, prov = float("nan"), float("nan"), "MISSING_NO_L1000_MATCH"
        rec = {
            "agent": agent,
            "cns_efficacy_z": cz,
            "hepatic_backfire_z": hz,
            "n_cns_hits": len(cns_vals),
            "n_neural_hits": n_neu,
            "n_hepatic_hits": len(hep_vals),
            "neural_coverage": classify_neural_signature_coverage(n_neu).value,
            "provenance": prov,
            **_non_claim_metadata(),
        }
        agents_out.append(rec)
        by_agent_dict[agent] = rec

    stacks_out = []
    for sname, comps in stack_definitions.items():
        live_c, live_h = [], []
        nh_c, nh_n, nh_h, matched_k = 0, 0, 0, 0
        for comp in comps:
            if comp in by_agent_dict and by_agent_dict[comp]["provenance"] == "LIVE_SIGCOM_L1000":
                matched_k += 1
                live_c.append(by_agent_dict[comp]["cns_efficacy_z"])
                nh_c += by_agent_dict[comp]["n_cns_hits"]
                nh_n += by_agent_dict[comp]["n_neural_hits"]
                nh_h += by_agent_dict[comp]["n_hepatic_hits"]
                if math.isfinite(by_agent_dict[comp]["hepatic_backfire_z"]):
                    live_h.append(by_agent_dict[comp]["hepatic_backfire_z"])
        fb = (
            benchmark_profiles[sname]
            if (benchmark_profiles is not None and sname in benchmark_profiles)
            else (float("nan"), float("nan"))
        )
        if matched_k > 0:
            cz = float(np.mean(np.asarray(live_c, dtype=float)))
            hz = float(np.mean(np.asarray(live_h, dtype=float))) if live_h else fb[1]
            prov = f"LIVE_SIGCOM_COMPOSITE({matched_k}/{len(comps)})"
        else:
            cz, hz, prov = fb[0], fb[1], "BENCHMARK_FALLBACK"
        stacks_out.append(
            {
                "agent": sname,
                "cns_efficacy_z": cz,
                "hepatic_backfire_z": hz,
                "n_cns_hits": nh_c,
                "n_neural_hits": nh_n,
                "n_hepatic_hits": nh_h,
                "neural_coverage": classify_neural_signature_coverage(nh_n).value,
                "provenance": prov,
                **_non_claim_metadata(),
            }
        )
    return {"agents": agents_out, "stacks": stacks_out}
