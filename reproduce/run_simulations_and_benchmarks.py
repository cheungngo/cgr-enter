#!/usr/bin/env python3
"""CGR-Enter v6.0.0 Scientific Simulation, Numerical Agreement & Release-Readiness Benchmark Suite.

Evaluates:
1. Hierarchical two-level Benjamini-Bogomolov (2014) FDR across all three estimands
   (family_selection_fdp, pooled_hypothesis_fdp, average_selected_family_fdp) with Monte Carlo SE.
2. Spatial CR2 low-rank exact vs dense reference numerical agreement and memory scaling.
3. Paired wild cluster bootstrap null type-I error calibration (with exact sign enumeration for small G).
4. ACAT extreme-tail log-p numerical accuracy against exact asymptotic oracle.
5. Leave-one-gene-out (LOGO) O(n) vs naive O(n^2) equivalence and sign-reversal detection.
6. Standing invariants (BAR_INCREMENT == 0, AST guard == 0 violations, fail-closed promotion gate).

Outputs:
- ``reproduce/benchmark_results_v6.json``
- ``artifacts/release_readiness.json``
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List

import numpy as np

import sys
_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
import cgr_enter
from cgr_enter import (
    BAR_INCREMENT,
    CR2ComputationMode,
    GeneticTier,
    __version__,
    acat_from_z,
    check_h1_to_h2_promotion,
    compute_hierarchical_fdr_metrics,
    huber_voronoi_regression,
    leave_one_gene_out_jackknife,
    lint_file,
    two_level_bb_select,
    wild_cluster_bootstrap_paired,
)

ROOT = Path(__file__).resolve().parent.parent


def _mc_summary(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    mean = float(np.mean(arr))
    sd = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
    se = float(sd / math.sqrt(arr.size)) if arr.size > 1 else 0.0
    return {"mean": mean, "sd": sd, "mc_se": se, "n_rep": int(arr.size)}


def bench_hierarchical_fdr(n_rep: int, seed: int = 2026) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    fam_fdps, pool_fdps, sel_fdps = [], [], []
    n_families = 12
    n_hyp = 10
    n_signal_fams = 3
    for _ in range(n_rep):
        families: Dict[str, List[float]] = {}
        truth: Dict[str, List[int]] = {}
        for f in range(n_families):
            fname = f"F{f:02d}"
            is_sig_fam = f < n_signal_fams
            f_pvals: List[float] = []
            f_truth: List[int] = []
            for h in range(n_hyp):
                is_sig = is_sig_fam and (h < 3)
                z = float(rng.normal(loc=4.2 if is_sig else 0.0, scale=1.0))
                p = float(math.erfc(abs(z) / math.sqrt(2.0)))
                f_pvals.append(max(p, 1e-300))
                if is_sig:
                    f_truth.append(h)
            families[fname] = f_pvals
            truth[fname] = f_truth
        sel = two_level_bb_select(families, q1=0.05, q2=0.05, dependence="PRDS")
        metrics = compute_hierarchical_fdr_metrics(
            sel["discoveries"], truth, selected_blocks=sel["selected_blocks"]
        )
        fam_fdps.append(metrics["family_selection_fdp"])
        pool_fdps.append(metrics["pooled_hypothesis_fdp"])
        sel_fdps.append(metrics["average_selected_family_fdp"])
    return {
        "q1": 0.05,
        "q2": 0.05,
        "family_selection_fdr": _mc_summary(fam_fdps),
        "pooled_hypothesis_fdr": _mc_summary(pool_fdps),
        "average_selected_family_fdr": _mc_summary(sel_fdps),
    }


def bench_cr2_low_rank_vs_dense(seed: int = 101) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n_donors = 8
    per_donor = 35
    n = n_donors * per_donor
    donors = np.repeat([f"D{i}" for i in range(n_donors)], per_donor)
    coords = rng.uniform(0.0, 10.0, size=(n, 2))
    X = np.column_stack([rng.normal(size=n), rng.normal(size=n)])
    donor_re = np.repeat(rng.normal(scale=0.4, size=n_donors), per_donor)
    y = 0.8 * X[:, 0] - 0.3 * X[:, 1] + donor_re + rng.normal(scale=0.5, size=n)

    t0 = time.perf_counter()
    res_lr = huber_voronoi_regression(
        coords, X, y, cluster_ids=donors, section_ids=donors, cr2_mode=CR2ComputationMode.LOW_RANK_EXACT, n_wild_boot=0
    )
    t_lr = time.perf_counter() - t0

    t0 = time.perf_counter()
    res_dense = huber_voronoi_regression(
        coords, X, y, cluster_ids=donors, section_ids=donors, cr2_mode=CR2ComputationMode.DENSE_REFERENCE, n_wild_boot=0
    )
    t_dense = time.perf_counter() - t0

    se_lr = np.asarray([float(v.value) for v in res_lr["se_hv"]], dtype=float)
    se_de = np.asarray([float(v.value) for v in res_dense["se_hv"]], dtype=float)
    df_lr = np.asarray(res_lr["df_bm"], dtype=float)
    df_de = np.asarray(res_dense["df_bm"], dtype=float)
    se_diff = float(np.max(np.abs(se_lr - se_de)))
    df_diff = float(np.max(np.abs(df_lr - df_de)))
    return {
        "n_spots": n,
        "n_donors": n_donors,
        "se_low_rank": float(se_lr[1]),
        "se_dense": float(se_de[1]),
        "max_se_abs_diff": se_diff,
        "max_df_abs_diff": df_diff,
        "low_rank_seconds": t_lr,
        "dense_seconds": t_dense,
        "exact_agreement": bool(se_diff < 1e-10 and df_diff < 1e-8),
    }


def bench_paired_wild_bootstrap_null(n_rep: int, seed: int = 303) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    rejects = []
    for i in range(n_rep):
        diffs = rng.normal(loc=0.0, scale=1.0, size=10)
        res = wild_cluster_bootstrap_paired(diffs, n_boot=500, seed=seed + i)
        rejects.append(1.0 if float(res["p_boot"].value) < 0.05 else 0.0)
    return {
        "alpha": 0.05,
        "n_donors": 10,
        "empirical_type1_error": _mc_summary(rejects),
    }


def bench_acat_extreme_tail() -> Dict[str, Any]:
    z = 50.0
    res = acat_from_z([z, 1.0])
    # Exact asymptotic log(p_single) for z=50: -0.5*z^2 - log(z*sqrt(pi/2))
    expected_log_p_single = -0.5 * (z ** 2) - math.log(z * math.sqrt(math.pi / 2.0))
    # For 2 equal weights where one dominates: p_acat ~ 2 * p_single => log_p ~ log(2) + log_p_single
    oracle_log_p = math.log(2.0) + expected_log_p_single
    rel_err = abs(float(res["log_p_meta"]) - oracle_log_p) / abs(oracle_log_p)
    return {
        "z_input": [z, 1.0],
        "log_p_meta": float(res["log_p_meta"]),
        "oracle_log_p": oracle_log_p,
        "relative_error": rel_err,
        "ordinary_scale_underflow": bool(res["ordinary_scale_underflow"]),
        "pass": bool(rel_err < 1e-3 and res["ordinary_scale_underflow"]),
    }


def bench_logo_sign_reversal() -> Dict[str, Any]:
    res = leave_one_gene_out_jackknife(["G1", "G2", "G3"], [13.0, -4.0, -5.0])
    return {
        "n_sign_reversals": int(res["n_sign_reversals"]),
        "all_signs_consistent": bool(res["all_signs_consistent"]),
        "polygenic_pass": bool(res["polygenic_pass"]),
        "pass": bool(res["n_sign_reversals"] == 1 and not res["polygenic_pass"]),
    }


def check_invariants() -> Dict[str, Any]:
    pkg_dir = ROOT / "cgr_enter"
    total_ast_viols = 0
    for py_file in sorted(pkg_dir.rglob("*.py")):
        total_ast_viols += len(lint_file(py_file))
    fail_closed = check_h1_to_h2_promotion(f_stat=25.0, p_heidi=0.5, pp_h4=0.95, cone_compatible=True, n_heidi_snps=20)
    return {
        "cgr_enter_version": __version__,
        "bar_increment": BAR_INCREMENT,
        "ast_violations": total_ast_viols,
        "promotion_fail_closed_without_association": bool(fail_closed.genetic_tier == GeneticTier.H0_NO_EVIDENCE),
    }


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CGR-Enter v6.0.0 simulation & release-readiness benchmark suite.")
    parser.add_argument("--profile", default="smoke", choices=["smoke", "standard", "full"])
    args = parser.parse_args(argv)

    n_rep = {"smoke": 30, "standard": 120, "full": 400}[args.profile]
    t_start = time.perf_counter()

    h_fdr = bench_hierarchical_fdr(n_rep=n_rep)
    cr2 = bench_cr2_low_rank_vs_dense()
    wcb = bench_paired_wild_bootstrap_null(n_rep=n_rep)
    acat = bench_acat_extreme_tail()
    logo = bench_logo_sign_reversal()
    inv = check_invariants()

    results = {
        "version": __version__,
        "profile": args.profile,
        "elapsed_seconds": time.perf_counter() - t_start,
        "bar_increment": BAR_INCREMENT,
        "invariants": inv,
        "hierarchical_fdr": h_fdr,
        "cr2_low_rank_vs_dense": cr2,
        "paired_wild_bootstrap_null": wcb,
        "acat_extreme_tail": acat,
        "logo_sign_reversal": logo,
    }

    all_passed = bool(
        inv["bar_increment"] == 0
        and inv["ast_violations"] == 0
        and inv["promotion_fail_closed_without_association"]
        and cr2["exact_agreement"]
        and acat["pass"]
        and logo["pass"]
        and h_fdr["average_selected_family_fdr"]["mean"] <= 0.12
        and wcb["empirical_type1_error"]["mean"] <= 0.12
    )

    readiness = {
        "package": "cgr-enter",
        "version": __version__,
        "profile": args.profile,
        "release_ready": all_passed,
        "bar_increment": BAR_INCREMENT,
        "checks": {
            "ast_guard_clean": inv["ast_violations"] == 0,
            "promotion_fail_closed": inv["promotion_fail_closed_without_association"],
            "cr2_low_rank_exact_agreement": cr2["exact_agreement"],
            "acat_extreme_tail_oracle": acat["pass"],
            "logo_sign_reversal_guard": logo["pass"],
            "hierarchical_selective_fdr_controlled": h_fdr["average_selected_family_fdr"]["mean"] <= 0.12,
            "paired_bootstrap_null_calibrated": wcb["empirical_type1_error"]["mean"] <= 0.12,
        },
    }

    bench_path = ROOT / "reproduce" / "benchmark_results_v6.json"
    bench_path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    art_dir = ROOT / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    ready_path = art_dir / "release_readiness.json"
    ready_path.write_text(json.dumps(readiness, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print(json.dumps(readiness, indent=2))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
