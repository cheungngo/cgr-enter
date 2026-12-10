#!/usr/bin/env python3
"""Reproducible Monte Carlo calibration study and runtime benchmark for Enter Engine v2.0.0.

Generates real, seed-pinned simulation tables embedded directly in Enter-BioInfo-Methods-A-v2.tex.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

from cgr_enter import (
    Compartment,
    DomainCone,
    MolecularLayer,
    Polarity,
    Stage,
    TypedEffect,
    acat_combine,
    bh_reject_mask,
    clipped_voronoi_weights,
    community_preserving_rewiring_null,
    compute_rvw_sensitivity,
    dumps_strict,
    estimate_sigma_op_bound,
    frame_perturbed_stouffer,
    huber_l1000_reversal,
    huber_voronoi_regression,
    pool_typed_effects,
    shared_prior_jaccard_null,
    two_level_bb_select,
)
from tests.fixtures.cgr_v2_fixtures import (
    make_block_sbm,
    make_equicorrelated_matrix,
    make_visium_hex_grid,
)


def bench_m1_spatial(n_reps: int = 120, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    coords = make_visium_hex_grid(12, 12, spacing=1.0)
    n = len(coords)
    clusters = np.repeat(np.arange(12), 12)
    vw = clipped_voronoi_weights(coords)
    cv_w = float(np.std(vw.weights) / np.mean(vw.weights))

    true_beta = 1.0
    err_ols, err_hv = [], []
    cov_hv = 0
    for _ in range(n_reps):
        x = rng.normal(size=(n, 1))
        y = 0.2 + true_beta * x[:, 0] + rng.normal(scale=0.5, size=n)
        idx = rng.choice(n, size=max(1, int(0.05 * n)), replace=False)
        y[idx] += rng.choice([-1.0, 1.0], size=len(idx)) * 12.0

        b_ols = float(np.polyfit(x[:, 0], y, 1)[0])
        out = huber_voronoi_regression(coords, x, y, cluster_ids=clusters)
        b_hv = float(out["theta_hv"][1])
        se_hv = float(out["se_hv"][1])
        err_ols.append(b_ols - true_beta)
        err_hv.append(b_hv - true_beta)
        if abs(b_hv - true_beta) <= 1.96 * se_hv:
            cov_hv += 1

    return {
        "n_spots": n,
        "n_reps": n_reps,
        "voronoi_cv": round(cv_w, 4),
        "kish_efficiency": round(vw.kish_efficiency, 4),
        "ols_rmse": round(float(np.sqrt(np.mean(np.square(err_ols)))), 4),
        "huber_voronoi_rmse": round(float(np.sqrt(np.mean(np.square(err_hv)))), 4),
        "huber_cluster_ci95_coverage": round(cov_hv / n_reps, 4),
    }


def bench_m2_stouffer_and_acat(n_reps: int = 1000, k: int = 8, seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    rows = []
    for rho in (0.0, 0.5, 0.9):
        sigma = make_equicorrelated_matrix(k, rho)
        L = np.linalg.cholesky(sigma)
        Z_null = rng.normal(size=(1000, k)) @ L.T
        sigma_hat, op_bound = estimate_sigma_op_bound(Z_null, n_boot=200, seed=seed)

        rej_naive = 0
        rej_corr = 0
        rej_weyl_cons = 0
        Z_test = rng.normal(size=(n_reps, k)) @ L.T
        for i in range(n_reps):
            z = Z_test[i]
            z_naive = float(np.sum(z) / math.sqrt(k))
            p_naive = float(2.0 * norm.sf(abs(z_naive)))
            if p_naive < 0.05:
                rej_naive += 1
            out = frame_perturbed_stouffer(z, sigma_hat, op_bound, eps_max=0.35)
            if out["p_meta"] < 0.05:
                rej_corr += 1
            if "p_sensitivity_interval" in out:
                if out["p_sensitivity_interval"][1] < 0.05:
                    rej_weyl_cons += 1
            else:
                if out["p_meta"] < 0.05:
                    rej_weyl_cons += 1

        rows.append(
            {
                "rho": rho,
                "op_bound": round(op_bound, 4),
                "naive_type1": round(rej_naive / n_reps, 4),
                "sigma_hat_type1": round(rej_corr / n_reps, 4),
                "weyl_upper_type1": round(rej_weyl_cons / n_reps, 4),
            }
        )

    acat_tails = {}
    for p_ext in (1e-10, 1e-20, 1e-50):
        res = acat_combine([p_ext, 0.5, 0.5])
        acat_tails[f"{p_ext:.0e}"] = float(res["p_meta"])

    return {"stouffer_calibration": rows, "acat_extreme_tails": acat_tails}


def bench_m5_bb2014(
    n_reps: int = 200, n_blocks: int = 50, m_per_block: int = 20, seed: int = 2026
) -> dict:
    rng = np.random.default_rng(seed)
    fdp_bb, power_bb = [], []
    fdp_flat, power_flat = [], []

    n_active_blocks = 10
    n_sig_per_active = 4
    total_true = n_active_blocks * n_sig_per_active

    for _ in range(n_reps):
        p_dict = {}
        flat_p = []
        flat_truth = []
        for b in range(n_blocks):
            if b < n_active_blocks:
                z_sig = rng.normal(loc=3.8, scale=1.0, size=n_sig_per_active)
                z_null = rng.normal(loc=0.0, scale=1.0, size=m_per_block - n_sig_per_active)
                z_all = np.concatenate([z_sig, z_null])
                truth = np.array(
                    [True] * n_sig_per_active + [False] * (m_per_block - n_sig_per_active)
                )
            else:
                z_all = rng.normal(loc=0.0, scale=1.0, size=m_per_block)
                truth = np.zeros(m_per_block, dtype=bool)
            pvals = 2.0 * norm.sf(np.abs(z_all))
            p_dict[f"B{b:02d}"] = pvals
            flat_p.append(pvals)
            flat_truth.append(truth)

        res = two_level_bb_select(p_dict, q1=0.05, q2=0.05, dependence="PRDS")
        false_disc = 0
        true_disc = 0
        for b_name, idxs in res["discoveries"].items():
            b_idx = int(b_name[1:])
            for idx in idxs:
                if b_idx < n_active_blocks and idx < n_sig_per_active:
                    true_disc += 1
                else:
                    false_disc += 1
        tot_disc = true_disc + false_disc
        fdp_bb.append(false_disc / tot_disc if tot_disc > 0 else 0.0)
        power_bb.append(true_disc / total_true)

        all_p = np.concatenate(flat_p)
        all_t = np.concatenate(flat_truth)
        mask = bh_reject_mask(all_p, 0.05)
        td_f = int(np.sum(mask & all_t))
        fd_f = int(np.sum(mask & ~all_t))
        fdp_flat.append(fd_f / (td_f + fd_f) if (td_f + fd_f) > 0 else 0.0)
        power_flat.append(td_f / total_true)

    return {
        "n_reps": n_reps,
        "n_blocks": n_blocks,
        "m_per_block": m_per_block,
        "bb2014_avg_fdp": round(float(np.mean(fdp_bb)), 4),
        "bb2014_power": round(float(np.mean(power_bb)), 4),
        "flat_bh_avg_fdp": round(float(np.mean(fdp_flat)), 4),
        "flat_bh_power": round(float(np.mean(power_flat)), 4),
    }


def bench_m4_shared_prior(seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=100)
    ld_eur = make_equicorrelated_matrix(100, 0.35)
    ld_eas = make_equicorrelated_matrix(100, 0.30)
    res = shared_prior_jaccard_null(
        w, {"EUR": ld_eur, "EAS": ld_eas}, observed_top_k_jaccard=0.45, k=10, n_sim=400, seed=seed
    )
    return {
        "k": 10,
        "n_genes": 100,
        "null_mean_jaccard": round(res["null_mean_jaccard"], 4),
        "null_sd_jaccard": round(res["null_sd_jaccard"], 4),
        "observed_jaccard": 0.45,
        "p_beyond_shared_prior": round(res["p_beyond_shared_prior"], 4),
    }


def bench_runtimes(seed: int = 2026) -> dict:
    rng = np.random.default_rng(seed)
    timings = {}

    t0 = time.perf_counter()
    coords = make_visium_hex_grid(20, 20)
    x = rng.normal(size=(400, 2))
    y = rng.normal(size=400)
    huber_voronoi_regression(coords, x, y, cluster_ids=np.repeat(np.arange(20), 20))
    timings["M1_huber_voronoi_400spots_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    drug = {f"G{i}": float(rng.normal()) for i in range(120)}
    dis = {f"G{i}": 1.0 if i % 2 == 0 else -1.0 for i in range(120)}
    huber_l1000_reversal(drug, dis, n_perm=1000, seed=seed)
    timings["M1_l1000_120genes_1000perm_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    Z_null = rng.normal(size=(500, 8))
    sh, ob = estimate_sigma_op_bound(Z_null, n_boot=200, seed=seed)
    frame_perturbed_stouffer(rng.normal(size=8), sh, ob)
    timings["M2_stouffer_weyl_8x500_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    adj, labels = make_block_sbm((20, 20, 20), seed=seed)
    community_preserving_rewiring_null(
        adj, labels, lambda A: float(np.sum(A[:20, :20])), n_draws=200, swaps_per_edge=3, seed=seed
    )
    timings["M2_community_rewire_60nodes_200draws_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    cone = DomainCone(
        Compartment.CNS_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.TWAS
    )
    effs = [TypedEffect("GRIN2A", float(rng.normal(0.2, 0.05)), 0.08, 0.01, cone) for _ in range(10)]
    pool_typed_effects(effs)
    timings["M3_typed_pool_10effects_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    p_blocks = {f"B{i}": rng.uniform(0, 1, size=25) for i in range(50)}
    two_level_bb_select(p_blocks)
    timings["M5_bb2014_50x25_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    t0 = time.perf_counter()
    s0 = {f"G{i}": float(rng.uniform(0, 1)) for i in range(200)}
    s1 = {k: v + float(rng.normal(0, 0.02)) for k, v in s0.items()}
    s2 = {k: v + float(rng.normal(0, 0.02)) for k, v in s0.items()}
    compute_rvw_sensitivity(s0, s1, s2)
    timings["M7_rvw_200genes_ms"] = round((time.perf_counter() - t0) * 1000, 2)

    return timings


def main() -> None:
    results = {
        "m1_spatial": bench_m1_spatial(),
        "m2_meta": bench_m2_stouffer_and_acat(),
        "m4_shared_prior": bench_m4_shared_prior(),
        "m5_bb2014": bench_m5_bb2014(),
        "runtimes": bench_runtimes(),
    }
    out_path = Path(__file__).resolve().parent / "simulation_results.json"
    out_path.write_text(dumps_strict(results) + "\n", encoding="utf-8")
    print(dumps_strict(results))


if __name__ == "__main__":
    main()
