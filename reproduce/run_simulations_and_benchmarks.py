"""Reproducible v4.0.0 simulation & benchmark suite for Enter-BioInfo-Methods-A-v4.

All numbers reported in the manuscript are generated directly from this script with fixed seeds.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy import stats

from cgr_enter.geometry import cross_ancestry_jaccard_nulls
from cgr_enter.governance import dumps_strict
from cgr_enter.hierarchical import two_level_bb_select
from cgr_enter.meta import (
    acat_from_z,
    analytic_tissue_correlation,
    community_preserving_rewiring_null,
)
from cgr_enter.spatial import clipped_voronoi_weights, huber_voronoi_regression


def bench_m1_spatial_area_estimand_and_cr2() -> Dict[str, Any]:
    """Benchmark M1: Irregular-density spatial area estimand + CR2 Bell-McCaffrey coverage at G in {6, 12}."""
    rng = np.random.default_rng(20260401)
    results_by_g: Dict[str, Any] = {}

    # 1. Irregular density: dense region x in [0, 3] has slope 0.2; sparse region x in [3, 10] has slope 1.5
    n_reps_est = 60
    ols_slopes, vor_slopes = [], []
    for rep in range(n_reps_est):
        r = np.random.default_rng(1000 + rep)
        c_dense = np.column_stack([r.uniform(0.05, 2.95, 120), r.uniform(0.05, 9.95, 120)])
        c_sparse = np.column_stack([r.uniform(3.05, 9.95, 40), r.uniform(0.05, 9.95, 40)])
        coords = np.vstack([c_dense, c_sparse])
        n = coords.shape[0]
        sec = np.zeros(n, dtype=int)
        x = r.normal(0.0, 1.0, size=n)
        local_beta = np.where(coords[:, 0] < 3.0, 0.2, 1.5)
        y = local_beta * x + r.normal(0.0, 0.4, size=n)
        ols_b = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1))
        ols_slopes.append(ols_b)
        vw = clipped_voronoi_weights(coords, section_ids=sec, a_max_quantile=0.99)
        w = vw.weights
        xm = float(np.sum(w * x))
        ym = float(np.sum(w * y))
        vor_b = float(np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2))
        vor_slopes.append(vor_b)
    true_area_slope = 0.3 * 0.2 + 0.7 * 1.5  # 1.11

    # 2. Cluster-robust Type-I error at G in {6, 12} under null (true slope = 0) with cluster correlation
    for G in (6, 12):
        n_reps = 200
        naive_rej = 0
        cr2_bm_rej = 0
        wild_rej = 0
        dfs = []
        for rep in range(n_reps):
            r = np.random.default_rng(5000 + G * 1000 + rep)
            per_g = 12
            n = G * per_g
            clusters = np.repeat(np.arange(G), per_g)
            coords_g = r.uniform(0.0, 10.0, size=(n, 2))
            x_c = r.normal(0.0, 1.0, size=G)[clusters]
            x = x_c + r.normal(0.0, 0.5, size=n)
            y = r.normal(0.0, 1.0, size=G)[clusters] + r.normal(0.0, 0.5, size=n)
            _, _, _, p_ols, _ = stats.linregress(x, y)
            if p_ols < 0.05:
                naive_rej += 1
            fit = huber_voronoi_regression(
                coords=coords_g,
                X=x[:, None],
                y=y,
                cluster_ids=clusters,
                section_ids=clusters,
                use_voronoi_weights=False,
                n_wild_boot=99,
                seed=rep + 1,
            )
            dfs.append(float(fit["df_bm"][1]))
            if float(fit["p_hv"][1]) < 0.05:
                cr2_bm_rej += 1
            if float(fit["p_wild_boot_t"][1]) < 0.05:
                wild_rej += 1
        results_by_g[f"G={G}"] = {
            "n_reps": n_reps,
            "naive_ols_type1": round(naive_rej / n_reps, 4),
            "cr2_bm_type1": round(cr2_bm_rej / n_reps, 4),
            "wild_boot_type1": round(wild_rej / n_reps, 4),
            "median_df_bm": round(float(np.median(dfs)), 2),
        }

    # 3. 5,000-spot ordered Shapely Voronoi speed benchmark
    coords_5k = rng.uniform(0.0, 100.0, size=(5000, 2))
    t0 = time.perf_counter()
    vw5k = clipped_voronoi_weights(coords_5k, section_ids=np.zeros(5000, dtype=int))
    dt_5k = time.perf_counter() - t0

    return {
        "irregular_density_area_estimand": {
            "true_area_slope": round(true_area_slope, 4),
            "unweighted_ols_mean": round(float(np.mean(ols_slopes)), 4),
            "voronoi_weighted_mean": round(float(np.mean(vor_slopes)), 4),
            "n_reps": n_reps_est,
        },
        "cluster_null_type1": results_by_g,
        "voronoi_5000_spots_sec": round(dt_5k, 4),
        "voronoi_5000_kish_efficiency": round(float(vw5k.kish_efficiency), 4),
    }


def bench_m2_meta_acat_and_rewiring() -> Dict[str, Any]:
    """Benchmark M2: Analytic Sigma_g LD mismatch at alpha=0.05 & 1e-4, Frame-Stouffer, ACAT |z|=50, Besag-Clifford."""
    rng = np.random.default_rng(20260402)
    K, M = 6, 40
    idx = np.arange(M)
    R_true = 0.7 ** np.abs(idx[:, None] - idx[None, :])
    W = rng.normal(0.0, 1.0, size=(M, K)) + rng.normal(0.0, 1.5, size=(M, 1))
    w_map = {f'T{k}': W[:, k] for k in range(K)}
    Sigma_true = analytic_tissue_correlation(w_map, R_true)["sigma_g"]

    n_mc = 100_000
    L = np.linalg.cholesky(Sigma_true)
    Z = rng.standard_normal(size=(n_mc, K)) @ L.T
    z_indep = np.sum(Z, axis=1) / math.sqrt(K)
    p_indep = 2.0 * stats.norm.sf(np.abs(z_indep))
    denom_true = math.sqrt(float(np.sum(Sigma_true)))
    z_true = np.sum(Z, axis=1) / denom_true
    p_true = 2.0 * stats.norm.sf(np.abs(z_true))

    P = 2.0 * stats.norm.sf(np.abs(Z))
    P_clip = np.clip(P, 1e-15, 0.999)
    T_acat = np.mean(1.0 / np.tan(np.pi * P_clip), axis=1)
    p_acat = np.arctan2(1.0, T_acat) / np.pi
    p_acat = np.where(p_acat < 0.0, p_acat + 1.0, p_acat)

    fps_rows = {}
    z_crit = stats.norm.isf(0.025)
    for eps in (0.05, 0.15, 0.30):
        Sigma_hat = (1.0 - eps) * Sigma_true + eps * np.eye(K)
        op_diff = float(np.linalg.norm(Sigma_hat - Sigma_true, ord=2))
        denom_fps = math.sqrt(float(np.sum(Sigma_hat)) + K * op_diff)
        z_fps = np.sum(Z, axis=1) / denom_fps
        rej_fps = int(np.sum(np.abs(z_fps) > z_crit))
        fps_rows[f"eps={eps}"] = {
            "true_op_norm_diff": round(op_diff, 4),
            "fps_empirical_type1_alpha005": round(rej_fps / n_mc, 5),
        }

    acat_50 = acat_from_z([50.0, 2.0, -1.0])

    n_nodes = 500
    block_labels = np.repeat(np.arange(4), n_nodes // 4).tolist()
    edge_set = set()
    while len(edge_set) < 2000:
        u = int(rng.integers(0, n_nodes))
        v = int(rng.integers(0, n_nodes))
        if u != v:
            edge_set.add((min(u, v), max(u, v)))
    seed_set = set(range(25))
    t0 = time.perf_counter()
    community_preserving_rewiring_null(
        edges=sorted(edge_set),
        block_labels=block_labels,
        score_fn=lambda es: float(sum(1 for u, v in es if u in seed_set and v in seed_set)),
        n_draws=100,
        seed=7,
    )
    dt_rew = time.perf_counter() - t0

    return {
        "n_mc": n_mc,
        "naive_stouffer_type1_005": round(float(np.mean(p_indep < 0.05)), 5),
        "naive_stouffer_type1_1e4": round(float(np.mean(p_indep < 1e-4)), 6),
        "analytic_sigma_type1_005": round(float(np.mean(p_true < 0.05)), 5),
        "analytic_sigma_type1_1e4": round(float(np.mean(p_true < 1e-4)), 6),
        "acat_type1_005": round(float(np.mean(p_acat < 0.05)), 5),
        "acat_type1_1e4": round(float(np.mean(p_acat < 1e-4)), 6),
        "frame_perturbed_stouffer": fps_rows,
        "acat_z50_log10p": round(float(acat_50["log_p_meta"] / math.log(10.0)), 2),
        "besag_clifford_500n_2000e_100draws_sec": round(dt_rew, 4),
    }


def bench_m4_geometry_null_calibration() -> Dict[str, Any]:
    """Benchmark M4: Null A calibration across 80 replicates under calibrated signal_sd."""
    rng = np.random.default_rng(20260403)
    n_genes, n_snps = 30, 15
    W = rng.normal(0.0, 1.0, size=(n_genes, n_snps))
    ld_eur = np.eye(n_snps)
    ld_eas = np.eye(n_snps)
    n_reps = 60
    p_vals = []
    for rep in range(n_reps):
        z_eur = rng.normal(0.0, 1.5, size=n_genes)
        z_eas = rng.normal(0.0, 1.5, size=n_genes)
        res = cross_ancestry_jaccard_nulls(
            gene_weights=W,
            ld_by_ancestry={"EUR": ld_eur, "EAS": ld_eas},
            observed_z_by_ancestry={"EUR": z_eur, "EAS": z_eas},
            n_by_ancestry={"EUR": 50000.0, "EAS": 25000.0},
            k=8,
            n_sim=100,
            seed=rep + 1,
        )
        p_vals.append(float(res["p_evidence_of_sharing"]))
    return {
        "n_reps": n_reps,
        "null_a_type1_alpha005": round(float(np.mean(np.array(p_vals) < 0.05)), 4),
        "null_a_median_p": round(float(np.median(p_vals)), 4),
    }


def bench_m5_hierarchical_bb() -> Dict[str, Any]:
    """Benchmark M5: Per-target FDR & power under PRDS (Simes+BH) vs ARBITRARY (Bonferroni+BY)."""
    rng = np.random.default_rng(20260404)
    n_reps = 300
    n_fam = 20
    m_per_fam = 5
    out: Dict[str, Any] = {}
    for dep in ("PRDS", "ARBITRARY"):
        fdps = []
        powers = []
        for rep in range(n_reps):
            fams = {}
            true_targets = set()
            for f in range(n_fam):
                is_alt_fam = f < 4
                pvals = []
                for j in range(m_per_fam):
                    if is_alt_fam and j < 2:
                        z = rng.normal(4.2, 1.0)
                        true_targets.add((f"F{f}", j))
                    else:
                        z = rng.normal(0.0, 1.0)
                    pvals.append(float(2.0 * stats.norm.sf(abs(z))))
                fams[f"F{f}"] = pvals
            sel = two_level_bb_select(fams, q1=0.05, q2=0.05, dependence=dep)
            disc = set()
            for fname, idxs in sel["discoveries"].items():
                for idx in idxs:
                    disc.add((fname, idx))
            if len(disc) == 0:
                fdps.append(0.0)
            else:
                fdps.append(len(disc - true_targets) / len(disc))
            powers.append(len(disc & true_targets) / len(true_targets))
        out[dep] = {
            "n_reps": n_reps,
            "empirical_target_fdr": round(float(np.mean(fdps)), 4),
            "empirical_target_power": round(float(np.mean(powers)), 4),
        }
    return out


def main() -> None:
    report = {
        "version": "4.0.0",
        "m1_spatial": bench_m1_spatial_area_estimand_and_cr2(),
        "m2_meta_acat": bench_m2_meta_acat_and_rewiring(),
        "m4_geometry": bench_m4_geometry_null_calibration(),
        "m5_hierarchical": bench_m5_hierarchical_bb(),
    }
    out_path = Path(__file__).resolve().parent / "benchmark_results_v4.json"
    out_path.write_text(dumps_strict(report) + "\n", encoding="utf-8")
    print(dumps_strict(report))


if __name__ == "__main__":
    main()
