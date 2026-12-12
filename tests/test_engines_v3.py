"""Comprehensive v3.0.0 unit and P0 regression test suite (covers G1-G8, S1-S9, §1.3, §1.4, §7)."""

from __future__ import annotations

import json
import math
import tempfile
import time
import unittest
import warnings
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

import cgr_enter
from cgr_enter import (
    BAR_INCREMENT,
    DELTA_L1000,
    AuditFailure,
    ClinicalEvidenceRecord,
    Compartment,
    DomainCone,
    EvidentiaryStatus,
    GeneticTier,
    GovernanceLedger,
    LiftedValue,
    MissingReason,
    MolecularLayer,
    Polarity,
    PromotionStatus,
    Stage,
    TypedEffect,
    acat_combine,
    analytic_tissue_correlation,
    assert_legend_mapping_parity,
    check_h1_to_h2_promotion,
    check_probe_manifest,
    clipped_voronoi_weights,
    collapse_epicv2_probe_id,
    coloc_power_check,
    community_preserving_rewiring_null,
    compute_rvw_sensitivity,
    cross_ancestry_jaccard_nulls,
    dumps_strict,
    effective_num_tests_liji,
    estimate_sigma_op_bound,
    finite_depth_rbo,
    frame_perturbed_stouffer,
    harmonise_alleles,
    huber_l1000_reversal,
    huber_voronoi_regression,
    lifted_mean,
    lint_file,
    lint_python_source,
    merkle_sha256_directory,
    morans_i_residuals,
    normalized_kendall_distance,
    pool_typed_effects,
    rank1_effect_factorization_test,
    run_cutoff_sweep,
    sign_consistency_audit,
    two_level_bb_select,
    verify_ledger,
    wpm_locus_sensitivity_audit,
)
from cgr_enter.cli import main as cli_main
from cgr_enter.colab_compat import run_config_audit
from cgr_enter.experimental import (
    ExperimentalWarning,
    cat0_excess_contraction,
    glassy_ld_jamming_diagnostic,
    holevo_coloc_capacity_diagnostic,
)
from cgr_enter.live_checks import run_live_checks
from tests.fixtures.cgr_v2_fixtures import (
    make_equicorrelated_matrix,
    make_visium_hex_grid,
)


class TestGovernanceP0Regressions(unittest.TestCase):
    """Tests G1-G8: real parquet row counts, lockfile pinning & drift, nested Merkle, strict JSON."""

    def test_live_probe_check_uses_row_count(self) -> None:
        # G1: Must read real Parquet row count via metadata, not bool(st_size > 0)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pq_path = root / "probes.parquet"
            # Write a 5-row parquet -> must FAIL 450K check with observed=5 (not 1!)
            pq.write_table(pa.table({"cg": [f"cg{i:08d}" for i in range(5)]}), pq_path)
            ledger = GovernanceLedger("T", "3.0.0", root_dir=root)
            ledger.register_cache("p450", pq_path)
            res = run_live_checks(ledger, {"p450": {"live_check": "probe_manifest_450k", "platform": "450K"}})
            self.assertEqual(res[0]["status"], "FAIL")
            self.assertIn("observed=5", res[0]["detail"])
            self.assertEqual(ledger.entries["p450"]["n_rows"], 5)
            # Failed check must log a deviation with root-relative path (G7/G8)
            self.assertTrue(any(d["code"] == "LIVE_CHECK_FAILED" for d in ledger.deviations))
            self.assertNotIn(str(root), ledger.deviations[-1]["detail"])

    def test_pinned_drift_raises_audit_failure_and_verify_fails(self) -> None:
        # G2, G3, G4: pin -> verify passes -> corrupt file -> audit exits 2 & verify-ledger exits 1
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "00_Studies"
            out = Path(td) / "out"
            root.mkdir()
            data_f = root / "sample.tsv"
            data_f.write_text("gene\tz\nGRIN2A\t3.2\n", encoding="utf-8")
            cfg_path = Path(td) / "caches.yaml"
            cfg_path.write_text(
                yaml.safe_dump(
                    {
                        "study_id": "DRIFT_TEST",
                        "version": "3.0.0",
                        "root_anchor": "00_Studies",
                        "caches": {"sample": {"path": "sample.tsv", "expected_external": False}},
                    }
                ),
                encoding="utf-8",
            )
            lock_path = out / "cache_manifest.lock.json"
            self.assertEqual(cli_main(["pin", "--config", str(cfg_path), "--root", str(root), "--lock", str(lock_path)]), 0)
            self.assertEqual(
                cli_main(["check-drive", "--config", str(cfg_path), "--root", str(root), "--out", str(out), "--lock", str(lock_path)]),
                0,
            )
            self.assertEqual(
                cli_main(["verify-ledger", "--manifest", str(out / "cache_manifest.json"), "--lock", str(lock_path), "--root", str(root)]),
                0,
            )
            # Sidecar cache persisted (G6)
            self.assertTrue((out / ".cgr_hash_cache.json").is_file())

            # Corrupt pinned file -> strict check-drive exits 2 & verify-ledger exits 1
            data_f.write_text("gene\tz\nGRIN2A\t9.9\n", encoding="utf-8")
            with self.assertRaises(AuditFailure):
                run_config_audit(cfg_path, root, out, lock_path=lock_path, strict=True)
            self.assertEqual(
                cli_main(["check-drive", "--config", str(cfg_path), "--root", str(root), "--out", str(out), "--lock", str(lock_path)]),
                2,
            )
            self.assertEqual(
                cli_main(["verify-ledger", "--manifest", str(out / "cache_manifest.json"), "--lock", str(lock_path), "--root", str(root)]),
                1,
            )

    def test_nested_directory_merkle_uses_file_list(self) -> None:
        # G5: nested directory paths via explicit file_list
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "visium_root"
            (d / "secA").mkdir(parents=True)
            (d / "secA" / "counts.tsv").write_text("a\t1\n", encoding="utf-8")
            h1, nb, flist, _dropped = merkle_sha256_directory(d, ["secA/counts.tsv"])
            self.assertEqual(flist, ["secA/counts.tsv"])
            self.assertGreater(nb, 0)
            with self.assertRaises(ValueError):
                merkle_sha256_directory(d, [])

    def test_strict_json_handles_dataclasses_frozensets_numpy_and_forbids_inf(self) -> None:
        cone = DomainCone(Compartment.CNS_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.TWAS)
        s = dumps_strict({"cone": cone, "flag": np.bool_(True), "set": frozenset({"b", "a"})})
        parsed = json.loads(s)
        self.assertTrue(parsed["flag"])
        self.assertEqual(parsed["set"], ["a", "b"])
        with self.assertRaises(ValueError):
            dumps_strict({"bad": float("inf")})


class TestTypesLocksAndASTGuard(unittest.TestCase):
    """§1.4 & §7: LiftedValue __bool__/__float__/__eq__, immutable BAR_INCREMENT=0, extended AST guard."""

    def test_lifted_bool_raises_and_bar_increment_immutable(self) -> None:
        self.assertEqual(BAR_INCREMENT, 0)
        obs = LiftedValue.observed(2.5)
        miss = LiftedValue.missing(MissingReason.MISSING_INSTRUMENT)
        with self.assertRaises(TypeError):
            bool(obs)
        with self.assertRaises(TypeError):
            bool(miss)
        with self.assertRaises(TypeError):
            float(miss)
        self.assertEqual(float(obs), 2.5)
        self.assertTrue(obs == 2.5)
        self.assertFalse(miss == miss)

        with self.assertRaises(ValueError):
            EvidentiaryStatus(GeneticTier.H1_ASSOCIATION, PromotionStatus.FAILED, bar_increment=1)
        with self.assertRaises(ValueError):
            ClinicalEvidenceRecord("RCT", "x", "ref", bar_increment=1)

    def test_h1_to_h2_tri_state_cone_and_replication_policy(self) -> None:
        # Unknown cone -> UNDETERMINED
        unk = check_h1_to_h2_promotion(25.0, 0.2, 0.9, None, p_smr_fdr=0.01)
        self.assertEqual(unk.promotion_status, PromotionStatus.UNDETERMINED)
        self.assertIsNotNone(unk.rubric)

        # Invalid input still attaches rubric
        inv = check_h1_to_h2_promotion(float("inf"), 0.2, 0.9, True, p_smr_fdr=0.01)
        self.assertEqual(inv.promotion_status, PromotionStatus.INVALID_INPUT)
        self.assertIsNotNone(inv.rubric)

        # Per-gene replication policy enforces SLC38A3 FinnGen dependency
        pend = check_h1_to_h2_promotion(
            25.0, 0.2, 0.9, True, p_smr_fdr=0.01, gene="SLC38A3", replication_policy={"SLC38A3": "FinnGen_R12"}
        )
        self.assertEqual(pend.promotion_status, PromotionStatus.UNDETERMINED)

    def test_ast_guard_augassign_attribute_annassign_notebook_and_package_clean(self) -> None:
        bad_src = (
            "BAR_INCREMENT += 1\n"
            "BAR_INCREMENT: int = 2\n"
            "mod.BAR_INCREMENT = 3\n"
            "setattr(mod, 'BAR_INCREMENT', 4)\n"
            "x = df.replace(np.nan, 0)\n"
            "y = np.where(np.isnan(a), 0, a)\n"
            "a[np.isnan(a)] = 0\n"
            "msg = 'Promoted H1 -> H3'\n"
            "z = df.fillna(0)  # enter: allow-zero-fill reason=count_table\n"
        )
        codes = {v.code for v in lint_python_source(bad_src)}
        self.assertIn("BANNED_BAR_INCREMENT_MUTATION", codes)
        self.assertIn("BANNED_REPLACE_NAN_ZERO", codes)
        self.assertIn("BANNED_WHERE_NAN_ZERO", codes)
        self.assertIn("BANNED_NAN_SUBSCRIPT_ZERO", codes)
        self.assertIn("BANNED_UNTYPED_PROMOTION", codes)
        self.assertNotIn("BANNED_FILLNA_ZERO", codes)  # allowlist worked

        # Notebook support with %magic lines
        with tempfile.TemporaryDirectory() as td:
            nb = Path(td) / "test.ipynb"
            nb.write_text(
                json.dumps({"cells": [{"cell_type": "code", "source": ["%matplotlib inline\n", "x = df.fillna(0)\n"]}]}),
                encoding="utf-8",
            )
            nb_v = lint_file(nb)
            self.assertEqual(len(nb_v), 1)
            self.assertEqual(nb_v[0].code, "BANNED_FILLNA_ZERO")
            self.assertEqual(nb_v[0].cell_index, 0)

        # Entire cgr_enter package must pass extended AST guard cleanly
        pkg_dir = Path(__file__).resolve().parent.parent / "cgr_enter"
        for py_file in sorted(pkg_dir.glob("*.py")):
            self.assertEqual(lint_file(py_file), [], f"AST violation in {py_file.name}")


class TestStatisticalP0Regressions(unittest.TestCase):
    """Tests S1-S9, §1.3 bot_MISS guarantees, and experimental namespace quarantine."""

    def test_two_sections_same_coords_independent_weights(self) -> None:
        # S1: Two sections sharing identical (x, y) coordinates must tessellate independently
        sec = make_visium_hex_grid(6, 6, spacing=1.0)
        coords = np.vstack([sec, sec])
        sec_ids = ["S1"] * len(sec) + ["S2"] * len(sec)
        res = clipped_voronoi_weights(coords, section_ids=sec_ids)
        self.assertEqual(res.n_sections, 2)
        np.testing.assert_allclose(res.weights[: len(sec)], res.weights[len(sec) :], rtol=1e-10)
        self.assertEqual(len(res.weights), len(coords))

    def test_unclustered_regression_refuses_p_hv_and_cr2_works(self) -> None:
        rng = np.random.default_rng(1)
        coords = make_visium_hex_grid(8, 8)
        n = len(coords)
        x = rng.normal(size=(n, 1))
        y = 1.0 + 1.5 * x[:, 0] + rng.normal(scale=0.3, size=n)
        sec_ids = ["S1"] * n
        refused = huber_voronoi_regression(coords, x, y, section_ids=sec_ids, cluster_ids=None)
        self.assertTrue(refused["p_hv"][1].is_missing)
        self.assertIn(MissingReason.PSEUDOREPLICATION, refused["p_hv"][1].reasons)

        clusters = np.repeat(np.arange(8), 8)
        ok = huber_voronoi_regression(coords, x, y, section_ids=sec_ids, cluster_ids=clusters, n_wild_boot=199, seed=1)
        self.assertGreater(ok["df_bm"][1], 1.0)
        self.assertFalse(ok["p_hv"][1].is_missing)
        self.assertIsNotNone(ok["p_wild_boot_t"])
        self.assertFalse(ok["morans_i_p"].is_missing)

    def test_l1000_null_uses_true_signs_one_sided_and_nan_sign_excluded(self) -> None:
        # S2 & S3: all-positive disease signs, one NaN sign excluded rather than turning score into bot_MISS
        drug = {"G1": -2.0, "G2": -1.8, "G3": -2.2, "G4": -1.9, "G5": -2.1, "BAD": 5.0}
        disease = {"G1": 1.0, "G2": 1.0, "G3": 1.0, "G4": 1.0, "G5": 1.0, "BAD": float("nan")}
        bg = np.linspace(-1.5, 1.5, 300)
        res = huber_l1000_reversal(drug, disease, delta=DELTA_L1000, background_z=bg, n_perm=500, seed=3)
        self.assertEqual(res["n_obs"], 5)
        self.assertEqual(res["n_sign_missing"], 1)
        self.assertFalse(res["score_hv"].is_missing)
        self.assertLess(res["score_hv"].value, -1.5)
        self.assertLess(res["p_perm"].value, 0.01)

    def test_acat_p_equal_one_does_not_mask_signal(self) -> None:
        # S4: p=1.0 must NOT wipe out p=1e-10
        res = acat_combine([1e-10, 1.0])
        self.assertLess(res["p_meta"], 1e-8)
        self.assertEqual(res["n_capped_high"], 1)

    def test_stouffer_rel_err_matches_prop31_and_analytic_sigma_g(self) -> None:
        sigma = make_equicorrelated_matrix(4, 0.5)
        out = frame_perturbed_stouffer([3.0, 2.8, 3.1, 2.9], sigma, op_bound=0.10)
        expected_rel = math.sqrt(1.0 + out["eps_w"]) - 1.0
        self.assertAlmostEqual(out["rel_err_bound"], expected_rel, places=12)

        # Analytic gene-specific Sigma_g
        R = make_equicorrelated_matrix(5, 0.4)
        an = analytic_tissue_correlation({"T1": np.ones(5), "T2": np.array([1, 1, 1, 0, 0])}, R)
        self.assertEqual(an["sigma_g"].shape, (2, 2))
        self.assertAlmostEqual(an["sigma_g"][0, 0], 1.0)

    def test_wpm_zero_trace_and_lolo(self) -> None:
        zero_res = wpm_locus_sensitivity_audit(np.zeros((3, 3)))
        self.assertTrue(zero_res["eta_k"].is_missing)
        self.assertTrue(zero_res["gamma_op_hs"].is_missing)

        M = np.array([[5.0, 0.1, 0.0], [0.1, 0.3, 0.0], [0.0, 0.0, 0.2]])
        res = wpm_locus_sensitivity_audit(M, ["HLA", "G2", "G3"])
        self.assertAlmostEqual(res["stable_rank"].value, 1.0 / (res["gamma_op_hs"].value ** 2), places=10)
        self.assertEqual(res["lolo_top_locus"], "HLA")

    def test_rewiring_sparse_10k_nodes_fast(self) -> None:
        # S8: Sparse rewiring on 10,000 nodes must complete well under 60s
        rng = np.random.default_rng(42)
        n_nodes = 10_000
        labels = np.repeat(np.arange(10), n_nodes // 10)
        u = rng.integers(0, n_nodes, size=20_000)
        v = rng.integers(0, n_nodes, size=20_000)
        edges = [(int(a), int(b)) for a, b in zip(u, v) if a != b]
        t0 = time.perf_counter()
        res = community_preserving_rewiring_null(
            edges, labels, score_fn=lambda es: float(len(es)), n_draws=5, swaps_per_edge=0.2, seed=42
        )
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 60.0)
        self.assertGreater(res["swap_acceptance_rate"], 0.5)

    def test_cones_s5_s6_s7_alleles_strand_palindromes_and_cross_trait(self) -> None:
        cone = DomainCone(Compartment.CNS_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.EQTL)
        # S5: missing alleles on VARIANT_LEVEL raises
        with self.assertRaises(ValueError):
            TypedEffect("G", 0.2, 0.05, 1e-4, cone, trait="SCZ", ancestry="EUR", genome_build="GRCh38")

        # S6: Strand flip A/G vs T/C complemented cleanly
        e1 = TypedEffect("G", 0.3, 0.1, 1e-3, cone, variant_id="rs1", trait="SCZ", ancestry="EUR", genome_build="GRCh38", effect_allele="A", other_allele="G")
        e2 = TypedEffect("G", 0.25, 0.1, 1e-2, cone, variant_id="rs1", trait="SCZ", ancestry="EUR", genome_build="GRCh38", effect_allele="T", other_allele="C")
        harm, n_flip = harmonise_alleles([e1, e2])
        self.assertEqual(n_flip, 0)
        self.assertEqual(harm[1].effect_allele, "A")

        # S6: Same-orientation palindrome without EAF rejected!
        p1 = TypedEffect("G", 0.3, 0.1, 1e-3, cone, variant_id="rs1", trait="SCZ", ancestry="EUR", genome_build="GRCh38", effect_allele="A", other_allele="T")
        p2 = TypedEffect("G", 0.25, 0.1, 1e-2, cone, variant_id="rs1", trait="SCZ", ancestry="EUR", genome_build="GRCh38", effect_allele="A", other_allele="T")
        with self.assertRaises(ValueError):
            harmonise_alleles([p1, p2])

        # S7: Cross-trait pooling raises
        e_other = TypedEffect("G", 0.2, 0.1, 1e-2, cone, variant_id="rs1", trait="MDD", ancestry="EUR", genome_build="GRCh38", effect_allele="A", other_allele="G")
        with self.assertRaises(ValueError):
            pool_typed_effects([e1, e_other])

        # Advisory sign-consistency audit
        sc = sign_consistency_audit([0.8, 0.5, -0.4], [0.1, 0.1, 0.1], seed=1)
        self.assertTrue(sc["advisory_only"])
        self.assertEqual(sc["flag"], "SIGN_DISCORDANT_WITH_EXPECTED")

    def test_m4_two_null_jaccard_and_rank1_zero_matrix(self) -> None:
        # S9: Gene-level two-null cross-ancestry Jaccard
        rng = np.random.default_rng(9)
        W = rng.normal(size=(25, 40))
        R1 = make_equicorrelated_matrix(40, 0.3)
        R2 = make_equicorrelated_matrix(40, 0.25)
        # Observed strongly shared z-scores
        shared_z = rng.normal(size=25)
        res = cross_ancestry_jaccard_nulls(
            W, {"EUR": R1, "EAS": R2}, {"EUR": shared_z, "EAS": shared_z + rng.normal(scale=0.1, size=25)},
            n_by_ancestry={"EUR": 5000, "EAS": 5000}, k=5, n_sim=100, seed=9
        )
        self.assertLess(res["p_evidence_of_sharing"], 0.05)
        self.assertGreater(res["p_divergence_from_full_sharing"], 0.05)

        # Zero matrix -> bot_MISS (§1.3)
        z_res = rank1_effect_factorization_test(np.zeros((3, 3)))
        self.assertTrue(z_res["rank1_residual_ratio"].is_missing)

    def test_m5_dependence_validation_liji_coloc_and_experimental_quarantine(self) -> None:
        with self.assertRaises(ValueError):
            two_level_bb_select({"B1": [0.01, 0.5]}, dependence="TYPO")

        liji = effective_num_tests_liji(make_equicorrelated_matrix(10, 0.5))
        self.assertFalse(liji["m_eff"].is_missing)
        self.assertTrue(coloc_power_check(0.1, 0.82)["adequately_powered"])

        # Experimental diagnostics NOT in top-level __all__ and emit ExperimentalWarning
        self.assertNotIn("glassy_ld_jamming_diagnostic", cgr_enter.__all__)
        self.assertNotIn("holevo_coloc_capacity_diagnostic", cgr_enter.__all__)
        self.assertNotIn("cat0_excess_contraction", cgr_enter.__all__)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            glassy_ld_jamming_diagnostic(make_equicorrelated_matrix(5, 0.5))
            holevo_coloc_capacity_diagnostic(500, 25.0)
            cat0_excess_contraction(1.0, 1.0, 1.0, 0.5)
            self.assertEqual(len(w), 3)
            self.assertTrue(all(issubclass(x.category, ExperimentalWarning) for x in w))

    def test_m7_rbo_empty_epicv2_and_legend_order(self) -> None:
        self.assertTrue(finite_depth_rbo([], []).is_missing)
        self.assertEqual(collapse_epicv2_probe_id("cg00000029_TC21"), "cg00000029")
        sw = run_cutoff_sweep(lambda c: {"A": 0.9 - c, "B": 0.5, "C": 0.2}, 0.1, 0.05, 0.15)
        self.assertFalse(sw["cutoff_sensitive"])
        bad_order = assert_legend_mapping_parity({"B": ("b", "s"), "A": ("r", "o")}, {"A": ("r", "o"), "B": ("b", "s")})
        self.assertFalse(bad_order["passed"])


if __name__ == "__main__":
    unittest.main()
