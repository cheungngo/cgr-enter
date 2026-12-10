"""Comprehensive unit, regression (C1-C8, P0), and governance tests for cgr_enter v2.0.0."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cgr_enter import (
    BAR_INCREMENT,
    DELTA_L1000,
    ClinicalEvidenceRecord,
    Compartment,
    DomainCone,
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
    assert_legend_mapping_parity,
    bh_reject_mask,
    cascade_holonomy_audit,
    cat0_excess_contraction,
    check_h1_to_h2_promotion,
    check_probe_manifest,
    clipped_voronoi_weights,
    community_preserving_rewiring_null,
    compute_rvw_sensitivity,
    dumps_strict,
    estimate_sigma_op_bound,
    frame_perturbed_stouffer,
    glassy_ld_jamming_diagnostic,
    harmonise_alleles,
    holevo_coloc_capacity_diagnostic,
    huber_l1000_reversal,
    huber_voronoi_regression,
    lifted_mean,
    lint_file,
    lint_python_source,
    morans_i_residuals,
    normalized_kendall_distance,
    pool_typed_effects,
    rank_biased_overlap,
    segre_rank1_product_test,
    shared_prior_jaccard_null,
    simes_p,
    two_level_bb_select,
    verify_ledger,
    wpm_locus_sensitivity_audit,
)
from tests.fixtures.cgr_v2_fixtures import (
    make_block_sbm,
    make_equicorrelated_matrix,
    make_visium_hex_grid,
)


class TestStandingLocksAndLiftedAlgebra(unittest.TestCase):
    """M6: Standing lock BAR_INCREMENT==0, reason-preserving LiftedValue, fail-closed H1->H2."""

    def test_standing_lock_zero(self) -> None:
        self.assertEqual(BAR_INCREMENT, 0)

    def test_lifted_value_arithmetic_and_ordering_refusal(self) -> None:
        a = LiftedValue.observed(3.0)
        b = LiftedValue.missing(MissingReason.MISSING_INSTRUMENT)
        c = a + b
        self.assertTrue(c.is_missing)
        self.assertIn(MissingReason.MISSING_INSTRUMENT, c.reasons)
        div_zero = a / LiftedValue.observed(0.0)
        self.assertTrue(div_zero.is_missing)
        with self.assertRaises(TypeError):
            _ = b < a
        with self.assertRaises(TypeError):
            _ = a > b

    def test_lifted_mean_coverage_gate(self) -> None:
        res = lifted_mean([1.0, 2.0, None, float("nan")], min_coverage=0.75)
        self.assertTrue(res.mean.is_missing)
        self.assertAlmostEqual(res.coverage, 0.5)
        res_ok = lifted_mean([1.0, 2.0, 3.0, None], min_coverage=0.75)
        self.assertFalse(res_ok.mean.is_missing)
        self.assertAlmostEqual(res_ok.mean.value, 2.0)

    def test_h1_to_h2_fail_closed(self) -> None:
        bad_inf = check_h1_to_h2_promotion(float("inf"), 0.5, 0.9, True, p_smr_fdr=0.01)
        self.assertEqual(bad_inf.promotion_status, PromotionStatus.INVALID_INPUT)
        self.assertEqual(bad_inf.genetic_tier, GeneticTier.H1_ASSOCIATION)

        no_fdr = check_h1_to_h2_promotion(25.0, 0.2, 0.92, True, p_smr_fdr=0.12)
        self.assertEqual(no_fdr.promotion_status, PromotionStatus.FAILED)

        clin = ClinicalEvidenceRecord(
            source_type="RCT", summary="Null clinical arm", provenance_ref="NCT00000000"
        )
        ok = check_h1_to_h2_promotion(
            25.0, 0.2, 0.92, True, p_smr_fdr=0.01, clinical_evidence=clin
        )
        self.assertEqual(ok.promotion_status, PromotionStatus.PASSED)
        self.assertEqual(ok.genetic_tier, GeneticTier.H2_CRITERIA_MET)
        self.assertEqual(ok.bar_increment, 0)
        self.assertIsNotNone(ok.clinical_evidence)

    def test_ast_guard_catches_fillna_and_passes_package(self) -> None:
        bad_code = "import pandas as pd\ndf = pd.DataFrame({'a': [1, None]})\nx = df.fillna(0)\n"
        viols = lint_python_source(bad_code)
        self.assertTrue(any(v.code == "BANNED_FILLNA_ZERO" for v in viols))
        pkg_dir = Path(__file__).resolve().parent.parent / "cgr_enter"
        for py_file in sorted(pkg_dir.glob("*.py")):
            self.assertEqual(lint_file(py_file), [], f"AST violation in {py_file.name}")


class TestMethod1SpatialAndL1000(unittest.TestCase):
    """M1: Tissue-clipped Voronoi (C1), Huber IRLS + clustered sandwich, L1000 alignment (C2/C3)."""

    def test_c1_tissue_clipped_voronoi_uniform_hex_grid(self) -> None:
        coords = make_visium_hex_grid(10, 10, spacing=1.0)
        res = clipped_voronoi_weights(coords)
        self.assertEqual(len(res.weights), len(coords))
        self.assertAlmostEqual(float(np.sum(res.weights)), 1.0, places=10)
        self.assertGreater(res.kish_efficiency, 0.92)
        cv = float(np.std(res.weights) / np.mean(res.weights))
        self.assertLess(cv, 0.30)

    def test_huber_voronoi_outlier_resistance_and_cluster_se(self) -> None:
        rng = np.random.default_rng(7)
        coords = make_visium_hex_grid(10, 10, spacing=1.0)
        n = len(coords)
        x = rng.normal(size=(n, 1))
        y = 0.5 + 1.5 * x[:, 0] + rng.normal(scale=0.3, size=n)
        y[:5] += 25.0
        clusters = np.repeat(np.arange(10), 10)
        out = huber_voronoi_regression(coords, x, y, cluster_ids=clusters)
        slope_hv = float(out["theta_hv"][1])
        slope_ols = float(np.polyfit(x[:, 0], y, 1)[0])
        self.assertLess(abs(slope_hv - 1.5), abs(slope_ols - 1.5))
        self.assertGreater(float(out["se_hv"][1]), 0.0)
        self.assertIn("p_hv", out)
        self.assertTrue(np.isfinite(out["morans_i_resid"]))
        resid = y - (out["theta_hv"][0] + out["theta_hv"][1] * x[:, 0])
        self.assertTrue(np.isfinite(morans_i_residuals(coords, resid, k_neighbors=6)))

    def test_c2_c3_l1000_gene_alignment_and_fixed_delta(self) -> None:
        self.assertEqual(DELTA_L1000, 2.0)
        drug = {"GRIN2A": -3.1, "HOMER1": -2.4, "SHANK3": -2.0, "DLG4": -1.8, "EXTRA": 5.0}
        disease = {"DLG4": 1.0, "SHANK3": 1.0, "HOMER1": 1.0, "GRIN2A": 1.0, "MISSING": 1.0}
        res_no_bg = huber_l1000_reversal(drug, disease, delta=DELTA_L1000, n_perm=500, seed=11)
        self.assertTrue(res_no_bg["p_perm"].is_missing)
        bg = np.linspace(-2.5, 2.5, 200)
        res = huber_l1000_reversal(drug, disease, delta=DELTA_L1000, background_z=bg, n_perm=500, seed=11)
        self.assertEqual(res["n_obs"], 4)
        self.assertLess(res["score_hv"].value, -1.5)
        self.assertTrue(0.0 < res["p_perm"].value <= 1.0)
        self.assertEqual(res["delta"], DELTA_L1000)


class TestMethod2SpectralAndMeta(unittest.TestCase):
    """M2: Directional Weyl bound (C4/C5), extreme-tail ACAT, GRH-v9 audit, community rewiring."""

    def test_c4_c5_weyl_stouffer_sensitivity_and_op_bound(self) -> None:
        rng = np.random.default_rng(123)
        sigma_true = make_equicorrelated_matrix(6, 0.5)
        L = np.linalg.cholesky(sigma_true)
        Z_null = rng.normal(size=(800, 6)) @ L.T
        sigma_hat, op_bound = estimate_sigma_op_bound(Z_null, n_boot=200, seed=123)
        self.assertGreater(op_bound, 0.0)
        self.assertLess(op_bound, 0.5)

        out = frame_perturbed_stouffer([3.2, 2.8, 3.0, 2.5, 2.9, 3.1], sigma_hat, op_bound)
        self.assertEqual(out["method"], "CORRELATED_STOUFFER")
        p_lo, p_hi = out["p_sensitivity_interval"]
        self.assertLessEqual(p_lo, out["p_meta"])
        self.assertLessEqual(out["p_meta"], p_hi)
        self.assertGreater(out["eps_w"], 0.0)

    def test_acat_extreme_tail_no_floor_clamping(self) -> None:
        res = acat_combine([1e-30, 1e-25, 0.4])
        self.assertLess(res["p_meta"], 1e-20)
        self.assertFalse(res["directional"])

    def test_wpm_grh_v9_hs_op_gap_and_community_rewiring(self) -> None:
        M = np.array([[4.0, 0.1, 0.0], [0.1, 0.3, 0.1], [0.0, 0.1, 0.2]])
        audit = wpm_locus_sensitivity_audit(M, gene_names=["HLA-A", "G2", "G3"])
        self.assertGreater(audit["gamma_hs_op"], 0.0)
        self.assertTrue(audit["dominant_locus_flag"])
        top_genes = [g for g, _ in audit["top_loadings"]]
        self.assertIn("HLA-A", top_genes)

        adj, labels = make_block_sbm((12, 12), p_in=0.6, p_out=0.05, seed=9)
        res = community_preserving_rewiring_null(
            adj,
            labels,
            score_fn=lambda A: float(np.sum(A[:12, :12])),
            n_draws=200,
            swaps_per_edge=3,
            seed=9,
        )
        self.assertAlmostEqual(res["obs_score"], float(np.sum(adj[:12, :12])))
        self.assertGreater(res["p_empirical"], 0.5)
        self.assertEqual(res["n_draws"], 200)


class TestMethod3TypedConesAndHolonomy(unittest.TestCase):
    """M3: Ontology enums, allele harmonization, 2*min cancellation, DL RE, holonomy."""

    def test_allele_harmonisation_and_compatible_pooling(self) -> None:
        cone = DomainCone(
            Compartment.CNS_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.TWAS
        )
        e1 = TypedEffect("GRIN2A", 0.40, 0.10, 6e-5, cone, effect_allele="A", other_allele="G")
        e2 = TypedEffect("GRIN2A", -0.35, 0.10, 5e-4, cone, effect_allele="G", other_allele="A")
        harm, n_flip = harmonise_alleles([e1, e2])
        self.assertEqual(n_flip, 1)
        self.assertAlmostEqual(harm[1].beta, 0.35)
        res = pool_typed_effects([e1, e2])
        self.assertTrue(res.cone_compatible)
        self.assertEqual(res.n_alleles_flipped, 1)
        self.assertAlmostEqual(res.pooled_beta.value, 0.375, places=6)
        self.assertEqual(res.sign_cancellation_shortfall, 0.0)

    def test_incompatible_cone_refusal_and_cancellation_shortfall(self) -> None:
        c1 = DomainCone(
            Compartment.CNS_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.TWAS
        )
        c2 = DomainCone(
            Compartment.PERIPHERAL_BLOOD, Stage.FETAL, Polarity.DISEASE_LIABILITY, MolecularLayer.TWAS
        )
        e1 = TypedEffect("HOMER1", 0.50, 0.10, 1e-6, c1)
        e2 = TypedEffect("HOMER1", -0.30, 0.10, 2e-3, c2)
        res = pool_typed_effects([e1, e2])
        self.assertFalse(res.cone_compatible)
        self.assertTrue(res.pooled_beta.is_missing)
        # Mean cancellation shortfall = (sum |b_i| - |sum b_i|) / 2 = (0.80 - 0.20) / 2 = 0.30
        self.assertAlmostEqual(res.sign_cancellation_shortfall, 0.30, places=6)

    def test_cascade_holonomy_audit(self) -> None:
        out = cascade_holonomy_audit([0.8, 0.5, -0.4])
        self.assertEqual(out["holonomy_sign"], -1)
        self.assertTrue(out["quarantined"])


class TestMethod4GeometryAndNulls(unittest.TestCase):
    """M4: Primary shared-prior Jaccard null, Segre rank-1 test, descriptive CAT(0) guard."""

    def test_shared_prior_jaccard_and_segre(self) -> None:
        rng = np.random.default_rng(5)
        w = rng.normal(size=30)
        ld_eur = make_equicorrelated_matrix(30, 0.4)
        ld_eas = make_equicorrelated_matrix(30, 0.35)
        res = shared_prior_jaccard_null(
            w, {"EUR": ld_eur, "EAS": ld_eas}, observed_top_k_jaccard=0.45, k=5, n_sim=100, seed=5
        )
        self.assertIn("p_beyond_shared_prior", res)
        self.assertTrue(0.0 < res["p_beyond_shared_prior"] <= 1.0)

        u = np.array([1.0, 2.0, 3.0])
        v = np.array([0.5, -1.0, 1.5])
        rank1 = segre_rank1_product_test(np.outer(u, v))
        self.assertLess(rank1["rho_segre"], 1e-12)

    def test_cat0_invalid_geometry_raises(self) -> None:
        with self.assertRaises(ValueError):
            cat0_excess_contraction(1.0, 1.0, 1.0, 2.0)
        ok = cat0_excess_contraction(1.0, 1.0, 1.0, 0.5)
        self.assertGreaterEqual(ok["kappa_anc"], 0.0)


class TestMethod5TwoLevelBB2014AndDiagnostics(unittest.TestCase):
    """M5: Benjamini-Bogomolov (2014) exact selection (C6), glassy LD, Holevo capacity."""

    def test_c6_bb2014_selection_and_screened_out_distinction(self) -> None:
        pvals = {
            "B_sig": [1e-5, 2e-4, 0.4, 0.8],
            "B_null1": [0.3, 0.5, 0.7, 0.9],
            "B_null2": [0.25, 0.6, 0.8, 0.95],
            "B_not_tested": None,
        }
        screen_p = {"B_sig": 4e-5, "B_null1": 0.6, "B_null2": 0.7, "B_not_tested": 1e-4}
        res = two_level_bb_select(
            pvals, q1=0.05, q2=0.05, dependence="PRDS", block_screen_pvals=screen_p
        )
        self.assertEqual(res["n_selected"], 2)
        self.assertEqual(res["block_status"]["B_sig"], "DISCOVERED")
        self.assertEqual(res["block_status"]["B_null1"], "SCREENED_OUT")
        self.assertEqual(res["block_status"]["B_not_tested"], "SELECTED_NOT_TESTED")
        self.assertEqual(len(res["discoveries"]["B_sig"]), 2)
        self.assertAlmostEqual(simes_p([0.01, 0.5]), 0.02)
        self.assertEqual(int(np.sum(bh_reject_mask([0.001, 0.02, 0.5], 0.05))), 2)

    def test_exploratory_ld_jamming_and_holevo_capacity(self) -> None:
        ld = make_equicorrelated_matrix(20, 0.7)
        jam = glassy_ld_jamming_diagnostic(ld)
        self.assertIn("beta_ld", jam)
        self.assertTrue(jam["jammed"])
        hol = holevo_coloc_capacity_diagnostic(n_eqtl=500, f_stat=25.0)
        self.assertGreater(hol["capacity_bits"], 0.0)


class TestMethod7CutoffsAndProbes(unittest.TestCase):
    """M7: RVW sensitivity (Jaccard, RBO, Kendall ties->missing), probe manifest, legend parity."""

    def test_rvw_sensitivity_and_kendall_ties(self) -> None:
        nom = {"A": 0.9, "B": 0.8, "C": 0.5, "D": 0.2}
        low = {"A": 0.85, "B": 0.78, "C": 0.52, "D": 0.18}
        high = {"A": 0.92, "B": 0.81, "C": 0.48, "D": 0.22}
        res = compute_rvw_sensitivity(nom, low, high)
        self.assertGreaterEqual(res["min_rbo"], 0.8)
        self.assertFalse(res["cutoff_sensitive"])

        tied = normalized_kendall_distance([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
        self.assertTrue(tied.is_missing)
        self.assertGreater(rank_biased_overlap(["A", "B", "C"], ["A", "B", "D"]), 0.7)

    def test_probe_manifest_and_legend_parity(self) -> None:
        ok = check_probe_manifest(n_probes=445000, platform="450K")
        self.assertTrue(ok["passed"])
        self.assertEqual(ok["status"], "PROBE_COUNT_PASS")
        bad = check_probe_manifest(n_probes=200000, platform="450K")
        self.assertFalse(bad["passed"])

        parity = assert_legend_mapping_parity({"A": ("red", "o")}, {"A": ("red", "o")})
        self.assertTrue(parity["passed"])


class TestMethod8GovernanceAndStrictJSON(unittest.TestCase):
    """M8: Strict JSON (no NaN), timestamp-free manifest, Merkle hash, verify_ledger."""

    def test_strict_json_forbids_nan_and_serializes_lifted(self) -> None:
        with self.assertRaises(ValueError):
            dumps_strict({"bad": float("nan")})
        s = dumps_strict({"val": LiftedValue.missing(MissingReason.MISSING_INSTRUMENT)})
        parsed = json.loads(s)
        self.assertIsNone(parsed["val"]["value"])
        self.assertIn("MISSING_INSTRUMENT", parsed["val"]["reasons"])

    def test_governance_ledger_merkle_and_verify(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data_file = root / "sample.tsv"
            data_file.write_text("gene\tz\nGRIN2A\t3.5\n", encoding="utf-8")

            ledger = GovernanceLedger(study_id="TEST_STUDY", version="2.0.0", root_dir=root)
            ledger.register_cache("sample", data_file)
            ledger.register_cache("missing_file", root / "absent.parquet", expected_external=True)
            ledger.log_deviation("DEV-01", "Missing optional parquet", bit_gap=0.0)
            manifest_path, run_log_path, dev_path = ledger.write_artifacts(root)

            self.assertTrue(manifest_path.exists())
            self.assertTrue(run_log_path.exists())
            self.assertTrue(dev_path.exists())

            manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest_data["bar_increment"], 0)
            self.assertNotIn("timestamp", manifest_data)
            caches_by_name = {c["name"]: c for c in manifest_data["caches"]}
            self.assertIsNone(caches_by_name["missing_file"]["bytes"])

            ver = verify_ledger(manifest_path, root_dir=root)
            self.assertTrue(ver["passed"])
            self.assertEqual(ver["verified_count"], 1)


if __name__ == "__main__":
    unittest.main()
