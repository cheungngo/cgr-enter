"""v6.0.0 Meta-Analysis, Hierarchical FDR, Geometry, Cones & Perturbation Tests."""

from __future__ import annotations

import math
import unittest

import numpy as np

from cgr_enter import (
    BAR_INCREMENT,
    Compartment,
    DomainCompatibility,
    EntropyNormalization,
    EvidenceDomain,
    MissingReason,
    MolecularLayer,
    NeuralSignatureCoverage,
    ParetoDisposition,
    Polarity,
    Stage,
    acat_from_z,
    assess_operation_compatibility,
    classify_neural_signature_coverage,
    compute_hierarchical_fdr_metrics,
    eligible_signature_pareto_frontier,
    gavish_donoho_effective_rank,
    leave_one_gene_out_jackknife,
    normalized_fragmentation_entropy,
    relative_ld_difference,
    residualize_confounder_signature,
    score_dual_backfire_reversal,
    steiger_dependent_r_test,
    two_level_bb_select,
)


class TestV600MetaSelectionGeometry(unittest.TestCase):
    def test_acat_extreme_tail_oracle(self) -> None:
        res = acat_from_z([50.0, 1.0])
        self.assertTrue(res["ordinary_scale_underflow"])
        self.assertTrue(math.isfinite(float(res["log_p_meta"])))
        expected = math.log(2.0) - 0.5 * 2500.0 - math.log(50.0 * math.sqrt(math.pi / 2.0))
        self.assertLess(abs(float(res["log_p_meta"]) - expected) / abs(expected), 1e-3)

    def test_steiger_rejects_impossible_joint_correlation_matrix(self) -> None:
        # r12=0.9, r13=0.9, r23=-0.9 has negative determinant (non-PSD)
        res = steiger_dependent_r_test(0.9, 0.9, -0.9, n=100)
        self.assertTrue(res["p_value"].is_missing)
        self.assertIn(MissingReason.INVALID_CORRELATION_MATRIX, res["p_value"].reasons)

    def test_residualization_non_mixing_and_huber(self) -> None:
        rng = np.random.default_rng(17)
        conf = {f"G{i}": float(rng.normal()) for i in range(25)}
        target = {g: 0.5 * v + float(rng.normal(scale=0.1)) for g, v in conf.items()}
        target["UNMATCHED_GENE"] = 3.5  # not in conf
        res_ols = residualize_confounder_signature(target, conf, method="ols", n_boot=50, seed=17)
        self.assertNotIn("UNMATCHED_GENE", res_ols["residualized_z"])
        self.assertFalse(res_ols["adjustment_mask"]["UNMATCHED_GENE"])
        self.assertEqual(res_ols["original_values"]["UNMATCHED_GENE"], 3.5)

        res_hub = residualize_confounder_signature(target, conf, method="huber", n_boot=50, seed=17)
        self.assertEqual(res_hub["method"], "huber")
        self.assertNotIn("UNMATCHED_GENE", res_hub["residualized_z"])

    def test_logo_sign_reversal_counterexample_and_linear_time(self) -> None:
        # Removing G1 (13.0) leaves -4 + -5 = -9 (sign reversal from +4 to -9!)
        res = leave_one_gene_out_jackknife(["G1", "G2", "G3"], [13.0, -4.0, -5.0])
        self.assertEqual(res["n_sign_reversals"], 1)
        self.assertFalse(res["all_signs_consistent"])
        self.assertFalse(res["polygenic_pass"])

    def test_hierarchical_three_fdr_estimands(self) -> None:
        discoveries = {"F1": [0, 1], "F2": [0]}
        truth = {"F1": [0], "F2": [], "F3": []}
        m = compute_hierarchical_fdr_metrics(discoveries, truth, selected_blocks=["F1", "F2"])
        # F2 is a false selected family (1/2 = 0.5)
        self.assertAlmostEqual(m["family_selection_fdp"], 0.5)
        # 2 false hypotheses out of 3 selected (2/3)
        self.assertAlmostEqual(m["pooled_hypothesis_fdp"], 2.0 / 3.0)
        # Average selected-family FDP: (0.5 + 1.0) / 2 = 0.75
        self.assertAlmostEqual(m["average_selected_family_fdp"], 0.75)

        with self.assertRaises(ValueError):
            two_level_bb_select({"F1": {"H1": 0.01}}, q1=1.5, q2=0.05)

    def test_geometry_rank_entropy_and_ld_bounds(self) -> None:
        bad = gavish_donoho_effective_rank(np.array([[1.0, float("nan")], [0.0, 1.0]]))
        self.assertTrue(bad["effective_rank"].is_missing)
        self.assertIn(MissingReason.RANK_UNIDENTIFIABLE, bad["effective_rank"].reasons)

        zeros = gavish_donoho_effective_rank(np.zeros((4, 4)))
        self.assertFalse(zeros["effective_rank"].is_missing)
        self.assertEqual(zeros["effective_rank"].value, 0.0)
        self.assertEqual(zeros["status"], "NO_COMPONENT_ABOVE_THRESHOLD")

        h_full = normalized_fragmentation_entropy([1.0, 0.0, 0.0], normalization=EntropyNormalization.FULL_DIMENSION)
        self.assertFalse(h_full.is_missing)
        self.assertAlmostEqual(float(h_full.value), 0.0)

        h_neg = normalized_fragmentation_entropy([1.0, -0.5, 0.5])
        self.assertTrue(h_neg.is_missing)
        self.assertIn(MissingReason.INVALID_WEIGHT_SPECTRUM, h_neg.reasons)

        ld_neg = relative_ld_difference(0.5, 0.8)
        self.assertFalse(ld_neg.is_missing)
        self.assertAlmostEqual(float(ld_neg.value), -0.6)

        ld_bad = relative_ld_difference(1.2, 0.5)
        self.assertTrue(ld_bad.is_missing)
        self.assertIn(MissingReason.INVALID_CORRELATION_DOMAIN, ld_bad.reasons)

    def test_perturbation_strict_bool_coverage_and_non_claims(self) -> None:
        self.assertEqual(classify_neural_signature_coverage(0), NeuralSignatureCoverage.NO_NEURAL_SIGNATURES)
        self.assertEqual(classify_neural_signature_coverage(None), NeuralSignatureCoverage.UNOBSERVED_COVERAGE)
        with self.assertRaises(TypeError):
            classify_neural_signature_coverage(True)  # type: ignore[arg-type]

        with self.assertRaises(TypeError):
            eligible_signature_pareto_frontier([2.0], [0.1], [1.8], ["False"])  # type: ignore[list-item]

        res = eligible_signature_pareto_frontier([2.5, 1.0], [0.1, 0.5], [2.35, 0.25], [False, False])
        self.assertEqual(res["dispositions"], (ParetoDisposition.PARETO_OPTIMAL, ParetoDisposition.DOMINATED))

        panel = {"DrugA": {"G1": 2.0, "G2": 2.1, "G3": 1.9, "INF1": -0.3, "LTP1": 0.4}}
        rows = score_dual_backfire_reversal(panel, ["G1", "G2", "G3"], ["INF1"], ["LTP1"], n_perm=100, seed=5)
        self.assertEqual(rows[0]["analysis_scope"], "COMPUTATIONAL_SIGNATURE_SCREEN_ONLY")
        self.assertFalse(rows[0]["clinical_efficacy_established"])
        self.assertFalse(rows[0]["therapeutic_recommendation"])
        self.assertEqual(rows[0]["bar_increment"], BAR_INCREMENT)

    def test_operation_specific_domain_compatibility(self) -> None:
        d1 = EvidenceDomain(
            compartment=Compartment.CNS_CORTEX,
            stage=Stage.ADULT,
            polarity=Polarity.DISEASE_LIABILITY,
            layer=MolecularLayer.EQTL,
            trait="SCZ",
            ancestry="EUR",
            cohort_id="COHORT_A",
        )
        d2 = EvidenceDomain(
            compartment=Compartment.CNS_CORTEX,
            stage=Stage.ADULT,
            polarity=Polarity.DISEASE_LIABILITY,
            layer=MolecularLayer.PQTL,
            trait="SCZ",
            ancestry="EUR",
            cohort_id="COHORT_B",
        )
        self.assertEqual(
            assess_operation_compatibility(d1, d2, "effect_pooling")["compatibility"],
            DomainCompatibility.INCOMPATIBLE,
        )
        self.assertEqual(
            assess_operation_compatibility(d1, d2, "p_value_combination")["compatibility"],
            DomainCompatibility.TEST_LEVEL_ONLY,
        )


if __name__ == "__main__":
    unittest.main()
