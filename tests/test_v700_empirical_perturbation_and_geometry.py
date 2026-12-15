"""Tests for cgr-enter v7.0.0 empirical perturbation frontiers, canonical registry, and empirical geometry."""

from __future__ import annotations

import unittest
import numpy as np

import cgr_enter
from cgr_enter.empirical_geometry import (
    ConfounderOverlapState,
    RankVerdict,
    audit_confounder_signature,
    audit_empirical_geometry,
)
from cgr_enter.empirical_perturbation import (
    CanonicalInterventionRegistry,
    CombinationEvidenceKind,
    HazardStatus,
    InterventionSpec,
    PerturbationEvidence,
    empirical_perturbation_permutation,
    evaluate_lopo_rebuilt,
    partition_pareto_frontiers,
    validate_sigcom_query,
)
from cgr_enter.lifted import LiftedValue, MissingReason


class TestCgrEnterV700(unittest.TestCase):
    def test_version_is_700(self) -> None:
        self.assertEqual(cgr_enter.__version__, "7.0.0")

    def test_benchmark_cannot_win_empirical_frontier_and_missing_hazard_is_unknown(self) -> None:
        # E097-15 & E097-17
        bench = PerturbationEvidence(
            agent_id="CGR_Benchmark_Stack",
            neural_reversal=LiftedValue.observed(4.35),
            hepatic_signature=LiftedValue.observed(-1.10),
            plasticity_signature=LiftedValue.observed(-0.50),
            bioenergetic_signature=LiftedValue.observed(1.0),
            neural_signature_count=0,
            hepatic_signature_count=0,
            origin_by_axis={"neural": "CURATED_BENCHMARK", "hepatic": "CURATED_BENCHMARK"},
            combination_kind=CombinationEvidenceKind.CURATED_BENCHMARK,
        )
        unk_haz = PerturbationEvidence(
            agent_id="Unscreened_Drug",
            neural_reversal=LiftedValue.observed(3.0),
            hepatic_signature=LiftedValue.missing(MissingReason.NOT_EVALUATED),
            plasticity_signature=LiftedValue.observed(-0.2),
            bioenergetic_signature=LiftedValue.observed(0.5),
            neural_signature_count=12,
            hepatic_signature_count=0,
            origin_by_axis={"neural": "EMPIRICAL_DERIVED", "hepatic": "EMPIRICAL_DERIVED"},
        )
        front = partition_pareto_frontiers([bench, unk_haz])
        # Empty empirical frontier is valid; benchmark stays in benchmark_frontier
        self.assertEqual(front.empirical_frontier, ())
        self.assertEqual(front.benchmark_frontier, ("CGR_Benchmark_Stack",))
        self.assertEqual(front.hazard_status_by_agent["Unscreened_Drug"], HazardStatus.HAZARD_UNKNOWN)
        self.assertIn("Unscreened_Drug", front.excluded_hazard_unknown)

    def test_canonical_intervention_registry_conflict_e097_16(self) -> None:
        reg = CanonicalInterventionRegistry()
        s1 = InterventionSpec.create("CGR_COMB_004", "1.0.0", ["sarcosine", "sulforaphane", "citicoline", "bumetanide"])
        s2 = InterventionSpec.create("CGR_COMB_004", "1.0.0", ["sarcosine", "memantine", "sulforaphane", "metformin"])
        reg.register(s1)
        with self.assertRaises(ValueError):
            reg.register(s2)

    def test_sigcom_query_rejects_overlapping_up_down_e097_18(self) -> None:
        bad = validate_sigcom_query(["CD40", "CACNA1D"], ["CD40", "RAPSN"], query_derivation="strict15", cell_context="NPC")
        self.assertFalse(bad.valid)
        self.assertEqual(bad.overlap_genes, ("CD40",))

        good = validate_sigcom_query(["CD40", "CACNA1D"], ["SLC39A13", "RAPSN"], query_derivation="de_signature", cell_context="NPC")
        self.assertTrue(good.valid)

    def test_empirical_permutation_and_rebuilt_lopo(self) -> None:
        rng = np.random.default_rng(1)
        bg = rng.normal(0.0, 1.0, size=200)
        perm = empirical_perturbation_permutation({"DrugA": 3.5, "DrugB": 0.1}, bg, n_replicates=300, seed=2)
        self.assertLess(perm.empirical_p_by_agent["DrugA"], 0.05)
        self.assertGreater(perm.adjusted_q_by_agent["DrugB"], 0.2)

        lopo = evaluate_lopo_rebuilt({"c1": 2.0, "c2": 4.0, "c3": 6.0})
        self.assertAlmostEqual(lopo.full_score, 4.0)
        self.assertAlmostEqual(lopo.reduced_scores_by_dropped_component["c3"], 3.0)
        self.assertFalse(lopo.synergy_claims_permitted)
        self.assertFalse(lopo.safety_claims_permitted)

    def test_empirical_geometry_rejects_synthetic_columns_e097_02(self) -> None:
        mat = np.random.default_rng(3).normal(size=(40, 4))
        with self.assertRaises(ValueError):
            audit_empirical_geometry(mat, ["EMPIRICAL_DERIVED", "EMPIRICAL_DERIVED", "SYNTHETIC", "SYNTHETIC"])

        # Pure empirical rank-1 matrix
        rng = np.random.default_rng(4)
        u = rng.normal(size=(50, 1))
        v = np.array([[2.0, -1.5, 1.8, -2.2]])
        rank1_mat = u @ v + rng.normal(scale=0.1, size=(50, 4))
        res = audit_empirical_geometry(rank1_mat, ["EMPIRICAL_DERIVED"] * 4, n_parallel=50, seed=5)
        self.assertEqual(res.rank_verdict, RankVerdict.RANK_ONE_SUPPORTED)
        self.assertTrue(res.matrix_audit.eligible_for_empirical_geometry)

    def test_confounder_audit_huber_overlap(self) -> None:
        rng = np.random.default_rng(10)
        conf = {f"G{i}": float(rng.normal()) for i in range(100)}
        targ = {k: float(0.05 * v + rng.normal()) for k, v in conf.items()}
        res = audit_confounder_signature(targ, conf, n_boot=40, seed=10)
        self.assertEqual(res.overlap_state, ConfounderOverlapState.LOW_LINEAR_OVERLAP)
        self.assertIsNotNone(res.r_squared_ci95)


if __name__ == "__main__":
    unittest.main()
