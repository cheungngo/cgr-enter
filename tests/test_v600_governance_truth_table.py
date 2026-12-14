"""v6.0.0 Exhaustive Governance Truth-Table, Monotonicity & Fail-Closed Promotion Tests."""

from __future__ import annotations

import itertools
import math
import unittest

from cgr_enter import (
    BAR_INCREMENT,
    EvidencePolicy,
    GeneticTier,
    PromotionStatus,
    ReplicationEvidence,
    ReplicationIndependence,
    check_h1_to_h2_promotion,
)


class TestV600GovernanceTruthTable(unittest.TestCase):
    def test_fail_closed_when_association_omitted(self) -> None:
        res = check_h1_to_h2_promotion(
            f_stat=30.0,
            p_heidi=0.45,
            pp_h4=0.98,
            cone_compatible=True,
            p_smr_fdr=1e-4,
            n_heidi_snps=25,
            gene="HOMER1",
        )
        self.assertEqual(res.genetic_tier, GeneticTier.H0_NO_EVIDENCE)
        self.assertEqual(res.promotion_status, PromotionStatus.UNDETERMINED)
        self.assertEqual(BAR_INCREMENT, 0)

    def test_experimental_always_quarantined(self) -> None:
        res = check_h1_to_h2_promotion(
            f_stat=30.0,
            p_heidi=0.5,
            pp_h4=0.99,
            cone_compatible=True,
            p_smr_fdr=1e-4,
            association_passed=True,
            n_heidi_snps=30,
            gene="HOMER1",
            is_experimental=True,
        )
        self.assertNotEqual(res.genetic_tier, GeneticTier.H2_CRITERIA_MET)
        self.assertEqual(res.promotion_status, PromotionStatus.FAILED)

    def test_replication_policy_without_gene_returns_undetermined(self) -> None:
        res = check_h1_to_h2_promotion(
            f_stat=25.0,
            p_heidi=0.4,
            pp_h4=0.95,
            cone_compatible=True,
            p_smr_fdr=1e-4,
            association_passed=True,
            n_heidi_snps=20,
            gene=None,
            replication_policy={"HOMER1": "COHORT_EXT"},
        )
        self.assertEqual(res.promotion_status, PromotionStatus.UNDETERMINED)
        self.assertNotEqual(res.genetic_tier, GeneticTier.H2_CRITERIA_MET)

    def test_independent_replication_evidence_required(self) -> None:
        non_ind = ReplicationEvidence(
            cohort_id="COHORT_SAME",
            study_id="S1",
            participant_overlap_status=ReplicationIndependence.SAME_SOURCE_REANALYSIS,
            data_source_overlap_status=ReplicationIndependence.SAME_SOURCE_REANALYSIS,
            analysis_independence=ReplicationIndependence.SAME_SOURCE_REANALYSIS,
            direction_consistent=True,
        )
        self.assertFalse(non_ind.is_independent)
        res_fail = check_h1_to_h2_promotion(
            f_stat=25.0,
            p_heidi=0.4,
            pp_h4=0.95,
            cone_compatible=True,
            p_smr_fdr=1e-4,
            association_passed=True,
            n_heidi_snps=20,
            gene="HOMER1",
            replication_policy={"HOMER1": "COHORT_EXT"},
            replication_evidence=[non_ind],
        )
        self.assertNotEqual(res_fail.genetic_tier, GeneticTier.H2_CRITERIA_MET)

        ind = ReplicationEvidence(
            cohort_id="COHORT_EXT",
            study_id="S2",
            participant_overlap_status=ReplicationIndependence.INDEPENDENT_REPLICATION,
            data_source_overlap_status=ReplicationIndependence.INDEPENDENT_REPLICATION,
            analysis_independence=ReplicationIndependence.INDEPENDENT_REPLICATION,
            direction_consistent=True,
        )
        self.assertTrue(ind.is_independent)
        res_missing_smr = check_h1_to_h2_promotion(
            f_stat=25.0,
            p_heidi=0.4,
            pp_h4=0.95,
            cone_compatible=True,
            association_passed=True,
            n_heidi_snps=20,
            gene="HOMER1",
            replication_policy={"HOMER1": "COHORT_EXT"},
            replicated_in=["COHORT_EXT"],
            replication_evidence=[ind],
        )
        self.assertEqual(res_missing_smr.promotion_status, PromotionStatus.UNDETERMINED)

        res_ok = check_h1_to_h2_promotion(
            f_stat=25.0,
            p_heidi=0.4,
            pp_h4=0.95,
            cone_compatible=True,
            p_smr_fdr=1e-4,
            association_passed=True,
            n_heidi_snps=20,
            gene="HOMER1",
            replication_policy={"HOMER1": "COHORT_EXT"},
            replicated_in=["COHORT_EXT"],
            replication_evidence=[ind],
        )
        self.assertEqual(res_ok.genetic_tier, GeneticTier.H2_CRITERIA_MET)

    def test_exhaustive_combinatorial_truth_table_and_invariants(self) -> None:
        assoc_vals = [None, False, True]
        f_vals = [None, 5.0, 25.0]
        pp_vals = [None, float("nan"), 0.2, 0.85]
        heidi_p_vals = [None, 0.01, 0.25]
        heidi_n_vals = [None, 2, 15]
        cone_vals = [False, True]
        exp_vals = [False, True]

        n_checked = 0
        for assoc, fv, pp, hp, hn, cone, exp in itertools.product(
            assoc_vals, f_vals, pp_vals, heidi_p_vals, heidi_n_vals, cone_vals, exp_vals
        ):
            res = check_h1_to_h2_promotion(
                f_stat=fv,
                p_heidi=hp,
                pp_h4=pp,
                cone_compatible=cone,
                p_smr_fdr=1e-4,
                association_passed=assoc,
                n_heidi_snps=hn,
                min_heidi_snps=3,
                gene="GENE_X",
                is_experimental=exp,
            )
            n_checked += 1
            self.assertEqual(BAR_INCREMENT, 0)
            if assoc is not True:
                self.assertNotEqual(res.genetic_tier, GeneticTier.H2_CRITERIA_MET)
            if exp or not cone:
                self.assertNotEqual(res.genetic_tier, GeneticTier.H2_CRITERIA_MET)
            if fv is None or fv < 10.0:
                self.assertNotEqual(res.genetic_tier, GeneticTier.H2_CRITERIA_MET)
            if pp is None or (isinstance(pp, float) and math.isnan(pp)) or (isinstance(pp, float) and pp < 0.8):
                self.assertNotEqual(res.genetic_tier, GeneticTier.H2_CRITERIA_MET)
            if hp is None or hn is None or hp < 0.05 or hn < 3:
                self.assertNotEqual(res.genetic_tier, GeneticTier.H2_CRITERIA_MET)

        self.assertEqual(n_checked, 3 * 3 * 4 * 3 * 3 * 2 * 2)

    def test_evidence_policy_domain_validation(self) -> None:
        self.assertIn("invalid_threshold:pph4_min", EvidencePolicy(pph4_min=1.5).validate())
        self.assertIn("invalid_threshold:heidi_min", EvidencePolicy(heidi_min=1.5).validate())
        self.assertIn("invalid_threshold:min_heidi_snps", EvidencePolicy(min_heidi_snps=0).validate())


if __name__ == "__main__":
    unittest.main()
