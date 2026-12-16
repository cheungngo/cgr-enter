"""Plan I (CG-1..CG-5), Plan II (CG-6..CG-15) & ENTER-103E-R2 tests for cgr-enter v8.1.0."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cgr_enter
from cgr_enter._version import MIN_ENTER_CORE_VERSION
from cgr_enter.hypothesis_compiler import (
    CriterionRule,
    HypothesisSpec,
    InferenceLedgerEntry,
    InterpretationLedgerEntry,
    ObligationStatus,
    ObservationLedgerEntry,
    ReplicationStagingStatus,
    ScientificObligation,
    StagingState,
    check_hydrated_cache_origin,
    donor_effective_weight_count,
    evaluate_hypothesis,
    smoothed_log_expression_ratio,
    verify_diagnostic_selection,
    verify_missingness_safety,
    verify_nontransfer,
)


class TestCGREnterV810PlanII(unittest.TestCase):
    def test_cg1_cg6_cg7_declarative_compiler_and_mutations(self) -> None:
        spec = HypothesisSpec(
            hypothesis_id="103E.C.H4c",
            claim_type="conditional_spatial_association",
            independent_unit="donor",
            interpretation_ceiling="association",
            required=(
                CriterionRule("spatial_effect", "adjusted_moran_i", "greater_than", 0.0),
                CriterionRule("conditional_test", "immune_adjusted_p", "less_than", 0.05),
            ),
            diagnostic_only=("raw_moran_i", "raw_layer_p", "umi_adjusted_p"),
            separate_claims=("disease_specificity", "independent_replication", "functional_interaction"),
        )
        ok_metrics = {"adjusted_moran_i": 0.0319, "immune_adjusted_p": 0.012, "raw_moran_i": 0.0687}
        ev = evaluate_hypothesis(spec, ok_metrics)
        self.assertEqual(ev.decision, "SUPPORTED")
        self.assertEqual(ev.bar_increment, 0)
        self.assertTrue(verify_missingness_safety(spec, ok_metrics))
        self.assertTrue(verify_nontransfer(spec, ok_metrics))
        self.assertTrue(verify_diagnostic_selection(spec, ok_metrics))

        # Missing required metric fails closed to INCONCLUSIVE
        ev_miss = evaluate_hypothesis(spec, {"adjusted_moran_i": 0.0319, "immune_adjusted_p": None})
        self.assertEqual(ev_miss.decision, "INCONCLUSIVE")

    def test_cg2_cg4_staging_404_and_unpinned_cache(self) -> None:
        st = ReplicationStagingStatus("GCST90244787", StagingState.FETCH_FAILED, http_status=404, error_text="Not Found")
        banner = st.format_report_banner()
        self.assertIn("FETCH_FAILED(404)", banner["header"])
        self.assertEqual(banner["ledger_status"], "FETCH_FAILED(404)")
        self.assertEqual(check_hydrated_cache_origin({"version": "v4"}), "UNVERIFIED_CACHE")
        self.assertEqual(
            check_hydrated_cache_origin({"sha256_pinned": True, "source_digest": "sha256:abc"}),
            "EMPIRICAL_CACHE_VERIFIED",
        )

    def test_cg11_cg12_donor_deff_and_smoothed_log_ratio(self) -> None:
        # Strict ILC2 donor counts from Plan II Section 6.6 -> D_eff ~= 4.09
        conc = donor_effective_weight_count([34, 7, 8, 3, 14, 5, 8, 1])
        self.assertEqual(conc.n_donors, 8)
        self.assertEqual(conc.n_cells, 80)
        self.assertAlmostEqual(conc.effective_weight_count, 4.0920716, places=4)
        self.assertAlmostEqual(conc.maximum_donor_fraction, 0.425, places=4)

        rat = smoothed_log_expression_ratio(0.7260, 0.4127, pseudocount=0.05)
        self.assertAlmostEqual(rat.ratio, 1.6771126, places=4)
        self.assertEqual(rat.label, "SMOOTHED_RATIO_OF_MEAN_LOG_EXPRESSION")
        self.assertFalse(rat.is_transcript_abundance_fold_change)

    def test_cg8_cg15_three_ledgers_and_obligations_and_103e_r2(self) -> None:
        obs = ObservationLedgerEntry("rec1", True, "GENCODE_ID", True)
        inf = InferenceLedgerEntry("rec1", "id_discrepancy", 1.0, None, "exact")
        interp = InterpretationLedgerEntry("rec1", "Annotation discrepancy", ("CellRanger read discard",), ("BAM audit",))
        self.assertEqual(obs.record_id, inf.record_id)
        self.assertEqual(inf.record_id, interp.record_id)

        ob = ScientificObligation("103E-OP-001", "H_6", "Independent GWAS replication unavailable", ("GCST90244787",), ObligationStatus.OPEN, True)
        self.assertTrue(ob.blocking)

        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / "reproduce" / "enter_103e"))
        from benchmark_runner import BenchmarkMode, ScientificDiffReason, run_enter_103e_r2_fixture_diff

        diffs = run_enter_103e_r2_fixture_diff(BenchmarkMode.CONTRACT_PRESERVING_MIGRATION)
        self.assertEqual(diffs[0].reason, ScientificDiffReason.ELIGIBILITY_CHANGE)

    def test_cg5_metadata_and_compat_v810(self) -> None:
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(cgr_enter.__version__, "8.1.0")
        self.assertEqual(cgr_enter.BAR_INCREMENT, 0)
        self.assertEqual(MIN_ENTER_CORE_VERSION, "2.1.0")
        self.assertTrue((root / "compatibility.toml").exists())
        self.assertTrue((root / ".github" / "workflows" / "ci.yml").exists())
        self.assertIn("8.1.0", (root / "README.md").read_text(encoding="utf-8"))
        self.assertIn("8.1.0", (root / "CITATION.cff").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
