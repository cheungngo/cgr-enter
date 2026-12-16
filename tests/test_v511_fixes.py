"""Regression tests for cgr-enter v5.1.1 fixes and cross-repo harmonization."""

from __future__ import annotations

import unittest
from pathlib import Path

from cgr_enter import (
    BAR_INCREMENT,
    Compartment,
    GeneticTier,
    LiftedValue,
    MissingReason,
    PromotionStatus,
    __version__,
    check_h1_to_h2_promotion,
    compartments_compatible,
    lint_file,
)


class TestV511Fixes(unittest.TestCase):
    def test_version_and_bar_increment(self) -> None:
        self.assertEqual(__version__, "8.1.0")
        self.assertEqual(BAR_INCREMENT, 0)

    def test_check_h1_to_h2_promotion_n_heidi_snps_none_no_crash(self) -> None:
        res = check_h1_to_h2_promotion(association_passed=True, 
            f_stat=71.35,
            p_heidi=0.392,
            pp_h4=0.986,
            cone_compatible=True,
            p_smr_fdr=0.008,
            n_heidi_snps=None,
        )
        self.assertEqual(res.genetic_tier, GeneticTier.H1_ASSOCIATION)
        self.assertEqual(res.promotion_status, PromotionStatus.UNDETERMINED)
        self.assertIn("n_heidi_snps_missing_undetermined", res.quarantine_reasons)
        self.assertIsNotNone(res.rubric)
        self.assertEqual(res.bar_increment, 0)

    def test_check_h1_to_h2_promotion_passes_when_n_heidi_sufficient(self) -> None:
        res = check_h1_to_h2_promotion(association_passed=True, 
            f_stat=71.35,
            p_heidi=0.392,
            pp_h4=0.986,
            cone_compatible=True,
            p_smr_fdr=0.008,
            n_heidi_snps=20,
        )
        self.assertEqual(res.genetic_tier, GeneticTier.H2_CRITERIA_MET)
        self.assertEqual(res.promotion_status, PromotionStatus.PASSED)

    def test_harmonized_missing_reasons(self) -> None:
        for name in (
            "NOT_EVALUATED",
            "LD_MISMATCH_QUARANTINED",
            "INSUFFICIENT_INSTRUMENTS",
            "UNDERPOWERED_HEIDI",
            "PALINDROMIC_DROPPED",
        ):
            r = getattr(MissingReason, name)
            lv = LiftedValue.missing(r)
            self.assertTrue(lv.is_missing)
            self.assertIn(r, lv.reasons)
        self.assertEqual(MissingReason.CONE_DISCORDANCE, MissingReason.CONE_DISCORDANT)

    def test_expanded_cns_compartments_and_containment(self) -> None:
        self.assertEqual(Compartment.CNS_HIPPOCAMPUS.value, "UBERON:0001954")
        self.assertEqual(Compartment.CNS_PUTAMEN.value, "UBERON:0001874")
        self.assertEqual(Compartment.CNS_MICROGLIA.value, "CL:0000129")
        self.assertTrue(
            compartments_compatible(
                Compartment.CNS_PUTAMEN, Compartment.CNS_BASAL_GANGLIA, allow_containment=True
            )
        )
        self.assertTrue(
            compartments_compatible(
                Compartment.CNS_ANTERIOR_CINGULATE, Compartment.CNS_CORTEX, allow_containment=True
            )
        )
        self.assertFalse(
            compartments_compatible(
                Compartment.CNS_HIPPOCAMPUS, Compartment.PERIPHERAL_BLOOD, allow_containment=True
            )
        )

    def test_ast_guard_clean_on_package(self) -> None:
        pkg_dir = Path(__file__).resolve().parents[1] / "cgr_enter"
        all_viols = []
        for py in sorted(pkg_dir.glob("*.py")):
            if py.name == "ast_guard.py":
                continue
            all_viols.extend(lint_file(py))
        self.assertEqual(all_viols, [])


if __name__ == "__main__":
    unittest.main()
