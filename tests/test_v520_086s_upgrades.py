"""Unit tests for cgr_enter v5.2.0 upgrades promoted from Study 086S / 086S-O."""

from __future__ import annotations

import unittest
import numpy as np

import cgr_enter
from cgr_enter import (
    BAR_INCREMENT,
    CGR_V2_PILLAR_MAP,
    afr_ld_decoupling_index,
    classify_neural_l1000_power,
    donor_clustered_spatial_cr2_fdr,
    efficacy_gated_pareto_frontier,
    gavish_donoho_effective_rank,
    leave_one_gene_out_jackknife,
    normalized_fragmentation_entropy,
    residualize_confounder_signature,
    score_dual_backfire_reversal,
    steiger_dependent_r_test,
    wild_cluster_bootstrap_paired,
)


class TestCgrEnterV520(unittest.TestCase):
    def test_version_and_pillars(self) -> None:
        self.assertEqual(cgr_enter.__version__, "6.0.0")
        self.assertEqual(BAR_INCREMENT, 0)
        self.assertEqual(CGR_V2_PILLAR_MAP["Memantine_NMDAR_Mod"], "P1_Glutamate_NMDAR")
        self.assertEqual(classify_neural_l1000_power(4), "ADEQUATE_NEURAL")
        self.assertEqual(classify_neural_l1000_power(1), "SPARSE_NEURAL")
        self.assertEqual(classify_neural_l1000_power(0), "NO_NEURAL_SIGNATURES")

    def test_dual_backfire_and_gated_pareto(self) -> None:
        panel = {
            "Haloperidol_D2_Antag_Ctrl": {"PPP3CA": -1.5, "PPP1CB": -1.2, "COX8A": -1.0, "CD40": -0.5, "GRIN1": 0.5},
            "Sirolimus_mTOR_Inh_BackfireCtrl": {"PPP3CA": 0.4, "PPP1CB": 0.3, "COX8A": 0.5, "CD40": 2.4, "GRIN1": -2.6},
            "Memantine_NMDAR_Mod": {"PPP3CA": 2.1, "PPP1CB": 1.9, "COX8A": 1.7, "CD40": -0.8, "GRIN1": 1.5},
        }
        rows = score_dual_backfire_reversal(panel, ["PPP3CA", "PPP1CB", "COX8A"], ["CD40"], ["GRIN1"], n_perm=200, seed=42)
        by_c = {r["compound"]: r for r in rows}
        self.assertFalse(by_c["Haloperidol_D2_Antag_Ctrl"]["pareto_optimal"])
        self.assertTrue(by_c["Sirolimus_mTOR_Inh_BackfireCtrl"]["backfire_flag"])
        self.assertTrue(by_c["Memantine_NMDAR_Mod"]["pareto_optimal"])
        self.assertEqual(efficacy_gated_pareto_frontier([-1.0, 2.5], [0.0, 0.0], [-1.0, 2.5], [False, False]), (False, True))

    def test_spatial_wild_bootstrap_and_fdr(self) -> None:
        res = wild_cluster_bootstrap_paired([2.1, 2.4, 1.9, 2.7, 2.3, 2.5], n_boot=300, seed=42)
        self.assertFalse(res["p_boot"].is_missing)
        self.assertLess(res["p_boot"].value, 0.05)

        fdr_rows = donor_clustered_spatial_cr2_fdr(
            {"MTOR_NRXN2": [2.2, 2.5, 2.1, 2.6, 2.3, 2.4, 2.25, 2.45], "NULL_CTRL": [0.1, -0.2, 0.15, -0.1, 0.05, -0.05, 0.02, -0.03]},
            n_boot=1000,
            seed=42,
        )
        by_f = {r["feature"]: r for r in fdr_rows}
        self.assertLess(by_f["MTOR_NRXN2"]["fdr_cr2"].value, 0.05)
        self.assertGreater(by_f["NULL_CTRL"]["fdr_cr2"].value, 0.2)

    def test_meta_logo_resid_steiger(self) -> None:
        logo = leave_one_gene_out_jackknife(["G1", "G2", "G3", "G4"], [2.2, 2.5, 2.1, 2.4])
        self.assertTrue(logo["polygenic_pass"])

        rng = np.random.default_rng(123)
        ap = {f"G{i}": float(rng.normal(0, 1.2)) for i in range(30)}
        ap["MAPK3"] = -0.2
        dz = {g: 0.35 * v + (3.2 if g == "MAPK3" else float(rng.normal(0, 0.2))) for g, v in ap.items()}
        resid = residualize_confounder_signature(dz, ap, target_genes=["MAPK3"], n_boot=100, seed=123)
        self.assertGreater(resid["residualized_z"]["MAPK3"], 2.2)
        self.assertGreater(resid["target_ci95"]["MAPK3"][0], 1.8)

        st = steiger_dependent_r_test(0.75, 0.20, 0.30, n=80)
        self.assertLess(st["p_value"].value, 0.001)

    def test_geometry_subspace_and_afr_decoupling(self) -> None:
        rng = np.random.default_rng(7)
        X = 5.0 * (rng.normal(0, 1, size=(24, 1)) @ rng.normal(0, 1, size=(1, 8))) + rng.normal(0, 0.15, size=(24, 8))
        rk = gavish_donoho_effective_rank(X)
        self.assertEqual(rk["effective_rank"], 1)
        self.assertAlmostEqual(normalized_fragmentation_entropy([1.0, 1.0, 1.0, 1.0]).value, 1.0, places=5)
        dec = afr_ld_decoupling_index(0.8595, 0.1653)
        self.assertAlmostEqual(dec.value, 0.8077, places=3)


if __name__ == "__main__":
    unittest.main()
