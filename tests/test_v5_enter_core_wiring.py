"""v5.0.0 integration tests: live enter-core>=0.2.0 handshake, Fixture A/B parity, and v0.2.0 delegation."""

from __future__ import annotations

import unittest

import numpy as np

import cgr_enter
import enter_core


class TestCgrEnterV5Wiring(unittest.TestCase):
    def test_enter_core_live_handshake(self) -> None:
        self.assertEqual(cgr_enter.__version__, "5.0.0")
        self.assertTrue(cgr_enter.ENTER_CORE_COMPAT["enter_core_wired"])
        self.assertEqual(cgr_enter.ENTER_CORE_VERSION, enter_core.__version__)
        self.assertEqual(cgr_enter.BAR_INCREMENT, 0)
        self.assertEqual(cgr_enter.ENTER_CORE_COMPAT["bar_increment"], 0)

    def test_l1000_fixture_a_and_b_dual_estimand_parity(self) -> None:
        # Fixture A (3 genes)
        dis_a = {"g1": 2.0, "g2": 2.0, "g3": 1.0}
        drg_a = {"g1": -2.0, "g2": -2.0, "g3": -1.0}

        res_sc_a = cgr_enter.huber_l1000_reversal(
            drg_a, dis_a, delta=2.0, min_n_obs=3, min_coverage=0.5, estimand="sign_collapsed"
        )
        self.assertAlmostEqual(res_sc_a["score_hv"].value, -5.0 / 3.0, places=12)

        res_ec_a = cgr_enter.huber_l1000_reversal(
            drg_a, dis_a, delta=2.0, min_n_obs=3, min_coverage=0.5, estimand="enter_core_adr003"
        )
        self.assertAlmostEqual(res_ec_a["score_hv"].value, -3.0, places=12)

        # Fixture B (12 genes)
        vals = [1.0, 1.5, 2.0, 2.5, 3.0, 1.0, 1.5, 2.0, 2.5, 3.0, 1.2, 2.2]
        dis_b = {f"G{i + 1:02d}": v for i, v in enumerate(vals)}
        drg_b = {k: -v for k, v in dis_b.items()}

        res_sc_b = cgr_enter.huber_l1000_reversal(
            drg_b, dis_b, delta=2.0, min_n_obs=10, min_coverage=0.5, estimand="sign_collapsed"
        )
        self.assertAlmostEqual(res_sc_b["score_hv"].value, -1.6833333333333333, places=12)

        res_ec_b = cgr_enter.huber_l1000_reversal(
            drg_b, dis_b, delta=2.0, min_n_obs=10, min_coverage=0.5, estimand="enter_core_adr003"
        )
        self.assertAlmostEqual(res_ec_b["score_hv"].value, -2.9949999999999997, places=12)

    def test_v020_delegated_primitives(self) -> None:
        cut = cgr_enter.cutoff_stability_certificate([5.0, 4.0, 1.0, 0.5], top_k=2, perturbation_radius=1.0)
        self.assertTrue(cut.value.certified_stable)

        ss = cgr_enter.seesaw_coloc_power_budget(n_gwas=100000, n_eqtl=150, r2_gwas=1e-3, r2_eqtl=0.02)
        self.assertFalse(ss.value.seesaw_adequate)
        self.assertEqual(ss.value.bottleneck_arm, "EQTL")

        rng = np.random.default_rng(7)
        seq = cgr_enter.kl_chernoff_sequential_pvalue(
            0.0, lambda r: float(r.standard_normal()), rng=rng, alpha=0.05, max_draws=1000
        )
        self.assertTrue(seq.value.stopped_early)


if __name__ == "__main__":
    unittest.main()
