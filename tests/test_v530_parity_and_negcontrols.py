"""v5.3.0 negative-control and standalone-vs-wired parity tests for cgr-enter."""

from __future__ import annotations

import unittest

import cgr_enter
from cgr_enter import (
    BAR_INCREMENT,
    CGR_V2_PILLAR_MAP,
    ENTER_CORE_COMPAT,
    efficacy_gated_pareto_frontier,
    huber_l1000_reversal,
    score_dual_backfire_reversal,
)


class TestV530UpgradesAndParity(unittest.TestCase):
    def test_version_and_compat_table(self) -> None:
        self.assertEqual(cgr_enter.__version__, "6.0.0")
        self.assertEqual(BAR_INCREMENT, 0)
        self.assertEqual(ENTER_CORE_COMPAT["version"], "6.0.0")
        self.assertIn("Memantine_NMDAR_Mod", CGR_V2_PILLAR_MAP)

    def test_dual_backfire_missing_panel_fails_closed(self) -> None:
        panel = {
            "Unscreened": {"G1": 3.5, "G2": 3.0, "G3": 2.8},
            "ScreenedSafe": {"G1": 2.0, "G2": 1.8, "G3": 1.6, "INF1": -0.4, "LTP1": 1.1},
        }
        rows = {
            r["compound"]: r
            for r in score_dual_backfire_reversal(panel, ["G1", "G2", "G3"], ["INF1"], ["LTP1"], n_perm=100, seed=53)
        }
        self.assertFalse(rows["Unscreened"]["backfire_screen_complete"])
        self.assertIsNone(rows["Unscreened"]["total_backfire_penalty"])
        self.assertTrue(rows["Unscreened"]["net_guarded_score"].is_missing)
        self.assertFalse(rows["Unscreened"]["pareto_optimal"])
        self.assertTrue(rows["ScreenedSafe"]["pareto_optimal"])

    def test_pareto_toxic_candidate_cannot_dominate_safe_candidate(self) -> None:
        pf = efficacy_gated_pareto_frontier([6.0, 2.5], [0.05, 0.20], [5.9, 2.2], [True, False])
        self.assertEqual(pf, (False, True))

    def test_adr003_fixture_a_parity(self) -> None:
        d = {"g1": 2.0, "g2": 2.0, "g3": 1.0}
        p = {k: -v for k, v in d.items()}
        r_adr = huber_l1000_reversal(p, d, delta=2.0, min_n_obs=3, estimand="enter_core_adr003")
        r_cgr = huber_l1000_reversal(p, d, delta=2.0, min_n_obs=3, estimand="sign_collapsed")
        self.assertAlmostEqual(r_adr["score_hv"].value, -3.0, places=5)
        self.assertAlmostEqual(r_cgr["score_hv"].value, -5.0 / 3.0, places=5)


if __name__ == "__main__":
    unittest.main()
