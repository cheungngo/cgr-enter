"""v5.1.0 integration tests: dual-backend enter-core handshake, Fixture A/B parity, and audit fixes."""

from __future__ import annotations

import tomllib
import unittest
from pathlib import Path

import numpy as np

import cgr_enter


class TestCgrEnterV510AuditFixes(unittest.TestCase):
    def test_version_sync_and_backend_contract(self) -> None:
        self.assertEqual(cgr_enter.__version__, "5.1.0")
        self.assertEqual(cgr_enter.RUBRIC_VERSION, "5.1.0")
        self.assertEqual(cgr_enter.BAR_INCREMENT, 0)
        pyproj = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(pyproj["project"]["version"], "5.1.0")
        self.assertEqual(pyproj["project"]["license"], "MIT")
        if cgr_enter.ENTER_CORE_WIRED:
            self.assertIsNotNone(cgr_enter.ENTER_CORE_VERSION)
        else:
            self.assertIsNone(cgr_enter.ENTER_CORE_VERSION)

    def test_l1000_fixture_a_and_b_dual_estimand_parity(self) -> None:
        dis_a = {"g1": 2.0, "g2": 2.0, "g3": 1.0}
        drg_a = {"g1": -2.0, "g2": -2.0, "g3": -1.0}
        res_sc_a = cgr_enter.huber_l1000_reversal(drg_a, dis_a, delta=2.0, min_n_obs=3, min_coverage=0.5, estimand="sign_collapsed")
        self.assertAlmostEqual(res_sc_a["score_hv"].value, -5.0 / 3.0, places=12)
        res_ec_a = cgr_enter.huber_l1000_reversal(drg_a, dis_a, delta=2.0, min_n_obs=3, min_coverage=0.5, estimand="enter_core_adr003")
        self.assertAlmostEqual(res_ec_a["score_hv"].value, -3.0, places=12)

        vals = [1.0, 1.5, 2.0, 2.5, 3.0, 1.0, 1.5, 2.0, 2.5, 3.0, 1.2, 2.2]
        dis_b = {f"G{i + 1:02d}": v for i, v in enumerate(vals)}
        drg_b = {k: -v for k, v in dis_b.items()}
        res_sc_b = cgr_enter.huber_l1000_reversal(drg_b, dis_b, delta=2.0, min_n_obs=10, min_coverage=0.5, estimand="sign_collapsed")
        self.assertAlmostEqual(res_sc_b["score_hv"].value, -1.6833333333333333, places=12)
        res_ec_b = cgr_enter.huber_l1000_reversal(drg_b, dis_b, delta=2.0, min_n_obs=10, min_coverage=0.5, estimand="enter_core_adr003")
        self.assertAlmostEqual(res_ec_b["score_hv"].value, -2.9949999999999997, places=12)

    def test_lifted_value_hash_real_and_empty_reason_guards(self) -> None:
        lv = cgr_enter.LiftedValue.observed(np.float32(2.5))
        self.assertAlmostEqual(lv.value, 2.5, places=6)
        with self.assertRaises(TypeError):
            hash(lv)
        with self.assertRaises(ValueError):
            cgr_enter.LiftedValue(value=None, reasons=frozenset())

    def test_exact_bell_mccaffrey_and_consistent_wild_bootstrap(self) -> None:
        rng = np.random.default_rng(123)
        G, m = 8, 10
        n = G * m
        coords = np.column_stack([rng.uniform(0, 10, n), rng.uniform(0, 10, n)])
        clusters = np.repeat(np.arange(G), m)
        x = rng.standard_normal((n, 1))
        y = 0.5 * x[:, 0] + np.repeat(rng.normal(0, 0.3, G), m) + rng.normal(0, 0.2, n)
        res = cgr_enter.huber_voronoi_regression(
            coords=coords, X=x, y=y, cluster_ids=clusters, section_ids=clusters, n_wild_boot=199, seed=7
        )
        self.assertEqual(len(res["df_bm"]), 2)
        self.assertTrue(all(1.0 <= d <= G - 1 for d in res["df_bm"]))
        self.assertIsNotNone(res["p_wild_boot_t"])
        self.assertFalse(res["p_wild_boot_t"][1].is_missing)

    def test_bh_reject_mask_validates_inputs(self) -> None:
        with self.assertRaises(ValueError):
            cgr_enter.bh_reject_mask([0.01, float("nan")], q=0.05)
        with self.assertRaises(ValueError):
            cgr_enter.bh_reject_mask([0.01, 1.5], q=0.05)

    def test_v020_delegated_primitives_both_backends(self) -> None:
        cut = cgr_enter.cutoff_stability_certificate([5.0, 4.0, 1.0, 0.5], top_k=2, perturbation_radius=1.0)
        self.assertTrue(cut.value.certified_stable)
        ss = cgr_enter.seesaw_coloc_power_budget(n_gwas=100000, n_eqtl=150, r2_gwas=1e-3, r2_eqtl=0.02)
        self.assertFalse(ss.value.seesaw_adequate)
        rng = np.random.default_rng(7)
        seq = cgr_enter.kl_chernoff_sequential_pvalue(0.0, lambda r: float(r.standard_normal()), rng=rng, alpha=0.05, max_draws=500)
        self.assertTrue(seq.value.stopped_early)


if __name__ == "__main__":
    unittest.main()
