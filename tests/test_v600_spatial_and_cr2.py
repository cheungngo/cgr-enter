"""v6.0.0 Spatial Voronoi Area Accounting, Low-Rank vs Dense CR2 & Paired Bootstrap Tests."""

from __future__ import annotations

import unittest

import numpy as np
from shapely.geometry import Polygon

from cgr_enter import (
    CR2ComputationMode,
    FitStatus,
    MissingReason,
    PairedInferenceMethod,
    clipped_voronoi_weights,
    huber_voronoi_regression,
    paired_donor_bootstrap_fdr,
    stable_seed,
    wild_cluster_bootstrap_paired,
)


class TestV600SpatialAndCR2(unittest.TestCase):
    def test_low_rank_cr2_exact_agreement_with_dense_reference(self) -> None:
        rng = np.random.default_rng(77)
        n_donors = 7
        per_donor = 30
        n = n_donors * per_donor
        donors = np.repeat([f"D{i}" for i in range(n_donors)], per_donor)
        coords = rng.uniform(0.0, 10.0, size=(n, 2))
        X = np.column_stack([rng.normal(size=n), rng.normal(size=n), rng.normal(size=n)])
        re = np.repeat(rng.normal(scale=0.5, size=n_donors), per_donor)
        y = 1.2 * X[:, 0] - 0.6 * X[:, 1] + 0.3 * X[:, 2] + re + rng.normal(scale=0.4, size=n)

        res_lr = huber_voronoi_regression(
            coords,
            X,
            y,
            cluster_ids=donors,
            section_ids=donors,
            cr2_mode=CR2ComputationMode.LOW_RANK_EXACT,
            n_wild_boot=0,
        )
        res_dense = huber_voronoi_regression(
            coords,
            X,
            y,
            cluster_ids=donors,
            section_ids=donors,
            cr2_mode=CR2ComputationMode.DENSE_REFERENCE,
            n_wild_boot=0,
        )

        self.assertEqual(res_lr["fit_status"], FitStatus.CONVERGED.value)
        np.testing.assert_allclose(res_lr["theta_hv"], res_dense["theta_hv"], rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            [v.value for v in res_lr["se_hv"]],
            [v.value for v in res_dense["se_hv"]],
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(res_lr["df_bm"], res_dense["df_bm"], rtol=1e-8, atol=1e-8)

    def test_non_convergence_refuses_inference(self) -> None:
        rng = np.random.default_rng(9)
        n = 60
        donors = np.repeat([f"D{i}" for i in range(6)], 10)
        coords = rng.uniform(0.0, 10.0, size=(n, 2))
        X = rng.normal(size=(n, 2))
        y = 2.0 * X[:, 0] + rng.standard_cauchy(size=n) * 10.0
        res = huber_voronoi_regression(
            coords,
            X,
            y,
            cluster_ids=donors,
            section_ids=donors,
            max_iter=1,
            tol=1e-15,
            require_convergence=True,
            n_wild_boot=0,
        )
        if not res["converged"]:
            self.assertEqual(res["fit_status"], FitStatus.NONCONVERGED.value)
            self.assertTrue(res["p_hv"][1].is_missing)
            self.assertIn(MissingReason.NONCONVERGED, res["p_hv"][1].reasons)

    def test_zero_se_degeneracy_refused_without_floor(self) -> None:
        res = wild_cluster_bootstrap_paired([2.0, 2.0, 2.0, 2.0, 2.0, 2.0], n_boot=200, seed=7)
        self.assertTrue(res["p_boot"].is_missing)
        self.assertIn(MissingReason.ZERO_STANDARD_ERROR, res["p_boot"].reasons)
        self.assertTrue(res["t_stat"].is_missing)

    def test_exact_enumeration_small_donors_and_donor_id_validation(self) -> None:
        diffs = [1.5, 2.1, 1.8, 2.4, 1.9, 2.2]
        res = wild_cluster_bootstrap_paired(
            diffs,
            donor_ids=["A", "B", "C", "D", "E", "F"],
            method=PairedInferenceMethod.EXACT_SIGN_RANDOMIZATION,
        )
        self.assertEqual(res["bootstrap_method"], PairedInferenceMethod.EXACT_SIGN_RANDOMIZATION.value)
        self.assertAlmostEqual(float(res["p_boot"].value), 2.0 / 64.0, places=12)

        with self.assertRaises(ValueError):
            wild_cluster_bootstrap_paired(diffs, donor_ids=["A", "A", "C", "D", "E", "F"])

    def test_order_invariant_seeds_in_paired_donor_bootstrap_fdr(self) -> None:
        d1 = {
            "FEAT_A": [1.8, 2.1, 1.9, 2.4, 2.0, 2.2, 1.7, 2.3, 1.95, 2.05, 1.85, 2.15, 2.0],
            "FEAT_B": [0.1, -0.2, 0.15, -0.1, 0.05, -0.05, 0.2, -0.15, 0.0, 0.1, -0.1, 0.05, -0.05],
        }
        d2 = {"FEAT_B": d1["FEAT_B"], "FEAT_A": d1["FEAT_A"]}
        r1 = {r["feature"]: r for r in paired_donor_bootstrap_fdr(d1, n_boot=400, seed=42)}
        r2 = {r["feature"]: r for r in paired_donor_bootstrap_fdr(d2, n_boot=400, seed=42)}
        self.assertEqual(r1["FEAT_A"]["p_boot"].value, r2["FEAT_A"]["p_boot"].value)
        self.assertEqual(r1["FEAT_B"]["p_boot"].value, r2["FEAT_B"]["p_boot"].value)
        self.assertEqual(stable_seed(42, "study", "FEAT_A"), stable_seed(42, "study", "FEAT_A"))
        self.assertNotEqual(stable_seed(42, "study", "FEAT_A"), stable_seed(42, "study", "FEAT_B"))

    def test_voronoi_area_accounting(self) -> None:
        xs, ys = np.meshgrid(np.linspace(0.5, 9.5, 5), np.linspace(0.5, 9.5, 5))
        coords = np.column_stack([xs.ravel(), ys.ravel()])
        sec = np.array(["S1"] * len(coords))
        boundary = Polygon([(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)])
        res = clipped_voronoi_weights(coords, section_ids=sec, tissue_polygons_by_section={"S1": boundary})
        self.assertAlmostEqual(res.observed_area_sum, 100.0, places=3)
        self.assertAlmostEqual(res.domain_area_sum, 100.0, places=3)
        self.assertFalse(res.area_relative_error.is_missing)
        self.assertLess(float(res.area_relative_error.value), 1e-6)


if __name__ == "__main__":
    unittest.main()
