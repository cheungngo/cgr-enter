"""Comprehensive v4.0.0 regression test suite covering Sprints S0-S4 (28 test cases)."""

from __future__ import annotations

import dataclasses
import json
import math
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

import cgr_enter
from cgr_enter.ast_guard import lint_file, lint_python_source
from cgr_enter.colab_compat import build_ledger_from_config, run_config_audit
from cgr_enter.cones import (
    Compartment,
    DomainCone,
    MolecularLayer,
    Polarity,
    Stage,
    TypedEffect,
    compartments_compatible,
    harmonise_alleles,
    pool_typed_effects,
    sign_consistency_audit,
)
from cgr_enter.cutoffs import (
    PLATFORM_RAW_PROBES,
    check_legend_mapping_parity,
    check_probe_manifest,
    finite_depth_rbo,
    normalized_kendall_distance,
)
from cgr_enter.geometry import cross_ancestry_jaccard_nulls, rank1_effect_factorization_test
from cgr_enter.governance import (
    AuditFailure,
    GovernanceLedger,
    dumps_strict,
    merkle_sha256_directory,
    verify_ledger,
)
from cgr_enter.hierarchical import (
    bonferroni_family_p,
    coloc_power_check,
    effective_num_tests_liji,
    two_level_bb_select,
)
from cgr_enter.lifted import (
    BAR_INCREMENT,
    GeneticTier,
    LiftedValue,
    MissingReason,
    PromotionStatus,
    check_h1_to_h2_promotion,
)
from cgr_enter.live_checks import run_live_checks
from cgr_enter.meta import (
    acat_combine,
    acat_from_logp,
    acat_from_z,
    community_preserving_rewiring_null,
    estimate_sigma_op_bound,
    frame_perturbed_stouffer,
    wpm_locus_sensitivity_audit,
)
from cgr_enter.spatial import (
    clipped_voronoi_weights,
    huber_l1000_reversal,
    huber_voronoi_regression,
)


def _write_minimal_config(cfg_path: Path, caches: dict) -> None:
    import yaml

    payload = {
        "study_id": "TEST_V4",
        "version": "4.0.0",
        "root_anchor": "00_Studies",
        "lockfile": "cache_manifest.lock.json",
        "sidecar_cache": ".cgr_hash_cache.json",
        "caches": caches,
    }
    cfg_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


class TestGovernanceV4(unittest.TestCase):
    def test_01_strict_audit_fails_on_missing_lockfile(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            out = Path(td) / "out"
            root.mkdir()
            (root / "a.txt").write_text("hello", encoding="utf-8")
            cfg = Path(td) / "cfg.yaml"
            _write_minimal_config(cfg, {"a": {"path": "a.txt", "expected_external": False}})
            with self.assertRaises(AuditFailure):
                run_config_audit(cfg, root, out, strict=True)

    def test_02_strict_audit_fails_on_new_unpinned(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            out = Path(td) / "out"
            root.mkdir()
            (root / "a.txt").write_text("hello", encoding="utf-8")
            (root / "b.txt").write_text("world", encoding="utf-8")
            cfg = Path(td) / "cfg.yaml"
            _write_minimal_config(cfg, {"a": {"path": "a.txt", "expected_external": False}})
            ledger, _ = build_ledger_from_config(cfg, root, full_verify=True)
            lock_p = ledger.write_lockfile(out / "cache_manifest.lock.json")
            _write_minimal_config(
                cfg,
                {
                    "a": {"path": "a.txt", "expected_external": False},
                    "b": {"path": "b.txt", "expected_external": False},
                },
            )
            with self.assertRaises(AuditFailure):
                run_config_audit(cfg, root, out, lock_path=lock_p, strict=True)

    def test_03_live_checks_fail_closed_unknown_and_missing_required(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            (root / "a.txt").write_text("ok", encoding="utf-8")
            ledger = GovernanceLedger(study_id="S", version="4.0.0", root_dir=root)
            ledger.register_cache("a", "a.txt", expected_external=False)
            ledger.register_cache("req_absent", "absent.parquet", expected_external=False)
            specs = {
                "a": {"path": "a.txt", "expected_external": False, "live_check": "nonexistent_check"},
                "req_absent": {
                    "path": "absent.parquet",
                    "expected_external": False,
                    "live_check": "parquet_nonempty_rows",
                },
            }
            res = run_live_checks(ledger, specs, strict=False)
            by_name = {r["cache"]: r["status"] for r in res}
            self.assertEqual(by_name["a"], "FAIL")
            self.assertEqual(by_name["req_absent"], "FAIL")
            with self.assertRaises(AuditFailure):
                run_live_checks(ledger, specs, strict=True)

    def test_04_path_traversal_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            (Path(td) / "secret.txt").write_text("secret", encoding="utf-8")
            ledger = GovernanceLedger(study_id="S", version="4.0.0", root_dir=root)
            with self.assertRaises(AuditFailure):
                ledger.register_cache("escape", "../secret.txt")

    def test_05_unlisted_file_in_directory_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "dir_cache"
            d.mkdir()
            (d / "good.txt").write_text("1", encoding="utf-8")
            (d / "sneaky.txt").write_text("2", encoding="utf-8")
            with self.assertRaises(AuditFailure):
                merkle_sha256_directory(d, ["good.txt"], reject_unlisted=True)

    def test_06_write_lockfile_refuses_overwrite_without_force(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            (root / "a.txt").write_text("1", encoding="utf-8")
            ledger = GovernanceLedger(study_id="S", version="4.0.0", root_dir=root)
            ledger.register_cache("a", "a.txt")
            lp = Path(td) / "cache_manifest.lock.json"
            ledger.write_lockfile(lp)
            with self.assertRaises(AuditFailure):
                ledger.write_lockfile(lp, force=False)
            ledger.write_lockfile(lp, force=True)
            backups = list(Path(td).glob("cache_manifest.lock.json.bak.*"))
            self.assertEqual(len(backups), 1)

    def test_07_verify_ledger_detects_dropped_and_downgraded_and_config_drift(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            out = Path(td) / "out"
            root.mkdir()
            (root / "a.txt").write_text("alpha", encoding="utf-8")
            cfg = Path(td) / "cfg.yaml"
            _write_minimal_config(cfg, {"a": {"path": "a.txt", "expected_external": False}})
            ledger, _ = build_ledger_from_config(cfg, root, full_verify=True)
            lp = ledger.write_lockfile(out / "cache_manifest.lock.json")
            res = run_config_audit(cfg, root, out, lock_path=lp, strict=True)
            ver_ok = verify_ledger(Path(res["manifest"]), lp, root, config_path=cfg)
            self.assertTrue(ver_ok["passed"])
            cfg.write_text(cfg.read_text(encoding="utf-8") + "\n# tamper\n", encoding="utf-8")
            ver_bad = verify_ledger(Path(res["manifest"]), lp, root, config_path=cfg)
            self.assertFalse(ver_bad["passed"])
            m_data = json.loads(Path(res["manifest"]).read_text(encoding="utf-8"))
            m_data["caches"][0]["status"] = "PENDING_EXTERNAL"
            Path(res["manifest"]).write_text(json.dumps(m_data), encoding="utf-8")
            ver_downgrade = verify_ledger(Path(res["manifest"]), lp, root)
            self.assertFalse(ver_downgrade["passed"])

    def test_08_strict_json_nested_dataclass_lifted_and_forbids_nan(self) -> None:
        @dataclasses.dataclass
        class Wrapper:
            val: LiftedValue

        s = dumps_strict(Wrapper(val=LiftedValue.missing(MissingReason.LOW_COVERAGE)))
        parsed = json.loads(s)
        self.assertTrue(parsed["val"]["is_missing"])
        with self.assertRaises(ValueError):
            dumps_strict({"bad": float("nan")})

    def test_09_parquet_schema_columns_check(self) -> None:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest('pyarrow optional extra not installed')
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "root"
            root.mkdir()
            pq_path = root / "net.parquet"
            table = pa.table({"gene_a": ["A", "B"], "gene_b": ["C", "D"], "score": [500, 700]})
            pq.write_table(table, pq_path)
            ledger = GovernanceLedger(study_id="S", version="4.0.0", root_dir=root)
            ledger.register_cache("net", "net.parquet")
            specs_ok = {
                "net": {
                    "path": "net.parquet",
                    "live_check": "parquet_schema_columns",
                    "required_columns": ["gene_a", "score"],
                }
            }
            res_ok = run_live_checks(ledger, specs_ok, strict=True)
            self.assertEqual(res_ok[0]["status"], "PASS")
            specs_bad = {
                "net": {
                    "path": "net.parquet",
                    "live_check": "parquet_schema_columns",
                    "required_columns": ["gene_a", "missing_col"],
                }
            }
            res_bad = run_live_checks(ledger, specs_bad, strict=False)
            self.assertEqual(res_bad[0]["status"], "FAIL")


class TestMetaAndAcatV4(unittest.TestCase):
    def test_10_acat_from_z_extreme_50_strict_json(self) -> None:
        res = acat_from_z([50.0, 2.0])
        self.assertTrue(math.isfinite(res["log_p_meta"]) and res["log_p_meta"] < -1000.0)
        js = dumps_strict(res)
        self.assertIn("M2.ACAT@v4", js)

    def test_11_acat_from_logp_high_T_precision(self) -> None:
        res = acat_from_logp([math.log(1e-12)])
        rel_err = abs(res["p_meta"] - 1e-12) / 1e-12
        self.assertLess(rel_err, 1e-8)

    def test_12_acat_weight_validation_and_rubric(self) -> None:
        with self.assertRaises(ValueError):
            acat_combine([0.05, 0.1], weights=[-1.0, 2.0])
        res = acat_combine([0.01, 0.2])
        self.assertEqual(res["rubric"]["basis_id"], "M2.ACAT@v4")

    def test_13_frame_perturbed_stouffer_unbounded_flag_and_weyl_inequality(self) -> None:
        sig = np.array([[1.0, 0.3], [0.3, 1.0]])
        res = frame_perturbed_stouffer([2.5, 2.0], sigma_hat=sig, op_bound=None)
        self.assertEqual(res["deviation_flag"], "UNBOUNDED_SIGMA")
        # Verify corrected Proposition 3.1 algebra: 2 - sqrt(1+e) <= sqrt((1+e)/(1+2e)) for e in (0, 1)
        for eps in np.linspace(1e-4, 0.99, 200):
            lhs = 2.0 - math.sqrt(1.0 + eps)
            rhs = math.sqrt((1.0 + eps) / (1.0 + 2.0 * eps))
            self.assertLessEqual(lhs, rhs + 1e-12)

    def test_14_block_bootstrap_sigma_lolo_and_besag_clifford(self) -> None:
        rng = np.random.default_rng(7)
        mat = rng.normal(size=(60, 4))
        blocks = np.repeat(np.arange(12), 5)
        sig_hat, op_bound = estimate_sigma_op_bound(mat, n_boot=50, block_ids=blocks, seed=11)
        self.assertEqual(sig_hat.shape, (4, 4))
        self.assertTrue(op_bound > 0.0)

        M = np.diag([10.0, 1.0, 1.0, 1.0, 1.0])
        lolo = wpm_locus_sensitivity_audit(M, gene_names=[f"G{i}" for i in range(5)], k=1, lolo_top_m=3)
        self.assertGreater(lolo["eta_k_excess_over_uniform"], 0.0)
        self.assertIsNotNone(lolo["lolo_top_locus"])

        edges = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (2, 6)]
        blocks_g = [0, 0, 0, 0, 1, 1, 1, 1]
        rew = community_preserving_rewiring_null(
            edges=edges,
            block_labels=blocks_g,
            score_fn=lambda es: float(sum(1 for u, v in es if u in {0, 4} or v in {0, 4})),
            n_draws=20,
            seed=3,
        )
        self.assertEqual(rew["n_draws"], 20)
        self.assertTrue(0.0 < rew["p_empirical"] <= 1.0)


class TestSpatialAndL1000V4(unittest.TestCase):
    def test_15_ordered_voronoi_5000_spots_fast_and_aligned(self) -> None:
        rng = np.random.default_rng(42)
        coords = rng.uniform(0.0, 100.0, size=(5000, 2))
        sections = np.zeros(5000, dtype=int)
        t0 = time.perf_counter()
        res = clipped_voronoi_weights(coords, section_ids=sections)
        dt = time.perf_counter() - t0
        self.assertLess(dt, 5.0)
        self.assertEqual(res.weights.shape, (5000,))
        self.assertAlmostEqual(float(np.sum(res.weights)), 1.0, places=9)

    def test_16_per_section_percolation_and_required_section_ids(self) -> None:
        rng = np.random.default_rng(1)
        coords = rng.uniform(0.0, 10.0, size=(40, 2))
        with self.assertRaises(ValueError):
            clipped_voronoi_weights(coords, section_ids=None)  # type: ignore[arg-type]
        sections = np.array(["S1"] * 20 + ["S2"] * 20)
        res = clipped_voronoi_weights(coords, section_ids=sections)
        self.assertEqual(set(res.percolation_by_section.keys()), {"S1", "S2"})

    def test_17_duplicate_coords_rejected_and_outside_excluded_from_kish(self) -> None:
        coords = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        with self.assertRaises(ValueError):
            clipped_voronoi_weights(coords, section_ids=np.zeros(5, dtype=int))
        from shapely.geometry import box

        poly = box(0.0, 0.0, 10.0, 10.0)
        pts = np.array(
            [[1.0, 1.0], [2.0, 8.0], [8.0, 2.0], [8.0, 8.0], [5.0, 5.0], [50.0, 50.0]]
        )
        res = clipped_voronoi_weights(
            pts, section_ids=np.zeros(6, dtype=int), tissue_polygons_by_section={0: poly}, strict_polygon=False
        )
        self.assertEqual(res.n_outside_polygon, 1)
        self.assertEqual(int(np.sum(res.weights > 0)), 5)

    def test_18_huber_voronoi_cr2_bell_mccaffrey_and_wild_bootstrap(self) -> None:
        rng = np.random.default_rng(123)
        n_clusters = 8
        per_c = 15
        n = n_clusters * per_c
        coords = rng.uniform(0.0, 10.0, size=(n, 2))
        clusters = np.repeat(np.arange(n_clusters), per_c)
        x = rng.normal(size=(n, 1))
        u = rng.normal(0.0, 0.3, size=n_clusters)[clusters]
        y = 0.5 + 1.2 * x[:, 0] + u + rng.normal(0.0, 0.5, size=n)
        res = huber_voronoi_regression(
            coords=coords,
            X=x,
            y=y,
            cluster_ids=clusters,
            section_ids=clusters,
            use_voronoi_weights=True,
            n_wild_boot=99,
            seed=9,
        )
        self.assertTrue(res["df_bm"][1] > 0.0)
        self.assertTrue(0.0 < res["p_wild_boot_t"][1] <= 1.0)
        self.assertAlmostEqual(res["theta_hv"][1], 1.2, delta=0.4)

    def test_19_l1000_cmap_compound_null_and_raised_defaults(self) -> None:
        rng = np.random.default_rng(5)
        disease = {f"G{i}": 1.0 for i in range(6)}
        drug = {f"G{i}": -2.5 for i in range(6)}
        null_profs = [{f"G{i}": float(rng.normal()) for i in range(6)} for _ in range(40)]
        res = huber_l1000_reversal(drug, disease, compound_null_profiles=null_profs, seed=1)
        self.assertEqual(res["null_type"], "compound_library_empirical")
        self.assertLess(res["score_hv"].value, 0.0)
        res_small = huber_l1000_reversal(
            {"G0": -2.0, "G1": -2.0, "G2": -2.0}, {"G0": 1.0, "G1": 1.0, "G2": 1.0}
        )
        self.assertTrue(res_small["score_hv"].is_missing)


class TestConesHierarchicalGeometryV4(unittest.TestCase):
    def test_20_harmonise_alleles_allele_set_first_and_eaf_flip(self) -> None:
        cone = DomainCone(
            Compartment.CNS_FRONTAL_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.EQTL
        )
        # Reference A/T vs incoming A/G -> MUST be dropped as allele mismatch before palindrome logic
        ref = TypedEffect("G1", 0.2, 0.05, 1e-4, cone, "SCZ", "EUR", "GRCh38", variant_id="rs1", effect_allele="A", other_allele="T", eaf=0.2)
        bad = TypedEffect("G1", 0.2, 0.05, 1e-4, cone, "SCZ", "EUR", "GRCh38", variant_id="rs1", effect_allele="A", other_allele="G", eaf=0.2)
        with self.assertRaises(ValueError):
            harmonise_alleles([ref, bad])
        # Strand-flipped + swapped: ref C/A vs incoming T/G -> beta flips and EAF flips
        ref2 = TypedEffect("G1", 0.3, 0.05, 1e-6, cone, "SCZ", "EUR", "GRCh38", variant_id="rs2", effect_allele="C", other_allele="A", eaf=0.25)
        sw = TypedEffect("G1", 0.3, 0.05, 1e-6, cone, "SCZ", "EUR", "GRCh38", variant_id="rs2", effect_allele="T", other_allele="G", eaf=0.25)
        kept2, n_flip2 = harmonise_alleles([ref2, sw])
        self.assertEqual(n_flip2, 1)
        self.assertAlmostEqual(kept2[1].beta, -0.3)
        self.assertAlmostEqual(kept2[1].eaf, 0.75)

    def test_21_typed_effect_requires_variant_id_and_validates_bounds(self) -> None:
        cone = DomainCone(
            Compartment.CNS_FRONTAL_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.EQTL
        )
        with self.assertRaises(ValueError):
            TypedEffect("G1", 0.1, 0.02, 1e-5, cone, "SCZ", "EUR", "GRCh38", variant_id=None, effect_scale="VARIANT_LEVEL")
        with self.assertRaises(ValueError):
            TypedEffect("G1", 0.1, 0.02, 1.5, cone, "SCZ", "EUR", "GRCh38", variant_id="rs1", effect_scale="VARIANT_LEVEL")

    def test_22_pool_typed_effects_gls_conflict_and_cross_layer_acat(self) -> None:
        c_var = DomainCone(
            Compartment.CNS_FRONTAL_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.EQTL
        )
        c_tx = DomainCone(
            Compartment.CNS_FRONTAL_CORTEX, Stage.ADULT, Polarity.DISEASE_LIABILITY, MolecularLayer.TWAS
        )
        e1 = TypedEffect("G1", 0.2, 0.05, 1e-4, c_var, "SCZ", "EUR", "GRCh38", variant_id="rs1", effect_allele="A", other_allele="G")
        e2 = TypedEffect("G1", 0.25, 0.06, 1e-5, c_var, "SCZ", "EUR", "GRCh38", variant_id="rs1", effect_allele="A", other_allele="G")
        with self.assertRaises(ValueError):
            pool_typed_effects([e1, e2], model="RE_PM_HKSJ", corr_matrix=np.eye(2))
        e_eqtl_g = TypedEffect("G1", 0.2, 0.05, 1e-4, c_var, "SCZ", "EUR", "GRCh38", effect_scale="GENE_LEVEL")
        e_tx = TypedEffect("G1", 0.4, 0.1, 1e-4, c_tx, "SCZ", "EUR", "GRCh38", effect_scale="GENE_LEVEL")
        res = pool_typed_effects([e_eqtl_g, e_tx], allow_layer_cascade=True)
        self.assertTrue(res.pooled_beta.is_missing)  # Never pools betas across layers
        self.assertFalse(res.pooled_p.is_missing)

    def test_23_basal_ganglia_containment_and_sign_consistency(self) -> None:
        self.assertEqual(Compartment.CNS_BASAL_GANGLIA.value, "UBERON:0002420")
        self.assertTrue(
            compartments_compatible(
                Compartment.CNS_FRONTAL_CORTEX, Compartment.CNS_CORTEX, allow_containment=True
            )
        )
        audit = sign_consistency_audit([-0.3, -0.25], [0.08, 0.07], expected_sign=1, n_mc=500, seed=1)
        self.assertEqual(audit["observed_sign_product"], 1)
        self.assertLess(audit["prob_discordant_with_expected"], 0.05)

    def test_24_hierarchical_arbitrary_bonferroni_liji_cap_and_coloc_priors(self) -> None:
        self.assertAlmostEqual(bonferroni_family_p([0.02, 0.05]), 0.04)
        fams = {"F1": [0.001, 0.002], "F2": [0.5, 0.8]}
        res = two_level_bb_select(fams, q1=0.05, q2=0.05, dependence="ARBITRARY")
        self.assertEqual(res["family_screen_method"], "bonferroni")
        with self.assertRaises(ValueError):
            two_level_bb_select(fams, block_screen_pvals={"F1": 0.001})
        bad_ld = np.array([[1.0, 0.9, 0.9], [0.9, 1.0, -0.9], [0.9, -0.9, 1.0]])
        lj = effective_num_tests_liji(bad_ld)
        self.assertTrue(lj["indefinite_ld_flag"])
        self.assertLessEqual(lj["m_eff"], 3.0)
        cp = coloc_power_check(pp_h3=0.05, pp_h4=0.90, p1=1e-4, p2=1e-4, p12=1e-5)
        self.assertEqual(cp["priors"]["p12"], 1e-5)

    def test_25_geometry_explicit_n_and_weighted_rank1_als(self) -> None:
        with self.assertRaises(TypeError):
            cross_ancestry_jaccard_nulls(np.ones((5, 3)), {"EUR": np.eye(3)}, {"EUR": np.ones(5)})  # type: ignore[call-arg]
        rng = np.random.default_rng(0)
        u = np.array([2.0, 1.5, -1.0, 0.5, -2.0])
        v = np.array([1.0, 0.8, 0.6])
        B = np.outer(u, v) + rng.normal(0.0, 0.05, size=(5, 3))
        SE = np.full((5, 3), 0.1)
        r1 = rank1_effect_factorization_test(B, SE, n_boot=30, seed=4)
        self.assertGreater(r1["rank1_variance_frac"], 0.9)


class TestLiftedAstCutoffsV4(unittest.TestCase):
    def test_26_lifted_h0_cohort_replication_heidi_snps_and_bar_lock(self) -> None:
        self.assertEqual(BAR_INCREMENT, 0)
        self.assertEqual(cgr_enter.ENTER_CORE_COMPAT["bar_increment"], 0)
        res_h0 = check_h1_to_h2_promotion(
            f_stat=30.0,
            p_heidi=0.5,
            pp_h4=0.95,
            cone_compatible=True,
            association_passed=False,
            n_heidi_snps=10,
            gene="SLC38A3",
        )
        self.assertEqual(res_h0.genetic_tier, GeneticTier.H0_NO_EVIDENCE)
        res_norep = check_h1_to_h2_promotion(
            f_stat=30.0,
            p_heidi=0.4,
            pp_h4=0.95,
            cone_compatible=True,
            association_passed=True,
            n_heidi_snps=10,
            gene="SLC38A3",
            replicated_in={"UKB"},
        )
        self.assertEqual(res_norep.promotion_status, PromotionStatus.UNDETERMINED)
        with self.assertRaises(TypeError):
            check_h1_to_h2_promotion(
                f_stat=30.0,
                p_heidi=0.5,
                pp_h4=0.9,
                cone_compatible=0.5,  # type: ignore[arg-type]
                association_passed=True,
                n_heidi_snps=5,
                gene="GENE_X",
            )

    def test_27_ast_guard_extended_rules_and_notebook_cell0(self) -> None:
        src = (
            "a = d.get('x', 0)\n"
            "b = val or 0\n"
            "c = np.nansum(arr)\n"
            "d2 = df.fill_nan(0)\n"
            "ok = (\n"
            "    d.get('y', 0)  # enter: allow-zero-fill reason=count\n"
            ")\n"
        )
        viols = lint_python_source(src)
        codes = {v.code for v in viols}
        self.assertIn("BANNED_GET_DEFAULT_ZERO", codes)
        self.assertIn("BANNED_OR_ZERO_FALLBACK", codes)
        self.assertIn("BANNED_NANSUM", codes)
        self.assertIn("BANNED_FILLNA_ZERO", codes)
        self.assertEqual(len(viols), 4)

        with tempfile.TemporaryDirectory() as td:
            nb = Path(td) / "t.ipynb"
            nb.write_text(
                json.dumps(
                    {
                        "cells": [
                            {"cell_type": "code", "source": ["%%bash\necho hi\n"]},
                            {"cell_type": "code", "source": ["x = df.fillna(0)\n"]},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            nb_v = lint_file(nb)
            self.assertEqual(len(nb_v), 1)
            self.assertEqual(nb_v[0].cell_index, 1)

    def test_28_cutoffs_kendall_rbo_epicv2_and_legend_parity(self) -> None:
        kd = normalized_kendall_distance([1.0, 2.0, 2.0, 4.0], [1.0, 3.0, 2.0, 4.0])
        self.assertFalse(kd.is_missing)
        with self.assertRaises(ValueError):
            finite_depth_rbo(["A", "A", "B"], ["A", "B", "C"])
        self.assertEqual(PLATFORM_RAW_PROBES["EPICv2"]["raw_probes"], 936_990)
        self.assertEqual(PLATFORM_RAW_PROBES["EPICv2"]["unique_loci"], 930_000)
        chk = check_probe_manifest(n_probes=936_990, platform="EPICv2")
        self.assertTrue(chk["passed"])
        par = check_legend_mapping_parity({"A": 1, "B": 2}, {"A": 1, "B": 2})
        self.assertTrue(par["passed"])


if __name__ == "__main__":
    unittest.main()
