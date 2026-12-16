"""Comprehensive v8.0.0 (ENTER-SIS 2.0) tests covering CGR-01..08, ENTER-103E benchmarks (E103-12..18, E103-23..24), Companion HTML, and CLI."""

from __future__ import annotations

import io
import json
from pathlib import Path
from contextlib import redirect_stdout
import tempfile
import unittest

import numpy as np
from scipy import sparse

import cgr_enter
from cgr_enter.cli import main as cli_main
from cgr_enter.companion_report import CompanionReportSections, render_companion_report_html
from cgr_enter.contradictions import (
    ContradictionEngine,
    GateCheckState,
    ModalObservation,
    TensionCategory,
    adjudicate_eight_axis,
)
from cgr_enter.donor_inference import (
    DonorManifestRecord,
    audit_donor_manifest,
    donor_cluster_interval,
    donor_influence_diagnostics,
    donor_paired_contrast,
    donor_weighted_contrast,
    effective_cluster_count,
    exact_donor_signflip_test,
)
from cgr_enter.lifted import BAR_INCREMENT
from cgr_enter.longitudinal_coexpr import (
    OrthogonalityClass,
    PersistenceEstimand,
    audit_coexpression,
    evaluate_persistence,
    tost_equivalence_test,
)
from cgr_enter.measurement_audit import (
    MeasurementClaimStatus,
    audit_expression_floor,
    audit_probe_annotations,
    audit_reference_versions,
    build_measurement_concordance_report,
)
from cgr_enter.singlecell_audit import (
    RAW_LIBRARY_SIZE_MISSING,
    DetectedScale,
    LibrarySizeStatus,
    ReferenceValidationStatus,
    assign_compartment_operational,
    audit_expression_scale,
    reconstruct_library_size,
)
from cgr_enter.spatial_v2 import (
    ConditionLabel,
    SpatialNullModel,
    assess_spatial_claims,
    build_visium_hex_graph,
    compute_confounder_sensitivity_surface,
    parse_spatial_condition,
    run_spatial_null_test,
    sparse_bivariate_morans_i,
)


class TestCGR01AndCGR02SingleCellAudit(unittest.TestCase):
    def test_cgr01_detects_raw_vs_log_vs_double_log_and_refuses_expm1(self) -> None:
        raw = np.array([[0, 5, 12, 0], [3, 0, 25, 1], [10, 4, 0, 8]], dtype=np.float64)
        a_raw = audit_expression_scale(raw, declared_scale="raw_counts")
        self.assertEqual(a_raw.detected_scale, DetectedScale.RAW_COUNTS)
        self.assertEqual(a_raw.library_size_status, LibrarySizeStatus.OBSERVED_RAW)
        lib_raw = reconstruct_library_size(raw, scale_audit=a_raw)
        self.assertTrue(all(not x.is_missing for x in lib_raw))
        self.assertEqual(tuple(x.value for x in lib_raw), (17.0, 29.0, 22.0))

        log_norm = np.log1p(raw * 100.0)
        a_log = audit_expression_scale(log_norm, declared_scale="log_normalized")
        self.assertEqual(a_log.detected_scale, DetectedScale.LOG_NORMALIZED)
        self.assertEqual(a_log.library_size_status, LibrarySizeStatus.MISSING)
        self.assertEqual(a_log.raw_library_size_label, RAW_LIBRARY_SIZE_MISSING)
        lib_log = reconstruct_library_size(log_norm, scale_audit=a_log)
        self.assertTrue(all(x.is_missing for x in lib_log))

        double_log = np.log1p(log_norm)
        a_dbl = audit_expression_scale(double_log, declared_scale="log_normalized")
        self.assertEqual(a_dbl.detected_scale, DetectedScale.DOUBLE_LOG_TRANSFORMED)
        self.assertTrue(a_dbl.double_transformation_risk)
        self.assertEqual(a_dbl.raw_library_size_label, RAW_LIBRARY_SIZE_MISSING)

    def test_cgr02_compartment_operational_label_missing_marker_and_leakage(self) -> None:
        expr = {
            "GATA3": [2.0, 1.5, 0.0, 2.2],
            "IL7R": [1.8, 0.0, 1.2, 2.0],
            "CD3D": [0.0, 0.0, 2.5, 0.0],
            "CYSLTR1": [1.0, 0.2, 0.0, 1.5],
            "KLRB1": [1.2, 0.0, 0.0, 1.4],
        }
        # Clean assignment -> MARKER_DEFINED_ILC2_LIKE
        res = assign_compartment_operational(
            expr,
            compartment_name="ILC2",
            required_positive_markers=("GATA3", "IL7R"),
            required_negative_markers=("CD3D",),
            tested_outcome_genes=("CYSLTR1",),
            competing_gates={"NK_LIKE": {"positive": ("KLRB1",), "negative": ("CD3D",)}},
        )
        self.assertTrue(res.valid)
        self.assertEqual(res.operational_label, "MARKER_DEFINED_ILC2_LIKE")
        self.assertEqual(res.n_assigned_cells, 2)
        self.assertIn("NK_LIKE", res.competing_labels)
        self.assertIn("COMPETING_LABEL_OVERLAP", res.ambiguity_flags)
        self.assertEqual(res.reference_validation_status, ReferenceValidationStatus.UNVALIDATED_OPERATIONAL)

        # Missing required marker -> rejected (never zero-filled)
        res_missing = assign_compartment_operational(
            expr,
            compartment_name="ILC2",
            required_positive_markers=("GATA3", "PTGDR2"),
            required_negative_markers=("CD3D",),
        )
        self.assertFalse(res_missing.valid)
        self.assertIn("PTGDR2", res_missing.missing_required_markers)

        # Outcome leakage -> rejected
        res_leak = assign_compartment_operational(
            expr,
            compartment_name="ILC2",
            required_positive_markers=("GATA3", "CYSLTR1"),
            tested_outcome_genes=("CYSLTR1",),
        )
        self.assertFalse(res_leak.valid)
        self.assertIn("CYSLTR1", res_leak.outcome_leakage_markers)


class TestCGR03DonorInferenceAndBenchmarks(unittest.TestCase):
    def test_e103_13_donor_manifest_blocks_gsm_library_fallback(self) -> None:
        records = [
            DonorManifestRecord("GSE147424", "AD1", "V1", "AD1_LS", "GSM001", "LESIONAL", "VERIFIED"),
            DonorManifestRecord("GSE147424", "AD1", "V1", "AD1_NL", "GSM002", "NONLESIONAL", "VERIFIED"),
            DonorManifestRecord("GSE147424", "GSM003", "V1", "B3", "GSM003", "LESIONAL", "GSM_FALLBACK"),
        ]
        audit = audit_donor_manifest(records)
        self.assertFalse(audit.passed)
        self.assertEqual(audit.n_verified_donors, 1)
        self.assertEqual(audit.n_gsm_fallback_records, 1)
        self.assertIn("GSM003", audit.blocked_library_fallback_ids)
        self.assertIn("AD1", audit.repeated_measure_donors)

    def test_e103_14_and_e103_15_exact_signflip_floor_and_bootstrap_separation(self) -> None:
        # E103-15: D=4 positive donors -> exact 2^4=16 sign-flip floor = 1/16 = 0.0625
        diffs_4 = [0.8, 1.1, 0.6, 1.3]
        sf = exact_donor_signflip_test(diffs_4, alternative="greater")
        self.assertTrue(sf.exact)
        self.assertEqual(sf.n_configurations, 16)
        self.assertAlmostEqual(sf.min_attainable_p, 0.0625, places=12)
        self.assertAlmostEqual(sf.p_value, 0.0625, places=12)

        ci = donor_cluster_interval(diffs_4, n_bootstrap=1000, seed=7)
        self.assertFalse(ci.is_null_p_value)
        self.assertIsNotNone(ci.resolution_warning)
        self.assertLess(ci.bootstrap_tail_fraction, sf.min_attainable_p)

        # E103-14: Cell-level significance without donor support (ILC2-like single-donor dominance)
        donor_eff = {"D1": 2.4, "D2": 0.2, "D3": -0.3, "D4": 0.5, "D5": -0.1, "D6": 0.4}
        donor_cnt = {"D1": 34, "D2": 10, "D3": 9, "D4": 9, "D5": 9, "D6": 9}
        res = donor_weighted_contrast(donor_eff, donor_cnt, cell_level_p=0.0031, n_bootstrap=500, seed=11)
        self.assertFalse(res.donor_supported)
        self.assertTrue(res.pseudoreplication_flag)
        self.assertGreater(res.cell_weighted_estimate, res.equal_donor_estimate)
        self.assertAlmostEqual(res.influence.max_donor_weight, 34.0 / 80.0, places=6)
        self.assertTrue(any("SINGLE_DONOR_DOMINANCE" in f for f in res.influence.influence_flags))
        self.assertLess(effective_cluster_count(donor_cnt), 6.0)

        # Donor paired contrast also exposes influence diagnostics
        infl = donor_influence_diagnostics(donor_eff, donor_counts=donor_cnt)
        self.assertEqual(infl.dominant_donor_id, "D1")
        p_res = donor_paired_contrast(donor_eff, donor_counts=donor_cnt, n_bootstrap=300, seed=11)
        self.assertEqual(p_res.bar_increment, BAR_INCREMENT)


class TestCGR04AndCGR05LongitudinalCoexpression(unittest.TestCase):
    def test_e103_18_nonsignificance_is_not_stability_tost(self) -> None:
        # Wide-variance nonsignificant differences -> must NOT claim stability
        noisy_diffs = [0.25, -0.30, 0.40, -0.20, 0.15, -0.10]
        tost = tost_equivalence_test(noisy_diffs, lower_margin=0.15, alpha=0.05)
        self.assertGreaterEqual(tost.diff_p, 0.05)
        self.assertFalse(tost.equivalent)
        self.assertEqual(tost.status, "INCONCLUSIVE_NONSIGNIFICANT_NOT_STABLE")

        # Tight differences inside equivalence margin -> equivalent
        tight_diffs = [0.01, -0.02, 0.005, -0.01, 0.015, -0.005, 0.008, -0.004]
        tost_eq = tost_equivalence_test(tight_diffs, lower_margin=0.10, alpha=0.05)
        self.assertTrue(tost_eq.equivalent)
        self.assertEqual(tost_eq.status, "EQUIVALENT_WITHIN_MARGIN")

        # Persistence assessment separates detection from stability
        det = evaluate_persistence(PersistenceEstimand.DETECTED_AT_FOLLOWUP, followup_detected=True)
        self.assertTrue(det.supported)
        self.assertFalse(det.stability_established)
        self.assertFalse(det.treatment_causation_established)

        eq_bad = evaluate_persistence(
            PersistenceEstimand.EQUIVALENCE_WITHIN_MARGIN,
            tost_result=tost,
            has_longitudinal_pairing=True,
        )
        self.assertFalse(eq_bad.supported)
        self.assertFalse(eq_bad.stability_established)

    def test_cgr05_coexpression_audit_donor_tables_and_orthogonality(self) -> None:
        rng = np.random.default_rng(103)
        n_per_donor = 60
        donors = [f"D{i}" for i in range(6) for _ in range(n_per_donor)]
        a = rng.random(len(donors)) < 0.49
        # Independent draw for B -> near zero excess joint detection
        b = rng.random(len(donors)) < 0.76
        depth = rng.uniform(500, 3000, size=len(donors))

        audit = audit_coexpression(a, b, donors, gene_a_name="CYSLTR1", gene_b_name="PTGER4", depth=depth)
        self.assertEqual(audit.n_donors, 6)
        self.assertEqual(len(audit.donor_specific_contingency_tables), 6)
        self.assertAlmostEqual(
            audit.excess_joint_detection,
            audit.observed_joint_detection - audit.expected_joint_detection,
            places=12,
        )
        self.assertEqual(
            audit.functional_independence_status,
            OrthogonalityClass.FUNCTIONAL_INDEPENDENCE_NOT_TESTED.value,
        )
        self.assertNotEqual(audit.orthogonality_class, OrthogonalityClass.POSITIVE_COEXPRESSION)


class TestCGR06SpatialV2AndBenchmarks(unittest.TestCase):
    def test_e103_17_manifest_condition_parser_never_mislabels_nonlesional(self) -> None:
        manifest = {
            "AD01_NONLESIONAL_VISIUM": "NONLESIONAL",
            "AD01_LESIONAL_VISIUM": "LESIONAL",
            "HC01_SKIN": "HEALTHY",
        }
        p_nl = parse_spatial_condition("AD01_NONLESIONAL_VISIUM", manifest)
        self.assertTrue(p_nl.valid)
        self.assertEqual(p_nl.condition, ConditionLabel.NONLESIONAL)
        self.assertEqual(p_nl.source, "MANIFEST")

        # Even with explicit fallback enabled, NONLESIONAL must NEVER be misclassified as LESIONAL
        p_fb = parse_spatial_condition("Patient02_NONLESIONAL_slide", None, allow_filename_fallback=True)
        self.assertTrue(p_fb.valid)
        self.assertEqual(p_fb.condition, ConditionLabel.NONLESIONAL)

        # Without manifest and fallback disabled -> unresolved
        p_un = parse_spatial_condition("Patient02_NONLESIONAL_slide", None, allow_filename_fallback=False)
        self.assertFalse(p_un.valid)
        self.assertEqual(p_un.condition, ConditionLabel.UNKNOWN)

    def test_cgr06_sparse_csr_hex_graph_null_hierarchy_and_e103_16_surface(self) -> None:
        # Build 10x10 staggered Visium hex grid (100 spots)
        rows = []
        cols = []
        for r in range(10):
            for c in range(10):
                rows.append(r)
                cols.append(2 * c + (r % 2))
        graph = build_visium_hex_graph(rows, cols, k=6)
        self.assertIsInstance(graph.weights_csr, sparse.csr_matrix)
        self.assertEqual(graph.n_spots, 100)
        self.assertLessEqual(graph.nnz, 100 * 6)
        self.assertFalse(graph.disconnected_tissue)

        # E103-16: Both x and y driven purely by spatially smooth immune burden -> RAW significant, DEPTH+IMMUNE null
        rng = np.random.default_rng(2026)
        coords = graph.physical_coords
        immune = np.sin(coords[:, 0] / 3.0) + np.cos(coords[:, 1] / 3.0)
        depth = rng.normal(0.0, 1.0, size=100)
        x = 2.0 * immune + rng.normal(0.0, 0.3, size=100)
        y = 2.0 * immune + rng.normal(0.0, 0.3, size=100)

        i_raw = sparse_bivariate_morans_i(x, y, graph.weights_csr)
        self.assertGreater(i_raw, 0.3)

        surf = compute_confounder_sensitivity_surface(
            rows,
            cols,
            x,
            y,
            depth=depth,
            immune_burden=immune,
            k_values=(6, 12, 18, 24),
            n_perm=99,
            seed=42,
        )
        self.assertEqual(len(surf.cells), 12)  # 3 adjustments x 4 k values
        self.assertTrue(surf.composition_confounded)
        self.assertFalse(surf.multiscale_robust)

        # Test all 5 spatial null models
        layers = ["epidermis" if r < 5 else "dermis" for r in rows]
        for mode in SpatialNullModel:
            if mode is SpatialNullModel.PAIRED_DONOR:
                res = run_spatial_null_test(
                    x, y, graph, null_model=mode, paired_donor_diffs=[0.04, 0.05, 0.03, 0.02, 0.06], n_perm=49
                )
            elif mode is SpatialNullModel.LAYER_STRATIFIED:
                res = run_spatial_null_test(x, y, graph, null_model=mode, layers=layers, n_perm=49)
            elif mode is SpatialNullModel.COVARIATE_CONDITIONAL:
                res = run_spatial_null_test(
                    x, y, graph, null_model=mode, covariates=np.column_stack([depth, immune]), n_perm=49
                )
            else:
                res = run_spatial_null_test(x, y, graph, null_model=mode, n_perm=49)
            self.assertGreaterEqual(res.p_value, 0.0)
            self.assertLessEqual(res.p_value, 1.0)

        # Separate within-condition spatial support vs disease specificity (H4c pattern)
        claims = assess_spatial_claims(
            raw_within_p=0.00336,
            immune_adjusted_within_p=0.01203,
            disease_contrast_q=0.10256,
            multiscale_robust=True,
            n_paired_donors=6,
            missing_partner_donors=("AD07",),
        )
        d = claims.to_dict()
        self.assertEqual(d["WITHIN_CONDITION_SPATIAL_SUPPORT"], "SUPPORTED")
        self.assertEqual(d["RESIDUALIZED_SPATIAL_SUPPORT"], "NOMINALLY_SUPPORTED")
        self.assertEqual(d["DISEASE_SPECIFICITY"], "NOT_ESTABLISHED")
        self.assertEqual(d["bar_increment"], 0)


class TestCGR07MeasurementAuditAndE10312(unittest.TestCase):
    def test_e103_12_pde4c_probe_ambiguity_does_not_prove_cross_hyb_or_read_discard(self) -> None:
        p_audit = audit_probe_annotations(
            "PDE4C",
            {
                "206792_x_at": ("CIST1", "PDE4C"),
                "206791_s_at": ("CIST1", "PDE4C"),
            },
            sibling_probe_correlation=0.043,
            exact_25mer_verified=False,
        )
        self.assertTrue(p_audit.probe_ambiguity_observed)
        self.assertTrue(p_audit.sibling_discordance_observed)
        self.assertEqual(p_audit.cross_hybridization_status, MeasurementClaimStatus.UNVERIFIED)

        r_audit = audit_reference_versions(
            "PDE4C",
            {
                "GENCODE_v26": "ENSG00000105650",
                "GENCODE_v39": "ENSG00000105650",
                "Ensembl_current": "ENSG00000285188",
            },
            cell_ranger_read_audit_performed=False,
        )
        self.assertTrue(r_audit.identifier_discrepancy_observed)
        self.assertEqual(r_audit.read_discard_status, MeasurementClaimStatus.UNVERIFIED)

        f_clamped = audit_expression_floor([2.5, 2.5, 2.5, 2.5], platform="GPL570_206791_s_at")
        self.assertTrue(f_clamped.floor_clamped)
        f_bulk = audit_expression_floor([0.056, 0.12, 0.04, 0.65], platform="GSE121212_CPM")
        self.assertTrue(f_bulk.low_abundance_supported)

        rep = build_measurement_concordance_report(
            "PDE4C",
            probe_audit=p_audit,
            reference_audit=r_audit,
            floor_audits=[f_clamped, f_bulk],
            platform_effects={"microarray_residual": 1.611, "bulk_rnaseq_cpm": 0.056},
        )
        self.assertEqual(rep.measurement_state, "MEASUREMENT.AMBIGUOUS")
        self.assertTrue(rep.platform_conflict_detected)
        self.assertEqual(rep.claim_statuses["probe_annotations_ambiguous"], "OBSERVED")
        self.assertEqual(rep.claim_statuses["cross_hybridization_explains_signal"], "UNVERIFIED")
        self.assertEqual(rep.claim_statuses["cell_ranger_read_discard_mechanism"], "UNVERIFIED")


class TestCGR08ContradictionsEightAxisAndCompanion(unittest.TestCase):
    def test_cgr08_contradiction_engine_classifications(self) -> None:
        engine = ContradictionEngine(
            [
                # T1: Measurement conflict
                ModalObservation("pde4c_array", "PDE4C", "microarray", "diff_expr", direction=1, supported=True, measurement_valid=False),
                ModalObservation("pde4c_bulk", "PDE4C", "bulk_rnaseq", "diff_expr", direction=0, supported=False, measurement_valid=True),
                # T2: Different estimands (MR vs coloc)
                ModalObservation("cysltr1_mr", "CYSLTR1", "cis_mr", "marginal_mr", direction=-1, supported=True),
                ModalObservation("cysltr1_coloc", "CYSLTR1", "coloc", "shared_variant_pp_h4", direction=0, supported=False),
                # T4: Different populations (treated vs external untreated)
                ModalObservation("trm_treated", "TRM_CYSLTR1", "scRNA", "receptor_ratio", population="treated", direction=1, supported=True),
                ModalObservation("trm_untreated", "TRM_CYSLTR1", "scRNA", "receptor_ratio", population="external_untreated", direction=1, supported=False),
                # T6: Model dependent (cell-level vs donor-level)
                ModalObservation("ilc2_cell", "ILC2_RATIO", "scRNA", "receptor_ratio", model_family="cell_level", direction=1, supported=True),
                ModalObservation("ilc2_donor", "ILC2_RATIO", "scRNA", "receptor_ratio", model_family="donor_exact", direction=1, supported=False),
                # Direct contradiction
                ModalObservation("x_a", "GENE_X", "rnaseq", "log2fc", population="p1", model_family="deseq2", direction=1, supported=True),
                ModalObservation("x_b", "GENE_X", "rnaseq", "log2fc", population="p1", model_family="deseq2", direction=-1, supported=True),
            ]
        )
        tensions = engine.analyze()
        cats = {t.entity: t.category for t in tensions}
        self.assertEqual(cats["PDE4C"], TensionCategory.MEASUREMENT_CONFLICT)
        self.assertEqual(cats["CYSLTR1"], TensionCategory.DIFFERENT_ESTIMANDS)
        self.assertEqual(cats["TRM_CYSLTR1"], TensionCategory.DIFFERENT_POPULATIONS)
        self.assertEqual(cats["ILC2_RATIO"], TensionCategory.MODEL_DEPENDENT)
        self.assertEqual(cats["GENE_X"], TensionCategory.DIRECTLY_CONTRADICTORY)

    def test_e103_23_missing_validation_blocks_promotion_and_e103_24_clinical_decoupled(self) -> None:
        # E103-23: MISSING required validation gate MUST block promotion
        adj_missing = adjudicate_eight_axis(
            entity_id="CYSLTR1",
            hypothesis_id="103E.C.H3b",
            required_gates={
                "donor_inference": GateCheckState.PASS,
                "independent_replication": GateCheckState.MISSING,
            },
            association_supported=True,
            localization_supported=True,
            robustness_passed=True,
        )
        self.assertFalse(adj_missing.promotable)
        self.assertIn("independent_replication:MISSING", adj_missing.blocking_gates)
        self.assertEqual(adj_missing.bar_increment, 0)
        self.assertFalse(adj_missing.mechanism.supported)

        # E103-24: Clinical annotation NEVER alters statistical evidence or promotability
        adj_no_clin = adjudicate_eight_axis(
            entity_id="IL1RL1",
            hypothesis_id="103E.A.IL1RL1",
            required_gates={"association": GateCheckState.PASS},
            association_supported=True,
            clinical_annotation=None,
        )
        adj_with_clin = adjudicate_eight_axis(
            entity_id="IL1RL1",
            hypothesis_id="103E.A.IL1RL1",
            required_gates={"association": GateCheckState.PASS},
            association_supported=True,
            clinical_annotation="FDA_APPROVED_DRUG_TARGET_NOTE",
        )
        self.assertEqual(adj_no_clin.promotable, adj_with_clin.promotable)
        self.assertEqual(adj_no_clin.association, adj_with_clin.association)
        self.assertEqual(adj_no_clin.localization, adj_with_clin.localization)
        self.assertEqual(adj_no_clin.mechanism, adj_with_clin.mechanism)
        self.assertFalse(adj_with_clin.clinical.supported)
        self.assertEqual(adj_with_clin.bar_increment, 0)

    def test_section15_companion_report_html_has_all_eight_panels(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_html = Path(td) / "companion.html"
            html_str = render_companion_report_html(
                CompanionReportSections(
                    study_id="103E",
                    overview={"design": "Multi-modal AD study", "independent_unit": "donor"},
                    genetic_evidence=[{"gene": "IL1RL1", "mr_p": "3.93e-25", "pp_h4": 0.484}],
                    measurement_validity=[{"gene": "PDE4C", "state": "MEASUREMENT.AMBIGUOUS"}],
                    donor_inference=[{"compartment": "TRM", "donors": 9, "exact_p": 0.00195}],
                    spatial_evidence=[{"hypothesis": "H4c", "within_lesional": "SUPPORTED", "disease_specificity": "NOT_ESTABLISHED"}],
                    contradictions=[{"id": "T1", "category": "MEASUREMENT_CONFLICT"}],
                    provenance={"cgr_enter": cgr_enter.__version__, "bar_increment": 0},
                    open_problems=["OP-001: PDE4C platform ambiguity remains unresolved."],
                ),
                output_path=out_html,
            )
            self.assertTrue(out_html.exists())
            for heading in (
                "Overview",
                "Genetic Evidence",
                "Measurement Validity",
                "Donor-Aware Inference",
                "Spatial Evidence",
                "Contradictions",
                "Provenance",
                "Open Problems",
            ):
                self.assertIn(f"<h2>{heading}</h2>", html_str)
            self.assertIn("BAR_INCREMENT = 0", html_str)


class TestSection14CLISubcommands(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(argv)
        return rc, json.loads(buf.getvalue())

    def test_cli_six_new_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1. audit-design
            design_file = root / "design.json"
            design_file.write_text(
                json.dumps(
                    {
                        "design": {"independent_unit": "donor", "require_identity_manifest": True},
                        "samples": [
                            {"cohort_id": "C1", "donor_id": "D1", "visit_id": "V1", "biopsy_id": "B1", "library_id": "L1", "identity_status": "VERIFIED"}
                        ],
                    }
                ),
                encoding="utf-8",
            )
            rc, out = self._run_cli(["audit-design", str(design_file)])
            self.assertEqual(rc, 0)
            self.assertTrue(out["passed"])

            # 2. audit-measurement
            meas_file = root / "meas.json"
            meas_file.write_text(
                json.dumps(
                    {
                        "gene_symbol": "PDE4C",
                        "probe_mappings": {"206792_x_at": ["CIST1", "PDE4C"]},
                        "sibling_probe_correlation": 0.043,
                        "version_to_ensembl_id": {"v26": "ENSG00000105650", "cur": "ENSG00000285188"},
                        "expression_values": [0.05, 0.06, 0.04],
                    }
                ),
                encoding="utf-8",
            )
            rc, out = self._run_cli(["audit-measurement", str(meas_file)])
            self.assertEqual(rc, 1)  # MEASUREMENT.AMBIGUOUS
            self.assertEqual(out["claim_statuses"]["cross_hybridization_explains_signal"], "UNVERIFIED")

            # 3. audit-donors
            donor_file = root / "donors.json"
            donor_file.write_text(
                json.dumps(
                    {
                        "samples": [
                            {"donor_id": "D1", "library_id": "L1", "identity_status": "VERIFIED"},
                            {"donor_id": "D2", "library_id": "L2", "identity_status": "VERIFIED"},
                            {"donor_id": "D3", "library_id": "L3", "identity_status": "VERIFIED"},
                            {"donor_id": "D4", "library_id": "L4", "identity_status": "VERIFIED"},
                        ],
                        "expected_donors": 4,
                        "donor_effects": {"D1": 1.0, "D2": 1.2, "D3": 0.9, "D4": 1.1},
                    }
                ),
                encoding="utf-8",
            )
            rc, out = self._run_cli(["audit-donors", str(donor_file)])
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(out["contrast"]["signflip_test"]["min_attainable_p"], 0.0625, places=12)

            # 4. audit-spatial
            sp_file = root / "spatial.json"
            sp_file.write_text(
                json.dumps(
                    {
                        "condition_manifest": {"S1_NONLESIONAL": "NONLESIONAL", "S2_LESIONAL": "LESIONAL"},
                        "sample_ids": ["S1_NONLESIONAL", "S2_LESIONAL"],
                        "raw_within_p": 0.004,
                        "immune_adjusted_within_p": 0.012,
                        "disease_contrast_q": 0.10,
                    }
                ),
                encoding="utf-8",
            )
            rc, out = self._run_cli(["audit-spatial", str(sp_file)])
            self.assertEqual(rc, 0)
            self.assertEqual(out["parsed_conditions"][0]["condition"], "NONLESIONAL")
            self.assertEqual(out["claims"]["DISEASE_SPECIFICITY"], "NOT_ESTABLISHED")

            # 5. contradictions
            con_file = root / "contradictions.json"
            con_file.write_text(
                json.dumps(
                    {
                        "observations": [
                            {"obs_id": "o1", "entity": "IL1RL1", "modality": "mr", "estimand": "mr", "direction": 1, "supported": True},
                            {"obs_id": "o2", "entity": "IL1RL1", "modality": "coloc", "estimand": "pp_h4", "direction": 0, "supported": False},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rc, out = self._run_cli(["contradictions", str(con_file)])
            self.assertEqual(rc, 0)
            self.assertEqual(out["n_contradictions"], 1)
            self.assertEqual(out["contradictions"][0]["category"], "DIFFERENT_ESTIMANDS")

            # 6. adjudicate + companion HTML
            adj_file = root / "adj.json"
            comp_html = root / "out_companion.html"
            adj_file.write_text(
                json.dumps(
                    {
                        "entity_id": "CYSLTR1",
                        "hypothesis_id": "103E.C.H3b",
                        "required_gates": {"donor_test": "PASS", "replication": "MISSING"},
                        "association_supported": True,
                        "open_problems": ["OP-006: Independent replication unavailable."],
                    }
                ),
                encoding="utf-8",
            )
            rc, out = self._run_cli(["adjudicate", str(adj_file), "--companion-html", str(comp_html)])
            self.assertEqual(rc, 1)  # Fail-closed because replication is MISSING
            self.assertFalse(out["promotable"])
            self.assertTrue(comp_html.exists())


if __name__ == "__main__":
    unittest.main()
