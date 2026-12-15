"""v6.0.0 Config, Provenance Bundles, HTML Reporting, CLI, Compat & AST Guard Tests."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from cgr_enter import (
    AnalysisConfig,
    ReplayLevel,
    check_enter_core_version,
    compare_bundles,
    estimate_resource_plan,
    format_probability,
    get_backend_capabilities,
    lint_python_source,
    load_analysis_config,
    render_evidence_report_html,
    write_transactional_bundle,
)
from cgr_enter.cli import main as cli_main


class TestV600ConfigProvenanceCLI(unittest.TestCase):
    def test_pep440_version_and_backend_capabilities(self) -> None:
        self.assertTrue(check_enter_core_version("0.6.0", min_version="0.6.0"))
        self.assertFalse(check_enter_core_version("0.6.1rc1", min_version="0.6.0", allow_prerelease=False))
        self.assertTrue(check_enter_core_version("0.6.1rc1", min_version="0.6.0", allow_prerelease=True))
        caps = get_backend_capabilities()
        self.assertEqual(caps.bar_increment, 0)
        self.assertEqual(caps.evidence_schema_version, "7.0")

    def test_config_validation_and_design_hash(self) -> None:
        cfg1 = AnalysisConfig(study_id="study_test", seed=42, metadata={"operator": "alice"})
        cfg2 = AnalysisConfig(study_id="study_test", seed=42, metadata={"operator": "bob"})
        self.assertEqual(cfg1.scientific_design_hash(), cfg2.scientific_design_hash())
        cfg3 = AnalysisConfig(study_id="study_test", seed=99)
        self.assertNotEqual(cfg1.scientific_design_hash(), cfg3.scientific_design_hash())

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cfg.json"
            p.write_text(json.dumps(cfg1.to_dict()), encoding="utf-8")
            loaded, warns = load_analysis_config(p)
            self.assertEqual(loaded.study_id, "study_test")
            self.assertEqual(warns, [])
            self.assertEqual(cli_main(["validate", str(p)]), 0)

    def test_transactional_bundle_and_replay_compare(self) -> None:
        cfg = AnalysisConfig(study_id="replay_test", seed=7)
        with tempfile.TemporaryDirectory() as td:
            b1 = Path(td) / "b1"
            b2 = Path(td) / "b2"
            b3 = Path(td) / "b3"
            write_transactional_bundle(b1, config=cfg, results={"beta": 1.25, "p": 0.002})
            write_transactional_bundle(b2, config=cfg, results={"beta": 1.25, "p": 0.002})
            write_transactional_bundle(b3, config=cfg, results={"beta": 1.50, "p": 0.002})

            same = compare_bundles(b1, b2)
            self.assertEqual(same["replay_level"], ReplayLevel.BITWISE_EXACT.value)
            diff = compare_bundles(b1, b3)
            self.assertEqual(diff["replay_level"], ReplayLevel.DIVERGENT.value)
            self.assertEqual(cli_main(["compare", str(b1), str(b2)]), 0)
            self.assertEqual(cli_main(["compare", str(b1), str(b3)]), 1)

    def test_resource_plan_html_report_and_cli_doctor(self) -> None:
        plan = estimate_resource_plan(n_spots=3000, n_donors=10, n_features=12)
        self.assertGreater(plan.estimated_dense_cr2_mb, plan.estimated_low_rank_cr2_mb)
        self.assertEqual(cli_main(["doctor"]), 0)
        self.assertEqual(cli_main(["plan", "--n-spots", "3000", "--n-donors", "10"]), 0)

        p_str = format_probability(0.0, log_p=-1253.4)
        self.assertIn("10^(", p_str)

        with tempfile.TemporaryDirectory() as td:
            out_html = Path(td) / "report.html"
            html_text = render_evidence_report_html(
                title="Test Report",
                study_id="study_html",
                summary_metrics={"n_genes": 12, "bar_increment": 0},
                output_path=out_html,
            )
            self.assertTrue(out_html.exists())
            self.assertIn("BAR_INCREMENT=0", html_text)

    def test_v600_ast_guard_new_rules(self) -> None:
        bad_src = """
def bad_gate(association_passed: bool = True):
    try:
        from enter_core.spatial import foo
    except Exception:
        pass
    se_val = max(se_obs, 1e-12)
    return se_val
"""
        codes = {v.code for v in lint_python_source(bad_src)}
        self.assertIn("BANNED_PRESUMED_ASSOCIATION_DEFAULT", codes)
        self.assertIn("BANNED_BROAD_BACKEND_FALLBACK", codes)
        self.assertIn("BANNED_ARTIFICIAL_SE_FLOOR", codes)


if __name__ == "__main__":
    unittest.main()
