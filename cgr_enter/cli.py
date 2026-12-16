"""CLI entry point for cgr-enter v8.0.0: ENTER-SIS 2.0 audits, AST lint, pinning, doctor, validate, plan, report, compare, benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, List, Optional

import yaml

from cgr_enter._compat import get_backend_capabilities
from cgr_enter._version import SCHEMA_VERSION, __version__
from cgr_enter.ast_guard import lint_file
from cgr_enter.colab_compat import build_ledger_from_config, run_config_audit
from cgr_enter.companion_report import CompanionReportSections, render_companion_report_html
from cgr_enter.config import load_analysis_config
from cgr_enter.contradictions import (
    ContradictionEngine,
    GateCheckState,
    ModalObservation,
    adjudicate_eight_axis,
)
from cgr_enter.donor_inference import (
    DonorManifestRecord,
    audit_donor_manifest,
    donor_paired_contrast,
)
from cgr_enter.governance import AuditFailure, GovernanceLedger, merkle_sha256_directory, verify_ledger
from cgr_enter.lifted import BAR_INCREMENT
from cgr_enter.measurement_audit import (
    audit_expression_floor,
    audit_probe_annotations,
    audit_reference_versions,
    build_measurement_concordance_report,
)
from cgr_enter.provenance import compare_bundles, estimate_resource_plan
from cgr_enter.reporting import render_evidence_report_html
from cgr_enter.spatial_v2 import assess_spatial_claims, parse_spatial_condition


def _collect_targets(paths: List[str]) -> List[Path]:
    files: List[Path] = []
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
            files.extend(sorted(p.rglob("*.ipynb")))
        elif p.exists():
            files.append(p)
        else:
            raise FileNotFoundError(f"Path not found: {raw}")
    return files


def _load_structured_file(path_str: str) -> dict[str, Any]:
    p = Path(path_str)
    if p.is_dir():
        merged: dict[str, Any] = {}
        for jf in sorted(p.glob("*.json")):
            obj = json.loads(jf.read_text(encoding="utf-8"))
            if isinstance(obj, dict):
                merged.update(obj)
        return merged
    raw = p.read_text(encoding="utf-8")
    if p.suffix.lower() in {".yaml", ".yml"}:
        loaded = yaml.safe_load(raw)
    else:
        loaded = json.loads(raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected JSON/YAML object in {path_str}")
    return loaded


def _opt_str(d: dict[str, Any], key: str, default: str) -> str:
    return str(d[key]) if (key in d and d[key] is not None) else default


def _opt_bool(d: dict[str, Any], key: str, default: bool) -> bool:
    return bool(d[key]) if (key in d and d[key] is not None) else default


def _opt_float_or_none(d: dict[str, Any], key: str) -> float | None:
    return float(d[key]) if (key in d and d[key] is not None) else None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cgr-enter",
        description=f"CGR-Enter v{__version__} statistical, epistemic governance, and provenance CLI.",
    )
    parser.add_argument("--version", action="version", version=f"cgr-enter {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lint = sub.add_parser("lint-ast", help="Lint .py/.ipynb files for Enter-Q / CGR AST violations.")
    p_lint.add_argument("paths", nargs="+")

    p_pin = sub.add_parser("pin", help="Pin a directory or cache_config.json with SHA-256 + Merkle root.")
    p_pin.add_argument("directory", nargs="?", default=None)
    p_pin.add_argument("--config", default=None)
    p_pin.add_argument("--root", default=None)
    p_pin.add_argument("--lock", default=None)
    p_pin.add_argument("--force", action="store_true")
    p_pin.add_argument("--output", default=None)

    p_ver = sub.add_parser("verify-ledger", help="Verify a SHA-256 pin ledger against disk.")
    p_ver.add_argument("ledger", nargs="?", default=None)
    p_ver.add_argument("--manifest", default=None)
    p_ver.add_argument("--lock", default=None)
    p_ver.add_argument("--root", default=".")

    p_drv = sub.add_parser("check-drive", help="Check a Google Drive / cache mount for missingness/corruption.")
    p_drv.add_argument("directory", nargs="?", default=None)
    p_drv.add_argument("--config", default=None)
    p_drv.add_argument("--root", default=None)
    p_drv.add_argument("--out", default=None)
    p_drv.add_argument("--lock", default=None)

    sub.add_parser("doctor", help="Inspect Python, package versions, backend capabilities, and standing invariants.")

    p_val = sub.add_parser("validate", help="Validate a versioned JSON/YAML analysis configuration file.")
    p_val.add_argument("config_path")

    p_plan = sub.add_parser("plan", help="Estimate memory and runtime budget for a spatial CR2 / bootstrap workload.")
    p_plan.add_argument("--n-spots", type=int, required=True)
    p_plan.add_argument("--n-donors", type=int, required=True)
    p_plan.add_argument("--n-features", type=int, default=1)
    p_plan.add_argument("--n-covariates", type=int, default=4)
    p_plan.add_argument("--n-bootstrap", type=int, default=2000)
    p_plan.add_argument("--cr2-mode", default="low_rank_exact", choices=["low_rank_exact", "dense_reference"])

    p_rep = sub.add_parser("report", help="Render a static HTML research evidence report from a results JSON file.")
    p_rep.add_argument("results_json")
    p_rep.add_argument("--output", required=True)
    p_rep.add_argument("--title", default="CGR-Enter Research Evidence Report")
    p_rep.add_argument("--study-id", default="unspecified_study")

    p_cmp = sub.add_parser("compare", help="Compare two transactional provenance bundles and classify replay level.")
    p_cmp.add_argument("left_bundle")
    p_cmp.add_argument("right_bundle")

    p_bench = sub.add_parser("benchmark", help="Run the simulation & release-readiness benchmark suite.")
    p_bench.add_argument("--profile", default="smoke", choices=["smoke", "standard", "full"])

    # Section 14.2 ENTER-SIS 2.0 subcommands
    p_ad = sub.add_parser("audit-design", help="Audit study design and Donor>Visit>Biopsy>Library manifest.")
    p_ad.add_argument("input_path")

    p_am = sub.add_parser("audit-measurement", help="Run CGR-07 probe, reference version, and floor concordance audit.")
    p_am.add_argument("input_path")

    p_adon = sub.add_parser("audit-donors", help="Run CGR-03 donor manifest reconciliation and donor-aware contrast audit.")
    p_adon.add_argument("input_path")

    p_asp = sub.add_parser("audit-spatial", help="Run CGR-06 manifest condition audit and spatial claim assessment.")
    p_asp.add_argument("input_path")

    p_con = sub.add_parser("contradictions", help="Run CGR-08 cross-modal ContradictionEngine on results JSON/dir.")
    p_con.add_argument("input_path")

    p_adj = sub.add_parser("adjudicate", help="Run Section 11 fail-closed 8-axis adjudication (BAR_INCREMENT=0).")
    p_adj.add_argument("input_path")
    p_adj.add_argument("--companion-html", default=None, help="Optional output path for ENTER Scientific Companion HTML.")

    args = parser.parse_args(argv)

    if args.cmd == "lint-ast":
        total_viols = 0
        for f in _collect_targets(args.paths):
            viols = lint_file(f)
            for v in viols:
                loc = f"{f}:cell[{v.cell_index}]:{v.line}" if v.cell_index is not None else f"{f}:{v.line}"
                print(f"{loc} [{v.code}] {v.detail}")
                total_viols += 1
        if total_viols == 0:
            print("Enter-Q AST guard: 0 violations.")
            return 0
        print(f"Enter-Q AST guard: {total_viols} violation(s) detected.")
        return 1

    if args.cmd == "pin":
        if args.config:
            root = Path(args.root or ".")
            ledger, _ = build_ledger_from_config(Path(args.config), root_dir=root)
            lock_out = Path(args.lock) if args.lock else (root / "cache_manifest.lock.json")
            ledger.write_lockfile(lock_out, force=args.force)
            print(json.dumps({"pinned": True, "lockfile": str(lock_out)}, indent=2))
            return 0
        root = Path(args.directory or ".")
        merkle = merkle_sha256_directory(root)
        payload = {"directory": str(root), "merkle_root_sha256": merkle}
        if args.output:
            Path(args.output).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "verify-ledger":
        m_path = args.manifest or args.ledger
        res = verify_ledger(Path(m_path), Path(args.lock) if args.lock else None, Path(args.root))
        print(json.dumps(res, indent=2))
        ok_flag = bool(res["passed"]) if "passed" in res else (bool(res["ok"]) if "ok" in res else False)
        return 0 if ok_flag else 1

    if args.cmd == "check-drive":
        if args.config:
            try:
                res = run_config_audit(
                    Path(args.config),
                    root_dir=Path(args.root or "."),
                    out_dir=Path(args.out or "."),
                    lock_path=Path(args.lock) if args.lock else None,
                )
            except AuditFailure as exc:
                print(str(exc), file=sys.stderr)
                return 2
            print(json.dumps(res, indent=2))
            return 0
        ledger = GovernanceLedger(study_id="cli_drive_check", root_dir=args.directory or ".")
        res = ledger.check_drive_health(Path(args.directory or "."))
        print(json.dumps(res, indent=2))
        ok_flag = bool(res["passed"]) if "passed" in res else (bool(res["ok"]) if "ok" in res else False)
        return 0 if ok_flag else 1

    if args.cmd == "doctor":
        caps = get_backend_capabilities()
        payload = {
            "cgr_enter_version": __version__,
            "schema_version": SCHEMA_VERSION,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "bar_increment": BAR_INCREMENT,
            "backend_capabilities": caps.to_dict(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.cmd == "validate":
        cfg, warns = load_analysis_config(args.config_path)
        print(
            json.dumps(
                {
                    "valid": True,
                    "study_id": cfg.study_id,
                    "schema_version": cfg.schema_version,
                    "scientific_design_hash": cfg.scientific_design_hash(),
                    "warnings": warns,
                },
                indent=2,
            )
        )
        return 0

    if args.cmd == "plan":
        plan = estimate_resource_plan(
            n_spots=args.n_spots,
            n_donors=args.n_donors,
            n_features=args.n_features,
            n_covariates=args.n_covariates,
            n_bootstrap=args.n_bootstrap,
            cr2_mode=args.cr2_mode,
        )
        print(json.dumps(plan.to_dict(), indent=2))
        return 0

    if args.cmd == "report":
        data = json.loads(Path(args.results_json).read_text(encoding="utf-8"))
        summary = data["summary_metrics"] if "summary_metrics" in data else {"keys": len(data)}
        ev_rows = data["evidence_rows"] if "evidence_rows" in data else ()
        sp_sum = data["spatial_summary"] if "spatial_summary" in data else None
        pert_rows = data["perturbation_rows"] if "perturbation_rows" in data else ()
        prov = data["provenance"] if "provenance" in data else None
        render_evidence_report_html(
            title=args.title,
            study_id=args.study_id,
            summary_metrics=summary,
            evidence_rows=ev_rows,
            spatial_summary=sp_sum,
            perturbation_rows=pert_rows,
            provenance=prov,
            output_path=args.output,
        )
        print(json.dumps({"rendered": True, "output": args.output}, indent=2))
        return 0

    if args.cmd == "compare":
        res = compare_bundles(args.left_bundle, args.right_bundle)
        print(json.dumps(res, indent=2))
        return 0 if res["replay_level"] != "divergent" else 1

    if args.cmd == "benchmark":
        script = Path(__file__).resolve().parent.parent / "reproduce" / "run_simulations_and_benchmarks.py"
        if not script.exists():
            print(f"Benchmark script not found: {script}", file=sys.stderr)
            return 1
        proc = subprocess.run([sys.executable, str(script), "--profile", args.profile], check=False)
        return int(proc.returncode)

    if args.cmd == "audit-design":
        spec = _load_structured_file(args.input_path)
        design = spec["design"] if "design" in spec and isinstance(spec["design"], dict) else spec
        independent_unit = _opt_str(design, "independent_unit", "unspecified")
        require_manifest = _opt_bool(design, "require_identity_manifest", True)
        violations: list[str] = []
        if independent_unit.lower() not in {"donor", "subject", "patient", "participant"}:
            violations.append(f"NON_DONOR_INDEPENDENT_UNIT:{independent_unit}")
        if not require_manifest:
            violations.append("IDENTITY_MANIFEST_NOT_REQUIRED")
        manifest_audit_dict: dict[str, Any] | None = None
        if "samples" in spec and isinstance(spec["samples"], list):
            recs = [
                DonorManifestRecord(
                    cohort_id=_opt_str(r, "cohort_id", "default"),
                    donor_id=_opt_str(r, "donor_id", ""),
                    visit_id=_opt_str(r, "visit_id", "V1"),
                    biopsy_id=_opt_str(r, "biopsy_id", "B1"),
                    library_id=_opt_str(r, "library_id", ""),
                    condition=_opt_str(r, "condition", "UNSPECIFIED"),
                    identity_status=_opt_str(r, "identity_status", "VERIFIED"),
                )
                for r in spec["samples"]
            ]
            ma = audit_donor_manifest(recs)
            manifest_audit_dict = ma.to_dict()
            if not ma.passed:
                violations.extend(ma.violations)
        out = {
            "command": "audit-design",
            "independent_unit": independent_unit,
            "require_identity_manifest": require_manifest,
            "manifest_audit": manifest_audit_dict,
            "passed": len(violations) == 0,
            "violations": violations,
            "bar_increment": BAR_INCREMENT,
        }
        print(json.dumps(out, indent=2))
        return 0 if out["passed"] else 1

    if args.cmd == "audit-measurement":
        spec = _load_structured_file(args.input_path)
        gene = _opt_str(spec, "gene_symbol", "UNKNOWN_GENE")
        p_audit = None
        if "probe_mappings" in spec and isinstance(spec["probe_mappings"], dict):
            p_audit = audit_probe_annotations(
                gene,
                spec["probe_mappings"],
                sibling_probe_correlation=_opt_float_or_none(spec, "sibling_probe_correlation"),
                exact_25mer_verified=_opt_bool(spec, "exact_25mer_verified", False),
            )
        r_audit = None
        if "version_to_ensembl_id" in spec and isinstance(spec["version_to_ensembl_id"], dict):
            r_audit = audit_reference_versions(
                gene,
                spec["version_to_ensembl_id"],
                cell_ranger_read_audit_performed=_opt_bool(spec, "cell_ranger_read_audit_performed", False),
                read_discard_confirmed=_opt_bool(spec, "read_discard_confirmed", False),
            )
        f_audits = []
        if "expression_values" in spec and isinstance(spec["expression_values"], list):
            f_audits.append(
                audit_expression_floor(
                    spec["expression_values"],
                    platform=_opt_str(spec, "platform", "bulk_rnaseq"),
                )
            )
        report = build_measurement_concordance_report(
            gene,
            probe_audit=p_audit,
            reference_audit=r_audit,
            floor_audits=f_audits,
            platform_effects=spec["platform_effects"] if "platform_effects" in spec else None,
        )
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.measurement_state == "MEASUREMENT.VALID" else 1

    if args.cmd == "audit-donors":
        spec = _load_structured_file(args.input_path)
        out_payload: dict[str, Any] = {"command": "audit-donors", "bar_increment": BAR_INCREMENT}
        ok = True
        if "samples" in spec and isinstance(spec["samples"], list):
            recs = [
                DonorManifestRecord(
                    cohort_id=_opt_str(r, "cohort_id", "default"),
                    donor_id=_opt_str(r, "donor_id", ""),
                    visit_id=_opt_str(r, "visit_id", "V1"),
                    biopsy_id=_opt_str(r, "biopsy_id", "B1"),
                    library_id=_opt_str(r, "library_id", ""),
                    condition=_opt_str(r, "condition", "UNSPECIFIED"),
                    identity_status=_opt_str(r, "identity_status", "VERIFIED"),
                )
                for r in spec["samples"]
            ]
            exp_d = int(spec["expected_donors"]) if ("expected_donors" in spec and spec["expected_donors"] is not None) else None
            ma = audit_donor_manifest(recs, expected_donors=exp_d)
            out_payload["manifest_audit"] = ma.to_dict()
            if not ma.passed:
                ok = False
        if "donor_effects" in spec and isinstance(spec["donor_effects"], dict):
            d_counts = spec["donor_counts"] if "donor_counts" in spec else None
            contrast = donor_paired_contrast(
                spec["donor_effects"],
                donor_counts=d_counts,
                cell_level_p=_opt_float_or_none(spec, "cell_level_p"),
            )
            out_payload["contrast"] = contrast.to_dict()
        out_payload["passed"] = ok
        print(json.dumps(out_payload, indent=2))
        return 0 if ok else 1

    if args.cmd == "audit-spatial":
        spec = _load_structured_file(args.input_path)
        manifest = spec["condition_manifest"] if "condition_manifest" in spec and isinstance(spec["condition_manifest"], dict) else None
        sample_ids = spec["sample_ids"] if "sample_ids" in spec and isinstance(spec["sample_ids"], list) else []
        allow_fb = _opt_bool(spec, "allow_filename_fallback", False)
        parsed = [
            parse_spatial_condition(str(sid), manifest, allow_filename_fallback=allow_fb).to_dict()
            for sid in sample_ids
        ]
        claims = assess_spatial_claims(
            raw_within_p=_opt_float_or_none(spec, "raw_within_p"),
            immune_adjusted_within_p=_opt_float_or_none(spec, "immune_adjusted_within_p"),
            disease_contrast_q=_opt_float_or_none(spec, "disease_contrast_q"),
            multiscale_robust=_opt_bool(spec, "multiscale_robust", False),
            n_paired_donors=int(spec["n_paired_donors"]) if "n_paired_donors" in spec and spec["n_paired_donors"] is not None else 0,
            missing_partner_donors=spec["missing_partner_donors"] if "missing_partner_donors" in spec else (),
        )
        all_valid = all(p["valid"] for p in parsed) if len(parsed) > 0 else True
        out = {
            "command": "audit-spatial",
            "parsed_conditions": parsed,
            "claims": claims.to_dict(),
            "passed": all_valid,
            "bar_increment": BAR_INCREMENT,
        }
        print(json.dumps(out, indent=2))
        return 0 if all_valid else 1

    if args.cmd == "contradictions":
        spec = _load_structured_file(args.input_path)
        raw_obs = spec["observations"] if "observations" in spec and isinstance(spec["observations"], list) else []
        engine = ContradictionEngine()
        for item in raw_obs:
            engine.register(
                ModalObservation(
                    obs_id=_opt_str(item, "obs_id", "obs"),
                    entity=_opt_str(item, "entity", "UNKNOWN"),
                    modality=_opt_str(item, "modality", "unspecified"),
                    estimand=_opt_str(item, "estimand", "default"),
                    population=_opt_str(item, "population", "primary"),
                    compartment=_opt_str(item, "compartment", "bulk"),
                    direction=int(item["direction"]) if ("direction" in item and item["direction"] is not None) else 0,
                    effect_size=_opt_float_or_none(item, "effect_size"),
                    p_value=_opt_float_or_none(item, "p_value"),
                    supported=_opt_bool(item, "supported", False),
                    measurement_valid=_opt_bool(item, "measurement_valid", True),
                    model_family=_opt_str(item, "model_family", "default"),
                    sufficient_information=_opt_bool(item, "sufficient_information", True),
                    detail=_opt_str(item, "detail", ""),
                )
            )
        tensions = engine.analyze()
        out = {
            "command": "contradictions",
            "n_observations": len(raw_obs),
            "n_contradictions": len(tensions),
            "contradictions": [t.to_dict() for t in tensions],
            "bar_increment": BAR_INCREMENT,
        }
        print(json.dumps(out, indent=2))
        return 0

    if args.cmd == "adjudicate":
        spec = _load_structured_file(args.input_path)
        raw_gates = spec["required_gates"] if "required_gates" in spec and isinstance(spec["required_gates"], dict) else {}
        gates = {str(k): GateCheckState(str(v)) for k, v in raw_gates.items()}
        adj = adjudicate_eight_axis(
            entity_id=_opt_str(spec, "entity_id", "UNKNOWN"),
            hypothesis_id=_opt_str(spec, "hypothesis_id", "H_UNSPECIFIED"),
            required_gates=gates,
            measurement_valid=_opt_bool(spec, "measurement_valid", True),
            association_supported=_opt_bool(spec, "association_supported", False),
            localization_supported=_opt_bool(spec, "localization_supported", False),
            independent_replications=int(spec["independent_replications"]) if ("independent_replications" in spec and spec["independent_replications"] is not None) else 0,
            robustness_passed=_opt_bool(spec, "robustness_passed", False),
            temporal_established=_opt_bool(spec, "temporal_established", False),
            experimental_mechanism_verified=_opt_bool(spec, "experimental_mechanism_verified", False),
            clinical_annotation=str(spec["clinical_annotation"]) if ("clinical_annotation" in spec and spec["clinical_annotation"] is not None) else None,
        )
        if args.companion_html:
            sections = CompanionReportSections(
                study_id=_opt_str(spec, "study_id", adj.hypothesis_id),
                overview={
                    "entity_id": adj.entity_id,
                    "hypothesis_id": adj.hypothesis_id,
                    "promotable": adj.promotable,
                    "blocking_gates": ", ".join(adj.blocking_gates) if adj.blocking_gates else "None",
                },
                open_problems=spec["open_problems"] if "open_problems" in spec and isinstance(spec["open_problems"], list) else (),
            )
            render_companion_report_html(sections, output_path=args.companion_html)
        print(json.dumps(adj.to_dict(), indent=2))
        return 0 if adj.promotable else 1

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
