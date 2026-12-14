"""CLI entry point for cgr-enter v6.0.0: AST lint, pinning, doctor, validate, plan, report, compare, benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import List, Optional

from cgr_enter._compat import get_backend_capabilities
from cgr_enter._version import SCHEMA_VERSION, __version__
from cgr_enter.ast_guard import lint_file
from cgr_enter.config import load_analysis_config
from cgr_enter.colab_compat import build_ledger_from_config, load_cache_config, run_config_audit
from cgr_enter.governance import AuditFailure, GovernanceLedger, merkle_sha256_directory, verify_ledger
from cgr_enter.lifted import BAR_INCREMENT
from cgr_enter.provenance import compare_bundles, estimate_resource_plan
from cgr_enter.reporting import render_evidence_report_html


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


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="cgr-enter",
        description=f"CGR-Enter v{__version__} statistical, epistemic governance, and provenance CLI.",
    )
    parser.add_argument("--version", action="version", version=f"cgr-enter {__version__}")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lint = sub.add_parser("lint-ast", help="Lint .py/.ipynb files for Enter-Q / CGR v6.0.0 AST violations.")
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

    p_bench = sub.add_parser("benchmark", help="Run the v6.0.0 simulation & release-readiness benchmark suite.")
    p_bench.add_argument("--profile", default="smoke", choices=["smoke", "standard", "full"])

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
        return 0 if res.get("passed", res.get("ok", False)) else 1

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
        return 0 if res.get("passed", res.get("ok", False)) else 1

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

    return 2


if __name__ == "__main__":
    raise SystemExit(main())
