"""Command-line interface for cgr_enter v4.0.0: lint-ast, pin, verify-ledger, check-drive."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from cgr_enter.ast_guard import lint_file
from cgr_enter.colab_compat import build_ledger_from_config, run_config_audit
from cgr_enter.governance import AuditFailure, dumps_strict, verify_ledger


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cgr-enter", description="cgr_enter v4.0.0 governance & audit CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_lint = sub.add_parser("lint-ast", help="Scan Python (.py) or notebook (.ipynb) files with Enter-Q AST guard")
    p_lint.add_argument("paths", nargs="+", help="Files or directories to lint")

    p_pin = sub.add_parser("pin", help="Generate cache_manifest.lock.json from observed files under --root")
    p_pin.add_argument("--config", required=True, help="Path to cgr_v2_caches.yaml")
    p_pin.add_argument("--root", required=True, help="Path to root_anchor directory (e.g. 00_Studies)")
    p_pin.add_argument("--lock", required=True, help="Output path for cache_manifest.lock.json")
    p_pin.add_argument(
        "--force",
        action="store_true",
        help="Archive existing lockfile and overwrite (required if --lock already exists)",
    )

    p_ver = sub.add_parser("verify-ledger", help="Verify cache_manifest.json and on-disk files against lockfile")
    p_ver.add_argument("--manifest", required=True, help="Path to cache_manifest.json")
    p_ver.add_argument("--lock", required=True, help="Path to cache_manifest.lock.json")
    p_ver.add_argument("--root", required=True, help="Path to root_anchor directory")
    p_ver.add_argument("--config", default=None, help="Optional path to cgr_v2_caches.yaml to verify config_sha256")

    p_drv = sub.add_parser("check-drive", help="Run full cache registration + live checks + manifest audit")
    p_drv.add_argument("--config", required=True, help="Path to cgr_v2_caches.yaml")
    p_drv.add_argument("--root", required=True, help="Path to root_anchor directory")
    p_drv.add_argument("--out", required=True, help="Output directory for manifest/run_log/DEVIATIONS")
    p_drv.add_argument("--lock", default=None, help="Optional explicit path to cache_manifest.lock.json")
    p_drv.add_argument("--non-strict", action="store_true", help="Do not exit 2 on drift, unpinned, or live-check failure")

    args = parser.parse_args(argv)

    if args.cmd == "lint-ast":
        all_viols = {}
        for raw in args.paths:
            p = Path(raw)
            targets = sorted(list(p.rglob("*.py")) + list(p.rglob("*.ipynb"))) if p.is_dir() else [p]
            for tgt in targets:
                v = lint_file(tgt)
                if v:
                    all_viols[str(tgt)] = [
                        {"line": x.line, "code": x.code, "detail": x.detail, "cell_index": x.cell_index}
                        for x in v
                    ]
        passed = len(all_viols) == 0
        print(dumps_strict({"passed": passed, "violations": all_viols}))
        return 0 if passed else 1

    if args.cmd == "pin":
        try:
            ledger, _ = build_ledger_from_config(Path(args.config), Path(args.root), full_verify=True)
            lp = ledger.write_lockfile(Path(args.lock), force=bool(args.force))
            print(dumps_strict({"pinned": True, "lockfile": str(lp), "n_digests": len(ledger.entries)}))
            return 0
        except AuditFailure as exc:
            print(dumps_strict({"pinned": False, "error": str(exc)}))
            return 2

    if args.cmd == "verify-ledger":
        res = verify_ledger(
            Path(args.manifest),
            Path(args.lock),
            Path(args.root),
            config_path=Path(args.config) if args.config else None,
        )
        print(dumps_strict(res))
        return 0 if res["passed"] else 1

    if args.cmd == "check-drive":
        try:
            res = run_config_audit(
                Path(args.config),
                Path(args.root),
                Path(args.out),
                lock_path=Path(args.lock) if args.lock else None,
                strict=not args.non_strict,
            )
            print(dumps_strict(res))
            return 0
        except AuditFailure as exc:
            print(dumps_strict({"passed": False, "error": str(exc)}))
            return 2

    return 1


if __name__ == "__main__":
    sys.exit(main())
