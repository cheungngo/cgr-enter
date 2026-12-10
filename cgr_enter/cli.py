"""Command-line interface for cgr-enter v2.0.0."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .ast_guard import lint_file
from .colab_compat import AuditFailure, run_colab_audit
from .governance import dumps_strict, verify_ledger


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="cgr-enter", description="CGR-v2 Enter Engine v2.0.0 CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_audit = sub.add_parser("audit", help="Run explicit cache manifest and live-check audit")
    p_audit.add_argument("--config", type=Path, required=True)
    p_audit.add_argument("--studies-root", type=Path, default=None)
    p_audit.add_argument("--out", type=Path, required=True)
    p_audit.add_argument("--full-verify", action="store_true")

    p_ver = sub.add_parser("verify-ledger", help="Machine-check cache_manifest.json against disk")
    p_ver.add_argument("manifest", type=Path)
    p_ver.add_argument("--root", type=Path, default=None)

    p_lint = sub.add_parser("lint-ast", help="Run Enter-Q static AST quarantine linter on Python files")
    p_lint.add_argument("files", nargs="+", type=Path)

    args = parser.parse_args(argv)

    if args.cmd == "audit":
        try:
            res = run_colab_audit(
                config_path=args.config,
                studies_root=args.studies_root,
                out_dir=args.out,
                full_verify=args.full_verify,
            )
            print(dumps_strict(res))
            return 0
        except AuditFailure as exc:
            print(str(exc), file=sys.stderr)
            return 2

    if args.cmd == "verify-ledger":
        res = verify_ledger(args.manifest, root_dir=args.root)
        print(dumps_strict(res))
        return 0 if res["passed"] else 1

    if args.cmd == "lint-ast":
        all_viols = {}
        for f in args.files:
            viols = lint_file(f)
            if viols:
                all_viols[str(f)] = [{"line": v.line, "code": v.code, "detail": v.detail} for v in viols]
        print(json.dumps({"passed": len(all_viols) == 0, "violations": all_viols}, indent=2))
        return 0 if len(all_viols) == 0 else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
