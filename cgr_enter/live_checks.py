"""Live Google Drive / local cache checks strictly isolated from offline unit tests (v4.0.0, fixes G3).

Reads real Parquet row counts and column schemas via pyarrow footer metadata (zero full-file load),
reuses ledger digests without re-hashing, fails closed on unknown check kinds or absent required caches,
and records root-relative paths only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

from cgr_enter.cutoffs import check_probe_manifest
from cgr_enter.governance import AuditFailure, GovernanceLedger


def _parquet_row_count(path: Path) -> int:
    """Read exact row count from Parquet footer metadata without loading the table into RAM."""
    import pyarrow.parquet as pq

    return int(pq.read_metadata(path).num_rows)


def _parquet_column_names(path: Path) -> List[str]:
    """Read Parquet column names from schema metadata without loading data into RAM."""
    import pyarrow.parquet as pq

    return list(pq.read_schema(path).names)


def run_live_checks(
    ledger: GovernanceLedger,
    cache_specs: Dict[str, Dict[str, Any]],
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """Run live checks over registered caches using root-relative paths (fail-closed G3)."""
    results: List[Dict[str, Any]] = []
    any_failed = False

    for name, spec in sorted(cache_specs.items()):
        check_kind = spec.get("live_check")
        if not check_kind:
            continue
        expected_external = bool(spec.get("expected_external", False))
        entry = ledger.entries.get(name)
        if entry is None or entry.get("sha256") is None:
            if expected_external and (entry is None or entry.get("status") == "PENDING_EXTERNAL"):
                results.append({"cache": name, "check": check_kind, "status": "SKIPPED_ABSENT"})
            else:
                any_failed = True
                detail = f"Required or pinned cache {name} absent during live check {check_kind}"
                results.append({"cache": name, "check": check_kind, "status": "FAIL", "detail": detail})
                ledger.log_deviation("LIVE_CHECK_MISSING_CACHE", detail, severity_weight=1.0)
            continue

        rel_path = entry["path"]
        full_path = ledger.root_dir / rel_path
        try:
            if check_kind == "probe_manifest_450k":
                n_rows = _parquet_row_count(full_path)
                entry["n_rows"] = n_rows
                chk = check_probe_manifest(n_probes=n_rows, platform=spec.get("platform", "450K"))
                passed = bool(chk["passed"])
                detail = f"{rel_path}: observed={n_rows} ({chk['status']})"
            elif check_kind == "parquet_nonempty_rows":
                n_rows = _parquet_row_count(full_path)
                entry["n_rows"] = n_rows
                req_cols: Sequence[str] = spec.get("required_columns", [])
                missing_cols: List[str] = []
                if req_cols:
                    obs_cols = set(_parquet_column_names(full_path))
                    missing_cols = [c for c in req_cols if c not in obs_cols]
                passed = (n_rows > 0) and (len(missing_cols) == 0)
                detail = f"{rel_path}: rows={n_rows}"
                if missing_cols:
                    detail += f", missing_columns={missing_cols}"
            elif check_kind == "parquet_schema_columns":
                req_cols = spec.get("required_columns", [])
                if not req_cols:
                    raise ValueError("parquet_schema_columns requires non-empty required_columns in config")
                obs_cols = set(_parquet_column_names(full_path))
                missing_cols = [c for c in req_cols if c not in obs_cols]
                passed = len(missing_cols) == 0
                detail = f"{rel_path}: missing_columns={missing_cols}"
            else:
                # G3: Fail closed on unknown live_check names instead of silently passing.
                passed = False
                detail = f"{rel_path}: unknown live_check kind '{check_kind}' (fail-closed G3)"

            status = "PASS" if passed else "FAIL"
            results.append({"cache": name, "check": check_kind, "status": status, "detail": detail})
            if not passed:
                any_failed = True
                ledger.log_deviation("LIVE_CHECK_FAILED", f"{name} ({check_kind}): {detail}", severity_weight=1.0)
        except Exception as exc:
            any_failed = True
            err_msg = f"{rel_path}: {type(exc).__name__}: {exc}"
            results.append({"cache": name, "check": check_kind, "status": "LIVE_CHECK_ERROR", "detail": err_msg})
            ledger.log_deviation("LIVE_CHECK_ERROR", f"{name} ({check_kind}): {err_msg}", severity_weight=1.0)

    if strict and any_failed:
        raise AuditFailure("One or more live cache checks failed; see DEVIATIONS.md.")
    return results
