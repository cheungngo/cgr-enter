"""Live Google Drive / local cache checks strictly isolated from offline unit tests (fixes G1, G7, G8).

Reads real Parquet row counts via pyarrow metadata (zero full-file load), reuses ledger digests
without re-hashing, catches exceptions as LIVE_CHECK_ERROR, and records root-relative paths only.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from cgr_enter.cutoffs import check_probe_manifest
from cgr_enter.governance import AuditFailure, GovernanceLedger


def _parquet_row_count(path: Path) -> int:
    """Read exact row count from Parquet footer metadata without loading the table into RAM (fixes G1)."""
    import pyarrow.parquet as pq

    return int(pq.read_metadata(path).num_rows)


def run_live_checks(
    ledger: GovernanceLedger,
    cache_specs: Dict[str, Dict[str, Any]],
    strict: bool = False,
) -> List[Dict[str, Any]]:
    """Run live checks over registered caches using root-relative paths and reusing ledger hashes (fixes G1/G7/G8)."""
    results: List[Dict[str, Any]] = []
    any_failed = False

    for name, spec in sorted(cache_specs.items()):
        check_kind = spec.get("live_check")
        if not check_kind:
            continue
        entry = ledger.entries.get(name)
        if entry is None or entry.get("sha256") is None:
            results.append({"cache": name, "check": check_kind, "status": "SKIPPED_ABSENT"})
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
                passed = n_rows > 0
                detail = f"{rel_path}: rows={n_rows}"
            else:
                passed = True
                detail = f"{rel_path}: no-op check {check_kind}"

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
