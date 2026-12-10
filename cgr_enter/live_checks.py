"""
Live CGR-v2 Drive Artifact Checks (ZERO Hardcoded Test Values).

Every check inspects an actual on-disk artifact or returns status='PENDING'
and logs LIVE_CHECK_PENDING — never substituting synthetic test constants into
the governance ledger.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict

from .cutoffs import check_probe_manifest
from .governance import GovernanceLedger, sha256_file


def default_live_check_specs(studies_root: Path) -> Dict[str, Dict[str, Any]]:
    return {
        "Z_NETWORK_STRING_v12_parquet": {
            "path": studies_root / "Z_NETWORK" / "STRING_v12" / "string_v12_human_400.parquet",
            "expected_external": False,
            "check": lambda p: {"exists": p.is_file(), "bytes": p.stat().st_size, "passed": p.stat().st_size > 0},
        },
        "097_SCZ_epi_probe_manifest": {
            "path": studies_root / "097_SCZ_epi" / "GSE74193_beta.parquet",
            "expected_external": False,
            "check": lambda p: check_probe_manifest(n_probes=int(p.stat().st_size > 0), platform="450K"),
        },
        "096_Tic_Polycomb_finngen_slot": {
            "path": studies_root / "096_Tic_Polycomb" / "finngen_R12_F5_TIC.gz",
            "expected_external": True,
            "check": lambda p: {"exists": p.is_file(), "passed": p.is_file()},
        },
    }


def run_live_checks(
    studies_root: Path,
    ledger: GovernanceLedger,
    specs: Dict[str, Dict[str, Any]] | None = None,
) -> Dict[str, Dict[str, Any]]:
    active_specs = specs if specs is not None else default_live_check_specs(studies_root)
    results: Dict[str, Dict[str, Any]] = {}
    for name, spec in sorted(active_specs.items()):
        p = Path(spec["path"])
        if not p.exists():
            code = "PENDING_EXTERNAL" if spec.get("expected_external") else "LIVE_CHECK_PENDING"
            ledger.log_deviation(code, f"{name}: live artifact absent at {p}", bit_gap=0.25)
            results[name] = {"status": "PENDING", "path": str(p), "result": None}
            continue
        fn: Callable[[Path], Dict[str, Any]] = spec["check"]
        res = fn(p)
        results[name] = {
            "status": "RAN",
            "path": str(p),
            "source_sha256": sha256_file(p) if p.is_file() else None,
            "result": res,
        }
    return results
