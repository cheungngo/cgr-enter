"""
Colab-safe single-cell runner for CGR-v2 Z_NETWORK (fixes Path(__file__) NameError C7).
Loads explicit cache paths from cgr_v2_caches.yaml without Drive FUSE rglob/os.walk.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

from .governance import GovernanceLedger
from .live_checks import run_live_checks

logger = logging.getLogger("cgr_enter")


class AuditFailure(RuntimeError):
    """Raised when a HASH_MISMATCH or required audit check fails."""


def resolve_here() -> Path:
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return Path.cwd()


def resolve_studies_root() -> Path:
    drive_root = Path("/content/drive/MyDrive/Dr Uccello/00_Studies")
    if os.path.exists("/content/drive/MyDrive"):
        return drive_root
    return Path.cwd() / "00_Studies"


def run_colab_audit(
    config_path: Path,
    studies_root: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    pinned_digests: Optional[Dict[str, str]] = None,
    full_verify: bool = False,
) -> Dict[str, Any]:
    root = studies_root or resolve_studies_root()
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    caches = cfg.get("caches", {})

    ledger = GovernanceLedger(
        study_id=cfg.get("study_id", "CGR_v2_Master_Upgrade"),
        version=cfg.get("version", "v2.0.0"),
        root_dir=root,
        pinned_digests=pinned_digests or {},
    )

    for name, meta in sorted(caches.items()):
        ledger.register_cache(
            name=name,
            path=root / meta["rel_path"],
            expected_external=bool(meta.get("expected_external", False)),
            genome_build=meta.get("genome_build"),
            full_verify=full_verify,
        )

    live_results = run_live_checks(root, ledger)
    target_out = out_dir or (root / "Z_NETWORK" / "cgr_v2_enter_audit")
    mp, dp, rp = ledger.write_artifacts(target_out)

    n_mismatch = sum(1 for e in ledger.entries.values() if e["status"] == "HASH_MISMATCH")
    summary = {
        "manifest_path": str(mp),
        "deviations_path": str(dp),
        "run_log_path": str(rp),
        "n_caches": len(ledger.entries),
        "n_hash_mismatch": n_mismatch,
        "live_checks": live_results,
    }
    if n_mismatch > 0:
        raise AuditFailure(f"Audit failed with {n_mismatch} HASH_MISMATCH entries: {summary}")
    return summary
