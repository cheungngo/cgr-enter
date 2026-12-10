"""Config loader and Colab-compatible audit/pin runner (fixes G2, G5, G6)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import yaml

from cgr_enter.governance import AuditFailure, GovernanceLedger, sha256_file
from cgr_enter.live_checks import run_live_checks


def load_cache_config(config_path: Path) -> Tuple[Dict[str, Any], str]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    return cfg, sha256_file(config_path)


def build_ledger_from_config(
    config_path: Path,
    root_dir: Path,
    lock_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    full_verify: bool = False,
) -> Tuple[GovernanceLedger, Dict[str, Any]]:
    """Build a GovernanceLedger from `cgr_v2_caches.yaml`, loading lockfile digests and sidecar cache."""
    cfg, cfg_sha = load_cache_config(config_path)
    pinned_digests: Dict[str, str] = {}
    eff_lock = lock_path or (out_dir / cfg.get("lockfile", "cache_manifest.lock.json") if out_dir else None)
    if eff_lock is not None and eff_lock.is_file():
        pinned_digests = json.loads(eff_lock.read_text(encoding="utf-8")).get("digests", {})

    sidecar = (out_dir / cfg.get("sidecar_cache", ".cgr_hash_cache.json")) if out_dir else None

    ledger = GovernanceLedger(
        study_id=str(cfg.get("study_id", "CGR_STUDY")),
        version=str(cfg.get("version", "3.0.0")),
        root_dir=root_dir,
        root_anchor=str(cfg.get("root_anchor", "00_Studies")),
        pinned_digests=pinned_digests,
        sidecar_path=sidecar,
        config_sha256=cfg_sha,
        ontology_pins=cfg.get("ontology_pins", {}),
    )

    for name, spec in sorted(cfg.get("caches", {}).items()):
        ledger.register_cache(
            name=name,
            path=spec["path"],
            expected_external=bool(spec.get("expected_external", False)),
            genome_build=spec.get("genome_build"),
            file_list=spec.get("file_list"),
            full_verify=full_verify,
        )

    return ledger, cfg


def run_config_audit(
    config_path: Path,
    root_dir: Path,
    out_dir: Path,
    lock_path: Optional[Path] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Run full cache registration + live checks + manifest emission; raises AuditFailure on drift in strict mode."""
    ledger, cfg = build_ledger_from_config(config_path, root_dir, lock_path=lock_path, out_dir=out_dir)
    live_res = run_live_checks(ledger, cfg.get("caches", {}), strict=False)
    m_path, r_path, d_path = ledger.write_artifacts(out_dir)

    drift_names = [k for k, e in ledger.entries.items() if e["status"] == "HASH_MISMATCH"]
    failed_live = [r for r in live_res if r["status"] in ("FAIL", "LIVE_CHECK_ERROR")]
    if strict and (drift_names or failed_live):
        raise AuditFailure(f"Audit failed: drift={drift_names}, live_failures={len(failed_live)}")

    return {
        "manifest": str(m_path),
        "run_log": str(r_path),
        "deviations": str(d_path),
        "live_checks": live_res,
        "drift": drift_names,
    }
