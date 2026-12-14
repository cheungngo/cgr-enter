"""Config loader and fail-closed Colab-compatible audit/pin runner (v4.0.0, fixes G1/G2/G7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from cgr_enter.governance import AuditFailure, GovernanceLedger, sha256_file
from cgr_enter.live_checks import run_live_checks


def load_cache_config(config_path: Path) -> Tuple[Dict[str, Any], str]:
    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise AuditFailure(f"Invalid YAML config at {config_path}: expected mapping.")
    return cfg, sha256_file(config_path)


def build_ledger_from_config(
    config_path: Path,
    root_dir: Path,
    lock_path: Optional[Path] = None,
    out_dir: Optional[Path] = None,
    full_verify: bool = False,
    require_lockfile: bool = False,
) -> Tuple[GovernanceLedger, Dict[str, Any]]:
    """Build a GovernanceLedger from `cgr_v2_caches.yaml`, loading lockfile digests and sidecar cache."""
    cfg, cfg_sha = load_cache_config(config_path)
    pinned_digests: Dict[str, str] = {}
    eff_lock = lock_path or (out_dir / cfg.get("lockfile", "cache_manifest.lock.json") if out_dir else None)
    if eff_lock is not None and eff_lock.is_file():
        pinned_digests = json.loads(eff_lock.read_text(encoding="utf-8")).get("digests", {})
    elif require_lockfile:
        raise AuditFailure(f"Strict audit requires an existing lockfile; not found at {eff_lock}.")

    sidecar = (out_dir / cfg.get("sidecar_cache", ".cgr_hash_cache.json")) if out_dir else None

    ledger = GovernanceLedger(
        study_id=str(cfg.get("study_id", "CGR_STUDY")),
        version=str(cfg.get("version", "4.0.0")),
        root_dir=root_dir,
        root_anchor=str(cfg.get("root_anchor", "00_Studies")),
        pinned_digests=pinned_digests,
        sidecar_path=sidecar,
        config_sha256=cfg_sha,
        ontology_pins=cfg.get("ontology_pins", {}),
    )

    caches_cfg = cfg.get("caches", {})
    for name, spec in sorted(caches_cfg.items()):
        ledger.register_cache(
            name=name,
            path=spec["path"],
            expected_external=bool(spec.get("expected_external", False)),
            genome_build=spec.get("genome_build"),
            file_list=spec.get("file_list"),
            full_verify=full_verify,
        )

    # Check if any lockfile digest was dropped from config
    for pinned_name in sorted(pinned_digests):
        if pinned_name not in caches_cfg:
            ledger.log_deviation(
                "PINNED_CACHE_DROPPED_FROM_CONFIG",
                f"Cache {pinned_name} is in lockfile but absent from config.",
                severity_weight=1.0,
            )

    return ledger, cfg


def run_config_audit(
    config_path: Path,
    root_dir: Path,
    out_dir: Path,
    lock_path: Optional[Path] = None,
    strict: bool = True,
) -> Dict[str, Any]:
    """Run full cache registration + live checks + manifest emission; fail-closed in strict mode (G1/G2)."""
    ledger, cfg = build_ledger_from_config(
        config_path,
        root_dir,
        lock_path=lock_path,
        out_dir=out_dir,
        full_verify=strict,
        require_lockfile=strict,
    )
    live_res = run_live_checks(ledger, cfg.get("caches", {}), strict=False)
    m_path, r_path, d_path = ledger.write_artifacts(out_dir)

    drift_names = [k for k, e in ledger.entries.items() if e["status"] == "HASH_MISMATCH"]
    unpinned_names = [k for k, e in ledger.entries.items() if e["status"] == "NEW_UNPINNED"]
    missing_names = [
        k for k, e in ledger.entries.items() if e["status"] in ("MISSING_REQUIRED", "MISSING_PINNED")
    ]
    dropped_pinned: List[str] = [
        d["detail"] for d in ledger.deviations if d["code"] == "PINNED_CACHE_DROPPED_FROM_CONFIG"
    ]
    failed_live = [r for r in live_res if r["status"] in ("FAIL", "LIVE_CHECK_ERROR")]

    if strict and (drift_names or unpinned_names or missing_names or dropped_pinned or failed_live):
        raise AuditFailure(
            f"Strict audit failed: drift={drift_names}, unpinned={unpinned_names}, "
            f"missing={missing_names}, dropped_pinned={len(dropped_pinned)}, live_failures={len(failed_live)}"
        )

    return {
        "manifest": str(m_path),
        "run_log": str(r_path),
        "deviations": str(d_path),
        "live_checks": live_res,
        "drift": drift_names,
        "unpinned": unpinned_names,
        "missing": missing_names,
    }


def bootstrap_colab_study(
    *,
    study_id: str,
    drive_root: str | Path,
    cache_patterns: tuple[str, ...] = ("*.csv", "*.tsv", "*.parquet"),
    max_depth: int = 2,
) -> dict[str, Any]:
    """Single-call Colab study bootstrapper enforcing BAR_INCREMENT == 0 and bounded FUSE discovery."""
    from cgr_enter.lifted import BAR_INCREMENT
    if BAR_INCREMENT != 0:
        raise RuntimeError(f"Structural audit failure: BAR_INCREMENT={BAR_INCREMENT} != 0")
    root_p = Path(drive_root)
    _core_bglob = None
    try:
        from enter_core.governance.paths import bounded_glob as _core_bglob
    except ImportError:
        _core_bglob = None
    if _core_bglob is not None:
        discovered = [str(p) for p in _core_bglob(root_p, list(cache_patterns), max_depth=max_depth)]
        core_wired = True
    else:
        if max_depth < 0 or max_depth > 2:
            raise ValueError(f"max_depth must be in [0, 2]; got {max_depth}")
        prefixes = [""] + (["*/"] if max_depth >= 1 else []) + (["*/*/"] if max_depth >= 2 else [])
        found: list[str] = []
        if root_p.exists() and root_p.is_dir():
            for pref in prefixes:
                for pat in cache_patterns:
                    for cand in sorted(root_p.glob(f"{pref}{pat}")):
                        if cand.is_file():
                            found.append(str(cand))
        discovered = found
        core_wired = False
    return {
        "study_id": study_id,
        "drive_root": str(root_p),
        "bar_increment": BAR_INCREMENT,
        "enter_core_wired": core_wired,
        "n_discovered_files": len(discovered),
        "discovered_files": discovered,
    }
