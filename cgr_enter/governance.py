"""M8 (v4.0.0): Fail-closed governance ledger, strict lockfile verification (G1-G12),
persisted sidecar cache, length-prefixed Merkle hashing with unlisted-file detection,
path-traversal rejection, atomic writes, and strict JSON serialization.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy

from cgr_enter.lifted import BAR_INCREMENT, STANDING_LOCK_NOTE, LiftedValue

STRICT_OK: FrozenSet[str] = frozenset({"PINNED_MATCH"})


class AuditFailure(RuntimeError):
    """Raised when a strict governance audit fails (drift, unpinned, traversal, or live-check failure)."""


def _atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via same-directory temp file + os.replace (G7)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Pre-walk arbitrary payloads with manual dataclasses.fields recursion (G9); forbid NaN/Inf."""
    if isinstance(obj, LiftedValue):
        return _sanitize_for_strict_json(obj.to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return {
            f.name: _sanitize_for_strict_json(getattr(obj, f.name))
            for f in dataclasses.fields(obj)
        }
    if isinstance(obj, Path):
        return obj.as_posix()
    if isinstance(obj, (set, frozenset)):
        return sorted((_sanitize_for_strict_json(v) for v in obj), key=lambda x: str(x))
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float ({v}) forbidden in strict JSON.")
        return v
    if isinstance(obj, np.ndarray):
        return _sanitize_for_strict_json(obj.tolist())
    if isinstance(obj, Mapping):
        return {str(k): _sanitize_for_strict_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_for_strict_json(v) for v in obj]
    return obj


class StrictEnterEncoder(json.JSONEncoder):
    """Strict JSON encoder forbidding NaN/Infinity and supporting LiftedValue/dataclasses/numpy."""

    def encode(self, o: Any) -> str:
        return super().encode(_sanitize_for_strict_json(o))


def dumps_strict(payload: Any) -> str:
    """Serialize payload to canonical strict JSON (forbids NaN/Inf, handles dataclasses & LiftedValue)."""
    sanitized = _sanitize_for_strict_json(payload)
    return json.dumps(sanitized, indent=2, sort_keys=True, allow_nan=False)


def sha256_file(path: Union[str, Path], chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _ensure_within_root(root: Path, candidate: Path, label: str) -> Path:
    """Reject '..' segments and symlink/path escapes outside root (G4)."""
    if ".." in candidate.parts:
        raise AuditFailure(f"Path traversal ('..') forbidden in {label}: {candidate}")
    resolved_root = root.resolve()
    resolved_cand = candidate.resolve()
    try:
        resolved_cand.relative_to(resolved_root)
    except ValueError as exc:
        raise AuditFailure(
            f"Path escapes root_dir in {label}: {resolved_cand} is outside {resolved_root}"
        ) from exc
    return resolved_cand


def merkle_sha256_directory(
    directory: Union[str, Path],
    file_list: Sequence[str],
    reject_unlisted: bool = True,
) -> Tuple[str, int, List[str], List[str]]:
    """Compute length-prefixed Merkle SHA-256 over an explicit recursive `file_list` (G5).

    Uses unambiguous `<len>:<relpath>\\0<sha256>\\n` framing, rejects path traversal (`..`),
    and detects unlisted files present inside `directory`.
    Returns `(digest, total_bytes, sorted_file_list, unlisted_files)`.
    """
    base = Path(directory).resolve()
    if not file_list:
        raise ValueError(
            f"Directory cache {base.name} requires an explicit non-empty file_list in config (G5)."
        )

    rel_sorted: List[str] = []
    for f in file_list:
        p_rel = Path(f)
        if p_rel.is_absolute() or ".." in p_rel.parts:
            raise AuditFailure(f"Unsafe directory member path in file_list: {f}")
        rel_sorted.append(p_rel.as_posix())
    rel_sorted = sorted(set(rel_sorted))

    actual_files = sorted(
        p.relative_to(base).as_posix()
        for p in base.rglob("*")
        if p.is_file()
    )
    listed_set = set(rel_sorted)
    unlisted = [f for f in actual_files if f not in listed_set]
    if reject_unlisted and unlisted:
        raise AuditFailure(
            f"Unlisted files detected in directory cache {base.name}: {unlisted}"
        )

    h = hashlib.sha256()
    total_bytes = 0
    for rel in rel_sorted:
        fp = _ensure_within_root(base, base / rel, f"directory member {rel}")
        if not fp.is_file():
            raise FileNotFoundError(f"Expected directory member missing: {rel}")
        digest = sha256_file(fp)
        total_bytes += fp.stat().st_size
        record = f"{len(rel)}:{rel}\0{digest}\n".encode("utf-8")
        h.update(record)
    return h.hexdigest(), total_bytes, rel_sorted, unlisted


def _safe_pkg_version(name: str) -> Optional[str]:
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "installed"))
    except ImportError:
        return None


def _git_commit_or_none(cwd: Optional[Path]) -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(cwd) if cwd else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


@dataclasses.dataclass
class GovernanceLedger:
    study_id: str
    version: str
    root_dir: Path
    root_anchor: str = "00_Studies"
    pinned_digests: Dict[str, str] = dataclasses.field(default_factory=dict)
    sidecar_path: Optional[Path] = None
    config_sha256: Optional[str] = None
    ontology_pins: Dict[str, str] = dataclasses.field(default_factory=dict)
    entries: Dict[str, Dict[str, Any]] = dataclasses.field(default_factory=dict)
    deviations: List[Dict[str, Any]] = dataclasses.field(default_factory=list)
    sidecar_cache: Dict[str, Dict[str, Any]] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir).resolve()
        if self.sidecar_path is not None:
            self.sidecar_path = Path(self.sidecar_path)
            if self.sidecar_path.is_file():
                try:
                    self.sidecar_cache = json.loads(self.sidecar_path.read_text(encoding="utf-8"))
                except Exception:
                    self.sidecar_cache = {}

    def _rel_path(self, path: Path) -> str:
        resolved = _ensure_within_root(self.root_dir, path, "cache path")
        return resolved.relative_to(self.root_dir).as_posix()

    def _hash_with_sidecar(self, path: Path, full_verify: bool = False) -> Tuple[str, int]:
        rel = self._rel_path(path)
        st = path.stat()
        cached = self.sidecar_cache.get(rel)
        if (
            not full_verify
            and cached is not None
            and cached.get("size") == st.st_size
            and cached.get("mtime_ns") == st.st_mtime_ns
        ):
            return str(cached["sha256"]), int(st.st_size)
        digest = sha256_file(path)
        self.sidecar_cache[rel] = {
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": digest,
        }
        return digest, int(st.st_size)

    def register_cache(
        self,
        name: str,
        path: Union[str, Path],
        expected_external: bool = False,
        genome_build: Optional[str] = None,
        n_rows: Optional[int] = None,
        file_list: Optional[Sequence[str]] = None,
        full_verify: bool = False,
        reject_unlisted: bool = True,
    ) -> Dict[str, Any]:
        raw_p = Path(path)
        if ".." in raw_p.parts:
            raise AuditFailure(f"Path traversal ('..') forbidden for cache {name}: {path}")
        p = raw_p if raw_p.is_absolute() else (self.root_dir / raw_p)
        rel = self._rel_path(p)
        pinned = self.pinned_digests.get(name)

        if not p.exists():
            # G2/G10: A cache that is already pinned in the lockfile cannot silently become PENDING_EXTERNAL.
            if pinned is not None:
                status = "MISSING_PINNED"
                self.log_deviation(
                    "MISSING_PINNED_CACHE",
                    f"Pinned cache {name} ({rel}) is absent on disk.",
                    severity_weight=1.0,
                )
            elif expected_external:
                status = "PENDING_EXTERNAL"
            else:
                status = "MISSING_REQUIRED"
                self.log_deviation(
                    "MISSING_REQUIRED_CACHE",
                    f"Required cache absent at {rel}",
                    severity_weight=1.0,
                )
            entry = {
                "name": name,
                "path": rel,
                "kind": "directory" if file_list else "file",
                "status": status,
                "sha256": None,
                "pinned_sha256": pinned,
                "bytes": None,
                "genome_build": genome_build,
                "n_rows": n_rows,
                "file_list": sorted(file_list) if file_list else None,
                "unlisted_files": [],
            }
            self.entries[name] = entry
            return entry

        unlisted: List[str] = []
        if p.is_dir():
            digest, nbytes, flist, unlisted = merkle_sha256_directory(
                p, file_list or [], reject_unlisted=reject_unlisted
            )
            kind = "directory"
        else:
            digest, nbytes = self._hash_with_sidecar(p, full_verify=full_verify)
            flist = None
            kind = "file"

        if pinned is None:
            status = "NEW_UNPINNED"
            self.log_deviation(
                "NEW_UNPINNED_CACHE",
                f"Cache {name} ({rel}) is not pinned in lockfile.",
                severity_weight=0.5,
            )
        elif digest == pinned:
            status = "PINNED_MATCH"
        else:
            status = "HASH_MISMATCH"
            self.log_deviation(
                "CACHE_HASH_MISMATCH",
                f"Cache {name} ({rel}) drifted from pinned digest.",
                severity_weight=1.0,
            )

        entry = {
            "name": name,
            "path": rel,
            "kind": kind,
            "status": status,
            "sha256": digest,
            "pinned_sha256": pinned,
            "bytes": nbytes,
            "genome_build": genome_build,
            "n_rows": n_rows,
            "file_list": flist,
            "unlisted_files": unlisted,
        }
        self.entries[name] = entry
        return entry

    def log_deviation(self, code: str, detail: str, severity_weight: float = 0.0) -> None:
        self.deviations.append(
            {
                "code": str(code),
                "detail": str(detail),
                "severity_weight": float(severity_weight),
            }
        )

    def canonical_manifest_dict(self) -> Dict[str, Any]:
        """Timestamp-free deterministic manifest dictionary."""
        return {
            "study_id": self.study_id,
            "version": self.version,
            "root_anchor": self.root_anchor,
            "bar_increment": BAR_INCREMENT,
            "standing_lock": STANDING_LOCK_NOTE,
            "config_sha256": self.config_sha256,
            "ontology_pins": dict(sorted(self.ontology_pins.items())),
            "caches": [self.entries[k] for k in sorted(self.entries)],
            "n_deviations": len(self.deviations),
            "total_severity_weight": round(sum(d["severity_weight"] for d in self.deviations), 4),
            "deviations": list(self.deviations),
        }

    def write_lockfile(self, lock_path: Union[str, Path], force: bool = False) -> Path:
        """Write deterministic `cache_manifest.lock.json` atomically; refuse overwrite without force (G6)."""
        lp = Path(lock_path)
        if lp.exists() and not force:
            raise AuditFailure(
                f"Lockfile {lp} already exists; refusing to overwrite without force=True (G6)."
            )
        if lp.exists() and force:
            ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            backup = lp.with_name(f"{lp.name}.bak.{ts}")
            shutil.copy2(lp, backup)

        digests = {
            k: e["sha256"]
            for k, e in sorted(self.entries.items())
            if e.get("sha256") is not None
        }
        payload = {
            "study_id": self.study_id,
            "version": self.version,
            "root_anchor": self.root_anchor,
            "config_sha256": self.config_sha256,
            "digests": digests,
        }
        _atomic_write_text(lp, dumps_strict(payload) + "\n")
        return lp

    def write_artifacts(self, out_dir: Union[str, Path]) -> Tuple[Path, Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        manifest_path = out / "cache_manifest.json"
        _atomic_write_text(manifest_path, dumps_strict(self.canonical_manifest_dict()) + "\n")

        pkg_dir = Path(__file__).resolve().parent
        git_commit = _git_commit_or_none(pkg_dir) or _git_commit_or_none(self.root_dir)

        run_log = {
            "study_id": self.study_id,
            "version": self.version,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "git_commit": git_commit,
            "config_sha256": self.config_sha256,
            "packages": {
                "cgr_enter_version": "5.1.0", "study_version": self.version,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "shapely": _safe_pkg_version("shapely"),
                "pyarrow": _safe_pkg_version("pyarrow"),
            },
            "ontology_pins": self.ontology_pins,
        }
        run_log_path = out / "run_log.json"
        _atomic_write_text(run_log_path, dumps_strict(run_log) + "\n")

        dev_lines = [
            f"# Deviations Ledger — {self.study_id} (v{self.version})",
            "",
            f"- Standing lock: `{STANDING_LOCK_NOTE}`",
            f"- Total deviations: `{len(self.deviations)}`",
            f"- Total severity weight: `{round(sum(d['severity_weight'] for d in self.deviations), 4)}`",
            "",
        ]
        if not self.deviations:
            dev_lines.append("No deviations recorded.")
        else:
            dev_lines.append("| Code | Severity Weight | Detail |")
            dev_lines.append("|---|---:|---|")
            for d in self.deviations:
                dev_lines.append(f"| `{d['code']}` | {d['severity_weight']:.2f} | {d['detail']} |")
        dev_path = out / "DEVIATIONS.md"
        _atomic_write_text(dev_path, "\n".join(dev_lines) + "\n")

        sidecar_target = self.sidecar_path or (out / ".cgr_hash_cache.json")
        _atomic_write_text(sidecar_target, dumps_strict(self.sidecar_cache) + "\n")

        return manifest_path, run_log_path, dev_path


def verify_ledger(
    manifest_path: Union[str, Path],
    lock_path: Union[str, Path],
    root_dir: Union[str, Path],
    config_path: Optional[Union[str, Path]] = None,
    allow_pending_external: bool = True,
) -> Dict[str, Any]:
    """Verify manifest AND on-disk files strictly against the pinned lockfile (G1-G12).

    Checks:
    1. Standing lock (`bar_increment == 0`, `standing_lock == STANDING_LOCK_NOTE`).
    2. Optional `config_sha256` and `version` agreement when `config_path` is provided.
    3. Every lockfile key MUST appear in manifest with `PINNED_MATCH` (pinned caches cannot
       vanish or downgrade to `PENDING_EXTERNAL`).
    4. No manifest entry may have `HASH_MISMATCH`, `NEW_UNPINNED`, `MISSING_REQUIRED`, or
       `MISSING_PINNED`.
    5. Path traversal (`..` or escape outside `root_dir`) is rejected.
    6. On-disk re-hashing (including unlisted-file check for directories) must match both
       `manifest["sha256"]` and `lock_digests[name]`.
    """
    mp = Path(manifest_path)
    lp = Path(lock_path)
    root = Path(root_dir).resolve()

    manifest = json.loads(mp.read_text(encoding="utf-8"))
    lock_payload = json.loads(lp.read_text(encoding="utf-8"))
    lock_digests: Dict[str, str] = lock_payload.get("digests", {})

    mismatches: List[str] = []
    verified_count = 0

    if manifest.get("bar_increment") != BAR_INCREMENT:
        mismatches.append(f"standing_lock: bar_increment={manifest.get('bar_increment')} != {BAR_INCREMENT}")
    if manifest.get("standing_lock") != STANDING_LOCK_NOTE:
        mismatches.append("standing_lock: standing_lock text mismatch")

    if config_path is not None:
        cp = Path(config_path)
        obs_cfg_sha = sha256_file(cp)
        if manifest.get("config_sha256") != obs_cfg_sha:
            mismatches.append("config: manifest config_sha256 does not match config file")
        if lock_payload.get("config_sha256") is not None and lock_payload.get("config_sha256") != obs_cfg_sha:
            mismatches.append("config: lockfile config_sha256 does not match config file")

    if lock_payload.get("version") is not None and manifest.get("version") != lock_payload.get("version"):
        mismatches.append(
            f"version: manifest={manifest.get('version')} != lockfile={lock_payload.get('version')}"
        )

    entries_by_name: Dict[str, Dict[str, Any]] = {}
    for entry in manifest.get("caches", []):
        name = entry["name"]
        if name in entries_by_name:
            mismatches.append(f"{name}: duplicate entry in manifest")
            continue
        entries_by_name[name] = entry

    # Check lockfile completeness: every pinned key must be present in manifest
    for pinned_name in sorted(lock_digests):
        if pinned_name not in entries_by_name:
            mismatches.append(f"{pinned_name}: present in lockfile but missing from manifest")

    for name, entry in sorted(entries_by_name.items()):
        status = entry.get("status")
        rel = str(entry["path"])

        if status == "PENDING_EXTERNAL":
            if name in lock_digests:
                mismatches.append(f"{name}: pinned in lockfile but downgraded to PENDING_EXTERNAL")
            elif not allow_pending_external:
                mismatches.append(f"{name}: PENDING_EXTERNAL disallowed in strict verification")
            continue

        if status not in STRICT_OK:
            mismatches.append(f"{name}: unacceptable status {status}")
            continue
        if name not in lock_digests:
            mismatches.append(f"{name}: missing from lockfile")
            continue

        try:
            raw_rel = Path(rel)
            if raw_rel.is_absolute() or ".." in raw_rel.parts:
                raise AuditFailure(f"unsafe path {rel}")
            fp = _ensure_within_root(root, root / raw_rel, f"manifest entry {name}")
        except AuditFailure as exc:
            mismatches.append(f"{name}: {exc}")
            continue

        if not fp.exists():
            mismatches.append(f"{name}: vanished at {rel}")
            continue

        if entry.get("kind") == "directory":
            flist = entry.get("file_list") or []
            if not flist:
                mismatches.append(f"{name}: directory missing file_list in manifest")
                continue
            try:
                obs_digest, _, _, _ = merkle_sha256_directory(fp, flist, reject_unlisted=True)
            except (AuditFailure, FileNotFoundError, ValueError) as exc:
                mismatches.append(f"{name}: directory verification failed ({exc})")
                continue
        else:
            obs_digest = sha256_file(fp)

        if obs_digest != lock_digests[name]:
            mismatches.append(f"{name}: on-disk digest drift against lockfile")
            continue
        if entry.get("sha256") != lock_digests[name]:
            mismatches.append(f"{name}: manifest sha256 disagrees with lockfile")
            continue
        verified_count += 1

    return {
        "passed": len(mismatches) == 0,
        "verified_count": verified_count,
        "n_pinned": len(lock_digests),
        "mismatches": mismatches,
        "root_anchor": manifest.get("root_anchor"),
    }
