"""M8: Deterministic governance ledger, lockfile verification (G2-G4), persisted sidecar cache (G6),
length-prefixed Merkle hashing (G5), and strict JSON serialization (dataclasses, frozensets, np.bool_).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import scipy

from cgr_enter.lifted import BAR_INCREMENT, STANDING_LOCK_NOTE, LiftedValue


class AuditFailure(RuntimeError):
    """Raised when a strict governance audit fails (hash drift or live check failure)."""


def _sanitize_for_strict_json(obj: Any) -> Any:
    """Pre-walk arbitrary payloads to convert dataclasses, LiftedValue, sets, numpy scalars, and forbid NaN/Inf."""
    if isinstance(obj, LiftedValue):
        return _sanitize_for_strict_json(obj.to_dict())
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return _sanitize_for_strict_json(dataclasses.asdict(obj))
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


def merkle_sha256_directory(
    directory: Union[str, Path],
    file_list: Sequence[str],
) -> Tuple[str, int, List[str]]:
    """Compute length-prefixed Merkle SHA-256 over an explicit recursive `file_list` (fixes G5).

    Uses unambiguous `<len>:<relpath>\\0<sha256>\\n` framing so special characters cannot collide.
    """
    base = Path(directory)
    if not file_list:
        raise ValueError(
            f"Directory cache {base.name} requires an explicit non-empty file_list in config (fixes G5)."
        )
    rel_sorted = sorted(Path(f).as_posix() for f in file_list)
    h = hashlib.sha256()
    total_bytes = 0
    for rel in rel_sorted:
        fp = base / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Expected directory member missing: {rel}")
        digest = sha256_file(fp)
        total_bytes += fp.stat().st_size
        record = f"{len(rel)}:{rel}\0{digest}\n".encode("utf-8")
        h.update(record)
    return h.hexdigest(), total_bytes, rel_sorted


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
        resolved = path.resolve()
        try:
            return resolved.relative_to(self.root_dir).as_posix()
        except ValueError:
            return path.as_posix()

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
    ) -> Dict[str, Any]:
        p = Path(path)
        if not p.is_absolute():
            p = self.root_dir / p
        rel = self._rel_path(p)
        pinned = self.pinned_digests.get(name)

        if not p.exists():
            status = "PENDING_EXTERNAL" if expected_external else "MISSING_REQUIRED"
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
            }
            self.entries[name] = entry
            if not expected_external:
                self.log_deviation("MISSING_REQUIRED_CACHE", f"Required cache absent at {rel}", severity_weight=1.0)
            return entry

        if p.is_dir():
            digest, nbytes, flist = merkle_sha256_directory(p, file_list or [])
            kind = "directory"
        else:
            digest, nbytes = self._hash_with_sidecar(p, full_verify=full_verify)
            flist = None
            kind = "file"

        if pinned is None:
            status = "NEW_UNPINNED"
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

    def write_lockfile(self, lock_path: Union[str, Path]) -> Path:
        """Write deterministic `cache_manifest.lock.json` from all observed cache digests (fixes G2)."""
        digests = {
            k: e["sha256"]
            for k, e in sorted(self.entries.items())
            if e.get("sha256") is not None
        }
        lp = Path(lock_path)
        lp.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "study_id": self.study_id,
            "version": self.version,
            "root_anchor": self.root_anchor,
            "digests": digests,
        }
        lp.write_text(dumps_strict(payload) + "\n", encoding="utf-8")
        return lp

    def write_artifacts(self, out_dir: Union[str, Path]) -> Tuple[Path, Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        manifest_path = out / "cache_manifest.json"
        manifest_path.write_text(dumps_strict(self.canonical_manifest_dict()) + "\n", encoding="utf-8")

        run_log = {
            "study_id": self.study_id,
            "version": self.version,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "git_commit": _git_commit_or_none(self.root_dir),
            "config_sha256": self.config_sha256,
            "packages": {
                "cgr_enter": self.version,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "shapely": _safe_pkg_version("shapely"),
                "pyarrow": _safe_pkg_version("pyarrow"),
            },
            "ontology_pins": self.ontology_pins,
        }
        run_log_path = out / "run_log.json"
        run_log_path.write_text(dumps_strict(run_log) + "\n", encoding="utf-8")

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
        dev_path.write_text("\n".join(dev_lines) + "\n", encoding="utf-8")

        # Persist sidecar cache (fixes G6)
        sidecar_target = self.sidecar_path or (out / ".cgr_hash_cache.json")
        sidecar_target.write_text(dumps_strict(self.sidecar_cache) + "\n", encoding="utf-8")

        return manifest_path, run_log_path, dev_path


def verify_ledger(
    manifest_path: Union[str, Path],
    lock_path: Union[str, Path],
    root_dir: Union[str, Path],
) -> Dict[str, Any]:
    """Verify manifest AND on-disk files strictly against the pinned lockfile (fixes G3/G4/G5).

    Fails if any cache has a status outside {'PINNED_MATCH', 'PENDING_EXTERNAL'}, if a lockfile
    entry is missing, or if on-disk re-hashing diverges from the lockfile digest.
    """
    mp = Path(manifest_path)
    lp = Path(lock_path)
    root = Path(root_dir).resolve()

    manifest = json.loads(mp.read_text(encoding="utf-8"))
    lock_digests: Dict[str, str] = json.loads(lp.read_text(encoding="utf-8")).get("digests", {})

    mismatches: List[str] = []
    verified_count = 0

    for entry in manifest.get("caches", []):
        name = entry["name"]
        status = entry.get("status")
        rel = entry["path"]
        if status not in ("PINNED_MATCH", "PENDING_EXTERNAL"):
            mismatches.append(f"{name}: unacceptable status {status}")
            continue
        if status == "PENDING_EXTERNAL":
            continue
        if name not in lock_digests:
            mismatches.append(f"{name}: missing from lockfile")
            continue

        fp = root / rel
        if not fp.exists():
            mismatches.append(f"{name}: vanished at {rel}")
            continue
        if entry.get("kind") == "directory":
            flist = entry.get("file_list") or []
            if not flist:
                mismatches.append(f"{name}: directory missing file_list in manifest")
                continue
            obs_digest, _, _ = merkle_sha256_directory(fp, flist)
        else:
            obs_digest = sha256_file(fp)

        if obs_digest != lock_digests[name]:
            mismatches.append(f"{name}: on-disk digest drift against lockfile")
            continue
        verified_count += 1

    return {
        "passed": len(mismatches) == 0,
        "verified_count": verified_count,
        "mismatches": mismatches,
        "root_anchor": manifest.get("root_anchor"),
    }
