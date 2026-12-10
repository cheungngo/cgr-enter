"""
M8: Deterministic Canonical Cache Manifests, Lockfile Verification, and DEVIATIONS.md.

Fixes all v1.0 defects:
- Separates canonical deterministic `cache_manifest.json` (sorted keys, relative paths,
  ZERO timestamps, `bytes: None` when absent) from `run_log.json` (timestamps, host, versions).
- Implements true lockfile statuses: PINNED_MATCH, HASH_MISMATCH, NEW_UNPINNED,
  MISSING_LOCAL, and PENDING_EXTERNAL (distinguishing local typos from absent external cohorts).
- Supports Merkle-style directory hashing (for 182 Visium sections) and (path, size, mtime_ns)
  sidecar hash caching.
- Integrates Oai272-A conditional bit-gap accounting into DEVIATIONS.md and provides
  `verify_ledger()` to machine-check manifests.
- Strict JSON serialization (`allow_nan=False`) handling LiftedValue, Enums, and NumPy types.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from .lifted import BAR_INCREMENT, STANDING_LOCK_NOTE, LiftedValue


class StrictEnterEncoder(json.JSONEncoder):
    """Strict JSON encoder forbidding NaN/Infinity and serializing LiftedValue/Enum/NumPy."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, LiftedValue):
            return obj.to_dict()
        if isinstance(obj, Enum):
            return obj.value
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            v = float(obj)
            if not math.isfinite(v):
                return {"status": "NON_FINITE", "repr": str(v)}
            return v
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def dumps_strict(payload: Any) -> str:
    return json.dumps(payload, cls=StrictEnterEncoder, indent=2, sort_keys=True, allow_nan=False)


def sha256_file(path: Union[str, Path]) -> str:
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def merkle_sha256_directory(directory: Union[str, Path], file_list: Optional[Sequence[str]] = None) -> Tuple[str, int]:
    """Deterministic Merkle digest over explicit file list (or sorted direct children; no rglob)."""
    d = Path(directory)
    if file_list is not None:
        rel_files = sorted(file_list)
    else:
        rel_files = sorted(p.name for p in d.iterdir() if p.is_file())
    h = hashlib.sha256()
    total_bytes = 0
    for rel in rel_files:
        fp = d / rel
        if not fp.is_file():
            raise FileNotFoundError(f"Expected file missing in directory cache: {fp}")
        total_bytes += fp.stat().st_size
        h.update(f"{rel}:{sha256_file(fp)}\n".encode("utf-8"))
    return h.hexdigest(), total_bytes


def atomic_write_text(path: Union[str, Path], text: str) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, p)


@dataclass
class GovernanceLedger:
    study_id: str
    version: str
    root_dir: Optional[Path] = None
    pinned_digests: Dict[str, str] = field(default_factory=dict)
    entries: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    deviations: List[Dict[str, Any]] = field(default_factory=list)
    sidecar_cache: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def _hash_with_sidecar(self, p: Path, full_verify: bool = False) -> Tuple[str, int]:
        st = p.stat()
        key = str(p)
        cached = self.sidecar_cache.get(key)
        if (
            not full_verify
            and cached is not None
            and cached.get("size") == st.st_size
            and cached.get("mtime_ns") == st.st_mtime_ns
        ):
            return str(cached["sha256"]), int(st.st_size)
        digest = sha256_file(p)
        self.sidecar_cache[key] = {"size": st.st_size, "mtime_ns": st.st_mtime_ns, "sha256": digest}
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
        rel_path = str(p.relative_to(self.root_dir)) if (self.root_dir and p.is_relative_to(self.root_dir)) else str(p)

        if p.exists():
            if p.is_dir():
                digest, n_bytes = merkle_sha256_directory(p, file_list=file_list)
                kind = "DIRECTORY_MERKLE"
            else:
                digest, n_bytes = self._hash_with_sidecar(p, full_verify=full_verify)
                kind = "FILE"

            pinned = self.pinned_digests.get(name)
            if pinned is None:
                status = "NEW_UNPINNED"
            elif pinned == digest:
                status = "PINNED_MATCH"
            else:
                status = "HASH_MISMATCH"
                self.log_deviation(
                    "HASH_MISMATCH",
                    f"Cache '{name}' digest drift: expected {pinned[:12]}..., observed {digest[:12]}...",
                    bit_gap=1.0,
                )

            entry = {
                "name": name,
                "path": rel_path,
                "kind": kind,
                "sha256": digest,
                "bytes": n_bytes,
                "n_rows": n_rows,
                "genome_build": genome_build,
                "status": status,
                "missing_reason": None,
            }
        else:
            status = "PENDING_EXTERNAL" if expected_external else "MISSING_LOCAL"
            entry = {
                "name": name,
                "path": rel_path,
                "kind": "ABSENT",
                "sha256": None,
                "bytes": None,  # Never 0: preserves bot_MISS != 0.0
                "n_rows": None,
                "genome_build": genome_build,
                "status": status,
                "missing_reason": status,
            }
            self.log_deviation(
                status,
                f"Cache '{name}' absent at {rel_path}; recorded with bytes=None ({status}).",
                bit_gap=0.5,
            )

        self.entries[name] = entry
        return entry

    def log_deviation(self, code: str, detail: str, bit_gap: float = 0.0) -> None:
        self.deviations.append({
            "code": code,
            "detail": detail,
            "bit_gap_oai272": float(bit_gap),
        })

    def canonical_manifest_dict(self) -> Dict[str, Any]:
        """Deterministic, timestamp-free manifest (order-independent across registrations)."""
        ordered_caches = [self.entries[k] for k in sorted(self.entries.keys())]
        ordered_devs = sorted(self.deviations, key=lambda d: (d["code"], d["detail"]))
        total_bit_gap = float(sum(d["bit_gap_oai272"] for d in ordered_devs))
        return {
            "study_id": self.study_id,
            "version": self.version,
            "bar_increment": BAR_INCREMENT,
            "standing_lock": STANDING_LOCK_NOTE,
            "caches": ordered_caches,
            "n_deviations": len(ordered_devs),
            "total_conditional_bit_gap_oai272": total_bit_gap,
            "deviations": ordered_devs,
        }

    def write_artifacts(self, out_dir: Union[str, Path]) -> Tuple[Path, Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        manifest_path = out / "cache_manifest.json"
        run_log_path = out / "run_log.json"
        dev_path = out / "DEVIATIONS.md"

        canonical = self.canonical_manifest_dict()
        manifest_text = dumps_strict(canonical) + "\n"
        atomic_write_text(manifest_path, manifest_text)

        run_log = {
            "generated_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "manifest_sha256": hashlib.sha256(manifest_text.encode("utf-8")).hexdigest(),
        }
        atomic_write_text(run_log_path, dumps_strict(run_log) + "\n")

        lines = [
            f"# DEVIATIONS.md — {self.study_id} ({self.version})",
            "",
            f"- **Standing Lock:** `BAR_INCREMENT = {BAR_INCREMENT}`",
            f"- **Logged Deviations:** {canonical['n_deviations']}",
            f"- **Cumulative Conditional Bit-Gap (`Oai272-A`):** {canonical['total_conditional_bit_gap_oai272']:.3f} bits",
            "",
        ]
        if not canonical["deviations"]:
            lines.append("No deviations logged.")
        else:
            for idx, d in enumerate(canonical["deviations"], 1):
                lines.append(
                    f"{idx}. **`{d['code']}`** (bit-gap={d['bit_gap_oai272']:.2f}): {d['detail']}"
                )
        atomic_write_text(dev_path, "\n".join(lines) + "\n")
        return manifest_path, dev_path, run_log_path


def verify_ledger(
    manifest_path: Union[str, Path],
    root_dir: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """Machine-check a written cache_manifest.json against on-disk bytes."""
    mp = Path(manifest_path)
    data = json.loads(mp.read_text(encoding="utf-8"))
    base = Path(root_dir) if root_dir is not None else mp.parent
    mismatches: List[str] = []
    verified = 0
    for c in data.get("caches", []):
        if c["status"] in ("PENDING_EXTERNAL", "MISSING_LOCAL"):
            if c["bytes"] is not None:
                mismatches.append(f"{c['name']}: absent cache has non-null bytes")
            continue
        p = Path(c["path"])
        if not p.is_absolute():
            p = base / p
        if not p.exists():
            mismatches.append(f"{c['name']}: file vanished at {p}")
            continue
        obs = merkle_sha256_directory(p)[0] if p.is_dir() else sha256_file(p)
        if obs != c["sha256"]:
            mismatches.append(f"{c['name']}: SHA256 mismatch")
        else:
            verified += 1
    return {
        "passed": len(mismatches) == 0 and data.get("bar_increment") == 0,
        "verified_count": verified,
        "mismatches": mismatches,
    }
