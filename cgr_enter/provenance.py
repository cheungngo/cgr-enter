"""Transactional provenance bundles, replay verification, and resource planning (v6.0.0)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import os
from pathlib import Path
import platform
import tempfile
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from cgr_enter._compat import get_backend_capabilities
from cgr_enter._version import SCHEMA_VERSION, __version__
from cgr_enter.config import AnalysisConfig
from cgr_enter.lifted import BAR_INCREMENT


class ReplayLevel(str, Enum):
    """Graduated reproducibility / replay classification."""

    BITWISE_EXACT = "bitwise_exact"
    NUMERICAL_EQUIVALENT = "numerical_equivalent"
    STATISTICALLY_EQUIVALENT = "statistically_equivalent"
    DIVERGENT = "divergent"


@dataclass(frozen=True)
class ResourcePlan:
    """Pre-execution memory and compute estimate for spatial / bootstrap workloads."""

    n_spots: int
    n_donors: int
    n_features: int
    n_covariates: int
    n_bootstrap: int
    cr2_mode: str
    estimated_dense_cr2_mb: float
    estimated_low_rank_cr2_mb: float
    estimated_bootstrap_ops: int
    recommended_cr2_mode: str
    warnings: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["warnings"] = list(self.warnings)
        d["bar_increment"] = BAR_INCREMENT
        return d


def estimate_resource_plan(
    *,
    n_spots: int,
    n_donors: int,
    n_features: int = 1,
    n_covariates: int = 4,
    n_bootstrap: int = 2000,
    cr2_mode: str = "low_rank_exact",
) -> ResourcePlan:
    """Estimate memory and operation budget before launching spatial CR2 / bootstrap runs."""
    if n_spots < 1 or n_donors < 1 or n_features < 1 or n_covariates < 1 or n_bootstrap < 1:
        raise ValueError("All resource counts must be >= 1.")
    avg_cluster = max(1.0, float(n_spots) / float(n_donors))
    dense_mb = float((avg_cluster ** 2) * 8.0 * 3.0 / (1024.0 ** 2))
    low_rank_mb = float((avg_cluster * float(n_covariates) * 8.0 * 4.0) / (1024.0 ** 2))
    boot_ops = int(n_features * n_donors * n_bootstrap)

    warns: List[str] = []
    rec_mode = "low_rank_exact"
    if cr2_mode == "dense_reference" and dense_mb > 256.0:
        warns.append(
            f"Dense CR2 requires ~{dense_mb:.1f} MB per cluster; switch to 'low_rank_exact' (~{low_rank_mb:.2f} MB)."
        )
    if n_donors < 4:
        warns.append(f"Only {n_donors} donors provided; paired wild bootstrap / CR2 inference is underpowered.")
    if n_donors <= 12:
        warns.append(f"{n_donors} donors allows exact sign enumeration (2^{n_donors}={2 ** n_donors} sign vectors).")

    return ResourcePlan(
        n_spots=int(n_spots),
        n_donors=int(n_donors),
        n_features=int(n_features),
        n_covariates=int(n_covariates),
        n_bootstrap=int(n_bootstrap),
        cr2_mode=str(cr2_mode),
        estimated_dense_cr2_mb=dense_mb,
        estimated_low_rank_cr2_mb=low_rank_mb,
        estimated_bootstrap_ops=boot_ops,
        recommended_cr2_mode=rec_mode,
        warnings=tuple(warns),
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".cgr_tmp_", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, target)
    except BaseException:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def write_transactional_bundle(
    output_dir: Union[str, Path],
    *,
    config: AnalysisConfig,
    results: Mapping[str, Any],
    artifacts: Optional[Mapping[str, Union[str, bytes]]] = None,
) -> Dict[str, Any]:
    """Atomically write a self-verifying analysis bundle with SHA-256 manifest and environment metadata."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    written: Dict[str, str] = {}

    cfg_bytes = (json.dumps(config.to_dict(), indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    _atomic_write_bytes(out / "config.json", cfg_bytes)
    written["config.json"] = _sha256_bytes(cfg_bytes)

    res_bytes = (json.dumps(dict(results), indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
    _atomic_write_bytes(out / "results.json", res_bytes)
    written["results.json"] = _sha256_bytes(res_bytes)

    if artifacts:
        for rel_name, content in sorted(artifacts.items()):
            rel_path = Path(rel_name)
            if rel_path.is_absolute() or ".." in rel_path.parts:
                raise ValueError(f"Unsafe artifact relative path: {rel_name!r}")
            raw = content.encode("utf-8") if isinstance(content, str) else bytes(content)
            _atomic_write_bytes(out / rel_path, raw)
            written[str(rel_path)] = _sha256_bytes(raw)

    caps = get_backend_capabilities()
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "cgr_enter_version": __version__,
        "study_id": config.study_id,
        "scientific_design_hash": config.scientific_design_hash(),
        "bar_increment": BAR_INCREMENT,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "backend_capabilities": caps.to_dict(),
        },
        "files": written,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _atomic_write_bytes(out / "manifest.json", manifest_bytes)
    return {
        "bundle_dir": str(out),
        "manifest_sha256": _sha256_bytes(manifest_bytes),
        "manifest": manifest,
    }


def _numeric_diff_tree(left: Any, right: Any, *, rtol: float, atol: float, path: str = "") -> List[Dict[str, Any]]:
    diffs: List[Dict[str, Any]] = []
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        all_keys = sorted(set(left.keys()) | set(right.keys()))
        for k in all_keys:
            sub = f"{path}.{k}" if path else str(k)
            if k not in left or k not in right:
                diffs.append({"path": sub, "reason": "missing_key", "left": left.get(k), "right": right.get(k)})
            else:
                diffs.extend(_numeric_diff_tree(left[k], right[k], rtol=rtol, atol=atol, path=sub))
        return diffs
    if isinstance(left, list) and isinstance(right, list):
        if len(left) != len(right):
            diffs.append({"path": path, "reason": "length_mismatch", "left": len(left), "right": len(right)})
            return diffs
        for idx, (lv, rv) in enumerate(zip(left, right)):
            diffs.extend(_numeric_diff_tree(lv, rv, rtol=rtol, atol=atol, path=f"{path}[{idx}]"))
        return diffs
    if isinstance(left, (int, float)) and isinstance(right, (int, float)) and not isinstance(left, bool) and not isinstance(right, bool):
        lf, rf = float(left), float(right)
        if abs(lf - rf) > atol + rtol * max(abs(lf), abs(rf)):
            diffs.append({"path": path, "reason": "numeric_mismatch", "left": lf, "right": rf, "abs_diff": abs(lf - rf)})
        return diffs
    if left != right:
        diffs.append({"path": path, "reason": "value_mismatch", "left": left, "right": right})
    return diffs


def compare_bundles(
    left_dir: Union[str, Path],
    right_dir: Union[str, Path],
    *,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> Dict[str, Any]:
    """Compare two provenance bundles and classify their ``ReplayLevel``."""
    ldir, rdir = Path(left_dir), Path(right_dir)
    l_man = json.loads((ldir / "manifest.json").read_text(encoding="utf-8"))
    r_man = json.loads((rdir / "manifest.json").read_text(encoding="utf-8"))

    l_res_bytes = (ldir / "results.json").read_bytes()
    r_res_bytes = (rdir / "results.json").read_bytes()
    design_match = l_man.get("scientific_design_hash") == r_man.get("scientific_design_hash")

    if l_res_bytes == r_res_bytes and design_match:
        return {
            "replay_level": ReplayLevel.BITWISE_EXACT.value,
            "design_hash_match": True,
            "differences": [],
            "bar_increment": BAR_INCREMENT,
        }

    l_res = json.loads(l_res_bytes.decode("utf-8"))
    r_res = json.loads(r_res_bytes.decode("utf-8"))
    diffs = _numeric_diff_tree(l_res, r_res, rtol=rtol, atol=atol)
    if not diffs and design_match:
        level = ReplayLevel.NUMERICAL_EQUIVALENT
    elif not diffs:
        level = ReplayLevel.STATISTICALLY_EQUIVALENT
    else:
        level = ReplayLevel.DIVERGENT

    return {
        "replay_level": level.value,
        "design_hash_match": design_match,
        "n_differences": len(diffs),
        "differences": diffs[:50],
        "bar_increment": BAR_INCREMENT,
    }
