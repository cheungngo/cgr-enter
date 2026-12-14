"""Versioned analysis configuration and scientific design hashing (v6.0.0)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from cgr_enter._compat import BackendPolicy
from cgr_enter._version import EVIDENCE_POLICY_VERSION, SCHEMA_VERSION
from cgr_enter.lifted import BAR_INCREMENT


@dataclass(frozen=True)
class AnalysisConfig:
    """Unified, versioned configuration for reproducible CGR-Enter analyses (v6.0.0)."""

    study_id: str
    schema_version: str = SCHEMA_VERSION
    evidence_policy_version: str = EVIDENCE_POLICY_VERSION
    backend_policy: str = BackendPolicy.AUTO.value
    seed: int = 0
    alpha_fdr_level1: float = 0.05
    alpha_fdr_level2: float = 0.05
    pp_h4_threshold: float = 0.80
    heidi_p_threshold: float = 0.05
    heidi_min_snps: int = 10
    mr_p_threshold: float = 0.05
    n_bootstrap: int = 2000
    n_permutations: int = 1000
    cr2_mode: str = "low_rank_exact"
    residualization_method: str = "ols"
    require_independent_replication: bool = False
    allow_experimental: bool = False
    prespecified_features: Tuple[str, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.study_id or not str(self.study_id).strip():
            raise ValueError("study_id must be a non-empty string.")
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(
                f"Unsupported schema_version {self.schema_version!r}; expected {SCHEMA_VERSION!r}."
            )
        valid_policies = {p.value for p in BackendPolicy}
        if self.backend_policy not in valid_policies:
            raise ValueError(f"backend_policy must be one of {sorted(valid_policies)}.")
        for name, val in (
            ("alpha_fdr_level1", self.alpha_fdr_level1),
            ("alpha_fdr_level2", self.alpha_fdr_level2),
            ("pp_h4_threshold", self.pp_h4_threshold),
            ("heidi_p_threshold", self.heidi_p_threshold),
            ("mr_p_threshold", self.mr_p_threshold),
        ):
            if not (0.0 < float(val) < 1.0):
                raise ValueError(f"{name} must lie in (0, 1), got {val}.")
        if self.heidi_min_snps < 1:
            raise ValueError("heidi_min_snps must be >= 1.")
        if self.n_bootstrap < 1 or self.n_permutations < 0:
            raise ValueError("n_bootstrap must be >= 1 and n_permutations >= 0.")
        if self.cr2_mode not in ("low_rank_exact", "dense_reference"):
            raise ValueError("cr2_mode must be 'low_rank_exact' or 'dense_reference'.")
        if self.residualization_method not in ("ols", "huber"):
            raise ValueError("residualization_method must be 'ols' or 'huber'.")

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["prespecified_features"] = list(self.prespecified_features)
        d["bar_increment"] = BAR_INCREMENT
        return d

    def scientific_design_hash(self) -> str:
        """Deterministic SHA-256 hash of all scientific/statistical design parameters (excluding metadata)."""
        design_payload = {
            "study_id": self.study_id,
            "schema_version": self.schema_version,
            "evidence_policy_version": self.evidence_policy_version,
            "seed": self.seed,
            "alpha_fdr_level1": self.alpha_fdr_level1,
            "alpha_fdr_level2": self.alpha_fdr_level2,
            "pp_h4_threshold": self.pp_h4_threshold,
            "heidi_p_threshold": self.heidi_p_threshold,
            "heidi_min_snps": self.heidi_min_snps,
            "mr_p_threshold": self.mr_p_threshold,
            "n_bootstrap": self.n_bootstrap,
            "n_permutations": self.n_permutations,
            "cr2_mode": self.cr2_mode,
            "residualization_method": self.residualization_method,
            "require_independent_replication": self.require_independent_replication,
            "allow_experimental": self.allow_experimental,
            "prespecified_features": sorted(self.prespecified_features),
        }
        canonical = json.dumps(design_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()


def validate_config_dict(raw: Mapping[str, Any]) -> Tuple[AnalysisConfig, List[str]]:
    """Validate a raw mapping into an ``AnalysisConfig``, returning (config, warnings)."""
    if not isinstance(raw, Mapping):
        raise TypeError("Configuration payload must be a mapping.")
    allowed_fields = {f.name for f in AnalysisConfig.__dataclass_fields__.values()}
    unknown = sorted(set(raw.keys()) - allowed_fields - {"bar_increment"})
    warns: List[str] = []
    if unknown:
        warns.append(f"Ignored unrecognized config keys: {unknown}")

    kwargs: Dict[str, Any] = {}
    for k in allowed_fields:
        if k in raw:
            val = raw[k]
            if k == "prespecified_features" and isinstance(val, (list, tuple)):
                val = tuple(str(x) for x in val)
            kwargs[k] = val
    cfg = AnalysisConfig(**kwargs)
    return cfg, warns


def load_analysis_config(path: Union[str, Path]) -> Tuple[AnalysisConfig, List[str]]:
    """Load and validate an ``AnalysisConfig`` from a JSON or YAML file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    suffix = p.suffix.lower()
    if suffix in (".yaml", ".yml"):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required to load YAML configuration files.") from exc
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    if not isinstance(raw, Mapping):
        raise ValueError(f"Config file {p} must deserialize to a mapping.")
    return validate_config_dict(raw)
