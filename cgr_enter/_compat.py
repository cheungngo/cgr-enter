"""Dual-backend compatibility adapter for cgr-enter v6.0.0 (fixes CGR-004, CGR-005, CGR-031).

Enforces a single authoritative `MIN_ENTER_CORE_VERSION` via `packaging.version.Version`,
exposes explicit `BackendPolicy` and `BackendCapabilities`, and translates backend missingness
reasons faithfully without silently coercing numerical failures to `LOW_COVERAGE`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable, Optional, Sequence, Tuple

import numpy as np
from packaging.version import InvalidVersion, Version

from cgr_enter._version import (
    ALLOW_ENTER_CORE_PRERELEASE,
    MIN_ENTER_CORE_VERSION,
    SCHEMA_VERSION,
    __version__,
)


class BackendPolicy(str, Enum):
    AUTO = "auto"
    STANDALONE_ONLY = "standalone_only"
    CORE_REQUIRED = "core_required"
    STRICT_PARITY = "strict_parity"


@dataclass(frozen=True)
class BackendCapabilities:
    backend_name: str
    backend_version: str
    supports_missing_reasons: bool
    supports_acat: bool
    supports_spatial_inference: bool
    supports_deletion_stability: bool
    supports_signature_scoring: bool
    evidence_schema_version: str
    bar_increment: int


    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def check_enter_core_version(
    version_str: str,
    *,
    min_version: str = MIN_ENTER_CORE_VERSION,
    allow_prerelease: bool = ALLOW_ENTER_CORE_PRERELEASE,
) -> bool:
    """Validate an enter-core version string against MIN_ENTER_CORE_VERSION using PEP 440."""
    try:
        parsed = Version(str(version_str).strip())
        minimum = Version(str(min_version).strip())
    except InvalidVersion as exc:
        raise RuntimeError(f"Unparseable enter-core version string: {version_str!r}") from exc
    if parsed.is_prerelease and not allow_prerelease:
        return False
    return parsed >= minimum


def translate_backend_missing_reason(backend_reason: Any) -> str:
    """Translate an enter-core missingness reason string/enum into a canonical MissingReason name."""
    raw = getattr(backend_reason, "value", backend_reason)
    if raw is None:
        return "NOT_EVALUATED"
    name = str(raw).strip().upper()
    mapping = {
        "LOW_COVERAGE": "LOW_COVERAGE",
        "MISSING_INSTRUMENT": "MISSING_INSTRUMENT",
        "NOT_EVALUATED": "NOT_EVALUATED",
        "NOT_COMPUTED": "NOT_COMPUTED",
        "INVALID_INPUT": "INVALID_INPUT",
        "DEGENERATE_GEOMETRY": "DEGENERATE_GEOMETRY",
        "DIVISION_BY_ZERO": "DIVISION_BY_ZERO",
        "ZERO_STANDARD_ERROR": "ZERO_STANDARD_ERROR",
        "RANK_DEFICIENT": "RANK_DEFICIENT",
        "NONCONVERGED": "NONCONVERGED",
        "INVALID_CORRELATION_MATRIX": "INVALID_CORRELATION_MATRIX",
        "RESIDUALIZATION_UNAVAILABLE": "RESIDUALIZATION_UNAVAILABLE",
        "UNDERPOWERED_HEIDI": "UNDERPOWERED_HEIDI",
        "INSUFFICIENT_INSTRUMENTS": "INSUFFICIENT_INSTRUMENTS",
        "INSUFFICIENT_CLUSTERS": "INSUFFICIENT_CLUSTERS",
        "PANEL_COVERAGE_INSUFFICIENT": "PANEL_COVERAGE_INSUFFICIENT",
        "SINGULAR_MATRIX": "RANK_DEFICIENT",
        "SINGULAR": "RANK_DEFICIENT",
        "NUMERICAL_FAILURE": "DEGENERATE_GEOMETRY",
    }
    return mapping.get(name, "NOT_EVALUATED")


try:
    import enter_core as _enter_core

    _ver_str = str(_enter_core.__version__)
    if not check_enter_core_version(_ver_str):
        raise RuntimeError(
            f"cgr-enter {__version__} requires enter-core>={MIN_ENTER_CORE_VERSION}, got {_ver_str}"
        )
    if getattr(_enter_core, "__distribution__", "enter-core") != "enter-core":
        raise RuntimeError("Unexpected enter_core distribution marker")
    if _enter_core.BAR_INCREMENT != 0:
        raise RuntimeError("Structural lock violation: enter_core.BAR_INCREMENT != 0")
    ENTER_CORE_WIRED: bool = True
    ENTER_CORE_VERSION: Optional[str] = _ver_str
except ImportError:
    _enter_core = None  # type: ignore[assignment]
    ENTER_CORE_WIRED = False
    ENTER_CORE_VERSION = None


def get_backend_capabilities(policy: BackendPolicy = BackendPolicy.AUTO) -> BackendCapabilities:
    """Return declared capabilities for the active backend under the requested policy."""
    if policy == BackendPolicy.CORE_REQUIRED and not ENTER_CORE_WIRED:
        raise RuntimeError(
            f"BackendPolicy.CORE_REQUIRED specified, but enter-core>={MIN_ENTER_CORE_VERSION} is not installed."
        )
    if policy == BackendPolicy.STANDALONE_ONLY or not ENTER_CORE_WIRED:
        return BackendCapabilities(
            backend_name="cgr-enter-standalone",
            backend_version=__version__,
            supports_missing_reasons=True,
            supports_acat=True,
            supports_spatial_inference=True,
            supports_deletion_stability=True,
            supports_signature_scoring=True,
            evidence_schema_version=SCHEMA_VERSION,
            bar_increment=0,
        )
    assert _enter_core is not None and ENTER_CORE_VERSION is not None
    return BackendCapabilities(
        backend_name="enter-core",
        backend_version=ENTER_CORE_VERSION,
        supports_missing_reasons=True,
        supports_acat=hasattr(_enter_core, "acat_combine") or hasattr(_enter_core, "combine"),
        supports_spatial_inference=hasattr(_enter_core, "spatial"),
        supports_deletion_stability=hasattr(_enter_core, "meta"),
        supports_signature_scoring=hasattr(_enter_core, "perturbation"),
        evidence_schema_version=SCHEMA_VERSION,
        bar_increment=int(_enter_core.BAR_INCREMENT),
    )


if ENTER_CORE_WIRED:
    from enter_core import (
        block_diagonal_r_paving,
        chebyshev_spectral_screen,
        cutoff_stability_certificate,
        finite_sample_op_bound,
        kl_chernoff_sequential_pvalue,
        moment_quotient_outlier_screen,
        relative_sign_cancellation_audit,
        seesaw_coloc_power_budget,
    )
else:
    @dataclass(frozen=True)
    class _StandaloneResult:
        value: Any
        flags: Tuple[Any, ...] = ()
        schema: str = "cgr_enter/standalone@6.0"

    @dataclass(frozen=True)
    class _StandalonePValue:
        logp: float

        @property
        def p(self) -> float:
            return float(math.exp(max(self.logp, -745.0)))

    @dataclass(frozen=True)
    class _CutoffOut:
        top_k: int
        n_items: int
        kth_score: float
        k_plus_1_score: float
        boundary_gap: float
        perturbation_radius: float
        certified_stable: bool
        safety_margin: float
        has_tie_at_boundary: bool = False

    @dataclass(frozen=True)
    class _SeesawOut:
        n_gwas: int
        n_eqtl: int
        r2_gwas: float
        r2_eqtl: float
        ncp_gwas: float
        ncp_eqtl: float
        bottleneck_arm: str
        min_ncp: float
        seesaw_adequate: bool

    @dataclass(frozen=True)
    class _ChebyshevOut:
        n_dim: int
        degree: int
        passband: Tuple[float, float]
        max_gershgorin_upper: float
        min_gershgorin_lower: float
        chebyshev_indicator: float
        outside_passband: bool
        recommended_paving_lambda: float

    @dataclass(frozen=True)
    class _BlockPavingOut:
        matrix: np.ndarray
        r_blocks: int
        off_block_frobenius_norm: float
        cond_before: float
        cond_after: float
        block_sizes: Tuple[int, ...]

    @dataclass(frozen=True)
    class _FiniteOpOut:
        op_bound: float
        dim_p: int
        n_samples: int
        delta: float
        subgaussian_c: float
        effective_rank: float

    @dataclass(frozen=True)
    class _RelCancelOut:
        net_sum: float
        l1_sum: float
        cancellation_ratio: Optional[float]
        n_positive: int
        n_negative: int
        cancellation_flagged: bool

    @dataclass(frozen=True)
    class _MomentQuotOut:
        kurtosis_quotient: Optional[float]
        normal_baseline: float
        outlier_indices: Tuple[int, ...]
        max_abs_std_resid: float
        outlier_flagged: bool

    @dataclass(frozen=True)
    class _SeqOut:
        pvalue: _StandalonePValue
        n_exceedances: int
        n_draws: int
        max_draws: int
        stopped_early: bool
        stop_reason: str
        kl_upper_tail_bound: float
        speedup_ratio: float

    def cutoff_stability_certificate(  # type: ignore[misc]
        scores: Sequence[float] | np.ndarray,
        *,
        top_k: int,
        perturbation_radius: float,
        higher_is_better: bool = True,
    ) -> _StandaloneResult:
        arr = np.asarray(scores, dtype=float)
        if arr.ndim != 1 or arr.size < 2 or not (1 <= top_k < arr.size):
            raise ValueError(f"Require 1 <= top_k < len(scores), got top_k={top_k}, n={arr.size}")
        ordered = np.sort(arr)[::-1] if higher_is_better else np.sort(arr)
        s_k, s_k1 = float(ordered[top_k - 1]), float(ordered[top_k])
        gap = abs(s_k - s_k1)
        has_tie = gap <= 1e-15
        margin = gap - 2.0 * perturbation_radius
        return _StandaloneResult(
            value=_CutoffOut(top_k, int(arr.size), s_k, s_k1, gap, perturbation_radius, (not has_tie) and (margin > 0.0), margin, has_tie)
        )

    def seesaw_coloc_power_budget(  # type: ignore[misc]
        n_gwas: int, n_eqtl: int, r2_gwas: float, r2_eqtl: float, *, min_ncp_threshold: float = 16.0
    ) -> _StandaloneResult:
        ncp_g, ncp_e = float(n_gwas) * r2_gwas, float(n_eqtl) * r2_eqtl
        bottleneck = "GWAS" if ncp_g <= ncp_e else "EQTL"
        min_ncp = min(ncp_g, ncp_e)
        return _StandaloneResult(value=_SeesawOut(n_gwas, n_eqtl, r2_gwas, r2_eqtl, ncp_g, ncp_e, bottleneck, min_ncp, min_ncp >= min_ncp_threshold))

    def chebyshev_spectral_screen(  # type: ignore[misc]
        ld_matrix: np.ndarray, *, lambda_min_target: float = 0.05, lambda_max_target: Optional[float] = None, degree: int = 8, n_probes: int = 16, seed: int = 0
    ) -> _StandaloneResult:
        R = 0.5 * (np.asarray(ld_matrix, dtype=float) + np.asarray(ld_matrix, dtype=float).T)
        n = R.shape[0]
        diag = np.diag(R)
        off_abs = np.sum(np.abs(R), axis=1) - np.abs(diag)
        g_lo, g_hi = float(np.min(diag - off_abs)), float(np.max(diag + off_abs))
        hi_t = float(lambda_max_target) if lambda_max_target is not None else max(g_hi, float(n))
        center, hw = 0.5 * (hi_t + lambda_min_target), 0.5 * (hi_t - lambda_min_target)
        rng = np.random.default_rng(seed)
        probes = rng.choice([-1.0, 1.0], size=(n, max(1, n_probes)))
        probes /= np.linalg.norm(probes, axis=0, keepdims=True)
        T_prev, T_curr = probes, (R @ probes - center * probes) / hw
        for _ in range(2, degree + 1):
            T_prev, T_curr = T_curr, 2.0 * ((R @ T_curr - center * T_curr) / hw) - T_prev
        ratio = float(np.max(np.linalg.norm(T_curr, axis=0)))
        out = ratio > 1.0 + 1e-6
        deficit = max(0.0, lambda_min_target - g_lo)
        rec_lam = 0.0 if not out else min(0.5, max(0.02, deficit / (1.0 + deficit)))
        return _StandaloneResult(value=_ChebyshevOut(n, degree, (lambda_min_target, hi_t), g_hi, g_lo, ratio, out, rec_lam))

    def block_diagonal_r_paving(  # type: ignore[misc]
        mat: np.ndarray, *, r_blocks: int = 2, lambda_pave: float = 0.02, block_boundaries: Optional[Sequence[int]] = None
    ) -> _StandaloneResult:
        A = 0.5 * (np.asarray(mat, dtype=float) + np.asarray(mat, dtype=float).T)
        n = A.shape[0]
        eb = np.linalg.eigvalsh(A)
        cb = float(eb[-1] / eb[0]) if eb[0] > 0.0 else float("inf")
        if block_boundaries is not None:
            cuts = sorted(set(int(c) for c in block_boundaries if 0 < int(c) < n))
            splits = np.split(np.arange(n), cuts)
        else:
            splits = np.array_split(np.arange(n), r_blocks)
        paved = np.zeros_like(A)
        sizes = []
        for idx in splits:
            if idx.size == 0:
                continue
            sizes.append(int(idx.size))
            sub = A[np.ix_(idx, idx)]
            if lambda_pave > 0.0:
                sub = (1.0 - lambda_pave) * sub + lambda_pave * np.eye(idx.size)
            paved[np.ix_(idx, idx)] = 0.5 * (sub + sub.T)
        ea = np.linalg.eigvalsh(paved)
        ca = float(ea[-1] / ea[0]) if ea[0] > 0.0 else float("inf")
        return _StandaloneResult(value=_BlockPavingOut(paved, len(sizes), float(np.linalg.norm(A - paved, ord="fro")), cb, ca, tuple(sizes)))

    def finite_sample_op_bound(  # type: ignore[misc]
        dim_p: int, n_samples: int, *, delta: float = 0.05, subgaussian_c: float = 1.0, effective_rank: Optional[float] = None, op_norm_sigma: float = 1.0
    ) -> _StandaloneResult:
        r_eff = float(dim_p) if effective_rank is None else float(effective_rank)
        u = (r_eff + math.log(2.0 / delta)) / float(n_samples)
        return _StandaloneResult(value=_FiniteOpOut(float(op_norm_sigma * subgaussian_c * (math.sqrt(u) + u)), dim_p, n_samples, delta, subgaussian_c, r_eff))

    def relative_sign_cancellation_audit(  # type: ignore[misc]
        effects: Sequence[float] | np.ndarray, *, weights: Optional[Sequence[float] | np.ndarray] = None, cancellation_threshold: float = 0.50
    ) -> _StandaloneResult:
        e = np.asarray(effects, dtype=float)
        w = np.ones(e.size, dtype=float) if weights is None else np.asarray(weights, dtype=float)
        net, l1 = float(np.sum(w * e)), float(np.sum(w * np.abs(e)))
        ratio = None if l1 == 0.0 else max(0.0, min(1.0, 1.0 - abs(net) / l1))
        n_pos, n_neg = int(np.sum(e > 0.0)), int(np.sum(e < 0.0))
        return _StandaloneResult(value=_RelCancelOut(net, l1, ratio, n_pos, n_neg, (ratio is not None) and (ratio >= cancellation_threshold) and (n_pos > 0) and (n_neg > 0)))

    def moment_quotient_outlier_screen(  # type: ignore[misc]
        betas: np.ndarray, variances: np.ndarray, *, quotient_threshold: float = 4.5, resid_z_threshold: float = 3.0
    ) -> _StandaloneResult:
        b, v = np.asarray(betas, dtype=float), np.asarray(variances, dtype=float)
        w = 1.0 / v
        mu = float(np.sum(w * b) / np.sum(w))
        sr = (b - mu) / np.sqrt(v)
        m2, m4 = float(np.mean(sr ** 2)), float(np.mean(sr ** 4))
        q42 = (m4 / (m2 * m2)) if m2 > 1e-18 else None
        outs = tuple(int(i) for i in range(b.size) if abs(float(sr[i])) >= resid_z_threshold)
        return _StandaloneResult(value=_MomentQuotOut(q42, 3.0, outs, float(np.max(np.abs(sr))), ((q42 is not None) and (q42 > quotient_threshold)) or (len(outs) > 0)))

    def kl_chernoff_sequential_pvalue(  # type: ignore[misc]
        stat_observed: float, draw_null_stat: Callable[[np.random.Generator], float], *, rng: np.random.Generator, alpha: float = 0.05, max_draws: int = 1000, min_draws: int = 20, batch_size: int = 1, futility_hits: int = 20, confidence_delta: float = 1e-3, two_sided: bool = False
    ) -> _StandaloneResult:
        obs_cmp = abs(stat_observed) if two_sided else stat_observed
        n_draws, n_exc, stopped, reason = 0, 0, False, "MAX_DRAWS_REACHED"
        while n_draws < max_draws:
            val = float(draw_null_stat(rng))
            if not math.isfinite(val):
                continue
            n_draws += 1
            if (abs(val) if two_sided else val) >= obs_cmp:
                n_exc += 1
                if n_exc == futility_hits and n_draws < max_draws:
                    stopped, reason = True, "BESAG_CLIFFORD_HITS"
                    break
        p_est = (float(futility_hits) / float(n_draws)) if stopped else (float(n_exc + 1) / float(n_draws + 1))
        return _StandaloneResult(value=_SeqOut(_StandalonePValue(math.log(min(1.0, max(1e-300, p_est)))), n_exc, n_draws, max_draws, stopped, reason, 1.0, max_draws / max(1, n_draws)))
