"""CGR-06: Spatial inference 2.0 — sparse CSR Visium hex graph, manifest condition parser, null hierarchy, and sensitivity surface (cgr-enter v8.0.0)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cgr_enter.donor_inference import exact_donor_signflip_test
from cgr_enter.lifted import BAR_INCREMENT


class ConditionLabel(str, Enum):
    """Explicit spatial condition vocabulary."""

    LESIONAL = "LESIONAL"
    NONLESIONAL = "NONLESIONAL"
    HEALTHY = "HEALTHY"
    UNKNOWN = "UNKNOWN"


class SpatialNullModel(str, Enum):
    """CGR-06 spatial null-model hierarchy."""

    GLOBAL_PERM = "GLOBAL_PERM"
    LAYER_STRATIFIED = "LAYER_STRATIFIED"
    SPATIAL_BLOCK = "SPATIAL_BLOCK"
    COVARIATE_CONDITIONAL = "COVARIATE_CONDITIONAL"
    PAIRED_DONOR = "PAIRED_DONOR"


_CONDITION_VOCAB: dict[str, ConditionLabel] = {
    "LESIONAL": ConditionLabel.LESIONAL,
    "AD_LESIONAL": ConditionLabel.LESIONAL,
    "LS": ConditionLabel.LESIONAL,
    "NONLESIONAL": ConditionLabel.NONLESIONAL,
    "NON_LESIONAL": ConditionLabel.NONLESIONAL,
    "NON-LESIONAL": ConditionLabel.NONLESIONAL,
    "AD_NONLESIONAL": ConditionLabel.NONLESIONAL,
    "NL": ConditionLabel.NONLESIONAL,
    "HEALTHY": ConditionLabel.HEALTHY,
    "CONTROL": ConditionLabel.HEALTHY,
    "CTRL": ConditionLabel.HEALTHY,
    "HC": ConditionLabel.HEALTHY,
}


@dataclass(frozen=True)
class ParsedCondition:
    """Result of manifest-first condition parsing (E103-17)."""

    sample_id: str
    condition: ConditionLabel
    source: str  # MANIFEST | FILENAME_FALLBACK | UNRESOLVED
    valid: bool
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "condition": self.condition.value,
            "source": self.source,
            "valid": self.valid,
            "warning": self.warning,
        }


def parse_spatial_condition(
    sample_id: str,
    manifest: Mapping[str, str] | None = None,
    *,
    allow_filename_fallback: bool = False,
) -> ParsedCondition:
    """Explicit manifest-based condition parser preventing E103-17 substring misclassification.

    Never checks ``'LESIONAL' in name`` before ``'NONLESIONAL'``.
    """
    if manifest is not None and sample_id in manifest:
        raw_val = str(manifest[sample_id]).strip().upper()
        if raw_val in _CONDITION_VOCAB:
            return ParsedCondition(
                sample_id=sample_id,
                condition=_CONDITION_VOCAB[raw_val],
                source="MANIFEST",
                valid=True,
                warning=None,
            )
        return ParsedCondition(
            sample_id=sample_id,
            condition=ConditionLabel.UNKNOWN,
            source="MANIFEST",
            valid=False,
            warning=f"Unrecognized manifest condition value '{raw_val}' for '{sample_id}'.",
        )

    if not allow_filename_fallback:
        return ParsedCondition(
            sample_id=sample_id,
            condition=ConditionLabel.UNKNOWN,
            source="UNRESOLVED",
            valid=False,
            warning=f"Sample '{sample_id}' missing from manifest and filename fallback is disabled.",
        )

    upper = sample_id.upper()
    tokens = [t for t in re.split(r"[^A-Z0-9]+", upper) if t]
    # Strictly test NONLESIONAL / NL / HEALTHY BEFORE LESIONAL!
    if (
        "NONLESIONAL" in upper
        or "NON_LESIONAL" in upper
        or "NON-LESIONAL" in upper
        or "NL" in tokens
    ):
        return ParsedCondition(
            sample_id=sample_id,
            condition=ConditionLabel.NONLESIONAL,
            source="FILENAME_FALLBACK",
            valid=True,
            warning="Condition inferred via filename fallback; supply an explicit manifest in production.",
        )
    if "HEALTHY" in tokens or "CONTROL" in tokens or "CTRL" in tokens or "HC" in tokens:
        return ParsedCondition(
            sample_id=sample_id,
            condition=ConditionLabel.HEALTHY,
            source="FILENAME_FALLBACK",
            valid=True,
            warning="Condition inferred via filename fallback; supply an explicit manifest in production.",
        )
    if "LESIONAL" in tokens or "LS" in tokens:
        return ParsedCondition(
            sample_id=sample_id,
            condition=ConditionLabel.LESIONAL,
            source="FILENAME_FALLBACK",
            valid=True,
            warning="Condition inferred via filename fallback; supply an explicit manifest in production.",
        )

    return ParsedCondition(
        sample_id=sample_id,
        condition=ConditionLabel.UNKNOWN,
        source="UNRESOLVED",
        valid=False,
        warning=f"Unable to parse condition for '{sample_id}'.",
    )


@dataclass(frozen=True)
class VisiumGraphResult:
    """Sparse CSR Visium hexagonal-lattice spatial graph (O(Nk) storage, never dense O(N^2))."""

    weights_csr: sparse.csr_matrix
    physical_coords: np.ndarray
    n_spots: int
    nnz: int
    k: int
    mean_neighbor_distance: float
    n_components: int
    disconnected_tissue: bool
    boundary_spot_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_spots": self.n_spots,
            "nnz": self.nnz,
            "k": self.k,
            "mean_neighbor_distance": self.mean_neighbor_distance,
            "n_components": self.n_components,
            "disconnected_tissue": self.disconnected_tissue,
            "boundary_spot_count": self.boundary_spot_count,
            "storage_format": "scipy.sparse.csr_matrix",
        }


def build_visium_hex_graph(
    array_row: Sequence[float] | np.ndarray,
    array_col: Sequence[float] | np.ndarray,
    *,
    k: int = 6,
    physical_coords: np.ndarray | None = None,
    max_distance: float | None = None,
) -> VisiumGraphResult:
    """Build an O(Nk) sparse CSR Visium hexagonal-lattice graph.

    Converts staggered Visium ``(array_row, array_col)`` indices to true Euclidean hex-lattice
    geometry ``(x = 0.5 * col, y = (sqrt(3)/2) * row)`` unless ``physical_coords`` are provided.
    Never allocates an N x N dense matrix.
    """
    rows_arr = np.asarray(array_row, dtype=np.float64)
    cols_arr = np.asarray(array_col, dtype=np.float64)
    n = int(rows_arr.size)
    if cols_arr.size != n or n < 2:
        raise ValueError("array_row and array_col must have equal length >= 2.")
    if k < 1:
        raise ValueError("k must be >= 1.")

    if physical_coords is not None:
        coords = np.asarray(physical_coords, dtype=np.float64)
        if coords.shape != (n, 2):
            raise ValueError("physical_coords must have shape (n_spots, 2).")
    else:
        x = 0.5 * cols_arr
        y = (np.sqrt(3.0) / 2.0) * rows_arr
        coords = np.column_stack([x, y])

    k_eff = min(k, n - 1)
    tree = cKDTree(coords)
    dists, nbrs = tree.query(coords, k=k_eff + 1)

    # Exclude self (column 0)
    d_nbr = dists[:, 1:]
    j_nbr = nbrs[:, 1:]

    if max_distance is None:
        # Adaptive boundary cutoff: 2.5x median nearest-neighbor distance
        med_nn = float(np.median(d_nbr[:, 0]))
        cutoff = 2.5 * med_nn * (1.0 + 0.25 * float(k_eff // 6)) if med_nn > 0.0 else float("inf")
    else:
        cutoff = float(max_distance)

    row_idx_list: list[int] = []
    col_idx_list: list[int] = []
    val_list: list[float] = []
    kept_dists: list[float] = []
    boundary_spots = 0

    for i in range(n):
        valid_js: list[int] = []
        for pos in range(k_eff):
            dist_val = float(d_nbr[i, pos])
            if dist_val <= cutoff and dist_val > 0.0:
                valid_js.append(int(j_nbr[i, pos]))
                kept_dists.append(dist_val)
        if len(valid_js) < k_eff:
            boundary_spots += 1
        if len(valid_js) > 0:
            w = 1.0 / float(len(valid_js))
            for j in valid_js:
                row_idx_list.append(i)
                col_idx_list.append(j)
                val_list.append(w)

    w_csr = sparse.csr_matrix(
        (np.asarray(val_list, dtype=np.float64), (row_idx_list, col_idx_list)),
        shape=(n, n),
    )
    n_comp, _ = connected_components(w_csr, directed=False, return_labels=True)
    mean_dist = float(np.mean(kept_dists)) if len(kept_dists) > 0 else 0.0

    return VisiumGraphResult(
        weights_csr=w_csr,
        physical_coords=coords,
        n_spots=n,
        nnz=int(w_csr.nnz),
        k=k_eff,
        mean_neighbor_distance=mean_dist,
        n_components=int(n_comp),
        disconnected_tissue=(int(n_comp) > 1),
        boundary_spot_count=boundary_spots,
    )


def sparse_bivariate_morans_i(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    weights_csr: sparse.csr_matrix,
) -> float:
    """Compute bivariate spatial cross-correlation (Moran's I) in O(Nk) using sparse CSR matvec."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = int(xv.size)
    if yv.size != n or weights_csr.shape != (n, n):
        raise ValueError("x, y, and weights_csr dimensions must match.")

    zx = xv - float(np.mean(xv))
    zy = yv - float(np.mean(yv))
    nx = float(np.linalg.norm(zx))
    ny = float(np.linalg.norm(zy))
    if nx <= 1e-15 or ny <= 1e-15:
        return 0.0
    s0 = float(weights_csr.sum())
    if s0 <= 1e-15:
        return 0.0
    wy = weights_csr.dot(zy)
    return float((float(n) / s0) * (float(np.dot(zx, wy)) / (nx * ny)))


def _residualize_ols(vec: np.ndarray, covariates: np.ndarray) -> np.ndarray:
    n = vec.shape[0]
    cov = np.asarray(covariates, dtype=np.float64)
    if cov.ndim == 1:
        cov = cov[:, None]
    design = np.column_stack([np.ones(n, dtype=np.float64), cov])
    beta, _, _, _ = np.linalg.lstsq(design, vec, rcond=None)
    return vec - design @ beta


@dataclass(frozen=True)
class SpatialNullTestResult:
    """Result of a spatial null-model test from the CGR-06 hierarchy."""

    null_model: SpatialNullModel
    observed_morans_i: float
    null_mean: float
    null_sd: float
    p_value: float
    n_permutations: int
    n_spots: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "null_model": self.null_model.value,
            "observed_morans_i": self.observed_morans_i,
            "null_mean": self.null_mean,
            "null_sd": self.null_sd,
            "p_value": self.p_value,
            "n_permutations": self.n_permutations,
            "n_spots": self.n_spots,
        }


def run_spatial_null_test(
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    graph: VisiumGraphResult,
    *,
    null_model: SpatialNullModel = SpatialNullModel.GLOBAL_PERM,
    layers: Sequence[str] | None = None,
    covariates: np.ndarray | None = None,
    block_grid_size: int = 3,
    paired_donor_diffs: Sequence[float] | None = None,
    n_perm: int = 200,
    seed: int = 42,
) -> SpatialNullTestResult:
    """Evaluate spatial association under the CGR-06 null-model hierarchy."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    n = int(xv.size)

    if null_model is SpatialNullModel.PAIRED_DONOR:
        if paired_donor_diffs is None or len(paired_donor_diffs) == 0:
            raise ValueError("paired_donor_diffs is required for PAIRED_DONOR null model.")
        sf = exact_donor_signflip_test(paired_donor_diffs, alternative="greater", seed=seed)
        return SpatialNullTestResult(
            null_model=null_model,
            observed_morans_i=sf.observed_stat,
            null_mean=0.0,
            null_sd=float(np.std(paired_donor_diffs, ddof=1)) if len(paired_donor_diffs) > 1 else 0.0,
            p_value=sf.p_value,
            n_permutations=sf.n_configurations,
            n_spots=n,
        )

    if null_model is SpatialNullModel.COVARIATE_CONDITIONAL:
        if covariates is None:
            raise ValueError("covariates is required for COVARIATE_CONDITIONAL null model.")
        xv = _residualize_ols(xv, covariates)
        yv = _residualize_ols(yv, covariates)

    obs = sparse_bivariate_morans_i(xv, yv, graph.weights_csr)
    rng = np.random.default_rng(seed)
    null_vals = np.empty(n_perm, dtype=np.float64)

    if null_model is SpatialNullModel.LAYER_STRATIFIED:
        if layers is None or len(layers) != n:
            raise ValueError("layers matching n_spots is required for LAYER_STRATIFIED null model.")
        layer_arr = np.asarray(layers)
        unique_layers = np.unique(layer_arr)
        layer_indices = [np.flatnonzero(layer_arr == lv) for lv in unique_layers]
        for b in range(n_perm):
            y_perm = yv.copy()
            for idxs in layer_indices:
                y_perm[idxs] = rng.permutation(y_perm[idxs])
            null_vals[b] = sparse_bivariate_morans_i(xv, y_perm, graph.weights_csr)
    elif null_model is SpatialNullModel.SPATIAL_BLOCK:
        coords = graph.physical_coords
        gx = np.floor(
            (coords[:, 0] - np.min(coords[:, 0]))
            / max(1e-9, (np.max(coords[:, 0]) - np.min(coords[:, 0]) + 1e-9))
            * float(block_grid_size)
        ).astype(int)
        gy = np.floor(
            (coords[:, 1] - np.min(coords[:, 1]))
            / max(1e-9, (np.max(coords[:, 1]) - np.min(coords[:, 1]) + 1e-9))
            * float(block_grid_size)
        ).astype(int)
        block_ids = gx * block_grid_size + gy
        unique_blocks = np.unique(block_ids)
        block_lists = [np.flatnonzero(block_ids == bid) for bid in unique_blocks]
        # Permute block ordering (rotating y values across blocks)
        for b in range(n_perm):
            order = rng.permutation(len(block_lists))
            y_perm = np.empty_like(yv)
            flat_src = np.concatenate([block_lists[k_i] for k_i in order])
            flat_dst = np.concatenate(block_lists)
            y_perm[flat_dst] = yv[flat_src]
            null_vals[b] = sparse_bivariate_morans_i(xv, y_perm, graph.weights_csr)
    else:
        for b in range(n_perm):
            y_perm = rng.permutation(yv)
            null_vals[b] = sparse_bivariate_morans_i(xv, y_perm, graph.weights_csr)

    pval = float(1 + int(np.sum(null_vals >= obs - 1e-12))) / float(n_perm + 1)
    return SpatialNullTestResult(
        null_model=null_model,
        observed_morans_i=obs,
        null_mean=float(np.mean(null_vals)),
        null_sd=float(np.std(null_vals, ddof=1)) if n_perm > 1 else 0.0,
        p_value=pval,
        n_permutations=n_perm,
        n_spots=n,
    )


def _bh_adjust(pvals: Sequence[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    running = 1.0
    for rank_rev in range(m - 1, -1, -1):
        idx = int(order[rank_rev])
        rank = float(rank_rev + 1)
        val = min(running, float(pvals[idx]) * float(m) / rank)
        running = val
        adj[idx] = min(1.0, max(0.0, val))
    return [float(x) for x in adj]


@dataclass(frozen=True)
class SensitivityCell:
    """One cell of the (RAW / DEPTH / DEPTH+IMMUNE) x (k=6,12,18,24) confounder sensitivity surface."""

    k: int
    adjustment: str
    morans_i: float
    null_mean: float
    p_value: float
    q_value: float
    attenuation_vs_raw: float
    retained: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "k": self.k,
            "adjustment": self.adjustment,
            "morans_i": self.morans_i,
            "null_mean": self.null_mean,
            "p_value": self.p_value,
            "q_value": self.q_value,
            "attenuation_vs_raw": self.attenuation_vs_raw,
            "retained": self.retained,
        }


@dataclass(frozen=True)
class ConfounderSensitivitySurface:
    """CGR-06 structured confounder sensitivity surface across RAW, DEPTH, and DEPTH+IMMUNE x k."""

    cells: tuple[SensitivityCell, ...]
    k_values: tuple[int, ...]
    adjustments: tuple[str, ...]
    composition_confounded: bool
    multiscale_robust: bool

    def get_cell(self, k: int, adjustment: str) -> SensitivityCell | None:
        for c in self.cells:
            if c.k == k and c.adjustment == adjustment:
                return c
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "k_values": list(self.k_values),
            "adjustments": list(self.adjustments),
            "composition_confounded": self.composition_confounded,
            "multiscale_robust": self.multiscale_robust,
            "cells": [c.to_dict() for c in self.cells],
        }


def compute_confounder_sensitivity_surface(
    array_row: Sequence[float] | np.ndarray,
    array_col: Sequence[float] | np.ndarray,
    x: Sequence[float] | np.ndarray,
    y: Sequence[float] | np.ndarray,
    *,
    depth: Sequence[float] | np.ndarray,
    immune_burden: Sequence[float] | np.ndarray,
    k_values: Sequence[int] = (6, 12, 18, 24),
    n_perm: int = 199,
    alpha: float = 0.05,
    seed: int = 42,
) -> ConfounderSensitivitySurface:
    """Evaluate spatial association across RAW / DEPTH / DEPTH+IMMUNE and k=6,12,18,24 (CGR-06 / E103-16)."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    dep = np.asarray(depth, dtype=np.float64)
    imm = np.asarray(immune_burden, dtype=np.float64)

    adjustments = ("RAW", "DEPTH", "DEPTH+IMMUNE")
    raw_results: list[tuple[int, str, SpatialNullTestResult]] = []
    raw_i_by_k: dict[int, float] = {}

    for k in k_values:
        graph = build_visium_hex_graph(array_row, array_col, k=int(k))
        res_raw = run_spatial_null_test(
            xv, yv, graph, null_model=SpatialNullModel.GLOBAL_PERM, n_perm=n_perm, seed=seed + int(k)
        )
        raw_i_by_k[int(k)] = res_raw.observed_morans_i
        raw_results.append((int(k), "RAW", res_raw))

        res_dep = run_spatial_null_test(
            xv,
            yv,
            graph,
            null_model=SpatialNullModel.COVARIATE_CONDITIONAL,
            covariates=dep[:, None],
            n_perm=n_perm,
            seed=seed + int(k) + 100,
        )
        raw_results.append((int(k), "DEPTH", res_dep))

        res_imm = run_spatial_null_test(
            xv,
            yv,
            graph,
            null_model=SpatialNullModel.COVARIATE_CONDITIONAL,
            covariates=np.column_stack([dep, imm]),
            n_perm=n_perm,
            seed=seed + int(k) + 200,
        )
        raw_results.append((int(k), "DEPTH+IMMUNE", res_imm))

    q_vals = _bh_adjust([r[2].p_value for r in raw_results])
    cells: list[SensitivityCell] = []
    for (k, adj, res), qv in zip(raw_results, q_vals):
        base_i = raw_i_by_k[k]
        if abs(base_i) > 1e-12:
            atten = (base_i - res.observed_morans_i) / abs(base_i)
        else:
            atten = 0.0
        retained = bool(res.p_value < alpha and res.observed_morans_i > 0.0)
        cells.append(
            SensitivityCell(
                k=k,
                adjustment=adj,
                morans_i=res.observed_morans_i,
                null_mean=res.null_mean,
                p_value=res.p_value,
                q_value=qv,
                attenuation_vs_raw=float(atten),
                retained=retained,
            )
        )

    raw_sig = any(c.retained for c in cells if c.adjustment == "RAW")
    imm_retained_count = sum(1 for c in cells if c.adjustment == "DEPTH+IMMUNE" and c.retained)
    composition_confounded = bool(raw_sig and imm_retained_count == 0)
    multiscale_robust = bool(imm_retained_count == len(k_values) and len(k_values) > 0)

    return ConfounderSensitivitySurface(
        cells=tuple(cells),
        k_values=tuple(int(k) for k in k_values),
        adjustments=adjustments,
        composition_confounded=composition_confounded,
        multiscale_robust=multiscale_robust,
    )


@dataclass(frozen=True)
class SpatialClaimAssessment:
    """CGR-06 separated spatial claim fields (within-condition support != disease specificity)."""

    within_condition_spatial_support: str
    residualized_spatial_support: str
    disease_specificity: str
    multiscale_robustness: str
    donor_replication: str
    n_paired_donors: int
    missing_partner_donors: tuple[str, ...]
    functional_interaction: str = "NOT_TESTED"
    bar_increment: int = BAR_INCREMENT

    def to_dict(self) -> dict[str, Any]:
        return {
            "WITHIN_CONDITION_SPATIAL_SUPPORT": self.within_condition_spatial_support,
            "RESIDUALIZED_SPATIAL_SUPPORT": self.residualized_spatial_support,
            "DISEASE_SPECIFICITY": self.disease_specificity,
            "MULTISCALE_ROBUSTNESS": self.multiscale_robustness,
            "DONOR_REPLICATION": self.donor_replication,
            "n_paired_donors": self.n_paired_donors,
            "missing_partner_donors": list(self.missing_partner_donors),
            "functional_interaction": self.functional_interaction,
            "bar_increment": self.bar_increment,
        }


def assess_spatial_claims(
    *,
    raw_within_p: float | None,
    immune_adjusted_within_p: float | None,
    disease_contrast_q: float | None,
    multiscale_robust: bool = False,
    independent_replication_passed: bool | None = None,
    n_paired_donors: int = 0,
    missing_partner_donors: Sequence[str] = (),
    alpha: float = 0.05,
) -> SpatialClaimAssessment:
    """Separately classify within-condition spatial support vs disease specificity (CGR-06)."""
    if raw_within_p is None or not np.isfinite(raw_within_p):
        within = "NOT_EVALUATED"
    elif raw_within_p < alpha:
        within = "SUPPORTED"
    else:
        within = "NOT_SUPPORTED"

    if immune_adjusted_within_p is None or not np.isfinite(immune_adjusted_within_p):
        resid = "NOT_EVALUATED"
    elif immune_adjusted_within_p < alpha:
        resid = "NOMINALLY_SUPPORTED"
    else:
        resid = "NOT_SUPPORTED_COMPOSITION_SENSITIVE"

    if disease_contrast_q is None or not np.isfinite(disease_contrast_q):
        spec = "NOT_EVALUATED"
    elif disease_contrast_q < alpha:
        spec = "SUPPORTED"
    else:
        spec = "NOT_ESTABLISHED"

    ms = "ROBUST" if multiscale_robust else "NOT_ESTABLISHED"
    if independent_replication_passed is None:
        rep = "NOT_RUN"
    elif independent_replication_passed:
        rep = "REPLICATED"
    else:
        rep = "NOT_REPLICATED"

    return SpatialClaimAssessment(
        within_condition_spatial_support=within,
        residualized_spatial_support=resid,
        disease_specificity=spec,
        multiscale_robustness=ms,
        donor_replication=rep,
        n_paired_donors=int(n_paired_donors),
        missing_partner_donors=tuple(missing_partner_donors),
        functional_interaction="NOT_TESTED",
        bar_increment=BAR_INCREMENT,
    )
