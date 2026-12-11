"""cgr_enter v5.0.0 — Thin domain engine wired onto enter-core>=0.2.0 (BAR_INCREMENT = 0).

Top-level `__all__` exports ONLY validated methods. Unvalidated exploratory diagnostics
reside in `cgr_enter.experimental` and emit `ExperimentalWarning`.
"""

from __future__ import annotations

import enter_core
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

from cgr_enter.ast_guard import ASTViolation, lint_file, lint_python_source
from cgr_enter.cones import (
    COMPATIBLE_CONTAINMENT,
    ONTOLOGY_PIN,
    Compartment,
    DomainCone,
    MolecularLayer,
    Polarity,
    PoolResult,
    Stage,
    TypedEffect,
    compartments_compatible,
    harmonise_alleles,
    pool_typed_effects,
    sign_consistency_audit,
)
from cgr_enter.cutoffs import (
    PLATFORM_RAW_PROBES,
    assert_legend_mapping_parity,
    check_legend_mapping_parity,
    check_probe_manifest,
    collapse_epicv2_probe_id,
    compute_rvw_sensitivity,
    finite_depth_rbo,
    normalized_kendall_distance,
    run_cutoff_sweep,
)
from cgr_enter.geometry import cross_ancestry_jaccard_nulls, rank1_effect_factorization_test
from cgr_enter.governance import (
    STRICT_OK,
    AuditFailure,
    GovernanceLedger,
    StrictEnterEncoder,
    dumps_strict,
    merkle_sha256_directory,
    sha256_file,
    verify_ledger,
)
from cgr_enter.hierarchical import (
    bh_reject_mask,
    bonferroni_family_p,
    by_reject_mask,
    coloc_power_check,
    effective_num_tests_liji,
    simes_p,
    two_level_bb_select,
)
from cgr_enter.lifted import (
    BAR_INCREMENT,
    STANDING_LOCK_NOTE,
    ClinicalEvidenceRecord,
    EvidentiaryStatus,
    GeneticTier,
    LiftedMeanResult,
    LiftedValue,
    MissingReason,
    PromotionStatus,
    check_h1_to_h2_promotion,
    lifted_mean,
)
from cgr_enter.meta import (
    acat_combine,
    acat_from_logp,
    acat_from_z,
    analytic_tissue_correlation,
    community_preserving_rewiring_null,
    estimate_sigma_op_bound,
    frame_perturbed_stouffer,
    wpm_locus_sensitivity_audit,
)
from cgr_enter.rubric import RUBRIC_REGISTRY, RUBRIC_VERSION, DocumentaryRubric, non_transfer_token
from cgr_enter.spatial import (
    DELTA_L1000,
    VoronoiWeightsResult,
    clipped_voronoi_weights,
    huber_l1000_reversal,
    huber_voronoi_regression,
    morans_i_residuals,
)

__version__ = "5.0.0"


def _verify_enter_core_handshake(min_version: tuple[int, int] = (0, 2)) -> str:
    ver_str = str(enter_core.__version__)
    parts = tuple(int(p) for p in ver_str.split(".")[:2])
    if parts < min_version:
        raise RuntimeError(f"cgr-enter {__version__} requires enter-core>={min_version[0]}.{min_version[1]}, got {ver_str}")
    if enter_core.BAR_INCREMENT != 0:
        raise RuntimeError("Structural lock violation: enter_core.BAR_INCREMENT != 0")
    return ver_str


ENTER_CORE_VERSION = _verify_enter_core_handshake()

ENTER_CORE_COMPAT = {
    "version": __version__,
    "enter_core_version": ENTER_CORE_VERSION,
    "enter_core_wired": True,
    "shared_with": "enter-twas>=1.2.0",
    "l1000_delta": DELTA_L1000,
    "l1000_reversal_sign": "negative",
    "l1000_estimands": ("sign_collapsed", "enter_core_adr003"),
    "acat_exact_logp": True,
    "allele_set_first_harmoniser": True,
    "bb2014_arbitrary_bonferroni_by": True,
    "bar_increment": enter_core.BAR_INCREMENT,
}

__all__ = [
    "__version__",
    "ENTER_CORE_COMPAT",
    "seesaw_coloc_power_budget",
    "relative_sign_cancellation_audit",
    "moment_quotient_outlier_screen",
    "kl_chernoff_sequential_pvalue",
    "finite_sample_op_bound",
    "cutoff_stability_certificate",
    "chebyshev_spectral_screen",
    "block_diagonal_r_paving",
    "ENTER_CORE_VERSION",
    "BAR_INCREMENT",
    "STANDING_LOCK_NOTE",
    "DELTA_L1000",
    "ONTOLOGY_PIN",
    "COMPATIBLE_CONTAINMENT",
    "PLATFORM_RAW_PROBES",
    "RUBRIC_VERSION",
    "RUBRIC_REGISTRY",
    "STRICT_OK",
    "DocumentaryRubric",
    "non_transfer_token",
    "ASTViolation",
    "lint_file",
    "lint_python_source",
    "MissingReason",
    "GeneticTier",
    "PromotionStatus",
    "ClinicalEvidenceRecord",
    "EvidentiaryStatus",
    "LiftedValue",
    "LiftedMeanResult",
    "lifted_mean",
    "check_h1_to_h2_promotion",
    "VoronoiWeightsResult",
    "clipped_voronoi_weights",
    "huber_voronoi_regression",
    "morans_i_residuals",
    "huber_l1000_reversal",
    "analytic_tissue_correlation",
    "estimate_sigma_op_bound",
    "acat_from_logp",
    "acat_from_z",
    "acat_combine",
    "frame_perturbed_stouffer",
    "wpm_locus_sensitivity_audit",
    "community_preserving_rewiring_null",
    "Compartment",
    "Stage",
    "Polarity",
    "MolecularLayer",
    "DomainCone",
    "compartments_compatible",
    "TypedEffect",
    "PoolResult",
    "harmonise_alleles",
    "pool_typed_effects",
    "sign_consistency_audit",
    "cross_ancestry_jaccard_nulls",
    "rank1_effect_factorization_test",
    "simes_p",
    "bonferroni_family_p",
    "bh_reject_mask",
    "by_reject_mask",
    "two_level_bb_select",
    "effective_num_tests_liji",
    "coloc_power_check",
    "collapse_epicv2_probe_id",
    "normalized_kendall_distance",
    "finite_depth_rbo",
    "compute_rvw_sensitivity",
    "run_cutoff_sweep",
    "check_probe_manifest",
    "check_legend_mapping_parity",
    "assert_legend_mapping_parity",
    "AuditFailure",
    "StrictEnterEncoder",
    "dumps_strict",
    "sha256_file",
    "merkle_sha256_directory",
    "GovernanceLedger",
    "verify_ledger",
]
