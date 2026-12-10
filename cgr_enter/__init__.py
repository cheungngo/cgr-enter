"""cgr_enter v3.0.0 — Formally audited, fail-closed statistical engine (BAR_INCREMENT = 0).

Top-level `__all__` exports ONLY validated methods. Unvalidated exploratory diagnostics
reside in `cgr_enter.experimental` and emit `ExperimentalWarning`.
"""

from __future__ import annotations

from cgr_enter.ast_guard import ASTViolation, lint_file, lint_python_source
from cgr_enter.cones import (
    ONTOLOGY_PIN,
    Compartment,
    DomainCone,
    MolecularLayer,
    Polarity,
    PoolResult,
    Stage,
    TypedEffect,
    harmonise_alleles,
    pool_typed_effects,
    sign_consistency_audit,
)
from cgr_enter.cutoffs import (
    PLATFORM_RAW_PROBES,
    assert_legend_mapping_parity,
    check_probe_manifest,
    collapse_epicv2_probe_id,
    compute_rvw_sensitivity,
    finite_depth_rbo,
    normalized_kendall_distance,
    run_cutoff_sweep,
)
from cgr_enter.geometry import cross_ancestry_jaccard_nulls, rank1_effect_factorization_test
from cgr_enter.governance import (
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

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "BAR_INCREMENT",
    "STANDING_LOCK_NOTE",
    "DELTA_L1000",
    "ONTOLOGY_PIN",
    "PLATFORM_RAW_PROBES",
    "RUBRIC_VERSION",
    "RUBRIC_REGISTRY",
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
    "acat_combine",
    "frame_perturbed_stouffer",
    "wpm_locus_sensitivity_audit",
    "community_preserving_rewiring_null",
    "Compartment",
    "Stage",
    "Polarity",
    "MolecularLayer",
    "DomainCone",
    "TypedEffect",
    "PoolResult",
    "harmonise_alleles",
    "pool_typed_effects",
    "sign_consistency_audit",
    "cross_ancestry_jaccard_nulls",
    "rank1_effect_factorization_test",
    "simes_p",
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
    "assert_legend_mapping_parity",
    "AuditFailure",
    "StrictEnterEncoder",
    "dumps_strict",
    "sha256_file",
    "merkle_sha256_directory",
    "GovernanceLedger",
    "verify_ledger",
]
