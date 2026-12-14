# CGR-Enter (`cgr-enter` v6.0.0)

**CGR-Enter** is a statistical inference, epistemic governance, and provenance framework for multi-omics, spatial transcriptomics, genetic colocalization, and computational perturbation screening.

## Standing Scientific Invariants

1. **`BAR_INCREMENT = 0` (No Silent Claim Escalation):** Computational association, genetic colocalization, and transcriptional signature reversal never automatically promote to causal mechanism or clinical efficacy (`Association != Colocalization != Causal Mechanism != Clinical Efficacy`).
2. **Lifted Missingness ($\perp_{\text{MISS}} \neq 0.0$):** Unobserved, underpowered, non-convergent, or unidentifiable quantities are represented as `LiftedValue.missing(MissingReason.<REASON>)`—never silently zero-filled.
3. **Full Internal Precision:** All numerical kernels return full IEEE-754 precision; rounding and scientific formatting occur strictly in `cgr_enter.reporting`.
4. **Fail-Closed Promotion & Narrow Delegation:** Evidence promotion gates require explicit association evidence (`association_passed=None` fails closed to `H0_NO_EVIDENCE`), and optional delegation to `enter-core>=0.6.0` catches `ImportError` only.

## Capability & Validation Matrix

| Module | Core Capabilities | Primary Validation & Invariants |
|---|---|---|
| `lifted` | `LiftedValue`, `MissingReason` (30+ reasons), `EvidencePolicy`, `check_h1_to_h2_promotion`, `AssociationEvidence`, `ReplicationEvidence` | Exhaustive truth-table & monotonicity tests; fail-closed without association or unresolved subject |
| `spatial` | Area-audited `clipped_voronoi_weights`, QR/SVD `huber_voronoi_regression`, **low-rank exact CR2** (`O(n_g p^2 + p^3)`), Bell-McCaffrey df, `wild_cluster_bootstrap_paired`, `paired_donor_bootstrap_fdr` | Exact agreement (`<1e-10`) between low-rank and dense CR2; zero-SE refusal; order-invariant SHA-256 seeds |
| `meta` | Log-scale `acat_from_logp`/`acat_from_z` (`ProbabilityResult`), `CovarianceEstimate`, `steiger_dependent_r_test` (PSD validated), non-mixing `residualize_confounder_signature` (`ols`/`huber`), $O(n)$ `leave_one_gene_out_jackknife`, `community_preserving_rewiring_null` | Extreme-tail oracle (`z=50`); invalid joint correlation refusal; LOGO `(13, -4, -5)` sign-reversal guard |
| `hierarchical` | `two_level_bb_select` (separated within/between-family dependence), `compute_hierarchical_fdr_metrics` (all 3 estimands), `effective_num_tests_liji`, `HypothesisFamilyAudit` | Monte Carlo verification of selective, family-selection, and pooled FDP |
| `cones` | `DomainCone`, `EvidenceDomain`, `VariantKey`, `assess_operation_compatibility`, strict `harmonise_alleles`, `pool_typed_effects` (PM-HKSJ / GLS / cross-layer ACAT) | Operation-specific compatibility (`effect_pooling` vs `p_value_combination` vs `replication_check`) |
| `geometry` | `cross_ancestry_jaccard_nulls`, `rank1_effect_factorization_test`, `gavish_donoho_effective_rank` (spectral/stable/entropy ranks), `normalized_fragmentation_entropy`, `relative_ld_difference` | Invalid matrix (`RANK_UNIDENTIFIABLE`) separated from valid rank-0; bounded `[0, 1]` $r^2$ checks |
| `perturbation` | `classify_neural_signature_coverage`, `eligible_signature_pareto_frontier` (strict bools + `ParetoDisposition`), `score_dual_backfire_reversal`, `score_cgr_v2_live_stacks` | Strict boolean validation; explicit computational non-claim metadata on every row |
| `config` & `provenance` | Versioned `AnalysisConfig` (`schema_version="6.0"`), `scientific_design_hash()`, `estimate_resource_plan()`, `write_transactional_bundle()`, `compare_bundles()` | Atomic SHA-256 bundle manifests & `ReplayLevel` verification |
| `ast_guard` & `governance` | Enter-Q + CGR v6.0.0 static AST guard (`.py`/`.ipynb`), Merkle directory pinning, strict JSON ledger verification | Zero AST violations across package; catches broad backend fallback, artificial SE floors, presumed defaults |
| `reporting` & `cli` | Display formatters (`format_probability`, `format_estimate`), static HTML evidence report generator, unified `cgr-enter` CLI | `doctor`, `validate`, `plan`, `report`, `compare`, `benchmark`, `lint-ast`, `pin`, `verify-ledger`, `check-drive` |

## Installation

```bash
pip install .
# Optional shared backend wiring:
pip install ".[core]"
```

## Quickstart

```python
from cgr_enter import (
    EvidencePolicy,
    GeneticTier,
    check_h1_to_h2_promotion,
    paired_donor_bootstrap_fdr,
)

# Fail-closed H1 -> H2 colocalization check (requires explicit association_passed)
decision = check_h1_to_h2_promotion(
    association_passed=True,
    pp_h4=0.92,
    p_heidi=0.31,
    n_heidi_snps=18,
    gene="HOMER1",
)
assert decision.genetic_tier == GeneticTier.H2_CRITERIA_MET

# Order-invariant paired donor bootstrap with BH-FDR
rows = paired_donor_bootstrap_fdr(
    {"SYN_SCORE": [1.8, 2.1, 1.9, 2.4, 2.0, 2.2, 1.7, 2.3]},
    n_boot=2000,
    seed=42,
)
```

## CLI Commands

```bash
cgr-enter doctor
cgr-enter lint-ast cgr_enter/
cgr-enter plan --n-spots 4000 --n-donors 12 --n-features 20
cgr-enter validate path/to/analysis_config.yaml
cgr-enter benchmark --profile smoke
cgr-enter compare bundle_a/ bundle_b/
```

## Documentation & Governance

- [Methods & Mathematical Specification](docs/mathematics/METHODS_SPEC.md)
- [Known Limitations & Non-Claims](docs/KNOWN_LIMITATIONS.md)
- [Release Criteria](docs/RELEASE_CRITERIA.md)
- [Claim Registry](docs/claims/claims.yaml)
- [Changelog](CHANGELOG.md)
