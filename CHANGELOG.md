## [8.1.0] - 2026-12-16
- Implemented Plan I (CG-1..CG-5) and Plan II (CG-6..CG-15): declarative hypothesis compiler, mutation verifiers, typed staging status (`FETCH_FAILED(404)`), unpinned cache check, three-ledger architecture, donor $D_{\mathrm{eff}}$, smoothed log ratio, ENTER-103E-R2 benchmark, `compatibility.toml`, and CI.
- Removed broken legacy `tests/test_engines_v2.py`.

# Changelog

All notable changes to `cgr-enter` are documented in this file.

## [6.0.0] - 2026-12-13

### Breaking / Fail-Closed Scientific Fixes
- **Evidence Promotion Gate (`lifted.py`):** `check_h1_to_h2_promotion` now defaults `association_passed=None` (failing closed to `H0_NO_EVIDENCE` / `UNDETERMINED` instead of presuming `True`), refuses silent replication-policy bypass when `gene=None`, validates `ReplicationEvidence.is_independent`, and quarantines `is_experimental=True` inputs.
- **Spatial Paired Inference (`spatial.py`):** Removed the artificial `max(se_obs, 1e-12)` floor in `wild_cluster_bootstrap_paired` (now returns `LiftedValue.missing(MissingReason.ZERO_STANDARD_ERROR)` on zero-variance inputs). Deprecated `donor_clustered_spatial_cr2_fdr` in favor of `paired_donor_bootstrap_fdr` with order-invariant SHA-256 seeds (`stable_seed`).
- **Residualization Non-Mixing (`meta.py`):** `residualize_confounder_signature` no longer mixes unadjusted values into `residualized_z`; unadjusted features are explicitly separated via `original_values`, `adjusted_values`, and `adjustment_mask`.
- **Spectral Effective Rank (`geometry.py`):** `gavish_donoho_effective_rank` now returns `LiftedValue.missing(MissingReason.RANK_UNIDENTIFIABLE)` for invalid matrices while distinguishing valid all-zero matrices as `LiftedValue.observed(0.0)` with `status="NO_COMPONENT_ABOVE_THRESHOLD"`.
- **Perturbation Strictness (`perturbation.py`):** `eligible_signature_pareto_frontier` and `efficacy_gated_pareto_frontier` reject non-boolean `backfire_flags` (e.g., `"False"`, `None`, integers). Deprecated `classify_neural_l1000_power` in favor of `classify_neural_signature_coverage` (`NO_NEURAL_SIGNATURES` replaces `CANCER_LINE_ONLY`).

### Added
- **Single Authoritative Version (`_version.py`) & Backend Capabilities (`_compat.py`):** PEP 440 version checking via `packaging.version.Version`, `BackendPolicy`, `BackendCapabilities`, and `translate_backend_missing_reason`.
- **Low-Rank Exact CR2 (`spatial.py`):** $O(n_g p^2 + p^3)$ time and $O(n_g p)$ memory exact CR2 adjustment matching `DENSE_REFERENCE` to `<1e-10`, plus mandatory IRLS convergence checks, QR/SVD WLS, and Voronoi area accounting.
- **Meta-Analysis & Selection Upgrades (`meta.py`, `hierarchical.py`):** Authoritative `log_p_meta` + `ProbabilityResult` in ACAT; joint correlation matrix PSD validation in Steiger's test; Huber residualization option; $O(n)$ LOGO jackknife checking ALL deletion signs; degenerate rewiring-null diagnostics; separated within/between-family dependence and all 3 hierarchical FDR estimands in `compute_hierarchical_fdr_metrics`.
- **Operation-Specific Domain Compatibility (`cones.py`):** `EvidenceDomain`, `VariantKey`, `DomainCompatibility`, and `assess_operation_compatibility`.
- **Versioned Config, Provenance, Reporting & CLI (`config.py`, `provenance.py`, `reporting.py`, `cli.py`):** `AnalysisConfig`, `scientific_design_hash()`, `estimate_resource_plan()`, `write_transactional_bundle()`, `compare_bundles()`, static HTML evidence report generator, and `doctor`/`validate`/`plan`/`report`/`compare`/`benchmark` CLI commands.
- **Expanded AST Guard (`ast_guard.py`):** Added `BANNED_BROAD_BACKEND_FALLBACK`, `BANNED_ARTIFICIAL_SE_FLOOR`, and `BANNED_PRESUMED_ASSOCIATION_DEFAULT` rules.
- **Benchmarks, Claims & CI:** v6.0.0 benchmark suite with Monte Carlo SE, `docs/claims/claims.yaml`, `docs/mathematics/METHODS_SPEC.md`, `docs/KNOWN_LIMITATIONS.md`, `docs/RELEASE_CRITERIA.md`, and 4 GitHub Actions workflows.
