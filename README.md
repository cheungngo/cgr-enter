# CGR-Enter (`cgr-enter` v8.1.0 — ENTER-SIS 2.0)

**CGR-Enter** is a statistical inference, epistemic governance, and provenance framework for multi-omics, single-cell and spatial transcriptomics, genetic colocalization, and computational perturbation screening.

## Standing Scientific Invariants

1. **`BAR_INCREMENT = 0` (No Silent Claim Escalation):** Computational association, genetic colocalization, spatial proximity, and transcriptional signature reversal never automatically promote to causal mechanism or clinical efficacy (`Association != Colocalization != Causal Mechanism != Clinical Efficacy`).
2. **Lifted Missingness ($\perp_{\text{MISS}} \neq 0.0$):** Unobserved, underpowered, non-convergent, or unidentifiable quantities are represented as `LiftedValue.missing(MissingReason.<REASON>)`—never silently zero-filled.
3. **Full Internal Precision:** All numerical kernels return full IEEE-754 precision; rounding and scientific formatting occur strictly in `cgr_enter.reporting`.
4. **Fail-Closed 8-Axis Adjudication & Narrow Delegation:** Required validation gates in `{MISSING, NOT_RUN, UNDERPOWERED, INVALID, FAIL}` strictly block promotion, mechanism and clinical axes remain structurally decoupled, and optional delegation to `enter-core>=1.1.0` catches `ImportError` only.

## Capability & Validation Matrix (v8.1.0 / ENTER-SIS 2.0)

| Module | Core Capabilities | Primary Validation & Invariants |
|---|---|---|
| `singlecell_audit` | **CGR-01** `ExpressionScaleAudit`, `reconstruct_library_size`; **CGR-02** `CompartmentAssignment` (`MARKER_DEFINED_*_LIKE`) | Refuses `expm1(sum_log)` UMI reconstruction (`RAW_LIBRARY_SIZE = MISSING`); rejects missing required markers & outcome leakage |
| `donor_inference` | **CGR-03** `DonorManifestAudit`, `donor_paired_contrast`, `donor_weighted_contrast`, `exact_donor_signflip_test`, `donor_cluster_interval`, `donor_influence_diagnostics`, `effective_cluster_count` | Blocks GSM/library fallback from inflating donor counts (E103-13); exact $2^D$ sign-flip floor $1/2^D$ separated from bootstrap CIs (E103-15) |
| `longitudinal_coexpr` | **CGR-04** `PersistenceEstimand`, `tost_equivalence_test`, `evaluate_persistence`; **CGR-05** `CoexpressionAudit`, `audit_coexpression` | Nonsignificance never becomes stability (E103-18); donor-specific 2x2 contingency tables, expected vs observed joint detection & orthogonality |
| `spatial_v2` | **CGR-06** sparse CSR `build_visium_hex_graph` ($O(Nk)$), `parse_spatial_condition`, `SpatialNullModel` hierarchy, `compute_confounder_sensitivity_surface`, `assess_spatial_claims` | Manifest-first condition parser (E103-17); RAW / DEPTH / DEPTH+IMMUNE $\times$ $k \in \{6,12,18,24\}$ surface (E103-16); separates within-condition support from disease specificity |
| `measurement_audit` | **CGR-07** `ProbeAnnotationAudit`, `ReferenceVersionAudit`, `ExpressionFloorAudit`, `MeasurementConcordanceReport` | Separates observed probe ambiguity/floor clamping from unverified cross-hybridization or Cell Ranger read-discard claims (E103-12) |
| `contradictions` | **CGR-08** `ContradictionEngine` (`TensionCategory`), Section 11 fail-closed `adjudicate_eight_axis` (`EightAxisAdjudication`) | Preserves cross-modal tensions without picking favorable results; fail-closed gates (E103-23) & decoupled clinical axis (E103-24) |
| `companion_report` | **Section 15** `render_companion_report_html` (**ENTER Scientific Companion**) | Static HTML portal with Overview, Genetic Evidence, Measurement Validity, Donor-Aware Inference, Spatial Evidence, Contradictions, Provenance, and Open Problems |
| `lifted`, `spatial`, `meta`, `hierarchical`, `cones`, `geometry`, `perturbation`, `empirical_perturbation`, `empirical_geometry` | Core v6/v7 lifted missingness, low-rank exact CR2, ACAT, hierarchical FDR, domain cones, empirical perturbation frontiers, and geometry audits | Full backward compatibility with all v6/v7 exports and invariants |
| `ast_guard`, `governance`, `provenance`, `cli` | Enter-Q + ENTER-SIS 2.0 static AST guard, Merkle pinning, strict JSON ledgers, unified `cgr-enter` CLI | `audit-design`, `audit-measurement`, `audit-donors`, `audit-spatial`, `contradictions`, `adjudicate`, `doctor`, `lint-ast`, `validate`, `plan`, `report`, `compare`, `benchmark` |

## Installation

```bash
pip install .
# Optional shared backend wiring:
pip install ".[core]"
```

## CLI Commands (v8.0.0)

```bash
cgr-enter doctor
cgr-enter lint-ast cgr_enter/
cgr-enter audit-design study.yaml
cgr-enter audit-measurement measurement_spec.json
cgr-enter audit-donors donor_spec.json
cgr-enter audit-spatial spatial_spec.json
cgr-enter contradictions results.json
cgr-enter adjudicate results.json --companion-html companion.html
```

## Documentation & Governance

- [Methods & Mathematical Specification](docs/mathematics/METHODS_SPEC.md)
- [Known Limitations & Non-Claims](docs/KNOWN_LIMITATIONS.md)
- [Release Criteria](docs/RELEASE_CRITERIA.md)
- [Claim Registry](docs/claims/claims.yaml)
- [Changelog](CHANGELOG.md)

## v8.1.0 (ENTER-SIS 2.0 Plan I & II Complete)
- Added `cgr_enter.hypothesis_compiler` (CG-1..CG-4, CG-6..CG-15): declarative fail-closed hypothesis compiler, mutation verifiers, `ReplicationStagingStatus` (`FETCH_FAILED(404)`), hydrated cache-origin checks, three-ledger architecture, `ScientificObligation`, donor effective weight concentration ($D_{\mathrm{eff}}$), and `SMOOTHED_RATIO_OF_MEAN_LOG_EXPRESSION`.
- Added `reproduce/enter_103e/benchmark_runner.py` (ENTER-103E-R2 three-mode integration benchmark & scientific diff classifier).
- Removed obsolete `tests/test_engines_v2.py`, aligned `MIN_ENTER_CORE_VERSION = "2.1.0"`, added `compatibility.toml`, and added GitHub Actions CI.
