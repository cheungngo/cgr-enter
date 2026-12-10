# `cgr-enter` v2.0.0 — Operator-Bounded, Typestate-Quarantined Multi-Omic Engines (M1–M8)

Standing Evidentiary Lock: **`BAR_INCREMENT = 0`** (Association $\not\Rightarrow$ Colocalization $\not\Rightarrow$ Clinical Efficacy).

`cgr-enter` is the modular, test-verified Python package implementing all eight methods of **`Enter-BioInfo-Methods-A` (v2.0)**, synchronized with the CGR-v2 Synapse Ledger (`https://cgr-v2.grok.me/`), Google Drive `00_Studies/Z_NETWORK`, and 27 verified components from the Enter Calculus Companion (`https://enter.grok.me/browse`, `https://enter.grok.me/openai`, `https://enter.grok.me/vp-vnp`).

## Key v2.0 Corrections over v1.0 Prototype
- **M1 (`spatial.py`)**: Shapely tissue-clipped Voronoi weights (fixing unbounded hull max-weighting), LAD-initialized Huber IRLS with donor/section-clustered sandwich SE (`p_HV`), Moran's *I* residual diagnostic (replacing the invalid negative-Hessian claim), `Oai-224` percolation connectivity, and pre-registered fixed `DELTA_L1000 = 2.0` aligned strictly by gene ID with permutation null.
- **M2 (`meta.py`)**: Directional Weyl Stouffer contrast bound `eps_w` with null-gene bootstrap `estimate_sigma_op_bound` and tail `p_sensitivity_interval`, extreme-tail ACAT without `1e-15` flooring (separate non-directional joint-null result type), `GRH-v9` HS-vs-operator spectral gap `gamma_hs_op`, and degree-and-community-preserving rewiring null.
- **M3 (`cones.py`)**: Ontology-backed Enums (`Compartment`, `Stage`, `Polarity`, `MolecularLayer`), strict gene-equality + allele harmonization BEFORE arithmetic, corrected `2 * min` cancellation shortfall, DerSimonian–Laird random-effects pooling under within-cone heterogeneity, and `P2-Holonomy-ST` multi-hop cycle curl.
- **M4 (`geometry.py`)**: Parametric-bootstrap shared-prior LD Jaccard null (`shared_prior_jaccard_null`, `VPVNP-HostCoupling-A`), `P2-Segre-NEC-A` rank-1 product test, and corrected descriptive `cat0_excess_contraction` (`ORTHANT_DISCORDANT`, `DEGENERATE_COMPARISON`, and `INVALID_GEOMETRY` error on negative `kappa`).
- **M5 (`hierarchical.py`)**: Corrected Benjamini–Bogomolov (2014) two-level hierarchical FDR (`two_level_bb_select` using Simes + BH/BY), explicit `SCREENED_OUT`/`SELECTED_NOT_TESTED`/`TESTED_NO_REJECTIONS` states, plus exploratory `glassy_ld_jamming_diagnostic` (`Oai227-A`/`234`/`222`) and `holevo_coloc_capacity_diagnostic` (`Oai119-A`/`276-A`).
- **M6 (`lifted.py`, `ast_guard.py`)**: Reason-preserving `LiftedValue` algebra (`bot` absorbs arithmetic; ordering comparisons raise `TypeError`), orthogonal `(GeneticTier x ClinicalEvidenceRecord)` product lattice, fail-closed `check_h1_to_h2_promotion`, and `Enter-Q` static Python AST linter rejecting `fillna(0)`.
- **M7 (`cutoffs.py`)**: `compute_rvw_sensitivity` reporting Jaccard membership overlap, RBO top-*k* turnover, attrition, and Kendall `tau` (returning `bot` on ties), platform-manifest probe-ID reconciliation (`450K`, `EPICv1`, `EPICv2`), and full `module_id -> (label, color)` parity.
- **M8 (`governance.py`, `live_checks.py`)**: Deterministic timestamp-free canonical `cache_manifest.json` (`bytes=None` when absent, lockfile statuses `PINNED_MATCH`/`HASH_MISMATCH`/`NEW_UNPINNED`/`MISSING_LOCAL`/`PENDING_EXTERNAL`, Merkle directory hashing, sidecar cache), separate `run_log.json`, `DEVIATIONS.md` with `Oai272-A` bit-gap, `verify-ledger` CLI, and live checks strictly separated from test fixtures.

## Quickstart
```bash
pip install -e .
python -m unittest discover -s tests -v
python reproduce/run_simulations_and_benchmarks.py
cgr-enter lint-ast cgr_enter/*.py
```
