# `cgr-enter` v5.1.0

Formally audited, fail-closed statistical and governance engine for multi-omics, spatial transcriptomics, causal genetics, and LINCS L1000 drug-repurposing pipelines, enforcing the standing evidentiary lock:

```text
BAR_INCREMENT = 0  (Association ⇏ Colocalization ⇏ Clinical Efficacy)
```

## Highlights in v5.1.0

- **Governance & Provenance (G1–G12):** Fail-closed strict audit (`check-drive` enforces lockfile presence, `full_verify=True`, rejects `NEW_UNPINNED` / `MISSING_REQUIRED` / `MISSING_PINNED` / `HASH_MISMATCH`), strict set-equality in `verify_ledger`, path-traversal (`..`) rejection, unlisted-file detection in Merkle directory hashes, `--force` lockfile overwrite protection with timestamped backup, atomic file writes (`os.replace`), fail-closed unknown `live_check` names, Parquet schema column checks, and manual `dataclasses.fields` recursion in strict JSON serialization.
- **Spatial & L1000 (`spatial.py`, V1–V7):** $O(n \log n)$ ordered Shapely 2.1+ Voronoi tessellation (`ordered=True`), per-section percolation audit, required `section_ids` for Voronoi weighting, duplicate-coordinate check, symmetric CR2 cluster-robust SE with Bell–McCaffrey/Satterthwaite `df_bm`, restricted wild cluster bootstrap-$t$ (Webb 6-point for $G < 12$, Rademacher otherwise), weighted MAD scale, and CMap-style compound-null + without-replacement gene-null permutation calibration.
- **Meta-Analysis & ACAT (`meta.py`, A1–A4):** Exact-identity `acat_from_logp` and `acat_from_z` (overflow/underflow-safe up to $|z| = 50$ with strict JSON export), Higham (2002) nearest correlation projection, block-bootstrap `estimate_sigma_op_bound`, `UNBOUNDED_SIGMA` flagging when `op_bound=None`, excess-over-$k/n$ + top-$m$ LOLO locus audit, and Besag–Clifford (1989) parallel-chain sparse network rewiring.
- **Typed Domain Cones & Harmonisation (`cones.py`, H1–H7):** Allele-set check before palindrome logic (rejecting A/T vs A/G), EAF flipping in all swap branches, required `variant_id` for `VARIANT_LEVEL`, GLS generalized $Q$ with singular-matrix flagging, ACAT-only cross-layer cascade (never pooling betas across layers), `CNS_BASAL_GANGLIA` (`UBERON:0002420`) with explicit `COMPATIBLE_CONTAINMENT` table, and `sign_consistency_audit` with explicit `expected_sign`.
- **Hierarchical Selection (`hierarchical.py`, B1–B3):** True `bonferroni_family_p` under `dependence="ARBITRARY"`, rejection of partial `block_screen_pvals`, capped Li–Ji `m_eff` with `indefinite_ld_flag`, and coloc prior recording.
- **Lifted Evidence & AST Guard (`lifted.py`, `ast_guard.py`, `cutoffs.py`):** `GeneticTier.H0_NO_EVIDENCE`, explicit `association_passed`, cohort-specific `replicated_in` checks, `n_heidi_snps >= min_heidi_snps`, extended AST guard catching `.get(k, 0)`, `x or 0`, `np.nansum`, `pd.isna`, `~np.isfinite`, `fill_nan`, multi-line allow-comments, and `%%` notebook cell magics, plus $O(n \log n)$ Kendall $\tau_b$ and EPICv2 `raw_probes` (`936,990`) vs `unique_loci` (`930,000`).
- **Cross-Package Reconciliation (`ENTER_CORE_COMPAT`):** Shared statistical primitives and conventions aligned with [`enter-twas`](https://github.com/cheungngo/enter-twas). Exploratory diagnostics (TAP/glassy LD jamming, CAT(0) curvature) remain quarantined in `cgr_enter.experimental` with `ExperimentalWarning`.

## Quick Verification

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 -m cgr_enter.cli lint-ast cgr_enter/
PYTHONPATH=. python3 reproduce/run_simulations_and_benchmarks.py
```
