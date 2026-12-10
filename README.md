# `cgr-enter` (v3.0.0)

Formally audited, fail-closed statistical engine for multi-omics, spatial transcriptomics, and cross-ancestry genetic pipelines (`BAR_INCREMENT = 0`).

## Installation

```bash
pip install .                  # core + governance (no Shapely required)
pip install ".[spatial,parquet]"  # full spatial Voronoi + Parquet live checks
```

## Key v3.0.0 Upgrades

- **Governance Integrity (G1–G8):** Real `pyarrow.parquet.read_metadata` row-count checks, lockfile pinning (`cgr-enter pin`), lock-verified `verify-ledger`, persisted `.cgr_hash_cache.json` sidecar, length-prefixed recursive Merkle directory hashing, and root-relative paths.
- **Statistical P0 Fixes (S1–S9):** Per-section Voronoi tessellation, CR2 + $t_{G-1}$ cluster sandwich SE (+ wild cluster bootstrap), true-sign one-sided L1000 permutation null, ACAT $p_{\max}$ cap, strict allele/strand/palindrome harmonization, pre-specified Paule–Mandel + HKSJ / GLS pooling, sparse $O(|E|)$ community-preserving rewiring null, and gene-level two-null cross-ancestry Jaccard framework.
- **Quarantined Experimental Namespace:** Exploratory heuristics (`glassy_ld_jamming_diagnostic`, `holevo_coloc_capacity_diagnostic`, `cat0_excess_contraction`) moved to `cgr_enter.experimental` with `ExperimentalWarning`.

## Verification

```bash
PYTHONPATH=. python3 -m unittest discover -s tests -v
PYTHONPATH=. python3 -m cgr_enter.cli lint-ast cgr_enter/
PYTHONPATH=. python3 reproduce/run_simulations_and_benchmarks.py
```
