# Known Limitations & Epistemic Non-Claims

1. **Association $\neq$ Colocalization $\neq$ Causal Mechanism $\neq$ Clinical Efficacy:** Passing `check_h1_to_h2_promotion` certifies only that pre-specified statistical genetic colocalization criteria were met (`H2_CRITERIA_MET`). It never establishes clinical efficacy, therapeutic safety, or causal mechanism (`BAR_INCREMENT = 0`).
2. **Computational Perturbation Screening Scope:** `score_dual_backfire_reversal` and `eligible_signature_pareto_frontier` evaluate transcriptional signature reversal in cell-line compendia (e.g., LINCS L1000). They do not establish pharmacokinetics, blood-brain barrier penetration, clinical efficacy, or safety.
3. **Small-Cluster Spatial Inference:** With very few donors ($G < 6$), exact wild cluster bootstrap sign enumeration has a discrete minimum two-sided p-value of $2 / 2^G$ (e.g., $0.0625$ for $G=5$), limiting power after multiple-testing adjustment.
4. **Voronoi Area Weighting:** `clipped_voronoi_weights` estimates an area-weighted spatial estimand that differs from an unweighted spot-level average when spot density varies across tissue compartments.
5. **Experimental Diagnostics Quarantined:** Functions in `cgr_enter.experimental` emit `ExperimentalWarning`, are excluded from `cgr_enter.__all__`, and must never gate promotion decisions.
