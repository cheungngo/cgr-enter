# CGR-Enter v6.0.0 Release Criteria

A release candidate may be tagged and published only when **all** gates below pass:

1. **Standing Invariants:** `BAR_INCREMENT == 0`, $\perp_{\text{MISS}} \neq 0.0$, and zero unapproved zero-fill or broad-fallback patterns (`cgr-enter lint-ast cgr_enter/` returns exit code `0`).
2. **Unit & Exhaustive Property Tests:** `python3 -m unittest discover -s tests -v` passes 100%, including the exhaustive evidence-gate truth table, monotonicity tests, low-rank vs dense CR2 agreement (`<1e-10`), ACAT extreme-tail oracle (`z=50`), LOGO sign-reversal counterexample `(13, -4, -5)`, and strict boolean Pareto checks.
3. **Simulation & Calibration Benchmarks:** `python3 reproduce/run_simulations_and_benchmarks.py --profile smoke` produces `artifacts/release_readiness.json` with `"release_ready": true`.
4. **Version & Schema Consistency:** `cgr_enter._version.__version__`, `pyproject.toml`, `CITATION.cff`, and `RUBRIC_VERSION` all report `6.0.0`, and `cgr-enter doctor` succeeds cleanly.
5. **Packaging & Clean Install:** `pip install --no-build-isolation --no-deps .` builds and installs cleanly without missing module or metadata errors.
