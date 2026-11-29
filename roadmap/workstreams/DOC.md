# DOC: Documentation

> LLMs have been used to create this list automatically based on the project definitions of @Socrats.

Goal: a user guide that covers every public module, an accurate API
reference, and runnable examples. Several large subsystems currently have no
narrative documentation. GitHub: #84.

| ID | Task | Status | Pri | Size | MS | Deps | Ref |
|----|------|--------|-----|------|----|------|-----|
| DOC-01 | Restructure docs: Getting started / User guide / How-to / API reference / Developer guide | todo | P0 | M | 0.4 | — | — |
| DOC-02 | User guide: games and dynamics on networks | todo | P0 | L | 0.4 | NET-02 | — |
| DOC-03 | User guide: multi-level selection (MLSTraulsen, MLSGarcia) | todo | P1 | M | 0.4 | — | — |
| DOC-04 | User guide: Monte Carlo estimators, diagnostics, and reading `converged` | todo | P0 | M | 0.4 | MC-04 | — |
| DOC-05 | User guide: stationary-distribution solvers | todo | P0 | M | 0.4 | SOL-11 | — |
| DOC-06 | How-to: reproducibility (seeds, RNG state), checkpointing long runs on HPC | todo | P1 | S | 0.4 | — | — |
| DOC-07 | How-to: write a fast custom game (vectorised payoffs, `MatrixNPlayerGameHolder`) | todo | P1 | S | 0.4 | MC-08 | — |
| DOC-08 | Docstring audit of all public symbols (numpydoc, with types and examples) | todo | P1 | L | 0.4 | — | — |
| DOC-09 | Regenerate and check `.pyi` stubs in CI | todo | P1 | M | 0.4 | — | — |
| DOC-10 | Changelog page in docs, sourced from `CHANGELOG.md` | todo | P2 | S | 0.4 | — | — |
| DOC-11 | Developer guide: build from source, architecture overview, adding C++ bindings | todo | P1 | M | 0.4 | — | — |
| DOC-12 | Theory pages for the other processes (fixation, small-mutation limit, Moran BD/DB, networks), each with spec tests | done | P1 | L | 0.3 | REL-10 | `321a27bd` |
| DOC-13 | Fix the ~1,850 Sphinx warnings (mostly unresolved docstring type references) and fail docs CI on new warnings | todo | P1 | M | 0.4 | — | — |
| DOC-14 | Execute example notebooks in CI (two used a removed API); fix the local Jupyter kernelspec | todo | P1 | S | 0.3 | — | — |
| DOC-15 | Improve the README and update the examples it shows to the current API (run them in CI) | todo | P1 | M | 0.4 | — | — |

## Notes

- **DOC-15**: the README examples should use the current API (e.g. the new `draw_invasion_diagram`
  via `invasion_graph`, `run_with_mutation`, the plotting `style`/`cmap` options) and be checked
  automatically, e.g. by extracting the code blocks into a test, so they cannot drift again.
- **DOC-12**: agreed 2026-11-24: short specification pages (numbered definitions, references,
  Implementations table, spec tests), not tutorials. Order: `fixation.md` and
  `small_mutation_limit.md` now; `moran.md` and `networks.md` together with NET-01, which needs
  that specification. Where the code differs from the literature, the page states the published
  definition, the table marks the function "differs" with its task, and the spec test is
  `xfail(strict=True)`. Done: `fixation.md` (`tests/test_fixation_equations.py`, references in
  `tests/theory_reference.py`); the estimator docstrings said "generations" for elementary updates. `small_mutation_limit.md`
  (`tests/test_sml_equations.py`): all implementations match. The log-space SML matrix matters in
  coordination games under strong selection: every rho is below the rounding unit of the diagonal,
  so the plain T has T_ii = 1 exactly and its stationary distribution is wrong (tested). Reference
  stationary distribution in 60-digit `decimal` from log rho, building T - I directly.
  `utils.calculate_stationary_distribution` (eig) is ~5e-10 accurate at beta = 5000. User rule:
  numerical mechanics stay in tests/roadmap; pages name the technique only.
