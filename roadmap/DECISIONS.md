# Decision log

Newest first. Each entry gives the date, the decision, the reasoning, and the
affected task IDs.

## 2026-12-21: Strategies belong to their game; protocols for strategy helpers
A strategy is defined together with its game, which fixes timing and information: in simultaneous
games a strategy can use only past behaviour, never the current actions of others; it observes
actions in order only if the game says so. Strategies will be organised by interaction protocol
(one-shot, repeated; sequential later), each with a typed, stateless strategy interface whose
signature is its information set; a protocol combines a stage game and strategies into a
strategy-level group game for both engines, with exact expected payoffs where feasible (API-16,
0.4). Behaviour resolved across groups (individuals organised in competing groups) or across time
(memory that breaks the Markov property of the evolutionary process) is a change of the
evolutionary dynamics; both become specialised dynamics (NET-20, NET-21) and stay outside the
strategy design. In 0.3 the network engine keeps only an action hook (NET-12). A generic resolver
letting strategies react to their neighbours' current actions was rejected. Affects NET-12,
NET-13, NET-20, NET-21, API-15, API-16.

## 2026-12-21: Time-varying selection and mutation held per chain
Chains share one immutable `Dynamics` and run in parallel, each at its own time, so beta(t) and
mu(t) are time functions in `Dynamics` and the current values live in each chain's state.
Piecewise constant in generations (steps optional), as the TDPC rule it replaces. Affects NET-14,
NET-13.

## 2026-12-21: Update dynamics configured from the fitness configuration
`Dynamics` takes the structure, interaction scheme, aggregation and games from the fitness
evaluator instead of separate arguments, which could disagree with it (a wrong scheme leaves the
birth-death weights stale without an error). Chains own their evaluators and share one `Dynamics`,
so this checks only the evaluator it was built from; the complete fix, an immutable fitness model
shared by `Dynamics` and every chain's evaluator, belongs to NET-18, which already decides what is
shared and what is per chain. Game payoff ranges (for the linear-proportional scale) come from
`GroupGame::payoff_bounds`: closed forms for the built-in games, evaluated through the same
arithmetic as the payoffs and tested equal to an enumeration of every group composition, which is
the default for other games. Affects NET-11, NET-18.

## 2026-12-21: State indices only where states are stored
A state index (a composition of the population, a network configuration, a group composition) is
used only where something is stored per state, so 64-bit indices always suffice there; methods
that need them raise `OverflowError` when the count does not fit (MEM-08). Every other path is
index-free: compositions are sampled directly, caches use hashed keys verified on lookup, and
sparse compositions are used when strategies outnumber individuals. Wider fixed-width or
arbitrary-precision indices are not used: past 2^64 the per-state storage cannot exist anyway.
Affects MEM-14, MC-01, MC-07, NET-18.

## 2026-12-21: Network engine architecture review
- Games: well-mixed and structured populations share one stage-game interface (the payoffs of one
  group from its composition); fitness and dynamics stay separate, because one is an expectation
  over random groups of fixed size and the other an aggregation over given groups of varying size.
  Hot loops read precomputed tables, so sharing costs nothing per update. Adapters come in 0.4
  (API-15).
- Structure: `CSRGraph` stays the static representation; the engine is written against a graph
  concept so mutable and implicit graphs need no virtual calls (NET-19). 32-bit node ids and
  locality relabelling are adopted only if an A/B shows a gain.
- Fitness: specialisations where the model simplifies (known game, two actions, regular graphs)
  are chosen at construction, kept only when measured faster, with a generic fallback (NET-18).
- Linear-proportional imitation: the scale is max(n_i, n_j) D with n the number of payoffs summed
  into fitness, and D by default the game's payoff range with 0 included. It equals the original
  rule (Santos, Pacheco & Lenaerts 2006) for summed edge payoffs and keeps a tight bound for the
  other schemes and aggregations, where the degree factor would distort the dynamics (NET-11).

## 2026-11-29: Network engine redesigned and replaced
The 0.2.0 network code (one estimator class per update rule, a game interface that sees only the
counts of neighbour strategies, several copies of the fitness, step and gradient code) is replaced
by a new C++ core that keeps the population (the individuals and their strategies) separate from
its structure (an interaction graph and a replacement graph over the individuals, by default the
same; a complete graph is the well-mixed case, and rewiring later changes only the structure): a
validated CSR graph type; a game interface that computes the payoffs of one
group from its action counts, with the interaction scheme (edges, the focal group, or the k+1
groups centred on a node and its neighbours) and the aggregation over a node's groups (sum, mean,
median, max, min or user-defined) chosen by the user; optional resolution of actions from the
network before payoffs; update rules (what an updating individual adopts) separate from update
schedules (asynchronous, synchronous or partially synchronous), with birth-death, an event coupling
two individuals, asynchronous only; one transition kernel per rule and schedule, used by both the
sampler and the exact gradient. The 0.2.0 Python network classes are removed without deprecation wrappers (the
network module was never a stable API); the CHANGELOG gives the replacement for each. The
co-evolutionary classes stay, with their standard error fixed, until they are rebuilt on the new
engine. numba is benchmarked against the new core before any numba engine is added. Defaults: sum
over edges for pairwise games, mean over groups for group games. Affects NET-01..16, DOC-12.

## 2026-11-21: C++ tests are opt-in; known bugs are expected failures
The C++ tests (Catch2 v3) are built only with `BUILD_NUMERICAL_TESTS=ON`; wheel and conda builds
never ran them. With vcpkg, Catch2 comes from the manifest feature `tests`, which the option
enables. A test for a known bug checks the correct behaviour and is tagged `[!shouldfail]`, naming
its roadmap task, so the suite stays green and the test starts failing when the bug is fixed (the
fix removes the tag). A documented approximation is tested against its stated error, not
reported as a bug. Affects TEST-09, MEM-12, MEM-13, API-13.

## 2026-11-21: pybind11 comes only from the submodule, pinned to release tags
The `pybind11` submodule is the single source of pybind11: the build fails if it is missing,
and no installed pybind11 is used, so every build (wheels, sdist, conda) uses the version the
bindings were tested with. The submodule tracks release tags only (v3.1.0 now). Before each
EGTtools release, review newer pybind11 releases (changelog, effect on the bindings and
stubs) and update the tag if they bring fixes we need. Affects CI-17.

## 2026-11-20: The C++ core stays in this repository
`egttools_core` (CI-14) is a library target in this repository, not a separate
repository used as a submodule or package dependency. The core API is still changing
(MC redesign, network models, 64-bit sizes, the PairwiseComparison renames), and most
of those changes touch the C++ code and its bindings together; in two repositories each
would need two branches, two CI runs and a version bump in between. There is no
C++-only user yet, and a second repository would need its own CI, packaging and release
checks. C++ users get the library through the CMake package export (CI-02). Revisit
when there is a C++-only user or a second language binding, when the core API is stable
(after 1.0), or when the core needs its own release schedule. A split then is mostly
mechanical: the core never includes binding code. Affects CI-14, CI-02.

## 2026-11-17: Branch-and-merge workflow, no pull requests
There is a single maintainer, so each task is developed on its own branch and
merged into `master` with `--no-ff`. No PRs. Branch protection (PM-09) is
dropped. CI runs on every push to `master` instead (REL-07).

## 2026-11-17: Versioning stays at 0.x
Releases go v0.2.0 → v0.3.0 → v0.4.0. No 1.0 is planned yet, because the API
may still change significantly. Affects all milestones.

## 2026-11-17: Track progress in `roadmap/`, not a GitHub Project board
Planning and progress live in Markdown in this folder. No GitHub Projects
board and no per-workstream tracking issues; that level of detail isn't needed
yet. GitHub labels and milestones are used, and the existing issues were
updated and linked (PM-07, PM-08). PM-10 dropped.

## 2026-11-17: GPU/JAX only for ensembles and synchronous rules
Asynchronous single-chain network dynamics don't map well to GPUs. A
JAX/GPU backend is only worth it for many-replicate or synchronous-update
workloads (NET-08). Numba becomes a dependency if NET-06 favours a numba
network engine (NET-07).

## 2026-11-17: ILU preconditioning is size-guarded; BiCGSTAB included
ILU fill-in makes it unsuitable for very large systems (SOL-04). BiCGSTAB is
part of the Krylov set (SOL-03).

## 2026-11-17: Solver module scope
Only standard methods are included (direct, ARPACK, GMRES/LGMRES/BiCGSTAB,
power iteration and its accelerated variant, GPU power iteration, and the
PETSc/SLEPc operator). The library does not choose a method automatically
beyond a simple default.

## 2026-11-19: v0.3.0 phase 1 order and dependency fixes
Phase 1 runs TEST-10 → MEM-01/02 → TEST-06 → TEST-11 → CI-10 → TEST-09, so the sanitizer
jobs land before the larger Catch2 migration. SOL-10's test chains became TEST-11, and MC-09
depends on TEST-06 and TEST-11 instead of MC-03: both tasks were scheduled before their
dependencies. TEST-09 must add real checks, starting with the 15 C++ programs that check nothing.

## 2026-11-19: Build, efficiency and parallelisation audits in v0.3.0
v0.3.0 includes an audit of the CMake build (CI-10), an efficiency audit centred on
`PairwiseComparison` and `PairwiseComparisonNumerical` (PERF-05, replacing PERF-02), and a
parallelisation design and test plan (PERF-04, moved from 0.4) implemented by PERF-06.
The audits run before the MC redesign, so their findings shape the new code instead of
optimising code that will be replaced. A fixed seed must give the same results regardless
of the thread count, within the tolerance PERF-04 sets per method.

## 2026-11-19: Efficiency with exactness or a reliable error measure
EGTtools is used for scientific research, so it must stay efficient while its results are
exact or come with an error measure that can be trusted. Numerical kernels follow three
tiers: a fast path built on precomputed constants or fixed-width arithmetic, with cheap
checks; an automatic switch to higher precision only when a check shows the fast path
cannot be exact; and an opt-in high-precision mode the user can choose. Arbitrary-precision
types (`cpp_int`, `cpp_dec_float`) are too slow for default paths. Established algorithms
(netlib, Boost.Math, CPython, GMP) are followed rather than reinvented. Applied first to
`binomial_precision` (TEST-10) and to the combinatorics module (PERF-07).

## 2026-11-19: 64-bit sizes, counts and indices
Sizes, counts and indices use 64-bit types everywhere, defined once in `Types.h`. On current
CPUs 32-bit integers bring no benefit here and caused overflows (MEM-08). `long` is not used for
them because it is 32-bit on Windows. 32-bit types are allowed only where a GPU kernel needs them.
Public entry points validate strategy indices and state vectors (MEM-09). Tracked as MEM-10.

## 2026-11-19: Numerical stability audit; no fast-math
v0.3.0 audits numerical stability across the library (TEST-12) alongside the efficiency audit
(PERF-05). Exponentials of fitness are computed in log space or with the maximum subtracted.
The build does not use fast-math flags, because the overflow handling relies on IEEE infinities.

## 2026-11-19: Monte Carlo constants come from the literature
The convergence protocol (pilot autocorrelation time, burn-in, batch means, dispersed starts,
agreement between starts) may be published, but each constant must have a published justification:
Sokal's window (c = 5), Janke's burn-in (20 τ_exp), Flegal and Jones' batch size (⌊√n⌋, overlapping
batch means), Vehtari et al.'s R̂ < 1.01, Vats et al.'s minimum ESS. Run lengths are not derived
from the spectral gap: computing it costs as much as solving the chain exactly, and that line of
work is kept for a separate publication.

## 2026-11-20: No personal or secret information in the project
Local paths, credentials, and personal tool or environment files are never tracked or published.
An automatic check enforces it in CI and in the pre-push hook (SECURITY.md).
