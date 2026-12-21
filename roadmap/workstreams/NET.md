# NET: Games and dynamics on networks

> LLMs have been used to create this list automatically based on the project definitions of @Socrats.

Goal: network models that are correct against the literature and a reference
implementation, and fast enough for large sweeps. Decide whether the engine
stays in C++ or moves to numba.

Findings so far:
- Group games on networks compute a node's fitness from the single group
  centred on that node. The standard model (Santos, Santos & Pacheco 2008) has
  each node play in the k+1 groups centred on itself and on each neighbour.
- Thresholds are not scaled by group size on heterogeneous networks.
- The fitness cache builds `std::string` keys through `std::ostringstream` on
  every call.
- The exact average gradient of selection leaves out mutation, while the
  simulated dynamics include it.

| ID | Task | Status | Pri | Size | MS | Deps | Ref |
|----|------|--------|-----|------|----|------|-----|
| NET-01 | Theory pages `networks.md` and `moran.md` and an engine-neutral Python reference: fitness per interaction scheme, transition kernel per rule, exact chain over configurations (small N) | done | P0 | M | 0.3 | DOC-12 | `321a27bd` |
| NET-02 | k+1-group payoff for group games on networks | dropped | P0 | L | 0.3 | NET-01 | — |
| NET-03 | Optional group-size-scaled threshold for heterogeneous networks | todo | P1 | S | 0.3 | NET-10 | — |
| NET-04 | Replace string-keyed fitness cache with an integer/hash key | dropped | P1 | M | 0.3 | — | — |
| NET-05 | Decide and implement the mutation term in the exact network gradient of selection | dropped | P1 | S | 0.3 | — | — |
| NET-06 | Benchmark the new C++ engine (incremental vs scratch recomputation) vs a numba engine (CSR, pluggable `njit` payoffs) | todo | P0 | M | 0.3 | NET-13 | — |
| NET-07 | (if NET-06 favours numba) numba network engine; numba becomes a dependency | todo | P1 | L | 0.3 | NET-06 | — |
| NET-08 | JAX `vmap` ensemble backend for synchronous rules / many-replicate sweeps | todo | P3 | L | later | NET-06 | — |
| NET-09 | Population structure: `CSRGraph` (validated, 64-bit) and `Structure` (interaction and replacement graphs over the population, by default the same), with the Python `Graph` (from networkx, CSR, adjacency dict, scipy) | done | P0 | S | 0.3 | NET-01 | `c0942a8c` |
| NET-10 | Group games (`GroupGame`: payoffs of one group from its action counts), interaction schemes (edges, focal group, centred groups), aggregation operator, games assigned per group (environment layer), fitness evaluator with local invalidation and composition memo; port the games | done | P0 | L | 0.3 | NET-09 | `1daf9c97` |
| NET-11 | Update rules as individual distributions (PC, LP, DB) or events (BD), separate from update schedules (asynchronous, synchronous, partial rate alpha); one kernel shared by sampling and the exact gradient; generic mutation layer; sum-tree BD; max-subtracted weights | done | P0 | M | 0.3 | NET-10 | `bd63b31d` |
| NET-12 | Action hook in the engine: the identity action layer stays on today's code path; the engine reports exactly which individuals' actions changed, and the birth-death weights refresh their fitness neighbourhood; network group games documented as strategy-level; Definition 1.2 rewritten | todo | P1 | S | 0.3 | NET-11 | — |
| NET-13 | Network driver and estimators on the new core, result objects, sweep; replace the 0.2.0 network API and delete the old engine; co-evolution moved to `legacy/` with its SE fixed | todo | P0 | L | 0.3 | NET-11, NET-12, NET-14, NET-18, NET-19, MC-03, PERF-04 | — |
| NET-14 | Time-varying beta and mu for every update rule (replaces TDPC): piecewise constant in generations (or steps); the dynamics holds the time functions, each chain its time and current values; birth-death weights rebuilt when beta changes | todo | P1 | M | 0.3 | NET-11 | — |
| NET-15 | Native-speed user extensions: numba `cfunc` network games and aggregation operators | todo | P2 | M | 0.3 | NET-06 | — |
| NET-16 | Co-evolution (rewiring) on the new engine (`MutableGraph`), replacing the legacy classes | todo | P2 | L | later | NET-13 | — |
| NET-17 | Environment processes on the new engine: game parameters or game assignments that change over time, possibly with feedback from the strategies (theory section + spec tests) | todo | P2 | M | later | NET-13 | — |
| NET-18 | Evaluator policies and specialisations: separate a cacheable regular part of fitness from the part that depends on group sizes and degrees; precomputed tables per group size for static structures; incremental updates for linear games; compile-time specialisations (known built-in game, two actions, regular graph) chosen at construction, each kept only if measured faster, with a generic fallback (design with the maintainer's derivation) | todo | P1 | L | 0.3 | NET-10 | — |
| NET-19 | Graph concept for the engine (`neighbours`, `degree`, `nb_nodes`) so the evaluator and dynamics are templated on the graph type (CSR now; implicit lattices and complete graphs; `MutableGraph` later); A/B of 32-bit node ids (indptr stays 64-bit) and of locality relabelling (BFS / reverse Cuthill-McKee, permutation kept for user labels) | todo | P1 | M | 0.3 | NET-09 | — |
| NET-20 | Group-structured dynamics on networks: clusters that act as groups and compete (in-group and out-group, multilevel selection on structures), as a specialised dynamics; theory first | todo | P3 | L | later | NET-13 | — |
| NET-21 | Evolutionary dynamics with memory across updates or generations (the process over strategies alone is not Markov), as a specialised dynamics with an extended state; theory first | todo | P3 | L | later | NET-13 | — |

## Notes

- **Redesign (2026-11-29, DECISIONS.md)**: the 0.2.0 engine is replaced, not fixed. NET-02 and
  NET-04 are absorbed into NET-10 (k+1 groups are one of the interaction schemes; the per-group
  evaluator replaces the string cache), NET-05 into NET-11 (the exact gradient is computed from the
  same kernel as the sampler, so mutation is included by construction). Order: NET-01 (with
  DOC-12), NET-09 → NET-10 → NET-11/NET-12/NET-14, then NET-13 (needs MC-03 statistics and the
  PERF-04 RNG streams), then NET-06/NET-15. Bugs in the 0.2.0 engine found by the survey: SE of
  `estimate_strategy_distribution` squares batch sums (also in co-evolution); fixation drops
  undecided runs; TDPC schedules unreachable from Python; no gradient includes mutation; LP gradient
  is a stub; `LocalRedistributionGame` counts poorer neighbours as richer; BD/DB `exp(beta f)` without
  max subtraction; node labels unvalidated; seeds drawn inside OpenMP regions; sweep reports only
  strategy 0; the BD gradient comment has T+/T- swapped (the code is right).
- **NET-10 aggregation**: built-in operators (sum, mean, median, max, min) selected at construction
  and dispatched outside the inner loop; user callables allowed (Python ones single-threaded).
  Merge gate: built-ins within 2% of a hard-coded mean at N = 1e4 (regular and BA graphs).
  Defaults: sum for edge (pairwise) games, mean for group games.

- **NET-01**: a node's fitness must match the reference to floating-point
  precision on a fixed configuration, and long-run strategy frequencies must
  agree within MC error.
- **NET-02**: the fitness can no longer be cached on (focal strategy,
  neighbour counts) alone, because the payoff depends on second neighbours.
  The cache key or strategy must change (see NET-04).
- **NET-06**: decide on throughput (updates/s) at N ∈ {10³, 10⁴, 10⁵}, regular
  and scale-free graphs. Also weigh extensibility: a numba engine lets users
  write new network games without compiling C++. Record the outcome in
  `DECISIONS.md`.
- **NET-08**: single-chain asynchronous updates map poorly to GPUs. A GPU only
  pays off when vectorising across replicates or with synchronous update rules.
- **NET-01**: `docs/theory/networks.md`, `docs/theory/moran.md`, `tests/network_reference.py`
  (schemes, aggregation, kernels for pc/bd/db/lp with mutation, `ExactChain`: stationary
  distribution, strategy frequencies, conditional gradient, fixation with uniform placement) and
  `tests/test_network_reference.py` (23 tests: PC on complete graphs lumps exactly to PC 4.1 and its
  stationary distribution; BD and DB fixation on complete graphs equal their closed forms; the
  isothermal theorem on cycle, complete and prism graphs, and the star differs; neutral 1/N).
  Population and structure are separate (user, 2026-11-29): the population is the individuals and
  their strategies; the structure is an interaction graph (groups, fitness) and a replacement graph
  (role models, parents, offspring), by default the same (Ohtsuki, Pacheco & Nowak 2007). The
  reference has a `Structure` class; 2 more tests check the split (25 in all).
  Rules and schedules are separate (user, 2026-11-29; Huberman & Glance 1993, Grilo & Correia 2011):
  a rule gives each updating individual's distribution r_i(s); a schedule (asynchronous, synchronous,
  partial rate alpha) chooses who updates. BD is an event coupling two individuals, so it is
  asynchronous only; DB is an individual rule (synchronous DB is EGTtools' own definition, no graph
  source found). 50 reference tests cover every valid rule-schedule pair.
  Mutation semantics chosen: the updated node takes a uniformly chosen different strategy (BD: the
  replaced node). Isolated nodes allowed (fitness 0; change only by mutation). Engine-specific tests
  come with NET-10..13.
- **NET-09**: `cpp/include/egttools/networks/Graph.hpp` (`CSRGraph`: from_csr/from_edges, validated
  once: well-formed CSR, symmetric, no self-loops or duplicates, indices in range; 64-bit `Node`;
  `Structure`: interaction + replacement `shared_ptr<const CSRGraph>`, replacement defaults to the
  interaction graph, sizes must match). Private binding `numerical_._networks` and Python
  `egttools.numerical._networks` (`Graph.from_adjacency`/`from_networkx` (relabels, keeps `labels`)/
  `from_scipy`, `as_graph`). Tests: 7 Catch2 cases, 17 Python tests (every input format equals the
  reference graphs; every invalid input raises ValueError; IndexError for individuals). No
  CHANGELOG entry until the module is public (NET-13).
- **NET-10 design (approved 2026-11-29)**: `GroupGame` (pure function of one group's action counts;
  `default_scheme`, `default_aggregation`, `strategy_names`, `thread_safe`; Python-subclassable);
  built-ins `MatrixGame` (edges + sum; mean against the other members in larger groups),
  `PublicGoodsGame(r, c)` (Santos, Santos & Pacheco 2008; centred + mean), `CollectiveRiskGame(b, c,
  r, M)` (port of `OneShotCRDNetworkGame`, P_C = P_D - cb). Aggregation: sum/mean/median/max/min or
  custom (C++ function or Python callable, single-threaded). Environment layer (user): a list of
  games and a game index per group (edge or group centre); default one game. `set_group_game` and
  parameter changes invalidate only that group. Payoffs depending on individual identity are out of
  scope (would need member lists; memo off). Evaluator: edges via a k x k table per game; focal and
  centred via incremental group counts and cached group payoffs; lazy per-individual fitness;
  composition memo keyed by (game, composition), on for Python games. Priority (user): efficiency
  and correctness -- the single-game path is chosen at construction and pays nothing for the
  per-group path; the 2% gate (scripts/bench_network_fitness.py, N = 1e4, 4-regular and BA)
  covers operators and both paths. Tests: fitness equals network_reference.node_fitness (extended
  with per-group games) to 1e-12 for every scheme x aggregation x game; incremental equals
  recomputation after random strategy and game changes.
- **NET-10 done on branch `net-10-group-games`**: `networks/GroupGame.hpp` (`GroupGame`,
  `MatrixGame`, `PublicGoodsGame`, `CollectiveRiskGame`), `networks/FitnessEvaluator.hpp`
  (schemes, aggregation, per-group games, lazy caching for group schemes, composition memo,
  `dispatch()` giving a kernel specialised for (scheme, aggregation, per-group) so a chain loop is
  compiled with no per-call dispatch; unchecked fast methods for the engine). Bindings and Python
  `GroupGame` subclassing (smart holder, trampoline). Tests: 63 Python (reference to 1e-12 for every
  scheme x aggregation x game, incremental = fresh, per-group games, Python games, validation), 3
  Catch2 (incremental = fresh under the sanitizers). Performance gate
  (`tests/cpp/bench_network_fitness.cpp`, N = 1e4, 1e7 steps, quiet machine): one-game path within
  noise of hand-coded loops (4-regular: sum/mean/max/min +2% or less, worst run +3.7%; BA: -7% to
  0%); per-group path +8% to +28% on edges (one extra array read per edge; opt-in); median 2-4x a
  mean (sorting). Lessons: caching per individual costs more than recomputing on edges (so edges
  recompute on demand); an indirect call per fitness cost +66% at degree 4, removed by dispatching
  once outside the loop and caching raw arrays in the kernel. Insertion sort for medians of <= 32
  values added; not yet measured on a quiet machine.
- **NET-18** (maintainer, 2026-11-29): before 0.3 closes, revisit fitness caching. Intuition to
  derive: fitness has a regular component that can be cached and a component depending on group
  size and number of connections; on static structures degrees are known in advance. Starting
  points: dense payoff tables indexed by (game, group size, composition) built at construction (few
  distinct degrees even on scale-free graphs), replacing game calls and the hash memo; for games
  linear in the counts (MatrixGame, PublicGoodsGame) fitness = structural term + linear term updated
  by deltas when a neighbour changes; threshold games are piecewise constant in the count (only
  threshold crossings matter). New evaluator policies chosen at construction from game properties
  and static/dynamic structure; same reference tests and 2% gate, benchmarked against NET-10's
  evaluator. Runs before NET-13 so the driver does not fix the caching design.
- **NET-11 on branch `net-11-update-rules`**: `networks/Dynamics.hpp` (header-only): `UpdateRule`
  (pc, lp, db individual rules; bd event rule), `Schedule` (asynchronous, synchronous, partial rate),
  `RuleParameters` (beta, mu, lp_scale), `ChainState`, and `Dynamics` with `individual_rule` (r_i(s)
  incl. mutation), `kernel`, `gradient` and `update`, all built on the same helpers
  (`adopt_probability_`, local DB weights) and run inside `FitnessEvaluator::dispatch`. BD samples
  parents from a sum tree of max-subtracted weights; after a change only individuals within the
  interaction radius (1 edges/focal, 2 centred) are updated, path sums recomputed from the leaves
  (no drift), rebuilt when a fitness rises 600/beta above the reference. Synchronous and partial
  schedules decide from the same configuration, then apply. Private Python harness
  `NetworkDynamics` (kernel, gradient, update, sample_transitions). Tests: 43 Python (kernel and
  gradient equal the reference for every rule x schedule x game, with separate interaction and
  replacement graphs; sampler matches the exact chain row within 4 SE, power check against
  beta = 0.2 where it has the margin; BD at beta = 40 with accumulated payoffs); 1 Catch2 case
  (every rule and schedule for 5000 updates under the sanitizers; BD tree internally consistent).
  Not yet: schedules for beta/mu over time (NET-14), per-run RNG streams (PERF-04), the driver
  (NET-13). Mutation semantics: the updated individual takes a uniform other strategy (BD: the
  replaced individual).
- **Architecture review (maintainer, 2026-12-21)**: the network graph of the engine was reviewed.
  NET-11 gets two changes before it merges: `Dynamics` takes the interaction scheme (the BD update
  radius) from the fitness evaluator instead of a separate argument, which could disagree with it;
  and the linear-proportional scale becomes max(n_i, n_j) D, where n is the number of payoffs
  summed into fitness (interaction degree on edges, degree + 1 for centred groups, 1 for a focal
  group and for every non-additive aggregation), so the rule reduces to Santos, Pacheco & Lenaerts
  2006 for summed edge payoffs and stays a tight bound elsewhere; D defaults to the game's payoff
  range, with 0 included for sums (max(A, 0) - min(A, 0) for a matrix game on edges), and
  `lp_scale` overrides it; a custom aggregation needs an explicit scale. Inputs for later tasks: NET-12 owns the
  strategy-to-action map and reports how far a change reaches (BD weights refreshed over that set);
  NET-14 decides where the current beta and mu live (a beta change rebuilds the BD tree); NET-13
  makes the chain the only writer of strategies and actions, so game or assignment changes
  (NET-17) invalidate the BD tree through it.
- **NET-11 review changes** (2026-12-21): `Dynamics(evaluator, rule, schedule, parameters,
  nb_strategies)` reads the structure, the scheme, the aggregation and the games from the evaluator
  once and keeps no reference to it (strategies stay a separate count: they differ from actions
  after NET-12). Linear-proportional: n_i precomputed per individual on the interaction graph; D
  over every game in the evaluator's list (so it stays valid after `set_group_game`) and every group
  size that occurs, with 0 also included when an individual is in no group (isolated, on edges).
  D is fixed at construction: a `refresh_game` that changes a game's parameters leaves it as it was
  (where time-varying parameters live is NET-14's decision). Payoff range from the virtual
  `GroupGame::payoff_bounds(group_size)`: the default enumerates every composition through
  `group_payoffs` (`domain_error`, then `ValueError` asking for `lp_scale`, above 10^6
  compositions); `MatrixGame`, `PublicGoodsGame` and `CollectiveRiskGame` have closed forms that
  pick the extreme compositions and evaluate them through the same arithmetic as `group_payoffs`,
  so they equal the enumeration exactly (Catch2; matrix games with arbitrary real entries within a
  few ulps, where a mixed composition's mean can round past the pure extreme); Python games may
  override it. Tests: reference `lp_parameters` (brute-force range, independent of the closed
  forms); the published rule on one graph; automatic scale vs the reference for 4 games x 3
  schemes x 5 aggregations x separate/shared graphs; the unclamped ratio stays <= 1 (Catch2, to
  1e-12 for the rounding of the aggregation itself); custom aggregation without a scale raises.
- **NET-18** (widened 2026-12-21): also covers compile-time specialisations of the evaluator where
  the model simplifies (game type known, so no virtual group-payoff call; two actions, so a group
  count is one integer; regular graphs, so one group size). Each specialisation must match the
  reference to 1e-12 and beat the generic path by more than the 2% noise level on the NET-10
  benchmark, or it is not kept; the number of instantiations (compile time, module size) is part of
  the decision. Also (2026-12-21, DECISIONS): split the evaluator into an immutable fitness model
  shared by every chain (structure, games, scheme, aggregation, initial game assignment, and what
  derives from them: group sizes, payoff bounds, linear-proportional counts, NET-18's tables) and
  per-chain state (actions, caches, current game assignment); `Dynamics` is then built from the
  model, and a kernel carries its model so `update` can check in debug builds that it runs on the
  model its `Dynamics` was built from. Until then `Dynamics` is configured from one evaluator, and
  other chains' evaluators are not checked against it.
- **NET-19** (2026-12-21): `CSRGraph` stays the static representation. The engine uses a graph
  concept so `MutableGraph` (NET-16) does not force virtual calls into the hot loop, and implicit
  graphs (lattices, the complete graph for cross-checks with the well-mixed engines) need no index
  arrays. 32-bit node ids halve the index traffic of the edge kernel; kept only if the A/B shows a
  gain (allowed by DECISIONS 2026-11-19 only with a measured reason). Before NET-13, which would
  otherwise fix the concrete graph type.
- **Strategies and action resolution** (maintainer, 2026-12-21, DECISIONS): a strategy is defined
  together with its game, which fixes timing and information; in simultaneous games a strategy
  uses only past behaviour, never others' current actions. Three places where behaviour can be
  resolved: (A) within one interaction (one-shot or repeated play in a group): payoffs depend on the
  group's strategy composition, so a strategy-level group game covers it and the engine needs no
  action layer; (B) across groups (individuals organised in groups that compete) and (C) across
  time (memory of earlier updates; the evolutionary process over strategies is no longer Markov)
  are changes of the evolutionary dynamics; they become specialised dynamics (NET-20, NET-21) and
  stay outside the strategy design. The strategy architecture (interaction protocols
  with typed, stateless strategies) is API-16 (0.4). A generic resolver that lets a strategy react
  to its neighbours' current actions was considered and rejected: it assumes an observation
  protocol the game may not have.
- **NET-12** (scope reduced 2026-12-21): the hook only. Identity compiled as today's path (2% gate
  on the NET-10/11 benchmarks); exact set of changed actions reported to the dynamics; docs state
  that network group games are strategy-level and that B and C are not supported; Definition 1.2's
  example (it presumes observing current actions) rewritten. NET-13's public API accepts a
  strategy-level group game, so API-16's protocols plug in later without breaking it.
- **NET-14** (design approved 2026-12-21): chains share one immutable `Dynamics` and run in
  parallel at different times, so `Dynamics` holds the time functions beta(t), mu(t) and each
  `ChainState` holds its time (elementary steps) and current values, refreshed when a breakpoint
  is crossed; `kernel`, `gradient` and `individual_rule` take the parameters explicitly. Form:
  piecewise constant, breakpoints (t, value) strictly increasing from 0 (the TDPC format;
  Pinheiro, Pacheco & Santos 2021); generations by default (N elementary steps asynchronously, one
  update otherwise), steps optional; Python `beta=1.0` or `beta=[(0, 1.0), (500, 2.0)]`, same for
  `mu`. C++ type `PiecewiseConstant` (avoids a clash with the update `Schedule`), in a shared
  header for the well-mixed MC redesign. A beta change invalidates the birth-death sum tree. Not
  now: piecewise linear, Python callables. `lp_scale` stays constant; its staleness after a
  parameter-changing `refresh_game` belongs to NET-17. Tests: values at t for both units and
  schedules; kernel at t equals the reference with beta(t), mu(t); sampler across a breakpoint vs
  the exact row (`assert_counts_match`); BD tree after a beta change equals a fresh rebuild;
  validation; constant parameters give bit-identical results to before (fixed seed). Theory: a
  short definition (time-inhomogeneous chain; stationary quantities only for constant parameters).
- **NET-20, NET-21** (2026-12-21): might be needed (clusters acting as groups; memory across time,
  which several papers consider); each is a different evolutionary dynamics with its own theory,
  implemented as a specialisation so the general design stays simple.
