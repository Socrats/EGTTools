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
| NET-10 | Network game interface v2: interaction schemes (edges, focal group, k+1 centred groups), aggregation operator, fitness evaluator with local invalidation and composition memo; port the games | todo | P0 | L | 0.3 | NET-09 | — |
| NET-11 | Update rules as individual distributions (PC, LP, DB) or events (BD), separate from update schedules (asynchronous, synchronous, partial rate alpha); one kernel shared by sampling and the exact gradient; generic mutation layer; sum-tree BD; max-subtracted weights | todo | P0 | M | 0.3 | NET-10 | — |
| NET-12 | Two-phase action resolution (identity, local, global) for strategies whose action depends on the network | todo | P1 | M | 0.3 | NET-10 | — |
| NET-13 | Network driver and estimators on the new core, result objects, sweep; replace the 0.2.0 network API and delete the old engine; co-evolution moved to `legacy/` with its SE fixed | todo | P0 | L | 0.3 | NET-11, NET-12, NET-14, MC-03, PERF-04 | — |
| NET-14 | Schedules for beta and mu (in generations or steps) for every update rule; replaces TDPC | todo | P1 | S | 0.3 | NET-11 | — |
| NET-15 | Native-speed user extensions: numba `cfunc` network games and aggregation operators | todo | P2 | M | 0.3 | NET-06 | — |
| NET-16 | Co-evolution (rewiring) on the new engine (`MutableGraph`), replacing the legacy classes | todo | P2 | L | later | NET-13 | — |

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
