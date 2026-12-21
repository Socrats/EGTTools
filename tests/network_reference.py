"""Engine-neutral reference for evolution in structured populations (``docs/theory/networks.md``).

Direct transcriptions of the definitions on that page (cited as N 2.1, N 4.1, ...), written for
clarity on small populations: the groups of each interaction scheme, individual fitness with an
aggregation operator, the one-step transition kernel of each update rule (with mutation), and the
exact Markov chain over configurations, which gives stationary distributions, fixation
probabilities and conditional gradients without simulation. The library's engine is tested against
these functions; nothing here calls it.

The population (N 1.1) is the individuals 0..N-1 and their strategies; a configuration is a tuple
with one strategy per individual. The structure (N 2.1) is a ``Structure``: an interaction graph and
a replacement graph over the same individuals, each a list of sorted neighbour lists. A game is a
function ``group_payoff(counts) -> payoffs`` giving, for the action counts of one group (all members
included), the payoff of each action.
"""
import itertools
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

Graph = List[List[int]]
Configuration = Tuple[int, ...]


# ---------------------------------------------------------------------------
# N 2.1: structure (graphs over the individuals)
# ---------------------------------------------------------------------------

def graph_from_edges(nb_nodes: int, edges: Sequence[Tuple[int, int]]) -> Graph:
    neighbours = [set() for _ in range(nb_nodes)]
    for u, v in edges:
        neighbours[u].add(v)
        neighbours[v].add(u)
    return [sorted(n) for n in neighbours]


def complete_graph(n: int) -> Graph:
    return graph_from_edges(n, itertools.combinations(range(n), 2))


def cycle_graph(n: int) -> Graph:
    return graph_from_edges(n, [(i, (i + 1) % n) for i in range(n)])


def path_graph(n: int) -> Graph:
    return graph_from_edges(n, [(i, i + 1) for i in range(n - 1)])


def star_graph(n: int) -> Graph:
    return graph_from_edges(n, [(0, i) for i in range(1, n)])


def random_connected_graph(n: int, nb_extra_edges: int, seed: int) -> Graph:
    """A random spanning tree plus extra random edges (connected by construction)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    edges = {tuple(sorted((int(order[i]), int(order[rng.integers(i)])))) for i in range(1, n)}
    candidates = [e for e in itertools.combinations(range(n), 2) if e not in edges]
    for idx in rng.choice(len(candidates), size=min(nb_extra_edges, len(candidates)), replace=False):
        edges.add(candidates[idx])
    return graph_from_edges(n, sorted(edges))


class Structure:
    """N 2.1: the interaction graph (who plays with whom) and the replacement graph (whose strategy
    an individual can adopt, or whom an offspring replaces). By default both are the same graph."""

    def __init__(self, interaction: Graph, replacement: Graph = None):
        self.interaction = interaction
        self.replacement = interaction if replacement is None else replacement
        if len(self.replacement) != len(self.interaction):
            raise ValueError("both graphs must be over the same individuals")

    @property
    def population_size(self) -> int:
        return len(self.interaction)


def as_structure(structure) -> Structure:
    return structure if isinstance(structure, Structure) else Structure(structure)


# ---------------------------------------------------------------------------
# N 2.2 - N 3.2: interactions and fitness (on the interaction graph)
# ---------------------------------------------------------------------------

def groups_of_node(graph: Graph, node: int, scheme: str) -> List[List[int]]:
    """N 2.2: the groups an individual belongs to on the interaction graph (lists of individuals)."""
    if scheme == "edges":
        return [[node, j] for j in graph[node]]
    if scheme == "focal":
        return [[node] + graph[node]]
    if scheme == "centred":
        return [[c] + graph[c] for c in [node] + graph[node]]
    raise ValueError(f"unknown interaction scheme {scheme!r}")


AGGREGATIONS: Dict[str, Callable[[np.ndarray], float]] = {
    "sum": np.sum, "mean": np.mean, "median": np.median, "max": np.max, "min": np.min,
}


def node_fitness(structure, actions: Configuration, node: int, group_payoff, nb_actions: int,
                 scheme: str, aggregation) -> float:
    """N 3.2: aggregate the individual's payoff (N 3.1) over every group it belongs to.

    An individual in no group (isolated under 'edges') has fitness 0.
    """
    graph = as_structure(structure).interaction
    payoffs = []
    for group in groups_of_node(graph, node, scheme):
        counts = np.bincount([actions[m] for m in group], minlength=nb_actions)
        payoffs.append(group_payoff(counts)[actions[node]])
    if not payoffs:
        return 0.0
    operator = AGGREGATIONS[aggregation] if isinstance(aggregation, str) else aggregation
    return float(operator(np.array(payoffs)))


def group_key(group: List[int], scheme: str):
    """The identifier of a group: the edge (as a sorted pair) under 'edges', the centre otherwise."""
    return tuple(sorted(group)) if scheme == "edges" else group[0]


def node_fitness_per_group(structure, actions: Configuration, node: int, game_of_group, nb_actions: int,
                           scheme: str, aggregation) -> float:
    """N 3.2 when groups play different games: ``game_of_group(key)`` gives the game (a group-payoff
    function) of the group with identifier ``key`` (see ``group_key``)."""
    graph = as_structure(structure).interaction
    payoffs = []
    for group in groups_of_node(graph, node, scheme):
        counts = np.bincount([actions[m] for m in group], minlength=nb_actions)
        payoffs.append(game_of_group(group_key(group, scheme))(counts)[actions[node]])
    if not payoffs:
        return 0.0
    operator = AGGREGATIONS[aggregation] if isinstance(aggregation, str) else aggregation
    return float(operator(np.array(payoffs)))


def public_goods_game(r: float, c: float):
    """N 3.1 for the public goods game: a defector earns r c n_C / n, a cooperator that minus c."""
    def group_payoff(counts):
        share = r * c * counts[1] / counts.sum()
        return np.array([share, share - c])
    return group_payoff


def collective_risk_game(b: float, c: float, risk: float, m: int):
    """N 3.1 for the collective-risk dilemma: success with at least m cooperators; defectors earn b
    or b (1 - risk), cooperators that minus c b."""
    def group_payoff(counts):
        defector = b if counts[1] >= m else b * (1 - risk)
        return np.array([defector, defector - c * b])
    return group_payoff


def all_fitness(structure, actions, group_payoff, nb_actions, scheme, aggregation) -> np.ndarray:
    structure = as_structure(structure)
    return np.array([node_fitness(structure, actions, i, group_payoff, nb_actions, scheme, aggregation)
                     for i in range(structure.population_size)])


def matrix_game(a: np.ndarray):
    """A pairwise game for the 'edges' scheme: in a group of two with action counts c, action x
    earns A[x, y] against the other action y."""
    a = np.asarray(a, dtype=float)
    k = a.shape[0]

    def group_payoff(counts):
        out = np.zeros(k)
        for x in range(k):
            if counts[x] == 0:
                continue
            other = counts.copy()
            other[x] -= 1
            out[x] = a[x] @ other / max(other.sum(), 1)
        return out
    return group_payoff


# ---------------------------------------------------------------------------
# N 4: update rules (per individual, on the replacement graph) and update schedules
# ---------------------------------------------------------------------------

def fermi(beta, f_focal, f_model):
    return 1.0 / (1.0 + math.exp(-beta * (f_model - f_focal)))


def _weights(fitness, beta):
    """exp(beta f), max-subtracted (the ratios are what matter)."""
    return np.exp(beta * (fitness - np.max(fitness)))


def group_sizes(structure, scheme: str) -> List[int]:
    """The sizes of the groups that form on the interaction graph (N 2.2)."""
    graph = as_structure(structure).interaction
    if scheme == "edges":
        return [2] if any(graph) else []
    return sorted({len(neighbours) + 1 for neighbours in graph})


def payoff_range(group_payoff, nb_actions: int, sizes: Sequence[int]) -> Tuple[float, float]:
    """Smallest and largest payoff of an action present, over every composition of groups of the
    given sizes (brute force)."""
    low, high = math.inf, -math.inf
    for n in sizes:
        for rest in itertools.product(range(n + 1), repeat=nb_actions - 1):
            if sum(rest) > n:
                continue
            counts = np.array((n - sum(rest),) + rest)
            payoffs = group_payoff(counts)
            for a in range(nb_actions):
                if counts[a] > 0:
                    low, high = min(low, payoffs[a]), max(high, payoffs[a])
    return low, high


def lp_parameters(structure, group_payoff, nb_actions: int, scheme: str, aggregation,
                  lp_scale: Optional[float] = None) -> Tuple[np.ndarray, float]:
    """N 4.3: the number n_i of payoffs summed into each individual's fitness (its number of groups
    under 'sum', 1 otherwise) and the payoff scale D: ``lp_scale`` if given, otherwise the game's
    payoff range over the group sizes that occur, with 0 included for sums (and for individuals in
    no group). A custom aggregation needs ``lp_scale``."""
    structure = as_structure(structure)
    graph = structure.interaction
    if aggregation == "sum":
        counts = np.array([float(len(groups_of_node(graph, i, scheme))) for i in range(len(graph))])
    else:
        counts = np.ones(len(graph))
    if lp_scale is not None:
        return counts, float(lp_scale)
    if not isinstance(aggregation, str):
        raise ValueError("a custom aggregation needs an explicit lp_scale")
    low, high = payoff_range(group_payoff, nb_actions, group_sizes(structure, scheme))
    if aggregation == "sum" or not all(groups_of_node(graph, i, scheme) for i in range(len(graph))) or low > high:
        low, high = min(low, 0.0), max(high, 0.0)
    return counts, (high - low) if high > low else 1.0


INDIVIDUAL_RULES = {"pc", "lp", "db"}   # N 4.1: each individual's own update distribution
EVENT_RULES = {"bd"}                    # M 2.1: one reproduction event at a time (asynchronous only)


def individual_rule(rule: str, structure, x: Configuration, fitness: np.ndarray, nb_strategies: int,
                    beta: float, mu: float, lp: Optional[Tuple[np.ndarray, float]] = None) -> np.ndarray:
    """N 4.1 - N 4.3, M 2.2, N 4.5: R[i, s] = probability that individual i, when it updates, adopts
    s != x_i. Role models and parents come from the replacement graph; with probability mu the
    individual instead takes a uniformly chosen different strategy. R[i, x_i] is left 0 (staying).
    ``lp`` = (n, D) from ``lp_parameters``, needed by the linear-proportional rule."""
    graph = as_structure(structure).replacement
    if rule == "lp" and lp is None:
        raise ValueError("the linear-proportional rule needs lp = lp_parameters(...)")
    n, k = len(graph), nb_strategies
    out = np.zeros((n, k))
    w = _weights(fitness, beta) if rule == "db" else None
    for i in range(n):
        if graph[i]:
            if rule == "pc":
                for j in graph[i]:
                    if x[j] != x[i]:
                        out[i, x[j]] += (1 - mu) / len(graph[i]) * fermi(beta, fitness[i], fitness[j])
            elif rule == "lp":
                for j in graph[i]:
                    if x[j] != x[i] and fitness[j] > fitness[i]:
                        scale = max(lp[0][i], lp[0][j]) * lp[1]
                        out[i, x[j]] += (1 - mu) / len(graph[i]) * min(1.0, (fitness[j] - fitness[i]) / scale)
            elif rule == "db":
                local = sum(w[j] for j in graph[i])
                for j in graph[i]:
                    if x[j] != x[i]:
                        out[i, x[j]] += (1 - mu) * w[j] / local
            else:
                raise ValueError(f"{rule!r} is not an individual update rule")
        for s in range(k):
            if s != x[i]:
                out[i, s] += mu / (k - 1)
    return out


def birth_death_kernel(structure, x, fitness, nb_strategies, beta, mu) -> np.ndarray:
    """M 2.1: K[i, s] = probability that, in one elementary step, individual i is replaced by an
    offspring with strategy s != x_i (the offspring mutates with probability mu)."""
    graph = as_structure(structure).replacement
    n, k = len(graph), nb_strategies
    out = np.zeros((n, k))
    w = _weights(fitness, beta)
    total = w.sum()
    for j in range(n):
        for i in graph[j]:
            p_replace = w[j] / total / len(graph[j])
            if x[j] != x[i]:
                out[i, x[j]] += (1 - mu) * p_replace
            for s in range(k):
                if s != x[i]:
                    out[i, s] += mu * p_replace / (k - 1)
    return out


def update_rate(schedule) -> float:
    """N 4.4: 'asynchronous' (one individual per elementary step), 'synchronous' (everyone at once,
    rate 1) or a rate alpha in (0, 1] (each individual updates independently with probability alpha)."""
    if schedule == "synchronous":
        return 1.0
    if isinstance(schedule, (int, float)) and not isinstance(schedule, bool) and 0 < schedule <= 1:
        return float(schedule)
    raise ValueError(f"unknown update schedule {schedule!r}")


def kernel(rule: str, structure, x: Configuration, fitness: np.ndarray, nb_strategies: int,
           beta: float, mu: float, lp=None, schedule="asynchronous") -> np.ndarray:
    """K[i, s] for one update. Asynchronous: the probability that the single change of an elementary
    step is individual i switching to s (individual chosen uniformly: R[i, s] / N; BD: its event
    kernel). Otherwise: individual i's own switching probability, alpha R[i, s], independent across
    individuals."""
    if rule in EVENT_RULES:
        if schedule != "asynchronous":
            raise ValueError(f"{rule!r} is a reproduction event and is only defined asynchronously")
        return birth_death_kernel(structure, x, fitness, nb_strategies, beta, mu)
    r = individual_rule(rule, structure, x, fitness, nb_strategies, beta, mu, lp)
    if schedule == "asynchronous":
        return r / len(x)
    return update_rate(schedule) * r


def counts(x: Configuration, nb_strategies: int) -> np.ndarray:
    return np.bincount(np.asarray(x), minlength=nb_strategies)


def gradient(rule, structure, x, fitness, nb_strategies, beta, mu, lp=None,
             schedule="asynchronous") -> np.ndarray:
    """N 5.1: expected change of the strategy counts in one update (an elementary step when
    asynchronous, one update of the population otherwise)."""
    k_matrix = kernel(rule, structure, x, fitness, nb_strategies, beta, mu, lp, schedule)
    g = np.zeros(nb_strategies)
    for i in range(len(x)):
        for s in range(nb_strategies):
            if s != x[i]:
                g[s] += k_matrix[i, s]
                g[x[i]] -= k_matrix[i, s]
    return g


# ---------------------------------------------------------------------------
# N 6: the exact chain over configurations
# ---------------------------------------------------------------------------

class ExactChain:
    """N 6.1: the Markov chain over the k^N configurations, built from the kernel.

    ``structure`` is a ``Structure`` or a single graph (used for interaction and replacement).
    ``lp_scale``: D of the linear-proportional rule; default the game's payoff range (N 4.3)."""

    def __init__(self, structure, group_payoff, nb_strategies: int, rule: str, beta: float, mu: float,
                 scheme: str = "edges", aggregation="sum", lp_scale: Optional[float] = None,
                 schedule="asynchronous"):
        structure = as_structure(structure)
        lp = lp_parameters(structure, group_payoff, nb_strategies, scheme, aggregation, lp_scale) if rule == "lp" else None
        self.lp = lp
        self.structure, self.k, self.rule = structure, nb_strategies, rule
        size_n = structure.population_size
        self.configurations = list(itertools.product(range(nb_strategies), repeat=size_n))
        index = {c: m for m, c in enumerate(self.configurations)}
        size = len(self.configurations)
        self.transition = np.zeros((size, size))
        self.fitness = []
        for m, x in enumerate(self.configurations):
            f = all_fitness(structure, x, group_payoff, nb_strategies, scheme, aggregation)
            self.fitness.append(f)
            k_matrix = kernel(rule, structure, x, f, nb_strategies, beta, mu, lp, schedule)
            if schedule != "asynchronous":
                per_node = []
                for i in range(size_n):
                    row = k_matrix[i].copy()
                    row[x[i]] = 1.0 - row.sum()
                    per_node.append(row)
                for y in self.configurations:
                    self.transition[m, index[y]] = np.prod([per_node[i][y[i]] for i in range(size_n)])
            else:
                for i, s in zip(*np.nonzero(k_matrix)):
                    y = list(x)
                    y[i] = s
                    self.transition[m, index[tuple(y)]] += k_matrix[i, s]
                self.transition[m, m] = 1.0 - self.transition[m].sum() + self.transition[m, m]
        self.gradients = np.array([gradient(rule, structure, x, self.fitness[m], nb_strategies, beta, mu, lp,
                                            schedule)
                                   for m, x in enumerate(self.configurations)])
        self.count_vectors = np.array([counts(x, nb_strategies) for x in self.configurations])

    def stationary(self) -> np.ndarray:
        """N 6.2: pi P = pi (unique for mu > 0)."""
        size = len(self.configurations)
        a = self.transition.T - np.eye(size)
        a[-1] = 1.0
        b = np.zeros(size)
        b[-1] = 1.0
        return np.linalg.solve(a, b)

    def strategy_distribution(self) -> np.ndarray:
        """N 6.2: long-run mean frequency of each strategy."""
        return self.stationary() @ self.count_vectors / self.structure.population_size

    def conditional_gradient(self) -> Dict[Tuple[int, ...], np.ndarray]:
        """N 5.2: stationary average of the gradient over the configurations with each count vector."""
        pi = self.stationary()
        out = {}
        for n_vec in {tuple(c) for c in self.count_vectors}:
            mask = np.all(self.count_vectors == n_vec, axis=1)
            out[n_vec] = pi[mask] @ self.gradients[mask] / pi[mask].sum()
        return out

    def fixation_probability(self, invader: int, resident: int) -> float:
        """N 6.3 (mu = 0): probability that, when one individual chosen uniformly among residents
        switches to the invader's strategy, the invader takes over."""
        size = len(self.configurations)
        homogeneous = [m for m, x in enumerate(self.configurations) if len(set(x)) == 1]
        transient = [m for m in range(size) if m not in homogeneous]
        q = self.transition[np.ix_(transient, transient)]
        r = self.transition[np.ix_(transient, homogeneous)]
        absorption = np.linalg.solve(np.eye(len(transient)) - q, r)
        target = homogeneous.index(next(m for m in homogeneous if self.configurations[m][0] == invader))
        rows = {self.configurations[m]: t for t, m in enumerate(transient)}
        total = 0.0
        size_n = self.structure.population_size
        for individual in range(size_n):
            start = [resident] * size_n
            start[individual] = invader
            total += absorption[rows[tuple(start)], target]
        return total / size_n
