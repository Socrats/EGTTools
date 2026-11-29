"""Engine-neutral reference for evolutionary dynamics on networks (``docs/theory/networks.md``).

Direct transcriptions of the definitions on the networks page (cited as N 2.1, N 3.2, ...), written
for clarity on small graphs: the groups of each interaction scheme, node fitness with an
aggregation operator, the one-step transition kernel of each update rule (with mutation), and the
exact Markov chain over configurations, which gives stationary distributions, fixation
probabilities and conditional gradients without simulation. The library's network engine is tested
against these functions; nothing here calls it.

Conventions: a graph is a list of sorted neighbour lists over nodes 0..N-1; a configuration is a
tuple of strategies (one per node); a game is a function ``group_payoff(counts) -> payoffs`` that
returns, for the action counts of one group (focal included), the payoff of each action.
"""
import itertools
import math
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

Graph = List[List[int]]
Configuration = Tuple[int, ...]


# ---------------------------------------------------------------------------
# Graphs (small test topologies)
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


# ---------------------------------------------------------------------------
# N 2: interactions and fitness
# ---------------------------------------------------------------------------

def groups_of_node(graph: Graph, node: int, scheme: str) -> List[List[int]]:
    """N 2.1: the groups a node belongs to (each group is a list of nodes)."""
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


def node_fitness(graph: Graph, actions: Configuration, node: int, group_payoff, nb_actions: int,
                 scheme: str, aggregation) -> float:
    """N 2.3: aggregate the node's payoff over every group it belongs to (N 2.2).

    A node without groups (an isolated node under 'edges') has fitness 0.
    """
    payoffs = []
    for group in groups_of_node(graph, node, scheme):
        counts = np.bincount([actions[m] for m in group], minlength=nb_actions)
        payoffs.append(group_payoff(counts)[actions[node]])
    if not payoffs:
        return 0.0
    operator = AGGREGATIONS[aggregation] if isinstance(aggregation, str) else aggregation
    return float(operator(np.array(payoffs)))


def all_fitness(graph, actions, group_payoff, nb_actions, scheme, aggregation) -> np.ndarray:
    return np.array([node_fitness(graph, actions, i, group_payoff, nb_actions, scheme, aggregation)
                     for i in range(len(graph))])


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
# N 3: update rules; kernel[i][s] = P(node i switches to strategy s) in one step
# ---------------------------------------------------------------------------

def fermi(beta, f_focal, f_model):
    return 1.0 / (1.0 + math.exp(-beta * (f_model - f_focal)))


def _weights(fitness, beta):
    """exp(beta f), max-subtracted (the ratios are what matter)."""
    return np.exp(beta * (fitness - np.max(fitness)))


def kernel(rule: str, graph: Graph, x: Configuration, fitness: np.ndarray, nb_strategies: int,
           beta: float, mu: float, lp_scale: float = 1.0) -> np.ndarray:
    """N 3.1 - N 3.4: matrix K[i, s] = P(node i switches from x_i to s != x_i) in one update.

    For the asynchronous rules (pc, bd, db) at most one node changes per elementary step, so K
    lists the probability of each possible single change. For the synchronous rule (lp) every node
    updates at once and K[i] is node i's own distribution, independent across nodes.
    Mutation (N 3.5): the node that is updated mutates with probability mu to a uniformly chosen
    different strategy.
    """
    n, k = len(graph), nb_strategies
    out = np.zeros((n, k))
    if rule == "pc":
        for i in range(n):
            if graph[i]:
                for j in graph[i]:
                    if x[j] != x[i]:
                        out[i, x[j]] += (1 - mu) / n / len(graph[i]) * fermi(beta, fitness[i], fitness[j])
            for s in range(k):
                if s != x[i]:
                    out[i, s] += mu / n / (k - 1)
    elif rule == "bd":
        w = _weights(fitness, beta)
        total = w.sum()
        for j in range(n):  # j reproduces, replaces a uniformly chosen neighbour i
            for i in graph[j]:
                p_replace = w[j] / total / len(graph[j])
                if x[j] != x[i]:
                    out[i, x[j]] += (1 - mu) * p_replace
                for s in range(k):
                    if s != x[i]:
                        out[i, s] += mu * p_replace / (k - 1)
    elif rule == "db":
        w = _weights(fitness, beta)
        for i in range(n):  # i dies; a neighbour reproduces with probability proportional to its weight
            if not graph[i]:
                continue
            local = sum(w[j] for j in graph[i])
            for j in graph[i]:
                if x[j] != x[i]:
                    out[i, x[j]] += (1 - mu) / n * w[j] / local
            for s in range(k):
                if s != x[i]:
                    out[i, s] += mu / n / (k - 1)
    elif rule == "lp":
        for i in range(n):  # every node updates at once
            if graph[i]:
                for j in graph[i]:
                    if x[j] != x[i] and fitness[j] > fitness[i]:
                        scale = max(len(graph[i]), len(graph[j])) * lp_scale
                        out[i, x[j]] += (1 - mu) / len(graph[i]) * min(1.0, (fitness[j] - fitness[i]) / scale)
            for s in range(k):
                if s != x[i]:
                    out[i, s] += mu / (k - 1)
    else:
        raise ValueError(f"unknown update rule {rule!r}")
    return out


SYNCHRONOUS = {"lp"}


def counts(x: Configuration, nb_strategies: int) -> np.ndarray:
    return np.bincount(np.asarray(x), minlength=nb_strategies)


def gradient(rule, graph, x, fitness, nb_strategies, beta, mu, lp_scale=1.0) -> np.ndarray:
    """N 4.1: expected change of the strategy counts in one update (an elementary step for the
    asynchronous rules, a whole synchronous update for lp)."""
    k_matrix = kernel(rule, graph, x, fitness, nb_strategies, beta, mu, lp_scale)
    g = np.zeros(nb_strategies)
    for i in range(len(graph)):
        for s in range(nb_strategies):
            if s != x[i]:
                g[s] += k_matrix[i, s]
                g[x[i]] -= k_matrix[i, s]
    return g


# ---------------------------------------------------------------------------
# N 5: the exact chain over configurations
# ---------------------------------------------------------------------------

class ExactChain:
    """N 5.1: the Markov chain over the k^N configurations, built from the kernel."""

    def __init__(self, graph: Graph, group_payoff, nb_strategies: int, rule: str, beta: float, mu: float,
                 scheme: str = "edges", aggregation="sum", lp_scale: float = 1.0):
        self.graph, self.k, self.rule = graph, nb_strategies, rule
        self.configurations = list(itertools.product(range(nb_strategies), repeat=len(graph)))
        index = {c: m for m, c in enumerate(self.configurations)}
        size = len(self.configurations)
        self.transition = np.zeros((size, size))
        self.fitness = []
        for m, x in enumerate(self.configurations):
            f = all_fitness(graph, x, group_payoff, nb_strategies, scheme, aggregation)
            self.fitness.append(f)
            k_matrix = kernel(rule, graph, x, f, nb_strategies, beta, mu, lp_scale)
            if rule in SYNCHRONOUS:
                per_node = []
                for i in range(len(graph)):
                    row = k_matrix[i].copy()
                    row[x[i]] = 1.0 - row.sum()
                    per_node.append(row)
                for y in self.configurations:
                    self.transition[m, index[y]] = np.prod([per_node[i][y[i]] for i in range(len(graph))])
            else:
                for i, s in zip(*np.nonzero(k_matrix)):
                    y = list(x)
                    y[i] = s
                    self.transition[m, index[tuple(y)]] += k_matrix[i, s]
                self.transition[m, m] = 1.0 - self.transition[m].sum() + self.transition[m, m]
        self.gradients = np.array([gradient(rule, graph, x, self.fitness[m], nb_strategies, beta, mu, lp_scale)
                                   for m, x in enumerate(self.configurations)])
        self.count_vectors = np.array([counts(x, nb_strategies) for x in self.configurations])

    def stationary(self) -> np.ndarray:
        """N 5.2: pi P = pi (unique for mu > 0)."""
        size = len(self.configurations)
        a = self.transition.T - np.eye(size)
        a[-1] = 1.0
        b = np.zeros(size)
        b[-1] = 1.0
        return np.linalg.solve(a, b)

    def strategy_distribution(self) -> np.ndarray:
        """N 5.2: long-run mean frequency of each strategy."""
        return self.stationary() @ self.count_vectors / len(self.graph)

    def conditional_gradient(self) -> Dict[Tuple[int, ...], np.ndarray]:
        """N 4.2: stationary average of the gradient over the configurations with each count vector."""
        pi = self.stationary()
        out = {}
        for n_vec in {tuple(c) for c in self.count_vectors}:
            mask = np.all(self.count_vectors == n_vec, axis=1)
            out[n_vec] = pi[mask] @ self.gradients[mask] / pi[mask].sum()
        return out

    def fixation_probability(self, invader: int, resident: int) -> float:
        """N 5.3 (mu = 0): probability that one invader, on a node chosen uniformly at random in a
        population of residents, takes over."""
        size = len(self.configurations)
        homogeneous = [m for m, x in enumerate(self.configurations) if len(set(x)) == 1]
        transient = [m for m in range(size) if m not in homogeneous]
        q = self.transition[np.ix_(transient, transient)]
        r = self.transition[np.ix_(transient, homogeneous)]
        absorption = np.linalg.solve(np.eye(len(transient)) - q, r)
        target = homogeneous.index(next(m for m in homogeneous if self.configurations[m][0] == invader))
        rows = {self.configurations[m]: t for t, m in enumerate(transient)}
        total = 0.0
        for node in range(len(self.graph)):
            start = [resident] * len(self.graph)
            start[node] = invader
            total += absorption[rows[tuple(start)], target]
        return total / len(self.graph)
