"""Self-tests of ``network_reference.py`` against results that do not depend on it.

The network reference is checked where networks reduce to known processes: on a complete graph the
pairwise comparison process is the well-mixed process of ``docs/theory/pairwise_comparison.md``, and
birth-death and death-birth have closed-form fixation probabilities (``docs/theory/moran.md``). For
birth-death with constant fitness the isothermal theorem gives the Moran fixation probability on
every regular graph. The library's network engine is then tested against this reference.
"""
import itertools

import numpy as np
import pytest

import network_reference as ref
from theory_reference import fitness_two_player, fixation_probability, full_transition_matrix
from theory_reference import transition as well_mixed_transition

A = np.array([[3.0, 0.0], [5.0, 1.0]])  # prisoner's dilemma, strategy 0 = C
A3 = np.array([[0.0, -1.0, 2.0], [1.5, 0.5, -0.5], [-2.0, 3.0, 1.0]])


# ---------------------------------------------------------------------------
# N 2: groups and fitness
# ---------------------------------------------------------------------------

def test_groups_of_each_scheme():
    g = ref.path_graph(3)  # 0 - 1 - 2
    assert ref.groups_of_node(g, 0, "edges") == [[0, 1]]
    assert ref.groups_of_node(g, 1, "edges") == [[1, 0], [1, 2]]
    assert ref.groups_of_node(g, 0, "focal") == [[0, 1]]
    # Node 0 belongs to the group centred on itself and to the one centred on its neighbour 1.
    assert ref.groups_of_node(g, 0, "centred") == [[0, 1], [1, 0, 2]]
    assert ref.groups_of_node(g, 1, "centred") == [[1, 0, 2], [0, 1], [2, 1]]


def test_fitness_on_a_path_by_hand():
    """Threshold game: each member of a group with at least 2 cooperators (action 1) earns 1, and a
    cooperator pays 0.2. Path 0 - 1 - 2 with actions (1, 1, 0)."""
    def threshold_game(c):
        success = 1.0 if c[1] >= 2 else 0.0
        return np.array([success, success - 0.2])

    g, x = ref.path_graph(3), (1, 1, 0)
    # Node 2 (defector): groups {1,0,2} (2 cooperators: success) and {2,1} (1 cooperator: failure).
    assert ref.node_fitness(g, x, 2, threshold_game, 2, "centred", "mean") == pytest.approx(0.5)
    assert ref.node_fitness(g, x, 2, threshold_game, 2, "centred", "sum") == pytest.approx(1.0)
    # Node 0 (cooperator): groups {0,1} (success) and {1,0,2} (success): 0.8 each.
    assert ref.node_fitness(g, x, 0, threshold_game, 2, "centred", "mean") == pytest.approx(0.8)
    assert ref.node_fitness(g, x, 0, threshold_game, 2, "centred", "min") == pytest.approx(0.8)
    # Only the focal group of node 2: {2,1} fails.
    assert ref.node_fitness(g, x, 2, threshold_game, 2, "focal", "mean") == pytest.approx(0.0)
    # Node 1 (cooperator) in three groups, all successful except {2,1}: 0.8, 0.8, -0.2.
    assert ref.node_fitness(g, x, 1, threshold_game, 2, "centred", "median") == pytest.approx(0.8)
    assert ref.node_fitness(g, x, 1, threshold_game, 2, "centred", "max") == pytest.approx(0.8)
    assert ref.node_fitness(g, x, 1, threshold_game, 2, "centred", "sum") == pytest.approx(1.4)


def test_edge_sum_is_the_accumulated_payoff():
    """N 2.3 with 'edges' and 'sum' is the accumulated payoff sum_j A[x_i, x_j] (Santos & Pacheco 2005)."""
    g = ref.random_connected_graph(7, 4, seed=1)
    x = (0, 1, 1, 0, 1, 0, 0)
    game = ref.matrix_game(A)
    for i in range(7):
        assert ref.node_fitness(g, x, i, game, 2, "edges", "sum") == pytest.approx(sum(A[x[i], x[j]] for j in g[i]))


# ---------------------------------------------------------------------------
# Complete graphs reduce to the well-mixed process
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mu", [0.0, 0.1])
def test_pc_on_a_complete_graph_is_the_well_mixed_process(mu):
    """Lumping the kernel by strategy gives PC 4.1, with 'edges' + 'mean' fitness equal to PC 2.1."""
    z, k, beta = 6, 3, 1.3
    g = ref.complete_graph(z)
    game = ref.matrix_game(A3)
    for x in itertools.product(range(k), repeat=z):
        f = ref.all_fitness(g, x, game, k, "edges", "mean")
        n = ref.counts(x, k)
        f_wm = fitness_two_player(A3, n)
        for i in range(z):
            assert f[i] == pytest.approx(f_wm[x[i]])
        k_matrix = ref.kernel("pc", g, x, f, k, beta, mu)
        for j, l in itertools.permutations(range(k), 2):
            lumped = sum(k_matrix[i, l] for i in range(z) if x[i] == j)
            assert lumped == pytest.approx(well_mixed_transition(n, j, l, f_wm, beta, mu), abs=1e-15)


def test_pc_stationary_distribution_on_a_complete_graph_lumps_to_the_well_mixed_one():
    z, k, beta, mu = 5, 2, 1.0, 0.05
    chain = ref.ExactChain(ref.complete_graph(z), ref.matrix_game(A), k, "pc", beta, mu, "edges", "mean")
    states, p = full_transition_matrix(lambda n: fitness_two_player(A, n), z, k, beta, mu)
    a = p.T - np.eye(len(states))
    a[-1] = 1.0
    pi_wm = np.linalg.solve(a, np.eye(len(states))[-1])
    pi = chain.stationary()
    for s, n in enumerate(states):
        mask = np.all(chain.count_vectors == n, axis=1)
        assert pi[mask].sum() == pytest.approx(pi_wm[s], abs=1e-12)


@pytest.mark.parametrize("rule", ["pc", "bd"])
def test_fixation_on_a_complete_graph_matches_the_closed_form(rule):
    """F 2.2. For BD with weights exp(beta f) on a complete graph T-/T+ = exp(-beta (f_A - f_B)), so
    the fixation probability equals that of the pairwise comparison process (moran.md, M 3.1)."""
    z, beta = 6, 1.3
    chain = ref.ExactChain(ref.complete_graph(z), ref.matrix_game(A), 2, rule, beta, 0.0, "edges", "mean")
    fit = lambda n: fitness_two_player(A, n)
    for a, b in [(0, 1), (1, 0)]:
        assert chain.fixation_probability(a, b) == pytest.approx(fixation_probability(fit, z, 2, a, b, beta), rel=1e-10)


def test_db_fixation_on_a_complete_graph_matches_the_birth_death_closed_form():
    """M 3.2: death-birth on a complete graph is a birth-death chain with
    T+(i) = (Z-i)/Z * i w_A / (i w_A + (Z-i-1) w_B) and T-(i) = i/Z * (Z-i) w_B / ((i-1) w_A + (Z-i) w_B),
    where w = exp(beta f) and the dying node is excluded from the parents."""
    z, beta = 6, 1.3
    chain = ref.ExactChain(ref.complete_graph(z), ref.matrix_game(A), 2, "db", beta, 0.0, "edges", "mean")
    for a, b in [(0, 1), (1, 0)]:
        ratios = []
        for i in range(1, z):
            n = np.zeros(2, dtype=int)
            n[a], n[b] = i, z - i
            f = fitness_two_player(A, n)
            wa, wb = np.exp(beta * f[a]), np.exp(beta * f[b])
            t_plus = (z - i) / z * i * wa / (i * wa + (z - i - 1) * wb)
            t_minus = i / z * (z - i) * wb / ((i - 1) * wa + (z - i) * wb)
            ratios.append(t_minus / t_plus)
        expected = 1.0 / (1.0 + np.sum(np.cumprod(ratios)))
        assert chain.fixation_probability(a, b) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("graph", [ref.cycle_graph(6), ref.complete_graph(6),
                                   ref.graph_from_edges(6, [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3),
                                                            (0, 3), (1, 4), (2, 5)])])  # 3-regular prism
def test_birth_death_isothermal_theorem(graph):
    """M 3.3 (Lieberman, Hauert & Nowak 2005): with constant fitness, BD on a regular graph has the
    Moran fixation probability (1 - 1/r) / (1 - 1/r^N), r = w_A / w_B."""
    beta = 0.7
    constant = np.array([[1.0, 1.0], [0.4, 0.4]])  # payoff independent of the co-player
    chain = ref.ExactChain(graph, ref.matrix_game(constant), 2, "bd", beta, 0.0, "edges", "sum")
    degree = len(graph[0])
    r = np.exp(beta * degree * (constant[0, 0] - constant[1, 0]))
    n = len(graph)
    assert chain.fixation_probability(0, 1) == pytest.approx((1 - 1 / r) / (1 - 1 / r ** n), rel=1e-10)


def test_birth_death_is_not_isothermal_on_a_star():
    """The star is not regular, so its BD fixation probability differs from the Moran value (it
    amplifies selection; Lieberman, Hauert & Nowak 2005). This shows the test above has power."""
    beta, graph = 0.7, ref.star_graph(6)
    constant = np.array([[1.0, 1.0], [0.4, 0.4]])
    chain = ref.ExactChain(graph, ref.matrix_game(constant), 2, "bd", beta, 0.0, "edges", "mean")
    r = np.exp(beta * (constant[0, 0] - constant[1, 0]))
    moran = (1 - 1 / r) / (1 - 1 / r ** 6)
    assert chain.fixation_probability(0, 1) > moran * 1.05


# ---------------------------------------------------------------------------
# Kernel and chain consistency
# ---------------------------------------------------------------------------

COMBINATIONS = [(rule, schedule) for rule in sorted(ref.INDIVIDUAL_RULES)
                for schedule in ["asynchronous", "synchronous", 0.5]] + [("bd", "asynchronous")]


@pytest.mark.parametrize("rule,schedule", COMBINATIONS)
def test_kernel_is_a_valid_probability(rule, schedule):
    g = ref.random_connected_graph(6, 3, seed=2)
    game = ref.matrix_game(A3)
    for x in [(0, 1, 2, 0, 1, 2), (0, 0, 0, 1, 1, 2), (2,) * 6]:
        f = ref.all_fitness(g, x, game, 3, "edges", "sum")
        lp = ref.lp_parameters(g, game, 3, "edges", "sum", lp_scale=10.0)
        k_matrix = ref.kernel(rule, g, x, f, 3, 1.3, 0.05, lp, schedule=schedule)
        assert np.all(k_matrix >= 0)
        if schedule == "asynchronous":
            assert k_matrix.sum() <= 1 + 1e-12  # at most one change per elementary step
        else:
            assert np.all(k_matrix.sum(axis=1) <= 1 + 1e-12)  # each individual's own distribution


@pytest.mark.parametrize("rule,schedule", COMBINATIONS)
def test_chain_rows_sum_to_one_and_gradient_is_the_expected_change(rule, schedule):
    g = ref.path_graph(5)
    chain = ref.ExactChain(g, ref.matrix_game(A), 2, rule, 1.0, 0.1, "edges", "sum", lp_scale=6.0, schedule=schedule)
    np.testing.assert_allclose(chain.transition.sum(axis=1), 1.0, atol=1e-12)
    expected_change = chain.transition @ chain.count_vectors - chain.count_vectors
    np.testing.assert_allclose(chain.gradients, expected_change, atol=1e-12)


@pytest.mark.parametrize("rule,schedule", COMBINATIONS)
def test_without_mutation_homogeneous_configurations_are_absorbing(rule, schedule):
    chain = ref.ExactChain(ref.cycle_graph(5), ref.matrix_game(A), 2, rule, 1.0, 0.0, "edges", "sum",
                           lp_scale=6.0, schedule=schedule)
    for m, x in enumerate(chain.configurations):
        if len(set(x)) == 1:
            assert chain.transition[m, m] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# N 4.4: the schedule is separate from the rule
# ---------------------------------------------------------------------------

def test_asynchronous_kernel_is_the_individual_rule_over_n():
    g, x = ref.cycle_graph(6), (0, 1, 1, 0, 1, 0)
    f = ref.all_fitness(g, x, ref.matrix_game(A), 2, "edges", "sum")
    lp = ref.lp_parameters(g, ref.matrix_game(A), 2, "edges", "sum", lp_scale=6.0)
    for rule in sorted(ref.INDIVIDUAL_RULES):
        r = ref.individual_rule(rule, g, x, f, 2, 1.0, 0.05, lp)
        np.testing.assert_allclose(ref.kernel(rule, g, x, f, 2, 1.0, 0.05, lp, "asynchronous"), r / 6)
        np.testing.assert_allclose(ref.kernel(rule, g, x, f, 2, 1.0, 0.05, lp, "synchronous"), r)
        np.testing.assert_allclose(ref.kernel(rule, g, x, f, 2, 1.0, 0.05, lp, 0.25), 0.25 * r)


def test_rate_one_is_synchronous():
    g = ref.path_graph(4)
    for rule in sorted(ref.INDIVIDUAL_RULES):
        one = ref.ExactChain(g, ref.matrix_game(A), 2, rule, 1.0, 0.1, lp_scale=6.0, schedule=1.0)
        sync = ref.ExactChain(g, ref.matrix_game(A), 2, rule, 1.0, 0.1, lp_scale=6.0, schedule="synchronous")
        np.testing.assert_allclose(one.transition, sync.transition)


def test_the_schedule_changes_the_dynamics():
    """The same rule gives different long-run behaviour under different schedules (Huberman &
    Glance 1993; Grilo & Correia 2011)."""
    g = ref.path_graph(5)
    distributions = [ref.ExactChain(g, ref.matrix_game(A), 2, "pc", 2.0, 0.05, schedule=schedule).strategy_distribution()
                     for schedule in ["asynchronous", "synchronous"]]
    assert not np.allclose(*distributions, atol=1e-3)


def test_birth_death_is_only_asynchronous():
    g, x = ref.cycle_graph(4), (0, 1, 0, 1)
    f = ref.all_fitness(g, x, ref.matrix_game(A), 2, "edges", "sum")
    for schedule in ["synchronous", 0.5]:
        with pytest.raises(ValueError, match="only defined asynchronously"):
            ref.kernel("bd", g, x, f, 2, 1.0, 0.0, schedule=schedule)


def test_neutral_fixation_is_one_over_n_on_regular_graphs():
    """With beta = 0 every rule is neutral; on a regular graph a single mutant fixes with 1/N."""
    for rule in ["pc", "bd", "db"]:
        chain = ref.ExactChain(ref.cycle_graph(6), ref.matrix_game(A), 2, rule, 0.0, 0.0, "edges", "sum")
        assert chain.fixation_probability(0, 1) == pytest.approx(1 / 6, rel=1e-10)


# ---------------------------------------------------------------------------
# N 2.1: interaction and replacement graphs are separate
# ---------------------------------------------------------------------------

def test_fitness_uses_the_interaction_graph_and_the_kernel_the_replacement_graph():
    star, cycle = ref.star_graph(6), ref.cycle_graph(6)
    x = (0, 1, 1, 0, 1, 0)
    game = ref.matrix_game(A)
    one = ref.Structure(interaction=star, replacement=cycle)
    two = ref.Structure(interaction=star, replacement=star)
    f_one = ref.all_fitness(one, x, game, 2, "edges", "sum")
    np.testing.assert_array_equal(f_one, ref.all_fitness(two, x, game, 2, "edges", "sum"))
    np.testing.assert_array_equal(f_one, ref.all_fitness(star, x, game, 2, "edges", "sum"))
    # Same fitness, different replacement graph: different kernel.
    assert not np.allclose(ref.kernel("pc", one, x, f_one, 2, 1.0, 0.0), ref.kernel("pc", two, x, f_one, 2, 1.0, 0.0))


def test_isothermal_theorem_depends_on_the_replacement_graph_only():
    """With constant fitness (mean aggregation of a payoff that ignores the co-player), BD on a
    regular replacement graph gives the Moran value whatever the interaction graph is."""
    beta = 0.7
    constant = np.array([[1.0, 1.0], [0.4, 0.4]])
    structure = ref.Structure(interaction=ref.star_graph(6), replacement=ref.cycle_graph(6))
    chain = ref.ExactChain(structure, ref.matrix_game(constant), 2, "bd", beta, 0.0, "edges", "mean")
    r = np.exp(beta * (constant[0, 0] - constant[1, 0]))
    assert chain.fixation_probability(0, 1) == pytest.approx((1 - 1 / r) / (1 - 1 / r ** 6), rel=1e-10)


# ---------------------------------------------------------------------------
# N 4.3: the linear-proportional scale
# ---------------------------------------------------------------------------

def test_linear_proportional_on_edges_with_sums_is_the_published_rule():
    """Santos, Pacheco & Lenaerts (2006): p = (f_j - f_i) / (max(k_i, k_j) D) with D = max(T, R) -
    min(S, P) (R = 1, P = 0), written out here independently of lp_parameters."""
    t, s_ = 1.6, -0.4
    a = np.array([[1.0, s_], [t, 0.0]])
    g = ref.random_connected_graph(7, 4, seed=5)
    x = (0, 1, 1, 0, 1, 0, 0)
    f = ref.all_fitness(g, x, ref.matrix_game(a), 2, "edges", "sum")
    counts, d = ref.lp_parameters(g, ref.matrix_game(a), 2, "edges", "sum")
    assert d == pytest.approx(max(t, 1.0) - min(s_, 0.0))
    np.testing.assert_array_equal(counts, [len(row) for row in g])
    expected = np.zeros((7, 2))
    for i in range(7):
        for j in g[i]:
            if x[j] != x[i] and f[j] > f[i]:
                expected[i, x[j]] += (f[j] - f[i]) / (max(len(g[i]), len(g[j])) * d) / len(g[i])
    np.testing.assert_allclose(ref.individual_rule("lp", g, x, f, 2, 1.0, 0.0, (counts, d)), expected, atol=1e-15)


@pytest.mark.parametrize("scheme", ["edges", "focal", "centred"])
def test_linear_proportional_counts_follow_the_groups(scheme):
    g = ref.star_graph(5)
    counts, _ = ref.lp_parameters(g, ref.matrix_game(A), 2, scheme, "sum")
    expected = {"edges": [4, 1, 1, 1, 1], "focal": [1] * 5, "centred": [5, 2, 2, 2, 2]}[scheme]
    np.testing.assert_array_equal(counts, expected)
    np.testing.assert_array_equal(ref.lp_parameters(g, ref.matrix_game(A), 2, scheme, "mean")[0], [1] * 5)


def test_linear_proportional_range_needs_zero_only_for_sums():
    positive = np.array([[2.0, 3.0], [2.5, 2.0]])
    g = ref.cycle_graph(5)
    assert ref.lp_parameters(g, ref.matrix_game(positive), 2, "edges", "sum")[1] == 3.0
    assert ref.lp_parameters(g, ref.matrix_game(positive), 2, "edges", "mean")[1] == 1.0
    # An isolated individual (fitness 0) puts 0 back into the range of a mean.
    isolated = ref.graph_from_edges(4, [(0, 1), (1, 2)])
    assert ref.lp_parameters(isolated, ref.matrix_game(positive), 2, "edges", "mean")[1] == 3.0
    with pytest.raises(ValueError, match="explicit lp_scale"):
        ref.lp_parameters(g, ref.matrix_game(positive), 2, "edges", np.max)
