"""Update rules and schedules on structured populations (NET-11), against ``network_reference.py``.

The exact one-update kernel and the gradient must equal the reference for every valid rule and
schedule; the sampler must reproduce the exact transition probabilities of the reference's chain
within k standard errors (fixed seeds), and reject those of a wrong beta.
"""
import itertools

import numpy as np
import pytest

import network_reference as ref
from egttools.numerical._networks import (CollectiveRiskGame, Graph, GroupGame, InteractionScheme, MatrixGame,
                                          NetworkDynamics, PublicGoodsGame, Structure)
from stats_helpers import DEFAULT_K, assert_detects, assert_within_k_se

A = np.array([[3.0, 0.0], [5.0, 1.0]])
INTERACTION = ref.random_connected_graph(6, 4, seed=9)
REPLACEMENT = ref.cycle_graph(6)
RULES_AND_SCHEDULES = ([(rule, schedule) for rule in ["pc", "lp", "db"] for schedule in ["asynchronous", "synchronous", 0.5]]
                       + [("bd", "asynchronous")])
GAMES = {  # name: (built-in game, reference game, scheme, aggregation)
    "pd on edges": (lambda: MatrixGame(A), ref.matrix_game(A), "edges", "sum"),
    "pgg on centred groups": (lambda: PublicGoodsGame(3.0, 1.0), ref.public_goods_game(3.0, 1.0), "centred", "mean"),
}


def to_graph(lists):
    return Graph.from_edges(len(lists), [(i, j) for i, row in enumerate(lists) for j in row if i < j])


def structure(separate=True):
    return Structure(to_graph(INTERACTION), to_graph(REPLACEMENT) if separate else None)


def reference_structure(separate=True):
    return ref.Structure(INTERACTION, REPLACEMENT if separate else None)


@pytest.mark.parametrize("rule,schedule", RULES_AND_SCHEDULES)
@pytest.mark.parametrize("game_name", GAMES)
def test_kernel_and_gradient_match_the_reference(rule, schedule, game_name):
    make_game, reference_game, scheme, aggregation = GAMES[game_name]
    rng = np.random.default_rng(10)
    for _ in range(4):
        x = tuple(int(a) for a in rng.integers(2, size=6))
        dynamics = NetworkDynamics(structure(), make_game(), list(x), rule=rule, beta=1.3, mu=0.05,
                                   schedule=schedule, lp_scale=6.0, scheme=scheme, aggregation=aggregation)
        f = ref.all_fitness(reference_structure(), x, reference_game, 2, scheme, aggregation)
        lp = ref.lp_parameters(reference_structure(), reference_game, 2, scheme, aggregation, lp_scale=6.0)
        expected = ref.kernel(rule, reference_structure(), x, f, 2, 1.3, 0.05, lp, schedule=schedule)
        np.testing.assert_allclose(dynamics.kernel(), expected, rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(dynamics.gradient(),
                                   ref.gradient(rule, reference_structure(), x, f, 2, 1.3, 0.05, lp, schedule),
                                   rtol=1e-12, atol=1e-15)


def exact_row(rule, schedule, game_name, x, beta, mu):
    _, reference_game, scheme, aggregation = GAMES[game_name]
    chain = ref.ExactChain(reference_structure(), reference_game, 2, rule, beta, mu, scheme, aggregation,
                           lp_scale=6.0, schedule=schedule)
    return chain.transition[chain.configurations.index(tuple(x))]


@pytest.mark.parametrize("rule,schedule", RULES_AND_SCHEDULES)
@pytest.mark.parametrize("game_name", GAMES)
def test_sampler_matches_the_exact_transition_probabilities(rule, schedule, game_name):
    make_game, _, scheme, aggregation = GAMES[game_name]
    x = [0, 1, 1, 0, 1, 0]
    samples = 100_000
    dynamics = NetworkDynamics(structure(), make_game(), x, rule=rule, beta=1.3, mu=0.05, schedule=schedule,
                               lp_scale=6.0, scheme=scheme, aggregation=aggregation, seed=3610063510)
    frequencies = dynamics.sample_transitions(samples) / samples
    exact = exact_row(rule, schedule, game_name, x, 1.3, 0.05)
    se = np.sqrt(np.maximum(exact * (1 - exact), 1e-300) / samples)
    # Outcomes with probability 0 must never occur; the others within k SE.
    assert np.all(frequencies[exact == 0] == 0)
    mask = exact > 0
    assert_within_k_se(frequencies[mask], exact[mask], se[mask], label=f"{rule}, {schedule}")
    wrong = exact_row(rule, schedule, game_name, x, 0.2, 0.05)
    if np.max(np.abs(wrong - exact)[mask] / se[mask]) >= 2 * DEFAULT_K:  # power, where the rule depends on beta
        assert_detects(frequencies[mask], wrong[mask], se[mask])


def test_birth_death_weights_stay_valid_under_strong_selection():
    """Accumulated payoffs with a large beta: the sum tree must be rebuilt instead of overflowing."""
    dynamics = NetworkDynamics(structure(separate=False), MatrixGame(A * 20), [0, 1, 1, 0, 1, 0], rule="bd",
                               beta=40.0, mu=0.05, seed=1)
    dynamics.update(20_000)
    assert set(dynamics.strategies.tolist()) <= {0, 1}
    frequencies = dynamics.sample_transitions(50_000) / 50_000
    x = dynamics.strategies.tolist()
    chain = ref.ExactChain(reference_structure(False), ref.matrix_game(A * 20), 2, "bd", 40.0, 0.05, "edges", "sum")
    exact = chain.transition[chain.configurations.index(tuple(x))]
    se = np.sqrt(np.maximum(exact * (1 - exact), 1e-300) / 50_000)
    mask = exact > 1e-12
    assert_within_k_se(frequencies[mask], exact[mask], se[mask], label="bd, beta = 40")


def test_set_strategies_and_reproducibility():
    one = NetworkDynamics(structure(), MatrixGame(A), [0] * 6, rule="pc", beta=1.0, mu=0.1, seed=7)
    two = NetworkDynamics(structure(), MatrixGame(A), [0] * 6, rule="pc", beta=1.0, mu=0.1, seed=7)
    one.update(1000)
    two.update(1000)
    np.testing.assert_array_equal(one.strategies, two.strategies)
    one.set_strategies([1, 0, 1, 0, 1, 0])
    np.testing.assert_array_equal(one.strategies, [1, 0, 1, 0, 1, 0])


def test_invalid_rules_and_schedules():
    with pytest.raises(ValueError, match="only defined asynchronously"):
        NetworkDynamics(structure(), MatrixGame(A), [0] * 6, rule="bd", schedule="synchronous")
    with pytest.raises(ValueError, match="unknown update rule"):
        NetworkDynamics(structure(), MatrixGame(A), [0] * 6, rule="moran")
    with pytest.raises(ValueError, match="update rate"):
        NetworkDynamics(structure(), MatrixGame(A), [0] * 6, schedule=1.5)
    with pytest.raises(ValueError, match="mu"):
        NetworkDynamics(structure(), MatrixGame(A), [0] * 6, mu=2.0)


# ---------------------------------------------------------------------------
# N 4.3: the linear-proportional scale
# ---------------------------------------------------------------------------

LP_GAMES = {  # name: (built-in game, reference game, number of actions)
    "matrix 2x2": (lambda: MatrixGame(A), ref.matrix_game(A), 2),
    "matrix 3x3": (lambda: MatrixGame(np.array([[0.0, -1.0, 2.0], [1.5, 0.5, -0.5], [-2.0, 3.0, 1.0]])),
                   ref.matrix_game(np.array([[0.0, -1.0, 2.0], [1.5, 0.5, -0.5], [-2.0, 3.0, 1.0]])), 3),
    "pgg": (lambda: PublicGoodsGame(3.0, 1.0), ref.public_goods_game(3.0, 1.0), 2),
    "crd": (lambda: CollectiveRiskGame(1.0, 0.1, 0.9, 3), ref.collective_risk_game(1.0, 0.1, 0.9, 3), 2),
}


@pytest.mark.parametrize("separate", [True, False])
@pytest.mark.parametrize("aggregation", ["sum", "mean", "median", "max", "min"])
@pytest.mark.parametrize("scheme", ["edges", "focal", "centred"])
@pytest.mark.parametrize("game_name", LP_GAMES)
def test_automatic_lp_scale_matches_the_reference(game_name, scheme, aggregation, separate):
    """n_i from the interaction graph and D from the payoff range (computed by brute force in the
    reference); the kernel then matches with no explicit scale."""
    make_game, reference_game, k = LP_GAMES[game_name]
    x = tuple(i % k for i in range(6))
    dynamics = NetworkDynamics(structure(separate), make_game(), list(x), rule="lp", beta=1.0, mu=0.05,
                               scheme=scheme, aggregation=aggregation)
    counts, d = ref.lp_parameters(reference_structure(separate), reference_game, k, scheme, aggregation)
    np.testing.assert_array_equal(dynamics.lp_counts, counts)
    assert dynamics.lp_scale == pytest.approx(d, rel=1e-12)
    f = ref.all_fitness(reference_structure(separate), x, reference_game, k, scheme, aggregation)
    expected = ref.kernel("lp", reference_structure(separate), x, f, k, 1.0, 0.05, (counts, d))
    np.testing.assert_allclose(dynamics.kernel(), expected, rtol=1e-12, atol=1e-15)


def test_separate_graphs_count_payoffs_on_the_interaction_graph():
    dynamics = NetworkDynamics(structure(), MatrixGame(A), [0] * 6, rule="lp", scheme="edges", aggregation="sum")
    np.testing.assert_array_equal(dynamics.lp_counts, [len(row) for row in INTERACTION])
    assert [len(row) for row in INTERACTION] != [len(row) for row in REPLACEMENT]


def test_published_rule_on_one_graph():
    """Edges, summed payoffs, one graph: Santos, Pacheco & Lenaerts (2006), with D = max(T, R) -
    min(S, P) for the matrix [[R, S], [T, P]]."""
    t, s_ = 1.6, -0.4
    a = np.array([[1.0, s_], [t, 0.0]])
    x = [0, 1, 1, 0, 1, 0]
    dynamics = NetworkDynamics(structure(False), MatrixGame(a), x, rule="lp", mu=0.0)
    assert dynamics.lp_scale == max(t, 1.0) - min(s_, 0.0)
    g = INTERACTION
    f = ref.all_fitness(g, tuple(x), ref.matrix_game(a), 2, "edges", "sum")
    expected = np.zeros((6, 2))
    for i in range(6):
        for j in g[i]:
            if x[j] != x[i] and f[j] > f[i]:
                expected[i, x[j]] += (f[j] - f[i]) / (max(len(g[i]), len(g[j])) * dynamics.lp_scale) / len(g[i]) / 6
    np.testing.assert_allclose(dynamics.kernel(), expected, rtol=1e-12, atol=1e-15)


def test_custom_aggregation_needs_an_explicit_lp_scale():
    with pytest.raises(ValueError, match="explicit lp_scale"):
        NetworkDynamics(structure(), PublicGoodsGame(3.0, 1.0), [0] * 6, rule="lp", aggregation=np.max)
    NetworkDynamics(structure(), PublicGoodsGame(3.0, 1.0), [0] * 6, rule="lp", aggregation=np.max, lp_scale=2.0)
    NetworkDynamics(structure(), PublicGoodsGame(3.0, 1.0), [0] * 6, rule="pc", aggregation=np.max)
    with pytest.raises(ValueError, match="lp_scale"):
        NetworkDynamics(structure(), MatrixGame(A), [0] * 6, rule="lp", lp_scale=0.0)


@pytest.mark.parametrize("game_name", LP_GAMES)
def test_payoff_bounds_match_the_brute_force_range(game_name):
    make_game, reference_game, k = LP_GAMES[game_name]
    game = make_game()
    for n in range(1, 9):
        low, high = ref.payoff_range(reference_game, k, [n])
        assert game.payoff_bounds(n) == pytest.approx((low, high), rel=1e-12, abs=1e-15)


class ThreeActionPublicGoods(GroupGame):
    """A Python game with no payoff_bounds: the default enumerates its compositions."""

    def nb_strategies(self):
        return 3

    def default_scheme(self):
        return InteractionScheme.CENTRED

    def default_aggregation(self):
        return "mean"

    def group_payoffs(self, counts, group_size):
        share = 3.0 * (counts[1] + 2 * counts[2]) / group_size
        return np.array([share, share - 1.0, share - 2.0])


class BoundedPublicGoods(ThreeActionPublicGoods):
    def payoff_bounds(self, group_size):
        return -10.0, 10.0


def test_python_games_bound_their_payoffs():
    game = ThreeActionPublicGoods()
    low, high = ref.payoff_range(lambda c: game.group_payoffs(c, int(c.sum())), 3, [4])
    assert game.payoff_bounds(4) == pytest.approx((low, high))
    dynamics = NetworkDynamics(structure(False), game, [0, 1, 2, 0, 1, 2], rule="lp")
    sizes = ref.group_sizes(reference_structure(False), "centred")
    low, high = ref.payoff_range(lambda c: game.group_payoffs(c, int(c.sum())), 3, sizes)
    assert dynamics.lp_scale == pytest.approx(high - low)
    assert NetworkDynamics(structure(False), BoundedPublicGoods(), [0] * 6, rule="lp").lp_scale == 20.0
