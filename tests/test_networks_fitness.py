"""Fitness in structured populations (NET-10): group games, interaction schemes, aggregation and
games assigned per group, against the transcription in ``network_reference.py``.

Every individual's fitness must match the reference to floating-point precision for every scheme,
aggregation and game; after random changes of actions and of game assignments, the incremental
evaluator must give exactly what a newly built one gives.
"""
import itertools

import numpy as np
import pytest

import network_reference as ref
from egttools.numerical._networks import (CollectiveRiskGame, FitnessEvaluator, Graph, GroupGame,
                                          InteractionScheme, MatrixGame, PublicGoodsGame, Structure)

SCHEMES = ["edges", "focal", "centred"]
AGGREGATIONS = ["sum", "mean", "median", "max", "min"]
A3 = np.random.default_rng(3).uniform(-1, 2, size=(3, 3))

GAMES = {
    "matrix": (lambda: MatrixGame(A3), ref.matrix_game(A3), 3),
    "public goods": (lambda: PublicGoodsGame(3.0, 1.0), ref.public_goods_game(3.0, 1.0), 2),
    "collective risk": (lambda: CollectiveRiskGame(1.0, 0.1, 0.9, 2), ref.collective_risk_game(1.0, 0.1, 0.9, 2), 2),
}


def make_structure(graph_lists, replacement_lists=None):
    def to_graph(lists):
        return Graph.from_edges(len(lists), [(i, j) for i, row in enumerate(lists) for j in row if i < j])
    return Structure(to_graph(graph_lists), None if replacement_lists is None else to_graph(replacement_lists))


GRAPH = ref.random_connected_graph(9, 7, seed=4)
OTHER = ref.cycle_graph(9)


@pytest.mark.parametrize("game_name", GAMES)
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("aggregation", AGGREGATIONS)
def test_fitness_matches_definition_3_2(game_name, scheme, aggregation):
    make_game, reference_game, k = GAMES[game_name]
    structure = make_structure(GRAPH, OTHER)  # the replacement graph must not matter for fitness
    rng = np.random.default_rng(5)
    for _ in range(5):
        actions = tuple(int(a) for a in rng.integers(k, size=9))
        evaluator = FitnessEvaluator(structure, make_game(), list(actions), scheme=scheme, aggregation=aggregation)
        expected = ref.all_fitness(ref.Structure(GRAPH, OTHER), actions, reference_game, k, scheme, aggregation)
        np.testing.assert_allclose(evaluator.all_fitness(), expected, rtol=1e-12, atol=1e-14)


def test_custom_aggregation_in_python():
    structure = make_structure(GRAPH)
    actions = [0, 1, 1, 0, 1, 0, 0, 1, 1]
    evaluator = FitnessEvaluator(structure, PublicGoodsGame(3.0, 1.0), actions,
                                 aggregation=lambda payoffs: float(np.sum(payoffs ** 2)))
    expected = ref.all_fitness(GRAPH, tuple(actions), ref.public_goods_game(3.0, 1.0), 2, "centred",
                               lambda payoffs: float(np.sum(payoffs ** 2)))
    np.testing.assert_allclose(evaluator.all_fitness(), expected, rtol=1e-12)


def test_defaults_come_from_the_game():
    structure = make_structure(GRAPH)
    assert FitnessEvaluator(structure, MatrixGame(A3), [0] * 9).scheme == InteractionScheme.EDGES
    assert FitnessEvaluator(structure, PublicGoodsGame(3.0, 1.0), [0] * 9).scheme == InteractionScheme.CENTRED
    # Matrix games accumulate payoffs over edges by default (Santos & Pacheco 2005).
    actions = (0, 1, 2, 0, 1, 2, 0, 1, 2)
    np.testing.assert_allclose(FitnessEvaluator(structure, MatrixGame(A3), list(actions)).all_fitness(),
                               ref.all_fitness(GRAPH, actions, ref.matrix_game(A3), 3, "edges", "sum"))


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("aggregation", ["sum", "median"])
def test_incremental_updates_equal_a_fresh_evaluation(scheme, aggregation):
    structure = make_structure(GRAPH)
    rng = np.random.default_rng(6)
    actions = [int(a) for a in rng.integers(3, size=9)]
    evaluator = FitnessEvaluator(structure, MatrixGame(A3), actions, scheme=scheme, aggregation=aggregation)
    for step in range(2000):
        i, a = int(rng.integers(9)), int(rng.integers(3))
        evaluator.set_action(i, a)
        actions[i] = a
        if step % 7 == 0:  # read some fitness values between changes (lazy recomputation)
            evaluator.fitness(int(rng.integers(9)))
        if step % 97 == 0:
            fresh = FitnessEvaluator(structure, MatrixGame(A3), actions, scheme=scheme, aggregation=aggregation)
            np.testing.assert_array_equal(evaluator.all_fitness(), fresh.all_fitness())
    np.testing.assert_array_equal(evaluator.actions, actions)


# ---------------------------------------------------------------------------
# Environment layer: games assigned per group
# ---------------------------------------------------------------------------

def reference_per_group(scheme, assignment, games, actions):
    return [ref.node_fitness_per_group(GRAPH, actions, i, lambda key: games[assignment[key]], 2, scheme, "mean")
            for i in range(len(GRAPH))]


def group_keys(evaluator, scheme):
    """Map each evaluator group index to the reference group identifier."""
    if scheme == "edges":
        return {evaluator.edge_index(i, j): (i, j) for i, row in enumerate(GRAPH) for j in row if i < j}
    return {c: c for c in range(len(GRAPH))}


@pytest.mark.parametrize("scheme", SCHEMES)
def test_games_assigned_per_group_match_the_reference(scheme):
    structure = make_structure(GRAPH)
    games = [CollectiveRiskGame(1.0, 0.1, 0.9, 1), CollectiveRiskGame(1.0, 0.1, 0.5, 3)]
    reference_games = [ref.collective_risk_game(1.0, 0.1, 0.9, 1), ref.collective_risk_game(1.0, 0.1, 0.5, 3)]
    rng = np.random.default_rng(7)
    actions = [int(a) for a in rng.integers(2, size=9)]
    probe = FitnessEvaluator(structure, games[0], actions, scheme=scheme)
    nb_groups = probe.nb_groups
    assignment = [int(g) for g in rng.integers(2, size=nb_groups)]
    evaluator = FitnessEvaluator(structure, games, actions, scheme=scheme, aggregation="mean", group_games=assignment)
    keys = group_keys(evaluator, scheme)
    by_key = {keys[g]: assignment[g] for g in range(nb_groups)}
    np.testing.assert_allclose(evaluator.all_fitness(), reference_per_group(scheme, by_key, reference_games, tuple(actions)),
                               rtol=1e-12)
    # Changing game assignments and actions incrementally equals a fresh evaluation.
    for step in range(500):
        if step % 2:
            g, game = int(rng.integers(nb_groups)), int(rng.integers(2))
            evaluator.set_group_game(g, game)
            assignment[g] = game
        else:
            i, a = int(rng.integers(9)), int(rng.integers(2))
            evaluator.set_action(i, a)
            actions[i] = a
    fresh = FitnessEvaluator(structure, games, actions, scheme=scheme, aggregation="mean", group_games=assignment)
    np.testing.assert_array_equal(evaluator.all_fitness(), fresh.all_fitness())
    by_key = {keys[g]: assignment[g] for g in range(nb_groups)}
    np.testing.assert_allclose(evaluator.all_fitness(), reference_per_group(scheme, by_key, reference_games, tuple(actions)),
                               rtol=1e-12)


# ---------------------------------------------------------------------------
# Games written in Python
# ---------------------------------------------------------------------------

class PythonPublicGoods(GroupGame):
    def __init__(self, r, c):
        super().__init__()
        self.r, self.c = r, c

    def nb_strategies(self):
        return 2

    def default_scheme(self):
        return InteractionScheme.CENTRED

    def default_aggregation(self):
        return "mean"

    def group_payoffs(self, counts, group_size):
        share = self.r * self.c * counts[1] / group_size
        return [share, share - self.c]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_python_game_equals_the_built_in_game(scheme):
    structure = make_structure(GRAPH)
    rng = np.random.default_rng(8)
    actions = [int(a) for a in rng.integers(2, size=9)]
    python = FitnessEvaluator(structure, PythonPublicGoods(3.0, 1.0), actions, scheme=scheme)
    built_in = FitnessEvaluator(structure, PublicGoodsGame(3.0, 1.0), actions, scheme=scheme)
    np.testing.assert_allclose(python.all_fitness(), built_in.all_fitness(), rtol=1e-14)


def test_refresh_game_after_a_parameter_change():
    structure = make_structure(GRAPH)
    game = PythonPublicGoods(3.0, 1.0)
    actions = [0, 1, 1, 0, 1, 0, 0, 1, 1]
    evaluator = FitnessEvaluator(structure, game, actions)
    evaluator.all_fitness()
    game.r = 4.5
    evaluator.refresh_game(0)
    expected = FitnessEvaluator(structure, PublicGoodsGame(4.5, 1.0), actions).all_fitness()
    np.testing.assert_allclose(evaluator.all_fitness(), expected, rtol=1e-14)


def test_the_python_game_outlives_its_name():
    structure = make_structure(GRAPH)
    evaluator = FitnessEvaluator(structure, PythonPublicGoods(3.0, 1.0), [1] * 9)
    import gc
    gc.collect()
    np.testing.assert_allclose(evaluator.all_fitness(), 2.0)  # everyone cooperates: r c - c


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def test_invalid_input():
    structure = make_structure(GRAPH)
    pgg = PublicGoodsGame(3.0, 1.0)
    with pytest.raises(ValueError, match="one entry per individual"):
        FitnessEvaluator(structure, pgg, [0, 1])
    with pytest.raises(IndexError):
        FitnessEvaluator(structure, pgg, [0] * 8 + [2])
    with pytest.raises(ValueError, match="group_games"):
        FitnessEvaluator(structure, [pgg, PublicGoodsGame(2.0, 1.0)], [0] * 9)
    with pytest.raises(ValueError, match="same numbers of strategies"):
        FitnessEvaluator(structure, [pgg, MatrixGame(A3)], [0] * 9, group_games=[0] * 9)
    with pytest.raises(IndexError):
        FitnessEvaluator(structure, [pgg], [0] * 9, group_games=[0] * 8 + [1])
    with pytest.raises(ValueError, match="unknown interaction scheme"):
        FitnessEvaluator(structure, pgg, [0] * 9, scheme="ring")
    with pytest.raises(ValueError, match="unknown aggregation"):
        FitnessEvaluator(structure, pgg, [0] * 9, aggregation="mode")
    evaluator = FitnessEvaluator(structure, pgg, [0] * 9)
    with pytest.raises(IndexError):
        evaluator.set_action(9, 0)
    with pytest.raises(IndexError):
        evaluator.set_action(0, 2)
    with pytest.raises(ValueError, match="one game for every group"):
        evaluator.set_group_game(0, 0)
    with pytest.raises(ValueError):
        MatrixGame(np.ones((2, 3)))
    with pytest.raises(ValueError):
        CollectiveRiskGame(1.0, 0.1, 1.5, 2)


def test_isolated_individuals_have_fitness_zero():
    structure = Structure(Graph.from_edges(3, [(0, 1)]))
    for scheme in ["edges"]:
        assert FitnessEvaluator(structure, MatrixGame(A3), [0, 1, 2], scheme=scheme).fitness(2) == 0.0
    # Under the group schemes an isolated individual forms a group of one on its own.
    pgg = FitnessEvaluator(structure, PublicGoodsGame(3.0, 1.0), [0, 1, 1])
    assert pgg.fitness(2) == pytest.approx(3.0 * 1.0 - 1.0)
