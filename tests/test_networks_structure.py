"""Population structures for the new network engine (``egttools.numerical._networks``, NET-09).

Graphs built from each input format must match the small graphs of ``network_reference.py``, and
every invalid input must raise ValueError (IndexError for an individual out of range).
"""
import numpy as np
import pytest

import network_reference as ref
from egttools.numerical._networks import Graph, Structure, as_graph

nx = pytest.importorskip("networkx")
sparse = pytest.importorskip("scipy.sparse")


def neighbour_lists(graph):
    return [list(graph.neighbours(i)) for i in range(graph.nb_nodes)]


REFERENCE_GRAPHS = {
    "path": ref.path_graph(5), "cycle": ref.cycle_graph(6), "star": ref.star_graph(6),
    "complete": ref.complete_graph(5), "random": ref.random_connected_graph(8, 5, seed=3),
}


@pytest.mark.parametrize("name", REFERENCE_GRAPHS)
def test_every_input_format_gives_the_same_graph(name):
    lists = REFERENCE_GRAPHS[name]
    edges = [(i, j) for i, row in enumerate(lists) for j in row if i < j]
    from_edges = Graph.from_edges(len(lists), edges)
    indptr = np.cumsum([0] + [len(row) for row in lists])
    from_csr = Graph.from_csr(indptr, np.concatenate([row for row in lists]).astype(np.int64))
    from_adjacency = Graph.from_adjacency({i: row for i, row in enumerate(lists)})
    g = nx.Graph()
    g.add_nodes_from(range(len(lists)))
    g.add_edges_from(edges)
    from_networkx = Graph.from_networkx(g)
    from_scipy = Graph.from_scipy(nx.to_scipy_sparse_array(g, nodelist=range(len(lists))))
    for graph in (from_edges, from_csr, from_adjacency, from_networkx, from_scipy):
        assert neighbour_lists(graph) == lists
        assert graph == from_edges
    assert from_edges.nb_edges == len(edges)
    np.testing.assert_array_equal(from_edges.degrees(), [len(row) for row in lists])


def test_from_networkx_relabels_and_keeps_the_labels():
    g = nx.Graph([("a", "b"), ("b", "c")])
    graph = Graph.from_networkx(g)
    assert graph.labels == ["a", "b", "c"]
    assert neighbour_lists(graph) == [[1], [0, 2], [1]]


def test_from_networkx_rejects_directed_graphs_and_multigraphs():
    with pytest.raises(ValueError, match="undirected"):
        Graph.from_networkx(nx.DiGraph([(0, 1)]))
    with pytest.raises(ValueError, match="simple"):
        Graph.from_networkx(nx.MultiGraph([(0, 1), (0, 1)]))
    with pytest.raises(ValueError, match="self-loop"):
        Graph.from_networkx(nx.Graph([(0, 0)]))


@pytest.mark.parametrize("adjacency, message", [
    ({1: [2], 2: [1]}, "labelled 0..N-1"),
    ({0: [1], 1: []}, "no reverse"),
    ({0: [0]}, "self-loop"),
    ({0: [1, 1], 1: [0, 0]}, "duplicate edge"),
    ({0: [2], 1: []}, r"not in \[0, 2\)"),
])
def test_from_adjacency_rejects_invalid_input(adjacency, message):
    with pytest.raises(ValueError, match=message):
        Graph.from_adjacency(adjacency)


def test_from_scipy_rejects_asymmetric_and_non_square_matrices():
    with pytest.raises(ValueError, match="no reverse"):
        Graph.from_scipy(sparse.csr_matrix(np.array([[0, 1], [0, 0]])))
    with pytest.raises(ValueError, match="square"):
        Graph.from_scipy(sparse.csr_matrix(np.ones((2, 3))))
    with pytest.raises(ValueError, match="self-loop"):
        Graph.from_scipy(sparse.csr_matrix(np.eye(2)))


def test_individual_out_of_range_raises_index_error():
    graph = Graph.from_edges(3, [(0, 1)])
    with pytest.raises(IndexError):
        graph.degree(3)
    with pytest.raises(IndexError):
        graph.neighbours(-1)


def test_as_graph_accepts_every_format():
    graph = Graph.from_edges(3, [(0, 1), (1, 2)])
    assert as_graph(graph) is graph
    assert as_graph({0: [1], 1: [0, 2], 2: [1]}) == graph
    assert as_graph(nx.path_graph(3)) == graph
    assert as_graph(sparse.csr_matrix(nx.to_numpy_array(nx.path_graph(3)))) == graph
    with pytest.raises(TypeError):
        as_graph([[1], [0]])


def test_structure_holds_interaction_and_replacement_graphs():
    interaction = Graph.from_edges(4, [(0, 1), (1, 2), (2, 3)])
    one = Structure(interaction)
    assert one.same_graph and one.population_size == 4
    assert one.replacement == interaction
    replacement = Graph.from_edges(4, [(0, 3)])
    two = Structure(interaction, replacement)
    assert not two.same_graph
    assert two.replacement.nb_edges == 1
    with pytest.raises(ValueError, match="same individuals"):
        Structure(interaction, Graph.from_edges(5, []))


def test_structure_keeps_its_graphs_alive():
    structure = Structure(Graph.from_edges(3, [(0, 1)]), Graph.from_edges(3, [(1, 2)]))
    import gc
    gc.collect()
    assert neighbour_lists(structure.interaction) == [[1], [0], []]
    assert neighbour_lists(structure.replacement) == [[], [2], [1]]
