# Copyright (c) 2026  Elias Fernandez
#
# This file is part of EGTtools.
#
# EGTtools is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# EGTtools is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with EGTtools.  If not, see <http://www.gnu.org/licenses/>
"""Private: population structures for the new network engine (graphs and structures).

This module becomes public when the network engine replaces the 0.2.0 network classes. A
:class:`Graph` is a simple undirected graph over the individuals 0..N-1 of a population; a
:class:`Structure` holds the interaction graph and the replacement graph (by default the same).
Group games (:class:`GroupGame` and the built-in games) give the payoffs of one group, and
:class:`FitnessEvaluator` computes every individual's fitness on a structure.
"""
from typing import Mapping, Sequence

import numpy as np

from .numerical_._networks import (CollectiveRiskGame, FitnessEvaluator, Graph, GroupGame, InteractionScheme,
                                   MatrixGame, NetworkDynamics, PublicGoodsGame, Structure)

__all__ = ["CollectiveRiskGame", "FitnessEvaluator", "Graph", "GroupGame", "InteractionScheme", "MatrixGame",
           "NetworkDynamics", "PublicGoodsGame", "Structure", "as_graph"]


def _from_adjacency(adjacency: Mapping[int, Sequence[int]]) -> Graph:
    """Build a graph from a mapping ``{individual: neighbours}`` whose keys are exactly 0..N-1.

    Every edge must be listed in both directions.

    Raises
    ------
    ValueError
        If the keys are not 0..N-1, or the adjacency is not that of a simple undirected graph.
    """
    keys = sorted(adjacency)
    if keys != list(range(len(keys))):
        raise ValueError("the individuals must be labelled 0..N-1 without gaps; use Graph.from_networkx "
                         "to relabel a graph with other labels")
    indptr = np.zeros(len(keys) + 1, dtype=np.int64)
    indices = []
    for i in keys:
        neighbours = [int(j) for j in adjacency[i]]
        indptr[i + 1] = indptr[i] + len(neighbours)
        indices.extend(neighbours)
    return Graph.from_csr(indptr, np.asarray(indices, dtype=np.int64))


def _from_networkx(graph) -> Graph:
    """Build a graph from an undirected networkx graph, labelling its nodes 0..N-1 in the order of
    ``graph.nodes``; the original labels are kept in ``labels`` (``labels[i]`` is the node of
    individual ``i``).

    Raises
    ------
    ValueError
        If the graph is directed, a multigraph, or has self-loops.
    """
    if graph.is_directed():
        raise ValueError("the graph must be undirected")
    if graph.is_multigraph():
        raise ValueError("the graph must be simple (not a multigraph)")
    labels = list(graph.nodes)
    index = {node: i for i, node in enumerate(labels)}
    edges = [(index[u], index[v]) for u, v in graph.edges]
    result = Graph.from_edges(len(labels), edges)
    result.labels = labels
    return result


def _from_scipy(matrix) -> Graph:
    """Build a graph from a square scipy sparse (or dense) adjacency matrix: an edge between i and j
    for every non-zero entry. The matrix must be symmetric with a zero diagonal.

    Raises
    ------
    ValueError
        If the matrix is not square, not symmetric, or has a non-zero diagonal.
    """
    from scipy import sparse

    csr = sparse.csr_matrix(matrix)
    if csr.shape[0] != csr.shape[1]:
        raise ValueError(f"the adjacency matrix must be square, got shape {csr.shape}")
    csr.eliminate_zeros()
    return Graph.from_csr(csr.indptr.astype(np.int64), csr.indices.astype(np.int64))


Graph.from_adjacency = staticmethod(_from_adjacency)
Graph.from_networkx = staticmethod(_from_networkx)
Graph.from_scipy = staticmethod(_from_scipy)


def as_graph(value) -> Graph:
    """Return ``value`` as a :class:`Graph`: a Graph is returned unchanged; a networkx graph, a scipy
    sparse matrix or an adjacency mapping is converted.

    Raises
    ------
    TypeError
        If ``value`` is none of these.
    """
    if isinstance(value, Graph):
        return value
    if isinstance(value, Mapping):
        return _from_adjacency(value)
    if hasattr(value, "is_directed") and hasattr(value, "edges"):
        return _from_networkx(value)
    try:
        from scipy import sparse
        if sparse.issparse(value):
            return _from_scipy(value)
    except ImportError:  # pragma: no cover - scipy is a dependency
        pass
    raise TypeError(f"cannot build a Graph from {type(value).__name__}; pass a Graph, a networkx graph, "
                    "a scipy sparse matrix or a mapping {individual: neighbours}")

