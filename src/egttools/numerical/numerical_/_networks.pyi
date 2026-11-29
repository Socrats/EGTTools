"""
Private: the new structured-population core (graphs and structures).
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__ = ['Graph', 'Structure']
class Graph:
    """
    
    Simple undirected graph over the individuals 0..N-1 of a population, validated once.
    
    Graphs make up the structure of a population (see :class:`Structure`). Build them with
    :meth:`from_csr`, :meth:`from_edges`, :meth:`from_adjacency`, :meth:`from_networkx` or
    :meth:`from_scipy`.
    """
    __hash__: typing.ClassVar[None] = None
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    @staticmethod
    def from_csr(indptr: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], indices: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> Graph:
        """
        Build a graph from compressed sparse row arrays: the neighbours of ``i`` are
        ``indices[indptr[i]:indptr[i + 1]]``, in any order.
        
        Raises
        ------
        ValueError
            If the arrays are malformed, or the graph has a self-loop, a duplicate edge, an index out of
            range, or an edge without its reverse.
        """
    @staticmethod
    def from_edges(nb_nodes: typing.SupportsInt | typing.SupportsIndex, edges: collections.abc.Sequence[tuple[typing.SupportsInt | typing.SupportsIndex, typing.SupportsInt | typing.SupportsIndex]]) -> Graph:
        """
        Build a graph on ``nb_nodes`` individuals from undirected edges ``(u, v)``, each given once.
        
        Raises
        ------
        ValueError
            If an endpoint is out of range, or an edge is a self-loop or is given twice.
        """
    def __eq__(self, arg0: Graph) -> bool:
        ...
    def __len__(self) -> int:
        ...
    def __repr__(self) -> str:
        ...
    def degree(self, individual: typing.SupportsInt | typing.SupportsIndex) -> int:
        """
        Number of neighbours of an individual.
        
        Raises
        ------
        IndexError
            If ``individual`` is not in ``[0, nb_nodes)``.
        """
    def degrees(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        Degree of every individual.
        """
    def neighbours(self, individual: typing.SupportsInt | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.int64]:
        """
        Sorted array of the neighbours of an individual.
        
        Raises
        ------
        IndexError
            If ``individual`` is not in ``[0, nb_nodes)``.
        """
    @property
    def indices(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        CSR neighbour indices, sorted within each row (a copy).
        """
    @property
    def indptr(self) -> numpy.typing.NDArray[numpy.int64]:
        """
        CSR row pointers (a copy).
        """
    @property
    def max_degree(self) -> int:
        """
        Largest degree.
        """
    @property
    def nb_edges(self) -> int:
        """
        Number of undirected edges.
        """
    @property
    def nb_nodes(self) -> int:
        """
        Number of individuals.
        """
class Structure:
    """
    
    The structure of a population: how its individuals interact.
    
    The interaction graph defines with whom each individual plays; the replacement graph defines whose
    strategy an individual can adopt, or whom an offspring replaces. Both are over the same
    individuals, and by default they are the same graph. A complete graph is a well-mixed population.
    """
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    def __init__(self, interaction: Graph, replacement: Graph = None) -> None:
        """
        Parameters
        ----------
        interaction : Graph
            The interaction graph.
        replacement : Graph, optional
            The replacement graph. Defaults to the interaction graph.
        
        Raises
        ------
        ValueError
            If the two graphs are over different numbers of individuals.
        """
    def __repr__(self) -> str:
        ...
    @property
    def interaction(self) -> Graph:
        """
        The interaction graph.
        """
    @property
    def population_size(self) -> int:
        """
        Number of individuals.
        """
    @property
    def replacement(self) -> Graph:
        """
        The replacement graph.
        """
    @property
    def same_graph(self) -> bool:
        """
        Whether the replacement graph is the interaction graph.
        """
