"""
Private: the new structured-population core (graphs and structures).
"""
from __future__ import annotations
import collections.abc
import numpy
import numpy.typing
import typing
__all__ = ['CollectiveRiskGame', 'FitnessEvaluator', 'Graph', 'GroupGame', 'InteractionScheme', 'MatrixGame', 'NetworkDynamics', 'PublicGoodsGame', 'Structure']
class CollectiveRiskGame(GroupGame):
    """
    
    Collective-risk dilemma (Santos & Pacheco 2011): a group with at least ``min_nb_cooperators``
    cooperators (action 1) succeeds; defectors earn ``endowment`` on success and
    ``endowment * (1 - risk)`` on failure, and cooperators earn the defectors' payoff minus
    ``cost * endowment``. Default: centred groups, averaged.
    """
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    def __init__(self, endowment: typing.SupportsFloat | typing.SupportsIndex, cost: typing.SupportsFloat | typing.SupportsIndex, risk: typing.SupportsFloat | typing.SupportsIndex, min_nb_cooperators: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
class FitnessEvaluator:
    """
    
    Fitness of every individual of a structured population (N 3.2), kept up to date as actions and game
    assignments change.
    """
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    def __init__(self, structure: Structure, games: typing.Any, actions: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], scheme: typing.Any = None, aggregation: typing.Any = None, group_games: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = [], memoize: bool = False) -> None:
        """
        Parameters
        ----------
        structure : Structure
            The population structure (its interaction graph forms the groups).
        games : GroupGame or list of GroupGame
            The game, or the games played in different groups (with ``group_games``).
        actions : list of int
            Action of every individual.
        scheme : str or InteractionScheme, optional
            ``"edges"``, ``"focal"`` or ``"centred"``; default: the first game's.
        aggregation : str or callable, optional
            ``"sum"``, ``"mean"``, ``"median"``, ``"max"``, ``"min"``, or a function of the payoffs of one
            individual (an array); default: the first game's. A Python function runs single-threaded.
        group_games : list of int, optional
            Index of the game of every group (edges under ``"edges"``, group centres otherwise).
        memoize : bool, default False
            Cache group payoffs by composition (always on for games written in Python).
        
        Raises
        ------
        ValueError
            For inconsistent games, several games without ``group_games``, or wrong lengths.
        IndexError
            For an action or game index out of range.
        """
    def all_fitness(self) -> numpy.typing.NDArray[numpy.float64]:
        ...
    def edge_index(self, i: typing.SupportsInt | typing.SupportsIndex, j: typing.SupportsInt | typing.SupportsIndex) -> int:
        ...
    def fitness(self, individual: typing.SupportsInt | typing.SupportsIndex) -> float:
        ...
    def group_game(self, group: typing.SupportsInt | typing.SupportsIndex) -> int:
        ...
    def refresh_game(self, game: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_action(self, individual: typing.SupportsInt | typing.SupportsIndex, action: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def set_group_game(self, group: typing.SupportsInt | typing.SupportsIndex, game: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    @property
    def actions(self) -> numpy.typing.NDArray[numpy.int64]:
        ...
    @property
    def nb_groups(self) -> int:
        ...
    @property
    def per_group_games(self) -> bool:
        ...
    @property
    def population_size(self) -> int:
        ...
    @property
    def scheme(self) -> InteractionScheme:
        ...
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
class GroupGame:
    """
    
    A game played by one group: the payoff of each action from the group's action counts (N 3.1).
    
    Subclass it in Python and implement ``nb_strategies()``, ``default_scheme()`` (an
    :class:`InteractionScheme`), ``default_aggregation()`` (``"sum"``, ``"mean"``, ``"median"``,
    ``"max"`` or ``"min"``) and ``group_payoffs(counts, group_size)``, which returns one payoff per action.
    A Python game runs single-threaded.
    """
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    def __init__(self) -> None:
        ...
    def default_scheme(self) -> InteractionScheme:
        ...
    def group_payoffs(self, counts: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], group_size: typing.SupportsInt | typing.SupportsIndex) -> list[float]:
        """
        Payoff of each action in a group with these counts.
        """
    def nb_actions(self) -> int:
        ...
    def nb_strategies(self) -> int:
        ...
    def payoff_bounds(self, group_size: typing.SupportsInt | typing.SupportsIndex) -> tuple[float, float]:
        """
        ``(min, max)``: the smallest and largest payoff any action present can receive in a group of
        ``group_size`` members. Used for the default scale of the linear-proportional rule. The default
        enumerates every composition of the group through ``group_payoffs`` (a ``ValueError`` when there
        are too many); override it with a closed form for large groups with many actions.
        """
    def strategy_names(self) -> list[str]:
        ...
    def type(self) -> str:
        ...
class InteractionScheme:
    """
    Groups an individual plays in (N 2.2).
    
    Members:
    
      EDGES
    
      FOCAL
    
      CENTRED
    """
    CENTRED: typing.ClassVar[InteractionScheme]  # value = <InteractionScheme.CENTRED: 2>
    EDGES: typing.ClassVar[InteractionScheme]  # value = <InteractionScheme.EDGES: 0>
    FOCAL: typing.ClassVar[InteractionScheme]  # value = <InteractionScheme.FOCAL: 1>
    __members__: typing.ClassVar[dict[str, InteractionScheme]]  # value = {'EDGES': <InteractionScheme.EDGES: 0>, 'FOCAL': <InteractionScheme.FOCAL: 1>, 'CENTRED': <InteractionScheme.CENTRED: 2>}
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    @typing.overload
    def __eq__(self, other: InteractionScheme) -> bool:
        ...
    @typing.overload
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    @typing.overload
    def __ne__(self, other: InteractionScheme) -> bool:
        ...
    @typing.overload
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class MatrixGame(GroupGame):
    """
    
    Pairwise game with payoff matrix ``A`` (``A[a, b]``: payoff of ``a`` against ``b``). On an edge, ``a``
    earns ``A[a, b]``; in a larger group, its mean payoff against the other members. Default: edges,
    summed (accumulated payoff).
    """
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    def __init__(self, payoffs: typing.Annotated[numpy.typing.ArrayLike, numpy.float64, "[m, n]"]) -> None:
        ...
    @property
    def payoffs(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, n]"]:
        ...
class NetworkDynamics:
    """
    
    Private test harness for the update rules (N 4): a structure, its fitness evaluator, an update rule
    under a schedule, and one chain of strategies.
    """
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    def __init__(self, structure: Structure, games: typing.Any, strategies: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex], rule: str = 'pc', beta: typing.SupportsFloat | typing.SupportsIndex = 1.0, mu: typing.SupportsFloat | typing.SupportsIndex = 0.0, schedule: typing.Any = 'asynchronous', lp_scale: typing.SupportsFloat | typing.SupportsIndex | None = None, scheme: typing.Any = None, aggregation: typing.Any = None, group_games: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex] = [], seed: typing.SupportsInt | typing.SupportsIndex = 0) -> None:
        ...
    def gradient(self) -> typing.Annotated[numpy.typing.NDArray[numpy.float64], "[m, 1]"]:
        """
        Expected change of the strategy counts in one update (N 5.1).
        """
    def kernel(self) -> numpy.typing.NDArray[numpy.float64]:
        """
        K[i, s]: probability that individual i switches to s in one update.
        """
    def sample_transitions(self, nb_samples: typing.SupportsInt | typing.SupportsIndex) -> numpy.typing.NDArray[numpy.int64]:
        ...
    def set_strategies(self, strategies: collections.abc.Sequence[typing.SupportsInt | typing.SupportsIndex]) -> None:
        ...
    def update(self, nb_updates: typing.SupportsInt | typing.SupportsIndex = 1) -> None:
        ...
    @property
    def lp_counts(self) -> list[float]:
        """
        Number of payoffs summed into each individual's fitness (linear-proportional).
        """
    @property
    def lp_scale(self) -> float:
        """
        The linear-proportional scale D in use.
        """
    @property
    def strategies(self) -> numpy.typing.NDArray[numpy.int64]:
        ...
class PublicGoodsGame(GroupGame):
    """
    
    Public goods game (Santos, Santos & Pacheco 2008): each cooperator (action 1) pays ``cost``; the
    contributions, multiplied by ``multiplication_factor``, are shared by all members. Default: centred
    groups, averaged.
    """
    @staticmethod
    def _pybind11_conduit_v1_(*args, **kwargs):
        ...
    def __init__(self, multiplication_factor: typing.SupportsFloat | typing.SupportsIndex, cost: typing.SupportsFloat | typing.SupportsIndex) -> None:
        ...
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
