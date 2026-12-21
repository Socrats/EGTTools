/** Copyright (c) 2026  Elias Fernandez
 *
 * This file is part of EGTtools.
 *
 * EGTtools is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * EGTtools is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with EGTtools.  If not, see <http://www.gnu.org/licenses/>
 */
// Bindings of the new structured-population core (egttools::networks). The submodule is private
// (`_networks`) until the network engine replaces the 0.2.0 classes (NET-13).
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <pybind11/eigen.h>
#include <pybind11/functional.h>

#include <egttools/networks/FitnessEvaluator.hpp>
#include <egttools/networks/Graph.hpp>
#include <egttools/networks/GroupGame.hpp>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using egttools::networks::Aggregation;
using egttools::networks::AggregationKind;
using egttools::networks::CollectiveRiskGame;
using egttools::networks::CSRGraph;
using egttools::networks::FitnessEvaluator;
using egttools::networks::GroupGame;
using egttools::networks::InteractionScheme;
using egttools::networks::MatrixGame;
using egttools::networks::Node;
using egttools::networks::PublicGoodsGame;
using egttools::networks::Structure;

namespace {
    py::array_t<int64_t> to_array(const std::vector<int64_t> &values) {
        py::array_t<int64_t> out(static_cast<py::ssize_t>(values.size()));
        std::copy(values.begin(), values.end(), out.mutable_data());
        return out;
    }

    // Python subclasses of GroupGame implement group_payoffs(counts, group_size) -> payoffs.
    class PyGroupGame : public GroupGame, public py::trampoline_self_life_support {
    public:
        using GroupGame::GroupGame;
        [[nodiscard]] int64_t nb_strategies() const override {
            PYBIND11_OVERRIDE_PURE(int64_t, GroupGame, nb_strategies, );
        }
        [[nodiscard]] int64_t nb_actions() const override { PYBIND11_OVERRIDE(int64_t, GroupGame, nb_actions, ); }
        [[nodiscard]] InteractionScheme default_scheme() const override {
            PYBIND11_OVERRIDE_PURE(InteractionScheme, GroupGame, default_scheme, );
        }
        [[nodiscard]] Aggregation default_aggregation() const override {
            py::gil_scoped_acquire gil;
            const py::function override = py::get_override(static_cast<const GroupGame *>(this), "default_aggregation");
            if (!override) py::pybind11_fail("GroupGame subclasses must implement default_aggregation()");
            const auto name = override().cast<std::string>();
            return parse_aggregation_name(name);
        }
        void group_payoffs(const int64_t *counts, const int64_t group_size, double *out) const override {
            py::gil_scoped_acquire gil;
            const py::function override = py::get_override(static_cast<const GroupGame *>(this), "group_payoffs");
            if (!override) py::pybind11_fail("GroupGame subclasses must implement group_payoffs(counts, group_size)");
            const auto k = nb_actions();
            py::array_t<int64_t> counts_array(static_cast<py::ssize_t>(k));
            std::copy(counts, counts + k, counts_array.mutable_data());
            const auto result = py::array_t<double, py::array::c_style | py::array::forcecast>(
                    override(counts_array, group_size));
            if (result.size() != k)
                throw std::invalid_argument("group_payoffs must return one payoff per action (" + std::to_string(k) + ")");
            std::copy(result.data(), result.data() + k, out);
        }
        [[nodiscard]] std::vector<std::string> strategy_names() const override {
            PYBIND11_OVERRIDE(std::vector<std::string>, GroupGame, strategy_names, );
        }
        [[nodiscard]] bool thread_safe() const override { return false; }
        [[nodiscard]] std::string type() const override { PYBIND11_OVERRIDE(std::string, GroupGame, type, ); }

        static Aggregation parse_aggregation_name(const std::string &name);
    };

    Aggregation PyGroupGame::parse_aggregation_name(const std::string &name) {
        if (name == "sum") return Aggregation::of(AggregationKind::Sum);
        if (name == "mean") return Aggregation::of(AggregationKind::Mean);
        if (name == "median") return Aggregation::of(AggregationKind::Median);
        if (name == "max") return Aggregation::of(AggregationKind::Max);
        if (name == "min") return Aggregation::of(AggregationKind::Min);
        throw std::invalid_argument("unknown aggregation '" + name + "'; use sum, mean, median, max, min or a function");
    }

    std::optional<InteractionScheme> parse_scheme(const py::object &value) {
        if (value.is_none()) return std::nullopt;
        if (py::isinstance<InteractionScheme>(value)) return value.cast<InteractionScheme>();
        const auto name = value.cast<std::string>();
        if (name == "edges") return InteractionScheme::Edges;
        if (name == "focal") return InteractionScheme::FocalGroup;
        if (name == "centred") return InteractionScheme::CentredGroups;
        throw std::invalid_argument("unknown interaction scheme '" + name + "'; use edges, focal or centred");
    }

    // An aggregation given from Python: None (the game's default), a name, or a callable taking the
    // payoffs of one individual as a 1-d array and returning a number.
    std::optional<Aggregation> parse_aggregation(const py::object &value) {
        if (value.is_none()) return std::nullopt;
        if (py::isinstance<py::str>(value)) return PyGroupGame::parse_aggregation_name(value.cast<std::string>());
        if (!PyCallable_Check(value.ptr()))
            throw std::invalid_argument("aggregation must be None, a name (sum, mean, median, max, min) or a callable");
        auto function = py::reinterpret_borrow<py::function>(value);
        return Aggregation::from_function([function](const double *values, const int64_t n) {
            py::gil_scoped_acquire gil;
            py::array_t<double> array(static_cast<py::ssize_t>(n));
            std::copy(values, values + n, array.mutable_data());
            return function(array).cast<double>();
        });
    }
}// namespace

void init_networks(py::module_ &m) {
    py::class_<CSRGraph, std::shared_ptr<CSRGraph>>(m, "Graph", py::dynamic_attr(), R"pbdoc(
Simple undirected graph over the individuals 0..N-1 of a population, validated once.

Graphs make up the structure of a population (see :class:`Structure`). Build them with
:meth:`from_csr`, :meth:`from_edges`, :meth:`from_adjacency`, :meth:`from_networkx` or
:meth:`from_scipy`.
)pbdoc")
            .def_static("from_csr", &CSRGraph::from_csr, py::arg("indptr"), py::arg("indices"), R"pbdoc(
Build a graph from compressed sparse row arrays: the neighbours of ``i`` are
``indices[indptr[i]:indptr[i + 1]]``, in any order.

Raises
------
ValueError
    If the arrays are malformed, or the graph has a self-loop, a duplicate edge, an index out of
    range, or an edge without its reverse.
)pbdoc")
            .def_static("from_edges", &CSRGraph::from_edges, py::arg("nb_nodes"), py::arg("edges"), R"pbdoc(
Build a graph on ``nb_nodes`` individuals from undirected edges ``(u, v)``, each given once.

Raises
------
ValueError
    If an endpoint is out of range, or an edge is a self-loop or is given twice.
)pbdoc")
            .def_property_readonly("nb_nodes", &CSRGraph::nb_nodes, "Number of individuals.")
            .def_property_readonly("nb_edges", &CSRGraph::nb_edges, "Number of undirected edges.")
            .def_property_readonly("max_degree", &CSRGraph::max_degree, "Largest degree.")
            .def("degree", &CSRGraph::degree, py::arg("individual"), R"pbdoc(
Number of neighbours of an individual.

Raises
------
IndexError
    If ``individual`` is not in ``[0, nb_nodes)``.
)pbdoc")
            .def(
                    "neighbours",
                    [](const CSRGraph &self, const Node i) {
                        const auto range = self.neighbours(i);
                        return to_array(std::vector<int64_t>(range.begin(), range.end()));
                    },
                    py::arg("individual"), R"pbdoc(
Sorted array of the neighbours of an individual.

Raises
------
IndexError
    If ``individual`` is not in ``[0, nb_nodes)``.
)pbdoc")
            .def(
                    "degrees",
                    [](const CSRGraph &self) {
                        std::vector<int64_t> out(static_cast<size_t>(self.nb_nodes()));
                        for (Node i = 0; i < self.nb_nodes(); ++i) out[i] = self.degree(i);
                        return to_array(out);
                    },
                    "Degree of every individual.")
            .def_property_readonly(
                    "indptr", [](const CSRGraph &self) { return to_array(self.indptr()); },
                    "CSR row pointers (a copy).")
            .def_property_readonly(
                    "indices", [](const CSRGraph &self) { return to_array(self.indices()); },
                    "CSR neighbour indices, sorted within each row (a copy).")
            .def("__len__", &CSRGraph::nb_nodes)
            .def("__eq__", [](const CSRGraph &self, const CSRGraph &other) { return self == other; })
            .def("__repr__", [](const CSRGraph &self) {
                return "Graph(nb_nodes=" + std::to_string(self.nb_nodes()) +
                       ", nb_edges=" + std::to_string(self.nb_edges()) + ")";
            });

    py::class_<Structure, std::shared_ptr<Structure>>(m, "Structure", R"pbdoc(
The structure of a population: how its individuals interact.

The interaction graph defines with whom each individual plays; the replacement graph defines whose
strategy an individual can adopt, or whom an offspring replaces. Both are over the same
individuals, and by default they are the same graph. A complete graph is a well-mixed population.
)pbdoc")
            .def(py::init([](std::shared_ptr<CSRGraph> interaction, std::shared_ptr<CSRGraph> replacement) {
                     return Structure(std::move(interaction), std::move(replacement));
                 }),
                 py::arg("interaction"), py::arg("replacement") = nullptr, R"pbdoc(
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
)pbdoc")
            .def_property_readonly(
                    "interaction",
                    [](const Structure &self) { return std::const_pointer_cast<CSRGraph>(self.interaction_ptr()); },
                    "The interaction graph.")
            .def_property_readonly(
                    "replacement",
                    [](const Structure &self) { return std::const_pointer_cast<CSRGraph>(self.replacement_ptr()); },
                    "The replacement graph.")
            .def_property_readonly("same_graph", &Structure::same_graph,
                                   "Whether the replacement graph is the interaction graph.")
            .def_property_readonly("population_size", &Structure::population_size, "Number of individuals.")
            .def("__repr__", [](const Structure &self) {
                return "Structure(population_size=" + std::to_string(self.population_size()) +
                       (self.same_graph() ? ", one graph)" : ", separate interaction and replacement graphs)");
            });

    py::enum_<InteractionScheme>(m, "InteractionScheme", "Groups an individual plays in (N 2.2).")
            .value("EDGES", InteractionScheme::Edges)
            .value("FOCAL", InteractionScheme::FocalGroup)
            .value("CENTRED", InteractionScheme::CentredGroups);

    py::classh<GroupGame, PyGroupGame>(m, "GroupGame", R"pbdoc(
A game played by one group: the payoff of each action from the group's action counts (N 3.1).

Subclass it in Python and implement ``nb_strategies()``, ``default_scheme()`` (an
:class:`InteractionScheme`), ``default_aggregation()`` (``"sum"``, ``"mean"``, ``"median"``,
``"max"`` or ``"min"``) and ``group_payoffs(counts, group_size)``, which returns one payoff per action.
A Python game runs single-threaded.
)pbdoc")
            .def(py::init<>())
            .def("nb_strategies", &GroupGame::nb_strategies)
            .def("nb_actions", &GroupGame::nb_actions)
            .def("default_scheme", &GroupGame::default_scheme)
            .def("strategy_names", &GroupGame::strategy_names)
            .def("type", &GroupGame::type)
            .def(
                    "group_payoffs",
                    [](const GroupGame &self, const std::vector<int64_t> &counts, const int64_t group_size) {
                        if (static_cast<int64_t>(counts.size()) != self.nb_actions())
                            throw std::invalid_argument("counts must have one entry per action");
                        std::vector<double> out(counts.size(), 0.0);
                        self.group_payoffs(counts.data(), group_size, out.data());
                        return out;
                    },
                    py::arg("counts"), py::arg("group_size"), "Payoff of each action in a group with these counts.");

    py::classh<MatrixGame, GroupGame>(m, "MatrixGame", R"pbdoc(
Pairwise game with payoff matrix ``A`` (``A[a, b]``: payoff of ``a`` against ``b``). On an edge, ``a``
earns ``A[a, b]``; in a larger group, its mean payoff against the other members. Default: edges,
summed (accumulated payoff).
)pbdoc")
            .def(py::init<const egttools::Matrix2D &>(), py::arg("payoffs"))
            .def_property_readonly("payoffs", &MatrixGame::payoffs);

    py::classh<PublicGoodsGame, GroupGame>(m, "PublicGoodsGame", R"pbdoc(
Public goods game (Santos, Santos & Pacheco 2008): each cooperator (action 1) pays ``cost``; the
contributions, multiplied by ``multiplication_factor``, are shared by all members. Default: centred
groups, averaged.
)pbdoc")
            .def(py::init<double, double>(), py::arg("multiplication_factor"), py::arg("cost"));

    py::classh<CollectiveRiskGame, GroupGame>(m, "CollectiveRiskGame", R"pbdoc(
Collective-risk dilemma (Santos & Pacheco 2011): a group with at least ``min_nb_cooperators``
cooperators (action 1) succeeds; defectors earn ``endowment`` on success and
``endowment * (1 - risk)`` on failure, and cooperators earn the defectors' payoff minus
``cost * endowment``. Default: centred groups, averaged.
)pbdoc")
            .def(py::init<double, double, double, int64_t>(), py::arg("endowment"), py::arg("cost"), py::arg("risk"),
                 py::arg("min_nb_cooperators"));

    py::class_<FitnessEvaluator>(m, "FitnessEvaluator", R"pbdoc(
Fitness of every individual of a structured population (N 3.2), kept up to date as actions and game
assignments change.
)pbdoc")
            .def(py::init([](std::shared_ptr<Structure> structure, const py::object &games,
                             std::vector<int64_t> actions, const py::object &scheme, const py::object &aggregation,
                             std::vector<int64_t> group_games, const bool memoize) {
                     std::vector<std::shared_ptr<const GroupGame>> list;
                     if (py::isinstance<GroupGame>(games)) list.push_back(games.cast<std::shared_ptr<GroupGame>>());
                     else
                         for (const auto &game: games) list.push_back(game.cast<std::shared_ptr<GroupGame>>());
                     bool python_game = false;
                     for (const auto &game: list) python_game = python_game || !game->thread_safe();
                     return FitnessEvaluator(std::move(structure), std::move(list), std::move(actions),
                                             parse_scheme(scheme), parse_aggregation(aggregation),
                                             std::move(group_games), memoize || python_game);
                 }),
                 py::arg("structure"), py::arg("games"), py::arg("actions"), py::arg("scheme") = py::none(),
                 py::arg("aggregation") = py::none(), py::arg("group_games") = std::vector<int64_t>{},
                 py::arg("memoize") = false, R"pbdoc(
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
)pbdoc")
            .def_property_readonly("scheme", &FitnessEvaluator::scheme)
            .def_property_readonly("nb_groups", &FitnessEvaluator::nb_groups)
            .def_property_readonly("population_size", &FitnessEvaluator::population_size)
            .def_property_readonly("per_group_games", &FitnessEvaluator::per_group_games)
            .def("edge_index", &FitnessEvaluator::edge_index, py::arg("i"), py::arg("j"))
            .def("fitness", &FitnessEvaluator::fitness, py::arg("individual"))
            .def("all_fitness", [](FitnessEvaluator &self) {
                const auto &values = self.all_fitness();
                py::array_t<double> out(static_cast<py::ssize_t>(values.size()));
                std::copy(values.begin(), values.end(), out.mutable_data());
                return out;
            })
            .def_property_readonly("actions", [](const FitnessEvaluator &self) { return to_array(self.actions()); })
            .def("set_action", &FitnessEvaluator::set_action, py::arg("individual"), py::arg("action"))
            .def("group_game", &FitnessEvaluator::group_game, py::arg("group"))
            .def("set_group_game", &FitnessEvaluator::set_group_game, py::arg("group"), py::arg("game"))
            .def("refresh_game", &FitnessEvaluator::refresh_game, py::arg("game"));
}
