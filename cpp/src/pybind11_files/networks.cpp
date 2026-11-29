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

#include <egttools/networks/Graph.hpp>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;
using egttools::networks::CSRGraph;
using egttools::networks::Node;
using egttools::networks::Structure;

namespace {
    py::array_t<int64_t> to_array(const std::vector<int64_t> &values) {
        py::array_t<int64_t> out(static_cast<py::ssize_t>(values.size()));
        std::copy(values.begin(), values.end(), out.mutable_data());
        return out;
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

    py::class_<Structure>(m, "Structure", R"pbdoc(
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
}
