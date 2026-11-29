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
#include <egttools/networks/Graph.hpp>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace egttools::networks {

    namespace {
        std::string edge_name(Node u, Node v) {
            return "(" + std::to_string(u) + ", " + std::to_string(v) + ")";
        }
    }// namespace

    CSRGraph::CSRGraph(std::vector<int64_t> indptr, std::vector<Node> indices)
        : indptr_(std::move(indptr)), indices_(std::move(indices)) {}

    CSRGraph CSRGraph::from_csr(std::vector<int64_t> indptr, std::vector<Node> indices) {
        if (indptr.empty()) throw std::invalid_argument("indptr must have nb_nodes + 1 entries (at least 1)");
        if (indptr.front() != 0) throw std::invalid_argument("indptr must start at 0");
        const auto nb_nodes = static_cast<int64_t>(indptr.size()) - 1;
        for (int64_t i = 0; i < nb_nodes; ++i) {
            if (indptr[i + 1] < indptr[i])
                throw std::invalid_argument("indptr must be non-decreasing (row " + std::to_string(i) + ")");
        }
        if (indptr.back() != static_cast<int64_t>(indices.size()))
            throw std::invalid_argument("indptr must end at len(indices) = " + std::to_string(indices.size()) +
                                        ", got " + std::to_string(indptr.back()));

        for (int64_t i = 0; i < nb_nodes; ++i) {
            auto first = indices.begin() + indptr[i];
            auto last = indices.begin() + indptr[i + 1];
            std::sort(first, last);
            for (auto it = first; it != last; ++it) {
                if (*it < 0 || *it >= nb_nodes)
                    throw std::invalid_argument("neighbour " + std::to_string(*it) + " of individual " +
                                                std::to_string(i) + " is not in [0, " + std::to_string(nb_nodes) +
                                                ")");
                if (*it == i) throw std::invalid_argument("self-loop at individual " + std::to_string(i));
                if (it != first && *it == *(it - 1))
                    throw std::invalid_argument("duplicate edge " + edge_name(i, *it));
            }
        }
        // Symmetry: every edge (i, j) has its reverse (j, i). Rows are sorted, so a binary search.
        for (int64_t i = 0; i < nb_nodes; ++i) {
            for (int64_t p = indptr[i]; p < indptr[i + 1]; ++p) {
                const Node j = indices[p];
                if (!std::binary_search(indices.begin() + indptr[j], indices.begin() + indptr[j + 1], i))
                    throw std::invalid_argument("the graph must be undirected: edge " + edge_name(i, j) +
                                                " has no reverse " + edge_name(j, i));
            }
        }
        return {std::move(indptr), std::move(indices)};
    }

    CSRGraph CSRGraph::from_edges(const int64_t nb_nodes, const std::vector<std::pair<Node, Node>> &edges) {
        if (nb_nodes < 0) throw std::invalid_argument("nb_nodes must be non-negative");
        std::vector<int64_t> degree(static_cast<size_t>(nb_nodes), 0);
        for (const auto &[u, v]: edges) {
            if (u < 0 || u >= nb_nodes || v < 0 || v >= nb_nodes)
                throw std::invalid_argument("edge " + edge_name(u, v) + " has an endpoint not in [0, " +
                                            std::to_string(nb_nodes) + ")");
            if (u == v) throw std::invalid_argument("self-loop at individual " + std::to_string(u));
            ++degree[static_cast<size_t>(u)];
            ++degree[static_cast<size_t>(v)];
        }
        std::vector<int64_t> indptr(static_cast<size_t>(nb_nodes) + 1, 0);
        for (int64_t i = 0; i < nb_nodes; ++i) indptr[i + 1] = indptr[i] + degree[i];
        std::vector<Node> indices(static_cast<size_t>(indptr.back()));
        std::vector<int64_t> fill(indptr.begin(), indptr.end() - 1);
        for (const auto &[u, v]: edges) {
            indices[fill[u]++] = v;
            indices[fill[v]++] = u;
        }
        // from_csr sorts each row and reports an edge given twice as a duplicate.
        return from_csr(std::move(indptr), std::move(indices));
    }

    void CSRGraph::check_node_(const Node i) const {
        if (i < 0 || i >= nb_nodes())
            throw std::out_of_range("individual " + std::to_string(i) + " is not in [0, " +
                                    std::to_string(nb_nodes()) + ")");
    }

    int64_t CSRGraph::degree(const Node i) const {
        check_node_(i);
        return indptr_[i + 1] - indptr_[i];
    }

    NeighbourRange CSRGraph::neighbours(const Node i) const {
        check_node_(i);
        return {indices_.data() + indptr_[i], indices_.data() + indptr_[i + 1]};
    }

    int64_t CSRGraph::max_degree() const {
        int64_t result = 0;
        for (int64_t i = 0; i < nb_nodes(); ++i) result = std::max(result, indptr_[i + 1] - indptr_[i]);
        return result;
    }

    Structure::Structure(std::shared_ptr<const CSRGraph> interaction, std::shared_ptr<const CSRGraph> replacement)
        : interaction_(std::move(interaction)), replacement_(std::move(replacement)) {
        if (!interaction_) throw std::invalid_argument("the interaction graph is required");
        if (!replacement_) replacement_ = interaction_;
        if (replacement_->nb_nodes() != interaction_->nb_nodes())
            throw std::invalid_argument("the interaction and replacement graphs must be over the same individuals: " +
                                        std::to_string(interaction_->nb_nodes()) + " and " +
                                        std::to_string(replacement_->nb_nodes()) + " individuals");
    }

}// namespace egttools::networks
