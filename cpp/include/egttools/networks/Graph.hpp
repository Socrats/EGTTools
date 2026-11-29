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
#pragma once
#ifndef EGTTOOLS_NETWORKS_GRAPH_HPP
#define EGTTOOLS_NETWORKS_GRAPH_HPP

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace egttools::networks {

    /// Index of an individual (a node of a structure graph).
    using Node = int64_t;

    /// Read-only view of one individual's neighbours (sorted, without duplicates).
    class NeighbourRange {
    public:
        NeighbourRange(const Node *first, const Node *last) : first_(first), last_(last) {}
        [[nodiscard]] const Node *begin() const { return first_; }
        [[nodiscard]] const Node *end() const { return last_; }
        [[nodiscard]] int64_t size() const { return static_cast<int64_t>(last_ - first_); }
        [[nodiscard]] bool empty() const { return first_ == last_; }
        Node operator[](int64_t k) const { return first_[k]; }

    private:
        const Node *first_;
        const Node *last_;
    };

    /**
     * @brief Simple undirected graph over the individuals 0..N-1, stored in compressed sparse row
     * (CSR) form and validated once, at construction.
     *
     * A valid graph has, for every individual, a sorted list of neighbours without duplicates or
     * self-loops, and is symmetric: j is a neighbour of i if and only if i is a neighbour of j.
     * The graph is immutable; see docs/theory/networks.md (N 2.1).
     */
    class CSRGraph {
    public:
        /// The empty graph (no individuals).
        CSRGraph() : indptr_{0} {}

        /**
         * @brief Builds a graph from CSR arrays: the neighbours of i are
         * indices[indptr[i]:indptr[i+1]]. Each row is sorted here, so it may be given in any order.
         * @throws std::invalid_argument if the arrays are malformed or the graph is not simple and
         * undirected (an index out of range, a self-loop, a duplicate edge, or a missing reverse edge).
         */
        static CSRGraph from_csr(std::vector<int64_t> indptr, std::vector<Node> indices);

        /**
         * @brief Builds a graph on nb_nodes individuals from undirected edges (each edge once).
         * @throws std::invalid_argument for a negative size, an endpoint out of range, a self-loop or
         * an edge given twice (in either orientation).
         */
        static CSRGraph from_edges(int64_t nb_nodes, const std::vector<std::pair<Node, Node>> &edges);

        [[nodiscard]] int64_t nb_nodes() const { return static_cast<int64_t>(indptr_.size()) - 1; }
        /// Number of undirected edges.
        [[nodiscard]] int64_t nb_edges() const { return static_cast<int64_t>(indices_.size()) / 2; }
        /// @throws std::out_of_range if i is not in [0, nb_nodes()).
        [[nodiscard]] int64_t degree(Node i) const;
        /// @throws std::out_of_range if i is not in [0, nb_nodes()).
        [[nodiscard]] NeighbourRange neighbours(Node i) const;
        [[nodiscard]] int64_t max_degree() const;
        [[nodiscard]] const std::vector<int64_t> &indptr() const { return indptr_; }
        [[nodiscard]] const std::vector<Node> &indices() const { return indices_; }

        bool operator==(const CSRGraph &other) const {
            return indptr_ == other.indptr_ && indices_ == other.indices_;
        }

    private:
        CSRGraph(std::vector<int64_t> indptr, std::vector<Node> indices);
        void check_node_(Node i) const;

        std::vector<int64_t> indptr_;
        std::vector<Node> indices_;
    };

    /**
     * @brief The structure of a population (N 2.1): an interaction graph, which defines with whom each
     * individual plays, and a replacement graph, which defines whose strategy an individual can adopt
     * or whom an offspring replaces. Both are over the same individuals; by default they are the same
     * graph. The structure is separate from the population (the individuals and their strategies).
     */
    class Structure {
    public:
        /**
         * @param interaction the interaction graph.
         * @param replacement the replacement graph; nullptr (default) uses the interaction graph.
         * @throws std::invalid_argument if a graph is missing or the two graphs have different sizes.
         */
        explicit Structure(std::shared_ptr<const CSRGraph> interaction,
                           std::shared_ptr<const CSRGraph> replacement = nullptr);

        [[nodiscard]] const CSRGraph &interaction() const { return *interaction_; }
        [[nodiscard]] const CSRGraph &replacement() const { return *replacement_; }
        [[nodiscard]] std::shared_ptr<const CSRGraph> interaction_ptr() const { return interaction_; }
        [[nodiscard]] std::shared_ptr<const CSRGraph> replacement_ptr() const { return replacement_; }
        /// True when the replacement graph is the interaction graph itself.
        [[nodiscard]] bool same_graph() const { return interaction_ == replacement_; }
        [[nodiscard]] int64_t population_size() const { return interaction_->nb_nodes(); }

    private:
        std::shared_ptr<const CSRGraph> interaction_;
        std::shared_ptr<const CSRGraph> replacement_;
    };

}// namespace egttools::networks

#endif// EGTTOOLS_NETWORKS_GRAPH_HPP
