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
#ifndef EGTTOOLS_NETWORKS_FITNESSEVALUATOR_HPP
#define EGTTOOLS_NETWORKS_FITNESSEVALUATOR_HPP

#include <algorithm>
#include <cstdint>
#include <utility>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include <egttools/networks/Graph.hpp>
#include <egttools/networks/GroupGame.hpp>

namespace egttools::networks {

    namespace detail {
        /// Raw arrays of the edges scheme, read by the edge-fitness kernel.
        struct EdgeArrays {
            const int64_t *indptr;
            const Node *indices;
            const int64_t *actions;
            const double *table;  // one game's table, or all tables (per-group)
            const int64_t *offset;// per CSR entry (per-group only)
            int64_t nb_actions;
        };

        /// N 3.2 on edges for the streaming aggregations (sum, mean, max, min).
        template<AggregationKind K, bool PerGroup>
        inline double edge_fitness(const EdgeArrays &e, const Node i) {
            const int64_t first = e.indptr[i], last = e.indptr[i + 1];
            if (first == last) return 0.0;
            const int64_t own_row = e.actions[i] * e.nb_actions;
            auto payoff = [&](const int64_t p) {
                if constexpr (PerGroup) return e.table[e.offset[p] + own_row + e.actions[e.indices[p]]];
                else return e.table[own_row + e.actions[e.indices[p]]];
            };
            constexpr bool additive = K == AggregationKind::Sum || K == AggregationKind::Mean;
            double acc = additive ? 0.0 : payoff(first);
            for (int64_t p = additive ? first : first + 1; p < last; ++p) {
                const double value = payoff(p);
                if constexpr (additive) acc += value;
                else if constexpr (K == AggregationKind::Max) acc = std::max(acc, value);
                else acc = std::min(acc, value);
            }
            if constexpr (K == AggregationKind::Mean) return acc / static_cast<double>(last - first);
            else return acc;
        }

        template<AggregationKind K>
        constexpr bool is_streaming() {
            return K == AggregationKind::Sum || K == AggregationKind::Mean || K == AggregationKind::Max ||
                   K == AggregationKind::Min;
        }
    }// namespace detail

    /**
     * @brief Fitness of every individual of a structured population (N 3.2), kept up to date as
     * actions and game assignments change.
     *
     * Groups are formed on the interaction graph by the interaction scheme: under Edges a group is an
     * edge; under FocalGroup and CentredGroups the group centred on c is {c} and its neighbours, and
     * groups are identified by their centre. Every group plays one of the games given; by default all
     * groups play the first (and only) game. Fitness is recomputed lazily: a change marks only the
     * groups and individuals it affects (distance 1 for Edges and FocalGroup, 2 for CentredGroups).
     *
     * The evaluator is not thread-safe; each simulated chain owns one. The structure and the games
     * are shared and must not change while it is in use, except through set_group_game and
     * refresh_game.
     */
    class FitnessEvaluator {
    public:
        /**
         * @param structure population structure (the interaction graph is used).
         * @param games the games; several only with group_games.
         * @param actions action of every individual (length N), each in [0, nb_actions).
         * @param scheme interaction scheme; default: the first game's.
         * @param aggregation aggregation of an individual's payoffs over its groups; default: the
         *        first game's.
         * @param group_games game of every group (length nb_groups()); empty: every group plays games[0].
         * @param memoize cache group payoffs by (game, composition) (useful for slow games).
         * @throws std::invalid_argument for a missing structure or game, games with different numbers
         *         of strategies or actions, several games without group_games, or wrong lengths.
         * @throws std::out_of_range for an action or game index out of range.
         */
        FitnessEvaluator(std::shared_ptr<const Structure> structure,
                         std::vector<std::shared_ptr<const GroupGame>> games,
                         std::vector<int64_t> actions,
                         std::optional<InteractionScheme> scheme = std::nullopt,
                         std::optional<Aggregation> aggregation = std::nullopt,
                         std::vector<int64_t> group_games = {},
                         bool memoize = false);

        [[nodiscard]] const std::shared_ptr<const Structure> &structure() const { return structure_; }
        [[nodiscard]] const std::vector<std::shared_ptr<const GroupGame>> &games() const { return games_; }
        [[nodiscard]] InteractionScheme scheme() const { return scheme_; }
        [[nodiscard]] AggregationKind aggregation_kind() const { return aggregation_.kind; }
        [[nodiscard]] int64_t population_size() const { return n_; }
        [[nodiscard]] int64_t nb_actions() const { return nb_actions_; }
        /// Number of groups: edges under Edges, individuals (group centres) otherwise.
        [[nodiscard]] int64_t nb_groups() const;
        /// Edge index of the edge {i, j} under Edges. @throws std::invalid_argument if not an edge.
        [[nodiscard]] int64_t edge_index(Node i, Node j) const;

        /// Fitness of individual i. @throws std::out_of_range if i is not an individual.
        double fitness(Node i) {
            check_individual_(i);
            return fitness_unchecked(i);
        }
        /// Fitness of every individual.
        const std::vector<double> &all_fitness();

        [[nodiscard]] const std::vector<int64_t> &actions() const { return actions_; }
        /// @throws std::out_of_range for an individual or action out of range.
        void set_action(Node i, int64_t action);

        /// The engine's fast path: no index checks (i in [0, N), action in [0, nb_actions)).
        double fitness_unchecked(const Node i) {
            if (!cached_) return (this->*compute_fn_)(i);// edges: recomputing is cheaper than caching
            if (dirty_[static_cast<size_t>(i)]) {
                fitness_[static_cast<size_t>(i)] = (this->*compute_fn_)(i);
                dirty_[static_cast<size_t>(i)] = 0;
            }
            return fitness_[static_cast<size_t>(i)];
        }
        void set_action_unchecked(Node i, int64_t action);

        /**
         * @brief Calls f(kernel) with a kernel specialised for this evaluator's scheme, aggregation and
         * game assignment, so that a loop inside f is compiled for that case with no per-call dispatch.
         * The kernel has fitness(i) and set_action(i, action), unchecked like the *_unchecked methods,
         * and stays valid until refresh_game() is called.
         */
        template<class F>
        decltype(auto) dispatch(F &&f);

        template<InteractionScheme S, AggregationKind K, bool PerGroup>
        struct Kernel {
            FitnessEvaluator *evaluator;
            detail::EdgeArrays arrays;// cached raw arrays (edges scheme)
            explicit Kernel(FitnessEvaluator *e) : evaluator(e), arrays(e->edge_arrays_()) {}
            double fitness(const Node i) {
                if constexpr (S == InteractionScheme::Edges && detail::is_streaming<K>()) {
                    return detail::edge_fitness<K, PerGroup>(arrays, i);
                } else if constexpr (S == InteractionScheme::Edges) {
                    return evaluator->template compute_<S, K, PerGroup>(i);
                } else {
                    auto &e = *evaluator;
                    if (e.dirty_[static_cast<size_t>(i)]) {
                        e.fitness_[static_cast<size_t>(i)] = e.template compute_<S, K, PerGroup>(i);
                        e.dirty_[static_cast<size_t>(i)] = 0;
                    }
                    return e.fitness_[static_cast<size_t>(i)];
                }
            }
            void set_action(const Node i, const int64_t action) {
                if constexpr (S == InteractionScheme::Edges) evaluator->actions_[static_cast<size_t>(i)] = action;
                else evaluator->set_action_unchecked(i, action);
            }
        };

        [[nodiscard]] bool per_group_games() const { return per_group_; }
        /// @throws std::out_of_range for a group or game out of range; std::invalid_argument when
        /// the evaluator was built with one game for every group.
        [[nodiscard]] int64_t group_game(int64_t group) const;
        void set_group_game(int64_t group, int64_t game);
        /// Recompute everything that depends on games[game], after its parameters changed.
        void refresh_game(int64_t game);

    private:
        using Compute = double (FitnessEvaluator::*)(Node);

        template<InteractionScheme S, AggregationKind K, bool PerGroup>
        double compute_(Node i);
        [[nodiscard]] detail::EdgeArrays edge_arrays_() const {
            return {graph_->indptr().data(), graph_->indices().data(), actions_.data(),
                    per_group_ ? all_tables_.data() : (tables_.empty() ? nullptr : tables_[0].data()),
                    entry_offset_.data(), nb_actions_};
        }
        template<AggregationKind K>
        double aggregate_(const double *values, int64_t n) const;
        template<InteractionScheme S, class F>
        decltype(auto) dispatch_kind_(F &&f);
        void select_kernel_();
        void build_edge_tables_(int64_t only_game);
        void ensure_group_(Node centre);
        void mark_dirty_(Node i) { dirty_[static_cast<size_t>(i)] = 1; }
        void mark_group_and_members_dirty_(Node centre);
        void check_individual_(Node i) const;
        void check_group_(int64_t group) const;

        std::shared_ptr<const Structure> structure_;
        const CSRGraph *graph_;
        std::vector<std::shared_ptr<const GroupGame>> games_;
        int64_t n_, nb_actions_;
        InteractionScheme scheme_;
        Aggregation aggregation_;
        bool per_group_;
        bool cached_;// fitness cached per individual (group schemes); edges recompute on demand
        std::vector<int64_t> group_game_;// per group, when per_group_
        std::vector<int64_t> actions_;

        // Edges: edge index of every CSR entry, endpoints of every edge, and per game the table
        // table[game][a * A + b] = payoff of a against b.
        std::vector<int64_t> edge_of_entry_;
        std::vector<Node> edge_u_, edge_v_;
        std::vector<std::vector<double>> tables_;
        // Per-group games on edges: all tables in one array, and the offset of each CSR entry's table.
        std::vector<double> all_tables_;
        std::vector<int64_t> entry_offset_;

        // Focal and centred groups, by centre: action counts, size, payoffs and a dirty flag.
        std::vector<int64_t> counts_;
        std::vector<int64_t> group_size_;
        std::vector<double> group_payoff_;
        std::vector<char> group_dirty_;

        std::vector<double> fitness_;
        std::vector<char> dirty_;
        std::vector<double> buffer_;// payoffs of one individual (median, custom)
        Compute compute_fn_ = nullptr;

        bool memoize_;
        int64_t key_base_ = 0;
        std::unordered_map<uint64_t, std::vector<double>> memo_;
    };

    // ------------------------------------------------------------------
    // Inline kernels (in the header so that loops in dispatch() inline them)
    // ------------------------------------------------------------------


    template<AggregationKind K>
    inline double FitnessEvaluator::aggregate_(const double *values, const int64_t n) const {
        if (n == 0) return 0.0;
        if constexpr (K == AggregationKind::Sum || K == AggregationKind::Mean) {
            double total = 0.0;
            for (int64_t m = 0; m < n; ++m) total += values[m];
            if constexpr (K == AggregationKind::Mean) return total / static_cast<double>(n);
            else return total;
        } else if constexpr (K == AggregationKind::Max) {
            return *std::max_element(values, values + n);
        } else if constexpr (K == AggregationKind::Min) {
            return *std::min_element(values, values + n);
        } else if constexpr (K == AggregationKind::Median) {
            // values points into buffer_, which may be reordered.
            auto *v = const_cast<double *>(values);
            const auto mid = n / 2;
            if (n <= 32) {// short lists (one payoff per group): insertion sort is fastest
                for (int64_t m = 1; m < n; ++m) {
                    const double key = v[m];
                    int64_t q = m - 1;
                    while (q >= 0 && v[q] > key) {
                        v[q + 1] = v[q];
                        --q;
                    }
                    v[q + 1] = key;
                }
                return n % 2 == 1 ? v[mid] : (v[mid - 1] + v[mid]) / 2.0;
            }
            std::nth_element(v, v + mid, v + n);
            const double upper = v[mid];
            if (n % 2 == 1) return upper;
            return (*std::max_element(v, v + mid) + upper) / 2.0;
        } else {
            return aggregation_.custom(values, n);
        }
    }

    template<InteractionScheme S, AggregationKind K, bool PerGroup>
    inline double FitnessEvaluator::compute_(const Node i) {
        const auto own = actions_[i];
        if constexpr (S == InteractionScheme::Edges) {
            if constexpr (detail::is_streaming<K>()) {
                return detail::edge_fitness<K, PerGroup>(edge_arrays_(), i);
            } else {
                const auto &indptr = graph_->indptr();
                const auto &indices = graph_->indices();
                const int64_t first = indptr[i], last = indptr[i + 1];
                const double *table = PerGroup ? all_tables_.data() : tables_[0].data();
                int64_t n = 0;
                for (int64_t p = first; p < last; ++p) {
                    if constexpr (PerGroup) buffer_[n++] = table[entry_offset_[p] + own * nb_actions_ + actions_[indices[p]]];
                    else buffer_[n++] = table[own * nb_actions_ + actions_[indices[p]]];
                }
                return aggregate_<K>(buffer_.data(), n);
            }
        } else if constexpr (S == InteractionScheme::FocalGroup) {
            ensure_group_(i);
            buffer_[0] = group_payoff_[i * nb_actions_ + own];
            return aggregate_<K>(buffer_.data(), 1);
        } else {
            ensure_group_(i);
            int64_t n = 0;
            buffer_[n++] = group_payoff_[i * nb_actions_ + own];
            for (const Node c: graph_->neighbours(i)) {
                ensure_group_(c);
                buffer_[n++] = group_payoff_[c * nb_actions_ + own];
            }
            return aggregate_<K>(buffer_.data(), n);
        }
    }

    template<InteractionScheme S, class F>
    decltype(auto) FitnessEvaluator::dispatch_kind_(F &&f) {
        const bool pg = per_group_;
        switch (aggregation_.kind) {
            case AggregationKind::Sum:
                return pg ? f(Kernel<S, AggregationKind::Sum, true>{this}) : f(Kernel<S, AggregationKind::Sum, false>{this});
            case AggregationKind::Mean:
                return pg ? f(Kernel<S, AggregationKind::Mean, true>{this}) : f(Kernel<S, AggregationKind::Mean, false>{this});
            case AggregationKind::Median:
                return pg ? f(Kernel<S, AggregationKind::Median, true>{this}) : f(Kernel<S, AggregationKind::Median, false>{this});
            case AggregationKind::Max:
                return pg ? f(Kernel<S, AggregationKind::Max, true>{this}) : f(Kernel<S, AggregationKind::Max, false>{this});
            case AggregationKind::Min:
                return pg ? f(Kernel<S, AggregationKind::Min, true>{this}) : f(Kernel<S, AggregationKind::Min, false>{this});
            default:
                return pg ? f(Kernel<S, AggregationKind::Custom, true>{this}) : f(Kernel<S, AggregationKind::Custom, false>{this});
        }
    }

    template<class F>
    decltype(auto) FitnessEvaluator::dispatch(F &&f) {
        switch (scheme_) {
            case InteractionScheme::Edges: return dispatch_kind_<InteractionScheme::Edges>(std::forward<F>(f));
            case InteractionScheme::FocalGroup: return dispatch_kind_<InteractionScheme::FocalGroup>(std::forward<F>(f));
            default: return dispatch_kind_<InteractionScheme::CentredGroups>(std::forward<F>(f));
        }
    }

}// namespace egttools::networks

#endif// EGTTOOLS_NETWORKS_FITNESSEVALUATOR_HPP
