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
#include <egttools/networks/FitnessEvaluator.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace egttools::networks {

    namespace {
        // Number of bits needed to store values in [0, base).
        int bits_for(const int64_t base) {
            int bits = 0;
            while ((int64_t{1} << bits) < base) ++bits;
            return bits;
        }
    }// namespace

    FitnessEvaluator::FitnessEvaluator(std::shared_ptr<const Structure> structure,
                                       std::vector<std::shared_ptr<const GroupGame>> games,
                                       std::vector<int64_t> actions,
                                       std::optional<InteractionScheme> scheme,
                                       std::optional<Aggregation> aggregation,
                                       std::vector<int64_t> group_games,
                                       const bool memoize)
        : structure_(std::move(structure)), games_(std::move(games)), actions_(std::move(actions)),
          memoize_(memoize) {
        if (!structure_) throw std::invalid_argument("a structure is required");
        if (games_.empty()) throw std::invalid_argument("at least one game is required");
        for (const auto &game: games_)
            if (!game) throw std::invalid_argument("the games must not be None");
        graph_ = &structure_->interaction();
        n_ = structure_->population_size();
        nb_actions_ = games_.front()->nb_actions();
        for (const auto &game: games_) {
            if (game->nb_actions() != nb_actions_ || game->nb_strategies() != games_.front()->nb_strategies())
                throw std::invalid_argument("all games must have the same numbers of strategies and actions");
        }
        if (nb_actions_ < 1) throw std::invalid_argument("a game must have at least one action");
        scheme_ = scheme.value_or(games_.front()->default_scheme());
        aggregation_ = aggregation.value_or(games_.front()->default_aggregation());
        if (aggregation_.kind == AggregationKind::Custom && !aggregation_.custom)
            throw std::invalid_argument("a custom aggregation needs a function");

        if (static_cast<int64_t>(actions_.size()) != n_)
            throw std::invalid_argument("actions must have one entry per individual (" + std::to_string(n_) + ")");
        for (const auto a: actions_)
            if (a < 0 || a >= nb_actions_)
                throw std::out_of_range("action " + std::to_string(a) + " is not in [0, " +
                                        std::to_string(nb_actions_) + ")");

        // Edge indices (Edges) or groups by centre (FocalGroup, CentredGroups).
        if (scheme_ == InteractionScheme::Edges) {
            const auto &indptr = graph_->indptr();
            const auto &indices = graph_->indices();
            edge_of_entry_.assign(indices.size(), -1);
            for (Node i = 0; i < n_; ++i) {
                for (int64_t p = indptr[i]; p < indptr[i + 1]; ++p) {
                    const Node j = indices[p];
                    if (i < j) {
                        edge_of_entry_[p] = static_cast<int64_t>(edge_u_.size());
                        edge_u_.push_back(i);
                        edge_v_.push_back(j);
                    } else {// the entry (j, i) was numbered when row j was visited
                        const auto row = indices.begin() + indptr[j];
                        const auto q = std::lower_bound(row, indices.begin() + indptr[j + 1], i) - indices.begin();
                        edge_of_entry_[p] = edge_of_entry_[q];
                    }
                }
            }
        }

        per_group_ = !group_games.empty();
        if (!per_group_ && games_.size() > 1)
            throw std::invalid_argument("several games need group_games, the game of every group");
        if (per_group_) {
            if (static_cast<int64_t>(group_games.size()) != nb_groups())
                throw std::invalid_argument("group_games must have one entry per group (" +
                                            std::to_string(nb_groups()) + ")");
            for (const auto g: group_games)
                if (g < 0 || g >= static_cast<int64_t>(games_.size()))
                    throw std::out_of_range("game index " + std::to_string(g) + " is not in [0, " +
                                            std::to_string(games_.size()) + ")");
            group_game_ = std::move(group_games);
        }

        if (scheme_ == InteractionScheme::Edges) {
            tables_.assign(games_.size(), std::vector<double>(static_cast<size_t>(nb_actions_ * nb_actions_)));
            build_edge_tables_(-1);
            if (per_group_) {
                entry_offset_.resize(edge_of_entry_.size());
                for (size_t p = 0; p < edge_of_entry_.size(); ++p)
                    entry_offset_[p] = group_game_[edge_of_entry_[p]] * nb_actions_ * nb_actions_;
            }
        } else {
            counts_.assign(static_cast<size_t>(n_ * nb_actions_), 0);
            group_size_.assign(static_cast<size_t>(n_), 0);
            group_payoff_.assign(static_cast<size_t>(n_ * nb_actions_), 0.0);
            group_dirty_.assign(static_cast<size_t>(n_), 1);
            for (Node c = 0; c < n_; ++c) {
                group_size_[c] = graph_->degree(c) + 1;
                ++counts_[c * nb_actions_ + actions_[c]];
                for (const Node j: graph_->neighbours(c)) ++counts_[c * nb_actions_ + actions_[j]];
            }
            // Memo keys pack (game, composition) in base (max group size + 1); off if they do not fit.
            if (memoize_) {
                key_base_ = graph_->max_degree() + 2;
                const int bits = nb_actions_ * bits_for(key_base_) + bits_for(static_cast<int64_t>(games_.size()));
                if (bits > 64) memoize_ = false;
            }
        }
        cached_ = scheme_ != InteractionScheme::Edges;
        fitness_.assign(static_cast<size_t>(n_), 0.0);
        dirty_.assign(static_cast<size_t>(n_), 1);
        buffer_.assign(static_cast<size_t>(graph_->max_degree() + 1), 0.0);
        select_kernel_();
    }

    int64_t FitnessEvaluator::nb_groups() const {
        return scheme_ == InteractionScheme::Edges ? graph_->nb_edges() : n_;
    }

    int64_t FitnessEvaluator::edge_index(const Node i, const Node j) const {
        if (scheme_ != InteractionScheme::Edges) throw std::invalid_argument("edge indices exist only under Edges");
        check_individual_(i);
        check_individual_(j);
        const auto &indptr = graph_->indptr();
        const auto &indices = graph_->indices();
        const auto row = indices.begin() + indptr[i];
        const auto end = indices.begin() + indptr[i + 1];
        const auto it = std::lower_bound(row, end, j);
        if (it == end || *it != j)
            throw std::invalid_argument("(" + std::to_string(i) + ", " + std::to_string(j) + ") is not an edge");
        return edge_of_entry_[it - indices.begin()];
    }

    void FitnessEvaluator::build_edge_tables_(const int64_t only_game) {
        std::vector<int64_t> counts(static_cast<size_t>(nb_actions_));
        std::vector<double> out(static_cast<size_t>(nb_actions_));
        for (size_t g = 0; g < games_.size(); ++g) {
            if (only_game >= 0 && static_cast<int64_t>(g) != only_game) continue;
            for (int64_t a = 0; a < nb_actions_; ++a)
                for (int64_t b = 0; b < nb_actions_; ++b) {
                    std::fill(counts.begin(), counts.end(), 0);
                    ++counts[a];
                    ++counts[b];
                    games_[g]->group_payoffs(counts.data(), 2, out.data());
                    tables_[g][a * nb_actions_ + b] = out[a];
                }
        }
        // Concatenated copy for the per-group path (game g starts at g * A * A).
        all_tables_.clear();
        for (const auto &table: tables_) all_tables_.insert(all_tables_.end(), table.begin(), table.end());
    }

    void FitnessEvaluator::ensure_group_(const Node centre) {
        if (!group_dirty_[centre]) return;
        const auto game = per_group_ ? group_game_[centre] : int64_t{0};
        const int64_t *counts = &counts_[centre * nb_actions_];
        double *out = &group_payoff_[centre * nb_actions_];
        if (memoize_) {
            uint64_t key = static_cast<uint64_t>(game);
            for (int64_t a = 0; a < nb_actions_; ++a) key = key * static_cast<uint64_t>(key_base_) + counts[a];
            const auto it = memo_.find(key);
            if (it != memo_.end()) {
                std::copy(it->second.begin(), it->second.end(), out);
            } else {
                games_[game]->group_payoffs(counts, group_size_[centre], out);
                memo_.emplace(key, std::vector<double>(out, out + nb_actions_));
            }
        } else {
            games_[game]->group_payoffs(counts, group_size_[centre], out);
        }
        group_dirty_[centre] = 0;
    }

    void FitnessEvaluator::select_kernel_() {
        // One kernel per (scheme, aggregation, per-group games), chosen once.
        auto pick = [this](auto scheme_tag) -> Compute {
            constexpr InteractionScheme S = decltype(scheme_tag)::value;
            const bool pg = per_group_;
            switch (aggregation_.kind) {
                case AggregationKind::Sum: return pg ? &FitnessEvaluator::compute_<S, AggregationKind::Sum, true>
                                                     : &FitnessEvaluator::compute_<S, AggregationKind::Sum, false>;
                case AggregationKind::Mean: return pg ? &FitnessEvaluator::compute_<S, AggregationKind::Mean, true>
                                                      : &FitnessEvaluator::compute_<S, AggregationKind::Mean, false>;
                case AggregationKind::Median: return pg ? &FitnessEvaluator::compute_<S, AggregationKind::Median, true>
                                                        : &FitnessEvaluator::compute_<S, AggregationKind::Median, false>;
                case AggregationKind::Max: return pg ? &FitnessEvaluator::compute_<S, AggregationKind::Max, true>
                                                     : &FitnessEvaluator::compute_<S, AggregationKind::Max, false>;
                case AggregationKind::Min: return pg ? &FitnessEvaluator::compute_<S, AggregationKind::Min, true>
                                                     : &FitnessEvaluator::compute_<S, AggregationKind::Min, false>;
                case AggregationKind::Custom: return pg ? &FitnessEvaluator::compute_<S, AggregationKind::Custom, true>
                                                        : &FitnessEvaluator::compute_<S, AggregationKind::Custom, false>;
            }
            throw std::logic_error("unknown aggregation");
        };
        switch (scheme_) {
            case InteractionScheme::Edges:
                compute_fn_ = pick(std::integral_constant<InteractionScheme, InteractionScheme::Edges>{});
                break;
            case InteractionScheme::FocalGroup:
                compute_fn_ = pick(std::integral_constant<InteractionScheme, InteractionScheme::FocalGroup>{});
                break;
            case InteractionScheme::CentredGroups:
                compute_fn_ = pick(std::integral_constant<InteractionScheme, InteractionScheme::CentredGroups>{});
                break;
        }
    }

    void FitnessEvaluator::check_individual_(const Node i) const {
        if (i < 0 || i >= n_)
            throw std::out_of_range("individual " + std::to_string(i) + " is not in [0, " + std::to_string(n_) + ")");
    }

    void FitnessEvaluator::check_group_(const int64_t group) const {
        if (group < 0 || group >= nb_groups())
            throw std::out_of_range("group " + std::to_string(group) + " is not in [0, " +
                                    std::to_string(nb_groups()) + ")");
    }

    const std::vector<double> &FitnessEvaluator::all_fitness() {
        for (Node i = 0; i < n_; ++i)
            if (!cached_ || dirty_[i]) {
                fitness_[i] = (this->*compute_fn_)(i);
                dirty_[i] = 0;
            }
        return fitness_;
    }

    void FitnessEvaluator::mark_group_and_members_dirty_(const Node centre) {
        group_dirty_[centre] = 1;
        mark_dirty_(centre);
        if (scheme_ == InteractionScheme::CentredGroups)
            for (const Node j: graph_->neighbours(centre)) mark_dirty_(j);
    }

    void FitnessEvaluator::set_action(const Node v, const int64_t action) {
        check_individual_(v);
        if (action < 0 || action >= nb_actions_)
            throw std::out_of_range("action " + std::to_string(action) + " is not in [0, " +
                                    std::to_string(nb_actions_) + ")");
        set_action_unchecked(v, action);
    }

    void FitnessEvaluator::set_action_unchecked(const Node v, const int64_t action) {
        const auto old = actions_[v];
        if (old == action) return;
        actions_[v] = action;
        if (!cached_) return;// edges: fitness is recomputed on demand
        mark_dirty_(v);
        // v belongs to the group centred on itself and to those centred on its neighbours.
        --counts_[v * nb_actions_ + old];
        ++counts_[v * nb_actions_ + action];
        mark_group_and_members_dirty_(v);
        for (const Node c: graph_->neighbours(v)) {
            --counts_[c * nb_actions_ + old];
            ++counts_[c * nb_actions_ + action];
            mark_group_and_members_dirty_(c);
        }
    }

    int64_t FitnessEvaluator::group_game(const int64_t group) const {
        check_group_(group);
        return per_group_ ? group_game_[group] : 0;
    }

    void FitnessEvaluator::set_group_game(const int64_t group, const int64_t game) {
        check_group_(group);
        if (!per_group_)
            throw std::invalid_argument("built with one game for every group; pass group_games to assign games per group");
        if (game < 0 || game >= static_cast<int64_t>(games_.size()))
            throw std::out_of_range("game index " + std::to_string(game) + " is not in [0, " +
                                    std::to_string(games_.size()) + ")");
        if (group_game_[group] == game) return;
        group_game_[group] = game;
        if (scheme_ != InteractionScheme::Edges) {
            mark_group_and_members_dirty_(group);
            return;
        }
        // Both CSR entries of the edge point to the new game's table.
        const auto offset = game * nb_actions_ * nb_actions_;
        const auto &indptr = graph_->indptr();
        const auto &indices = graph_->indices();
        for (const Node end: {edge_u_[group], edge_v_[group]}) {
            const Node other = end == edge_u_[group] ? edge_v_[group] : edge_u_[group];
            const auto row = indices.begin() + indptr[end];
            const auto p = std::lower_bound(row, indices.begin() + indptr[end + 1], other) - indices.begin();
            entry_offset_[p] = offset;
        }
    }

    void FitnessEvaluator::refresh_game(const int64_t game) {
        if (game < 0 || game >= static_cast<int64_t>(games_.size()))
            throw std::out_of_range("game index " + std::to_string(game) + " is not in [0, " +
                                    std::to_string(games_.size()) + ")");
        if (scheme_ == InteractionScheme::Edges) {
            build_edge_tables_(game);
        } else {
            memo_.clear();
            for (Node c = 0; c < n_; ++c)
                if (!per_group_ || group_game_[c] == game) group_dirty_[c] = 1;
        }
        std::fill(dirty_.begin(), dirty_.end(), 1);
    }

}// namespace egttools::networks
