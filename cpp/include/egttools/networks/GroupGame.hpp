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
#ifndef EGTTOOLS_NETWORKS_GROUPGAME_HPP
#define EGTTOOLS_NETWORKS_GROUPGAME_HPP

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <egttools/Types.h>

namespace egttools::networks {

    /// N 2.2: the groups an individual plays in, on the interaction graph.
    enum class InteractionScheme {
        Edges,        ///< one group of two per neighbour (pairwise games)
        FocalGroup,   ///< the single group {i} and its neighbours
        CentredGroups ///< the groups centred on i and on each of its neighbours
    };

    /// N 3.2: how an individual's payoffs over its groups are combined into its fitness.
    enum class AggregationKind { Sum, Mean, Median, Max, Min, Custom };

    struct Aggregation {
        AggregationKind kind = AggregationKind::Mean;
        /// Used when kind == Custom: receives the payoffs of one individual (at least one).
        std::function<double(const double *, int64_t)> custom;

        static Aggregation of(AggregationKind k) { return {k, {}}; }
        static Aggregation from_function(std::function<double(const double *, int64_t)> f) {
            return {AggregationKind::Custom, std::move(f)};
        }
    };

    /// Smallest and largest payoff of a game in groups of one size (see GroupGame::payoff_bounds).
    struct PayoffBounds {
        double min;
        double max;
    };

    /**
     * @brief A game played by one group (N 3.1): the payoff of each action present, from the action
     * counts of the group (all members included). Edges are groups of two.
     *
     * A game knows nothing about the population structure; the structure and the interaction scheme
     * decide which groups form. Implementations must be pure functions of their arguments: the
     * fitness evaluator caches payoffs by group composition.
     */
    class GroupGame {
    public:
        virtual ~GroupGame() = default;

        [[nodiscard]] virtual int64_t nb_strategies() const = 0;
        /// Number of actions; by default an individual's action is its strategy.
        [[nodiscard]] virtual int64_t nb_actions() const { return nb_strategies(); }
        [[nodiscard]] virtual InteractionScheme default_scheme() const = 0;
        [[nodiscard]] virtual Aggregation default_aggregation() const = 0;

        /**
         * @brief Payoffs of a group.
         * @param counts number of members taking each action (length nb_actions()); they sum to group_size.
         * @param group_size number of members (at least 1).
         * @param out payoff of each action (length nb_actions()); only actions present are read.
         */
        virtual void group_payoffs(const int64_t *counts, int64_t group_size, double *out) const = 0;

        /// Largest number of compositions the default payoff_bounds enumerates.
        static constexpr int64_t max_enumerated_compositions = 1'000'000;

        /**
         * @brief Smallest and largest payoff that any action present can receive in a group of
         * group_size members, over every composition of the group (as group_payoffs computes them).
         *
         * The default enumerates the compositions; games override it with a closed form that
         * evaluates the extreme compositions through the same arithmetic as group_payoffs.
         * @throws std::invalid_argument if group_size < 1.
         * @throws std::domain_error if the default would enumerate more than
         *         max_enumerated_compositions compositions.
         */
        [[nodiscard]] virtual PayoffBounds payoff_bounds(int64_t group_size) const;

        [[nodiscard]] virtual std::vector<std::string> strategy_names() const;
        /// False when payoffs cannot be computed concurrently (games written in Python).
        [[nodiscard]] virtual bool thread_safe() const { return true; }
        [[nodiscard]] virtual std::string type() const { return "GroupGame"; }
    };

    /**
     * @brief Pairwise game with payoff matrix A (A[a][b]: payoff of action a against b). In a group of
     * two, a earns A[a][b] against the other member's action b; in a larger group it earns its mean
     * payoff against the other members. Default: edges, summed (accumulated payoff).
     */
    class MatrixGame final : public GroupGame {
    public:
        /// @throws std::invalid_argument unless the matrix is square, non-empty and finite.
        explicit MatrixGame(const Matrix2D &payoffs);

        [[nodiscard]] int64_t nb_strategies() const override { return static_cast<int64_t>(payoffs_.rows()); }
        [[nodiscard]] InteractionScheme default_scheme() const override { return InteractionScheme::Edges; }
        [[nodiscard]] Aggregation default_aggregation() const override { return Aggregation::of(AggregationKind::Sum); }
        void group_payoffs(const int64_t *counts, int64_t group_size, double *out) const override;
        /// Groups of one: 0. Larger groups: the extremes are reached when every other member plays
        /// one action, so they are the min and max over (a, b) of A[a][b] averaged over group_size - 1.
        [[nodiscard]] PayoffBounds payoff_bounds(int64_t group_size) const override;
        [[nodiscard]] std::string type() const override { return "MatrixGame"; }
        [[nodiscard]] const Matrix2D &payoffs() const { return payoffs_; }

    private:
        Matrix2D payoffs_;
    };

    /**
     * @brief Public goods game (Santos, Santos & Pacheco 2008): each cooperator (action 1) contributes
     * c; the contributions, multiplied by r, are shared equally by all members. With n members and
     * n_C cooperators a defector (action 0) earns r c n_C / n and a cooperator r c n_C / n - c.
     * Default: centred groups, averaged.
     */
    class PublicGoodsGame final : public GroupGame {
    public:
        /// @throws std::invalid_argument for a negative or non-finite r or c.
        PublicGoodsGame(double multiplication_factor, double cost);

        [[nodiscard]] int64_t nb_strategies() const override { return 2; }
        [[nodiscard]] InteractionScheme default_scheme() const override { return InteractionScheme::CentredGroups; }
        [[nodiscard]] Aggregation default_aggregation() const override { return Aggregation::of(AggregationKind::Mean); }
        void group_payoffs(const int64_t *counts, int64_t group_size, double *out) const override;
        /// Payoffs grow with n_C: a defector (n_C in [0, n - 1]) and a cooperator (n_C in [1, n])
        /// reach their extremes at the ends of these ranges.
        [[nodiscard]] PayoffBounds payoff_bounds(int64_t group_size) const override;
        [[nodiscard]] std::vector<std::string> strategy_names() const override { return {"Defect", "Cooperate"}; }
        [[nodiscard]] std::string type() const override { return "PublicGoodsGame"; }

    private:
        /// The defector's payoff r c n_C / n, shared by group_payoffs and payoff_bounds.
        [[nodiscard]] double share_(int64_t nb_cooperators, int64_t group_size) const;
        double r_, c_;
    };

    /**
     * @brief Collective-risk dilemma (Santos & Pacheco 2011): a group with at least M cooperators
     * (action 1) succeeds. Defectors (action 0) earn b on success and b (1 - risk) on failure;
     * cooperators earn the defectors' payoff minus c b. Default: centred groups, averaged.
     */
    class CollectiveRiskGame final : public GroupGame {
    public:
        /// @throws std::invalid_argument for a negative endowment or cost, risk outside [0, 1] or M < 0.
        CollectiveRiskGame(double endowment, double cost, double risk, int64_t min_nb_cooperators);

        [[nodiscard]] int64_t nb_strategies() const override { return 2; }
        [[nodiscard]] InteractionScheme default_scheme() const override { return InteractionScheme::CentredGroups; }
        [[nodiscard]] Aggregation default_aggregation() const override { return Aggregation::of(AggregationKind::Mean); }
        void group_payoffs(const int64_t *counts, int64_t group_size, double *out) const override;
        /// Over the outcomes (success, failure) each action can meet in a group of this size: a
        /// defector sees n_C in [0, n - 1], a cooperator n_C in [1, n].
        [[nodiscard]] PayoffBounds payoff_bounds(int64_t group_size) const override;
        [[nodiscard]] std::vector<std::string> strategy_names() const override { return {"Defect", "Cooperate"}; }
        [[nodiscard]] std::string type() const override { return "CollectiveRiskGame"; }

    private:
        /// Payoffs of a defector and a cooperator, shared by group_payoffs and payoff_bounds.
        [[nodiscard]] double defector_(bool success) const;
        [[nodiscard]] double cooperator_(bool success) const;
        double endowment_, cost_, risk_;
        int64_t min_nb_cooperators_;
    };

}// namespace egttools::networks

#endif// EGTTOOLS_NETWORKS_GROUPGAME_HPP
