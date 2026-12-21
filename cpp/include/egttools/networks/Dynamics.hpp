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
#ifndef EGTTOOLS_NETWORKS_DYNAMICS_HPP
#define EGTTOOLS_NETWORKS_DYNAMICS_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <egttools/Types.h>
#include <egttools/networks/FitnessEvaluator.hpp>
#include <egttools/networks/Graph.hpp>

namespace egttools::networks {

    /// N 4.1 - N 4.3, M 2.1 - M 2.2: what an individual adopts when it updates.
    enum class UpdateRule { PairwiseComparison, LinearProportional, DeathBirth, BirthDeath };

    /// N 4.4: which individuals update at once.
    struct Schedule {
        enum class Kind { Asynchronous, Synchronous, Partial } kind = Kind::Asynchronous;
        double rate = 1.0;// Partial: each individual updates independently with this probability

        static Schedule asynchronous() { return {Kind::Asynchronous, 1.0}; }
        static Schedule synchronous() { return {Kind::Synchronous, 1.0}; }
        /// @throws std::invalid_argument unless rate is in (0, 1].
        static Schedule partial(double rate);
    };

    struct RuleParameters {
        double beta = 1.0;///< intensity of selection
        double mu = 0.0;  ///< mutation probability (N 4.5)
        /// Payoff scale D of the linear-proportional rule (N 4.3); default: the games' payoff range.
        std::optional<double> lp_scale = std::nullopt;
    };

    /**
     * @brief Mutable state of one simulated chain: the strategies, and for birth-death the sum tree
     * of reproductive weights.
     */
    struct ChainState {
        std::vector<int64_t> strategies;
        // Birth-death: weights w_j = exp(beta (f_j - reference)) in a binary sum tree (leaves from
        // offset), rebuilt when a fitness rises far above the reference.
        std::vector<double> tree;
        int64_t leaves = 0;
        double reference = 0.0;
        bool tree_valid = false;
        std::vector<int64_t> pending;// strategies decided in a synchronous update
    };

    /**
     * @brief An update rule applied under a schedule on a population structure (N 4).
     *
     * The same helpers give the individual distribution r_i(s), the exact one-update kernel, the
     * gradient of selection (N 5.1) and the sampler, so these cannot disagree. Role models, parents
     * and offspring come from the replacement graph; fitness comes from a FitnessEvaluator kernel
     * (FitnessEvaluator::dispatch), whose actions are the strategies.
     */
    class Dynamics {
    public:
        /**
         * @param evaluator the fitness evaluator the dynamics is configured from: the structure, the
         *        interaction scheme (how far a change of strategy reaches: distance 1 for edges and
         *        focal groups, 2 for centred groups), the aggregation and the games (the
         *        linear-proportional scale). They are read here once; the dynamics keeps no reference
         *        to the evaluator, and runs on any evaluator built from the same configuration.
         * @param nb_strategies number of strategies (strategies may differ from actions).
         * @throws std::invalid_argument for birth-death with a schedule other than asynchronous, a
         *         negative beta, mu outside [0, 1], a non-positive lp_scale, fewer than 1 strategy, or
         *         a linear-proportional rule with a custom aggregation (or games whose payoff range
         *         cannot be computed) and no lp_scale.
         */
        Dynamics(const FitnessEvaluator &evaluator, UpdateRule rule, Schedule schedule, RuleParameters parameters,
                 int64_t nb_strategies);

        [[nodiscard]] UpdateRule rule() const { return rule_; }
        [[nodiscard]] const Schedule &schedule() const { return schedule_; }
        [[nodiscard]] const RuleParameters &parameters() const { return parameters_; }
        [[nodiscard]] int64_t nb_strategies() const { return k_; }
        [[nodiscard]] int64_t population_size() const { return n_; }
        /// N 4.3: the payoff scale D in use (the explicit lp_scale, or the games' payoff range).
        [[nodiscard]] double lp_scale() const { return lp_scale_; }
        /// N 4.3: number of payoffs summed into each individual's fitness (1 unless summed).
        [[nodiscard]] const std::vector<double> &lp_counts() const { return lp_count_; }

        /// N 4.1: r_i(s) for s != x_i into out (length k; out[x_i] = 0). Individual rules only.
        template<class Fit>
        void individual_rule(Fit &fit, const std::vector<int64_t> &x, Node i, double *out) const;

        /// Exact kernel K[i * k + s]: probability that individual i switches to s in one update.
        template<class Fit>
        void kernel(Fit &fit, const std::vector<int64_t> &x, std::vector<double> &out) const;

        /// N 5.1: expected change of the strategy counts in one update.
        template<class Fit>
        Vector gradient(Fit &fit, const std::vector<int64_t> &x) const;

        /// One update (an elementary step when asynchronous, the whole population otherwise),
        /// applied to state.strategies and to the evaluator through fit.set_action.
        template<class Fit, class Rng>
        void update(Fit &fit, ChainState &state, Rng &rng) const;

        /// Invalidate the birth-death weights (after strategies were changed outside update()).
        static void reset(ChainState &state) { state.tree_valid = false; }

    private:
        template<class Fit>
        double adopt_probability_(Fit &fit, const std::vector<int64_t> &x, Node i, Node j) const;
        template<class Fit, class Rng>
        int64_t sample_individual_(Fit &fit, const std::vector<int64_t> &x, Node i, Rng &rng) const;
        template<class Rng>
        int64_t mutant_(int64_t current, Rng &rng) const;
        template<class Fit>
        void rebuild_tree_(Fit &fit, ChainState &state) const;
        void set_leaf_(ChainState &state, Node j, double weight) const;
        template<class Fit>
        void apply_(Fit &fit, ChainState &state, Node i, int64_t s) const;
        void init_linear_proportional_(const FitnessEvaluator &evaluator);

        std::shared_ptr<const Structure> structure_;
        const CSRGraph *replacement_;
        const CSRGraph *interaction_;
        UpdateRule rule_;
        Schedule schedule_;
        RuleParameters parameters_;
        int64_t k_, n_;
        int radius_;
        // N 4.3: p = min(1, (f_j - f_i) / (max(n_i, n_j) D)), n_i and D fixed at construction.
        std::vector<double> lp_count_;
        double lp_scale_ = 1.0;
    };

    // ------------------------------------------------------------------
    // Implementation (header-only: the loops run inside FitnessEvaluator::dispatch)
    // ------------------------------------------------------------------

    inline Schedule Schedule::partial(const double rate) {
        if (!(rate > 0.0 && rate <= 1.0)) throw std::invalid_argument("the update rate must be in (0, 1]");
        return {Kind::Partial, rate};
    }

    inline Dynamics::Dynamics(const FitnessEvaluator &evaluator, const UpdateRule rule, const Schedule schedule,
                              const RuleParameters parameters, const int64_t nb_strategies)
        : structure_(evaluator.structure()), rule_(rule), schedule_(schedule), parameters_(parameters), k_(nb_strategies) {
        replacement_ = &structure_->replacement();
        interaction_ = &structure_->interaction();
        n_ = structure_->population_size();
        if (k_ < 1) throw std::invalid_argument("there must be at least one strategy");
        if (!(parameters_.beta >= 0.0) || !std::isfinite(parameters_.beta)) throw std::invalid_argument("beta must be >= 0");
        if (!(parameters_.mu >= 0.0 && parameters_.mu <= 1.0)) throw std::invalid_argument("mu must be in [0, 1]");
        if (parameters_.lp_scale && !(*parameters_.lp_scale > 0.0 && std::isfinite(*parameters_.lp_scale)))
            throw std::invalid_argument("lp_scale must be > 0");
        if (rule_ == UpdateRule::BirthDeath && schedule_.kind != Schedule::Kind::Asynchronous)
            throw std::invalid_argument("birth-death is a reproduction event and is only defined asynchronously");
        radius_ = evaluator.scheme() == InteractionScheme::CentredGroups ? 2 : 1;
        if (rule_ == UpdateRule::LinearProportional) init_linear_proportional_(evaluator);
    }

    inline void Dynamics::init_linear_proportional_(const FitnessEvaluator &evaluator) {
        const auto scheme = evaluator.scheme();
        const auto kind = evaluator.aggregation_kind();
        const bool summed = kind == AggregationKind::Sum;
        // n_i: payoffs summed into i's fitness (groups on the interaction graph); 1 otherwise.
        lp_count_.assign(static_cast<size_t>(n_), 1.0);
        if (summed && scheme != InteractionScheme::FocalGroup)
            for (Node i = 0; i < n_; ++i)
                lp_count_[static_cast<size_t>(i)] = static_cast<double>(interaction_->degree(i)) +
                                                    (scheme == InteractionScheme::CentredGroups ? 1.0 : 0.0);
        if (parameters_.lp_scale) {
            lp_scale_ = *parameters_.lp_scale;
            return;
        }
        if (kind == AggregationKind::Custom)
            throw std::invalid_argument("the linear-proportional rule needs an explicit lp_scale with a custom aggregation");
        // D: the payoff range over every game and every group size that occurs.
        std::vector<char> size_seen;
        bool isolated = false;
        for (Node c = 0; c < n_; ++c) {
            const auto degree = interaction_->degree(c);
            isolated = isolated || degree == 0;
            const auto size = scheme == InteractionScheme::Edges ? (degree > 0 ? 2 : 0) : degree + 1;
            if (size == 0) continue;
            if (static_cast<int64_t>(size_seen.size()) <= size) size_seen.resize(static_cast<size_t>(size + 1), 0);
            size_seen[static_cast<size_t>(size)] = 1;
        }
        double low = std::numeric_limits<double>::infinity(), high = -std::numeric_limits<double>::infinity();
        for (const auto &game: evaluator.games())
            for (int64_t size = 1; size < static_cast<int64_t>(size_seen.size()); ++size) {
                if (!size_seen[static_cast<size_t>(size)]) continue;
                PayoffBounds bounds{};
                try {
                    bounds = game->payoff_bounds(size);
                } catch (const std::domain_error &e) {
                    throw std::invalid_argument(std::string(e.what()) +
                                                "; give the linear-proportional rule an explicit lp_scale");
                }
                low = std::min(low, bounds.min);
                high = std::max(high, bounds.max);
            }
        // Sums over different numbers of groups compare n_j payoffs with n_i payoffs, so 0 must be in
        // the range; an individual in no group (isolated, on edges) has fitness 0.
        if (summed || (scheme == InteractionScheme::Edges && isolated) || !(low <= high)) {
            low = std::min(low, 0.0);
            high = std::max(high, 0.0);
        }
        const double range = high - low;
        if (!std::isfinite(range))
            throw std::invalid_argument("the games' payoff range is not finite; give the linear-proportional rule an explicit lp_scale");
        // A zero range means equal fitness everywhere, where the rule never divides; any D works.
        lp_scale_ = range > 0.0 ? range : 1.0;
    }

    template<class Fit>
    double Dynamics::adopt_probability_(Fit &fit, const std::vector<int64_t> & /*x*/, const Node i, const Node j) const {
        const double fi = fit.fitness(i), fj = fit.fitness(j);
        if (rule_ == UpdateRule::PairwiseComparison)// N 4.2, PC 3.1
            return 1.0 / (1.0 + std::exp(-parameters_.beta * (fj - fi)));
        // N 4.3
        if (fj <= fi) return 0.0;
        // n_i, n_j >= 1 whenever f_j > f_i (an individual in no group has fitness 0, and so does every
        // individual when no one is in a group).
        const double scale = std::max(lp_count_[static_cast<size_t>(i)], lp_count_[static_cast<size_t>(j)]) * lp_scale_;
        return std::min(1.0, (fj - fi) / scale);
    }

    template<class Fit>
    void Dynamics::individual_rule(Fit &fit, const std::vector<int64_t> &x, const Node i, double *out) const {
        std::fill(out, out + k_, 0.0);
        const auto neighbours = replacement_->neighbours(i);
        const double keep = 1.0 - parameters_.mu;
        if (!neighbours.empty()) {
            if (rule_ == UpdateRule::DeathBirth) {// M 2.2: a neighbour reproduces with probability w_j / sum w
                double top = -std::numeric_limits<double>::infinity();
                for (const Node j: neighbours) top = std::max(top, fit.fitness(j));
                double total = 0.0;
                for (const Node j: neighbours) total += std::exp(parameters_.beta * (fit.fitness(j) - top));
                for (const Node j: neighbours)
                    if (x[j] != x[i]) out[x[j]] += keep * std::exp(parameters_.beta * (fit.fitness(j) - top)) / total;
            } else if (rule_ == UpdateRule::BirthDeath) {
                throw std::logic_error("birth-death is an event rule, not an individual rule");
            } else {// N 4.2, N 4.3: a neighbour chosen uniformly, adopted with the rule's probability
                const double share = keep / static_cast<double>(neighbours.size());
                for (const Node j: neighbours)
                    if (x[j] != x[i]) out[x[j]] += share * adopt_probability_(fit, x, i, j);
            }
        }
        if (k_ > 1)// N 4.5
            for (int64_t s = 0; s < k_; ++s)
                if (s != x[i]) out[s] += parameters_.mu / static_cast<double>(k_ - 1);
    }

    template<class Fit>
    void Dynamics::kernel(Fit &fit, const std::vector<int64_t> &x, std::vector<double> &out) const {
        out.assign(static_cast<size_t>(n_ * k_), 0.0);
        if (rule_ == UpdateRule::BirthDeath) {// M 2.1
            double top = -std::numeric_limits<double>::infinity();
            for (Node j = 0; j < n_; ++j) top = std::max(top, fit.fitness(j));
            std::vector<double> w(static_cast<size_t>(n_));
            double total = 0.0;
            for (Node j = 0; j < n_; ++j) total += (w[j] = std::exp(parameters_.beta * (fit.fitness(j) - top)));
            for (Node j = 0; j < n_; ++j) {
                const auto neighbours = replacement_->neighbours(j);
                if (neighbours.empty()) continue;
                const double p_replace = w[j] / total / static_cast<double>(neighbours.size());
                for (const Node i: neighbours) {
                    if (x[j] != x[i]) out[i * k_ + x[j]] += (1.0 - parameters_.mu) * p_replace;
                    if (k_ > 1)
                        for (int64_t s = 0; s < k_; ++s)
                            if (s != x[i]) out[i * k_ + s] += parameters_.mu * p_replace / static_cast<double>(k_ - 1);
                }
            }
            return;
        }
        const double factor = schedule_.kind == Schedule::Kind::Asynchronous ? 1.0 / static_cast<double>(n_)
                                                                                : schedule_.rate;
        for (Node i = 0; i < n_; ++i) {
            individual_rule(fit, x, i, &out[i * k_]);
            for (int64_t s = 0; s < k_; ++s) out[i * k_ + s] *= factor;
        }
    }

    template<class Fit>
    Vector Dynamics::gradient(Fit &fit, const std::vector<int64_t> &x) const {
        std::vector<double> k_matrix;
        kernel(fit, x, k_matrix);
        Vector g = Vector::Zero(k_);
        for (Node i = 0; i < n_; ++i)
            for (int64_t s = 0; s < k_; ++s) {
                if (s == x[i]) continue;
                g(s) += k_matrix[i * k_ + s];
                g(x[i]) -= k_matrix[i * k_ + s];
            }
        return g;
    }

    template<class Rng>
    int64_t Dynamics::mutant_(const int64_t current, Rng &rng) const {
        // uniformly among the k - 1 other strategies
        auto s = std::uniform_int_distribution<int64_t>(0, k_ - 2)(rng);
        return s >= current ? s + 1 : s;
    }

    template<class Fit, class Rng>
    int64_t Dynamics::sample_individual_(Fit &fit, const std::vector<int64_t> &x, const Node i, Rng &rng) const {
        // A draw from r_i (with the stay probability), by the rule's own procedure.
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        if (k_ > 1 && parameters_.mu > 0.0 && uniform(rng) < parameters_.mu) return mutant_(x[i], rng);
        const auto neighbours = replacement_->neighbours(i);
        if (neighbours.empty()) return x[i];
        if (rule_ == UpdateRule::DeathBirth) {
            double top = -std::numeric_limits<double>::infinity();
            for (const Node j: neighbours) top = std::max(top, fit.fitness(j));
            double total = 0.0;
            for (const Node j: neighbours) total += std::exp(parameters_.beta * (fit.fitness(j) - top));
            double target = uniform(rng) * total;
            for (const Node j: neighbours) {
                target -= std::exp(parameters_.beta * (fit.fitness(j) - top));
                if (target <= 0.0) return x[j];
            }
            return x[neighbours[neighbours.size() - 1]];
        }
        const Node j = neighbours[std::uniform_int_distribution<int64_t>(0, neighbours.size() - 1)(rng)];
        if (x[j] == x[i]) return x[i];
        return uniform(rng) < adopt_probability_(fit, x, i, j) ? x[j] : x[i];
    }

    inline void Dynamics::set_leaf_(ChainState &state, Node j, const double weight) const {
        auto pos = state.leaves + j;
        state.tree[pos] = weight;
        for (pos /= 2; pos >= 1; pos /= 2) state.tree[pos] = state.tree[2 * pos] + state.tree[2 * pos + 1];
    }

    template<class Fit>
    void Dynamics::rebuild_tree_(Fit &fit, ChainState &state) const {
        state.leaves = 1;
        while (state.leaves < n_) state.leaves *= 2;
        state.tree.assign(static_cast<size_t>(2 * state.leaves), 0.0);
        double top = -std::numeric_limits<double>::infinity();
        for (Node j = 0; j < n_; ++j) top = std::max(top, fit.fitness(j));
        state.reference = top;
        for (Node j = 0; j < n_; ++j)
            state.tree[state.leaves + j] = std::exp(parameters_.beta * (fit.fitness(j) - top));
        for (auto pos = state.leaves - 1; pos >= 1; --pos) state.tree[pos] = state.tree[2 * pos] + state.tree[2 * pos + 1];
        state.tree_valid = true;
    }

    template<class Fit>
    void Dynamics::apply_(Fit &fit, ChainState &state, const Node i, const int64_t s) const {
        if (state.strategies[i] == s) return;
        state.strategies[i] = s;
        fit.set_action(i, s);
        if (rule_ != UpdateRule::BirthDeath || !state.tree_valid) return;
        // Weights of everyone whose fitness depends on i (within the interaction radius).
        std::vector<Node> affected{i};
        for (const Node j: interaction_->neighbours(i)) affected.push_back(j);
        if (radius_ == 2) {
            const auto first_ring = affected.size();
            for (size_t m = 1; m < first_ring; ++m)
                for (const Node l: interaction_->neighbours(affected[m])) affected.push_back(l);
        }
        // Far above the reference the weights would overflow: rebuild against the new maximum.
        const double limit = parameters_.beta > 0.0 ? 600.0 / parameters_.beta : std::numeric_limits<double>::infinity();
        for (const Node j: affected)
            if (fit.fitness(j) - state.reference > limit) {
                rebuild_tree_(fit, state);
                return;
            }
        for (const Node j: affected) set_leaf_(state, j, std::exp(parameters_.beta * (fit.fitness(j) - state.reference)));
    }

    template<class Fit, class Rng>
    void Dynamics::update(Fit &fit, ChainState &state, Rng &rng) const {
        auto &x = state.strategies;
        if (schedule_.kind == Schedule::Kind::Asynchronous) {
            if (rule_ == UpdateRule::BirthDeath) {// M 2.1: parent by weight, offspring replaces a neighbour
                if (!state.tree_valid) rebuild_tree_(fit, state);
                std::uniform_real_distribution<double> uniform(0.0, 1.0);
                double target = uniform(rng) * state.tree[1];
                int64_t pos = 1;
                while (pos < state.leaves) {
                    pos *= 2;
                    if (target >= state.tree[pos]) {
                        target -= state.tree[pos];
                        ++pos;
                    }
                }
                const Node parent = std::min<Node>(pos - state.leaves, n_ - 1);
                const auto neighbours = replacement_->neighbours(parent);
                if (neighbours.empty()) return;
                const Node i = neighbours[std::uniform_int_distribution<int64_t>(0, neighbours.size() - 1)(rng)];
                int64_t s = x[parent];
                if (k_ > 1 && parameters_.mu > 0.0 && uniform(rng) < parameters_.mu) s = mutant_(x[i], rng);
                apply_(fit, state, i, s);
                return;
            }
            const Node i = std::uniform_int_distribution<Node>(0, n_ - 1)(rng);
            apply_(fit, state, i, sample_individual_(fit, x, i, rng));
            return;
        }
        // Synchronous or partial: decide everyone from the same configuration, then apply.
        state.pending.assign(x.begin(), x.end());
        std::uniform_real_distribution<double> uniform(0.0, 1.0);
        for (Node i = 0; i < n_; ++i)
            if (schedule_.kind == Schedule::Kind::Synchronous || uniform(rng) < schedule_.rate)
                state.pending[i] = sample_individual_(fit, x, i, rng);
        for (Node i = 0; i < n_; ++i) apply_(fit, state, i, state.pending[i]);
    }

}// namespace egttools::networks

#endif// EGTTOOLS_NETWORKS_DYNAMICS_HPP
