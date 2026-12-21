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
#include <egttools/networks/GroupGame.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace egttools::networks {

    std::vector<std::string> GroupGame::strategy_names() const {
        std::vector<std::string> names;
        for (int64_t s = 0; s < nb_strategies(); ++s) names.push_back(std::to_string(s));
        return names;
    }

    namespace {
        void check_group_size(const int64_t group_size) {
            if (group_size < 1) throw std::invalid_argument("a group has at least one member");
        }

        /// Number of compositions of n members into k actions, C(n + k - 1, k - 1), or limit + 1
        /// as soon as it exceeds limit.
        int64_t nb_compositions(const int64_t n, const int64_t k, const int64_t limit) {
            double value = 1.0;// C(n + j, j) for j = 0 .. k - 1, exact while it stays below limit
            for (int64_t j = 1; j < k; ++j) {
                value = value * static_cast<double>(n + j) / static_cast<double>(j);
                if (value > static_cast<double>(limit)) return limit + 1;
            }
            return static_cast<int64_t>(std::llround(value));
        }
    }// namespace

    PayoffBounds GroupGame::payoff_bounds(const int64_t group_size) const {
        check_group_size(group_size);
        const auto k = nb_actions();
        if (nb_compositions(group_size, k, max_enumerated_compositions) > max_enumerated_compositions)
            throw std::domain_error("too many group compositions to bound the payoffs of " + type() +
                                    " in groups of " + std::to_string(group_size));
        PayoffBounds bounds{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
        std::vector<int64_t> counts(static_cast<size_t>(k), 0);
        std::vector<double> out(static_cast<size_t>(k), 0.0);
        // Every composition in turn: counts[0] takes what is left after counts[1..k-1], which run
        // through all their values like an odometer.
        counts[0] = group_size;
        while (true) {
            group_payoffs(counts.data(), group_size, out.data());
            for (int64_t a = 0; a < k; ++a)
                if (counts[a] > 0) {
                    bounds.min = std::min(bounds.min, out[a]);
                    bounds.max = std::max(bounds.max, out[a]);
                }
            int64_t j = 1;
            while (j < k && counts[0] == 0) {// carry: counts[j] goes back to 0, its units to counts[0]
                counts[0] += counts[j];
                counts[j] = 0;
                ++j;
            }
            if (j >= k) break;
            --counts[0];
            ++counts[j];
        }
        return bounds;
    }

    MatrixGame::MatrixGame(const Matrix2D &payoffs) : payoffs_(payoffs) {
        if (payoffs_.rows() == 0 || payoffs_.rows() != payoffs_.cols())
            throw std::invalid_argument("the payoff matrix must be square and non-empty");
        if (!payoffs_.allFinite()) throw std::invalid_argument("the payoff matrix must be finite");
    }

    void MatrixGame::group_payoffs(const int64_t *counts, const int64_t group_size, double *out) const {
        const auto k = static_cast<int64_t>(payoffs_.rows());
        if (group_size < 2) {// a group of one has no co-players
            for (int64_t a = 0; a < k; ++a) out[a] = 0.0;
            return;
        }
        const double others = static_cast<double>(group_size - 1);
        for (int64_t a = 0; a < k; ++a) {
            if (counts[a] == 0) continue;
            double total = 0.0;
            for (int64_t b = 0; b < k; ++b)
                total += payoffs_(a, b) * static_cast<double>(counts[b] - (a == b ? 1 : 0));
            out[a] = total / others;
        }
    }

    PayoffBounds MatrixGame::payoff_bounds(const int64_t group_size) const {
        check_group_size(group_size);
        if (group_size < 2) return {0.0, 0.0};
        // group_payoffs for a against n - 1 members playing b: the other terms of its sum are exact
        // zeros, so it computes (A[a][b] (n - 1)) / (n - 1), evaluated here the same way.
        const double others = static_cast<double>(group_size - 1);
        PayoffBounds bounds{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
        for (Eigen::Index a = 0; a < payoffs_.rows(); ++a)
            for (Eigen::Index b = 0; b < payoffs_.cols(); ++b) {
                const double value = payoffs_(a, b) * others / others;
                bounds.min = std::min(bounds.min, value);
                bounds.max = std::max(bounds.max, value);
            }
        return bounds;
    }

    PublicGoodsGame::PublicGoodsGame(const double multiplication_factor, const double cost)
        : r_(multiplication_factor), c_(cost) {
        if (!(std::isfinite(r_) && r_ >= 0)) throw std::invalid_argument("the multiplication factor must be >= 0");
        if (!(std::isfinite(c_) && c_ >= 0)) throw std::invalid_argument("the cost must be >= 0");
    }

    double PublicGoodsGame::share_(const int64_t nb_cooperators, const int64_t group_size) const {
        return r_ * c_ * static_cast<double>(nb_cooperators) / static_cast<double>(group_size);
    }

    void PublicGoodsGame::group_payoffs(const int64_t *counts, const int64_t group_size, double *out) const {
        const double share = share_(counts[1], group_size);
        out[0] = share;
        out[1] = share - c_;
    }

    PayoffBounds PublicGoodsGame::payoff_bounds(const int64_t group_size) const {
        check_group_size(group_size);
        // share_ does not decrease with n_C (r, c >= 0, and rounding is monotone), so each action's
        // extremes are at the ends of its range of n_C.
        const double defector_min = share_(0, group_size), defector_max = share_(group_size - 1, group_size);
        const double cooperator_min = share_(1, group_size) - c_, cooperator_max = share_(group_size, group_size) - c_;
        return {std::min(defector_min, cooperator_min), std::max(defector_max, cooperator_max)};
    }

    CollectiveRiskGame::CollectiveRiskGame(const double endowment, const double cost, const double risk,
                                           const int64_t min_nb_cooperators)
        : endowment_(endowment), cost_(cost), risk_(risk), min_nb_cooperators_(min_nb_cooperators) {
        if (!(std::isfinite(endowment_) && endowment_ >= 0)) throw std::invalid_argument("the endowment must be >= 0");
        if (!(std::isfinite(cost_) && cost_ >= 0)) throw std::invalid_argument("the cost must be >= 0");
        if (!(risk_ >= 0 && risk_ <= 1)) throw std::invalid_argument("the risk must be in [0, 1]");
        if (min_nb_cooperators_ < 0) throw std::invalid_argument("min_nb_cooperators must be >= 0");
    }

    double CollectiveRiskGame::defector_(const bool success) const {
        return success ? endowment_ : endowment_ * (1 - risk_);
    }

    double CollectiveRiskGame::cooperator_(const bool success) const { return defector_(success) - cost_ * endowment_; }

    void CollectiveRiskGame::group_payoffs(const int64_t *counts, int64_t /*group_size*/, double *out) const {
        const bool success = counts[1] >= min_nb_cooperators_;
        out[0] = defector_(success);
        out[1] = cooperator_(success);
    }

    PayoffBounds CollectiveRiskGame::payoff_bounds(const int64_t group_size) const {
        check_group_size(group_size);
        const auto m = min_nb_cooperators_;
        PayoffBounds bounds{std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity()};
        const auto include = [&](const double value) {
            bounds.min = std::min(bounds.min, value);
            bounds.max = std::max(bounds.max, value);
        };
        // A defector sees n_C in [0, n - 1]: success if n - 1 >= M, failure if 0 < M.
        if (group_size - 1 >= m) include(defector_(true));
        if (m > 0) include(defector_(false));
        // A cooperator sees n_C in [1, n]: success if n >= M, failure if 1 < M.
        if (group_size >= m) include(cooperator_(true));
        if (m > 1) include(cooperator_(false));
        return bounds;
    }

}// namespace egttools::networks
