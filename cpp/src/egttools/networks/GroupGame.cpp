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

#include <cmath>
#include <stdexcept>

namespace egttools::networks {

    std::vector<std::string> GroupGame::strategy_names() const {
        std::vector<std::string> names;
        for (int64_t s = 0; s < nb_strategies(); ++s) names.push_back(std::to_string(s));
        return names;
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

    PublicGoodsGame::PublicGoodsGame(const double multiplication_factor, const double cost)
        : r_(multiplication_factor), c_(cost) {
        if (!(std::isfinite(r_) && r_ >= 0)) throw std::invalid_argument("the multiplication factor must be >= 0");
        if (!(std::isfinite(c_) && c_ >= 0)) throw std::invalid_argument("the cost must be >= 0");
    }

    void PublicGoodsGame::group_payoffs(const int64_t *counts, const int64_t group_size, double *out) const {
        const double share = r_ * c_ * static_cast<double>(counts[1]) / static_cast<double>(group_size);
        out[0] = share;
        out[1] = share - c_;
    }

    CollectiveRiskGame::CollectiveRiskGame(const double endowment, const double cost, const double risk,
                                           const int64_t min_nb_cooperators)
        : endowment_(endowment), cost_(cost), risk_(risk), min_nb_cooperators_(min_nb_cooperators) {
        if (!(std::isfinite(endowment_) && endowment_ >= 0)) throw std::invalid_argument("the endowment must be >= 0");
        if (!(std::isfinite(cost_) && cost_ >= 0)) throw std::invalid_argument("the cost must be >= 0");
        if (!(risk_ >= 0 && risk_ <= 1)) throw std::invalid_argument("the risk must be in [0, 1]");
        if (min_nb_cooperators_ < 0) throw std::invalid_argument("min_nb_cooperators must be >= 0");
    }

    void CollectiveRiskGame::group_payoffs(const int64_t *counts, int64_t /*group_size*/, double *out) const {
        const double defector = counts[1] >= min_nb_cooperators_ ? endowment_ : endowment_ * (1 - risk_);
        out[0] = defector;
        out[1] = defector - cost_ * endowment_;
    }

}// namespace egttools::networks
