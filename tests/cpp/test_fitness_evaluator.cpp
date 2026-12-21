// Fitness evaluator (networks/FitnessEvaluator.hpp). The Python tests compare it with the reference
// transcription; these check, under the sanitizers, that incremental updates of actions and game
// assignments give exactly what a newly built evaluator gives, for every scheme and aggregation.
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <egttools/networks/FitnessEvaluator.hpp>

using namespace egttools::networks;

namespace {
    std::shared_ptr<const Structure> random_structure(const int64_t n, const int64_t extra, std::mt19937_64 &rng) {
        std::vector<std::pair<Node, Node>> edges;
        std::vector<std::vector<bool>> used(n, std::vector<bool>(n, false));
        for (Node i = 1; i < n; ++i) {// a random tree keeps it connected
            const Node j = std::uniform_int_distribution<Node>(0, i - 1)(rng);
            edges.emplace_back(j, i);
            used[i][j] = used[j][i] = true;
        }
        for (int64_t e = 0; e < extra; ++e) {
            const Node u = std::uniform_int_distribution<Node>(0, n - 1)(rng);
            const Node v = std::uniform_int_distribution<Node>(0, n - 1)(rng);
            if (u == v || used[u][v]) continue;
            edges.emplace_back(u, v);
            used[u][v] = used[v][u] = true;
        }
        return std::make_shared<const Structure>(std::make_shared<const CSRGraph>(CSRGraph::from_edges(n, edges)));
    }

    std::vector<int64_t> random_actions(const int64_t n, const int64_t k, std::mt19937_64 &rng) {
        std::vector<int64_t> actions(n);
        for (auto &a: actions) a = std::uniform_int_distribution<int64_t>(0, k - 1)(rng);
        return actions;
    }
}// namespace

TEST_CASE("incremental fitness equals a fresh evaluation", "[networks][fitness]") {
    std::mt19937_64 rng(3610063510ULL);
    const auto structure = random_structure(30, 40, rng);
    egttools::Matrix2D a(3, 3);
    a << 0.0, -1.0, 2.0, 1.5, 0.5, -0.5, -2.0, 3.0, 1.0;
    const std::vector<std::shared_ptr<const GroupGame>> games{std::make_shared<const MatrixGame>(a)};
    for (const auto scheme: {InteractionScheme::Edges, InteractionScheme::FocalGroup, InteractionScheme::CentredGroups}) {
        for (const auto kind: {AggregationKind::Sum, AggregationKind::Mean, AggregationKind::Median,
                               AggregationKind::Max, AggregationKind::Min}) {
            auto actions = random_actions(30, 3, rng);
            FitnessEvaluator evaluator(structure, games, actions, scheme, Aggregation::of(kind));
            for (int step = 0; step < 3000; ++step) {
                const Node i = std::uniform_int_distribution<Node>(0, 29)(rng);
                const int64_t action = std::uniform_int_distribution<int64_t>(0, 2)(rng);
                evaluator.set_action(i, action);
                actions[i] = action;
                if (step % 5 == 0) static_cast<void>(evaluator.fitness(std::uniform_int_distribution<Node>(0, 29)(rng)));
            }
            FitnessEvaluator fresh(structure, games, actions, scheme, Aggregation::of(kind));
            CHECK(evaluator.all_fitness() == fresh.all_fitness());
        }
    }
}

TEST_CASE("games assigned per group: incremental equals fresh", "[networks][fitness][environment]") {
    std::mt19937_64 rng(42);
    const auto structure = random_structure(25, 30, rng);
    const std::vector<std::shared_ptr<const GroupGame>> games{
            std::make_shared<const CollectiveRiskGame>(1.0, 0.1, 0.9, 2),
            std::make_shared<const CollectiveRiskGame>(1.0, 0.1, 0.4, 4),
            std::make_shared<const PublicGoodsGame>(3.0, 1.0)};
    for (const auto scheme: {InteractionScheme::Edges, InteractionScheme::CentredGroups}) {
        for (const bool memoize: {false, true}) {
            auto actions = random_actions(25, 2, rng);
            FitnessEvaluator probe(structure, {games[0]}, actions, scheme);
            std::vector<int64_t> assignment(static_cast<size_t>(probe.nb_groups()));
            for (auto &g: assignment) g = std::uniform_int_distribution<int64_t>(0, 2)(rng);
            FitnessEvaluator evaluator(structure, games, actions, scheme, Aggregation::of(AggregationKind::Mean),
                                       assignment, memoize);
            for (int step = 0; step < 2000; ++step) {
                if (step % 2 == 0) {
                    const auto g = std::uniform_int_distribution<int64_t>(0, probe.nb_groups() - 1)(rng);
                    const auto game = std::uniform_int_distribution<int64_t>(0, 2)(rng);
                    evaluator.set_group_game(g, game);
                    assignment[g] = game;
                } else {
                    const Node i = std::uniform_int_distribution<Node>(0, 24)(rng);
                    const int64_t action = std::uniform_int_distribution<int64_t>(0, 1)(rng);
                    evaluator.set_action(i, action);
                    actions[i] = action;
                }
            }
            FitnessEvaluator fresh(structure, games, actions, scheme, Aggregation::of(AggregationKind::Mean), assignment);
            CHECK(evaluator.all_fitness() == fresh.all_fitness());
        }
    }
}

TEST_CASE("fitness evaluator validates its input", "[networks][fitness][validation]") {
    std::mt19937_64 rng(1);
    const auto structure = random_structure(5, 2, rng);
    const std::vector<std::shared_ptr<const GroupGame>> games{std::make_shared<const PublicGoodsGame>(3.0, 1.0)};
    CHECK_THROWS_AS(FitnessEvaluator(nullptr, games, {0, 0, 0, 0, 0}), std::invalid_argument);
    CHECK_THROWS_AS(FitnessEvaluator(structure, {}, {0, 0, 0, 0, 0}), std::invalid_argument);
    CHECK_THROWS_AS(FitnessEvaluator(structure, games, {0, 0}), std::invalid_argument);
    CHECK_THROWS_AS(FitnessEvaluator(structure, games, {0, 0, 0, 0, 2}), std::out_of_range);
    FitnessEvaluator evaluator(structure, games, {0, 1, 0, 1, 0});
    CHECK_THROWS_AS(evaluator.fitness(5), std::out_of_range);
    CHECK_THROWS_AS(evaluator.set_action(0, -1), std::out_of_range);
    CHECK_THROWS_AS(evaluator.set_group_game(0, 0), std::invalid_argument);
}

TEST_CASE("closed-form payoff bounds equal the enumeration of every composition", "[networks][games][bounds]") {
    // The closed forms evaluate the extreme compositions through the same arithmetic as
    // group_payoffs, so they must equal the default enumeration exactly (GroupGame::payoff_bounds
    // called on the same object).
    bool equal = true;
    for (const double r: {0.0, 0.7, 1.5, 3.0, 4.9})
        for (const double c: {0.0, 0.3, 1.0}) {
            const PublicGoodsGame game(r, c);
            for (int64_t n = 1; n <= 40; ++n) {
                const auto closed = game.payoff_bounds(n), enumerated = game.GroupGame::payoff_bounds(n);
                equal = equal && closed.min == enumerated.min && closed.max == enumerated.max;
            }
        }
    for (const double endowment: {1.0, 0.7})
        for (const double cost: {0.0, 0.1, 0.35})
            for (const double risk: {0.0, 0.3, 0.9, 1.0})
                for (const int64_t m: {0, 1, 2, 3, 5, 10}) {
                    const CollectiveRiskGame game(endowment, cost, risk, m);
                    for (int64_t n = 1; n <= 15; ++n) {
                        const auto closed = game.payoff_bounds(n), enumerated = game.GroupGame::payoff_bounds(n);
                        equal = equal && closed.min == enumerated.min && closed.max == enumerated.max;
                    }
                }
    // Matrices with small integer and half-integer entries: every mean is computed exactly.
    std::mt19937_64 rng(3610063510ULL);
    for (int64_t k = 1; k <= 4; ++k)
        for (int trial = 0; trial < 5; ++trial) {
            egttools::Matrix2D a(k, k);
            for (int64_t p = 0; p < k; ++p)
                for (int64_t q = 0; q < k; ++q) a(p, q) = 0.5 * static_cast<double>(std::uniform_int_distribution<int>(-8, 8)(rng));
            const MatrixGame game(a);
            for (int64_t n = 1; n <= 9; ++n) {
                const auto closed = game.payoff_bounds(n), enumerated = game.GroupGame::payoff_bounds(n);
                equal = equal && closed.min == enumerated.min && closed.max == enumerated.max;
            }
        }
    CHECK(equal);
}

TEST_CASE("matrix game bounds hold for real-valued payoffs", "[networks][games][bounds]") {
    // With arbitrary reals a mixed composition's computed mean can round past the pure extreme by a
    // few units in the last place; the closed form stays within that of the enumeration.
    std::mt19937_64 rng(3610063510ULL);
    std::uniform_real_distribution<double> uniform(-3.0, 3.0);
    bool close = true;
    for (int64_t k = 2; k <= 4; ++k)
        for (int trial = 0; trial < 20; ++trial) {
            egttools::Matrix2D a(k, k);
            for (int64_t p = 0; p < k; ++p)
                for (int64_t q = 0; q < k; ++q) a(p, q) = uniform(rng);
            const MatrixGame game(a);
            const double tolerance = 8 * std::numeric_limits<double>::epsilon() * a.cwiseAbs().maxCoeff();
            for (int64_t n = 2; n <= 9; ++n) {
                const auto closed = game.payoff_bounds(n), enumerated = game.GroupGame::payoff_bounds(n);
                close = close && std::abs(closed.min - enumerated.min) <= tolerance &&
                        std::abs(closed.max - enumerated.max) <= tolerance;
            }
        }
    CHECK(close);
}

TEST_CASE("payoff bounds validate their input", "[networks][games][bounds][validation]") {
    const MatrixGame game(egttools::Matrix2D::Identity(10, 10));
    CHECK_THROWS_AS(game.payoff_bounds(0), std::invalid_argument);
    CHECK_THROWS_AS(game.GroupGame::payoff_bounds(0), std::invalid_argument);
    // C(59, 9) compositions of 50 members into 10 actions: too many to enumerate.
    CHECK_THROWS_AS(game.GroupGame::payoff_bounds(50), std::domain_error);
    CHECK(game.payoff_bounds(50).max == 1.0);
}
