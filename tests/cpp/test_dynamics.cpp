// Update rules and schedules (networks/Dynamics.hpp), exercised under the sanitizers. The Python
// tests compare kernels and sampling with the reference; these run every rule and schedule for many
// updates and check that the kernel stays a probability matrix and the birth-death weights stay valid.
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <random>
#include <set>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <egttools/networks/Dynamics.hpp>

using namespace egttools::networks;

namespace {
    std::shared_ptr<const Structure> ring_with_chords(const int64_t n) {
        std::vector<std::pair<Node, Node>> edges;
        for (Node i = 0; i < n; ++i) edges.emplace_back(i, (i + 1) % n);
        for (Node i = 0; i < n; i += 3) edges.emplace_back(i, (i + n / 2) % n);
        auto graph = std::make_shared<const CSRGraph>(CSRGraph::from_edges(n, edges));
        return std::make_shared<const Structure>(graph);
    }

    std::shared_ptr<const CSRGraph> random_graph(const int64_t n, const int64_t extra, std::mt19937_64 &rng) {
        std::vector<std::pair<Node, Node>> edges;
        std::set<std::pair<Node, Node>> seen;// each edge once (from_edges rejects duplicates)
        const auto add = [&](const Node u, const Node v) {
            if (u != v && seen.insert({std::min(u, v), std::max(u, v)}).second) edges.emplace_back(u, v);
        };
        for (Node i = 1; i < n; ++i) add(std::uniform_int_distribution<Node>(0, i - 1)(rng), i);// a tree: connected
        for (int64_t e = 0; e < extra; ++e)
            add(std::uniform_int_distribution<Node>(0, n - 1)(rng), std::uniform_int_distribution<Node>(0, n - 1)(rng));
        return std::make_shared<const CSRGraph>(CSRGraph::from_edges(n, edges));
    }
}// namespace

TEST_CASE("every rule and schedule keeps a valid kernel over many updates", "[networks][dynamics]") {
    const auto structure = ring_with_chords(20);
    egttools::Matrix2D a(3, 3);
    a << 0.0, -1.0, 2.0, 1.5, 0.5, -0.5, -2.0, 3.0, 1.0;
    const std::vector<std::shared_ptr<const GroupGame>> games{std::make_shared<const MatrixGame>(a)};
    struct Case {
        UpdateRule rule;
        Schedule schedule;
    };
    const std::vector<Case> cases{
            {UpdateRule::PairwiseComparison, Schedule::asynchronous()}, {UpdateRule::PairwiseComparison, Schedule::synchronous()},
            {UpdateRule::LinearProportional, Schedule::partial(0.3)}, {UpdateRule::DeathBirth, Schedule::asynchronous()},
            {UpdateRule::DeathBirth, Schedule::synchronous()}, {UpdateRule::BirthDeath, Schedule::asynchronous()}};
    std::mt19937_64 rng(3610063510ULL);
    for (const auto scheme: {InteractionScheme::Edges, InteractionScheme::CentredGroups}) {
        for (const auto &c: cases) {
            std::vector<int64_t> x(20);
            for (auto &s: x) s = std::uniform_int_distribution<int64_t>(0, 2)(rng);
            FitnessEvaluator evaluator(structure, games, x, scheme, Aggregation::of(AggregationKind::Mean));
            const Dynamics dynamics(evaluator, c.rule, c.schedule, RuleParameters{2.0, 0.05, 5.0}, 3);
            ChainState state;
            state.strategies = x;
            evaluator.dispatch([&](auto fit) {
                for (int u = 0; u < 5000; ++u) dynamics.update(fit, state, rng);
                std::vector<double> k_matrix;
                dynamics.kernel(fit, state.strategies, k_matrix);
                double total = 0.0;
                bool valid = true;
                for (Node i = 0; i < 20; ++i) {
                    double row = 0.0;
                    for (int64_t s = 0; s < 3; ++s) {
                        valid = valid && k_matrix[i * 3 + s] >= 0.0;
                        row += k_matrix[i * 3 + s];
                    }
                    valid = valid && row <= 1.0 + 1e-12;
                    total += row;
                }
                if (c.schedule.kind == Schedule::Kind::Asynchronous) valid = valid && total <= 1.0 + 1e-12;
                CHECK(valid);
            });
            CHECK(evaluator.actions() == state.strategies);
            if (c.rule == UpdateRule::BirthDeath) {
                // After thousands of incremental updates every internal node of the sum tree still
                // equals the sum of its children, and every weight is finite and positive.
                bool consistent = true;
                for (int64_t pos = 1; pos < state.leaves; ++pos)
                    consistent = consistent && state.tree[pos] == state.tree[2 * pos] + state.tree[2 * pos + 1];
                for (Node j = 0; j < 20; ++j) {
                    const double w = state.tree[state.leaves + j];
                    consistent = consistent && std::isfinite(w) && w > 0.0;
                }
                CHECK(consistent);
            }
        }
    }
}

TEST_CASE("linear-proportional scale: summed payoffs and the games' payoff range", "[networks][dynamics][lp]") {
    const auto structure = ring_with_chords(20);
    const auto &graph = structure->interaction();
    egttools::Matrix2D a(2, 2);
    a << 1.0, -0.5, 1.5, 0.0;// R = 1, S = -0.5, T = 1.5, P = 0 (exact in binary)
    const std::vector<std::shared_ptr<const GroupGame>> games{std::make_shared<const MatrixGame>(a)};
    const std::vector<int64_t> x(20, 0);
    const RuleParameters automatic{1.0, 0.0, std::nullopt};
    for (const auto scheme: {InteractionScheme::Edges, InteractionScheme::FocalGroup, InteractionScheme::CentredGroups})
        for (const auto kind: {AggregationKind::Sum, AggregationKind::Mean, AggregationKind::Median}) {
            const FitnessEvaluator evaluator(structure, games, x, scheme, Aggregation::of(kind));
            const Dynamics dynamics(evaluator, UpdateRule::LinearProportional, Schedule::asynchronous(), automatic, 2);
            bool counts_ok = true;
            for (Node i = 0; i < 20; ++i) {
                double expected = 1.0;
                if (kind == AggregationKind::Sum && scheme == InteractionScheme::Edges) expected = static_cast<double>(graph.degree(i));
                if (kind == AggregationKind::Sum && scheme == InteractionScheme::CentredGroups) expected = static_cast<double>(graph.degree(i) + 1);
                counts_ok = counts_ok && dynamics.lp_counts()[i] == expected;
            }
            CHECK(counts_ok);
            // Santos, Pacheco & Lenaerts (2006): D = max(T, R) - min(S, P) with 0 included for sums;
            // here every payoff range is [-0.5, 1.5], which contains 0.
            CHECK(dynamics.lp_scale() == 2.0);
        }
    // An explicit scale is used as given.
    const FitnessEvaluator evaluator(structure, games, x, InteractionScheme::Edges, Aggregation::of(AggregationKind::Sum));
    CHECK(Dynamics(evaluator, UpdateRule::LinearProportional, Schedule::asynchronous(), RuleParameters{1.0, 0.0, 6.0}, 2).lp_scale() == 6.0);
    // Sums need 0 in the range: payoffs in [2, 3] give D = 3 for sums and 1 for means.
    egttools::Matrix2D positive(2, 2);
    positive << 2.0, 3.0, 2.5, 2.0;
    const std::vector<std::shared_ptr<const GroupGame>> positive_games{std::make_shared<const MatrixGame>(positive)};
    const FitnessEvaluator sum(structure, positive_games, x, InteractionScheme::Edges, Aggregation::of(AggregationKind::Sum));
    const FitnessEvaluator mean(structure, positive_games, x, InteractionScheme::Edges, Aggregation::of(AggregationKind::Mean));
    CHECK(Dynamics(sum, UpdateRule::LinearProportional, Schedule::asynchronous(), automatic, 2).lp_scale() == 3.0);
    CHECK(Dynamics(mean, UpdateRule::LinearProportional, Schedule::asynchronous(), automatic, 2).lp_scale() == 1.0);
}

TEST_CASE("linear-proportional rule: a custom aggregation needs an explicit scale", "[networks][dynamics][lp][validation]") {
    const auto structure = ring_with_chords(20);
    const std::vector<std::shared_ptr<const GroupGame>> games{std::make_shared<const PublicGoodsGame>(3.0, 1.0)};
    const auto custom = Aggregation::from_function([](const double *v, int64_t n) { return *std::max_element(v, v + n); });
    const FitnessEvaluator evaluator(structure, games, std::vector<int64_t>(20, 0), InteractionScheme::CentredGroups, custom);
    CHECK_THROWS_AS(Dynamics(evaluator, UpdateRule::LinearProportional, Schedule::asynchronous(), RuleParameters{}, 2),
                    std::invalid_argument);
    CHECK_NOTHROW(Dynamics(evaluator, UpdateRule::LinearProportional, Schedule::asynchronous(), RuleParameters{1.0, 0.0, 2.0}, 2));
    // Other rules never need the scale.
    CHECK_NOTHROW(Dynamics(evaluator, UpdateRule::PairwiseComparison, Schedule::asynchronous(), RuleParameters{}, 2));
}

TEST_CASE("linear-proportional probability never needs clamping with the automatic scale", "[networks][dynamics][lp]") {
    // For every scheme and built-in aggregation, separate interaction and replacement graphs, and
    // several games: (f_j - f_i) / (max(n_i, n_j) D) <= 1 for every pair of neighbours on the
    // replacement graph. The tolerance covers the rounding of the aggregation itself (a sum of up
    // to N payoffs); the bound is exact.
    std::mt19937_64 rng(3610063510ULL);
    egttools::Matrix2D a(3, 3);
    a << 0.0, -1.0, 2.0, 1.5, 0.5, -0.5, -2.0, 3.0, 1.0;
    egttools::Matrix2D positive(2, 2);
    positive << 2.0, 3.0, 2.5, 2.0;
    const std::vector<std::vector<std::shared_ptr<const GroupGame>>> game_sets{
            {std::make_shared<const MatrixGame>(a)},
            {std::make_shared<const MatrixGame>(positive)},
            {std::make_shared<const PublicGoodsGame>(3.0, 1.0)},
            {std::make_shared<const CollectiveRiskGame>(1.0, 0.1, 0.9, 3)}};
    double worst = 0.0;
    for (int trial = 0; trial < 4; ++trial) {
        const auto structure = std::make_shared<const Structure>(random_graph(15, 12, rng), random_graph(15, 8, rng));
        for (const auto &games: game_sets) {
            const auto k = games.front()->nb_actions();
            for (const auto scheme: {InteractionScheme::Edges, InteractionScheme::FocalGroup, InteractionScheme::CentredGroups})
                for (const auto kind: {AggregationKind::Sum, AggregationKind::Mean, AggregationKind::Median,
                                       AggregationKind::Max, AggregationKind::Min}) {
                    std::vector<int64_t> x(15);
                    for (auto &s: x) s = std::uniform_int_distribution<int64_t>(0, k - 1)(rng);
                    FitnessEvaluator evaluator(structure, games, x, scheme, Aggregation::of(kind));
                    const Dynamics dynamics(evaluator, UpdateRule::LinearProportional, Schedule::asynchronous(),
                                            RuleParameters{1.0, 0.0, std::nullopt}, k);
                    for (int round = 0; round < 30; ++round) {
                        for (Node i = 0; i < 15; ++i)
                            for (const Node j: structure->replacement().neighbours(i)) {
                                const double scale = std::max(dynamics.lp_counts()[i], dynamics.lp_counts()[j]) * dynamics.lp_scale();
                                worst = std::max(worst, (evaluator.fitness(j) - evaluator.fitness(i)) / scale);
                            }
                        const Node who = std::uniform_int_distribution<Node>(0, 14)(rng);
                        evaluator.set_action(who, std::uniform_int_distribution<int64_t>(0, k - 1)(rng));
                    }
                }
        }
    }
    CHECK(worst <= 1.0 + 1e-12);
    CHECK(worst > 0.0);
}
