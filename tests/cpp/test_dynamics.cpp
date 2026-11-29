// Update rules and schedules (networks/Dynamics.hpp), exercised under the sanitizers. The Python
// tests compare kernels and sampling with the reference; these run every rule and schedule for many
// updates and check that the kernel stays a probability matrix and the birth-death weights stay valid.
#include <cmath>
#include <memory>
#include <random>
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
            const Dynamics dynamics(structure, c.rule, c.schedule, RuleParameters{2.0, 0.05, 5.0}, 3, scheme);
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
