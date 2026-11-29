// Performance gate for the NET-10 fitness evaluator (not a test; built with the C++ tests, run by hand):
//   _skbuild/<platform>/cmake-build/tests/egttools_bench_network_fitness
//
// Workload, like a pairwise-comparison step: change the action of a random individual, then read its
// fitness and a random neighbour's. Compared, on N = 10^4 individuals (4-regular and Barabasi-Albert
// graphs, a 2x2 matrix game on edges):
//   - the evaluator with each built-in aggregation against a hand-coded loop with the same operator
//     on the same payoffs (the median against the hand-coded mean);
//   - the per-group-games path (every edge assigned the same game) against the single-game path.
// Gate (roadmap NET-10): the streaming built-in operators (sum, mean, max, min) within 2% of their
// hand-coded loops. The median needs a selection over the payoffs, so it is reported, not gated.
// The evaluator is timed the way the engine uses it: a loop inside dispatch().
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <memory>
#include <random>
#include <vector>

#include <egttools/networks/FitnessEvaluator.hpp>

using namespace egttools::networks;

namespace {
    constexpr int64_t kNodes = 10000;
    constexpr int64_t kSteps = 10000000;
    constexpr int kRepeats = 5;

    CSRGraph regular_ring_lattice(const int64_t n, const int64_t k) {// each node linked to k/2 on each side
        std::vector<std::pair<Node, Node>> edges;
        for (Node i = 0; i < n; ++i)
            for (int64_t d = 1; d <= k / 2; ++d) edges.emplace_back(i, (i + d) % n);
        return CSRGraph::from_edges(n, edges);
    }

    CSRGraph barabasi_albert(const int64_t n, const int64_t m, std::mt19937_64 &rng) {
        std::vector<std::pair<Node, Node>> edges;
        std::vector<Node> targets;// each node repeated by degree (preferential attachment)
        for (Node i = 0; i <= m; ++i)
            for (Node j = 0; j < i; ++j) {
                edges.emplace_back(j, i);
                targets.push_back(i);
                targets.push_back(j);
            }
        for (Node v = m + 1; v < n; ++v) {
            std::vector<Node> chosen;
            while (static_cast<int64_t>(chosen.size()) < m) {
                const Node t = targets[std::uniform_int_distribution<size_t>(0, targets.size() - 1)(rng)];
                if (std::find(chosen.begin(), chosen.end(), t) == chosen.end()) chosen.push_back(t);
            }
            for (const Node t: chosen) {
                edges.emplace_back(t, v);
                targets.push_back(t);
                targets.push_back(v);
            }
        }
        return CSRGraph::from_edges(n, edges);
    }

    struct Workload {
        std::vector<Node> individual, neighbour_slot;
        std::vector<int64_t> action;
    };

    Workload make_workload(std::mt19937_64 &rng) {
        Workload w;
        for (int64_t s = 0; s < kSteps; ++s) {
            w.individual.push_back(std::uniform_int_distribution<Node>(0, kNodes - 1)(rng));
            w.neighbour_slot.push_back(std::uniform_int_distribution<Node>(0, 1 << 20)(rng));
            w.action.push_back(std::uniform_int_distribution<int64_t>(0, 1)(rng));
        }
        return w;
    }

    template<class F>
    double best_seconds(F &&run) {
        double best = 1e300;
        for (int r = 0; r < kRepeats; ++r) {
            const auto start = std::chrono::steady_clock::now();
            run();
            best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        }
        return best;
    }

    double sink = 0.0;// keeps the results alive

    void bench_graph(const char *name, const std::shared_ptr<const CSRGraph> &graph, const Workload &w) {
        egttools::Matrix2D a(2, 2);
        a << 3.0, 0.0, 5.0, 1.0;
        const auto structure = std::make_shared<const Structure>(graph);
        const std::vector<std::shared_ptr<const GroupGame>> games{std::make_shared<const MatrixGame>(a)};
        const std::vector<int64_t> start(kNodes, 0);

        // Hand-coded loops: the same table lookups and operator, no evaluator machinery.
        const double table[4] = {a(0, 0), a(0, 1), a(1, 0), a(1, 1)};
        const auto &indptr = graph->indptr();
        const auto &indices = graph->indices();
        auto hand_coded = [&](auto combine, const bool divide) {
            return best_seconds([&] {
                std::vector<int64_t> x(start);
                auto aggregate = [&](const Node i) {
                    const int64_t first = indptr[i], last = indptr[i + 1];
                    if (first == last) return 0.0;
                    double acc = combine.initial(table[x[i] * 2 + x[indices[first]]]);
                    for (int64_t p = combine.skip_first ? first + 1 : first; p < last; ++p)
                        acc = combine(acc, table[x[i] * 2 + x[indices[p]]]);
                    return divide ? acc / static_cast<double>(last - first) : acc;
                };
                for (int64_t s = 0; s < kSteps; ++s) {
                    const Node i = w.individual[s];
                    x[i] = w.action[s];
                    const int64_t degree = indptr[i + 1] - indptr[i];
                    const Node j = degree ? indices[indptr[i] + w.neighbour_slot[s] % degree] : i;
                    sink += aggregate(i) + aggregate(j);
                }
            });
        };
        struct Add {
            bool skip_first = false;
            double initial(double) const { return 0.0; }
            double operator()(double a, double b) const { return a + b; }
        };
        struct Max {
            bool skip_first = true;
            double initial(double v) const { return v; }
            double operator()(double a, double b) const { return std::max(a, b); }
        };
        struct Min {
            bool skip_first = true;
            double initial(double v) const { return v; }
            double operator()(double a, double b) const { return std::min(a, b); }
        };
        const double hand_sum = hand_coded(Add{}, false), hand_mean = hand_coded(Add{}, true);
        const double hand_max = hand_coded(Max{}, false), hand_min = hand_coded(Min{}, false);
        std::printf("%-16s hand-coded sum %.3f s, mean %.3f s, max %.3f s, min %.3f s\n", name, hand_sum, hand_mean,
                    hand_max, hand_min);

        const struct {
            const char *label;
            AggregationKind kind;
            double hand;
        } operators[] = {{"sum", AggregationKind::Sum, hand_sum}, {"mean", AggregationKind::Mean, hand_mean},
                         {"median", AggregationKind::Median, hand_mean}, {"max", AggregationKind::Max, hand_max},
                         {"min", AggregationKind::Min, hand_min}};
        for (const auto &op: operators) {
            for (const bool per_group: {false, true}) {
                const double t = best_seconds([&] {
                    std::vector<int64_t> assignment;
                    if (per_group) assignment.assign(static_cast<size_t>(graph->nb_edges()), 0);
                    FitnessEvaluator evaluator(structure, games, start, InteractionScheme::Edges, Aggregation::of(op.kind),
                                               assignment);
                    // The engine's loop runs inside dispatch(), specialised for this case.
                    sink += evaluator.dispatch([&](auto kernel) {
                        double total = 0.0;
                        for (int64_t s = 0; s < kSteps; ++s) {
                            const Node i = w.individual[s];
                            kernel.set_action(i, w.action[s]);
                            const int64_t degree = indptr[i + 1] - indptr[i];
                            const Node j = degree ? indices[indptr[i] + w.neighbour_slot[s] % degree] : i;
                            total += kernel.fitness(i) + kernel.fitness(j);
                        }
                        return total;
                    });
                });
                std::printf("%-16s evaluator %-6s %-9s %7.3f s  (%+6.1f%% vs hand-coded %s)\n", name, op.label,
                            per_group ? "per-group" : "one game", t, 100.0 * (t / op.hand - 1.0),
                            op.kind == AggregationKind::Median ? "mean" : op.label);
            }
        }
    }
}// namespace

int main() {
    std::mt19937_64 rng(3610063510ULL);
    const auto workload = make_workload(rng);
    bench_graph("4-regular", std::make_shared<const CSRGraph>(regular_ring_lattice(kNodes, 4)), workload);
    bench_graph("Barabasi-Albert", std::make_shared<const CSRGraph>(barabasi_albert(kNodes, 2, rng)), workload);
    std::printf("(checksum %.3f)\n", sink);
    return 0;
}
