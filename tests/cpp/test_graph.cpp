// Population structures (networks/Graph.hpp): CSR graphs and the interaction/replacement Structure.
#include <memory>
#include <stdexcept>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <egttools/networks/Graph.hpp>

using Catch::Matchers::ContainsSubstring;
using egttools::networks::CSRGraph;
using egttools::networks::Node;
using egttools::networks::Structure;

namespace {
    std::vector<Node> neighbours_of(const CSRGraph &g, const Node i) {
        const auto range = g.neighbours(i);
        return {range.begin(), range.end()};
    }

    CSRGraph path(const int64_t n) {
        std::vector<std::pair<Node, Node>> edges;
        for (Node i = 0; i + 1 < n; ++i) edges.emplace_back(i, i + 1);
        return CSRGraph::from_edges(n, edges);
    }
}// namespace

TEST_CASE("from_edges builds sorted neighbourhoods", "[networks][graph]") {
    const auto g = CSRGraph::from_edges(4, {{2, 0}, {0, 1}, {3, 2}});
    CHECK(g.nb_nodes() == 4);
    CHECK(g.nb_edges() == 3);
    CHECK(neighbours_of(g, 0) == std::vector<Node>{1, 2});
    CHECK(neighbours_of(g, 2) == std::vector<Node>{0, 3});
    CHECK(g.degree(1) == 1);
    CHECK(g.max_degree() == 2);
}

TEST_CASE("from_csr sorts rows and matches from_edges", "[networks][graph]") {
    const auto g = CSRGraph::from_csr({0, 2, 3, 5, 6}, {2, 1, 0, 3, 0, 2});
    CHECK(g == CSRGraph::from_edges(4, {{0, 1}, {0, 2}, {2, 3}}));
}

TEST_CASE("isolated individuals and the empty graph", "[networks][graph]") {
    const auto g = CSRGraph::from_edges(3, {{0, 1}});
    CHECK(g.degree(2) == 0);
    CHECK(g.neighbours(2).empty());
    const CSRGraph empty;
    CHECK(empty.nb_nodes() == 0);
    CHECK(empty.nb_edges() == 0);
}

TEST_CASE("from_csr rejects graphs that are not simple and undirected", "[networks][graph][validation]") {
    CHECK_THROWS_WITH(CSRGraph::from_csr({}, {}), ContainsSubstring("at least 1"));
    CHECK_THROWS_WITH(CSRGraph::from_csr({1, 1}, {0}), ContainsSubstring("start at 0"));
    CHECK_THROWS_WITH(CSRGraph::from_csr({0, 2, 1}, {1, 0}), ContainsSubstring("non-decreasing"));
    CHECK_THROWS_WITH(CSRGraph::from_csr({0, 1, 3}, {1, 0}), ContainsSubstring("len(indices)"));
    CHECK_THROWS_WITH(CSRGraph::from_csr({0, 1, 2}, {5, 0}), ContainsSubstring("not in [0, 2)"));
    CHECK_THROWS_WITH(CSRGraph::from_csr({0, 1, 1}, {0}), ContainsSubstring("self-loop"));
    CHECK_THROWS_WITH(CSRGraph::from_csr({0, 2, 4}, {1, 1, 0, 0}), ContainsSubstring("duplicate edge"));
    CHECK_THROWS_WITH(CSRGraph::from_csr({0, 1, 1}, {1}), ContainsSubstring("no reverse"));
    CHECK_THROWS_AS(CSRGraph::from_csr({0, 1, 1}, {1}), std::invalid_argument);
}

TEST_CASE("from_edges rejects bad edges", "[networks][graph][validation]") {
    CHECK_THROWS_AS(CSRGraph::from_edges(-1, {}), std::invalid_argument);
    CHECK_THROWS_WITH(CSRGraph::from_edges(3, {{0, 3}}), ContainsSubstring("endpoint"));
    CHECK_THROWS_WITH(CSRGraph::from_edges(3, {{1, 1}}), ContainsSubstring("self-loop"));
    CHECK_THROWS_WITH(CSRGraph::from_edges(3, {{0, 1}, {1, 0}}), ContainsSubstring("duplicate edge"));
}

TEST_CASE("individual indices are checked", "[networks][graph][validation]") {
    const auto g = path(3);
    CHECK_THROWS_AS(g.degree(3), std::out_of_range);
    CHECK_THROWS_AS(g.neighbours(-1), std::out_of_range);
}

TEST_CASE("Structure: one graph by default, or two over the same individuals", "[networks][structure]") {
    const auto interaction = std::make_shared<const CSRGraph>(path(4));
    const Structure one(interaction);
    CHECK(one.same_graph());
    CHECK(one.population_size() == 4);
    CHECK(&one.replacement() == &one.interaction());

    const auto replacement = std::make_shared<const CSRGraph>(CSRGraph::from_edges(4, {{0, 3}}));
    const Structure two(interaction, replacement);
    CHECK_FALSE(two.same_graph());
    CHECK(two.replacement().nb_edges() == 1);

    CHECK_THROWS_WITH(Structure(interaction, std::make_shared<const CSRGraph>(path(5))),
                      ContainsSubstring("same individuals"));
    CHECK_THROWS_AS(Structure(nullptr), std::invalid_argument);
}
