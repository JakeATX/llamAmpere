// [GRAPHSHARE] topology class of a captured graph (ggml/src/ggml-cuda/graph-share.h): equal for the same kinds, kernels
// and edges whatever the edge listing order, different when any of them changes. CPU only.

#include "graph-share.h"

#include <cstdio>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        n_fail++;
    }
}

int main() {
    // a chain of 4 kernels with a memset in front: 0 -> 1 -> 2 -> 3 -> 4
    const std::vector<ggml_graph_share_node> base = {{2, 0}, {0, 0x1000}, {0, 0x2000}, {0, 0x1000}, {0, 0x3000}};
    const std::vector<uint64_t> chain = {(0ull << 32) | 1, (1ull << 32) | 2, (2ull << 32) | 3, (3ull << 32) | 4};
    const uint64_t c0 = ggml_graph_share_class(base, chain);

    check(c0 == ggml_graph_share_class(base, chain), "same graph, same class");

    std::vector<uint64_t> shuffled = {chain[2], chain[0], chain[3], chain[1]};
    check(c0 == ggml_graph_share_class(base, shuffled), "edge listing order does not change the class");

    auto other_func = base;
    other_func[2].func = 0x2008;
    check(c0 != ggml_graph_share_class(other_func, chain), "another kernel function changes the class");

    auto other_kind = base;
    other_kind[0].kind = 1;
    check(c0 != ggml_graph_share_class(other_kind, chain), "another node kind changes the class");

    auto swapped = base;
    std::swap(swapped[1], swapped[2]);
    check(c0 != ggml_graph_share_class(swapped, chain), "kernel order changes the class");

    std::vector<uint64_t> fork = {(0ull << 32) | 1, (0ull << 32) | 2, (2ull << 32) | 3, (3ull << 32) | 4};
    check(c0 != ggml_graph_share_class(base, fork), "another edge changes the class");

    auto longer = base;
    longer.push_back({0, 0x3000});
    auto longer_chain = chain;
    longer_chain.push_back((4ull << 32) | 5);
    check(c0 != ggml_graph_share_class(longer, longer_chain), "one more node changes the class");

    check(ggml_graph_share_class({}, {}) != c0, "empty graph differs");

    if (n_fail == 0) {
        printf("test-graph-share-class: OK\n");
        return 0;
    }
    fprintf(stderr, "test-graph-share-class: %d failed\n", n_fail);
    return 1;
}
