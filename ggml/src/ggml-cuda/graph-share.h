#pragma once

// [GRAPHSHARE] topology class of a captured CUDA graph, for GGML_CUDA_GRAPH_SHARE=1 (ggml-cuda.cu). Graphs of one class
// (same node kinds in the same order, same kernel functions, same edges) can share one executable: before a launch the
// executable is updated in place to the graph's own parameters (cudaGraphExecUpdate), so every launch runs exactly the
// nodes it would run with an executable of its own. A collision only costs a failed update, which falls back to a
// private executable. Pure host code with no CUDA headers, so tests/test-graph-share-class.cpp checks it on the CPU.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

struct ggml_graph_share_node {
    int      kind = 0;  // node type (cudaGraphNodeType)
    uint64_t func = 0;  // kernel function pointer for a kernel node, 0 otherwise
};

// edges: (from << 32) | to with node indices in the order the nodes are listed; sorted here, so the edge listing order
// does not matter
static inline uint64_t ggml_graph_share_class(const std::vector<ggml_graph_share_node> & nodes, std::vector<uint64_t> edges) {
    uint64_t h = 0xcbf29ce484222325ull;
    auto mix = [&h](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            h ^= (v >> (8*i)) & 0xffu;
            h *= 0x100000001b3ull;
        }
    };
    mix(nodes.size());
    for (const auto & n : nodes) {
        mix((uint64_t) (uint32_t) n.kind);
        mix(n.func);
    }
    std::sort(edges.begin(), edges.end());
    mix(edges.size());
    for (uint64_t e : edges) {
        mix(e);
    }
    return h;
}
