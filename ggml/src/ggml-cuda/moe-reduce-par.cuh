#pragma once

#include "common.cuh"
#include "ggml-defaults.h"

#include <cstdlib>

// [MOE_REDUCE_PAR] (GGML_CUDA_MOE_REDUCE_PAR, default ON on sm_80+; =0 or LLAMA_DEFAULTS=legacy disables):
// the decode MoE expert sum (n_tokens 1..8) in one launch.
// Matches, as consecutive graph nodes,
//   [ADD(bank0, bank1)] -> MUL(experts, router weights [1, K, T]) -> PERMUTE(1,0,2,3) -> CONT -> SUM_ROWS -> RESHAPE
// (the B2 hot/cold bucket form of build_moe_ffn has the ADD; the plain form starts at the MUL; unless GGML_CUDA_MOE_REDUCE_SCALE=0
// it may start at a MUL(experts, scale of each expert [1, K, T]) ahead of that one). One thread owns 4
// output channels of one token and issues all K 16-byte loads of both banks before any arithmetic. Each product is
// rounded as the MUL kernel rounds it, and the K products are added in the tree reduce_rows_f32 uses with its 32-thread
// block (one product per lane, xor butterfly), so the output bits equal the unfused nodes'. The graph side
// (llama-graph.cpp build_moe_reduce) adds the sum nodes right after the MUL under the same switch, so they are adjacent.
static inline bool ggml_cuda_moe_reduce_par_on(int device = -1) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MOE_REDUCE_PAR");
        if (e && e[0]) {
            return atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    if (!on) {
        return false;
    }
    const int dev = device >= 0 ? device : ggml_cuda_get_device();
    return ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[dev].cc) >= 800;
#endif
}

struct ggml_cuda_moe_reduce_par_match {
    const ggml_tensor * a       = nullptr; // experts (or bank 0)
    const ggml_tensor * b       = nullptr; // bank 1 (ADD form) or nullptr
    const ggml_tensor * weights = nullptr; // [1, K, T]
    const ggml_tensor * scale   = nullptr; // [1, K, T], a factor ahead of the weights, or nullptr
    ggml_tensor *       dst     = nullptr; // SUM_ROWS output (RESHAPE views it)
    int                 n_nodes = 0;
};

// node i = ADD or MUL; nsm = the device's SM count (the 32-thread SUM_ROWS branch needs nrows / nsm >= 2).
// Returns the number of nodes matched (6 with an ADD or a scale, else 5), 0 when the pattern or a bit-exactness condition does not hold.
int ggml_cuda_match_moe_reduce_par(const ggml_cgraph * cgraph, int i, int nsm, ggml_cuda_moe_reduce_par_match & m);

void ggml_cuda_op_moe_reduce_par(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_reduce_par_match & m);
