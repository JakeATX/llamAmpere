#pragma once

#include "common.cuh"
#include "ggml.h"
#include "ggml-defaults.h"

#include <cstdlib>
#include <initializer_list>

// [TOPK_REDUX] GGML_CUDA_TOPK_REDUX (default ON on sm_80+; =0 or LLAMA_DEFAULTS=legacy disables):
// the top-k rounds of topk_moe_cuda and of the F32 router fusion (router-f32.cu) take their argmax
// with sm_80 warp reductions; the selected ids and weights are the same bits.
static inline bool ggml_cuda_topk_redux_on(int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_TOPK_REDUX");
        if (e && e[0]) {
            return atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on && ggml_cuda_highest_compiled_arch(ggml_cuda_info().devices[device].cc) >= 800;
#endif
}

// Rows that one CUDA block handles.
#define TOPK_MOE_ROWS_PER_BLOCK 8

struct ggml_cuda_topk_moe_args {
    bool sigmoid{};
    bool sqrt_softplus{};
    bool softmax{};
    bool delayed_softmax{};
    bool prob_bias{};
    bool norm{};
    bool norm_eps{};     // INKGLUE: the norm is SUM_ROWS -> SCALE(1, eps) -> DIV instead of SUM_ROWS -> CLAMP -> DIV
    bool scale{};
    int  n_groups{};     // > 0: pick experts only from the top n_group_used expert groups
    int  n_group_used{};
};

void ggml_cuda_op_topk_moe(ggml_backend_cuda_context &     ctx,
                           const ggml_tensor *             logits,
                           ggml_tensor *                   weights,
                           ggml_tensor *                   ids,
                           const ggml_tensor *             clamp,
                           const ggml_tensor *             scale,
                           const ggml_tensor *             bias,
                           const ggml_cuda_topk_moe_args & args);

bool ggml_cuda_should_use_topk_moe(const ggml_tensor * gating_op,
                                   const ggml_tensor * weights,
                                   const ggml_tensor * logits,
                                   const ggml_tensor * ids);
