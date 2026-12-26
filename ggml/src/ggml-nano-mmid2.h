#pragma once

#include "ggml.h"

#include <cstdlib>

// fork: MUL_MAT_ID words 0..3 hold precision and hints, 4..5 hold the expert window.
static constexpr int GGML_MMID_NANO_PARAM = 6;
static constexpr int32_t GGML_MMID_NANO_TAG = 0x4e4d3201;

// [PP-DIRECT] word 7 optionally carries the logical per-layer expert count when src0 is a shared
// multi-layer MoE cache bank (src0->ne[2] == g.n_slots >> logical n_expert), used ONLY for
// routing-density kernel-selection heuristics (never for bounds, allocation, or prefix sums).
// Kill switch: LLAMA_MOE_CACHE_PP_DIRECT_HEUR=0.
static constexpr int GGML_MMID_HEUR_NEXP_PARAM = 7;

// word 8 marks the down projection of gate-less ReLU^2 experts, whose input is exactly zero wherever the
// up projection was <= 0; the CUDA backend may then skip those inputs (moe-sparse-down.cu)
static constexpr int GGML_MMID_SPARSE_DOWN_PARAM = 8;
static constexpr int32_t GGML_MMID_SPARSE_DOWN_TAG = 0x53504430;

static inline bool ggml_mmid_heur_n_exp_enabled() {
    const char * e = std::getenv("LLAMA_MOE_CACHE_PP_DIRECT_HEUR");
    return !(e && e[0] && std::atoi(e) == 0);
}

static inline int ggml_mmid_heur_n_exp(const ggml_tensor * dst, int n_exp_phys) {
    if (dst == nullptr || n_exp_phys <= 0 || !ggml_mmid_heur_n_exp_enabled()) {
        return n_exp_phys;
    }
    const int32_t hint = dst->op_params[GGML_MMID_HEUR_NEXP_PARAM];
    return (hint > 0 && hint < n_exp_phys) ? (int) hint : n_exp_phys;
}
