#pragma once
// [G15 DRAFT-MMA] LLAMA_G15_DRAFT_MMA=1: draft-tagged graphs (DFlash / DFlash 2 / DSpine drafter and KV-inject graphs, see
// ggml_cuda_cgraph_is_draft) take the few-row int8 MMA kernel (mmq-few.cu) for their 2..16-column K-quant / IQ products,
// the same kernel and width table as the G15 verify route (g15-verify-mma.cuh). The DFlash 2 drafter runs a 16-token block
// through 5 dense layers per round; on tiled MMQ + stream-k those products ran at about half the card's bandwidth.
// Draft graphs only: it changes the draft distribution q (rounding of the drafter's activations), never the target
// distribution p, so a speculative round's output distribution is unchanged; gate on acceptance and ms/round.
// Engine default OFF; the muse-glimmer arch-defaults row sets it on sm_80..sm_88 (3090 300 W, 95.6K, 6-seed ABBA: draft 4.4 -> 3.4
// ms/round, +2.62% INT4-Q4_K / +1.26% UD-IQ4_XS tok/s); =0 turns it off. Independent of LLAMA_G15_VERIFY_MMA
// (target graphs), except that LLAMA_G15_VERIFY_MMA_MIN moves the minimum width of both. Explicit GGML_CUDA_MMQ_FEW /
// GGML_CUDA_MMQ_EXACT modes keep their own routes.
#include "common.cuh"
#include <cstdlib>
#include <cstring>

static inline bool g15_draft_mma_on() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_G15_DRAFT_MMA");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    return on;
}

static inline bool g15_draft_mma_applies(const ggml_type type, const int cc) {
    return g15_draft_mma_on() && cc >= GGML_CUDA_CC_AMPERE && cc < GGML_CUDA_CC_HOPPER &&
           (type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q5_K ||
            type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL);
}
