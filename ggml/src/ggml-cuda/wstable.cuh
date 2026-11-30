#pragma once
// Width-stable verify helper (GGML_CUDA_WSTABLE, default 0 = off):
// slices 9..64-column verify ops into balanced <= 8-column launches of the width-5 decode kernel.

#include "common.cuh"

#include <cstdint>

#define GGML_CUDA_WSTABLE_DENSE_Q8  (1u << 0) // 1: dense Q8_0 matvec (rows <= 16384)
#define GGML_CUDA_WSTABLE_NVFP4_MOE (1u << 1) // 2: routed NVFP4 experts
#define GGML_CUDA_WSTABLE_Q8_MOE    (1u << 2) // 4: routed Q8_0 experts
#define GGML_CUDA_WSTABLE_WIN_ATTN  (1u << 3) // 8: window / near attention (D = 128)
#define GGML_CUDA_WSTABLE_FAR_ATTN  (1u << 4) // 16: far attention SJ-KVaRN 4/4 (D = 256)
#define GGML_CUDA_WSTABLE_HEAD_MISC (1u << 5) // 32: output head, router, loop-gate / BF16 ctrl
#define GGML_CUDA_WSTABLE_DENSE_AI  (1u << 6) // 64: AI+ dense MUL_MAT, unit + trellis types (wstable-ai.cu)
#define GGML_CUDA_WSTABLE_GROUP     (1u << 8) // 256: INKGLUE grouped Q8_0 products (ink_mmgroup) at 9..64 columns (WST256)
#define GGML_CUDA_WSTABLE_ALL_BITS  0x17Fu
// bit 128 (W-WSTABLE-GRAPH) is read by the model graph only (src/llama-graph.cpp llama_wstable_mask): the <= 8-token
// graph form (fused LOOP_GATE, needs bit 32 here; SUM_ROWS expert sum) at 9..64 tokens. Not a ggml-cuda bit.
// bit 256 (WST256) is read by both: the Inkling graph keeps its <= 8-token node order at 9..64 tokens (the products that
// share an input back to back, src/models/inkling2.cpp), and ink_mmgroup runs such a run as <= 8-column slices of the
// grouped launch the <= 8-token verify uses (wstable-q8.cu ggml_cuda_wstable_group_try).

#define GGML_CUDA_WSTABLE_MIN_T      9
#define GGML_CUDA_WSTABLE_MAX_T      64
#define GGML_CUDA_WSTABLE_MAX_SLICES 64

struct ggml_cuda_wstable_plan {
    int n;
    int off[GGML_CUDA_WSTABLE_MAX_SLICES];
    int len[GGML_CUDA_WSTABLE_MAX_SLICES];
};

// Returns parsed GGML_CUDA_WSTABLE bitmask (0 when unset or invalid).
uint32_t ggml_cuda_wstable_mask();

static inline bool ggml_cuda_wstable_has(uint32_t bit) {
    return (ggml_cuda_wstable_mask() & bit) != 0u;
}

// Plans ceil(T / max_w) near-equal slices covering [0, T), refusing if any slice < min_w.
// t_min: lowest T planned (default 9; bit 8 passes 6 for GQA-3 INKREL nodes, wstable-winattn.cu).
bool ggml_cuda_wstable_make_plan(int64_t T, int max_w, int min_w, ggml_cuda_wstable_plan & plan,
                                 int64_t t_min = GGML_CUDA_WSTABLE_MIN_T);

// Logs engagement once per (bit, T) so gate runs can verify the route fired.
void ggml_cuda_wstable_log_once(uint32_t bit, const char * tag, int64_t T, const ggml_cuda_wstable_plan & plan);
