#pragma once

#include "common.cuh"
#include "ai4-kern.cuh"

#include <cstdint>

// [Q4_V10_FAST] Opt-in Ampere SM 8.0+ fast MoE paths for v1.0 formats (AIF35_V3, AIF25_V3, AIT*_U2_512)
// and B2 hot/cold 2-bucket graphs. All switches default OFF (0) for byte-identical flag-off parity.
//   GGML_CUDA_Q4_V10_FAST          master switch (default 0)
//   GGML_CUDA_Q4_V10_U2_DGROUP     no-split-K K=512 + T=1..32 direct-grouped U2_512 (default = master)
//   GGML_CUDA_Q4_V10_AIF35_DGROUP  no-split-K K=512 + WARPS=4 T=1..32 direct-grouped AIF35_V3/AIF25_V3 (default = master)
//   GGML_CUDA_Q4_V10_AIF_MOEGLU    fused gate+up+SwiGLU MoE for AIF35_V3/AIF25_V3 T=1..32 (default = master)
//   GGML_CUDA_Q4_V10_B2_FUSE       fused B2 ID remap + B2 add+weighted-reduce + B2 prefill coalescing (default = master)

bool ggml_cuda_q4_v10_u2_dgroup_enabled();
bool ggml_cuda_q4_v10_aif35_dgroup_enabled();
bool ggml_cuda_q4_v10_aif_moeglu_enabled();
bool ggml_cuda_q4_v10_b2_fuse_enabled();

// [Q4_V10_U2_DGROUP] Direct-grouped no-split-K K=512 (and wide T=9..32 split-K K>512) for AIT{2,3,4}_U2_512.
bool ggml_cuda_q4_v10_u2_512_dgroup_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const ggml_tensor         * ids,
        const int8_t              * xq,
        const float               * xs,
        float                     * y_out,
        int M, int K, int n_tok, int n_used, int ne11, int n_expert,
        bool has_y_into);

// [Q4_V10_AIF35_DGROUP] Direct-grouped no-split-K K=512 (and WARPS=4 T=1..32 K!=512) for AIF35_V3 / AIF25_V3 SPAN=256.
bool ggml_cuda_q4_v10_aif_dgroup_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * src0,
        const int8_t              * x_q8,
        const float2              * x_ds,
        const ggml_tensor         * ids,
        ggml_tensor               * dst,
        int M, int K, int n_exp, int n_ids, int n_tok, int ne11);

typedef bool (*q4_v10_is_local_fn)(const ggml_backend_cuda_context &, const ggml_tensor *);

// [Q4_V10_AIF_MOEGLU] Fused gate+up+SwiGLU for AIF35_V3 / AIF25_V3 (SPAN=256, T=1..32, routes <= 256).
// Dry-run (ctx == nullptr) returns 2 on structural match (for graph_optimize alloc-dep registration), 0 otherwise.
int ggml_cuda_try_fuse_q4_v10_aif_moeglu(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph         * cgraph,
        int                         i,
        q4_v10_is_local_fn          is_local = nullptr);

struct q4_v10_b2_remap_match {
    const ggml_tensor * ids_in  = nullptr; // I32 contiguous [n_routes, 1] (or [n_used, n_tok])
    const ggml_tensor * map_f32 = nullptr; // F32 [n_expert + 1] or [n_expert]
    ggml_tensor       * dst     = nullptr; // I32 [n_used, n_tok]
    int64_t             n_expert = 0;
    int                 node_count = 0;    // total nodes in subgraph (return node_count - 1 to skip)
};

// [Q4_V10_B2_REMAP] Match llama_moe_bucket_remap_ids subgraph (12-node sentinel form or 4-node fast form).
bool ggml_cuda_match_q4_v10_b2_remap(
        const ggml_cgraph     * cgraph,
        int                     i,
        q4_v10_b2_remap_match & match);

// Execute fused 1-launch B2 ID remap (dry-run ctx == nullptr returns node_count - 1 on match, 0 otherwise).
int ggml_cuda_try_fuse_q4_v10_b2_remap(
        ggml_backend_cuda_context * ctx,
        const ggml_cgraph         * cgraph,
        int                         i,
        q4_v10_is_local_fn          is_local = nullptr);

// [Q4_V10_B2_ADD_REDUCE] Launch fused ADD(hot, cold) + weighted expert sum (optional + shexp * sigmoid(gate)).
void ggml_cuda_op_q4_v10_b2_add_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * hot,
        const ggml_tensor         * cold,
        const ggml_tensor         * weights,
        ggml_tensor               * dst,
        const ggml_tensor         * gate_logit = nullptr,
        const ggml_tensor         * shexp      = nullptr);
