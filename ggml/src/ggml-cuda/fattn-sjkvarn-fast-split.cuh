#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

// Host-built 288 B group-plan table for single-launch multi-stream SJ-KVaRN 4/4 attention.
// Groups consecutive query rows sharing the same KV stream so CTAs read beg/cnt in O(1)
// instead of scanning per-row metadata serially at thread 0.
struct sjkvarn_kv_group_table {
    int32_t n_groups;
    int32_t first_dummy;  // first padding row, >= M if none
    uint8_t beg[128];
    uint8_t cnt[128];
    uint8_t pad[24];
};

static_assert(sizeof(sjkvarn_kv_group_table) == 288, "sjkvarn_kv_group_table must be 288 bytes");
static_assert(alignof(sjkvarn_kv_group_table) <= 8, "sjkvarn_kv_group_table alignment must fit metadata rows");
static_assert(offsetof(sjkvarn_kv_group_table, first_dummy) == 4, "first_dummy offset mismatch");
static_assert(offsetof(sjkvarn_kv_group_table, beg) == 8, "beg offset mismatch");
static_assert(offsetof(sjkvarn_kv_group_table, cnt) == 136, "cnt offset mismatch");

// Per-stream descriptor for single-launch multi-stream attention via sjkvarn_kv_group_table.
struct sjkvarn_split_stream_desc {
    const char    * body;       // sealed SJ-KVaRN 4/4 body base (all KV heads)
    const int32_t * desc;       // GGML_SJKVARN_DESC_* array (host-written, device-resident)
    const char    * K;          // exact K ring/sink base
    const char    * V;          // exact V ring/sink base
    const __half  * mask;       // F16 mask [n_kv, n_q_mask] for this stream
    int32_t         n_kv;       // real attended KV length (op_params[6], NOT ring tensor height K->ne[1])
    int32_t         full_end;   // exclusive end of 100% full-visible prefix (< 0 -> derive from desc[B])
    int32_t         ex_end;     // exclusive end of exact ring (< 0 -> derive from desc/n_kv)
    int32_t         nb11;       // exact K row stride in bytes
    int32_t         nb12;       // exact K head stride in bytes
    int32_t         nb21;       // exact V row stride in bytes
    int32_t         nb22;       // exact V head stride in bytes
    int32_t         nb31_el;    // mask row stride in half elements
    int32_t         n_q_offset; // starting Q row index in Q buffer for this stream's rows
};

// Runtime kill switches:
//   GGML_SJKVARN_FAST_SPLIT: default 0 (opt-in until full E21 + real-model gate passes)
//   GGML_SJKVARN_COMBINE4X:  default 1 (unless LLAMA_DEFAULTS=legacy or =0)
//   GGML_SJKVARN_KV_GRPTBL:  default 1 (unless LLAMA_DEFAULTS=legacy or =0)
bool ggml_cuda_sjkvarn_fast_split_enabled();
bool ggml_cuda_sjkvarn_combine4x_enabled();
bool ggml_cuda_sjkvarn_kv_grptbl_enabled();

// Host helper: build a 288 B group table from per-row stream IDs (< 0 marks padding/dummy rows).
// Returns 0 if M <= 0, M > 256, or rows cannot fit in 128 groups (prevents uint8 wrap / silent drop).
int sjkvarn_build_kv_group_table(
        sjkvarn_kv_group_table & out,
        const int32_t * stream_ids,
        int M,
        int max_per_group = 8);

// Host helper: floor wave-split count for SWA / multi-stream M=2..12 with L2 fit (min_k_split = 96 for SWA).
int sjkvarn_pick_splits_floor(
        int n_sms,
        int occ_ctas_per_sm,
        int n_qgrps,
        int n_hkv,
        int eff_kv,
        bool is_swa,
        int max_splits);

// ggml graph dispatch hook (keeps IMMA K + exact FP32 HMMA V; returns false to fall back to gqa16h-imma).
// Note: reached from fattn-sjkvarn-gqa16h.cu when GGML_SJKVARN_GQA16H=1 AND GGML_SJKVARN_FAST_SPLIT=1
// (and GGML_SJKVARN_GQA16H_IMMA is unset or 2). Default FAST_SPLIT=0 until full E21 + real-model gate.
bool ggml_cuda_fattn_sj_kvarn_fast_split_try(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * dst,
        int half);

// Direct standalone CUDA launch API (used by multi-stream callers and verification tests).
// Supports single-stream linear, tree-verify (explicit full_end < ex_end), and multi-stream 2u/4u.
// Enforces scratch buffer capacities (part_O_cap_elems, part_L_cap_elems) and honors all kill switches.
bool ggml_cuda_sjkvarn_fast_split_launch(
        const float * Q,
        float * dst,
        float * part_O,
        size_t part_O_cap_elems,
        float2 * part_L,
        size_t part_L_cap_elems,
        const sjkvarn_split_stream_desc * d_streams,
        const sjkvarn_split_stream_desc * h_streams,
        int n_streams,
        const sjkvarn_kv_group_table * d_grptbl,
        const sjkvarn_kv_group_table * h_grptbl,
        const int32_t * d_grp_stream,
        const int32_t * d_row_group,
        int M,
        int n_hkv,
        int half_param,
        float scale,
        int n_sms,
        bool is_swa,
        int override_combine4x,
        int override_n_splits,
        cudaStream_t stream);

// Query compiled kernel attributes (registers, local spills, dynamic SMEM, max CTAs/SM).
struct sjkvarn_fast_split_attrs {
    const char * name;
    int num_regs;
    size_t local_bytes;
    size_t smem_bytes;
    int max_ctas_per_sm;
};

int ggml_cuda_sjkvarn_fast_split_get_attrs(
        int device,
        sjkvarn_fast_split_attrs * out_attrs,
        int max_attrs);
