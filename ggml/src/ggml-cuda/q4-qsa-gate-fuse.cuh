#pragma once

// [Q4_QSA_GATE_FUSE] Fuses the D=256 QSA output sigmoid gate (GGML_OP_QWEN4_ATTN_GATE_MUL),
// optional preceding H256 inverse rotation (TURBO_WHT plain256 or SJ-KVaRN rot256), and optional
// AI65 S128 activation prep directly into the FlashAttention combine/fixup epilogue (0-ULP FP32).
//
// Host-only declarations live here so fattn-common.cuh can include this header without pulling
// ai4.cuh or device kernels into the ~165 template-instances/fattn-*.cu TUs.
// Switch: GGML_CUDA_Q4_QSA_GATE_FUSE=0|1|2 (default 1; =0 off, =2 traps on any 1-bit mismatch).

#include "common.cuh"

#include <cstddef>
#include <cstdint>

int  ggml_cuda_q4_qsa_gate_fuse_mode();
bool ggml_cuda_q4_fa_fixup_fast_explicit_off();

struct ggml_cuda_q4_qsa_gate_fuse_match {
    ggml_tensor * fa   = nullptr;
    ggml_tensor * wht  = nullptr;
    ggml_tensor * rsh  = nullptr;
    ggml_tensor * gate = nullptr;
    int           skip = 0; // nodes after `fa` consumed on fuse (`gate` is at `i + skip`)
};

bool ggml_cuda_q4_qsa_gate_fuse_match_at(
        const ggml_cgraph                * cgraph,
        int                                i,
        ggml_cuda_q4_qsa_gate_fuse_match & out);

typedef void (*ggml_cuda_q4_add_alloc_dep_t)(void * user_data, ggml_tensor * tensor, ggml_tensor * until);

void ggml_cuda_q4_qsa_gate_fuse_add_alloc_deps(
        const ggml_cgraph           * cgraph,
        void                        * user_data,
        ggml_cuda_q4_add_alloc_dep_t  add_alloc_dep);

// Shared helpers for D=256 attention output S128 prep and mode=2 bitwise verification
// (used by q4-attn-out-prep, q4-fa-fixup-fast, and q4-qsa-gate-fuse).
bool ggml_cuda_q4_aop_ranges_overlap(const void * a, size_t a_bytes, const void * b, size_t b_bytes);
bool ggml_cuda_q4_aop_ai65_cache_enabled();
bool ggml_cuda_q4_aop_has_ai65nl_consumer(const ggml_cgraph * cgraph, int start_i, const ggml_tensor * gate);
bool ggml_cuda_q4_aop_reserve_s128(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * key,
        int                         T,
        int                         K,
        int8_t                  * & q_out,
        float                   * & s_out);
enum ggml_cuda_q4_aop_cmp_kind {
    GGML_CUDA_Q4_CMP_ATTN_OUT_PREP  = 0,
    GGML_CUDA_Q4_CMP_FA_FIXUP_FAST  = 1,
    GGML_CUDA_Q4_CMP_QSA_GATE_FUSE  = 2,
};
void ggml_cuda_q4_aop_cmp_u32(
        const void * got, const void * ref, size_t n_u32, int tag, int cmp_kind, cudaStream_t stream);

struct ggml_cuda_q4_qsa_gate_fuse_active {
    bool          apply_wht    = false;
    bool          apply_sj_rot = false;
    bool          want_s128    = false;
    int           T            = 0;
    int           K            = 0;
    int           n_head       = 0;
    ggml_tensor * gate         = nullptr;
    float       * gate_dst     = nullptr;
    const float * q_full       = nullptr;
};

// Mode=2 pool staging in LIFO allocation order (destroyed before caller's ref_fa).
struct ggml_cuda_q4_qsa_gate_fuse_verify_state {
    ggml_cuda_pool_alloc<float>  ref_rot;
    ggml_cuda_pool_alloc<float>  ref_gate;
    ggml_cuda_pool_alloc<int8_t> ref_xq;
    ggml_cuda_pool_alloc<float>  ref_xs;

    explicit ggml_cuda_q4_qsa_gate_fuse_verify_state(ggml_cuda_pool & pool)
        : ref_rot(pool), ref_gate(pool), ref_xq(pool), ref_xs(pool) {}
};

bool ggml_cuda_q4_qsa_gate_fuse_query_fa(
        const ggml_tensor                 * KQV,
        const ggml_tensor                 * Q,
        const float                       * lse_ptr,
        ggml_cuda_q4_qsa_gate_fuse_active & info_out);

void ggml_cuda_q4_qsa_gate_fuse_begin(
        ggml_backend_cuda_context              & ctx,
        const ggml_cuda_q4_qsa_gate_fuse_active & info,
        const float                            * ref_fa_ptr,
        bool                                     ref_fa_already_rotated,
        bool                                   & emit_s128_out,
        int8_t                               * & q_out,
        float                                * & s_out,
        ggml_cuda_q4_qsa_gate_fuse_verify_state * vstate);

void ggml_cuda_q4_qsa_gate_fuse_commit(
        ggml_backend_cuda_context              & ctx,
        const ggml_cuda_q4_qsa_gate_fuse_active & info,
        bool                                     emit_s128,
        const int8_t                           * q_out,
        const float                            * s_out,
        const ggml_cuda_q4_qsa_gate_fuse_verify_state * vstate,
        const char                             * path_tag);

struct ggml_cuda_q4_qsa_gate_fuse_scope {
    bool active = false;
    int  skip   = 0;

    ggml_cuda_q4_qsa_gate_fuse_scope() = default;
    ggml_cuda_q4_qsa_gate_fuse_scope(const ggml_cuda_q4_qsa_gate_fuse_scope &) = delete;
    ggml_cuda_q4_qsa_gate_fuse_scope & operator=(const ggml_cuda_q4_qsa_gate_fuse_scope &) = delete;

    void enter(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i);
    int  finish();
    ~ggml_cuda_q4_qsa_gate_fuse_scope();
};

struct ggml_cuda_q4_qsa_gate_fuse_rot_scope {
    bool entered        = false;
    bool prev_apply_rot = false;

    explicit ggml_cuda_q4_qsa_gate_fuse_rot_scope(const ggml_tensor * fa_dst);
    ggml_cuda_q4_qsa_gate_fuse_rot_scope(const ggml_cuda_q4_qsa_gate_fuse_rot_scope &) = delete;
    ggml_cuda_q4_qsa_gate_fuse_rot_scope & operator=(const ggml_cuda_q4_qsa_gate_fuse_rot_scope &) = delete;

    bool applied() const;
    ~ggml_cuda_q4_qsa_gate_fuse_rot_scope();
};

bool ggml_cuda_q4_qsa_gate_fuse_combine_256_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * KQV,
        const ggml_tensor         * Q,
        const float               * VKQ_parts,
        const float2              * VKQ_meta,
        int                         ne01,
        int                         ne02,
        int                         ne03,
        int                         parallel_blocks,
        bool                        bounded,
        const float               * lse_ptr,
        bool                        l2_discard,
        const float               * ref_fa_ptr);

bool ggml_cuda_q4_qsa_gate_fuse_rot_fallback_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * dst);

bool ggml_cuda_q4_qsa_gate_fuse_fixup_uniform_256_try(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * KQV,
        const ggml_tensor         * Q,
        const float2              * dst_fixup,
        int                         ne01,
        int                         ne02,
        int                         ne12,
        int                         nblocks_stream_k,
        int                         gqa_ratio,
        int                         blocks_per_tile,
        int                         ntiles_dst,
        int                         ncols1,
        int                         ncols2,
        uint3                       fd_iter_j_z_ne12,
        uint3                       fd_iter_j_z,
        uint3                       fd_iter_j,
        const float               * lse_ptr,
        const float               * ref_fa_ptr);
