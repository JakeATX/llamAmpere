// [I8QK] int8-QK prefill flash attention (SageAttention-style). See fattn-i8qk.cuh for the route description.

#include "fattn-i8qk.cuh"
#include "convert.cuh"
#include "turbo-quant.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <cmath>
#include <cstdlib>
#include <cstring>

#define I8QK_BM 128 // query rows per CTA: 8 warps x 16 rows (one query head)
#define I8QK_BN  64 // keys per KV tile
#define I8QK_NW   8 // warps per CTA

static constexpr int i8qk_nthreads = I8QK_NW*WARP_SIZE;

// GGML_CUDA_FA_I8QK_FLAGCACHE: 1 = the classes of the mask tiles are kept from layer to layer while no graph is recorded, 2 = also while one is (i8qk_kept_flags)
static int ggml_cuda_fattn_i8qk_flagcache() {
    static const int which = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_FLAGCACHE");
        return e != nullptr && *e ? atoi(e) : 0;
    }();
    return which;
}

static bool i8qk_mask_is_read_only(const ggml_cgraph * graph, const ggml_tensor * mask) {
    if (graph == nullptr || mask->data == nullptr) {
        return false;
    }
    // Internal expanded/view descriptors can live on the stack and reuse pool
    // storage for different masks. Only cache the graph's actual mask tensor.
    bool graph_mask = false;
    const uintptr_t begin = (uintptr_t) mask->data;
    const size_t bytes = ggml_nbytes(mask);
    for (int i = 0; i < graph->n_nodes; ++i) {
        const ggml_tensor * node = graph->nodes[i];
        graph_mask |= node->op == GGML_OP_FLASH_ATTN_EXT && node->src[3] == mask;
        if (node->op == GGML_OP_NONE || node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE || node->data == nullptr) {
            continue;
        }
        const uintptr_t out = (uintptr_t) node->data;
        if (out >= begin ? out - begin < bytes : begin - out < ggml_nbytes(node)) {
            return false;
        }
    }
    return graph_mask;
}

bool ggml_cuda_fattn_i8qk_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK");
        return e == nullptr || (e[0] == '1' && e[1] == '\0');
    }();
    return v;
}

bool ggml_cuda_fattn_i8qk_f16_enabled() {
    static const bool v = [] {
        // [I8SJ] unset = follow GGML_CUDA_FA_I8QK_SJ (opt-in, default off), explicit value wins.
        const char * e = getenv("GGML_CUDA_FA_I8QK_F16");
        if (e == nullptr) {
            return ggml_cuda_fattn_i8qk_sj_enabled();
        }
        return e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

// [I8SJ] GGML_CUDA_FA_I8QK_SJ=1: the int8 Q.K route inside the SJ-KVaRN prefill only (its expanded f16 K/V scratch: the
// expand-once and head-grouped call sites, and the Inkling D128 inksj route), with the EXT features (LSE / sinks / per-seq mask) it needs there.
// Opt-in, DEFAULT OFF: unset or 0 = off (nothing sets it; the preserved tree set it at Inkling model load, this port
// does not). GGML_CUDA_FA_I8QK=0 turns every i8qk route off. The generic switches GGML_CUDA_FA_I8QK_F16 /
// GGML_CUDA_FA_I8QK_EXT follow SJ when unset (so SJ=1 gives the F16+EXT set, process-wide, which also covers a file
// drafter); with SJ unset they stay 0 as before. An explicit 0/1 on either still wins.
bool ggml_cuda_fattn_i8qk_sj_enabled() {
    static const bool v = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_SJ");
        return ggml_cuda_fattn_i8qk_enabled() && e != nullptr && e[0] == '1' && e[1] == '\0';
    }();
    // [ENGAGEPATH] the first call can come from a fit probe, whose log guard mutes INFO: say it once per log epoch
    static std::atomic<int> logged{-1};
    if (v && ggml_log_once(logged)) {
        GGML_LOG_INFO("%s: [I8SJ] GGML_CUDA_FA_I8QK_SJ=1: int8 Q.K in the SJ-KVaRN prefill (F16/EXT follow it when unset)\n", __func__);
    }
    return v;
}

bool ggml_cuda_fattn_i8qk_ext_enabled() {
    static const bool v = [] {
        // [I8SJ] unset = follow GGML_CUDA_FA_I8QK_SJ (opt-in, default off), explicit value wins.
        const char * e = getenv("GGML_CUDA_FA_I8QK_EXT");
        if (e == nullptr) {
            return ggml_cuda_fattn_i8qk_sj_enabled();
        }
        return e[0] == '1' && e[1] == '\0';
    }();
    return v;
}

// [SPQ] a sparse-attention (QSA) prompt at long context: op param 4 carries the per-query selected-cell count, and once
// the f16 MMA route would gather only the selected cells (fattn.cu shall_use_sparse, the (256, 256, 8, 8) case the SJ-KVaRN
// prefill launches for GQA > 4) the int8-QK kernel, which skips only fully masked 128x64 tiles, does several times more
// work. GGML_CUDA_FA_SPARSE_FIRST=1 lets the gather take those calls (shorter contexts and dense models keep int8 QK).
bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2);

static bool ggml_cuda_fattn_i8qk_sparse_first() {
    static const bool v = [] {
        // default on (owner ruling 2026-10-21); GGML_CUDA_FA_SPARSE_FIRST=0 turns it off
        const char * e = getenv("GGML_CUDA_FA_SPARSE_FIRST");
        return !(e != nullptr && e[0] == '0' && e[1] == '\0');
    }();
    return v;
}

static bool ggml_cuda_fattn_i8qk_yields_to_sparse(int cc, const ggml_tensor * dst) {
    if (!ggml_cuda_fattn_i8qk_sparse_first() || ggml_get_op_params_i32(dst, 4) <= 0) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    if (Q->ne[0] != 256 || V->ne[0] != 256 || K->ne[2] < 1 || Q->ne[2] % K->ne[2] != 0 || Q->ne[2]/K->ne[2] <= 4) {
        return false;
    }
    return ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 8, 8);
}

int ggml_cuda_fattn_i8qk_min_q() {
    static const int v = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_MIN_Q");
        const int n = e ? atoi(e) : 64;
        return n >= 9 ? n : 64; // decode / MTP verify widths 1-8 never take the route
    }();
    return v;
}

// [I8QK v2] route variants (each read once; KCB default on, =0 opts out; other variants stay opt-in):
//   GGML_CUDA_FA_I8QK_PV16=1  (#151) P.V on f16 MMA with an f16 accumulator, O rescaled in half2. Default 0 = f32 sums: an f16
//                             sum drops what a tile of 64 keys adds once it is below 1/2048 of the total. Against
//                             float64 (nearly even weights) the relative squared error is 0.2 at 65536 cells and 0.9
//                             at 1M, with f32 sums 0.0000004 and 0.00009. LLAMA_DEFAULTS=legacy: 1
//   GGML_CUDA_FA_I8QK_KCB=1   (#152) codebook-direct int8 K for tq5_0 / tq6_0 K caches: K is decoded from the codes
//                             inside the mean pass and the quant pass (no f16 K staging, no f16 round trip), smoothed by
//                             the per-channel mean, one f32 scale per (token, 128-value block); with KBLK=0 no mean pass
//                             (pure codebook map round(c*127/c_b), c_b = largest centroid used in the block);
//   GGML_CUDA_FA_I8QK_QH=1    (#154 arm) one Q scale per (query row, 128-dim half) instead of per row;
//   GGML_CUDA_FA_I8QK_Q2L=1   (#154 arm) two-limb Q: q = s*(q1 + q2/254), two int8 MMAs per K fragment;
//   GGML_CUDA_FA_I8QK_KBLK=n  (#155 numerics) K smoothing offset: unset = one mean over all n_kv tokens (v1); 0 = no
//                             smoothing; n (multiple of 64) = a mean per n-token block, frozen per block, with the exact
//                             q.m_b correction added per (query, block) in f32 (softmax is shift-invariant only within
//                             a block). This is the accuracy arm of a persistent int8 K; the K prep still runs per op.
// KCB and QH make QK^T accumulate per 128-dim half (int32 per half, scaled once per half). Q2L and KBLK=n need the
// PV16 kernel registers and switch PV16 on.
struct i8qk_modes {
    bool pv16;
    bool kcb;
    bool qh;
    bool q2l;
    int  kblk; // -1 = global mean (v1), 0 = none, n = block-frozen mean per n tokens
};

static bool i8qk_env_on(const char * name, const bool default_on = false) {
    const char * e = getenv(name);
    return e == nullptr ? default_on : e[0] == '1' && e[1] == '\0';
}

static const i8qk_modes & ggml_cuda_fattn_i8qk_modes() {
    static const i8qk_modes m = [] {
        i8qk_modes r = {
            i8qk_env_on("GGML_CUDA_FA_I8QK_PV16", ggml_defaults_legacy()),
            i8qk_env_on("GGML_CUDA_FA_I8QK_KCB", true),
            i8qk_env_on("GGML_CUDA_FA_I8QK_QH"),
            i8qk_env_on("GGML_CUDA_FA_I8QK_Q2L"),
            -1,
        };
        if (const char * e = getenv("GGML_CUDA_FA_I8QK_KBLK")) {
            const int n = atoi(e);
            if (n == 0 && e[0] == '0' && e[1] == '\0') {
                r.kblk = 0;
            } else if (n >= I8QK_BN && n % I8QK_BN == 0) {
                r.kblk = n;
            } else {
                GGML_LOG_WARN("%s: GGML_CUDA_FA_I8QK_KBLK=%s ignored (0 or a multiple of %d)\n", __func__, e, I8QK_BN);
            }
        }
        if (r.q2l || r.kblk > 0) {
            r.pv16 = true;
        }
        if (r.pv16 || r.kcb || r.qh || r.q2l || r.kblk >= 0) {
            GGML_LOG_INFO("%s: int8-QK v2 modes: pv16=%d kcb=%d qh=%d q2l=%d kblk=%d\n", __func__,
                          r.pv16, r.kcb, r.qh, r.q2l, r.kblk);
        }
        return r;
    }();
    return m;
}

// When GGML_CUDA_FA_I8QK_F16=0 (default): quantized caches only: the int8 K and the f16 K staging / f16 V live in the f16
// K/V reservation the allocator makes for the f16 route of a quantized pair. An f16 K or V has no such reservation, so
// without GGML_CUDA_FA_I8QK_F16=1 it keeps the f16 route rather than taking pool VRAM for int8 K tiles.
static bool i8qk_kv_type_ok(const ggml_tensor * t, const bool f16_ok = false) {
    switch (t->type) {
        case GGML_TYPE_F16:
            // F16 KV read in place (for V, 16-byte rows/slices for cp.async loads; for K, direct read by i8qk_k_quant)
            return f16_ok && t->nb[0] == sizeof(half) && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 &&
                   (t->ne[3] == 1 || t->nb[3] % 16 == 0) && (uintptr_t) t->data % 16 == 0;
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_TURBO2_0:
        case GGML_TYPE_TURBO3_0:
        case GGML_TYPE_TURBO4_0:
        case GGML_TYPE_TQ5_0:
        case GGML_TYPE_TQ6_0: {
            // strided f16 converter (ggml_get_to_fp16_nc_cuda) on a head slice, block-contiguous rows
            const size_t ts = ggml_type_size(t->type);
            return ggml_get_to_fp16_nc_cuda(t->type) != nullptr && t->ne[0] % ggml_blck_size(t->type) == 0 &&
                   t->nb[0] == ts && t->nb[1] % ts == 0 && t->nb[2] % ts == 0 && t->nb[3] % ts == 0;
        }
        default:
            return false;
    }
}

static bool i8qk_applies_impl(int cc, const ggml_tensor * dst, const bool f16_kv) {
    if (!ggml_cuda_fattn_i8qk_enabled() || ggml_cuda_fattn_i8qk_yields_to_sparse(cc, dst)) {
        return false;
    }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(cc); GGML_UNUSED(dst); GGML_UNUSED(f16_kv);
    return false;
#else
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const bool f16_ok = f16_kv || ggml_cuda_fattn_i8qk_f16_enabled();
    const bool ext    = ggml_cuda_fattn_i8qk_ext_enabled() || (f16_kv && ggml_cuda_fattn_i8qk_sj_enabled());

    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * lse   = ggml_flash_attn_ext_get_lse(dst);
    if (Q == nullptr || K == nullptr || V == nullptr) {
        return false;
    }
    if (sinks != nullptr) {
        if (!ext || sinks->type != GGML_TYPE_F32 || !ggml_is_contiguous(sinks) ||
                sinks->ne[0] != Q->ne[2] || sinks->ne[1] != 1 || sinks->ne[2] != 1 || sinks->ne[3] != 1) {
            return false;
        }
    }
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr && (i != 9 || lse == nullptr || !ext)) {
            return false;
        }
    }
    if (lse != nullptr) {
        if (lse->type != GGML_TYPE_F32 || lse->nb[0] != sizeof(float) || lse->nb[1] != (size_t) lse->ne[0]*sizeof(float) ||
                (lse->ne[2] > 1 && lse->nb[2] % sizeof(float) != 0) ||
                lse->ne[0] != Q->ne[2] || lse->ne[1] != Q->ne[1] || lse->ne[2] != Q->ne[3] || lse->ne[3] != 1) {
            return false;
        }
    }
    const int64_t D = Q->ne[0];
    if ((D != 128 && D != 256) || K->ne[0] != D || V->ne[0] != D) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) || Q->nb[1] % 16 != 0 || Q->nb[2] % 16 != 0 ||
            (Q->ne[3] > 1 && Q->nb[3] % 16 != 0) || (uintptr_t) Q->data % 16 != 0) {
        return false;
    }
    // grid limits: query tiles and query heads go to gridDim.y of the tile-flag / attention launches
    if (Q->ne[1] < ggml_cuda_fattn_i8qk_min_q() || Q->ne[1] > int64_t(65535)*I8QK_BM || Q->ne[2] > 65535) {
        return false;
    }
    if (!ext || f16_kv) {
        if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1) {
            return false;
        }
    } else {
        if (Q->ne[3] < 1 || Q->ne[3] > 65535 ||
                (K->ne[3] != 1 && K->ne[3] != Q->ne[3]) ||
                (V->ne[3] != 1 && V->ne[3] != Q->ne[3])) {
            return false;
        }
    }
    if (K->ne[2] < 1 || K->ne[2] != V->ne[2] || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // partial last KV tile only under the opt-in switches (GGML_CUDA_FA_I8QK_F16 / _EXT); the default-on I8SJ caller
    // (f16_kv) keeps the whole-tile rule of the cand base
    if ((ggml_cuda_fattn_i8qk_f16_enabled() || ext) ? (K->ne[1] < 1) : (K->ne[1] < I8QK_BN || K->ne[1] % I8QK_BN != 0)) {
        return false;
    }
    if (K->ne[1] != V->ne[1] || K->ne[1] > (int64_t(1) << 26)) {
        return false;
    }
    if (K == V || V->view_src == K || K->view_src == V ||
            (V->view_src != nullptr && V->view_src == K->view_src && V->view_offs == K->view_offs)) {
        return false;
    }
    if (f16_kv ? (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || !i8qk_kv_type_ok(K, true) || !i8qk_kv_type_ok(V, true))
               : (!i8qk_kv_type_ok(K, f16_ok) || !i8qk_kv_type_ok(V, f16_ok))) {
        return false;
    }
    if (mask != nullptr) {
        const size_t mask_align = (mask->type == GGML_TYPE_I32 || (!ggml_cuda_fattn_i8qk_f16_enabled() && !ext)) ? 4 : sizeof(half);
        if ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_I32) ||
                mask->nb[0] != (mask->type == GGML_TYPE_I32 ? sizeof(uint32_t) : sizeof(half)) ||
                mask->ne[0]*(mask->type == GGML_TYPE_I32 ? 32 : 1) < K->ne[1] || mask->ne[1] < Q->ne[1] ||
                mask->nb[1] % mask_align != 0 || (uintptr_t) mask->data % mask_align != 0) {
            return false;
        }
        if (!ext) {
            if (mask->ne[2] != 1 || mask->ne[3] != 1) {
                return false;
            }
        } else {
            if (mask->ne[2] < 1 || mask->ne[2] > 65535 ||
                    (mask->ne[2] > 1 && mask->nb[2] % mask_align != 0) ||
                    (mask->ne[3] != 1 && mask->ne[3] != Q->ne[3]) ||
                    (mask->ne[3] > 1 && mask->nb[3] % mask_align != 0)) {
                return false;
            }
        }
    }
    float max_bias = 0.0f;
    float softcap  = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    if (dst->type != GGML_TYPE_F32 || dst->ne[0] != D || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] ||
            dst->ne[3] != Q->ne[3] || !ggml_is_contiguous(dst)) {
        return false;
    }
    return true;
#endif
}

bool ggml_cuda_fattn_i8qk_applies(int cc, const ggml_tensor * dst) {
    return i8qk_applies_impl(cc, dst, false);
}

bool ggml_cuda_fattn_i8qk_applies_f16kv(int cc, const ggml_tensor * dst) {
    return i8qk_applies_impl(cc, dst, true);
}

bool ggml_cuda_fattn_i8qk_sj_kvarn_wanted(int cc, const ggml_tensor * dst) {
    if (!ggml_cuda_fattn_i8qk_enabled() || !GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE ||
            ggml_cuda_fattn_i8qk_yields_to_sparse(cc, dst)) {
        return false;
    }
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(dst);
    return false;
#else
    const bool ext = ggml_cuda_fattn_i8qk_ext_enabled() || ggml_cuda_fattn_i8qk_sj_enabled();
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    float max_bias = 0.0f;
    float softcap  = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    const bool sinks_ok = sinks == nullptr ||
        (ext && sinks->type == GGML_TYPE_F32 && ggml_is_contiguous(sinks) &&
         sinks->ne[0] == Q->ne[2] && sinks->ne[1] == 1 && sinks->ne[2] == 1 && sinks->ne[3] == 1);
    const bool mask_ok = mask == nullptr ||
        ((mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32) &&
         mask->ne[3] == 1 &&
         (ext ? (mask->ne[2] >= 1 && mask->ne[2] <= 65535 && (mask->ne[2] == 1 || mask->nb[2] % 4 == 0))
              : mask->ne[2] == 1));
    return Q->type == GGML_TYPE_F32 && Q->ne[0] == 256 && Q->ne[1] >= ggml_cuda_fattn_i8qk_min_q() &&
           sinks_ok && max_bias == 0.0f && softcap == 0.0f && mask_ok;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// device helpers

static __device__ __forceinline__ uint32_t i8qk_smem_u32(const void * p) {
    return (uint32_t) __cvta_generic_to_shared(p);
}

static __device__ __forceinline__ void i8qk_cp_async_16(void * smem, const void * gmem) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE)
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(i8qk_smem_u32(smem)), "l"(gmem));
#else
    GGML_UNUSED(smem); GGML_UNUSED(gmem);
#endif
}

static __device__ __forceinline__ void i8qk_cp_async_16_pred(void * smem, const void * gmem, const bool pred) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE)
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(i8qk_smem_u32(smem)), "l"(gmem), "r"(src_size));
#else
    GGML_UNUSED(smem); GGML_UNUSED(gmem); GGML_UNUSED(pred);
#endif
}

static __device__ __forceinline__ void i8qk_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int n>
static __device__ __forceinline__ void i8qk_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(n));
}

static __device__ __forceinline__ void i8qk_ldmatrix_x4(int (&r)[4], const void * smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(i8qk_smem_u32(smem)));
}

static __device__ __forceinline__ void i8qk_ldmatrix_x4_trans(int (&r)[4], const void * smem) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(i8qk_smem_u32(smem)));
}

// D (16x8 s32) += A (16x32 s8, row) * B (32x8 s8, col)
static __device__ __forceinline__ void i8qk_mma_s8(int (&d)[4], const int (&a)[4], const int b0, const int b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// D (16x8 f32) += A (16x16 f16, row) * B (16x8 f16, col)
static __device__ __forceinline__ void i8qk_mma_f16(float (&d)[4], const uint32_t (&a)[4], const int b0, const int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
                 "{%0, %1, %2, %3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

// D (16x8 f16) += A (16x16 f16, row) * B (16x8 f16, col), f16 accumulator ([I8QK v2] PV16)
static __device__ __forceinline__ void i8qk_mma_f16_h(uint32_t (&d)[2], const uint32_t (&a)[4], const int b0, const int b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

static __device__ __forceinline__ uint32_t i8qk_pack_h2(const float x, const float y) {
    const half2 h = __floats2half2_rn(x, y);
    return *(const uint32_t *) &h;
}

static __device__ __forceinline__ int i8qk_q8(const float x, const float inv) {
    const int q = __float2int_rn(x*inv);
    return max(-127, min(127, q));
}

static __device__ __forceinline__ uint32_t i8qk_pack_s8(const int a, const int b, const int c, const int d) {
    return (uint32_t(a) & 0xFF) | ((uint32_t(b) & 0xFF) << 8) | ((uint32_t(c) & 0xFF) << 16) | ((uint32_t(d) & 0xFF) << 24);
}

// ---------------------------------------------------------------------------------------------------------------------
// K smoothing + quantization

// GGML_CUDA_FA_I8QK_OWN_MEAN (default 1, 0 with LLAMA_DEFAULTS=legacy): the offset of the int8 keys is the mean of the cells that the last query sees, not of all cells
// up to n_kv. n_kv is a multiple of 256, so the cells behind the last token hold what an older chat left there: masked, but they moved the offset, and the same prompt
// had other rounding in a slot that was used before than in a fresh one. Any offset is exact before rounding, the softmax cancels it. The sums are integers in units of
// 2^-24, the smallest step of F16: they have no rounding, so n_kv, which follows the longest chat of all users and sets the chunks, does not move the offset either
static bool i8qk_own_mean() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_OWN_MEAN");
        return !ggml_defaults_legacy() && (e == nullptr || *e == '\0' || atoi(e) != 0);
    }();
    return on;
}

static __device__ __forceinline__ float2 i8qk_mask_pair_safe(const half * mask, const int64_t stride, const int q, const int k, const int n_kv);

static __device__ __forceinline__ long long i8qk_fixed(const float v) {
    return isfinite(v) ? __float2ll_rn(v*16777216.0f) : 0;
}

// Partial per-channel sums of f16 K over a token chunk. grid (nchunks, heads), block D/2.
// own: only the cells that query q sees, as 64-bit integers in partial (twice its size); their number goes to counts [head][chunk]
template <int D, bool own = false>
static __global__ void i8qk_k_mean_partial(const half * __restrict__ K, const int64_t s_tok, const int64_t s_head,
                                           const int n_kv, const int chunk, float * __restrict__ partial,
                                           const half * __restrict__ mask, const int64_t mask_s1, const int q, float * __restrict__ counts) {
    const int c2   = threadIdx.x; // channel pair
    const int head = blockIdx.y;
    const int t0   = blockIdx.x*chunk;
    const int t1   = min(n_kv, t0 + chunk);
    const half2 * Kh = (const half2 *) (K + head*s_head);
    float2    sum = make_float2(0.0f, 0.0f);
    long long fx  = 0, fy = 0;
    int       n   = 0;
    for (int t = t0; t < t1; ++t) {
        if constexpr (own) {
            if (i8qk_mask_pair_safe(mask, mask_s1, q, t, t + 1).x == -INFINITY) {
                continue;
            }
            ++n;
        }
        const float2 v = __half22float2(Kh[(t*s_tok)/2 + c2]);
        if constexpr (own) {
            fx += i8qk_fixed(v.x);
            fy += i8qk_fixed(v.y);
        } else {
            sum.x += v.x;
            sum.y += v.y;
        }
    }
    if constexpr (own) {
        if (c2 == 0) {
            counts[(size_t) head*gridDim.x + blockIdx.x] = n;
        }
        long long * f = (long long *) partial + ((size_t) head*gridDim.x + blockIdx.x)*D;
        f[2*c2 + 0] = fx;
        f[2*c2 + 1] = fy;
        return;
    }
    float * p = partial + ((size_t) head*gridDim.x + blockIdx.x)*D;
    p[2*c2 + 0] = sum.x;
    p[2*c2 + 1] = sum.y;
}

// Ordered (deterministic) reduction of the chunk sums. grid heads, block D.
template <int D>
static __global__ void i8qk_k_mean_final(const float * __restrict__ partial, const int nchunks, const int n_kv,
                                         float * __restrict__ mean, const float * __restrict__ counts = nullptr) {
    const int c    = threadIdx.x;
    const int head = blockIdx.x;
    float m;
    if (counts != nullptr) { // of i8qk_k_mean_partial with own
        long long sum = 0, n = 0;
        for (int i = 0; i < nchunks; ++i) {
            sum += ((const long long *) partial)[((size_t) head*nchunks + i)*D + c];
            n   += (long long) counts[(size_t) head*nchunks + i];
        }
        m = n > 0 ? (float) ((double) sum/16777216.0/(double) n) : 0.0f;
    } else {
        float sum = 0.0f;
        for (int i = 0; i < nchunks; ++i) {
            sum += partial[((size_t) head*nchunks + i)*D + c];
        }
        m = sum / n_kv;
    }
    mean[head*D + c] = isfinite(m) ? m : 0.0f; // a non-finite padding row must not poison every key of the head
}

// [I8QK v2] KBLK: per-channel mean of each blk-token block (the last block may be partial). grid (nblk, heads), block
// D/2; sequential per thread, so deterministic.
template <int D>
static __global__ void i8qk_k_mean_block(const half * __restrict__ K, const int64_t s_tok, const int64_t s_head,
                                         const int n_kv, const int blk, float * __restrict__ mean) {
    const int c2   = threadIdx.x; // channel pair
    const int head = blockIdx.y;
    const int t0   = blockIdx.x*blk;
    const int t1   = min(n_kv, t0 + blk);
    const half2 * Kh = (const half2 *) (K + head*s_head);
    float2 sum = make_float2(0.0f, 0.0f);
    for (int t = t0; t < t1; ++t) {
        const float2 v = __half22float2(Kh[(t*s_tok)/2 + c2]);
        sum.x += v.x;
        sum.y += v.y;
    }
    const float mx = sum.x / (t1 - t0);
    const float my = sum.y / (t1 - t0);
    float * m = mean + ((size_t) head*gridDim.x + blockIdx.x)*D;
    m[2*c2 + 0] = isfinite(mx) ? mx : 0.0f;
    m[2*c2 + 1] = isfinite(my) ? my : 0.0f;
}

// One warp per (token, head): K - mean -> int8 with one f32 scale per token. grid (n_kv_pad/8, heads), block 256.
// NS = scales stored per token (1, or D/128 copies of the token scale for the per-half kernels).
// Ks is strided by n_kv_pad (tail padding tokens [n_kv, n_kv_pad) receive zero scales); Kq stays strided by n_kv.
// blk > 0: mean holds nblk per-block means per head ([head][block][D]), token tok uses block tok/blk; blk 0: one mean
// per head.
template <int D, int NS>
static __global__ void i8qk_k_quant(const half * __restrict__ K, const int64_t s_tok, const int64_t s_head,
                                    const float * __restrict__ mean, const int n_kv, const int n_kv_pad,
                                    const int blk, const int nblk, int8_t * __restrict__ Kq, float * __restrict__ Ks) {
    constexpr int E = D/WARP_SIZE; // 8 (D 256) or 4 (D 128) channels per lane
    const int lane = threadIdx.x % WARP_SIZE;
    const int tok  = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int head = blockIdx.y;
    if (tok >= n_kv) {
        if (tok < n_kv_pad && lane < NS) {
            Ks[((size_t) head*n_kv_pad + tok)*NS + lane] = 0.0f;
        }
        return;
    }
    const half * src = K + head*s_head + tok*s_tok + lane*E;
    const float * mu = mean + ((size_t) head*nblk + (blk > 0 ? tok/blk : 0))*D + lane*E;

    float x[E];
    if constexpr (E == 8) {
        const uint4 raw = *(const uint4 *) src;
        const half2 * h = (const half2 *) &raw;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            x[2*i + 0] = f.x;
            x[2*i + 1] = f.y;
        }
    } else {
        const uint2 raw = *(const uint2 *) src;
        const half2 * h = (const half2 *) &raw;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float2 f = __half22float2(h[i]);
            x[2*i + 0] = f.x;
            x[2*i + 1] = f.y;
        }
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        x[i] -= mu[i];
        amax = fmaxf(amax, fabsf(x[i]));
    }
#pragma unroll
    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
    }
    const bool  fin = isfinite(amax);
    const float inv = fin && amax > 0.0f ? 127.0f/amax : 0.0f; // a non-finite (padding) row becomes 0 with scale 0
    uint32_t packed[E/4];
#pragma unroll
    for (int i = 0; i < E/4; ++i) {
        packed[i] = i8qk_pack_s8(i8qk_q8(x[4*i + 0], inv), i8qk_q8(x[4*i + 1], inv),
                                 i8qk_q8(x[4*i + 2], inv), i8qk_q8(x[4*i + 3], inv));
    }
    int8_t * dstq = Kq + ((size_t) head*n_kv + tok)*D + lane*E;
    if constexpr (E == 8) {
        *(uint2 *) dstq = make_uint2(packed[0], packed[1]);
    } else {
        *(uint32_t *) dstq = packed[0];
    }
    if (lane < NS) {
        Ks[((size_t) head*n_kv_pad + tok)*NS + lane] = fin ? amax/127.0f : 0.0f;
    }
}

// [I8QK v2] KCB (#152): partial per-channel sums of a tq5_0 / tq6_0 K straight from the codes (no f16 staging).
// grid (nchunks, heads), block D/2 (one channel pair per thread); feeds i8qk_k_mean_final. own: as in i8qk_k_mean_partial
template <int D, ggml_type type, bool own = false>
static __global__ void i8qk_k_cb_mean_partial(const char * __restrict__ K, const int64_t nb1, const int64_t nb2,
                                              const int n_kv, const int chunk, float * __restrict__ partial,
                                              const half * __restrict__ mask, const int64_t mask_s1, const int q, float * __restrict__ counts) {
    const int c  = 2*threadIdx.x; // first channel of the pair
    const int b  = c/128;
    const int jj = c%128;
    const int head = blockIdx.y;
    const int t0   = blockIdx.x*chunk;
    const int t1   = min(n_kv, t0 + chunk);
    float2    sum = make_float2(0.0f, 0.0f);
    long long fx  = 0, fy = 0;
    int       n   = 0;
    for (int t = t0; t < t1; ++t) {
        if constexpr (own) {
            if (i8qk_mask_pair_safe(mask, mask_s1, q, t, t + 1).x == -INFINITY) {
                continue;
            }
            ++n;
        }
        const char * row = K + head*nb2 + t*nb1;
        float2 v;
        if constexpr (type == GGML_TYPE_TQ5_0) {
            const block_tq5_0 * x = (const block_tq5_0 *) row + b;
            const float norm = __half2float(x->norm);
            v = make_float2(tq5_dequant_element(x, jj, norm), tq5_dequant_element(x, jj + 1, norm));
        } else {
            const block_tq6_0 * x = (const block_tq6_0 *) row + b;
            const float norm = __half2float(x->norm);
            v = make_float2(tq6_dequant_element(x, jj, norm), tq6_dequant_element(x, jj + 1, norm));
        }
        if constexpr (own) {
            fx += i8qk_fixed(v.x);
            fy += i8qk_fixed(v.y);
        } else {
            sum.x += v.x;
            sum.y += v.y;
        }
    }
    if constexpr (own) {
        if (c == 0) {
            counts[(size_t) head*gridDim.x + blockIdx.x] = n;
        }
        long long * f = (long long *) partial + ((size_t) head*gridDim.x + blockIdx.x)*D;
        f[c + 0] = fx;
        f[c + 1] = fy;
        return;
    }
    float * p = partial + ((size_t) head*gridDim.x + blockIdx.x)*D;
    p[c + 0] = sum.x;
    p[c + 1] = sum.y;
}

// [I8QK v2] KCB (#152): tq5_0 / tq6_0 K codes -> int8 in one pass: x = centroid*norm - mean (mean = nullptr: no
// smoothing, i.e. the pure codebook map round(c*127/c_b) with c_b the largest centroid used in the block), one f32
// scale amax/127 per (token, 128-value block). One warp per (token, head), E = D/32 consecutive values per lane, 128/E
// lanes per block. grid (n_kv/8, heads), block 256. A non-finite row (padding) gives zero codes and scale 0.
template <int D, ggml_type type>
static __global__ void i8qk_k_codebook(const char * __restrict__ K, const int64_t nb1, const int64_t nb2, const int n_kv,
                                       const int n_kv_pad, const float * __restrict__ mean, int8_t * __restrict__ Kq,
                                       float * __restrict__ Ks) {
    static_assert(type == GGML_TYPE_TQ5_0 || type == GGML_TYPE_TQ6_0, "i8qk codebook: tq5_0 / tq6_0 only");
    constexpr int E  = D/WARP_SIZE;
    constexpr int NB = D/128;
    constexpr int LB = 128/E;                             // lanes per 128-value block (16 or 32)
    constexpr int NC = type == GGML_TYPE_TQ5_0 ? 16 : 64; // tq5_0: magnitude table; tq6_0: signed table over all codes
    __shared__ float lut[NC];
    if (threadIdx.x < NC) {
        lut[threadIdx.x] = type == GGML_TYPE_TQ5_0 ? TQ5_CENTROIDS[16 + threadIdx.x] : TQ6_CENTROIDS[threadIdx.x];
    }
    __syncthreads();

    const int lane = threadIdx.x % WARP_SIZE;
    const int tok  = blockIdx.x*(blockDim.x/WARP_SIZE) + threadIdx.x/WARP_SIZE;
    const int head = blockIdx.y;
    const int b = (lane*E)/128; // block within the row
    const int j = (lane*E)%128; // first value within the block (multiple of E)
    if (tok >= n_kv) {
        if (tok < n_kv_pad && j == 0) {
            Ks[((size_t) head*n_kv_pad + tok)*NB + b] = 0.0f;
        }
        return;
    }
    const char * row = K + head*nb2 + tok*nb1;

    float x[E];
    float norm;
    if constexpr (type == GGML_TYPE_TQ5_0) {
        const block_tq5_0 * xb = (const block_tq5_0 *) row + b;
        norm = __half2float(xb->norm);
        const uint32_t sg = (uint32_t) xb->qh[j/8] >> (j%8);
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const float m = lut[(xb->qs[(j + i)/2] >> (((j + i)%2)*4)) & 0xF];
            x[i] = ((sg >> i) & 1) ? -m : m;
        }
    } else {
        const block_tq6_0 * xb = (const block_tq6_0 *) row + b;
        norm = __half2float(xb->norm);
#pragma unroll
        for (int i = 0; i < E; ++i) {
            const int lo = (xb->qs[(j + i)/2] >> (((j + i)%2)*4)) & 0xF;
            const int hi = (xb->qh[(j + i)/4] >> (((j + i)%4)*2)) & 0x3;
            x[i] = lut[lo | (hi << 4)];
        }
    }
    const float * mu = mean ? mean + (size_t) head*D + lane*E : nullptr;
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < E; ++i) {
        x[i] = x[i]*norm - (mu ? mu[i] : 0.0f);
        amax = fmaxf(amax, fabsf(x[i]));
    }
#pragma unroll
    for (int o = LB/2; o > 0; o >>= 1) { // lanes of one block are an aligned group of LB
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
    }
    const bool  fin = isfinite(norm) && isfinite(amax); // fmaxf drops NaN: test the block norm itself
    const float inv = fin && amax > 0.0f ? 127.0f/amax : 0.0f;
    uint32_t packed[E/4];
#pragma unroll
    for (int i = 0; i < E/4; ++i) {
        packed[i] = i8qk_pack_s8(i8qk_q8(x[4*i + 0], inv), i8qk_q8(x[4*i + 1], inv),
                                 i8qk_q8(x[4*i + 2], inv), i8qk_q8(x[4*i + 3], inv));
    }
    int8_t * dstq = Kq + ((size_t) head*n_kv + tok)*D + lane*E;
    if constexpr (E == 8) {
        *(uint2 *) dstq = make_uint2(packed[0], packed[1]);
    } else {
        *(uint32_t *) dstq = packed[0];
    }
    if (j == 0) {
        Ks[((size_t) head*n_kv_pad + tok)*NB + b] = fin ? amax/127.0f : 0.0f;
    }
}

// A negative row stride tags packed words; positive strides retain the f16 reader.
// Unbounded pair reader for the #210 PP kernel (fattn-i8qk-pp.cuh; its tiles never straddle n_kv). The cand8 form,
// plus a scalar fallback for a 2-byte-aligned f16 row (the i8x review relaxed the mask alignment to sizeof(half)):
// same values either way (cand9 build fix after 5d817da9d removed it).
static __device__ __forceinline__ float2 i8qk_mask_pair(const half * mask, const int64_t stride, const int q, const int k) {
    if (stride < 0) {
        const uint32_t * row = (const uint32_t *) mask + int64_t(q)*(-stride);
        const uint32_t bits = row[k >> 5] >> (k & 31);
        return make_float2((bits & 1u) ? 0.0f : -INFINITY, (bits & 2u) ? 0.0f : -INFINITY);
    }
    const half * p = mask + int64_t(q)*stride + k;
    if (((uintptr_t) p & 3) == 0) {
        return __half22float2(*(const half2 *) p);
    }
    return make_float2(__half2float(p[0]), __half2float(p[1]));
}

static __device__ __forceinline__ float2 i8qk_mask_pair_safe(const half * mask, const int64_t stride, const int q, const int k,
                                                             const int n_kv) {
    if (stride < 0) {
        const uint32_t * row = (const uint32_t *) mask + int64_t(q)*(-stride);
        const uint32_t bits = row[k >> 5] >> (k & 31);
        return make_float2((bits & 1u) ? 0.0f : -INFINITY,
                           (k + 1 < n_kv && (bits & 2u)) ? 0.0f : -INFINITY);
    }
    const half * p = mask + int64_t(q)*stride + k;
    if (k + 1 < n_kv) {
        if (((uintptr_t) p & 3) == 0) {
            return __half22float2(*(const half2 *) p);
        }
        return make_float2(__half2float(p[0]), __half2float(p[1]));
    }
    return make_float2(__half2float(p[0]), -INFINITY);
}

// Per (mask plane, query tile, KV tile) mask class: 0 = every visible element -inf (skip), 1 = all 0 (no mask), 2 = mixed.
// grid (n_ktiles, n_qtiles, mask_ne2), block 256.
static __global__ void i8qk_tile_flags(const half * __restrict__ mask, const int64_t mask_nb2, const int64_t s1,
                                       const int n_q, const int n_kv, uint8_t * __restrict__ flags) {
    const int kt = blockIdx.x;
    const int qt = blockIdx.y;
    const int mh = blockIdx.z;
    const half * mask_h = (const half *) ((const char *) mask + (int64_t) mh*mask_nb2);
    int all_ninf = 1;
    int all_zero = 1;
    for (int i = threadIdx.x; i < I8QK_BM*I8QK_BN/2; i += blockDim.x) {
        const int row = i / (I8QK_BN/2);
        const int c2  = i % (I8QK_BN/2);
        const int q   = qt*I8QK_BM + row;
        const int k   = kt*I8QK_BN + 2*c2;
        if (q < n_q && k < n_kv) {
            const float2 m = i8qk_mask_pair_safe(mask_h, s1, q, k, n_kv);
            const bool k1_valid = k + 1 < n_kv;
            all_ninf &= (isinf(m.x) && m.x < 0.0f) && (!k1_valid || (isinf(m.y) && m.y < 0.0f));
            all_zero &= m.x == 0.0f && (!k1_valid || m.y == 0.0f);
        }
    }
    all_ninf = __syncthreads_and(all_ninf);
    all_zero = __syncthreads_and(all_zero);
    if (threadIdx.x == 0) {
        flags[((size_t) mh*gridDim.y + qt)*gridDim.x + kt] = all_ninf ? 0 : (all_zero ? 1 : 2);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// attention kernel

// NS = Q and K scales per row / token: 1 (v1: per row / per token) or D/128 (per 128-dim half: KCB / QH)
template <int D, int NS>
struct i8qk_smem {
    static constexpr int q_stride = D + 16;   // bytes per int8 Q row (+16: ldmatrix rows hit distinct banks)
    static constexpr int k_stride = D + 16;   // bytes per int8 K row
    static constexpr int v_stride = 2*D + 16; // bytes per f16 V row
    static constexpr int q_off   = 0;
    static constexpr int k_off   = q_off   + I8QK_BM*q_stride;
    static constexpr int v_off   = k_off   + I8QK_BN*k_stride;
    static constexpr int ks_off  = v_off   + I8QK_BN*v_stride;
    static constexpr int qs_off  = ks_off  + I8QK_BN*NS*int(sizeof(float));
    static constexpr int kcs_off = qs_off  + I8QK_BM*NS*int(sizeof(float)); // unshifted q.kmean*scale_log2 per row
    static constexpr int bytes   = kcs_off + I8QK_BM*int(sizeof(float));
};

// PV16: f16 P.V accumulator (#151). NS: see i8qk_smem. Q2L: two-limb Q (#154 arm); limb 1 lives in registers, limb 2
// in the Q shared-memory tile. KBF: block-frozen K offsets (#155): K tile j was smoothed by the mean m_b of block
// b = j/blk_tiles (kmean [kv head][block][D]), so q.m_b (f32, from the unquantized Q row) is added back to every score of
// the block. The v1 kernel is <D, false, 1, false, false>.
template <int D, bool PV16, int NS, bool Q2L, bool KBF>
__launch_bounds__(I8QK_NW*WARP_SIZE, 1)
static __global__ void i8qk_flash_attn(
        const char * __restrict__ Q, const int64_t q_nb1, const int64_t q_nb2,
        const int8_t * __restrict__ Kq, const float * __restrict__ Ksc,
        const char * __restrict__ V, const int64_t v_nb1, const int64_t v_nb2,
        const half * __restrict__ mask, const int64_t mask_s1, const int64_t mask_nb2, const int mask_ne2,
        const uint8_t * __restrict__ flags, const int n_qtiles, const int n_ktiles,
        float * __restrict__ dst, const int64_t dst_s_head, const int64_t dst_s_q,
        const float * __restrict__ sinks, float * __restrict__ lse, const int64_t lse_s_q,
        const int head0, const int n_q, const int n_kv, const int n_kv_pad, const int gqa, const float scale_log2,
        const float * __restrict__ kmean, const int blk_tiles, const int nblk) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    static_assert(NS == 1 || NS == D/128, "i8qk: NS must be 1 or D/128");
    constexpr int KS_PER = (D/32)/NS; // k32 steps per scale group
    using L = i8qk_smem<D, NS>;
    extern __shared__ __align__(16) char smem[];
    int8_t * Qs  = (int8_t *) (smem + L::q_off);
    int8_t * Ks  = (int8_t *) (smem + L::k_off);
    char   * Vs  =            (smem + L::v_off);
    float  * Kss = (float  *) (smem + L::ks_off);
    float  * Qss = (float  *) (smem + L::qs_off);
    float  * Kcs = (float  *) (smem + L::kcs_off);

    const int tid  = threadIdx.x;
    const int lane = tid % WARP_SIZE;
    const int warp = tid / WARP_SIZE;
    const int g    = lane / 4;
    const int t    = lane % 4;
    const int qt   = blockIdx.x;
    const int h    = blockIdx.y;      // query head within the launched group
    const int kvh  = h / gqa;
    const int q0   = qt*I8QK_BM;
    const int mh   = mask_ne2 > 1 ? (head0 + h)%mask_ne2 : 0;

    const half    * mask_h = mask ? (const half *) ((const char *) mask + (int64_t) mh*mask_nb2) : nullptr;
    const uint8_t * fl     = flags + ((size_t) mh*n_qtiles + qt)*n_ktiles;

    const int8_t * Kq_h  = Kq  + (size_t) kvh*n_kv*D;
    const float  * Ksc_h = Ksc + (size_t) kvh*n_kv_pad*NS;
    const char   * V_h   = V   + kvh*v_nb2;

    auto load_K = [&](const int j) {
        constexpr int chunks_row = D/16;
        const int k_base = j*I8QK_BN;
        if (k_base + I8QK_BN <= n_kv) {
            for (int i = tid; i < I8QK_BN*chunks_row; i += i8qk_nthreads) {
                const int row = i / chunks_row;
                const int c   = i % chunks_row;
                i8qk_cp_async_16(Ks + row*L::k_stride + c*16, Kq_h + ((size_t) k_base + row)*D + c*16);
            }
        } else {
            for (int i = tid; i < I8QK_BN*chunks_row; i += i8qk_nthreads) {
                const int row = i / chunks_row;
                const int c   = i % chunks_row;
                const bool ok = k_base + row < n_kv;
                const int  kr = ok ? k_base + row : 0;
                i8qk_cp_async_16_pred(Ks + row*L::k_stride + c*16, Kq_h + (size_t) kr*D + c*16, ok);
            }
        }
        if (tid < I8QK_BN*NS/4) {
            i8qk_cp_async_16(Kss + tid*4, Ksc_h + (size_t) j*I8QK_BN*NS + tid*4);
        }
    };
    auto load_V = [&](const int j) {
        constexpr int chunks_row = 2*D/16;
        const int k_base = j*I8QK_BN;
        if (k_base + I8QK_BN <= n_kv) {
            for (int i = tid; i < I8QK_BN*chunks_row; i += i8qk_nthreads) {
                const int row = i / chunks_row;
                const int c   = i % chunks_row;
                i8qk_cp_async_16(Vs + row*L::v_stride + c*16, V_h + ((int64_t) k_base + row)*v_nb1 + c*16);
            }
        } else {
            for (int i = tid; i < I8QK_BN*chunks_row; i += i8qk_nthreads) {
                const int row = i / chunks_row;
                const int c   = i % chunks_row;
                const bool ok = k_base + row < n_kv;
                const int  kr = ok ? k_base + row : 0;
                i8qk_cp_async_16_pred(Vs + row*L::v_stride + c*16, V_h + (int64_t) kr*v_nb1 + c*16, ok);
            }
        }
    };
    auto next_tile = [&](int j) {
        for (++j; j < n_ktiles; ++j) {
            if (fl[j] != 0) {
                return j;
            }
        }
        return -1;
    };

    int j = next_tile(-1);
    if (j >= 0) {
        load_K(j);
    }
    i8qk_cp_async_commit();

    const int8_t * Qw = Qs + (warp*16)*L::q_stride;
    const int lrow = lane % 8;
    const int lmat = lane / 8;

    // With global K-mean smoothing (!KBF), scores are shifted by -scale_log2 * dot(Q, mu); sinks and LSE compare
    // against unshifted logits, so capture that per-row correction during pass-0 Q load and restore it at the end.
    const bool kmean_corr = !KBF && kmean != nullptr && (sinks != nullptr || lse != nullptr);

    // Q tile -> int8 rows in shared memory, NS f32 scales per row (softmax scale and log2(e) folded in). Lane value
    // group i (4 values at i*128 + lane*4) lies in 128-dim half i. Two-limb Q: pass 0 writes limb 1 and moves it to
    // registers, pass 1 writes limb 2 (residual in units of s/254) over it; each warp only touches its own 16 rows.
    int QA1[Q2L ? D/32 : 1][4];
    GGML_UNUSED(QA1);
#pragma unroll
    for (int pass = 0; pass < (Q2L ? 2 : 1); ++pass) {
        for (int r = 0; r < 16; ++r) {
            const int row = warp*16 + r;
            const int q   = q0 + row;
            float4 x[D/128];
            float amax[D/128];
#pragma unroll
            for (int i = 0; i < D/128; ++i) {
                amax[i] = 0.0f;
            }
            if (q < n_q) {
                const float * Qr = (const float *) (Q + q*q_nb1 + h*q_nb2);
#pragma unroll
                for (int i = 0; i < D/128; ++i) {
                    x[i] = *(const float4 *) (Qr + i*128 + lane*4);
                    amax[NS == 1 ? 0 : i] = fmaxf(amax[NS == 1 ? 0 : i],
                        fmaxf(fmaxf(fabsf(x[i].x), fabsf(x[i].y)), fmaxf(fabsf(x[i].z), fabsf(x[i].w))));
                }
            } else {
#pragma unroll
                for (int i = 0; i < D/128; ++i) {
                    x[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
            if constexpr (!KBF) {
                if (kmean_corr && (!Q2L || pass == 0)) {
                    float qmu = 0.0f;
                    if (q < n_q) {
                        const float * mb = kmean + (size_t) kvh*D;
#pragma unroll
                        for (int i = 0; i < D/128; ++i) {
                            const float4 mv = *(const float4 *) (mb + i*128 + lane*4);
                            qmu += x[i].x*mv.x + x[i].y*mv.y + x[i].z*mv.z + x[i].w*mv.w;
                        }
                    }
#pragma unroll
                    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
                        qmu += __shfl_xor_sync(0xFFFFFFFF, qmu, o);
                    }
                    if (lane == 0) {
                        Kcs[row] = qmu*scale_log2;
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < NS; ++i) {
#pragma unroll
                for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
                    amax[i] = fmaxf(amax[i], __shfl_xor_sync(0xFFFFFFFF, amax[i], o));
                }
            }
#pragma unroll
            for (int i = 0; i < D/128; ++i) {
                const float am  = amax[NS == 1 ? 0 : i];
                const float inv = am > 0.0f ? 127.0f/am : 0.0f;
                uint32_t pk;
                if (!Q2L || pass == 0) {
                    pk = i8qk_pack_s8(i8qk_q8(x[i].x, inv), i8qk_q8(x[i].y, inv), i8qk_q8(x[i].z, inv), i8qk_q8(x[i].w, inv));
                } else {
                    // residual x - s*q1 (s = am/127), in units of s/254: |r| <= 127 up to rounding
                    const float s   = am/127.0f;
                    const float inv2 = am > 0.0f ? 254.0f/s : 0.0f;
                    pk = i8qk_pack_s8(i8qk_q8(x[i].x - s*i8qk_q8(x[i].x, inv), inv2),
                                      i8qk_q8(x[i].y - s*i8qk_q8(x[i].y, inv), inv2),
                                      i8qk_q8(x[i].z - s*i8qk_q8(x[i].z, inv), inv2),
                                      i8qk_q8(x[i].w - s*i8qk_q8(x[i].w, inv), inv2));
                }
                *(uint32_t *) (Qs + row*L::q_stride + i*128 + lane*4) = pk;
            }
#pragma unroll
            for (int i = 0; i < NS; ++i) {
                if (lane == i) {
                    Qss[row*NS + i] = (Q2L ? amax[i]/(127.0f*254.0f) : amax[i]/127.0f)*scale_log2;
                }
            }
        }
        if constexpr (Q2L) {
            if (pass == 0) {
                __syncwarp();
#pragma unroll
                for (int ks = 0; ks < D/32; ++ks) {
                    i8qk_ldmatrix_x4(QA1[ks], Qw + (lrow + (lmat & 1)*8)*L::q_stride + ks*32 + (lmat >> 1)*16);
                }
                __syncwarp();
            }
        }
    }
    __syncthreads();
    float sq0[NS], sq1[NS];
#pragma unroll
    for (int i = 0; i < NS; ++i) {
        sq0[i] = Qss[(warp*16 + g)*NS + i];
        sq1[i] = Qss[(warp*16 + g + 8)*NS + i];
    }

    float    O  [PV16 ? 1 : D/8][4];
    uint32_t O16[PV16 ? D/8 : 1][2];
    GGML_UNUSED(O); GGML_UNUSED(O16);
    if constexpr (PV16) {
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            O16[i][0] = O16[i][1] = 0u;
        }
    } else {
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            O[i][0] = O[i][1] = O[i][2] = O[i][3] = 0.0f;
        }
    }
    float m0 = -INFINITY, m1 = -INFINITY; // running row max (log2 domain), rows g and g + 8
    float l0 = 0.0f,      l1 = 0.0f;      // per-thread partial row sums

    int   kb_cur = -1;                    // KBF: block of the cached corrections
    float kc0 = 0.0f, kc1 = 0.0f;         // KBF: q.m_b x scale_log2 for rows g and g + 8
    GGML_UNUSED(kb_cur); GGML_UNUSED(kc0); GGML_UNUSED(kc1);

    while (j >= 0) {
        const int jn = next_tile(j);
        const uint8_t flag = fl[j];

        i8qk_cp_async_wait<0>();
        __syncthreads(); // K_j landed; every warp is done with V_{j-1}
        load_V(j);
        i8qk_cp_async_commit();

        // S = Q K^T (int8 MMA, int32 accumulation per scale group), dequantized by the row x token scales
        float Sf[I8QK_BN/8][4];
#pragma unroll
        for (int sg = 0; sg < NS; ++sg) {
            int S[I8QK_BN/8][4];
#pragma unroll
            for (int i = 0; i < I8QK_BN/8; ++i) {
                S[i][0] = S[i][1] = S[i][2] = S[i][3] = 0;
            }
#pragma unroll
            for (int limb = 0; limb < (Q2L ? 2 : 1); ++limb) {
                if (Q2L && limb == 1) {
                    // q1*254 + q2: |S| <= 127*127*D*255 < 2^31 at D 256
#pragma unroll
                    for (int i = 0; i < I8QK_BN/8; ++i) {
                        S[i][0] *= 254; S[i][1] *= 254; S[i][2] *= 254; S[i][3] *= 254;
                    }
                }
#pragma unroll
                for (int ks = sg*KS_PER; ks < (sg + 1)*KS_PER; ++ks) {
                    int A[4];
                    if constexpr (Q2L) {
                        if (limb == 0) {
                            A[0] = QA1[ks][0]; A[1] = QA1[ks][1]; A[2] = QA1[ks][2]; A[3] = QA1[ks][3];
                        } else {
                            i8qk_ldmatrix_x4(A, Qw + (lrow + (lmat & 1)*8)*L::q_stride + ks*32 + (lmat >> 1)*16);
                        }
                    } else {
                        i8qk_ldmatrix_x4(A, Qw + (lrow + (lmat & 1)*8)*L::q_stride + ks*32 + (lmat >> 1)*16);
                    }
#pragma unroll
                    for (int np = 0; np < I8QK_BN/16; ++np) {
                        int B[4];
                        i8qk_ldmatrix_x4(B, Ks + (np*16 + lrow + (lmat >> 1)*8)*L::k_stride + ks*32 + (lmat & 1)*16);
                        i8qk_mma_s8(S[2*np + 0], A, B[0], B[1]);
                        i8qk_mma_s8(S[2*np + 1], A, B[2], B[3]);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < I8QK_BN/8; ++nt) {
                const int col = nt*8 + 2*t;
                const float sk0 = Kss[(col + 0)*NS + sg];
                const float sk1 = Kss[(col + 1)*NS + sg];
                if (sg == 0) {
                    Sf[nt][0] = float(S[nt][0])*sq0[sg]*sk0;
                    Sf[nt][1] = float(S[nt][1])*sq0[sg]*sk1;
                    Sf[nt][2] = float(S[nt][2])*sq1[sg]*sk0;
                    Sf[nt][3] = float(S[nt][3])*sq1[sg]*sk1;
                } else {
                    Sf[nt][0] += float(S[nt][0])*sq0[sg]*sk0;
                    Sf[nt][1] += float(S[nt][1])*sq0[sg]*sk1;
                    Sf[nt][2] += float(S[nt][2])*sq1[sg]*sk0;
                    Sf[nt][3] += float(S[nt][3])*sq1[sg]*sk1;
                }
            }
        }

        if constexpr (KBF) {
            const int kb = j / blk_tiles;
            if (kb != kb_cur) {
                kb_cur = kb;
                const float * mb = kmean + ((size_t) kvh*nblk + kb)*D;
                float4 mv[D/128];
#pragma unroll
                for (int i = 0; i < D/128; ++i) {
                    mv[i] = *(const float4 *) (mb + i*128 + lane*4);
                }
                for (int r = 0; r < 16; ++r) {
                    const int q = q0 + warp*16 + r;
                    float c = 0.0f;
                    if (q < n_q) {
                        const float * Qr = (const float *) (Q + q*q_nb1 + h*q_nb2);
#pragma unroll
                        for (int i = 0; i < D/128; ++i) {
                            const float4 x = *(const float4 *) (Qr + i*128 + lane*4);
                            c += x.x*mv[i].x + x.y*mv[i].y + x.z*mv[i].z + x.w*mv[i].w;
                        }
                    }
#pragma unroll
                    for (int o = WARP_SIZE/2; o > 0; o >>= 1) {
                        c += __shfl_xor_sync(0xFFFFFFFF, c, o);
                    }
                    if (r == g) {
                        kc0 = c*scale_log2;
                    }
                    if (r == g + 8) {
                        kc1 = c*scale_log2;
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < I8QK_BN/8; ++nt) {
                Sf[nt][0] += kc0;
                Sf[nt][1] += kc0;
                Sf[nt][2] += kc1;
                Sf[nt][3] += kc1;
            }
        }

        // mask, online softmax (log2 domain)
        float mx0 = -INFINITY, mx1 = -INFINITY;
        const int qa = q0 + warp*16 + g;
        const int qb = qa + 8;
        const int  k_base    = j*I8QK_BN;
        const bool partial_k = k_base + I8QK_BN > n_kv;
#pragma unroll
        for (int nt = 0; nt < I8QK_BN/8; ++nt) {
            const int k = k_base + nt*8 + 2*t;
            if (partial_k && k >= n_kv) {
                Sf[nt][0] = -INFINITY;
                Sf[nt][1] = -INFINITY;
                Sf[nt][2] = -INFINITY;
                Sf[nt][3] = -INFINITY;
            } else {
                if (flag == 2) {
                    if (qa < n_q) {
                        const float2 mk = i8qk_mask_pair_safe(mask_h, mask_s1, qa, k, n_kv);
                        Sf[nt][0] += mk.x*1.4426950408889634f;
                        Sf[nt][1] += mk.y*1.4426950408889634f;
                    }
                    if (qb < n_q) {
                        const float2 mk = i8qk_mask_pair_safe(mask_h, mask_s1, qb, k, n_kv);
                        Sf[nt][2] += mk.x*1.4426950408889634f;
                        Sf[nt][3] += mk.y*1.4426950408889634f;
                    }
                }
                if (partial_k && k + 1 >= n_kv) {
                    Sf[nt][1] = -INFINITY;
                    Sf[nt][3] = -INFINITY;
                }
            }
            mx0 = fmaxf(mx0, fmaxf(Sf[nt][0], Sf[nt][1]));
            mx1 = fmaxf(mx1, fmaxf(Sf[nt][2], Sf[nt][3]));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFF, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFF, mx1, 2));

        const float mn0 = fmaxf(m0, mx0);
        const float mn1 = fmaxf(m1, mx1);
        const float mu0 = mn0 == -INFINITY ? 0.0f : mn0; // fully masked so far: keep every term at exp2(-inf) = 0
        const float mu1 = mn1 == -INFINITY ? 0.0f : mn1;
        const float a0  = exp2f(m0 - mu0);
        const float a1  = exp2f(m1 - mu1);
        m0 = mn0;
        m1 = mn1;
        l0 *= a0;
        l1 *= a1;
        if constexpr (PV16) {
            const half2 a0h = __float2half2_rn(a0);
            const half2 a1h = __float2half2_rn(a1);
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                *(half2 *) &O16[i][0] = __hmul2(*(const half2 *) &O16[i][0], a0h);
                *(half2 *) &O16[i][1] = __hmul2(*(const half2 *) &O16[i][1], a1h);
            }
        } else {
#pragma unroll
            for (int i = 0; i < D/8; ++i) {
                O[i][0] *= a0;
                O[i][1] *= a0;
                O[i][2] *= a1;
                O[i][3] *= a1;
            }
        }

        uint32_t P[I8QK_BN/16][4];
#pragma unroll
        for (int nt = 0; nt < I8QK_BN/8; ++nt) {
            const float p0 = exp2f(Sf[nt][0] - mu0);
            const float p1 = exp2f(Sf[nt][1] - mu0);
            const float p2 = exp2f(Sf[nt][2] - mu1);
            const float p3 = exp2f(Sf[nt][3] - mu1);
            l0 += p0 + p1;
            l1 += p2 + p3;
            P[nt/2][(nt % 2)*2 + 0] = i8qk_pack_h2(p0, p1);
            P[nt/2][(nt % 2)*2 + 1] = i8qk_pack_h2(p2, p3);
        }

        __syncthreads(); // every warp is done with K_j
        if (jn >= 0) {
            load_K(jn);
        }
        i8qk_cp_async_commit();
        i8qk_cp_async_wait<1>();
        __syncthreads(); // V_j landed

        // O += P V (f16 MMA; f32 accumulation, or f16 accumulation with PV16)
#pragma unroll
        for (int kc = 0; kc < I8QK_BN/16; ++kc) {
#pragma unroll
            for (int dp = 0; dp < D/16; ++dp) {
                int B[4];
                i8qk_ldmatrix_x4_trans(B, Vs + (kc*16 + lrow + (lmat & 1)*8)*L::v_stride + (dp*16 + (lmat >> 1)*8)*2);
                if constexpr (PV16) {
                    i8qk_mma_f16_h(O16[2*dp + 0], P[kc], B[0], B[1]);
                    i8qk_mma_f16_h(O16[2*dp + 1], P[kc], B[2], B[3]);
                } else {
                    i8qk_mma_f16(O[2*dp + 0], P[kc], B[0], B[1]);
                    i8qk_mma_f16(O[2*dp + 1], P[kc], B[2], B[3]);
                }
            }
        }
        j = jn;
    }
    i8qk_cp_async_wait<0>();

    l0 += __shfl_xor_sync(0xFFFFFFFF, l0, 1);
    l0 += __shfl_xor_sync(0xFFFFFFFF, l0, 2);
    l1 += __shfl_xor_sync(0xFFFFFFFF, l1, 1);
    l1 += __shfl_xor_sync(0xFFFFFFFF, l1, 2);
    float il0 = l0 > 0.0f ? 1.0f/l0 : 0.0f;
    float il1 = l1 > 0.0f ? 1.0f/l1 : 0.0f;
    if constexpr (!KBF) {
        if (kmean_corr) {
            const int rb = warp*16 + g;
            if (m0 != -INFINITY) {
                m0 += Kcs[rb];
            }
            if (m1 != -INFINITY) {
                m1 += Kcs[rb + 8];
            }
        }
    }
    if (sinks != nullptr) {
        const float s2    = sinks[h]*1.4426950408889634f;
        const float mn0   = fmaxf(m0, s2);
        const float mn1   = fmaxf(m1, s2);
        const float sa0   = (m0 == -INFINITY || mn0 == -INFINITY) ? 0.0f : exp2f(m0 - mn0);
        const float sa1   = (m1 == -INFINITY || mn1 == -INFINITY) ? 0.0f : exp2f(m1 - mn1);
        const float sadd0 = (s2 == -INFINITY || mn0 == -INFINITY) ? 0.0f : exp2f(s2 - mn0);
        const float sadd1 = (s2 == -INFINITY || mn1 == -INFINITY) ? 0.0f : exp2f(s2 - mn1);
        l0  = l0*sa0 + sadd0;
        l1  = l1*sa1 + sadd1;
        m0  = mn0;
        m1  = mn1;
        il0 = l0 > 0.0f ? sa0/l0 : 0.0f;
        il1 = l1 > 0.0f ? sa1/l1 : 0.0f;
    }

    const int qa = q0 + warp*16 + g;
    const int qb = qa + 8;
    constexpr float I8QK_LN2 = 0.6931471805599453f;
    if (lse != nullptr && t == 0) {
        if (qa < n_q) {
            lse[(int64_t) qa*lse_s_q + h] = l0 > 0.0f ? (m0*I8QK_LN2 + logf(l0)) : -INFINITY;
        }
        if (qb < n_q) {
            lse[(int64_t) qb*lse_s_q + h] = l1 > 0.0f ? (m1*I8QK_LN2 + logf(l1)) : -INFINITY;
        }
    }
    if (qa < n_q) {
        float * o = dst + qa*dst_s_q + h*dst_s_head;
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            if constexpr (PV16) {
                const float2 v = __half22float2(*(const half2 *) &O16[i][0]);
                *(float2 *) (o + i*8 + 2*t) = make_float2(v.x*il0, v.y*il0);
            } else {
                *(float2 *) (o + i*8 + 2*t) = make_float2(O[i][0]*il0, O[i][1]*il0);
            }
        }
    }
    if (qb < n_q) {
        float * o = dst + qb*dst_s_q + h*dst_s_head;
#pragma unroll
        for (int i = 0; i < D/8; ++i) {
            if constexpr (PV16) {
                const float2 v = __half22float2(*(const half2 *) &O16[i][1]);
                *(float2 *) (o + i*8 + 2*t) = make_float2(v.x*il1, v.y*il1);
            } else {
                *(float2 *) (o + i*8 + 2*t) = make_float2(O[i][2]*il1, O[i][3]*il1);
            }
        }
    }
#else
    GGML_UNUSED_VARS(Q, q_nb1, q_nb2, Kq, Ksc, V, v_nb1, v_nb2, mask, mask_s1, mask_nb2, mask_ne2, flags, n_qtiles,
                     n_ktiles, dst, dst_s_head, dst_s_q, sinks, lse, lse_s_q, head0, n_q, n_kv, n_kv_pad, gqa,
                     scale_log2, kmean, blk_tiles, nblk);
    NO_DEVICE_CODE;
#endif
}

// ---------------------------------------------------------------------------------------------------------------------
// host

template <int D, bool PV16, int NS, bool Q2L, bool KBF>
static void i8qk_launch_attn(const ggml_tensor * dst, const char * Qp, const int8_t * Kq, const float * ksc,
                             const char * Vp, const int64_t v_nb1, const int64_t v_nb2, const uint8_t * flags,
                             const int n_qtiles, const int n_ktiles, float * dstp, const float * sinksp,
                             float * lsep, const int64_t lse_s_q, const int head0, const int heads, const int gqa,
                             const int n_q, const int n_kv, const int n_kv_pad, const float scale_log2,
                             const float * kmean, const int blk_tiles, const int nblk, cudaStream_t stream) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * mask = dst->src[3];
    const int    id     = ggml_cuda_get_device();
    const size_t nbytes = i8qk_smem<D, NS>::bytes;
    static bool smem_raised[GGML_CUDA_MAX_DEVICES] = {false};
    if (!smem_raised[id]) {
        CUDA_CHECK(cudaFuncSetAttribute(i8qk_flash_attn<D, PV16, NS, Q2L, KBF>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) nbytes));
        smem_raised[id] = true;
    }
    const int mask_ne2 = mask ? (int) mask->ne[2] : 1;
    const int64_t mask_nb2 = mask ? mask->nb[2] : 0;
    const int64_t mask_s1  = mask ? (mask->type == GGML_TYPE_I32 ? -int64_t(mask->nb[1]/sizeof(uint32_t)) : int64_t(mask->nb[1]/sizeof(half))) : 0;
    i8qk_flash_attn<D, PV16, NS, Q2L, KBF><<<dim3(n_qtiles, heads*gqa), i8qk_nthreads, nbytes, stream>>>(
        Qp, Q->nb[1], Q->nb[2], Kq, ksc, Vp, v_nb1, v_nb2,
        mask ? (const half *) mask->data : nullptr, mask_s1, mask_nb2, mask_ne2,
        flags, n_qtiles, n_ktiles, dstp, (int64_t) (dst->nb[1]/sizeof(float)), (int64_t) (dst->nb[2]/sizeof(float)),
        sinksp, lsep, lse_s_q, head0, n_q, n_kv, n_kv_pad, gqa, scale_log2, kmean, blk_tiles, nblk);
    CUDA_CHECK(cudaGetLastError());
}

#include "amp-fa.cuh"
#include "amp-fa-kernel.cuh" // amp_fa_merge
#include "fattn-i8qk-pp.cuh" // [#210] GGML_CUDA_FA_I8QK_PP (default on, =0 off)
#include "fattn-i8qk-i8v.cuh" // [I8V] opt-in variants (GGML_CUDA_FA_I8QK_VDEC, GGML_CUDA_FA_I8QK_PV8)
#include "mmvq.cuh" // ggml_cuda_q8_cache_*

// The classes of the mask tiles are the same for every layer that reads the mask: one launch a graph, as amp-fa.cu does it. Only for a mask that is an input of the
// graph, so nothing writes to it between two layers. nullptr: to be built in the pool; have = false: to be built where the pointer says
static uint8_t * i8qk_kept_flags(ggml_backend_cuda_context & ctx, const ggml_tensor * mask, const int n_q, const int n_kv, const size_t bytes, bool & have) {
    have = false;
    const ggml_tensor * root = mask->view_src ? mask->view_src : mask;
    if (ggml_cuda_fattn_i8qk_flagcache() != 2 || mask->ne[2] != 1 || mask->ne[3] != 1 || root->op != GGML_OP_NONE || root->buffer == nullptr ||
            n_q >= 1 << 23 || n_kv >= 1 << 25 || !ggml_cuda_q8_cacheable(ctx, bytes)) {
        return nullptr;
    }
    const char * base = (const char *) ggml_backend_buffer_get_base(root->buffer);
    if ((const char *) mask->data < base || (const char *) mask->data >= base + ggml_backend_buffer_get_size(root->buffer)) {
        return nullptr; // a copy in the pool
    }
    const int64_t tag = (((int64_t(7) << 23) | n_q) << 25) | n_kv; // 7: no tile size of amp-fa.cu
    uint8_t * f = (uint8_t *) ggml_cuda_q8_cache_lookup(ctx, mask, GGML_TYPE_Q4_K, bytes, tag);
    have = f != nullptr;
    return have ? f : (uint8_t *) ggml_cuda_q8_cache_claim(ctx, mask, GGML_TYPE_Q4_K, bytes, tag);
}

template <int D>
static void ggml_cuda_flash_attn_ext_i8qk_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int first,
                                               const int heads, void * ws_k, half * ws_v, char * part, const size_t part_bytes) {
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * lse   = ggml_flash_attn_ext_get_lse(dst);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();

    const i8qk_modes & md = ggml_cuda_fattn_i8qk_modes();
    const bool kcb = md.kcb && (K->type == GGML_TYPE_TQ5_0 || K->type == GGML_TYPE_TQ6_0);
    // per-half scale groups (NS = D/128) when either side needs them; at D 128 that is one group, i.e. the v1 layout
    const int  ns  = (kcb || md.qh) ? D/128 : 1;
    // KCB: the global mean (default) or none (KBLK=0); block-frozen means are not wired into the codebook pass
    const int  kblk = kcb && md.kblk > 0 ? -1 : md.kblk;
    const bool kbf  = kblk > 0;

    const int n_q  = (int) Q->ne[1];
    const int n_kv = (int) K->ne[1];
    const int gqa  = (int) (Q->ne[2] / K->ne[2]);

    const bool k_conv = K->type != GGML_TYPE_F16;
    const bool v_conv = V->type != GGML_TYPE_F16;
    const int nchunks  = std::min(64, std::max(1, n_kv/256));
    const int chunk    = (n_kv + nchunks - 1)/nchunks;
    const int n_qtiles = (n_q + I8QK_BM - 1)/I8QK_BM;
    const int n_ktiles = (n_kv + I8QK_BN - 1)/I8QK_BN;
    const int n_kv_pad = n_ktiles*I8QK_BN;
    const int nblk     = kbf ? (n_kv + kblk - 1)/kblk : 1;
    const int mask_ne2 = mask ? (int) mask->ne[2] : 1;

    // quantized caches live in the caller's f16 K/V reservation; f16 caches pass pool ws_k with ws_v == nullptr
    GGML_ASSERT(ws_k != nullptr);
    GGML_ASSERT(ws_v != nullptr || !((k_conv && !kcb) || v_conv));
    half   * f16_buf = ws_v;
    int8_t * Kq      = (int8_t *) ws_k;
    // pool allocations in construction order (the VMM pool frees LIFO, i.e. in reverse destruction order)
    ggml_cuda_pool_alloc<float>   ksc(pool, (size_t) n_kv_pad*heads*ns);
    ggml_cuda_pool_alloc<float>   kmean_part(pool);
    ggml_cuda_pool_alloc<float>   kmean(pool);
    // the cells that the last query sees: one mask for all heads
    const bool own = kblk < 0 && i8qk_own_mean() && mask != nullptr && mask_ne2 == 1 && mask->ne[3] == 1 &&
        (mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_I32);
    if (kblk < 0) {
        kmean_part.alloc((size_t) nchunks*heads*(own ? 2*D + 1 : D));
    }
    if (kblk < 0 || !kcb) {
        kmean.alloc((size_t) heads*nblk*D);
    }
    float *       own_n  = own ? kmean_part.ptr + (size_t) nchunks*heads*2*D : nullptr;
    const half *  own_m  = own ? (const half *) mask->data : nullptr;
    const int64_t own_s1 = !own ? 0 : mask->type == GGML_TYPE_I32 ? -int64_t(mask->nb[1]/sizeof(uint32_t)) : int64_t(mask->nb[1]/sizeof(half));
    static std::atomic_flag own_told = ATOMIC_FLAG_INIT;
    if (own && !own_told.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[I8QK_OWN_MEAN] int8 keys: offset over the cells that the last query sees (%d queries, %d cells, %s); GGML_CUDA_FA_I8QK_OWN_MEAN=0 turns it off\n",
            n_q, n_kv, ggml_type_name(K->type));
    }
    // always allocated (flag on too): warmup and CUDA graph capture keep the same pool high-water mark
    ggml_cuda_pool_alloc<uint8_t> flags(pool, (size_t) mask_ne2*n_qtiles*n_ktiles);

    if (kcb) {
        // codebook-direct int8 K straight from the cache codes (#152): mean pass + one quant pass, no f16 staging
        const char * Kp = (const char *) K->data + (size_t) first*K->nb[2];
        const dim3 grid(n_kv_pad/8, heads);
        const float * mu = nullptr;
        if (kblk < 0) {
            if (K->type == GGML_TYPE_TQ5_0) {
                if (own) {
                    i8qk_k_cb_mean_partial<D, GGML_TYPE_TQ5_0, true><<<dim3(nchunks, heads), D/2, 0, stream>>>(Kp, K->nb[1], K->nb[2], n_kv, chunk, kmean_part.ptr,
                                                                                                             own_m, own_s1, n_q - 1, own_n);
                } else {
                    i8qk_k_cb_mean_partial<D, GGML_TYPE_TQ5_0><<<dim3(nchunks, heads), D/2, 0, stream>>>(Kp, K->nb[1], K->nb[2], n_kv, chunk, kmean_part.ptr,
                                                                                                       nullptr, 0, 0, nullptr);
                }
            } else {
                if (own) {
                    i8qk_k_cb_mean_partial<D, GGML_TYPE_TQ6_0, true><<<dim3(nchunks, heads), D/2, 0, stream>>>(Kp, K->nb[1], K->nb[2], n_kv, chunk, kmean_part.ptr,
                                                                                                             own_m, own_s1, n_q - 1, own_n);
                } else {
                    i8qk_k_cb_mean_partial<D, GGML_TYPE_TQ6_0><<<dim3(nchunks, heads), D/2, 0, stream>>>(Kp, K->nb[1], K->nb[2], n_kv, chunk, kmean_part.ptr,
                                                                                                       nullptr, 0, 0, nullptr);
                }
            }
            i8qk_k_mean_final<D><<<heads, D, 0, stream>>>(kmean_part.ptr, nchunks, n_kv, kmean.ptr, own_n);
            mu = kmean.ptr;
        }
        if (K->type == GGML_TYPE_TQ5_0) {
            i8qk_k_codebook<D, GGML_TYPE_TQ5_0><<<grid, 256, 0, stream>>>(Kp, K->nb[1], K->nb[2], n_kv, n_kv_pad, mu, Kq, ksc.ptr);
        } else {
            i8qk_k_codebook<D, GGML_TYPE_TQ6_0><<<grid, 256, 0, stream>>>(Kp, K->nb[1], K->nb[2], n_kv, n_kv_pad, mu, Kq, ksc.ptr);
        }
        CUDA_CHECK(cudaGetLastError());
    } else {
        // 1. f16 K: in place (f16 cache) or converted into the V workspace (overwritten by V below, stream ordered)
        const half * Kh;
        int64_t k_s_tok, k_s_head;
        if (k_conv) {
            const size_t ts = ggml_type_size(K->type);
            const to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(K->type);
            GGML_ASSERT(to_fp16 != nullptr);
            to_fp16((const char *) K->data + (size_t) first*K->nb[2], f16_buf, D, n_kv, heads, 1,
                    int64_t(K->nb[1]/ts), int64_t(K->nb[2]/ts), int64_t(K->nb[3]/ts), stream);
            CUDA_CHECK(cudaGetLastError());
            Kh = f16_buf;
            k_s_tok  = D;
            k_s_head = (int64_t) n_kv*D;
        } else {
            Kh = (const half *) ((const char *) K->data + (size_t) first*K->nb[2]);
            k_s_tok  = K->nb[1]/sizeof(half);
            k_s_head = K->nb[2]/sizeof(half);
        }

        // 2. per-channel mean (v1: two deterministic passes over all n_kv; KBLK: per block, or none),
        // 3. smoothed int8 K + per-token scales
        if (kblk < 0) {
            if (own) {
                i8qk_k_mean_partial<D, true><<<dim3(nchunks, heads), D/2, 0, stream>>>(Kh, k_s_tok, k_s_head, n_kv, chunk, kmean_part.ptr,
                                                                                       own_m, own_s1, n_q - 1, own_n);
            } else {
                i8qk_k_mean_partial<D><<<dim3(nchunks, heads), D/2, 0, stream>>>(Kh, k_s_tok, k_s_head, n_kv, chunk, kmean_part.ptr, nullptr, 0, 0, nullptr);
            }
            i8qk_k_mean_final<D><<<heads, D, 0, stream>>>(kmean_part.ptr, nchunks, n_kv, kmean.ptr, own_n);
        } else if (kblk == 0) {
            CUDA_CHECK(cudaMemsetAsync(kmean.ptr, 0, (size_t) heads*D*sizeof(float), stream));
        } else {
            i8qk_k_mean_block<D><<<dim3(nblk, heads), D/2, 0, stream>>>(Kh, k_s_tok, k_s_head, n_kv, kblk, kmean.ptr);
        }
        const int qblk = kbf ? kblk : 0;
        if (ns == 1) {
            i8qk_k_quant<D, 1><<<dim3(n_kv_pad/8, heads), 256, 0, stream>>>(Kh, k_s_tok, k_s_head, kmean.ptr, n_kv, n_kv_pad, qblk, nblk, Kq, ksc.ptr);
        } else {
            i8qk_k_quant<D, D/128><<<dim3(n_kv_pad/8, heads), 256, 0, stream>>>(Kh, k_s_tok, k_s_head, kmean.ptr, n_kv, n_kv_pad, qblk, nblk, Kq, ksc.ptr);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // 4. f16 V ([#208] VDEC: a turbo4 V stays raw, the i8v kernel decodes it per tile)
    const char * Vp;
    int64_t v_nb1, v_nb2;
    const bool vdec = i8qk_vdec_applies<D>(V, first, ns, md.q2l, kbf);
    if (vdec) {
        Vp    = (const char *) V->data + (size_t) first*V->nb[2];
        v_nb1 = V->nb[1];
        v_nb2 = V->nb[2];
    } else if (v_conv) {
        const size_t ts = ggml_type_size(V->type);
        const to_fp16_nc_cuda_t to_fp16 = ggml_get_to_fp16_nc_cuda(V->type);
        GGML_ASSERT(to_fp16 != nullptr);
        to_fp16((const char *) V->data + (size_t) first*V->nb[2], f16_buf, D, n_kv, heads, 1,
                int64_t(V->nb[1]/ts), int64_t(V->nb[2]/ts), int64_t(V->nb[3]/ts), stream);
        CUDA_CHECK(cudaGetLastError());
        Vp    = (const char *) f16_buf;
        v_nb1 = (int64_t) D*sizeof(half);
        v_nb2 = (int64_t) n_kv*D*sizeof(half);
    } else {
        Vp    = (const char *) V->data + (size_t) first*V->nb[2];
        v_nb1 = V->nb[1];
        v_nb2 = V->nb[2];
    }

    // [#211] 4b. PV8 (opt-in): smoothed int8 V, transposed per KV tile, from the f16 V above (pool VRAM, flag on only)
    const bool pv8 = i8qk_pv8_applies(ns, md.q2l, kbf);
    ggml_cuda_pool_alloc<float>  vmean_part(pool);
    ggml_cuda_pool_alloc<float>  vmean(pool);
    ggml_cuda_pool_alloc<float>  vsc(pool);
    ggml_cuda_pool_alloc<int8_t> vq(pool);
    if (pv8) {
        static bool pv8_logged = false;
        if (!pv8_logged) {
            pv8_logged = true;
            GGML_LOG_WARN("[PV8] ENGAGED: smoothed int8 V in the i8v flash-attention kernel (GGML_CUDA_FA_I8QK_PV8=1)\n");
        }
        vmean_part.alloc((size_t) nchunks*heads*D);
        vmean.alloc((size_t) heads*D);
        vsc.alloc((size_t) heads*n_ktiles*2*I8QK_BN);
        vq.alloc((size_t) heads*n_kv_pad*D);
        const int64_t s_tok  = v_nb1/(int64_t) sizeof(half);
        const int64_t s_head = v_nb2/(int64_t) sizeof(half);
        i8qk_k_mean_partial<D><<<dim3(nchunks, heads), D/2, 0, stream>>>((const half *) Vp, s_tok, s_head, n_kv, chunk,
                                                                         vmean_part.ptr, nullptr, 0, 0, nullptr);
        i8qk_k_mean_final<D><<<heads, D, 0, stream>>>(vmean_part.ptr, nchunks, n_kv, vmean.ptr, nullptr);
        i8qk_v_quant<D><<<dim3(n_ktiles, heads), i8qk_nthreads, 0, stream>>>((const half *) Vp, s_tok, s_head, vmean.ptr,
                                                                             n_kv, n_ktiles, vq.ptr, vsc.ptr);
        CUDA_CHECK(cudaGetLastError());
    }

    // 5. mask classes per (mask plane, query tile, KV tile); more than one mask plane (GGML_CUDA_FA_I8QK_EXT=1) or a
    // partial last KV tile bypasses the FLAGCACHE (its key holds neither)
    const size_t n_flags = (size_t) mask_ne2*n_qtiles*n_ktiles;
    uint8_t * flags_ptr = flags.ptr;
    if (mask != nullptr) {
        const int64_t mask_stride = mask->type == GGML_TYPE_I32 ? -int64_t(mask->nb[1]/sizeof(uint32_t)) : int64_t(mask->nb[1]/sizeof(half));
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        const bool enabled = ggml_cuda_fattn_i8qk_flagcache() == 1 && ctx.curr_stream_no == 0 && mask_ne2 == 1 &&
                n_kv % I8QK_BN == 0;
        if (enabled) {
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        }
        auto & fc = ctx.i8qk_flags;
        const bool can_cache = enabled && capture == cudaStreamCaptureStatusNone && n_flags <= 32*1024*1024;
        // fc is filled only after the read-only check passed in this graph epoch, so a hit needs no graph scan
        bool have = false;
        if (uint8_t * kept = i8qk_kept_flags(ctx, mask, n_q, n_kv, n_flags, have)) {
            flags_ptr = kept;
        }
        const bool hit = have || (can_cache && fc.ptr && fc.dev == ctx.device && fc.epoch == ctx.graph_epoch && fc.mask == mask &&
                fc.data == mask->data && fc.type == mask->type && fc.stride == mask_stride && fc.n_q == n_q &&
                fc.n_qtiles == n_qtiles && fc.n_ktiles == n_ktiles);
        if (hit) {
            flags_ptr = have ? flags_ptr : (uint8_t *) fc.ptr;
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_INFO("%s: GGML_CUDA_FA_I8QK_FLAGCACHE=%d engaged (n_q=%d n_ktiles=%d)\n", __func__, ggml_cuda_fattn_i8qk_flagcache(), n_q, n_ktiles);
            }
        } else {
            if (can_cache && i8qk_mask_is_read_only(ctx.i8qk_mask_graph, mask)) {
                if (!(fc.ptr && fc.dev == ctx.device && fc.cap >= n_flags)) {
                    // grow by doubling; the outgrown buffer is retired (freed in release_scratch): no cudaFree mid-graph
                    const size_t cap = std::min<size_t>(32*1024*1024, std::max<size_t>(GGML_PAD(n_flags, 4096),
                                                                                    fc.dev == ctx.device ? 2*fc.cap : 0));
                    char * next = nullptr;
                    if (ggml_cuda_device_malloc((void **) &next, cap, ctx.device) == cudaSuccess) {
                        if (fc.ptr) {
                            ctx.i8qk_flags_retired.push_back({ fc.ptr, fc.cap, fc.dev });
                        }
                        fc = {};
                        fc.ptr = next; fc.cap = cap; fc.dev = ctx.device;
                    } else {
                        (void) cudaGetLastError(); // no room: this call uses the pool buffer
                    }
                }
                if (fc.ptr && fc.dev == ctx.device && fc.cap >= n_flags) {
                    fc.epoch = ctx.graph_epoch;
                    fc.mask = mask; fc.data = mask->data; fc.type = mask->type; fc.stride = mask_stride;
                    fc.n_q = n_q; fc.n_qtiles = n_qtiles; fc.n_ktiles = n_ktiles;
                    flags_ptr = (uint8_t *) fc.ptr;
                }
            }
            i8qk_tile_flags<<<dim3(n_ktiles, n_qtiles, mask_ne2), 256, 0, stream>>>(
                (const half *) mask->data, mask->nb[2], mask_stride, n_q, n_kv, flags_ptr);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        CUDA_CHECK(cudaMemsetAsync(flags_ptr, 1, n_flags, stream));
    }

    // 6. attention
    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const float scale_log2 = scale*1.4426950408889634f;

    const int head0 = first*gqa;
    const char * Qp = (const char *) Q->data + (size_t) head0*Q->nb[2];
    float * dstp    = (float *) dst->data + (size_t) head0*(dst->nb[1]/sizeof(float));
    const float * sinksp = sinks ? (const float *) sinks->data + head0 : nullptr;
    float * lsep    = lse ? (float *) lse->data + head0 : nullptr;
    const int64_t lse_s_q = lse ? (int64_t) (lse->nb[1]/sizeof(float)) : 0;
    const float * kmean_attn = kblk == 0 ? nullptr : kmean.ptr;
#define I8QK_LAUNCH(PV16, NS, Q2L, KBF) i8qk_launch_attn<D, PV16, NS, Q2L, KBF>(dst, Qp, Kq, ksc.ptr, Vp, v_nb1, v_nb2, \
        flags_ptr, n_qtiles, n_ktiles, dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, \
        scale_log2, kmean_attn, kblk/I8QK_BN, nblk, stream)
#define I8QK_LAUNCH_PV16(NS) \
        if (md.q2l) { if (kbf) { I8QK_LAUNCH(true, NS, true,  true); } else { I8QK_LAUNCH(true, NS, true,  false); } } \
        else        { if (kbf) { I8QK_LAUNCH(true, NS, false, true); } else { I8QK_LAUNCH(true, NS, false, false); } }
    // Q2L and KBLK=n run on the PV16 kernel only (the modes switch PV16 on)
    constexpr int NH = D/128;
    // [#210] ping-pong kernel (default on, GGML_CUDA_FA_I8QK_PP=0 off); false = out of its scope or not built in
#define I8QK_PP(PV16, NS) i8qk_pp_try_launch<D, PV16, NS>(dst, Qp, Kq, ksc.ptr, Vp, v_nb1, v_nb2, flags_ptr, n_qtiles, \
        n_ktiles, dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2, kmean_attn, part, part_room, stream)
    if (pv8) { // [#211] opt-in, in place of the PP / v2 kernels for this op (f32 O)
        i8qk_i8v_launch<D, false, false, true>(dst, Qp, Kq, ksc.ptr, (const char *) vq.ptr, v_nb1, v_nb2, flags_ptr,
            n_qtiles, n_ktiles, dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2,
            kmean_attn, vsc.ptr, vmean.ptr, stream);
        return;
    }
    if constexpr (D % (2*QK_TURBO4) == 0) {
        if (vdec) { // [#208] opt-in, in place of the PP / v2 kernels for this op
            if (md.pv16) {
                i8qk_i8v_launch<D, true,  true, false>(dst, Qp, Kq, ksc.ptr, Vp, v_nb1, v_nb2, flags_ptr, n_qtiles, n_ktiles,
                    dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2, kmean_attn,
                    nullptr, nullptr, stream);
            } else {
                i8qk_i8v_launch<D, false, true, false>(dst, Qp, Kq, ksc.ptr, Vp, v_nb1, v_nb2, flags_ptr, n_qtiles, n_ktiles,
                    dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2, kmean_attn,
                    nullptr, nullptr, stream);
            }
            return;
        }
    }
    bool pp = false;
    // no room from the caller: pool memory for the partial sums, only as much as the split needs
    static const int64_t part_limit = [] {
        const char * e = getenv("GGML_CUDA_FA_I8QK_PART_MIB");
        return (int64_t) (e && atoi(e) > 0 ? atoi(e) : 0) << 20;
    }();
    ggml_cuda_pool_alloc<char> part_pool(pool);
    if (part == nullptr && part_limit > 0) {
        const int64_t seg_bytes = (int64_t) n_q*heads*gqa*(D*sizeof(float) + sizeof(float2));
        const int segs = ggml_cuda_amp_fa_segs((int64_t) n_qtiles*heads*gqa, std::max(1, ggml_cuda_info().devices[ctx.device].nsm), n_ktiles, seg_bytes, part_limit);
        if (segs > 1) {
            part = part_pool.alloc(segs*seg_bytes);
        }
    }
    const size_t part_room = part_pool.ptr ? (size_t) part_limit : part_bytes;
    if (ggml_cuda_fattn_i8qk_pp() && !md.q2l && !kbf) {
        pp = ns == 1 ? (md.pv16 ? I8QK_PP(true, 1)  : I8QK_PP(false, 1))
                     : (md.pv16 ? I8QK_PP(true, NH) : I8QK_PP(false, NH));
    }
#undef I8QK_PP
    if (pp) {
        // launched above
    } else if (ns == 1) {
        if (md.pv16) { I8QK_LAUNCH_PV16(1) } else { I8QK_LAUNCH(false, 1, false, false); }
    } else {
        if (md.pv16) { I8QK_LAUNCH_PV16(NH) } else { I8QK_LAUNCH(false, NH, false, false); }
    }
#undef I8QK_LAUNCH_PV16
#undef I8QK_LAUNCH
}

void ggml_cuda_flash_attn_ext_i8qk(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int first, const int heads,
                                   void * ws_k, half * ws_v, char * part, const size_t part_bytes) {
    switch (dst->src[0]->ne[0]) {
        case 128: ggml_cuda_flash_attn_ext_i8qk_impl<128>(ctx, dst, first, heads, ws_k, ws_v, part, part_bytes); break;
        case 256: ggml_cuda_flash_attn_ext_i8qk_impl<256>(ctx, dst, first, heads, ws_k, ws_v, part, part_bytes); break;
        default: GGML_ABORT("i8qk: unsupported head size");
    }
}

void ggml_cuda_flash_attn_ext_i8qk_prequant_d128(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
                                                 const int first, const int heads,
                                                 const int8_t * Kq, const float * ksc) {
    constexpr int D = 128;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    const ggml_tensor * lse   = ggml_flash_attn_ext_get_lse(dst);

    GGML_ASSERT(Q->ne[0] == D && V->type == GGML_TYPE_F16 && Kq != nullptr && ksc != nullptr);

    cudaStream_t stream = ctx.stream();
    ggml_cuda_pool & pool = ctx.pool();
    const i8qk_modes & md = ggml_cuda_fattn_i8qk_modes();

    const int n_q      = (int) Q->ne[1];
    const int n_kv     = (int) K->ne[1];
    const int gqa      = (int) (Q->ne[2] / K->ne[2]);
    const int n_qtiles = (n_q + I8QK_BM - 1) / I8QK_BM;
    const int n_ktiles = (n_kv + I8QK_BN - 1) / I8QK_BN;
    const int n_kv_pad = n_ktiles * I8QK_BN;
    const int mask_ne2 = mask ? (int) mask->ne[2] : 1;
    GGML_ASSERT(n_kv == n_kv_pad);

    const size_t n_flags = (size_t) mask_ne2 * n_qtiles * n_ktiles;
    ggml_cuda_pool_alloc<uint8_t> flags(pool, n_flags);
    uint8_t * flags_ptr = flags.ptr;
    if (mask != nullptr) {
        const int64_t mask_stride = mask->type == GGML_TYPE_I32 ? -int64_t(mask->nb[1] / sizeof(uint32_t)) : int64_t(mask->nb[1] / sizeof(half));
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        const bool enabled = ggml_cuda_fattn_i8qk_flagcache() == 1 && ctx.curr_stream_no == 0 && mask_ne2 == 1 &&
                n_kv % I8QK_BN == 0;
        if (enabled) {
            CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        }
        auto & fc = ctx.i8qk_flags;
        const bool can_cache = enabled && capture == cudaStreamCaptureStatusNone && n_flags <= 32 * 1024 * 1024;
        bool have = false;
        if (uint8_t * kept = i8qk_kept_flags(ctx, mask, n_q, n_kv, n_flags, have)) {
            flags_ptr = kept;
        }
        const bool hit = have || (can_cache && fc.ptr && fc.dev == ctx.device && fc.epoch == ctx.graph_epoch && fc.mask == mask &&
                fc.data == mask->data && fc.type == mask->type && fc.stride == mask_stride && fc.n_q == n_q &&
                fc.n_qtiles == n_qtiles && fc.n_ktiles == n_ktiles);
        if (hit) {
            flags_ptr = have ? flags_ptr : (uint8_t *) fc.ptr;
        } else {
            if (can_cache && i8qk_mask_is_read_only(ctx.i8qk_mask_graph, mask)) {
                if (!(fc.ptr && fc.dev == ctx.device && fc.cap >= n_flags)) {
                    const size_t cap = std::min<size_t>(32 * 1024 * 1024, std::max<size_t>(GGML_PAD(n_flags, 4096),
                                                                                            fc.dev == ctx.device ? 2 * fc.cap : 0));
                    char * next = nullptr;
                    if (ggml_cuda_device_malloc((void **) &next, cap, ctx.device) == cudaSuccess) {
                        if (fc.ptr) {
                            ctx.i8qk_flags_retired.push_back({ fc.ptr, fc.cap, fc.dev });
                        }
                        fc = {};
                        fc.ptr = next; fc.cap = cap; fc.dev = ctx.device;
                    } else {
                        (void) cudaGetLastError();
                    }
                }
                if (fc.ptr && fc.dev == ctx.device && fc.cap >= n_flags) {
                    fc.epoch = ctx.graph_epoch;
                    fc.mask = mask; fc.data = mask->data; fc.type = mask->type; fc.stride = mask_stride;
                    fc.n_q = n_q; fc.n_qtiles = n_qtiles; fc.n_ktiles = n_ktiles;
                    flags_ptr = (uint8_t *) fc.ptr;
                }
            }
            i8qk_tile_flags<<<dim3(n_ktiles, n_qtiles, mask_ne2), 256, 0, stream>>>(
                (const half *) mask->data, mask->nb[2], mask_stride, n_q, n_kv, flags_ptr);
            CUDA_CHECK(cudaGetLastError());
        }
    } else {
        CUDA_CHECK(cudaMemsetAsync(flags_ptr, 1, n_flags, stream));
    }

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const float scale_log2 = scale * 1.4426950408889634f;

    const int head0 = first * gqa;
    const char * Qp = (const char *) Q->data + (size_t) head0 * Q->nb[2];
    const char * Vp = (const char *) V->data + (size_t) first * V->nb[2];
    float * dstp    = (float *) dst->data + (size_t) head0 * (dst->nb[1] / sizeof(float));
    const float * sinksp = sinks ? (const float *) sinks->data + head0 : nullptr;
    float * lsep    = lse ? (float *) lse->data + head0 : nullptr;
    const int64_t lse_s_q = lse ? (int64_t) (lse->nb[1] / sizeof(float)) : 0;

    bool pp = false;
    if (ggml_cuda_fattn_i8qk_pp() && !md.q2l) {
        pp = md.pv16
            ? i8qk_pp_try_launch<D, true,  1>(dst, Qp, Kq, ksc, Vp, V->nb[1], V->nb[2], flags_ptr, n_qtiles, n_ktiles,
                                              dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2, nullptr, nullptr, 0, stream)
            : i8qk_pp_try_launch<D, false, 1>(dst, Qp, Kq, ksc, Vp, V->nb[1], V->nb[2], flags_ptr, n_qtiles, n_ktiles,
                                              dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2, nullptr, nullptr, 0, stream);
    }
    if (!pp) {
        if (md.pv16) {
            if (md.q2l) {
                i8qk_launch_attn<D, true, 1, true, false>(dst, Qp, Kq, ksc, Vp, V->nb[1], V->nb[2], flags_ptr, n_qtiles, n_ktiles,
                                                          dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2, nullptr, 0, 1, stream);
            } else {
                i8qk_launch_attn<D, true, 1, false, false>(dst, Qp, Kq, ksc, Vp, V->nb[1], V->nb[2], flags_ptr, n_qtiles, n_ktiles,
                                                           dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2, nullptr, 0, 1, stream);
            }
        } else {
            i8qk_launch_attn<D, false, 1, false, false>(dst, Qp, Kq, ksc, Vp, V->nb[1], V->nb[2], flags_ptr, n_qtiles, n_ktiles,
                                                        dstp, sinksp, lsep, lse_s_q, head0, heads, gqa, n_q, n_kv, n_kv_pad, scale_log2, nullptr, 0, 1, stream);
        }
    }
}
