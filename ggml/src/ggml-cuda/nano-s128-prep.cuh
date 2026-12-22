#pragma once

// Shared S128_256 AI65NL activation prep helpers for opt-in Nano small-op fusions
// (nano-hc-ext.cu, nano-relu-prep.cu). Keep out of common.cuh to avoid triggering
// full template-instance rebuilds.

#include "common.cuh"
#include "ampere-opt.cuh"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ai4.cuh"

static __device__ __forceinline__ uint32_t nano_s128_q8_pack4(
        float v0, float v1, float v2, float v3, float inv_s) {
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    return (uint32_t) (uint8_t) (int8_t) q0
        | ((uint32_t) (uint8_t) (int8_t) q1 <<  8)
        | ((uint32_t) (uint8_t) (int8_t) q2 << 16)
        | ((uint32_t) (uint8_t) (int8_t) q3 << 24);
}

// 1-warp (32 lanes x 8 floats = 256 elems) AI65 S128_256 quantizer matching
// k_act_s128_rot256<ALIGNED16, QPTX> in ai65-verify-fast.cu bit-for-bit.
template <bool QPTX>
static __device__ __forceinline__ void nano_s128_rot256_quant_warp(
        const float                 x[8],
        int8_t      * __restrict__  Xq,
        float       * __restrict__  Xs,
        const int                   K,
        const int                   tok,
        const int                   blk,
        const int                   lane) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
    const int sbase   = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8];
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        v[q] = x[q] * (((sw >> (sbase + q)) & 1u) ? -nrm : nrm);
    }
    ai4_dev_fwht256(v);
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        amax = fmaxf(amax, fabsf(v[q]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    const int hl = lane & 15;
    const int u  = blk * 2 + (lane >> 4);
    if (hl == 0) {
        Xs[(int64_t) tok * (K >> 7) + u] = amax * (1.0f / 127.0f);
    }
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = QPTX ? amp_q8_pack4_rn_clamp127(v[0], v[1], v[2], v[3], inv_s)
                             : nano_s128_q8_pack4(v[0], v[1], v[2], v[3], inv_s);
    const uint32_t w1 = QPTX ? amp_q8_pack4_rn_clamp127(v[4], v[5], v[6], v[7], inv_s)
                             : nano_s128_q8_pack4(v[4], v[5], v[6], v[7], inv_s);
    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) tok * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h]       = w0;
    out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
#else
    GGML_UNUSED_VARS(x, Xq, Xs, K, tok, blk, lane);
#endif
}

static inline bool nano_s128_env_bool(const char * name, bool def_val) {
    const char * e = std::getenv(name);
    if (e == nullptr || e[0] == '\0') {
        return def_val;
    }
    return std::strcmp(e, "0") != 0 && std::strcmp(e, "off") != 0 &&
           std::strcmp(e, "OFF") != 0 && std::strcmp(e, "false") != 0;
}

static inline bool nano_s128_prep_cache_enabled() {
    static const bool on =
        nano_s128_env_bool("GGML_CUDA_AI65NL", true) &&
        nano_s128_env_bool("GGML_CUDA_AI65NL_VERIFY_FAST", true) &&
        nano_s128_env_bool("LLAMA_KAIFUSE", true) &&
        nano_s128_env_bool("GGML_CUDA_AI_PREP_CACHE", true);
    return on;
}

// Scan ahead in cgraph for an AI65NL MUL_MAT consumer of `producer` (or a contiguous reshape/view alias).
// Stops early if any non-view compute node overwrites producer->data.
static inline bool nano_s128_has_ai65nl_consumer(
        const ggml_cgraph * cgraph, int start_i, const ggml_tensor * producer, int lookahead = 64) {
    if (cgraph == nullptr || producer == nullptr || producer->data == nullptr) {
        return false;
    }
    const int limit = std::min(cgraph->n_nodes, start_i + lookahead);
    for (int j = start_i; j < limit; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == nullptr || n->op == GGML_OP_NONE) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] != nullptr && n->src[1] != nullptr &&
                n->src[0]->type == GGML_TYPE_AI65NL) {
            const ggml_tensor * s1 = n->src[1];
            if (s1 == producer) {
                return true;
            }
            if ((s1->op == GGML_OP_RESHAPE || s1->op == GGML_OP_VIEW) &&
                    s1->src[0] == producer && s1->data == producer->data && ggml_is_contiguous(s1)) {
                return true;
            }
        }
        if (n->data == producer->data && n->view_src == nullptr &&
                n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW &&
                n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE) {
            return false;
        }
    }
    return false;
}

// Reserve an AI65_LAYOUT_S128_256 entry in ctx.ai_prep_cache (matching ai65-verify-fast.cu).
// Capture-safe: refuses device malloc while CUDA stream capture is active.
static inline bool nano_s128_reserve_prep_cache(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * key,
        int                         T,
        int                         K,
        int8_t                  * & q_out,
        float                   * & s_out) {
    static constexpr int    AI65_LAYOUT_S128_256  = 9;
    static constexpr size_t AI65_PREP_CACHE_BYTES = 256u << 10;

    if (key == nullptr || !nano_s128_prep_cache_enabled() || ctx.scratch_borrowed ||
            ctx.curr_stream_no != 0 || T <= 0 || T > 8 || K <= 0 || (K & 255) != 0) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
        return false;
    }

    const size_t ns    = (size_t) T * (size_t) (K >> 7);
    const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
    const size_t bytes = q_off + (size_t) T * (size_t) K;
    if (bytes > AI65_PREP_CACHE_BYTES) {
        return false;
    }

    auto & pc = ctx.ai_prep_cache;
    ggml_backend_cuda_context::ai_prep_entry * e = &pc.entries[0];
    for (auto & c : pc.entries) {
        if (c.epoch != ctx.graph_epoch) {
            e = &c;
            break;
        }
        if (c.last_use < e->last_use) {
            e = &c;
        }
    }
    if (e->ptr == nullptr || e->dev != ctx.device || e->cap < bytes) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(ctx.stream(), &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
        if (e->ptr != nullptr) {
            pc.retired.push_back({ e->ptr, e->cap, e->dev });
        }
        const size_t alloc_sz = std::max(AI65_PREP_CACHE_BYTES, bytes);
        if (ggml_cuda_device_malloc((void **) &e->ptr, alloc_sz, ctx.device) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        e->cap = alloc_sz;
        e->dev = ctx.device;
    }
    e->src1     = key;
    e->data     = key->data;
    e->epoch    = ctx.graph_epoch;
    e->n_rows   = T;
    e->k        = K;
    e->layout   = AI65_LAYOUT_S128_256;
    e->last_use = ++pc.tick;
    s_out = reinterpret_cast<float *>(e->ptr);
    q_out = reinterpret_cast<int8_t *>(e->ptr + q_off);
    return true;
}

#else

static inline bool nano_s128_has_ai65nl_consumer(
        const ggml_cgraph *, int, const ggml_tensor *, int = 64) {
    return false;
}

static inline bool nano_s128_reserve_prep_cache(
        ggml_backend_cuda_context &, const ggml_tensor *, int, int, int8_t * & q_out, float * & s_out) {
    q_out = nullptr;
    s_out = nullptr;
    return false;
}

#endif
