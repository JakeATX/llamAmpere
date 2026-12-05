// [Q4_ATTN_OUT_PREP] Fused 1-warp-per-head Attention Output Post-Op + AI65 S128 Activation Prep.
//
// Fuses up to 3 sequential Attention-output kernels across Attention layers:
//   1. k_turbo_wht_f32_plain256      (un-rotate D=256 SJ-KVaRN attention output)
//   2. k_qwen4_attn_gate_mul_vec4    (dst = cur * sigmoid(q_full_gate))
//   3. k_act_s128_rot256             (rotate + S128 int8 quantize into ctx.ai_prep_cache for AI65NL wo)
//
// All three kernels share the same 1-warp-per-256-head mapping (lane owns 8 consecutive floats
// 8*lane..8*lane+7), enabling in-register fusion with zero shared memory and matching output bits.
//
// Switch: GGML_CUDA_Q4_ATTN_OUT_PREP=0|1|2 (default 0; =2 verifies every bit against unfused kernels).

#include "q4-attn-out-prep.cuh"
#include "qwen4-gate-mul.cuh"
#include "turbo-wht.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "ai4.cuh"
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>

int ggml_cuda_q4_attn_out_prep_mode() {
    static const int m = [] {
        const char * e = std::getenv("GGML_CUDA_Q4_ATTN_OUT_PREP");
        if (!e || !*e || std::strcmp(e, "0") == 0 ||
                std::strcmp(e, "off") == 0 || std::strcmp(e, "OFF") == 0 ||
                std::strcmp(e, "false") == 0 || std::strcmp(e, "no") == 0) {
            return 0;
        }
        return std::strcmp(e, "2") == 0 ? 2 : 1;
    }();
    return m;
}

static bool q4_aop_env_bool(const char * name, bool def) {
    const char * e = std::getenv(name);
    if (!e || !*e) {
        return def;
    }
    return std::atoi(e) != 0;
}

static bool q4_aop_ai65_cache_enabled() {
    static const bool on =
        q4_aop_env_bool("GGML_CUDA_AI65NL", true) &&
        q4_aop_env_bool("GGML_CUDA_AI65NL_VERIFY_FAST", true) &&
        q4_aop_env_bool("LLAMA_KAIFUSE", true) &&
        q4_aop_env_bool("GGML_CUDA_AI_PREP_CACHE", true);
    return on;
}

static bool q4_aop_ranges_overlap(const void * a, size_t a_bytes, const void * b, size_t b_bytes) {
    if (!a || !b || a_bytes == 0 || b_bytes == 0) {
        return false;
    }
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t a1 = a0 + a_bytes;
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    const uintptr_t b1 = b0 + b_bytes;
    return a0 < b1 && b0 < a1;
}

bool ggml_cuda_q4_attn_out_prep_match_wht_gate(
        const ggml_cgraph * cgraph,
        int                 i,
        const ggml_tensor * & wht_out,
        const ggml_tensor * & reshape_out,
        ggml_tensor       * & gate_out) {
    if (cgraph == nullptr || i < 0 || i + 2 >= cgraph->n_nodes) {
        return false;
    }
    const ggml_tensor * wht     = cgraph->nodes[i];
    const ggml_tensor * reshape = cgraph->nodes[i + 1];
    ggml_tensor       * gate    = cgraph->nodes[i + 2];
    if (wht == nullptr || reshape == nullptr || gate == nullptr) {
        return false;
    }
    if (wht->op != GGML_OP_TURBO_WHT || reshape->op != GGML_OP_RESHAPE || gate->op != GGML_OP_QWEN4_ATTN_GATE_MUL) {
        return false;
    }
    if (reshape->src[0] != wht || gate->src[0] != reshape) {
        return false;
    }
    if ((wht->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || (gate->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if (((wht->flags | reshape->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0) {
        return false;
    }
    if (wht->view_src != nullptr || reshape->view_src != wht || reshape->view_offs != 0) {
        return false;
    }
    if (ggml_node_get_use_count(cgraph, i) != 1 || ggml_node_get_use_count(cgraph, i + 1) != 1) {
        return false;
    }
    const ggml_tensor * src = wht->src[0];
    if (src == nullptr || wht->src[1] != nullptr) {
        return false;
    }
    if (src->type != GGML_TYPE_F32 || wht->type != GGML_TYPE_F32 || reshape->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src) || !ggml_is_contiguous(wht) || !ggml_is_contiguous(reshape)) {
        return false;
    }
    int group_size = 0;
    std::memcpy(&group_size, wht->op_params + sizeof(int), sizeof(int));
    if (group_size != 256 || (src->ne[0] % 256) != 0) {
        return false;
    }
    if (!ggml_cuda_qwen4_attn_gate_mul_supported(gate)) {
        return false;
    }
    const int32_t head_dim = ggml_get_op_params_i32(gate, 0);
    if (head_dim != 256) {
        return false;
    }
    if (ggml_nelements(src) != ggml_nelements(gate)) {
        return false;
    }
    wht_out     = wht;
    reshape_out = reshape;
    gate_out    = gate;
    return true;
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_q4_attn_out_prep_try(
        ggml_backend_cuda_context &,
        const ggml_cgraph *,
        int,
        int & skip_out) {
    skip_out = 0;
    return false;
}

#else

namespace q4_aop {

static constexpr int    AI65_LAYOUT_S128_256  = 9;
static constexpr size_t AI65_PREP_CACHE_BYTES = 256u << 10;

static __device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ uint32_t q8_pack4(float v0, float v1, float v2, float v3, float inv_s) {
    const int q0 = max(-127, min(127, __float2int_rn(v0 * inv_s)));
    const int q1 = max(-127, min(127, __float2int_rn(v1 * inv_s)));
    const int q2 = max(-127, min(127, __float2int_rn(v2 * inv_s)));
    const int q3 = max(-127, min(127, __float2int_rn(v3 * inv_s)));
    return (uint32_t) (uint8_t) (int8_t) q0
        | ((uint32_t) (uint8_t) (int8_t) q1 <<  8)
        | ((uint32_t) (uint8_t) (int8_t) q2 << 16)
        | ((uint32_t) (uint8_t) (int8_t) q3 << 24);
}

template <bool DO_IN_WHT, bool EMIT_S128>
static __global__ void __launch_bounds__(128) k_q4_attn_out_prep(
        const float * __restrict__ src,
        const float * __restrict__ q_full,
        float       * __restrict__ dst,
        int8_t      * __restrict__ Xq,
        float       * __restrict__ Xs,
        const int                  K,
        const int                  T) {
    const int nblocks = K >> 8;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int g_warp  = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    if (g_warp >= T * nblocks) {
        return;
    }

    const int64_t base  = (int64_t) g_warp * 256;
    const int64_t qbase = (int64_t) g_warp * 512 + 256;

    float x[8];
    {
        const float4 a = *((const float4 *) (src + base) + 2 * lane);
        const float4 b = *((const float4 *) (src + base) + 2 * lane + 1);
        x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
        x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
    }

    if constexpr (DO_IN_WHT) {
        // Exact k_turbo_wht_f32_plain256 instruction order
#pragma unroll
        for (int h = 1; h < 8; h <<= 1) {
#pragma unroll
            for (int i = 0; i < 8; i += 2 * h) {
#pragma unroll
                for (int j = i; j < i + h; ++j) {
                    const float a = x[j], b = x[j + h];
                    x[j]     = a + b;
                    x[j + h] = a - b;
                }
            }
        }
#pragma unroll
        for (int m = 1; m <= 16; m <<= 1) {
            const bool hi = (lane & m) != 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float p = __shfl_xor_sync(0xffffffffu, x[j], m);
                x[j] = hi ? p - x[j] : x[j] + p;
            }
        }
        constexpr float inv_sqrt = 0.0625f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            x[j] = x[j] * inv_sqrt;
        }
    }

    // Exact k_qwen4_attn_gate_mul_vec4 instruction order
    {
        const float4 g0 = *((const float4 *) (q_full + qbase) + 2 * lane);
        const float4 g1 = *((const float4 *) (q_full + qbase) + 2 * lane + 1);
        x[0] = x[0] * sigmoid_f32(g0.x);
        x[1] = x[1] * sigmoid_f32(g0.y);
        x[2] = x[2] * sigmoid_f32(g0.z);
        x[3] = x[3] * sigmoid_f32(g0.w);
        x[4] = x[4] * sigmoid_f32(g1.x);
        x[5] = x[5] * sigmoid_f32(g1.y);
        x[6] = x[6] * sigmoid_f32(g1.z);
        x[7] = x[7] * sigmoid_f32(g1.w);
    }

    *((float4 *) (dst + base) + 2 * lane)     = make_float4(x[0], x[1], x[2], x[3]);
    *((float4 *) (dst + base) + 2 * lane + 1) = make_float4(x[4], x[5], x[6], x[7]);

    if constexpr (EMIT_S128) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        // Exact k_act_s128_rot256 instruction order
        const int tok = g_warp / nblocks;
        const int blk = g_warp - tok * nblocks;
        const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
        const int sbase = (lane & 3) << 3;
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
        const uint32_t w0 = q8_pack4(v[0], v[1], v[2], v[3], inv_s);
        const uint32_t w1 = q8_pack4(v[4], v[5], v[6], v[7], inv_s);
        const int j  = hl >> 2;
        const int h  = (hl >> 1) & 1;
        const int t0 = (hl & 1) * 2;
        uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) tok * K + u * 128);
        out_u32[t0 * 8 + j * 2 + h]       = w0;
        out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
#endif
    }
}

static __global__ void k_q4_aop_ref_s128(
        const float * __restrict__ X, int8_t * __restrict__ Xq, float * __restrict__ Xs, int K, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int nblocks = K >> 8;
    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int g_warp  = blockIdx.x * (blockDim.x >> 5) + (tid >> 5);
    if (g_warp >= T * nblocks) {
        return;
    }
    const int tok = g_warp / nblocks;
    const int blk = g_warp - tok * nblocks;
    const int64_t x_base = (int64_t) tok * K + (int64_t) blk * 256 + lane * 8;
    const float4 f0 = *reinterpret_cast<const float4 *>(X + x_base);
    const float4 f1 = *reinterpret_cast<const float4 *>(X + x_base + 4);
    const uint32_t sw = ai4_dev_sign_bits[lane >> 2];
    const int sbase = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    float v[8];
    v[0] = f0.x * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
    v[1] = f0.y * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
    v[2] = f0.z * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
    v[3] = f0.w * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);
    v[4] = f1.x * (((sw >> (sbase + 4)) & 1u) ? -nrm : nrm);
    v[5] = f1.y * (((sw >> (sbase + 5)) & 1u) ? -nrm : nrm);
    v[6] = f1.z * (((sw >> (sbase + 6)) & 1u) ? -nrm : nrm);
    v[7] = f1.w * (((sw >> (sbase + 7)) & 1u) ? -nrm : nrm);
    ai4_dev_fwht256(v);
    float amax = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) amax = fmaxf(amax, fabsf(v[q]));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
    const int hl = lane & 15;
    const int u  = blk * 2 + (lane >> 4);
    if (hl == 0) Xs[(int64_t) tok * (K >> 7) + u] = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint32_t w0 = q8_pack4(v[0], v[1], v[2], v[3], inv_s);
    const uint32_t w1 = q8_pack4(v[4], v[5], v[6], v[7], inv_s);
    const int j  = hl >> 2;
    const int h  = (hl >> 1) & 1;
    const int t0 = (hl & 1) * 2;
    uint32_t * const out_u32 = reinterpret_cast<uint32_t *>(Xq + (int64_t) tok * K + u * 128);
    out_u32[t0 * 8 + j * 2 + h]       = w0;
    out_u32[(t0 + 1) * 8 + j * 2 + h] = w1;
#endif
}

static __global__ void k_q4_aop_cmp_u32(const uint32_t * __restrict__ a, const uint32_t * __restrict__ b, int n, int tag) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n && a[idx] != b[idx]) {
        printf("Q4_ATTN_OUT_PREP=2 MISMATCH tag=%d idx=%d got=0x%08x ref=0x%08x\n", tag, idx, a[idx], b[idx]);
        __trap();
    }
}

static bool has_ai65nl_consumer(const ggml_cgraph * cgraph, int start_i, const ggml_tensor * gate) {
    // Look ahead over the next few nodes (wo is typically immediately next, allow small lookahead).
    const int limit = std::min(cgraph->n_nodes, start_i + 16);
    for (int j = start_i; j < limit; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (n == nullptr) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] != nullptr && n->src[1] != nullptr &&
                n->src[0]->type == GGML_TYPE_AI65NL) {
            const ggml_tensor * s1 = n->src[1];
            if (s1 == gate) {
                return true;
            }
            if ((s1->op == GGML_OP_RESHAPE || s1->op == GGML_OP_VIEW) &&
                    s1->src[0] == gate && s1->data == gate->data && ggml_is_contiguous(s1)) {
                return true;
            }
        }
        // Stop if a non-view op overwrites gate's storage before wo consumes it.
        if (n->data == gate->data && n->view_src == nullptr &&
                n->op != GGML_OP_RESHAPE && n->op != GGML_OP_VIEW &&
                n->op != GGML_OP_PERMUTE && n->op != GGML_OP_TRANSPOSE) {
            return false;
        }
    }
    return false;
}

static bool reserve_s128_entry(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor         * key,
        int                         T,
        int                         K,
        int8_t                  * & q_out,
        float                   * & s_out) {
    const size_t ns    = (size_t) T * (size_t) (K >> 7);
    const size_t q_off = GGML_PAD(ns * sizeof(float), 256);
    const size_t bytes = q_off + (size_t) T * (size_t) K;
    if (key == nullptr || !q4_aop_ai65_cache_enabled() || ctx.scratch_borrowed ||
            ctx.curr_stream_no != 0 || bytes > AI65_PREP_CACHE_BYTES) {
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
        // Avoid synchronous malloc during CUDA graph capture.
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

} // namespace q4_aop

bool ggml_cuda_q4_attn_out_prep_try(
        ggml_backend_cuda_context & ctx,
        const ggml_cgraph         * cgraph,
        int                         i,
        int                       & skip_out) {
    skip_out = 0;
    const int mode = ggml_cuda_q4_attn_out_prep_mode();
    if (mode == 0 || cgraph == nullptr || i < 0 || i >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * node = cgraph->nodes[i];
    if (node == nullptr) {
        return false;
    }

    bool do_in_wht = false;
    const ggml_tensor * wht_node = nullptr;
    const ggml_tensor * rsh_node = nullptr;
    ggml_tensor       * gate     = nullptr;
    const ggml_tensor * src_t    = nullptr;
    int next_i = i + 1;

    if (node->op == GGML_OP_TURBO_WHT) {
        if (!ggml_cuda_q4_attn_out_prep_match_wht_gate(cgraph, i, wht_node, rsh_node, gate)) {
            return false;
        }
        do_in_wht = true;
        src_t     = wht_node->src[0];
        next_i    = i + 3;
    } else if (node->op == GGML_OP_QWEN4_ATTN_GATE_MUL) {
        gate = cgraph->nodes[i];
        if (!ggml_cuda_qwen4_attn_gate_mul_supported(gate) || ggml_get_op_params_i32(gate, 0) != 256) {
            return false;
        }
        do_in_wht = false;
        src_t     = gate->src[0];
        next_i    = i + 1;
    } else {
        return false;
    }

    const ggml_tensor * q_full = gate->src[1];
    const int64_t K64 = gate->ne[0];
    const int64_t T64 = gate->ne[1] * gate->ne[2] * gate->ne[3];
    if (K64 <= 0 || (K64 & 255) != 0 || T64 <= 0 || T64 > 65535) {
        return false;
    }
    const int K = (int) K64;
    const int T = (int) T64;

    const float * src_p    = (const float *) src_t->data;
    const float * q_full_p = (const float *) q_full->data;
    float       * dst_p    = (float *)       gate->data;
    if ((((uintptr_t) src_p | (uintptr_t) q_full_p | (uintptr_t) dst_p) & 15u) != 0) {
        return false;
    }

    const size_t dst_bytes = (size_t) K * (size_t) T * sizeof(float);
    const size_t q_bytes   = dst_bytes * 2u;
    if (do_in_wht && q4_aop_ranges_overlap(src_p, dst_bytes, dst_p, dst_bytes)) {
        return false;
    }
    if (q4_aop_ranges_overlap(q_full_p, q_bytes, dst_p, dst_bytes)) {
        return false;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const bool want_s128 = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE &&
                           T >= 1 && T <= 8 &&
                           q4_aop::has_ai65nl_consumer(cgraph, next_i, gate);

    int8_t * q_out = nullptr;
    float  * s_out = nullptr;
    const bool emit_s128 = want_s128 && q4_aop::reserve_s128_entry(ctx, gate, T, K, q_out, s_out);

    // If neither WHT fusion nor S128 prep emission applies, let standard gate_mul run.
    if (!do_in_wht && !emit_s128) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    const int tot_warps = T * (K >> 8);
    const int nthr      = (tot_warps <= 82) ? 32 : 128;
    const int w_cta     = nthr >> 5;
    const int blocks    = (tot_warps + w_cta - 1) / w_cta;

    // Mode 2: compute unfused reference BEFORE overwriting gate->data.
    // Declaration order matches allocation order (ref_dst, ref_wht, ref_xq, ref_xs) so VMM pool frees in LIFO order.
    ggml_cuda_pool_alloc<float>  ref_dst(ctx.pool());
    ggml_cuda_pool_alloc<float>  ref_wht(ctx.pool());
    ggml_cuda_pool_alloc<int8_t> ref_xq(ctx.pool());
    ggml_cuda_pool_alloc<float>  ref_xs(ctx.pool());
    if (mode == 2) {
        const size_t n_el = (size_t) K * (size_t) T;
        ref_dst.alloc(n_el);
        ggml_tensor gate_ref = *gate;
        gate_ref.data = ref_dst.ptr;
        ggml_tensor wht_ref = {};
        ggml_tensor rsh_ref = {};
        if (do_in_wht) {
            ref_wht.alloc(n_el);
            wht_ref = *wht_node;
            wht_ref.data = ref_wht.ptr;
            ggml_cuda_turbo_wht(ctx, &wht_ref);
            rsh_ref = *rsh_node;
            rsh_ref.data = ref_wht.ptr;
            rsh_ref.src[0] = &wht_ref;
            gate_ref.src[0] = &rsh_ref;
        }
        ggml_cuda_qwen4_attn_gate_mul(ctx, &gate_ref);
        if (emit_s128) {
            ref_xq.alloc(n_el);
            ref_xs.alloc((size_t) T * (size_t) (K >> 7));
            q4_aop::k_q4_aop_ref_s128<<<blocks, nthr, 0, stream>>>(ref_dst.ptr, ref_xq.ptr, ref_xs.ptr, K, T);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    if (do_in_wht) {
        if (emit_s128) {
            q4_aop::k_q4_attn_out_prep<true,  true ><<<blocks, nthr, 0, stream>>>(src_p, q_full_p, dst_p, q_out, s_out, K, T);
        } else {
            q4_aop::k_q4_attn_out_prep<true,  false><<<blocks, nthr, 0, stream>>>(src_p, q_full_p, dst_p, nullptr, nullptr, K, T);
        }
    } else {
        q4_aop::k_q4_attn_out_prep<false, true ><<<blocks, nthr, 0, stream>>>(src_p, q_full_p, dst_p, q_out, s_out, K, T);
    }
    CUDA_CHECK(cudaGetLastError());

    if (mode == 2) {
        const int n_f32 = K * T;
        q4_aop::k_q4_aop_cmp_u32<<<(n_f32 + 255) / 256, 256, 0, stream>>>(
            reinterpret_cast<const uint32_t *>(dst_p), reinterpret_cast<const uint32_t *>(ref_dst.ptr), n_f32, 1);
        if (emit_s128) {
            const int n_xq_u32 = (K * T) / 4;
            const int n_xs_u32 = T * (K >> 7);
            q4_aop::k_q4_aop_cmp_u32<<<(n_xq_u32 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t *>(q_out), reinterpret_cast<const uint32_t *>(ref_xq.ptr), n_xq_u32, 2);
            q4_aop::k_q4_aop_cmp_u32<<<(n_xs_u32 + 255) / 256, 256, 0, stream>>>(
                reinterpret_cast<const uint32_t *>(s_out), reinterpret_cast<const uint32_t *>(ref_xs.ptr), n_xs_u32, 3);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static std::atomic<bool> logged{false};
    if (!logged.exchange(true)) {
        GGML_LOG_WARN("ggml_cuda_q4_attn_out_prep_try: [Q4_ATTN_OUT_PREP] engaged (mode=%d, do_wht=%d, emit_s128=%d, K=%d, T=%d)\n",
                mode, (int) do_in_wht, (int) emit_s128, K, T);
    }
    if (emit_s128) {
        ctx.fusion_stats.ai_prep_runs++;
    }
    skip_out = do_in_wht ? 2 : 0;
    return true;
}

#endif
