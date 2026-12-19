// [NANO-CLIMB Unit B] Bit-exact N=1 hyper-connection residual + RMSNorm tail fusions
// for Mistral 5 NemoChonk Nano (E = 3072, 3 residual streams, 40 trunk layers:
// 72 residual writes + 101 reads + 101 RMSNorms, including 28 MoE pre-attention/shortcut
// read pairs). Opt-in via LLAMA_NANO_FUSE_TAIL=1 (default OFF). Strict N == 1 only.
//
// ============================================================================
// BIT-EXACT AUDIT OF THE UNFUSED GRAPH (why K=3 cuBLAS SGEMMs stay unfused)
// ============================================================================
// In ggml/src/ggml-cuda/ggml-cuda.cu (ggml_cuda_mul_mat_route + ggml_cuda_op_mul_mat_cublas),
// the three F32 residual matmuls per sublayer boundary have ne11 = E = 3072 > MMVF_MAX_BATCH_SIZE
// and ne00 in {1, 3} (fails mmvf/mmf divisibility), so all three route to cublasSgemm():
//   1. hc_*_mix   [3, 3] x [3, 3072] -> closed-source ampere_sgemm_32x128_tn  (K = 3, 72x/tok)
//   2. hc_*_read  [3, 1] x [3, 3072] -> closed-source ampere_sgemm_128x32_tn  (K = 3, 101x/tok)
//   3. hc_*_write [1, 3] x [1, 3072] -> closed-source cublas gemv             (K = 1, 72x/tok)
//
// Because K = 3 cuBLAS SGEMM internal accumulation order (FFMA pairing, tile heuristics across
// toolkit versions) cannot be guaranteed bit-identical in a custom kernel without risking 1-ULP
// divergence, hc_*_mix and hc_*_read stay on the existing cuBLAS mul_mat path.
//
// The two pieces that CAN be fused with 0-ULP / bit-identical FP32 arithmetic are:
//
//   (A) nano_hc_write_add_f32 (72x/token):
//       Fuses MUL_MAT(w[1,3], u[1,E]) + ADD(p_mix[3,E], p_wu[3,E]).
//       Because K = 1, w[o] * u[c] is a single IEEE FP32 product with zero summation-order
//       ambiguity. Under -use_fast_math (--ftz=true), plain __fmul_rn still emits
//       mul.rn.ftz.f32, which flushes subnormal inputs (e.g. native blk.36.hc_attn_write[0]=2.0
//       times u=2^-127 -> 0x00000000 vs IEEE non-FTZ 0x00800000). On CUDA we therefore emit:
//         1) fma.rn.f32 prod, w, u, +0.0f  (non-FTZ IEEE product matching cuBLAS K=1 FFMA with
//            acc=+0.0f: preserves subnormal inputs/outputs and matches cuBLAS +0.0f signed-zero
//            semantics, while rounding the product independently of p_mix)
//         2) add.rn.ftz.f32 res, p_mix, prod (matches baseline binbcast.cu op_add compiled under
//            -use_fast_math; never contracts into FMA across the product boundary, preserving e.g.
//            real layer-0 counterexample 0.9004905223846436 + 0.01882517896592617 * 0.5078125
//            = 0x3f68f90c, never 0x3f68f90d).
//       Unit-stride coalesced 16-byte float4 loads on p_mix and 16-byte float4 stores on dst.
//
//   (B) nano_dual_rms_norm_mul_f32 (28x/token on MoE layers):
//       Fuses paired {RMS_NORM_0, MUL_0, RMS_NORM_1, MUL_1} (attn_norm + ffn_pre_exp_norm)
//       into a single 2-CTA x 1024-thread launch running concurrently on 2 SMs.
//       Reproduces norm.cu:199-215 line for line: 1024-thread strided sum of squares
//       (for col = tid; col < ncols; col += 1024), block_reduce<SUM, 1024>, tmp / ncols,
//       rsqrtf(mean + eps), scale * xc[col] * mulc[col], and identical overflow semantics
//       (zero scale on sum overflow, NO overflow rescue branch). Disabled if
//       GGML_CUDA_RMS_NORM_VEC=1 (which switches norm.cu to float4 reduction order).
//
// ============================================================================
// BYTE / LAUNCH / TIME MATH (N = 1, E = 3072, F32, RTX 3090 936 GB/s / 3090 Ti 1008 GB/s)
// ============================================================================
// Measured baseline (nsys, HOME 3090 Ti, 4K plain decode, 471 tokens):
//   - hc_*_write (cublas gemv):       72 x 1.4 us = 0.103 ms/tok,  48 KB/op  (3.46 MB/tok)
//   - mix*S + w*u (k_bin_bcast<add>): 72 x 1.6 us = 0.118 ms/tok, 108 KB/op  (7.78 MB/tok)
//   - MoE dual rms_norm_f32<1024>:    56 x 3.2 us = 0.179 ms/tok,  36 KB/op  (2.02 MB/tok)
//   - Remaining hc_*_read (101), hc_*_mix (72), non-MoE rms_norm (45), init repeat (1): unchanged
//   Total residual+norm tail BEFORE: 419 launches/token.
//
// With LLAMA_NANO_FUSE_TAIL=1:
//   - nano_hc_write_add_f32 (72x):    72 x ~1.5 us = ~0.108 ms/tok (est), 84 KB/op (6.05 MB/tok)
//     Traffic per write: 156 KB -> 84 KB (-46%, -5.18 MB/tok); 9 CTAs x 256 thr, 0 smem, 0 barriers.
//     Saves 72 launches/tok and ~0.10-0.12 ms/tok GPU.
//   - nano_dual_rms_norm_mul_f32 (28x): 28 x ~3.3 us = ~0.092 ms/tok (est), 72 KB/op (2.02 MB/tok)
//     Runs both independent 1024-thread norms in parallel across 2 SMs in one launch.
//     Saves 28 launches/tok and ~0.08-0.09 ms/tok GPU.
//   Total residual+norm tail AFTER: 319 launches/token (-100 launches/token).
//   Estimated decode savings (N=1 ONEGRAPH):
//     - GPU kernel time : ~0.18-0.21 ms/token
//     - Graph gap time  : ~0.05-0.15 ms/token (100 fewer launch boundaries)
//     - Total           : ~0.23-0.36 ms/token (~1.1-1.7% native ONEGRAPH, ~1.5-2.4% Q8 dense)
//     - Arithmetic delta: 0 ULP / byte-identical to unfused CUDA graph.
//
// CUDA-graph (ONEGRAPH) safety: zero scratch allocation, zero memset, zero host sync.
// Tensor cores: intentionally unused (K=1 elementwise scale+add and 1-row RMSNorm are
// launch-latency / L2-bandwidth bound, below 16x8 MMA minimum tile dimensions).
// Register / spill target (-Xptxas -v):
//   - nano_hc_write_add_f32      : ~16 regs/thr, 0 bytes spill
//   - nano_dual_rms_norm_mul_f32 : ~22 regs/thr, 0 bytes spill
//
// UNCOMPILED HERE (writer/harness split: harness compiles via buildslot with -Xptxas -v).

#include "nano-hc-tail.cuh"
#include "nano-hc-tail-common.h"
#include "whole-graph.cuh"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

// Single source of truth for K=1 write_add engagement, alloc_deps, and graph-watch.
// If GPU qualification on variants 13-15 shows cuBLAS K=1 arithmetic is non-reproducible,
// setting this to 0 disables write_add AND its allocator dependencies while keeping dual_rms_norm.
#ifndef GGML_CUDA_NANO_HC_WRITE_ADD_ENABLE
#define GGML_CUDA_NANO_HC_WRITE_ADD_ENABLE 1
#endif

static inline bool nano_hc_write_add_enabled() {
    return GGML_CUDA_NANO_HC_WRITE_ADD_ENABLE != 0;
}

static std::atomic<bool>    g_nano_tail_logged[GGML_CUDA_MAX_DEVICES];
static std::atomic<int>     g_nano_tail_inject_fail{0};

static bool nano_hc_rms_norm_vec_enabled() {
    // Matches norm.cu:829 (GGML_CUDA_RMS_NORM_VEC=1 switches norm.cu to float4 reduction order).
    static const bool on = [] {
        return nano_hc_rms_norm_vec_parse(getenv("GGML_CUDA_RMS_NORM_VEC"));
    }();
    return on;
}

static bool nano_hc_is_local_cuda(const ggml_backend_cuda_context & ctx, const ggml_tensor * t,
                                  ggml_cuda_nano_is_local_fn is_local) {
    if (t == nullptr || t->data == nullptr) {
        return false;
    }
    if (is_local != nullptr) {
        return is_local(ctx, t);
    }
    while (t->view_src != nullptr) {
        t = t->view_src;
    }
    return t->buffer != nullptr &&
           ggml_backend_buffer_get_type(t->buffer) == ggml_backend_cuda_buffer_type(ctx.device);
}

static bool nano_hc_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a->data);
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b->data);
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

// ============================================================================
// Kernel 1: nano_hc_write_add_f32
// ============================================================================
// Fuses p_wu[o, c] = w[o] * u[c] (K=1 MUL_MAT) + dst[o, c] = p_mix[o, c] + p_wu[o, c]
// for 3 residual streams (stream-innermost layout [3, E], E % 4 == 0, N == 1).
//
// Thread idx owns float4 #idx of dst/p_mix (total n_vec4 = 3 * (E / 4)):
//   Let g = idx / 3 (group of 4 channels c0 = 4*g), r = idx - 3*g in {0, 1, 2}.
//   Flat float offset is 4*idx = 12*g + 4*r, covering 4 consecutive (stream, channel) pairs:
//     r == 0: (w0, u[4g+0]), (w1, u[4g+0]), (w2, u[4g+0]), (w0, u[4g+1])
//     r == 1: (w1, u[4g+1]), (w2, u[4g+1]), (w0, u[4g+2]), (w1, u[4g+2])
//     r == 2: (w2, u[4g+2]), (w0, u[4g+3]), (w1, u[4g+3]), (w2, u[4g+3])
//
// Exact K=1 product + baseline FTZ add helper:
//   - Product uses explicit non-FTZ PTX fma.rn.f32(w, u, +0.0f) so subnormal inputs/outputs
//     are preserved (matching IEEE non-FTZ cuBLAS K=1 SGEMM/GEMV, e.g. 2.0 * 2^-127 = 0x00800000)
//     and signed-zero products match cuBLAS's acc=+0.0f accumulation.
//   - Add uses explicit PTX add.rn.ftz.f32(pm, prod) matching binbcast.cu op_add under
//     -use_fast_math and strictly preventing FMA contraction across the product boundary.
static __device__ __forceinline__ float nano_hc_write_add_elem(float pm, float w, float u) {
#if defined(__CUDA_ARCH__) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const float zero = 0.0f;
    float prod;
    float res;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(prod) : "f"(w), "f"(u), "f"(zero));
    asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(res)  : "f"(pm), "f"(prod));
    return res;
#else
    return __fadd_rn(pm, __fmul_rn(w, u));
#endif
}

// Memory: 100% unit-stride coalesced LDG.E.128 on p_mix and STG.E.128 on dst.
// p_mix and dst are NOT marked __restrict__ so exact in-place dst == p_mix is UB-free.
// Rounding: non-FTZ IEEE product followed by baseline FTZ add (zero FMA contraction).
static __global__ void __launch_bounds__(256) nano_hc_write_add_f32(
        const float * __restrict__ w,
        const float * __restrict__ u,
        const float *              p_mix,
        float *                    dst,
        const uint32_t             n_vec4) {
    const uint32_t idx = (uint32_t) blockIdx.x * 256u + (uint32_t) threadIdx.x;
    if (idx >= n_vec4) {
        return;
    }

    const float w0 = w[0];
    const float w1 = w[1];
    const float w2 = w[2];

    const uint32_t g  = idx / 3u;
    const uint32_t r  = idx - 3u * g;
    const uint32_t c  = 4u * g + r;
    const float    ua = u[c];
    const float    ub = u[c + 1u];

    const float wx = (r == 0u) ? w0 : ((r == 1u) ? w1 : w2);
    const float wy = (r == 0u) ? w1 : ((r == 1u) ? w2 : w0);
    const float wz = (r == 0u) ? w2 : ((r == 1u) ? w0 : w1);
    const float ww = wx;

    const float ux = ua;
    const float uy = (r == 2u) ? ub : ua;
    const float uz = (r == 0u) ? ua : ub;
    const float uw = ub;

    const float4 pm = reinterpret_cast<const float4 *>(p_mix)[idx];

    float4 out;
    out.x = nano_hc_write_add_elem(pm.x, wx, ux);
    out.y = nano_hc_write_add_elem(pm.y, wy, uy);
    out.z = nano_hc_write_add_elem(pm.z, wz, uz);
    out.w = nano_hc_write_add_elem(pm.w, ww, uw);

    reinterpret_cast<float4 *>(dst)[idx] = out;
}

// ============================================================================
// Kernel 2: nano_dual_rms_norm_mul_f32
// ============================================================================
// Exact reproduction of norm.cu rms_norm_f32<1024, 1, false, true, false, false>
// for two independent 1-row F32 RMSNorm+mul operations launched in one 2-CTA grid:
//   CTA 0 -> (x0, g0, ncols0, eps0) -> dst0
//   CTA 1 -> (x1, g1, ncols1, eps1) -> dst1
// Matches norm.cu:199-215 line-for-line: 1024-thread strided sum of squares,
// block_reduce<SUM, 1024>, tmp / ncols, rsqrtf(mean + eps), scale * xc[col] * mulc[col],
// and zero-scale overflow behavior (no overflow rescue branch).
static __global__ void __launch_bounds__(1024) nano_dual_rms_norm_mul_f32(
        const float * x0,   const float * g0,   float * dst0,
        const int     ncols0, const float eps0,
        const float * x1,   const float * g1,   float * dst1,
        const int     ncols1, const float eps1) {
    ggml_cuda_pdl_lc();
    const int tid = threadIdx.x;
    extern __shared__ float s_sum[];
    ggml_cuda_pdl_sync();

    const float * xc    = (blockIdx.x == 0) ? x0     : x1;
    const float * mulc  = (blockIdx.x == 0) ? g0     : g1;
    float *       dstc  = (blockIdx.x == 0) ? dst0   : dst1;
    const int     ncols = (blockIdx.x == 0) ? ncols0 : ncols1;
    const float   eps   = (blockIdx.x == 0) ? eps0   : eps1;

    const uint32_t u_ncols = (uint32_t) ncols;
    float tmp = 0.0f;

    for (uint32_t col = (uint32_t) tid; col < u_ncols; col += 1024u) {
        const float xi = xc[col];
        tmp += xi * xi;
    }

    tmp = block_reduce<block_reduce_method::SUM, 1024>(tmp, s_sum);

    const float mean  = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    for (uint32_t col = (uint32_t) tid; col < u_ncols; col += 1024u) {
        dstc[col] = scale * xc[col] * mulc[col];
    }
}

static void nano_hc_log_engaged_once(int dev) {
    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES &&
            !g_nano_tail_logged[dev].exchange(true, std::memory_order_relaxed)) {
        GGML_LOG_INFO("ggml_cuda_nano_hc_tail: [NANO-TAIL] ENGAGED bit-exact N=1 hyper-connection "
                      "tail fusions on CUDA%d (LLAMA_NANO_FUSE_TAIL=1; write_add + dual_rms_norm; "
                      "CUDA graph capture safe)\n", dev);
    }
}

// Shared buffer-independent structural + provenance matcher for {MUL_MAT(w, u), ADD(p_mix, p_wu)}.
// Safe to call from both ggml_backend_cuda_graph_optimize (before tensor allocation) and ggml_cuda_try_fuse.
static bool nano_hc_match_write_add(const ggml_cgraph *   cgraph,
                                    int                   i,
                                    const ggml_tensor * & w_out,
                                    const ggml_tensor * & u_out,
                                    const ggml_tensor * & p_mix_out,
                                    ggml_tensor * &       add_out) {
    if (i + 1 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * mm  = cgraph->nodes[i];
    ggml_tensor *       add = cgraph->nodes[i + 1];
    if (mm->op != GGML_OP_MUL_MAT || add->op != GGML_OP_ADD) {
        return false;
    }

    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * u = mm->src[1];
    if (w == nullptr || u == nullptr || mm->src[2] != nullptr) {
        return false;
    }
    if (!nano_hc_weight_marked(w)) {
        return false;
    }
    if (w->type != GGML_TYPE_F32 || u->type != GGML_TYPE_F32 ||
            mm->type != GGML_TYPE_F32 || add->type != GGML_TYPE_F32) {
        return false;
    }
    if (w->ne[0] != 1 || w->ne[1] != 3 || w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    if (u->ne[0] != 1 || u->ne[1] < 4 || (u->ne[1] % 4) != 0 || u->ne[2] != 1 || u->ne[3] != 1) {
        return false;
    }
    if (ggml_get_op_params_i32(mm, 1) != GGML_HINT_NONE) {
        return false;
    }

    // Strict N == 1 gate: nemochonk.cpp emits u = reshape_2d(update[E, n_tokens], 1, E * n_tokens).
    // Reject any multi-token (n_tokens > 1) or non-reshaped tensor so prefill / MTP verify fall back.
    const int64_t E = u->ne[1];
    if (u->op != GGML_OP_RESHAPE || u->src[0] == nullptr ||
            u->src[0]->ne[0] != E || u->src[0]->ne[1] != 1 ||
            u->src[0]->ne[2] != 1 || u->src[0]->ne[3] != 1) {
        return false;
    }

    // Verify ADD consumes mm as exactly one operand and p_mix as the other.
    const ggml_tensor * p_mix = nullptr;
    if (add->src[0] == mm && add->src[1] != mm) {
        p_mix = add->src[1];
    } else if (add->src[1] == mm && add->src[0] != mm) {
        p_mix = add->src[0];
    } else {
        return false;
    }
    if (p_mix == nullptr || p_mix->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_are_same_shape(p_mix, mm) || !ggml_are_same_shape(add, mm)) {
        return false;
    }
    if (!ggml_is_contiguous(w) || !ggml_is_contiguous(u) ||
            !ggml_is_contiguous(p_mix) || !ggml_is_contiguous(add)) {
        return false;
    }

    if (!ggml_can_fuse_subgraph(cgraph, i, { GGML_OP_MUL_MAT, GGML_OP_ADD }, { i + 1 })) {
        return false;
    }

    w_out     = w;
    u_out     = u;
    p_mix_out = p_mix;
    add_out   = add;
    return true;
}

// Shared buffer-independent structural + provenance matcher for {RMS_NORM_0, MUL_0, RMS_NORM_1, MUL_1}.
// Safe to call from both ggml_backend_cuda_graph_optimize (before tensor allocation) and ggml_cuda_try_fuse.
static bool nano_hc_match_dual_rms_norm(const ggml_cgraph *   cgraph,
                                        int                   i,
                                        const ggml_tensor * & x0_out,
                                        const ggml_tensor * & g0_out,
                                        ggml_tensor * &       mul0_out,
                                        float &               eps0_out,
                                        const ggml_tensor * & x1_out,
                                        const ggml_tensor * & g1_out,
                                        ggml_tensor * &       mul1_out,
                                        float &               eps1_out) {
    if (i + 3 >= cgraph->n_nodes) {
        return false;
    }

    const ggml_tensor * norm0 = cgraph->nodes[i];
    ggml_tensor *       mul0  = cgraph->nodes[i + 1];
    const ggml_tensor * norm1 = cgraph->nodes[i + 2];
    ggml_tensor *       mul1  = cgraph->nodes[i + 3];
    if (norm0->op != GGML_OP_RMS_NORM || mul0->op != GGML_OP_MUL ||
            norm1->op != GGML_OP_RMS_NORM || mul1->op != GGML_OP_MUL) {
        return false;
    }

    // Preserve longer trailing fusions on the second norm pair (ROPE, ADD, BF16 cast, dim=0 pair concat).
    if (i + 4 < cgraph->n_nodes) {
        const ggml_tensor * next = cgraph->nodes[i + 4];
        if ((next->src[0] == mul1 || next->src[1] == mul1) &&
                (next->op == GGML_OP_ROPE || next->op == GGML_OP_ADD ||
                 (next->op == GGML_OP_CPY && next->type == GGML_TYPE_BF16) ||
                 (next->op == GGML_OP_CONCAT && ggml_get_op_params_i32(next, 0) == 0 &&
                  (next->src[0] == mul0 || next->src[1] == mul0)))) {
            return false;
        }
    }

    const ggml_tensor * x0 = norm0->src[0];
    const ggml_tensor * x1 = norm1->src[0];
    if (x0 == nullptr || x1 == nullptr) {
        return false;
    }

    const ggml_tensor * g0 = nullptr;
    if (mul0->src[0] == norm0 && mul0->src[1] != norm0) {
        g0 = mul0->src[1];
    } else if (mul0->src[1] == norm0 && mul0->src[0] != norm0) {
        g0 = mul0->src[0];
    } else {
        return false;
    }

    const ggml_tensor * g1 = nullptr;
    if (mul1->src[0] == norm1 && mul1->src[1] != norm1) {
        g1 = mul1->src[1];
    } else if (mul1->src[1] == norm1 && mul1->src[0] != norm1) {
        g1 = mul1->src[0];
    } else {
        return false;
    }

    if (g0 == nullptr || g1 == nullptr) {
        return false;
    }
    if (!nano_hc_weight_marked(g0) || !nano_hc_weight_marked(g1)) {
        return false;
    }

    // Both CTAs execute concurrently, so pair 1 must not depend on pair 0.
    if (x1 == norm0 || x1 == mul0 || g1 == norm0 || g1 == mul0) {
        return false;
    }

    // All F32, strict N == 1, ncols >= 1024 (matches norm.cu rms_norm_f32<1024>), 1D contiguous weights.
    if (x0->type != GGML_TYPE_F32 || g0->type != GGML_TYPE_F32 ||
            norm0->type != GGML_TYPE_F32 || mul0->type != GGML_TYPE_F32 ||
            x1->type != GGML_TYPE_F32 || g1->type != GGML_TYPE_F32 ||
            norm1->type != GGML_TYPE_F32 || mul1->type != GGML_TYPE_F32) {
        return false;
    }
    if (!nano_hc_dual_rms_norm_width_ok(x0->ne[0]) ||
            !nano_hc_dual_rms_norm_width_ok(x1->ne[0])) {
        return false;
    }
    if (x0->ne[1] != 1 || x0->ne[2] != 1 || x0->ne[3] != 1 ||
            x1->ne[1] != 1 || x1->ne[2] != 1 || x1->ne[3] != 1) {
        return false;
    }
    if (!ggml_are_same_shape(norm0, x0) || !ggml_are_same_shape(mul0, x0) ||
            !ggml_are_same_shape(norm1, x1) || !ggml_are_same_shape(mul1, x1)) {
        return false;
    }
    if (g0->ne[0] != x0->ne[0] || g0->ne[1] != 1 || g0->ne[2] != 1 || g0->ne[3] != 1 ||
            g1->ne[0] != x1->ne[0] || g1->ne[1] != 1 || g1->ne[2] != 1 || g1->ne[3] != 1) {
        return false;
    }
    if (!ggml_is_contiguous(x0) || !ggml_is_contiguous(g0) || !ggml_is_contiguous(mul0) ||
            !ggml_is_contiguous(x1) || !ggml_is_contiguous(g1) || !ggml_is_contiguous(mul1)) {
        return false;
    }

    float eps0 = 0.0f;
    float eps1 = 0.0f;
    memcpy(&eps0, norm0->op_params, sizeof(float));
    memcpy(&eps1, norm1->op_params, sizeof(float));
    if (!(eps0 >= 0.0f) || !(eps1 >= 0.0f)) {
        return false;
    }

    if (!ggml_can_fuse_subgraph(cgraph, i,
            { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RMS_NORM, GGML_OP_MUL },
            { i + 1, i + 3 })) {
        return false;
    }

    x0_out   = x0;
    g0_out   = g0;
    mul0_out = mul0;
    eps0_out = eps0;
    x1_out   = x1;
    g1_out   = g1;
    mul1_out = mul1;
    eps1_out = eps1;
    return true;
}

} // namespace

bool ggml_cuda_nano_hc_tail_enabled() {
    static const bool on = [] {
        return nano_hc_parse_flag(getenv("LLAMA_NANO_FUSE_TAIL"));
    }();
    return on;
}

void ggml_cuda_nano_hc_tail_add_alloc_deps(const ggml_cgraph * cgraph,
                                           ggml_backend_graph_optimize_params * params) {
    if (!ggml_cuda_nano_hc_tail_enabled() || cgraph == nullptr ||
            params == nullptr || params->add_alloc_dep == nullptr) {
        return;
    }
    const bool allow_write_add = nano_hc_write_add_enabled();
    const bool allow_dual_norm = !nano_hc_rms_norm_vec_enabled();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (allow_write_add && node->op == GGML_OP_MUL_MAT) {
            const ggml_tensor * w     = nullptr;
            const ggml_tensor * u     = nullptr;
            const ggml_tensor * p_mix = nullptr;
            ggml_tensor *       add   = nullptr;
            if (nano_hc_match_write_add(cgraph, i, w, u, p_mix, add)) {
                // Keep w and u live until add finishes so ggml_gallocr cannot alias add onto u/w
                // (exact in-place reuse of p_mix remains permitted and safe).
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(w), add);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(u), add);
                i += 1;
                continue;
            }
        }
        if (allow_dual_norm && node->op == GGML_OP_RMS_NORM) {
            const ggml_tensor * x0   = nullptr;
            const ggml_tensor * g0   = nullptr;
            ggml_tensor *       mul0 = nullptr;
            float               eps0 = 0.0f;
            const ggml_tensor * x1   = nullptr;
            const ggml_tensor * g1   = nullptr;
            ggml_tensor *       mul1 = nullptr;
            float               eps1 = 0.0f;
            if (nano_hc_match_dual_rms_norm(cgraph, i, x0, g0, mul0, eps0, x1, g1, mul1, eps1)) {
                // Keep both read inputs (x0, x1), norm weights (g0, g1), and first output (mul0)
                // live through mul1 so ggml_gallocr allocates (x0, x1, mul0, mul1) pairwise disjoint
                // instead of reusing x0's freed storage for mul0 or mul1.
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x0), mul1);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(g0), mul1);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(x1), mul1);
                params->add_alloc_dep(params->user_data, const_cast<ggml_tensor *>(g1), mul1);
                params->add_alloc_dep(params->user_data, mul0, mul1);
                i += 3;
                continue;
            }
        }
    }
}

int ggml_cuda_try_nano_hc_write_add(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                    ggml_cuda_nano_is_local_fn is_local) {
    // Exclude optional two-device outer whole-graph capture (GGML_CUDA_WHOLE_GRAPH=1);
    // single-GPU LLAMA_MOE_ONEGRAPH does not set whole_graph_is_capturing and remains fully eligible.
    if (!ggml_cuda_nano_hc_tail_enabled() || !nano_hc_write_add_enabled() ||
            !ctx.stream_context().concurrent_events.empty() ||
            ggml_cuda_whole_graph_is_capturing(ctx.device)) {
        return -1;
    }

    const ggml_tensor * w     = nullptr;
    const ggml_tensor * u     = nullptr;
    const ggml_tensor * p_mix = nullptr;
    ggml_tensor *       add   = nullptr;
    if (!nano_hc_match_write_add(cgraph, i, w, u, p_mix, add)) {
        return -1;
    }
    const int64_t E = u->ne[1];

    if (!nano_hc_is_local_cuda(ctx, w, is_local) || !nano_hc_is_local_cuda(ctx, u, is_local) ||
            !nano_hc_is_local_cuda(ctx, p_mix, is_local) || !nano_hc_is_local_cuda(ctx, add, is_local)) {
        return -1;
    }

    // 16-byte alignment required for float4 loads/stores on p_mix/add and clean guard on u.
    if (((reinterpret_cast<uintptr_t>(p_mix->data) |
          reinterpret_cast<uintptr_t>(add->data)   |
          reinterpret_cast<uintptr_t>(u->data)) & 15u) != 0u) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(w->data) & 3u) != 0u) {
        return -1;
    }

    // Memory safety: add may alias p_mix only at the exact same address (1:1 elementwise),
    // and must never overlap w or u.
    if (nano_hc_ranges_overlap(add, w) || nano_hc_ranges_overlap(add, u)) {
        return -1;
    }
    if (add->data != p_mix->data && nano_hc_ranges_overlap(add, p_mix)) {
        return -1;
    }

    // Checked 64-bit grid sizing (keeps uint32_t indexing in the kernel overflow-free).
    const int64_t n_vec4 = (E / 4) * 3;
    if (n_vec4 <= 0 || n_vec4 > (int64_t) 0x3fffffffLL) {
        return -1;
    }
    const int64_t grid_x = (n_vec4 + 255) / 256;
    if (grid_x <= 0 || grid_x > (int64_t) INT_MAX) {
        return -1;
    }

    nano_hc_write_add_f32<<<dim3((unsigned int) grid_x, 1, 1), dim3(256, 1, 1), 0, ctx.stream()>>>(
            (const float *) w->data,
            (const float *) u->data,
            (const float *) p_mix->data,
            (float *)       add->data,
            (uint32_t)      n_vec4);
    CUDA_CHECK(cudaGetLastError());

    ctx.fusion_stats.nano_hc_write_add++;
    nano_hc_log_engaged_once(ctx.device);
    return 1;
}

int ggml_cuda_try_nano_dual_rms_norm(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i,
                                     ggml_cuda_nano_is_local_fn is_local) {
    // Exclude optional two-device outer whole-graph capture (GGML_CUDA_WHOLE_GRAPH=1);
    // single-GPU LLAMA_MOE_ONEGRAPH does not set whole_graph_is_capturing and remains fully eligible.
    if (!ggml_cuda_nano_hc_tail_enabled() || nano_hc_rms_norm_vec_enabled() ||
            !ctx.stream_context().concurrent_events.empty() ||
            ggml_cuda_whole_graph_is_capturing(ctx.device)) {
        return -1;
    }

    const ggml_tensor * x0   = nullptr;
    const ggml_tensor * g0   = nullptr;
    ggml_tensor *       mul0 = nullptr;
    float               eps0 = 0.0f;
    const ggml_tensor * x1   = nullptr;
    const ggml_tensor * g1   = nullptr;
    ggml_tensor *       mul1 = nullptr;
    float               eps1 = 0.0f;
    if (!nano_hc_match_dual_rms_norm(cgraph, i, x0, g0, mul0, eps0, x1, g1, mul1, eps1)) {
        return -1;
    }

    if (!nano_hc_is_local_cuda(ctx, x0, is_local) || !nano_hc_is_local_cuda(ctx, g0, is_local) ||
            !nano_hc_is_local_cuda(ctx, mul0, is_local) ||
            !nano_hc_is_local_cuda(ctx, x1, is_local) || !nano_hc_is_local_cuda(ctx, g1, is_local) ||
            !nano_hc_is_local_cuda(ctx, mul1, is_local)) {
        return -1;
    }

    if (!nano_hc_dual_rms_norm_ptrs_aligned(x0->data, g0->data, mul0->data,
                                            x1->data, g1->data, mul1->data)) {
        return -1;
    }

    // Keep the runtime overlap guard intact: outputs must be disjoint from each other and from all four inputs.
    if (nano_hc_ranges_overlap(mul0, mul1) ||
            nano_hc_ranges_overlap(mul0, x0) || nano_hc_ranges_overlap(mul0, g0) ||
            nano_hc_ranges_overlap(mul0, x1) || nano_hc_ranges_overlap(mul0, g1) ||
            nano_hc_ranges_overlap(mul1, x0) || nano_hc_ranges_overlap(mul1, g0) ||
            nano_hc_ranges_overlap(mul1, x1) || nano_hc_ranges_overlap(mul1, g1)) {
        return -1;
    }

    const ggml_cuda_kernel_launch_params launch_params = {
        dim3(2, 1, 1),
        dim3(1024, 1, 1),
        32 * sizeof(float),
        ctx.stream()
    };
    ggml_cuda_kernel_launch(nano_dual_rms_norm_mul_f32, launch_params,
            (const float *) x0->data, (const float *) g0->data, (float *) mul0->data, (int) x0->ne[0], eps0,
            (const float *) x1->data, (const float *) g1->data, (float *) mul1->data, (int) x1->ne[0], eps1);

    ctx.fusion_stats.nano_dual_rms_norm++;
    nano_hc_log_engaged_once(ctx.device);
    return 3;
}

bool ggml_cuda_nano_hc_k1_diag(ggml_backend_cuda_context & ctx, int out_info[4]) {
    if (out_info == nullptr) {
        return false;
    }
    int rt_ver = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cudaRuntimeGetVersion(&rt_ver) != cudaSuccess) {
        (void) cudaGetLastError();
        rt_ver = CUDART_VERSION;
    }
    int blas_ver = 0;
    cublasMath_t math_mode = CUBLAS_DEFAULT_MATH;
    cublasHandle_t h = ctx.cublas_handle();
    if (h != nullptr) {
        (void) cublasGetVersion(h, &blas_ver);
        (void) cublasGetMathMode(h, &math_mode);
    }
    out_info[0] = rt_ver;
    out_info[1] = blas_ver;
    out_info[2] = (int) math_mode;
#else
    GGML_UNUSED(ctx);
    out_info[0] = rt_ver;
    out_info[1] = 0;
    out_info[2] = -1;
#endif
    out_info[3] = nano_hc_write_add_enabled() ? 1 : 0;
    return true;
}

bool ggml_cuda_nano_hc_tail_guard_selftest() {
    // Exercise the actual matcher width bound and 6-pointer 4-byte alignment helper on
    // lightweight no_alloc graph descriptors (zero VRAM allocation, zero kernel launch).
    ggml_init_params p = { ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), NULL, true };
    ggml_context * ctx = ggml_init(p);
    if (ctx == nullptr) {
        return false;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 32, false);
    ggml_tensor * x0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3072, 1);
    ggml_tensor * x1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3072, 1);
    ggml_tensor * g0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3072);
    ggml_tensor * g1 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3072);
    ggml_set_nano_hc_tail(g0);
    ggml_set_nano_hc_tail(g1);
    ggml_tensor * norm0 = ggml_rms_norm(ctx, x0, 1e-5f);
    ggml_tensor * mul0  = ggml_mul(ctx, norm0, g0);
    ggml_tensor * norm1 = ggml_rms_norm(ctx, x1, 1e-5f);
    ggml_tensor * mul1  = ggml_mul(ctx, norm1, g1);
    ggml_build_forward_expand(gf, mul0);
    ggml_build_forward_expand(gf, mul1);

    auto set_width = [&](int64_t w0, int64_t w1) {
        auto patch = [](ggml_tensor * t, int64_t w) {
            t->ne[0] = w;
            t->nb[0] = sizeof(float);
            t->nb[1] = (size_t) w * sizeof(float);
            t->nb[2] = t->nb[1];
            t->nb[3] = t->nb[1];
        };
        patch(x0, w0); patch(g0, w0); patch(norm0, w0); patch(mul0, w0);
        patch(x1, w1); patch(g1, w1); patch(norm1, w1); patch(mul1, w1);
    };

    auto try_match = [&]() -> bool {
        const ggml_tensor * ox0 = nullptr, * og0 = nullptr, * ox1 = nullptr, * og1 = nullptr;
        ggml_tensor * om0 = nullptr, * om1 = nullptr;
        float e0 = 0.0f, e1 = 0.0f;
        return nano_hc_match_dual_rms_norm(gf, 0, ox0, og0, om0, e0, ox1, og1, om1, e1);
    };

    bool ok = true;
    set_width(1023, 3072);                       ok = ok && !try_match();
    set_width(1024, 1024);                       ok = ok &&  try_match();
    set_width(NANO_HC_DUAL_RMS_NORM_MAX_COLS, 3072); ok = ok && try_match();
    set_width(NANO_HC_DUAL_RMS_NORM_MAX_COLS + 1, 3072); ok = ok && !try_match();
    set_width((int64_t) INT_MAX, 3072);          ok = ok && !try_match();
    set_width(3072, (int64_t) INT_MAX);          ok = ok && !try_match();

    ggml_free(ctx);

    const void * base_ptrs[6] = {
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x1000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x2000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x3000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x4000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x5000u)),
        reinterpret_cast<const void *>(static_cast<uintptr_t>(0x6000u)),
    };
    ok = ok && nano_hc_dual_rms_norm_ptrs_aligned(
            base_ptrs[0], base_ptrs[1], base_ptrs[2], base_ptrs[3], base_ptrs[4], base_ptrs[5]);
    // +4B gamma views must remain supported
    ok = ok && nano_hc_dual_rms_norm_ptrs_aligned(
            base_ptrs[0],
            reinterpret_cast<const void *>(static_cast<uintptr_t>(0x2004u)),
            base_ptrs[2], base_ptrs[3],
            reinterpret_cast<const void *>(static_cast<uintptr_t>(0x5004u)),
            base_ptrs[5]);
    // +2B and +1B misaligned pointers on ANY of the 6 operands must be rejected
    for (int k = 0; k < 6; ++k) {
        const void * bad2[6] = { base_ptrs[0], base_ptrs[1], base_ptrs[2], base_ptrs[3], base_ptrs[4], base_ptrs[5] };
        const void * bad1[6] = { base_ptrs[0], base_ptrs[1], base_ptrs[2], base_ptrs[3], base_ptrs[4], base_ptrs[5] };
        bad2[k] = reinterpret_cast<const void *>(reinterpret_cast<uintptr_t>(base_ptrs[k]) + 2u);
        bad1[k] = reinterpret_cast<const void *>(reinterpret_cast<uintptr_t>(base_ptrs[k]) + 1u);
        ok = ok && !nano_hc_dual_rms_norm_ptrs_aligned(bad2[0], bad2[1], bad2[2], bad2[3], bad2[4], bad2[5]);
        ok = ok && !nano_hc_dual_rms_norm_ptrs_aligned(bad1[0], bad1[1], bad1[2], bad1[3], bad1[4], bad1[5]);
    }
    return ok;
}

void ggml_cuda_nano_hc_tail_test_inject_fail(int mode) {
    g_nano_tail_inject_fail.store(mode, std::memory_order_release);
}

bool ggml_cuda_nano_hc_tail_consume_capture_fail() {
    if (g_nano_tail_inject_fail.load(std::memory_order_relaxed) != 4) {
        return false;
    }
    int expected = 4;
    return g_nano_tail_inject_fail.compare_exchange_strong(expected, 0, std::memory_order_acq_rel);
}

#ifdef USE_CUDA_GRAPH
namespace {

static uint64_t nano_hc_tail_event_plan_sig(const ggml_backend_cuda_context & ctx) {
    const auto & evs = ctx.stream_context().concurrent_events;
    if (evs.empty()) {
        return 0ULL;
    }
    struct ev_key {
        uintptr_t root;
        uintptr_t join;
        int       n_streams;
        size_t    n_mapped;
        size_t    n_orig;
    };
    std::vector<ev_key> keys;
    keys.reserve(evs.size());
    for (const auto & kv : evs) {
        if (!kv.second.is_valid()) {
            // Non-empty invalid concurrent event plan pending clear in evaluate_and_capture:
            // sentinel 2ULL never matches serial (0ULL) or valid concurrent (odd) captures.
            return 2ULL;
        }
        keys.push_back({
            reinterpret_cast<uintptr_t>(kv.first),
            reinterpret_cast<uintptr_t>(kv.second.join_node),
            kv.second.n_streams,
            kv.second.stream_mapping.size(),
            kv.second.original_order.size(),
        });
    }
    std::sort(keys.begin(), keys.end(), [](const ev_key & a, const ev_key & b) {
        return a.root < b.root;
    });
    uint64_t h = 0xcbf29ce484222325ULL;
    auto mix = [&](uint64_t v) { h = (h ^ v) * 0x100000001b3ULL; };
    mix(keys.size());
    for (const auto & k : keys) {
        mix((uint64_t) k.root);
        mix((uint64_t) k.join);
        mix((uint64_t) k.n_streams);
        mix((uint64_t) k.n_mapped);
        mix((uint64_t) k.n_orig);
    }
    return h | 1ULL; // odd & non-zero for every valid concurrent event plan
}

static bool nano_hc_tail_node_watch_state(const ggml_cgraph * cgraph, int i, uint32_t & state_out) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (node == nullptr) {
        return false;
    }
    if (nano_hc_write_add_enabled() && node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes &&
            cgraph->nodes[i + 1] != nullptr && cgraph->nodes[i + 1]->op == GGML_OP_ADD) {
        const ggml_tensor * w = node->src[0];
        if (w != nullptr && w->ne[0] == 1 && w->ne[1] == 3 && w->ne[2] == 1 && w->ne[3] == 1) {
            const uint32_t ws    = nano_hc_weight_provenance_state(w);
            const uint32_t out_f = ((node->flags & GGML_TENSOR_FLAG_OUTPUT) != 0) ? 1u : 0u;
            state_out = (0u << 31) | (out_f << 8) | ws;
            return true;
        }
    }
    if (node->op == GGML_OP_RMS_NORM && i + 3 < cgraph->n_nodes &&
            cgraph->nodes[i + 1] != nullptr && cgraph->nodes[i + 1]->op == GGML_OP_MUL &&
            cgraph->nodes[i + 2] != nullptr && cgraph->nodes[i + 2]->op == GGML_OP_RMS_NORM &&
            cgraph->nodes[i + 3] != nullptr && cgraph->nodes[i + 3]->op == GGML_OP_MUL) {
        const ggml_tensor * norm0 = node;
        const ggml_tensor * mul0  = cgraph->nodes[i + 1];
        const ggml_tensor * norm1 = cgraph->nodes[i + 2];
        const ggml_tensor * mul1  = cgraph->nodes[i + 3];
        const ggml_tensor * g0 = nullptr;
        if (mul0->src[0] == norm0 && mul0->src[1] != norm0) {
            g0 = mul0->src[1];
        } else if (mul0->src[1] == norm0 && mul0->src[0] != norm0) {
            g0 = mul0->src[0];
        }
        const ggml_tensor * g1 = nullptr;
        if (mul1->src[0] == norm1 && mul1->src[1] != norm1) {
            g1 = mul1->src[1];
        } else if (mul1->src[1] == norm1 && mul1->src[0] != norm1) {
            g1 = mul1->src[0];
        }
        if (g0 != nullptr && g1 != nullptr) {
            const uint32_t s0    = nano_hc_weight_provenance_state(g0);
            const uint32_t s1    = nano_hc_weight_provenance_state(g1);
            const uint32_t out_f = (((norm0->flags | norm1->flags) & GGML_TENSOR_FLAG_OUTPUT) != 0) ? 1u : 0u;
            const uint32_t vec_f = nano_hc_rms_norm_vec_enabled() ? 1u : 0u;
            state_out = (1u << 31) | (vec_f << 9) | (out_f << 8) | s0 | (s1 << 4);
            return true;
        }
    }
    return false;
}

static ggml_cuda_graph::nano_hc_tail_identity nano_hc_tail_build_identity(
        const ggml_backend_cuda_context & ctx,
        const ggml_cgraph *               cgraph) {
    ggml_cuda_graph::nano_hc_tail_identity id;
    if (cgraph == nullptr) {
        return id;
    }
    id.n_nodes   = cgraph->n_nodes;
    id.event_sig = nano_hc_tail_event_plan_sig(ctx);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        uint32_t state = 0;
        if (nano_hc_tail_node_watch_state(cgraph, i, state)) {
            id.watch.push_back({ i, state });
        }
    }
    id.valid = true;
    return id;
}

} // namespace

bool ggml_cuda_nano_hc_tail_captured_matches(const ggml_backend_cuda_context & ctx,
                                             const ggml_cuda_graph *           graph,
                                             const ggml_cgraph *               cgraph) {
    if (graph == nullptr || cgraph == nullptr || !graph->nano_hc_tail_captured.valid) {
        return false;
    }
    if (graph->nano_hc_tail_captured.n_nodes != cgraph->n_nodes) {
        return false;
    }
    const uint64_t ev_sig = nano_hc_tail_event_plan_sig(ctx);
    if (ev_sig == 2ULL || ev_sig != graph->nano_hc_tail_captured.event_sig) {
        return false;
    }
    for (const auto & e : graph->nano_hc_tail_captured.watch) {
        if (e.node_idx < 0 || e.node_idx >= cgraph->n_nodes) {
            return false;
        }
        uint32_t cur_state = 0;
        if (!nano_hc_tail_node_watch_state(cgraph, e.node_idx, cur_state) || cur_state != e.state) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_nano_hc_tail_update_identity(const ggml_backend_cuda_context & ctx,
                                            ggml_cuda_graph *                 graph,
                                            const ggml_cgraph *               cgraph) {
    if (graph == nullptr || cgraph == nullptr) {
        return false;
    }
    ggml_cuda_graph::nano_hc_tail_identity cur_id = nano_hc_tail_build_identity(ctx, cgraph);
    // Invalid concurrent events pending clear must never match a cached graph.
    if (cur_id.event_sig == 2ULL) {
        graph->nano_hc_tail_seen = std::move(cur_id);
        return false;
    }
    // Compare against committed capture identity once warm, or against last seen identity during warmup.
    // Never overwrite nano_hc_tail_captured before capture succeeds.
    const auto & ref = graph->warmup_complete ? graph->nano_hc_tail_captured : graph->nano_hc_tail_seen;
    const bool same  = ref.valid && (cur_id == ref);
    graph->nano_hc_tail_seen = std::move(cur_id);
    return same;
}

void ggml_cuda_nano_hc_tail_commit_capture(const ggml_backend_cuda_context & ctx,
                                           ggml_cuda_graph *                 graph,
                                           const ggml_cgraph *               cgraph) {
    if (graph == nullptr || cgraph == nullptr) {
        return;
    }
    graph->nano_hc_tail_captured = nano_hc_tail_build_identity(ctx, cgraph);
    graph->nano_hc_tail_seen     = graph->nano_hc_tail_captured;
}

namespace {

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static bool nano_hc_consume_enum_fail(bool top_level) {
    const int mode = g_nano_tail_inject_fail.load(std::memory_order_relaxed);
    if (mode == 0) {
        return false;
    }
    if (top_level && mode == 3) {
        // Cross-chunk failure injection: allow chunk 0 to succeed, then arm mode=1 for chunk 1.
        int exp3 = 3;
        (void) g_nano_tail_inject_fail.compare_exchange_strong(exp3, 1, std::memory_order_acq_rel);
        return false;
    }
    if (mode == 1) {
        int exp1 = 1;
        return g_nano_tail_inject_fail.compare_exchange_strong(exp1, 0, std::memory_order_acq_rel);
    }
    return false;
}

static bool nano_hc_consume_kernel_query_fail() {
    if (g_nano_tail_inject_fail.load(std::memory_order_relaxed) != 2) {
        return false;
    }
    int exp2 = 2;
    return g_nano_tail_inject_fail.compare_exchange_strong(exp2, 0, std::memory_order_acq_rel);
}

static bool nano_hc_count_graph_kernels_rec(
        cudaGraph_t cuda_graph,
        int         depth,
        const void * sym_wa,
        const void * sym_dn,
#if defined(GGML_USE_VMM)
        CUfunction  cufn_wa,
        CUfunction  cufn_dn,
#if CUDART_VERSION >= 12000 && CUDA_VERSION >= 12000
        CUkernel    cukern_wa,
        CUkernel    cukern_dn,
#endif
#endif
        int64_t &   io_write_add,
        int64_t &   io_dual_rms_norm) {
    if (cuda_graph == nullptr || depth > 8) {
        return false;
    }
    if (nano_hc_consume_enum_fail(depth == 0)) {
        return false;
    }
    size_t n_nodes = 0;
    if (cudaGraphGetNodes(cuda_graph, nullptr, &n_nodes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (n_nodes == 0) {
        return true;
    }
    size_t got_nodes = n_nodes;
    std::vector<cudaGraphNode_t> nodes(n_nodes);
    if (cudaGraphGetNodes(cuda_graph, nodes.data(), &got_nodes) != cudaSuccess || got_nodes != n_nodes) {
        (void) cudaGetLastError();
        return false;
    }
    for (size_t k = 0; k < n_nodes; ++k) {
        cudaGraphNodeType type = cudaGraphNodeTypeEmpty;
        if (cudaGraphNodeGetType(nodes[k], &type) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (type == cudaGraphNodeTypeGraph) {
            cudaGraph_t child = nullptr;
            if (cudaGraphChildGraphNodeGetGraph(nodes[k], &child) != cudaSuccess || child == nullptr) {
                (void) cudaGetLastError();
                return false;
            }
            if (!nano_hc_count_graph_kernels_rec(
                    child, depth + 1, sym_wa, sym_dn,
#if defined(GGML_USE_VMM)
                    cufn_wa, cufn_dn,
#if CUDART_VERSION >= 12000 && CUDA_VERSION >= 12000
                    cukern_wa, cukern_dn,
#endif
#endif
                    io_write_add, io_dual_rms_norm)) {
                return false;
            }
            continue;
        }
#if CUDART_VERSION >= 12040
        if (type == cudaGraphNodeTypeConditional) {
            return false;
        }
#endif
        if (type != cudaGraphNodeTypeKernel) {
            continue;
        }
        if (nano_hc_consume_kernel_query_fail()) {
            return false;
        }
#if defined(GGML_USE_VMM)
        // Use CUDA Driver API so BOTH Runtime-API kernels and Driver-API library kernels (e.g. cuBLAS)
        // can be inspected cleanly without ever silently skipping a node.
        GGML_UNUSED(sym_wa);
        GGML_UNUSED(sym_dn);
        CUDA_KERNEL_NODE_PARAMS drv_params = {};
        if (cuGraphKernelNodeGetParams(reinterpret_cast<CUgraphNode>(nodes[k]), &drv_params) != CUDA_SUCCESS) {
            return false;
        }
        if (drv_params.func != nullptr) {
            if (drv_params.func == cufn_wa) {
                io_write_add++;
            } else if (drv_params.func == cufn_dn) {
                io_dual_rms_norm++;
            }
        } else {
#if CUDART_VERSION >= 12000 && CUDA_VERSION >= 12000
            if (drv_params.kern == nullptr) {
                return false;
            }
            if (cukern_wa != nullptr && drv_params.kern == cukern_wa) {
                io_write_add++;
            } else if (cukern_dn != nullptr && drv_params.kern == cukern_dn) {
                io_dual_rms_norm++;
            }
#else
            return false;
#endif
        }
#else
        // Builds without libcuda (GGML_CUDA_NO_VMM): strict runtime query, zero silent skips.
        cudaKernelNodeParams params = {};
        if (cudaGraphKernelNodeGetParams(nodes[k], &params) != cudaSuccess || params.func == nullptr) {
            (void) cudaGetLastError();
            return false;
        }
        if (params.func == sym_wa) {
            io_write_add++;
        } else if (params.func == sym_dn) {
            io_dual_rms_norm++;
        }
#endif
    }
    return true;
}
#endif // !GGML_USE_HIP && !GGML_USE_MUSA

} // namespace

bool ggml_cuda_nano_hc_tail_count_graph_kernels(cudaGraph_t cuda_graph,
                                                int64_t &   out_write_add,
                                                int64_t &   out_dual_rms_norm) {
    out_write_add     = 0;
    out_dual_rms_norm = 0;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (cuda_graph == nullptr) {
        return false;
    }
    const void * sym_wa = reinterpret_cast<const void *>(nano_hc_write_add_f32);
    const void * sym_dn = reinterpret_cast<const void *>(nano_dual_rms_norm_mul_f32);
#if defined(GGML_USE_VMM)
    cudaFunction_t fn_wa = nullptr;
    cudaFunction_t fn_dn = nullptr;
    if (cudaGetFuncBySymbol(&fn_wa, sym_wa) != cudaSuccess || fn_wa == nullptr ||
            cudaGetFuncBySymbol(&fn_dn, sym_dn) != cudaSuccess || fn_dn == nullptr) {
        (void) cudaGetLastError();
        return false;
    }
    CUfunction cufn_wa = reinterpret_cast<CUfunction>(fn_wa);
    CUfunction cufn_dn = reinterpret_cast<CUfunction>(fn_dn);
#if CUDART_VERSION >= 12000 && CUDA_VERSION >= 12000
    cudaKernel_t k_wa = nullptr;
    cudaKernel_t k_dn = nullptr;
    if (cudaGetKernel(&k_wa, sym_wa) != cudaSuccess) {
        (void) cudaGetLastError();
        k_wa = nullptr;
    }
    if (cudaGetKernel(&k_dn, sym_dn) != cudaSuccess) {
        (void) cudaGetLastError();
        k_dn = nullptr;
    }
    CUkernel cukern_wa = reinterpret_cast<CUkernel>(k_wa);
    CUkernel cukern_dn = reinterpret_cast<CUkernel>(k_dn);
#endif
#endif
    int64_t wa = 0;
    int64_t dn = 0;
    if (!nano_hc_count_graph_kernels_rec(
            cuda_graph, 0, sym_wa, sym_dn,
#if defined(GGML_USE_VMM)
            cufn_wa, cufn_dn,
#if CUDART_VERSION >= 12000 && CUDA_VERSION >= 12000
            cukern_wa, cukern_dn,
#endif
#endif
            wa, dn)) {
        out_write_add     = 0;
        out_dual_rms_norm = 0;
        return false;
    }
    out_write_add     = wa;
    out_dual_rms_norm = dn;
    return true;
#else
    GGML_UNUSED(cuda_graph);
    return false;
#endif
}
#endif // USE_CUDA_GRAPH
