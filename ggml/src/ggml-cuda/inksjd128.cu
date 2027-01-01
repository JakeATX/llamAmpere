// INKPREFILL: SJ-KVaRN 4/4 prefill attention for packed D128 heads (Inkling 2 full-attention visits).
//
// build_attn_rel_sj (llama-graph.cpp) packs two 128-wide KV heads into one 256-wide SJ-KVaRN cache head and pads each Q
// head with zeros on the other KV head's half ([q, 0] or [0, q]); the node carries GGML_INK_SJ_D128_PARAM. The generic
// expand-once prefill route (fattn-sjkvarn-prefill.cu) then runs D = 256 attention: half of every Q.K and P.V product
// is spent on the zero half / on the other head's V lanes, which the graph drops at the unpack.
//
// Here: each packed head's K/V rows are expanded to f16 as in fattn_sj_kvarn_expand_prefill (same loaders), rotated back
// to the head basis in shared memory (the cache stores the plain 256-point Hadamard H/16 of each row; H/16 is its own
// inverse, applied with the same butterfly sequence as sj_kvarn_rot256_row8) and split into its two 128-wide KV heads;
// then one D = 128 f16 MMA attention runs over all q heads (GQA g) on the real Q halves. The output is written in the unrotated basis, lanes of the other
// half zero, which is what the fused-rotation contract (GGML_SJKVARN_ROT_PARAM) asks of the node. Without it (the build
// default) Q arrives rotated and the graph un-rotates the output: Q is rotated back first and the output rotated again.
// Rounding differs from the D = 256 route (f16 K/V in the head basis instead of the rotated one); math is the same.
// GGML_CUDA_INK_SJ_D128=0 = off (the generic route).

#include "inksjd128.cuh"
#include "amp-sjp.cuh"
#include "amp-sjp-row.cuh"
#include "amp-sj-gather.cuh"
#include "amp-fa.cuh"
#include "inksjd128-i8qk.cuh"
#include "ggml-inksj.h" // ggml_flash_attn_ext_is_sj_kunrot (LLAMA_INKKV_KUNROT)
#include "fattn-common.cuh"
#include "fattn-i8qk.cuh"
#include "fattn-mma-f16.cuh"
#include "inkgqa.cuh"
#include "inkgqa-direct.cuh"
#include "qsa-resident.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstdlib>

// Does a prompt batch over n_kv cells take the int8 launch where the joined F16 launch would fit too? By default between 450,000 and
// 540,000 cells: 3 to 4 % faster prompts at 450K, 480K and 526K, KL inside the floor at each. Past that the speed is not measured, the joined
// launch stays. GGML_CUDA_INK_SJ_D128_I8QK_FROM=<cells>: from this many cells on, without an upper end; 0 or LLAMA_DEFAULTS=legacy: never
static bool ink_sj_d128_i8qk_first(int64_t n_kv) {
    static const int from = [] {
        if (ggml_defaults_legacy()) {
            return INT_MAX;
        }
        const char * e = getenv("GGML_CUDA_INK_SJ_D128_I8QK_FROM");
        if (e == nullptr) {
            return -1;
        }
        const int n = atoi(e);
        return n > 0 ? n : INT_MAX;
    }();
    return from < 0 ? n_kv >= 450000 && n_kv <= 540000 : n_kv >= from;
}

// SJKV128-PF GGML_CUDA_INK_SJ_D128_GQA=1 (opt-in, default off): the D = 128 MMA attention of each head group runs the GQA
// variants of the same kernel (ncols2 = 8, 4 or 2, the largest that divides g; 64 columns per tile either way) instead of
// ncols2 = 1. Total K/V reads per plane do not change (same tile count); what changes is the loader: ncols2 >= 2 takes the
// two-stage cp.async K/V preload (fattn-mma-f16.cuh), ncols2 = 1 loads synchronously, and the mask tiles get smaller. Same
// math; the expected gain is a pipelining one, to be measured. The stock selector's guards apply: broadcast mask (ne[2] == 1),
// 16-byte strides on Q/K/V/mask, n_kv a multiple of FATTN_KQ_STRIDE; otherwise ncols2 = 1.
static bool ink_sj_d128_gqa_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_INK_SJ_D128_GQA");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}

static bool ink_sj_d128_enabled() {
    static const bool on = [] {
        const char * v = getenv("GGML_CUDA_INK_SJ_D128");
        return !(v && *v && atoi(v) == 0);
    }();
    return on;
}

// Packed KV head blockIdx.y, positions [0, n_kv): 16 rows per block, 256 threads. Loads exactly as fattn_sj_kvarn_expand_prefill
// (4/4 body records, sink / ring rows), then each row is rotated back in shared memory and written as f16.
// kunrot (LLAMA_INKKV_KUNROT, ggml-inksj.h): the cache holds K in the head basis already, so K rows are stored as read
// (no K un-rotate pass); V rows are rotated back as always.
// vunrot = false (SJKV128 basis128, ggml-inksjd128.h): V rows are stored as read too (the cache basis is per half)
// rest: only the cells that are not sealed, without the gap between them (GGML_CUDA_AMP_FA_REC); n_kv is the number of rows of a plane
// open: the rows of the sealed cells come from elsewhere (amp-sj-gather.cu)
template <bool kunrot, bool vunrot, bool rest = false, bool open = false>
static __global__ void k_ink_sj_d128_expand(
        const char * K, const char * V, const char * body, const int32_t * desc,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        half2 * K_out, half2 * V_out, const int n_kv, const int head0,
        const char * mask, const size_t mask_pitch, const int mask_queries) {
    constexpr int D2 = 128;
    constexpr int rows = 16;
    extern __shared__ half2 tile[];
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int lane = threadIdx.x;
    const int o0 = blockIdx.x*rows;
    const int head = head0 + blockIdx.y;
    // out: [2*G planes][n_kv][128] f16 for the group's G packed heads, plane 2*blockIdx.y + half = the 128-wide KV head
    // (lanes 0-15 / 16-31 of a row8 row)
    const int    half_l = lane >= 16;
    const size_t lane_offset = ((size_t) (2*blockIdx.y + half_l)*n_kv + o0)*64 + 4*(lane & 15); // half2 units
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 2*D2, 4, 4, k_head_stride, v_head_stride);
    const int p0 = rest && o0 >= kv.S ? o0 + max(kv.B - kv.S, 0) : o0;
    if (rest && (p0 & ~63) >= desc[GGML_SJKVARN_DESC_N]) {
        return; // a key tile (64 cells) that no query sees. The other cells behind the last one are written as zeros: the mask does not hide a NaN in K
    }

    // rotate rows 2w, 2w + 1 of the tile back (warp w) and store them to out (unrot = false: store as read)
    auto unrotate_store = [&](half2 * out, const bool unrot) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = 2*threadIdx.y + rr;
            float x[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(tile[r*D2 + 4*lane + j]);
                x[2*j] = f.x; x[2*j + 1] = f.y;
            }
            if (unrot) {
                sj_kvarn_rot256_row8(x, lane);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                out[lane_offset + (size_t) r*64 + j] = __floats2half2_rn(x[2*j], x[2*j + 1]);
            }
        }
    };

    if (open && p0 >= kv.S && p0 < kv.B) {
        return;
    }
    if (!rest && p0 >= kv.S && p0 < kv.B) {
        if ((reinterpret_cast<uintptr_t>(body) & 1) && mask) {
            bool visible = false;
            for (int q0 = 0; q0 < mask_queries; q0 += 16) {
                const int q = q0 + tid/rows;
                const int p = p0 + tid%rows;
                const bool live = q < mask_queries && __half2float(reinterpret_cast<const half *>(mask + q*mask_pitch)[p]) > -INFINITY;
                if (__syncthreads_or(live)) {
                    visible = true;
                    break;
                }
            }
            if (!visible) {
                for (int i = tid; i < rows*D2; i += 256) {
                    const int r = i / D2, c2 = i % D2;
                    const size_t o = ((size_t) (2*blockIdx.y + c2/64)*n_kv + p0 + r)*64 + c2 % 64;
                    K_out[o] = make_half2(0.0f, 0.0f);
                    V_out[o] = make_half2(0.0f, 0.0f);
                }
                return;
            }
        }
        const int group = (p0 - kv.S)/kv.G;
        const int token = (p0 - kv.S)%kv.G;
        const char * rec = fattn_sj_kvarn_rec(kv, group);
        flash_attn_ext_sj_kvarn_load_tile<D2, false, rows, 256, D2, false, false>(rec, token, kv, tile, rows);
        __syncthreads();
        unrotate_store(K_out, !kunrot);
        __syncthreads();
        flash_attn_ext_sj_kvarn_load_tile<D2, false, rows, 256, D2, false, true>(rec, token, kv, tile, rows);
        __syncthreads();
        unrotate_store(V_out, vunrot);
    } else {
        const int visible_end = desc[GGML_SJKVARN_DESC_N];
        static_assert(D2 % 32 == 0, "fattn_sj_kvarn_ring_pair_warp: warp-uniform rows");
        const float tq6_mag = TQ6_CENTROIDS[32 + threadIdx.x];
        half2 * tile_v = tile + rows*D2;
        for (int i = tid; i < rows*D2; i += 256) {
            const int pos = p0 + i/D2;
            const int col = i%D2;
            half2 k = make_half2(0.0f, 0.0f);
            half2 v = make_half2(0.0f, 0.0f);
            if (pos < visible_end) {
                const int row = pos < kv.S ? pos : kv.S + (pos - kv.S)%kv.cap;
                const bool f16_sink = pos < kv.S && kv.sink_type == GGML_TYPE_F16;
                const char * kh = K + (size_t) head*k_head_stride;
                const char * vh = V + (size_t) head*v_head_stride;
                k = fattn_sj_kvarn_ring_pair_warp(f16_sink ? fattn_sj_kvarn_sink_row(kh, kv, k_row_stride, row, false) : kh + (size_t) row*k_row_stride, col, f16_sink ? GGML_TYPE_F16 : kv.type_k, tq6_mag);
                v = fattn_sj_kvarn_ring_pair_warp(f16_sink ? fattn_sj_kvarn_sink_row(vh, kv, v_row_stride, row, true) : vh + (size_t) row*v_row_stride, col, f16_sink ? GGML_TYPE_F16 : kv.type_v, tq6_mag);
            }
            tile[i] = k;
            tile_v[i] = v;
        }
        __syncthreads();
        unrotate_store(K_out, !kunrot);
        __syncthreads();
        // (V rows sit behind the K rows: shift the tile view for the second store)
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r = 2*threadIdx.y + rr;
            float x[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(tile_v[r*D2 + 4*lane + j]);
                x[2*j] = f.x; x[2*j + 1] = f.y;
            }
            if (vunrot) {
                sj_kvarn_rot256_row8(x, lane);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                V_out[lane_offset + (size_t) r*64 + j] = __floats2half2_rn(x[2*j], x[2*j + 1]);
            }
        }
    }
}

// Q prep: one warp per (head, token) row of the padded 256-wide Q ([q, 0] for c < g, [0, q] for c >= g). Unfused
// rotation (GGML_SJKVARN_FUSED_ROT off, the build default): Q arrives as H/16 of that row; rotate it back first (H/16 is
// its own inverse). Keep the real half: Qu [128, T, H].
template <bool rot>
static __global__ void k_ink_sj_d128_q_prep(const char * __restrict__ Q, float * __restrict__ Qu, const int T, const int n_head,
        const int g, const size_t nb1, const size_t nb2) {
    const int64_t row = (int64_t) blockIdx.x*blockDim.y + threadIdx.y; // h*T + t
    if (row >= (int64_t) T*n_head) {
        return;
    }
    const int lane = threadIdx.x;
    const int t = row % T;
    const int h = row / T;
    const float * q = (const float *) (Q + (size_t) t*nb1 + (size_t) h*nb2);
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = q[8*lane + j];
    }
    if (rot) {
        sj_kvarn_rot256_row8(x, lane);
    }
    const int half = (h % (2*g)) >= g;
    const int l0 = lane - 16*half;
    if (l0 >= 0 && l0 < 16) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            Qu[row*128 + 8*l0 + j] = x[j];
        }
    }
}

// Output: FA [128, H, T] into dst [256, H, T], the head's real half, the other half zero; unfused rotation: write H/16
// of that padded row (the graph's turbo_wht un-rotates it). One warp per (token, head) row.
template <bool rot>
static __global__ void k_ink_sj_d128_out(const float * __restrict__ src, char * __restrict__ dst, const int T, const int n_head,
        const int g, const size_t nb1, const size_t nb2, const int h0, const int Hg,
        const float * __restrict__ lse_src, float * __restrict__ lse_dst) {
    const int64_t row = (int64_t) blockIdx.x*blockDim.y + threadIdx.y; // t*Hg + hl (the group's FA output [128, Hg, T])
    if (row >= (int64_t) T*Hg) {
        return;
    }
    const int lane = threadIdx.x;
    const int h = h0 + row % Hg;
    const int t = row / Hg;
    const int half = (h % (2*g)) >= g;
    const int l0 = lane - 16*half;
    float x[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        x[j] = l0 >= 0 && l0 < 16 ? src[row*128 + 8*l0 + j] : 0.0f;
    }
    if (rot) {
        sj_kvarn_rot256_row8(x, lane);
    }
    float * o = (float *) (dst + (size_t) t*nb2 + (size_t) h*nb1);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[8*lane + j] = x[j];
    }
    if (lse_src && lane == 0) {
        lse_dst[(size_t) t*n_head + h] = lse_src[row];
    }
}

bool ggml_cuda_ink_sj_d128_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_amp_sjp_run * raw) {
    if (!ink_sj_d128_enabled()) {
        return false;
    }
    if (!ggml_flash_attn_ext_is_ink_sj_d128(dst)) {
        if (dst->src[0] && dst->src[0]->ne[0] == 256 && dst->src[0]->ne[1] >= 128) {
            static bool told_flag = false;
            if (!told_flag) {
                told_flag = true;
                GGML_LOG_WARN("[INKSJD128] SJ node without the packed flag: %s, T %d\n", dst->name, (int) dst->src[0]->ne[1]);
            }
        }
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const ggml_tensor * snk  = dst->src[4];
    ggml_tensor * lse = ggml_flash_attn_ext_get_lse(dst);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int n_kv = ggml_get_op_params_i32(dst, 6);
    // [INKGQA] GGML_CUDA_INKGQA_FAR=1: the one-bit packed far mask of prompt ubatches is read natively by inkgqa.cu
    // (GQA 3, T >= 64); without the flag such nodes keep the generic route as before
    const bool mpk = mask && ggml_flash_attn_ext_mask_packed(mask) && ggml_cuda_inkgqa_far_enabled() && K->ne[2] >= 1 &&
        Q->ne[2] == 6*K->ne[2] && Q->ne[1] >= 64 && mask->ne[0]*32 >= n_kv && mask->nb[1] % 4 == 0;
    // one bit per cell for ggml_cuda_amp_fa_try, which takes every group of such a node
    const bool bits = !mpk && mask && ggml_flash_attn_ext_mask_packed(mask) && ggml_cuda_amp_fa_mask_bits(ctx.device) && !snk && !lse &&
        mask->ne[0]*32 >= n_kv && mask->nb[1] % 16 == 0;
    const bool few = Q->ne[1] < 128 && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst) && !snk && !lse && K->ne[2] >= 1 && ggml_cuda_amp_fa_mask_bits(ctx.device) &&
        ggml_cuda_amp_sjp_prompt(Q->ne[1], Q->ne[2]/(2*K->ne[2]));
    if (!ampere_mma_available(cc) || dst->src[5] == nullptr || dst->src[6] == nullptr ||
            ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) || ggml_get_op_params_i32(dst, 7) == GGML_TYPE_I16 ||
            ggml_get_op_params_i32(dst, 7) == GGML_TYPE_TURBO4_0 || ggml_get_op_params_i32(dst, 4) != 0 ||
            Q->type != GGML_TYPE_F32 || Q->ne[0] != 256 || Q->nb[0] != sizeof(float) || (Q->ne[1] < 128 && !few) || Q->ne[3] != 1 ||
            K->ne[0] != 256 || V->ne[0] != 256 || K->ne[3] != 1 || V->ne[3] != 1 || K->ne[2] != V->ne[2] || K->ne[2] < 1 ||
            (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) ||
            (V->type != GGML_TYPE_F16 && V->type != GGML_TYPE_Q8_0 && V->type != GGML_TYPE_TQ6_0) ||
            Q->ne[2] % (2*K->ne[2]) != 0 || n_kv <= 0 || n_kv % 256 != 0 ||
            !mask || (mask->type != GGML_TYPE_F16 && !mpk && !bits) || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            (!mpk && !bits && mask->ne[0] < n_kv) || mask->ne[1] < Q->ne[1] ||
            (snk && (snk->type != GGML_TYPE_F32 || snk->ne[0] != Q->ne[2])) ||
            dst->type != GGML_TYPE_F32 || dst->ne[0] != 256 || dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1] || dst->nb[0] != sizeof(float) ||
            (lse && (lse->type != GGML_TYPE_F32 || !ggml_is_contiguous(lse) || lse->ne[0] != Q->ne[2] || lse->ne[1] != Q->ne[1])) ||
            (dst->src[9] && !lse) || dst->src[7] || dst->src[8] || ggml_get_op_params_f32(dst, 1) != 0.0f || ggml_get_op_params_f32(dst, 2) != 0.0f) {
        if (Q->ne[1] >= 128) {
            static bool told = false;
            if (!told) {
                told = true;
                GGML_LOG_WARN("[INKSJD128] packed node not taken (generic route): T %d, mask %s ne2 %d, op5 %x op7 %d op4 %d, rot %d, lse %d, src7 %d src8 %d src9 %d\n",
                    (int) Q->ne[1], mask ? ggml_type_name(mask->type) : "none", mask ? (int) mask->ne[2] : -1,
                    ggml_get_op_params_i32(dst, 5), ggml_get_op_params_i32(dst, 7), ggml_get_op_params_i32(dst, 4),
                    (int) ggml_cuda_fattn_sj_kvarn_rot(dst), lse != nullptr, dst->src[7] != nullptr, dst->src[8] != nullptr, dst->src[9] != nullptr);
            }
        }
        return false;
    }
    const char * body = ggml_cuda_qsa_resident_body(dst->src[5]);
    // a cache that the card holds a part of: only for the launch that writes its result to raw->dst itself, see one below
    const ggml_cuda_amp_sj_part part = { dst->src[5], dst->src[6], (int) K->ne[2], n_kv };
    const bool strips = (reinterpret_cast<uintptr_t>(body) & 3) != 0;
    if (strips && (raw == nullptr || !ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst) || !ggml_cuda_amp_sj_part_fits(ctx, part))) {
        return false; // QSA / LSA resident maps: the generic route
    }
    const int T      = (int) Q->ne[1];
    const int n_head = (int) Q->ne[2];
    const int P      = (int) K->ne[2];
    const int g      = n_head/(2*P); // q heads per 128-wide KV head
    const bool rot   = !ggml_cuda_fattn_sj_kvarn_rot(dst); // unfused: Q rotated, output rotated (the graph un-rotates it)
    // LLAMA_INKKV_KUNROT (fused nodes only carry the flag): K is stored un-rotated and Q arrives un-rotated in both
    // calls (the fused node; the separate-pass copy of ggml_cuda_flash_attn_ext_sj_kvarn_rot_unfused, rot here, which
    // skips its Q pass under KUNROT and rotates the output back after): no Q rotate-back, no K un-rotate in the
    // expand; the output rotation follows rot as before. The direct route decodes K itself (rotated basis): not used.
    // Unfused KUNROT nodes (GGML_SJKVARN_FUSED_ROT off) carry the D128 K-plain bit instead (ggml-inksjd128.h): same
    // handling, the graph un-rotates the output (rot).
    // SJKV128 basis128 (unfused nodes only): Q, K and V share the cache basis per 128-wide half, nothing is rotated here
    // and the graph un-rotates the output with its 128-point transform
    const bool basis128 = ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst);
    GGML_ASSERT(!basis128 || rot);
    const bool kunrot = ggml_flash_attn_ext_is_sj_kunrot(dst) || ggml_flash_attn_ext_is_ink_sj_d128_kplain(dst) || basis128;
    const bool qrot   = rot && !kunrot;
    const bool orot   = rot && !basis128;
    cudaStream_t stream = ctx.stream();
    // the attention launch may rotate its result back itself and write it to raw->dst, which then must not lie on anything it reads; from level 2 on it takes the raw
    // queries as well
    const auto apart = [&](const void * p, const size_t n) {
        const char * a = (const char *) p, * b = (const char *) raw->dst->data;
        return p == nullptr || a + n <= b || b + ggml_nbytes(raw->dst) <= a;
    };
    const int  fuse = raw == nullptr ? 0 : ggml_cuda_amp_sjp_fuse();
    const bool one  = fuse > 0 && !ggml_cuda_inkgqa_far_enabled() && apart(mask->data, ggml_nbytes(mask)) && apart(dst->src[5]->data, ggml_nbytes(dst->src[5])) &&
        apart(dst->src[6]->data, ggml_nbytes(dst->src[6])) && apart(raw->x->data, ggml_nbytes(raw->x));
    if (strips && !one) {
        return false;
    }
    const size_t offset   = GGML_PAD(ggml_nbytes(dst), 128);
    const size_t alloc    = dst->buffer != nullptr && dst->view_src == nullptr && (uintptr_t) dst->data % 128 == 0 ?
        ggml_backend_buffer_get_alloc_size(dst->buffer, dst) : 0;
    const size_t avail_r  = alloc > offset ? alloc - offset : 0;
    const size_t pool_cap = size_t(256) << 20;
    const size_t qu_bytes = GGML_PAD((size_t) n_head*T*128*sizeof(float), 128);
    // records in strips are put together in the reserve behind dst
    const bool can_rec    = one && basis128 && (strips ? avail_r >= ggml_cuda_amp_sj_part_bytes(part, 1) &&
        apart((const char *) dst->data + offset, avail_r) : (uintptr_t) body % 16 == 0);
    // Fused basis128 I8QK stores Vs (n_kv*256*2 B) + Kq (n_kv*256 B) + Ksc (2*n_kv*4 B) per packed head = ~0.76x kv_head_bytes!
    const size_t fused_kv_head_bytes = GGML_PAD((size_t) n_kv*256*sizeof(half), 128) +
        GGML_PAD((size_t) n_kv*256*sizeof(int8_t), 128) + GGML_PAD((size_t) 2*n_kv*sizeof(float), 128);
    // F16 rows of one pair of heads: behind dst or in the pool, beside the queries and results
    const size_t f16_head = (size_t) n_kv*256*2*sizeof(half);
    const bool f16_fits   = qu_bytes + GGML_PAD((size_t) 2*g*T*128*sizeof(float), 128) + (avail_r >= f16_head ? 0 : GGML_PAD(f16_head, 128)) <= pool_cap;
    const bool long_pair  = ggml_cuda_amp_fa_long(ctx.device, dst);
    // the int8 launch below takes what this function declines when it is called with raw, and the caller then calls it for the attention node alone
    const bool i8qk_takes = basis128 && !mpk && !snk && !lse && ggml_cuda_ink_sj_d128_i8qk_enabled() && T >= ggml_cuda_fattn_i8qk_min_q() &&
        T <= int64_t(65535)*128 && n_head <= 65535 && mask != nullptr &&
        (mask->type == GGML_TYPE_F16 || (long_pair && (!f16_fits || ink_sj_d128_i8qk_first(n_kv)))) &&
        mask->nb[1] % 4 == 0 && (uintptr_t) mask->data % 4 == 0;
    // Long caches: the rows of one packed head (F16: n_kv KiB, int8 keys: three quarters of it) fit neither behind dst nor into the pool beside the queries and
    // results, and the node would be left to the 256-wide kernels. The records need no such rows. Where only the int8 rows fit, that launch is the faster one
    const bool i8 = !strips && i8qk_takes && (avail_r >= fused_kv_head_bytes ||
        qu_bytes + GGML_PAD((size_t) 2*g*T*128*sizeof(float), 128) + GGML_PAD(fused_kv_head_bytes, 128) <= pool_cap);
    if (one && i8 && ink_sj_d128_i8qk_first(n_kv)) {
        return false; // the caller comes again with the attention node alone
    }
    const bool no_room = can_rec && long_pair && !i8 && !f16_fits;
    // it may take the sealed cells from the records: then only the others are written out, into the pool
    const bool rec = can_rec && ggml_cuda_amp_fa_rec_on(ctx.device, T, no_room);
    const int  n_rows = rec ? (int) std::min<int64_t>(n_kv, GGML_PAD(K->ne[1], 64)) : n_kv;

    // K/V of G packed heads at a time (2G 128-wide planes, n_kv KiB per packed head for K + V): the generic route's
    // expand scratch has the same size per head, and its plan reserves heads_per_group of them behind dst
    const size_t kv_head_bytes = (size_t) n_rows*256*2*sizeof(half);
    // [INKGQA-4] GGML_CUDA_INKGQA_DIRECT=1 (with _FAR, default off): inkgqa-direct.cu decodes each key tile straight
    // from the 4/4 records, skipping k_ink_sj_d128_expand and pool K/V scratch. Group size G still matches the expand
    // route (same avail_r / pool_cap logic) so each group gets the exact same key split as inkgqa_fa.
    const bool direct_shape_ok = P <= 32767 &&
        (reinterpret_cast<uintptr_t>(body) & 15) == 0 &&
        (!snk || (ggml_is_contiguous(snk) && ggml_nelements(snk) == n_head)) &&
        (mpk ? (mask->nb[0] == sizeof(uint32_t) && mask->nb[1] % sizeof(uint32_t) == 0)
             : (mask->nb[0] == sizeof(half)     && mask->nb[1] % sizeof(half)     == 0));
    const bool direct = !kunrot && !rec && ggml_cuda_inkgqa_direct_enabled() && ggml_cuda_inkgqa_far_enabled() && direct_shape_ok && !bits &&
        ggml_cuda_inkgqa_direct_supported(ctx.device, g, T, n_kv, mpk, lse != nullptr, snk != nullptr);
    // [I8SJ] GGML_CUDA_FA_I8QK_SJ=1 (opt-in, default off) takes the two-pass F16->I8QK route.
    // Fused basis128 direct INT8 K + F16 V expand (inksjd128-i8qk.cu, default ON for basis128, kill switch GGML_CUDA_INK_SJ_D128_I8QK=0)
    // skips writing F16 K and skips the K-mean/K-quant passes when basis128 is active and no sinks/LSE/packed-mask block it.
    const bool sj = ggml_cuda_fattn_i8qk_sj_enabled();
    // the kernels of ggml_cuda_amp_fa_try come first (one launch with both rotations, one-bit masks, sealed cells from the records); this one takes what they leave
    const bool fused_i8qk_cand = i8qk_takes && !one && !rec && !direct;
    bool try_i8qk_ref = !fused_i8qk_cand && !bits && !rec && ggml_cuda_fattn_i8qk_enabled() && (ggml_cuda_fattn_i8qk_f16_enabled() || sj) &&
        T >= ggml_cuda_fattn_i8qk_min_q() && ((!snk && !lse) || ggml_cuda_fattn_i8qk_ext_enabled() || sj);
    const size_t head_kv_stride = fused_i8qk_cand ? fused_kv_head_bytes : kv_head_bytes;
    const bool reserved_eff = !rec && avail_r >= head_kv_stride;
    // the pool part (Q, the group's output and LSE, K/V unless reserved, and i8qk Kq when enabled) stays within pool_cap:
    // shrink the group if needed, or fall back to f16 if even G=1 with Kq would exceed pool_cap
    auto pool_bytes_for = [&](int G_, bool no_kv, bool with_i8qk) {
        const size_t Hg_ = (size_t) 2*g*G_;
        return qu_bytes + GGML_PAD(Hg_*T*128*sizeof(float), 128) + (lse ? GGML_PAD(Hg_*T*sizeof(float), 128) : 0) +
            (no_kv ? 0 : GGML_PAD((size_t) G_*head_kv_stride, 128)) +
            (with_i8qk ? GGML_PAD((size_t) G_*n_kv*256, 128) : 0);
    };
    int G = (int) std::min<size_t>(P, reserved_eff ? avail_r/head_kv_stride : pool_cap/head_kv_stride);
    while (strips && rec && G > 1 && ggml_cuda_amp_sj_part_bytes(part, G) > avail_r) {
        --G;
    }
    if (try_i8qk_ref && G >= 1 && pool_bytes_for(1, reserved_eff, true) > pool_cap) {
        try_i8qk_ref = false;
    }
    while (G >= 1 && pool_bytes_for(G, reserved_eff, try_i8qk_ref) > pool_cap) {
        --G;
    }
    if (G < 1) {
        // SJKV128-PF diagnostic: the long-context cliff (one packed head's full-length f16 K/V does not fit the reserve or
        // the pool cap, so the node leaves this route); once per log epoch
        static std::atomic<int> told{-1};
        if (ggml_log_once(told)) {
            GGML_LOG_WARN("[INKSJD128] declined at n_kv %d, T %d: one packed head's K/V %.1f MiB, reserve %.1f MiB, pool cap %.0f MiB "
                "(Q/O %.1f MiB) -> generic D 256 route\n", n_kv, T, head_kv_stride/1048576.0, avail_r/1048576.0,
                pool_cap/1048576.0, pool_bytes_for(1, true, false)/1048576.0);
        }
        return false; // keep the VMM pool bounded: the generic route
    }
    if (rec && no_room) {
        static std::atomic<int> told{-1};
        if (ggml_log_once(told)) {
            GGML_LOG_WARN("[AMP_FA_REC] %d cells: %d MiB of keys and values of one pair of heads do not fit, prompt attention of %d tokens reads the records itself; "
                "GGML_CUDA_AMP_FA_REC=3 turns it off\n", n_kv, n_kv/1024, T);
        }
    }
    GGML_ASSERT(raw == nullptr || basis128);
    // raw->dst may lie on what the attention node reads or on its scratch: with several groups all results wait in the pool for the last one
    const bool late = raw != nullptr && G < P;
    const bool reserved = !direct && reserved_eff;
    const bool fused_i8qk = fused_i8qk_cand;
    const bool try_i8qk = !direct && try_i8qk_ref;
    const int Hg_max = 2*g*G;
    const size_t ou_bytes = GGML_PAD((size_t) (late ? n_head : Hg_max)*T*128*sizeof(float), 128);
    const size_t lg_bytes = lse ? GGML_PAD((size_t) Hg_max*T*sizeof(float), 128) : 0;
    const size_t kv_bytes = reserved || direct ? 0 : GGML_PAD((size_t) G*head_kv_stride, 128);
    const size_t pool_need = pool_bytes_for(G, reserved || direct, try_i8qk) + (ou_bytes - GGML_PAD((size_t) Hg_max*T*128*sizeof(float), 128));
    if (late && pool_need > pool_cap) {
        return false;
    }
    ggml_cuda_pool_alloc<char> pool(ctx.pool(), pool_need);
    float * Qu    = (float *) pool.get();
    float * Ou    = (float *) (pool.get() + qu_bytes);
    float * Lg    = lse ? (float *) (pool.get() + qu_bytes + ou_bytes) : nullptr;
    char  * kvp   = reserved ? (char *) dst->data + offset : pool.get() + qu_bytes + ou_bytes + lg_bytes;
    char  * kq_ws = try_i8qk ? (pool.get() + qu_bytes + ou_bytes + lg_bytes + kv_bytes) : nullptr;
    half   * Ks     = (direct || fused_i8qk) ? nullptr : (half *) kvp;
    half   * Vs     = direct ? nullptr : (fused_i8qk ? (half *) kvp : Ks + (size_t) G*n_rows*256);
    int8_t * Kq_f   = fused_i8qk ? (int8_t *) (kvp + GGML_PAD((size_t) G*n_kv*256*sizeof(half), 128)) : nullptr;
    float  * Ksc_f  = fused_i8qk ? (float *) ((char *) Kq_f + GGML_PAD((size_t) G*n_kv*256*sizeof(int8_t), 128)) : nullptr;

    bool fused = one && !direct && !try_i8qk && apart(Ks, (size_t) G*kv_head_bytes);
    int  rotated = 0; // heads whose results are in raw->dst
    bool queries = false;
    const auto prepare = [&] {
        if (raw != nullptr && !queries) {
            ggml_cuda_amp_sjp_in(ctx, *raw, Qu);
            queries = true;
        }
    };
    if (raw != nullptr) {
        if (!fused || fuse < 2) {
            prepare();
        }
    } else {
        const int64_t rows_q = (int64_t) T*n_head;
        const dim3 grid((unsigned) ((rows_q + 7)/8));
        if (qrot) {
            k_ink_sj_d128_q_prep<true><<<grid, dim3(32, 8, 1), 0, stream>>>((const char *) Q->data, Qu, T, n_head, g, Q->nb[1], Q->nb[2]);
        } else {
            k_ink_sj_d128_q_prep<false><<<grid, dim3(32, 8, 1), 0, stream>>>((const char *) Q->data, Qu, T, n_head, g, Q->nb[1], Q->nb[2]);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    // the stock ncols2 selector's guards (fattn.cu ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2): broadcast mask, 16-byte
    // strides on Q (Qu: 512-byte rows), the expanded K/V (256-byte rows) and the mask, n_kv a multiple of FATTN_KQ_STRIDE
    bool gqa_ok = ink_sj_d128_gqa_enabled() && !mpk && !bits && mask->ne[2] == 1 && n_kv % FATTN_KQ_STRIDE == 0;
    for (int i = 1; gqa_ok && i < GGML_MAX_DIMS; ++i) {
        gqa_ok = mask->nb[i] % 16 == 0;
    }
    // the expand launches leave out what an F16 mask hides, for bodies with a resident map only (these were declined above); they cannot read one bit per cell
    const char * look = mask->type == GGML_TYPE_F16 ? (const char *) mask->data : nullptr;
    int tile_share = 1; // what the last group ran: 1/2/4/8 = MMA ncols2, 0 = int8 Q.K, 100 = amp-fa, -1 = INKGQA, -2 = direct
    for (int hp0 = 0; hp0 < P; hp0 += G) {
        const int Gc = std::min(G, P - hp0);
        const int h0 = 2*g*hp0;
        const int Hg = 2*g*Gc;
        if (fused_i8qk) {
            ggml_cuda_ink_sj_d128_expand_i8qk(
                (const char *) K->data, (const char *) V->data, body, (const int32_t *) dst->src[6]->data,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2], Kq_f, Ksc_f, (half2 *) Vs, n_kv, hp0, Gc,
                look, mask->nb[1], T, stream);
        } else if (!direct) {
            const ggml_cuda_kernel_launch_params lp(dim3(n_rows/16, Gc, 1), dim3(32, 8, 1), 2*16*128*sizeof(half2), stream);
            const bool open = strips && !rec; // the sealed cells follow below, strip by strip
            ggml_cuda_kernel_launch(open ? k_ink_sj_d128_expand<true, false, false, true> : rec ? k_ink_sj_d128_expand<true, false, true> :
                basis128 ? k_ink_sj_d128_expand<true, false> : kunrot ? k_ink_sj_d128_expand<true, true> : k_ink_sj_d128_expand<false, true>, lp,
                (const char *) K->data, (const char *) V->data, strips ? nullptr : body, (const int32_t *) dst->src[6]->data,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2], (half2 *) Ks, (half2 *) Vs, n_rows, hp0,
                look, mask->nb[1], T);
            CUDA_CHECK(cudaGetLastError());
            if (open) {
                ggml_cuda_amp_sj_part_expand(ctx, part, hp0, Gc, (half2 *) Ks, (half2 *) Vs, 0, n_rows, true);
            }
        }

        // D = 128 attention over the group's q heads: q head h0 + 2g*i + half*g + c reads KV plane 2i + half (GQA g)
        ggml_tensor q = *Q;
        q.ne[0] = 128; q.ne[1] = T; q.ne[2] = Hg; q.ne[3] = 1;
        q.nb[0] = sizeof(float); q.nb[1] = 128*sizeof(float); q.nb[2] = q.nb[1]*T; q.nb[3] = q.nb[2]*Hg;
        q.data = Qu + (size_t) h0*T*128; q.view_src = nullptr; q.view_offs = 0; q.buffer = nullptr;
        ggml_tensor k = *K;
        ggml_tensor v = *V;
        for (ggml_tensor * t : {&k, &v}) {
            t->type = GGML_TYPE_F16;
            t->ne[0] = 128; t->ne[1] = n_rows; t->ne[2] = 2*Gc; t->ne[3] = 1;
            t->nb[0] = sizeof(half);
            t->nb[1] = 128*sizeof(half);
            t->nb[2] = t->nb[1]*n_rows;
            t->nb[3] = t->nb[2]*2*Gc;
            t->view_src = nullptr; t->view_offs = 0; t->buffer = nullptr;
        }
        k.data = Ks;
        v.data = Vs;
        ggml_tensor s;
        if (snk) {
            s = *snk;
            s.ne[0] = Hg;
            s.data = (char *) snk->data + (size_t) h0*snk->nb[0];
            s.view_src = nullptr; s.view_offs = 0;
        }
        ggml_tensor l;
        if (lse) {
            l = *lse;
            l.ne[0] = Hg; l.ne[1] = T; l.ne[2] = 1; l.ne[3] = 1;
            l.nb[1] = Hg*sizeof(float); l.nb[2] = l.nb[1]*T; l.nb[3] = l.nb[2];
            l.data = Lg; l.buffer = nullptr; l.view_src = nullptr; l.view_offs = 0;
        }
        ggml_tensor out = *dst;
        for (int i = 4; i < GGML_MAX_OP_PARAMS/(int) sizeof(int32_t); ++i) {
            ggml_set_op_params_i32(&out, i, 0);
        }
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            out.src[i] = nullptr;
        }
        out.src[0] = &q;
        out.src[1] = &k;
        out.src[2] = &v;
        out.src[3] = const_cast<ggml_tensor *>(mask);
        out.src[4] = snk ? &s : nullptr;
        out.src[9] = lse ? &l : nullptr;
        out.ne[0] = 128; out.ne[1] = Hg; out.ne[2] = T; out.ne[3] = 1;
        out.nb[0] = sizeof(float);
        for (int d = 1; d < GGML_MAX_DIMS; ++d) {
            out.nb[d] = out.nb[d - 1]*out.ne[d - 1];
        }
        out.data = late ? Ou + (size_t) h0*T*128 : Ou; out.buffer = nullptr; out.view_src = nullptr; out.view_offs = 0;
        if (fused) {
            amp_sjp_row in = ggml_cuda_amp_sjp_queries(*raw, h0);
            ggml_tensor o = out;
            o.data  = (float *) raw->dst->data + (size_t) h0*128;
            o.nb[2] = o.nb[1]*n_head;
            o.nb[3] = o.nb[2]*T;
            if (fuse < 2) {
                in.x = nullptr;
            }
            ggml_cuda_amp_fa_records records = { body + (size_t) hp0*ggml_sj_kvarn_rec_bytes(256, 128, 4, 4), (const int32_t *) dst->src[6]->data, n_kv };
            if (strips && rec) {
                records.body = (const char *) dst->data + offset;
                records.desc = ggml_cuda_amp_sj_part_gather(ctx, part, hp0, Gc, (char *) dst->data + offset);
            }
            fused = ggml_cuda_amp_fa_try(ctx, &o, &in, rec ? &records : nullptr);
            if (!fused && rec) {
                GGML_ASSERT(hp0 == 0);
                return false; // nothing written yet
            }
            if (fused) {
                rotated   += Hg;
                tile_share = 100;
            } else {
                prepare();
            }
        }
        if (fused) { // done
        } else if (fused_i8qk) {
            ggml_cuda_flash_attn_ext_i8qk_prequant_d128(ctx, &out, 0, 2*Gc, Kq_f, Ksc_f);
            tile_share = -3; // INT8 K and F16 V straight from the records
        } else if (direct) { // [INKGQA-4] key tiles decoded from the 4/4 records inside the attention kernel
            ink_gqa_direct_job job;
            job.K = (const char *) K->data; job.V = (const char *) V->data;
            job.body = body; job.desc = (const int32_t *) dst->src[6]->data;
            job.k_row_stride = K->nb[1]; job.k_head_stride = K->nb[2];
            job.v_row_stride = V->nb[1]; job.v_head_stride = V->nb[2];
            job.n_kv = n_kv; job.head0 = hp0; job.n_packed = Gc; job.g = g; job.T = T;
            job.Q = Qu + (size_t) h0*T*128;
            job.scale = ggml_get_op_params_f32(dst, 0);
            job.mask = mask;
            job.sinks = snk ? (const float *) ((const char *) snk->data + (size_t) h0*snk->nb[0]) : nullptr;
            job.O = (float *) out.data; job.lse = Lg;
            ggml_cuda_inkgqa_direct_run(ctx, job);
            tile_share = -2;
        } else if (!ggml_cuda_inkgqa_fa_try(ctx, &out)) { // [INKGQA] GGML_CUDA_INKGQA_FAR=1: one K/V tile per 3 q heads
            GGML_ASSERT(!mpk && "INKGQA declined a packed-mask D128 group");
            // [I8X] opt-in (GGML_CUDA_FA_I8QK_F16=1): int8 Q.K on the group's expanded f16 K/V; INKGQA keeps priority
            if (try_i8qk && ggml_cuda_fattn_i8qk_applies_f16kv(cc, &out)) {
                ggml_cuda_flash_attn_ext_i8qk(ctx, &out, 0, 2*Gc, kq_ws, nullptr);
                tile_share = 0; // int8 Q.K branch
            } else if (ggml_cuda_amp_fa_try(ctx, &out)) { // F32 sums, two groups of warps per block (amp-fa.cuh)
                tile_share = 100;
            } else if (bits) {
                GGML_ABORT("[INKSJD128] no kernel for a one-bit mask here");
            } else if (gqa_ok && g % 8 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 8, 8>(ctx, &out);
                tile_share = 8;
            } else if (gqa_ok && g % 4 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 16, 4>(ctx, &out);
                tile_share = 4;
            } else if (gqa_ok && g % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 32, 2>(ctx, &out);
                tile_share = 2;
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 64, 1>(ctx, &out);
                tile_share = 1;
            }
        } else {
            tile_share = -1; // INKGQA
        }

        if (raw != nullptr) {
            for (int h = rotated; h0 + Hg == n_head && h < n_head; h += Hg_max) {
                ggml_cuda_amp_sjp_out(ctx, *raw, Ou + (size_t) h*T*128, h, std::min(Hg_max, n_head - h));
            }
            continue;
        }
        const int64_t rows_o = (int64_t) T*Hg;
        const dim3 grid((unsigned) ((rows_o + 7)/8));
        float * lse_dst = lse ? (float *) lse->data : nullptr;
        if (orot) {
            k_ink_sj_d128_out<true><<<grid, dim3(32, 8, 1), 0, stream>>>(Ou, (char *) dst->data, T, n_head, g, dst->nb[1], dst->nb[2],
                h0, Hg, Lg, lse_dst);
        } else {
            k_ink_sj_d128_out<false><<<grid, dim3(32, 8, 1), 0, stream>>>(Ou, (char *) dst->data, T, n_head, g, dst->nb[1], dst->nb[2],
                h0, Hg, Lg, lse_dst);
        }
        CUDA_CHECK(cudaGetLastError());
    }
    // once per log epoch (a muted fit probe no longer uses the line up), and again whenever the attention branch changes
    static std::atomic<int> noted{-1};
    static std::atomic<int> noted_share{-100};
    const bool new_epoch = ggml_log_once(noted);
    if (noted_share.exchange(tile_share) != tile_share || new_epoch) {
        if (rotated > 0) {
            GGML_LOG_WARN("[AMP_SJP_FUSE] prompt attention on an SJ-KVaRN 4/4 cache rotates its result back%s in its own launch; GGML_CUDA_AMP_SJP_FUSE=0 turns it off\n",
                    queries ? "" : " and its queries");
        }
        GGML_LOG_WARN("[INKSJD128] packed D128 SJ-KVaRN prefill: %d packed heads x 2 at D 128 (GQA %d), T %d, n_kv %d, %s rotation, KV %s, %d heads per group%s, attention branch %d (1/2/4/8 = MMA ncols2, 0 = int8 Q.K, 100 = amp-fa, -1 = INKGQA, -2 = direct, -3 = fused direct INT8 K + F16 V)\n", P, g, T, n_kv, basis128 ? "graph 128-point" : rot ? "graph" : "fused", direct ? "direct" : reserved ? "reserved" : "pool", G, basis128 ? "" : kunrot ? ", K un-rotated (KUNROT)" : "",
            tile_share);
    }
    return true;
}
