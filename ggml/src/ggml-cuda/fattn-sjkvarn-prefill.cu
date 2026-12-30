#include "common.cuh"
#include "amp-count.cuh"
#include "amp-fa.cuh"
#include "amp-sj-gather.cuh"
#include "amp-sjp.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-i8qk.cuh"
#include "fattn-prefill-policy.h"
#include "fattn-sjkvarn-rot.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"
#include "ggml-inksj.h"
#include "ggml-inksjd128.h"
#include "inkgqa.cuh"
#include "qsa-resident-clock.cuh"
#include "sjkvarn-lowbits.cuh"
#include "sjkvarn-seal.cuh"
#include "ggml-defaults.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>

bool ggml_cuda_sj_kvarn_gqa12_enabled();

#ifndef GGML_SJKVARN_TRELLIS_PREFILL_MIB_DEFAULT
#define GGML_SJKVARN_TRELLIS_PREFILL_MIB_DEFAULT 64
#endif

// Expand each packed tile once, then share the result across all query tiles in ordinary f16 attention.
static __global__ void fattn_sj_kvarn_expand_prefill(
        const char * K, const char * V, const char * body, const int32_t * desc,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        half2 * K_out, half2 * V_out, const int n_out, const int p_begin, const int head_first, const bool skip_body,
        const char * mask, const size_t mask_pitch, const int mask_queries, const bool mask_packed) {
    constexpr int D2 = 128;
    constexpr int rows = 16;
    extern __shared__ half2 tile[];
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int p0 = p_begin + blockIdx.x*rows; // [TRPF] positions [p_begin, p_begin + n_out) land at rows [0, n_out)
    const int head = head_first + blockIdx.y;
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 2*D2, 4, 4, k_head_stride, v_head_stride);
    const size_t out_offset = ((size_t) blockIdx.y*n_out + (p0 - p_begin))*D2;

    if (p0 >= kv.S && p0 < kv.B) {
        if (skip_body) {
            return; // trellis body: ggml_cuda_sj_kvarn_trellis_expand_body (fattn-sjkvarn-lowbits.cu) writes these rows
        }
        if ((reinterpret_cast<uintptr_t>(body) & 1) && mask) {
            bool visible = false;
            for (int q0 = 0; q0 < mask_queries; q0 += 16) {
                const int q = q0 + tid/rows;
                const int p = p0 + tid%rows;
                // [#175] packed: bit p%32 of I32 word p/32 set = visible
                const bool live = q < mask_queries && (mask_packed ?
                    ((reinterpret_cast<const uint32_t *>(mask + q*mask_pitch)[p >> 5] >> (p & 31)) & 1u) != 0 :
                    __half2float(reinterpret_cast<const half *>(mask + q*mask_pitch)[p]) > -INFINITY);
                if (__syncthreads_or(live)) {
                    visible = true;
                    break;
                }
            }
            if (!visible) {
                for (int i = tid; i < rows*D2; i += 256) {
                    K_out[out_offset + i] = make_half2(0.0f, 0.0f);
                    V_out[out_offset + i] = make_half2(0.0f, 0.0f);
                }
                return;
            }
        }
        const int group = (p0 - kv.S)/kv.G;
        const int token = (p0 - kv.S)%kv.G;
        const char * rec = fattn_sj_kvarn_rec(kv, group);
        flash_attn_ext_sj_kvarn_load_tile<D2, false, rows, 256, D2, false, false>(rec, token, kv, tile, rows);
        __syncthreads();
        for (int i = tid; i < rows*D2; i += 256) {
            K_out[out_offset + i] = tile[i];
        }
        __syncthreads();
        flash_attn_ext_sj_kvarn_load_tile<D2, false, rows, 256, D2, false, true>(rec, token, kv, tile, rows);
        __syncthreads();
        for (int i = tid; i < rows*D2; i += 256) {
            V_out[out_offset + i] = tile[i];
        }
    } else {
        const int visible_end = desc[GGML_SJKVARN_DESC_N];
        // fattn_sj_kvarn_ring_pair_warp (#127): a warp's 32 consecutive i share one row (D2 % 32 == 0), so pos, f16_sink
        // and the row type are warp-uniform and every lane reaches the shuffle
        static_assert(D2 % 32 == 0, "fattn_sj_kvarn_ring_pair_warp: warp-uniform rows");
        const float tq6_mag = TQ6_CENTROIDS[32 + threadIdx.x];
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
            K_out[out_offset + i] = k;
            V_out[out_offset + i] = v;
        }
    }
}

static __global__ void fattn_sj_kvarn_scatter_prefill(
        const float * src, char * dst, const size_t elements, const int query_heads,
        const int head_first, const size_t nb0, const size_t nb1, const size_t nb2) {
    const size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= elements) {
        return;
    }
    const int channel = i%256;
    const size_t head_row = i/256;
    const int head = head_first + head_row%query_heads;
    const size_t row = head_row/query_heads;
    *(float *) (dst + row*nb2 + (size_t) head*nb1 + (size_t) channel*nb0) = src[i];
}

// INKKV v2: one head group's LSE [group heads, T] (the stream-k fixup layout: row = token*heads + head) into the node's
// LSE [n_head, T] at head offset head_first
static __global__ void fattn_sj_kvarn_scatter_lse(
        const float * src, float * dst, const int n_rows, const int query_heads, const int head_first, const int n_head) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n_rows) {
        return;
    }
    dst[(i/query_heads)*n_head + head_first + i%query_heads] = src[i];
}

static size_t fattn_sj_kvarn_prefill_budget() {
    static const size_t budget = [] {
        const char * value = getenv("GGML_SJKVARN_PREFILL_MIB");
        if (value == nullptr) {
            return size_t(256) << 20;
        }
        char * end = nullptr;
        const long mib = strtol(value, &end, 10);
        if (end == value || *end != '\0' || mib < 0 || mib > 16384) {
            return size_t(256) << 20;
        }
        return size_t(mib) << 20;
    }();
    return budget;
}

// [#276] 4/4 past about 200K cells: one KV head's expanded K/V, int8 K and output no longer fit 256 MiB, and KV chunks run the F16 kernel. With the
// default budget the scratch may grow to what one head and its partial sums need, up to this cap (one head: about 290K cells, 256 wide, 2048
// queries). Deterministic per device (total VRAM, never free VRAM): on cards under 20 GiB, with GGML_SJKVARN_PREFILL_MIB set, or with
// LLAMA_DEFAULTS=legacy the cap is 0 (off: KV chunks). GGML_SJKVARN_PREFILL_SOLO_MIB=<MiB> sets it on any card (0 = off).
// Pairs of 128-wide heads with a mask of one bit per cell, if GGML_CUDA_AMP_FA_REC has 8: up to the F16 rows of one pair (n_kv KiB), at most 1,024 MiB = a
// million cells, so that the launch with F32 sums over joined rows (inksjd128.cu) takes prompts of any length. An F16 mask of 1,024 rows would take twice that
static size_t fattn_sj_kvarn_prefill_solo_cap(const int device, const ggml_tensor * dst) {
    static const long env = [] {
        const char * value = getenv("GGML_SJKVARN_PREFILL_SOLO_MIB");
        if (value == nullptr || *value == '\0') {
            return -1L;
        }
        char * end = nullptr;
        const long mib = strtol(value, &end, 10);
        return end == value || *end != '\0' || mib < 0 || mib > 16384 ? -1L : mib;
    }();
    if (env >= 0) {
        return size_t(env) << 20;
    }
    static const bool auto_on = getenv("GGML_SJKVARN_PREFILL_MIB") == nullptr && !ggml_defaults_legacy();
    static const std::array<size_t, GGML_CUDA_MAX_DEVICES> vram = [] {
        std::array<size_t, GGML_CUDA_MAX_DEVICES> v = {};
        const ggml_cuda_device_info & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count && id < GGML_CUDA_MAX_DEVICES; ++id) {
            cudaDeviceProp prop;
            if (cudaGetDeviceProperties(&prop, info.devices[id].physical_device) == cudaSuccess) {
                v[id] = prop.totalGlobalMem/std::max(1, info.devices[id].physical_share_count);
            }
        }
        return v;
    }();
    const bool big = device >= 0 && device < GGML_CUDA_MAX_DEVICES && vram[device] >= (size_t(20) << 30);
    const size_t pair = ggml_cuda_amp_fa_long(device, dst) ? std::min<size_t>(size_t(ggml_get_op_params_i32(dst, 6)) << 10, size_t(1024) << 20) : 0;
    return auto_on && big ? std::max(size_t(384) << 20, pair) : 0;
}

// [TRPF] 2/3-bit trellis bodies (3/3, 3/2, 2/2 with body type I16) take the same expand-once path: the body records are
// decoded by ggml_cuda_sj_kvarn_trellis_expand_body with the fused kernel's own tile loader (identical f16 values), the
// sink/ring rows by fattn_sj_kvarn_expand_prefill. Before this, n_q >= 128 trellis attention re-decoded every KV tile once
// per query tile in the one-stage low-bit tile kernel. GGML_SJKVARN_TRELLIS_EXPAND=0 restores that path.
// [TRPF] Scratch cap for trellis bodies (GGML_SJKVARN_TRELLIS_PREFILL_MIB, MiB). The trellis pairs are the low-VRAM
// configurations (the 12 GB default runs 3/3t at 204,800), so they get their own, smaller cap: when all KV heads' f16
// K/V do not fit, the KV axis is cut into chunks that do (fattn_sj_kvarn_prefill_plan::chunked) instead of head groups.
static size_t fattn_sj_kvarn_prefill_trellis_budget() {
    static const size_t budget = [] {
        constexpr size_t def = size_t(GGML_SJKVARN_TRELLIS_PREFILL_MIB_DEFAULT) << 20;
        const char * value = getenv("GGML_SJKVARN_TRELLIS_PREFILL_MIB");
        if (value == nullptr) {
            return def;
        }
        char * end = nullptr;
        const long mib = strtol(value, &end, 10);
        if (end == value || *end != '\0' || mib < 0 || mib > 16384) {
            return def;
        }
        return size_t(mib) << 20;
    }();
    return budget;
}

static bool fattn_sj_kvarn_prefill_trellis(const ggml_tensor * dst) {
    static const bool enabled = [] {
        const char * value = getenv("GGML_SJKVARN_TRELLIS_EXPAND");
        return value == nullptr || atoi(value) != 0;
    }();
    const int bits_pair = ggml_get_op_params_i32(dst, 5);
    return enabled && ggml_get_op_params_i32(dst, 7) == GGML_TYPE_I16 &&
        (bits_pair == ((3 << 8) | 3) || bits_pair == ((3 << 8) | 2) || bits_pair == ((2 << 8) | 2));
}

void ggml_cuda_sj_kvarn_trellis_expand_body(int bits_pair, const char * body, const int32_t * desc,
        size_t k_head_stride, size_t v_head_stride, half2 * K_out, half2 * V_out, int n_out, int p_begin, int heads,
        int head_first, cudaStream_t stream); // fattn-sjkvarn-lowbits.cu
void ggml_cuda_sj_kvarn_prefill_partial(ggml_backend_cuda_context & ctx, ggml_tensor * dst, float * parts, float2 * meta); // fattn.cu
void ggml_cuda_sj_kvarn_prefill_accumulate(const float * parts, const float2 * meta, float * acc, float2 * acc_meta,
        int nrows, bool initialize, cudaStream_t stream); // fattn.cu
void ggml_cuda_sj_kvarn_prefill_normalize(const float * acc, const float2 * acc_meta, float * dst, int nrows,
        cudaStream_t stream); // fattn.cu

// Few tokens on a 4/4 cache of plain 256-wide heads (a short message behind a long chat). Below 128 the tile kernel decodes every record again for each
// group of 8 rows, from 128 on int8 keys are made for a kernel that is built for prompts. With this the records are expanded once as for a prompt and the
// F16 kernel for a few tokens (amp-fa.cuh) reads them. GGML_CUDA_AMP_SJP_FEW: from this many tokens on, default 22, 0 (or LLAMA_DEFAULTS=legacy) = off; GGML_CUDA_AMP_SJP_FEW_MAX: to this many, default 511
static bool fattn_sj_prefill_few(const int device, const ggml_tensor * dst, const bool plain) {
    struct range { int from, to; };
    static const range few = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJP_FEW"), * m = getenv("GGML_CUDA_AMP_SJP_FEW_MAX");
        const int n = e && *e ? atoi(e) : ggml_defaults_legacy() ? 0 : 22;
        return n <= 0 ? range{ 1, 0 } : range{ std::max(n, 9), m && *m ? atoi(m) : 511 };
    }();
    const ggml_tensor * Q = dst->src[0], * K = dst->src[1], * M = dst->src[3];
    for (int i = 7; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false; // picked cells, log-sum-exp: not in that kernel
        }
    }
    return Q->ne[1] >= few.from && Q->ne[1] <= few.to && plain && M != nullptr && M->ne[2] == 1 && M->ne[3] == 1 && (M->type != GGML_TYPE_I32 || ggml_cuda_amp_fa_mask_bits(device)) &&
        !ggml_flash_attn_ext_is_inksj(dst) && !ggml_flash_attn_ext_is_ink_sj_d128(dst) && !ggml_flash_attn_ext_is_ink_sj_d128_kplain(dst) && !ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst) &&
        !ggml_flash_attn_ext_is_sj_kunrot(dst) && ggml_flash_attn_ext_sj_half(dst) < 0 &&
        K->ne[2] >= 1 && Q->ne[2] % K->ne[2] == 0 && ggml_cuda_amp_fa_few_takes(Q->ne[1], Q->ne[2]/K->ne[2], ggml_get_op_params_i32(dst, 6));
}

// One plan decides eligibility and sizes for the executor below and for the allocator
// (ggml_cuda_flash_attn_ext_sj_kvarn_prefill_alloc_size, called from ggml_cuda_flash_attn_ext_get_alloc_size), so they
// cannot disagree. n_kv_max >= n_kv (0 = n_kv) only widens the reservation bound; the executor's grouping depends on
// n_kv alone, exactly as before.
struct fattn_sj_kvarn_prefill_plan {
    bool   ok               = false;
    bool   grouped          = false;
    int    heads_per_group  = 0;
    size_t kv_elements_per_head    = 0;
    size_t output_elements_per_head = 0;
    size_t kv_elements      = 0;     // one group's f16 K elements (V has as many)
    size_t output_bytes     = 0;     // one group's f32 output temporary (grouped only)
    size_t scratch_bytes    = 0;     // 2*kv_elements*2 + output_bytes (chunked: K/V chunk + parts + metas)
    // [TRPF] chunked (trellis only): all KV heads, KV positions in chunks of chunk_kv, queries in launches of work_q;
    // each launch writes unnormalized partials that are folded into dst (numerator) + acc_meta (max, sum).
    bool   chunked          = false;
    int    chunk_kv         = 0;
    int    work_q           = 0;
    size_t parts_bytes      = 0;     // work_q*n_head*256 floats
    size_t meta_bytes       = 0;     // work_q*n_head float2
    int    part_segs        = 0;     // chunks by the kernel with F32 sums (GGML_CUDA_AMP_SJP_CHUNK): room for so many sets of these two, 0 = generic kernel, one set
    // [I8SJ] unless GGML_CUDA_FA_I8QK=0, the group's attention runs the int8-QK kernel (fattn-i8qk.cu) on the expanded f16 K/V
    // (not chunked plans: the int8 kernel writes no partials). Its int8 K takes n_kv*256 bytes per KV head of the group
    // behind the output temporary; the head grouping counts those bytes, so the scratch stays within the same budget.
    bool   i8qk             = false;
    size_t i8qk_offset      = 0;     // bytes from the scratch start to the int8 K
    size_t part_offset      = 0;     // rest of the budget behind it, room for partial sums of rows split by keys
    size_t part_bytes       = 0;
    size_t master_offset    = 0;
    size_t master_bytes     = 0;
    // INKKV v2: an LSE node (src[9], Inkling far part) runs the f16 MMA (stream-k: the uniform fixup writes the LSE), never
    // the int8-QK kernel, the chunked fold or the strip master; grouped plans stage each group's LSE behind its output
    size_t lse_offset       = 0;
    size_t reserve          = 0;     // 4/4: the most scratch any n_kv up to this one can ask for
};

// The generic kernel adds up a chunk of the cache in F16. With this the prompt kernel with F32 sums (amp-fa.cuh) takes the chunks. GGML_CUDA_AMP_SJP_CHUNK: 1 (default) =
// 4/4 records, 2 = the other bodies as well (trellis, not measured), 0 (or LLAMA_DEFAULTS=legacy) = off
static bool fattn_sj_prefill_chunk_f32(const int device, const ggml_tensor * dst) {
    static const int which = [] {
        const char * e = getenv("GGML_CUDA_AMP_SJP_CHUNK");
        return e && *e ? atoi(e) : ggml_defaults_legacy() ? 0 : 1;
    }();
    const ggml_tensor * M = dst->src[3];
    const bool records44 = ggml_get_op_params_i32(dst, 5) == ((4 << 8) | 4) && ggml_get_op_params_i32(dst, 7) == GGML_TYPE_F32;
    if (which < (records44 ? 1 : 2) || M == nullptr || dst->src[4] != nullptr || (M->type != GGML_TYPE_F16 && !(M->type == GGML_TYPE_I32 && ggml_cuda_amp_fa_mask_bits(device)))) {
        return false;
    }
    for (int i = 7; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false; // picked cells, log-sum-exp: not in that kernel
        }
    }
    return true;
}

static fattn_sj_kvarn_prefill_plan fattn_sj_kvarn_prefill_make_plan(const int device, const ggml_tensor * dst) {
    fattn_sj_kvarn_prefill_plan p;
    const int cc = ggml_cuda_info().devices[device].cc;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int n_kv = ggml_get_op_params_i32(dst, 6);
    const int bits_pair = ggml_get_op_params_i32(dst, 5);
    const bool trellis = fattn_sj_kvarn_prefill_trellis(dst);
    const size_t budget_cap = trellis ? fattn_sj_kvarn_prefill_trellis_budget() : fattn_sj_kvarn_prefill_budget();
    const bool lse = ggml_flash_attn_ext_get_lse(dst) != nullptr;
    static const bool master_enabled = [] {
        const char * value = getenv("GGML_CUDA_LSA_RESIDENT_STRIP_MASTER");
        return value && value[0] == '1' && !value[1];
    }();
    const bool master = trellis && master_enabled;
    if (lse && master) {
        return p;
    }
    // Canonical scratch is at most 41% of f16 K/V. Leave a third of the cap for it and alignment.
    size_t budget = master ? budget_cap/3*2 : budget_cap;
    const bool few = fattn_sj_prefill_few(device, dst, !trellis && !lse);
    if (budget == 0 || (Q->ne[1] < 128 && !few) || !ampere_mma_available(cc) || (ggml_get_op_params_i32(dst, 7) == GGML_TYPE_I16 && !trellis) ||
            Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 ||
            Q->ne[0] != 256 || K->ne[0] != 256 || V->ne[0] != 256 ||
            (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) ||
            (V->type != GGML_TYPE_F16 && V->type != GGML_TYPE_Q8_0 && V->type != GGML_TYPE_TQ6_0) ||
            K->ne[2] != V->ne[2] || K->ne[2] <= 0 || K->ne[2] > 65535 ||
            dst->src[5] == nullptr || dst->src[6] == nullptr ||
            (bits_pair != ((4 << 8) | 4) && !trellis) || n_kv <= 0 || n_kv % 256 != 0) {
        return p;
    }
    auto finish = [&]() {
        if (master) {
            size_t total;
            if (!sj_kvarn_lowbits::strip_master_prefill_workspace(bits_pair >> 8, bits_pair & 255,
                    p.chunked ? p.chunk_kv : n_kv, p.heads_per_group, p.scratch_bytes, budget_cap,
                    p.master_offset, total)) return fattn_sj_kvarn_prefill_plan{};
            p.master_bytes = total - p.master_offset;
            p.scratch_bytes = total;
        }
        return p;
    };
    // [#139] a fused-rotation node is planned like the unflagged copy that ggml_cuda_flash_attn_ext_sj_kvarn_rot_unfused
    // dispatches, so the allocator reserves the same scratch; the executor below asserts the flag is gone.

    const int gqa = Q->ne[2]/K->ne[2];
    const size_t kv_elements_per_head = size_t(n_kv)*256;
    const size_t kv_bytes_per_head = 2*kv_elements_per_head*sizeof(half);
    const size_t output_elements_per_head = size_t(Q->ne[1])*gqa*256;
    const size_t lse_bytes_per_head = lse ? size_t(Q->ne[1])*gqa*sizeof(float) : 0;
    const size_t output_bytes_per_head = output_elements_per_head*sizeof(float) + lse_bytes_per_head;
    const bool i8qk = !few && (!lse || ggml_cuda_fattn_i8qk_ext_enabled() || ggml_cuda_fattn_i8qk_sj_enabled()) &&
        ggml_cuda_fattn_i8qk_sj_kvarn_wanted(cc, dst);
    const size_t i8qk_bytes_per_head = i8qk ? kv_elements_per_head : 0; // int8 K
    if (!trellis && budget > 0) {
        // the reserve covers every shorter n_kv of the context too: past the limit it stays at the limit
        const size_t one_head = kv_bytes_per_head + output_bytes_per_head + i8qk_bytes_per_head + 256, limit = fattn_sj_kvarn_prefill_solo_cap(device, dst);
        // the query heads of one KV head fill the card poorly: with room for up to 5 sets of partial sums their rows are split by keys
        const size_t parts = i8qk ? 5*size_t(Q->ne[1])*gqa*(256*sizeof(float) + sizeof(float2)) + 128 : 0;
        p.reserve = std::max(budget, std::min(one_head + parts, limit));
        if (one_head <= limit) {
            budget = p.reserve;
        }
    }
    // the trellis chunk decision keeps the f16-only test; the int8 K bytes only regroup the expanded (unchunked) plan
    const bool grouped_f16 = size_t(K->ne[2]) > budget/kv_bytes_per_head;
    const bool grouped = size_t(K->ne[2]) > budget/(kv_bytes_per_head + i8qk_bytes_per_head);
    int heads_per_group = K->ne[2];
    static const bool kv_chunks = [] {
        const char * value = getenv("GGML_SJKVARN_PREFILL_KV_CHUNKS");
        return value == nullptr || atoi(value) != 0;
    }();
    // [TRPF] test hook: GGML_SJKVARN_PREFILL_CHUNK_KV=<multiple of 256> forces the chunked plan with at most that many
    // KV positions per chunk, so the op tests (small KV) exercise the partial + fold path.
    static const int force_chunk_kv = [] {
        const char * value = getenv("GGML_SJKVARN_PREFILL_CHUNK_KV");
        const int v = value ? atoi(value) : 0;
        return v >= 256 && v % 256 == 0 ? v : 0;
    }();
    // partial launch uses ncols2 = 8 (early_v = false); padded GQA heads read sinks past dst->src[4]. A GQA ratio that is a
    // multiple of 8 (16, 24, 32) splits into whole 8-head tiles of one KV head: no padded head, sinks stay in range.
    const bool chunk_ok = !lse && kv_chunks && dst->src[3] != nullptr && dst->src[3]->ne[2] == 1 && dst->src[3]->ne[3] == 1 &&
            Q->ne[2] % K->ne[2] == 0 && (gqa <= 8 || gqa % 8 == 0 || (trellis && gqa == 12 && ggml_cuda_sj_kvarn_gqa12_enabled())) &&
            (dst->src[4] == nullptr || gqa % 8 == 0) && ggml_is_contiguous(dst);
    // [TRPF] KV chunks: K/V chunk (all heads) + one launch's partials + metas + the running (max, sum) per row
    auto make_chunked = [&]() {
        const size_t n_head = Q->ne[2];
        const size_t acc_meta_bytes = size_t(Q->ne[1])*n_head*sizeof(float2);
        const size_t per_query = n_head*(256*sizeof(float) + sizeof(float2));
        int64_t work_q = Q->ne[1];
        while (work_q > 64 && acc_meta_bytes + work_q*per_query > budget/2) {
            work_q = GGML_PAD(work_q/2, 64);
        }
        // F32 sums: one head and 128 tokens a block, split by keys where that fills the card better and a quarter of the budget holds the sums
        const bool f32 = fattn_sj_prefill_chunk_f32(device, dst);
        const int  segs = f32 ? ggml_cuda_amp_fa_segs((work_q + 127)/128*int64_t(n_head), std::max(1, ggml_cuda_info().devices[device].nsm), 1 << 20,
                int64_t(work_q*per_query), int64_t(budget/4)) : 1;
        const size_t fixed = acc_meta_bytes + segs*size_t(work_q)*per_query;
        const size_t kv_bytes_per_token = size_t(K->ne[2])*2*256*sizeof(half);
        int64_t chunk_kv = fixed < budget ? int64_t((budget - fixed)/kv_bytes_per_token/256*256) : 0;
        if (force_chunk_kv > 0) {
            chunk_kv = std::min<int64_t>(std::max<int64_t>(chunk_kv, 256), force_chunk_kv);
        }
        if (chunk_kv >= 256) {
            p.ok = true;
            p.chunked = true;
            p.chunk_kv = int(std::min<int64_t>(chunk_kv, n_kv));
            p.work_q = int(work_q);
            p.part_segs = f32 ? segs : 0;
            p.parts_bytes = segs*size_t(work_q)*n_head*256*sizeof(float);
            p.meta_bytes = segs*size_t(work_q)*n_head*sizeof(float2);
            p.heads_per_group = K->ne[2];
            p.kv_elements_per_head = size_t(p.chunk_kv)*256;
            p.kv_elements = p.kv_elements_per_head*K->ne[2];
            p.output_elements_per_head = output_elements_per_head;
            p.scratch_bytes = GGML_PAD(2*p.kv_elements*sizeof(half), 128) + GGML_PAD(p.parts_bytes, 128) +
                GGML_PAD(p.meta_bytes, 128) + acc_meta_bytes;
        }
        return p.ok;
    };
    if ((grouped_f16 || force_chunk_kv > 0) && trellis && chunk_ok && make_chunked()) {
        return finish();
    }
    if (grouped) {
        static const bool head_groups = [] {
            const char * value = getenv("GGML_SJKVARN_PREFILL_HEAD_GROUPS");
            return value == nullptr || atoi(value) != 0;
        }();
        // Each group includes complete GQA groups. Head-specific masks need a separate slicing policy.
        if (!head_groups || dst->src[3] == nullptr || dst->src[3]->ne[2] != 1) {
            return p;
        }
        heads_per_group = std::min(size_t(K->ne[2]), budget/(kv_bytes_per_head + output_bytes_per_head + i8qk_bytes_per_head));
        if (heads_per_group == 0) {
            // 4/4: one KV head's f16 K/V (+ int8 K + output) no longer fits the budget (Qwen3.8 27B at -ub 512: n_kv
            // above ~207K). Without a plan the node fell back to the per-tile kernel, ~30x slower; run KV chunks instead.
            if (!trellis && chunk_ok && make_chunked()) {
                return finish();
            }
            return p;
        }
    }

    // Include the output temporary in the byte cap. Other FA workspace remains owned by its launcher.
    p.ok = true;
    p.grouped = grouped;
    p.heads_per_group = heads_per_group;
    p.kv_elements_per_head = kv_elements_per_head;
    p.output_elements_per_head = output_elements_per_head;
    p.kv_elements = kv_elements_per_head*heads_per_group;
    p.output_bytes = grouped ? (output_bytes_per_head - lse_bytes_per_head)*heads_per_group : 0;
    p.scratch_bytes = 2*p.kv_elements*sizeof(half) + p.output_bytes;
    if (grouped && lse) {
        p.lse_offset = GGML_PAD(p.scratch_bytes, 128);
        p.scratch_bytes = p.lse_offset + lse_bytes_per_head*heads_per_group;
    }
    if (i8qk) {
        p.i8qk = true;
        p.i8qk_offset = GGML_PAD(p.scratch_bytes, 128);
        p.scratch_bytes = p.i8qk_offset + i8qk_bytes_per_head*heads_per_group;
        p.part_offset = GGML_PAD(p.scratch_bytes, 128);
        if (grouped && !master && p.part_offset < budget) {
            p.part_bytes = budget - p.part_offset; // a grouped node has the whole budget reserved (prefill_alloc_size)
        }
    }
    return finish();
}

// Bytes to reserve behind dst in the compute buffer for the expand scratch: dst padded to 128, then an upper bound on
// the scratch of every n_kv' <= this graph's n_kv (the allocator sizes each graph with its own dst). Ungrouped
// scratch is n_head_kv * f16 K+V bytes <= budget; grouped scratch is heads_per_group * (f16 K+V + output) <= budget,
// where the budget of a 4/4 node goes up to the solo cap when one head needs it (reserve).
// Returns 0 when the prefill expand does not apply. Before 2026-09-27 this scratch came from the CUDA VMM pool,
// which never shrinks, so it stayed resident beside the compute buffer.
size_t ggml_cuda_flash_attn_ext_sj_kvarn_prefill_alloc_size(const int device, const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    if (Q->ne[1] < 128 && ggml_flash_attn_ext_is_ink_sj_d128_basis128(dst) && dst->src[1]->ne[2] > 0 && ggml_cuda_amp_sjp_prompt(Q->ne[1], Q->ne[2]/(2*dst->src[1]->ne[2]))) {
        ggml_tensor q = *Q, d = *dst; // inksjd128.cu expands the records for such a batch as for a prompt
        q.ne[1]  = d.ne[2] = 128;
        d.src[0] = &q;
        const size_t n = ggml_cuda_flash_attn_ext_sj_kvarn_prefill_alloc_size(device, &d);
        return n > 0 ? n - GGML_PAD(ggml_nbytes(&d), 128) + GGML_PAD(ggml_nbytes(dst), 128) : 0;
    }
    const fattn_sj_kvarn_prefill_plan p = fattn_sj_kvarn_prefill_make_plan(device, dst);
    if (!p.ok) {
        return 0;
    }
    const size_t n_head_kv = dst->src[1]->ne[2];
    const size_t budget = fattn_sj_kvarn_prefill_trellis(dst) ? fattn_sj_kvarn_prefill_trellis_budget() : std::max(p.reserve, fattn_sj_kvarn_prefill_budget());
    const size_t bound = std::max(p.scratch_bytes,
        std::min(budget, n_head_kv*(2*sizeof(half) + (p.i8qk ? 1 : 0))*size_t(ggml_get_op_params_i32(dst, 6))*256));
    return GGML_PAD(ggml_nbytes(dst), 128) + bound;
}

// [TRPF] host predicate for the low-bit dispatch: true when the executor below will take this node (a fused-rotation
// node is planned like its unflagged copy, so the caller can route it through the separate rotation passes first).
bool ggml_cuda_flash_attn_ext_sj_kvarn_prefill_applies(const int device, const ggml_tensor * dst) {
    return fattn_sj_kvarn_prefill_make_plan(device, dst).ok;
}

// K and V are plain F16 here: without the slots that describe the packed cache this is an ordinary attention node
static bool fattn_sj_prefill_amp_fa(ggml_backend_cuda_context & ctx, ggml_tensor out) {
    for (int i = 4; i < GGML_MAX_OP_PARAMS/(int) sizeof(int32_t); ++i) {
        ggml_set_op_params_i32(&out, i, 0);
    }
    return ggml_cuda_amp_fa_try(ctx, &out);
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int n_kv = ggml_get_op_params_i32(dst, 6);
    const fattn_sj_kvarn_prefill_plan plan = fattn_sj_kvarn_prefill_make_plan(ctx.device, dst);
    const auto * master = ggml_cuda_qsa_clock_strip_master_map(ctx, dst->src[5]);
    const bool counted = Q->ne[0] == 256 && Q->ne[1] >= 9 && Q->ne[1] < 1024;
    if (counted) {
        ggml_cuda_amp_count(!plan.ok ? GGML_CUDA_AMP_ROUTE_SJ_FEW_TILES : plan.i8qk ? GGML_CUDA_AMP_ROUTE_SJ_FEW_INT8 : GGML_CUDA_AMP_ROUTE_SJ_FEW_F16);
    }
    if (!plan.ok) {
        GGML_ASSERT(sj_kvarn_lowbits::strip_master_prefill_fallback_safe(master != nullptr, Q->ne[1]));
        return false;
    }
    if (master) {
        GGML_ASSERT(plan.master_bytes && master->strip_master_bits == uint32_t(ggml_get_op_params_i32(dst, 5)));
        // The main dispatch already prepares the page map. Repeat only its prefill join/reset for direct callers.
        ggml_cuda_lsa_page_prepare(ctx, dst);
    }
    const bool trellis = fattn_sj_kvarn_prefill_trellis(dst);
    ggml_tensor * lse = ggml_flash_attn_ext_get_lse(dst);
    GGML_ASSERT(!lse || (!plan.chunked && (!plan.i8qk || ggml_cuda_fattn_i8qk_ext_enabled() || ggml_cuda_fattn_i8qk_sj_enabled()) && !master));
    GGML_ASSERT(!ggml_cuda_fattn_sj_kvarn_rot(dst)); // [#139] no in-kernel rotation: fattn.cu runs it in separate passes
    const int gqa = Q->ne[2]/K->ne[2];
    const bool grouped = plan.grouped;
    const int heads_per_group = plan.heads_per_group;
    const size_t kv_elements_per_head = plan.kv_elements_per_head;
    const size_t output_elements_per_head = plan.output_elements_per_head;
    const size_t kv_elements = plan.kv_elements;

    // Scratch: the region ggml_cuda_flash_attn_ext_sj_kvarn_prefill_alloc_size reserved behind dst in the compute buffer,
    // or the pool when dst was not allocated through the buffer type (a view, no buffer) or the region is short.
    const size_t offset = GGML_PAD(ggml_nbytes(dst), 128);
    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr && (uintptr_t) dst->data % 128 == 0 &&
        offset + plan.scratch_bytes <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    ggml_cuda_pool_alloc<half> scratch_pool(ctx.pool());
    half * scratch_ptr = reserved ? (half *) ((char *) dst->data + offset) :
        scratch_pool.alloc((plan.scratch_bytes + sizeof(half) - 1)/sizeof(half));

    auto expand_body = [&](half2 * k, half2 * v, size_t elements, int rows, int first, int heads, int head_first) {
        if (master) {
            GGML_ASSERT(ggml_cuda_sj_kvarn_strip_master_expand(ctx, *master, dst->src[6],
                reinterpret_cast<char *>(scratch_ptr) + plan.master_offset, plan.master_bytes,
                k, v, elements*sizeof(half), rows, first, heads, head_first, K->nb[2], V->nb[2]));
        } else {
            ggml_cuda_sj_kvarn_trellis_expand_body(ggml_get_op_params_i32(dst, 5), ggml_cuda_qsa_resident_body(dst->src[5]),
                (const int32_t *) dst->src[6]->data, K->nb[2], V->nb[2], k, v, rows, first, heads, head_first, ctx.stream());
        }
    };

    // the card holds a part of the cache: the sealed cells come from its strips there, as far as it has them
    const ggml_cuda_amp_sj_part part = { dst->src[5], dst->src[6], (int) K->ne[2], n_kv };
    const bool strips = !trellis && !master && ggml_get_op_params_i32(dst, 7) != GGML_TYPE_TURBO4_0 && ggml_cuda_amp_sj_part_fits(ctx, part);

    float * output = grouped ? (float *) (scratch_ptr + 2*kv_elements) : (float *) dst->data;

    if (plan.chunked) {
        // [TRPF] KV chunks: expand positions [c0, c0 + cn) of every KV head, run the f16 MMA kernel in partial mode on
        // them (one launch per work_q queries), fold each launch into dst (unnormalized numerator) and acc_meta
        // (running max, sum), and normalize once at the end. Attention sinks count once: only the first chunk sees them.
        const int heads = K->ne[2];
        const int n_head = Q->ne[2];
        const int chunk_kv = plan.chunk_kv;
        half * K_chunk = scratch_ptr;
        char * tail = (char *) scratch_ptr + GGML_PAD(2*kv_elements*sizeof(half), 128);
        float  * parts    = (float *) tail;
        float2 * meta     = (float2 *) (tail + GGML_PAD(plan.parts_bytes, 128));
        float2 * acc_meta = (float2 *) (tail + GGML_PAD(plan.parts_bytes, 128) + GGML_PAD(plan.meta_bytes, 128));
        float  * acc      = (float *) dst->data;
        const ggml_tensor * mask = dst->src[3];
        bool f32 = plan.part_segs > 0;
        for (int c0 = 0; c0 < n_kv; c0 += chunk_kv) {
            const int cn = std::min(chunk_kv, n_kv - c0);
            const size_t elements = size_t(cn)*256*heads;
            const ggml_cuda_kernel_launch_params launch_params(dim3(cn/16, heads, 1), dim3(32, 8, 1), 16*128*sizeof(half2), ctx.stream());
            ggml_cuda_kernel_launch(fattn_sj_kvarn_expand_prefill, launch_params,
                (const char *) K->data, (const char *) V->data,
                ggml_cuda_qsa_resident_body(dst->src[5]), (const int32_t *) dst->src[6]->data,
                K->nb[1], K->nb[2], V->nb[1], V->nb[2],
                (half2 *) K_chunk, (half2 *) (K_chunk + elements), cn, c0, 0, trellis || strips,
                dst->src[3] && dst->src[3]->ne[2] == 1 && dst->src[3]->ne[3] == 1 ? (const char *) dst->src[3]->data : nullptr,
                dst->src[3] ? dst->src[3]->nb[1] : 0, Q->ne[1], dst->src[3] && dst->src[3]->type == GGML_TYPE_I32);
            CUDA_CHECK(cudaGetLastError());
            if (trellis) {
                expand_body((half2 *) K_chunk, (half2 *) (K_chunk + elements), elements, cn, c0, heads, 0);
            }
            if (strips) {
                ggml_cuda_amp_sj_part_expand(ctx, part, 0, heads, (half2 *) K_chunk, (half2 *) (K_chunk + elements), c0, cn, false);
            }

            ggml_tensor k = *K;
            ggml_tensor v = *V;
            for (ggml_tensor * t : {&k, &v}) {
                t->type = GGML_TYPE_F16;
                t->ne[1] = cn;
                t->ne[2] = heads;
                t->nb[0] = sizeof(half);
                for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                    t->nb[d] = t->nb[d - 1]*t->ne[d - 1];
                }
                t->view_src = nullptr;
                t->view_offs = 0;
            }
            k.data = K_chunk;
            v.data = K_chunk + elements;

            for (int64_t q0 = 0; q0 < Q->ne[1]; ) {
                int64_t qn = std::min<int64_t>(plan.work_q, Q->ne[1] - q0);
                // launch_fattn scans whole 8-row mask tiles (flash_attn_mask_to_KV_max) for qn >= 1024;
                // the graph's mask has exact height Q->ne[1], so split non-multiple-of-8 slices.
                if (qn >= 1024 && qn % 8 != 0) {
                    qn -= qn % 8;
                }
                ggml_tensor q = *Q;
                q.data = (char *) Q->data + q0*Q->nb[1];
                q.ne[1] = qn;
                ggml_tensor m = *mask;
                const bool packed_mask = mask->type == GGML_TYPE_I32;
                GGML_ASSERT(!packed_mask || c0 % 32 == 0);
                m.data = (char *) mask->data + q0*mask->nb[1] + size_t(packed_mask ? c0/32 : c0)*mask->nb[0];
                m.ne[0] = packed_mask ? (cn + 31)/32 : cn;
                m.ne[1] = qn;
                m.view_src = nullptr;
                m.view_offs = 0;
                ggml_tensor out = *dst;
                out.src[0] = &q;
                out.src[1] = &k;
                out.src[2] = &v;
                out.src[3] = &m;
                out.src[4] = c0 == 0 ? dst->src[4] : nullptr;
                out.src[5] = nullptr;
                out.src[6] = nullptr;
                ggml_set_op_params_i32(&out, 5, 0);
                ggml_set_op_params_i32(&out, 6, 0);
                out.ne[2] = qn;
                for (int d = 2; d < GGML_MAX_DIMS; ++d) {
                    out.nb[d] = out.nb[d - 1]*out.ne[d - 1];
                }
                out.data = parts;
                out.buffer = nullptr;
                out.view_src = nullptr;
                out.view_offs = 0;
                const size_t row0 = size_t(q0)*n_head;
                if (f32) {
                    ggml_tensor plain = out; // as in fattn_sj_prefill_amp_fa: without the slots of the packed cache
                    for (int i = 4; i < GGML_MAX_OP_PARAMS/(int) sizeof(int32_t); ++i) {
                        ggml_set_op_params_i32(&plain, i, 0);
                    }
                    const ggml_cuda_amp_fa_part part = { parts, meta, plan.part_segs };
                    f32 = ggml_cuda_amp_fa_try(ctx, &plain, nullptr, nullptr, &part);
                    GGML_ASSERT(f32 || (c0 == 0 && q0 == 0)); // what it declines (a switch, a bias) is the same for all launches of a node
                    if (f32) {
                        ggml_cuda_amp_fa_chunk_add(part, acc + row0*256, acc_meta + row0, qn*n_head, c0 == 0, ctx.stream());
                        q0 += qn;
                        continue;
                    }
                }
                ggml_cuda_flash_attn_ext_set_rows_window(q0, c0); // src[8] rows hold node cells for all queries
                if (trellis && gqa == 12 && ggml_cuda_sj_kvarn_gqa12_enabled()) {
                    ggml_cuda_flash_attn_ext_mma_f16_partial_case<256, 256, 16, 4>(ctx, &out, parts, meta);
                } else {
                    ggml_cuda_sj_kvarn_prefill_partial(ctx, &out, parts, meta);
                }
                ggml_cuda_flash_attn_ext_set_rows_window(0, 0);
                ggml_cuda_sj_kvarn_prefill_accumulate(parts, meta, acc + row0*256, acc_meta + row0,
                    int(qn*n_head), c0 == 0, ctx.stream());
                q0 += qn;
            }
        }
        ggml_cuda_sj_kvarn_prefill_normalize(acc, acc_meta, acc, int(Q->ne[1]*n_head), ctx.stream());
        static std::atomic_flag logged[2] = { ATOMIC_FLAG_INIT, ATOMIC_FLAG_INIT };
        if (!logged[f32].test_and_set(std::memory_order_relaxed)) {
            GGML_LOG_WARN("[SJP_CHUNK] prompt attention in chunks of %d of %d cells (%d x %d query heads, %d tokens, %d at a time), %s sums, %d pieces; GGML_CUDA_AMP_SJP_CHUNK\n",
                    chunk_kv, n_kv, heads, gqa, (int) Q->ne[1], plan.work_q, f32 ? "F32" : "F16", std::max(1, plan.part_segs));
        }
        return true;
    }

    for (int head_first = 0; head_first < K->ne[2]; head_first += heads_per_group) {
        const int heads = std::min(heads_per_group, int(K->ne[2]) - head_first);
        const size_t elements = kv_elements_per_head*heads;
        const dim3 blocks(n_kv/16, heads, 1);
        const dim3 threads(32, 8, 1);
        const ggml_cuda_kernel_launch_params launch_params(blocks, threads, 16*128*sizeof(half2), ctx.stream());
        ggml_cuda_kernel_launch(fattn_sj_kvarn_expand_prefill, launch_params,
            (const char *) K->data, (const char *) V->data,
            ggml_cuda_qsa_resident_body(dst->src[5]), (const int32_t *) dst->src[6]->data,
            K->nb[1], K->nb[2], V->nb[1], V->nb[2],
            (half2 *) scratch_ptr, (half2 *) (scratch_ptr + elements), n_kv, 0, head_first, trellis || strips,
            // Int8 K smoothing averages every expanded row, including masked ones.
            // Match the full-body path: zeroing resident-only masked tiles changes
            // that mean and therefore the quantization of visible keys.
            !plan.i8qk && dst->src[3] && dst->src[3]->ne[2] == 1 && dst->src[3]->ne[3] == 1 ? (const char *) dst->src[3]->data : nullptr,
            dst->src[3] ? dst->src[3]->nb[1] : 0, Q->ne[1], dst->src[3] && dst->src[3]->type == GGML_TYPE_I32);
        CUDA_CHECK(cudaGetLastError());
        if (trellis) {
            expand_body((half2 *) scratch_ptr, (half2 *) (scratch_ptr + elements), elements, n_kv, 0, heads, head_first);
        }
        if (strips) {
            ggml_cuda_amp_sj_part_expand(ctx, part, head_first, heads, (half2 *) scratch_ptr, (half2 *) (scratch_ptr + elements), 0, n_kv, false);
        }

        ggml_tensor q = *Q;
        q.ne[2] = heads*gqa;
        q.data = (char *) Q->data + (size_t) head_first*gqa*Q->nb[2];
        ggml_tensor k = *K;
        ggml_tensor v = *V;
        for (ggml_tensor * t : {&k, &v}) {
            t->type = GGML_TYPE_F16;
            t->ne[1] = n_kv;
            t->ne[2] = heads;
            t->nb[0] = sizeof(half);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                t->nb[d] = t->nb[d - 1]*t->ne[d - 1];
            }
            t->view_src = nullptr;
            t->view_offs = 0;
        }
        k.data = scratch_ptr;
        v.data = scratch_ptr + elements;
        ggml_tensor out = *dst;
        out.src[0] = &q;
        out.src[1] = &k;
        out.src[2] = &v;
        out.src[5] = nullptr;
        out.src[6] = nullptr;
        ggml_set_op_params_i32(&out, 5, 0);
        ggml_set_op_params_i32(&out, 6, 0);
        ggml_tensor sinks;
        ggml_tensor lse_group;
        if (grouped && lse) {
            lse_group = *lse;
            lse_group.ne[0] = q.ne[2];
            // the group scratch is packed [heads*gqa, T, S]; fattn_sj_kvarn_scatter_lse reads it packed, and i8qk takes its row stride from nb[1]
            // (only the i8qk route, GGML_CUDA_FA_I8QK_EXT=1, reads these strides; the MMA routes keep the cand base strides)
            if (plan.i8qk) {
                lse_group.nb[0] = sizeof(float);
                for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                    lse_group.nb[d] = lse_group.nb[d - 1]*lse_group.ne[d - 1];
                }
            }
            lse_group.data = (char *) scratch_ptr + plan.lse_offset;
            lse_group.buffer = nullptr;
            lse_group.view_src = nullptr;
            lse_group.view_offs = 0;
            out.src[9] = &lse_group;
        }
        if (grouped) {
            out.ne[1] = q.ne[2];
            out.nb[0] = sizeof(float);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                out.nb[d] = out.nb[d - 1]*out.ne[d - 1];
            }
            out.data = output;
            out.buffer = nullptr;
            out.view_src = nullptr;
            out.view_offs = 0;
            if (dst->src[4] != nullptr) {
                sinks = *dst->src[4];
                sinks.ne[0] = q.ne[2];
                sinks.data = (char *) sinks.data + (size_t) head_first*gqa*sinks.nb[0];
                out.src[4] = &sinks;
            }
        }

        // [HQ4] the GQA-packing probe of the generic D256 route (GGML_CUDA_FA_PREFILL_NCOLS2, fattn-prefill-policy.h)
        // also picks this expand-once route's tile: 2 = 32 queries x 2 heads, exact for GQA 6 (no padded heads);
        // 1 = 64 queries x 1 head. Unset (or 8, or an arm that does not divide the GQA ratio) = the rule below.
        const int hq4 = ggml_cuda_fa_prefill_ncols2_pick(ggml_cuda_fa_prefill_ncols2_env(), ggml_cuda_info().devices[ctx.device].cc,
            256, 256, Q->ne[1], gqa, Q->ne[3] == 1, true);
        if (plan.i8qk && ggml_cuda_fattn_i8qk_applies_f16kv(ggml_cuda_info().devices[ctx.device].cc, &out)) {
            // [I8SJ] int8 Q.K on the expanded f16 K (v1 K prep: mean smoothing + per-token scale), f16 V read in place
            const bool part = reserved && plan.part_bytes > 0 && offset + plan.part_offset + plan.part_bytes <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
            ggml_cuda_flash_attn_ext_i8qk(ctx, &out, 0, heads, (char *) scratch_ptr + plan.i8qk_offset, (half *) v.data,
                part ? (char *) scratch_ptr + plan.part_offset : nullptr, part ? plan.part_bytes : 0);
        } else if (fattn_sj_prefill_few(ctx.device, dst, !trellis && !lse) && fattn_sj_prefill_amp_fa(ctx, out)) {
            ggml_cuda_amp_count(GGML_CUDA_AMP_ROUTE_SJ_FEW_FA); // also in the plain F16 count
            static std::atomic_flag logged = ATOMIC_FLAG_INIT;
            if (!logged.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_WARN("[AMP_SJP_FEW] a few tokens on an SJ-KVaRN cache of 256-wide heads: records expanded once (%d x %d query heads, %d tokens, %d cells, %d KV heads at a time); "
                        "GGML_CUDA_AMP_SJP_FEW=0 turns it off\n", (int) K->ne[2], gqa, (int) Q->ne[1], n_kv, heads_per_group);
            }
        } else if (gqa > 8 && gqa <= 16 && ggml_cuda_fa_sparse_g16() != 0 && out.src[0]->ne[1] >= ggml_cuda_fa_sparse_g16_minq() &&
                ggml_cuda_info().devices[ctx.device].cc >= GGML_CUDA_CC_AMPERE &&
                ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(ggml_cuda_info().devices[ctx.device].cc, &out, ggml_cuda_fa_sparse_g16(), 16)) {
            // [G16] all heads of 4 (or 2) queries share one sparse tile, K/V gathered once per KV head
            ggml_cuda_fa_sparse_g16_note("sjkvarn_prefill", ggml_cuda_fa_sparse_g16());
            if (ggml_cuda_fa_sparse_g16() == 4) {
                ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 4, 16>(ctx, &out);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 2, 16>(ctx, &out);
            }
        } else if (hq4 == 2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 32, 2>(ctx, &out);
        } else if (hq4 == 1) {
            ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 64, 1>(ctx, &out);
        } else if (fattn_sj_prefill_amp_fa(ctx, out)) { // F32 sums, two groups of warps per block (amp-fa.cuh)
        } else if (trellis && gqa == 12 && ggml_cuda_sj_kvarn_gqa12_enabled()) {
            ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 16, 4>(ctx, &out);
        } else if (gqa > 4) {
            ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 8, 8>(ctx, &out);
        } else if (gqa > 2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 16, 4>(ctx, &out);
        } else if (gqa > 1) {
            ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 32, 2>(ctx, &out);
        } else {
            ggml_cuda_flash_attn_ext_mma_f16_case<256, 256, 64, 1>(ctx, &out);
        }
        if (grouped) {
            const size_t output_elements = output_elements_per_head*heads;
            const ggml_cuda_kernel_launch_params copy_params(dim3((output_elements + 255)/256), dim3(256), 0, ctx.stream());
            ggml_cuda_kernel_launch(fattn_sj_kvarn_scatter_prefill, copy_params,
                output, (char *) dst->data, output_elements, heads*gqa, head_first*gqa,
                dst->nb[0], dst->nb[1], dst->nb[2]);
            CUDA_CHECK(cudaGetLastError());
            if (lse) {
                const int n_rows = int(Q->ne[1])*heads*gqa;
                const ggml_cuda_kernel_launch_params lse_params(dim3((n_rows + 255)/256), dim3(256), 0, ctx.stream());
                ggml_cuda_kernel_launch(fattn_sj_kvarn_scatter_lse, lse_params,
                    (const float *) ((const char *) scratch_ptr + plan.lse_offset), (float *) lse->data, n_rows, heads*gqa,
                    head_first*gqa, int(Q->ne[2]));
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    return true;
}

// INKKV (ggml-inksj.h): pair-packed Inkling prefill at the real head width. The packed path above runs the f16 MMA at
// D 256 over 4 packed KV heads (GQA 6), half of every Q.K and P.V lane pair being the zero half or the unused other KV
// head: twice the work of the F16-cache path (D 128, 8 KV heads, GQA 3). Here the expanded rows are un-rotated in
// place (the plain H/16 is its own inverse), each packed head's two KV heads are read as D 128 heads (head stride 256
// bytes inside the 512-byte row), the real half of each q head is gathered, and the D 128 MMA runs per packed head.
// The output's real halves are written, the other halves zeroed; the LSE rows are the same rows.

static __global__ void k_inksj_unrot_rows_f16(half * __restrict__ x, const int64_t nrows) {
    const int64_t r = (int64_t) blockIdx.x*blockDim.y + threadIdx.y;
    if (r >= nrows) {
        return; // a row is a whole warp
    }
    const int lane = threadIdx.x;
    half * row = x + r*256 + 8*lane;
    const uint4 raw = *reinterpret_cast<const uint4 *>(row);
    const half2 * h2 = reinterpret_cast<const half2 *>(&raw);
    float v[8];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        v[2*j + 0] = f.x;
        v[2*j + 1] = f.y;
    }
    sj_kvarn_rot256_row8(v, lane);
    uint4 out;
    half2 * o2 = reinterpret_cast<half2 *>(&out);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        o2[j] = __floats2half2_rn(v[2*j + 0], v[2*j + 1]);
    }
    *reinterpret_cast<uint4 *>(row) = out;
}

// Q [256, T, n_head] (any strides, f32, un-rotated) -> qg [128, T, n_head] contiguous: the real half of every head
static __global__ void k_inksj_gather_q(const char * __restrict__ q, float * __restrict__ qg, const int T, const int n_head,
        const int r, const size_t nb1, const size_t nb2) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) 128*T*n_head) {
        return;
    }
    const int d = i % 128;
    const int t = (i/128) % T;
    const int h = i/((int64_t) 128*T);
    const int half_ = h % r >= r/2 ? 1 : 0;
    qg[i] = *(const float *) (q + t*nb1 + h*nb2 + (128*half_ + d)*sizeof(float));
}

// one packed head's D 128 output [128, r, T] -> dst rows (t, head_first + c) [256]: real half, zero other half
static __global__ void k_inksj_scatter_out(const float * __restrict__ src, char * __restrict__ dst, const int T, const int r,
        const int head_first, const size_t nb0, const size_t nb1, const size_t nb2) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= (int64_t) 256*r*T) {
        return;
    }
    const int d = i % 256;
    const int c = (i/256) % r;
    const int t = i/(256*r);
    const int half_ = c >= r/2 ? 1 : 0;
    const float v = d/128 == half_ ? src[((int64_t) t*r + c)*128 + d % 128] : 0.0f;
    *(float *) (dst + t*nb2 + (size_t) (head_first + c)*nb1 + d*nb0) = v;
}

static bool fattn_sj_kvarn_inksj_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("GGML_INKSJ_PREFILL");
        return value == nullptr || atoi(value) != 0;
    }();
    return enabled;
}

bool ggml_cuda_flash_attn_ext_sj_kvarn_inksj_prefill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!ggml_flash_attn_ext_is_inksj(dst) || !fattn_sj_kvarn_inksj_enabled() || !ggml_cuda_fattn_sj_kvarn_rot(dst) ||
            ggml_flash_attn_ext_is_mask_arbitrary(dst)) {
        return false; // an unflagged node holds rotated Q: the halves are mixed; arbitrary masks decline INKKV prefill
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const fattn_sj_kvarn_prefill_plan plan = fattn_sj_kvarn_prefill_make_plan(ctx.device, dst);
    if (!plan.ok || plan.chunked || plan.master_bytes || fattn_sj_kvarn_prefill_trellis(dst) ||
            ggml_get_op_params_i32(dst, 7) != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || Q->nb[0] != sizeof(float) ||
            mask == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[3] != 1 || (mask->ne[2] != 1 && mask->ne[2] != Q->ne[2]) ||
            dst->type != GGML_TYPE_F32 || ggml_cuda_qsa_clock_strip_master_map(ctx, dst->src[5]) != nullptr ||
            dst->src[7] != nullptr || dst->src[8] != nullptr || ggml_flash_attn_ext_get_lsa_block(dst) > 0 ||
            ggml_flash_attn_ext_get_lsa_vk(dst) || mask->ne[1] < Q->ne[1] || mask->nb[1] % 16 != 0 ||
            (uintptr_t) mask->data % 16 != 0 || ggml_get_op_params_f32(dst, 1) != 0.0f ||
            (dst->src[4] != nullptr && (dst->src[4]->type != GGML_TYPE_F32 || dst->src[4]->nb[0] != sizeof(float)))) {
        return false; // LSA block lists / virtual keys / QSA rows: the packed path owns their semantics
    }
    const int n_kv   = ggml_get_op_params_i32(dst, 6);
    const int T      = Q->ne[1];
    const int n_head = Q->ne[2];
    const int r      = n_head/K->ne[2]; // packed GQA ratio (even): r/2 q heads per 128-wide KV head
    ggml_tensor * lse = ggml_flash_attn_ext_get_lse(dst);
    ggml_cuda_qsa_clock_prepare(ctx, dst);

    const size_t offset = GGML_PAD(ggml_nbytes(dst), 128);
    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr && (uintptr_t) dst->data % 128 == 0 &&
        offset + plan.scratch_bytes <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    ggml_cuda_pool_alloc<half> scratch_pool(ctx.pool());
    half * scratch_ptr = reserved ? (half *) ((char *) dst->data + offset) :
        scratch_pool.alloc((plan.scratch_bytes + sizeof(half) - 1)/sizeof(half));
    ggml_cuda_pool_alloc<float> qg(ctx.pool(), (size_t) 128*T*n_head);
    ggml_cuda_pool_alloc<float> og(ctx.pool(), (size_t) 128*T*r);
    ggml_cuda_pool_alloc<float> lg(ctx.pool(), lse ? (size_t) T*r : 1);
    cudaStream_t stream = ctx.stream();
    {
        const int64_t n = (int64_t) 128*T*n_head;
        k_inksj_gather_q<<<(n + 255)/256, 256, 0, stream>>>((const char *) Q->data, qg.ptr, T, n_head, r, Q->nb[1], Q->nb[2]);
        CUDA_CHECK(cudaGetLastError());
    }

    for (int head_first = 0; head_first < K->ne[2]; head_first += plan.heads_per_group) {
        const int heads = std::min(plan.heads_per_group, int(K->ne[2]) - head_first);
        const size_t elements = plan.kv_elements_per_head*heads;
        const ggml_cuda_kernel_launch_params launch_params(dim3(n_kv/16, heads, 1), dim3(32, 8, 1), 16*128*sizeof(half2), stream);
        ggml_cuda_kernel_launch(fattn_sj_kvarn_expand_prefill, launch_params,
            (const char *) K->data, (const char *) V->data,
            ggml_cuda_qsa_resident_body(dst->src[5]), (const int32_t *) dst->src[6]->data,
            K->nb[1], K->nb[2], V->nb[1], V->nb[2],
            (half2 *) scratch_ptr, (half2 *) (scratch_ptr + elements), n_kv, 0, head_first, false,
            mask->ne[2] == 1 ? (const char *) mask->data : nullptr, mask->nb[1], T, false);
        CUDA_CHECK(cudaGetLastError());
        {
            // K rows then V rows, contiguous; INKKV candidate A (kunrot): K is already un-rotated, only V rows
            const bool kunrot = ggml_flash_attn_ext_is_sj_kunrot(dst);
            const int64_t nrows = (kunrot ? 1 : 2)*(int64_t) n_kv*heads;
            constexpr int warps = 4;
            k_inksj_unrot_rows_f16<<<(nrows + warps - 1)/warps, dim3(WARP_SIZE, warps, 1), 0, stream>>>(
                    kunrot ? scratch_ptr + elements : scratch_ptr, nrows);
            CUDA_CHECK(cudaGetLastError());
        }

        for (int hl = 0; hl < heads; ++hl) {
            const int ph = head_first + hl;
            ggml_tensor q = *Q;
            q.ne[0] = 128; q.ne[1] = T; q.ne[2] = r; q.ne[3] = 1;
            q.nb[0] = sizeof(float);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                q.nb[d] = q.nb[d - 1]*q.ne[d - 1];
            }
            q.data = qg.ptr + (size_t) ph*r*T*128;
            q.view_src = nullptr; q.view_offs = 0; q.buffer = nullptr;
            ggml_tensor k = *K;
            ggml_tensor v = *V;
            for (ggml_tensor * t : {&k, &v}) {
                t->type = GGML_TYPE_F16;
                t->ne[0] = 128; t->ne[1] = n_kv; t->ne[2] = 2; t->ne[3] = 1;
                t->nb[0] = sizeof(half);
                t->nb[1] = 256*sizeof(half);
                t->nb[2] = 128*sizeof(half);
                t->nb[3] = t->nb[1]*n_kv;
                t->view_src = nullptr; t->view_offs = 0; t->buffer = nullptr;
            }
            k.data = scratch_ptr + (size_t) hl*plan.kv_elements_per_head;
            v.data = scratch_ptr + elements + (size_t) hl*plan.kv_elements_per_head;
            ggml_tensor m = *mask;
            if (mask->ne[2] != 1) {
                m.ne[2] = r;
                m.data = (char *) mask->data + (size_t) ph*r*mask->nb[2];
                m.view_src = nullptr; m.view_offs = 0;
            }
            ggml_tensor sinks;
            ggml_tensor lse_h;
            ggml_tensor out = *dst;
            out.ne[0] = 128; out.ne[1] = r; out.ne[2] = T; out.ne[3] = 1;
            out.nb[0] = sizeof(float);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                out.nb[d] = out.nb[d - 1]*out.ne[d - 1];
            }
            out.data = og.ptr;
            out.buffer = nullptr; out.view_src = nullptr; out.view_offs = 0;
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                out.src[i] = nullptr;
            }
            out.src[0] = &q;
            out.src[1] = &k;
            out.src[2] = &v;
            out.src[3] = &m;
            if (dst->src[4] != nullptr) {
                sinks = *dst->src[4];
                sinks.ne[0] = r;
                sinks.data = (char *) sinks.data + (size_t) ph*r*sinks.nb[0];
                sinks.view_src = nullptr; sinks.view_offs = 0;
                out.src[4] = &sinks;
            }
            if (lse) {
                lse_h = *lse;
                lse_h.ne[0] = r; lse_h.ne[1] = T; lse_h.ne[2] = 1; lse_h.ne[3] = 1;
                lse_h.nb[0] = sizeof(float);
                for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                    lse_h.nb[d] = lse_h.nb[d - 1]*lse_h.ne[d - 1];
                }
                lse_h.data = lg.ptr;
                lse_h.buffer = nullptr; lse_h.view_src = nullptr; lse_h.view_offs = 0;
                out.src[9] = &lse_h;
            }
            for (int i = 4; i < GGML_MAX_OP_PARAMS/(int) sizeof(int32_t); ++i) {
                ggml_set_op_params_i32(&out, i, 0); // n_kv_max, SJ-KVaRN, rotation and marker slots
            }
            // the f16 MMA tile rule of the F16-cache path (ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2, Ampere, T >= 128)
            const int g = r/2;
            // launch_fattn scans the mask rows of whole ncols1 tiles (flash_attn_mask_to_KV_max, T >= 1024) and the
            // graph's mask has exactly T rows: past 1024 rows, run the 64-row multiple first, then the rest (< 64 rows)
            const int T0 = T >= 1024 ? T - T % 64 : T;
            for (int c0 = 0; c0 < T; c0 = c0 == 0 ? T0 : T) {
                const int nr = (c0 == 0 ? T0 : T) - c0;
                ggml_tensor qc = q, mc = m, oc = out, lc;
                qc.ne[1] = nr;
                qc.data  = (char *) q.data + (size_t) c0*q.nb[1];
                mc.ne[1] = nr;
                mc.data  = (char *) m.data + (size_t) c0*m.nb[1];
                mc.view_src = nullptr; mc.view_offs = 0;
                oc.ne[2] = nr;
                oc.nb[3] = oc.nb[2]*nr;
                oc.data  = og.ptr + (size_t) c0*r*128;
                oc.src[0] = &qc;
                oc.src[3] = &mc;
                if (lse) {
                    lc = lse_h;
                    lc.ne[1] = nr;
                    lc.nb[2] = lc.nb[1]*nr;
                    lc.nb[3] = lc.nb[2];
                    lc.data  = lg.ptr + (size_t) c0*r;
                    oc.src[9] = &lc;
                }
                if (ggml_cuda_inkgqa_fa_try(ctx, &oc)) { // [INKGQA] GGML_CUDA_INKGQA_FAR=1: exact GQA-3 tile, no padded head
                    continue;
                }
                // [I8X] opt-in (GGML_CUDA_FA_I8QK_F16=1, or GGML_CUDA_FA_I8QK_SJ=1): int8 Q.K on the chunk's f16 K/V; INKGQA keeps priority
                if ((ggml_cuda_fattn_i8qk_f16_enabled() || ggml_cuda_fattn_i8qk_sj_enabled()) &&
                        ggml_cuda_fattn_i8qk_applies_f16kv(ggml_cuda_info().devices[ctx.device].cc, &oc)) {
                    ggml_cuda_pool_alloc<int8_t> kq_ws(ctx.pool());
                    void * kq_ptr = plan.i8qk ? (void *) ((char *) scratch_ptr + plan.i8qk_offset)
                                              : (void *) kq_ws.alloc((size_t) 2*n_kv*128);
                    ggml_cuda_flash_attn_ext_i8qk(ctx, &oc, 0, 2, kq_ptr, nullptr);
                } else if (mc.ne[2] != 1 || oc.src[4] != nullptr) { // (a padded GQA tile reads sinks past the view)
                    ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 64, 1>(ctx, &oc);
                } else if (g > 4) {
                    ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 8, 8>(ctx, &oc);
                } else if (g > 2) {
                    ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 16, 4>(ctx, &oc);
                } else if (g > 1) {
                    ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 32, 2>(ctx, &oc);
                } else {
                    ggml_cuda_flash_attn_ext_mma_f16_case<128, 128, 64, 1>(ctx, &oc);
                }
            }
            {
                const int64_t n = (int64_t) 256*r*T;
                k_inksj_scatter_out<<<(n + 255)/256, 256, 0, stream>>>(og.ptr, (char *) dst->data, T, r, ph*r,
                        dst->nb[0], dst->nb[1], dst->nb[2]);
                CUDA_CHECK(cudaGetLastError());
            }
            if (lse) {
                const int n_rows = T*r;
                ggml_cuda_kernel_launch(fattn_sj_kvarn_scatter_lse,
                    ggml_cuda_kernel_launch_params(dim3((n_rows + 255)/256), dim3(256), 0, stream),
                    (const float *) lg.ptr, (float *) lse->data, n_rows, r, ph*r, n_head);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }
    return true;
}
