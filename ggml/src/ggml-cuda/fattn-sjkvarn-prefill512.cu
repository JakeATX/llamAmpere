// [SJPF512] SJ-KVaRN 4/4 prefill at D 512 (Gemma 4 global layers), default ON (LLAMA_SJ_PF512=0 = off).
// The D 256 expand-once route (fattn-sjkvarn-prefill.cu) does not take D 512, so those nodes ran mma_sj_kvarn<512, 512>,
// which decodes the 4-bit records again for every query tile. Here each group of KV heads is expanded once per ubatch
// into f16 K/V scratch (same decode: flash_attn_ext_sj_kvarn_load_tile / fattn_sj_kvarn_ring_pair_warp, so the f16 values
// match the fused kernel's tiles), then the node runs as a plain f16 FA node through ggml_cuda_flash_attn_ext (the route
// plain f16/q8_0 D 512 prefill takes). Scope: 4/4 scalar body, no LSE, no trellis/low-bit/TURBO4 body, n_q >= 128.
#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn.cuh"
#include "qsa-resident.cuh"
#include "fattn-sjkvarn-prefill512.cuh"
#include "amp-fa.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>

static constexpr int SJPF512_D = 512;

bool ggml_cuda_sj_pf512_enabled() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_SJ_PF512");
        if (!v || v[0] == '\0') {
            return true;
        }
        return atoi(v) != 0;
    }();
    return on;
}

static size_t sj_pf512_budget() {
    static const size_t budget = [] {
        const char * v = getenv("GGML_SJ_PF512_MIB");
        const long mib = v ? strtol(v, nullptr, 10) : 256;
        return size_t(mib > 0 && mib <= 16384 ? mib : 256) << 20;
    }();
    return budget;
}

struct sj_pf512_plan {
    bool   ok              = false;
    int    heads_per_group = 0;
    size_t kv_elements     = 0; // f16 elements of K (= of V) per group
    size_t out_elements    = 0; // f32 output elements per group (0 = ungrouped, writes dst)
    size_t scratch_bytes   = 0;
};

static sj_pf512_plan sj_pf512_make_plan(const int cc, const ggml_tensor * dst) {
    sj_pf512_plan p;
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const int n_kv = ggml_get_op_params_i32(dst, 6);
    if (!ggml_cuda_sj_pf512_enabled() || !ampere_mma_available(cc) || dst->src[5] == nullptr || dst->src[6] == nullptr ||
            (dst->src[5]->buffer != nullptr && ggml_cuda_qsa_resident_is_buft(ggml_backend_buffer_get_type(dst->src[5]->buffer))) ||
            ggml_flash_attn_ext_get_lse(dst) != nullptr ||
            ggml_get_op_params_i32(dst, 5) != ((4 << 8) | 4) ||
            ggml_get_op_params_i32(dst, 7) == GGML_TYPE_I16 || ggml_get_op_params_i32(dst, 7) == GGML_TYPE_TURBO4_0 ||
            Q->ne[1] < 128 || Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 ||
            Q->ne[0] != SJPF512_D || K->ne[0] != SJPF512_D || V->ne[0] != SJPF512_D ||
            (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_TQ6_0) ||
            (V->type != GGML_TYPE_F16 && V->type != GGML_TYPE_Q8_0 && V->type != GGML_TYPE_TQ6_0) ||
            K->ne[2] != V->ne[2] || K->ne[2] <= 0 || Q->ne[2] % K->ne[2] != 0 ||
            n_kv <= 0 || n_kv % 256 != 0 || !ggml_is_contiguous(dst)) {
        return p;
    }
    // [review r1] only what the plain f16 D 512 MMA route accepts: one mask plane, no ALiBi, GQA >= 2
    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    if (dst->src[3] == nullptr || dst->src[3]->ne[2] != 1 || max_bias != 0.0f || Q->ne[2]/K->ne[2] < 2) {
        return p;
    }
    const int hkv = K->ne[2];
    const int gqa = Q->ne[2]/hkv;
    const size_t kv_per_head  = size_t(n_kv)*SJPF512_D;                 // f16 elements of K per KV head
    const size_t out_per_head = size_t(Q->ne[1])*gqa*SJPF512_D;         // f32 output elements per KV head
    const size_t all_heads    = 2*kv_per_head*sizeof(half)*hkv;
    int hpg = hkv;
    if (all_heads > sj_pf512_budget()) {
        // head groups: complete GQA groups (the mask is head-uniform, checked above); at least one KV head per group
        const size_t per_head = 2*kv_per_head*sizeof(half) + out_per_head*sizeof(float);
        hpg = int(std::max<size_t>(1, std::min<size_t>(hkv, sj_pf512_budget()/per_head)));
    }
    p.ok = true;
    p.heads_per_group = hpg;
    p.kv_elements = kv_per_head*hpg;
    p.out_elements = hpg < hkv ? out_per_head*hpg : 0;
    p.scratch_bytes = 2*p.kv_elements*sizeof(half) + p.out_elements*sizeof(float);
    return p;
}

size_t ggml_cuda_flash_attn_ext_sj_pf512_alloc_size(const int device, const ggml_tensor * dst) {
    const sj_pf512_plan p = sj_pf512_make_plan(ggml_cuda_info().devices[device].cc, dst);
    if (!p.ok) {
        return 0;
    }
    // [review r1] bound every later graph (n_kv' <= n_kv, T' <= T) like the D 256 route: an ungrouped plan there is at most
    // all heads at this n_kv, a grouped one at most max(budget, one head at this n_kv and T) <= this plan when grouped
    const size_t all_heads = 2*size_t(ggml_get_op_params_i32(dst, 6))*SJPF512_D*sizeof(half)*dst->src[1]->ne[2];
    return GGML_PAD(ggml_nbytes(dst), 128) + std::max(p.scratch_bytes, std::min(sj_pf512_budget(), all_heads));
}

// fattn_sj_kvarn_expand_prefill (fattn-sjkvarn-prefill.cu) at D2 = 256 half2 per row: rows [0, n_out) of each head of
// the group <- positions [0, n_out); sink/ring rows from the staging tensors, body rows from the 4/4 records
template <int D2>
static __global__ void sj_pf512_expand(
        const char * K, const char * V, const char * body, const int32_t * desc,
        const size_t k_row_stride, const size_t k_head_stride,
        const size_t v_row_stride, const size_t v_head_stride,
        half2 * K_out, half2 * V_out, const int n_out, const int head_first,
        const char * mask, const size_t mask_pitch, const int mask_queries, const bool mask_packed) {
    constexpr int rows = 16;
    extern __shared__ half2 tile[];
    const int tid = threadIdx.y*32 + threadIdx.x;
    const int p0 = blockIdx.x*rows;
    const int head = head_first + blockIdx.y;
    const fattn_sj_kvarn_ctx kv = fattn_sj_kvarn_make_ctx(body, desc, head, 2*D2, 4, 4, k_head_stride, v_head_stride);
    const size_t out_offset = ((size_t) blockIdx.y*n_out + p0)*D2;

    if (p0 >= kv.S && p0 < kv.B) {
        if ((reinterpret_cast<uintptr_t>(body) & 1) && mask) {
            bool visible = false;
            for (int q0 = 0; q0 < mask_queries; q0 += 16) {
                const int q = q0 + tid/rows;
                const int p = p0 + tid%rows;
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

// group output [D, group q heads, T] (contiguous) -> dst [D, n_head, T] at head offset head_first
static __global__ void sj_pf512_scatter(const float * src, char * dst, const size_t elements, const int query_heads,
        const int head_first, const size_t nb0, const size_t nb1, const size_t nb2) {
    const size_t i = (size_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= elements) {
        return;
    }
    const int channel = i%SJPF512_D;
    const size_t head_row = i/SJPF512_D;
    const int head = head_first + head_row%query_heads;
    const size_t row = head_row/query_heads;
    *(float *) (dst + row*nb2 + (size_t) head*nb1 + (size_t) channel*nb0) = src[i];
}

bool ggml_cuda_flash_attn_ext_sj_pf512(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const sj_pf512_plan plan = sj_pf512_make_plan(ggml_cuda_info().devices[ctx.device].cc, dst);
    if (!plan.ok) {
        return false;
    }
    GGML_ASSERT(!ggml_cuda_fattn_sj_kvarn_rot(dst)); // fattn.cu runs a fused rotation in separate passes before this
    static std::atomic_flag logged = ATOMIC_FLAG_INIT;
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_INFO("SJPF512 engaged: D512 SJ-KVaRN prefill expand-once (%d KV heads per group)\n", plan.heads_per_group);
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    const int n_kv = ggml_get_op_params_i32(dst, 6);
    const int hkv = K->ne[2];
    const int gqa = Q->ne[2]/hkv;
    const bool grouped = plan.out_elements > 0;

    const size_t offset = GGML_PAD(ggml_nbytes(dst), 128);
    const bool reserved = dst->buffer != nullptr && dst->view_src == nullptr && (uintptr_t) dst->data % 128 == 0 &&
        offset + plan.scratch_bytes <= ggml_backend_buffer_get_alloc_size(dst->buffer, dst);
    ggml_cuda_pool_alloc<half> scratch_pool(ctx.pool());
    half * scratch = reserved ? (half *) ((char *) dst->data + offset) :
        scratch_pool.alloc((plan.scratch_bytes + sizeof(half) - 1)/sizeof(half));
    float * output = grouped ? (float *) (scratch + 2*plan.kv_elements) : (float *) dst->data;

    for (int head_first = 0; head_first < hkv; head_first += plan.heads_per_group) {
        const int heads = std::min(plan.heads_per_group, hkv - head_first);
        const size_t elements = size_t(n_kv)*SJPF512_D*heads;
        const ggml_cuda_kernel_launch_params lp(dim3(n_kv/16, heads, 1), dim3(32, 8, 1),
            16*(SJPF512_D/2)*sizeof(half2), ctx.stream());
        ggml_cuda_kernel_launch(sj_pf512_expand<SJPF512_D/2>, lp,
            (const char *) K->data, (const char *) V->data,
            ggml_cuda_qsa_resident_body(dst->src[5]), (const int32_t *) dst->src[6]->data,
            K->nb[1], K->nb[2], V->nb[1], V->nb[2],
            (half2 *) scratch, (half2 *) (scratch + elements), n_kv, head_first,
            mask && mask->ne[2] == 1 && mask->ne[3] == 1 ? (const char *) mask->data : nullptr,
            mask ? mask->nb[1] : 0, int(Q->ne[1]), mask && mask->type == GGML_TYPE_I32);
        CUDA_CHECK(cudaGetLastError());

        ggml_tensor q = *Q;
        q.ne[2] = heads*gqa;
        q.data = (char *) Q->data + (size_t) head_first*gqa*Q->nb[2];
        q.view_src = nullptr;
        q.view_offs = 0;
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
        k.data = scratch;
        v.data = scratch + elements;
        ggml_tensor out = *dst;
        out.src[0] = &q;
        out.src[1] = &k;
        out.src[2] = &v;
        out.src[5] = nullptr;
        out.src[6] = nullptr;
        ggml_set_op_params_i32(&out, 5, 0);
        ggml_set_op_params_i32(&out, 6, 0);
        // no buffer: the plain dispatcher must not take the region behind dst (this scratch) as its own reserve
        out.buffer = nullptr;
        out.view_src = nullptr;
        out.view_offs = 0;
        ggml_tensor sinks;
        if (grouped) {
            out.ne[1] = q.ne[2];
            out.nb[0] = sizeof(float);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                out.nb[d] = out.nb[d - 1]*out.ne[d - 1];
            }
            out.data = output;
            if (dst->src[4] != nullptr) {
                sinks = *dst->src[4];
                sinks.ne[0] = q.ne[2];
                sinks.data = (char *) sinks.data + (size_t) head_first*gqa*sinks.nb[0];
                out.src[4] = &sinks;
            }
        }
        // plain f16 node: amp-fa-wide.cu (it wants no parameter of the packed cache left), else the D 512 f16 MMA route
        ggml_tensor plain = out;
        for (int i = 4; i < GGML_MAX_OP_PARAMS/(int) sizeof(int32_t); ++i) {
            ggml_set_op_params_i32(&plain, i, 0);
        }
        if (!ggml_cuda_amp_fa_wide_takes(SJPF512_D, SJPF512_D) || !ggml_cuda_amp_fa_try(ctx, &plain)) {
            ggml_cuda_flash_attn_ext(ctx, &out);
        }
        if (grouped) {
            const size_t n = size_t(Q->ne[1])*gqa*heads*SJPF512_D;
            ggml_cuda_kernel_launch(sj_pf512_scatter, ggml_cuda_kernel_launch_params(dim3((n + 255)/256), dim3(256), 0, ctx.stream()),
                (const float *) output, (char *) dst->data, n, heads*gqa, head_first*gqa, dst->nb[0], dst->nb[1], dst->nb[2]);
            CUDA_CHECK(cudaGetLastError());
        }
    }
    return true;
}
