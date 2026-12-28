// See amp-attn.cuh; the kernel is in amp-attn-kernel.cuh.
#include "amp-attn-kernel.cuh"
#include "fattn-common.cuh"
#include "fattn-q8-tc.cuh"
#include "ggml-defaults.h"
#include "ggml-fa-mask.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>

// counters of one context: zero between launches, so cleared once. Captured CUDA graphs point at them: kept until the context goes.
static std::mutex g_amp_attn_mutex;
static std::map<const ggml_backend_cuda_context *, uint32_t *> g_amp_attn_count;
static constexpr int AMP_ATTN_MAX_HKV = 256; // <= AMP_ATTN_COUNTERS

uint32_t * ggml_cuda_amp_attn_counters(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(g_amp_attn_mutex);
    uint32_t *& c = g_amp_attn_count[&ctx];
    if (c == nullptr) {
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &c, GGML_CUDA_MAX_STREAMS*AMP_ATTN_COUNTERS*sizeof(uint32_t), ctx.device));
        // on a stream of its own: this must not become a node of a graph that is being captured
        cudaStream_t once;
        CUDA_CHECK(cudaStreamCreate(&once));
        CUDA_CHECK(cudaMemsetAsync(c, 0, GGML_CUDA_MAX_STREAMS*AMP_ATTN_COUNTERS*sizeof(uint32_t), once));
        CUDA_CHECK(cudaStreamSynchronize(once));
        CUDA_CHECK(cudaStreamDestroy(once));
    }
    return c + ctx.curr_stream_no*AMP_ATTN_COUNTERS; // nodes on two streams may overlap in time
}

void ggml_cuda_amp_attn_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_amp_attn_mutex);
    auto it = g_amp_attn_count.find(ctx);
    if (it != g_amp_attn_count.end()) {
        cudaFree(it->second);
        g_amp_attn_count.erase(it);
    }
}

static bool amp_attn_on(const int cc) {
    static const int mode = [] {
        const char * e = getenv("GGML_CUDA_AMP_ATTN");
        return e && e[0] ? (atoi(e) != 0 ? 1 : 0) : (ggml_defaults_legacy() ? 0 : -1);
    }();
    return mode != 0 && ampere_mma_available(cc) && cc >= 800 && cc < 890;
}

// Q8_0 cache: one step ahead of fattn-q8-tc.cu for a single query per head, whose results its launch merges and hands on. GGML_CUDA_FATTN_Q8_TC=0: the
// vector kernels for both
static bool amp_attn_q8_on() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_ATTN_Q8");
        const char * o = getenv("GGML_CUDA_FATTN_Q8_TC");
        return (!e || !*e || atoi(e) != 0) && (!o || !*o || atoi(o) != 0);
    }();
    return on;
}

struct amp_attn_next {
    const ggml_tensor * dst    = nullptr;
    const ggml_tensor * next_x = nullptr;
    ggml_cuda_amp_fmt   fmt    = GGML_CUDA_AMP_FMT_NONE;
};
static thread_local amp_attn_next t_amp_attn_next;

struct amp_attn_prefetch {
    const ggml_tensor * dst = nullptr;
    ggml_cuda_amp_pf    pf  = {};
};
static thread_local amp_attn_prefetch t_amp_attn_prefetch;

void ggml_cuda_amp_attn_prefetch(const ggml_tensor * dst, const ggml_cuda_amp_pf & pf) {
    t_amp_attn_prefetch = { dst, pf };
}

void ggml_cuda_amp_attn_next(const ggml_tensor * dst, const ggml_tensor * next_x, ggml_cuda_amp_fmt fmt) {
    t_amp_attn_next = { dst, next_x, fmt };
}

void ggml_cuda_amp_attn_take(ggml_backend_cuda_context & ctx, const ggml_tensor * dst, char *& act, size_t & act_stride, ggml_cuda_amp_pf & pf) {
    const amp_attn_next     next = t_amp_attn_next;
    const amp_attn_prefetch pre  = t_amp_attn_prefetch;
    t_amp_attn_next     = {};
    t_amp_attn_prefetch = {};
    if (pre.dst == dst) {
        pf = pre.pf;
    }
    const int64_t K = dst->ne[0]*dst->ne[1];
    if (next.dst == dst && next.fmt == GGML_CUDA_AMP_FMT_K64 && next.next_x->data == dst->data && next.next_x->ne[0] == K && ggml_nelements(next.next_x) == ggml_nelements(dst)) {
        act        = ggml_cuda_amp_act_claim(ctx, next.next_x, next.fmt);
        act_stride = ggml_cuda_amp_act_bytes(next.fmt, K);
    }
}

// A block has 8 query rows. KV heads with 9 to 16 query heads count as two that read the same K and V (GGML_CUDA_AMP_ATTN_ROWS=16; default 8: the generic
// kernel for those)
static int amp_attn_kv_shift(const int64_t r) {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_AMP_ATTN_ROWS");
        return e && *e && atoi(e) >= 16 && !ggml_cuda_amp_dec_old();
    }();
    return on && r > 8 && r <= 16 && r % 2 == 0 ? 1 : 0;
}

static int amp_attn_blocks(const int64_t heads) {
    return (int) std::min<int64_t>(std::max<int64_t>((40 + heads/2)/heads, 1), AMP_ATTN_BLOCKS);
}

// what the blocks of the launch read first: the cells at the start of each block's part, K and V, if all KV heads of a cell lie side by side
ggml_cuda_amp_pf ggml_cuda_amp_attn_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * dst, const size_t bytes) {
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const size_t head = ggml_row_size(K->type, K->ne[0]);
    const size_t cell = head*K->ne[2];
    if (bytes == 0 || !ggml_cuda_amp_attn_fits(ctx.device, dst) || ggml_cuda_fattn_window(dst->src[3], K->ne[1]) || K->ne[3] != 1 || K->nb[1] != cell || V->nb[1] != cell || K->nb[2] != head ||
            V->nb[2] != head) {
        return {};
    }
    const int     blocks = amp_attn_blocks(K->ne[2] << amp_attn_kv_shift(dst->src[0]->ne[2]/K->ne[2]));
    const int64_t part   = K->ne[1]/16/blocks*16; // cells
    const size_t  seg    = std::min<size_t>(bytes/2/blocks, part*cell)/128;
    if (seg == 0) {
        return {};
    }
    return { (const char *) K->data, (const char *) V->data, (uint32_t) (2*blocks*seg), 0, (uint32_t) seg, part*cell };
}

bool ggml_cuda_amp_attn_fits(const int device, const ggml_tensor * dst) {
    if (!amp_attn_on(ggml_cuda_info().devices[device].cc)) {
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    if (dst->type != GGML_TYPE_F32 || Q->type != GGML_TYPE_F32 || (K->type != GGML_TYPE_F16 && K->type != GGML_TYPE_Q8_0) || V->type != K->type || M == nullptr || M->type != GGML_TYPE_F16) {
        return false;
    }
    const ggml_tensor * sinks = dst->src[4];
    if (sinks != nullptr && (sinks->type != GGML_TYPE_F32 || sinks->ne[0] != Q->ne[2] || !ggml_is_vector(sinks))) {
        return false;
    }
    for (int i = 5; i < GGML_MAX_SRC; ++i) {
        if (dst->src[i] != nullptr) {
            return false; // the fork's extra inputs
        }
    }
    float scale, max_bias, softcap;
    memcpy(&scale,    (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap,  (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    for (int i = 4; i < GGML_MAX_OP_PARAMS / (int) sizeof(int32_t); ++i) { // 3: precision, the sums here are FP32
        const int32_t p = ggml_get_op_params_i32(dst, i);
        if (p != 0 && !(i == GGML_FA_MASK_ARBITRARY_PARAM && p == GGML_FA_MASK_ARBITRARY_BIT)) {
            return false;
        }
    }
    const int64_t D = Q->ne[0], H = Q->ne[2], Hkv = K->ne[2], n_kv = K->ne[1], S = Q->ne[3]; // S: users with a cache of their own, one query each
    const bool    q8 = K->type == GGML_TYPE_Q8_0;
    if (q8 && !amp_attn_q8_on()) {
        return false;
    }
    const int     sh = amp_attn_kv_shift(H/Hkv);
    if (((D != 64 || q8) && D != 128) || K->ne[0] != D || V->ne[0] != D || Q->ne[1] != 1 || S < 1 || S > 16 || K->ne[3] != S || V->ne[3] != S || V->ne[2] != Hkv ||
            V->ne[1] != n_kv || H % Hkv != 0 || H/Hkv < 2 || H/Hkv > 8 << sh || (S*Hkv << sh) > AMP_ATTN_MAX_HKV || n_kv % 16 != 0 || n_kv < 256 || n_kv > (1 << 24) ||
            M->ne[0] < n_kv || M->ne[2] != 1 || M->ne[3] != S || M->nb[0] != sizeof(half) || Q->nb[0] != sizeof(float) || K->nb[0] != ggml_type_size(K->type) ||
            V->nb[0] != ggml_type_size(V->type) || !ggml_is_contiguous(dst)) {
        return false;
    }
    const uintptr_t al    = (uintptr_t) Q->data | Q->nb[2] | (uintptr_t) dst->data | (S > 1 ? Q->nb[3] : 0);
    const uintptr_t al_kv = (uintptr_t) K->data | K->nb[1] | K->nb[2] | (uintptr_t) V->data | V->nb[1] | V->nb[2] | (S > 1 ? K->nb[3] | V->nb[3] : 0);
    if (al % 16 != 0 || al_kv % (q8 ? 8 : 16) != 0 || ((uintptr_t) M->data | (S > 1 ? M->nb[3] : 0)) % 4 != 0) {
        return false;
    }
    return true;
}

struct amp_attn_q_norm {
    const void * q   = nullptr;
    float        eps = 0.0f;
};
static thread_local amp_attn_q_norm t_amp_attn_q_norm;

void ggml_cuda_amp_attn_q_norm(const void * q, const float eps) {
    GGML_ASSERT(t_amp_attn_q_norm.q == nullptr && "a query without its norm was never read");
    t_amp_attn_q_norm = { q, eps };
}

bool ggml_cuda_amp_attn_q_pending() {
    return t_amp_attn_q_norm.q != nullptr;
}

bool ggml_cuda_amp_attn_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (t_amp_attn_q_norm.q == nullptr && (ggml_cuda_amp_attn_wide_try(ctx, dst) || ggml_cuda_amp_attn_mla_try(ctx, dst))) {
        return true;
    }
    const amp_attn_next next = t_amp_attn_next;
    t_amp_attn_next = {};
    const amp_attn_prefetch pre = t_amp_attn_prefetch;
    t_amp_attn_prefetch = {};
    const amp_attn_q_norm qn = t_amp_attn_q_norm;
    t_amp_attn_q_norm = {};
    GGML_ASSERT(qn.q == nullptr || (qn.q == dst->src[0]->data && dst->src[0]->ne[3] == 1));
    if (!ggml_cuda_amp_attn_fits(ctx.device, dst)) {
        GGML_ASSERT(qn.q == nullptr && "the query misses its norm");
        return false;
    }
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];
    const ggml_tensor * M = dst->src[3];
    float scale;
    memcpy(&scale, dst->op_params, sizeof(float));
    const int64_t D = Q->ne[0], H = Q->ne[2], Hkv = K->ne[2], n_kv = K->ne[1], S = Q->ne[3];

    amp_attn_args a{};
    a.q    = (const char *) Q->data;
    a.nbq  = Q->nb[2];
    a.nbqs = Q->nb[3];
    a.nbks = K->nb[3];
    a.nbvs = V->nb[3];
    a.k    = (const char *) K->data;
    a.nbk1 = K->nb[1];
    a.nbk2 = K->nb[2];
    a.v    = (const char *) V->data;
    a.nbv1 = V->nb[1];
    a.nbv2 = V->nb[2];
    a.mask = (const half *) M->data;
    a.mask_stride = M->nb[3]/sizeof(half);
    a.dst  = (float *) dst->data;
    a.n_kv = (int) n_kv;
    a.kv_shift = amp_attn_kv_shift(H/Hkv);
    a.hkv  = (int) Hkv << a.kv_shift;
    a.r    = (int) (H/a.hkv);
    a.scale = scale;
    a.sinks = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    if (qn.q) {
        a.q_sq  = ggml_cuda_amp_qk_buffers(ctx).sq;
        a.q_eps = qn.eps;
    }
    // About 40 blocks of 8 warps keep the memory busy; fewer partial results make the merge short
    const int64_t heads = S*a.hkv;
    a.blocks = amp_attn_blocks(heads);
    a.window = ggml_cuda_fattn_window(M, n_kv) && n_kv <= 16*AMP_ATTN_STRIPS && ((uintptr_t) M->data | (S > 1 ? M->nb[3] : 0)) % 16 == 0;
    if (pre.dst == dst) {
        a.pf = pre.pf;
    }
    a.count  = ggml_cuda_amp_attn_counters(ctx);
    ggml_cuda_pool_alloc<char> part(ctx.pool(), (size_t) heads*a.blocks*8*(D*sizeof(float) + sizeof(float2)));
    a.part    = (float *) part.get();
    a.part_ms = (float2 *) (part.get() + (size_t) heads*a.blocks*8*D*sizeof(float));

    if (next.dst == dst && next.fmt == GGML_CUDA_AMP_FMT_K64 && next.next_x->data == dst->data && next.next_x->ne[0] == D*H && ggml_nrows(next.next_x) == S) {
        a.act        = ggml_cuda_amp_act_claim(ctx, next.next_x, next.fmt);
        a.act_stride = ggml_cuda_amp_act_bytes(next.fmt, D*H);
    }
    if (ggml_cuda_amp_dec_old()) {
        ggml_cuda_amp_attn_launch_old(a, K->type == GGML_TYPE_Q8_0, (int) D, S, a.act ? next.fmt : GGML_CUDA_AMP_FMT_NONE, ctx.stream());
    } else if (K->type == GGML_TYPE_Q8_0) {
        ggml_cuda_amp_attn_launch_q8(a, S, a.act ? next.fmt : GGML_CUDA_AMP_FMT_NONE, ctx.stream());
    } else if (D == 64) {
        amp_attn_launch<amp_cache_f16, 64>(a, S, a.act ? next.fmt : GGML_CUDA_AMP_FMT_NONE, ctx.stream());
    } else {
        amp_attn_launch<amp_cache_f16, 128>(a, S, a.act ? next.fmt : GGML_CUDA_AMP_FMT_NONE, ctx.stream());
    }
    static std::atomic_flag logged = ATOMIC_FLAG_INIT, logged16 = ATOMIC_FLAG_INIT;
    if (a.kv_shift && !logged16.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_ATTN] 9 to 16 query heads per KV head go to the one-launch decode attention in two halves (%d x %d, %d cells, %d stream(s)); GGML_CUDA_AMP_ATTN_ROWS=8 turns it off\n",
                (int) Hkv, (int) (H/Hkv), (int) n_kv, (int) S);
    }
    static std::atomic_flag logged_window = ATOMIC_FLAG_INIT;
    if (a.window && !logged_window.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[FATTN_WINDOW] one-launch decode attention on the ring of a sliding window reads the cells it can see only (first: window %d, %d cells); GGML_CUDA_FATTN_WINDOW=0 = all\n",
                (int) ggml_kq_mask_window(M), (int) n_kv);
    }
    if (!logged.test_and_set(std::memory_order_relaxed)) {
        GGML_LOG_WARN("[AMP_ATTN] one-launch tensor-core decode attention (head size %d, %d x %d query heads, %d cells, %d stream(s), %s cache); GGML_CUDA_AMP_ATTN=0 turns it off\n",
                (int) D, (int) Hkv, (int) (H/Hkv), (int) n_kv, (int) S, ggml_type_name(K->type));
    }
    return true;
}
