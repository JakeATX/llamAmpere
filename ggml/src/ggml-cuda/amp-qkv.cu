// Q, K and V of one decode token in one launch (see amp-mv.cuh): mat-vec, bias, rotary embedding and the write into the KV
// cache, F16 or, with its 128-point rotation in between, SJ-KVaRN rows in F16 or Q8_0. A block computes the two rows of a rotated pair, P warps share them. The angles are those of rope.cu (rope_norm /
// rope_neox with n_dims = head size), same expressions, same bits.
#include "amp-qkv-kernel.cuh"

#include <atomic>
#include <map>
#include <mutex>

template <typename C, typename D>
static void amp_qkv_launch_mix(amp_qkv_args & a, const int n1, const char * act, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    if constexpr (!std::is_same_v<C, D>) {
        constexpr int P = 2, NP = 2; // K-quants, see amp_qkv_launch
        const uint32_t blk = amp_qkv_blocks(a, NP);
        amp_qkv_prefetch_from(a, blk, 32*P);
        const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
        ggml_cuda_kernel_launch(amp_qkv_mix_kernel<C, D, P, NP>, lp, a, act, (int) K, n1, rb1, rb2);
        CUDA_CHECK(cudaGetLastError());
    }
}

template <typename C>
static void amp_qkv_second(const ggml_type t2, amp_qkv_args & a, const int n1, const char * act, const int64_t K, const size_t rb1, const size_t rb2, cudaStream_t stream) {
    switch (t2) {
        case GGML_TYPE_Q4_K: amp_qkv_launch_mix<C, amp_q4_k>(a, n1, act, K, rb1, rb2, stream); break;
        case GGML_TYPE_Q5_K: amp_qkv_launch_mix<C, amp_q5_k>(a, n1, act, K, rb1, rb2, stream); break;
        case GGML_TYPE_Q6_K: amp_qkv_launch_mix<C, amp_q6_k>(a, n1, act, K, rb1, rb2, stream); break;
        default: GGML_ABORT("amp-qkv: unsupported weight type");
    }
}

template <typename C>
static void amp_qkv_launch(amp_qkv_args & a, const char * act, const int64_t K, const size_t row_bytes, cudaStream_t stream) {
    // K-quants, us per token with one pair and four warps / two pairs and two warps per block (RTX 3090, 300 W): Qwen3-30B-A3B 683 / 546, Qwen2.5-7B 505 / 462;
    // Q8_0: gpt-oss-20b 525 / 600, Qwen2.5-7B 603 / 619
    constexpr bool kq = C::fmt == GGML_CUDA_AMP_FMT_K64;
    constexpr int  P  = kq ? 2 : amp_mv_warps<C>(), NP = kq ? 2 : 1;
    const uint32_t blk = amp_qkv_blocks(a, NP);
    amp_qkv_prefetch_from(a, blk, 32*P);
    const ggml_cuda_kernel_launch_params lp(dim3(blk, 1, 1), dim3(32, P, 1), 0, stream);
    ggml_cuda_kernel_launch(amp_qkv_kernel<C, P, NP>, lp, a, act, (int) K, row_bytes);
    CUDA_CHECK(cudaGetLastError());
}

// Captured CUDA graphs point at these: kept until the context goes
static std::mutex g_amp_qk_mutex;
static std::map<const ggml_backend_cuda_context *, ggml_cuda_amp_qk_scratch> g_amp_qk;

ggml_cuda_amp_qk_scratch ggml_cuda_amp_qk_buffers(ggml_backend_cuda_context & ctx) {
    std::lock_guard<std::mutex> lock(g_amp_qk_mutex);
    ggml_cuda_amp_qk_scratch & s = g_amp_qk[&ctx];
    if (s.sq == nullptr) {
        const size_t nf = (GGML_CUDA_AMP_QK_ROWS/2 + GGML_CUDA_AMP_QK_ROWS)*sizeof(float), nb = nf + GGML_CUDA_AMP_QK_HEADS*sizeof(uint32_t);
        char * p;
        CUDA_CHECK(ggml_cuda_device_malloc((void **) &p, nb, ctx.device));
        // on a stream of its own: this must not become a node of a graph that is being captured
        cudaStream_t once;
        CUDA_CHECK(cudaStreamCreate(&once));
        CUDA_CHECK(cudaMemsetAsync(p, 0, nb, once));
        CUDA_CHECK(cudaStreamSynchronize(once));
        CUDA_CHECK(cudaStreamDestroy(once));
        s = { (float *) p, (float *) p + GGML_CUDA_AMP_QK_ROWS/2, (uint32_t *) (p + nf) };
    }
    return s;
}

void ggml_cuda_amp_qk_free(const ggml_backend_cuda_context * ctx) {
    std::lock_guard<std::mutex> lock(g_amp_qk_mutex);
    const auto it = g_amp_qk.find(ctx);
    if (it != g_amp_qk.end()) {
        cudaFree(it->second.sq);
        g_amp_qk.erase(it);
    }
}

void ggml_cuda_amp_qkv(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_cuda_amp_qkv_item * it, int n, const ggml_cuda_amp_rope & rope) {
    GGML_ASSERT(n >= 1 && n <= GGML_CUDA_AMP_MV_MAX);
    const ggml_cuda_amp_pf pf = ggml_cuda_amp_pf_take(); // before the activation's launch could take it
    // every layout first: an output may take the bytes of x. Ascending layouts keep the pool's allocations LIFO.
    ggml_cuda_pool_alloc<char> local1(ctx.pool()), local2(ctx.pool()), local3(ctx.pool()), local4(ctx.pool()), local5(ctx.pool()), local7(ctx.pool()), local8(ctx.pool());
    ggml_cuda_pool_alloc<char> * local[GGML_CUDA_AMP_FMT_COUNT] = { nullptr, &local1, &local2, &local3, &local4, &local5, nullptr, &local7, &local8 }; // no weight type takes FMT_F16 here
    const char * act[GGML_CUDA_AMP_FMT_COUNT] = {};
    for (int f = 1; f < GGML_CUDA_AMP_FMT_COUNT; ++f) {
        for (int i = 0; i < n && act[f] == nullptr; ++i) {
            if (!it[i].f32 && ggml_cuda_amp_mv_fmt(it[i].w->type, it[i].w->ne[0]) == f) {
                act[f] = ggml_cuda_amp_act(ctx, x, (ggml_cuda_amp_fmt) f, *local[f]);
            }
        }
    }
    // Q first in the squares, so amp-attn finds them at the start of the buffer
    ggml_cuda_amp_qk_scratch qk{};
    float * sq[GGML_CUDA_AMP_MV_MAX] = {};
    size_t  n_sq = 0;
    for (const int norm : { 2, 3, 1 }) {
        for (int k = 0; k < n; ++k) {
            if (it[k].norm == norm) {
                qk    = ggml_cuda_amp_qk_buffers(ctx);
                sq[k] = qk.sq + n_sq;
                n_sq += it[k].w->ne[1]/2;
            }
        }
    }
    GGML_ASSERT(n_sq <= GGML_CUDA_AMP_QK_ROWS/2);
    int raw0[GGML_CUDA_AMP_MV_MAX] = {}, cnt0[GGML_CUDA_AMP_MV_MAX] = {};
    int n_raw = 0, n_cnt = 0;
    const auto by_head = [&](const int k) { return it[k].hadamard || it[k].norm == 1 || it[k].norm == 3; }; // its last block finishes a head
    for (int k = 0; k < n; ++k) {
        if (by_head(k)) {
            GGML_ASSERT(!it[k].hadamard || (it[k].idx && it[k].w->ne[1] % 128 == 0 && (it[k].norm == 0 || (it[k].norm == 1 && rope.n_dims == 128))));
            qk      = ggml_cuda_amp_qk_buffers(ctx);
            raw0[k] = n_raw;
            cnt0[k] = n_cnt;
            n_raw  += (int) it[k].w->ne[1];
            n_cnt  += (int) it[k].w->ne[1]/(it[k].hadamard ? 128 : rope.n_dims);
        }
    }
    GGML_ASSERT(n_raw <= GGML_CUDA_AMP_QK_ROWS && n_cnt <= GGML_CUDA_AMP_QK_HEADS);
    bool done[GGML_CUDA_AMP_MV_MAX] = {};
    ggml_cuda_pool_alloc<char> xf(ctx.pool()); // behind the activations: LIFO
    for (int pass = 0; pass < 2; ++pass)
    for (int i = 0; i < n; ++i) {
        if (done[i] || (pass == 0 && !it[i].f32)) { // the launch with the Q8_0 members first
            continue;
        }
        amp_qkv_args a{};
        a.pf          = pf;
        a.raw         = qk.raw;
        a.count       = qk.count;
        a.rope        = rope;
        a.theta_scale = rope.n_dims > 0 ? powf(rope.freq_base, -2.0f / rope.n_dims) : 0.0f;
        const auto add = [&](const ggml_type type, const int i = 0, const bool f32 = false) {
            size_t row_bytes = 0;
            for (int kk = 0; kk < 2*n; ++kk) {
                const int k = kk % n;
                // what is finished head by head goes first: the last block of a head has more to do, while the others still read weights
                if (k < i || done[k] || it[k].f32 != f32 || it[k].w->type != type || (row_bytes != 0 && it[k].w->nb[1] != row_bytes) || (kk < n && !by_head(k))) {
                    continue;
                }
                row_bytes = it[k].w->nb[1];
                amp_qkv_member & m = a.m[a.n++];
                m.x      = (const char *) it[k].w->data;
                m.bias   = it[k].bias ? (const float *) it[k].bias->data : nullptr;
                m.dst    = it[k].dst->data;
                m.idx    = it[k].idx ? (const int64_t *) it[k].idx->data : nullptr;
                m.idx_nb = it[k].idx ? it[k].dst->nb[1] : 0;
                m.nrows  = (uint32_t) it[k].w->ne[1];
                m.rope   = it[k].rope;
                m.gamma  = it[k].gamma ? (const float *) it[k].gamma->data : nullptr;
                m.sq     = sq[k];
                m.eps    = it[k].eps;
                m.norm   = it[k].norm;
                m.had    = it[k].hadamard ? (it[k].dst->type == GGML_TYPE_F16 ? 1 : 2) : 0;
                m.raw0   = raw0[k];
                m.cnt0   = cnt0[k];
                done[k]  = true;
            }
            return row_bytes;
        };
        const int64_t K  = it[i].w->ne[0];
        if (it[i].f32) {
            int first = 0; // a member of a K-quant type, all of that type share the launch
            while (first < n && (done[first] || it[first].f32 || !ggml_cuda_amp_qkv_f32_first(it[first].w->type))) {
                ++first;
            }
            const float * xs = (const float *) x->data;
            for (int k = 0; k < n; ++k) { // an output may take the bytes of x, which every block reads
                const char * d = (const char *) it[k].dst->data;
                if (it[k].idx == nullptr && xs == x->data && d < (const char *) x->data + K*sizeof(float) && (const char *) x->data < d + ggml_nbytes(it[k].dst)) {
                    xs = (const float *) xf.alloc(K*sizeof(float));
                    CUDA_CHECK(cudaMemcpyAsync((void *) xs, x->data, K*sizeof(float), cudaMemcpyDeviceToDevice, ctx.stream()));
                }
            }
            const ggml_type t1  = first < n ? it[first].w->type : GGML_TYPE_COUNT;
            const size_t    rb1 = first < n ? add(t1) : 0;
            const int       n1  = a.n;
            const size_t    rb2 = add(GGML_TYPE_Q8_0, 0, true);
            ggml_cuda_amp_qkv_f32_launch(a, n1, t1, first < n ? act[ggml_cuda_amp_mv_fmt(t1, K)] : nullptr, xs, K, rb1, rb2, ctx.stream());
            static std::atomic_flag logged = ATOMIC_FLAG_INIT;
            if (!logged.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_WARN("[AMP_QKV_F32] %d products on one row, %d of them Q8_0 on F32 values%s, in one launch (first: %s, heads of %d); GGML_CUDA_AMP_QKV_F32=0 keeps them apart\n",
                        a.n, a.n - n1, xs != x->data ? " (a copy)" : "", it[i].w->name, rope.n_dims);
            }
            continue;
        }
        const size_t  rb = add(it[i].w->type, i);
        const char *  ac = act[ggml_cuda_amp_mv_fmt(it[i].w->type, it[i].w->ne[0])];
        const ggml_type second = ggml_cuda_amp_group_second(it, done, i, n);
        if (second != GGML_TYPE_COUNT) {
            const int    n1  = a.n;
            const size_t rb2 = add(second, i);
            switch (it[i].w->type) {
                case GGML_TYPE_Q4_K: amp_qkv_second<amp_q4_k>(second, a, n1, ac, K, rb, rb2, ctx.stream()); break;
                case GGML_TYPE_Q5_K: amp_qkv_second<amp_q5_k>(second, a, n1, ac, K, rb, rb2, ctx.stream()); break;
                case GGML_TYPE_Q6_K: amp_qkv_second<amp_q6_k>(second, a, n1, ac, K, rb, rb2, ctx.stream()); break;
                default: GGML_ABORT("amp-qkv: unsupported weight type");
            }
            continue;
        }
        switch (it[i].w->type) {
            case GGML_TYPE_IQ2_XXS: amp_qkv_launch<amp_iq2_xxs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ2_XS: amp_qkv_launch<amp_iq2_xs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ2_S: amp_qkv_launch<amp_iq2_s>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ3_XXS: amp_qkv_launch<amp_iq3_xxs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ3_S: amp_qkv_launch<amp_iq3_s>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q2_K: amp_qkv_launch<amp_q2_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q3_K: amp_qkv_launch<amp_q3_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q4_K: amp_qkv_launch<amp_q4_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q5_K: amp_qkv_launch<amp_q5_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q6_K: amp_qkv_launch<amp_q6_k>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q8_0:
                if (K % 256 == 0) {
                    amp_qkv_launch<amp_q8_0>(a, ac, K, rb, ctx.stream());
                } else {
                    amp_qkv_launch<amp_q8_0u>(a, ac, K, rb, ctx.stream());
                }
                break;
            case GGML_TYPE_MXFP4: amp_qkv_launch<amp_mxfp4>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_IQ4_XS: amp_qkv_launch<amp_iq4_xs>(a, ac, K, rb, ctx.stream()); break;
            case GGML_TYPE_Q4_0:
                if (K % 256 == 0) {
                    amp_qkv_launch<amp_q4_0>(a, ac, K, rb, ctx.stream());
                } else {
                    amp_qkv_launch<amp_q4_0u>(a, ac, K, rb, ctx.stream());
                }
                break;
#define AMP_QKV_CASE(T, C) case T: amp_qkv_launch<C>(a, ac, K, rb, ctx.stream()); break;
            AMP_N32_TYPES(AMP_QKV_CASE)
#undef AMP_QKV_CASE
            case GGML_TYPE_IQ4_NL: amp_qkv_launch<amp_iq4_nl>(a, ac, K, rb, ctx.stream()); break;
            default: GGML_ABORT("amp-qkv: unsupported weight type");
        }
    }
}
