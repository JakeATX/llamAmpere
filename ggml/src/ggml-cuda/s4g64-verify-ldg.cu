#include "s4g64-verify-ldg.cuh"

#include <atomic>
#include <cstdio>
#include <cstdlib>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "s4g64-verify-ldg-kern.cuh"
#endif

static int s4g64_vldg_env_int(const char * name, int def) {
    const char * v = std::getenv(name);
    return (v && *v) ? std::atoi(v) : def;
}

bool ggml_cuda_s4g64_vldg_enabled() {
    static const bool on = s4g64_vldg_env_int("GGML_CUDA_S4G64_VLDG", 0) != 0;
    return on;
}

bool ggml_cuda_s4g64_vldg_try(
        const void *   w_data,
        const int8_t * x_q,
        const float *  xs,
        float *        y,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        int            nsm,
        cudaStream_t   stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) w_data; (void) x_q; (void) xs; (void) y; (void) M; (void) K; (void) N; (void) xs_stride; (void) nsm; (void) stream;
    return false;
#else
    static const int  cfg    = s4g64_vldg_env_int("GGML_CUDA_S4G64_VLDG_CFG", 0);
    static const bool l2_ef  = s4g64_vldg_env_int("GGML_CUDA_S4G64_EVICT_FIRST", 1) != 0;
    static std::atomic<bool> logged{false};
    const bool ok = l2_ef
        ? s4g64_vldg_launch<true >(cfg, nsm, w_data, x_q, xs, y, M, K, N, xs_stride, stream)
        : s4g64_vldg_launch<false>(cfg, nsm, w_data, x_q, xs, y, M, K, N, xs_stride, stream);
    if (ok && !logged.exchange(true)) {
        GGML_LOG_INFO("s4g64: VLDG verify GEMM ENGAGED (GGML_CUDA_S4G64_VLDG=1, cfg=%d, first M=%d K=%d N=%d)\n", cfg, M, K, N);
    }
    return ok;
#endif
}

bool ggml_cuda_s4g64_glu_enabled() {
    static const bool on = s4g64_vldg_env_int("GGML_CUDA_S4G64_GLU", 1) != 0;
    return on;
}

bool ggml_cuda_s4g64_vldg_glu_covered(int M, int K, int N, int nsm) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) M; (void) K; (void) N; (void) nsm;
    return false;
#else
    static const int cfg = s4g64_vldg_env_int("GGML_CUDA_S4G64_VLDG_CFG", 0);
    int nw, unr;
    return N >= 1 && N <= 16 && M > 0 && K > 0 && (M & 15) == 0 && (K & 63) == 0 && s4g64_vldg_glu_pick(cfg, nsm, M, N, nw, unr);
#endif
}

bool ggml_cuda_s4g64_vldg_glu_try(
        const void *   w_gate,
        const void *   w_up,
        const int8_t * x_q,
        const float *  xs,
        float *        y,
        int64_t        y_stride,
        int            M,
        int            K,
        int            N,
        int            xs_stride,
        int            nsm,
        cudaStream_t   stream) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    (void) w_gate; (void) w_up; (void) x_q; (void) xs; (void) y; (void) y_stride; (void) M; (void) K; (void) N; (void) xs_stride; (void) nsm; (void) stream;
    return false;
#else
    static const int  cfg    = s4g64_vldg_env_int("GGML_CUDA_S4G64_VLDG_CFG", 0);
    static const bool l2_ef  = s4g64_vldg_env_int("GGML_CUDA_S4G64_EVICT_FIRST", 1) != 0;
    static std::atomic<bool> logged{false};
    const bool ok = l2_ef
        ? s4g64_vldg_glu_launch<true >(cfg, nsm, w_gate, w_up, x_q, xs, y, y_stride, M, K, N, xs_stride, stream)
        : s4g64_vldg_glu_launch<false>(cfg, nsm, w_gate, w_up, x_q, xs, y, y_stride, M, K, N, xs_stride, stream);
    if (ok && !logged.exchange(true)) {
        GGML_LOG_INFO("s4g64: fused gate+up+SWIGLU verify ENGAGED (default on, GGML_CUDA_S4G64_GLU=0 disables; first M=%d K=%d N=%d)\n", M, K, N);
    }
    return ok;
#endif
}

// ---- S4G64 activation share (writer output reused by consecutive readers of one src1) ----
#include <map>
#include <mutex>
#include <vector>

namespace {

struct s4g64_share_entry {
    const ggml_tensor * src1     = nullptr;
    const void *        data     = nullptr;
    int                 kind     = 0;   // 0 = S4G64 D*H64 + A8, 1/2 = AI8H rot-quant (act span 32/128)
    uint64_t            epoch    = 0;
    cudaStream_t        stream   = nullptr;
    int                 K        = 0;
    int                 N        = 0;
    uint64_t            last_use = 0;
    char *              ptr      = nullptr;
    size_t              cap      = 0;
    int                 dev      = -1;
};

struct s4g64_share_state {
    s4g64_share_entry entries[4];
    uint64_t          tick = 0;
    // never freed before teardown: a captured CUDA graph may still replay kernels that point at a replaced buffer
    std::vector<std::pair<char *, int>> retired;
};

thread_local const ggml_tensor * g_s4g64_share_allowed = nullptr;
thread_local const ggml_tensor * g_ai8h_share_allowed  = nullptr;
std::mutex                                                     g_s4g64_share_mu;
std::map<const ggml_backend_cuda_context *, s4g64_share_state> g_s4g64_share;

} // namespace

bool ggml_cuda_s4g64_act_share_enabled() {
    static const bool on = [] {
        // default on (bit-exact: the writer output depends only on src1 and K); GGML_CUDA_S4G64_ACT_SHARE=0 turns it off
        const bool v = s4g64_vldg_env_int("GGML_CUDA_S4G64_ACT_SHARE", 1) != 0;
        if (v) {
            GGML_LOG_INFO("s4g64: ACT_SHARE ENGAGED (default on, GGML_CUDA_S4G64_ACT_SHARE=0 disables): one D*H64 + A8 writer per shared src1\n");
        }
        return v;
    }();
    return on;
}

void ggml_cuda_s4g64_act_share_allow(const ggml_tensor * src1) {
    g_s4g64_share_allowed = src1;
}

static char * act_share_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int K, int N, size_t need, bool & hit, int kind) {
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_s4g64_share_mu);
    s4g64_share_state & st = g_s4g64_share[&ctx];
    for (auto & e : st.entries) {
        if (e.ptr != nullptr && e.epoch == ctx.graph_epoch && e.src1 == src1 && e.data == src1->data && e.stream == stream && e.kind == kind &&
                e.K == K && e.N == N && e.dev == ctx.device && e.cap >= need) {
            e.last_use = ++st.tick;
            hit = true;
            return e.ptr;
        }
    }
    s4g64_share_entry * v = &st.entries[0];
    for (auto & e : st.entries) {
        if (e.epoch != ctx.graph_epoch) {
            v = &e;
            break;
        }
        if (e.last_use < v->last_use) {
            v = &e;
        }
    }
    if (v->dev != ctx.device || v->cap < need) {
        if (v->ptr != nullptr) {
            st.retired.push_back({ v->ptr, v->dev });
        }
        v->ptr = nullptr;
        v->cap = 0;
        const size_t alloc = GGML_PAD(need, 4096);
        if (ggml_cuda_device_malloc((void **) &v->ptr, alloc, ctx.device) != cudaSuccess) {
            (void) cudaGetLastError();
            v->ptr   = nullptr;
            v->epoch = 0;
            return nullptr;
        }
        v->cap = alloc;
        v->dev = ctx.device;
    }
    v->src1     = src1;
    v->data     = src1->data;
    v->kind     = kind;
    v->epoch    = ctx.graph_epoch;
    v->stream   = stream;
    v->K        = K;
    v->N        = N;
    v->last_use = ++st.tick;
    return v->ptr;
}

char * ggml_cuda_s4g64_act_share(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int K, int N, size_t need, bool & hit) {
    hit = false;
    if (!ggml_cuda_s4g64_act_share_enabled() || src1 == nullptr || src1 != g_s4g64_share_allowed ||
            ctx.scratch_borrowed || ctx.curr_stream_no != 0 || src1->data == nullptr) {
        return nullptr;
    }
    return act_share_impl(ctx, src1, K, N, need, hit, 0);
}

// ---- AI8H activation share: attn_k + attn_v (and any other AI8H readers of one src1) quantize it once ----
bool ggml_cuda_ai8h_act_share_enabled() {
    static const bool on = [] {
        // default on (bit-exact, whole-model KLD 0 on Glimmer 1.5 5bpw); GGML_CUDA_AI8H_ACT_SHARE=0 turns it off
        const bool v = s4g64_vldg_env_int("GGML_CUDA_AI8H_ACT_SHARE", 1) != 0;
        if (v) {
            GGML_LOG_INFO("ai8h: ACT_SHARE ENGAGED (default on, GGML_CUDA_AI8H_ACT_SHARE=0 disables): one rot-quant writer per shared src1\n");
        }
        return v;
    }();
    return on;
}

void ggml_cuda_ai8h_act_share_allow(const ggml_tensor * src1) {
    g_ai8h_share_allowed = src1;
}

char * ggml_cuda_ai8h_act_share(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, int K, int N, size_t need, bool & hit, int act_span) {
    hit = false;
    if (!ggml_cuda_ai8h_act_share_enabled() || src1 == nullptr || src1 != g_ai8h_share_allowed ||
            ctx.scratch_borrowed || ctx.curr_stream_no != 0 || src1->data == nullptr) {
        return nullptr;
    }
    return act_share_impl(ctx, src1, K, N, need, hit, act_span == 128 ? 2 : 1);
}

void ggml_cuda_s4g64_act_share_free(ggml_backend_cuda_context * ctx) {
    s4g64_share_state st;
    {
        std::lock_guard<std::mutex> lock(g_s4g64_share_mu);
        auto it = g_s4g64_share.find(ctx);
        if (it == g_s4g64_share.end()) {
            return;
        }
        st = std::move(it->second);
        g_s4g64_share.erase(it);
    }
    for (auto & e : st.entries) {
        if (e.ptr != nullptr) {
            ggml_cuda_set_device(e.dev);
            CUDA_CHECK(cudaFree(e.ptr));
        }
    }
    for (auto & r : st.retired) {
        ggml_cuda_set_device(r.second);
        CUDA_CHECK(cudaFree(r.first));
    }
}
