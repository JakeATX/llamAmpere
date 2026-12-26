#include "mmq-act-share.cuh"
#include "ggml-defaults.h"

#include <atomic>
#include <map>
#include <mutex>
#include <vector>

namespace {

struct act_share_entry {
    const ggml_tensor * src1        = nullptr;
    const void *        data        = nullptr;
    uint64_t            epoch       = 0;
    cudaStream_t        stream      = nullptr;
    int                 ds_layout   = -1;
    int64_t             ne10_padded = 0;
    int64_t             ne11        = 0;
    uint64_t            last_use    = 0;
    char *              ptr         = nullptr;
    size_t              cap         = 0;
    int                 dev         = -1;
};

struct act_share_state {
    act_share_entry entries[4];
    uint64_t        tick = 0;
    // never freed before teardown: a captured CUDA graph may still replay kernels that point at a replaced buffer
    std::vector<std::pair<char *, int>> retired;
};

thread_local const ggml_tensor * g_act_share_allowed = nullptr;

std::mutex                                                   g_act_share_mu;
std::map<const ggml_backend_cuda_context *, act_share_state> g_act_share;

}

bool ggml_cuda_mmq_act_share_enabled() {
    static const bool on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_ACT_SHARE");
        if (e != nullptr && e[0] != '\0') {
            return atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on;
}

void ggml_cuda_mmq_act_share_allow(const ggml_tensor * src1) {
    g_act_share_allowed = src1;
}

char * ggml_cuda_mmq_act_share(ggml_backend_cuda_context & ctx, const ggml_tensor * src1, const int ds_layout, const int64_t ne10_padded,
                               const size_t need, bool & hit) {
    hit = false;
    if (!ggml_cuda_mmq_act_share_enabled() || src1 != g_act_share_allowed || ctx.scratch_borrowed || ctx.curr_stream_no != 0 || src1->data == nullptr) {
        return nullptr;
    }
    static const bool explicit_on = [] {
        const char * e = getenv("GGML_CUDA_MMQ_ACT_SHARE");
        return e != nullptr && e[0] != '\0' && atoi(e) != 0;
    }();
    if (!explicit_on) {
        const int cc = ggml_cuda_info().devices[ctx.device].cc;
        if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE) {
            return nullptr;
        }
    }
    static std::atomic<bool> logged_once{false};
    if (!logged_once.exchange(true)) {
        GGML_LOG_INFO("%s: MMQ products under 64 columns share one q8_1 copy of a common src1 (GGML_CUDA_MMQ_ACT_SHARE=0 disables)\n", __func__);
    }
    cudaStream_t stream = ctx.stream();
    std::lock_guard<std::mutex> lock(g_act_share_mu);
    act_share_state & st = g_act_share[&ctx];
    for (auto & e : st.entries) {
        if (e.ptr != nullptr && e.epoch == ctx.graph_epoch && e.src1 == src1 && e.data == src1->data && e.stream == stream &&
                e.ds_layout == ds_layout && e.ne10_padded == ne10_padded && e.ne11 == src1->ne[1] && e.dev == ctx.device &&
                e.cap >= need) {
            e.last_use = ++st.tick;
            hit = true;
            return e.ptr;
        }
    }
    act_share_entry * v = &st.entries[0];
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
            v->ptr = nullptr;
            v->epoch = 0;
            return nullptr;
        }
        v->cap = alloc;
        v->dev = ctx.device;
    }
    v->src1        = src1;
    v->data        = src1->data;
    v->epoch       = ctx.graph_epoch;
    v->stream      = stream;
    v->ds_layout   = ds_layout;
    v->ne10_padded = ne10_padded;
    v->ne11        = src1->ne[1];
    v->last_use    = ++st.tick;
    return v->ptr;
}

void ggml_cuda_mmq_act_share_free(ggml_backend_cuda_context * ctx) {
    act_share_state st;
    {
        std::lock_guard<std::mutex> lock(g_act_share_mu);
        auto it = g_act_share.find(ctx);
        if (it == g_act_share.end()) {
            return;
        }
        st = std::move(it->second);
        g_act_share.erase(it);
    }
    for (auto & e : st.entries) {
        if (e.ptr != nullptr) {
            st.retired.push_back({ e.ptr, e.dev });
        }
    }
    for (auto & [ptr, dev] : st.retired) {
        ggml_cuda_set_device(dev);
        CUDA_CHECK(cudaFree(ptr));
    }
}
