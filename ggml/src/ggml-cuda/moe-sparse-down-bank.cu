// ggml integration of the exact-zero sparse MoE down projection (moe-sparse-down.cu).
//
// A bank is the expert weight tensor of a tagged down MUL_MAT_ID (GGML_MMID_SPARSE_DOWN_TAG). Before a
// graph runs, ggml_cuda_moe_sparse_down_prepare switches every bank the graph reads to the layout its
// readers need: channel-major when all of them are tagged nodes this module runs (<= 16 tokens),
// row-major otherwise. The switch is an in-place byte permutation through a one-slot scratch, so the
// bank never needs extra memory. Each bank has a device-side layout flag that the sparse kernel reads,
// so a captured CUDA graph stays correct whichever layout the bank has when it replays. A read or
// write of a channel-major bank through the buffer interface first puts it back in row-major layout,
// for good.

#include "moe-sparse-down.cuh"

#include "common.cuh"
#include "q8p.cuh"
#include "whole-graph.cuh"
#include "ggml-impl.h"
#include "ggml-defaults.h"
#include "../ggml-nano-mmid2.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

bool ggml_cuda_moe_sparse_down_enabled() {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    return false;
#else
    static const bool on = [] {
        const char * e = std::getenv("LLAMA_CUDA_MOE_SPARSE_DOWN");
        if (e != nullptr && e[0] != '\0') {
            return std::atoi(e) != 0;
        }
        return !ggml_defaults_legacy();
    }();
    return on;
#endif
}

#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)

bool ggml_cuda_moe_sparse_down_owns(const ggml_tensor *) { return false; }
bool ggml_cuda_moe_sparse_down_try(ggml_backend_cuda_context &, ggml_tensor *) { return false; }
void ggml_cuda_moe_sparse_down_prepare(ggml_backend_cuda_context &, const ggml_cgraph *) {}
int  ggml_cuda_moe_sparse_down_next_owned(const ggml_cgraph * cgraph, int) { return cgraph->n_nodes; }
bool ggml_cuda_moe_sparse_down_active() { return false; }
bool ggml_cuda_moe_sparse_down_is_cm(const ggml_tensor *) { return false; }
void ggml_cuda_moe_sparse_down_ensure_rows(const ggml_tensor *) {}
void ggml_cuda_moe_sparse_down_on_buffer_free(ggml_backend_buffer *) {}

#else

namespace {

constexpr int MSD_FLAGS_PER_DEVICE = 1024;

struct msd_bank {
    ggml_backend_buffer_t buffer      = nullptr;
    void *                data        = nullptr;
    int                   device      = -1;
    int                   fmt         = GGML_CUDA_MSD_MXFP4;
    int64_t               M           = 0;
    int64_t               K           = 0;
    int                   n_slots     = 0;
    size_t                slot_stride = 0;
    int *                 d_layout    = nullptr;
    bool                  cm          = false;
    bool                  denied      = false; // touched through the buffer interface: stays row-major
    int                   streak      = 0;     // consecutive graphs that wanted channel-major
};

struct msd_device {
    int *  flags        = nullptr; // never freed: captured graphs keep pointing at them
    int    n_flags      = 0;
    void * scratch      = nullptr;
    size_t scratch_size = 0;
    bool   failed       = false;
};

std::mutex                                       g_msd_mu;
std::unordered_map<const ggml_tensor *, msd_bank> g_msd_banks;
msd_device                                       g_msd_dev[GGML_CUDA_MAX_DEVICES];
std::atomic<int>                                 g_msd_n_live{0}; // registered and not denied
std::atomic<int>                                 g_msd_n_cm{0};
std::atomic<int64_t>                             g_msd_n_flips{0};
std::atomic<int>                                 g_msd_logged{-1};

static int msd_hysteresis() {
    static const int n = [] {
        const char * e = std::getenv("LLAMA_CUDA_MOE_SPARSE_DOWN_HYST");
        return e != nullptr && e[0] != '\0' ? std::max(1, std::atoi(e)) : 2;
    }();
    return n;
}

static bool msd_tagged(const ggml_tensor * t) {
    return t != nullptr && t->op == GGML_OP_MUL_MAT_ID && t->op_params[GGML_MMID_SPARSE_DOWN_PARAM] == GGML_MMID_SPARSE_DOWN_TAG;
}

static int msd_fmt(ggml_type type) {
    return type == GGML_TYPE_MXFP4 ? GGML_CUDA_MSD_MXFP4 : type == GGML_TYPE_Q4_0 ? GGML_CUDA_MSD_Q4_0 : -1;
}

static const ggml_tensor * msd_root(const ggml_tensor * t) {
    while (t != nullptr && t->view_src != nullptr) {
        t = t->view_src;
    }
    return t;
}

static bool msd_entry_valid(const msd_bank & b, const ggml_tensor * t) {
    return b.data == t->data && b.buffer == t->buffer;
}

// weights in a plain CUDA buffer of this device, contiguous, one slot per expert
static bool msd_bank_eligible(const ggml_tensor * w, int device) {
    if (w == nullptr || w->view_src != nullptr || w->data == nullptr || msd_fmt(w->type) < 0 || w->ne[3] != 1) {
        return false;
    }
    if (ggml_cuda_q8p_buffer_device(w->buffer) != device ||
            ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !ggml_is_contiguous(w)) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE && w->ne[0] % 32 == 0 && w->ne[0] <= GGML_CUDA_MSD_MAX_K;
}

// launch arguments of a tagged node over bank w, or false if the kernel does not cover it
static bool msd_node_args(const ggml_tensor * dst, const ggml_tensor * w, ggml_cuda_msd_args & a) {
    const ggml_tensor * h   = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (!msd_tagged(dst) || dst->src[0] != w || h == nullptr || ids == nullptr) {
        return false;
    }
    if (h->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
            h->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];
    if (n_tokens < 1 || n_tokens > GGML_CUDA_MSD_MAX_TOKENS || ids->ne[2] != 1 || ids->ne[3] != 1 ||
            h->ne[0] != w->ne[0] || (h->ne[1] != n_used && h->ne[1] != 1) || h->ne[2] != n_tokens || h->ne[3] != 1 ||
            dst->ne[0] != w->ne[1] || dst->ne[1] != n_used || dst->ne[2] != n_tokens || dst->ne[3] != 1) {
        return false;
    }
    if (h->nb[1] % sizeof(float) != 0 || h->nb[2] % sizeof(float) != 0 || dst->nb[1] % sizeof(float) != 0 ||
            dst->nb[2] % sizeof(float) != 0 || ids->nb[1] % sizeof(int32_t) != 0) {
        return false;
    }
    a = ggml_cuda_msd_args();
    a.fmt         = msd_fmt(w->type);
    a.bank        = w->data;
    a.slot_stride = w->nb[2];
    a.n_slots     = (int) w->ne[2];
    a.M           = w->ne[1];
    a.K           = w->ne[0];
    a.h           = h->data;
    a.h_s1        = h->ne[1] == 1 ? 0 : (int64_t) (h->nb[1] / sizeof(float));
    a.h_s2        = (int64_t) (h->nb[2] / sizeof(float));
    a.ids         = (const int32_t *) ids->data;
    a.ids_s1      = (int64_t) (ids->nb[1] / sizeof(int32_t));
    a.n_used      = (int) n_used;
    a.n_tokens    = (int) n_tokens;
    a.dst         = dst->data;
    a.d_s1        = (int64_t) (dst->nb[1] / sizeof(float));
    a.d_s2        = (int64_t) (dst->nb[2] / sizeof(float));
    return w->ne[2] <= INT32_MAX && ggml_cuda_msd_supported(a);
}

// caller holds g_msd_mu and has set the device
static bool msd_register(const ggml_tensor * w, int device, msd_bank *& out) {
    auto it = g_msd_banks.find(w);
    if (it != g_msd_banks.end()) {
        if (msd_entry_valid(it->second, w) && it->second.device == device) {
            out = &it->second;
            return true;
        }
        // the tensor moved to new memory: the old bytes are gone, the new ones are row-major
        if (it->second.cm) {
            g_msd_n_cm.fetch_sub(1);
        }
        if (!it->second.denied) {
            g_msd_n_live.fetch_sub(1);
        }
        int * flag = it->second.d_layout;
        g_msd_banks.erase(it);
        if (flag != nullptr) {
            const int row = 0;
            CUDA_CHECK(cudaMemcpy(flag, &row, sizeof(row), cudaMemcpyHostToDevice));
        }
    }
    msd_device & d = g_msd_dev[device];
    if (d.failed) {
        return false;
    }
    if (d.flags == nullptr) {
        if (cudaMalloc(&d.flags, MSD_FLAGS_PER_DEVICE * sizeof(int)) != cudaSuccess) {
            (void) cudaGetLastError();
            d.flags  = nullptr;
            d.failed = true;
            return false;
        }
        CUDA_CHECK(cudaMemset(d.flags, 0, MSD_FLAGS_PER_DEVICE * sizeof(int)));
    }
    if (d.n_flags >= MSD_FLAGS_PER_DEVICE) {
        return false;
    }
    msd_bank b;
    b.buffer      = w->buffer;
    b.data        = w->data;
    b.device      = device;
    b.fmt         = msd_fmt(w->type);
    b.M           = w->ne[1];
    b.K           = w->ne[0];
    b.n_slots     = (int) w->ne[2];
    b.slot_stride = w->nb[2];
    b.d_layout    = d.flags + d.n_flags++;
    const int row = 0;
    CUDA_CHECK(cudaMemcpy(b.d_layout, &row, sizeof(row), cudaMemcpyHostToDevice));
    out = &g_msd_banks.emplace(w, b).first->second;
    g_msd_n_live.fetch_add(1);
    return true;
}

// caller holds g_msd_mu, has set the device and synchronized it
static bool msd_switch(msd_bank & b, bool to_cm, cudaStream_t stream) {
    if (b.cm == to_cm) {
        return true;
    }
    msd_device & d = g_msd_dev[b.device];
    const size_t need = ggml_cuda_msd_slot_bytes(b.fmt, b.M, b.K);
    if (d.scratch_size < need) {
        if (d.scratch != nullptr) {
            CUDA_CHECK(cudaFree(d.scratch));
            d.scratch      = nullptr;
            d.scratch_size = 0;
        }
        if (cudaMalloc(&d.scratch, need) != cudaSuccess) {
            (void) cudaGetLastError();
            d.scratch = nullptr;
            return false;
        }
        d.scratch_size = need;
    }
    ggml_cuda_msd_flip(b.fmt, b.data, b.slot_stride, b.M, b.K, b.n_slots, d.scratch, !to_cm, stream);
    const int flag = to_cm ? GGML_CUDA_MSD_LAYOUT_CM : 0;
    CUDA_CHECK(cudaMemcpyAsync(b.d_layout, &flag, sizeof(flag), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    b.cm = to_cm;
    g_msd_n_cm.fetch_add(to_cm ? 1 : -1);
    g_msd_n_flips.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// caller holds g_msd_mu: back to row-major for good (a reader or writer this module does not know)
static void msd_deny_locked(msd_bank & b) {
    if (b.denied) {
        return;
    }
    if (b.cm) {
        const int prev = ggml_cuda_get_device();
        if (prev != b.device) {
            ggml_cuda_set_device(b.device);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        if (!msd_switch(b, false, cudaStreamPerThread)) {
            GGML_ABORT("[MOE-SPARSE-DOWN] no scratch to restore a channel-major bank to row-major");
        }
        if (prev != b.device) {
            ggml_cuda_set_device(prev);
        }
    }
    b.denied = true;
    g_msd_n_live.fetch_sub(1);
}

} // namespace

bool ggml_cuda_moe_sparse_down_active() {
    return ggml_cuda_moe_sparse_down_enabled() && g_msd_n_live.load(std::memory_order_acquire) > 0;
}

bool ggml_cuda_moe_sparse_down_owns(const ggml_tensor * dst) {
    if (!msd_tagged(dst) || !ggml_cuda_moe_sparse_down_active()) {
        return false;
    }
    const ggml_tensor * w = dst->src[0];
    ggml_cuda_msd_args a;
    std::lock_guard<std::mutex> lock(g_msd_mu);
    const auto it = g_msd_banks.find(w);
    return it != g_msd_banks.end() && !it->second.denied && msd_entry_valid(it->second, w) && msd_node_args(dst, w, a);
}

int ggml_cuda_moe_sparse_down_next_owned(const ggml_cgraph * cgraph, int i) {
    for (int j = std::max(i, 0); j < cgraph->n_nodes; ++j) {
        if (msd_tagged(cgraph->nodes[j]) && ggml_cuda_moe_sparse_down_owns(cgraph->nodes[j])) {
            return j;
        }
    }
    return cgraph->n_nodes;
}

bool ggml_cuda_moe_sparse_down_try(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!msd_tagged(dst) || !ggml_cuda_moe_sparse_down_enabled()) {
        return false;
    }
    const ggml_tensor * w = dst->src[0];
    ggml_cuda_msd_args a;
    bool run = false;
    {
        std::lock_guard<std::mutex> lock(g_msd_mu);
        const auto it = g_msd_banks.find(w);
        if (it == g_msd_banks.end() || !msd_entry_valid(it->second, w)) {
            return false;
        }
        msd_bank & b = it->second;
        run = !b.denied && b.device == ctx.device && msd_node_args(dst, w, a);
        if (run) {
            a.layout = b.d_layout;
        } else if (b.cm) {
            // prepare saw a different graph: only legal to fix outside stream capture
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &st));
            if (st != cudaStreamCaptureStatusNone) {
                GGML_ABORT("[MOE-SPARSE-DOWN] channel-major bank %s reached an unsupported node %s during capture", w->name, dst->name);
            }
            msd_deny_locked(b);
        }
    }
    if (!run || !ggml_cuda_msd_launch(a, ctx.stream())) {
        return false;
    }
    if (ggml_log_once(g_msd_logged)) {
        GGML_LOG_INFO("[MOE-SPARSE-DOWN] ENGAGED on CUDA%d: %s %s K=%lld M=%lld slots=%d tokens=%d n_used=%d (LLAMA_CUDA_MOE_SPARSE_DOWN=0 disables)\n",
                ctx.device, ggml_type_name(w->type), w->name, (long long) a.K, (long long) a.M, a.n_slots, a.n_tokens, a.n_used);
    }
    return true;
}

void ggml_cuda_moe_sparse_down_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
    if (!ggml_cuda_moe_sparse_down_enabled() || ggml_cuda_whole_graph_enabled()) {
        return;
    }
    // per bank read by this graph: 1 = every reader is a node the sparse kernel runs, 0 = some reader needs rows
    std::unordered_map<const ggml_tensor *, int> want;
    bool any_tag = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        const ggml_tensor * tagged_w = nullptr;
        if (msd_tagged(node) && msd_bank_eligible(node->src[0], ctx.device)) {
            ggml_cuda_msd_args a;
            const bool ok = msd_node_args(node, node->src[0], a);
            tagged_w = ok ? node->src[0] : nullptr;
            want.emplace(node->src[0], 1).first->second &= ok ? 1 : 0;
            any_tag = true;
        }
        for (int s = -1; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * t = s < 0 ? node : node->src[s];
            if (t == nullptr || (s == 0 && t == tagged_w)) {
                continue;
            }
            const ggml_tensor * r = msd_root(t);
            if (r != nullptr && msd_fmt(r->type) >= 0 && r != node) {
                want[r] = 0;
            }
        }
    }
    if (!any_tag && g_msd_n_cm.load(std::memory_order_acquire) == 0) {
        return;
    }

    std::lock_guard<std::mutex> lock(g_msd_mu);
    bool synced = false;
    for (const auto & kv : want) {
        const ggml_tensor * w = kv.first;
        msd_bank * b = nullptr;
        if (kv.second) {
            if (!msd_register(w, ctx.device, b)) {
                continue;
            }
        } else {
            const auto it = g_msd_banks.find(w);
            if (it == g_msd_banks.end() || !msd_entry_valid(it->second, w)) {
                continue;
            }
            b = &it->second;
        }
        if (b->denied) {
            continue;
        }
        bool to_cm = b->cm;
        if (kv.second) {
            b->streak = std::min(b->streak + 1, 1 << 20);
            to_cm = b->cm || b->streak >= msd_hysteresis();
        } else {
            b->streak = 0;
            to_cm = false;
        }
        if (to_cm == b->cm) {
            continue;
        }
        if (b->device != ctx.device) {
            continue;
        }
        if (!synced) {
            CUDA_CHECK(cudaDeviceSynchronize());
            synced = true;
        }
        if (!msd_switch(*b, to_cm, ctx.stream())) {
            if (b->cm) {
                GGML_ABORT("[MOE-SPARSE-DOWN] no scratch to restore %s to row-major", w->name);
            }
            static std::atomic<bool> warned{false};
            if (!warned.exchange(true)) {
                GGML_LOG_WARN("[MOE-SPARSE-DOWN] one-slot scratch allocation failed; %s stays row-major\n", w->name);
            }
        }
    }
}

bool ggml_cuda_moe_sparse_down_is_cm(const ggml_tensor * t) {
    if (g_msd_n_cm.load(std::memory_order_acquire) == 0 || t == nullptr) {
        return false;
    }
    const ggml_tensor * r = msd_root(t);
    if (r == nullptr || msd_fmt(r->type) < 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    const auto it = g_msd_banks.find(r);
    return it != g_msd_banks.end() && it->second.cm && msd_entry_valid(it->second, r);
}

void ggml_cuda_moe_sparse_down_ensure_rows(const ggml_tensor * t) {
    if (g_msd_n_cm.load(std::memory_order_acquire) == 0 || t == nullptr) {
        return;
    }
    const ggml_tensor * r = msd_root(t);
    if (r == nullptr || msd_fmt(r->type) < 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    const auto it = g_msd_banks.find(r);
    if (it != g_msd_banks.end() && it->second.cm && msd_entry_valid(it->second, r)) {
        msd_deny_locked(it->second);
    }
}

void ggml_cuda_moe_sparse_down_on_buffer_free(ggml_backend_buffer * buffer) {
    if (buffer == nullptr || !ggml_cuda_moe_sparse_down_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    for (auto it = g_msd_banks.begin(); it != g_msd_banks.end(); ) {
        if (it->second.buffer == buffer) {
            if (it->second.cm) {
                g_msd_n_cm.fetch_sub(1);
            }
            if (!it->second.denied) {
                g_msd_n_live.fetch_sub(1);
            }
            it = g_msd_banks.erase(it);
        } else {
            ++it;
        }
    }
}

#endif
