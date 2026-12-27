// ggml integration of the exact-zero sparse MoE down projection (moe-sparse-down.cu).
//
// A bank is the expert weight tensor of a tagged down MUL_MAT_ID (GGML_MMID_SPARSE_DOWN_TAG). Before a
// graph runs, ggml_cuda_moe_sparse_down_prepare switches every bank the graph reads to the layout its
// readers need: channel-major when all of them are tagged nodes this module runs (<= 16 tokens),
// row-major otherwise. The switch is an in-place byte permutation through a one-slot scratch, so the
// bank never needs extra memory. Each bank has a device-side layout flag that the sparse kernel reads,
// so a captured CUDA graph stays correct whichever layout the bank has when it replays. A read or
// write of a channel-major bank through the buffer interface first puts it back in row-major layout,
// for good, unless the bank is managed (an expert cache bank, read through views): whole-slot writes
// and copies of a managed bank are converted on the way, anything else switches it to row-major until
// the next prepare, and the cache's device copy kernels look the bank up in a device table.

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
bool ggml_cuda_moe_sparse_down_write(const ggml_tensor *, const void *, size_t, size_t, cudaStream_t) { return false; }
bool ggml_cuda_moe_sparse_down_copy(const ggml_tensor *, ggml_tensor *, cudaStream_t) { return false; }
bool ggml_cuda_moe_sparse_down_manage(const ggml_tensor *, bool) { return false; }
const ggml_cuda_msd_cm_table * ggml_cuda_moe_sparse_down_cm_table(int) { return nullptr; }
bool ggml_cuda_moe_sparse_down_managed_overlap(int, const void *, size_t) { return false; }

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
    size_t                row_bytes   = 0;
    size_t                slot_stride = 0;
    int *                 d_layout    = nullptr;
    bool                  cm          = false;
    bool                  managed     = false; // registered by an expert cache: never denied, in the device table
    bool                  denied      = false; // touched through the buffer interface: stays row-major
    int                   streak      = 0;     // consecutive graphs that wanted channel-major
};

struct msd_device {
    int *                    flags        = nullptr; // never freed: captured graphs keep pointing at them
    int                      n_flags      = 0;
    void *                   scratch      = nullptr;
    size_t                   scratch_size = 0;
    cudaEvent_t              scratch_ev   = nullptr; // last use of the scratch, on whichever stream it was
    bool                     failed       = false;
    ggml_cuda_msd_cm_table * table        = nullptr; // never freed, like the flags
    bool                     table_failed = false;
};

using msd_bank_map = std::unordered_map<const ggml_tensor *, msd_bank>;

std::mutex                    g_msd_mu;
msd_bank_map                  g_msd_banks;
// one flag per bank tensor for the life of the process: a stale captured graph of the same tensor reads the right state
std::unordered_map<const ggml_tensor *, std::pair<int, int *>> g_msd_flag_of;
msd_device                    g_msd_dev[GGML_CUDA_MAX_DEVICES];
std::atomic<ggml_cuda_msd_cm_table *> g_msd_tab[GGML_CUDA_MAX_DEVICES];
std::atomic<int>              g_msd_n_live{0}; // registered and not denied
std::atomic<int>              g_msd_n_cm{0};
std::atomic<int>              g_msd_n_managed{0};
std::atomic<int64_t>          g_msd_n_flips{0};
std::atomic<int>              g_msd_logged{-1};
std::atomic<int>              g_msd_logged_managed{-1};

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

// w is the bank itself or a view of whole slots of it with the bank's row and slot strides
static bool msd_view_ok(const msd_bank & b, const ggml_tensor * w) {
    const uintptr_t base = (uintptr_t) b.data;
    const uintptr_t p    = (uintptr_t) w->data;
    if (p < base || msd_fmt(w->type) != b.fmt || w->ne[0] != b.K || w->ne[1] != b.M || w->ne[3] != 1 ||
            w->nb[1] != b.row_bytes || w->nb[2] != b.slot_stride || (p - base) % b.slot_stride != 0) {
        return false;
    }
    return (int64_t) ((p - base) / b.slot_stride) + w->ne[2] <= b.n_slots;
}

static bool msd_device_ok(int device) {
    if (device < 0 || device >= ggml_cuda_info().device_count) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_AMPERE;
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
    return msd_device_ok(device) && w->ne[0] % 32 == 0 && w->ne[0] <= GGML_CUDA_MSD_MAX_K;
}

// launch arguments of a tagged node over w (a bank or a view of one), or false if the kernel does not cover it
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

// the registered, valid entry of bank root r, or nullptr; caller holds g_msd_mu
static msd_bank * msd_find_locked(const ggml_tensor * r) {
    if (r == nullptr) {
        return nullptr;
    }
    const auto it = g_msd_banks.find(r);
    return it != g_msd_banks.end() && msd_entry_valid(it->second, r) ? &it->second : nullptr;
}

static void msd_set_flag(int * flag, int value) {
    CUDA_CHECK(cudaMemcpy(flag, &value, sizeof(value), cudaMemcpyHostToDevice));
}

// caller holds g_msd_mu
static ggml_cuda_msd_cm_table * msd_table_locked(int device) {
    msd_device & d = g_msd_dev[device];
    if (d.table != nullptr || d.table_failed) {
        return d.table;
    }
    const int prev = ggml_cuda_get_device();
    ggml_cuda_set_device(device);
    ggml_cuda_msd_cm_table * t = nullptr;
    if (cudaMalloc(&t, sizeof(*t)) != cudaSuccess) {
        (void) cudaGetLastError();
        t = nullptr;
    } else {
        CUDA_CHECK(cudaMemset(t, 0, sizeof(*t)));
    }
    ggml_cuda_set_device(prev);
    d.table        = t;
    d.table_failed = t == nullptr; // for good: a kernel launched now must agree with every later one
    g_msd_tab[device].store(t, std::memory_order_release);
    return t;
}

// rewrite the device table of the managed banks of a device; caller holds g_msd_mu
static void msd_table_sync_locked(int device) {
    msd_device & d = g_msd_dev[device];
    if (d.table == nullptr) {
        return;
    }
    ggml_cuda_msd_cm_table h = {};
    for (const auto & kv : g_msd_banks) {
        const msd_bank & b = kv.second;
        if (!b.managed || b.device != device) {
            continue;
        }
        GGML_ASSERT(h.n < GGML_CUDA_MSD_CM_TABLE_MAX);
        ggml_cuda_msd_cm_entry & e = h.e[h.n++];
        e.lo     = (uintptr_t) b.data;
        e.hi     = e.lo + (unsigned long long) b.n_slots * b.slot_stride;
        e.stride = b.slot_stride;
        e.layout = b.d_layout;
        e.fmt    = b.fmt;
        e.M      = (int) b.M;
        e.G      = (int) (b.K / 32);
    }
    const int prev = ggml_cuda_get_device();
    ggml_cuda_set_device(device);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(d.table, &h, sizeof(h), cudaMemcpyHostToDevice));
    ggml_cuda_set_device(prev);
}

// caller holds g_msd_mu; the managed caller syncs the table
static void msd_erase_locked(msd_bank_map::iterator it) {
    const msd_bank & b = it->second;
    if (b.cm) {
        g_msd_n_cm.fetch_sub(1);
    }
    if (!b.denied) {
        g_msd_n_live.fetch_sub(1);
    }
    if (b.managed) {
        g_msd_n_managed.fetch_sub(1);
    }
    if (b.d_layout != nullptr) {
        msd_set_flag(b.d_layout, 0);
    }
    g_msd_banks.erase(it);
}

// caller holds g_msd_mu and has set the device
static int * msd_flag_for(const ggml_tensor * w, int device) {
    const auto it = g_msd_flag_of.find(w);
    if (it != g_msd_flag_of.end() && it->second.first == device) {
        return it->second.second;
    }
    msd_device & d = g_msd_dev[device];
    if (d.failed) {
        return nullptr;
    }
    if (d.flags == nullptr) {
        if (cudaMalloc(&d.flags, MSD_FLAGS_PER_DEVICE * sizeof(int)) != cudaSuccess) {
            (void) cudaGetLastError();
            d.flags  = nullptr;
            d.failed = true;
            return nullptr;
        }
        CUDA_CHECK(cudaMemset(d.flags, 0, MSD_FLAGS_PER_DEVICE * sizeof(int)));
    }
    if (d.n_flags >= MSD_FLAGS_PER_DEVICE) {
        return nullptr;
    }
    int * flag = d.flags + d.n_flags++;
    g_msd_flag_of[w] = { device, flag };
    return flag;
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
        const bool was_managed = it->second.managed;
        const int  old_device  = it->second.device;
        msd_erase_locked(it);
        if (was_managed) {
            msd_table_sync_locked(old_device);
        }
    }
    int * flag = msd_flag_for(w, device);
    if (flag == nullptr) {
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
    b.row_bytes   = w->nb[1];
    b.slot_stride = w->nb[2];
    b.d_layout    = flag;
    msd_set_flag(flag, 0);
    out = &g_msd_banks.emplace(w, b).first->second;
    g_msd_n_live.fetch_add(1);
    return true;
}

// caller holds g_msd_mu and has set the device
static bool msd_scratch_reserve(int device, size_t need) {
    msd_device & d = g_msd_dev[device];
    if (d.scratch_ev == nullptr && cudaEventCreateWithFlags(&d.scratch_ev, cudaEventDisableTiming) != cudaSuccess) {
        (void) cudaGetLastError();
        d.scratch_ev = nullptr;
        return false;
    }
    if (d.scratch_size >= need) {
        return true;
    }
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
    return true;
}

// the scratch is shared by every stream that converts slots: each use waits for the previous one
static void msd_scratch_begin(const msd_device & d, cudaStream_t stream) {
    CUDA_CHECK(cudaStreamWaitEvent(stream, d.scratch_ev, 0));
}

static void msd_scratch_end(const msd_device & d, cudaStream_t stream) {
    CUDA_CHECK(cudaEventRecord(d.scratch_ev, stream));
}

// caller holds g_msd_mu, has set the device and synchronized it
static bool msd_switch(msd_bank & b, bool to_cm, cudaStream_t stream) {
    if (b.cm == to_cm) {
        return true;
    }
    if (!msd_scratch_reserve(b.device, ggml_cuda_msd_slot_bytes(b.fmt, b.M, b.K))) {
        return false;
    }
    const msd_device & d = g_msd_dev[b.device];
    msd_scratch_begin(d, stream);
    ggml_cuda_msd_flip(b.fmt, b.data, b.slot_stride, b.M, b.K, b.n_slots, d.scratch, !to_cm, stream);
    msd_scratch_end(d, stream);
    const int flag = to_cm ? GGML_CUDA_MSD_LAYOUT_CM : 0;
    CUDA_CHECK(cudaMemcpyAsync(b.d_layout, &flag, sizeof(flag), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    b.cm = to_cm;
    g_msd_n_cm.fetch_add(to_cm ? 1 : -1);
    g_msd_n_flips.fetch_add(1, std::memory_order_relaxed);
    return true;
}

// caller holds g_msd_mu: back to row-major (for good unless managed) for a reader or writer this module does not know
static void msd_rows_locked(msd_bank & b) {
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
    b.streak = 0;
    if (!b.managed) {
        b.denied = true;
        g_msd_n_live.fetch_sub(1);
    }
}

// the valid channel-major entry of the bank t lies in, or nullptr; caller holds g_msd_mu
static msd_bank * msd_cm_of_locked(const ggml_tensor * t) {
    const ggml_tensor * r = msd_root(t);
    if (r == nullptr || msd_fmt(r->type) < 0) {
        return nullptr;
    }
    msd_bank * b = msd_find_locked(r);
    return b != nullptr && b->cm ? b : nullptr;
}

// [off, off + bytes) of a managed bank is a run of whole slots of the slot size
static bool msd_whole_slots(const msd_bank & b, size_t off, size_t bytes) {
    const size_t nb = ggml_cuda_msd_slot_bytes(b.fmt, b.M, b.K);
    return b.managed && nb == b.slot_stride && bytes > 0 && off % nb == 0 && bytes % nb == 0 &&
           off + bytes <= (size_t) b.n_slots * nb && bytes / nb <= 65535;
}

// byte offset of t in bank b (t lies in b)
static size_t msd_offset(const msd_bank & b, const ggml_tensor * t) {
    return (size_t) ((const char *) t->data - (const char *) b.data);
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
    const msd_bank * b = msd_find_locked(msd_root(w));
    return b != nullptr && !b->denied && msd_view_ok(*b, w) && msd_node_args(dst, w, a);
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
        msd_bank * b = msd_find_locked(msd_root(w));
        if (b == nullptr) {
            return false;
        }
        run = !b->denied && b->device == ctx.device && msd_view_ok(*b, w) && msd_node_args(dst, w, a);
        if (run) {
            a.layout = b->d_layout;
        } else if (b->cm) {
            // prepare saw a different graph: only legal to fix outside stream capture
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &st));
            if (st != cudaStreamCaptureStatusNone) {
                GGML_ABORT("[MOE-SPARSE-DOWN] channel-major bank %s reached an unsupported node %s during capture", w->name, dst->name);
            }
            msd_rows_locked(*b);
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
    std::lock_guard<std::mutex> lock(g_msd_mu);
    // per bank read by this graph: 1 = every reader is a node the sparse kernel runs, 0 = some reader needs rows
    std::unordered_map<const ggml_tensor *, int> want;
    bool any_tag = false;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        // views read nothing; the cache copy nodes take banks as addresses and convert what they write
        if (ggml_op_is_empty(node->op) || node->op == GGML_OP_MOE_OG_SLOTS) {
            continue;
        }
        const ggml_tensor * tagged_w = nullptr;
        if (msd_tagged(node) && node->src[0] != nullptr) {
            const ggml_tensor * w = node->src[0];
            const ggml_tensor * r = msd_root(w);
            const msd_bank *    m = msd_find_locked(r);
            const bool managed = m != nullptr && m->managed && m->device == ctx.device && msd_view_ok(*m, w);
            if (managed || ((m == nullptr || !m->managed) && w == r && msd_bank_eligible(w, ctx.device))) {
                ggml_cuda_msd_args a;
                const bool ok = msd_node_args(node, w, a);
                tagged_w = ok ? w : nullptr;
                want.emplace(r, 1).first->second &= ok ? 1 : 0;
                any_tag = true;
            }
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

    bool synced = false;
    for (const auto & kv : want) {
        const ggml_tensor * w = kv.first;
        msd_bank * b = nullptr;
        if (kv.second) {
            if (!msd_register(w, ctx.device, b)) {
                continue;
            }
        } else if ((b = msd_find_locked(w)) == nullptr) {
            continue;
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
    std::lock_guard<std::mutex> lock(g_msd_mu);
    return msd_cm_of_locked(t) != nullptr;
}

void ggml_cuda_moe_sparse_down_ensure_rows(const ggml_tensor * t) {
    if (g_msd_n_cm.load(std::memory_order_acquire) == 0 || t == nullptr) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    if (msd_bank * b = msd_cm_of_locked(t)) {
        msd_rows_locked(*b);
    }
}

bool ggml_cuda_moe_sparse_down_write(const ggml_tensor * t, const void * data, size_t offset, size_t size, cudaStream_t stream) {
    if (g_msd_n_cm.load(std::memory_order_acquire) == 0 || t == nullptr || size == 0) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    msd_bank * b = msd_cm_of_locked(t);
    if (b == nullptr) {
        return false;
    }
    const size_t off = msd_offset(*b, t) + offset;
    if (!msd_whole_slots(*b, off, size) || ggml_cuda_get_device() != b->device) {
        msd_rows_locked(*b);
        return false;
    }
    const msd_device & d  = g_msd_dev[b->device];
    const size_t       nb = b->slot_stride;
    GGML_ASSERT(d.scratch != nullptr && d.scratch_size >= nb);
    msd_scratch_begin(d, stream);
    for (size_t o = 0; o < size; o += nb) {
        CUDA_CHECK(ggml_cuda_memcpy_h2d_async(d.scratch, (const char *) data + o, nb, stream));
        ggml_cuda_msd_pack(b->fmt, d.scratch, nb, (char *) b->data + off + o, nb, b->M, b->K, 1, nullptr, false, stream);
    }
    msd_scratch_end(d, stream);
    return true;
}

bool ggml_cuda_moe_sparse_down_copy(const ggml_tensor * src, ggml_tensor * dst, cudaStream_t stream) {
    if (g_msd_n_cm.load(std::memory_order_acquire) == 0 || src == nullptr || dst == nullptr) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    msd_bank * bs = msd_cm_of_locked(src);
    msd_bank * bd = msd_cm_of_locked(dst);
    if (bs == nullptr && bd == nullptr) {
        return false;
    }
    const size_t bytes = ggml_nbytes(src);
    const int    dev   = ggml_cuda_get_device();
    bool ok = bytes > 0 && ggml_nbytes(dst) == bytes && ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
              src->buffer != nullptr && dst->buffer != nullptr &&
              ggml_cuda_q8p_buffer_device(src->buffer) == dev && ggml_cuda_q8p_buffer_device(dst->buffer) == dev;
    ok = ok && (bs == nullptr || (bs->device == dev && msd_whole_slots(*bs, msd_offset(*bs, src), bytes)));
    ok = ok && (bd == nullptr || (bd->device == dev && msd_whole_slots(*bd, msd_offset(*bd, dst), bytes)));
    if (ok && bs != nullptr && bd != nullptr) {
        ok = bs->fmt == bd->fmt && bs->M == bd->M && bs->K == bd->K;
    }
    if (!ok) {
        if (bs != nullptr) {
            msd_rows_locked(*bs);
        }
        if (bd != nullptr && bd != bs) {
            msd_rows_locked(*bd);
        }
        return false;
    }
    if (bs != nullptr && bd != nullptr) {
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, bytes, cudaMemcpyDeviceToDevice, stream));
        return true;
    }
    const msd_bank & b  = bs != nullptr ? *bs : *bd;
    const size_t     nb = b.slot_stride;
    ggml_cuda_msd_pack(b.fmt, src->data, nb, dst->data, nb, b.M, b.K, (int) (bytes / nb), nullptr, bs != nullptr, stream);
    return true;
}

bool ggml_cuda_moe_sparse_down_manage(const ggml_tensor * bank, bool on) {
    if (!ggml_cuda_moe_sparse_down_enabled() || bank == nullptr) {
        return false;
    }
    if (!on) {
        std::lock_guard<std::mutex> lock(g_msd_mu);
        const auto it = g_msd_banks.find(bank);
        if (it == g_msd_banks.end() || !it->second.managed) {
            return false;
        }
        const int device = it->second.device;
        if (msd_entry_valid(it->second, bank)) {
            const int prev = ggml_cuda_get_device();
            ggml_cuda_set_device(device);
            CUDA_CHECK(cudaDeviceSynchronize());
            if (!msd_switch(it->second, false, cudaStreamPerThread)) {
                GGML_ABORT("[MOE-SPARSE-DOWN] no scratch to restore %s to row-major", bank->name);
            }
            ggml_cuda_set_device(prev);
        }
        msd_erase_locked(it);
        msd_table_sync_locked(device);
        return true;
    }
    if (ggml_cuda_whole_graph_enabled() || bank->view_src != nullptr || bank->data == nullptr || bank->buffer == nullptr) {
        return false;
    }
    const int fmt    = msd_fmt(bank->type);
    const int device = ggml_cuda_q8p_buffer_device(bank->buffer);
    if (fmt < 0 || !msd_device_ok(device) || bank->ne[3] != 1 || !ggml_is_contiguous(bank) || bank->ne[0] % 32 != 0 ||
            bank->ne[0] > GGML_CUDA_MSD_MAX_K || bank->ne[1] > INT32_MAX / 2 || bank->ne[2] > INT32_MAX) {
        return false;
    }
    const size_t nb = ggml_cuda_msd_slot_bytes(fmt, bank->ne[1], bank->ne[0]);
    if (nb != bank->nb[2] || nb > UINT32_MAX || (fmt == GGML_CUDA_MSD_Q4_0 && ((uintptr_t) bank->data & 1) != 0)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    if (msd_find_locked(bank) != nullptr && g_msd_banks.at(bank).managed) {
        return true;
    }
    int n_managed = 0;
    for (const auto & kv : g_msd_banks) {
        n_managed += kv.second.managed && kv.second.device == device ? 1 : 0;
    }
    const int prev = ggml_cuda_get_device();
    ggml_cuda_set_device(device);
    msd_bank * b = nullptr;
    const bool ok = n_managed < GGML_CUDA_MSD_CM_TABLE_MAX && msd_table_locked(device) != nullptr &&
                    msd_scratch_reserve(device, nb) && msd_register(bank, device, b);
    if (ok) {
        if (b->denied) {
            b->denied = false;
            g_msd_n_live.fetch_add(1);
        }
        b->managed = true;
        g_msd_n_managed.fetch_add(1);
        msd_table_sync_locked(device);
    }
    ggml_cuda_set_device(prev);
    if (ok && ggml_log_once(g_msd_logged_managed)) {
        GGML_LOG_INFO("[MOE-SPARSE-DOWN] cached %s bank %s on CUDA%d: %lld slots of %zu B, layout switched per graph\n",
                ggml_type_name(bank->type), bank->name, device, (long long) bank->ne[2], nb);
    }
    return ok;
}

const ggml_cuda_msd_cm_table * ggml_cuda_moe_sparse_down_cm_table(int device) {
    if (!ggml_cuda_moe_sparse_down_enabled() || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }
    if (ggml_cuda_msd_cm_table * t = g_msd_tab[device].load(std::memory_order_acquire)) {
        return t;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    return msd_table_locked(device);
}

bool ggml_cuda_moe_sparse_down_managed_overlap(int device, const void * p, size_t n) {
    if (g_msd_n_managed.load(std::memory_order_acquire) == 0 || p == nullptr || n == 0) {
        return false;
    }
    const uintptr_t lo = (uintptr_t) p;
    const uintptr_t hi = lo + n;
    std::lock_guard<std::mutex> lock(g_msd_mu);
    for (const auto & kv : g_msd_banks) {
        const msd_bank & b = kv.second;
        const uintptr_t blo = (uintptr_t) b.data;
        const uintptr_t bhi = blo + (size_t) b.n_slots * b.slot_stride;
        if (b.managed && b.device == device && lo < bhi && hi > blo) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_moe_sparse_down_on_buffer_free(ggml_backend_buffer * buffer) {
    if (buffer == nullptr || !ggml_cuda_moe_sparse_down_enabled()) {
        return;
    }
    std::lock_guard<std::mutex> lock(g_msd_mu);
    bool sync[GGML_CUDA_MAX_DEVICES] = {};
    for (auto it = g_msd_banks.begin(); it != g_msd_banks.end(); ) {
        if (it->second.buffer == buffer) {
            if (it->second.managed && it->second.device >= 0) {
                sync[it->second.device] = true;
            }
            auto next = std::next(it);
            msd_erase_locked(it);
            it = next;
        } else {
            ++it;
        }
    }
    for (int d = 0; d < GGML_CUDA_MAX_DEVICES; ++d) {
        if (sync[d]) {
            msd_table_sync_locked(d);
        }
    }
}

#endif
