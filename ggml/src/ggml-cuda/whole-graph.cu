#include "whole-graph.cuh"

#include "allreduce.cuh"
#include "allreduce-lockstep.cuh"
#include "common.cuh"
#include "cuda-device-guard.cuh"
#include "ggml-backend-impl.h"
#include "mmvq-q8dense.cuh"
#include "moe-cache.cuh"
#include "q8p.cuh"
#include "q4k-xor8-tc.cuh"
#include "small-gemv.cuh"
#include "win-vram.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace {

thread_local uint32_t g_wg_capturing_mask = 0;

std::atomic<uint64_t> g_wg_replays{0};
std::atomic<uint64_t> g_wg_captures{0};
std::atomic<uint64_t> g_wg_exec_updates{0};
std::atomic<int>      g_wg_test_inject_fail{0};
std::atomic<uint64_t> g_wg_device_reset_gen[GGML_CUDA_MAX_DEVICES];
std::atomic<int>      g_wg_device_active_graphs[GGML_CUDA_MAX_DEVICES];

int wg_env_int(const char * name, int def_val) {
    const char * s = std::getenv(name);
    if (s == nullptr || s[0] == '\0') {
        return def_val;
    }
    return std::atoi(s);
}

#if defined(USE_CUDA_GRAPH) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#define GGML_CUDA_WHOLE_GRAPH_SUPPORTED 1
#else
#define GGML_CUDA_WHOLE_GRAPH_SUPPORTED 0
#endif

#if GGML_CUDA_WHOLE_GRAPH_SUPPORTED

struct wg_capturing_guard {
    uint32_t prev_mask = 0;
    explicit wg_capturing_guard(uint32_t add_mask) : prev_mask(g_wg_capturing_mask) {
        g_wg_capturing_mask |= add_mask;
    }
    ~wg_capturing_guard() {
        g_wg_capturing_mask = prev_mask;
    }
};

struct wg_capture_lock_guard {
    bool active = false;
    wg_capture_lock_guard() {
        ggml_cuda_whole_graph_capture_lock_begin();
        active = true;
    }
    ~wg_capture_lock_guard() {
        if (active) {
            ggml_cuda_whole_graph_capture_lock_end();
        }
    }
};

struct wg_node_snapshot {
    ggml_op      op     = GGML_OP_NONE;
    ggml_type    type   = GGML_TYPE_F32;
    int32_t      flags  = 0;
    void       * data   = nullptr;
    int64_t      ne[GGML_MAX_DIMS] = {};
    size_t       nb[GGML_MAX_DIMS] = {};
    int32_t      op_params[GGML_MAX_OP_PARAMS / sizeof(int32_t)] = {};
    void       * src_data[GGML_MAX_SRC] = {};
    ggml_type    src_type[GGML_MAX_SRC] = {};
    int64_t      src_ne[GGML_MAX_SRC][GGML_MAX_DIMS] = {};
    size_t       src_nb[GGML_MAX_SRC][GGML_MAX_DIMS] = {};
    uint16_t     mm_prov = 0;
};

static ggml_mm_buf_usage_code wg_mm_buf_usage_code(const ggml_tensor * t) {
    if (t == nullptr || t->buffer == nullptr) {
        return GGML_MM_BUF_USAGE_NONE;
    }
    switch (ggml_backend_buffer_get_usage(t->buffer)) {
        case GGML_BACKEND_BUFFER_USAGE_ANY:     return GGML_MM_BUF_USAGE_ANY;
        case GGML_BACKEND_BUFFER_USAGE_WEIGHTS: return GGML_MM_BUF_USAGE_WEIGHTS;
        case GGML_BACKEND_BUFFER_USAGE_COMPUTE: return GGML_MM_BUF_USAGE_COMPUTE;
        default:                                return GGML_MM_BUF_USAGE_ANY;
    }
}

static uint16_t wg_mm_node_prov(const ggml_tensor * node) {
    if (node == nullptr || (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID)) {
        return 0u;
    }
    const ggml_tensor * w = node->src[0];
    ggml_mm_buf_usage_code w_usage  = GGML_MM_BUF_USAGE_NONE;
    ggml_mm_buf_usage_code rt_usage = GGML_MM_BUF_USAGE_NONE;
    if (w != nullptr) {
        w_usage = wg_mm_buf_usage_code(w);
        if (w->view_src == nullptr) {
            rt_usage = w_usage;
        } else {
            const ggml_tensor * root = w->view_src;
            while (root->view_src != nullptr) {
                root = root->view_src;
            }
            rt_usage = wg_mm_buf_usage_code(root);
        }
    }
    const ggml_mm_buf_usage_code s1_usage = wg_mm_buf_usage_code(node->src[1]);
    return ggml_mm_node_provenance_bits(node, w_usage, rt_usage, s1_usage, ggml_cuda_q8dense_enabled());
}

static wg_node_snapshot wg_snapshot_node(const ggml_tensor * t) {
    wg_node_snapshot s{};
    s.op    = t->op;
    s.type  = t->type;
    s.flags = t->flags;
    s.data  = t->data;
    s.mm_prov = wg_mm_node_prov(t);
    std::memcpy(s.ne, t->ne, sizeof(s.ne));
    std::memcpy(s.nb, t->nb, sizeof(s.nb));
    std::memcpy(s.op_params, t->op_params, sizeof(s.op_params));
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        const ggml_tensor * src = t->src[k];
        if (src != nullptr) {
            s.src_data[k] = src->data;
            s.src_type[k] = src->type;
            std::memcpy(s.src_ne[k], src->ne, sizeof(s.src_ne[k]));
            std::memcpy(s.src_nb[k], src->nb, sizeof(s.src_nb[k]));
        }
    }
    return s;
}

static bool wg_node_matches(const wg_node_snapshot & s, const ggml_tensor * t) {
    if (s.op != t->op || s.type != t->type || s.flags != t->flags || s.data != t->data ||
        s.mm_prov != wg_mm_node_prov(t)) {
        return false;
    }
    if (std::memcmp(s.ne, t->ne, sizeof(s.ne)) != 0 ||
        std::memcmp(s.nb, t->nb, sizeof(s.nb)) != 0 ||
        std::memcmp(s.op_params, t->op_params, sizeof(s.op_params)) != 0) {
        return false;
    }
    for (int k = 0; k < GGML_MAX_SRC; ++k) {
        const ggml_tensor * src = t->src[k];
        if (src != nullptr) {
            if (s.src_data[k] != src->data ||
                s.src_type[k] != src->type ||
                std::memcmp(s.src_ne[k], src->ne, sizeof(s.src_ne[k])) != 0 ||
                std::memcmp(s.src_nb[k], src->nb, sizeof(s.src_nb[k])) != 0) {
                return false;
            }
        } else if (s.src_data[k] != nullptr) {
            return false;
        }
    }
    return true;
}

struct ggml_cuda_whole_graph_entry {
    uint64_t uid              = 0;
    uint64_t plan_build_gen   = 0;
    int64_t  batch_rows       = 0;
    int      n_nodes          = 0;
    size_t   n_subgraphs      = 0;
    int      stable_calls     = 0;
    bool     warmup_complete  = false;
    bool     unfused_warmed   = false;
    bool     captured         = false;
    bool     disabled         = false;
    bool     captured_p2p     = false;
    bool     allow_fuse_norm  = true;
    int      n_ring3_ar       = 0;
    uint64_t q8p_gen          = 0;
    uint64_t last_use         = 0;

    std::vector<wg_node_snapshot> logical_nodes;
    std::vector<int>              subgraph_n_nodes; // [n_backends * n_subgraphs]
    std::vector<wg_node_snapshot> subgraph_nodes;   // concatenated per-device subgraph nodes (including full src metadata)
    std::vector<std::pair<int, uint16_t>> logical_mm_watch; // MUL_MAT / MUL_MAT_ID route provenance
    struct wg_sg_mm_watch {
        size_t   dev_idx;
        size_t   sg_idx;
        int      node_idx;
        uint16_t prov;
    };
    std::vector<wg_sg_mm_watch> subgraph_mm_watch;
    bool                        mm_watch_valid = false;
    std::vector<uint8_t>          post_allreduce;   // [n_subgraphs]
    std::vector<uint8_t>          pre_gather;       // [n_subgraphs]
    std::vector<int>              fuse_skip;        // [n_subgraphs]

    cudaGraph_t     graphs[GGML_CUDA_MAX_DEVICES] = {};
    cudaGraphExec_t execs[GGML_CUDA_MAX_DEVICES]  = {};
};

struct ggml_cuda_whole_graph_ctx {
    std::vector<ggml_backend_t>              backends;
    std::vector<int>                         devices;
    void                                   * comm_ctx        = nullptr;
    std::vector<ggml_cuda_whole_graph_entry> cache;
    int                                      max_entries     = 32;
    int                                      max_rows        = 32;
    int                                      warmup_calls    = 2;
    uint64_t                                 plan_reset_seen = 0;
    uint64_t                                 plan_epoch_seen = 0;
    uint64_t                                 dev_reset_seen[GGML_CUDA_MAX_DEVICES] = {};
    uint64_t                                 tick            = 0;
    uint64_t                                 stat_replays      = 0;
    uint64_t                                 stat_captures     = 0;
    uint64_t                                 stat_fallbacks    = 0;
    uint64_t                                 stat_revalidated  = 0;
    uint64_t                                 stat_exec_updates = 0;
    static constexpr size_t                  REKEYED_RING_SIZE = 64;
    uint64_t                                 rekeyed_uids[REKEYED_RING_SIZE] = {};
    size_t                                   rekeyed_pos       = 0;
    bool                                     engaged_logged    = false;
    std::mutex                               mtx;
};

std::mutex                              g_wg_registry_mtx;
std::vector<ggml_cuda_whole_graph_ctx *> g_wg_registry;

static void wg_sync_all_streams(ggml_cuda_whole_graph_ctx * wg) {
    const ggml_cuda_device_guard dev_guard;
    for (size_t j = 0; j < wg->backends.size(); ++j) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(wg->backends[j]->context);
        ggml_cuda_set_device(wg->devices[j]);
        (void) cudaStreamSynchronize(cuda_ctx->stream());
    }
}

static void wg_destroy_entry_graphs_impl(ggml_cuda_whole_graph_ctx * wg, ggml_cuda_whole_graph_entry & e, bool best_effort) {
    const ggml_cuda_device_guard dev_guard(best_effort);
    for (size_t j = 0; j < wg->devices.size(); ++j) {
        const int dev = wg->devices[j];
        if (e.execs[j] != nullptr || e.graphs[j] != nullptr) {
            if (best_effort) {
                (void) cudaSetDevice(dev);
            } else {
                ggml_cuda_set_device(dev);
            }
            if (e.execs[j] != nullptr) {
                (void) cudaGraphExecDestroy(e.execs[j]);
                e.execs[j] = nullptr;
                if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
                    const int prev = g_wg_device_active_graphs[dev].fetch_sub(1, std::memory_order_acq_rel);
                    GGML_ASSERT(prev > 0);
                }
            }
            if (e.graphs[j] != nullptr) {
                (void) cudaGraphDestroy(e.graphs[j]);
                e.graphs[j] = nullptr;
            }
        }
    }
    e.uid             = 0;
    e.plan_build_gen  = 0;
    e.batch_rows      = 0;
    e.n_nodes         = 0;
    e.n_subgraphs     = 0;
    e.stable_calls    = 0;
    e.warmup_complete = false;
    e.unfused_warmed  = false;
    e.captured        = false;
    e.disabled        = false;
    e.captured_p2p    = false;
    e.allow_fuse_norm = true;
    e.n_ring3_ar      = 0;
    e.q8p_gen         = 0;
    e.logical_nodes.clear();
    e.subgraph_n_nodes.clear();
    e.subgraph_nodes.clear();
    e.logical_mm_watch.clear();
    e.subgraph_mm_watch.clear();
    e.mm_watch_valid = false;
    e.post_allreduce.clear();
    e.pre_gather.clear();
    e.fuse_skip.clear();
}

static void wg_destroy_entry_graphs(ggml_cuda_whole_graph_ctx * wg, ggml_cuda_whole_graph_entry & e) {
    wg_destroy_entry_graphs_impl(wg, e, /*best_effort=*/ false);
}

static bool wg_was_rekeyed(const ggml_cuda_whole_graph_ctx * wg, uint64_t uid) {
    for (size_t i = 0; i < ggml_cuda_whole_graph_ctx::REKEYED_RING_SIZE; ++i) {
        if (wg->rekeyed_uids[i] == uid) {
            return true;
        }
    }
    return false;
}

static void wg_note_rekeyed(ggml_cuda_whole_graph_ctx * wg, uint64_t old_uid) {
    if (old_uid == 0) {
        return;
    }
    wg->rekeyed_uids[wg->rekeyed_pos] = old_uid;
    wg->rekeyed_pos = (wg->rekeyed_pos + 1) % ggml_cuda_whole_graph_ctx::REKEYED_RING_SIZE;
}

static void wg_invalidate_locked(ggml_cuda_whole_graph_ctx * wg) {
    std::memset(wg->rekeyed_uids, 0, sizeof(wg->rekeyed_uids));
    wg->rekeyed_pos = 0;
    if (wg->cache.empty()) {
        return;
    }
    wg_sync_all_streams(wg);
    for (auto & e : wg->cache) {
        wg_destroy_entry_graphs(wg, e);
    }
    wg->cache.clear();
}

static bool wg_donor_structure_matches(
        const ggml_cuda_whole_graph_entry  & e,
        const ggml_cgraph                  * logical_cgraph,
        ggml_cgraph * const * const        * subgraphs_per_dev,
        const uint8_t                      * post_allreduce,
        const uint8_t                      * pre_gather,
        const int                          * fuse_skip,
        size_t                               n_backends,
        size_t                               n_subgraphs) {
    if (e.n_nodes != logical_cgraph->n_nodes ||
        e.n_subgraphs != n_subgraphs ||
        (int) e.logical_nodes.size() != logical_cgraph->n_nodes ||
        e.subgraph_n_nodes.size() != n_backends * n_subgraphs ||
        e.post_allreduce.size() != n_subgraphs ||
        e.pre_gather.size() != n_subgraphs ||
        e.fuse_skip.size() != n_subgraphs) {
        return false;
    }
    for (size_t i = 0; i < n_subgraphs; ++i) {
        const int fs = fuse_skip != nullptr ? fuse_skip[i] : 0;
        if (e.post_allreduce[i] != post_allreduce[i] ||
            e.pre_gather[i] != pre_gather[i] ||
            e.fuse_skip[i] != fs) {
            return false;
        }
    }
    for (int i = 0; i < logical_cgraph->n_nodes; ++i) {
        const ggml_tensor * t = logical_cgraph->nodes[i];
        if (e.logical_nodes[i].op != t->op || e.logical_nodes[i].type != t->type ||
            e.logical_nodes[i].mm_prov != wg_mm_node_prov(t)) {
            return false;
        }
    }
    size_t sg_node_idx = 0;
    for (size_t j = 0; j < n_backends; ++j) {
        for (size_t i = 0; i < n_subgraphs; ++i) {
            const ggml_cgraph * sg = subgraphs_per_dev[j][i];
            const int nn = sg != nullptr ? sg->n_nodes : 0;
            if (e.subgraph_n_nodes[j * n_subgraphs + i] != nn ||
                sg_node_idx + (size_t) nn > e.subgraph_nodes.size()) {
                return false;
            }
            for (int k = 0; k < nn; ++k) {
                const ggml_tensor * sn = sg->nodes[k];
                const wg_node_snapshot & snap = e.subgraph_nodes[sg_node_idx++];
                if (snap.op != sn->op || snap.type != sn->type ||
                    snap.mm_prov != wg_mm_node_prov(sn)) {
                    return false;
                }
            }
        }
    }
    return sg_node_idx == e.subgraph_nodes.size();
}

// Conservative upper bound on additional temporary scratch bytes that could be needed when
// a donor-matched graph grows tensor dimensions (e.g. KV-pad growth or simultaneous K/V FP16
// conversion buffers proportional to src tensor elements, plus >= 12.5% allocator look-ahead
// overhead). Returns SIZE_MAX on overflow/saturation so the caller rejects donor skip-warmup.
static size_t wg_donor_growth_scratch_bytes(
        const ggml_cuda_whole_graph_entry & e,
        const ggml_cgraph                 * logical_cgraph,
        bool                                sum_across_nodes) {
    constexpr size_t cap = (size_t) 1 << 34; // 16 GiB saturation cap -> reject donor capture
    auto add_sat = [&](size_t a, size_t b, bool & overflow) -> size_t {
        if (overflow || a > cap || b > cap || a > cap - b) {
            overflow = true;
            return SIZE_MAX;
        }
        return a + b;
    };
    auto mul_with_overhead = [&](size_t bytes, bool & overflow) -> size_t {
        // Legacy pool allocates 1.05x rounded up to 256 B; add 12.5% (+ 4 KiB) to strictly bound it.
        return add_sat(add_sat(bytes, bytes >> 3, overflow), 4096u, overflow);
    };

    bool overflow            = false;
    size_t sum_out_growth    = 0;
    size_t max_node_src_conv = 0;

    for (int i = 0; i < logical_cgraph->n_nodes && i < (int) e.logical_nodes.size(); ++i) {
        const ggml_tensor * t = logical_cgraph->nodes[i];
        const wg_node_snapshot & s = e.logical_nodes[i];
        const int64_t new_ne = ggml_nelements(t);
        const int64_t old_ne = s.ne[0] * s.ne[1] * s.ne[2] * s.ne[3];
        if (new_ne > old_ne) {
            const uint64_t diff_ne = (uint64_t) (new_ne - old_ne);
            if (diff_ne > cap / sizeof(float)) {
                return SIZE_MAX;
            }
            const size_t diff_bytes = mul_with_overhead((size_t) diff_ne * sizeof(float), overflow);
            sum_out_growth = add_sat(sum_out_growth, diff_bytes, overflow);
            if (overflow) {
                return SIZE_MAX;
            }
        }
        // Within a single node (e.g. FLASH_ATTN_EXT), all growing sources (K and V) can require
        // concurrent conversion buffers; sum them for the node.
        size_t node_src_bytes = 0;
        for (int k = 0; k < GGML_MAX_SRC; ++k) {
            const ggml_tensor * src = t->src[k];
            if (src == nullptr) {
                continue;
            }
            const int64_t new_sne = ggml_nelements(src);
            const int64_t old_sne = s.src_ne[k][0] * s.src_ne[k][1] * s.src_ne[k][2] * s.src_ne[k][3];
            if (new_sne > old_sne) {
                if ((uint64_t) new_sne > cap / sizeof(float)) {
                    return SIZE_MAX;
                }
                const size_t full_bytes = mul_with_overhead((size_t) new_sne * sizeof(float), overflow);
                node_src_bytes = add_sat(node_src_bytes, full_bytes, overflow);
                if (overflow) {
                    return SIZE_MAX;
                }
            }
        }
        // Under runtime VMM, sequential nodes reuse the stack pool (max across nodes); under the
        // legacy pool, undersized cached buffers can accumulate across sequential nodes, so sum.
        if (sum_across_nodes) {
            max_node_src_conv = add_sat(max_node_src_conv, node_src_bytes, overflow);
            if (overflow) {
                return SIZE_MAX;
            }
        } else {
            max_node_src_conv = std::max(max_node_src_conv, node_src_bytes);
        }
    }

    const size_t total = add_sat(sum_out_growth, max_node_src_conv, overflow);
    return overflow ? SIZE_MAX : total;
}

static bool wg_devices_have_capture_headroom(
        const ggml_cuda_whole_graph_ctx   * wg,
        const ggml_cuda_whole_graph_entry & donor,
        const ggml_cgraph                 * logical_cgraph) {
    const ggml_cuda_device_guard dev_guard;
    static const size_t min_free_bytes = (size_t) std::max(0, wg_env_int("GGML_CUDA_GRAPH_FAST_RECAPTURE_MIN_FREE_MIB", 256)) << 20;
    bool all_vmm = true;
#if defined(GGML_USE_VMM)
    for (int dev : wg->devices) {
        if (!ggml_cuda_info().devices[dev].vmm) {
            all_vmm = false;
            break;
        }
    }
#else
    all_vmm = false;
#endif
    const size_t growth_bytes = wg_donor_growth_scratch_bytes(donor, logical_cgraph, /*sum_across_nodes=*/ !all_vmm);
    if (growth_bytes == SIZE_MAX || growth_bytes > SIZE_MAX - min_free_bytes) {
        return false;
    }
    const size_t req_free = min_free_bytes + growth_bytes;
    if (req_free == 0) {
        return true;
    }
    for (int dev : wg->devices) {
        ggml_cuda_set_device(dev);
        size_t free_b  = 0;
        size_t total_b = 0;
        const cudaError_t err = cudaMemGetInfo(&free_b, &total_b);
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        int phys_dev = dev;
        (void) cudaGetDevice(&phys_dev);
        ggml_cuda_win_nvml_clamp_free(phys_dev, &free_b);
        if (free_b < req_free) {
            return false;
        }
    }
    return true;
}

static bool wg_snapshot_matches(
        const ggml_cuda_whole_graph_entry  & e,
        const ggml_cgraph                  * logical_cgraph,
        ggml_cgraph * const * const        * subgraphs_per_dev,
        const uint8_t                      * post_allreduce,
        const uint8_t                      * pre_gather,
        const int                          * fuse_skip,
        size_t                               n_backends,
        size_t                               n_subgraphs) {
    if (e.n_nodes != logical_cgraph->n_nodes ||
        e.n_subgraphs != n_subgraphs ||
        (int) e.logical_nodes.size() != logical_cgraph->n_nodes ||
        e.subgraph_n_nodes.size() != n_backends * n_subgraphs ||
        e.post_allreduce.size() != n_subgraphs ||
        e.pre_gather.size() != n_subgraphs ||
        e.fuse_skip.size() != n_subgraphs) {
        return false;
    }

    for (size_t i = 0; i < n_subgraphs; ++i) {
        const int fs = fuse_skip != nullptr ? fuse_skip[i] : 0;
        if (e.post_allreduce[i] != post_allreduce[i] ||
            e.pre_gather[i] != pre_gather[i] ||
            e.fuse_skip[i] != fs) {
            return false;
        }
    }

    for (int i = 0; i < logical_cgraph->n_nodes; ++i) {
        if (!wg_node_matches(e.logical_nodes[i], logical_cgraph->nodes[i])) {
            return false;
        }
    }

    size_t sg_node_idx = 0;
    for (size_t j = 0; j < n_backends; ++j) {
        for (size_t i = 0; i < n_subgraphs; ++i) {
            const ggml_cgraph * sg = subgraphs_per_dev[j][i];
            const int nn = sg != nullptr ? sg->n_nodes : 0;
            if (e.subgraph_n_nodes[j * n_subgraphs + i] != nn ||
                sg_node_idx + (size_t) nn > e.subgraph_nodes.size()) {
                return false;
            }
            for (int k = 0; k < nn; ++k) {
                if (!wg_node_matches(e.subgraph_nodes[sg_node_idx++], sg->nodes[k])) {
                    return false;
                }
            }
        }
    }
    return sg_node_idx == e.subgraph_nodes.size();
}

static void wg_snapshot_update(
        ggml_cuda_whole_graph_entry        & e,
        const ggml_cgraph                  * logical_cgraph,
        ggml_cgraph * const * const        * subgraphs_per_dev,
        const uint8_t                      * post_allreduce,
        const uint8_t                      * pre_gather,
        const int                          * fuse_skip,
        size_t                               n_backends,
        size_t                               n_subgraphs) {
    e.n_nodes     = logical_cgraph->n_nodes;
    e.n_subgraphs = n_subgraphs;
    e.logical_nodes.resize((size_t) logical_cgraph->n_nodes);
    e.logical_mm_watch.clear();
    e.subgraph_mm_watch.clear();
    for (int i = 0; i < logical_cgraph->n_nodes; ++i) {
        e.logical_nodes[i] = wg_snapshot_node(logical_cgraph->nodes[i]);
        const ggml_op op = logical_cgraph->nodes[i]->op;
        if (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID) {
            e.logical_mm_watch.emplace_back(i, e.logical_nodes[i].mm_prov);
        }
    }
    e.post_allreduce.assign(post_allreduce, post_allreduce + n_subgraphs);
    e.pre_gather.assign(pre_gather, pre_gather + n_subgraphs);
    e.fuse_skip.resize(n_subgraphs);
    for (size_t i = 0; i < n_subgraphs; ++i) {
        e.fuse_skip[i] = fuse_skip != nullptr ? fuse_skip[i] : 0;
    }

    size_t total_sg_nodes = 0;
    e.subgraph_n_nodes.resize(n_backends * n_subgraphs);
    for (size_t j = 0; j < n_backends; ++j) {
        for (size_t i = 0; i < n_subgraphs; ++i) {
            const ggml_cgraph * sg = subgraphs_per_dev[j][i];
            const int nn = sg != nullptr ? sg->n_nodes : 0;
            e.subgraph_n_nodes[j * n_subgraphs + i] = nn;
            total_sg_nodes += (size_t) nn;
        }
    }
    e.subgraph_nodes.clear();
    e.subgraph_nodes.reserve(total_sg_nodes);
    for (size_t j = 0; j < n_backends; ++j) {
        for (size_t i = 0; i < n_subgraphs; ++i) {
            const ggml_cgraph * sg = subgraphs_per_dev[j][i];
            const int nn = sg != nullptr ? sg->n_nodes : 0;
            for (int k = 0; k < nn; ++k) {
                const wg_node_snapshot snap = wg_snapshot_node(sg->nodes[k]);
                e.subgraph_nodes.push_back(snap);
                const ggml_op op = sg->nodes[k]->op;
                if (op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID) {
                    e.subgraph_mm_watch.push_back({ j, i, k, snap.mm_prov });
                }
            }
        }
    }
    e.mm_watch_valid = true;
}

static bool wg_mm_prov_watch_matches(
        const ggml_cuda_whole_graph_entry & e,
        const ggml_cgraph                 * logical_cgraph,
        ggml_cgraph * const * const       * subgraphs_per_dev,
        size_t                              n_backends,
        size_t                              n_subgraphs) {
    if (!e.mm_watch_valid) {
        return false;
    }
    for (const auto & item : e.logical_mm_watch) {
        if (item.first < 0 || item.first >= logical_cgraph->n_nodes ||
                wg_mm_node_prov(logical_cgraph->nodes[item.first]) != item.second) {
            return false;
        }
    }
    for (const auto & item : e.subgraph_mm_watch) {
        if (item.dev_idx >= n_backends || item.sg_idx >= n_subgraphs) {
            return false;
        }
        const ggml_cgraph * sg = subgraphs_per_dev[item.dev_idx][item.sg_idx];
        if (sg == nullptr || item.node_idx < 0 || item.node_idx >= sg->n_nodes ||
                wg_mm_node_prov(sg->nodes[item.node_idx]) != item.prov) {
            return false;
        }
    }
    return true;
}

static bool wg_snapshot_matches_and_update(
        ggml_cuda_whole_graph_entry        & e,
        const ggml_cgraph                  * logical_cgraph,
        ggml_cgraph * const * const        * subgraphs_per_dev,
        const uint8_t                      * post_allreduce,
        const uint8_t                      * pre_gather,
        const int                          * fuse_skip,
        size_t                               n_backends,
        size_t                               n_subgraphs) {
    if (wg_snapshot_matches(e, logical_cgraph, subgraphs_per_dev,
                            post_allreduce, pre_gather, fuse_skip,
                            n_backends, n_subgraphs)) {
        return true;
    }
    wg_snapshot_update(e, logical_cgraph, subgraphs_per_dev,
                       post_allreduce, pre_gather, fuse_skip,
                       n_backends, n_subgraphs);
    return false;
}

static bool wg_devices_replay_safe(ggml_cuda_whole_graph_ctx * wg) {
    if (ggml_cuda_whole_graph_kv_stream_active() || ggml_cuda_whole_graph_aux_disallowed()) {
        return false;
    }
    for (size_t j = 0; j < wg->backends.size(); ++j) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(wg->backends[j]->context);
        if (cuda_ctx == nullptr || cuda_ctx->scratch_borrowed) {
            return false;
        }
        if (ggml_cuda_info().devices[wg->devices[j]].cc < GGML_CUDA_CC_VOLTA) {
            return false;
        }
        if (ggml_cuda_moe_cache_device_capture_generation(wg->devices[j]) != 0) {
            return false;
        }
        if (ggml_cuda_whole_graph_has_shared_blas(wg->backends[j])) {
            return false;
        }
    }
    return true;
}

static bool wg_ar_pipeline_capture_safe(const ggml_cuda_ar_pipeline * p) {
    if (p == nullptr) {
        return false;
    }
    if (ggml_cuda_ar_pipeline_error(p) != 0) {
        return false;
    }
    const bool p2p_sized  = ggml_cuda_ar_pipeline_is_p2p_sized(p);
    const bool has_mapped = ggml_cuda_ar_pipeline_is_mapped(p) && !ggml_cuda_ar_pipeline_is_q8(p);
    if (ggml_cuda_ar_pipeline_is_tag3(p) ||
        ggml_cuda_ar_pipeline_is_fuse_add(p) ||
        (p2p_sized && !has_mapped)) {
        return false;
    }
    const bool has_p2p      = ggml_cuda_ar_pipeline_is_p2p(p) && !p2p_sized;
    const bool has_lockstep = ggml_cuda_ar_pipeline_is_lockstep(p);
    return has_mapped || has_p2p || has_lockstep;
}

static int64_t wg_effective_batch_rows(const ggml_cgraph * cgraph) {
    // Prefer the first projection weight MUL_MAT / MUL_MAT_ID with K > 16 so small hyper-connection
    // stream-mixing weights (e.g. [3] x [3, n_embd, T]) do not report n_embd * T rows on decode steps.
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if ((n->op == GGML_OP_MUL_MAT || n->op == GGML_OP_MUL_MAT_ID) &&
                n->src[0] != nullptr && n->src[1] != nullptr &&
                n->src[0]->ne[0] > 16 &&
                n->src[0]->buffer != nullptr &&
                ggml_backend_buffer_get_usage(n->src[0]->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            return n->op == GGML_OP_MUL_MAT_ID ? n->src[1]->ne[2] : n->src[1]->ne[1] * n->src[1]->ne[2] * n->src[1]->ne[3];
        }
    }
    const int64_t r = ggml_cuda_whole_graph_batch_rows(cgraph);
    if (r >= 0) {
        return r;
    }
    // Fallback for graphs without GGML_BACKEND_BUFFER_USAGE_WEIGHTS (e.g. synthetic test graphs).
    int64_t max_r = 0;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (n->op == GGML_OP_MUL_MAT && n->src[1] != nullptr) {
            max_r = std::max(max_r, n->src[1]->ne[1] * n->src[1]->ne[2] * n->src[1]->ne[3]);
        } else if (n->op == GGML_OP_MUL_MAT_ID && n->src[1] != nullptr) {
            max_r = std::max(max_r, n->src[1]->ne[2]);
        } else if (n->op == GGML_OP_ADD) {
            max_r = std::max(max_r, ggml_nrows(n));
        }
    }
    return max_r;
}

struct wg_ar_plan {
    bool ok              = false;
    bool allow_fuse_norm = true;
    int  n_total_ar      = 0;
    int  n_ring3_ar      = 0;
};

static wg_ar_plan wg_plan_allreduces(
        const ggml_cuda_ar_pipeline        * p,
        ggml_cgraph * const * const        * subgraphs_per_dev,
        const uint8_t                      * post_allreduce,
        const uint8_t                      * pre_gather,
        const int                          * fuse_skip,
        size_t                               n_subgraphs) {
    wg_ar_plan plan{};
    const bool p2p_sized      = ggml_cuda_ar_pipeline_is_p2p_sized(p);
    const size_t p2p_min_b    = p2p_sized ? ggml_cuda_ar_pipeline_p2p_min_bytes(p) : 0;
    const bool use_mapped_reg = ggml_cuda_ar_pipeline_is_mapped(p) &&
                                (!ggml_cuda_ar_pipeline_is_p2p(p) || p2p_sized) &&
                                !ggml_cuda_ar_pipeline_is_lockstep(p);
    const size_t buf_bytes      = ggml_cuda_ar_pipeline_buf_bytes(p);
    const size_t copy_threshold = ggml_cuda_ar_pipeline_copy_threshold(p);

    int n_total_ar = 0;
    int n_fn_ar    = 0;

    for (size_t i = 0; i < n_subgraphs; ++i) {
        if (pre_gather[i] != 0) {
            return plan; // pre_gather synchronizes host; cannot capture
        }
        if (post_allreduce[i] == 0) {
            continue;
        }
        const ggml_cgraph * sg0 = subgraphs_per_dev[0][i];
        const ggml_cgraph * sg1 = subgraphs_per_dev[1][i];
        if (sg0 == nullptr || sg1 == nullptr || sg0->n_nodes <= 0 || sg1->n_nodes <= 0) {
            return plan;
        }
        ggml_tensor * t0 = sg0->nodes[sg0->n_nodes - 1];
        ggml_tensor * t1 = sg1->nodes[sg1->n_nodes - 1];
        if (t0 == nullptr || t1 == nullptr || !ggml_is_contiguous(t0) || !ggml_is_contiguous(t1)) {
            return plan;
        }
        // Match all internal AllReduce dispatcher preconditions (type, count, data, 16-byte alignment).
        if (t0->type != t1->type ||
            (t0->type != GGML_TYPE_F32 && t0->type != GGML_TYPE_F16 && t0->type != GGML_TYPE_BF16)) {
            return plan;
        }
        const int64_t ne0 = ggml_nelements(t0);
        const int64_t ne1 = ggml_nelements(t1);
        if (ne0 <= 0 || ne0 != ne1 || t0->data == nullptr || t1->data == nullptr) {
            return plan;
        }
        if (((reinterpret_cast<uintptr_t>(t0->data) | reinterpret_cast<uintptr_t>(t1->data)) & 0xFu) != 0) {
            return plan;
        }
        const size_t nbytes = ggml_nbytes(t0);
        // Require nbytes < copy_threshold so warmup (eager) and capture use the exact same chunked kernel path.
        if (copy_threshold > 0 && nbytes >= copy_threshold) {
            return plan;
        }
        // In P2P=3 sized + mapped mode, every captured boundary must stay below p2p_min_bytes (mapped host path).
        if (p2p_sized && p2p_min_b > 0 && nbytes >= p2p_min_b) {
            return plan;
        }
        // For 3-slot lockstep/P2P, require single-chunk AR so capture_idx matches 1:1 with boundaries.
        if (!use_mapped_reg && nbytes > buf_bytes) {
            return plan;
        }
        n_total_ar++;

        const int fs = fuse_skip != nullptr ? fuse_skip[i] : 0;
        if ((fs == 5 || fs == 6) && ggml_cuda_ar_pipeline_is_fuse_norm(p) && i + 1 < n_subgraphs) {
            const ggml_cgraph * nx0 = subgraphs_per_dev[0][i + 1];
            const ggml_cgraph * nx1 = subgraphs_per_dev[1][i + 1];
            if (nx0 != nullptr && nx1 != nullptr && nx0->n_nodes >= fs && nx1->n_nodes >= fs) {
                ggml_tensor * partials[2]    = { t0, t1 };
                ggml_tensor * rms_posts[2]   = { nx0->nodes[0], nx1->nodes[0] };
                ggml_tensor * mul1_0         = nx0->nodes[1];
                ggml_tensor * mul1_1         = nx1->nodes[1];
                ggml_tensor * add_0          = nx0->nodes[2];
                ggml_tensor * add_1          = nx1->nodes[2];
                ggml_tensor * mul2_0         = nx0->nodes[fs - 1];
                ggml_tensor * mul2_1         = nx1->nodes[fs - 1];
                ggml_tensor * gammas_post[2] = {
                    mul1_0->src[0] == rms_posts[0] ? mul1_0->src[1] : mul1_0->src[0],
                    mul1_1->src[0] == rms_posts[1] ? mul1_1->src[1] : mul1_1->src[0],
                };
                ggml_tensor * residuals[2] = {
                    add_0->src[0] == mul1_0 ? add_0->src[1] : add_0->src[0],
                    add_1->src[0] == mul1_1 ? add_1->src[1] : add_1->src[0],
                };
                ggml_tensor * out_scales[2] = {
                    fs == 6 ? (nx0->nodes[3]->src[0] == add_0 ? nx0->nodes[3]->src[1] : nx0->nodes[3]->src[0]) : nullptr,
                    fs == 6 ? (nx1->nodes[3]->src[0] == add_1 ? nx1->nodes[3]->src[1] : nx1->nodes[3]->src[0]) : nullptr,
                };
                ggml_tensor * res_dsts[2]  = { nx0->nodes[fs - 3], nx1->nodes[fs - 3] };
                ggml_tensor * rms_pres[2]  = { nx0->nodes[fs - 2], nx1->nodes[fs - 2] };
                ggml_tensor * gammas_pre[2] = {
                    mul2_0->src[0] == rms_pres[0] ? mul2_0->src[1] : mul2_0->src[0],
                    mul2_1->src[0] == rms_pres[1] ? mul2_1->src[1] : mul2_1->src[0],
                };
                ggml_tensor * norm_dsts[2] = { mul2_0, mul2_1 };
                if (ggml_cuda_ar_sandwich_norm_fits(
                        p, partials, gammas_post, residuals, out_scales, res_dsts, rms_posts, rms_pres, gammas_pre, norm_dsts)) {
                    n_fn_ar++;
                }
            }
        } else if (fs == 3 && ggml_cuda_ar_pipeline_is_fuse_norm(p) && i + 1 < n_subgraphs) {
            const ggml_cgraph * nx0 = subgraphs_per_dev[0][i + 1];
            const ggml_cgraph * nx1 = subgraphs_per_dev[1][i + 1];
            if (nx0 != nullptr && nx1 != nullptr && nx0->n_nodes >= 3 && nx1->n_nodes >= 3) {
                ggml_tensor * partials[2]  = { t0, t1 };
                ggml_tensor * res_dsts[2]  = { nx0->nodes[0], nx1->nodes[0] };
                ggml_tensor * rms_norms[2] = { nx0->nodes[1], nx1->nodes[1] };
                ggml_tensor * norm_dsts[2] = { nx0->nodes[2], nx1->nodes[2] };
                ggml_tensor * residuals[2] = {
                    res_dsts[0]->src[0] == partials[0] ? res_dsts[0]->src[1] : res_dsts[0]->src[0],
                    res_dsts[1]->src[0] == partials[1] ? res_dsts[1]->src[1] : res_dsts[1]->src[0],
                };
                ggml_tensor * gammas[2] = {
                    norm_dsts[0]->src[0] == rms_norms[0] ? norm_dsts[0]->src[1] : norm_dsts[0]->src[0],
                    norm_dsts[1]->src[0] == rms_norms[1] ? norm_dsts[1]->src[1] : norm_dsts[1]->src[0],
                };
                if (ggml_cuda_ar_fuse_norm_fits(p, partials, residuals, res_dsts, rms_norms, gammas, norm_dsts)) {
                    n_fn_ar++;
                }
            }
        }
    }

    plan.n_total_ar      = n_total_ar;
    plan.allow_fuse_norm = true;

    if (use_mapped_reg) {
        if (n_fn_ar == 1) {
            // 3-slot ring requires n_ar >= 2 for replay safety; fall back to mapped AR + unfused norm for 1-AR graphs.
            plan.allow_fuse_norm = false;
            plan.n_ring3_ar      = 0;
        } else {
            plan.n_ring3_ar = n_fn_ar;
        }
    } else {
        if (n_total_ar == 1) {
            return plan; // cannot safely capture a single 3-slot AR into a replayable graph
        }
        plan.n_ring3_ar = n_total_ar;
    }

    plan.ok = true;
    return plan;
}

#endif // GGML_CUDA_WHOLE_GRAPH_SUPPORTED

} // namespace

bool ggml_cuda_whole_graph_enabled() {
#if !GGML_CUDA_WHOLE_GRAPH_SUPPORTED
    return false;
#else
    if (ggml_cuda_graphs_disabled_by_env()) {
        return false;
    }
    static const bool enabled = wg_env_int("GGML_CUDA_WHOLE_GRAPH", 0) != 0;
    return enabled;
#endif
}

int ggml_cuda_whole_graph_max_rows() {
    static const int max_rows = [] {
        int lim = std::max(1, wg_env_int("GGML_CUDA_WHOLE_GRAPH_MAX_ROWS", 32));
        const int global_max = wg_env_int("GGML_CUDA_GRAPH_MAX_ROWS", 0);
        if (global_max > 0 && global_max < lim) {
            lim = global_max;
        }
        return lim;
    }();
    return max_rows;
}

int ggml_cuda_whole_graph_max_entries() {
    static const int max_entries = std::max(1, std::min(128, wg_env_int("GGML_CUDA_WHOLE_GRAPH_MAX", 32)));
    return max_entries;
}

bool ggml_cuda_whole_graph_log_enabled() {
    static const bool log_on = wg_env_int("GGML_CUDA_WHOLE_GRAPH_LOG", 0) != 0;
    return log_on;
}

bool ggml_cuda_whole_graph_is_capturing(int device) {
    if (device < 0 || device >= 32) {
        return false;
    }
    return (g_wg_capturing_mask & (1u << device)) != 0;
}

void ggml_cuda_whole_graph_reset_device(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        g_wg_device_reset_gen[device].fetch_add(1, std::memory_order_acq_rel);
    }
#if GGML_CUDA_WHOLE_GRAPH_SUPPORTED
    std::lock_guard<std::mutex> reg_lock(g_wg_registry_mtx);
    for (ggml_cuda_whole_graph_ctx * wg : g_wg_registry) {
        bool touches = false;
        for (int d : wg->devices) {
            if (d == device) {
                touches = true;
                break;
            }
        }
        if (touches) {
            std::lock_guard<std::mutex> lock(wg->mtx);
            wg_invalidate_locked(wg);
        }
    }
#endif
}

void ggml_cuda_whole_graph_note_device_pool_evict(int device) {
    if (device >= 0 && device < GGML_CUDA_MAX_DEVICES) {
        g_wg_device_reset_gen[device].fetch_add(1, std::memory_order_acq_rel);
    }
}

bool ggml_cuda_whole_graph_has_active_graphs(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    return g_wg_device_active_graphs[device].load(std::memory_order_acquire) > 0;
}

int ggml_cuda_whole_graph_active_graph_count(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return 0;
    }
    return g_wg_device_active_graphs[device].load(std::memory_order_acquire);
}

uint64_t ggml_cuda_whole_graph_replay_count() {
    return g_wg_replays.load(std::memory_order_relaxed);
}

uint64_t ggml_cuda_whole_graph_capture_count() {
    return g_wg_captures.load(std::memory_order_relaxed);
}

uint64_t ggml_cuda_whole_graph_exec_update_count() {
    return g_wg_exec_updates.load(std::memory_order_relaxed);
}

void ggml_cuda_whole_graph_reset_counts() {
    g_wg_replays.store(0, std::memory_order_relaxed);
    g_wg_captures.store(0, std::memory_order_relaxed);
    g_wg_exec_updates.store(0, std::memory_order_relaxed);
}

void ggml_cuda_whole_graph_test_inject_fail(int mode) {
    g_wg_test_inject_fail.store(mode, std::memory_order_release);
}

void * ggml_backend_cuda_whole_graph_init(
        ggml_backend_t * backends,
        size_t           n_backends,
        void           * comm_ctx) {
#if !GGML_CUDA_WHOLE_GRAPH_SUPPORTED
    GGML_UNUSED_VARS(backends, n_backends, comm_ctx);
    return nullptr;
#else
    if (!ggml_cuda_whole_graph_enabled() || backends == nullptr || n_backends != 2 || comm_ctx == nullptr) {
        return nullptr;
    }
    ggml_cuda_ar_pipeline * ar_p = ggml_cuda_whole_graph_get_ar_pipeline(comm_ctx);
    if (!wg_ar_pipeline_capture_safe(ar_p)) {
        GGML_LOG_WARN("%s: [WHOLEGRAPH] disabled: AllReduce pipeline is not capture-safe "
                      "(requires mapped, lockstep, or non-sized P2P AllReduce)\n", __func__);
        return nullptr;
    }

    auto * wg = new ggml_cuda_whole_graph_ctx{};
    wg->backends.assign(backends, backends + n_backends);
    wg->devices.reserve(n_backends);
    for (size_t j = 0; j < n_backends; ++j) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[j]->context);
        wg->devices.push_back(cuda_ctx->device);
        if (cuda_ctx->device >= 0 && cuda_ctx->device < GGML_CUDA_MAX_DEVICES) {
            wg->dev_reset_seen[cuda_ctx->device] =
                g_wg_device_reset_gen[cuda_ctx->device].load(std::memory_order_acquire);
        }
    }
    wg->comm_ctx     = comm_ctx;
    wg->max_entries  = ggml_cuda_whole_graph_max_entries();
    wg->max_rows     = ggml_cuda_whole_graph_max_rows();
    wg->warmup_calls = std::max(2, wg_env_int("GGML_CUDA_GRAPH_WARMUP", 2));

    {
        std::lock_guard<std::mutex> reg_lock(g_wg_registry_mtx);
        g_wg_registry.push_back(wg);
    }

    GGML_LOG_WARN("%s: [WHOLEGRAPH] armed for %zu GPUs (max_rows=%d, cache=%d, warmup=%d, mapped=%d, p2p=%d, lockstep=%d, fuse_norm=%d)\n",
                  __func__, n_backends, wg->max_rows, wg->max_entries, wg->warmup_calls,
                  ggml_cuda_ar_pipeline_is_mapped(ar_p) ? 1 : 0,
                  ggml_cuda_ar_pipeline_is_p2p(ar_p) ? 1 : 0,
                  ggml_cuda_ar_pipeline_is_lockstep(ar_p) ? 1 : 0,
                  ggml_cuda_ar_pipeline_is_fuse_norm(ar_p) ? 1 : 0);
    return wg;
#endif
}

void ggml_backend_cuda_whole_graph_invalidate(void * wg_ctx_v) {
#if !GGML_CUDA_WHOLE_GRAPH_SUPPORTED
    GGML_UNUSED(wg_ctx_v);
#else
    if (wg_ctx_v == nullptr) {
        return;
    }
    auto * wg = static_cast<ggml_cuda_whole_graph_ctx *>(wg_ctx_v);
    std::lock_guard<std::mutex> lock(wg->mtx);
    wg_invalidate_locked(wg);
#endif
}

void ggml_backend_cuda_whole_graph_free(void * wg_ctx_v) {
#if !GGML_CUDA_WHOLE_GRAPH_SUPPORTED
    GGML_UNUSED(wg_ctx_v);
#else
    if (wg_ctx_v == nullptr) {
        return;
    }
    auto * wg = static_cast<ggml_cuda_whole_graph_ctx *>(wg_ctx_v);
    {
        std::lock_guard<std::mutex> reg_lock(g_wg_registry_mtx);
        auto it = std::find(g_wg_registry.begin(), g_wg_registry.end(), wg);
        if (it != g_wg_registry.end()) {
            g_wg_registry.erase(it);
        }
    }
    if (ggml_cuda_whole_graph_log_enabled() || wg->stat_captures > 0 || wg->stat_exec_updates > 0) {
        GGML_LOG_INFO("%s: [WHOLEGRAPH] summary: captures=%llu exec_updates=%llu replays=%llu fallbacks=%llu revalidated=%llu\n",
                      __func__,
                      (unsigned long long) wg->stat_captures,
                      (unsigned long long) wg->stat_exec_updates,
                      (unsigned long long) wg->stat_replays,
                      (unsigned long long) wg->stat_fallbacks,
                      (unsigned long long) wg->stat_revalidated);
    }
    {
        std::lock_guard<std::mutex> lock(wg->mtx);
        wg_invalidate_locked(wg);
    }
    delete wg;
#endif
}

int ggml_backend_cuda_whole_graph_try_compute(
        void                               * wg_ctx_v,
        const struct ggml_cgraph           * logical_cgraph,
        struct ggml_cgraph * const * const * subgraphs_per_dev,
        const uint8_t                      * post_allreduce,
        const uint8_t                      * pre_gather,
        const int                          * fuse_skip,
        size_t                               n_subgraphs,
        uint64_t                             plan_reset_gen,
        uint64_t                             plan_epoch,
        uint64_t                             plan_build_gen,
        ggml_cuda_whole_graph_eval_fn_t      eval_fn,
        void                               * eval_user_data) {
#if !GGML_CUDA_WHOLE_GRAPH_SUPPORTED
    GGML_UNUSED_VARS(wg_ctx_v, logical_cgraph, subgraphs_per_dev, post_allreduce,
                     pre_gather, fuse_skip, n_subgraphs, plan_reset_gen, plan_epoch,
                     plan_build_gen, eval_fn, eval_user_data);
    return 0;
#else
    if (wg_ctx_v == nullptr || logical_cgraph == nullptr || subgraphs_per_dev == nullptr ||
        post_allreduce == nullptr || pre_gather == nullptr || eval_fn == nullptr) {
        return 0;
    }
    auto * wg = static_cast<ggml_cuda_whole_graph_ctx *>(wg_ctx_v);
    std::lock_guard<std::mutex> wg_lock(wg->mtx);
    const ggml_cuda_device_guard dev_guard;
    const size_t n_backends = wg->backends.size();

    if (n_subgraphs <= 1 || logical_cgraph->uid == 0 || logical_cgraph->n_nodes <= 0 ||
        ggml_cuda_q4k_xor8_any_enabled()) {
        return 0;
    }

    // Invalidate all cached graphs if a meta buffer was freed (plan_reset_gen), gather buffers
    // moved (plan_epoch), or any device underwent ggml_backend_cuda_graph_reset(_stream)/reset_scratch.
    // Benign stc_compute host-container rotations do NOT free device memory and are handled per-entry
    // via full snapshot revalidation when plan_build_gen changes.
    bool dev_reset = false;
    for (int d : wg->devices) {
        if (d >= 0 && d < GGML_CUDA_MAX_DEVICES) {
            const uint64_t cur = g_wg_device_reset_gen[d].load(std::memory_order_acquire);
            if (cur != wg->dev_reset_seen[d]) {
                wg->dev_reset_seen[d] = cur;
                dev_reset = true;
            }
        }
    }
    if (dev_reset || plan_reset_gen != wg->plan_reset_seen || plan_epoch != wg->plan_epoch_seen) {
        wg_invalidate_locked(wg);
        wg->plan_reset_seen = plan_reset_gen;
        wg->plan_epoch_seen = plan_epoch;
    }

    // Check per-device replay safety (MoE host cache, KV stream, borrowed scratch, shared blas, op_times).
    if (!wg_devices_replay_safe(wg)) {
        if (!wg->cache.empty()) {
            wg_invalidate_locked(wg);
        }
        wg->stat_fallbacks++;
        return 0;
    }

    ggml_cuda_ar_pipeline * ar_p = ggml_cuda_whole_graph_get_ar_pipeline(wg->comm_ctx);
    if (!wg_ar_pipeline_capture_safe(ar_p)) {
        if (!wg->cache.empty()) {
            wg_invalidate_locked(wg);
        }
        wg->stat_fallbacks++;
        return 0;
    }

    const uint64_t q8p_gen = ggml_cuda_whole_graph_q8p_gen();
    // GGML_CUDA_Q8P: graph_compute skips this inside our capture, and a replay never gets there
    ggml_cuda_q8p_restore_for_graph(logical_cgraph);

    const uint64_t uid     = logical_cgraph->uid;
    wg->tick++;

    // O(1) lookup in small LRU cache (<= 32 entries).
    ggml_cuda_whole_graph_entry * entry = nullptr;
    ggml_cuda_whole_graph_entry * lru   = nullptr;
    for (auto & e : wg->cache) {
        if (e.uid == uid) {
            entry = &e;
            break;
        }
        if (lru == nullptr || e.last_use < lru->last_use) {
            lru = &e;
        }
    }

    // Fast path: already captured and still valid -> 1 cudaGraphLaunch per card!
    if (entry != nullptr && entry->captured) {
        const bool p2p_still_ok = !entry->captured_p2p || ggml_cuda_ar_pipeline_is_p2p(ar_p);
        bool valid = p2p_still_ok &&
                     entry->q8p_gen == q8p_gen &&
                     entry->n_nodes == logical_cgraph->n_nodes &&
                     entry->n_subgraphs == n_subgraphs &&
                     wg_mm_prov_watch_matches(*entry, logical_cgraph, subgraphs_per_dev, n_backends, n_subgraphs);
        if (valid && entry->plan_build_gen != plan_build_gen) {
            // Host plan was rebuilt (e.g. after a benign stc_compute rotation); verify logical graph,
            // per-device subgraph tensors (including leaf/source layouts), compat, and AR plan are
            // unchanged before reusing the captured graph.
            const wg_ar_plan ar_plan = wg_plan_allreduces(
                ar_p, subgraphs_per_dev, post_allreduce, pre_gather, fuse_skip, n_subgraphs);
            valid = ar_plan.ok &&
                    ar_plan.allow_fuse_norm == entry->allow_fuse_norm &&
                    ar_plan.n_ring3_ar == entry->n_ring3_ar &&
                    wg_snapshot_matches(*entry, logical_cgraph, subgraphs_per_dev,
                                        post_allreduce, pre_gather, fuse_skip,
                                        n_backends, n_subgraphs);
            if (valid) {
                for (size_t j = 0; j < n_backends && valid; ++j) {
                    ggml_cuda_set_device(wg->devices[j]);
                    for (size_t i = 0; i < n_subgraphs; ++i) {
                        if (!ggml_cuda_whole_graph_check_compat(subgraphs_per_dev[j][i])) {
                            valid = false;
                            break;
                        }
                    }
                }
            }
            if (valid) {
                entry->plan_build_gen = plan_build_gen;
                wg->stat_revalidated++;
            }
        }
        if (valid) {
            // Flush staged host-to-device uploads on all cards BEFORE launching graphs.
            for (size_t j = 0; j < n_backends; ++j) {
                ggml_cuda_set_device(wg->devices[j]);
                ggml_cuda_whole_graph_upload_flush(wg->backends[j]);
            }
            if (entry->n_ring3_ar >= 2) {
                ggml_cuda_ar_lockstep_note_graph_replay(ar_p, entry->n_ring3_ar);
            }
            for (size_t j = 0; j < n_backends; ++j) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(wg->backends[j]->context);
                ggml_cuda_set_device(wg->devices[j]);
                CUDA_CHECK(cudaGraphLaunch(entry->execs[j], cuda_ctx->stream()));
            }
            entry->last_use = wg->tick;
            wg->stat_replays++;
            g_wg_replays.fetch_add(1, std::memory_order_relaxed);
            return 1;
        }
        // Generation, plan build, or shape changed for this UID: drop stale capture and re-warmup.
        wg_sync_all_streams(wg);
        wg_destroy_entry_graphs(wg, *entry);
        entry->uid = uid;
    }

    if (entry != nullptr && entry->disabled && entry->plan_build_gen == plan_build_gen) {
        return 0;
    }

    // Batch-row guard: skip prefill batches (> max_rows) so they stay on the eager/copy-engine path.
    const int64_t batch_rows = wg_effective_batch_rows(logical_cgraph);
    if (batch_rows > (int64_t) wg->max_rows) {
        return 0;
    }

    // Plan AllReduce boundaries (checks pre_gather, alignment, copy_threshold, chunk sizes, fuse_norm/sandwich eligibility).
    const wg_ar_plan ar_plan = wg_plan_allreduces(
        ar_p, subgraphs_per_dev, post_allreduce, pre_gather, fuse_skip, n_subgraphs);

    // Check for an eligible topology-matching captured donor (e.g. previous 256-token KV-pad UID
    // of the same decode width) so we can update its cudaGraphExec_t in-place via cudaGraphExecUpdate
    // on call #1 without a warmup pass, cudaGraphInstantiate, or cache eviction.
    // Anti-ping-pong: if `uid` was recently re-keyed out of a donor slot, it is part of a live
    // alternating same-shape pair and gets its own dedicated slot instead of stealing a donor.
    ggml_cuda_whole_graph_entry * donor = nullptr;
    if (entry == nullptr && ar_plan.ok && !wg_was_rekeyed(wg, uid)) {
        const bool cur_p2p = ggml_cuda_ar_pipeline_is_p2p(ar_p) && !ggml_cuda_ar_pipeline_is_p2p_sized(ar_p);
        for (auto & e : wg->cache) {
            if (e.captured &&
                e.uid != uid &&
                e.batch_rows == batch_rows &&
                e.n_nodes == logical_cgraph->n_nodes &&
                e.n_subgraphs == n_subgraphs &&
                e.allow_fuse_norm == ar_plan.allow_fuse_norm &&
                e.n_ring3_ar == ar_plan.n_ring3_ar &&
                e.captured_p2p == cur_p2p &&
                e.q8p_gen == q8p_gen &&
                wg_donor_structure_matches(e, logical_cgraph, subgraphs_per_dev,
                                           post_allreduce, pre_gather, fuse_skip,
                                           n_backends, n_subgraphs)) {
                if (donor == nullptr || e.last_use < donor->last_use) {
                    donor = &e;
                }
            }
        }
        // Require free VRAM headroom (base + conservative tensor-growth scratch) before skipping
        // warmup so capture cannot trigger a legacy pool OOM sync/evict inside cudaStreamBeginCapture.
        if (donor != nullptr && !wg_devices_have_capture_headroom(wg, *donor, logical_cgraph)) {
            donor = nullptr;
        }
    }

    bool is_donor_update = false;
    if (donor != nullptr) {
        bool compat_ok = true;
        for (size_t j = 0; j < n_backends && compat_ok; ++j) {
            ggml_cuda_set_device(wg->devices[j]);
            for (size_t i = 0; i < n_subgraphs; ++i) {
                if (!ggml_cuda_whole_graph_check_compat(subgraphs_per_dev[j][i])) {
                    compat_ok = false;
                    break;
                }
            }
        }
        if (!compat_ok) {
            wg_note_rekeyed(wg, uid);
            wg->stat_fallbacks++;
            return 0;
        }
        entry           = donor;
        is_donor_update = true;
    } else {
        // Allocate or evict an LRU slot if this UID is new.
        if (entry == nullptr) {
            if ((int) wg->cache.size() < wg->max_entries) {
                wg->cache.emplace_back();
                entry = &wg->cache.back();
            } else {
                wg_sync_all_streams(wg);
                wg_destroy_entry_graphs(wg, *lru);
                entry = lru;
            }
            entry->uid = uid;
        } else if (entry->disabled && entry->plan_build_gen != plan_build_gen) {
            // Previously disabled plan was rebuilt: clear disabled flag and re-verify compatibility & properties.
            entry->disabled        = false;
            entry->warmup_complete = false;
            entry->unfused_warmed  = false;
            entry->stable_calls    = 0;
            entry->logical_nodes.clear();
        }
        entry->plan_build_gen = plan_build_gen;
        entry->last_use       = wg->tick;

        if (!ar_plan.ok) {
            if (ggml_cuda_whole_graph_log_enabled()) {
                GGML_LOG_WARN("%s: [WHOLEGRAPH] ar_plan declined uid=%llu (rows=%lld, subgraphs=%zu, ar=%d, ring3=%d)\n",
                              __func__, (unsigned long long) uid, (long long) batch_rows, n_subgraphs,
                              ar_plan.n_total_ar, ar_plan.n_ring3_ar);
            }
            entry->disabled = true;
            wg->stat_fallbacks++;
            return 0;
        }

        // Warmup stability check: require identical node properties & AR plan across warmup_calls before capturing.
        const bool had_snapshot = !entry->logical_nodes.empty();
        const bool props_same = wg_snapshot_matches_and_update(
            *entry, logical_cgraph, subgraphs_per_dev,
            post_allreduce, pre_gather, fuse_skip, n_backends, n_subgraphs) &&
            (entry->allow_fuse_norm == ar_plan.allow_fuse_norm) &&
            (entry->n_ring3_ar == ar_plan.n_ring3_ar);
        entry->allow_fuse_norm = ar_plan.allow_fuse_norm;
        entry->n_ring3_ar      = ar_plan.n_ring3_ar;

        // First time seeing this UID, after disabled rebuild, or whenever properties changed:
        // verify every subgraph is CUDA-graph compatible on its own device.
        if (!had_snapshot || !props_same) {
            for (size_t j = 0; j < n_backends; ++j) {
                ggml_cuda_set_device(wg->devices[j]);
                for (size_t i = 0; i < n_subgraphs; ++i) {
                    if (!ggml_cuda_whole_graph_check_compat(subgraphs_per_dev[j][i])) {
                        if (ggml_cuda_whole_graph_log_enabled()) {
                            GGML_LOG_WARN("%s: [WHOLEGRAPH] check_compat declined uid=%llu (dev=%zu, sg=%zu/%zu, nodes=%d)\n",
                                          __func__, (unsigned long long) uid, j, i, n_subgraphs,
                                          subgraphs_per_dev[j][i] ? subgraphs_per_dev[j][i]->n_nodes : -1);
                        }
                        entry->disabled = true;
                        entry->logical_nodes.clear();
                        wg->stat_fallbacks++;
                        return 0;
                    }
                }
            }
        }

        if (!entry->warmup_complete) {
            entry->stable_calls = props_same ? (entry->stable_calls + 1) : 0;
            if (entry->stable_calls < wg->warmup_calls - 1) {
                if (!ar_plan.allow_fuse_norm) {
                    // Warm up the exact unfused path that capture will use.
                    const enum ggml_status st = eval_fn(eval_user_data, /*allow_fuse_norm=*/ false, /*in_capture=*/ false);
                    if (st != GGML_STATUS_SUCCESS) {
                        return -1;
                    }
                    entry->unfused_warmed = true;
                    return 1;
                }
                return 0; // run eager warmup pass to initialize pools & workspaces
            }
            if (!ar_plan.allow_fuse_norm && !entry->unfused_warmed) {
                const enum ggml_status st = eval_fn(eval_user_data, /*allow_fuse_norm=*/ false, /*in_capture=*/ false);
                if (st != GGML_STATUS_SUCCESS) {
                    return -1;
                }
                entry->unfused_warmed = true;
                return 1;
            }
            entry->warmup_complete = true;
        } else if (!props_same) {
            entry->warmup_complete = false;
            entry->unfused_warmed  = false;
            entry->stable_calls    = 0;
            return 0;
        }
    }

    // --- CAPTURE WHOLE-STEP PER-CARD GRAPHS ---
    // 1. Flush staged uploads and pre-allocate routergate device buffers BEFORE entering capture.
    uint32_t cap_mask = 0;
    for (size_t j = 0; j < n_backends; ++j) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(wg->backends[j]->context);
        ggml_cuda_set_device(wg->devices[j]);
        ggml_cuda_whole_graph_upload_flush(wg->backends[j]);
        ggml_cuda_routergate_eval_begin(*cuda_ctx);
        if (wg->devices[j] >= 0 && wg->devices[j] < 32) {
            cap_mask |= (1u << wg->devices[j]);
        }
    }

    cudaGraph_t     captured_graphs[GGML_CUDA_MAX_DEVICES] = {};
    cudaGraphExec_t execs[GGML_CUDA_MAX_DEVICES]           = {};
    cudaGraph_t     old_graphs[GGML_CUDA_MAX_DEVICES]      = {};
    cudaGraphExec_t old_execs[GGML_CUDA_MAX_DEVICES]       = {};
    size_t          node_counts[GGML_CUDA_MAX_DEVICES]     = {};
    bool            begun[GGML_CUDA_MAX_DEVICES]           = {};
    bool            capture_ok                             = true;
    bool            used_exec_update                       = false;
    bool            has_old_execs                          = false;
    bool            has_old_graphs                         = false;
    bool            evict_mutated_donor                    = false;
    bool            fatal_cuda_error                       = false;
    enum ggml_status eval_status                           = GGML_STATUS_SUCCESS;

    {
        // Keep capture lock held across both stream capture AND cudaGraphExecUpdate/Instantiate +
        // g_wg_device_active_graphs publication so concurrent pool_trim cannot release
        // pooled memory baked into captured_graphs before active_graphs is incremented.
        wg_capture_lock_guard lock_guard;

        {
            wg_capturing_guard cap_guard(cap_mask);

            if (ar_plan.n_ring3_ar >= 2) {
                ggml_cuda_ar_lockstep_capture_begin(ar_p, ar_plan.n_ring3_ar);
            }

            for (size_t j = 0; j < n_backends; ++j) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(wg->backends[j]->context);
                ggml_cuda_set_device(wg->devices[j]);
                const cudaError_t err = cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed);
                if (err != cudaSuccess) {
                    (void) cudaGetLastError();
                    capture_ok = false;
                    break;
                }
                begun[j] = true;
            }

            if (capture_ok) {
                eval_status = eval_fn(eval_user_data, ar_plan.allow_fuse_norm, /*in_capture=*/ true);
                if (eval_status != GGML_STATUS_SUCCESS) {
                    capture_ok = false;
                }
            }

            for (size_t j = 0; j < n_backends; ++j) {
                if (!begun[j]) {
                    continue;
                }
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(wg->backends[j]->context);
                ggml_cuda_set_device(wg->devices[j]);
                const cudaError_t err = cudaStreamEndCapture(cuda_ctx->stream(), &captured_graphs[j]);
                if (err != cudaSuccess || captured_graphs[j] == nullptr) {
                    (void) cudaGetLastError();
                    capture_ok = false;
                }
            }

            // Re-check device reset/pool-eviction generations after capture so a legacy pool
            // eviction during capture cannot publish or launch a graph with freed scratch pointers.
            for (int d : wg->devices) {
                if (d >= 0 && d < GGML_CUDA_MAX_DEVICES) {
                    if (g_wg_device_reset_gen[d].load(std::memory_order_acquire) != wg->dev_reset_seen[d]) {
                        capture_ok = false;
                        break;
                    }
                }
            }

            if (ar_plan.n_ring3_ar >= 2) {
                if (capture_ok && ggml_cuda_ar_lockstep_capture_idx(ar_p) == ar_plan.n_ring3_ar) {
                    ggml_cuda_ar_lockstep_capture_end(ar_p);
                } else {
                    capture_ok = false;
                    ggml_cuda_ar_lockstep_capture_abort(ar_p);
                }
            }
        }

        if (!capture_ok) {
            for (size_t j = 0; j < n_backends; ++j) {
                if (captured_graphs[j] != nullptr) {
                    ggml_cuda_set_device(wg->devices[j]);
                    (void) cudaGraphDestroy(captured_graphs[j]);
                }
            }
            if (!is_donor_update) {
                entry->disabled = true;
            } else {
                // Route subsequent calls for this UID through the ordinary warmup/disabled state machine
                // while leaving the unmodified donor intact.
                wg_note_rekeyed(wg, uid);
            }
            wg->stat_fallbacks++;
            GGML_LOG_WARN("%s: [WHOLEGRAPH] capture declined/failed for uid=%llu (subgraphs=%zu, ar=%d, ring3=%d, donor=%d); falling back to per-subgraph\n",
                          __func__, (unsigned long long) uid, n_subgraphs, ar_plan.n_total_ar, ar_plan.n_ring3_ar, is_donor_update ? 1 : 0);
            return 0;
        }

        // 2. Update donor executable graphs in-place via cudaGraphExecUpdate when available;
        //    only cudaErrorGraphExecUpdateFailure falls back to fresh cudaGraphInstantiate.
        //    Unexpected CUDA errors abort and retire any partially updated donor.
        bool need_instantiate = !is_donor_update;
        bool donor_mutated    = false;
        const int inject_mode = is_donor_update ? g_wg_test_inject_fail.exchange(0, std::memory_order_acq_rel) : 0;
        if (is_donor_update) {
            bool update_ok = true;
            for (size_t j = 0; j < n_backends; ++j) {
                ggml_cuda_set_device(wg->devices[j]);
                (void) cudaGraphGetNodes(captured_graphs[j], nullptr, &node_counts[j]);
                cudaError_t err = cudaSuccess;
                if (j == 1 && (inject_mode == 1 || inject_mode == 2)) {
                    err = cudaErrorGraphExecUpdateFailure;
                } else if (j == 1 && inject_mode == 3) {
                    err = cudaErrorIllegalAddress;
                } else {
#if CUDART_VERSION >= 12000
                    cudaGraphExecUpdateResultInfo result_info{};
                    err = cudaGraphExecUpdate(entry->execs[j], captured_graphs[j], &result_info);
#else
                    cudaGraphNode_t error_node = nullptr;
                    cudaGraphExecUpdateResult result_info = cudaGraphExecUpdateSuccess;
                    err = cudaGraphExecUpdate(entry->execs[j], captured_graphs[j], &error_node, &result_info);
#endif
                }
                if (err == cudaErrorGraphExecUpdateFailure) {
                    (void) cudaGetLastError();
                    update_ok = false;
                    break;
                }
                if (err != cudaSuccess) {
                    update_ok        = false;
                    fatal_cuda_error = true;
                    GGML_LOG_ERROR("%s: [WHOLEGRAPH] unexpected CUDA error %d (%s) in cudaGraphExecUpdate for uid=%llu on dev=%d\n",
                                   __func__, (int) err, cudaGetErrorString(err), (unsigned long long) uid, wg->devices[j]);
                    break;
                }
                donor_mutated = true;
            }
            if (fatal_cuda_error) {
                for (size_t j = 0; j < n_backends; ++j) {
                    if (captured_graphs[j] != nullptr) {
                        (void) cudaSetDevice(wg->devices[j]);
                        (void) cudaGraphDestroy(captured_graphs[j]);
                    }
                }
                if (donor_mutated) {
                    evict_mutated_donor = true;
                }
                wg_note_rekeyed(wg, uid);
                wg->stat_fallbacks++;
            } else if (update_ok) {
                for (size_t j = 0; j < n_backends; ++j) {
                    old_graphs[j]    = entry->graphs[j];
                    entry->graphs[j] = captured_graphs[j];
                }
                has_old_graphs   = true;
                used_exec_update = true;
            } else {
                need_instantiate = true;
            }
        }

        if (need_instantiate && !fatal_cuda_error) {
            bool inst_ok = true;
            for (size_t j = 0; j < n_backends; ++j) {
                ggml_cuda_set_device(wg->devices[j]);
                (void) cudaGraphGetNodes(captured_graphs[j], nullptr, &node_counts[j]);
                cudaError_t err = cudaSuccess;
                if (j == 1 && inject_mode == 2) {
                    err = cudaErrorMemoryAllocation;
                } else {
                    err = cudaGraphInstantiate(&execs[j], captured_graphs[j], nullptr, nullptr, 0);
                }
                if (err != cudaSuccess || execs[j] == nullptr) {
                    (void) cudaGetLastError();
                    inst_ok = false;
                    break;
                }
            }

            if (!inst_ok) {
                for (size_t j = 0; j < n_backends; ++j) {
                    ggml_cuda_set_device(wg->devices[j]);
                    if (execs[j] != nullptr) {
                        (void) cudaGraphExecDestroy(execs[j]);
                    }
                    if (captured_graphs[j] != nullptr) {
                        (void) cudaGraphDestroy(captured_graphs[j]);
                    }
                }
                if (!is_donor_update) {
                    entry->disabled = true;
                } else {
                    wg_note_rekeyed(wg, uid);
                    if (donor_mutated) {
                        evict_mutated_donor = true;
                    }
                }
                wg->stat_fallbacks++;
                GGML_LOG_WARN("%s: [WHOLEGRAPH] cudaGraphInstantiate failed for uid=%llu; falling back to per-subgraph\n",
                              __func__, (unsigned long long) uid);
            } else {
                for (size_t j = 0; j < n_backends; ++j) {
                    if (is_donor_update) {
                        old_execs[j]   = entry->execs[j];
                        old_graphs[j]  = entry->graphs[j];
                        has_old_execs  = true;
                        has_old_graphs = true;
                    }
                    entry->graphs[j] = captured_graphs[j];
                    entry->execs[j]  = execs[j];
                    const int dev = wg->devices[j];
                    if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
                        g_wg_device_active_graphs[dev].fetch_add(1, std::memory_order_acq_rel);
                    }
                }
            }
        }
    }

    if (evict_mutated_donor) {
        if (fatal_cuda_error) {
            // Best-effort non-aborting cleanup when CUDA may be in a sticky error state.
            wg_destroy_entry_graphs_impl(wg, *entry, /*best_effort=*/ true);
            return -1;
        }
        wg_sync_all_streams(wg);
        wg_destroy_entry_graphs(wg, *entry);
        return 0;
    }
    if (fatal_cuda_error) {
        return -1;
    }
    if (!used_exec_update && !is_donor_update && entry->disabled) {
        return 0;
    }
    if (!used_exec_update && is_donor_update && !has_old_execs) {
        return 0;
    }

    // Destroy replaced graph templates / old executables outside wg_capture_lock_guard.
    if (has_old_execs) {
        wg_sync_all_streams(wg);
        for (size_t j = 0; j < n_backends; ++j) {
            const int dev = wg->devices[j];
            ggml_cuda_set_device(dev);
            if (old_execs[j] != nullptr) {
                (void) cudaGraphExecDestroy(old_execs[j]);
                if (dev >= 0 && dev < GGML_CUDA_MAX_DEVICES) {
                    const int prev = g_wg_device_active_graphs[dev].fetch_sub(1, std::memory_order_acq_rel);
                    GGML_ASSERT(prev > 0);
                }
            }
            if (old_graphs[j] != nullptr) {
                (void) cudaGraphDestroy(old_graphs[j]);
            }
        }
    } else if (has_old_graphs) {
        for (size_t j = 0; j < n_backends; ++j) {
            if (old_graphs[j] != nullptr) {
                ggml_cuda_set_device(wg->devices[j]);
                (void) cudaGraphDestroy(old_graphs[j]);
            }
        }
    }

    if (is_donor_update) {
        wg_note_rekeyed(wg, entry->uid);
        entry->uid            = uid;
        entry->plan_build_gen = plan_build_gen;
        entry->last_use       = wg->tick;
        wg_snapshot_update(*entry, logical_cgraph, subgraphs_per_dev,
                           post_allreduce, pre_gather, fuse_skip, n_backends, n_subgraphs);
    }

    entry->captured        = true;
    entry->batch_rows      = batch_rows;
    entry->captured_p2p    = ggml_cuda_ar_pipeline_is_p2p(ar_p) && !ggml_cuda_ar_pipeline_is_p2p_sized(ar_p);
    entry->allow_fuse_norm = ar_plan.allow_fuse_norm;
    entry->n_ring3_ar      = ar_plan.n_ring3_ar;
    entry->q8p_gen         = q8p_gen;

    if (used_exec_update) {
        wg->stat_exec_updates++;
        g_wg_exec_updates.fetch_add(1, std::memory_order_relaxed);
    } else {
        wg->stat_captures++;
        g_wg_captures.fetch_add(1, std::memory_order_relaxed);
    }

    if (!wg->engaged_logged || ggml_cuda_whole_graph_log_enabled()) {
        wg->engaged_logged = true;
        GGML_LOG_WARN("%s: [WHOLEGRAPH] %s: whole-step per-card CUDA graphs "
                      "(uid=%llu, rows=%lld, subgraphs=%zu, ar=%d, ring3_ar=%d, cuda_nodes=[%zu,%zu], cache=%zu/%d)\n",
                      __func__, used_exec_update ? "UPDATED" : "ENGAGED",
                      (unsigned long long) uid, (long long) batch_rows, n_subgraphs,
                      ar_plan.n_total_ar, ar_plan.n_ring3_ar, node_counts[0], node_counts[1],
                      wg->cache.size(), wg->max_entries);
    }

    // 3. Launch the newly captured/updated graphs (capture itself did not execute kernels).
    if (entry->n_ring3_ar >= 2) {
        ggml_cuda_ar_lockstep_note_graph_replay(ar_p, entry->n_ring3_ar);
    }
    for (size_t j = 0; j < n_backends; ++j) {
        auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(wg->backends[j]->context);
        ggml_cuda_set_device(wg->devices[j]);
        CUDA_CHECK(cudaGraphLaunch(entry->execs[j], cuda_ctx->stream()));
    }
    return 1;
#endif
}
