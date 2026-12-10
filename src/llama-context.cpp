#include "llama-context.h"
#include "llama-head-tiers.h"
#include "ggml-alloc.h"
#include "llama-split-buft.h"
#include "llama-lsa.h"
#include "llama-moe-arena.h"
#include "llama-sampler.h"

// minimum number of output rows reserved at context creation (covers MTP verification widths)
#define LLAMA_OUTPUT_RESERVE_MIN 8

#include "../ggml/src/ggml-backend-moe-cache.h"
#include "../ggml/src/ggml-backend-impl.h" // [TSPLITBS] ggml_backend_is_meta, ggml_backend_meta_simple_backend

struct llama_context::b1_warm_job {
    std::vector<ggml_moe_cache_tensor_desc> tensors;
    std::vector<int> tensor_layers;
    std::vector<std::vector<uint64_t>> counts_storage;
    std::vector<const uint64_t *> counts;
    uint64_t readbacks = 0;
};
#include "ggml.h"
#include "ggml-backend-bookkeep.h"
#include "ggml-h2d-budget.h"
#include "llama-arch.h"
#include "llama-batch.h"
#include "llama-ext.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache.h"
#include "llama-kv-stream-config.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-ple-cache.h"
#include "llama-mtp-vocab.h"
#include "llama-mtp-vocab-builtin.h"
#include "llama-draft-vocab-compact.h"
#include "llama-mtp-chain-sample.h"
#include "llama-moe-cache.h"
#include "llama-moe-cache-policy.h"
#include "llama-ink-stream.h"
#include "llama-ub-step.h"
#include "llama-smallfit.h"
#include "llama-spec-leaf.h"
#include "llama-vram-ledger.h"
#include "llama-ink-headloan.h"
#include "llama-ink-host.h"
#include "llama-moe-copy-dense.h"
#include "llama-b1.h"
#include "llama-ple-prefetch.h"
#include "llama-ext.h"
#include "llama-sampler.h"
#include "llama.h"
#include "../common/host-prof.h"
#include "llama-host-pipe.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <functional>
#include <cstdlib>

#include <cinttypes>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>

#if defined(__GLIBC__)
#include <malloc.h>
#endif
#if defined(__linux__)
#include <sys/resource.h>
#endif

static bool llama_q4p_round_enabled() {
    const char * e = std::getenv("GGML_CUDA_Q4P_ROUND");
    return e != nullptr && std::atoi(e) != 0;
}

static bool llama_q4p_mu_enabled() {
    auto is_on = [](const char * v) {
        if (!v || !*v) {
            return false;
        }
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
               std::strcmp(v, "no") != 0 && std::strcmp(v, "NO") != 0;
    };
    const char * e = std::getenv("GGML_CUDA_Q4P_MU");
    if (e && *e) {
        return is_on(e);
    }
    return is_on(std::getenv("LLAMA_Q4P_MU"));
}

// [PP12] host expert bytes this context uploaded through the copy callback, and copies the MoE cache served;
// read by the normal-prefill log so a fallback prompt reports what it moved to the card
static std::atomic<uint64_t> g_pp_upload_bytes{0};

// fork (GS12 calibration, LLAMA_MOE_COPY_DENSE_CAL=1, default off; llama-moe-copy-dense.h): the row of one (device, host
// memory kind [pageable, page-locked]), timed on its first copy. 0 = unusable (the table entry stays).
static size_t llama_copy_dense_calibrate(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, int kind) {
    static std::mutex mu;
    static std::map<std::pair<const void *, int>, size_t> rows;
    const std::pair<const void *, int> key { ggml_backend_get_device(backend), kind };
    std::lock_guard<std::mutex> lock(mu);
    const auto it = rows.find(key);
    if (it != rows.end()) {
        return it->second;
    }
    // the real expert bytes go to their own place in the destination: the bytes the copies send anyway
    const size_t total   = std::min(ggml_nbytes(src), ggml_nbytes(dst));
    const size_t small   = std::min<size_t>(4096, total);
    const size_t large   = std::min<size_t>((size_t) 4 << 20, total);
    const int    n_small = 8;
    // warm-up, untimed: makes file-backed pages of the range resident, so no page fault lands inside the timing
    ggml_backend_tensor_set_async(backend, dst, src->data, 0, large);
    ggml_backend_synchronize(backend);
    const int64_t t0 = ggml_time_us();
    for (int i = 0; i < n_small; ++i) {
        ggml_backend_tensor_set_async(backend, dst, src->data, 0, small);
        ggml_backend_synchronize(backend);
    }
    const int64_t t1 = ggml_time_us();
    ggml_backend_tensor_set_async(backend, dst, src->data, 0, large);
    ggml_backend_synchronize(backend);
    const int64_t t2 = ggml_time_us();
    const double t_small = (double) (t1 - t0) / n_small;
    const size_t b = llama_moe_copy_dense_cal_bytes(t_small, (double) (t2 - t1), small, large);
    rows[key] = b;
    LLAMA_LOG_INFO("%s: [COPYDENSE] CAL %s %s: call %.1f us, %zu KiB copy %.1f us -> gap row %zu KiB, cached row %zu KiB%s\n", __func__,
            ggml_backend_name(backend), kind ? "page-locked" : "pageable", t_small, large >> 10, (double) (t2 - t1), b >> 10,
            (2*b) >> 10, b ? "" : " (unusable, table kept)");
    return b;
}

// [COPYDENSE] engage lines: only when something engaged, at the 1st, 64th, 4,096th, ... event of the process
static bool llama_copy_dense_log_mark(uint64_t before, uint64_t now) {
    for (uint64_t mark = 1; mark != 0 && mark <= now; mark <<= 6) {
        if (mark > before) {
            return true;
        }
    }
    return false;
}
static std::atomic<uint64_t> g_pp_cache_copies{0};
static std::atomic<uint64_t> g_pp_cache_bytes{0}; // arena experts served from the context cache banks


//
// llama_context
//

static llama_kv_cache * llama_sj_kvarn_cache(llama_memory_i * memory);
bool llama_ubloan_wanted(uint32_t n_ubatch, uint32_t n_seq_max, uint32_t & rows); // llama-kv-ubloan.cpp

// fork HOSTCPU-2 (LLAMA_BOOKKEEP_TIMING=1, default off): diagnostics only. These process-wide buckets
// aggregate default target and MTP contexts. Host times are inclusive and nested in server phases (and
// release includes synchronize). Do not add them together or add them to native round "other" time.
// Off: every bucket lookup returns null, no clock is read and no counter is touched.
static bool llama_bookkeep_timing_enabled() {
    static const bool enabled = [] {
        const char * e = std::getenv("LLAMA_BOOKKEEP_TIMING");
        return e && std::atoi(e) != 0;
    }();
    return enabled;
}

struct llama_bookkeep_context_counters {
    std::atomic<uint64_t> sync_calls{0};
    std::atomic<uint64_t> sync_host_us{0};
    std::atomic<uint64_t> copy_calls{0};
    std::atomic<uint64_t> copy_bytes{0};
    std::atomic<uint64_t> copy_host_us{0};
    std::atomic<uint64_t> release_calls{0};
    std::atomic<uint64_t> release_host_us{0};
    std::atomic<uint64_t> memory_init_layout_host_us{0};
    std::atomic<uint64_t> graph_prepare_host_us{0};
    std::atomic<uint64_t> set_inputs_host_us{0};
    std::atomic<uint64_t> peer_sync_host_us{0};
    std::atomic<uint64_t> graph_submit_host_us{0};
    std::atomic<uint64_t> graph_rebuild_calls{0};
    std::atomic<uint64_t> graph_reuse_calls{0};
    std::array<std::atomic<uint64_t>, 10> backend_submit{}; // ggml_backend_sched_bookkeep_perf deltas of graph_compute
};

static_assert(std::atomic<uint64_t>::is_always_lock_free, "bookkeeping counters must be lock-free");
static llama_bookkeep_context_counters llama_bookkeep_context_totals[2];

static llama_bookkeep_context_counters * llama_bookkeep_context_bucket(llama_context_type type) {
    if (!llama_bookkeep_timing_enabled()) {
        return nullptr;
    }
    return &llama_bookkeep_context_totals[type == LLAMA_CONTEXT_TYPE_MTP ? 1 : 0];
}

struct llama_bookkeep_context_timer {
    std::atomic<uint64_t> * calls;
    std::atomic<uint64_t> * host_us;
    const int64_t started;

    llama_bookkeep_context_timer(std::atomic<uint64_t> * calls, std::atomic<uint64_t> * host_us) :
        calls(calls), host_us(host_us), started(calls ? ggml_time_us() : 0) {}

    ~llama_bookkeep_context_timer() {
        if (calls) {
            host_us->fetch_add(uint64_t(ggml_time_us() - started), std::memory_order_relaxed);
            calls->fetch_add(1, std::memory_order_relaxed);
        }
    }
};

// One active stage at a time; changing stages closes the old interval. Keeping this timer
// outside build_graph lets retries remain in graph preparation without overlapping stages.
struct llama_bookkeep_stage_timer {
    std::atomic<uint64_t> * host_us;
    int64_t started;

    explicit llama_bookkeep_stage_timer(std::atomic<uint64_t> * host_us) :
        host_us(host_us), started(host_us ? ggml_time_us() : 0) {}

    void next(std::atomic<uint64_t> * next_host_us) {
        if (host_us == next_host_us) {
            return;
        }
        const int64_t now = ggml_time_us();
        if (host_us) {
            host_us->fetch_add(uint64_t(now - started), std::memory_order_relaxed);
        }
        host_us = next_host_us;
        started = now;
    }

    ~llama_bookkeep_stage_timer() {
        next(nullptr);
    }
};

// fork UBDEFAULT: LLAMA_UB_KV_BOUND=1 sizes prompt reserves above the fit rows over the used cells of the main cache
// plus the prompt guard instead of the whole cache (and memory_update re-reserves at the current ladder rows and
// bound). Default OFF (not speed-gated on Inkling): unset/0 = every prompt reserve over the whole cache, as before.
// With =1 the arch-defaults table's needs-ctx ub ceiling (inkling2 1024) also applies without -c (common.cpp).
static bool llama_ub_bound_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_UB_KV_BOUND");
        return e && e[0] == '1';
    }();
    return on;
}

// fork: LLAMA_MEMCP_NORESERVE=1 (default off), see llama_context::memory_update
static bool llama_memcp_noreserve_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_MEMCP_NORESERVE");
        return e && e[0] == '1';
    }();
    return on;
}

// fork [AUDIT3 d174] LLAMA_MEMUPD_LADDER_RESERVE=1 (default off): after a memory update that computed (K-shift,
// cross-stream seq_cp) the ladder re-reserves its boot rows, not the ub ceiling over the whole cache
static bool llama_memupd_ladder_reserve_enabled() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_MEMUPD_LADDER_RESERVE");
        return e && e[0] == '1';
    }();
    return on;
}

// fork UBDEFAULT: rows of the boot reserve (and so of the memory fit) while the dynamic ub ladder is on.
static uint32_t llama_ub_fit_rows_cfg() {
    static const uint32_t rows = [] {
        const char * e = getenv("LLAMA_UB_FIT_ROWS");
        const long v = e && e[0] ? strtol(e, nullptr, 10) : 512;
        return v >= 64 && v <= 65536 ? (uint32_t) v : 512u;
    }();
    return rows;
}

// fork (PLOAN): LLAMA_INK_PLOAN=1 (off by default): a streamed prompt keeps part of the MoE cache mapped, see
// ink_stream_take. Off: nothing below reads anything but this flag.
static bool llama_ink_ploan_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_INK_PLOAN"); return e && atoi(e) == 1; }();
    return on;
}

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
// (fork tables: model.hadamard_rotations/inverses; upstream prism.hadamard: model.hdmd.rot/inv)
// fork PREFETCHFIX: the asynchronous prefetch reads its predictions on the device, so it
// needs no per-node host callback (which would split graphs and disable CUDA graphs).
static bool llama_moe_prefetch_async_enabled() {
    const char * v = getenv("GGML_MOE_PREFETCH_ASYNC");
    const int m = v ? atoi(v) : 1;
    return m == 1 || m == 2;
}

static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache = nullptr,
        bool check_head = false, // check_head: upstream prism.hadamard check (fork tables keep their old behaviour)
        const llama_ink_stream * moe_stream = nullptr) {
    // the MoE cache / prompt streamer gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
        if (moe_stream) {
            const int n_vis = moe_stream->n_visits();
            for (int il = 0; il < n_vis; ++il) {
                if (const ggml_tensor * streamed = moe_stream->get_experts(w, il)) {
                    forward.emplace(streamed, t);
                }
            }
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(unwrap(node->src[0]))) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                const auto & transform = inverses.at(unwrap(lk->first->src[0]));
                lk->second = node->src[0] == transform.rot;
            }
            continue;
        }

        const ggml_tensor * w = unwrap(node->src[0]);
        const auto it = forward.find(w);
        if (it == forward.end()) {
            if (check_head && inverses.count(w)) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", w->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t     n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/"Flash Attention",
    /*.n_tokens_per_seq =*/1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/LLM_FUSED_OP_GDN_AR,
    /*.name             =*/"fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/LLM_FUSED_OP_GDN_CH,
    /*.name             =*/"fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/"Lightning Indexer",
    /*.n_tokens_per_seq =*/1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/"fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/"fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/"fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/1,
};

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT:
            return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP:
            return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

// PP-3 LLAMA_PP_SETUP=1: log where the layer-major setup spends its time and skip its allocator trim (the
// "B1 prepared" trim returned ~0.1 MiB for 18 ms at 100K). Off by default; it changes no math.
// PP-1: LLAMA_PP_OVERLAP=1 runs the generation-phase expert refill on a helper thread while the MTP helper
// catches up on the final device-staged ubatch. Off by default. LLAMA_PP_OVERLAP_ROWS (64..8192, default 2048)
// bounds catch-up scratch at the ordinary handoff width; preceding ubatches are consumed inside decode.
static bool pp_keep_experts_on() {
    const char * e = getenv("LLAMA_PP_KEEP_EXPERTS");
    return e && strcmp(e, "1") == 0;
}

static bool pp_overlap_on() {
    const char * e = getenv("LLAMA_PP_OVERLAP");
    static const bool on = e && atoi(e) != 0;
    return on;
}

static uint32_t pp_overlap_rows() {
    static const uint32_t rows = [] {
        const char * e = getenv("LLAMA_PP_OVERLAP_ROWS");
        const long v = e && e[0] ? strtol(e, nullptr, 10) : 2048;
        return v >= 64 && v <= 8192 ? (uint32_t) v : 2048u;
    }();
    return rows;
}

// Active count of contexts currently holding an in-flight background expert-cache refill (`pp_warm_start`
// until explicit join or destruction): while nonzero, any peer helper keeps the capped catch-up rows, and
// overlapping refills on separate contexts cannot clobber or clear another context's reservation.
static std::atomic<int> g_pp_overlap_active{0};

static bool pp_setup_on() {
    const char * e = getenv("LLAMA_PP_SETUP");
    static const bool on = e && atoi(e) != 0;
    return on;
}

struct pp_setup_clock {
    int64_t t0 = ggml_time_us();
    int64_t last = t0;
    std::string steps;
    void mark(const char * what) {
        if (!pp_setup_on()) {
            return;
        }
        const int64_t now = ggml_time_us();
        char buf[96];
        snprintf(buf, sizeof(buf), " %s=%.1f", what, (now - last) / 1000.0);
        steps += buf;
        last = now;
    }
    void print(const char * fn) const {
        if (pp_setup_on()) {
            LLAMA_LOG_INFO("%s: [PP] setup ms:%s total=%.1f\n", fn, steps.c_str(), (last - t0) / 1000.0);
        }
    }
};

// fork: free allocator pages between B1 layers; live buffers remain allocated.
static void b1_memory_trim(const char * phase) {
#if defined(__GLIBC__)
    const int saved_errno = errno;
    const char * enabled = std::getenv("LLAMA_B1_MALLOC_TRIM");
    if (!enabled || strcmp(enabled, "1") != 0) { errno = saved_errno; return; }
#if __GLIBC_PREREQ(2, 33)
    const auto before = mallinfo2();
#endif
    const int64_t started = ggml_time_us();
    const int released = malloc_trim(0);
    const int64_t elapsed = ggml_time_us() - started;
#if __GLIBC_PREREQ(2, 33)
    const auto after = mallinfo2();
    LLAMA_LOG_INFO("%s: phase=%s released=%d time_us=%" PRId64 " arena_before=%zu arena_after=%zu used_before=%zu used_after=%zu free_before=%zu free_after=%zu mmap_before=%zu mmap_after=%zu\n",
            __func__, phase, released, elapsed, before.arena, after.arena, before.uordblks, after.uordblks,
            before.fordblks, after.fordblks, before.hblkhd, after.hblkhd);
#else
    LLAMA_LOG_INFO("%s: phase=%s released=%d time_us=%" PRId64 "\n", __func__, phase, released, elapsed);
#endif
    errno = saved_errno;
#else
    (void) phase;
#endif
}

// Expert keep map (#217): "N" (every layer) or a comma list of "L:N", "A-B:N" or "*:N" (layers not listed keep every
// expert unless "*" set a default). N >= 0 is the route rank from which non-resident experts are left out.
bool llama_parse_moe_keep_map(const char * text, int32_t n_layer, int32_t & keep_default,
                              std::vector<int32_t> & keep_layer, std::string & error) {
    keep_default = -1;
    keep_layer.clear();
    if (text == nullptr || text[0] == '\0') {
        return true;
    }
    auto parse_int = [](const std::string & s, int32_t & out) {
        if (s.empty() || s.size() > 6) {
            return false;
        }
        for (char c : s) {
            if (c < '0' || c > '9') {
                return false;
            }
        }
        out = (int32_t) std::stol(s);
        return true;
    };
    const std::string spec(text);
    if (spec.find(':') == std::string::npos) {
        if (!parse_int(spec, keep_default)) {
            error = "expected N or a list of L:N, A-B:N, *:N, got '" + spec + "'";
            return false;
        }
        return true;
    }
    size_t start = 0;
    while (start <= spec.size()) {
        size_t end = spec.find(',', start);
        if (end == std::string::npos) {
            end = spec.size();
        }
        const std::string item = spec.substr(start, end - start);
        const size_t colon = item.find(':');
        int32_t keep = -1;
        if (colon == std::string::npos || !parse_int(item.substr(colon + 1), keep)) {
            error = "bad entry '" + item + "' (expected L:N, A-B:N or *:N)";
            return false;
        }
        const std::string layers = item.substr(0, colon);
        if (layers == "*") {
            keep_default = keep;
        } else {
            int32_t first = -1;
            int32_t last  = -1;
            const size_t dash = layers.find('-');
            if (dash == std::string::npos) {
                if (!parse_int(layers, first)) {
                    error = "bad layer '" + layers + "'";
                    return false;
                }
                last = first;
            } else if (!parse_int(layers.substr(0, dash), first) || !parse_int(layers.substr(dash + 1), last) || last < first) {
                error = "bad layer range '" + layers + "'";
                return false;
            }
            if (last >= n_layer) {
                error = "layer " + std::to_string(last) + " out of range (model has " + std::to_string(n_layer) + " layers)";
                return false;
            }
            if (keep_layer.empty()) {
                keep_layer.assign(n_layer, -2); // -2 = not listed, resolved below
            }
            for (int32_t il = first; il <= last; ++il) {
                keep_layer[il] = keep;
            }
        }
        start = end + 1;
    }
    for (auto & k : keep_layer) {
        if (k == -2) {
            k = keep_default;
        }
    }
    return true;
}

static void llama_sched_apply_moe_keep(ggml_backend_sched_t sched, const llama_cparams & cparams) {
    if (sched == nullptr) {
        return;
    }
    ggml_backend_sched_set_moe_expert_keep(sched, cparams.moe_keep_default,
            cparams.moe_keep_layer.empty() ? nullptr : cparams.moe_keep_layer.data(),
            (int32_t) cparams.moe_keep_layer.size());
}

void llama_context::sync_moe_keep() {
    if (!sched) {
        return;
    }
    // MTP draft keep is lossless and ignores the tag. A trunk map is lossy, so it is
    // installed only for a GENERATION call. Reserve and encode run with the tag clear.
    const bool trunk = cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP &&
            (cparams.moe_keep_default >= 0 || !cparams.moe_keep_layer.empty());
    if (trunk && decode_call_phase != LLAMA_DECODE_PHASE_GENERATION) {
        ggml_backend_sched_set_moe_expert_keep(sched.get(), -1, nullptr, 0);
        return;
    }
    llama_sched_apply_moe_keep(sched.get(), cparams);
}

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

// [TSPLITBS] LLAMA_TSPLIT_BACKEND_SAMPLER (read only under -sm tensor): unset or "1" (default ON since v0.7.5.2) =
// backend sampler chains run on one card in MTP draft contexts only; "2" = in every context (also the target, where
// the server then turns on GPU top-K verification); "0" or anything else = off (kill switch: CPU sampling there).
// Why "1" skips the target: the gather to one card is host-staged (no peer access between the cards on our boards),
// so GPU verification moves the (w+1) x n_vocab verify rows D2H and back H2D, where CPU verification reads them once.
// GH #143 gate r4 (Taichi 2x3090, 27B): verify +0.7 ms/round with the target included.
static bool llama_tsplit_backend_sampler_wanted(llama_context_type ctx_type) {
    const char * env = getenv("LLAMA_TSPLIT_BACKEND_SAMPLER");
    if (env == nullptr) {
        return ctx_type == LLAMA_CONTEXT_TYPE_MTP; // default ON (= "1"); gate: Taichi 2x3090 300 W, 27B, 100K +4.7%
    }
    if (strcmp(env, "2") == 0) {
        return true;
    }
    return strcmp(env, "1") == 0 && ctx_type == LLAMA_CONTEXT_TYPE_MTP;
}

// [TSPLITVOCAB] LLAMA_TSPLIT_DRAFT_VOCAB (read only under -sm tensor): unset or "1" (default ON since v0.7.5.2) = the MTP
// draft context keeps its vocabulary shortlist as a non-split copy of the shortlisted head rows on the sampler card
// (needs the backend sampler card); "0" or anything else = off (kill switch: the draft scores the full sharded head)
static bool llama_tsplit_draft_vocab_wanted() {
    const char * env = getenv("LLAMA_TSPLIT_DRAFT_VOCAB");
    return env == nullptr || strcmp(env, "1") == 0;
}

// [FOLDAHEAD] the recurrent memory of a recurrent, hybrid or hybrid-iSWA context (nullptr otherwise)
static llama_memory_recurrent * llama_fold_mem_recr(llama_memory_i * mem) {
    if (auto * h = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return h->get_mem_recr();
    }
    if (auto * h = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        return h->get_mem_recr();
    }
    return dynamic_cast<llama_memory_recurrent *>(mem);
}

llama_context::llama_context(const llama_model & model, llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    // Research control: restore the original output allocation policy for paired measurements.
    if (const char * value = std::getenv("LLAMA_OUTPUT_BUFFER_REUSE")) {
        output_buffer_reuse = std::strcmp(value, "0") != 0;
    }
    LLAMA_LOG_INFO("%s: output buffer reuse = %d\n", __func__, (int) output_buffer_reuse);

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    const auto & hparams = model.hparams;

    cparams.n_seq_max           = std::max(1u, params.n_seq_max);
    cparams.n_parallel          = params.n_parallel > 0 ? params.n_parallel : cparams.n_seq_max;
    cparams.fit_margin_free_mib = params.fit_margin_free_mib;
    cparams.dspine_pipe_mode    = (params.dspine_pipe_mode >= 0 && params.dspine_pipe_mode <= 2) ? params.dspine_pipe_mode : -1;
    cparams.n_outputs_max = params.n_outputs_max;
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }
    cparams.gdn_replay = params.gdn_replay;
    // tensor split: the GDN replay storage (cache_s2_l state/checkpoint pair, cache_ingr_l ingredient ring) has no split
    // rules yet, so it is placed mirrored and the replay graph cannot be split (gated_delta_net state assert with -np > 1).
    // Fall back to the widened snapshot state (cache_s_l, split by heads). LLAMA_SM_TENSOR_GDN_REPLAY=1 keeps replay on.
    if (cparams.gdn_replay && cparams.n_rs_seq > 0 && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        const char * e = getenv("LLAMA_SM_TENSOR_GDN_REPLAY");
        if (!(e && e[0] == '1')) {
            LLAMA_LOG_WARN("%s: gdn_replay is not supported with tensor split yet, using snapshot rollback\n", __func__);
            cparams.gdn_replay = false;
        }
    }

    cparams.n_threads            = params.n_threads;
    cparams.n_threads_batch      = params.n_threads_batch;
    if (params.moe_prefetch < -1 || params.moe_prefetch > 3) {
        throw std::invalid_argument("moe_prefetch must be -1..3");
    }
    cparams.moe_prefetch = params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT ? params.moe_prefetch : 0;
    cparams.moe_cache_mode       = params.moe_cache_mode;
    cparams.moe_cache_budget_mib = params.moe_cache_budget_mib;
    if (params.moe_skip_tail < 0 || params.moe_skip_tail > 9) {
        throw std::invalid_argument("moe_skip_tail must be 0..9");
    }
    // Only the main model's context uses it; drafter and other context types stay exact.
    cparams.moe_skip_tail = params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT ? params.moe_skip_tail : 0;
    cparams.moe_skip_mass = params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.moe_skip_mass;
    if (cparams.moe_skip_tail > 0) {
        LLAMA_LOG_WARN("%s: --moe-skip-tail %d (LOSSY: non-resident experts ranked >= %d by every token of a decode window are left out, "
                "weights not renormalized); %s\n", __func__, cparams.moe_skip_tail, cparams.moe_skip_tail,
                params.n_seq_max == 1 ? "single-sequence decode windows only" : "inactive with more than one sequence");
    }
    cparams.yarn_ext_factor      = params.yarn_ext_factor >= 0.0f ? params.yarn_ext_factor : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor     = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast       = params.yarn_beta_fast >= 0.0f ? params.yarn_beta_fast : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow       = params.yarn_beta_slow >= 0.0f ? params.yarn_beta_slow : hparams.yarn_beta_slow;
    cparams.embeddings           = params.embeddings;
    cparams.embeddings_nextn     = false;
    cparams.embeddings_nextn_masked = false;
    cparams.mtp_chain               = false;
    cparams.mtp_chain_merge         = false;
    cparams.mtp_chain_top_k         = 0;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.kv_stream_arena_mib     = params.kv_stream_arena_mib;
    cparams.draft_attn_window       = params.draft_attn_window > 0 ? (uint32_t) params.draft_attn_window : 0;
    cparams.draft_attn_sink         = params.draft_attn_sink   > 0 ? (uint32_t) params.draft_attn_sink   : 0;
    // fork (WIN0LOAN): UINT32_MAX = up to the whole context; only meaningful above a positive floor window
    cparams.draft_attn_window_max   = cparams.draft_attn_window == 0 || params.draft_attn_window_max == 0 ? 0 :
            params.draft_attn_window_max < 0 ? UINT32_MAX : std::max<uint32_t>((uint32_t) params.draft_attn_window_max, cparams.draft_attn_window);
    cparams.no_perf                 = params.no_perf;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    cparams.embeddings_nextn_dev     = false;
    cparams.ctx_state_src            = nullptr;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx           = params.n_ctx == 0 ? hparams.n_ctx_train : params.n_ctx;
    cparams.rope_freq_base  = params.rope_freq_base == 0.0f ? hparams.rope_freq_base_train : params.rope_freq_base;
    cparams.rope_freq_scale = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn = params.yarn_orig_ctx != 0    ? params.yarn_orig_ctx :
                              hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                             hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error(
                "Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_QWEN4EXP) {
        const bool qwen4_needs_other = model.arch == LLM_ARCH_QWEN4EXP &&
                params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                model.hparams.n_layer_nextn > 0 &&
                model.hparams.n_layer() < model.layers.size() &&
                (!model.layers[model.hparams.n_layer()].nextn.hc_head_norm ||
                 !model.layers[model.hparams.n_layer()].nextn.hc_head_down ||
                 !model.layers[model.hparams.n_layer()].nextn.hc_head_up);
        if (model.tok_embd == nullptr || model.output == nullptr || qwen4_needs_other) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(
                    model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
            // [HEADTIERS] a tiered target has no single output head to lend. DFlash / DSpark score the tiers directly
            // (full head, see build_target_head); EAGLE3, QWEN4EXP and the DSpine lattice (row gathers) are not supported
            if (model.output == nullptr && llama_get_model(params.ctx_other)->output == nullptr &&
                    llama_get_model(params.ctx_other)->output_tier[0] != nullptr &&
                    (model.arch != LLM_ARCH_DFLASH || model.dspine_codebook != nullptr ||
                     // the Mistral Large 4 / DeepSeek-V4(.1) DSpark graphs read the single head (only Inkling targets are tiered)
                     (model.hparams.dspark_markov_rank == 0 && (model.hparams.n_lora_kv > 0 || model.hparams.dsv4_hc_mult > 0)))) {
                const char * kind = model.dspine_codebook ? " (DSpine)" : model.hparams.dspark_markov_rank > 0 ? "" :
                        model.hparams.n_lora_kv > 0 ? " (Mistral Large 4 DSpark)" : model.hparams.dsv4_hc_mult > 0 ? " (DeepSeek-V4 DSpark)" : "";
                throw std::runtime_error(model.arch_name() + std::string(kind) +
                        " borrows the target's output head, but the target has a frequency-tiered head (LLAMA_HEAD_TIERS); "
                        "use a single-head target file");
            }
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
        if (model.arch == LLM_ARCH_DFLASH && params.ctx_other != nullptr) {
            const auto & hparams_tgt = llama_get_model(params.ctx_other)->hparams;
            const uint64_t n_embd_inp_enc = (uint64_t) model.target_layer_ids.size() * hparams_tgt.n_embd;
            if (n_embd_inp_enc != hparams.n_embd_inp_enc()) {
                throw std::runtime_error(format(
                        "dflash target feature width mismatch: %zu target layers * %u = %" PRIu64 ", expected %u",
                        model.target_layer_ids.size(), hparams_tgt.n_embd, n_embd_inp_enc, hparams.n_embd_inp_enc()));
            }
        }
    }

    // [HEADLOAN] a context that reads another context's model (draft heads, MTP peers) may run that model's head: it is
    // never lent then
    if (cparams.ctx_other != nullptr && llama_get_model(cparams.ctx_other) != nullptr) {
        llama_get_model(cparams.ctx_other)->output_borrowed = true;
    }

    if (!model.no_alloc() && model.arch == LLM_ARCH_DFLASH && model.tok_embd == nullptr && cparams.ctx_other != nullptr && llama_dspark_embd_dev_enabled()) {
        embd_dev_ctx.reset();
        embd_dev_buf.reset();
        cparams.tok_embd_dev = llama_dspark_embd_dev_copy(llama_get_model(cparams.ctx_other)->tok_embd, model.dev_output(),
                embd_dev_ctx, embd_dev_buf);
    }

    // DFlash/DSpine drafters routed to graph<false> that borrow a Meta-split (-sm tensor) target output head
    // cannot run per-row top-k or get_rows on an AXIS_1-split head; materialize a mirrored copy on the drafter's
    // output device. DSpark (graph_inkling2), Mistral-Large-4, and DSV4 do not read cparams.output_dev.
    if (model.arch == LLM_ARCH_DFLASH && model.output == nullptr && model.hparams.dflash_uses_generic_graph() && cparams.ctx_other != nullptr) {
        const llama_model * model_other = llama_get_model(cparams.ctx_other);
        const ggml_tensor * src = model_other != nullptr ? model_other->output : nullptr;
        ggml_backend_buffer_type_t src_buft = (src != nullptr && src->buffer != nullptr) ? ggml_backend_buffer_get_type(src->buffer) : nullptr;
        ggml_backend_dev_t src_dev = src_buft != nullptr ? ggml_backend_buft_get_device(src_buft) : nullptr;
        ggml_backend_dev_t dst_dev = model.dev_output();
        ggml_backend_meta_split_state src_ss {};
        const bool src_is_meta = src_dev != nullptr && ggml_backend_dev_type(src_dev) == GGML_BACKEND_DEVICE_TYPE_META;
        const bool src_mirrored_compatible = src_is_meta && dst_dev != nullptr &&
                ggml_backend_dev_type(dst_dev) == GGML_BACKEND_DEVICE_TYPE_META &&
                ggml_backend_dev_supports_buft(dst_dev, src_buft) &&
                ggml_backend_meta_get_tensor_split_state(src, &src_ss, nullptr) &&
                src_ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED;
        if (src_is_meta && !src_mirrored_compatible) {
            output_dev_ctx.reset();
            output_dev_buf.reset();
            ggml_backend_buffer_type_t dst_buft = dst_dev != nullptr ? ggml_backend_dev_buffer_type(dst_dev) : ggml_backend_cpu_buffer_type();
            ggml_init_params ip = { /*.mem_size =*/ 2 * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
            output_dev_ctx.reset(ggml_init(ip));
            if (!output_dev_ctx) {
                throw std::runtime_error("failed to create context for mirrored draft output head");
            }
            ggml_tensor * dst = ggml_dup_tensor(output_dev_ctx.get(), src);
            ggml_set_name(dst, "output.weight.draft_mirrored");
            if (model.no_alloc() || model_other->no_alloc()) {
                output_dev_buf.reset(ggml_backend_buft_alloc_buffer(dst_buft, /*size =*/ 0));
                if (!output_dev_buf) {
                    throw std::runtime_error("failed to allocate placeholder buffer for mirrored draft output head");
                }
                dst->buffer = output_dev_buf.get();
            } else {
                output_dev_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(output_dev_ctx.get(), dst_buft));
                if (!output_dev_buf) {
                    throw std::runtime_error(format("failed to allocate mirrored draft output head (%.1f MiB on %s)",
                            ggml_nbytes(src) / 1048576.0, ggml_backend_buft_name(dst_buft)));
                }
                ggml_backend_buffer_set_usage(output_dev_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                std::vector<uint8_t> raw(ggml_nbytes(src));
                ggml_backend_tensor_get(src, raw.data(), 0, raw.size());
                ggml_backend_tensor_set(dst, raw.data(), 0, raw.size());
                static std::atomic<int> logged_output_dev{-1};
                if (llama_log_once(logged_output_dev)) {
                    LLAMA_LOG_WARN("%s: mirrored Meta-split target output head (%s %lldx%lld, %.1f MiB) onto %s for %s drafter\n",
                            __func__, ggml_type_name(src->type), (long long) src->ne[0], (long long) src->ne[1],
                            ggml_nbytes(src) / 1048576.0, ggml_backend_buft_name(dst_buft), model.arch_name().c_str());
                }
            }
            cparams.output_dev = dst;
        }
    }

    // GGML_TS_DRAFT_ONE_CARD=<dev index> (default off): run an in-model MTP head (e.g. Qwen3.5/3.8 27B)
    // on one GPU while the target stays -sm tensor. MIRRORED Meta weights alias that GPU's existing copy
    // (0 extra VRAM); split MTP weights and the output head are reassembled once onto that GPU.
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
            model.arch == LLM_ARCH_QWEN35 &&
            model.hparams.n_layer_nextn == 1 &&
            model.hparams.n_layer() < model.layers.size() &&
            model.hadamard_rotations.empty() && model.hadamard_inverses.empty()) {
        const char * env_dev = getenv("GGML_TS_DRAFT_ONE_CARD");
        if (env_dev != nullptr && env_dev[0] != '\0') {
            char * end = nullptr;
            const long idx = strtol(env_dev, &end, 10);
            ggml_backend_dev_t meta_dev = model.dev_output();
            const size_t n_sub = meta_dev ? ggml_backend_meta_device_n_devs(meta_dev) : 0;
            if (end == env_dev || *end != '\0' || idx < 0 || (size_t) idx >= n_sub) {
                if (!model.no_alloc()) {
                    LLAMA_LOG_WARN("%s: GGML_TS_DRAFT_ONE_CARD=%s is out of range for %zu Meta devices; keeping -sm tensor MTP\n",
                            __func__, env_dev, n_sub);
                }
            } else {
                ggml_backend_dev_t single_dev = ggml_backend_meta_device_simple_dev(meta_dev, (size_t) idx);
                const auto & layer = model.layers[model.hparams.n_layer()];
                std::vector<ggml_tensor *> mtp_tensors = {
                    layer.attn_norm, layer.attn_post_norm, layer.attn_q_norm, layer.attn_k_norm,
                    layer.wqkv, layer.wqkv_s, layer.wqkv_b,
                    layer.wq, layer.wq_s, layer.wq_b,
                    layer.wk, layer.wk_s, layer.wk_b,
                    layer.wv, layer.wv_s, layer.wv_b,
                    layer.wo, layer.wo_s, layer.wo_b,
                    layer.ffn_gate, layer.ffn_gate_s,
                    layer.ffn_up, layer.ffn_up_s,
                    layer.ffn_down, layer.ffn_down_s,
                    layer.nextn.eh_proj, layer.nextn.eh_proj_s,
                    layer.nextn.enorm, layer.nextn.hnorm,
                    layer.nextn.embed_tokens,
                    layer.nextn.shared_head_norm,
                    layer.nextn.shared_head_head, layer.nextn.shared_head_head_s,
                };
                if (layer.nextn.shared_head_norm == nullptr) {
                    mtp_tensors.push_back(model.output_norm);
                }
                if (layer.nextn.shared_head_head == nullptr) {
                    mtp_tensors.push_back(model.output);
                    mtp_tensors.push_back(model.output_s);
                }

                std::vector<ggml_tensor *> split_list;
                std::vector<ggml_tensor *> mirrored_noalloc_list;
                std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> alias_list;
                std::set<const ggml_tensor *> seen;
                bool unsupported = false;
                for (ggml_tensor * t : mtp_tensors) {
                    if (t == nullptr || !seen.insert(t).second) {
                        continue;
                    }
                    if (model.exl3_side_of(t) != nullptr) {
                        unsupported = true;
                        break;
                    }
                    if (t->buffer == nullptr) {
                        continue;
                    }
                    ggml_backend_dev_t tdev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
                    if (tdev == nullptr || ggml_backend_dev_type(tdev) != GGML_BACKEND_DEVICE_TYPE_META) {
                        continue;
                    }
                    ggml_backend_meta_split_state ss {};
                    const bool is_mirrored = ggml_backend_meta_get_tensor_split_state(t, &ss, nullptr) &&
                            ss.axis == GGML_BACKEND_SPLIT_AXIS_MIRRORED && ss.n_segments == 1 && ss.nr[0] == 1;
                    if (is_mirrored) {
                        if (!model.no_alloc()) {
                            ggml_tensor * st = ggml_backend_meta_buffer_get_simple_tensor(t, (size_t) idx, /*mirrored_only =*/ true);
                            if (st != nullptr) {
                                alias_list.emplace_back(t, st);
                                continue;
                            }
                        } else {
                            // no_alloc dry run: create a 0-cost single-device stub so graph reserve stays on single_dev
                            mirrored_noalloc_list.push_back(t);
                            continue;
                        }
                    }
                    split_list.push_back(t);
                }

                if (unsupported) {
                    if (!model.no_alloc()) {
                        LLAMA_LOG_WARN("%s: GGML_TS_DRAFT_ONE_CARD=%ld skipped (EXL3 MTP weight side tensors); keeping -sm tensor MTP\n",
                                __func__, idx);
                    }
                } else if (single_dev != nullptr) {
                    ggml_backend_buffer_type_t dst_buft = ggml_backend_dev_buffer_type(single_dev);
                    const size_t n_create = split_list.size() + mirrored_noalloc_list.size();
                    if (n_create > 0) {
                        ggml_init_params ip = { /*.mem_size =*/ (n_create + 2) * ggml_tensor_overhead(), /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
                        draft_one_card_ctx.reset(ggml_init(ip));
                        if (!draft_one_card_ctx) {
                            throw std::runtime_error("failed to create context for single-card MTP weights");
                        }
                    }
                    std::vector<std::pair<const ggml_tensor *, ggml_tensor *>> copy_pairs;
                    copy_pairs.reserve(split_list.size());
                    size_t est_bytes = 0;
                    const size_t align = ggml_backend_buft_get_alignment(dst_buft);
                    for (ggml_tensor * src : split_list) {
                        ggml_tensor * dst = ggml_dup_tensor(draft_one_card_ctx.get(), src);
                        ggml_set_name(dst, src->name);
                        copy_pairs.emplace_back(src, dst);
                        draft_one_card_weights[src] = dst;
                        const size_t sz = ggml_backend_buft_get_alloc_size(dst_buft, dst);
                        est_bytes += align > 1 ? GGML_PAD(sz, align) : sz;
                    }
                    for (ggml_tensor * src : mirrored_noalloc_list) {
                        ggml_tensor * dst = ggml_dup_tensor(draft_one_card_ctx.get(), src);
                        ggml_set_name(dst, src->name);
                        draft_one_card_weights[src] = dst;
                    }
                    for (const auto & [src, st] : alias_list) {
                        draft_one_card_weights[src] = st;
                    }
                    draft_one_card_aliased_count = alias_list.size();

                    if (n_create > 0) {
                        if (model.no_alloc()) {
                            draft_one_card_buf.reset(ggml_backend_buft_alloc_buffer(dst_buft, /*size =*/ 0));
                            if (!draft_one_card_buf) {
                                throw std::runtime_error("failed to allocate placeholder buffer for single-card MTP weights");
                            }
                            for (const auto & [src, dst] : draft_one_card_weights) {
                                dst->buffer = draft_one_card_buf.get();
                            }
                            draft_one_card_mirrored_bytes = est_bytes;
                        } else {
                            draft_one_card_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(draft_one_card_ctx.get(), dst_buft));
                            if (!draft_one_card_buf) {
                                throw std::runtime_error(format("failed to allocate single-card MTP weights (%.1f MiB on %s)",
                                        est_bytes / 1048576.0, ggml_backend_buft_name(dst_buft)));
                            }
                            ggml_backend_buffer_set_usage(draft_one_card_buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
                            std::vector<uint8_t> raw;
                            for (const auto & [src, dst] : copy_pairs) {
                                const size_t nb = ggml_nbytes(src);
                                raw.resize(nb);
                                ggml_backend_tensor_get(src, raw.data(), 0, nb);
                                ggml_backend_tensor_set(dst, raw.data(), 0, nb);
                            }
                            draft_one_card_mirrored_bytes = ggml_backend_buffer_get_size(draft_one_card_buf.get());
                        }
                    }
                    draft_one_card_dev = single_dev;
                }
            }
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    // draft-only vocabulary shortlist: parsed once, kept as a persistent I32 map on the head's device
    {
        const char * path = params.draft_vocab_map;
        const bool is_dspark_ctx = model.arch == LLM_ARCH_DFLASH && model.hparams.dspark_markov_rank > 0;
        // fork: legacy LLAMA_SPEC_DRAFT_VOCAB applies only to MTP contexts (never silently activates on DSpark);
        // DSpark uses explicit --spec-draft-vocab-map <file> or dedicated LLAMA_DSPARK_VOCAB_MAP=<file>.
        if ((path == nullptr || path[0] == '\0' || std::strcmp(path, "auto") == 0 || std::strcmp(path, "auto:rm24h") == 0) &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            if (const char * env = getenv("LLAMA_SPEC_DRAFT_VOCAB"); env != nullptr && env[0] != '\0') {
                path = env;
            }
        } else if (is_dspark_ctx && (path == nullptr || path[0] == '\0')) {
            if (const char * env = getenv("LLAMA_DSPARK_VOCAB_MAP"); env != nullptr && env[0] != '\0') {
                path = env;
            }
        }
        if (path != nullptr && std::strcmp(path, "none") == 0) {
            path = nullptr;
        }
        if (path != nullptr && path[0] != '\0') {
            if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                    llama_tsplit_draft_vocab_wanted()) {
                // [TSPLITVOCAB] LLAMA_TSPLIT_DRAFT_VOCAB=1: built after the backends exist, on the sampler card
                draft_vocab_tsplit_path = path;
                draft_vocab_tsplit_hot  = params.draft_vocab_hot;
            } else if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && draft_one_card_dev == nullptr && (cparams.output_dev == nullptr || model.dspine_codebook == nullptr)) {
                // the head is sharded across the Meta device and backend sampling is unavailable there:
                // the draft scores the full head, so the map tensor is not created (see draft_vocab_direct)
                LLAMA_LOG_WARN("%s: --spec-draft-vocab-map is not used with SPLIT_MODE_TENSOR, the draft scores the full head\n", __func__);
            } else if (!(draft_one_card_dev != nullptr && model.no_alloc()) &&
                    !(cparams.output_dev != nullptr && (model.no_alloc() ||
                    (output_dev_buf != nullptr && ggml_backend_buffer_get_size(output_dev_buf.get()) == 0)))) {
                init_draft_vocab(path, params.draft_vocab_hot);
            } else if (draft_one_card_dev != nullptr && model.no_alloc()) {
                // fit dry run of the single-card MTP drafter: the live pass builds the shortlist on that GPU, count it here
                size_t vb = 0;
                try {
                    init_draft_vocab(path, params.draft_vocab_hot, &vb);
                } catch (const std::exception & e) {
                    LLAMA_LOG_WARN("%s: [L3] fit: draft shortlist not sized (%s)\n", __func__, e.what());
                    vb = 0;
                }
                draft_one_card_vocab_est_bytes = vb;
            }
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
            float       mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                           __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.fused_lid  = true;
    cparams.auto_flid  = true;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);
    // fork UBDEFAULT (Jake 11-22): the dynamic ub ladder is on by default for every context it supports (causal,
    // default context type, no training/embeddings); LLAMA_DEEPCTX_LADDER=0 turns it off, "1" still forces it on.
    // fork DEFPATH: LLAMA_UBDEFAULT=0 is the kill switch for all of UBDEFAULT (the old opt-in ladder comes back).
    const char * ladder = getenv("LLAMA_DEEPCTX_LADDER");
    const char * ubdef = getenv("LLAMA_UBDEFAULT");
    ubdefault = !(ubdef && ubdef[0] == '0');
    dynamic_ubatch = ubdefault ? (!ladder || !ladder[0] || strcmp(ladder, "0") != 0) : (ladder && strcmp(ladder, "1") == 0);

    // fork: small-card prompt ubatch. An MoE model asked for -ub > 6144 on a card with less than
    // LLAMA_UB_SMALL_CARD_FREE_MIB (default 14336) free here (after the weights, before KV and the expert cache;
    // a 12 GB card is ~8 GB here, a 24 GB card ~20 GB) runs -ub 6144: the 12 GB measured pick (one layer-major pass
    // of 17 ubatches with LLAMA_LEAN_PROMPT; 8192 needs a second carry slot and two 128-route tiles per expert,
    // 0.77x prompt). LLAMA_UB_SMALL_CARD_CAP=0 keeps the asked size.
    // fork: LLAMA_LEAN_PROMPT (packed QSA rows mask + direct lists + in-place expert weighting on prompt batches) is
    // the 12 GB pick only: on a 24 GB card it cost prompt 0.980x and writing 0.984x. Unset = on for an MoE model on a
    // small card (same test as the ubatch cap below), off otherwise; the first context decides; an explicit value wins.
    // A no_alloc context (the memory-fit trial pass, logs muted, weights not loaded yet) must not decide: it would
    // test free memory before the weights and stay silent.
    if (!model.no_alloc() && !getenv("LLAMA_LEAN_PROMPT")) {
        bool lean = false;
        size_t free = 0, total = 0;
        if (model.hparams.n_expert > 0 && !model.devices.empty() &&
            ggml_backend_dev_type(model.devices[0].dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            const char * e = getenv("LLAMA_UB_SMALL_CARD_FREE_MIB");
            ggml_backend_dev_memory(model.devices[0].dev, &free, &total);
            lean = (free >> 20) < (size_t) (e ? atoll(e) : 14336);
        }
#ifdef _WIN32
        _putenv_s("LLAMA_LEAN_PROMPT", lean ? "1" : "0");
#else
        setenv("LLAMA_LEAN_PROMPT", lean ? "1" : "0", 0);
#endif
        if (lean) {
            LLAMA_LOG_WARN("%s: small card (%zu MiB free): LLAMA_LEAN_PROMPT on (=0 turns it off)\n", __func__, free >> 20);
        }
    }

    // fork: small-card prompt plan. Without these a 12 GB or 10 GB card falls back to 512-token chunks (about 273 tok/s on
    // a 100K prompt). Host carry + async staging: 12 GB 9.33x, 10 GB 7.30x prompt, writing unchanged. Below
    // LLAMA_UB_TINY_CARD_FREE_MIB (default 6400; a 12 GB card is ~7.8 GB here, a 10 GB card ~5.7 GB) the plan also needs
    // the smaller VRAM keep reserve. The first real context (the main model) decides; an explicit value of each variable
    // wins; LLAMA_SMALL_CARD_AUTO=0 keeps all of them off. The carry's RAM rule stays in llama_b1::begin (5 GiB floor).
    // The plan is for AI+ expert files only: with a 3XS file, B1 at -ub 6144 gave different greedy text fresh vs restored
    // (scid3, cause not named), so 3XS keeps its -ub 6144 cap and chunks unless the caller sets these variables.
    const bool small_plan_file = [&] {
        for (const auto & layer : model.layers) {
            for (const auto * weight : {layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps,
                                       layer.ffn_gate_up_exps}) {
                if (weight && (ggml_ai4_rate(weight->type) != 0 || ggml_ait_rate(weight->type) != 0 || weight->type == GGML_TYPE_AI65NL)) {
                    return true;
                }
            }
        }
        return false;
    }();
    if (small_plan_file && !model.no_alloc() && model.hparams.n_expert > 0 && !model.devices.empty() &&
        ggml_backend_dev_type(model.devices[0].dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
        static bool small_decided = false;
        const char * small_auto = getenv("LLAMA_SMALL_CARD_AUTO");
        if (!small_decided && (!small_auto || atoi(small_auto) != 0)) {
            const char * lim = getenv("LLAMA_UB_SMALL_CARD_FREE_MIB");
            const char * tiny = getenv("LLAMA_UB_TINY_CARD_FREE_MIB");
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(model.devices[0].dev, &free, &total);
            const auto set_unset = [](const char * name, const char * value) {
                if (!getenv(name)) {
#ifdef _WIN32
                    _putenv_s(name, value);
#else
                    setenv(name, value, 0);
#endif
                }
            };
            if ((free >> 20) < (size_t) (lim ? atoll(lim) : 14336)) {
                const bool is_tiny = (free >> 20) < (size_t) (tiny ? atoll(tiny) : 6400);
                set_unset("LLAMA_B1_HOST_CARRY", "1");
                set_unset("LLAMA_B1_HOST_CARRY_ASYNC", "1");
                if (is_tiny) {
                    set_unset("LLAMA_B1_KEEP_AUTO_MIN_MIB", "1024");
                }
                LLAMA_LOG_WARN("%s: small card (%zu MiB free): prompt host carry + async%s on (LLAMA_SMALL_CARD_AUTO=0 turns them off)\n",
                               __func__, free >> 20, is_tiny ? " + keep auto" : "");
            }
        }
        small_decided = true;
    }

    if (model.hparams.n_expert > 0 && !model.devices.empty()) {
        static const bool cap_on = [] { const char * e = getenv("LLAMA_UB_SMALL_CARD_CAP"); return !e || atoi(e) != 0; }();
        static const size_t lim_mib = [] { const char * e = getenv("LLAMA_UB_SMALL_CARD_FREE_MIB"); return (size_t) (e ? atoll(e) : 14336); }();
        static const size_t tiny_mib = [] { const char * e = getenv("LLAMA_UB_TINY_CARD_FREE_MIB"); return (size_t) (e ? atoll(e) : 6400); }();
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(model.devices[0].dev, &free, &total);
        small_prompt_card = ggml_backend_dev_type(model.devices[0].dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
                ((total > 0 && (total >> 20) < 23552) || (free >> 20) < lim_mib);
        const bool adaptive = llama_b1::adaptive_passes_enabled(small_prompt_card);
        const char * layer_major = getenv("LLAMA_B1");
        const char * packed = getenv("LLAMA_B1_FFN");
        const bool adaptive_legacy = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && adaptive &&
                layer_major && atoi(layer_major) > 0 && (!packed || atoi(packed) == 0);
        // fork: adaptive B1 keeps the requested size until its layer scratch fit fails.
        if (cparams.n_ubatch > 2048 && cap_on && !adaptive_legacy && ggml_backend_dev_type(model.devices[0].dev) == GGML_BACKEND_DEVICE_TYPE_GPU && (free >> 20) < lim_mib) {
            // 10 GB uses 2048; the legacy 12 GB path keeps 6144.
            const uint32_t cap = small_plan_file && (free >> 20) < tiny_mib ? 2048 : 6144;
            if (cparams.n_ubatch > cap) {
                LLAMA_LOG_WARN("%s: small card (%zu MiB free < %zu): n_ubatch %u -> %u (LLAMA_UB_SMALL_CARD_CAP=0 keeps it)\n",
                               __func__, free >> 20, lim_mib, cparams.n_ubatch, cap);
                cparams.n_ubatch = cap;
            }
        }
    }

    if (cparams.n_rs_seq > 0) {
        const uint32_t n_batch_min = cparams.n_rs_seq + 2;
        if (cparams.n_ctx < n_batch_min) {
            throw std::runtime_error(
                format("n_ctx (%u) must be at least n_rs_seq + 2 (%u)", cparams.n_ctx, n_batch_min));
        }
        if (cparams.n_batch < n_batch_min) {
            LLAMA_LOG_WARN("%s: n_batch (%u) is too small for n_rs_seq=%u; increasing to %u\n", __func__,
                           cparams.n_batch, cparams.n_rs_seq, n_batch_min);
            cparams.n_batch = n_batch_min;
        }
        if (cparams.n_ubatch < n_batch_min) {
            LLAMA_LOG_WARN("%s: n_ubatch (%u) is too small for n_rs_seq=%u; increasing to %u\n", __func__,
                           cparams.n_ubatch, cparams.n_rs_seq, n_batch_min);
            cparams.n_ubatch = n_batch_min;
        }
    }

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // [D1] LLAMA_D1_HEAD scope decision (design 3.1). It is made before the backend samplers below call set_sampler,
    // so the d1 refusal there also covers -bs.
    {
        llama_d1_scope_in din;
        din.head_path   = getenv("LLAMA_D1_HEAD");
        din.ctx_default = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;
        din.embeddings  = cparams.embeddings;
        din.mtp_chain   = cparams.mtp_chain;
        din.no_alloc    = model.no_alloc();
        if (model.output) {
            din.out_type = (int) model.output->type;
            din.out_ne0  = model.output->ne[0];
            din.out_ne1  = model.output->ne[1];
        }
        din.n_embd  = model.hparams.n_embd;
        din.n_vocab = model.vocab.n_tokens();
        std::shared_ptr<llama_d1_head> d1_head;
        std::string d1_msg;
        const auto env_int = [](const char * name, long def) {
            const char * v = getenv(name);
            return v && v[0] ? strtol(v, nullptr, 10) : def;
        };
        switch (llama_d1_scope(din, model.d1, d1_head, d1_msg)) {
            case LLAMA_D1_SCOPE_UNSET: break;
            case LLAMA_D1_SCOPE_OFF:   LLAMA_LOG_INFO("d1: off for this context (%s)\n", d1_msg.c_str()); break;
            case LLAMA_D1_SCOPE_WARN:  LLAMA_LOG_WARN("d1: off for this context (%s)\n", d1_msg.c_str()); break;
            case LLAMA_D1_SCOPE_ERROR: throw std::runtime_error("d1: " + d1_msg);
            case LLAMA_D1_SCOPE_ON:
                {
                    // [EXACTHEAD] the 8 GB AIF25 head needs only the top 64 (study: sampled TV 0 at R=64)
                    const bool aif25 = din.out_type == (int) GGML_TYPE_AIF25_U2;
                    int n_top = (int) std::max(0L, env_int("LLAMA_D1_N", aif25 ? 64 : 256));
                    const int eager = (int) std::max(0L, env_int("LLAMA_D1_EAGER_MAX", std::max<long>(64, 8L * cparams.n_seq_max)));
                    const int n_thr = (int) std::max(1L, env_int("LLAMA_D1_THREADS", std::min<long>(cparams.n_threads, 8)));
                    // [EXACTHEAD] the sigma certificate: statistically exact (Jake 11-21), so on by default whenever the
                    // sidecar carries output_exact.gl2; LLAMA_D1_CERT=0 is its kill switch, LLAMA_D1_CERT=1 requires it
                    llama_d1_cert cert;
                    const long cert_env = env_int("LLAMA_D1_CERT", -1);
                    cert.on = cert_env != 0 && (cert_env > 0 || d1_head->gl2 != nullptr);
                    if (cert.on) {
                        if (!d1_head->gl2) {
                            throw std::runtime_error("d1: LLAMA_D1_CERT=1 but the sidecar " + d1_head->path +
                                    " has no output_exact.gl2 (remake it with d1_make_sidecar.py --stats)");
                        }
                        const auto env_float = [](const char * name, float def) {
                            const char * v = getenv(name);
                            return v && v[0] ? strtof(v, nullptr) : def;
                        };
                        cert.k      = (int) std::max(1L, env_int("LLAMA_D1_CERT_K", 20));
                        cert.sigma  = std::max(0.0f, env_float("LLAMA_D1_CERT_SIGMA", 6.0f));
                        cert.margin = std::max(0.0f, env_float("LLAMA_D1_CERT_MARGIN", 0.1f));
                        if (n_top > 0 && n_top < cert.k) {
                            LLAMA_LOG_WARN("d1: raising LLAMA_D1_N from %d to LLAMA_D1_CERT_K=%d (certificate needs at least k exact candidates)\n",
                                    n_top, cert.k);
                            n_top = cert.k;
                        }
                    }
                    d1 = std::make_unique<llama_d1_ctx>(d1_head, n_top, eager, n_thr, cert);
                    d1->fused       = env_int("LLAMA_D1_FUSED", 0) != 0; // [EXACTHEAD] r3 fused pick: OFF (f100 11-22: 4x slower on real rows)
                    d1->audit_every = (int) std::max(0L, env_int("LLAMA_D1_AUDIT", 0));
                    if (d1->audit_every > 0) {
                        LLAMA_LOG_WARN("d1: LLAMA_D1_AUDIT=%d: every %d-th rescored row is checked against the full exact head "
                                "(slow, exactness gate only)\n", d1->audit_every, d1->audit_every);
                    }
                    LLAMA_LOG_WARN("d1: %s head + exact rescore of top N=%d from %s (rows %s, eager_max %d, threads %d, pick %s)\n",
                            ggml_type_name(model.output->type), n_top, d1_head->path.c_str(),
                            ggml_type_name(d1_head->type), eager, n_thr, d1->fused ? "fused (LLAMA_D1_FUSED=1)" : "separate");
                    if (cert.on) {
                        LLAMA_LOG_WARN("d1: certificate on (statistically exact: a missed top-%d row has probability ~1e-9 per "
                                "row at %.1f sigma): k=%d sigma=%.2f margin=%.3f (head max group error %.4g); LLAMA_D1_CERT=0 turns it off\n",
                                cert.k, cert.sigma, cert.k, cert.sigma, cert.margin, d1_head->gl2_max);
                    } else {
                        LLAMA_LOG_WARN("d1: certificate off (%s)\n", cert_env == 0 ? "LLAMA_D1_CERT=0" : "sidecar has no output_exact.gl2");
                    }
                    const char * gv = getenv("LLAMA_MTP_GPU_VERIFY");
                    const char * tv = getenv("LLAMA_MTP_TOPK_VERIFY");
                    if ((gv && gv[0] && strcmp(gv, "0") != 0) || (tv && tv[0] && atoi(tv) != 0)) {
                        LLAMA_LOG_WARN("d1: LLAMA_MTP_GPU_VERIFY / LLAMA_MTP_TOPK_VERIFY are set, but they would verify on the "
                                "coarse card head: refused, verification stays on the CPU with the exact rows\n");
                    }
                } break;
        }
    }

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.moe_cache_auto      = params.moe_cache_size == 0 && cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF;
    cparams.moe_cache_size      = params.moe_cache_size == SIZE_MAX ? 0 : params.moe_cache_size;
    cparams.moe_cache_cpu_share = params.moe_cache_cpu_share;

    // resolved after flash attention, see resolve_fused_ops()
    {
        // llamAmpere: default OFF; 0.7 candidate 'upstream multi-seq kv_rows' pending a gated test
        // opt-in with LLAMA_KV_ROWS=1 (still needs flash_attn + the probe, see resolve_fused_ops()).
        // kv_rows (FA src[9] here, upstream uses src[5]) never combines with SJ-KVaRN, QSA rows,
        // kv-stream or TurboQuant/TQ K/V caches; llm_graph_n_kv_rows() and build_attn_mha assert this too.
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        const char * LLAMA_KV_ROWS         = getenv("LLAMA_KV_ROWS");
        const bool   kv_rows_opt_in        = LLAMA_KV_ROWS && strcmp(LLAMA_KV_ROWS, "1") == 0;

        auto kv_rows_turbo = [](ggml_type t) {
            return t == GGML_TYPE_TURBO2_0 || t == GGML_TYPE_TURBO3_0 || t == GGML_TYPE_TURBO4_0 ||
                   t == GGML_TYPE_TQ5_0    || t == GGML_TYPE_TQ6_0;
        };

        // LSA and kv_rows share FLASH_ATTN_EXT src[9]: LLAMA_KV_ROWS=1 is ignored while LSA is on. Warn once per
        // process, before the chain below (an SJ-KVaRN / kv-stream / TQ line there would otherwise hide the LSA reason)
        const bool kv_rows_lsa = llama_lsa_cfg().mode != llama_lsa_config::OFF;
        if (kv_rows_opt_in && kv_rows_lsa && !LLAMA_KV_ROWS_DISABLE) {
            static std::atomic<int> kv_rows_lsa_warned{-1};
            if (llama_log_once(kv_rows_lsa_warned)) {
                LLAMA_LOG_WARN("%s: LLAMA_KV_ROWS=1 ignored: kv_rows cannot be combined with LSA (LLAMA_LSA); "
                        "this warning is printed once\n", __func__);
            }
        }

        if (LLAMA_KV_ROWS_DISABLE) {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        } else if (!kv_rows_opt_in) {
            cparams.auto_fkvr = false;
        } else if (params.sj_kvarn_bits_k != 0 || params.sj_kvarn_bits_v != 0) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_ROWS=1 ignored: kv_rows cannot be combined with SJ-KVaRN\n", __func__);
            cparams.auto_fkvr = false;
        } else if (params.kv_stream_arena_mib > 0) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_ROWS=1 ignored: kv_rows cannot be combined with kv-stream\n", __func__);
            cparams.auto_fkvr = false;
        } else if (kv_rows_turbo(params.type_k) || kv_rows_turbo(params.type_v)) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_ROWS=1 ignored: kv_rows cannot be combined with TurboQuant/TQ K/V types (%s/%s)\n",
                    __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
            cparams.auto_fkvr = false;
        } else if (model.arch == LLM_ARCH_QWEN4EXP) {
            LLAMA_LOG_WARN("%s: LLAMA_KV_ROWS=1 ignored: kv_rows cannot be combined with QSA selected rows\n", __func__);
            cparams.auto_fkvr = false;
        } else if (kv_rows_lsa) {
            cparams.auto_fkvr = false; // warned once above
        } else {
            cparams.auto_fkvr = cparams.kv_unified;
        }
    }

    // expert keep policy (#215 draft, lossless for the output; #217 trunk map, lossy)
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        if (params.moe_draft_keep >= 0) {
            cparams.moe_keep_default = params.moe_draft_keep;
            LLAMA_LOG_INFO("%s: MTP draft MoE expert keep = %d (experts at route rank >= %d run only when resident on the device; verify is unchanged)\n",
                    __func__, params.moe_draft_keep, params.moe_draft_keep);
        }
    } else if (params.moe_keep_map != nullptr && params.moe_keep_map[0] != '\0') {
        std::string error;
        if (!llama_parse_moe_keep_map(params.moe_keep_map, (int32_t) model.hparams.n_layer_all,
                cparams.moe_keep_default, cparams.moe_keep_layer, error)) {
            throw std::runtime_error(std::string("invalid MoE keep map: ") + error);
        }
        LLAMA_LOG_WARN("%s: LOSSY MoE expert keep map '%s' active: non-resident experts past the per-layer route rank are left out, answers change\n",
                __func__, params.moe_keep_map);
    }

    // SJ-KVaRN keeps one sink/ring stream per sequence in every mode; --kv-unified shares the sealed-record
    // pool between them instead (every sequence may address the whole context), so the rest of the context
    // runs the per-sequence-stream path: unified off, n_ctx_seq = n_ctx
    const bool sj_kvarn_shared_pool = params.sj_kvarn_bits_k > 0 && params.sj_kvarn_bits_v > 0 &&
        params.kv_unified && params.n_seq_max > 1;
    if (sj_kvarn_shared_pool) {
        cparams.kv_unified = false;
        LLAMA_LOG_INFO("%s: SJ-KVaRN with kv_unified: per-sequence streams over one shared record pool\n", __func__);
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified || sj_kvarn_shared_pool) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx = cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    if (ubdefault && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc()) {
        const char * loan = getenv("LLAMA_UB_KV_LOAN");
        LLAMA_LOG_INFO("%s: dynamic ub ladder %s: ceiling %u rows, fit/boot reserve %u rows, KV-tail loan %s "
                "(LLAMA_DEEPCTX_LADDER=0 off, LLAMA_UB_FIT_ROWS, LLAMA_UB_KV_LOAN=0)\n", __func__,
                dynamic_ubatch ? "on" : "off", dynamic_ubatch ? std::min(cparams.n_ubatch, 4096u) : cparams.n_ubatch,
                dynamic_ubatch && cparams.causal_attn && !cparams.training && !cparams.embeddings ?
                        std::min(cparams.n_ubatch, llama_ub_fit_rows_cfg()) : cparams.n_ubatch,
                loan && loan[0] == '0' ? "off" : "on");
    }
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                       __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n", __func__,
                       cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // [FOLDAHEAD] LLAMA_SPEC_DRAFT_PRIO=high (default off): a drafter context (MTP head context, DSpine / EAGLE3
        // drafter) creates its GPU main streams at the highest stream priority, so its kernels go ahead of the
        // LLAMA_GDN_FOLD_AHEAD=1 fold (lowest priority) and of the default-priority streams. Unset: nullptr params.
        static const bool draft_prio_high = [] {
            const char * e = getenv("LLAMA_SPEC_DRAFT_PRIO");
            return e != nullptr && strcmp(e, "high") == 0;
        }();
        const bool is_drafter = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ||
                model.arch == LLM_ARCH_DFLASH || model.arch == LLM_ARCH_EAGLE3;
        const char * gpu_params = draft_prio_high && is_drafter ? "stream_priority=high" : nullptr;
        if (gpu_params) {
            LLAMA_LOG_WARN("%s: LLAMA_SPEC_DRAFT_PRIO=high: drafter context GPU streams at the highest priority\n", __func__);
        }
        // GPU backends
        if (draft_one_card_dev != nullptr) {
            ggml_backend_t backend = ggml_backend_dev_init(draft_one_card_dev,
                    ggml_backend_dev_type(draft_one_card_dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? gpu_params : nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(draft_one_card_dev)));
            }
            backends.emplace_back(backend);
        } else {
            for (const auto & dev : model.devices) {
                ggml_backend_t backend = ggml_backend_dev_init(dev.dev,
                        ggml_backend_dev_type(dev.dev) == GGML_BACKEND_DEVICE_TYPE_GPU ? gpu_params : nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other && draft_one_card_dev == nullptr) {
            const llama_model * model_other = llama_get_model(cparams.ctx_other);
            if (model_other != nullptr) {
                ggml_backend_dev_t other_embd_dev = (model_other->tok_embd && model_other->tok_embd->buffer)
                        ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(model_other->tok_embd->buffer))
                        : nullptr;
                // only the Gemma 4 assistant drops the target's Meta backend (its shared KV is mirrored onto its own GPU).
                // A DFlash/DSpine drafter keeps it: device-side layer-input injection reads the target's Meta buffer
                // through that backend (supports_embd_row), so it must stay as in the flag-off -devd path.
                const bool local_single_card_draft = llama_ts_draft_one_card_env() &&
                        model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
                        model.arch == LLM_ARCH_GEMMA4_ASSISTANT;
                for (const auto & dev_other : model_other->devices) {
                    if (local_single_card_draft &&
                            ggml_backend_dev_type(dev_other.dev) == GGML_BACKEND_DEVICE_TYPE_META &&
                            other_embd_dev != dev_other.dev) {
                        draft_meta_skipped.push_back(dev_other.dev);
                        continue;
                    }
                    const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                            [&](const llama_device & dev) {
                                return dev.dev == dev_other.dev ||
                                       (ggml_backend_dev_type(dev.dev) == GGML_BACKEND_DEVICE_TYPE_META &&
                                        ggml_backend_dev_type(dev_other.dev) == GGML_BACKEND_DEVICE_TYPE_META &&
                                        ggml_backend_dev_supports_buft(dev.dev, ggml_backend_dev_buffer_type(dev_other.dev)));
                            });
                    if (found) {
                        continue;
                    }
                    ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                    if (backend == nullptr) {
                        throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                    }
                    backends.emplace_back(backend);
                }
            }
        }

        // [TSPLITBS] LLAMA_TSPLIT_BACKEND_SAMPLER=1: under tensor split the backend sampler chains (draft top-k, -bs)
        // run on the meta device's first card instead of falling back to CPU sampling; build_sampling() gathers the
        // vocab-split logits rows onto it. Unset or 0 = off (CPU sampling, as before).
        // Scope: the extra card must only ever run the sampler nodes. The scheduler offers every op whose weight sits
        // in host memory to each higher-priority backend (op offload), and this card would accept prompt matmuls, so
        // the flag is refused (CPU sampling, as with the flag off) when any weight other than the token embedding is in
        // host memory (-ngl below all layers, -ot / CPU-MoE overrides, host expert buffers).
        const char * tsplitbs_host_weight = nullptr;
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && llama_tsplit_backend_sampler_wanted(cparams.ctx_type)) {
            if (model.has_tensor_overrides()) {
                tsplitbs_host_weight = "tensor buffer overrides (-ot / CPU-MoE)";
            } else if (model.n_gpu_layers() <= model.hparams.n_layer_all) {
                tsplitbs_host_weight = "-ngl below all layers";
            } else {
                for (const auto & [name, t] : model.tensors_by_name) {
                    if (t == model.tok_embd || t->buffer == nullptr) {
                        continue;
                    }
                    if (ggml_backend_buffer_is_host(t->buffer)) {
                        tsplitbs_host_weight = name.c_str();
                        break;
                    }
                }
            }
            if (tsplitbs_host_weight) {
                LLAMA_LOG_WARN("%s: [TSPLITBS] backend sampler card not used: weights in host memory (%s); "
                        "using CPU sampling\n", __func__, tsplitbs_host_weight);
            }
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && llama_tsplit_backend_sampler_wanted(cparams.ctx_type) && !tsplitbs_host_weight) {
            for (auto & backend : backends) {
                if (!ggml_backend_is_meta(backend.get()) || ggml_backend_meta_n_backends(backend.get()) == 0) {
                    continue;
                }
                ggml_backend_dev_t dev0 = ggml_backend_get_device(ggml_backend_meta_simple_backend(backend.get(), 0));
                ggml_backend_t bs = dev0 ? ggml_backend_dev_init(dev0, nullptr) : nullptr;
                if (bs == nullptr) {
                    LLAMA_LOG_WARN("%s: [TSPLITBS] cannot start a %s backend for the samplers; using CPU sampling\n",
                            __func__, dev0 ? ggml_backend_dev_name(dev0) : "first-card");
                    break;
                }
                backend_tsplit_sampler = bs;
                // WARN, not INFO: the server's default verbosity drops library INFO lines, and the gate greps this line
                LLAMA_LOG_WARN("%s: [TSPLITBS] backend samplers run on %s (LLAMA_TSPLIT_BACKEND_SAMPLER=%s, %s context)\n",
                        __func__, ggml_backend_dev_name(dev0),
                        getenv("LLAMA_TSPLIT_BACKEND_SAMPLER") ? getenv("LLAMA_TSPLIT_BACKEND_SAMPLER") : "unset = default on",
                        cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP ? "MTP draft" : "non-MTP");
                break;
            }
            if (backend_tsplit_sampler) {
                backends.emplace_back(backend_tsplit_sampler);
            }
        }

        // [TSPLITVOCAB] the draft shortlist head is a plain (non-split) copy of the shortlisted rows on the sampler card:
        // the shortlist logits are then computed where the sampler chain runs, no logits gather
        if (!draft_vocab_tsplit_path.empty()) {
            if (backend_tsplit_sampler) {
                draft_vocab_tsplit_backend = backend_tsplit_sampler;
                init_draft_vocab(draft_vocab_tsplit_path.c_str(), draft_vocab_tsplit_hot);
            } else {
                LLAMA_LOG_WARN("%s: [TSPLITVOCAB] draft vocabulary shortlist not applied under tensor split: needs the sampler card "
                        "(LLAMA_TSPLIT_BACKEND_SAMPLER on); the draft scores the full head\n", __func__);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // [#175] one-bit packed KQ mask (opt-in LLAMA_KQ_MASK_PACKED=1): the CUDA and CPU flash-attention kernels read
        // the mask one bit per KV position; other backends, models that reshape or slice the mask themselves, ALiBi
        // (non-binary mask values), KV streaming and training keep the f16 mask
        {
            const char * env = getenv("LLAMA_KQ_MASK_PACKED");
            bool ok = env && atoi(env) != 0;
            for (auto & backend : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
                ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
                const char * name = reg ? ggml_backend_reg_name(reg) : "";
                if (strcmp(name, "CUDA") != 0 && strcmp(name, "CPU") != 0 && strcmp(name, "BLAS") != 0) {
                    ok = false;
                }
            }
            switch (model.arch) {
                case LLM_ARCH_QWEN4EXP:
                case LLM_ARCH_T5:
                case LLM_ARCH_T5ENCODER:
                case LLM_ARCH_DEEPSEEK4:
                case LLM_ARCH_GLM5_NEXT:
                case LLM_ARCH_MINIMAX_M3:
                    ok = false;
                    break;
                default:
                    break;
            }
            ok = ok && cparams.flash_attn && cparams.kv_stream_arena_mib == 0 && !model.hparams.use_alibi;
            // the LSA probe edits an f16 mask: LLAMA_LSA_PACKED=1 gives the LSA layers their own f16 input and keeps the
            // packed mask for the rest; otherwise the whole context uses the f16 mask while LSA is on
            ok = ok && (llama_lsa_cfg().mode == llama_lsa_config::OFF || llama_lsa_cfg().packed);
            cparams.kq_mask_packed = ok;
            if (env) {
                LLAMA_LOG_INFO("%s: packed KQ mask       = %s\n", __func__, ok ? "on" : "off");
            }
        }

        // LSA config at WARN once per context: the config static is first built inside the server's memory-fit dry
        // run, whose logger demotes WARN to DEBUG, so a line logged only there never reaches server.log
        if (llama_lsa_cfg().mode != llama_lsa_config::OFF) {
            LLAMA_LOG_WARN("%s: LSA probe ON (lossy): %s\n", __func__, llama_lsa_describe().c_str());
            llama_lsa_log_epoch_bump(); // one-shot graph-build lines fire again for this context
            // the SJ-KVaRN row split (CUDA, default on) stays off while LSA is on; an explicit GGML_SJKVARN_ROWSPLIT wins.
            // Set before any graph runs: the CUDA backend reads the variable once, at its first verify node.
            if (getenv("GGML_SJKVARN_ROWSPLIT") == nullptr) {
#ifdef _WIN32
                _putenv_s("GGML_SJKVARN_ROWSPLIT", "0");
#else
                setenv("GGML_SJKVARN_ROWSPLIT", "0", 0);
#endif
                LLAMA_LOG_INFO("%s: LSA on: SJ-KVaRN row split off (GGML_SJKVARN_ROWSPLIT=0)\n", __func__);
            }
        }

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn =
                    (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            // reserve room for speculative verification batches up front: growing the pinned output
            // buffer later costs a cudaFreeHost/cudaMallocHost pair (~60 ms) in the middle of decoding
            const int32_t n_outputs_init = std::min<int32_t>(std::max<int32_t>(params.n_seq_max, LLAMA_OUTPUT_RESERVE_MIN), cparams.n_outputs_max);
            if (output_reserve(n_outputs_init) < (uint32_t) n_outputs_init) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                           ggml_backend_buffer_name(buf_output.get()),
                           ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    if (!hparams.vocab_only) {
        const uint64_t kv_stream_arena_bytes         = uint64_t(cparams.kv_stream_arena_mib) * 1024ULL * 1024ULL;
        uint64_t       kv_stream_stage_bytes         = kv_stream_arena_bytes;
        uint64_t       kv_stream_minimum_stage_bytes = 0;

        // TurboQuant: this fork's MLA/indexer caches (DSA/DSV4/MSA) and the
        // recurrent memory implementation compress or index the KV store in
        // ways block KV streaming's uniform-page-size pool does not model -
        // same exclusion set as this fork's now-removed PR #326 attempt.
        // DFLASH only needs the exclusion when its DSpark stages hold a
        // single MLA-style K per position (dsv4_hc_mult > 0); the plain
        // multi-head-K variant behaves like an ordinary unified cache.
        // TurboQuant: SWA (iSWA) architectures are no longer blanket-excluded
        // here - llama_kv_cache_iswa/llama_memory_hybrid_iswa now forward the
        // streaming params to their base cache (see llama-kv-cache-iswa.cpp),
        // and llama_context::kv_stream_switch_phase/process_ubatch resolve
        // targets via llama_memory_i::get_kv_stream_targets() rather than a
        // fixed set of dynamic_casts, so an un-wired memory type (e.g.
        // llama_memory_hybrid_idx) fails closed with a clean error instead
        // of the hard crash this exclusion used to prevent.
        //
        // LLM_ARCH_DEEPSEEK4 (llama_kv_cache_dsv4) stays excluded, along with
        // DEEPSEEK32/GLM_DSA (llama_kv_cache_dsa) and MINIMAX_M3
        // (llama_kv_cache_msa). kv_csa has streaming plumbing wired up (see
        // llama-kv-cache-dsv4.cpp), but real-model KL-divergence testing
        // against a real DeepSeek-V4 model found a genuine, large, and
        // arena-size-independent correctness regression (mean KLD 0.07, max
        // 4.3, vs ~0.000000 for every other architecture validated this
        // way) when streaming is enabled. The initial hypothesis - that the
        // shared page-geometry function in fattn.cu mis-sizes the V region
        // for kv_csa's K-only shape, since DSV4's compressed-cache attention
        // (models/deepseek4.cpp, build_attn_mha with k_all passed as both K
        // and V) always needs a real V-shaped region even though the
        // persistent cache doesn't store V - was tested and RULED OUT: the
        // KLD was bit-identical whether or not that geometry path reserved a
        // V region at all. The actual root cause is still unidentified;
        // likely candidates are DSV4's online-compression bookkeeping
        // (state_pos/state_persist_*/state_snapshot_* row addressing in
        // llama_kv_cache_dsv4_context::comp_plan) not surviving the
        // resident-cache/ring-buffer model correctly, but this needs
        // dedicated investigation into that machinery before re-enabling.
        // The same K-only cache shape is used by DSA's kv_mla and by plain
        // MLA, so - although neither has been empirically tested against a
        // real model - both should be treated as similarly unverified until
        // this is root-caused, not assumed safe by extension of Phase 4's
        // (inspection-only, never-tested) conclusion that MLA "just works"
        // via the generalized single-cache path.
        const bool kv_stream_unified_kv_cache = !llm_arch_is_recurrent(model.arch) &&
                                                model.arch != LLM_ARCH_MINIMAX_M3 && model.arch != LLM_ARCH_GLM_DSA &&
                                                model.arch != LLM_ARCH_DEEPSEEK32 && model.arch != LLM_ARCH_DEEPSEEK4 &&
                                                (model.arch != LLM_ARCH_DFLASH || hparams.dsv4_hc_mult == 0) &&
                                                // without SWA, qwen4exp builds llama_memory_hybrid_idx (a per-token
                                                // indexer cache beside the attention one), which does not carry the
                                                // streaming parameters. with SWA it takes the hybrid-iswa path like
                                                // any other hybrid model, which does stream.
                                                (model.arch != LLM_ARCH_QWEN4EXP ||
                                                 hparams.swa_type != LLAMA_SWA_TYPE_NONE);

        const llama_kv_stream_config stream_config = {
            /*.arena_bytes         =*/kv_stream_arena_bytes,
            /*.minimum_arena_bytes =*/kv_stream_arena_bytes == 0 ? uint64_t(0) : uint64_t(1),
            /*.unified_kv_cache    =*/kv_stream_unified_kv_cache,
            /*.context_default     =*/cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT,
            /*.single_sequence     =*/cparams.n_seq_max == 1,
            /*.flash_attention     =*/cparams.flash_attn,
            /*.kv_offload          =*/cparams.offload_kqv,
            /*.swa_full_conflict   =*/params.swa_full && hparams.is_swa_any(),
        };
        const auto stream_validation = llama_kv_stream_config_validate(stream_config);
        if (!stream_validation.valid) {
            throw std::runtime_error(stream_validation.error);
        }
        // TurboQuant: a no_alloc context (e.g. common_get_device_memory_data's
        // no_alloc=true measurement pass, used to size the parent model for
        // MTP) never actually allocates backend buffers, so llama_kv_cache's
        // own streaming-attach loop skips it (see the matching !hparams.no_alloc
        // guard in llama-kv-cache.cpp). Building the phase arena here anyway
        // would leave it with no cache ever attached, and kv_stream_switch_phase
        // would then fail closed with a confusing "requires a memory type with
        // a streamable KV cache" error on every no_alloc measurement pass.
        if (stream_validation.enabled && !model.no_alloc()) {
            using page_bytes_fn_t = bool (*)(ggml_type, ggml_type, uint32_t, uint32_t, uint32_t, uint32_t, size_t *);
            using arena_new_fn_t  = void * (*) (ggml_backend_dev_t, size_t);
            using arena_free_fn_t = void (*)(void *);
            using arena_set_compute_fn_t = bool (*)(void *, size_t, size_t);
            using arena_buffer_type_fn_t = ggml_backend_buffer_type_t (*)(void *);
            using graph_reset_fn_t       = bool (*)(ggml_backend_t);

            // llama_kv_cache's constructor may itself upgrade K away from the
            // requested type (turbo auto-asymmetric on high-GQA-ratio models -
            // see llama-kv-cache.cpp). Size this bootstrap pre-scan off the
            // same effective type it will actually construct with, or the
            // streaming runtime's internal page-count arithmetic can end up
            // inconsistent with what gets allocated.
            const ggml_type stream_type_k =
                llama_kv_cache_resolve_stream_type_k(model, hparams, params.type_k, params.type_v);

            // TURBO_LAYER_ADAPTIVE (see llama-kv-cache.cpp) can give individual
            // layers a different K/V precision than the rest of the cache -
            // including auto-enabling itself with no env var at all whenever
            // type_v is turbo2 on an >=8-layer model. The streamed page pool
            // has one page size and one buffer type for the whole arena, so a
            // model that would actually get non-uniform per-layer types must
            // be refused here, before ever touching the CUDA runtime, rather
            // than silently packing wrongly-shaped rows into shared pages.
            const int kv_stream_adaptive_mode =
                llama_kv_cache_turbo_layer_adaptive_mode(params.type_v, hparams.n_layer());
            if (kv_stream_adaptive_mode != 0) {
                for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                    if (!hparams.has_kv(il) || hparams.is_recr(il) || (hparams.is_swa(il) && !params.swa_full)) {
                        continue;
                    }
                    const ggml_type layer_type_k = llama_kv_cache_turbo_layer_adaptive_type_k(
                        kv_stream_adaptive_mode, stream_type_k, params.type_v, il, hparams.n_layer());
                    const ggml_type layer_type_v = llama_kv_cache_turbo_layer_adaptive_type_v(
                        kv_stream_adaptive_mode, stream_type_k, params.type_v, il, hparams.n_layer());
                    if (layer_type_k != stream_type_k || layer_type_v != params.type_v) {
                        throw std::runtime_error(
                            "block KV streaming does not support per-layer mixed KV precision "
                            "(TURBO_LAYER_ADAPTIVE=" +
                            std::to_string(kv_stream_adaptive_mode) +
                            "); the streamed page pool assumes uniform per-layer geometry");
                    }
                }
            }

            ggml_backend_dev_t stream_device       = nullptr;
            size_t             page_bytes          = 0;
            size_t             conversion_bytes    = 0;
            uint32_t           layer_count         = 0;
            uint32_t           stream_head_count_q = 0;
            uint32_t           stream_head_dim_v   = 0;
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                // For iSWA-shaped models (llama_kv_cache_iswa), SWA layers
                // land in kv_swa, not kv_base - and kv_swa only gets a
                // streaming runtime attached when swa_full makes it
                // full-context-length too (see llama-kv-cache-iswa.cpp).
                // Some models (e.g. Gemma-family) have genuinely different
                // per-layer geometry between their SWA and full-attention
                // layers (separate key_length/key_length_swa in the GGUF),
                // so including SWA layers in this scan's uniform-geometry
                // check would wrongly reject models whose actually-streamed
                // layer set (kv_base's non-SWA layers) IS uniform.
                if (!hparams.has_kv(il) || hparams.is_recr(il) || (hparams.is_swa(il) && !params.swa_full)) {
                    continue;
                }
                auto * dev = model.dev_layer(il);
                if (stream_device != nullptr && stream_device != dev) {
                    throw std::runtime_error("block KV streaming requires every attention layer on one CUDA device");
                }
                stream_device = dev;
                ++layer_count;

                auto reg = ggml_backend_dev_backend_reg(dev);
                auto page_bytes_fn =
                    (page_bytes_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kv_stream_page_bytes");
                auto workspace_bytes_fn = (page_bytes_fn_t) ggml_backend_reg_get_proc_address(
                    reg, "ggml_backend_cuda_kv_stream_workspace_bytes");
                if (page_bytes_fn == nullptr || workspace_bytes_fn == nullptr) {
                    throw std::runtime_error("block KV streaming requires the CUDA backend");
                }
                size_t layer_page_bytes       = 0;
                size_t layer_conversion_bytes = 0;
                if (!page_bytes_fn(stream_type_k, params.type_v, hparams.n_embd_head_k(il), hparams.n_embd_head_v(il),
                                   hparams.n_head_kv(il), 256, &layer_page_bytes) ||
                    !workspace_bytes_fn(stream_type_k, params.type_v, hparams.n_embd_head_k(il),
                                        hparams.n_embd_head_v(il), hparams.n_head_kv(il), 256,
                                        &layer_conversion_bytes)) {
                    throw std::runtime_error("invalid block KV streaming page geometry");
                }
                if ((page_bytes != 0 && page_bytes != layer_page_bytes) ||
                    (conversion_bytes != 0 && conversion_bytes != layer_conversion_bytes)) {
                    throw std::runtime_error("block KV streaming requires uniform attention-layer geometry");
                }
                page_bytes          = layer_page_bytes;
                conversion_bytes    = layer_conversion_bytes;
                stream_head_count_q = hparams.n_head(il);
                stream_head_dim_v   = hparams.n_embd_head_v(il);
            }
            if (stream_device == nullptr || page_bytes == 0 || layer_count == 0) {
                throw std::runtime_error("block KV streaming found no attention layers");
            }

            const uint64_t bootstrap_pages = uint64_t(layer_count) + kv_stream_phase_arena.minimum_ring_slots;
            if (bootstrap_pages > std::numeric_limits<uint64_t>::max() / page_bytes ||
                conversion_bytes > std::numeric_limits<uint64_t>::max() - bootstrap_pages * page_bytes) {
                throw std::runtime_error("block KV streaming bootstrap size overflow");
            }
            const uint64_t bootstrap_raw  = conversion_bytes + bootstrap_pages * page_bytes;
            kv_stream_minimum_stage_bytes = (bootstrap_raw + 127ULL) & ~127ULL;
            if (kv_stream_minimum_stage_bytes >= kv_stream_arena_bytes) {
                throw std::runtime_error("block KV streaming arena is too small for bootstrap KV and compute slices");
            }

            // The streamed attention kernel's chunked partial-attention
            // reduction (fattn.cu's ggml_cuda_flash_attn_ext_streamed) draws
            // its scratch buffers from the device's general CUDA memory
            // pool, not from this arena - an arena that fits by itself can
            // still leave too little free VRAM for that pool to grow into
            // during actual inference, which aborts the whole process
            // instead of failing cleanly (see docs/kv-stream.md's "Sizing
            // the arena"). Confirm enough headroom survives reserving the
            // arena for that pool's worst case before ever allocating it.
            // This uses free VRAM as measured right now; other allocations
            // later in context construction (e.g. the compute buffer) are
            // not yet accounted for, so this catches the clearly-too-tight
            // case, not every possible one - the empirical probing in
            // benchmarks/benchmark_kv_stream.py remains the reliable way to
            // size an arena for production.
            {
                using transient_workspace_fn_t = bool (*)(uint32_t, uint32_t, uint32_t, size_t *);
                auto transient_workspace_fn    = (transient_workspace_fn_t) ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(stream_device),
                    "ggml_backend_cuda_kv_stream_transient_workspace_bytes");
                if (transient_workspace_fn == nullptr) {
                    throw std::runtime_error("block KV streaming requires the CUDA backend");
                }
                size_t transient_workspace_bytes = 0;
                if (!transient_workspace_fn(stream_head_count_q, stream_head_dim_v, cparams.n_ubatch,
                                            &transient_workspace_bytes)) {
                    throw std::runtime_error("invalid block KV streaming transient workspace geometry");
                }
                size_t dev_free_bytes  = 0;
                size_t dev_total_bytes = 0;
                ggml_backend_dev_memory(stream_device, &dev_free_bytes, &dev_total_bytes);
                if (kv_stream_arena_bytes > dev_free_bytes ||
                    transient_workspace_bytes > dev_free_bytes - kv_stream_arena_bytes) {
                    throw std::runtime_error(
                        "block KV streaming arena leaves insufficient free VRAM for the streamed "
                        "attention kernel's transient workspace (needs roughly " +
                        std::to_string((transient_workspace_bytes + 1024 * 1024 - 1) / (1024 * 1024)) +
                        " MiB of headroom beyond the arena) - reduce --kv-stream-arena-mib or "
                        "--ubatch-size, or free more device memory");
                }
            }

            auto reg = ggml_backend_dev_backend_reg(stream_device);
            auto arena_new_fn =
                (arena_new_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_phase_arena_new_for_device");
            auto arena_free_fn =
                (arena_free_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_phase_arena_free");
            auto arena_set_compute_fn = (arena_set_compute_fn_t) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_cuda_phase_arena_set_compute");
            auto arena_buffer_type_fn = (arena_buffer_type_fn_t) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_cuda_phase_arena_buffer_type");
            auto graph_reset_fn =
                (graph_reset_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset");
            if (arena_new_fn == nullptr || arena_free_fn == nullptr || arena_set_compute_fn == nullptr ||
                arena_buffer_type_fn == nullptr || graph_reset_fn == nullptr) {
                throw std::runtime_error("block KV streaming phase arena is unavailable");
            }

            kv_stream_phase_arena.arena                  = arena_new_fn(stream_device, kv_stream_arena_bytes);
            kv_stream_phase_arena.free_fn                = arena_free_fn;
            kv_stream_phase_arena.set_compute_fn         = arena_set_compute_fn;
            kv_stream_phase_arena.buffer_type_fn         = arena_buffer_type_fn;
            kv_stream_phase_arena.graph_reset_fn         = graph_reset_fn;
            kv_stream_phase_arena.device                 = stream_device;
            kv_stream_phase_arena.arena_bytes            = kv_stream_arena_bytes;
            kv_stream_phase_arena.page_bytes             = page_bytes;
            kv_stream_phase_arena.conversion_bytes       = conversion_bytes;
            kv_stream_phase_arena.layer_count            = layer_count;
            kv_stream_phase_arena.current_kv_bytes       = kv_stream_minimum_stage_bytes;
            kv_stream_phase_arena.current_compute_offset = kv_stream_minimum_stage_bytes;
            kv_stream_phase_arena.current_compute_bytes  = kv_stream_arena_bytes - kv_stream_minimum_stage_bytes;
            kv_stream_phase_arena.current_ring_slots     = kv_stream_phase_arena.minimum_ring_slots;
            if (kv_stream_phase_arena.arena == nullptr ||
                !arena_set_compute_fn(kv_stream_phase_arena.arena, kv_stream_minimum_stage_bytes,
                                      kv_stream_arena_bytes - kv_stream_minimum_stage_bytes)) {
                throw std::runtime_error("failed to create CUDA block KV streaming phase arena");
            }
            kv_stream_phase_arena.buffer_type = arena_buffer_type_fn(kv_stream_phase_arena.arena);
            if (kv_stream_phase_arena.buffer_type == nullptr) {
                throw std::runtime_error("failed to obtain phase arena CUDA buffer type");
            }
            kv_stream_stage_bytes = kv_stream_minimum_stage_bytes;
            LLAMA_LOG_INFO("%s: experimental block KV streaming enabled, arena = %.2f MiB, bootstrap KV = %.2f MiB\n",
                           __func__, kv_stream_arena_bytes / 1024.0 / 1024.0, kv_stream_stage_bytes / 1024.0 / 1024.0);
        }

        // fork (SWA-GROW): a context that may share the other context's cells (a drafter) never sees its window cache
        // at the decode size, and that cache is never resized again (no-op unless LLAMA_INK_SWA_GROW=1 put it on)
        // fork (UBLOAN): the same for a context whose KV was created at the decode size: -ub for good, then attach
        if (cparams.ctx_other && cparams.ctx_other->ubloan_sj && !cparams.ctx_other->ubloan_off) {
            auto * o = cparams.ctx_other;
            if (!o->ubloan_set(o->ubloan_top, "drafter attach")) {
                throw std::runtime_error("[UBLOAN] the other context's KV did not grow back before the attach");
            }
            o->ubloan_off = true;
            LLAMA_LOG_WARN("%s: [UBLOAN] a drafter shares the main KV: it stays at -ub %u rows (UBLOAN off)\n", __func__, o->ubloan_top);
        }
        if (cparams.ctx_other && cparams.ctx_other->ink_swa_kv) {
            cparams.ctx_other->ink_swa_full("drafter attach");
            if (cparams.ctx_other->ink_swa_small) {
                // attaching now could pin the other context at the decode size for good: fail the attach instead
                throw std::runtime_error("[SWAGROW] the other context's window cache did not grow back before the attach");
            }
            cparams.ctx_other->ink_swa_kv = nullptr;
            LLAMA_LOG_WARN("%s: [SWAGROW] off for the other context (a context attached to it)\n", __func__);
        }

        llama_memory_params params_mem = {
            /*.type_k                =*/params.type_k,
            /*.type_v                =*/params.type_v,
            /*.kv_stream_stage_bytes =*/kv_stream_stage_bytes,
            /*.kv_stream_phase_arena =*/kv_stream_phase_arena.arena,
            /*.kv_stream_maximum_pool_bytes =*/kv_stream_arena_bytes,
            /*.type_s                =*/params.type_s,
            /*.swa_full              =*/params.swa_full,
            /*.ctx_type              =*/cparams.ctx_type,
            /*.mem_other             =*/llama_get_memory(cparams.ctx_other),
            /*.sj_kvarn     =*/ {
                /*.bits_k   =*/ params.sj_kvarn_bits_k,
                /*.bits_v   =*/ params.sj_kvarn_bits_v,
                /*.sink_type =*/ params.sj_kvarn_sink_type,
                /*.sink     =*/ params.sj_kvarn_sink,
                /*.group    =*/ 128,
                /*.tail     =*/ params.sj_kvarn_tail,
                /*.n_ubatch =*/ cparams.n_ubatch,
                /*.body_type =*/ params.sj_kvarn_body_type,
                /*.tail_max =*/ params.sj_kvarn_tail_max,
                /*.edge_layers =*/ params.sj_kvarn_edge_layers,
                /*.edge_bits_k =*/ params.sj_kvarn_edge_bits_k,
                /*.edge_bits_v =*/ params.sj_kvarn_edge_bits_v,
                /*.edge_body_type =*/ params.sj_kvarn_edge_body_type,
                /*.flush_chunk =*/ params.sj_kvarn_flush_chunk,
                /*.resident_cells =*/ params.kv_gpu_tokens,
                /*.shared_pool =*/ sj_kvarn_shared_pool,
                /*.transform   =*/ params.sj_kvarn_transform ? params.sj_kvarn_transform : "",
                /*.draft       =*/ cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP,
            },
            /*.no_alloc              =*/model.no_alloc(),
            /*.dev_override          =*/draft_one_card_dev,
        };

        // fork (UBLOAN, LLAMA_UBLOAN=1): the SJ-KVaRN ring and the window cache are created for the decode-size rows
        // only the Inkling iSWA KV (SJ ring + plain window) is managed (ubloan_init); any other SJ cache keeps -ub rows
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params_mem.sj_kvarn.enabled()) {
            uint32_t rows = 0;
            const char * ue = getenv("LLAMA_UBLOAN");
            if (!llama_ubloan_wanted(cparams.n_ubatch, cparams.n_seq_max, rows)) {
                if (ue && atoi(ue) != 0) {
                    LLAMA_LOG_WARN("%s: [UBLOAN] LLAMA_UBLOAN=1 but not used: -ub %u is not above the decode rows, or several "
                            "sequences, the streamer or cache loan is off, or SWA-GROW is on: off\n", __func__, cparams.n_ubatch);
                }
            } else {
                if (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP) {
                    params_mem.sj_kvarn.ring_ubatch = rows;
                } else {
                    LLAMA_LOG_WARN("%s: [UBLOAN] LLAMA_UBLOAN=1 but this model's KV is not managed (Inkling iSWA only): off\n", __func__);
                }
            }
        }
        // fork (ELASTICMEM): only the target context (LLAMA_CONTEXT_TYPE_DEFAULT without ctx_other, which runs
        // elastic_kv_prepare) with n_parallel > 1 (not -np 1 with SPEC_TREE or CFG) gets the paged MU elastic pool.
        params_mem.sj_kvarn.elastic_mu_owner =
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr && cparams.n_parallel > 1;
        memory.reset(model.create_memory(params_mem, cparams));
        if (!model.no_alloc()) {
            if (auto * mem_recr = llama_fold_mem_recr(memory.get())) {
                for (ggml_tensor * s : mem_recr->s_l) {
                    if (s != nullptr && s->buffer != nullptr) {
                        mem_recr->set_cuda_backend(sj_kvarn_backend(s->buffer));
                        break;
                    }
                }
            }
        }

        // GGML_TS_DRAFT_ONE_CARD: the drafter dropped the target's Meta backend assuming its shared KV was mirrored.
        // If any shared layer still lives on the Meta device (not mirrored), put that backend back (before the
        // ACCEL/CPU backends, the order it had) so the scheduler can read it, as in the flag-off path.
        if (!draft_meta_skipped.empty() && memory && !memory->shared_meta_all_mirrored()) {
            for (ggml_backend_dev_t mdev : draft_meta_skipped) {
                ggml_backend_t backend = ggml_backend_dev_init(mdev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(mdev)));
                }
                auto pos = std::find_if(backends.begin(), backends.end(), [](const ggml_backend_ptr & b) {
                    const auto t = ggml_backend_dev_type(ggml_backend_get_device(b.get()));
                    return t == GGML_BACKEND_DEVICE_TYPE_CPU || t == GGML_BACKEND_DEVICE_TYPE_ACCEL;
                });
                backends.insert(pos, ggml_backend_ptr(backend));
            }
            if (!model.no_alloc()) {
                LLAMA_LOG_WARN("%s: [L3] GGML_TS_DRAFT_ONE_CARD: shared KV not mirrored for every layer, keeping the target Meta backend\n",
                        __func__);
            }
        }
        draft_meta_skipped.clear();

        if (!model.no_alloc()) {
            if (draft_one_card_dev != nullptr) {
                LLAMA_LOG_WARN("%s: [L3] GGML_TS_DRAFT_ONE_CARD engaged (in-model MTP %s): device=%s, mirrored_weights=%.1f MiB (%zu B), aliased_mirrored=%zu tensors\n",
                        __func__, model.arch_name().c_str(), ggml_backend_dev_name(draft_one_card_dev),
                        draft_one_card_mirrored_bytes / 1048576.0, draft_one_card_mirrored_bytes,
                        draft_one_card_aliased_count);
            } else if (cparams.ctx_other != nullptr &&
                    llama_get_model(cparams.ctx_other)->split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
                    model.split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
                const char * env_dev = getenv("GGML_TS_DRAFT_ONE_CARD");
                if (env_dev != nullptr && env_dev[0] != '\0') {
                    const size_t head_bytes = (cparams.output_dev != nullptr && output_dev_buf != nullptr)
                            ? ggml_backend_buffer_get_size(output_dev_buf.get()) : 0;
                    const size_t kv_bytes = memory ? memory->shared_mirror_bytes() : 0;
                    const size_t total_mirrored = head_bytes + kv_bytes;
                    ggml_backend_dev_t ddev = model.dev_output();
                    LLAMA_LOG_WARN("%s: [L3] GGML_TS_DRAFT_ONE_CARD engaged (separate draft %s): device=%s, mirrored=%.1f MiB (%zu B: head=%.1f MiB, shared_kv=%.1f MiB)\n",
                            __func__, model.arch_name().c_str(), ddev ? ggml_backend_dev_name(ddev) : "CPU",
                            total_mirrored / 1048576.0, total_mirrored,
                            head_bytes / 1048576.0, kv_bytes / 1048576.0);
                }
            }
        }
        if (sj_kvarn_shared_pool && params.n_ctx_seq_cap > 0 && params.n_ctx_seq_cap < cparams.n_ctx_seq) {
            // --slot-ctx: every sequence may address the whole pool, but none holds more than the largest slot cap,
            // so the worst-case graph (masks, relative positions) is sized for that cap like a separate stream
            if (auto * kv = llama_sj_kvarn_cache(memory.get())) {
                kv->set_reserve_cap(params.n_ctx_seq_cap);
                if (auto * hy = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
                    if (auto * idx = hy->get_mem_idx()) {
                        idx->set_reserve_cap(params.n_ctx_seq_cap);
                    }
                }
                const uint32_t cap = kv->get_reserve_cap();
                LLAMA_LOG_INFO("%s: graph reserve sized over %u of %u cells per sequence (largest --slot-ctx cap)\n",
                        __func__, cap, cparams.n_ctx_seq);
            }
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft         = ggml_backend_get_default_buffer_type(backend.get());
            auto   backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && (draft_one_card_dev != nullptr || !model.devices.empty())) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                ggml_backend_dev_t dev = draft_one_card_dev ? draft_one_card_dev : model.devices[0].dev;
                auto *       host_buft = ggml_backend_dev_host_buffer_type(dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // [HEADLOAN] (#247): the head the loader kept in host memory goes into a VRAM buffer of its own before the MoE cache
        // is sized, so the boot layout matches the head in the weight buffer; streamed prompts lend that buffer
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc() && llama_ink_headloan_wanted(model.arch) &&
                !model.output_loaned && model.output && model.output->buffer && ggml_backend_buffer_is_host(model.output->buffer) &&
                model.dev_output() && ggml_backend_dev_type(model.dev_output()) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            ink_headloan = std::make_unique<llama_ink_headloan>(model.output, ggml_backend_dev_buffer_type(model.dev_output()));
            if (!ink_headloan->ok()) {
                ink_headloan.reset();
            }
        }
        // fork (INKSMALL2): auto-size the MoE expert cache when the experts live in host memory (-cmoe / -ot ...=CPU) and
        // --moe-cache-mib was not given. Without a cache, Inkling 2 Mini on an 8-12 GB card decodes ~10 tok/s instead of
        // 48-99. Size = free device memory after the weights and KV minus a reserve for the compute buffer and its
        // fill-time growth: 900 + 256 margin + 2 KiB per ctx cell + 1.9 MiB per ubatch row above 512, plus
        // LLAMA_MOE_CACHE_AUTO_RESERVE_MIB (common sets 1400 when a draft model is loaded). Calibrated on Inkling 2 Mini
        // S34d, SJ-KVaRN 4/4, --no-op-offload, ub 512, RTX 3090 capped at 7,168/9,216/11,264 MiB (INKSMALL2).
        // One GPU only; the main context only. Kill switch: LLAMA_MOE_CACHE_AUTO=0 (cache stays off, as before).
        // fork (INKSTREAM): Inkling / Qwen4 with host experts boots at 512 rows whatever -ub is (see the streamer below)
        ink_rows_cap = (((model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP) && !cparams.op_offload) ||
                        (model.arch == LLM_ARCH_QWEN4EXP && llama_moe_cache_host_expert_bytes(model) > 0 && llama_ink_stream::wanted(model))) &&
                dynamic_ubatch && cparams.n_ubatch > 512 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                cparams.causal_attn && !cparams.embeddings && !cparams.training;
        // [INKTSPLIT] under -sm tensor with LLAMA_INK_TSPLIT=1 the one device is the meta device and the cache size is
        // per card: each card holds its slice of every cached expert, so the budget is the free memory of the smallest
        // card (the reserve below is the one-card calibration, not re-measured for two cards)
        const bool ink_tsplit = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && llm_ink_tsplit_on();
        if (cparams.moe_cache_auto && cparams.moe_cache_size == 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !model.no_alloc() &&
                (model.split_mode() != LLAMA_SPLIT_MODE_TENSOR || ink_tsplit)) {
            const char * auto_env = getenv("LLAMA_MOE_CACHE_AUTO");
            const size_t host_bytes = (auto_env && strcmp(auto_env, "0") == 0) ? 0 : llama_moe_cache_host_expert_bytes(model);
            int n_gpu = 0;
            ggml_backend_dev_t gpu = nullptr;
            for (const auto & d : model.devices) {
                if (ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_GPU ||
                        (ink_tsplit && ggml_backend_dev_type(d.dev) == GGML_BACKEND_DEVICE_TYPE_META)) {
                    n_gpu++;
                    gpu = d.dev;
                }
            }
            if (host_bytes > 0 && n_gpu == 1) {
                size_t free = 0, total = 0;
                if (ink_tsplit && ggml_backend_dev_type(gpu) == GGML_BACKEND_DEVICE_TYPE_META) {
                    ggml_backend_meta_device_get_memory_min(gpu, &free, &total);
                } else {
                    ggml_backend_dev_memory(gpu, &free, &total);
                }
                const char * extra_env = getenv("LLAMA_MOE_CACHE_AUTO_RESERVE_MIB");
                // fork (INKVIS): the server loads an mmproj after this context; its GPU weights + compute stay out of
                // the cache as well (the server sets LLAMA_MOE_CACHE_AUTO_MMPROJ_MIB from mtmd_get_memory_usage)
                const char * mmproj_env = getenv("LLAMA_MOE_CACHE_AUTO_MMPROJ_MIB");
                const double extra   = (extra_env ? std::max(0.0, atof(extra_env)) : 0.0) +
                                       (mmproj_env ? std::max(0.0, atof(mmproj_env)) : 0.0);
                // fork (INKSTREAM): with ink_rows_cap the boot scratch stays at 512 rows, but the SWA cache (and the
                // f32 attention scores of a 512-row prompt ubatch) is sized n_swa + n_ubatch: one score copy per extra
                // cell (512 rows x n_head x 4 B). Without it 10ink/12ink at -ub 4096 peaked 12-14 MiB over the line.
                const uint32_t n_swa_max = std::max(model.hparams.n_swa, model.hparams.n_swa_mid);
                const double swa_extra = ink_rows_cap && n_swa_max > 0 ?
                    (double) (cparams.n_ubatch - 512) * 512.0 * model.hparams.n_head() * 4.0 / (1024.0 * 1024.0) : 0.0;
                const double reserve0 = 900.0 + 256.0 + (double) cparams.n_ctx * 2.0 / 1024.0 +
                    std::max(0.0, (double) (ink_rows_cap ? 512u : cparams.n_ubatch) - 512.0) * 1.9 + swa_extra + extra;
                // fork (SMALLFIT): LLAMA_SMALLFIT=1 or --fit-target (fit_margin_free_mib > 0) sizes the cache to the fit line
                const llama_smallfit_cfg sf = llama_smallfit_get();
                const double sf_extra = llama_smallfit_boot_extra_mib(sf, 256.0);
                const double fit_keep_mib = cparams.fit_margin_free_mib > 0 ? (double) cparams.fit_margin_free_mib + 128.0 : 0.0;
                const double fit_extra = fit_keep_mib > 0.0 ? std::max(0.0, fit_keep_mib - 256.0 - 384.0) : 0.0;
                const double reserve = reserve0 + std::max(sf_extra, fit_extra);
                const double free_mib = (double) free / (1024.0 * 1024.0);
                const double want_mib = std::min(free_mib - reserve, (double) host_bytes / (1024.0 * 1024.0) + 64.0);
                if (sf.on) {
                    const double total_mib = (double) total / (1024.0 * 1024.0);
                    LLAMA_LOG_WARN("%s: [SMALLFIT] FIT boot: line %.0f MiB = total %.0f - margin %.0f; keep free %.0f (margin + guard %.0f); "
                                   "weights + KV + context %.0f MiB; reserve %.0f = compute est %.0f + base margin 256 + ub %.0f + swa %.0f + "
                                   "extra %.0f + smallfit %.0f (boot slack %.0f); expert cache %.0f MiB (base %.0f)\n", __func__,
                                   total_mib - sf.margin_mib, total_mib, sf.margin_mib, llama_smallfit_keep_mib(sf), sf.guard_mib,
                                   total_mib - free_mib, reserve, 900.0 + (double) cparams.n_ctx * 2.0 / 1024.0,
                                   std::max(0.0, (double) (ink_rows_cap ? 512u : cparams.n_ubatch) - 512.0) * 1.9, swa_extra, extra,
                                   sf_extra, sf.boot_slack_mib, std::max(0.0, want_mib),
                                   std::max(0.0, std::min(free_mib - reserve0, (double) host_bytes / (1024.0 * 1024.0) + 64.0)));
                }
                if (want_mib >= 256.0) {
                    cparams.moe_cache_size = (size_t) want_mib * 1024 * 1024;
                    LLAMA_LOG_WARN("%s: MoE cache auto-size %.0f MiB (free %.0f MiB - reserve %.0f MiB [ctx %u, ub %u, extra %.0f]; "
                                   "host experts %.0f MiB; --moe-cache-mib N sets it, LLAMA_MOE_CACHE_AUTO=0 turns it off)\n", __func__,
                                   want_mib, free_mib, reserve, cparams.n_ctx, cparams.n_ubatch, extra,
                                   (double) host_bytes / (1024.0 * 1024.0));
                } else {
                    LLAMA_LOG_WARN("%s: MoE cache auto-size: only %.0f MiB would be left (free %.0f - reserve %.0f), cache stays off\n",
                                   __func__, want_mib, free_mib, reserve);
                }
            } else if (host_bytes > 0) {
                LLAMA_LOG_WARN("%s: MoE cache auto-size needs exactly one GPU (found %d); pass --moe-cache-mib N\n", __func__, n_gpu);
            }
        }
        // fork (INKCACHEUX) GS1: env-only LLAMA_MOE_CACHE_DEV_MIB / _SLOTS still build the cache when auto-size skipped (e.g. multi-GPU)
        if (cparams.moe_cache_auto && cparams.moe_cache_size == 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                model.split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
            const char * dm = getenv("LLAMA_MOE_CACHE_DEV_MIB");
            const char * sl = getenv("LLAMA_MOE_CACHE_SLOTS");
            std::vector<double> dm_mib;
            const bool dm_ok = dm && dm[0] && llama_moe_cache_parse_mib_list(dm, dm_mib); // the cache's own parser
            if (dm && dm[0] && !dm_ok) {
                LLAMA_LOG_WARN("%s: LLAMA_MOE_CACHE_DEV_MIB='%s' does not parse: ignored for the env-only cache\n", __func__, dm);
            }
            if ((dm_ok || (sl && atoi(sl) > 0)) && llama_moe_cache_host_expert_bytes(model) > 0) {
                cparams.moe_cache_size = 1024*1024; // the cache reads the env vars for the actual sizes
            }
        }

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel = model.n_devices() > 1 && model.n_gpu_layers() > model.hparams.n_layer_all &&
                                 model.split_mode() == LLAMA_SPLIT_MODE_LAYER && cparams.offload_kqv &&
                                 !model.has_tensor_overrides() &&
                                 cparams.moe_cache_size == 0; // not supported by the MoE cache

        // A draft (MTP) context decodes a few rows at a time and gains nothing from pipeline parallelism,
        // and its plan slots (graph reuse per draft step) only run without it.
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            pipeline_parallel = false;
        }

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto *                 dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        // fork: Reserve only catch-up and small generation graphs for the independent MTP scheduler.
        const char * mtp_async = getenv("GGML_MTP_PREFILL_ASYNC");
        const char * kv_only = getenv("LLAMA_MTP_UPDATE_KV_ONLY");
        const char * mtp_tight = getenv("LLAMA_MTP_RESERVE_TIGHT");
        const char * mtp_scratch = getenv("LLAMA_MTP_PREFILL_SCRATCH");
        ggml_backend_dev_props mtp_props = {};
        ggml_backend_dev_get_props(model.dev_output(), &mtp_props);
        mtp_scratch_enabled = mtp_scratch && strcmp(mtp_scratch, "1") == 0 &&
            (!kv_only || strcmp(kv_only, "0") != 0) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            (model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN4EXP) && model.hparams.n_layer_nextn == 1 && params.ctx_other &&
            model.dev_output() == params.ctx_other->model.dev_output() && model.n_devices() <= 1 &&
            params.ctx_other->model.n_devices() <= 1 && params.ctx_other->model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
            (mtp_props.type == GGML_BACKEND_DEVICE_TYPE_CPU || mtp_props.caps.events);
        if (mtp_scratch_enabled) {
            mtp_scratch_target = params.ctx_other;
            LLAMA_LOG_INFO("%s: LLAMA_MTP_PREFILL_SCRATCH=1: borrow unused target KV for MTP catch-up\n", __func__);
        }
        mtp_reserve_tight = mtp_tight && strcmp(mtp_tight, "1") == 0 &&
            (!kv_only || strcmp(kv_only, "0") != 0) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            (model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN4EXP) && model.hparams.n_layer_nextn == 1;
        mtp_reserve_tight = mtp_reserve_tight || mtp_scratch_enabled;
        if (mtp_reserve_tight) {
            LLAMA_LOG_INFO("%s: LLAMA_MTP_RESERVE_TIGHT=1: reserve KV-only prefill and deferred generation rows\n", __func__);
        }
        mtp_prefill_async = !mtp_scratch_enabled && mtp_async && strcmp(mtp_async, "1") == 0 &&
            (!kv_only || strcmp(kv_only, "0") != 0) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            model.arch == LLM_ARCH_QWEN35 &&
            model.hparams.n_layer_nextn == 1 && params.ctx_other && model.n_devices() <= 1 &&
            model.split_mode() != LLAMA_SPLIT_MODE_TENSOR;
        if (mtp_prefill_async) {
            LLAMA_LOG_INFO("%s: GGML_MTP_PREFILL_ASYNC=1: private MTP compute and scratch buffers\n", __func__);
        }

        // share the target's compute buffers with an MTP context on the same device (default on,
        // LLAMA_SHARED_COMPUTE=0 disables): the two graphs never run at the same time
        {
            const char * env = getenv("LLAMA_SHARED_COMPUTE");
            const bool enabled = env == nullptr || env[0] != '0';
            // not with a tensor split: the meta backend keeps per-device tensor mappings in its compute buffer that
            // the donor's graph allocation resets while the MTP context still reuses its graph (each context gets
            // its own compute buffers instead)
            if (enabled && !mtp_prefill_async && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && params.ctx_other != nullptr &&
                    model.n_devices() <= 1 && params.ctx_other->model.n_devices() <= 1 &&
                    model.dev_output() == params.ctx_other->model.dev_output() &&
                    params.ctx_other->model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
                    model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
                    backend_buft == params.ctx_other->backend_buft &&
                    params.ctx_other->compute_peer == nullptr) {
                compute_peer = params.ctx_other;
                LLAMA_LOG_INFO("%s: MTP context will share the target context's compute buffers\n", __func__);
            }
        }
        const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
        if (shared_experts && strcmp(shared_experts, "1") == 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && !compute_peer) {
            throw std::runtime_error("shared MTP experts require serialized compute on the target device");
        }
        if (cparams.moe_cache_size > 0 && !cparams.op_offload && !getenv("LLAMA_MOE_CACHE_MAX_BATCH")) {
            // fork (INKSMALL2): without op offload, prompt ubatches above the cache's batch cap run their experts on the
            // CPU; 512 (= the small-card ub ceiling) keeps them on the GPU through the cache. Every Inkling 8/10/12 GB row
            // used 512. With op offload the old default 32 stays. LLAMA_MOE_CACHE_MAX_BATCH=32 restores the old value.
#ifdef _WIN32
            _putenv_s("LLAMA_MOE_CACHE_MAX_BATCH", "512");
#else
            setenv("LLAMA_MOE_CACHE_MAX_BATCH", "512", 0);
#endif
            LLAMA_LOG_INFO("%s: MoE cache batch cap 512 (no op offload; LLAMA_MOE_CACHE_MAX_BATCH=32 = old default)\n", __func__);
        }
        if (!model.no_alloc()) {
            // fork (INKMISS): LLAMA_INK_HOST_ARENA / LLAMA_INK_HOST_PIN move or page-lock the host experts (no-op unset)
            ggml_backend_buffer_type_t ink_buft = nullptr;
            for (ggml_backend_t backend : backend_ptrs) {
                if (backend == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
                ggml_backend_dev_t dev = ggml_backend_get_device(backend);
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    ink_buft = ggml_backend_dev_buffer_type(dev);
                    break;
                }
            }
            llama_ink_host_prepare(model, ink_buft);
        }
        if (cparams.moe_cache_size > 0) {
            // fork (PLOAN / ING-S1): true when the prompt streamer below will lend this cache
            // (VMM banks are only enabled inside llama_moe_cache when LLAMA_INK_PLOAN=1 or LLAMA_MOE_KVTAIL=1)
            const bool ploan = ink_rows_cap && !kv_stream_phase_arena.configured &&
                    llama_ink_stream::wanted(model);
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size,
                    cparams.moe_cache_cpu_share, ploan, cparams.moe_prefetch);
            if (moe_cache->size() == 0) {
                moe_cache.reset();
            } else {
                moe_cache->set_op_offload(cparams.op_offload); // read only by LLAMA_MOE_CACHE_FEWROW_CPU
                moe_cache->calibrate(cparams.n_threads, cparams.n_threads_batch); // no-op unless SPLITCAL flags are set
            }
        }
        // [PEERX] GGML_PEER_EXPERTS=1 (default off): the target context's host expert layers on a second card
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            moe_peer = llama_peer_experts::create(model, backend_ptrs);
        }
        // fork (INKSTREAM): prompt ubatches above 512 rows stream the host experts through two VRAM slots, funded by
        // lending the MoE cache. Boot (and the fit's dry run) still reserve 512 rows, so the fit and the cache size
        // are those of -ub 512; the prompt ladder grows the scratch while the cache is lent. LLAMA_INK_STREAM=0 = off.
        // For Qwen4exp, require moe_cache != nullptr so we never allocate streamer slots on top of sched->moe_cache_session.
        ink_rows_cap = ink_rows_cap && !kv_stream_phase_arena.configured &&
                !(model.arch == LLM_ARCH_QWEN4EXP && moe_cache == nullptr);
        if (ink_rows_cap) {
            if (sched_reserve_tokens == 0) {
                sched_reserve_tokens = 512;
            }
            // without the streamer, prompt ubatches stay at 512 rows (the MoE cache batch cap), as with -ub 512
            if (llama_ink_stream::wanted(model) && !model.no_alloc()) {
                for (ggml_backend_t backend : backend_ptrs) {
                    if (backend == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
                    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
                    if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                        ink_stream = std::make_unique<llama_ink_stream>(model, backend);
                        break;
                    }
                }
                if (ink_stream && !ink_stream->ok()) {
                    ink_stream.reset();
                }
                if (ink_stream && moe_cache && llama_ink_ploan_on()) {
                    ink_stream->set_cache(moe_cache.get()); // fork (PLOAN): kept bank experts go device to device
                }
                // fork (CACHELOAN): one GPU cache that can be resized; LLAMA_INK_CACHE_LOAN=0 keeps the boot size
                const char * loan_env = getenv("LLAMA_INK_CACHE_LOAN");
                ink_loan = ink_stream && moe_cache && !(loan_env && strcmp(loan_env, "0") == 0);
                if (ink_loan) {
                    const char * rows_env = getenv("LLAMA_INK_DECODE_ROWS");
                    const uint32_t def_rows = cparams.n_rs_seq > 32 ? std::min<uint32_t>(512u, cparams.n_rs_seq + 2) : 32u;
                    const long v = rows_env && rows_env[0] ? strtol(rows_env, nullptr, 10) : (long) def_rows;
                    ink_loan_rows = v >= 1 && v <= 512 ? (uint32_t) v : def_rows;
                    ink_loan_boot = moe_cache->size();
                    LLAMA_LOG_WARN("%s: [CACHELOAN] on: after a streamed prompt decode reserves %u rows and the MoE cache grows "
                            "from %.0f MiB into the rest (LLAMA_INK_CACHE_LOAN=0 = off)\n", __func__, ink_loan_rows, ink_loan_boot/1048576.0);
                    ink_swa_init(); // fork (SWA-GROW): no-op unless LLAMA_INK_SWA_GROW=1
                }
                LLAMA_LOG_WARN("%s: [INKSTREAM] prompt expert streamer %s (boot scratch %u rows, prompt ceiling %u)\n", __func__,
                        ink_stream ? "on" : "unavailable", sched_reserve_tokens, cparams.n_ubatch);
            }
        }
        ubloan_init(); // fork (UBLOAN): no-op unless LLAMA_UBLOAN=1 created the KV for it
        // fork (SURGE-cache, elastic KV): the KV cache maps its record pages per call; it asks here for VRAM it lacks.
        // LLAMA_ELASTIC_KV_BOOT_UB=N (with LLAMA_ELASTIC_KV=1): boot (and the fit's dry run) reserve N prompt rows, below
        // -ub; the prompt ladder grows to -ub on the KV pages lent while the context is short, and gives them back.
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && sched_reserve_tokens == 0) {
            const char * on = getenv("LLAMA_ELASTIC_KV");
            const char * bu = getenv("LLAMA_ELASTIC_KV_BOOT_UB");
            const long   n  = on && atoi(on) != 0 && bu && bu[0] ? strtol(bu, nullptr, 10) : 0;
            if (n >= 256 && (uint32_t) n < cparams.n_ubatch) {
                if (!dynamic_ubatch) {
                    LLAMA_LOG_WARN("%s: [ELASTICKV] LLAMA_ELASTIC_KV_BOOT_UB=%ld ignored: requires LLAMA_DEEPCTX_LADDER=1\n", __func__, n);
                } else {
                    sched_reserve_tokens = (uint32_t) n;
                    LLAMA_LOG_WARN("%s: [ELASTICKV] boot prompt reserve %ld rows (ceiling -ub %u on lent KV pages)\n", __func__, n, cparams.n_ubatch);
                }
            }
        }
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && params.ctx_other == nullptr) {
            llama_kv_cache * kv = llama_sj_kvarn_cache(memory.get());
            if (kv && kv->elastic_on()) {
                elastic_kv = kv;
                kv->set_elastic_fit_keep_mib(cparams.fit_margin_free_mib);
                elastic_boot_rows = sched_reserve_tokens ? sched_reserve_tokens : cparams.n_ubatch;
                // fork (ELASTICMEM): bind owning CUDA backend for stream-scoped VMM map/unmap (no device-wide sync)
                if (ggml_backend_dev_t edev = kv->elastic_device()) {
                    for (ggml_backend_t be : backend_ptrs) {
                        if (be != backend_tsplit_sampler && ggml_backend_get_device(be) == edev) { kv->elastic_be = be; break; }
                    }
                }
                kv->elastic_make_room         = [this](ggml_backend_dev_t dev, size_t bytes) { return elastic_kv_make_room(dev, bytes); };
                kv->elastic_make_room_prepare = [this](ggml_backend_dev_t dev, size_t bytes) { return elastic_kv_make_room_prepare(dev, bytes); };
                // fork (ELASTICMEM): reserve only transient growth still to come (cur is already absent from dev_free)
                kv->elastic_transient_growth  = [this](ggml_backend_dev_t dev) -> size_t {
                    if (!vram_ledger) { return 0; }
                    size_t cur = 0;
                    const size_t peak = vram_ledger->transient_peak(dev, &cur);
                    return peak > cur ? peak - cur : 0;
                };
            }
        }
        // fork (WIN0LOAN): an MTP draft window cache with a movable window gets the loan
        if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && cparams.draft_attn_window_max > cparams.draft_attn_window) {
            dloan_init();
        }
        // fork (SURGE-cache, MCDET): LLAMA_MOE_CACHE_DET=1 (off by default)
        if (const char * det = getenv("LLAMA_MOE_CACHE_DET"); det && atoi(det) != 0 && moe_cache) {
            moe_cache_det = true;
            // ELASTIC-BOOT-UB F5(b): runtime setter (process-wide, takes effect at the next launch, an explicit
            // GGML_CUDA_MMQ_ID_TILED is kept) instead of an env var a backend launch may already have cached
            bool tiled = false;
            if (ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA")) {
                using set_fn = bool (*)(bool);
                if (auto set = (set_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_mmq_id_tiled")) {
                    tiled = set(true);
                }
            }
            LLAMA_LOG_WARN("%s: [MCDET] MoE cache output independent of history: every expert on the GPU, fixed prompt crossover, "
                    "prompt split independent of the cache loan, tiled MMQ for expert matmuls %s\n", __func__, tiled ? "on" : "OFF");
        }

        sched_reserve();

        // fork (ELASTICMEM): build per-device VRAM ledger only when the elastic KV pool is active
        if (!model.no_alloc() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && elastic_kv && elastic_kv->elastic_on()) {
            vram_ledger_init();
        }

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }
    if (mtp_scratch_target) {
        mtp_scratch_target->mtp_scratch_clients.push_back(this);
    }
    // Publish the backlink only after all throwing initialization has completed.
    if (compute_peer) {
        compute_peer->compute_peer = this;
        if (!model.no_alloc() && !hparams.vocab_only) {
            vram_ledger_attach_peer(compute_peer);
        }
    }
    if (ink_headloan) {
        model.output_loaned = true; // one owner per model: a second context keeps the head where it is
    }
}

// [RTPORT] early PLE page reads (LLAMA_PLE_HINT=1, opt-in). The qwen4exp per-layer n-gram table is a 27 GB lazily
// mapped file region, so most rows a check gathers are not in memory. The check's input step asks the kernel to read
// them (one madvise per row) and the gather then waits for the disk, with the card idle. The guess loop knows each
// check token as soon as it draws it, so it hands the token's n-gram window here; a worker thread computes the same
// rows set_input will and starts their reads while the helper keeps drawing. Advice only: the bytes read are the same.
struct llama_ple_hinter {
    const llama_model & model;
    std::mutex mtx;
    std::condition_variable cv;
    std::vector<int32_t> queue;
    bool stop = false;
    std::thread worker;

    explicit llama_ple_hinter(const llama_model & model) : model(model) {
        worker = std::thread([this] { run(); });
    }
    ~llama_ple_hinter() {
        {
            std::lock_guard<std::mutex> lk(mtx);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
    void run() {
        std::vector<int32_t> rows;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(mtx);
                cv.wait(lk, [this] { return stop || !queue.empty(); });
                if (stop) {
                    return;
                }
                rows.swap(queue);
                queue.clear();
            }
            if (model.ple_warm && model.ple_warm->is_complete()) {
                rows.clear();
                continue;
            }
            llama_prefetch_rows(model.per_layer_tok_embd, rows.data(), rows.size(),
                    model.ram_fit_enabled() ? &model.prefetch_remaining : nullptr);
            rows.clear();
        }
    }
    // the rows of window[n_window - 1] given its predecessors (newest last), as llm_graph_input_qwen4exp_ple does
    void hint(const llama_token * window, int32_t n_window) {
        if (model.ple_warm && model.ple_warm->is_complete()) {
            return;
        }
        const auto & hp = model.hparams;
        const int64_t n_gram   = hp.ple_ngram_size;
        const int64_t per_gram = hp.ple_heads_per_ngram;
        const int64_t eos      = hp.ple_eos_token_id;
        if (n_window < 1 || n_gram < 2 || n_gram > LLAMA_MAX_PLE_NGRAM) {
            return;
        }
        int64_t ctx[LLAMA_MAX_PLE_NGRAM];
        ctx[0] = window[n_window - 1];
        if (ctx[0] < 0) {
            return; // an image position: set_input stands in another token, not worth guessing
        }
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            const llama_token t = cut || s >= n_window ? LLAMA_TOKEN_NULL : window[n_window - 1 - s];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        int32_t rows[LLAMA_MAX_PLE_HEADS];
        int32_t n_rows = 0;
        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hp.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hp.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram && base + g < LLAMA_MAX_PLE_HEADS; ++g) {
                const int64_t h_i = base + g;
                rows[n_rows++] = (int32_t) (mixed % hp.ple_head_vocab_sizes[h_i] + hp.ple_head_offsets[h_i]);
            }
        }
        {
            std::lock_guard<std::mutex> lk(mtx);
            queue.insert(queue.end(), rows, rows + n_rows);
        }
        cv.notify_one();
    }
};

static bool llama_ple_hint_env_enabled() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_PLE_HINT");
        if (!v || !*v) {
            return true;
        }
        char lo[8] = {};
        for (size_t i = 0; v[i] && i + 1 < sizeof(lo); ++i) {
            char c = v[i];
            lo[i] = (c >= 'A' && c <= 'Z') ? (char) (c + ('a' - 'A')) : c;
        }
        if (strcmp(lo, "off") == 0 || strcmp(lo, "false") == 0 || strcmp(lo, "no") == 0) {
            return false;
        }
        char * end = nullptr;
        const long val = strtol(v, &end, 10);
        return !(end != v && val == 0);
    }();
    return on;
}

bool llama_context::ple_hint_needed() const {
    return llama_ple_hint_env_enabled() &&
           model.arch == LLM_ARCH_QWEN4EXP &&
           model.per_layer_tok_embd && model.hparams.ple_n_heads > 0 &&
           !model.ple_cache &&
           !(model.ple_warm && model.ple_warm->is_complete()) &&
           model.can_prefetch.count(model.per_layer_tok_embd) != 0;
}

bool llama_ple_hint_needed(const llama_context * ctx) {
    return ctx && ctx->ple_hint_needed();
}

void llama_ple_hint(llama_context * ctx, const llama_token * window, int32_t n_window) {
    if (ctx) {
        ctx->ple_hint_add(window, n_window);
    }
}

void llama_context::ple_hint_add(const llama_token * window, int32_t n_window) {
    if (!ple_hint_tried) {
        const bool static_ok = llama_ple_hint_env_enabled() &&
                model.arch == LLM_ARCH_QWEN4EXP &&
                model.per_layer_tok_embd && model.hparams.ple_n_heads > 0 &&
                !model.ple_cache &&
                model.can_prefetch.count(model.per_layer_tok_embd) != 0;
        if (!static_ok) {
            ple_hint_tried = true;
            return;
        }
        if (!(model.ple_warm && model.ple_warm->is_complete())) {
            ple_hint_tried = true;
            ple_hint = std::make_unique<llama_ple_hinter>(model);
            LLAMA_LOG_INFO("%s: [RTPORT] early PLE page reads on (LLAMA_PLE_HINT, on-demand disk fallback)\n", __func__);
        }
    }
    if (ple_hint && window) {
        ple_hint->hint(window, n_window);
    }
}

llama_context::~llama_context() {
    gdn_fold_wait(); // [FOLDAHEAD] no fold may still write into the memory freed below
    gdn_fold_log_counts();
    if (gdn_fold.galloc) { ggml_gallocr_free(gdn_fold.galloc); gdn_fold.galloc = nullptr; }
    if (gdn_fold.backend) { ggml_backend_free(gdn_fold.backend); gdn_fold.backend = nullptr; }
    if (sched && (ckpt_async[0].pending || ckpt_async[1].pending)) { ggml_backend_sched_synchronize(sched.get()); } // [CKPTASYNC] no copy lands in freed staging
    for (auto & c : ckpt_async) { if (c.buf) { ggml_backend_buffer_free(c.buf); } if (c.ev) { ggml_backend_event_free(c.ev); } }
    pf_upload.free_all(sched.get()); // [PF-WAVE1] drain & free pinned upload staging before backends go away
    if (ink_stream) {
        ink_stream->disarm(); // its copy stream and events go before the backends
        ink_stream.reset();
    }
    if (d1) {
        d1->drain(); // [EXACTHEAD] count the async rows still in flight
        LLAMA_LOG_WARN("%s\n", d1->summary().c_str()); // [D1] exit counters (gate 8.0(d))
        if (d1->audit_every > 0) {
            LLAMA_LOG_WARN("%s\n", d1->audit_summary().c_str());
        }
    }
    if (pp_warm_thread.joinable()) {
        pp_warm_thread.join();
    }
    if (pp_warm_overlap_held.exchange(false, std::memory_order_acq_rel)) {
        g_pp_overlap_active.fetch_sub(1, std::memory_order_acq_rel);
    }
    if (mtp_pipe.enabled) {
        mtp_pipe_cancel();  // never leave a step waiting on the card for a token
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());  // the pinned flag/row memory is freed before the backends
        }
        LLAMA_LOG_INFO("%s: MTP pipeline: %llu steps, %llu queued ahead, %llu released unused%s\n", __func__,
                (unsigned long long) mtp_pipe.n_steps, (unsigned long long) mtp_pipe.n_deferred,
                (unsigned long long) mtp_pipe.n_cancel, mtp_pipe.failed ? ", stopped after a timeout" : "");
    }
    perf_print_gdn_state_dst(__func__);
    ub_loan_end();
    if (auto * kv = llama_sj_kvarn_cache(memory.get())) {
        kv->scratch_cancel();
    }
    mtp_scratch_end();
    for (auto * client : mtp_scratch_clients) {
        client->mtp_scratch_end();
        client->mtp_scratch_target = nullptr;
        client->mtp_scratch_enabled = false;
    }
    if (mtp_scratch_target) {
        auto & clients = mtp_scratch_target->mtp_scratch_clients;
        clients.erase(std::remove(clients.begin(), clients.end(), this), clients.end());
    }
    if (compute_peer != nullptr) {
        vram_ledger_detach_peer();
        compute_peer->synchronize();
        if (compute_peer->sched) { ggml_backend_sched_set_donor(compute_peer->sched.get(), nullptr); }
        if (compute_peer->compute_peer == this) {
            compute_peer->compute_peer = nullptr;
        }
        compute_peer = nullptr;
    }
    vram_ledger.reset();
    // wait for any pending asynchronous copies into the output buffers before they are freed
    sched_sync_pending = true;
    synchronize();
    // [V082-TOOLSAMP] Release GPU snapshot and fallback allocator after synchronize() and before backends tear down
    {
        std::lock_guard<std::mutex> lk(last_logits.fb_mtx);
        last_logits.fb_gf = nullptr;
        last_logits.fb_allocr.reset();
        last_logits.fb_ctx.reset();
        last_logits.snap_buf.reset();
        last_logits.snap_ctx.reset();
        last_logits.snap_tensor  = nullptr;
        last_logits.snap_backend = nullptr;
    }
    if (ev_h_nextn_written_recorded && ev_h_nextn_written) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
        ev_h_nextn_written_recorded = false;
    }
    tree_commit_sched.reset();
    if (mtp_hidden.consuming && mtp_hidden.consumed) {
        ggml_backend_event_synchronize(mtp_hidden.consumed.get());
    }

    if (!b1_kv_scratch_release()) { GGML_ABORT("cannot return B1 KV scratch"); }

    // [B1] give lent expert layers back to the model before the backends go away
    b1.reset();
    ple_pf.reset();
    if (ink_headloan) { // [HEADLOAN] after synchronize: the head points at its host copy again; the VRAM copy goes
        ink_headloan.reset();
        model.output_loaned = false;
    }
    moe_cache.reset();

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp != size_act && backend_buf_exp_epoch != ggml_backend_sched_get_alloc_epoch(sched.get())) {
                // a peer context sharing this compute buffer (the MTP drafter) grew it after this context reserved
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, grown from %8.4f MiB by a peer sharing it\n",
                                __func__, ggml_backend_buft_name(buft), size_act / (1024.0 * 1024.0),
                                size_exp / (1024.0 * 1024.0));
            } else if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                                __func__, ggml_backend_buft_name(buft), size_act / (1024.0 * 1024.0),
                                size_exp / (1024.0 * 1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                               __func__, ggml_backend_buft_name(buft), size_act / (1024.0 * 1024.0),
                               size_exp / (1024.0 * 1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

// tokenizer identity for the built-in shortlists: every token string and every BPE merge, in order
// (definition in llama-mtp-vocab-builtin.h, scripts/gen-mtp-vocab-builtin.py computes the same value)
uint64_t llama_model_tokenizer_fingerprint(const llama_model * model) {
    const llama_vocab & vocab = model->vocab;
    llama_fnv1a64 h;
    const uint32_t n = vocab.n_tokens();
    for (uint32_t i = 0; i < n; ++i) {
        const char * text = vocab.token_get_text((llama_token) i);
        h.add(text, std::strlen(text));
        const uint8_t z = 0;
        h.add(&z, 1);
    }
    const uint8_t sep = 1;
    h.add(&sep, 1);
    for (const auto & m : vocab.get_bpe_merges()) {
        h.add_str0(m);
    }
    return h.h;
}

// fork (Q4ARCH-G4): single load-time log line when LLAMA_DRAFT_HEAD_Q4=1 quantizes the compact draft head
static void llama_draft_head_q4_log(
        ggml_type src_type, ggml_type dst_type, size_t bytes_before, size_t bytes_after, int64_t t0_us) {
    LLAMA_LOG_WARN("init_draft_vocab: [DRAFTHEADQ4] compact draft head quantized: %s -> %s, %.2f MiB -> %.2f MiB, %.1f ms\n",
            ggml_type_name(src_type), ggml_type_name(dst_type),
            bytes_before / 1048576.0, bytes_after / 1048576.0, (ggml_time_us() - t0_us) / 1e3);
}

static bool llama_hotcold_head_map_rows(
        const ggml_tensor * head,
        const int32_t     * orig_ids,
        int64_t             n_ids,
        int32_t           * out_rows,
        int64_t           * n_hot_out,
        int               * mode_out) {
    if (head == nullptr) {
        return false;
    }
    using map_fn = bool (*)(const ggml_tensor *, const int32_t *, int64_t, int32_t *, int64_t *, int *);
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("CUDA");
    map_fn fn = reg ? (map_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_hotcold_head_map_ids") : nullptr;
    return fn != nullptr && fn(head, orig_ids, n_ids, out_rows, n_hot_out, mode_out);
}

// fork (Q4ARCH-G4): dequantize selected plain head rows and quantize to compact->type in <= 16 MiB host chunks
static void llama_draft_compact_upload_converted(
        const ggml_tensor * head,
        ggml_tensor       * compact,
        const int32_t     * ids,
        int64_t             n_sel,
        int                 n_threads,
        llama_fnv1a64     * hash_out = nullptr) {
    const int64_t K        = head->ne[0];
    const size_t  src_row  = head->nb[1];
    const size_t  dst_row  = compact->nb[1];
    const ggml_type dst_type = compact->type;
    const ggml_type_traits * src_tt = ggml_get_type_traits(head->type);
    GGML_ASSERT(src_tt != nullptr && src_tt->to_float != nullptr);
    GGML_ASSERT(dst_type != GGML_TYPE_F32 && K % ggml_blck_size(dst_type) == 0);
    ggml_quantize_init(dst_type);

    const size_t  chunk_budget = (size_t) 16 * 1024 * 1024;
    const int64_t chunk_max    = std::max<int64_t>(1, std::min<int64_t>(n_sel,
            (int64_t) (chunk_budget / std::max<size_t>(1, src_row + dst_row))));
    std::vector<uint8_t> src_buf((size_t) chunk_max * src_row);
    std::vector<uint8_t> dst_buf((size_t) chunk_max * dst_row);
    const int n_thr = std::max(1, n_threads);

    for (int64_t i0 = 0; i0 < n_sel; i0 += chunk_max) {
        const int64_t cn = std::min(chunk_max, n_sel - i0);
        for (int64_t r = 0; r < cn; ++r) {
            const int32_t id = ids[i0 + r];
            GGML_ASSERT(id >= 0 && id < head->ne[1]);
            ggml_backend_tensor_get(head, src_buf.data() + (size_t) r * src_row, (size_t) id * src_row, src_row);
        }
        const int n_use = (int) std::min<int64_t>(n_thr, cn);
        std::atomic<int64_t> next{0};
        auto worker = [&]() {
            std::vector<float> f32((size_t) K);
            for (int64_t pos; (pos = next.fetch_add(32)) < cn; ) {
                const int64_t end = std::min(cn, pos + 32);
                for (int64_t r = pos; r < end; ++r) {
                    src_tt->to_float(src_buf.data() + (size_t) r * src_row, f32.data(), K);
                    ggml_quantize_chunk(dst_type, f32.data(), dst_buf.data() + (size_t) r * dst_row, 0, 1, K, nullptr);
                }
            }
        };
        std::vector<std::thread> th;
        if (n_use > 1) {
            th.reserve((size_t) n_use - 1);
            for (int t = 1; t < n_use; ++t) {
                th.emplace_back(worker);
            }
        }
        worker();
        for (auto & t : th) {
            t.join();
        }
        const size_t cbytes = (size_t) cn * dst_row;
        if (hash_out != nullptr) {
            hash_out->add(dst_buf.data(), cbytes);
        }
        ggml_backend_tensor_set(compact, dst_buf.data(), (size_t) i0 * dst_row, cbytes);
    }
}

void llama_context::init_draft_vocab(const char * path, int32_t n_hot, size_t * dry_bytes) {
    const int64_t n_vocab = model.vocab.n_tokens();

    // DSpark / DFlash2 drafters keep their own shortlist paths below
    if (model.arch == LLM_ARCH_DFLASH && model.hparams.dspark_markov_rank == 0 &&
            (model.no_alloc() || (model.dspine_codebook == nullptr && model.dspark_markov_w1 == nullptr && model.dflash_selector_hidden == nullptr))) {
        LLAMA_LOG_INFO("%s: draft vocabulary '%s' not used: only an allocated DSpine / DFlash2 lattice drafter reads a shortlist\n", __func__, path);
        return;
    }

    llama_mtp_vocab_map map;
    std::string source = path;

    int64_t auto_size = 0;
    const bool rm24h = std::strcmp(path, "auto:rm24h") == 0;
    const bool ink32k = std::strcmp(path, "auto:ink32k") == 0;
    // fork (GEMMA-VOCAB): "auto:<tag>" names a tagged ordered list (Gemma 4: auto:enzh)
    const char * tag = llama_mtp_vocab_parse_auto_tag(path);
    if (rm24h || ink32k || tag != nullptr || llama_mtp_vocab_parse_auto(path, auto_size)) {
        // pick the list compiled into the binary for this tokenizer + architecture, if there is one
        // [DSPINE2] a DFlash drafter shares the target's tokenizer: look its list up under the target's architecture
        const llama_model & m_key = model.arch == LLM_ARCH_DFLASH && cparams.ctx_other != nullptr ?
                *llama_get_model(cparams.ctx_other) : model;
        const uint64_t fp   = llama_model_tokenizer_fingerprint(&m_key);
        const char *   arch = llm_arch_name(m_key.arch);
        const int32_t n_hot_user = n_hot;
        const llama_mtp_vocab_builtin * b = tag    ? llama_mtp_vocab_builtin_find_tagged(fp, n_vocab, arch, tag, n_hot) :
                                            rm24h  ? llama_mtp_vocab_builtin_find_rm24h(fp, n_vocab, arch, n_hot) :
                                            ink32k ? llama_mtp_vocab_builtin_find_ink32k(fp, n_vocab, arch, n_hot) :
                                                     llama_mtp_vocab_builtin_find(fp, n_vocab, arch, auto_size);
        // fork (GEMMA-VOCAB): "auto" (and its DSJ resolution auto:rm24h) takes the family's default tagged list, with
        // its own hot tail, when no other built-in list matches this tokenizer. Opt-in with LLAMA_TAGGED_VOCAB_AUTO=1
        // until the speed gate passes (unset = the full head as before); an explicit "auto:<tag>" always applies.
        static const bool tagged_auto = [] {
            const char * e = getenv("LLAMA_TAGGED_VOCAB_AUTO");
            return e != nullptr && atoi(e) == 1;
        }();
        if (b == nullptr && tagged_auto && tag == nullptr && !ink32k && auto_size == 0) {
            b = llama_mtp_vocab_builtin_find_tagged(fp, n_vocab, arch, nullptr, n_hot);
        }
        if (b == nullptr && tag != nullptr) {
            LLAMA_LOG_WARN("%s: draft vocabulary '%s': no built-in list tagged '%s' for this tokenizer (fingerprint %016" PRIx64
                    ", %lld tokens, arch %s; tags are case-sensitive), the draft scores the full head\n",
                    __func__, path, tag, fp, (long long) n_vocab, arch);
            return;
        }
        if (b != nullptr && b->ordered_ids != nullptr && n_hot_user > 0 && n_hot != n_hot_user) {
            LLAMA_LOG_WARN("%s: draft vocabulary '%s': the built-in list brings %d hot slots, --spec-draft-vocab-hot %d is not used\n",
                    __func__, path, n_hot, n_hot_user);
        }
        if (b == nullptr) {
            LLAMA_LOG_INFO("%s: draft vocabulary '%s': no built-in shortlist for this tokenizer (fingerprint %016" PRIx64
                    ", %lld tokens, arch %s), the draft scores the full head\n",
                    __func__, path, fp, (long long) n_vocab, arch);
            return;
        }
        map.n_vocab = b->n_vocab;
        map.ids     = llama_mtp_vocab_builtin_ids(*b);
        source      = format("built-in %s (%s family, tokenizer %016" PRIx64 ")", b->name, b->family, fp);
    } else {
        std::ifstream file(path);
        if (!file) {
            throw std::runtime_error(format("cannot open draft vocabulary map '%s'", path));
        }
        map = llama_mtp_vocab_read(file, n_vocab);
    }
    if (map.n_vocab != n_vocab) {
        throw std::runtime_error(format("draft vocabulary map '%s' is for a %lld-token vocabulary, model has %lld",
                    path, (long long) map.n_vocab, (long long) n_vocab));
    }

    // the map lives next to the head it indexes (DSpark borrows the target model's output head via ctx_other)
    const ggml_tensor * head = model.output;
    const llama_model * head_model = &model;
    const llama_model * tiered = nullptr; // [HEADTIERS] the target's head is frequency-tiered
    if (model.hparams.n_layer_nextn > 0 && model.hparams.n_layer() < model.layers.size()) {
        const auto & nextn = model.layers[model.hparams.n_layer()].nextn;
        if (nextn.shared_head_head) {
            head = nextn.shared_head_head;
        }
    }
    if (head != nullptr && !draft_one_card_weights.empty()) {
        auto it = draft_one_card_weights.find(head);
        if (it != draft_one_card_weights.end() && it->second != nullptr) {
            head = it->second;
        }
    }
    // [DSPINE2] a DFlash drafter without its own head (DSpine, DSpark) scores the target's head via ctx_other:
    // the shortlist rows are copied from that head
    if ((head == nullptr || head->buffer == nullptr) && model.arch == LLM_ARCH_DFLASH && cparams.ctx_other != nullptr) {
        const llama_model * model_other = llama_get_model(cparams.ctx_other);
        if (model_other != nullptr) {
            head = cparams.output_dev ? cparams.output_dev : model_other->output;
            head_model = model_other;
            if (head == nullptr && model_other->output_tier[0] != nullptr) {
                tiered = model_other;
                head   = model_other->output_tier[0];
            }
        }
    }
    if ((head == nullptr || head->buffer == nullptr) && model.arch == LLM_ARCH_DFLASH && model.dspine_codebook != nullptr) {
        LLAMA_LOG_WARN("%s: DSpine drafter has no output head to shortlist (no target context), full head\n", __func__);
        return;
    }
    if (head == nullptr || head->buffer == nullptr) {
        throw std::runtime_error("draft vocabulary map: model has no allocated output head");
    }

    const int64_t n_sel = (int64_t) map.ids.size();

    if (n_hot < 0 || (int64_t) n_hot >= n_sel) {
        throw std::runtime_error(format("draft vocabulary hot tail of %d slots is not in [0, %lld)",
                    n_hot, (long long) n_sel));
    }

    // [HEADTIERS] a tiered target head: the compact shortlist head is assembled from the tiers through the map (same-type
    // tiers: raw row copies, equal to the single head's rows); the DSpark graph scores it as a compact head.
    // LLAMA_DRAFT_VOCAB_COMPACT=0 keeps no shortlist (the drafter scores the full tiered head).
    if (dry_bytes != nullptr && (tiered != nullptr || (model.arch == LLM_ARCH_DFLASH && model.dspine_codebook != nullptr))) {
        *dry_bytes = 0; // dry sizing covers the in-model MTP compact head only
        return;
    }
    if (tiered != nullptr) {
        const char * cenv = getenv("LLAMA_DRAFT_VOCAB_COMPACT");
        ggml_backend_buffer_type_t hb = ggml_backend_buffer_get_type(head->buffer);
        ggml_backend_dev_t hd = ggml_backend_buft_get_device(hb);
        if ((cenv && cenv[0] && atoi(cenv) == 0) || tiered->no_alloc() ||
                (!ggml_backend_buft_is_host(hb) && (hd == nullptr || ggml_backend_dev_buffer_type(hd) != hb))) {
            LLAMA_LOG_WARN("%s: draft vocabulary shortlist not applied over the frequency-tiered head, the drafter scores "
                    "the full head\n", __func__);
            return;
        }
        if (n_hot > 0) {
            LLAMA_LOG_WARN("%s: the %d adaptive hot slots are disabled with the tiered compact head (static map)\n", __func__, n_hot);
            n_hot = 0;
        }
        const int n_tiers = tiered->output_tier[2] ? 3 : tiered->output_tier[1] ? 2 : 1;
        ggml_type types[3];
        int64_t   rows_t[3];
        for (int t = 0; t < n_tiers; ++t) {
            types[t]  = tiered->output_tier[t]->type;
            rows_t[t] = tiered->output_tier[t]->ne[1];
        }
        const ggml_type orig_ct = llama_head_tiers_compact_type(types, n_tiers);
        const int64_t   K       = head->ne[0];
        // fork (Q4ARCH-G4): optionally store the tiered compact head as Q4_0 in <= 16 MiB host chunks
        bool use_q4 = llama_draft_head_q4_enabled() && llama_draft_head_q4_can_convert(orig_ct, K);
        for (int t = 0; use_q4 && t < n_tiers; ++t) {
            use_q4 = types[t] == GGML_TYPE_Q4_0 || ggml_get_type_traits(types[t])->to_float != nullptr;
        }
        const ggml_type ct = use_q4 ? GGML_TYPE_Q4_0 : orig_ct;
        std::vector<int32_t> tmap(ggml_nelements(tiered->output_tier_map));
        ggml_backend_tensor_get(tiered->output_tier_map, tmap.data(), 0, tmap.size() * sizeof(int32_t));
        ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
        draft_vocab.ctx.reset(ggml_init(ip));
        draft_vocab.ids = ggml_new_tensor_1d(draft_vocab.ctx.get(), GGML_TYPE_I32, n_sel);
        ggml_set_name(draft_vocab.ids, "draft_vocab_ids");
        draft_vocab.compact = ggml_new_tensor_2d(draft_vocab.ctx.get(), ct, K, n_sel);
        ggml_set_name(draft_vocab.compact, "draft_vocab_compact");
        draft_vocab.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(draft_vocab.ctx.get(), hb));
        if (!draft_vocab.buf) {
            throw std::runtime_error("draft vocabulary map: failed to allocate the tiered compact head");
        }
        ggml_backend_buffer_set_usage(draft_vocab.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(draft_vocab.ids, map.ids.data(), 0, (size_t) n_sel * sizeof(int32_t));
        llama_fnv1a64 rh;
        const int64_t t0 = ggml_time_us();
        const size_t  dst_row   = ggml_row_size(ct, K);
        const int64_t chunk_max = use_q4 ? std::max<int64_t>(1, std::min<int64_t>(n_sel,
                (int64_t) ((size_t) 16 * 1024 * 1024 / std::max<size_t>(1, dst_row)))) : n_sel;
        if (use_q4) {
            ggml_quantize_init(ct);
        }
        std::vector<uint8_t> rows((size_t) chunk_max * dst_row);
        for (int64_t i0 = 0; i0 < n_sel; i0 += chunk_max) {
            const int64_t cn = std::min(chunk_max, n_sel - i0);
            const bool ok = llama_head_tiers_gather_rows(types, rows_t, n_tiers, tmap.data(), (int64_t) tmap.size(),
                    map.ids.data() + i0, cn, K, ct, rows.data(), [&](int t, int64_t r, void * out) {
                        const ggml_tensor * w = tiered->output_tier[t];
                        ggml_backend_tensor_get(w, out, (size_t) r * w->nb[1], w->nb[1]);
                    });
            if (!ok) {
                throw std::runtime_error("draft vocabulary map: a shortlist id or tier map entry is out of range");
            }
            const size_t cbytes = (size_t) cn * dst_row;
            rh.add(rows.data(), cbytes);
            ggml_backend_tensor_set(draft_vocab.compact, rows.data(), (size_t) i0 * dst_row, cbytes);
        }
        if (use_q4) {
            llama_draft_head_q4_log(orig_ct, ct, ggml_row_size(orig_ct, K) * (size_t) n_sel,
                    ggml_nbytes(draft_vocab.compact), t0);
        }
        draft_vocab.compact_src = head;   // output_tier[0]: the DSpark graph matches it as the target's head
        bool all_same = true;
        for (int t = 0; t < n_tiers; ++t) {
            all_same = all_same && types[t] == ct;
        }
        draft_vocab.host  = std::move(map.ids);
        draft_vocab.n_hot = 0;
        LLAMA_LOG_WARN("%s: [HEADTIERS] draft vocabulary shortlist over the tiered head: %lld of %lld tokens from %s, "
                "compact head %s %.1f MiB on %s (%s), rows fnv64 %016llx\n", __func__, (long long) n_sel, (long long) n_vocab,
                source.c_str(), ggml_type_name(ct), ggml_nbytes(draft_vocab.compact) / 1024.0 / 1024.0, ggml_backend_buft_name(hb),
                all_same ? "rows copied" : "rows of the compact type copied, other tier types requantized",
                (unsigned long long) rh.h);
        return;
    }

    // [TSPLITVOCAB] tensor split (LLAMA_TSPLIT_DRAFT_VOCAB=1, MTP context): the head is sharded by vocab rows across the
    // cards, so the one-row-expert path over it does not exist. The shortlist head is a plain copy of the shortlisted
    // head rows (same type, raw bytes: each score is the same row dot product as on the full head) on the sampler card,
    // with the id map beside it; the draft graph scores it there and the backend sampler chain reads the logits on the
    // same card. The hot tail stays live: draft_vocab_apply copies replaced rows out of the sharded head (row reads).
    if (draft_vocab_tsplit_backend != nullptr) {
        ggml_backend_buffer_type_t hb = ggml_backend_buffer_get_type(head->buffer);
        ggml_backend_buffer_type_t tb = ggml_backend_get_default_buffer_type(draft_vocab_tsplit_backend);
        const char * why = nullptr;
        if (!ggml_backend_buft_is_meta(hb)) {
            why = "head is not on the tensor-split device";
        } else if (n_sel >= head->ne[1]) {
            why = "the map has as many rows as the head";
        } else if (!ggml_is_contiguous(head) || ggml_n_dims(head) != 2) {
            why = "head is not a contiguous matrix";
        } else if (ggml_get_type_traits(head->type)->to_float == nullptr || ggml_exl3_bits(head->type) != 0 ||
                ggml_ai4_rate(head->type) != 0 || ggml_ait_rate(head->type) != 0 || llama_draft_vocab_aif_head(head->type) ||
                (head_model->arch == LLM_ARCH_QWEN4EXP && llama_is_ai_slab_type(head->type))) {
            why = "head type has no plain rows (EXL3 / AI+ slabs)";
        } else if (head_model->hadamard_rotations.count(head) || head_model->hadamard_inverses.count(head)) {
            why = "the output head is Hadamard-rotated";
        } else if (head == head_model->output && head_model->output_s != nullptr) {
            why = "the output head has a scale tensor (it stays on the tensor-split device)";
        }
        if (why != nullptr) {
            LLAMA_LOG_WARN("%s: [TSPLITVOCAB] draft vocabulary shortlist not applied (%s: %s %s), the draft scores the full head\n",
                    __func__, why, ggml_get_name(head), ggml_type_name(head->type));
            return;
        }
        // fork (Q4ARCH-G4): optionally quantize the tensor-split shortlist head to Q4_0
        const bool      use_q4 = llama_draft_head_q4_enabled() && llama_draft_head_q4_can_convert(head->type, head->ne[0]);
        const ggml_type ct     = use_q4 ? GGML_TYPE_Q4_0 : head->type;
        ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
        draft_vocab.ctx.reset(ggml_init(ip));
        draft_vocab.ids = ggml_new_tensor_1d(draft_vocab.ctx.get(), GGML_TYPE_I32, n_sel);
        ggml_set_name(draft_vocab.ids, "draft_vocab_ids");
        draft_vocab.compact = ggml_new_tensor_2d(draft_vocab.ctx.get(), ct, head->ne[0], n_sel);
        ggml_set_name(draft_vocab.compact, "draft_vocab_compact");
        draft_vocab.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(draft_vocab.ctx.get(), tb));
        if (!draft_vocab.buf) {
            throw std::runtime_error("draft vocabulary map: failed to allocate the tensor-split shortlist head");
        }
        ggml_backend_buffer_set_usage(draft_vocab.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(draft_vocab.ids, map.ids.data(), 0, (size_t) n_sel * sizeof(int32_t));
        const int64_t t0 = ggml_time_us();
        if (use_q4) {
            const int n_thr = std::max(1, (int) std::min<uint32_t>(cparams.n_threads_batch, 16));
            llama_draft_compact_upload_converted(head, draft_vocab.compact, map.ids.data(), n_sel, n_thr);
            llama_draft_head_q4_log(head->type, ct, ggml_row_size(head->type, head->ne[0]) * (size_t) n_sel,
                    ggml_nbytes(draft_vocab.compact), t0);
        } else {
            const size_t row = head->nb[1];
            GGML_ASSERT(row == draft_vocab.compact->nb[1]);
            std::vector<uint8_t> rows((size_t) n_sel * row);
            for (int64_t i = 0; i < n_sel; ++i) {
                GGML_ASSERT(map.ids[i] >= 0 && map.ids[i] < head->ne[1]);
                ggml_backend_tensor_get(head, rows.data() + (size_t) i * row, (size_t) map.ids[i] * row, row);
            }
            ggml_backend_tensor_set(draft_vocab.compact, rows.data(), 0, rows.size());
        }
        draft_vocab.compact_src = head;
        draft_vocab.compact_raw = true;
        draft_vocab.host  = std::move(map.ids);
        draft_vocab.n_hot = n_hot;
        if (n_hot > 0) {
            draft_vocab.hot.init(draft_vocab.host, n_vocab, n_hot);
        }
        // WARN so it shows at the server's default verbosity (engagement proof + resident memory on that card)
        LLAMA_LOG_WARN("%s: [TSPLITVOCAB] draft shortlist head on %s: %lld of %lld tokens from %s, %d hot slots, "
                "%s %.1f MiB + map %.1f KiB (%s %s, %.2f s)\n", __func__, ggml_backend_buft_name(tb),
                (long long) n_sel, (long long) n_vocab, source.c_str(), n_hot, ggml_type_name(ct),
                ggml_nbytes(draft_vocab.compact) / 1024.0 / 1024.0, (double) n_sel * sizeof(int32_t) / 1024.0,
                use_q4 ? "quantized from" : "row copies of", ggml_get_name(head), (ggml_time_us() - t0) / 1e6);
        return;
    }

    // [DSPINE2] DSpine lattice drafter: all block rows score the shortlist through a compact head whose rows are raw
    // copies of the drafter's own head rows (same type, so the scores are bit-identical to the full head on the
    // shortlisted ids). The hot tail stays live: draft_vocab_refresh copies the replaced rows.
    if (model.arch == LLM_ARCH_DFLASH && model.dspine_codebook != nullptr) {
        ggml_backend_buffer_type_t hb = ggml_backend_buffer_get_type(head->buffer);
        ggml_backend_dev_t hd = ggml_backend_buft_get_device(hb);
        // raw row copies are only valid for plain row-major heads: no rotation folded into the head, no EXL3 rows
        // (rebuilt by llama_draft_compact_build), no AI+ slab layouts
        // a head sharded by tensor split has no plain rows to copy (the Meta buffer only reads whole chunks)
        if (n_sel >= head->ne[1] || !ggml_is_contiguous(head) || ggml_get_type_traits(head->type)->to_float == nullptr ||
                head_model->split_mode() == LLAMA_SPLIT_MODE_TENSOR ||
                head_model->hadamard_rotations.count(head) || head_model->hadamard_inverses.count(head) ||
                (cparams.output_dev != nullptr && (head_model->hadamard_rotations.count(head_model->output) || head_model->hadamard_inverses.count(head_model->output))) ||
                ggml_exl3_bits(head->type) != 0 || ggml_ai4_rate(head->type) != 0 || ggml_ait_rate(head->type) != 0 ||
                (head_model->arch == LLM_ARCH_QWEN4EXP && llama_is_ai_slab_type(head->type)) ||
                (!ggml_backend_buft_is_host(hb) && (hd == nullptr || ggml_backend_dev_buffer_type(hd) != hb))) {
            LLAMA_LOG_WARN("%s: DSpine draft vocabulary shortlist not applied (head %s %s), the lattice scores the full head\n",
                    __func__, ggml_get_name(head), ggml_type_name(head->type));
            return;
        }
        // fork (Q4ARCH-G4): optionally quantize the DSpine shortlist head to Q4_0
        const bool      use_q4 = llama_draft_head_q4_enabled() && llama_draft_head_q4_can_convert(head->type, head->ne[0]);
        const ggml_type ct     = use_q4 ? GGML_TYPE_Q4_0 : head->type;
        ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
        draft_vocab.ctx.reset(ggml_init(ip));
        draft_vocab.ids = ggml_new_tensor_1d(draft_vocab.ctx.get(), GGML_TYPE_I32, n_sel);
        ggml_set_name(draft_vocab.ids, "draft_vocab_ids");
        draft_vocab.compact = ggml_new_tensor_2d(draft_vocab.ctx.get(), ct, head->ne[0], n_sel);
        ggml_set_name(draft_vocab.compact, "draft_vocab_compact");
        draft_vocab.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(draft_vocab.ctx.get(), hb));
        if (!draft_vocab.buf) {
            throw std::runtime_error("draft vocabulary map: failed to allocate the DSpine shortlist head");
        }
        ggml_backend_buffer_set_usage(draft_vocab.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(draft_vocab.ids, map.ids.data(), 0, (size_t) n_sel * sizeof(int32_t));
        if (use_q4) {
            const int64_t t0 = ggml_time_us();
            const int n_thr = std::max(1, (int) std::min<uint32_t>(cparams.n_threads_batch, 16));
            llama_draft_compact_upload_converted(head, draft_vocab.compact, map.ids.data(), n_sel, n_thr);
            llama_draft_head_q4_log(head->type, ct, ggml_row_size(head->type, head->ne[0]) * (size_t) n_sel,
                    ggml_nbytes(draft_vocab.compact), t0);
        } else {
            const size_t row = head->nb[1];
            GGML_ASSERT(row == draft_vocab.compact->nb[1]);
            std::vector<uint8_t> rows((size_t) n_sel * row);
            for (int64_t i = 0; i < n_sel; ++i) {
                GGML_ASSERT(map.ids[i] >= 0 && map.ids[i] < head->ne[1]);
                ggml_backend_tensor_get(head, rows.data() + (size_t) i * row, (size_t) map.ids[i] * row, row);
            }
            ggml_backend_tensor_set(draft_vocab.compact, rows.data(), 0, rows.size());
        }
        draft_vocab.compact_src = head;
        draft_vocab.compact_raw = true;
        draft_vocab.host  = std::move(map.ids);
        draft_vocab.n_hot = n_hot;
        if (n_hot > 0) {
            draft_vocab.hot.init(draft_vocab.host, n_vocab, n_hot);
        }
        LLAMA_LOG_WARN("%s: draft vocabulary shortlist (DSpine lattice): %lld of %lld tokens from %s, %d hot slots, "
                "compact head %s %.1f MiB on %s (%s %s)\n", __func__, (long long) n_sel, (long long) n_vocab,
                source.c_str(), n_hot, ggml_type_name(ct), ggml_nbytes(draft_vocab.compact) / 1024.0 / 1024.0,
                ggml_backend_buft_name(hb), use_q4 ? "quantized from" : "row copies of", ggml_get_name(head));
        return;
    }

    // [#81] compact resident draft head: auto for EXL3 and AI+ heads (no one-row path), LLAMA_DRAFT_VOCAB_COMPACT=1
    // forces it on any head (A/B), =0 keeps the full-head fallback; prism-rotated heads keep their fallback.
    // Row type: iq4_xs from an EXL3 head, q6_K from an AI+ head (the IQ4_XS model's head is Q6_K: same draft-head
    // precision class); LLAMA_DRAFT_VOCAB_COMPACT_TYPE overrides.
    const bool draft_head_q4 = llama_draft_head_q4_enabled();
    bool is_exl3 = false;
    bool is_ai   = false;
    ggml_type q4_before_type = GGML_TYPE_COUNT;
    ggml_type compact_type = GGML_TYPE_COUNT;
    {
        const char * env = getenv("LLAMA_DRAFT_VOCAB_COMPACT");
        const int force = env != nullptr && env[0] != '\0' ? atoi(env) : -1;
        is_exl3 = ggml_exl3_bits(head->type) != 0;
        is_ai   = head_model->arch == LLM_ARCH_QWEN4EXP ? llama_is_ai_slab_type(head->type) : llama_is_ai_v1_slab_type(head->type); // Keep Inkling 2 Mini on v1 slab behavior; allow Qwen4 on v1/v2/AI8H slabs
        const bool full_head = llama_draft_vocab_full_head(head);
        // fork (Q4ARCH-G4): LLAMA_DRAFT_HEAD_Q4=1 builds a Q4_0 compact head when it shrinks plain or AI+ rows
        const ggml_type q4_ref_type = is_ai ? GGML_TYPE_Q6_K : head->type;
        const bool q4_want = draft_head_q4 && !is_exl3 && llama_draft_head_q4_can_convert(q4_ref_type, head->ne[0]);
        const bool want = (dry_bytes != nullptr || !head_model->no_alloc() || q4_want) && !head_model->hadamard_rotations.count(head) &&
                !full_head && n_sel < head->ne[1] && (force == 1 || (force != 0 && (is_exl3 || is_ai || q4_want)));
        if (full_head) {
            LLAMA_LOG_WARN("%s: draft shortlist uses existing %s head (%s), no compact weight copy\n",
                    __func__, ggml_get_name(head), ggml_type_name(head->type));
        }
        if (want) {
            if (q4_want) {
                compact_type   = GGML_TYPE_Q4_0;
                q4_before_type = q4_ref_type;
            } else {
                compact_type = is_ai ? GGML_TYPE_Q6_K : GGML_TYPE_IQ4_XS;
            }
            if (const char * te = getenv("LLAMA_DRAFT_VOCAB_COMPACT_TYPE"); te != nullptr && te[0] != '\0') {
                compact_type = GGML_TYPE_COUNT;
                for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
                    const char * name = ggml_type_name((ggml_type) t);
                    auto ieq = [](const char * a, const char * b) {
                        for (; *a && *b; ++a, ++b) {
                            if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
                                return false;
                            }
                        }
                        return *a == *b;
                    };
                    if (name != nullptr && ieq(name, te)) {
                        compact_type = (ggml_type) t;
                        break;
                    }
                }
                if (compact_type == GGML_TYPE_COUNT || !llama_draft_compact_type_ok(compact_type, head->ne[0])) {
                    throw std::runtime_error(format("LLAMA_DRAFT_VOCAB_COMPACT_TYPE=%s is not one of f32, f16, q8_0, q6_K, "
                                "q5_K, q4_K, q4_0, iq4_xs, iq4_nl for rows of %lld", te, (long long) head->ne[0]));
                }
            }
            if (is_exl3 && (model.exl3_side_of(head) == nullptr || model.exl3_had128 == nullptr ||
                        head->ne[0] % 128 != 0 || head->ne[1] % 128 != 0)) {
                LLAMA_LOG_WARN("%s: EXL3 head %s has no .suh/.svh or no exl3_had128, no compact draft head\n",
                        __func__, ggml_get_name(head));
                compact_type = GGML_TYPE_COUNT;
            } else if (is_ai && (head->ne[1] % 16 != 0 || llama_ai_slab_nbytes(head->type, head->ne[0]) == 0 ||
                        !ggml_is_contiguous(head))) {
                LLAMA_LOG_WARN("%s: AI+ head %s (%s) is not whole 16-row slabs, no compact draft head\n",
                        __func__, ggml_get_name(head), ggml_type_name(head->type));
                compact_type = GGML_TYPE_COUNT;
            } else if (!is_exl3 && !is_ai && (ggml_get_type_traits(head->type)->to_float == nullptr || !ggml_is_contiguous(head))) {
                LLAMA_LOG_WARN("%s: head %s (%s) has no row decoder, no compact draft head\n",
                        __func__, ggml_get_name(head), ggml_type_name(head->type));
                compact_type = GGML_TYPE_COUNT;
            } else {
                // a split (multi-device row) buffer cannot hold the compact head as one tensor
                ggml_backend_buffer_type_t hb = ggml_backend_buffer_get_type(head->buffer);
                ggml_backend_dev_t hd = ggml_backend_buft_get_device(hb);
                if (!ggml_backend_buft_is_host(hb) && (hd == nullptr || ggml_backend_dev_buffer_type(hd) != hb)) {
                    LLAMA_LOG_WARN("%s: head %s is in a split buffer (%s), no compact draft head\n",
                            __func__, ggml_get_name(head), ggml_backend_buft_name(hb));
                    compact_type = GGML_TYPE_COUNT;
                }
            }
        }
    }
    bool use_compact = compact_type != GGML_TYPE_COUNT;
    if (dry_bytes != nullptr) {
        // the same id map + compact head the live pass allocates on the head's buffer type
        ggml_backend_buffer_type_t dbt = ggml_backend_buffer_get_type(head->buffer);
        const size_t align = ggml_backend_buft_get_alignment(dbt);
        auto pad = [&](size_t v) { return align > 1 ? GGML_PAD(v, align) : v; };
        *dry_bytes = pad((size_t) n_sel * sizeof(int32_t)) +
                (use_compact ? pad(ggml_row_size(compact_type, head->ne[0]) * (size_t) n_sel) : 0);
        return;
    }
    if (use_compact && head_model->no_alloc()) {
        // fork (Q4ARCH-G4): no_alloc fit dry run cannot read head bytes; record Q4 compact head size for memory_breakdown
        ggml_backend_buffer_type_t dbt = ggml_backend_buffer_get_type(head->buffer);
        const size_t align = ggml_backend_buft_get_alignment(dbt);
        const size_t bytes = ggml_row_size(compact_type, head->ne[0]) * (size_t) n_sel;
        draft_vocab.compact_est_buft  = dbt;
        draft_vocab.compact_est_bytes = align > 1 ? GGML_PAD(bytes, align) : bytes;
        use_compact = false;
    }

    int64_t hc_n_hot = 0;
    int     hc_mode  = 0;
    const bool hc_active = use_compact && llama_hotcold_head_map_rows(head, nullptr, 0, nullptr, &hc_n_hot, &hc_mode);
    std::vector<int32_t> hc_phys_ids;
    if (hc_active) {
        hc_phys_ids.resize((size_t) n_sel);
        if (!llama_hotcold_head_map_rows(head, map.ids.data(), n_sel, hc_phys_ids.data(), &hc_n_hot, &hc_mode)) {
            LLAMA_LOG_WARN("%s: [Q4-HOTCOLD-HEAD] shortlist row map failed; compact draft head disabled\n", __func__);
            use_compact = false;
        } else if (hc_mode == 2) {
            for (int64_t i = 0; i < n_sel; ++i) {
                if (hc_phys_ids[i] >= hc_n_hot) {
                    LLAMA_LOG_WARN("%s: [Q4-HOTCOLD-HEAD] shortlist entry falls in OUTCOLD cold tail; compact draft head disabled\n", __func__);
                    use_compact = false;
                    break;
                }
            }
        }
    }

    const bool q4_plain_live = use_compact && draft_head_q4 && !is_exl3 && !is_ai &&
            compact_type == GGML_TYPE_Q4_0 && compact_type != head->type;
    const size_t ai_slab_bytes = is_ai ? llama_ai_slab_nbytes(head->type, head->ne[0]) : 0;
    const bool q4_ai_live = use_compact && !is_exl3 && is_ai &&
            !(hc_active && hc_mode == 2) &&
            llama_is_ai_local_slab_type(head->type) &&
            head->ne[1] % 16 == 0 && ai_slab_bytes > 0 &&
            (uint64_t) (head->ne[1] / 16) <= ggml_nbytes(head) / ai_slab_bytes &&
            llama_draft_compact_type_ok(compact_type, head->ne[0]) && compact_type != head->type &&
            llama_draft_hot_ai_enabled();
    if (use_compact && n_hot > 0 && !q4_plain_live && !q4_ai_live) {
        // the hot tail repoints ids at request boundaries; the compact rows are built once at load
        LLAMA_LOG_WARN("%s: the %d adaptive hot slots are disabled with the compact draft head (static map)\n", __func__, n_hot);
        n_hot = 0;
    }

    ggml_init_params ip = { 2*ggml_tensor_overhead(), nullptr, true };
    draft_vocab.ctx.reset(ggml_init(ip));
    draft_vocab.ids = ggml_new_tensor_1d(draft_vocab.ctx.get(), GGML_TYPE_I32, n_sel);
    ggml_set_name(draft_vocab.ids, "draft_vocab_ids");
    if (use_compact) {
        draft_vocab.compact = ggml_new_tensor_2d(draft_vocab.ctx.get(), compact_type, head->ne[0], n_sel);
        ggml_set_name(draft_vocab.compact, "draft_vocab_compact");
    }

    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(head->buffer);
    draft_vocab.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(draft_vocab.ctx.get(), buft));
    if (!draft_vocab.buf) {
        throw std::runtime_error("draft vocabulary map: failed to allocate the id map");
    }
    if (use_compact) {
        ggml_backend_buffer_set_usage(draft_vocab.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    ggml_backend_tensor_set(draft_vocab.ids, map.ids.data(), 0, (size_t) n_sel * sizeof(int32_t));

    if (use_compact && q4_plain_live) {
        // fork (Q4ARCH-G4): chunked plain-head conversion keeps extra host RAM under 64 MiB and keeps hot slots live
        const int64_t t0 = ggml_time_us();
        const int n_thr = std::max(1, (int) std::min<uint32_t>(cparams.n_threads_batch, 16));
        llama_fnv1a64 rh;
        llama_draft_compact_upload_converted(head, draft_vocab.compact, map.ids.data(), n_sel, n_thr, &rh);
        draft_vocab.compact_src = head;
        draft_vocab.compact_raw = true;
        llama_draft_head_q4_log(head->type, compact_type,
                ggml_row_size(head->type, head->ne[0]) * (size_t) n_sel, ggml_nbytes(draft_vocab.compact), t0);
        LLAMA_LOG_WARN("%s: compact draft head: type %s, n_sel %lld, %.1f MiB on %s, from %s (%s) in %.2f s (%d threads), "
                "rows fnv64 %016llx\n", __func__, ggml_type_name(compact_type), (long long) n_sel,
                ggml_nbytes(draft_vocab.compact) / 1024.0 / 1024.0, ggml_backend_buft_name(buft),
                ggml_get_name(head), ggml_type_name(head->type), (ggml_time_us() - t0) / 1e6, n_thr, (unsigned long long) rh.h);
    } else if (use_compact) {
        const int64_t t0 = ggml_time_us();
        // host copies of the head and its EXL3 side data; freed when the rows are built
        const int64_t src_rows  = (hc_active && hc_mode == 2) ? hc_n_hot : head->ne[1];
        const size_t  src_bytes = (hc_active && hc_mode == 2 && is_ai)
            ? (size_t) (hc_n_hot / 16) * ai_slab_bytes
            : ggml_nbytes(head);
        std::vector<uint8_t> head_bytes(src_bytes);
        ggml_backend_tensor_get(head, head_bytes.data(), 0, head_bytes.size());
        std::vector<float> svh, had;
        llama_draft_compact_src src;
        src.data = head_bytes.data();
        src.type = head->type;
        src.K    = head->ne[0];
        src.N    = src_rows;
        if (ggml_exl3_bits(head->type) != 0) {
            const auto * side = model.exl3_side_of(head);
            svh.resize(head->ne[1]);
            had.resize(128 * 128);
            ggml_backend_tensor_get(side->svh, svh.data(), 0, svh.size() * sizeof(float));
            ggml_backend_tensor_get(model.exl3_had128, had.data(), 0, had.size() * sizeof(float));
            src.svh = svh.data();
            src.had = had.data();
        }
        std::vector<uint8_t> rows(ggml_nbytes(draft_vocab.compact));
        const int n_thr = std::max(1, (int) std::min<uint32_t>(cparams.n_threads_batch, 16));
        const int32_t * build_ids = hc_active ? hc_phys_ids.data() : map.ids.data();
        if (!llama_draft_compact_build(src, build_ids, n_sel, compact_type, rows.data(), n_thr)) {
            throw std::runtime_error("draft vocabulary map: building the compact draft head failed");
        }
        ggml_backend_tensor_set(draft_vocab.compact, rows.data(), 0, rows.size());
        draft_vocab.compact_src = head;
        draft_vocab.compact_ai  = q4_ai_live;
        if (q4_ai_live && n_hot > 0) {
            LLAMA_LOG_WARN("%s: [DRAFT-HOT-AI] live adaptive hot slots (%d) enabled for %s compact %s head (LLAMA_DRAFT_HOT_AI=1)\n",
                    __func__, n_hot, ggml_type_name(head->type), ggml_type_name(compact_type));
        }
        llama_fnv1a64 rh;
        rh.add(rows.data(), rows.size());
        if (draft_head_q4 && compact_type == GGML_TYPE_Q4_0 && q4_before_type != GGML_TYPE_COUNT) {
            llama_draft_head_q4_log(q4_before_type, compact_type,
                    ggml_row_size(q4_before_type, head->ne[0]) * (size_t) n_sel, ggml_nbytes(draft_vocab.compact), t0);
        }
        // WARN so it shows at the server's default verbosity: resident memory next to the model weights
        LLAMA_LOG_WARN("%s: compact draft head: type %s, n_sel %lld, %.1f MiB on %s, from %s (%s) in %.2f s (%d threads), "
                "rows fnv64 %016llx\n", __func__, ggml_type_name(compact_type), (long long) n_sel,
                ggml_nbytes(draft_vocab.compact) / 1024.0 / 1024.0, ggml_backend_buft_name(buft),
                ggml_get_name(head), ggml_type_name(head->type), (ggml_time_us() - t0) / 1e6, n_thr, (unsigned long long) rh.h);
    }
    draft_vocab.host = std::move(map.ids);

    draft_vocab.n_hot = n_hot;
    if (n_hot > 0) {
        draft_vocab.hot.init(draft_vocab.host, n_vocab, n_hot);
    }

    // GEMMA-VOCAB: WARN, not INFO: the server hides libllama INFO, and this line is the shortlist's ENGAGED proof
    LLAMA_LOG_WARN("%s: draft vocabulary shortlist: %lld of %lld tokens from %s, map on %s (%.1f KiB), head %s (%s)\n",
            __func__, (long long) n_sel, (long long) n_vocab, source.c_str(), ggml_backend_buft_name(buft),
            (double) n_sel * sizeof(int32_t) / 1024.0, ggml_get_name(head), ggml_type_name(head->type));
    if (n_hot > 0) {
        LLAMA_LOG_INFO("%s: draft vocabulary tail: %d of %lld entries are adaptive hot slots\n",
                __func__, n_hot, (long long) n_sel);
    }
}

void llama_context::draft_vocab_observe(const llama_token * toks, size_t n) {
    if (draft_vocab.n_hot <= 0 || toks == nullptr || n == 0) {
        return;
    }
    draft_vocab.hot.observe(toks, n);
}

int32_t llama_context::draft_vocab_observe_live(const llama_token * toks, size_t n) {
    if (draft_vocab.n_hot <= 0 || draft_vocab.ids == nullptr || toks == nullptr || n == 0) {
        return 0;
    }
    const auto & hv = draft_vocab.hot;
    bool need = false;
    for (size_t i = 0; i < n; ++i) {
        const int32_t id = toks[i];
        if (id >= 0 && id < hv.n_vocab && !hv.static_mask[id] && hv.slot_of[id] < 0) {
            need = true;
            break;
        }
    }
    if (!need) {
        return 0;
    }
    return draft_vocab_apply(draft_vocab.hot.promote_live(toks, n));
}

float llama_context::draft_vocab_coverage(const llama_token * toks, size_t n) {
    if (draft_vocab.ids == nullptr || draft_vocab.host.empty()) {
        return -1.0f;
    }
    if (toks == nullptr || n == 0) {
        return 1.0f;
    }
    if (draft_vocab.listed_stale) {
        draft_vocab.listed.assign((size_t) model.vocab.n_tokens(), 0);
        for (const int32_t id : draft_vocab.host) {
            if (id >= 0 && (size_t) id < draft_vocab.listed.size()) {
                draft_vocab.listed[id] = 1;
            }
        }
        draft_vocab.listed_stale = false;
    }
    size_t hit = 0;
    for (size_t i = 0; i < n; ++i) {
        const llama_token t = toks[i];
        // an id outside the vocabulary (a media placeholder) is not text the shortlist could miss
        hit += t < 0 || (size_t) t >= draft_vocab.listed.size() ? 1 : draft_vocab.listed[t];
    }
    return (float) hit / (float) n;
}

bool llama_context::draft_vocab_set_bypass(bool bypass) {
    bypass = bypass && draft_vocab.ids != nullptr;
    if (bypass == draft_vocab.bypass) {
        return false;
    }
    // the allocated draft graphs hold (or lack) the shortlist nodes: finish what is on the card, then drop them.
    // The next build re-plans; a full-head graph larger than the last reserve is caught by the allocator's own re-plan.
    synchronize();
    draft_vocab.bypass = bypass;
    gf_res_prev_active = nullptr;
    return true;
}

int32_t llama_context::draft_vocab_reset() {
    if (draft_vocab.n_hot <= 0 || draft_vocab.ids == nullptr) {
        return 0;
    }
    return draft_vocab_apply(draft_vocab.hot.reset());
}

int32_t llama_context::draft_vocab_refresh() {
    if (draft_vocab.n_hot <= 0 || draft_vocab.ids == nullptr) {
        return 0;
    }
    return draft_vocab_apply(draft_vocab.hot.select());
}

int32_t llama_context::draft_vocab_apply(const std::vector<llama_mtp_hot_vocab::replacement> & reps) {
    if (reps.empty()) {
        return 0;
    }

    synchronize();

    const int64_t n_sel = draft_vocab.ids->ne[0];
    const int64_t base  = n_sel - draft_vocab.n_hot;

    // [DRAFT-HOT-AI] refresh replaced hot-slot rows from local-slab AI+ head BEFORE mutating ids/host,
    // so any corrupt/NaN slab aborts only the refresh cleanly without leaving ids and compact rows out of sync.
    if (draft_vocab.compact_ai && draft_vocab.compact != nullptr && draft_vocab.compact_src != nullptr) {
        const int64_t t0 = ggml_time_us();
        const ggml_tensor * src = draft_vocab.compact_src;
        ggml_tensor       * dst = draft_vocab.compact;
        const int64_t K   = src->ne[0];
        const size_t  sb  = llama_ai_slab_nbytes(src->type, K);
        const size_t  dr  = dst->nb[1];
        GGML_ASSERT(llama_is_ai_local_slab_type(src->type) && sb > 0 && src->ne[1] % 16 == 0);
        GGML_ASSERT(K == dst->ne[0] && llama_draft_compact_type_ok(dst->type, K));
        GGML_ASSERT((uint64_t) (src->ne[1] / 16) <= ggml_nbytes(src) / sb);
        if (dst->type != GGML_TYPE_F32) {
            ggml_quantize_init(dst->type);
        }

        const size_t n_rep = reps.size();
        int64_t hc_n_hot = 0;
        int     hc_mode  = 0;
        const bool hc_active = llama_hotcold_head_map_rows(src, nullptr, 0, nullptr, &hc_n_hot, &hc_mode);
        if (hc_active && hc_mode == 2) {
            LLAMA_LOG_WARN("%s: [Q4-HOTCOLD-HEAD] adaptive hot refresh skipped under Mode 2 OUTCOLD\n", __func__);
            return 0;
        }
        std::vector<int32_t> phys_ids(n_rep);
        if (hc_active) {
            std::vector<int32_t> orig_ids(n_rep);
            for (size_t i = 0; i < n_rep; ++i) {
                orig_ids[i] = reps[i].id;
            }
            if (!llama_hotcold_head_map_rows(src, orig_ids.data(), (int64_t) n_rep, phys_ids.data(), &hc_n_hot, &hc_mode)) {
                return 0;
            }
        } else {
            for (size_t i = 0; i < n_rep; ++i) {
                phys_ids[i] = reps[i].id;
            }
        }
        // sort replacement indices by (slab_idx, slot) so each unique 16-row slab is fetched & decoded once
        std::vector<size_t> by_slab(n_rep);
        for (size_t i = 0; i < n_rep; ++i) {
            GGML_ASSERT(reps[i].id >= 0 && reps[i].id < src->ne[1]);
            GGML_ASSERT(reps[i].slot >= 0 && reps[i].slot < draft_vocab.n_hot);
            by_slab[i] = i;
        }
        std::sort(by_slab.begin(), by_slab.end(), [&](size_t a, size_t b) {
            const int64_t sa = phys_ids[a] / 16;
            const int64_t sb_i = phys_ids[b] / 16;
            return sa != sb_i ? sa < sb_i : reps[a].slot < reps[b].slot;
        });

        struct slab_group {
            int64_t slab_idx;
            size_t  start;
            size_t  count;
        };
        std::vector<slab_group> groups;
        groups.reserve(n_rep);
        for (size_t i = 0; i < n_rep; ) {
            const int64_t s = phys_ids[by_slab[i]] / 16;
            size_t j = i + 1;
            while (j < n_rep && phys_ids[by_slab[j]] / 16 == s) {
                ++j;
            }
            groups.push_back({s, i, j - i});
            i = j;
        }

        // keep transient host slab buffer <= 16 MiB
        const size_t chunk_slabs = std::max<size_t>(1, std::min<size_t>(groups.size(), ((size_t) 16 * 1024 * 1024) / sb));
        std::vector<uint8_t> slab_buf(chunk_slabs * sb);
        // output rows ordered by slot ascending so contiguous slot runs coalesce into minimal H2D uploads
        std::vector<size_t> by_slot(n_rep);
        for (size_t i = 0; i < n_rep; ++i) {
            by_slot[i] = i;
        }
        std::stable_sort(by_slot.begin(), by_slot.end(), [&](size_t a, size_t b) {
            return reps[a].slot < reps[b].slot;
        });
        std::vector<size_t> rep_to_out(n_rep);
        for (size_t out_i = 0; out_i < n_rep; ++out_i) {
            rep_to_out[by_slot[out_i]] = out_i;
        }
        std::vector<uint8_t> dst_buf(n_rep * dr);

        const int n_thr = std::max(1, (int) std::min<uint32_t>(cparams.n_threads_batch, 16));
        std::atomic<bool> ok{true};
        for (size_t g0 = 0; g0 < groups.size() && ok.load(std::memory_order_relaxed); g0 += chunk_slabs) {
            const size_t gn = std::min(chunk_slabs, groups.size() - g0);
            for (size_t u = 0; u < gn; ++u) {
                ggml_backend_tensor_get(src, slab_buf.data() + u * sb, (size_t) groups[g0 + u].slab_idx * sb, sb);
            }
            const int n_use = (int) std::min<size_t>((size_t) n_thr, gn);
            std::atomic<size_t> next{0};
            auto worker = [&]() {
                std::vector<float> f32_slab((size_t) 16 * (size_t) K);
                int rows_in_slab[16];
                uint8_t * dst_ptrs[16];
                for (size_t u; (u = next.fetch_add(1)) < gn; ) {
                    if (!ok.load(std::memory_order_relaxed)) {
                        return;
                    }
                    const auto & grp = groups[g0 + u];
                    int m = 0;
                    for (size_t k = 0; k < grp.count; ++k) {
                        const size_t ri = by_slab[grp.start + k];
                        rows_in_slab[m] = phys_ids[ri] % 16;
                        dst_ptrs[m]     = dst_buf.data() + rep_to_out[ri] * dr;
                        ++m;
                        if (m == 16 || k + 1 == grp.count) {
                            if (!llama_draft_compact_ai_slab_emit(
                                    src->type, slab_buf.data() + u * sb, K, dst->type,
                                    rows_in_slab, m, dst_ptrs, f32_slab.data())) {
                                ok.store(false, std::memory_order_relaxed);
                                return;
                            }
                            m = 0;
                        }
                    }
                }
            };
            std::vector<std::thread> th;
            if (n_use > 1) {
                th.reserve((size_t) n_use - 1);
                for (int t = 1; t < n_use; ++t) {
                    th.emplace_back(worker);
                }
            }
            worker();
            for (auto & t : th) {
                t.join();
            }
        }

        if (!ok.load(std::memory_order_relaxed)) {
            LLAMA_LOG_WARN("%s: [DRAFT-HOT-AI] slab decode failed for %s; skipping hot refresh to preserve previous slots\n",
                    __func__, ggml_type_name(src->type));
            return 0;
        }

        for (const auto & rep : reps) {
            draft_vocab.host[base + rep.slot] = rep.id;
        }
        draft_vocab.listed_stale = true;
        ggml_backend_tensor_set(draft_vocab.ids, draft_vocab.host.data() + base,
                (size_t) base * sizeof(int32_t), (size_t) draft_vocab.n_hot * sizeof(int32_t));

        // coalesce contiguous hot-slot runs into single H2D transfers
        for (size_t i = 0; i < n_rep; ) {
            size_t j = i + 1;
            while (j < n_rep && reps[by_slot[j]].slot == reps[by_slot[j - 1]].slot + 1) {
                ++j;
            }
            const int32_t slot0 = reps[by_slot[i]].slot;
            ggml_backend_tensor_set(dst, dst_buf.data() + i * dr, (size_t) (base + slot0) * dr, (j - i) * dr);
            i = j;
        }

        static std::atomic<bool> logged{false};
        if (!logged.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_WARN("%s: [DRAFT-HOT-AI] refreshed %zu hot slots (%zu unique %s slabs) in %.1f ms\n",
                    __func__, n_rep, groups.size(), ggml_type_name(src->type), (ggml_time_us() - t0) / 1e3);
        }
        return (int32_t) n_rep;
    }

    for (const auto & rep : reps) {
        draft_vocab.host[base + rep.slot] = rep.id;
    }
    draft_vocab.listed_stale = true;

    // one upload of the whole hot region: cheap at request granularity and keeps the tensor fixed
    ggml_backend_tensor_set(draft_vocab.ids, draft_vocab.host.data() + base,
            (size_t) base * sizeof(int32_t), (size_t) draft_vocab.n_hot * sizeof(int32_t));

    // [DSPINE2] a raw-copy compact head follows its ids: copy the replaced rows from the head
    if (draft_vocab.compact_raw && draft_vocab.compact != nullptr && draft_vocab.compact_src != nullptr &&
            draft_vocab.compact->type != draft_vocab.compact_src->type) {
        // fork (Q4ARCH-G4): convert replaced hot-slot rows from the full head into the Q4 compact type
        const ggml_tensor * src = draft_vocab.compact_src;
        ggml_tensor       * dst = draft_vocab.compact;
        const int64_t K = src->ne[0];
        const ggml_type_traits * src_tt = ggml_get_type_traits(src->type);
        GGML_ASSERT(src_tt != nullptr && src_tt->to_float != nullptr);
        GGML_ASSERT(K == dst->ne[0] && K % ggml_blck_size(dst->type) == 0);
        ggml_quantize_init(dst->type);
        std::vector<uint8_t> src_buf(src->nb[1]);
        std::vector<uint8_t> dst_buf(dst->nb[1]);
        std::vector<float>   f32((size_t) K);
        for (const auto & rep : reps) {
            GGML_ASSERT(rep.id >= 0 && rep.id < src->ne[1]);
            ggml_backend_tensor_get(src, src_buf.data(), (size_t) rep.id * src->nb[1], src->nb[1]);
            src_tt->to_float(src_buf.data(), f32.data(), K);
            ggml_quantize_chunk(dst->type, f32.data(), dst_buf.data(), 0, 1, K, nullptr);
            ggml_backend_tensor_set(dst, dst_buf.data(), (size_t) (base + rep.slot) * dst->nb[1], dst->nb[1]);
        }
    } else if (draft_vocab.compact_raw && draft_vocab.compact != nullptr && draft_vocab.compact_src != nullptr) {
        const size_t row = draft_vocab.compact->nb[1];
        std::vector<uint8_t> buf(row);
        for (const auto & rep : reps) {
            GGML_ASSERT(rep.id >= 0 && rep.id < draft_vocab.compact_src->ne[1]);
            ggml_backend_tensor_get(draft_vocab.compact_src, buf.data(), (size_t) rep.id * row, row);
            ggml_backend_tensor_set(draft_vocab.compact, buf.data(), (size_t) (base + rep.slot) * row, row);
        }
    }

    return (int32_t) reps.size();
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func    = __func__;
    auto         resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq * n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t     backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused  = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = draft_one_card_dev ? draft_one_card_dev : model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN(
                    "%s: layer %d is assigned to device %s but %s "
                            "is assigned to device %s (usually due to missing support)\n",
                    func, node.il, device_layer ? ggml_backend_dev_name(device_layer) : "none", probe.name,
                    device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }
    if (!cparams.flash_attn && model.arch == LLM_ARCH_QWEN4EXP && model.hparams.indexer_top_k > 0) {
        throw std::runtime_error("Qwen4 QSA sparse attention requires Flash Attention (-fa on or -fa auto)");
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
        if (cparams.fused_kv_rows) {
            LLAMA_LOG_INFO("%s: kv_rows enabled (LLAMA_KV_ROWS=1, FA src[9])\n", func);
        }
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe, cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static bool llama_model_has_cacheable_moe_weights(const llama_model &                 model,
                                                  llama_moe_cache_mode                mode,
                                                  size_t                              budget_mib,
                                                  const std::vector<ggml_backend_t> & backends) {
    // Probe the provider that owns the model's backends; fall back to the
    // thread's active provider (first registered).
    ggml_moe_cache_api api = ggml_moe_cache_active();
    for (ggml_backend_t backend : backends) {
        if (!backend) {
            continue;
        }
        const ggml_moe_cache_api owned =
            ggml_moe_cache_get(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)));
        if (owned.owner) {
            api = owned;
            break;
        }
    }
    if (mode == LLAMA_MOE_CACHE_MODE_OFF) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (mode=off)\n", __func__);
        return false;
    }
    if (!api.query_config || !api.query_device || !api.query_shape) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (no provider registered)\n", __func__);
        return false;
    }

    ggml_moe_cache_config config    = {};
    const int             automatic = mode == LLAMA_MOE_CACHE_MODE_UNSPECIFIED ? -1 : mode == LLAMA_MOE_CACHE_MODE_AUTO;
    if (!api.query_config(automatic, budget_mib, &config)) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (provider query_config returned false)\n", __func__);
        return false;
    }

    std::vector<int32_t> physical_devices;
    size_t               min_expert_bytes = 0;
    bool                 all_cuda         = false;
    for (ggml_backend_t backend : backends) {
        if (!backend) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(backend);
        ggml_moe_cache_device_caps caps = {};
        if (!api.query_device(dev, &config, &caps) ||
            std::find(physical_devices.begin(), physical_devices.end(), caps.physical_device) !=
                physical_devices.end()) {
            continue;
        }
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        const char * reg_name = reg ? ggml_backend_reg_name(reg) : nullptr;
        const bool is_cuda = reg_name != nullptr && strcmp(reg_name, "CUDA") == 0;
        all_cuda = physical_devices.empty() ? is_cuda : (all_cuda && is_cuda);
        physical_devices.push_back(caps.physical_device);
        min_expert_bytes = std::max(min_expert_bytes, caps.min_expert_bytes);
    }
    if ((int) physical_devices.size() < config.min_devices) {
        LLAMA_LOG_INFO("%s: MoE cache disabled (eligible devices=%d, need=%d, min_cc=%d)\n", __func__,
                       (int) physical_devices.size(), config.min_devices, config.min_compute_capability);
        return false;
    }

    size_t largest_expert_bytes = 0;
    for (const auto & entry : model.tensors_by_name) {
        const std::string & name   = entry.first;
        const ggml_tensor * tensor = entry.second;
        if (!tensor || (name.find("_exps") == std::string::npos &&
                        name.find("_chexps") == std::string::npos) ||
            ggml_n_dims(tensor) != 3 || tensor->ne[0] <= 0 ||
            tensor->ne[1] <= 0 || tensor->ne[2] <= 0) {
            continue;
        }
        largest_expert_bytes = std::max(largest_expert_bytes, tensor->nb[2]);
        const bool min_ok = (!config.min_expert_explicit && all_cuda && ggml_moe_cache_wtype_waives_min_expert_bytes(tensor->type)) ||
                            tensor->nb[2] >= min_expert_bytes;
        if (!min_ok) {
            continue;
        }

        ggml_backend_buffer_t buffer = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (!buffer || !ggml_backend_buffer_is_host(buffer) ||
            ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
            continue;
        }

        ggml_moe_cache_shape_caps shape = {};
        if (api.query_shape(tensor->type, tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->nb[2], &shape)) {
            const size_t slab_bytes = std::max(shape.pool_bytes, config.minimum_slab_bytes);
            if (config.budget_bytes > 0 &&
                (shape.scratch_bytes > config.budget_bytes || slab_bytes > config.budget_bytes - shape.scratch_bytes)) {
                continue;
            }
            return true;
        }
    }
    LLAMA_LOG_INFO("%s: MoE cache disabled (no cacheable expert tensors found; largest expert slab=%zu KiB, minimum=%zu KiB)\n",
            __func__, largest_expert_bytes >> 10, min_expert_bytes >> 10);
    return false;
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

bool llama_context::kv_stream_switch_phase(bool decode, uint32_t active_tokens) {
    auto & arena = kv_stream_phase_arena;
    if (!arena.configured) {
        return true;
    }
    if (sched && arena.decode == decode) {
        return true;
    }
    if (arena.backend_index >= backend_ptrs.size()) {
        LLAMA_LOG_ERROR("%s: invalid phase-arena backend index\n", __func__);
        return false;
    }

    // TurboQuant: memory->get_kv_stream_targets() reports which sub-cache(s)
    // of this memory object (a plain llama_kv_cache, llama_memory_hybrid's
    // attention sub-cache, or - once wired up - one of iSWA/DSA/MSA/DSV4's
    // sub-caches) have a streaming runtime attached. Only one target is
    // ever produced today; a second concurrent target needs the CUDA phase
    // arena's single-lease design generalized first (not yet done - see the
    // multi-cache streaming plan), so more than one here is a hard error
    // rather than silently only switching the first.
    const auto stream_targets = memory->get_kv_stream_targets();
    if (stream_targets.empty()) {
        LLAMA_LOG_ERROR("%s: phase arena requires a memory type with a streamable KV cache\n", __func__);
        return false;
    }
    if (stream_targets.size() > 1) {
        LLAMA_LOG_ERROR("%s: phase arena does not yet support more than one concurrent streaming target\n", __func__);
        return false;
    }
    llama_kv_cache * kv = stream_targets[0].cache;
    if (kv == nullptr) {
        LLAMA_LOG_ERROR("%s: phase arena requires a memory type with a streamable KV cache\n", __func__);
        return false;
    }
    const auto & target = decode ? arena.token_generation : arena.prefill;

    synchronize();
    if (sched && !arena.graph_reset_fn(backend_ptrs[arena.backend_index])) {
        LLAMA_LOG_ERROR("%s: failed to invalidate CUDA graphs before arena repartition\n", __func__);
        return false;
    }

    // Releasing the scheduler returns the only borrowed compute lease.
    sched.reset();
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;

    const size_t   old_kv_bytes       = arena.current_kv_bytes;
    const size_t   old_compute_offset = arena.current_compute_offset;
    const size_t   old_compute_bytes  = arena.current_compute_bytes;
    const uint32_t old_ring_slots     = arena.current_ring_slots;

    auto resize_kv = [&](size_t bytes, uint32_t ring_slots) {
        return kv->kv_stream_resize_pool(bytes, active_tokens, ring_slots);
    };
    auto restore_compute = [&] {
        return arena.set_compute_fn(arena.arena, old_compute_offset, old_compute_bytes);
    };

    if (target.kv_bytes > old_kv_bytes) {
        // Moving compute upward frees the bytes before KV claims them.
        if (!arena.set_compute_fn(arena.arena, target.compute_offset, target.compute_bytes)) {
            LLAMA_LOG_ERROR("%s: failed to move arena compute slice upward\n", __func__);
            return false;
        }
        if (!resize_kv(target.kv_bytes, target.ring_slots)) {
            (void) restore_compute();
            LLAMA_LOG_ERROR("%s: failed to grow arena KV slice\n", __func__);
            return false;
        }
    } else if (target.kv_bytes < old_kv_bytes) {
        // KV releases the bytes before compute expands downward.
        if (!resize_kv(target.kv_bytes, target.ring_slots)) {
            LLAMA_LOG_ERROR("%s: failed to shrink arena KV slice\n", __func__);
            return false;
        }
        if (!arena.set_compute_fn(arena.arena, target.compute_offset, target.compute_bytes)) {
            (void) resize_kv(old_kv_bytes, old_ring_slots);
            LLAMA_LOG_ERROR("%s: failed to move arena compute slice downward\n", __func__);
            return false;
        }
    } else {
        if (!arena.set_compute_fn(arena.arena, target.compute_offset, target.compute_bytes)) {
            LLAMA_LOG_ERROR("%s: failed to update arena compute slice\n", __func__);
            return false;
        }
        if (!resize_kv(target.kv_bytes, target.ring_slots)) {
            (void) restore_compute();
            LLAMA_LOG_ERROR("%s: failed to update arena KV layout\n", __func__);
            return false;
        }
    }

    arena.current_kv_bytes       = target.kv_bytes;
    arena.current_compute_offset = target.compute_offset;
    arena.current_compute_bytes  = target.compute_bytes;
    arena.current_ring_slots     = target.ring_slots;

    sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), arena.max_nodes,
                                       cparams.pipeline_parallel, cparams.op_offload));
    if (!sched) {
        LLAMA_LOG_ERROR("%s: failed to recreate scheduler\n", __func__);
        return false;
    }
    sync_moe_keep();

    auto reserve_mctx = memory->init_full();
    if (!reserve_mctx) {
        LLAMA_LOG_ERROR("%s: failed to initialize full memory for phase reserve\n", __func__);
        return false;
    }

    const uint32_t n_seqs    = cparams.n_seq_max;
    const uint32_t n_tokens  = decode ? n_seqs : std::min(cparams.n_ctx, cparams.n_ubatch);
    const uint32_t n_outputs = decode ? n_seqs : std::min(n_tokens, cparams.n_outputs_max);
    auto *         gf        = graph_reserve(n_tokens, n_seqs, n_outputs, reserve_mctx.get());
    if (gf == nullptr) {
        LLAMA_LOG_ERROR("%s: failed to reserve %s compute graph in phase arena\n", __func__,
                        decode ? "decode" : "prefill");
        return false;
    }

    backend_buf_exp_size = target.backend_sizes;
    arena.decode         = decode;
    LLAMA_LOG_INFO("%s: activated %s phase: KV %.2f MiB, compute %.2f MiB, active tokens %u\n", __func__,
                   decode ? "decode" : "prefill", target.kv_bytes / 1024.0 / 1024.0,
                   target.compute_bytes / 1024.0 / 1024.0, active_tokens);
    return true;
}

// fork (Q4ARCH-G4): Qwen4 MTP prompt ubatch lever (shared cuBLAS + compact MTP indexer + B1-safe mixed KV loan); LLAMA_Q4_MTP_UB=0 off
static bool llama_q4_mtp_ub_enabled(const llama_model & model) {
    const char * env = model.arch == LLM_ARCH_QWEN4EXP ? getenv("LLAMA_Q4_MTP_UB") : "0";
    return !(env && strcmp(env, "0") == 0);
}
static int64_t llama_b1_min_tokens() {
    const char * env = getenv("LLAMA_B1_MIN_TOKENS");
    return (env && env[0]) ? strtoll(env, nullptr, 10) : 16384;
}

void llama_context::detach_compute_borrower() {
    for (auto * client : mtp_scratch_clients) { client->mtp_scratch_end(); }
    // fork: Replacing the target allocator must not leave the helper's donor pointer stale.
    if (compute_peer && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && compute_peer->sched) {
        compute_peer->synchronize();
        ggml_backend_sched_set_donor(compute_peer->sched.get(), nullptr);
        for (auto & backend : compute_peer->backends) {
            auto * dev = ggml_backend_get_device(backend.get());
            using reset_fn = bool (*)(ggml_backend_t);
            auto reset = (reset_fn) ggml_backend_reg_get_proc_address(
                    ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_reset_scratch");
            if (reset && !reset(backend.get())) {
                throw std::runtime_error("failed to reset helper CUDA scratch before target reserve");
            }
        }
        for (auto & res : compute_peer->gf_res_prev) { res.reset(); }
        compute_peer->gf_res_prev_active = nullptr;
        if (!ggml_backend_sched_reset_compute(compute_peer->sched.get())) {
            throw std::runtime_error("failed to release helper compute before target reserve");
        }
        compute_peer->sched_need_reserve = true;
    }
}

void llama_context::sched_new(const sched_params & params) {
    // reusing the scheduler avoids reallocating its buffers (incl. the compute buffers)
    if (sched && params.can_reuse(sched_params_cur)) {
        LLAMA_LOG_DEBUG("%s: reusing scheduler: max_nodes = %zu (current max_nodes = %zu)\n",
                __func__, params.max_nodes, sched_params_cur.max_nodes);
        return;
    }

    sched.reset(ggml_backend_sched_new(
            backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(), params.max_nodes, params.parallel, params.op_offload));

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);

    sched_params_cur = params;
}

// Layer split over several devices: tell the expert cache which backend runs each layer.
static void llama_sched_set_moe_layer_backends(ggml_backend_sched_t sched, const llama_model & model,
        const std::vector<ggml_backend_ptr> & backends) {
    if (model.n_devices() <= 1 || model.split_mode() != LLAMA_SPLIT_MODE_LAYER) {
        return;
    }
    std::vector<ggml_backend_t> layer_backends(model.hparams.n_layer(), nullptr);
    for (size_t il = 0; il < layer_backends.size(); il++) {
        for (const auto & backend : backends) {
            if (ggml_backend_get_device(backend.get()) == model.dev_layer((int) il)) {
                layer_backends[il] = backend.get();
                break;
            }
        }
    }
    ggml_backend_sched_set_moe_cache_layer_backends(sched, layer_backends.data(), (int) layer_backends.size());
}

void llama_context::sched_reserve(bool suspend_prompt_cache) {
    sampler_reserve_check();
    if (!sched_need_reserve) {
        return;
    }
    sampler_sig_reserved = sampler_signature(); // fork SAMPKEEP: the sampler set this reserve measures

    mtp_scratch_end();
    detach_compute_borrower();
    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();
    if (kv_stream_phase_arena.configured && sched && kv_stream_phase_arena.backend_index < backend_ptrs.size()) {
        if (!kv_stream_phase_arena.graph_reset_fn(backend_ptrs[kv_stream_phase_arena.backend_index])) {
            throw std::runtime_error("failed to reset CUDA graphs before measuring phase arena");
        }
        sched.reset();
    }

    const int64_t t_start_us = ggml_time_us();

    const char * rotate = getenv("LLAMA_MOE_CACHE_RELEASE_PROMPT");
    // fork UBDEFAULT: with the ladder on, the first reserve (and so the memory fit, which measures it) is sized at
    // LLAMA_UB_FIT_ROWS rows (default 512, 64..n_ubatch), not at the ceiling. Prompt rows above it are borrowed at
    // prompt time (free memory or the unused KV tail) and given back before writing, so the ceiling never takes
    // KV, expert cache or context from the fit.
    const uint32_t ub_fit_rows_env = llama_ub_fit_rows_cfg();
    if (!sched && sched_reserve_tokens == 0 && cparams.causal_attn && !cparams.training && !cparams.embeddings &&
            !kv_stream_phase_arena.configured) {
        const bool is_rotate = rotate && rotate[0] == '1';
        if ((is_rotate || (ubdefault && dynamic_ubatch && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) &&
                !compute_peer) {
            sched_reserve_tokens = std::min(cparams.n_ubatch, is_rotate ? 512u : ub_fit_rows_env);
            if (!is_rotate) {
                sched_reserve_ubfit = true;
            }
        } else if (ubdefault && dynamic_ubatch && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                compute_peer != nullptr && compute_peer->sched_reserve_ubfit &&
                compute_peer->sched_reserve_tokens > 0) {
            // Match the donor's dynamic-ub boot reserve so MTP shares donor_arena instead of allocating a
            // full n_ubatch private compute buffer on top of a tight auto-fit budget (e.g. 24dense).
            sched_reserve_tokens = std::min(cparams.n_ubatch, compute_peer->sched_reserve_tokens);
        }
    }
    const uint32_t n_seqs   = cparams.n_seq_max;
    const uint32_t reserve_tokens = sched_reserve_tokens ? std::min(cparams.n_ubatch, sched_reserve_tokens) : cparams.n_ubatch;
    const uint32_t n_tokens = std::min(cparams.n_ctx, reserve_tokens);

    const size_t max_nodes = this->graph_max_nodes(n_tokens);
    // fork: LLAMA_UB_LADDER_HOLD sizes a return to the prompt ceiling from the last prompt-sized reserve
    // (more than 64 rows; the writing scratch is 16), per backend.
    const auto note_prompt_reserve = [&]() {
        if (!dynamic_ubatch || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || n_tokens <= 64 || !sched) {
            return;
        }
        dynamic_ubatch_pp_bytes.assign(backend_ptrs.size(), 0);
        for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
            dynamic_ubatch_pp_bytes[bi] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[bi]);
        }
        dynamic_ubatch_pp_rows = n_tokens;
    };

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
    const bool borrow_experts = shared_experts && strcmp(shared_experts, "1") == 0 &&
        cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer;
    const bool moe_cache_eligible = !borrow_experts && !moe_cache && llama_model_has_cacheable_moe_weights(
        model, (llama_moe_cache_mode) cparams.moe_cache_mode, cparams.moe_cache_budget_mib, backend_ptrs);
    const ggml_moe_cache_mode moe_cache_mode =
        moe_cache_eligible ? (ggml_moe_cache_mode) cparams.moe_cache_mode : GGML_MOE_CACHE_MODE_OFF;
    const char * moe_cache_requested = "provider";
    switch (cparams.moe_cache_mode) {
        case LLAMA_MOE_CACHE_MODE_OFF:
            moe_cache_requested = "off";
            break;
        case LLAMA_MOE_CACHE_MODE_AUTO:
            moe_cache_requested = "auto";
            break;
        case LLAMA_MOE_CACHE_MODE_ON:
            moe_cache_requested = "on";
            break;
        case LLAMA_MOE_CACHE_MODE_UNSPECIFIED:
            break;
    }
    LLAMA_LOG_INFO("%s: MoE cache requested=%s resolved=%s\n", __func__, moe_cache_requested,
                   moe_cache_eligible ? moe_cache_requested : "off");

    const size_t node_capacity = graph_max_nodes(cparams.n_ubatch);
    bool preserve_cache = sched && !cparams.training && !kv_stream_phase_arena.configured &&
        node_capacity <= sched_node_capacity && sched_cache_mode == (int) moe_cache_mode &&
        sched_cache_budget_mib == cparams.moe_cache_budget_mib &&
        sched_pipeline_parallel == cparams.pipeline_parallel && sched_op_offload == cparams.op_offload;

    // Nextn output selection and slot samplers change graph shape, not the
    // immutable expert weights. Destroying their scheduler would silently drop
    // a startup-warmed cache on the first request. Captured graphs must go away
    // before either their tensor metadata or their compute storage is released.
    if (preserve_cache) {
        for (ggml_backend_t backend : backend_ptrs) {
            auto dev = ggml_backend_get_device(backend);
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            using reset_fn = bool (*)(ggml_backend_t);
            auto reset = (reset_fn) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
            if (!reset) {
                // Other GPU providers retain their original scheduler lifecycle.
                preserve_cache = false;
                break;
            }
            if (!reset(backend)) {
                throw std::runtime_error("failed to reset CUDA graphs before graph reserve");
            }
        }
    }
    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_reserve.reset(new llm_graph_result(max_nodes));
    gf_res_prev_active = nullptr;

    // fork: our scheduler setup keeps its own reuse (preserve_cache); upstream sched_new() is not used here
    if (preserve_cache) {
        // fork: B1 will discard this cache before computing the prompt, so skip survivor refills for scratch lending.
        if (suspend_prompt_cache && !pp_keep_experts_on() && !b1_mc_suspended && ggml_backend_sched_moe_cache_suspend(sched.get())) {
            b1_mc_suspended = true;
            b1_cache_needs_refresh = true;
            LLAMA_LOG_INFO("%s: [B1] expert cache suspended before scratch resize\n", __func__);
        }
        size_t compute_bytes_before = 0;
        for (ggml_backend_t backend : backend_ptrs) {
            compute_bytes_before += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (!ggml_backend_sched_reset_compute(sched.get())) {
            throw std::runtime_error("failed to release graph compute buffers");
        }
        LLAMA_LOG_INFO("%s: retained expert cache session across graph reserve (rows=%u, node_capacity=%zu, compute_bytes_before=%zu)\n",
                       __func__, n_tokens, sched_node_capacity, compute_bytes_before);
    } else {
        sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                                          node_capacity, cparams.pipeline_parallel, cparams.op_offload));
        sched_node_capacity = node_capacity;
        sched_cache_mode = (int) moe_cache_mode;
        sched_cache_budget_mib = cparams.moe_cache_budget_mib;
        sched_pipeline_parallel = cparams.pipeline_parallel;
        sched_op_offload = cparams.op_offload;
    }
    if (ub_loan_active && ub_loan_backend) {
        // fork UBDEFAULT: this reserve places the GPU compute buffer in the borrowed KV-tail views.
        std::vector<ggml_backend_buffer_t> buffers;
        for (const auto & view : ub_loan_views) {
            buffers.push_back(view.get());
        }
        for (const auto & own : ub_loan_owned) { // fork (UBSTEP): empty unless LLAMA_UB_STEP_FINE=1 topped the loan up
            buffers.push_back(own.get());
        }
        ggml_backend_sched_reset(sched.get());
        if (!ggml_backend_sched_set_buffers(sched.get(), ub_loan_backend, buffers.data(), (int) buffers.size())) {
            throw std::runtime_error("cannot place prompt compute in the KV loan");
        }
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer != nullptr && compute_peer->sched) {
        if (!ggml_backend_sched_set_donor(sched.get(), compute_peer->sched.get())) {
            LLAMA_LOG_WARN("%s: could not share compute buffers with the peer context\n", __func__);
        } else if (const char * env = getenv("LLAMA_SHARED_POOL"); env == nullptr || env[0] != '0') {
            // [FIT12 overhead] also share the backends' scratch pools (op temporaries outside the compute buffer):
            // the two contexts already synchronize each other before every compute, so one pool serves both and its
            // high-water mark is the larger of the two instead of the sum. Default on; LLAMA_SHARED_POOL=0 opts out.
            using share_pool_fn_t = bool (*)(ggml_backend_t, ggml_backend_t);
            for (auto & b : backends) {
                ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
                if (dev == nullptr) {
                    continue;
                }
                auto fn = (share_pool_fn_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_share_pool");
                // fork (Q4ARCH-G4): also share cuBLAS/cuBLASLt handle + workspace with the serialized peer on Qwen4 MTP
                auto blas_fn = (llama_q4_mtp_ub_enabled(model) && !mtp_prefill_async && !mtp_scratch_enabled) ?
                        (share_pool_fn_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_share_blas") : nullptr;
                if (fn == nullptr && blas_fn == nullptr) {
                    continue;
                }
                for (auto & pb : compute_peer->backends) {
                    if (ggml_backend_get_device(pb.get()) == dev) {
                        if (fn != nullptr && !fn(b.get(), pb.get())) {
                            LLAMA_LOG_WARN("%s: could not share the scratch pool of %s with the peer context\n", __func__, ggml_backend_dev_name(dev));
                        }
                        if (blas_fn != nullptr && !blas_fn(b.get(), pb.get())) {
                            LLAMA_LOG_WARN("%s: could not share the cuBLAS handle of %s with the peer context\n", __func__, ggml_backend_dev_name(dev));
                        }
                        break;
                    }
                }
            }
        }
    }
    if (!preserve_cache) {
        llama_sched_set_moe_layer_backends(sched.get(), model, backends);
        ggml_backend_sched_set_moe_cache(sched.get(), moe_cache_mode, cparams.moe_cache_budget_mib);
        ggml_backend_sched_moe_cache_prefetch_configure(sched.get(), cparams.moe_prefetch);
    }
    if (borrow_experts && compute_peer->sched &&
            !ggml_backend_sched_set_moe_cache_donor(sched.get(), compute_peer->sched.get())) {
        throw std::runtime_error("failed to share the target expert cache with the MTP context");
    }
    if (borrow_experts) { LLAMA_LOG_INFO("%s: MTP experts borrow the target cache session\n", __func__); }
    sync_moe_keep();
    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this); // upstream: counts/traces graph reallocations
    if (mtp_prefill_async || mtp_scratch_enabled || llama_kq_mask_device_enabled() || llama_nk_dev_mask_enabled()) {
        ggml_backend_sched_set_input_copy_callback(sched.get(), sched_copy_mtp_inputs, this);
    }

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        // fork UBDEFAULT: a large prompt rung is sized over the used cells (ub_bound_next), else the whole cache.
        llama_kv_reserve_bound bound(ub_bound_next ? ub_bound_next_cache : nullptr, ub_bound_next);
        ub_bound_cache = ub_bound_next ? ub_bound_next_cache : nullptr;
        ub_bound_cells = ub_bound_cache ? ub_bound_next : 0;
        if (ub_bound_cells) {
            LLAMA_LOG_INFO("%s: prompt reserve sized over %u of %u cells (used cells + prompt guard)\n", __func__,
                    ub_bound_cells, ub_bound_cache->get_size());
        }
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs,
                    n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", __func__);
        auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
            if (!enabled) {
                return;
            }

            const uint32_t n_tokens_probe = probe.n_tokens_per_seq * n_seqs;

            auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx.get(), true);
            if (!gf) {
                throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
            }

            bool device_mismatch = false;
            for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
                if (node.op != probe.op) {
                    continue;
                }

                GGML_ASSERT(node.il >= 0);

                ggml_backend_t     backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
                ggml_backend_dev_t device_fused  = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

                ggml_backend_dev_t device_layer = model.dev_layer(node.il);

                if (device_fused != device_layer) {
                    LLAMA_LOG_WARN(
                        "%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        __func__, node.il, device_layer ? ggml_backend_dev_name(device_layer) : "none", probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                    device_mismatch = true;
                    break;
                }
            }

            if (device_mismatch) {
                enabled = false;
                LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", __func__, probe.name);
            } else {
                enabled = true;
                LLAMA_LOG_INFO("%s: %s enabled\n", __func__, probe.name);
            }
        };

        resolve(llm_fused_op_dsv4_hc_pre_probe, cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (kv_stream_phase_arena.arena != nullptr) {
        size_t backend_index = SIZE_MAX;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (ggml_backend_get_device(backend_ptrs[i]) == kv_stream_phase_arena.device) {
                backend_index = i;
                break;
            }
        }
        if (backend_index == SIZE_MAX) {
            throw std::runtime_error("failed to match phase arena to its CUDA scheduler backend");
        }

        const uint32_t      n_outputs_pp = std::min(n_tokens, ubloan_outputs_max());
        std::vector<size_t> sizes_pp(backend_ptrs.size(), 0);
        std::vector<size_t> sizes_tg(backend_ptrs.size(), 0);

        auto * gf_pp = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), true, sizes_pp.data());
        if (gf_pp == nullptr) {
            throw std::runtime_error("failed to measure compute pp buffers");
        }
        const int n_splits_pp = ggml_backend_sched_get_n_splits(sched.get());
        const int n_nodes_pp  = ggml_graph_n_nodes(gf_pp);

        auto * gf_tg = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), true, sizes_tg.data());
        if (gf_tg == nullptr) {
            throw std::runtime_error("failed to measure compute tg buffers");
        }
        const int n_splits_tg = ggml_backend_sched_get_n_splits(sched.get());
        const int n_nodes_tg  = ggml_graph_n_nodes(gf_tg);

        const uint64_t compute_alignment = ggml_backend_buft_get_alignment(backend_buft[backend_index]);
        const auto     plan_pp           = llama_kv_stream_phase_plan_make({
            /*.arena_bytes        =*/kv_stream_phase_arena.arena_bytes,
            /*.compute_bytes      =*/sizes_pp[backend_index],
            /*.compute_alignment  =*/compute_alignment,
            /*.page_bytes         =*/kv_stream_phase_arena.page_bytes,
            /*.conversion_bytes   =*/kv_stream_phase_arena.conversion_bytes,
            /*.layer_count        =*/kv_stream_phase_arena.layer_count,
            /*.minimum_ring_pages =*/kv_stream_phase_arena.minimum_ring_slots,
        });
        const auto     plan_tg           = llama_kv_stream_phase_plan_make({
            /*.arena_bytes        =*/kv_stream_phase_arena.arena_bytes,
            /*.compute_bytes      =*/sizes_tg[backend_index],
            /*.compute_alignment  =*/compute_alignment,
            /*.page_bytes         =*/kv_stream_phase_arena.page_bytes,
            /*.conversion_bytes   =*/kv_stream_phase_arena.conversion_bytes,
            /*.layer_count        =*/kv_stream_phase_arena.layer_count,
            /*.minimum_ring_pages =*/kv_stream_phase_arena.minimum_ring_slots,
        });
        if (!plan_pp.valid) {
            throw std::runtime_error(std::string("prefill phase does not fit shared CUDA arena: ") + plan_pp.error);
        }
        if (!plan_tg.valid) {
            throw std::runtime_error(std::string("token-generation phase does not fit shared CUDA arena: ") +
                                     plan_tg.error);
        }

        auto make_layout = [](const llama_kv_stream_phase_plan & plan, std::vector<size_t> sizes) {
            kv_stream_phase_arena_owner::layout result;
            result.kv_bytes                 = plan.kv_bytes;
            result.compute_offset           = plan.compute_offset;
            result.compute_bytes            = plan.compute_bytes;
            result.ring_slots               = plan.ring_pages;
            result.resident_pages_per_layer = plan.resident_pages_per_layer;
            result.backend_sizes            = std::move(sizes);
            return result;
        };

        kv_stream_phase_arena.prefill          = make_layout(plan_pp, std::move(sizes_pp));
        kv_stream_phase_arena.token_generation = make_layout(plan_tg, std::move(sizes_tg));
        kv_stream_phase_arena.backend_index    = backend_index;
        kv_stream_phase_arena.max_nodes        = max_nodes;
        kv_stream_phase_arena.configured       = true;

        sched.reset();
        backend_buft[backend_index] = kv_stream_phase_arena.buffer_type;
        if (!kv_stream_switch_phase(false, 0)) {
            throw std::runtime_error("failed to activate shared CUDA arena prefill phase");
        }

        LLAMA_LOG_INFO(
            "%s: phase arena prefill: KV %.2f MiB, compute %.2f MiB, resident %u pages/layer, ring %u pages\n",
            __func__, kv_stream_phase_arena.prefill.kv_bytes / 1024.0 / 1024.0,
            kv_stream_phase_arena.prefill.compute_bytes / 1024.0 / 1024.0,
            kv_stream_phase_arena.prefill.resident_pages_per_layer, kv_stream_phase_arena.prefill.ring_slots);
        LLAMA_LOG_INFO(
            "%s: phase arena decode:  KV %.2f MiB, compute %.2f MiB, resident %u pages/layer, ring %u pages\n",
            __func__, kv_stream_phase_arena.token_generation.kv_bytes / 1024.0 / 1024.0,
            kv_stream_phase_arena.token_generation.compute_bytes / 1024.0 / 1024.0,
            kv_stream_phase_arena.token_generation.resident_pages_per_layer,
            kv_stream_phase_arena.token_generation.ring_slots);

        if (n_nodes_pp == n_nodes_tg) {
            LLAMA_LOG_INFO("%s: graph nodes  = %d\n", __func__, n_nodes_pp);
        } else {
            LLAMA_LOG_INFO("%s: graph nodes  = %d (with bs=%d), %d (with bs=1)\n", __func__, n_nodes_pp, n_tokens,
                           n_nodes_tg);
        }
        if (n_splits_pp == n_splits_tg) {
            LLAMA_LOG_INFO("%s: graph splits = %d\n", __func__, n_splits_pp);
        } else {
            LLAMA_LOG_INFO("%s: graph splits = %d (with bs=%d), %d (with bs=1)\n", __func__, n_splits_pp, n_tokens,
                           n_splits_tg);
        }

        const int64_t t_end_us = ggml_time_us();
        LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n", __func__, (t_end_us - t_start_us) / 1000.0,
                       ggml_backend_sched_get_n_copies(sched.get()));
        note_prompt_reserve();
        return;
    }

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const bool reserve_mtp_tight = (mtp_prefill_async || mtp_reserve_tight) && !cparams.embeddings &&
        (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    const uint32_t n_outputs_pp = reserve_mtp_tight ? 0 : std::min(n_tokens, ubloan_outputs_max());

    if (preserve_cache) {
        std::vector<size_t> required(backend_ptrs.size());
        if (!graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), true, required.data())) {
            throw std::runtime_error("failed to measure turn compute buffers");
        }
        size_t trim = 0;
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (backend_ptrs[i] == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
            auto dev = ggml_backend_get_device(backend_ptrs[i]);
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            const size_t card_limit = (size_t) 23552 << 20;
            // fork: kernel temporaries are outside graph sizing. Leave 128 MiB beyond the card cap by default.
            // LLAMA_PROMPT_TEMP_HEADROOM=0 restores 64 MiB; nonzero retains the larger 512 MiB cushion.
            static const int headroom_mode = [] { const char * e = getenv("LLAMA_PROMPT_TEMP_HEADROOM"); return e ? (atoi(e) != 0 ? 1 : 0) : -1; }();
            const size_t headroom_min = headroom_mode > 0 ? (512u << 20) : (256u << 20);
            const size_t headroom_pad = headroom_mode > 0 ? (512u << 20) : (headroom_mode == 0 ? (64u << 20) : (128u << 20));
            const size_t headroom = std::max<size_t>(headroom_min, total > card_limit ? total - card_limit + headroom_pad : 0);
            size_t handoff_growth = 0;
            if (mtp_hidden.ring && ubatch_rows_cb && dev == model.dev_output()) {
                // Handoff storage is allocated after this reserve, outside the compute graph.
                const size_t handoff_bytes = GGML_PAD(((size_t) n_tokens + 1) * model.hparams.n_embd_nextn() * sizeof(float), 2u << 20);
                const size_t current_bytes = mtp_hidden.buf ? ggml_backend_buffer_get_size(mtp_hidden.buf.get()) : 0;
                handoff_growth = handoff_bytes > current_bytes ? handoff_bytes - current_bytes : 0;
            }
            const size_t need = required[i] + handoff_growth + headroom;
            trim += need > free ? need - free : 0;
        }
        if (trim > 0 && llama_ink_ploan_on() && moe_cache && moe_cache->partial()) {
            // fork (PLOAN): the kept banks go first (one device): the trim is then the one of the whole cache lent
            const size_t kept = moe_cache->kept_bytes();
            ink_ploan_give_back("the turn scratch needs them");
            trim = trim > kept ? trim - kept : 0;
        }
        if (trim > 0) {
            // Several devices: a loan from the expert cache retires the device tables, and the prompt then
            // reads every expert from host memory. Smaller prompt chunks that fit without a loan are faster;
            // prompt_buffers_resize retries with half the rows.
            if (sched_reserve_retry && model.n_devices() > 1 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && n_tokens > 1024) {
                throw std::runtime_error("turn scratch does not fit beside the expert cache");
            }
            b1_cache_needs_refresh = true;
            const size_t released = ggml_backend_sched_moe_cache_trim(sched.get(), trim);
            LLAMA_LOG_INFO("%s: turn scratch borrowed %.2f MiB (requested %.2f MiB)\n", __func__, released / 1048576.0, trim / 1048576.0);
        }
    }

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc(),
                                  model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n",
                               __func__);
                cparams.pipeline_parallel = false;
                sched.reset(ggml_backend_sched_new(backend_ptrs.data(), backend_buft.data(), backend_ptrs.size(),
                                                   node_capacity, false, cparams.op_offload));
                b1_mc_suspended = false;
                sched_node_capacity = node_capacity;
                sched_pipeline_parallel = false;
                ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
                ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
                if (mtp_prefill_async || mtp_scratch_enabled || llama_kq_mask_device_enabled() || llama_nk_dev_mask_enabled()) {
                    ggml_backend_sched_set_input_copy_callback(sched.get(), sched_copy_mtp_inputs, this);
                }
                llama_sched_set_moe_layer_backends(sched.get(), model, backends);
                ggml_backend_sched_set_moe_cache(sched.get(), moe_cache_mode, cparams.moe_cache_budget_mib);
                ggml_backend_sched_moe_cache_prefetch_configure(sched.get(), cparams.moe_prefetch);
                sync_moe_keep();
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        // fork: common/speculative.cpp defers at most 64 catch-up rows before a generation batch.
        const uint64_t n_mtp_rows = 64ull + std::max(n_seqs, cparams.n_outputs_max);
        const uint32_t n_tg = reserve_mtp_tight ? std::max(n_seqs, uint32_t(std::min<uint64_t>(n_tokens, n_mtp_rows))) : n_seqs;
        const uint32_t n_outputs_tg = reserve_mtp_tight ? std::min(n_tg, cparams.n_outputs_max) : n_tg;
        std::vector<size_t> tg_sizes(reserve_mtp_tight && model.no_alloc() ? backend_ptrs.size() : 0);
        auto * gf = graph_reserve(n_tg, n_seqs, n_outputs_tg, mctx.get(), model.no_alloc(),
                tg_sizes.empty() ? nullptr : tg_sizes.data());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }
        for (size_t i = 0; i < tg_sizes.size(); ++i) {
            backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], tg_sizes[i]);
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    const char * verify_env = getenv("LLAMA_RESERVE_VERIFY_ROWS");
    const int verify_rows = verify_env ? atoi(verify_env) : 0;
    if (verify_rows > 0) {
        const uint32_t R = std::min(uint32_t(verify_rows), cparams.n_outputs_max);
        const char * reason = cparams.training ? "training" : cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ? "non-default context" :
            R == 0 ? "zero output capacity" : R < n_seqs ? "rows below n_seqs" :
            R >= n_tokens ? "covered by pp reserve" : R > llama_lsa_cfg().max_rows ? "rows exceed LSA max_rows" : nullptr;
        if (reason && !cparams.training && cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
            // the MTP drafter context takes this path on every reserve: expected, so debug only
            LLAMA_LOG_DEBUG("%s: verify reserve skipped: %s (LLAMA_RESERVE_VERIFY_ROWS)\n", __func__, reason);
        } else if (reason) {
            LLAMA_LOG_WARN("%s: verify reserve skipped: %s (LLAMA_RESERVE_VERIFY_ROWS)\n", __func__, reason);
        } else {
            std::vector<size_t> sizes(model.no_alloc() ? backend_ptrs.size() : 0);
            auto * gf = graph_reserve(R, n_seqs, R, mctx.get(), model.no_alloc(), model.no_alloc() ? sizes.data() : nullptr);
            if (!gf) { throw std::runtime_error("failed to allocate compute verify buffers"); }
            for (size_t i = 0; i < sizes.size(); ++i) { backend_buf_exp_size[i] = std::max(backend_buf_exp_size[i], sizes[i]); }
            LLAMA_LOG_INFO("%s: verify reserve: %u rows, %d nodes, n_kv full (LLAMA_RESERVE_VERIFY_ROWS)\n", __func__, R, ggml_graph_n_nodes(gf));
        }
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            backend_buf_exp_epoch   = ggml_backend_sched_get_alloc_epoch(sched.get());
        }
        if (model.no_alloc() && llama_lsa_cfg().resident_auto) {
            // LLAMA_LSA_RESIDENT=auto: the memory-check pass measured this device's compute buffer; the real context's
            // resident sizing uses it instead of the default reserve
            llama_lsa_note_compute(ggml_backend_buft_get_device(buft), (int64_t) backend_buf_exp_size[i]);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__, ggml_backend_buft_name(buft),
                           backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n", __func__, (t_end_us - t_start_us) / 1000.0,
                   ggml_backend_sched_get_n_copies(sched.get()));
    note_prompt_reserve();
}

void llama_context::synchronize() {
    synchronize_impl(true);
}

void llama_context::synchronize_read() {
    synchronize_impl(false);
}

void llama_context::synchronize_impl(bool drain_d1) {
    if (sync_held.load(std::memory_order_acquire)) {
        return; // [#250] PARSAMPLE: outputs are final (synchronized before the hold); readers on several threads
    }
    auto * bookkeep_perf = llama_bookkeep_context_bucket(cparams.ctx_type);
    const llama_bookkeep_context_timer bookkeep_timer(bookkeep_perf ? &bookkeep_perf->sync_calls : nullptr,
                                                      bookkeep_perf ? &bookkeep_perf->sync_host_us : nullptr);
    gdn_fold_wait(); // [FOLDAHEAD]
    if (d1) {
        if (drain_d1 || !d1->async_pending) {
            d1->drain(); // [EXACTHEAD] async d1 rows: every writer and full-buffer reader synchronizes first
        } else {
            // [EXACTHEAD] reader sync with async rows in flight (only LLAMA_D1_FUSED=1 sets them): the pool keeps
            // rescoring the later rows; d1->on_read_row() waits only when the row read is not done yet
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) {
                LLAMA_LOG_WARN("%s: [EXACTHEAD] reader sync ENGAGED: row reads skip the d1 drain while async rows run (LLAMA_D1_FUSED=1)\n", __func__);
            }
            ++d1->n_read_nodrain;
        }
    }
    if (!sched) {
        return;
    }
    LLAMA_HOSTPROF_SCOPE(model.arch == LLM_ARCH_DFLASH ? "dft.sync" : "tgt.sync");
    ckpt_async_finish(); // [CKPTASYNC]

    if (mtp_pipe.pending) {
        // [RTPORT] the newest step waits on the card for its token: wait only for the step before it
        if (mtp_pipe.seq > 1) {
            ggml_backend_event_synchronize(mtp_pipe.ev[(mtp_pipe.seq - 1) & 1].get());
        }
    } else if (!((llama_q4p_round_enabled() || llama_q4p_mu_enabled() || llama_q4s_win_enabled()) && !pipe_inject_pending &&
            !split_ovl.win_pending && n_queued_tokens == 0 &&
            (!sched_sync_pending || (!drain_d1 && (llama_q4p_round_enabled() || llama_q4s_win_enabled()) && ev_peer_h_nextn_only)))) {
        ggml_backend_sched_synchronize(sched.get());
        sched_sync_pending = false;
        ev_peer_compute_recorded = false;
        ev_peer_h_nextn_only = false;
    }
    split_ovl.win_pending = false;
    if (moe_peer) {
        moe_peer->check(); // [PEERX] a timed-out mailbox wait turns the copy hook off
    }
    pipe_inject_pending = false;

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us          = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens    = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

size_t llama_context::moe_cache_allocated_bytes() const {
    return moe_cache && !model.no_alloc() ? moe_cache->allocated_bytes() : 0;
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

// Resolve the effective K/V cache type of a memory object.
//
// llama_memory_i has many concrete implementations (plain KV cache, iSWA,
// DSA, DSV4, MSA, recurrent, hybrid, hybrid-iSWA, ...) and none of them
// carry a common "type_k()/type_v()" accessor on the base interface, so we
// have to downcast to figure out which one we're holding. This mirrors how
// llama-model.cpp::create_memory() picks the concrete type in the first
// place - see the switch over `arch` there.
//
// `want_k` selects K (true) or V (false). Returns GGML_TYPE_COUNT when the
// memory object has no single representative K/V type (pure recurrent
// memory, or a composite cache like DSV4 whose sub-caches - raw token
// attention, CSA/HCA compressed blocks, lightning-indexer keys - are
// configured independently and need not share a single type. Note that
// auto-asymmetric is not the reason here: it skips MLA architectures, DSV4
// included, so it never rewrites these.
static enum ggml_type llama_memory_get_kv_type(const llama_memory_i * mem, bool want_k) {
    if (!mem) {
        return GGML_TYPE_COUNT;
    }

    // plain unified/non-SWA KV cache
    if (const auto * kv = dynamic_cast<const llama_kv_cache *>(mem)) {
        return want_k ? kv->type_k() : kv->type_v();
    }

    // interleaved-SWA cache: base and swa sub-caches are built with the same
    // requested type_k/type_v and the same hparams-derived GQA ratio, so any
    // auto-asymmetric rewrite is consistent between them - report the base.
    if (const auto * kv = dynamic_cast<const llama_kv_cache_iswa *>(mem)) {
        const llama_kv_cache * base = kv->get_base();
        return base ? (want_k ? base->type_k() : base->type_v()) : GGML_TYPE_COUNT;
    }

    // DeepSeek sparse-attention (DSA): the MLA cache is the real K/V cache
    // (MLA models are always symmetric and skip auto-asymmetric); the
    // lightning-indexer cache is a separate, unrelated key-only cache.
    if (const auto * kv = dynamic_cast<const llama_kv_cache_dsa *>(mem)) {
        const llama_kv_cache * mla = kv->get_mla();
        return mla ? (want_k ? mla->type_k() : mla->type_v()) : GGML_TYPE_COUNT;
    }

    // MiniMax-style sparse attention (MSA): report the base attention cache,
    // not the separate indexer key cache.
    if (const auto * kv = dynamic_cast<const llama_kv_cache_msa *>(mem)) {
        const llama_kv_cache * base = kv->get_base();
        return base ? (want_k ? base->type_k() : base->type_v()) : GGML_TYPE_COUNT;
    }

    // DSV4: raw token attention (iSWA), plus CSA/HCA compressed block caches
    // and a lightning-indexer key cache. These are independent llama_kv_cache
    // instances configured independently, so there is no single type that
    // represents "the" cache - be honest about it rather than picking one.
    if (dynamic_cast<const llama_kv_cache_dsv4 *>(mem)) {
        return GGML_TYPE_COUNT;
    }

    // hybrid (recurrent + attention): report the attention sub-cache; the
    // recurrent sub-cache has no K/V concept (type_r/type_s instead).
    if (const auto * hy = dynamic_cast<const llama_memory_hybrid *>(mem)) {
        const llama_kv_cache * attn = hy->get_mem_attn();
        return attn ? (want_k ? attn->type_k() : attn->type_v()) : GGML_TYPE_COUNT;
    }

    if (const auto * hy = dynamic_cast<const llama_memory_hybrid_iswa *>(mem)) {
        const llama_kv_cache_iswa * attn = hy->get_mem_attn();
        const llama_kv_cache *      base = attn ? attn->get_base() : nullptr;
        return base ? (want_k ? base->type_k() : base->type_v()) : GGML_TYPE_COUNT;
    }

    // pure recurrent memory (Mamba/RWKV-style): no K/V cache at all.
    if (dynamic_cast<const llama_memory_recurrent *>(mem)) {
        return GGML_TYPE_COUNT;
    }

    // unknown memory implementation - don't guess.
    return GGML_TYPE_COUNT;
}

static llama_kv_cache * llama_sj_kvarn_cache(llama_memory_i * memory) {
    if (auto * kv = dynamic_cast<llama_kv_cache *>(memory)) { return kv; }
    if (auto * hy = dynamic_cast<llama_memory_hybrid *>(memory)) { return hy->get_mem_attn(); }
    // fork (INKKV): SJ-KVaRN lives on the full-attention (base) half of an iSWA memory
    if (auto * hy = dynamic_cast<llama_memory_hybrid_iswa *>(memory)) {
        llama_kv_cache * base = hy->get_mem_attn() ? hy->get_mem_attn()->get_base() : nullptr;
        return base && base->is_sj_kvarn() ? base : nullptr;
    }
    if (auto * kv = dynamic_cast<llama_kv_cache_iswa *>(memory)) {
        return kv->get_base()->is_sj_kvarn() ? kv->get_base() : nullptr;
    }
    return nullptr;
}

const llama_sj_kvarn_config * llama_context::get_sj_kvarn() const {
    const auto * kv = llama_sj_kvarn_cache(memory.get());
    return kv && kv->is_sj_kvarn() ? &kv->get_sj_kvarn() : nullptr;
}

ggml_backend_t llama_context::sj_kvarn_backend(ggml_backend_buffer_t buffer) const {
    const auto buft = ggml_backend_buffer_get_type(buffer);
    const auto device = ggml_backend_buft_get_device(buft);
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == device && ggml_backend_supports_buft(backend.get(), buft)) {
            return backend.get();
        }
    }
    // host-resident body (CPU-only builds, -ngl 0): the CPU backend can compute on any host buffer
    if (backend_cpu && ggml_backend_buffer_is_host(buffer)) {
        return backend_cpu;
    }
    LLAMA_LOG_ERROR("%s: no backend for buffer type %s (device %s)\n", __func__, ggml_backend_buft_name(buft), device ? ggml_backend_dev_name(device) : "null");
    return nullptr;
}

bool llama_context::maintain_sj_kvarn() {
    auto * kv = llama_sj_kvarn_cache(memory.get());
    if (!kv || !kv->is_sj_kvarn() || !kv->has_sj_kvarn_maintenance()) { return true; }
    if (compute_is_shared() && compute_peer->sched) { ggml_backend_sched_synchronize(compute_peer->sched.get()); }
    const bool ok = kv->maintain_sj_kvarn(this);
    // Queued async SJ-KVaRN seal kernels run on the compute stream; ensure subsequent synchronize() drains them.
    sched_sync_pending = true;
    ev_peer_h_nextn_only = false;
    return ok;
}

bool llama_context::b1_seal_sj_kvarn(int32_t il0, int32_t il1) {
    auto * kv = llama_sj_kvarn_cache(memory.get());
    if (!kv || !kv->is_sj_kvarn()) { return true; }
    const bool ok = kv->b1_sj_seal(this, il0, il1);
    sched_sync_pending = true;
    ev_peer_h_nextn_only = false;
    return ok;
}

int32_t llama_context::compress_sj_kvarn_idle(llama_seq_id seq_id, llama_pos accepted_end, llama_pos keep_from) {
    auto * kv = llama_sj_kvarn_cache(memory.get());
    if (!kv || !kv->is_sj_kvarn()) { return -1; }
    if (compute_is_shared() && compute_peer->sched) { ggml_backend_sched_synchronize(compute_peer->sched.get()); }
    const int32_t res = kv->compress_sj_kvarn_idle(this, seq_id, accepted_end, keep_from);
    if (res > 0) {
        // Queued async idle seal kernels run on the compute stream; ensure state save/restore synchronize() drains them.
        sched_sync_pending = true;
        ev_peer_h_nextn_only = false;
    }
    return res;
}

int32_t llama_sj_kvarn_sealed_end(llama_context * ctx) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    return kv && kv->is_sj_kvarn() ? (int32_t) kv->get_sj_kvarn_sealed_end() : -1;
}

int32_t llama_sj_kvarn_seq_unsealed_max(llama_context * ctx) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    return kv && kv->is_sj_kvarn() ? (int32_t) (kv->get_sj_kvarn_sink() + kv->get_sj_kvarn_capacity()) : -1;
}

int32_t llama_sj_kvarn_seq_sealed_end(llama_context * ctx, llama_seq_id seq_id) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    if (!kv || !kv->is_sj_kvarn() || seq_id < 0 || (uint32_t) seq_id >= kv->get_n_stream()) {
        return -1;
    }
    return (int32_t) kv->get_sj_kvarn_sealed_end(seq_id);
}

int32_t llama_sj_kvarn_compress_idle(llama_context * ctx, llama_seq_id seq_id, llama_pos accepted_end) {
    return ctx ? ctx->compress_sj_kvarn_idle(seq_id, accepted_end) : -1;
}

int32_t llama_sj_kvarn_compress_idle_keep(llama_context * ctx, llama_seq_id seq_id, llama_pos accepted_end, llama_pos keep_from) {
    return ctx ? ctx->compress_sj_kvarn_idle(seq_id, accepted_end, keep_from) : -1;
}

llama_pos llama_sj_kvarn_rm_floor(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    if (!kv || !kv->is_sj_kvarn()) { return pos; }
    pos = kv->sj_kvarn_rm_floor(seq_id, pos);
    if (auto * sw = dynamic_cast<llama_kv_cache_iswa *>(ctx->get_memory())) {
        if (seq_id < -1 || (seq_id >= 0 && (uint32_t) seq_id >= kv->get_n_stream())) {
            return pos;
        }
        // fork: an overwritten SWA window needs a fresh prompt, even if the full cache can cut here.
        if (!sw->get_swa()->sj_kvarn_swa_can_rm(seq_id, pos, -1)) { return 0; }
    }
    return pos;
}

llama_pos llama_sj_kvarn_ckpt_rm_floor(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    return kv && kv->is_sj_kvarn() ? kv->sj_kvarn_rm_floor(seq_id, pos) : pos;
}

llama_pos llama_sj_kvarn_group_floor(llama_context * ctx, llama_pos pos) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    if (!kv || !kv->is_sj_kvarn() || pos < 0) { return pos; }
    const auto & c = kv->get_sj_kvarn();
    if ((uint32_t) pos <= c.sink) { return pos; }
    return (llama_pos) (c.sink + c.group*(((uint32_t) pos - c.sink)/c.group));
}

bool llama_sj_kvarn_prefill_cut(llama_context * ctx, llama_seq_id seq_id, llama_pos pos) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    if (!kv || !kv->is_sj_kvarn() || pos <= 0) { return false; }
    auto * sw = dynamic_cast<llama_kv_cache_iswa *>(ctx->get_memory());
    if (sw && sw->get_swa()->is_sj_kvarn()) {
        // SJ-KVaRN sliding-window half: the window must still hold the history the cut keeps
        if (seq_id < 0 || (uint32_t) seq_id >= kv->get_n_stream()) {
            return false;
        }
        if (!sw->get_swa()->sj_kvarn_swa_can_rm(seq_id, pos, -1)) { return false; }
    }
    return kv->sj_kvarn_prefill_cut(seq_id, pos);
}

int32_t llama_sj_kvarn_ckpt_sealed_end(const uint8_t * data, size_t size, llama_pos * pos_end) {
    // trailer of the exact section (llama_kv_cache::state_write_sj_ckpt): sealed end, position, magic
    uint32_t t[3];
    if (data == nullptr || size < sizeof(t)) {
        return -1;
    }
    {
        // [GH171] an indexer ring tail section after it ends in its own byte count and magic
        uint32_t q[2];
        memcpy(q, data + size - sizeof(q), sizeof(q));
        if (q[1] == LLAMA_IDX_RING_TAIL_END_MAGIC && q[0] <= size - sizeof(t)) {
            size -= q[0];
        }
    }
    memcpy(t, data + size - sizeof(t), sizeof(t));
    if (t[2] != LLAMA_SJ_KVARN_CKPT_END_MAGIC || t[0] > t[1]) {
        return -1;
    }
    if (pos_end) {
        *pos_end = (llama_pos) t[1];
    }
    return (int32_t) t[0];
}

void llama_d1_log_counters(llama_context * ctx, const char * tag) {
    const std::string s = ctx ? ctx->d1_counters_delta() : std::string();
    if (!s.empty()) {
        LLAMA_LOG_WARN("d1 req: %s %s\n", tag ? tag : "", s.c_str());
    }
}

llama_pos llama_sj_kvarn_ckpt_floor(llama_context * ctx, llama_pos pos) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    if (!kv || !kv->is_sj_kvarn() || pos < 0) { return pos; }
    const uint32_t grid = kv->get_sj_kvarn_pos_grid();
    if (grid > 0) {
        pos -= pos % (llama_pos) grid;
    }
    return llama_sj_kvarn_group_floor(ctx, pos);
}

// fork (ELASTICMEM): sequence whose growth failed to map in paged elastic KV on the last decode (-1 = none).
llama_seq_id llama_elastic_kv_oom_seq(llama_context * ctx) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    return kv && kv->elastic_paged() ? kv->elastic_oom_seq() : -1;
}

int32_t llama_elastic_kv_oom_seq_delta(llama_context * ctx, llama_seq_id seq_id) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    return kv && kv->elastic_paged() ? kv->elastic_oom_seq_delta(seq_id) : 0;
}

uint32_t llama_elastic_kv_mapped_pos(llama_context * ctx) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    return kv && kv->elastic_paged() ? kv->elastic_mapped_pos() : 0;
}

uint32_t llama_elastic_kv_capacity_pos(llama_context * ctx) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    return kv && kv->elastic_paged() ? kv->elastic_capacity_pos() : 0;
}

uint32_t llama_elastic_kv_seq_owned_pos(llama_context * ctx, llama_seq_id seq_id) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    return kv && kv->elastic_paged() ? kv->elastic_seq_owned_pos(seq_id) : 0;
}

uint32_t llama_elastic_kv_unowned_pos(llama_context * ctx, uint32_t capacity_pos, const llama_seq_id * active_seqs,
        int32_t n_active, uint32_t * active_shared_pos, uint32_t * fixed_slot_pos) {
    auto * kv = ctx ? llama_sj_kvarn_cache(ctx->get_memory()) : nullptr;
    if (kv && kv->elastic_paged()) { return kv->elastic_unowned_pos(capacity_pos, active_seqs, n_active, active_shared_pos, fixed_slot_pos); }
    if (active_shared_pos && n_active > 0) { std::fill(active_shared_pos, active_shared_pos + n_active, 0u); }
    if (fixed_slot_pos) { *fixed_slot_pos = 0; }
    return 0;
}

enum ggml_type llama_context::get_kv_type_k() const {
    return llama_memory_get_kv_type(memory.get(), /* want_k */ true);
}

enum ggml_type llama_context::get_kv_type_v() const {
    return llama_memory_get_kv_type(memory.get(), /* want_k */ false);
}

bool llama_context::memory_update(bool optimize, bool * success) {
    if (success) { *success = false; }
    if (!memory) {
        if (success) { *success = true; }
        return false;
    }

    bool update_ok = true;
    bool reserve_needed = true;
    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                }
                break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    if (success) { *success = true; }
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr;

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
            update_ok = false;
        }
        reserve_needed = mctx->update_needs_reserve();
    }

    // fork: LLAMA_MEMCP_NORESERVE=1 (default off): an explicit llama_memory_update() that only copied KV streams keeps
    // the scheduler's graph reserve (the copy runs outside the graph and does not reset the scheduler). Decode callers
    // (success == nullptr) always take the reserve below, as before.
    if (success && update_ok && !reserve_needed && llama_memcp_noreserve_enabled()) {
        *success = true;
        return true;
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        // fork UBDEFAULT: with the ladder the scheduler holds a reserve of sched_reserve_tokens rows (maybe sized over
        // used cells, maybe in the KV-tail loan); re-reserve that, not the ceiling over the whole cache.
        // Only with LLAMA_UB_KV_BOUND=1; otherwise the reserve is the ub over the whole cache, as before.
        // [AUDIT3 d174] LLAMA_MEMUPD_LADDER_RESERVE=1: the ladder's rows without LLAMA_UB_KV_BOUND too (as at boot);
        // the used-cells bound stays behind LLAMA_UB_KV_BOUND
        const bool ladder_on   = dynamic_ubatch && sched_reserve_tokens > 0;
        const bool ladder_rows = ladder_on && (llama_ub_bound_enabled() || llama_memupd_ladder_reserve_enabled());
        llama_kv_reserve_bound bound(ladder_on && llama_ub_bound_enabled() && ub_bound_cells ? ub_bound_cache : nullptr, ub_bound_cells);
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs   = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, ladder_rows ? sched_reserve_tokens : cparams.n_ubatch);
        if (ladder_rows && !llama_ub_bound_enabled()) {
            LLAMA_LOG_INFO("%s: [MEMUPD] ENGAGED: memory update re-reserve at %u rows (ub ceiling %u)\n", __func__,
                    n_tokens, cparams.n_ubatch);
        }

        const bool reserve_kv_only = (mtp_reserve_tight || mtp_prefill_async) && !cparams.embeddings &&
                (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
        const uint32_t n_outputs_max = reserve_kv_only ? 0 : std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
            update_ok = false;
        }
    }

    if (success) { *success = update_ok; }
    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

struct llama_loopcd_logits_cfg_t {
    float w_max         = 0.0f;
    float alpha         = 0.0f;  // adaptive plausibility threshold: mask p_final < alpha * max(p_final)
    bool  active        = false;
    bool  coda_mode     = false;
    bool  force_compute = false; // run full read-only coda pass even with W=0 (Gate 1 zero-side-effect proof)
    bool  adaptive      = true;
    bool  non_think     = false;
    int   debug         = 0;
};

static const llama_loopcd_logits_cfg_t & llama_loopcd_logits_cfg() {
    static const llama_loopcd_logits_cfg_t cfg = [] {
        llama_loopcd_logits_cfg_t c;
        if (const char * ew = getenv("LLAMA_INK_LOOPCD_W"); ew && *ew) {
            const float v = (float) atof(ew);
            if (std::isfinite(v)) {
                c.w_max = v;
            }
        }
        if (const char * ef = getenv("LLAMA_INK_LOOPCD_FORCE_COMPUTE"); ef && *ef) {
            c.force_compute = atoi(ef) != 0;
        }
        const char * em = getenv("LLAMA_INK_LOOPCD_MODE");
        const char * ep = getenv("LLAMA_INK_LOOPCD_POS");
        c.coda_mode = em && strcmp(em, "coda") == 0;
        if (c.w_max != 0.0f || (c.coda_mode && c.force_compute)) {
            const bool hidden_mode =
                (em && (strcmp(em, "hidden") == 0 || strcmp(em, "hidden_rms") == 0 || strcmp(em, "hidden_head") == 0)) ||
                (!em && ep && (strcmp(ep, "pre_coda") == 0 || strcmp(ep, "pre_head") == 0));
            c.active   = !hidden_mode;
            c.adaptive = !c.coda_mode; // coda mode defaults to exact omega=w_max; legacy logits defaults to margin-adaptive
            c.alpha    = c.coda_mode ? 0.1f : 0.0f;
            if (const char * ea = getenv("LLAMA_INK_LOOPCD_ADAPTIVE"); ea && *ea) {
                c.adaptive = atoi(ea) != 0;
            }
            if (const char * eal = getenv("LLAMA_INK_LOOPCD_ALPHA"); eal && *eal) {
                const float a = (float) atof(eal);
                if (std::isfinite(a)) {
                    c.alpha = std::clamp(a, 0.0f, 0.999999f);
                }
            }
            if (const char * en = getenv("LLAMA_INK_LOOPCD_NON_THINK"); en && *en) {
                c.non_think = atoi(en) != 0;
            }
            if (const char * ed = getenv("LLAMA_INK_LOOPCD_DBG"); ed && *ed) {
                c.debug = atoi(ed);
            } else if (const char * ed2 = getenv("LLAMA_INK_LOOPCD_DEBUG"); ed2 && *ed2) {
                c.debug = atoi(ed2);
            }
            if (c.active) {
                LLAMA_LOG_WARN("loopcd-logits: active (mode=%s, w_max=%.3f, alpha=%.3f, adaptive=%d, non_think=%d, force_compute=%d, dbg=%d)\n",
                        c.coda_mode ? "coda" : "logits", c.w_max, c.alpha, (int) c.adaptive, (int) c.non_think, (int) c.force_compute, c.debug);
            }
        }
        return c;
    }();
    return cfg;
}

void llama_context::apply_loopcd_row(int64_t j, bool is_thinking) {
    const auto & cfg = llama_loopcd_logits_cfg();
    const uint32_t n_vocab = model.vocab.n_tokens();
    if (!cfg.active || logits.data == nullptr || j < 0 || j >= n_outputs ||
            (size_t) j >= logits_ref_applied.size() || logits_ref_applied[(size_t) j] != 0 ||
            logits_ref.size() < (size_t) (j + 1) * n_vocab) {
        return;
    }
    logits_ref_applied[(size_t) j] = 1;
    static std::atomic<int> dbg_seen{0};
    const bool skip_modify = (cfg.w_max == 0.0f) || (cfg.non_think && is_thinking);
    const bool want_dbg    = cfg.debug > 0 && dbg_seen.load(std::memory_order_relaxed) < cfg.debug;
    if (skip_modify && !want_dbg) {
        return;
    }
    const bool do_dbg = want_dbg && dbg_seen.fetch_add(1, std::memory_order_relaxed) < cfg.debug;
    if (skip_modify && !do_dbg) {
        return;
    }

    float *       z_r   = logits.data + (size_t) j * n_vocab;
    const float * z_ref = logits_ref.data() + (size_t) j * n_vocab;

    float max_r   = -INFINITY;
    float max_ref = -INFINITY;
    for (uint32_t v = 0; v < n_vocab; ++v) {
        if (std::isfinite(z_r[v]) && z_r[v] > max_r) {
            max_r = z_r[v];
        }
        if (std::isfinite(z_ref[v]) && z_ref[v] > max_ref) {
            max_ref = z_ref[v];
        }
    }
    if (!std::isfinite(max_r) || !std::isfinite(max_ref)) {
        return;
    }

    double sum_exp_r   = 0.0;
    double sum_exp_ref = 0.0;
    float  top1_z      = -INFINITY;
    float  top2_z      = -INFINITY;
    int    top1_id     = 0;
    int    ref_top1_id = 0;
    float  ref_top1_z  = -INFINITY;
    for (uint32_t v = 0; v < n_vocab; ++v) {
        const float zr = z_r[v];
        if (std::isfinite(zr)) {
            sum_exp_r += std::exp((double) (zr - max_r));
            if (zr > top1_z) {
                top2_z  = top1_z;
                top1_z  = zr;
                top1_id = (int) v;
            } else if (zr > top2_z) {
                top2_z = zr;
            }
        }
        const float zf = z_ref[v];
        if (std::isfinite(zf)) {
            sum_exp_ref += std::exp((double) (zf - max_ref));
            if (zf > ref_top1_z) {
                ref_top1_z  = zf;
                ref_top1_id = (int) v;
            }
        }
    }
    if (!(sum_exp_r > 0.0) || !(sum_exp_ref > 0.0)) {
        return;
    }

    const float lse_r     = max_r   + (float) std::log(sum_exp_r);
    const float lse_ref   = max_ref + (float) std::log(sum_exp_ref);
    const float p1        = (float) (std::exp((double) (top1_z - max_r)) / sum_exp_r);
    const float p2        = std::isfinite(top2_z) ? (float) (std::exp((double) (top2_z - max_r)) / sum_exp_r) : 0.0f;
    const float margin    = std::clamp(p1 - p2, 0.0f, 1.0f);
    const float omega     = cfg.adaptive ? (cfg.w_max * (1.0f - margin)) : cfg.w_max;
    const float lse_shift = lse_ref - lse_r;

    double kl_fin_ref = 0.0;
    if (do_dbg) {
        for (uint32_t v = 0; v < n_vocab; ++v) {
            const float zr = z_r[v];
            const float zf = z_ref[v];
            if (std::isfinite(zr) && std::isfinite(zf)) {
                const double pv = std::exp((double) (zr - max_r)) / sum_exp_r;
                if (pv > 1e-12) {
                    kl_fin_ref += pv * (((double) zr - (double) lse_r) - ((double) zf - (double) lse_ref));
                }
            }
        }
    }

    uint32_t n_plaus = 0;
    if (!skip_modify) {
        // Adaptive plausibility threshold: mask non-control tokens with p_final(v) < alpha * max_w p_final(w)
        const bool  use_alpha    = cfg.alpha > 0.0f;
        const float plaus_thresh = use_alpha ? (max_r + std::log(cfg.alpha)) : -INFINITY;

        // Shift-invariant log-prob centering: z_cd = z_final + omega * ((z_final - z_ref) + (lse_ref - lse_final))
        // Keeps control/EOG tokens calibrated on the exact same logit scale as adjusted tokens
        for (uint32_t v = 0; v < n_vocab; ++v) {
            const llama_token tok = (llama_token) v;
            const auto attr = model.vocab.token_get_attr(tok);
            if (model.vocab.is_control(tok) || model.vocab.is_eog(tok) ||
                    (attr & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
                continue;
            }
            if (use_alpha && (!std::isfinite(z_r[v]) || z_r[v] < plaus_thresh)) {
                z_r[v] = -INFINITY;
                continue;
            }
            if (std::isfinite(z_r[v]) && std::isfinite(z_ref[v])) {
                z_r[v] += omega * ((z_r[v] - z_ref[v]) + lse_shift);
                ++n_plaus;
            }
        }
    }

    if (do_dbg) {
        int new_top1_id = 0;
        float new_top1_z = -INFINITY;
        for (uint32_t v = 0; v < n_vocab; ++v) {
            if (std::isfinite(z_r[v]) && z_r[v] > new_top1_z) {
                new_top1_z  = z_r[v];
                new_top1_id = (int) v;
            }
        }
        LLAMA_LOG_WARN("loopcd-dbg: think=%d p1=%.3f p2=%.3f omega=%.3f alpha=%.3f n_plaus=%u lse_shift=%.3f kl=%.4f top1_agree=%d zFin_top1=%d('%s') zRef_top1=%d('%s') zCD_top1=%d('%s')\n",
                (int) is_thinking, p1, p2, omega, cfg.alpha, n_plaus, lse_shift, kl_fin_ref,
                (int) (top1_id == ref_top1_id),
                top1_id, model.vocab.token_to_piece(top1_id).c_str(),
                ref_top1_id, model.vocab.token_to_piece(ref_top1_id).c_str(),
                new_top1_id, model.vocab.token_to_piece(new_top1_id).c_str());
    }
}

void llama_context::apply_loopcd_ith(int32_t i, bool is_thinking) {
    if (!llama_loopcd_logits_cfg().active) {
        return;
    }
    output_reorder();
    if (logits.data == nullptr) {
        return;
    }
    try {
        const int64_t j = output_resolve_row(i);
        if (d1) {
            d1->on_read_row(logits.data, model.vocab.n_tokens(), j, n_outputs);
        }
        apply_loopcd_row(j, is_thinking);
    } catch (...) {
    }
}

float * llama_context::get_logits() {
    output_reorder();

    if (d1 && logits.data) {
        d1->on_read_all(logits.data, model.vocab.n_tokens(), n_outputs); // [D1] callers synchronize first
    }
    if (llama_loopcd_logits_cfg().active && !llama_loopcd_logits_cfg().non_think && logits.data) {
        for (int64_t j = 0; j < n_outputs; ++j) {
            apply_loopcd_row(j, false);
        }
    }

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        if (d1) {
            d1->on_read_row(logits.data, model.vocab.n_tokens(), j, n_outputs); // [D1] callers synchronize first
        }
        if (llama_loopcd_logits_cfg().active && !llama_loopcd_logits_cfg().non_think) {
            apply_loopcd_row(j, false);
        }
        return logits.data + j * model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens() const {
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t  j          = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j * n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    mtp_chain_h_materialize();
    output_reorder();
    if (output_file) { output_file->flush(); }

    return embd_nextn.data;
}

bool llama_context::copy_embeddings_nextn(float * dst, int32_t first, int32_t count) {
    auto * bookkeep_perf = llama_bookkeep_context_bucket(cparams.ctx_type);
    const llama_bookkeep_context_timer bookkeep_timer(bookkeep_perf ? &bookkeep_perf->copy_calls : nullptr,
                                                      bookkeep_perf ? &bookkeep_perf->copy_host_us : nullptr);
    const size_t width = model.hparams.n_embd_nextn();
    if (cparams.embeddings_nextn_dev && h_nextn_dev != nullptr && h_nextn_dev_last_written && !cparams.embeddings_nextn_masked) {
        if (first < 0 || count < 0 || !width || (count && !dst) ||
                first > h_nextn_dev->ne[1] || count > h_nextn_dev->ne[1] - first) {
            return false;
        }
        return count == 0 || get_h_nextn_rows(first, count, dst);
    }
    if (cparams.embeddings_nextn_masked || first < 0 || count < 0 || !width || !embd_nextn.data ||
            (count && !dst) || (size_t) first > embd_nextn.size / width ||
            (size_t) count > embd_nextn.size / width - first) { return false; }
    const float * data = get_embeddings_nextn();
    if (count) {
        const auto * src = data + (size_t) first * width;
        const size_t bytes = (size_t) count * width * sizeof(float);
        if (output_file) {
            const uintptr_t base = (uintptr_t) output_file->data;
            const uintptr_t begin = (uintptr_t) src;
            if (begin < base || begin - base > output_file->size || bytes > output_file->size - (begin - base)) {
                return false;
            }
            static const bool readahead = [] {
                const char * v = getenv("LLAMA_MOE_OUTPUT_READAHEAD");
                return v && atoi(v) != 0;
            }();
            if (readahead) {
                const size_t offset = begin - base;
                // current range first (no-op when cached), then the next chunk of the same size
                output_file->readahead(offset, bytes);
                output_file->readahead(offset + bytes, bytes);
            }
            llama_copy_moe_output(dst, src, bytes);
        } else {
            memcpy(dst, src, bytes);
        }
        if (bookkeep_perf) {
            bookkeep_perf->copy_bytes.fetch_add(bytes, std::memory_order_relaxed);
        }
    }
    return true;
}

bool llama_context::release_embeddings_nextn(int32_t first, int32_t count) {
    const char * reclaim = getenv("LLAMA_MOE_OUTPUT_RECLAIM");
    if (!output_file || !reclaim || strcmp(reclaim, "1") != 0) { return true; }
    const size_t width = model.hparams.n_embd_nextn();
    if (cparams.embeddings_nextn_masked || first < 0 || count < 0 || !width ||
            (size_t) first > embd_nextn.size / width || (size_t) count > embd_nextn.size / width - first) {
        LLAMA_LOG_ERROR("%s: invalid unmasked output range\n", __func__);
        return false;
    }
    // Count only the validated file-backed reclaim path, not disabled/invalid early returns.
    auto * bookkeep_perf = llama_bookkeep_context_bucket(cparams.ctx_type);
    const llama_bookkeep_context_timer bookkeep_timer(bookkeep_perf ? &bookkeep_perf->release_calls : nullptr,
                                                      bookkeep_perf ? &bookkeep_perf->release_host_us : nullptr);
    synchronize();
    output_reorder();
    try {
        const size_t begin = (const char *) (embd_nextn.data + (size_t) first * width) - (const char *) output_file->data;
        output_file->release(begin, (size_t) count * width * sizeof(float));
        LLAMA_LOG_DEBUG("%s: released consumed MTP output rows=%d bytes=%zu\n", __func__, count, (size_t) count * width * sizeof(float));
        return true;
    } catch (const std::exception & error) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, error.what());
        return false;
    }
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    mtp_chain_h_materialize();
    output_reorder();
    if (output_file) { output_file->flush(); }

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_nextn();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t) (i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j * n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row * model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row * model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() && (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row * model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

llama_sampler_output llama_context::get_sampler_output_ith(int32_t idx) {
    llama_sampler_output result;
    result.token = get_sampled_token_ith(idx);
    result.probs = get_sampled_probs_ith(idx);
    result.logits = get_sampled_logits_ith(idx);
    result.candidates = get_sampled_candidates_ith(idx);
    if (result.probs) {
        result.probs_count = static_cast<uint32_t>(get_sampled_probs_count(idx));
    }
    if (result.logits) {
        result.logits_count = static_cast<uint32_t>(get_sampled_logits_count(idx));
    }
    if (result.probs || result.logits) {
        result.candidates_count = static_cast<uint32_t>(get_sampled_candidates_count(idx));
    }
    if (result.token == LLAMA_TOKEN_NULL && !result.probs && !result.logits) {
        result.raw_logits = get_logits_ith(idx);
        result.raw_logits_count = result.raw_logits ? model.vocab.n_tokens() : 0;
    }
    return result;
}

void llama_context::attach_threadpool(ggml_threadpool_t threadpool, ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_decode_phase(enum llama_decode_phase phase) {
    if (!pp_warm_async && !prompt_warm_join()) {
        throw std::runtime_error("expert cache refill failed");
    }
    bool did_ink_release = false;
    if (phase == LLAMA_DECODE_PHASE_GENERATION && ink_stream && ink_stream->armed()) {
        // fork (INKSTREAM): back to the 512-row scratch and the refilled cache before the first decode step
        if (!prompt_buffers_resize(1, nullptr, LLAMA_DECODE_PHASE_GENERATION)) {
            throw std::runtime_error("failed to return the streamed prompt scratch");
        }
        did_ink_release = true;
    }
    if (phase == LLAMA_DECODE_PHASE_GENERATION) {
        const char * rotate = getenv("LLAMA_MOE_CACHE_RELEASE_PROMPT");
        if (rotate && rotate[0] == '1') {
            synchronize();
            if (b1 && b1->dirty() && !b1->refill()) {
                throw std::runtime_error("failed to restore prompt expert lending");
            }
            if (!prompt_buffers_resize(0, nullptr, phase)) {
                throw std::runtime_error("failed to return prompt scratch");
            }
            for (ggml_backend_t backend : backend_ptrs) {
                auto dev = ggml_backend_get_device(backend);
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    continue;
                }
                using trim_fn = size_t (*)(ggml_backend_t);
                auto trim = (trim_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_pool_trim");
                if (trim) {
                    using reset_fn = bool (*)(ggml_backend_t);
                    auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
                    if (reset && reset(backend)) {
                        const size_t released = trim(backend);
                        LLAMA_LOG_INFO("%s: returned %.2f MiB of unused CUDA temporary storage\n", __func__, released / 1048576.0);
                        b1_cache_needs_refresh = b1_cache_needs_refresh || released > 0;
                    }
                }
            }
            // fork ROUNDPREP: LLAMA_MTP_RESERVE_EARLY=1 re-reserves the helper here, after the target's own scratch
            // shrink detached it and before the expert cache is built below. The shared compute buffer then already
            // holds the helper's writing-phase need (223 MiB at 16 rows against the target's 75), so the cache reserve
            // is the free memory that stays free; without it the helper grows the shared buffer at its first guess,
            // out of the reserve. Same graphs and buffers either way, only the order of allocation changes. It runs after
            // the temporary-pool trim above: the helper's reserve re-links it to the shared pool, and a linked pool is
            // not trimmed (an earlier placement kept 340 MiB of temporary storage out of the cache).
            static const bool reserve_early = [] {
                const char * e = getenv("LLAMA_MTP_RESERVE_EARLY");
                return e == nullptr || e[0] != '0'; // default on; =0 turns it off
            }();
            if (reserve_early && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && compute_peer &&
                    compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer->sched &&
                    (compute_peer->sampler_reserve_check(), compute_peer->sched_need_reserve)) {
                compute_peer->sched_reserve();
                LLAMA_LOG_INFO("%s: helper scratch reserved before the expert cache build (%u rows)\n", __func__,
                        compute_peer->sched_reserve_tokens);
            }
            if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
                if (pp_warm_async) {
                    pp_warm_start();
                } else {
                    b1_cache_warm();
                }
            } else if (b1_cache_needs_refresh) {
                // Restore resets scheduler metadata, including rewritten source copies.
                // A prior graph must be rebuilt before that arena is reused.
                for (auto & res : gf_res_prev) {
                    if (res) {
                        res->reset();
                    }
                }
                gf_res_prev_active = nullptr;
                ggml_backend_sched_moe_cache_restore(sched.get());
                b1_cache_needs_refresh = false;
            }
        } else if (!did_ink_release &&
                ((cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer != nullptr &&
                  (compute_peer->moe_cache != nullptr || compute_peer->ink_loan)) ||
                 (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && ink_loan &&
                  (sched_reserve_tokens > ink_loan_rows || (moe_cache && moe_cache->suspended()))))) {
            // Qwen4exp / MoE-cache runs do not set LLAMA_MOE_CACHE_RELEASE_PROMPT=1: ensure the MTP helper returns
            // its prompt catch-up scratch to mtp_keep_rows (and any fallback target returns to ink_loan_rows).
            if (!prompt_buffers_resize(0, nullptr, phase)) {
                throw std::runtime_error("failed to return prompt scratch");
            }
        }
    }
    if (phase == LLAMA_DECODE_PHASE_GENERATION && !prompt_warm_running()) {
        b1_cache_profile_load();
    }
    switch (phase) {
        case LLAMA_DECODE_PHASE_AUTOMATIC:
        case LLAMA_DECODE_PHASE_PROMPT:
        case LLAMA_DECODE_PHASE_GENERATION:
            decode_phase = phase;
            return;
    }
    decode_phase = LLAMA_DECODE_PHASE_AUTOMATIC;
}

void llama_context::set_decode_phase_async(enum llama_decode_phase phase) {
    if (phase != LLAMA_DECODE_PHASE_GENERATION || !pp_overlap_on() || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        set_decode_phase(phase);
        return;
    }
    if (!prompt_warm_join()) {
        throw std::runtime_error("expert cache refill failed");
    }
    if (compute_peer && compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        pp_overlap_need_peer_resync = true;
    }
    pp_warm_async = true;
    try {
        set_decode_phase(phase);
    } catch (...) {
        pp_warm_async = false;
        if (!pp_warm_thread.joinable() && !pp_overlap_pending_loan) {
            pp_overlap_need_peer_resync = false;
        }
        throw;
    }
    pp_warm_async = false;
}

// PP-1: start the refill on a helper thread and return once its pools have their final size (the CUDA cache
// signals this context's flag there; only expert copies follow). From then on the caller may allocate its own
// scratch out of the reserve beside the copies. Without that hook the refill runs here, as before.
void llama_context::pp_warm_start() {
    if (sched_cache_mode == 0 || moe_cache != nullptr) {
        b1_cache_warm();
        b1_cache_profile_load();
        return;
    }
    using signal_fn = void (*)(void (*)(void *), void *);
    signal_fn set_signal = nullptr;
    for (ggml_backend_t backend : backend_ptrs) {
        if (backend == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
        auto * dev = ggml_backend_get_device(backend);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            set_signal = (signal_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                    "ggml_backend_cuda_moe_cache_set_warm_signal");
            break;
        }
    }
    if (!set_signal) {
        b1_cache_warm();
        b1_cache_profile_load();
        return;
    }
    const char * profile = getenv("GGML_MOE_CACHE_PROFILE_LOAD");
    const bool wait_full = !b1_cache_profile_attempted && profile && profile[0];
    std::shared_ptr<b1_warm_job> job;
    bool has_warm = false;
    try {
        job = std::make_shared<b1_warm_job>();
        has_warm = b1_cache_warm_prepare(*job);
    } catch (...) {
        LLAMA_LOG_WARN("%s: prompt cache warm skipped after allocation failure\n", __func__);
        b1_cache_counts.clear();
        b1_cache_readbacks = 0;
        b1_cache_needs_refresh = false;
        has_warm = false;
    }
    if (!has_warm || job->tensors.empty()) {
        b1_cache_profile_load();
        return;
    }
    const int64_t t0 = ggml_time_us();
    pp_warm_pools_sized.store(false, std::memory_order_relaxed);
    pp_warm_done.store(false, std::memory_order_relaxed);
    pp_warm_failed.store(false, std::memory_order_relaxed);
    if (!pp_warm_overlap_held.exchange(true, std::memory_order_acq_rel)) {
        g_pp_overlap_active.fetch_add(1, std::memory_order_acq_rel);
    }
    pp_overlap_need_peer_resync = true;
    auto on_pools_sized = +[](void * user) {
        static_cast<std::atomic<bool> *>(user)->store(true, std::memory_order_release);
    };
    try {
        pp_warm_thread = std::thread([this, set_signal, on_pools_sized, wait_full, job]() {
            struct signal_guard {
                signal_fn fn = nullptr;
                ~signal_guard() {
                    if (fn) {
                        fn(nullptr, nullptr);
                    }
                }
            } guard;
            if (!wait_full) {
                set_signal(on_pools_sized, &pp_warm_pools_sized);
                guard.fn = set_signal;
            }
            try {
                const int queued = ggml_backend_sched_moe_cache_warm(sched.get(),
                        job->tensors.data(), job->counts.data(), (int) job->tensors.size());
                LLAMA_LOG_INFO("%s: [B1] cache warm: %zu tensors, %llu synchronized routing readbacks, %d fills queued\n",
                        __func__, job->tensors.size(), (unsigned long long) job->readbacks, queued);
                if (wait_full) {
                    b1_cache_profile_load();
                }
            } catch (...) {
                pp_warm_failed.store(true, std::memory_order_release);
            }
            pp_warm_done.store(true, std::memory_order_release);
        });
    } catch (...) {
        if (pp_warm_overlap_held.exchange(false, std::memory_order_acq_rel)) {
            g_pp_overlap_active.fetch_sub(1, std::memory_order_acq_rel);
        }
        throw;
    }
    while (!pp_warm_done.load(std::memory_order_acquire) &&
           (wait_full || !pp_warm_pools_sized.load(std::memory_order_acquire))) {
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
    LLAMA_LOG_INFO("%s: [PP] expert refill continues beside the helper (pools sized after %.1f ms%s)\n", __func__,
            (ggml_time_us() - t0) / 1000.0, pp_warm_done.load(std::memory_order_acquire) ? ", refill already done" : "");
}

size_t llama_context::moe_cache_bytes() const {
    return moe_cache ? moe_cache->size() : 0;
}

bool llama_context::prompt_warm_join() {
    bool ok = true;
    if (pp_warm_thread.joinable()) {
        if (pp_warm_thread.get_id() == std::this_thread::get_id()) {
            return true;
        }
        const int64_t t0 = ggml_time_us();
        pp_warm_thread.join();
        ok = !pp_warm_failed.load();
        LLAMA_LOG_INFO("%s: [PP] waited %.1f ms for the expert refill%s\n", __func__, (ggml_time_us() - t0) / 1000.0,
                ok ? "" : " (failed)");
    }
    if (pp_warm_overlap_held.exchange(false, std::memory_order_acq_rel)) {
        g_pp_overlap_active.fetch_sub(1, std::memory_order_acq_rel);
    }
    if (!ok) {
        pp_overlap_need_peer_resync = false;
        pp_overlap_pending_loan = false;
        return false;
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && compute_peer && compute_peer->sched &&
            compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            compute_peer->decode_phase != LLAMA_DECODE_PHASE_PROMPT) {
        if (pp_overlap_need_peer_resync) {
            pp_overlap_need_peer_resync = false;
            // The helper's catch-up grew the shared compute buffer past the target's writing need. Once the helper is
            // back in writing, rebuild both writing reserves so generation runs with the same buffers as before.
            sched_need_reserve = true;
            sched_reserve();
            for (ggml_backend_t backend : backend_ptrs) {
                auto * dev = ggml_backend_get_device(backend);
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    continue;
                }
                using trim_fn = size_t (*)(ggml_backend_t);
                using reset_fn = bool (*)(ggml_backend_t);
                auto trim = (trim_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_pool_trim");
                auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
                if (trim && reset && reset(backend)) {
                    LLAMA_LOG_INFO("%s: [PP] returned %.2f MiB of helper catch-up temporary storage\n", __func__,
                            trim(backend) / 1048576.0);
                }
            }
            compute_peer->sampler_reserve_check();
            if (compute_peer->sched_need_reserve) {
                compute_peer->sched_reserve();
            }
        }
        if (pp_overlap_pending_loan) {
            pp_overlap_pending_loan = false;
            if (ink_loan && !ink_loan_grown && !pp_warm_async && moe_cache && !moe_cache->suspended() &&
                    sched_reserve_tokens == ink_loan_rows && (!ink_stream || !ink_stream->armed())) {
                ubloan_regrow = true;
                prompt_buffers_resize(0, nullptr, LLAMA_DECODE_PHASE_GENERATION);
            }
        }
    }
    return ok;
}

void llama_context::set_next_prompt_rows(int32_t n_rows_after) {
    next_prompt_rows = n_rows_after > 0 ? n_rows_after : 0;
    pp_hinted = true; // a caller that knows the prompt length (the server); other callers keep per-ubatch planning
}

void llama_context::set_next_decode_phase(enum llama_decode_phase phase) {
    if (phase == LLAMA_DECODE_PHASE_PROMPT || phase == LLAMA_DECODE_PHASE_GENERATION) {
        next_decode_phase = phase;
        return;
    }
    next_decode_phase = LLAMA_DECODE_PHASE_UNKNOWN;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;

    // Reserve the initial nextn output. Decode grows it to the input row count.
    // note: like any reservation this invalidates the outputs of the previous batch
    output_reserve_grow();
    // the device rows are batch rows of the unmasked extraction
    if (cparams.embeddings_nextn_dev && (!value || masked)) {
        cparams.embeddings_nextn_dev = false;
        h_nextn_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    output_reserve_grow();
    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

int32_t llama_dspine_pipe_mode() {
    const char * e = std::getenv("LLAMA_DSPINE_PIPE");
    if (e == nullptr || *e == '\0') {
        return 0;
    }
    char * end = nullptr;
    const long v = std::strtol(e, &end, 10);
    if (end != e && *end == '\0' && (v == 0 || v == 1 || v == 2)) {
        return (int32_t) v;
    }
    static std::atomic<bool> logged_bad{false};
    if (!logged_bad.exchange(true, std::memory_order_relaxed)) {
        LLAMA_LOG_WARN("%s: invalid LLAMA_DSPINE_PIPE='%s' (expected 0, 1, or 2); disabling\n", __func__, e);
    }
    return 0;
}

int32_t llama_context::dspine_pipe_mode() const {
    return cparams.dspine_pipe_mode >= 0 ? cparams.dspine_pipe_mode : ::llama_dspine_pipe_mode();
}

int32_t llama_context_dspine_pipe_mode(const struct llama_context * ctx) {
    return ctx ? ctx->dspine_pipe_mode() : llama_dspine_pipe_mode();
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    const char * force_e = std::getenv("LLAMA_DSPARK_DEV_INJECT");
    const bool   forced  = force_e != nullptr && std::atoi(force_e) > 0;
    const char * min_e   = std::getenv("LLAMA_DSPARK_DEV_INJECT_MIN_FREE_MIB");

    // Try full n_batch rows first so prompt prefills stay on device; under LLAMA_DSPINE_PIPE>0,
    // fall back to a 64-row decode-only buffer only if the full buffer does not fit VRAM headroom.
    const int64_t full_rows    = (int64_t) cparams.n_batch;
    const int64_t compact_rows = (dspine_pipe_mode() > 0 && full_rows > 64) ? 64 : 0;

    auto try_alloc_rows = [&](int64_t rows, int default_headroom_mib, bool log_skip) -> bool {
        ctx_layer_inp_dev.reset();
        buf_layer_inp_dev.reset();
        layer_inp_dev = nullptr;

        ggml_init_params params = {
            /*.mem_size   =*/ ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ctx_layer_inp_dev.reset(ggml_init(params));
        layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, rows);
        ggml_set_name(layer_inp_dev, "layer_inp_dev");

        // [T5-IDLE] H1 small-card VRAM headroom guard: when not explicitly forced via LLAMA_DSPARK_DEV_INJECT=1,
        // require at least LLAMA_DSPARK_DEV_INJECT_MIN_FREE_MIB (default 512 MiB) free VRAM after allocation so
        // tight 8/10/12 GB cards (including --fit off) keep CUDA Graph/pool headroom and fall back cleanly to host copies.
        if (layer_inp_dev_dev && !ggml_backend_buft_is_host(buft) && !forced) {
            const size_t need_bytes     = ggml_nbytes(layer_inp_dev);
            const size_t min_free_bytes = (size_t) (min_e ? std::max(0, std::atoi(min_e)) : default_headroom_mib) << 20;
            size_t free_mem = 0, total_mem = 0;
            ggml_backend_dev_memory(layer_inp_dev_dev, &free_mem, &total_mem);
            if (total_mem > 0 && free_mem < need_bytes + min_free_bytes) {
                if (log_skip) {
                    LLAMA_LOG_INFO("%s: skipping %.2f MiB layer_inp_dev (free %.2f MiB < need + %.2f MiB headroom; set LLAMA_DSPARK_DEV_INJECT=1 to force)\n",
                            __func__, need_bytes / 1048576.0, free_mem / 1048576.0, min_free_bytes / 1048576.0);
                }
                layer_inp_dev = nullptr;
                ctx_layer_inp_dev.reset();
                return false;
            }
        }

        buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
        if (!buf_layer_inp_dev) {
            if (log_skip) {
                LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
            }
            layer_inp_dev = nullptr;
            ctx_layer_inp_dev.reset();
            return false;
        }
        return true;
    };

    if (!try_alloc_rows(full_rows, 512, compact_rows == 0)) {
        if (compact_rows == 0 || !try_alloc_rows(compact_rows, 64, true)) {
            cparams.embeddings_layer_inp_dev = false;
            layer_inp_dev     = nullptr;
            layer_inp_dev_dev = nullptr;
            ctx_layer_inp_dev.reset();
            return;
        }
        LLAMA_LOG_INFO("%s: fell back to compact %" PRId64 "-row layer_inp_dev for decode\n", __func__, compact_rows);
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

bool llama_context::h_nextn_dev_alloc() {
    synchronize();

    auto reset = [&]() {
        h_nextn_dev     = nullptr;
        h_nextn_dev_dev = nullptr;
        h_nextn_backend = nullptr;
        buf_h_nextn_dev.reset();
        ctx_h_nextn_dev.reset();
        ev_h_nextn_written_recorded = false;
        ev_h_nextn_read_recorded    = false;
        h_nextn_dev_last_written    = false;
    };

    // __func__ inside the lambda would be "operator()"
    const char * func = __func__;
    auto fail = [&](const char * why) {
        LLAMA_LOG_WARN("%s: %s, extracting the h_nextn rows to host memory\n", func, why);
        cparams.embeddings_nextn_dev = false;
        reset();
        return false;
    };

    reset();

    if (!cparams.embeddings_nextn_dev) {
        return true;
    }

    h_nextn_dev_dev = model.dev_output();
    h_nextn_backend = h_nextn_dev_dev ? backend_from_dev(h_nextn_dev_dev) : nullptr;
    if (h_nextn_backend == nullptr) {
        return fail("no device backend for the model output");
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_h_nextn_dev.reset(ggml_init(params));

    const int64_t batch_rows = get_h_nextn_dev_batch_cap();
    const int64_t defer_ring_rows = cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT ? 64 : 0;
    h_nextn_dev = ggml_new_tensor_2d(ctx_h_nextn_dev.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(),
            batch_rows + cparams.n_seq_max + defer_ring_rows);
    ggml_set_name(h_nextn_dev, "h_nextn_dev");

    buf_h_nextn_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_h_nextn_dev.get(), ggml_backend_dev_buffer_type(h_nextn_dev_dev)));
    if (!buf_h_nextn_dev) {
        return fail("failed to allocate the h_nextn device buffer");
    }

    if (!ev_h_nextn_written) {
        ev_h_nextn_written.reset(ggml_backend_event_new(h_nextn_dev_dev));
        ev_h_nextn_read.reset(ggml_backend_event_new(h_nextn_dev_dev));
    }
    if (!ev_h_nextn_written || !ev_h_nextn_read) {
        return fail("the device has no events");
    }

    LLAMA_LOG_INFO("%s: %10s h_nextn buffer size = %8.2f MiB\n", __func__,
            ggml_backend_buffer_name(buf_h_nextn_dev.get()), ggml_backend_buffer_get_size(buf_h_nextn_dev.get())/1024.0/1024.0);

    return true;
}

bool llama_context::set_embeddings_nextn_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the device rows are batch rows, so the extraction must not be masked
    if (value && (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked)) {
        return false;
    }

    if (cparams.embeddings_nextn_dev != value || (!value && h_nextn_dev_batch_cap != 0) || (value && h_nextn_dev_batch_cap != 0)) {
        sched_need_reserve = true;
    }

    h_nextn_dev_batch_cap = 0;
    cparams.embeddings_nextn_dev = value;

    return h_nextn_dev_alloc() && cparams.embeddings_nextn_dev == value;
}

bool llama_context::set_embeddings_nextn_dev_cap(int64_t max_batch_rows) {
    if (max_batch_rows <= 0) {
        return set_embeddings_nextn_dev(false);
    }
    if (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked) {
        return false;
    }
    const int64_t clamped = std::min<int64_t>(cparams.n_batch, max_batch_rows);
    if (!cparams.embeddings_nextn_dev || h_nextn_dev_batch_cap != clamped) {
        sched_need_reserve = true;
    }
    h_nextn_dev_batch_cap = clamped;
    cparams.embeddings_nextn_dev = true;
    if (!h_nextn_dev_alloc() || !cparams.embeddings_nextn_dev) {
        h_nextn_dev_batch_cap = 0;
        return false;
    }
    return true;
}

bool llama_context::get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    } else {
        synchronize();
    }
    ggml_backend_tensor_get(h_nextn_dev, out, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data) {
    if (h_nextn_dev == nullptr || row0 < 0 || n_rows < 0 || row0 + n_rows > h_nextn_dev->ne[1]) {
        return false;
    }
    // a reader may still read these rows, and an async copy_h_nextn_dev may still write them
    if (ev_h_nextn_read_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_read.get());
    }
    if (ev_h_nextn_written_recorded) {
        ggml_backend_event_synchronize(ev_h_nextn_written.get());
    }
    ggml_backend_tensor_set(h_nextn_dev, data, row0*h_nextn_dev->nb[1], n_rows*h_nextn_dev->nb[1]);
    return true;
}

bool llama_context::copy_h_nextn_dev(int64_t dst_row, int64_t src_row, int64_t n_rows) {
    if (!cparams.embeddings_nextn_dev || h_nextn_dev == nullptr || h_nextn_backend == nullptr ||
            n_rows < 0 || dst_row < 0 || src_row < 0 ||
            dst_row > h_nextn_dev->ne[1] - n_rows || src_row > h_nextn_dev->ne[1] - n_rows) {
        return false;
    }
    if (n_rows == 0 || dst_row == src_row) {
        return true;
    }
    if (dst_row + n_rows > src_row && src_row + n_rows > dst_row) {
        return false;
    }
    if (ev_h_nextn_read && ev_h_nextn_read_recorded) {
        if (std::strncmp(ggml_backend_name(h_nextn_backend), "CUDA", 4) == 0) {
            ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
        } else {
            ggml_backend_event_synchronize(ev_h_nextn_read.get());
        }
    }
    const size_t row_bytes = (size_t) h_nextn_dev->nb[1];
    ggml_tensor src_v = *h_nextn_dev;
    src_v.ne[1]    = n_rows;
    src_v.nb[2]    = row_bytes * (size_t) n_rows;
    src_v.nb[3]    = src_v.nb[2];
    src_v.data     = (char *) h_nextn_dev->data + (size_t) src_row * row_bytes;
    src_v.view_src = nullptr;

    ggml_tensor dst_v = *h_nextn_dev;
    dst_v.ne[1]    = n_rows;
    dst_v.nb[2]    = row_bytes * (size_t) n_rows;
    dst_v.nb[3]    = dst_v.nb[2];
    dst_v.data     = (char *) h_nextn_dev->data + (size_t) dst_row * row_bytes;
    dst_v.view_src = nullptr;

    ggml_backend_tensor_copy_async(h_nextn_backend, h_nextn_backend, &src_v, &dst_v);
    if (ev_h_nextn_written) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
    }
    const bool h_nextn_only = !sched_sync_pending || ev_peer_h_nextn_only;
    sched_sync_pending = true;
    if ((llama_q4p_round_enabled() || llama_q4s_win_enabled()) && compute_peer != nullptr &&
            std::strncmp(ggml_backend_name(h_nextn_backend), "CUDA", 4) == 0) {
        if (!ev_peer_compute) {
            ev_peer_compute.reset(ggml_backend_event_new(ggml_backend_get_device(h_nextn_backend)));
        }
        if (ev_peer_compute) {
            ggml_backend_event_record(ev_peer_compute.get(), h_nextn_backend);
            ev_peer_backend = h_nextn_backend;
            ev_peer_compute_recorded = true;
            ev_peer_h_nextn_only = h_nextn_only;
        }
    }
    return true;
}

bool llama_context::set_ctx_state_src(llama_context * ctx_src) {
    if (cparams.ctx_state_src != ctx_src) {
        sched_need_reserve = true;
    }
    cparams.ctx_state_src = ctx_src;
    return supports_state_row();
}

bool llama_context::supports_state_row() const {
    // the MTP and Inkling2 DSpark graphs read the rows, see llm_graph_context::build_inp_embd_state()
    const bool is_dspark = model.arch == LLM_ARCH_DFLASH && model.hparams.dspark_markov_rank > 0;
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP && !is_dspark) {
        return false;
    }

    // the rows replace the host state rows, so they must have the width the graph takes for those
    const ggml_tensor * src = cparams.ctx_state_src ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr;
    if (src == nullptr || src->ne[0] != (int64_t) llama_batch_ext_select_n_embd_state(cparams.ctx_type, model.hparams)) {
        return false;
    }

    // one of our backends must be able to read the buffer
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

void llama_context::output_reserve_grow() {
    if (!output_buffer_reuse || !buf_output) {
        return; // constructor has not reserved yet
    }

    if (output_reserve(n_outputs_reserved) < n_outputs_reserved) {
        throw std::runtime_error("failed to grow the output buffer");
    }
}

// fork: Copy contiguous row spans without creating graph nodes or retaining graph-owned tensors.
static ggml_tensor mtp_row_view(const ggml_tensor * tensor, int64_t first, int64_t count) {
    GGML_ASSERT(tensor && tensor->type == GGML_TYPE_F32 && ggml_is_contiguous(tensor));
    GGML_ASSERT(first >= 0 && count > 0 && first <= tensor->ne[1] - count);
    ggml_tensor view = *tensor;
    view.ne[1] = count;
    view.nb[2] = view.nb[1] * count;
    view.nb[3] = view.nb[2];
    view.data = (char *) tensor->data + first * tensor->nb[1];
    view.view_src = nullptr;
    return view;
}

bool llama_context::mtp_prefill_init() {
    const char * device = getenv("GGML_MTP_PREFILL_DEVICE");
    const char * async = getenv("GGML_MTP_PREFILL_ASYNC");
    const char * scratch = getenv("LLAMA_MTP_PREFILL_SCRATCH");
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(model.dev_output(), &props);
    mtp_hidden.enabled = !(scratch && strcmp(scratch, "1") == 0) &&
        (props.type == GGML_BACKEND_DEVICE_TYPE_CPU || props.caps.events) &&
        ((device && strcmp(device, "1") == 0) || (async && strcmp(async, "1") == 0)) &&
        model.arch == LLM_ARCH_QWEN35 &&
        model.hparams.n_layer_nextn == 1 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
        model.n_devices() <= 1 && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR &&
        cparams.n_batch <= (uint32_t) INT32_MAX - cparams.n_seq_max;
    return mtp_hidden.enabled;
}

ggml_backend_t llama_context::single_cuda_backend() const {
    ggml_backend_t cuda_be = nullptr;
    int n_gpu = 0;
    for (const auto & b : backends) {
        if (b.get() == backend_tsplit_sampler) {
            continue;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            ++n_gpu;
            cuda_be = b.get();
        }
    }
    if (n_gpu == 1 && cuda_be && std::strncmp(ggml_backend_name(cuda_be), "CUDA", 4) == 0) {
        return cuda_be;
    }
    return nullptr;
}

void llama_context::mtp_chain_h_materialize() {
    if (!mtp_chain_h.pending) {
        return;
    }
    if (sched_sync_pending) {
        synchronize();
    }
    mtp_chain_h.pending = false;
    if (!mtp_chain_h.rows || !embd_nextn.data || mtp_chain_h.n_rows <= 0) {
        return;
    }
    const size_t n_embd = model.hparams.n_embd_nextn();
    GGML_ASSERT((size_t) (mtp_chain_h.offset + mtp_chain_h.n_rows) * n_embd <= embd_nextn.size);
    ggml_backend_tensor_get(mtp_chain_h.rows, embd_nextn.data + (size_t) mtp_chain_h.offset * n_embd,
            0, (size_t) mtp_chain_h.n_rows * n_embd * sizeof(float));
}

bool llama_context::compute_is_shared() const {
    return compute_peer && !mtp_scratch_active && !compute_peer->mtp_scratch_active;
}

static bool mtp_reset_backend_scratch(ggml_backend_t backend) {
    auto * dev = ggml_backend_get_device(backend);
    if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return true;
    }
    using reset_fn_t = bool (*)(ggml_backend_t);
    auto reset = (reset_fn_t) ggml_backend_reg_get_proc_address(
            ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_reset_scratch");
    return reset && reset(backend);
}

void llama_context::mtp_scratch_end() {
    if (!mtp_scratch_cache) {
        return;
    }
    ggml_backend_sched_synchronize(sched.get());
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;
    gf_res_reserve->reset();
    ggml_backend_sched_reset(sched.get());
    GGML_ASSERT(mtp_reset_backend_scratch(mtp_scratch_backend));
    GGML_ASSERT(ggml_backend_sched_set_buffer(sched.get(), mtp_scratch_backend, nullptr));
    // Attention can read masked padding before it applies the mask. Remove scratch NaNs from unused KV.
    for (auto & view : mtp_scratch_views) {
        ggml_backend_buffer_clear(view.get(), 0);
    }
    const char * shared = getenv("LLAMA_SHARED_POOL");
    if (compute_peer && (!shared || shared[0] != '0')) {
        auto * dev = ggml_backend_get_device(mtp_scratch_backend);
        using share_fn_t = bool (*)(ggml_backend_t, ggml_backend_t);
        auto share = (share_fn_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_share_pool");
        for (auto & peer : compute_peer->backends) {
            if (share && ggml_backend_get_device(peer.get()) == dev) {
                GGML_ASSERT(share(mtp_scratch_backend, peer.get()));
                break;
            }
        }
    }
    mtp_scratch_cache->scratch_release();
    mtp_scratch_views.clear();
    mtp_scratch_cache = nullptr;
    mtp_scratch_backend = nullptr;
    mtp_scratch_active = false;
    LLAMA_LOG_INFO("%s: released MTP KV scratch; shared serialized compute restored\n", __func__);
}

void llama_context::mtp_scratch_prepare(bool kv_only, const llama_memory_context_i * mctx, const llama_ubatch * ubatch) {
    kv_only = kv_only && !cparams.embeddings && !cparams.mtp_chain && cparams.embeddings_nextn_masked;
    if (mtp_scratch_active && (!kv_only || sched_need_reserve)) {
        mtp_scratch_end();
    }
    if (mtp_scratch_enabled && kv_only) {
        ggml_backend_sched_synchronize(sched.get());
        mtp_input_upload_next = 0;
    }
    if (!mtp_scratch_enabled || mtp_scratch_active || !kv_only || cparams.embeddings || cparams.mtp_chain ||
            !cparams.embeddings_nextn_masked || model.no_alloc() || !mtp_scratch_target ||
            (compute_peer && compute_peer != mtp_scratch_target) || !mctx || !ubatch) {
        return;
    }
    auto * cache = llama_sj_kvarn_cache(mtp_scratch_target->memory.get());
    if (!cache) {
        return;
    }
    size_t index = SIZE_MAX;
    for (size_t i = 0; i < backends.size(); ++i) {
        if (ggml_backend_get_device(backends[i].get()) == model.dev_output()) {
            index = i;
            break;
        }
    }
    if (index == SIZE_MAX) {
        return;
    }
    auto * backend = backends[index].get();
    auto * buft = backend_buft[index];
    auto * dev = ggml_backend_get_device(backend);
    const auto type = ggml_backend_dev_type(dev);
    using requirements_fn_t = bool (*)(ggml_backend_t, const ggml_cgraph *, size_t *, size_t *);
    using set_pool_fn_t = bool (*)(ggml_backend_t, ggml_backend_buffer_t *, int);
    using preflight_fn_t = bool (*)(ggml_backend_t, const ggml_cgraph *);
    requirements_fn_t requirements = nullptr;
    set_pool_fn_t set_pool = nullptr;
    preflight_fn_t preflight = nullptr;
    if (type != GGML_BACKEND_DEVICE_TYPE_CPU) {
        auto * reg = ggml_backend_dev_backend_reg(dev);
        requirements = (requirements_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_scratch_requirements");
        set_pool = (set_pool_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_set_scratch_buffers");
        preflight = (preflight_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_scratch_preflight");
        if (!requirements || !set_pool || !preflight) {
            return;
        }
    }
    // The full-cache reserve repools every indexer block. Size loans after apply(), for this actual batch.
    const uint32_t rows = ubatch->n_tokens;
    const uint32_t n_seqs = ubatch->n_seqs;
    std::vector<size_t> sizes(backends.size());
    auto * gf = graph_reserve(rows, n_seqs, 0, mctx, true, sizes.data());
    if (!gf || !sizes[index]) {
        return;
    }
    size_t pool_bytes = 0, pool_largest = 0;
    if (requirements && !requirements(backend, gf, &pool_bytes, &pool_largest)) {
        return;
    }
    size_t chunk_bytes = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        auto * node = ggml_graph_node(gf, i);
        if (!node->view_src && !node->data && ggml_backend_sched_get_tensor_backend(sched.get(), node) == backend) {
            chunk_bytes = std::max(chunk_bytes, ggml_backend_buft_get_alloc_size(buft, node));
        }
    }
    if (!chunk_bytes) {
        return;
    }
    if (pool_bytes) {
        chunk_bytes = std::max<size_t>(chunk_bytes, pool_largest + 4ull * 1024 * 1024);
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    chunk_bytes = GGML_PAD(chunk_bytes, alignment);
    const size_t compute_chunks = (sizes[index] + chunk_bytes - 1) / chunk_bytes + 2;
    const size_t pool_chunks = pool_bytes ? (pool_bytes + chunk_bytes - 1) / chunk_bytes + 1 : 0;
    const size_t chunks = compute_chunks + pool_chunks;
    if (chunks > 16) {
        return;
    }
    const size_t floor = type == GGML_BACKEND_DEVICE_TYPE_CPU ? 0 : 500ull * 1024 * 1024;
    ggml_backend_sched_synchronize(mtp_scratch_target->sched.get());
    auto views = cache->scratch_borrow(buft, chunk_bytes, chunks, floor,
            2 * mtp_scratch_target->cparams.n_ubatch,
            [](void * user) { static_cast<llama_context *>(user)->mtp_scratch_end(); }, this);
    // A resident QSA body is host-backed. Its indexer has an ordinary device KV suffix instead.
    if (views.size() < chunks) {
        cache->scratch_release();
        views.clear();
        if (auto * hybrid = dynamic_cast<llama_memory_hybrid_idx *>(mtp_scratch_target->memory.get())) {
            cache = hybrid->get_mem_idx();
            if (cache) {
                views = cache->scratch_borrow(buft, chunk_bytes, chunks, floor,
                        2 * mtp_scratch_target->cparams.n_ubatch,
                        [](void * user) { static_cast<llama_context *>(user)->mtp_scratch_end(); }, this);
            }
        }
    }
    if (views.empty()) {
        return;
    }
    if (views.size() < chunks) {
        cache->scratch_release();
        return;
    }
    mtp_scratch_cache = cache;
    mtp_scratch_backend = backend;
    mtp_scratch_views = std::move(views);
    std::vector<ggml_backend_buffer_t> buffers;
    for (const auto & view : mtp_scratch_views) {
        buffers.push_back(view.get());
    }
    ggml_backend_sched_reset(sched.get());
    if (!mtp_reset_backend_scratch(backend) ||
            (set_pool && !set_pool(backend, buffers.data() + compute_chunks, pool_chunks)) ||
            !ggml_backend_sched_set_buffers(sched.get(), backend, buffers.data(), compute_chunks) ||
            !graph_reserve(rows, n_seqs, 0, mctx)) {
        mtp_scratch_end();
        return;
    }
    if (preflight && !preflight(backend, gf_res_reserve->get_gf())) {
        mtp_scratch_end();
        return;
    }
    mtp_scratch_active = true;
    if (mtp_input_upload_done) {
        ggml_backend_event_synchronize(mtp_input_upload_done.get());
    }
    mtp_input_upload_next = 0;
    LLAMA_LOG_INFO("%s: MTP prefill compute = %.3f MiB, backend scratch = %.3f MiB in borrowed KV, device allocation = 0 bytes\n", __func__,
            ggml_backend_sched_get_buffer_size(sched.get(), backend) / 1048576.0, pool_chunks * chunk_bytes / 1048576.0);
}

void llama_context::mtp_prefill_reset(llama_seq_id seq) {
    if (seq >= 0 && (size_t) seq < mtp_hidden.carry_pos.size()) {
        mtp_hidden.carry_pos[seq] = -2;
    }
}

void llama_context::mtp_prefill_capture(ggml_tensor * hidden, const llama_ubatch & ubatch) {
    auto & stage = mtp_hidden;
    auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), hidden);
    GGML_ASSERT(backend && ubatch.data && hidden->ne[1] == ubatch.n_tokens);
    if (!stage.rows) {
        stage.ctx.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!stage.ctx) {
            throw std::runtime_error("failed to create MTP hidden staging context");
        }
        stage.rows = ggml_new_tensor_2d(stage.ctx.get(), GGML_TYPE_F32, hidden->ne[0],
                (int64_t) cparams.n_batch + cparams.n_seq_max);
        stage.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(stage.ctx.get(), ggml_backend_get_default_buffer_type(backend)));
        if (!stage.buf) {
            throw std::runtime_error("failed to allocate MTP hidden staging buffer");
        }
        stage.backend = backend;
        auto * dev = ggml_backend_get_device(backend);
        stage.ready.reset(ggml_backend_event_new(dev));
        stage.consumed.reset(ggml_backend_event_new(dev));
        stage.carry_pos.assign(cparams.n_seq_max, -2);
        LLAMA_LOG_INFO("%s: MTP device hidden staging = %.3f MiB\n", __func__,
                ggml_backend_buffer_get_size(stage.buf.get()) / (1024.0 * 1024.0));
    }
    GGML_ASSERT(stage.backend == backend);
    if (stage.consuming) {
        if (stage.consumed) {
            ggml_backend_event_wait(backend, stage.consumed.get());
        }
        stage.consuming = false;
    }
    const auto & idxs = ubatch.data->batch_idxs;
    for (uint32_t i = 0; i < ubatch.n_tokens;) {
        const uint32_t first = i;
        while (++i < ubatch.n_tokens && idxs[i] == idxs[first] + (int32_t) (i - first)) {}
        auto src = mtp_row_view(hidden, first, i - first);
        auto dst = mtp_row_view(stage.rows, idxs[first], i - first);
        ggml_backend_tensor_copy_async(backend, backend, &src, &dst);
        for (uint32_t j = first; j < i; ++j) {
            GGML_ASSERT((size_t) idxs[j] < stage.captured.size());
            stage.captured[idxs[j]] = true;
        }
    }
}

void llama_context::mtp_prefill_input(llm_graph_input_embd_h & input, const llama_ubatch & ubatch) {
    auto & source = mtp_hidden_source->mtp_hidden;
    auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), input.h);
    GGML_ASSERT(backend && ubatch.data);

    GGML_ASSERT(ggml_backend_get_device(backend) == ggml_backend_get_device(source.backend));
    if (source.ready) {
        ggml_backend_event_wait(backend, source.ready.get());
    }
    const auto & idxs = ubatch.data->batch_idxs;
    for (uint32_t i = 0; i < ubatch.n_tokens;) {
        const uint32_t first = i;
        const int32_t row = mtp_hidden_rows.at(idxs[first]);
        while (++i < ubatch.n_tokens && mtp_hidden_rows.at(idxs[i]) == row + (int32_t) (i - first)) {}
        auto src = mtp_row_view(source.rows, row, i - first);
        auto dst = mtp_row_view(input.h, first, i - first);
        // Both allocations are on this device; copy on the consumer stream after its previous graph.
        ggml_backend_tensor_copy_async(backend, backend, &src, &dst);
    }
}

void llama_context::mtp_prefill_place(llm_graph_result & res) {
    for (auto & input : res.inputs) {
        if (auto * attn = dynamic_cast<llm_graph_input_attn_kv *>(input.get())) {
            attn->skip_unused = true;
        }
        if (auto * h = dynamic_cast<llm_graph_input_embd_h *>(input.get())) {
            for (auto & backend : backends) {
                if (ggml_backend_get_device(backend.get()) == model.dev_output()) {
                    ggml_backend_sched_set_tensor_backend(sched.get(), h->h, backend.get());
                    if (h->tok_row) {
                        ggml_backend_sched_set_tensor_backend(sched.get(), h->tok_row, backend.get());
                    }
                    res.mtp_device_input = true;
                    break;
                }
            }
        }
    }
}

int llama_context::mtp_prefill_decode(llama_context & target, llama_batch batch, const float * const * carry, uint32_t n_seq) {
    auto & source = target.mtp_hidden;
    if (!source.enabled || !source.rows || &target.model != &model || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            cparams.embeddings || cparams.mtp_chain || !cparams.embeddings_nextn_masked ||
            batch.n_tokens <= 0 || !batch.token || !batch.embd || !batch.pos || !batch.n_seq_id || !batch.seq_id || !carry || n_seq == 0 ||
            source.captured.size() != (size_t) batch.n_tokens || n_seq > source.carry_pos.size() ||
            !std::all_of(source.captured.begin(), source.captured.end(), [](bool value) { return value; })) {
        return -4;
    }
    ggml_backend_t consumer = nullptr;
    for (auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == model.dev_output()) {
            consumer = backend.get();
        }
    }
    if (!consumer || ggml_backend_get_device(consumer) != ggml_backend_get_device(source.backend)) {
        return -4;
    }
    if (compute_peer) {
        // The serialized device-only arm must finish the donor graph before changing its allocations.
        target.synchronize();
    }
    if (mtp_input_upload_done) {
        ggml_backend_event_synchronize(mtp_input_upload_done.get());
    }
    mtp_input_upload_next = 0;
    std::vector<int32_t> last(n_seq, -1);
    mtp_hidden_rows.resize(batch.n_tokens);
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr) {
            return -4;
        }
        const llama_seq_id seq = batch.seq_id[i][0];
        if (seq < 0 || (uint32_t) seq >= n_seq || !carry[seq]) {
            return -4;
        }
        mtp_hidden_rows[i] = last[seq] < 0 ? target.cparams.n_batch + seq : last[seq];
        last[seq] = i;
    }
    std::vector<bool> seen(n_seq, false);
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        const llama_seq_id seq = batch.seq_id[i][0];
        if (!seen[seq] && (batch.pos[i] == 0 || source.carry_pos[seq] != batch.pos[i] - 1)) {
            // A new prompt or restored sidecar seeds only its boundary row; prompt rows stay on device.
            ggml_backend_synchronize(source.backend);
            ggml_backend_tensor_set(source.rows, carry[seq],
                    (target.cparams.n_batch + seq) * source.rows->nb[1], source.rows->nb[1]);
        }
        seen[seq] = true;
    }
    if (source.ready) {
        ggml_backend_event_record(source.ready.get(), source.backend);
    }
    auto finish = [&]() {
        if (source.consumed) {
            ggml_backend_event_record(source.consumed.get(), consumer);
            source.consuming = true;
        }
        if (!mtp_input_upload_done) {
            mtp_input_upload_done.reset(ggml_backend_event_new(ggml_backend_get_device(consumer)));
        }
        if (mtp_input_upload_done) {
            ggml_backend_event_record(mtp_input_upload_done.get(), consumer);
        }
    };
    mtp_hidden_source = &target;
    int result;
    try {
        result = decode(batch);
    } catch (...) {
        mtp_hidden_source = nullptr;
        std::fill(source.carry_pos.begin(), source.carry_pos.end(), -2);
        finish();
        throw;
    }
    mtp_hidden_source = nullptr;
    if (result == 0) {
        for (uint32_t seq = 0; seq < n_seq; ++seq) {
            if (last[seq] < 0) {
                continue;
            }
            auto src = mtp_row_view(source.rows, last[seq], 1);
            auto dst = mtp_row_view(source.rows, target.cparams.n_batch + seq, 1);
            ggml_backend_tensor_copy_async(consumer, consumer, &src, &dst);
            source.carry_pos[seq] = batch.pos[last[seq]];
        }
    } else {
        std::fill(source.carry_pos.begin(), source.carry_pos.end(), -2);
    }
    finish();
    return result;
}

// [PREFILLFAST] LLAMA_MTP_B1_HANDOFF=1: the target stages one ubatch of hidden rows on its device (plus one carry row) and
// calls back after the ubatch, so the helper's catch-up reads them there instead of from the host output file.
bool llama_context::mtp_handoff_init() {
    // default on (owner ruling 2026-10-21, PREFILLFAST/RESULT.md); LLAMA_MTP_B1_HANDOFF=0 turns it off
    const char * env = getenv("LLAMA_MTP_B1_HANDOFF");
    if (env && strcmp(env, "0") == 0) {
        return false;
    }
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(model.dev_output(), &props);
    mtp_hidden.ring = !mtp_hidden.enabled && props.type != GGML_BACKEND_DEVICE_TYPE_CPU && props.caps.events &&
        (model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN4EXP) &&
        // the helper head may live in its own GGUF (n_layer_nextn 0 here); the helper checks the row width per call
        model.hparams.n_layer_nextn <= 1 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
        model.n_devices() <= 1 && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR;
    LLAMA_LOG_WARN("%s: LLAMA_MTP_B1_HANDOFF=1: per-ubatch device handoff %s (staged %d, cpu %d, events %d, arch ok %d, nextn %u, type %d, devices %d)\n",
            __func__, mtp_hidden.ring ? "on" : "off", (int) mtp_hidden.enabled, (int) (props.type == GGML_BACKEND_DEVICE_TYPE_CPU),
            (int) props.caps.events, (int) (model.arch == LLM_ARCH_QWEN35 || model.arch == LLM_ARCH_QWEN4EXP),
            model.hparams.n_layer_nextn, (int) cparams.ctx_type, (int) model.n_devices());
    return mtp_hidden.ring;
}

void llama_context::set_ubatch_rows_callback(void (*cb)(void * user, int32_t first, int32_t count), void * user) {
    ubatch_rows_cb = mtp_hidden.ring ? cb : nullptr;
    ubatch_rows_cb_user = mtp_hidden.ring ? user : nullptr;
    if (!cb) {
        const bool used = mtp_hidden.ring && mtp_hidden.buf != nullptr;
        mtp_handoff_release();
        if (used) {
            // the helper reserved its graphs against this decode's allocator; make it reserve again
            detach_compute_borrower();
        }
    }
}

void llama_context::mtp_handoff_release() {
    auto & stage = mtp_hidden;
    if (!stage.ring || !stage.buf) {
        stage.ring_first = -1;
        stage.ring_rows = 0;
        return;
    }
    if (stage.consuming && stage.consumed) {
        ggml_backend_event_synchronize(stage.consumed.get());
    }
    stage.consuming = false;
    if (stage.backend) {
        ggml_backend_synchronize(stage.backend);
    }
    stage.buf.reset();
    stage.ctx.reset();
    stage.rows = nullptr;
    stage.ring_first = -1;
    stage.ring_rows = 0;
}

void llama_context::mtp_handoff_capture(ggml_tensor * hidden, const llama_ubatch & ubatch) {
    auto & stage = mtp_hidden;
    auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), hidden);
    GGML_ASSERT(backend && ubatch.data && hidden->ne[1] == ubatch.n_tokens && ubatch.n_tokens <= cparams.n_ubatch);
    // [SPPEAK] size the staging by the ubatches this call really runs (plus the carry row), not by -ub: a 3,073..16,383
    // token prompt runs 2,048-row chunks while -ub can be 12,288, so the full -ub ring held 480 MiB of which 400 MiB was
    // never touched, and it landed on top of a full MoE cache. A later, larger ubatch regrows it (rare: checkpoint cuts).
    if (stage.rows && stage.rows->ne[1] < (int64_t) ubatch.n_tokens + 1) {
        mtp_handoff_release();
    }
    if (!stage.rows) {
        stage.ctx.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
        if (!stage.ctx) {
            throw std::runtime_error("failed to create MTP handoff staging context");
        }
        stage.rows = ggml_new_tensor_2d(stage.ctx.get(), GGML_TYPE_F32, hidden->ne[0], (int64_t) ubatch.n_tokens + 1);
        stage.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(stage.ctx.get(), ggml_backend_get_default_buffer_type(backend)));
        if (!stage.buf) {
            throw std::runtime_error("failed to allocate MTP handoff staging buffer");
        }
        if (stage.backend != backend || !stage.ready || !stage.consumed) {
            auto * dev = ggml_backend_get_device(backend);
            stage.ready.reset(ggml_backend_event_new(dev));
            stage.consumed.reset(ggml_backend_event_new(dev));
        }
        stage.backend = backend;
        LLAMA_LOG_INFO("%s: MTP handoff staging = %.3f MiB\n", __func__,
                ggml_backend_buffer_get_size(stage.buf.get()) / (1024.0 * 1024.0));
    }
    GGML_ASSERT(stage.backend == backend && stage.rows->ne[0] == hidden->ne[0]);
    if (stage.consuming) {
        if (stage.consumed) {
            ggml_backend_event_wait(backend, stage.consumed.get());
        }
        stage.consuming = false;
    }
    auto src = mtp_row_view(hidden, 0, ubatch.n_tokens);
    auto dst = mtp_row_view(stage.rows, 0, ubatch.n_tokens);
    ggml_backend_tensor_copy_async(backend, backend, &src, &dst);
    if (stage.ready) {
        ggml_backend_event_record(stage.ready.get(), backend);
    }
    stage.ring_first = ubatch.data->batch_idxs[0];
    stage.ring_rows = (int32_t) ubatch.n_tokens;
}

bool llama_context::mtp_handoff_ready(int32_t first, int32_t count) const {
    const auto & stage = mtp_hidden;
    return stage.ring && stage.rows && ubatch_rows_cb && stage.ring_first >= 0 && count > 0 &&
        first >= stage.ring_first && (int64_t) first + count <= stage.ring_first + stage.ring_rows;
}

bool llama_context::mtp_handoff_row(float * dst, int32_t row) const {
    // mid-decode the unmasked rows sit in batch order (the staged ubatch is one contiguous run from n_tokens_prev),
    // so the row is read in place; output_reorder() would consume the decode's pending row map
    const auto & stage = mtp_hidden;
    const size_t width = model.hparams.n_embd_nextn();
    if (!dst || !stage.ring || stage.ring_first < 0 || row < stage.ring_first || row >= stage.ring_first + stage.ring_rows ||
            cparams.embeddings_nextn_masked || !embd_nextn.data || (size_t) (row + 1) * width > embd_nextn.size) {
        return false;
    }
    std::memcpy(dst, embd_nextn.data + (size_t) row * width, width * sizeof(float));
    return true;
}

int llama_context::mtp_handoff_decode(llama_context & target, llama_batch batch, int32_t first, const float * carry) {
    auto & source = target.mtp_hidden;
    // [PREFILLFAST] LLAMA_MTP_HANDOFF_NO_EMBD=1: the hidden rows come from the target's device ring (mtp_prefill_input),
    // so the batch's host embd rows are never read; dropping them skips three copies of n_tokens x n_embd_out floats
    // per helper call (batch conversion, batch allocator, ubatch), about 84 MB each at 2,048 rows.
    // default on (owner ruling 2026-10-21); LLAMA_MTP_HANDOFF_NO_EMBD=0 turns it off
    static const bool no_embd = [] { const char * e = getenv("LLAMA_MTP_HANDOFF_NO_EMBD"); return !(e && strcmp(e, "0") == 0); }();
    if (!source.ring || !source.rows || source.ring_first < 0 || cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            cparams.embeddings || cparams.mtp_chain || !cparams.embeddings_nextn_masked ||
            source.rows->ne[0] != (int64_t) model.hparams.n_embd_nextn() ||
            batch.n_tokens <= 0 || batch.n_tokens > (int32_t) cparams.n_ubatch || !batch.token || !batch.embd || !batch.pos ||
            !batch.n_seq_id || !batch.seq_id) {
        return -4;
    }
    ggml_backend_t consumer = nullptr;
    for (auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == model.dev_output()) {
            consumer = backend.get();
        }
    }
    if (!consumer || ggml_backend_get_device(consumer) != ggml_backend_get_device(source.backend)) {
        return -4;
    }
    const int32_t carry_row = (int32_t) source.rows->ne[1] - 1;
    mtp_hidden_rows.resize(batch.n_tokens);
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || batch.seq_id[i] == nullptr || batch.seq_id[i][0] != batch.seq_id[0][0]) {
            return -4;
        }
        if (i == 0 && carry) {
            mtp_hidden_rows[i] = carry_row;
            continue;
        }
        const int64_t row = (int64_t) first + i - 1 - source.ring_first;
        if (row < 0 || row >= source.ring_rows) {
            return -4;
        }
        mtp_hidden_rows[i] = (int32_t) row;
    }
    // the target's staging copies were queued on its stream; its decode loop synchronized before the callback
    ggml_backend_sched_synchronize(target.sched.get());
    if (mtp_input_upload_done) {
        ggml_backend_event_synchronize(mtp_input_upload_done.get());
    }
    mtp_input_upload_next = 0;
    if (carry) {
        // the previous helper graph may still read the carry row
        ggml_backend_synchronize(consumer);
        ggml_backend_tensor_set(source.rows, carry, (size_t) carry_row * source.rows->nb[1], source.rows->nb[1]);
    }
    auto finish = [&]() {
        if (source.consumed) {
            ggml_backend_event_record(source.consumed.get(), consumer);
            source.consuming = true;
        }
        if (!mtp_input_upload_done) {
            mtp_input_upload_done.reset(ggml_backend_event_new(ggml_backend_get_device(consumer)));
        }
        if (mtp_input_upload_done) {
            ggml_backend_event_record(mtp_input_upload_done.get(), consumer);
        }
    };
    mtp_hidden_source = &target;
    if (no_embd) {
        batch.embd = nullptr;
    }
    int result;
    try {
        result = decode(batch);
    } catch (...) {
        mtp_hidden_source = nullptr;
        finish();
        throw;
    }
    mtp_hidden_source = nullptr;
    finish();
    return result;
}

bool llama_mtp_handoff_init(llama_context * target) {
    return target && target->mtp_handoff_init();
}

void llama_set_ubatch_rows_callback(llama_context * target, void (*cb)(void * user, int32_t first, int32_t count), void * user) {
    if (target) {
        target->set_ubatch_rows_callback(cb, user);
    }
}

bool llama_mtp_handoff_ready(llama_context * target, int32_t first, int32_t count) {
    return target && target->mtp_handoff_ready(first, count);
}

bool llama_mtp_handoff_row(llama_context * target, float * dst, int32_t row) {
    return target && target->mtp_handoff_row(dst, row);
}

int llama_mtp_handoff_decode(llama_context * draft, llama_context * target, llama_batch batch, int32_t first, const float * carry) {
    return draft && target ? draft->mtp_handoff_decode(*target, batch, first, carry) : -4;
}

bool llama_mtp_prefill_init(llama_context * target) {
    return target && target->mtp_prefill_init();
}

void llama_mtp_prefill_reset(llama_context * target, llama_seq_id seq) {
    if (target) {
        target->mtp_prefill_reset(seq);
    }
}

int llama_mtp_prefill_decode(llama_context * draft, llama_context * target, llama_batch batch,
        const float * const * carry, uint32_t n_seq) {
    return draft && target ? draft->mtp_prefill_decode(*target, batch, carry, n_seq) : -4;
}

static bool llama_q4s_pipestop_enabled() {
    static const bool on = [] {
        const char * v = getenv("LLAMA_Q4S_PIPESTOP");
        if (!v || !*v) {
            return false;
        }
        char * end = nullptr;
        const float t = std::strtof(v, &end);
        while (end && (*end == ' ' || *end == '\t')) {
            ++end;
        }
        return end != v && end && *end == '\0' && std::isfinite(t) && t > 0.0f;
    }();
    return on;
}

bool llama_context::mtp_device_feedback_init() {
    const char * value = getenv("LLAMA_MTP_DEVICE_FEEDBACK");
    const bool enabled = (value && strcmp(value, "1") == 0) ||
                         (llama_q4s_pipestop_enabled() && (!value || strcmp(value, "0") != 0));
    if (!enabled || model.arch != LLM_ARCH_QWEN4EXP ||
            model.no_alloc() || model.hparams.n_layer_nextn != 1 || model.hparams.n_embd_nextn() == 0 ||
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP || cparams.n_seq_max != 1 ||
            cparams.training || cparams.embeddings || !cparams.embeddings_nextn ||
            !cparams.embeddings_nextn_masked || cparams.mtp_chain ||
            cparams.pooling_type != LLAMA_POOLING_TYPE_NONE || model.n_devices() > 1 ||
            model.split_mode() == LLAMA_SPLIT_MODE_TENSOR ||
            model.dev_layer(model.hparams.n_layer()) != model.dev_output()) {
        return false;
    }
    auto & stage = mtp_feedback;
    if (stage.rows) {
        return true;
    }
    for (auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == model.dev_output()) {
            stage.backend = backend.get();
            break;
        }
    }
    if (!stage.backend) {
        return false;
    }
    stage.ctx.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    if (!stage.ctx) {
        throw std::runtime_error("failed to create MTP feedback context");
    }
    stage.rows = ggml_new_tensor_2d(stage.ctx.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), cparams.n_seq_max);
    stage.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(stage.ctx.get(), ggml_backend_get_default_buffer_type(stage.backend)));
    if (!stage.buf) {
        stage.rows = nullptr;
        throw std::runtime_error("failed to allocate MTP feedback buffer");
    }
    const char * upload = getenv("GGML_SCHED_UPLOAD_KERNEL");
    const bool upload_allowed = !upload || atoi(upload) != 0;
    ggml_backend_dev_t dev = ggml_backend_get_device(stage.backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    stage.upload_small = (upload_allowed && reg)
        ? (decltype(stage.upload_small)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_upload_host_small")
        : nullptr;
    LLAMA_LOG_INFO("%s: sequential MTP hidden feedback = %.3f MiB (stream_upload=%d)\n", __func__,
            ggml_backend_buffer_get_size(stage.buf.get()) / 1048576.0, stage.upload_small ? 1 : 0);
    return true;
}

void llama_context::mtp_device_feedback_capture(ggml_tensor * hidden, const llama_ubatch & ubatch) {
    auto & stage = mtp_feedback;
    auto * backend = hidden ? ggml_backend_sched_get_tensor_backend(sched.get(), hidden) : nullptr;
    GGML_ASSERT(stage.active && stage.rows && hidden && backend == stage.backend);
    GGML_ASSERT((ubatch.n_tokens == 1 || stage.capture_only) && hidden->type == GGML_TYPE_F32 && ggml_is_contiguous(hidden));
    GGML_ASSERT(hidden->ne[0] == stage.rows->ne[0] && hidden->ne[1] == 1);
    auto dst = mtp_row_view(stage.rows, 0, 1);
    // The persistent row survives the next scheduler reset; both copies use the helper stream.
    ggml_backend_tensor_copy_async(backend, backend, hidden, &dst);
    stage.valid = true;
}

void llama_context::mtp_device_feedback_set_src_row(int32_t src_row) {
    mtp_feedback.next_src_row = src_row;
}

void llama_context::mtp_device_feedback_input(llm_graph_input_embd_h & input, const llama_ubatch & ubatch) {
    auto & stage = mtp_feedback;
    auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), input.h);
    GGML_ASSERT(stage.active && backend == stage.backend);
    GGML_ASSERT(input.h->type == GGML_TYPE_F32 && input.h->ne[0] == stage.rows->ne[0] && input.h->ne[1] == 1);
    if (stage.use_previous) {
        auto src = mtp_row_view(stage.rows, 0, 1);
        ggml_backend_tensor_copy_async(backend, backend, &src, input.h);
        return;
    }
    if (stage.src_row >= 0 && cparams.ctx_state_src != nullptr && cparams.ctx_state_src->get_h_nextn_dev() != nullptr) {
        ggml_tensor * src_all = cparams.ctx_state_src->get_h_nextn_dev();
        GGML_ASSERT(!input.h_rows && ubatch.n_tokens == 1 &&
                src_all->type == GGML_TYPE_F32 && src_all->ne[0] == input.h->ne[0] &&
                stage.src_row < src_all->ne[1]);
        auto src = mtp_row_view(src_all, stage.src_row, 1);
        ggml_backend_tensor_copy_async(backend, backend, &src, input.h);
        return;
    }
    // Step 0 of a round: input.h lives in the shared GPU compute buffer (mtp_prefill_place).
    // Upload in stream order on the helper stream so it never races with an in-flight catch-up
    // graph on the same compute buffer (ggml_backend_tensor_set uses cudaStreamPerThread).
    GGML_ASSERT(!input.h_rows && ubatch.n_tokens == 1 && ubatch.embd_state != nullptr);
    const float * src_host = ubatch.embd_state;
    const size_t nbytes = (size_t) input.h->ne[0] * ggml_element_size(input.h);
    if (!stage.upload_small || !stage.upload_small(backend, src_host, input.h, nbytes)) {
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(input.h, src_host, 0, nbytes);
    }
}

int llama_context::mtp_device_feedback_decode(llama_batch batch, bool use_previous) {
    auto & stage = mtp_feedback;
    const int32_t req_src_row = (!use_previous) ? stage.next_src_row : -1;
    stage.next_src_row = -1;
    if (!stage.rows || stage.active || mtp_hidden_source || cparams.mtp_chain || cparams.embeddings ||
            !cparams.embeddings_nextn || !cparams.embeddings_nextn_masked ||
            batch.n_tokens != 1 || !batch.token || (!batch.embd && req_src_row < 0) || !batch.pos || !batch.logits || !batch.logits[0] ||
            !batch.n_seq_id || batch.n_seq_id[0] != 1 || !batch.seq_id || !batch.seq_id[0] || batch.seq_id[0][0] != 0 ||
            (use_previous && (!stage.valid || batch.pos[0] <= 0 || stage.pos != batch.pos[0] - 1))) {
        return -4;
    }
    if (req_src_row >= 0) {
        if (!cparams.ctx_state_src || !cparams.ctx_state_src->get_h_nextn_dev() ||
                cparams.ctx_state_src->get_h_nextn_dev_dev() != ggml_backend_get_device(stage.backend) ||
                req_src_row >= cparams.ctx_state_src->get_h_nextn_dev()->ne[1]) {
            return -4;
        }
    }
    stage.active = true;
    stage.use_previous = use_previous;
    stage.capture_only = false;
    stage.src_row = req_src_row;
    stage.valid = false;
    int result;
    try {
        result = decode(batch);
    } catch (...) {
        stage.active = false;
        stage.use_previous = false;
        stage.capture_only = false;
        stage.src_row = -1;
        stage.valid = false;
        throw;
    }
    stage.active = false;
    stage.use_previous = false;
    stage.capture_only = false;
    stage.src_row = -1;
    stage.valid = stage.valid && result == 0;
    stage.pos = batch.pos[0];
    return result;
}

int llama_context::mtp_device_feedback_decode_ext(const llama_batch_ext & batch) {
    auto & stage = mtp_feedback;
    stage.next_src_row = -1;
    const size_t n_tok = batch.tokens.size();
    const size_t max_tok = std::min<size_t>(16, (size_t) cparams.n_ubatch);
    if (!stage.rows || stage.active || mtp_hidden_source || cparams.mtp_chain || cparams.embeddings ||
            !cparams.embeddings_nextn || !cparams.embeddings_nextn_masked ||
            n_tok < 1 || n_tok > max_tok ||
            !cparams.ctx_state_src || !cparams.ctx_state_src->get_h_nextn_dev() ||
            cparams.ctx_state_src->get_h_nextn_dev_dev() != ggml_backend_get_device(stage.backend) ||
            (mtp_pipe.enabled && mtp_pipe.pending)) {
        return -4;
    }
    const int64_t src_rows = cparams.ctx_state_src->get_h_nextn_dev()->ne[1];
    for (size_t i = 0; i < n_tok; ++i) {
        const auto & t = batch.tokens[i];
        const bool want_out = (i + 1 == n_tok);
        if (t.id == LLAMA_TOKEN_NULL || t.has_embd || t.has_state || t.embd_row >= 0 ||
                t.state_row < 0 || t.state_row >= src_rows ||
                t.output != want_out || t.seq_ids.size() != 1 || t.seq_ids.count(0) == 0) {
            return -4;
        }
    }
    if (mtp_pipe.enabled && !mtp_pipe.failed) {
        const uint32_t s = ++mtp_pipe.seq;
        if (mtp_pipe.need_slot_sync[s & 1]) {
            ggml_backend_event_synchronize(mtp_pipe.ev[s & 1].get());
            mtp_pipe.need_slot_sync[s & 1] = false;
        }
        mtp_pipe.status[s & 1] = 0;
    }
    stage.active = true;
    stage.use_previous = false;
    stage.capture_only = true;
    stage.src_row = -1;
    stage.valid = false;
    int result;
    try {
        result = decode(batch);
    } catch (...) {
        stage.active = false;
        stage.use_previous = false;
        stage.capture_only = false;
        stage.valid = false;
        if (mtp_pipe.enabled && !mtp_pipe.failed) {
            ggml_backend_event_record(mtp_pipe.ev[mtp_pipe.seq & 1].get(), mtp_pipe.backend);
        }
        throw;
    }
    stage.active = false;
    stage.use_previous = false;
    stage.capture_only = false;
    stage.valid = stage.valid && result == 0;
    stage.pos = batch.tokens[n_tok - 1].pos[0];
    if (mtp_pipe.enabled && !mtp_pipe.failed) {
        ggml_backend_event_record(mtp_pipe.ev[mtp_pipe.seq & 1].get(), mtp_pipe.backend);
    }
    return result;
}

bool llama_mtp_device_feedback_init(llama_context * draft) {
    return draft && draft->mtp_device_feedback_init();
}

int llama_mtp_device_feedback_decode(llama_context * draft, llama_batch batch, bool use_previous) {
    return draft ? draft->mtp_device_feedback_decode(batch, use_previous) : -4;
}

int llama_mtp_device_feedback_decode_ext(llama_context * draft, const llama_batch_ext * batch) {
    return (draft && batch) ? draft->mtp_device_feedback_decode_ext(*batch) : -4;
}

void llama_mtp_device_feedback_set_src_row(llama_context * draft, int32_t src_row) {
    if (draft) {
        draft->mtp_device_feedback_set_src_row(src_row);
    }
}

// fork (Q4ARCH-G4): LLAMA_MTP_PROMPT_INGRAPH=1: run the Qwen4exp MTP K/V prompt pass inside the target ubatch graph
bool llama_context::mtp_ingraph_can_use(const llama_context & draft) const {
    const int il_mtp = (int) model.hparams.n_layer();
    if (&model != &draft.model || model.arch != LLM_ARCH_QWEN4EXP || model.hparams.n_layer_nextn != 1 ||
            model.hparams.n_embd_nextn() == 0 || model.no_alloc() || model.n_devices() > 1 ||
            model.split_mode() == LLAMA_SPLIT_MODE_TENSOR || draft.draft_one_card_dev != nullptr ||
            model.n_layer_loop_slots != 0 || il_mtp >= (int) model.layers.size() ||
            !model.layers[il_mtp].nextn.eh_proj || !model.layers[il_mtp].nextn.enorm || !model.layers[il_mtp].nextn.hnorm ||
            model.dev_layer(il_mtp) != model.dev_output() ||
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || draft.cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP ||
            cparams.training || cparams.embeddings || cparams.pipeline_parallel ||
            cparams.pooling_type != LLAMA_POOLING_TYPE_NONE ||
            draft.cparams.training || draft.cparams.embeddings || draft.cparams.ctx_other == this ||
            cparams.offload_kqv != draft.cparams.offload_kqv ||
            (loras && !loras->empty()) || (draft.loras && !draft.loras->empty()) ||
            cparams.rope_freq_base != draft.cparams.rope_freq_base || cparams.rope_freq_scale != draft.cparams.rope_freq_scale ||
            cparams.yarn_ext_factor != draft.cparams.yarn_ext_factor || cparams.yarn_attn_factor != draft.cparams.yarn_attn_factor ||
            cparams.yarn_beta_fast != draft.cparams.yarn_beta_fast || cparams.yarn_beta_slow != draft.cparams.yarn_beta_slow ||
            cparams.n_ctx_orig_yarn != draft.cparams.n_ctx_orig_yarn) {
        return false;
    }
    ggml_backend_dev_props props = {};
    ggml_backend_dev_get_props(model.dev_output(), &props);
    const char * kv_only_env = getenv("LLAMA_MTP_UPDATE_KV_ONLY");
    if (props.type == GGML_BACKEND_DEVICE_TYPE_CPU || (kv_only_env && strcmp(kv_only_env, "0") == 0)) {
        return false;
    }
    const auto * mem_dft = dynamic_cast<const llama_memory_hybrid_idx *>(draft.memory.get());
    if (!mem_dft || !mem_dft->get_mem_attn() || mem_dft->get_mem_attn()->get_n_stream() != 1 ||
            (mem_dft->get_mem_idx() && mem_dft->get_mem_idx()->get_n_stream() != 1)) {
        return false;
    }
    const auto * kv_dft = mem_dft->get_mem_attn();
    // fork (Q4ARCH-G4): exclude windowed draft rings from in-graph prompt skip/keep
    // (MODE_SKIP skips sink positions [0, n_swa_sink), and ring evictions cannot be rolled back via seq_rm)
    if (draft.cparams.draft_attn_window > 0 || kv_dft->get_n_swa() > 0) {
        return false;
    }
    if (kv_dft->is_sj_kvarn()) {
        if (cparams.n_ubatch > draft.cparams.n_ubatch) {
            return false;
        }
        const uint32_t dft_grid = kv_dft->get_sj_kvarn_split_grid();
        if (dft_grid > 0) {
            const auto * kv_tgt = llama_sj_kvarn_cache(memory.get());
            if (!kv_tgt || kv_tgt->get_sj_kvarn_split_grid() != dft_grid) { return false; }
        }
    }
    return true;
}

bool llama_context::mtp_ingraph_begin(llama_context & draft, llama_seq_id seq_id, llama_pos pos0, int64_t keep_from,
        const float * carry_host, const llama_pos * ckpt_spots, int32_t n_ckpt_spots) {
    if (mtp_ingraph.active || !mtp_ingraph_can_use(draft) || seq_id < 0 || pos0 < 0 || (pos0 > 0 && !carry_host)) {
        return false;
    }
    auto & ig = mtp_ingraph;
    if (!ig.carry) {
        ggml_backend_t backend = backend_from_dev(model.dev_output());
        if (!backend) { return false; }
        ig.ctx.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        if (!ig.ctx) { return false; }
        ig.carry = ggml_new_tensor_2d(ig.ctx.get(), GGML_TYPE_F32, model.hparams.n_embd_nextn(), 1);
        ggml_set_name(ig.carry, "mtp_ingraph_carry");
        ig.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ig.ctx.get(), ggml_backend_get_default_buffer_type(backend)));
        if (!ig.buf) { ig.carry = nullptr; ig.ctx.reset(); return false; }
        ig.backend = backend;
        LLAMA_LOG_INFO("%s: [MTP-INGRAPH] persistent device carry = %.3f MiB\n", __func__,
                ggml_backend_buffer_get_size(ig.buf.get()) / 1048576.0);
    }
    // fork (Q4ARCH-G4): always initialize device carry from 0 or authoritative host carry_host (32 KiB) to avoid cross-call staleness
    ggml_backend_sched_synchronize(sched.get());
    if (pos0 == 0) {
        ggml_backend_buffer_clear(ig.buf.get(), 0);
    } else {
        ggml_backend_tensor_set(ig.carry, carry_host, 0, ggml_nbytes(ig.carry));
    }
    ig.active = true;
    ig.ctx_dft = &draft;
    ig.seq_id = seq_id;
    ig.keep_from = keep_from;
    ig.cur_mode = llm_mtp_ingraph_params::MODE_OFF;
    ig.cur_crop_carry_only = false;
    ig.cur_mctx_dft.reset();
    ig.wrote_dft = false;
    ig.dft_synced = false;
    ig.n_skipped = 0;
    ig.n_kept = 0;
    ig.ckpt_spots.assign(ckpt_spots && n_ckpt_spots > 0 ? ckpt_spots : nullptr,
                         ckpt_spots && n_ckpt_spots > 0 ? ckpt_spots + n_ckpt_spots : nullptr);
    ig.ckpt_carries.assign(ig.ckpt_spots.size(), {});
    ig.ckpt_have.assign(ig.ckpt_spots.size(), false);
    return true;
}

bool llama_context::mtp_ingraph_ubatch_prepare(const llama_ubatch & ubatch, int32_t n_out, bool & applied, llama_pos & pos0) {
    auto & ig = mtp_ingraph;
    GGML_ASSERT(ubatch.n_tokens > 0 && ubatch.n_seqs_unq == 1 && ubatch.seq_id_unq[0] == ig.seq_id && ubatch.token != nullptr);
    auto * dft = ig.ctx_dft;
    auto * mem_dft = static_cast<llama_memory_hybrid_idx *>(dft->get_memory());
    auto * kv_dft  = mem_dft->get_mem_attn();
    pos0 = ubatch.pos[0];
    const llama_pos p1 = ubatch.pos[ubatch.n_tokens - 1];
    if (kv_dft->seq_pos_max(ig.seq_id) < 0 && (int64_t) p1 < ig.keep_from) {
        ig.cur_mode = llm_mtp_ingraph_params::MODE_SKIP;
        ig.cur_crop_carry_only = (n_out == 0) || (n_out == 1 && ubatch.output && ubatch.output[ubatch.n_tokens - 1] != 0);
        ig.cur_mctx_dft.reset();
        return true;
    }
    if (!ig.dft_synced) {
        dft->synchronize();
        ig.dft_synced = true;
    }
    dft->memory_update(false);
    if (dft->ubloan_sj) { dft->ubloan_fit(ubatch.n_tokens, "ubatch"); }
    bool dft_opt = false;
    while (true) {
        ig.cur_mctx_dft = mem_dft->init_single_ubatch(ubatch);
        if (ig.cur_mctx_dft && ig.cur_mctx_dft->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) { break; }
        if (!dft_opt) { dft_opt = true; if (dft->memory_update(true)) { continue; } }
        if (dft->ubloan_sj && dft->ubloan_cur < dft->ubloan_top && dft->ubloan_full("memory slot")) { continue; }
        LLAMA_LOG_ERROR("%s: [MTP-INGRAPH] failed to prepare draft memory for %u tokens (pos %d)\n", __func__, ubatch.n_tokens, (int) pos0);
        return false;
    }
    if (!ig.cur_mctx_dft->apply()) {
        LLAMA_LOG_ERROR("%s: [MTP-INGRAPH] failed to apply draft memory for %u tokens (pos %d)\n", __func__, ubatch.n_tokens, (int) pos0);
        return false;
    }
    applied = true;
    ig.wrote_dft = true;
    if (kv_dft->is_sj_kvarn() && kv_dft->has_sj_kvarn_maintenance()) {
        // Seal prior completed draft rows on ctx_dft's backend before ctx_tgt overwrites staging slots
        ggml_backend_sched_synchronize(sched.get());
        if (!dft->maintain_sj_kvarn()) {
            LLAMA_LOG_ERROR("%s: [MTP-INGRAPH] draft SJ-KVaRN maintenance failed (pos %d)\n", __func__, (int) pos0);
            return false;
        }
        dft->synchronize();
    }
    ig.cur_mode = llm_mtp_ingraph_params::MODE_KEEP;
    ig.cur_crop_carry_only = false;
    return true;
}

void llama_context::mtp_ingraph_ubatch_commit(const llama_ubatch & ubatch) {
    auto & ig = mtp_ingraph;
    if (ig.cur_mctx_dft) {
        ig.cur_mctx_dft->next();
        ig.cur_mctx_dft.reset();
        ig.n_kept += (int32_t) ubatch.n_tokens;
    } else {
        ig.n_skipped += (int32_t) ubatch.n_tokens;
    }
    if (!ig.ckpt_spots.empty() && ig.carry && ig.backend) {
        const llama_pos p_end = ubatch.pos[ubatch.n_tokens - 1] + 1;
        const size_t n_nextn = (size_t) model.hparams.n_embd_nextn();
        for (size_t k = 0; k < ig.ckpt_spots.size(); ++k) {
            if (ig.ckpt_spots[k] == p_end) {
                ig.ckpt_carries[k].resize(n_nextn);
                ggml_backend_tensor_get_async(ig.backend, ig.carry, ig.ckpt_carries[k].data(), 0, n_nextn * sizeof(float));
                ig.ckpt_have[k] = true;
            }
        }
    }
    ig.cur_mode = llm_mtp_ingraph_params::MODE_OFF;
    ig.cur_crop_carry_only = false;
}

void llama_context::mtp_ingraph_ubatch_rollback(bool applied, llama_pos pos0) {
    auto & ig = mtp_ingraph;
    if (!ig.active) { return; }
    if (applied && ig.wrote_dft && ig.ctx_dft) {
        ggml_backend_sched_synchronize(sched.get());
        auto * dmem = ig.ctx_dft->get_memory();
        if (dmem && !dmem->seq_rm(ig.seq_id, pos0, -1)) {
            dmem->seq_rm(ig.seq_id, -1, -1);
        }
    }
    ig.cur_mode = llm_mtp_ingraph_params::MODE_OFF;
    ig.cur_crop_carry_only = false;
    ig.cur_mctx_dft.reset();
}

void llama_context::mtp_ingraph_end(bool ok, float * carry_out, int32_t * n_skipped_out, int32_t * n_kept_out) {
    auto & ig = mtp_ingraph;
    if (!ig.active) { return; }
    if (n_skipped_out) { *n_skipped_out = ig.n_skipped; }
    if (n_kept_out)    { *n_kept_out    = ig.n_kept; }
    if (ok) {
        if (carry_out && ig.carry && ig.backend) {
            ggml_backend_sched_synchronize(sched.get());
            ggml_backend_tensor_get(ig.carry, carry_out, 0, ggml_nbytes(ig.carry));
        } else if (ig.wrote_dft || !ig.ckpt_spots.empty()) {
            ggml_backend_sched_synchronize(sched.get());
        }
    }
    ig.active = false;
    ig.ctx_dft = nullptr;
    ig.cur_mode = llm_mtp_ingraph_params::MODE_OFF;
    ig.cur_crop_carry_only = false;
    ig.cur_mctx_dft.reset();
    ig.wrote_dft = false;
    ig.dft_synced = false;
}

bool llama_context::mtp_ingraph_ckpt_carry(int32_t idx, float * carry_out) const {
    const auto & ig = mtp_ingraph;
    const size_t n = (size_t) model.hparams.n_embd_nextn();
    if (!carry_out || idx < 0 || (size_t) idx >= ig.ckpt_have.size() || !ig.ckpt_have[(size_t) idx] ||
            ig.ckpt_carries[(size_t) idx].size() != n) {
        return false;
    }
    std::memcpy(carry_out, ig.ckpt_carries[(size_t) idx].data(), n * sizeof(float));
    return true;
}

bool llama_mtp_ingraph_can_use(llama_context * target, llama_context * draft) { return target && draft && target->mtp_ingraph_can_use(*draft); }
bool llama_mtp_ingraph_begin(llama_context * target, llama_context * draft, llama_seq_id seq_id, llama_pos pos0, int64_t keep_from,
        const float * carry_host, const llama_pos * ckpt_spots, int32_t n_ckpt_spots) {
    return target && draft && target->mtp_ingraph_begin(*draft, seq_id, pos0, keep_from, carry_host, ckpt_spots, n_ckpt_spots);
}
void llama_mtp_ingraph_end(llama_context * target, bool ok, float * carry_out, int32_t * n_skipped_out, int32_t * n_kept_out) {
    if (target) { target->mtp_ingraph_end(ok, carry_out, n_skipped_out, n_kept_out); }
}
bool llama_mtp_ingraph_ckpt_carry(llama_context * target, int32_t idx, float * carry_out) {
    return target && target->mtp_ingraph_ckpt_carry(idx, carry_out);
}

// [RTPORT] LLAMA_MTP_PIPELINE=1. Our steps keep the host p/q draw, so each step still needs
// the host's token; what can move off the critical path is the rest of the step's host work (batch, memory slot,
// graph reuse, input staging, launch). A step is queued with its token row read on the card from pinned memory
// (ggml_backend_cuda_mtp_row_wait) and the host publishes the row once it has sampled. Same f32 row as the host
// get_rows, same graph otherwise: the outputs are bit-identical.
bool llama_context::mtp_pipe_init() {
    auto & pp = mtp_pipe;
    if (pp.enabled) {
        return true;
    }
    const char * value = getenv("LLAMA_MTP_PIPELINE");
    const bool enabled = (value && strcmp(value, "1") == 0) ||
                         (llama_q4s_pipestop_enabled() && (!value || strcmp(value, "0") != 0));
    // the step's small host inputs must reach the card in stream order (POSTFIX c1): a plain input copy waits for
    // the stream, which here holds a kernel waiting for the host. The upload kernel is on by default in
    // ggml-backend (unset = on), so only an explicit GGML_SCHED_UPLOAD_KERNEL=0 blocks the pipeline.
    const char * upload = getenv("GGML_SCHED_UPLOAD_KERNEL");
    const ggml_tensor * tok_embd_w = (model.hparams.n_layer() < model.layers.size() && model.layers[model.hparams.n_layer()].nextn.embed_tokens)
        ? model.layers[model.hparams.n_layer()].nextn.embed_tokens
        : model.tok_embd;
    if (!enabled || (upload && atoi(upload) == 0) || !mtp_feedback.rows || !mtp_feedback.backend || !tok_embd_w ||
            !tok_embd_w->buffer || !ggml_backend_buffer_is_host(tok_embd_w->buffer) || !tok_embd_w->data ||
            (tok_embd_w->type != GGML_TYPE_F32 && !ggml_get_type_traits(tok_embd_w->type)->to_float)) {
        if (enabled && tok_embd_w && tok_embd_w->buffer && !ggml_backend_buffer_is_host(tok_embd_w->buffer)) {
            LLAMA_LOG_WARN("%s: pipelined MTP disabled: embedding table '%s' is not on host\n", __func__, tok_embd_w->name);
        }
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(mtp_feedback.backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    pp.row_wait = reg ? (decltype(pp.row_wait)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mtp_row_wait") : nullptr;
    ggml_backend_buffer_type_t buft = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
    if (!pp.row_wait || !buft) {
        return false;
    }
    pp.tok_embd_w = tok_embd_w;
    pp.n_embd = tok_embd_w->ne[0];
    const size_t bytes = 256 + 2 * (size_t) pp.n_embd * sizeof(float);
    pp.host.reset(ggml_backend_buft_alloc_buffer(buft, bytes));
    for (auto & ev : pp.ev) {
        ev.reset(ggml_backend_event_new(dev));
    }
    if (!pp.host || !pp.ev[0] || !pp.ev[1]) {
        pp.host.reset();
        return false;
    }
    auto * base = (uint8_t *) ggml_backend_buffer_get_base(pp.host.get());
    memset(base, 0, bytes);
    pp.flag   = (uint32_t *) base;
    pp.status = (uint32_t *) (base + 64);
    pp.rows   = (float *) (base + 256);
    pp.backend = mtp_feedback.backend;
    pp.enabled = true;
    LLAMA_LOG_INFO("%s: pipelined MTP guess steps on (LLAMA_MTP_PIPELINE=1)\n", __func__);
    return true;
}

void llama_context::mtp_pipe_publish(uint32_t seq, llama_token token) {
    auto & pp = mtp_pipe;
    const ggml_tensor * t = pp.tok_embd_w ? pp.tok_embd_w : model.tok_embd;
    if (token < 0 || token >= t->ne[1]) {
        token = 0;
    }
    float * dst = pp.rows + (size_t) (seq & 1) * pp.n_embd;
    const char * row = (const char *) t->data + (size_t) token * t->nb[1];
    if (t->type == GGML_TYPE_F32) {
        memcpy(dst, row, pp.n_embd * sizeof(float));
    } else {
        ggml_get_type_traits(t->type)->to_float(row, dst, pp.n_embd);
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    reinterpret_cast<std::atomic<uint32_t> *>(pp.flag + (seq & 1))->store(seq, std::memory_order_release);
}

void llama_context::mtp_pipe_input(llm_graph_input_embd_h & input) {
    auto & pp = mtp_pipe;
    GGML_ASSERT(pp.active && input.tok_row);
    auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), input.tok_row);
    GGML_ASSERT(backend == pp.backend && input.tok_row->ne[0] == pp.n_embd);
    const uint32_t s = pp.seq;
    // 200 ms: far above any host sampling time; reached only if the host waits on this stream behind the kernel
    if (!pp.row_wait(backend, input.tok_row, pp.flag + (s & 1), s, pp.rows + (size_t) (s & 1) * pp.n_embd,
                pp.status + (s & 1), 200ull * 1000 * 1000)) {
        throw std::runtime_error("MTP pipeline: row wait launch failed");
    }
}

int llama_context::mtp_pipe_decode(llama_batch batch, bool use_previous, bool defer) {
    auto & pp = mtp_pipe;
    if (!pp.enabled || pp.failed || pp.pending || batch.n_tokens != 1 || !batch.token ||
            !batch.embd || !batch.pos || !batch.logits || !batch.logits[0] ||
            !batch.n_seq_id || batch.n_seq_id[0] != 1 || !batch.seq_id || !batch.seq_id[0] || batch.seq_id[0][0] != 0 ||
            (use_previous && (!mtp_feedback.valid || batch.pos[0] <= 0 || mtp_feedback.pos != batch.pos[0] - 1))) {
        return -4;
    }
    const uint32_t s = ++pp.seq;
    if (pp.need_slot_sync[s & 1]) {
        ggml_backend_event_synchronize(pp.ev[s & 1].get());
        pp.need_slot_sync[s & 1] = false;
    }
    pp.status[s & 1] = 0;
    if (!defer) {
        mtp_pipe_publish(s, batch.token[0]);
    }
    pp.active = true;
    int result;
    try {
        result = mtp_device_feedback_decode(batch, use_previous);
    } catch (...) {
        pp.active = false;
        mtp_pipe_publish(s, batch.token[0]);  // never leave a waiting kernel on the stream
        pp.failed = true;
        throw;
    }
    pp.active = false;
    if (result != 0) {
        mtp_pipe_publish(s, batch.token[0]);
        ggml_backend_event_record(pp.ev[s & 1].get(), pp.backend);
        return result;
    }
    ggml_backend_event_record(pp.ev[s & 1].get(), pp.backend);
    pp.pending = defer;
    pp.n_steps++;
    pp.n_deferred += defer ? 1 : 0;
    return 0;
}

bool llama_context::mtp_pipe_supply(llama_token token) {
    auto & pp = mtp_pipe;
    if (!pp.pending) {
        return false;
    }
    mtp_pipe_publish(pp.seq, token);
    pp.pending = false;
    return true;
}

void llama_context::mtp_pipe_cancel() {
    auto & pp = mtp_pipe;
    if (pp.pending) {
        mtp_pipe_publish(pp.seq, 0);
        pp.need_slot_sync[pp.seq & 1] = true;
        pp.pending = false;
        pp.n_cancel++;
        mtp_feedback.valid = false;
    }
}

bool llama_context::mtp_pipe_stats(uint64_t * n_steps, uint64_t * n_deferred, uint64_t * n_cancel) const {
    if (n_steps)    { *n_steps    = mtp_pipe.n_steps; }
    if (n_deferred) { *n_deferred = mtp_pipe.n_deferred; }
    if (n_cancel)   { *n_cancel   = mtp_pipe.n_cancel; }
    return mtp_pipe.enabled && !mtp_pipe.failed;
}

bool llama_context::mtp_pipe_step_ok() {
    auto & pp = mtp_pipe;
    const uint32_t s = pp.pending ? pp.seq - 1 : pp.seq;
    if (s == 0 || pp.failed) {
        return true;    // after a failure the steps run unpipelined
    }
    ggml_backend_event_synchronize(pp.ev[s & 1].get());
    if (pp.status[s & 1] == s) {
        LLAMA_LOG_WARN("%s: MTP pipeline step %u timed out waiting for its token; pipeline off for this context\n", __func__, s);
        pp.failed = true;
        return false;
    }
    return true;
}

bool llama_mtp_pipe_init(llama_context * draft) {
    return draft && draft->mtp_pipe_init();
}

int llama_mtp_pipe_decode(llama_context * draft, llama_batch batch, bool use_previous, bool defer) {
    return draft ? draft->mtp_pipe_decode(batch, use_previous, defer) : -4;
}

bool llama_mtp_pipe_supply(llama_context * draft, llama_token token) {
    return draft && draft->mtp_pipe_supply(token);
}

void llama_mtp_pipe_cancel(llama_context * draft) {
    if (draft) {
        draft->mtp_pipe_cancel();
    }
}

bool llama_mtp_pipe_step_ok(llama_context * draft) {
    return !draft || draft->mtp_pipe_step_ok();
}

bool llama_mtp_pipe_stats(llama_context * draft, uint64_t * n_steps, uint64_t * n_deferred, uint64_t * n_cancel) {
    if (!draft) {
        return false;
    }
    return draft->mtp_pipe_stats(n_steps, n_deferred, n_cancel);
}

void llama_context::set_dspark_walk(int32_t n) {
    cparams.dspark_walk = n > 0 ? n : 0;
}

void llama_context::set_dspark_ids_out(bool on) {
    cparams.dspark_ids_out = on;
}

void llama_context::set_dspark_sample(int32_t k, float temp, const float * noise, size_t n) {
    constexpr size_t cap = 64*16*64; // K <= 64, walk <= 16, blocks <= 64
    if (dspark_noise.size() != cap) {
        dspark_noise.assign(cap, 0.0f);
    }
    if (k <= 0 || noise == nullptr || n == 0 || n > cap || k > 64) {
        cparams.dspark_sample_k = 0;
        cparams.dspark_noise    = nullptr;
        return;
    }
    std::copy(noise, noise + n, dspark_noise.begin());
    cparams.dspark_sample_k = k;
    cparams.dspark_sample_t = temp;
    cparams.dspark_noise    = dspark_noise.data();
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_mtp_chain(bool value) {
    cparams.mtp_chain = value;
    // [V08-M] port of 82e8d4386 (merge lever): off unless LLAMA_MTP_CHAIN_MERGE is exactly "1"; read on every arm so a
    // scalar (non-chain) decode always clears it
    const char * merge = std::getenv("LLAMA_MTP_CHAIN_MERGE");
    cparams.mtp_chain_merge = value && merge && std::strcmp(merge, "1") == 0;
    if (value && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_QWEN4EXP) {
        mtp_chain_qwen4exp_reserve = true;
        const uint32_t reserve_tokens = sched_reserve_tokens ? std::min(cparams.n_ubatch, sched_reserve_tokens) : cparams.n_ubatch;
        const size_t metadata_capacity = graph_max_nodes(std::min(cparams.n_ctx, reserve_tokens));
        if (!gf_res_reserve || (size_t) gf_res_reserve->get_max_nodes() < metadata_capacity ||
                sched_node_capacity < graph_max_nodes(cparams.n_ubatch)) {
            sched_need_reserve = true;
        }
    }
}

void llama_context::set_mtp_chain_sampling(int32_t top_k, float temp, float top_p, float min_p, const float * u, int32_t n_u) {
    if (top_k <= 0) {
        cparams.mtp_chain_top_k = 0;
        return;
    }
    GGML_ASSERT(top_k <= LLAMA_MTP_CHAIN_TOP_K_MAX && temp > 0.0f && n_u >= 0 && (u != nullptr || n_u == 0));
    cparams.mtp_chain_top_k = top_k;
    mtp_chain_samp.resize(LLAMA_MTP_CHAIN_SAMP_N + (size_t) n_u);
    llama_mtp_chain_samp_pack(temp, top_p, min_p, mtp_chain_samp.data());
    std::copy(u, u + n_u, mtp_chain_samp.begin() + LLAMA_MTP_CHAIN_SAMP_N);
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

// fork SAMPKEEP: a backend sampler adds nodes to the graph, so a change used to force a full scheduler reserve
// (~62 ms on Inkling 2 Mini at 24 GB). The server sets a new sampler on every request (reset to none, then the new
// chain), with the same composition as before, so every follow-up turn paid that reserve. A change now only marks
// the set; the reserve runs when the composition differs from the one the last reserve measured. Any shape
// difference the signature misses (a larger top-k) is caught by the allocator's own re-plan, as for any graph.
// Opt-in (port, default off): LLAMA_SAMPLER_RESERVE_KEEP=1; unset or 0 = a reserve on every change (the base behaviour).
void llama_context::sampler_changed() {
    static const bool keep = [] { const char * e = getenv("LLAMA_SAMPLER_RESERVE_KEEP"); return e && e[0] && atoi(e) != 0; }();
    if (keep) {
        sampler_set_dirty = true;
        // the allocated graph holds the old chain's nodes and inputs; a new chain can reuse the old one's address, so the
        // pointer compare in can_reuse alone is not enough. Dropping the graph costs no reserve (the next build re-plans).
        gf_res_prev_active = nullptr;
    } else {
        sched_need_reserve = true;
    }
}

std::string llama_context::sampler_signature() const {
    std::string sig = std::to_string(cparams.n_outputs_max_per_seq);
    for (const auto & [seq_id, smpl] : sampling.samplers) {
        sig += '|';
        sig += std::to_string(seq_id);
        sig += ':';
        sig += smpl ? llama_sampler_name(smpl) : "-";
        const int32_t n = smpl ? llama_sampler_chain_n(smpl) : 0;
        for (int32_t i = 0; i < n; ++i) {
            sig += ',';
            sig += llama_sampler_name(llama_sampler_chain_get(smpl, i));
        }
    }
    return sig;
}

void llama_context::sampler_reserve_check() {
    if (!sampler_set_dirty) {
        return;
    }
    sampler_set_dirty = false;
    // a fixed phase arena cannot grow, so a same-name chain with larger nodes (top-k, penalties) must be measured
    if (kv_stream_phase_arena.configured || sampler_signature() != sampler_sig_reserved) {
        sched_need_reserve = true;
    }
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && (d1 || (model.arch == LLM_ARCH_INKLING2_LOOP && llama_loopcd_logits_cfg().active))) {
        // [LOOPCD] LoopCD-Logits adjusts logits on the CPU, so backend sampling is refused the same way
        // [D1] backend sampling (-bs, GPU greedy/sampled verify, top-K verify) would sample coarse logits on the card
        static std::atomic<int> warned{-1};
        if (llama_log_once(warned)) {
            LLAMA_LOG_WARN("d1/loopcd: backend sampling refused (-bs, LLAMA_MTP_GPU_VERIFY, LLAMA_MTP_TOPK_VERIFY would sample the "
                    "coarse card head), using CPU sampling\n");
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sampler_changed();
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && !backend_tsplit_sampler && draft_one_card_dev == nullptr) {
        static std::atomic<int> warned{-1};
        if (llama_log_once(warned)) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sampler_changed();
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler && sampler->iface->backend_init && sampler->iface->backend_apply && llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        // [TSPLITBS] the sampler state lives on the card its nodes run on; [TSPMAX] a one-card drafter samples on its card
        auto * buft = backend_tsplit_sampler ? ggml_backend_get_default_buffer_type(backend_tsplit_sampler)
                                             : ggml_backend_dev_buffer_type(draft_one_card_dev ? draft_one_card_dev : model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        if (backend_tsplit_sampler) {
            static std::atomic<int> told{-1}; // [TSPLITBS] proof the chain really attached (gate ENGAGED line)
            if (llama_log_once(told)) {
                LLAMA_LOG_WARN("%s: [TSPLITBS] sampler chain attached on %s (seq_id = %d)\n", __func__,
                        ggml_backend_name(backend_tsplit_sampler), seq_id);
            }
        }

        sampling.samplers[seq_id] = sampler;

        sampler_changed();

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__,
                       llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sampler_changed();
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sampler_changed();

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i++) {
        if (scales[i] != 0.0f) {
            loras->insert({ adapters[i], scales[i] });
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(const float * data, size_t len, int32_t n_embd, int32_t il_start, int32_t il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

// LLAMA_PP_LAYERS=3: host time of the process_ubatch phases outside set_inputs/graph_compute (memory seal, scheduler
// reset, graph build, graph alloc; "pre" = KV stream adapt, MTP scratch and graph params in between), summed per B1
// layer and printed after the layer's "[PP] ... end=" line
static int64_t pp_phase_us[5] = {};
static bool pp_phase_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_PP_LAYERS"); return e && atoi(e) >= 3; }();
    return on;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch &     ubatch_in,
                                                 llm_graph_type           gtype,
                                                 llama_memory_context_i * mctx,
                                                 ggml_status &            ret) {
    LLAMA_HOSTPROF_SCOPE(model.arch == LLM_ARCH_DFLASH ? "dft.ubatch" : "tgt.ubatch");
    auto * bookkeep_perf = llama_bookkeep_context_bucket(cparams.ctx_type);
    llama_bookkeep_stage_timer bookkeep_stage(bookkeep_perf ? &bookkeep_perf->memory_init_layout_host_us : nullptr);
    // TREELITE-b: the ubatch that ends in the armed leaf row is run from a tagged copy (the memory context keeps its
    // own, untagged ubatch: the leaf is stored like any other row). Not armed (always, unless llama_spec_leaf_set
    // was called): the reference below is the caller's ubatch
    llama_ubatch ubatch_leaf;
    if (spec_leaf_skip > 0 && !b1_cur.active && mctx != nullptr && ubatch_in.n_seqs == 1 && ubatch_in.n_pos == 1 &&
            ubatch_in.token != nullptr && !ubatch_in.is_mixed() &&
            llama_spec_leaf_layout::valid((int32_t) ubatch_in.n_tokens, spec_leaf_skip) &&
            ubatch_in.pos[ubatch_in.n_tokens - 1] == spec_leaf_pos) {
        ubatch_leaf = ubatch_in;
        ubatch_leaf.leaf_skip = spec_leaf_skip;
        spec_leaf_hits++;
    }
    const llama_ubatch & ubatch = ubatch_leaf.leaf_skip > 0 ? ubatch_leaf : ubatch_in;
    // [MU-GROUPS] GGML_CUDA_MU_GROUPS=1 / GGML_CUDA_MU_GROUPS_DRAFT=1 (default off): tell the CUDA backend how many equal-length sequences this ubatch
    // holds (their rows are contiguous per sequence), so a 9..32-row op is cut into one row group per sequence
    {
        static const auto mu_set_seqs = [] () -> void (*)(int) {
            const char * e = getenv("GGML_CUDA_MU_GROUPS");
            const char * d = getenv("GGML_CUDA_MU_GROUPS_DRAFT");
            ggml_backend_reg_t reg = (e && atoi(e) == 1) || (d && atoi(d) == 1) ? ggml_backend_reg_by_name("CUDA") : nullptr;
            return reg ? (void (*)(int)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mu_set_seqs") : nullptr;
        }();
        if (mu_set_seqs) {
            const bool equal = ubatch.n_seqs >= 2 && ubatch.n_seqs == ubatch.n_seqs_unq && ubatch.n_seq_tokens >= 2 &&
                               ubatch.n_seq_tokens * ubatch.n_seqs == ubatch.n_tokens;
            mu_set_seqs(equal ? (int) ubatch.n_seqs : 0);
        }
    }
    // [B1] the layer-major prefill applied every ubatch up front and seeks between their saved views
    if (mctx && !b1_cur.active && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // [B1] a layer slice seals its own layers for its ubatch (the bookkeeping was advanced when it was applied)
    const bool pp_phase = b1_cur.active && pp_phase_on();
    int64_t pp_t = pp_phase ? ggml_time_us() : 0;
    auto pp_mark = [&](int i) {
        if (pp_phase) { const int64_t t = ggml_time_us(); pp_phase_us[i] += t - pp_t; pp_t = t; }
    };
    // fork INKPF3: LLAMA_INKPF3_TIMING=1 logs host time of the SJ-KVaRN maintain step and of build+alloc (diagnostic)
    static const bool ipt_on = [] { const char * e = getenv("LLAMA_INKPF3_TIMING"); return e && atoi(e) != 0; }();
    const int64_t ipt0 = ipt_on ? ggml_time_us() : 0;
    {
        LLAMA_HOSTPROF_SCOPE("ctx.maintain_kv");
        // [INKB1] a one-visit graph seals the visit's cache slot (graph positions are not slots in a looped model)
        const int32_t seal_il0 = b1_cur.seal_il >= 0 ? b1_cur.seal_il     : b1_cur.il0;
        const int32_t seal_il1 = b1_cur.seal_il >= 0 ? b1_cur.seal_il + 1 : b1_cur.il1;
        if (b1_cur.active ? (b1_cur.ffn_phase <= 1 && !b1_seal_sj_kvarn(seal_il0, seal_il1)) : !maintain_sj_kvarn()) {
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }
    }
    if (ipt_on) {
        LLAMA_LOG_INFO("INKPF3 maintain_sj_kvarn: %.1f ms (n_tokens %u)\n", (ggml_time_us() - ipt0)/1000.0, ubatch.n_tokens);
    }
    pp_mark(0);

    // single-card drafter over a Meta-split target (GGML_TS_DRAFT_ONE_CARD): sync any dirty shared KV rows
    if (cparams.ctx_other != nullptr && memory != nullptr) {
        memory->sync_shared_mirrors(cparams.ctx_other);
    }

    // Consume feedback from the previous completed decode before building the
    // next graph. Repartition itself synchronizes only when hysteresis selects
    // a new boundary, so steady-state token generation stays asynchronous.
    //
    // TurboQuant: this used to be gated on dynamic_cast<llama_memory_hybrid*>
    // with no fallback, so for a PLAIN (non-hybrid) llama_kv_cache - what
    // every model validated on this fork so far actually uses - the phase
    // never switched past its initial construction-time prefill layout, and
    // kv_stream_adapt() never ran at all. mctx->get_kv_stream_active_targets()
    // covers both cases (and, once wired up, iSWA/DSA/MSA/DSV4's sub-caches)
    // uniformly.
    if (mctx != nullptr && mctx->has_kv_stream_targets()) {
        for (const auto & active_target : mctx->get_kv_stream_active_targets()) {
            if (active_target.cache == nullptr) {
                continue;
            }
            llama_kv_stream_phase phase = LLAMA_KV_STREAM_PHASE_AUTOMATIC;
            if (decode_phase == LLAMA_DECODE_PHASE_PROMPT) {
                phase = LLAMA_KV_STREAM_PHASE_PROMPT;
            } else if (decode_phase == LLAMA_DECODE_PHASE_GENERATION) {
                phase = LLAMA_KV_STREAM_PHASE_GENERATION;
            }
            const bool generation = llama_kv_stream_phase_is_generation(phase, ubatch.n_tokens);
            if (kv_stream_phase_arena.configured && generation && ubatch.n_tokens != cparams.n_seq_max) {
                LLAMA_LOG_ERROR("%s: phase arena currently supports TG1 without speculative batches\n", __func__);
                ret = GGML_STATUS_FAILED;
                return nullptr;
            }
            if (!kv_stream_switch_phase(generation, active_target.n_kv)) {
                LLAMA_LOG_ERROR("%s: failed to switch shared CUDA arena phase\n", __func__);
                ret = GGML_STATUS_ALLOC_FAILED;
                return nullptr;
            }
            (void) active_target.cache->kv_stream_adapt(active_target.n_kv, ubatch.n_tokens);
        }
    }

    mtp_scratch_prepare(n_outputs == 0, mctx, &ubatch);

build_graph:
    bookkeep_stage.next(bookkeep_perf ? &bookkeep_perf->graph_prepare_host_us : nullptr);
    // fork ROUNDPREP: LLAMA_MTP_PLAN_SLOTS (default on, =0 off) gives the helper's two graph kinds their own scheduler plan.
    // Every site that makes the allocated graph stale sets gf_res_prev_active to null, so a null here drops both
    // slots; a slot is reused only when nothing was split into its plan since (serial) and the buffers are unchanged
    // (epoch), plus the usual can_reuse check below.
    static const bool plan_slots_env = [] {
        const char * v = getenv("LLAMA_MTP_PLAN_SLOTS");
        return v == nullptr || strcmp(v, "0") != 0; // default on; =0 turns it off
    }();
    // [T5-IDLE] H4: also enable 2-slot scheduler plans for DFlash/DSpark (slot 0 = process/inject p35, slot 1 = draft dr)
    // Kill switch: LLAMA_DSPARK_PLAN_SLOTS=0
    static const bool dspark_plan_slots_env = [] {
        const char * v = getenv("LLAMA_DSPARK_PLAN_SLOTS");
        return v == nullptr || strcmp(v, "0") != 0; // default on; =0 turns it off
    }();
    // VGRAPH (opt-in: LLAMA_SPEC_VGRAPH=1): the target context keeps one allocated verify graph per draft width.
    // A speculative verify ubatch (2..LLAMA_PLAN_SLOTS_MAX tokens, every token an output) gets plan slot n_tokens-1
    // and its own graph result; every other ubatch uses slot 0. Without it a round whose draft depth differs from
    // the previous round's rebuilds, splits and allocates the verify graph (~7-8 ms on a 3090, MTPPUNCT). Graphs
    // and their allocation are the same as without slots, so outputs are unchanged.
    const bool vgraph_env = [] {
        const char * v = getenv("LLAMA_SPEC_VGRAPH");
        if (v != nullptr && *v != '\0') {
            return atoi(v) != 0;
        }
        return llama_q4p_round_enabled() || llama_q4p_mu_enabled() || llama_q4s_pipestop_enabled() || llama_q4s_win_enabled();
    }();
    // DGRAPH (opt-in: LLAMA_DSPARK_DGRAPH=1): the DSpark drafter keeps one allocated graph per feature-inject row count
    // (1..8 rows -> plan slots 8..15) and per draft walk depth (2..7 -> plan slots 2..7), next to its two slots (0 =
    // inject, 1 = draft). Without it a round whose verify width or walk depth differs from the previous round's
    // rebuilds, splits and allocates that drafter graph (the drafter's side of VGRAPH). Graphs and their allocation
    // are the same as without the extra slots, so outputs are unchanged. Unset or 0 = off.
    static const bool dgraph_env = [] {
        const char * v = getenv("LLAMA_DSPARK_DGRAPH");
        return v != nullptr && atoi(v) != 0;
    }();
    static const bool chain_plan_slots_env = [] {
        const char * v = getenv("LLAMA_MTP_CHAIN_PLAN_SLOTS");
        return v == nullptr || strcmp(v, "0") != 0;
    }();
    int plan_slot = -1;
    int dg_slot   = -1;
    vg_slot = -1;
    const bool use_vgraph = vgraph_env && cparams.ctx_type != LLAMA_CONTEXT_TYPE_MTP && model.arch != LLM_ARCH_DFLASH &&
        (gtype == LLM_GRAPH_TYPE_DEFAULT || gtype == LLM_GRAPH_TYPE_DECODER);   // target decode passes DEFAULT
    // LLAMA_DSPINE_PIPE>0 (opt-in): a DSpine/DFlash2 drafter keeps its feature-inject graph (slot 0) apart from the draft graph (slot 1).
    // Matches common/speculative.cpp (is_dflash2 = dflash_selector_top_k > 0, which sets logits=false on draft too).
    const bool is_dflash2_model   = model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_top_k > 0;
    // [DFLASH2] LLAMA_DFLASH2_PLAN_SLOTS (default on, =0 off): split inject (slot 0 + slots 2..25) and draft
    // (slot 1 + slots 26..40) scheduler plans so varying accept widths / block depths reuse CUDA graphs cleanly.
    static const bool dflash2_plan_slots_env = [] {
        const char * v = getenv("LLAMA_DFLASH2_PLAN_SLOTS");
        return v == nullptr || strcmp(v, "0") != 0;
    }();
    const bool dflash_split_slots = (dspine_pipe_mode() > 0 || dflash2_plan_slots_env) && is_dflash2_model;
    const int  want_slot          = dflash_split_slots ? ((ubatch.embd || ubatch.embd_row) ? 0 : 1) : (n_outputs > 0 ? 1 : 0);
    const bool use_plan_slots = (plan_slots_env &&
        (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP || (dspark_plan_slots_env && model.arch == LLM_ARCH_DFLASH) ||
         (dflash2_plan_slots_env && is_dflash2_model))) || use_vgraph;
    if (use_plan_slots && !graph_reuse_disable && !b1_cur.active &&
            !cparams.pipeline_parallel) {
        if (gf_res_prev_active == nullptr) {
            plan_res.fill(nullptr);
        }
        int want = want_slot;
        if (use_vgraph) {
            const bool verify = ubatch.n_tokens >= 2 && ubatch.n_tokens <= LLAMA_PLAN_SLOTS_MAX && n_outputs == ubatch.n_tokens;
            want = verify ? (int) ubatch.n_tokens - 1 : 0;
        } else if (chain_plan_slots_env && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                model.arch == LLM_ARCH_QWEN4EXP && cparams.mtp_chain &&
                n_outputs >= 1 && n_outputs <= LLAMA_MTP_QWEN4EXP_CHAIN_MAX &&
                ubatch.n_tokens >= (uint32_t) n_outputs) {
            const int64_t n_catchup = (int64_t) ubatch.n_tokens - (int64_t) n_outputs;
            if (n_catchup >= 0 && n_catchup <= 7) {
                const int slot = 2 + (int) n_catchup * LLAMA_MTP_QWEN4EXP_CHAIN_MAX + ((int) n_outputs - 1);
                if (slot < LLAMA_PLAN_SLOTS_MAX) {
                    want = slot;
                }
            }
        } else if (llama_q4s_win_enabled() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                !cparams.mtp_chain && model.arch == LLM_ARCH_QWEN4EXP &&
                ubatch.n_tokens >= 1 && ubatch.n_tokens <= 16 &&
                ((n_outputs == 1 && ubatch.data && !ubatch.data->embd_state_row.empty()) || n_outputs == 0)) {
            // [Q4S-WIN] Per-width CUDA graph plan slots on ctx_dft:
            //   slots 2..17  = fused catch-up + step 0 (n_outputs=1, embd_state_row, width 1..16)
            //   slots 18..33 = standalone catch-up (n_outputs=0, width 1..16)
            //   slot 1       = sequential draft steps 1..N (n_outputs=1, h_device)
            want = (n_outputs == 1 ? 1 : 17) + (int) ubatch.n_tokens;
        } else if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                !cparams.mtp_chain && !(llama_q4s_win_enabled() && model.arch == LLM_ARCH_QWEN4EXP) &&
                n_outputs == 0 && ubatch.n_tokens >= 2 && ubatch.n_tokens <= 32 &&
                [] {
                    static const int env_mode = [] {
                        const char * v = getenv("LLAMA_MTP_CATCHUP_PLAN_SLOTS");
                        return v == nullptr ? -1 : (strcmp(v, "0") == 0 ? 0 : 1);
                    }();
                    return env_mode == 1 || (env_mode < 0); // default on; LLAMA_MTP_CATCHUP_PLAN_SLOTS=0 disables
                }()) {
            // Keep one allocated catch-up graph plan per accept width (slots 2..32; slot 0 = prompt/other, slot 1 = draft;
            // shares the exact same GPU compute buffer, eliminating multi-user catch-up n_diff reallocations).
            want = (int) ubatch.n_tokens;
        } else if (dflash2_plan_slots_env && is_dflash2_model && !cparams.training) {
            if ((ubatch.embd || ubatch.embd_row) && ubatch.n_tokens >= 1 && ubatch.n_tokens <= 24) {
                want = 1 + (int) ubatch.n_tokens; // slots 2..25: DFlash2 KV injection widths 1..24
            } else if (!(ubatch.embd || ubatch.embd_row) && ubatch.token && n_outputs == 0 &&
                    ubatch.n_tokens >= 2 && ubatch.n_tokens <= 16) {
                want = 24 + (int) ubatch.n_tokens; // slots 26..40: DFlash2 draft block widths 2..16
            }
        } else if (dgraph_env && model.arch == LLM_ARCH_DFLASH && !dflash_split_slots) {
            if (want_slot == 0 && (ubatch.embd || ubatch.embd_row) && ubatch.n_tokens >= 1 && ubatch.n_tokens <= 8) {
                want = 7 + (int) ubatch.n_tokens;
            } else if (want_slot == 1 && ubatch.token && cparams.dspark_walk >= 2 && cparams.dspark_walk <= 7) {
                want = cparams.dspark_walk;
            }
        }
        if (ggml_backend_sched_plan_select(sched.get(), want)) {
            dg_slot = want >= 2 && !use_vgraph ? want : -1;
            if (dg_slot > 0 && is_dflash2_model) {
                static std::atomic<int> dflash2_slots_logged{-1};
                if (llama_log_once(dflash2_slots_logged)) {
                    LLAMA_LOG_INFO("%s: [DFLASH2] per-width CUDA graph plan slots enabled (inject slots 2..25, draft slots 26..40)\n", __func__);
                }
            } else if (dg_slot > 0 && model.arch == LLM_ARCH_DFLASH) {
                static std::atomic<int> dgraph_logged{-1};
                if (llama_log_once(dgraph_logged)) {
                    LLAMA_LOG_INFO("%s: DSpark DGRAPH ENGAGED (LLAMA_DSPARK_DGRAPH=1): one kept drafter graph per inject row count / walk depth\n", __func__);
                }
            } else if (llama_q4s_win_enabled() && model.arch == LLM_ARCH_QWEN4EXP && dg_slot >= 2 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && !cparams.mtp_chain) {
                static std::atomic<int> win_dft_slots_logged{-1};
                if (llama_log_once(win_dft_slots_logged)) {
                    LLAMA_LOG_INFO("%s: [Q4S-WIN] MTP per-width CUDA graph plan slots enabled (slots 2..33)\n", __func__);
                }
            } else if (dg_slot >= 2 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && !cparams.mtp_chain) {
                static std::atomic<int> catchup_slots_logged{-1};
                if (llama_log_once(catchup_slots_logged)) {
                    LLAMA_LOG_INFO("%s: MTP per-width catch-up graph plan slots enabled (slots 2..32; LLAMA_MTP_CATCHUP_PLAN_SLOTS=0 disables)\n", __func__);
                }
            } else if (dg_slot >= 2 && model.arch == LLM_ARCH_QWEN4EXP) {
                static std::atomic<int> chain_slots_logged{-1};
                if (llama_log_once(chain_slots_logged)) {
                    LLAMA_LOG_INFO("%s: [MTP-CHAIN] bucketed (n_catchup, n_chain) CUDA graph plan slots enabled (slots 2..49)\n", __func__);
                }
            }
            vg_slot = use_vgraph ? want : -1;
            plan_slot = want;
            const bool valid = plan_res[want] != nullptr &&
                    plan_serial[want] == ggml_backend_sched_get_plan_serial(sched.get());
            gf_res_prev_active = valid ? plan_res[want] : nullptr;
            gf_res_prev_epoch  = valid ? plan_epoch[want] : 0;
        } else {
            plan_res.fill(nullptr);
            gf_res_prev_active = nullptr;
            gf_res_prev_epoch  = 0;
        }
    }
    auto * res = vg_slot > 0 ? get_gf_res_vg(vg_slot)
               : dg_slot > 0 ? get_gf_res_vg(dg_slot) // DGRAPH: a drafter context never has VGRAPH results (see use_vgraph)
               : get_gf_res_prev(dflash_split_slots ? want_slot : -1);
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    // a peer context that grew the shared compute buffer (ggml_gallocr donor) invalidates this context's allocated graph
    bool graph_reused = false;
    if (!graph_reuse_disable && !b1_cur.active && gf_res_prev_active == res &&
            gf_res_prev_epoch == ggml_backend_sched_get_alloc_epoch(sched.get()) &&
            res->mtp_device_input == (mtp_hidden_source != nullptr || mtp_feedback.active) && res->can_reuse(gparams)) {
        graph_reused = true;
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
        if (bookkeep_perf) {
            bookkeep_perf->graph_reuse_calls.fetch_add(1, std::memory_order_relaxed);
        }
        llama_lsa_multi_reuse_note(2); // LLAMA_LSA_MULTI_REUSE gate count (no-op unless an LSA multi input accepted)
        if (vg_slot > 0 && vg_slot < 64 && !(vg_logged_reuse & (1ULL << vg_slot))) {
            vg_logged_reuse |= 1ULL << vg_slot;
            vgraph_log_vram("first reuse", vg_slot);
        }
        llama_hostprof::mark("ctx.graph_reused");
    } else {
        LLAMA_HOSTPROF_SCOPE("ctx.graph_build");
        if (bookkeep_perf) {
            bookkeep_perf->graph_rebuild_calls.fetch_add(1, std::memory_order_relaxed);
        }
        llama_lsa_multi_reuse_note(0); // an accepting LSA multi input whose graph is rebuilt after all is not counted
        if (mtp_pipe.active && mtp_pipe.seq > 1) {
            // Rebuilding/reallocating the graph during a pre-queued pipelined step must wait for the
            // previous step on this stream to finish reading the old compute buffer layout.
            ggml_backend_event_synchronize(mtp_pipe.ev[(mtp_pipe.seq - 1) & 1].get());
        }
        gf_res_prev_active = nullptr;
        res->reset();

        pp_mark(1);
        ggml_backend_sched_reset(sched.get());
        pp_mark(2);
        const bool cache_eval = b1_cache_collect || (cparams.moe_prefetch != 0 && !llama_moe_prefetch_async_enabled());
        ggml_backend_sched_set_eval_callback(sched.get(), cache_eval ? b1_cache_eval : cparams.cb_eval,
                                             cache_eval ? this : cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        // fork PPLAN: size the buffers once for the depth this prompt reaches (no-op unless the caller hints)
        const bool pp_planned = prompt_plan(ubatch, mctx, res, gparams);
        const uint64_t pp_gen_planned = pp_plan_gen;

        gf = model.build_graph(gparams);
        pp_mark(3);

        if (gf && (!model.hadamard_rotations.empty() || !model.hadamard_inverses.empty())) {
            llama_verify_hadamard_graph(gf, model.hadamard_rotations, model.hadamard_inverses, moe_cache.get(), /*check_head=*/false, ink_stream.get());
        }

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (mtp_hidden_source || mtp_feedback.active) {
            mtp_prefill_place(*res);
        }

        // [INKB1] the large inputs of this ubatch that an earlier one-visit graph already made: read from the card
        if (b1_cur.active && ink_b1.active) {
            ink_b1_bind(res);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            if (mtp_scratch_active) {
                LLAMA_LOG_INFO("%s: MTP KV scratch no longer fits; retrying with serialized compute\n", __func__);
                mtp_scratch_end();
                goto build_graph;
            }
            // fork (PROMPTOOM): no cache cut + graph rebuild here: hog3 (12-04) showed the rebuild after a cut segfaults
            // (null deref in libggml-base, p1/p2 R3); a failed graph allocation fails the call as before, flag on or off
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }
        if (pp_planned) {
            if (pp_plan_gen != pp_gen_planned) {
                // the real graph re-planned: its topology differs from the sizing graph (an n_kv-dependent path)
                pp_plan_at = UINT64_MAX;
                if (++pp_plan_fails >= 2) {
                    pp_plan_off = true;
                    LLAMA_LOG_WARN("%s: [PPLAN] the sized plan did not fit the prompt graph twice; per-ubatch planning from here\n", __func__);
                }
            } else {
                pp_plan_fails = 0;
            }
        }

        pp_mark(4);
        if (llama_host_lite1_enabled()) {
            const bool lite = llama_host_cpu_part_is_lite(sched.get(), backend_cpu, gf, llama_host_lite1_rows());
            bool found = false;
            for (auto & e : host_lite_res) {
                if (e.first == res) { e.second = lite; found = true; break; }
            }
            if (!found) {
                // results are reallocated on reserve / ub changes: keep the table bounded (headroom above VGRAPH slots)
                if (host_lite_res.size() >= 64) { host_lite_res.clear(); }
                host_lite_res.emplace_back(res, lite);
            }
        }
        // [B1] a layer-range graph is never reused: its carry, KV views and expert slots change every call
        gf_res_prev_active = b1_cur.active ? nullptr : res;
        gf_res_prev_epoch  = ggml_backend_sched_get_alloc_epoch(sched.get());
        if (plan_slot >= 0) {
            plan_res[plan_slot]    = res;
            plan_epoch[plan_slot]  = gf_res_prev_epoch;
            plan_serial[plan_slot] = ggml_backend_sched_get_plan_serial(sched.get());
        }
        if (vg_slot > 0 && vg_slot < 64 && !(vg_logged_alloc & (1ULL << vg_slot))) {
            vg_logged_alloc |= 1ULL << vg_slot;
            vgraph_log_vram("first alloc", vg_slot);
        }
        if (llama_q4s_win_enabled() && ubatch.n_tokens <= 16) {
            if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
                static std::atomic<bool> logged_win_splits{false};
                if (!logged_win_splits.exchange(true)) {
                    LLAMA_LOG_WARN("[Q4S-WIN] target window graph allocated: n_tokens=%u n_splits=%d\n",
                            ubatch.n_tokens, ggml_backend_sched_get_n_splits(sched.get()));
                }
            } else if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                static std::atomic<bool> logged_win_dft_splits{false};
                if (!logged_win_dft_splits.exchange(true)) {
                    LLAMA_LOG_WARN("[Q4S-WIN] draft window graph allocated: n_tokens=%u n_splits=%d\n",
                            ubatch.n_tokens, ggml_backend_sched_get_n_splits(sched.get()));
                }
            }
        }
    }

    if (mtp_scratch_active && ggml_backend_dev_type(ggml_backend_get_device(mtp_scratch_backend)) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        using preflight_fn_t = bool (*)(ggml_backend_t, const ggml_cgraph *);
        auto preflight = (preflight_fn_t) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(ggml_backend_get_device(mtp_scratch_backend)), "ggml_backend_cuda_scratch_preflight");
        if (!preflight || !preflight(mtp_scratch_backend, gf)) {
            LLAMA_LOG_INFO("%s: MTP KV scratch preflight refused; retrying with serialized compute\n", __func__);
            mtp_scratch_end();
            goto build_graph;
        }
    }

    auto sync_compute_peer = [&]() {
        if (!compute_is_shared() || !compute_peer->sched) {
            return;
        }
        bool peer_ordered = false;
        if ((llama_q4p_round_enabled() || llama_q4s_win_enabled()) && graph_reused) {
            if (!compute_peer->sched_sync_pending && !compute_peer->ev_peer_compute_recorded) {
                peer_ordered = true;
            } else if (compute_peer->ev_peer_compute_recorded && compute_peer->ev_peer_h_nextn_only &&
                    compute_peer->ev_peer_compute && compute_peer->ev_peer_backend) {
                ggml_backend_t my_cuda = single_cuda_backend();
                if (my_cuda && ggml_backend_get_device(my_cuda) == ggml_backend_get_device(compute_peer->ev_peer_backend)) {
                    ggml_backend_event_wait(my_cuda, compute_peer->ev_peer_compute.get());
                    peer_ordered = true;
                }
            }
        }
        if (!peer_ordered) {
            // the peer's last graph may still be running on its own stream over the shared buffers
            ggml_backend_sched_synchronize(compute_peer->sched.get());
            compute_peer->sched_sync_pending = false;
            compute_peer->ev_peer_compute_recorded = false;
            compute_peer->ev_peer_h_nextn_only = false;
        }
    };
    bool compute_peer_synced = false;

    bookkeep_stage.next(bookkeep_perf ? &bookkeep_perf->set_inputs_host_us : nullptr);
    // [Q4S-WIN] Drain our own prior async MTP compute (e.g. kv_only catch-up on ctx->stream())
    // before res->set_inputs(&ubatch) writes GPU-resident inputs (ggml_backend_tensor_set uses
    // cudaStreamPerThread) once unused per-round get_state() snapshots are skipped. Never drain
    // while mtp_pipe has a pending/prequeued token-wait kernel on the stream.
    if (llama_q4s_win_enabled() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            !b1_cur.active && ubatch.n_tokens <= 16 &&
            sched_sync_pending && !ev_peer_h_nextn_only &&
            !mtp_pipe.pending && !(mtp_pipe.active && mtp_feedback.use_previous)) {
        ggml_backend_sched_synchronize(sched.get());
        sched_sync_pending = false;
        ev_peer_compute_recorded = false;
        ev_peer_h_nextn_only = false;
    }
    bool need_sync_before_set_inputs = false;
    for (const auto & input : res->inputs) {
        if (input->sync_before_set_inputs()) {
            need_sync_before_set_inputs = true;
            break;
        }
    }
    if (need_sync_before_set_inputs) {
        if (sched_sync_pending && !mtp_pipe.pending && !(mtp_pipe.active && mtp_feedback.use_previous)) {
            ggml_backend_sched_synchronize(sched.get());
            sched_sync_pending = false;
            ev_peer_compute_recorded = false;
            ev_peer_h_nextn_only = false;
        }
        if (compute_is_shared() && compute_peer->sched && compute_peer->sched_sync_pending) {
            // Full host sync before ggml_backend_tensor_set writes device compute buffers via cudaStreamPerThread.
            ggml_backend_sched_synchronize(compute_peer->sched.get());
            compute_peer->sched_sync_pending = false;
            compute_peer->ev_peer_compute_recorded = false;
            compute_peer->ev_peer_h_nextn_only = false;
            compute_peer_synced = true;
        }
    } else if (compute_is_shared() && compute_peer->sched && compute_peer->sched_sync_pending) {
        // Order against any shared-buffer peer before async H2D writes device inputs on our stream.
        sync_compute_peer();
        compute_peer_synced = true;
    }
    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        for (auto & input : res->inputs) {
            if (auto * h = dynamic_cast<llm_graph_input_embd_h *>(input.get())) {
                h->h_device = mtp_hidden_source != nullptr || (mtp_feedback.active && !mtp_feedback.capture_only);
            }
        }
        const int64_t pp_inputs_t0 = b1_cur.active ? ggml_time_us() : 0;
        if (ipt_on) {
            LLAMA_LOG_INFO("INKPF3 pre-inputs (build/alloc incl.): %.1f ms (n_tokens %u)\n", (ggml_time_us() - ipt0)/1000.0, ubatch.n_tokens);
        }
        LLAMA_HOSTPROF_SCOPE("ctx.set_inputs");
        res->set_inputs(&ubatch);
        if (b1_cur.active && ink_b1.active) {
            ink_b1_capture(res); // [INKB1] keep the inputs this graph made for the ubatch's later graphs
        }
        if (b1_cur.active) {
            b1_pp_inputs_us += ggml_time_us() - pp_inputs_t0;
        }
        if (mtp_hidden_source || mtp_feedback.active || mtp_pipe.active) {
            // Order against any shared-buffer peer before writing device-resident MTP inputs (h, tok_row).
            sync_compute_peer();
            compute_peer_synced = true;
        }
        if (mtp_hidden_source) {
            for (auto & input : res->inputs) {
                if (auto * h = dynamic_cast<llm_graph_input_embd_h *>(input.get())) {
                    mtp_prefill_input(*h, ubatch);
                }
            }
        }
        if (mtp_feedback.active && !mtp_feedback.capture_only) {
            for (auto & input : res->inputs) {
                if (auto * h = dynamic_cast<llm_graph_input_embd_h *>(input.get())) {
                    mtp_device_feedback_input(*h, ubatch);
                }
            }
        }
        if (mtp_pipe.active) {
            for (auto & input : res->inputs) {
                if (auto * h = dynamic_cast<llm_graph_input_embd_h *>(input.get())) {
                    mtp_pipe_input(*h);
                }
            }
        }

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    if (verify_prestage_cb != nullptr) {
        // VERIFY-PRESTAGE (armed by the drafter's caller under LLAMA_SPEC_VERIFY_PRESTAGE=1; never set otherwise)
        LLAMA_HOSTPROF_SCOPE("ctx.verify_prestage");
        verify_prestage_run(res, ubatch);
    }

    bookkeep_stage.next(bookkeep_perf ? &bookkeep_perf->peer_sync_host_us : nullptr);
    if (!compute_peer_synced) {
        sync_compute_peer();
    }

    // Window kind for the expert cache's decode-only host policies (GGML_MOE_SWAP_ASYNC_AUTO): every token an output,
    // at most 8 tokens per sequence, and not tagged as a prompt batch (a 1-token prompt tail is still a prompt).
    ggml_backend_sched_moe_cache_set_decode_window(sched.get(),
            decode_phase != LLAMA_DECODE_PHASE_PROMPT && !cparams.embeddings &&
            n_outputs == (int32_t) ubatch.n_tokens &&
            ubatch.n_tokens <= 8 * std::max<uint32_t>(1, cparams.n_seq_max));
    bookkeep_stage.next(bookkeep_perf ? &bookkeep_perf->graph_submit_host_us : nullptr);
    // fork HOSTCPU-2: LLAMA_BOOKKEEP_SPLIT_DUMP=1 prints the backend of every node of the first small MTP no-output
    // graph once (diagnostic, read after allocation; no callback or extra device fence)
    static const bool bookkeep_split_dump = [] {
        const char * e = getenv("LLAMA_BOOKKEEP_SPLIT_DUMP");
        return e && atoi(e) != 0;
    }();
    if (bookkeep_split_dump && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && n_outputs == 0 && ubatch.n_tokens <= 8) {
        static std::atomic_flag dumped = ATOMIC_FLAG_INIT;
        if (!dumped.test_and_set(std::memory_order_relaxed)) {
            ggml_cgraph * dump_gf = res->get_gf();
            fprintf(stderr, "BOOKKEEP_GRAPH nodes=%d tokens=%u outputs=%d\n", ggml_graph_n_nodes(dump_gf), ubatch.n_tokens, n_outputs);
            for (int i = 0; i < ggml_graph_n_nodes(dump_gf); ++i) {
                auto * node = ggml_graph_node(dump_gf, i);
                if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                        node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) { continue; }
                auto * backend = ggml_backend_sched_get_tensor_backend(sched.get(), node);
                fprintf(stderr, "BOOKKEEP_GRAPH node=%d op=%s name=%s backend=%s shape=%lld,%lld,%lld,%lld\n",
                        i, ggml_op_desc(node), node->name, backend ? ggml_backend_name(backend) : "none",
                        (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2], (long long) node->ne[3]);
            }
        }
    }
    if (cparams.moe_skip_tail > 0 || cparams.moe_skip_mass) {
        // Lossy expert skipping only in one sequence's decode or verify window (every token an output, at most
        // 8 tokens); prompt processing and windows that mix requests stay exact. The scheduler only acts on a change.
        const bool decode_window = cparams.n_seq_max == 1 && !cparams.embeddings &&
                ubatch.n_tokens <= 8 && n_outputs == ubatch.n_tokens;
        ggml_backend_sched_moe_cache_set_skip_tail(sched.get(), decode_window ? cparams.moe_skip_tail : 0,
                decode_window && cparams.moe_skip_mass);
    }
    const int64_t pp_submit_t0 = b1_cur.active ? ggml_time_us() : 0;
    bool cpu_lite = false;
    if (llama_host_lite1_enabled()) {
        for (const auto & e : host_lite_res) {
            if (e.first == res) { cpu_lite = e.second; break; }
        }
        if (cpu_lite && !host_lite_logged) {
            host_lite_logged = true;
            // WARN, not INFO: llama-server drops INFO lines, and A/B screens grep this line (engage proof)
            LLAMA_LOG_WARN("LLAMA_HOST_LITE1_ENGAGED: %s: lite CPU part single-thread submit (%s, max_rows=%lld, n_tokens=%u)\n",
                    __func__, model.arch == LLM_ARCH_DFLASH ? "draft" : "target",
                    (long long) llama_host_lite1_rows(), ubatch.n_tokens);
        }
    }
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1, cpu_lite);
    bookkeep_stage.next(nullptr);
    if (b1_cur.active) {
        b1_pp_submit_us += ggml_time_us() - pp_submit_t0;
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    const llama_ple_warm_activity_guard ple_warm_guard;
    gdn_fold_wait(); // [FOLDAHEAD]
    if (!prompt_warm_join()) {
        return -2;
    }
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }
    if (pipe_inject_pending) {
        synchronize();
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all, n_tokens) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status  status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:
                return 2;
            case GGML_STATUS_ALLOC_FAILED:
                return -2;
            case GGML_STATUS_FAILED:
                return -3;
            case GGML_STATUS_SUCCESS:
                GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        // chain mode: logits are [2, n_chain] (token_id, prob) pairs, not [n_vocab, n_outputs]
        const size_t logits_bytes =
            cparams.mtp_chain ? ggml_nbytes(t_logits) : (size_t) n_outputs * n_vocab * sizeof(float);
        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, logits_bytes);
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(),
                                                      (n_embd_out * seq_idx) * sizeof(float),
                                                      n_embd_out * sizeof(float));
                    }
                }
                break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(),
                                                      (n_cls_out * seq_idx) * sizeof(float), n_cls_out * sizeof(float));
                    }
                }
                break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_nextn();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd * cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

static std::map<llama_seq_id, uint32_t> build_seq_to_output_row(const llama_ubatch & ubatch, uint32_t row_offset) {
    std::map<llama_seq_id, uint32_t> seq_to_row;
    // how many output tokens we have seen so far for this ubatch.
    uint32_t                         local = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        // skip tokens that are not output.
        if (!ubatch.output[i]) {
            continue;
        }

        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        // row_offset is the number of output tokens before this ubatch.
        seq_to_row[seq_id]        = row_offset + local;
        ++local;
    }
    return seq_to_row;
}

static void copy_tensor_async_ints(const std::map<llama_seq_id, ggml_tensor *> & tensor_map,
                                   const buffer_view<llama_token> &              sampled,
                                   const std::map<llama_seq_id, uint32_t> &      seq_to_row,
                                   ggml_backend_sched_t                          sched) {
    if (!sampled.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < sampled.size);

        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampled tokens tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        ggml_backend_tensor_get_async(backend, tensor, sampled.data + row, 0, sizeof(sampled.data[row]));
    }
}

static void copy_tensor_async_floats(const std::map<llama_seq_id, ggml_tensor *> & tensor_map,
                                     const buffer_view<float> &                    dst,
                                     size_t                                        stride,
                                     std::vector<uint32_t> &                       counts,
                                     const std::map<llama_seq_id, uint32_t> &      seq_to_row,
                                     ggml_backend_sched_t                          sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "logits/probs tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        float *        row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of logits/probabilities that were written for this row.
        counts[row] = ggml_nelements(tensor);
    }
}

static void copy_tensor_async_candidates(const std::map<llama_seq_id, ggml_tensor *> & tensor_map,
                                         const buffer_view<llama_token> &              dst,
                                         size_t                                        stride,
                                         std::vector<uint32_t> &                       counts,
                                         const std::map<llama_seq_id, uint32_t> &      seq_to_row,
                                         ggml_backend_sched_t                          sched) {
    if (!dst.has_data()) {
        return;
    }

    for (const auto & [seq_id, tensor] : tensor_map) {
        auto it = seq_to_row.find(seq_id);
        if (it == seq_to_row.end()) {
            continue;
        }

        const uint32_t row = it->second;
        GGML_ASSERT(row < counts.size());

        GGML_ASSERT(ggml_is_contiguous(tensor) && "candidates tensor must be contiguous for async copy");

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        llama_token *  row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        // Update the actual number of candidates that were written.
        counts[row] = ggml_nelements(tensor);
    }
}
static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false;  // all sequences use backend sampling
}

// fork V07QW A7: a call of 9..LLAMA_SMALL_PROMPT_ROWS rows that arrives at writing scratch while the device expert
// tables are still pending (the turn before stopped before any call of 8 rows or fewer) publishes them first and
// keeps the writing scratch. LLAMA_PENDING_PUBLISH=0 restores v0.6.3.10: 9-16 rows run on host experts and
// 17 rows or more grow to 512.
static bool b1_pending_publish_enabled() {
    static const bool enabled = [] {
        const char * text = getenv("LLAMA_PENDING_PUBLISH");
        return !(text && text[0] == '0');
    }();
    return enabled;
}

// LLAMA_LADDER_SWA_ROWS: unset = on for Inkling 2 only (gated there), 1 = on for every SWA model, 0 = off.
// Other SWA families stay opt-in until each one is gated (COORD-taichi 11-22).
static bool swa_full_rows_enabled(llm_arch arch) {
    static const int mode = [] {
        const char * text = getenv("LLAMA_LADDER_SWA_ROWS");
        return text && text[0] ? (text[0] == '0' ? 0 : 1) : -1;
    }();
    if (mode >= 0) {
        return mode == 1;
    }
    return arch == LLM_ARCH_INKLING2 || arch == LLM_ARCH_INKLING2_LOOP;
}

// [RUNG] LLAMA_INK_STREAM_RUNG=N or HI:LO (multiples of 128, 128..2048; anything else = off) and LLAMA_INK_STREAM_HOLD
// (checks, default 8, 0 = off). which: 0 = HI (0: rung off), 1 = LO (HI when no valid LO), 2 = hold
static uint32_t ink_rung_env(int which) {
    static const std::array<uint32_t, 3> v = [] {
        auto ok = [](long x) { return x >= 128 && x <= 2048 && x % 128 == 0; };
        const char * e = getenv("LLAMA_INK_STREAM_RUNG"); const char * c = e ? strchr(e, ':') : nullptr;
        const long hi = e && e[0] ? strtol(e, nullptr, 10) : 0, lo = c ? strtol(c + 1, nullptr, 10) : 0;
        const char * h = getenv("LLAMA_INK_STREAM_HOLD"); char * end = nullptr;
        const long hold = h && h[0] ? strtol(h, &end, 10) : -1;
        const uint32_t H = ok(hi) ? (uint32_t) hi : 0u;
        return std::array<uint32_t, 3>{ H, H && ok(lo) ? (uint32_t) lo : H, hold >= 0 && end && *end == 0 ? (uint32_t) hold : 8u };
    }();
    return v[which];
}

// fork (PROMPTOOM, LLAMA_PROMPT_OOM_EVICT=1): free VRAM for a reserve or graph allocation that failed because another
// process took memory: the expert cache gives up 512 MiB per try (rebuilt smaller, hottest experts kept), the 4th try
// suspends it (experts on the host until a refill fits). Only with the prompt streamer and the cache loan (their refill
// sizes the cache back). The refill margin then keeps 512 MiB more free (prompt_oom_extra). False: nothing was freed.
bool llama_context::prompt_oom_cut(const char * where, uint32_t rows, int try_n, bool reset_results) {
    if (!ink_stream || !ink_loan || !moe_cache || moe_cache->suspended()) {
        return false;
    }
    const size_t size0 = moe_cache->size();
    synchronize(); // no graph in flight reads a bank that goes
    for (ggml_backend_t backend : backend_ptrs) {
        auto dev = ggml_backend_get_device(backend);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        using trim_fn  = size_t (*)(ggml_backend_t);
        using reset_fn = bool (*)(ggml_backend_t);
        auto reg   = ggml_backend_dev_backend_reg(dev);
        auto trim  = (trim_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim");
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset");
        if (reset && !reset(backend)) {
            return false;
        }
        if (trim) {
            trim(backend);
        }
    }
    if (reset_results) {
        for (auto & res : gf_res_prev) {
            res.reset();
        }
    }
    gf_res_prev_active = nullptr; // the allocated graphs are stale
    const size_t cut = size_t(512) << 20;
    moe_cache->suspend();
    const bool ok = try_n < 4 && size0 > 2*cut && moe_cache->resize(size0 - cut) && moe_cache->resume();
    if (!ok && !moe_cache->suspended()) {
        moe_cache->suspend();
    }
    ink_loan_grown   = ok && moe_cache->size() > ink_loan_boot;
    ink_loan_regrown = false;
    prompt_oom_extra = cut;
    sched_need_reserve = true;
    LLAMA_LOG_WARN("%s: [PROMPTOOM] the %u-row %s did not fit: MoE cache %.0f -> %.0f MiB%s, retried (try %d; refill margin +%zu MiB; "
            "LLAMA_PROMPT_OOM_EVICT=0 = fail the call)\n", __func__, rows, where, size0/1048576.0, ok ? moe_cache->size()/1048576.0 : 0.0,
            ok ? "" : " (suspended: experts on the host until a refill fits)", try_n, prompt_oom_extra >> 20);
    return true;
}

bool llama_context::prompt_buffers_resize(uint32_t n_tokens, const llama_batch_ext * batch,
        enum llama_decode_phase phase) {
    const char * rotate = getenv("LLAMA_MOE_CACHE_RELEASE_PROMPT");
    if ((!dynamic_ubatch && (!rotate || rotate[0] != '1' || cparams.n_ubatch <= 512)) ||
            !cparams.causal_attn || cparams.training || cparams.embeddings ||
            kv_stream_phase_arena.configured || cparams.n_ubatch < 256) {
        // fork UBDEFAULT: no per-call bound check on this path, so a reserve sized over used cells (or lent) is
        // replaced now by the boot-size reserve over the whole cache, which always fits in owned memory.
        // (the loan part only with LLAMA_UB_KV_BOUND=1, so the default path is unchanged)
        if (ub_bound_cells || (llama_ub_bound_enabled() && ub_loan_active)) {
            if (ub_loan_active) { ub_loan_end(); }
            sched_reserve_tokens = std::min(cparams.n_ubatch, std::max(llama_ub_fit_rows_cfg(), cparams.n_seq_max));
            sched_need_reserve = true;
        }
        ub_bound_next_cache = nullptr;
        ub_bound_next = 0;
        return true;
    }
    bool single_seq_batch = batch != nullptr;
    llama_seq_id seq = -1;
    const std::vector<llama_batch_ext::token> empty_tokens;
    const auto & tokens = batch ? batch->tokens : empty_tokens;
    for (const auto & token : tokens) {
        if (token.seq_ids.size() != 1) {
            single_seq_batch = false;
            seq = -1;
            break;
        }
        const llama_seq_id current = *token.seq_ids.begin();
        if (seq >= 0 && current != seq) {
            single_seq_batch = false;
            seq = -1;
            break;
        }
        seq = current;
    }
    bool alone = single_seq_batch;
    for (llama_seq_id s = 0; s < (llama_seq_id) n_seq_max() && alone; ++s) {
        alone = s == seq || memory->seq_pos_max(s) < 0;
    }
    // fork (INKSTREAM): a prompt call of one sequence above 512 rows lends the MoE cache and streams the experts;
    // a writing-sized call (<= 32 rows) or the generation phase returns the scratch and refills the cache below.
    bool ink_refill = false;
    uint32_t loan_cross = 512;
    if (ink_stream && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
        static const uint32_t ink_min = [] {
            const char * e = getenv("LLAMA_INK_STREAM_MIN_ROWS");
            const long v = e && e[0] ? strtol(e, nullptr, 10) : 512;
            return v >= 32 && v <= 65536 ? (uint32_t) v : 512u;
        }();
        // fork (CACHELOAN): while the cache holds the loan, a prompt above the crossover streams (a smaller one runs in
        // chunks of the small reserve through the cache, see below)
        loan_cross = ink_loan && ink_loan_grown ? ink_loan_cross(ink_min) : ink_min;
        const uint32_t stream_min = ink_loan && ink_loan_grown ? loan_cross : ink_min;
        if (ink_loan_chunk_n > 0) {
            // the previous call was a chunked short prompt: its time up to this call is its cost
            // (an idle gap or other work before this call inflates it: a sample above 3x the mean or 30 s is dropped)
            const double ms = (ggml_time_us() - ink_loan_chunk_t0)/1000.0/ink_loan_chunk_n;
            if (ms*ink_loan_chunk_n < 30000.0 && (ink_loan_chunk_ms <= 0 || ms < 3.0*ink_loan_chunk_ms)) {
                ink_loan_chunk_ms = ink_loan_chunk_ms > 0 ? 0.5*(ink_loan_chunk_ms + ms) : ms;
            }
            ink_loan_chunk_n = 0;
        }
        // Allow INKSTREAM on multi-slot prompts even when idle/other slots hold KV history (fixes Wave-2 prefill cliff);
        // LLAMA_INK_STREAM_MU=0 restores strict single-occupied-slot gating.
        static const bool ink_stream_mu = [] {
            const char * e = getenv("LLAMA_INK_STREAM_MU");
            return !e || !e[0] || atoi(e) != 0;
        }();
        const bool stream_call = (alone || (ink_stream_mu && batch != nullptr)) &&
                n_tokens > stream_min && phase != LLAMA_DECODE_PHASE_GENERATION;
        if (stream_call && !ink_stream->armed() && ink_stream->ok() && ink_stream_fails < 2) {
            ink_stream_take(n_tokens, single_seq_batch ? seq : -1);
        } else if (ink_stream->armed() && !stream_call && (n_tokens <= 32 || phase == LLAMA_DECODE_PHASE_GENERATION)) {
            ink_refill = ink_stream_release(n_tokens == 0 ? "scratch return" : "writing call");
        }
        // a refill that failed earlier is retried on every call until the cache is back
        // (rate-limited: a failing multi-GB alloc and a graph reset per decode token would cost more than it saves)
        static uint32_t ink_retry = 0;
        ink_refill = ink_refill || (!ink_stream->armed() && moe_cache && moe_cache->suspended() && (n_tokens == 0 || ++ink_retry % 64 == 0));
        // fork (UBLOAN): a state read gave the loan back for the -ub KV; outside a streamed prompt the KV goes back to the
        // decode rows (refill path) and the cache regrows into the rest, as after a prompt
        // only on a call where the loan stays (generation, or a chunk at the small reserve): a larger prompt call would
        // refill at the boot size; a refill that runs anyway (after a streamed prompt) covers it
        if (ink_refill || ink_stream->armed()) {
            ubloan_regrow = false;
        } else if (ubloan_regrow && moe_cache && !moe_cache->suspended() &&
                (phase == LLAMA_DECODE_PHASE_GENERATION || n_tokens <= ink_loan_rows)) {
            ubloan_regrow = false;
            ubloan_graphs_reset();
            moe_cache->suspend();
            ink_refill = true;
        }
    }
    const bool ink_armed = ink_stream && ink_stream->armed();
    // fork (CACHELOAN): one sequence (the switch to generation comes without a batch: alone when at most one sequence
    // has cells), and whether this call runs at the small reserve while the cache holds the loan (`grown`)
    auto ink_loan_alone = [&]() {
        bool loan_alone = alone;
        if (!batch && phase == LLAMA_DECODE_PHASE_GENERATION && memory) {
            int n_seq = 0;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq_max(); ++s) {
                n_seq += memory->seq_pos_max(s) >= 0 ? 1 : 0;
            }
            loan_alone = n_seq <= 1;
        }
        return loan_alone;
    };
    auto ink_loan_stays = [&](bool grown) {
        // a batch above the reserve runs in reserve-sized ubatches, which a recurrent rollback ring (last n_rs_seq + 1
        // rows in one ubatch) only allows when the reserve is larger than that; otherwise give the loan back
        const bool can_chunk = cparams.n_rs_seq == 0 || ink_loan_rows > cparams.n_rs_seq + 1;
        // ELASTIC-BOOT-UB F5(a), MCDET wins: a call above the small reserve never runs in loan-sized chunks (a cold
        // context runs it in one boot-sized ubatch, so chunking only while the loan is held made the split depend on
        // history); the loan goes back first and the call takes the cold split
        if (moe_cache_det) {
            return ink_loan_alone() && n_tokens <= ink_loan_rows;
        }
        return ink_loan_alone() && (n_tokens <= ink_loan_rows || (can_chunk && (phase == LLAMA_DECODE_PHASE_GENERATION ||
                (grown && n_tokens <= loan_cross && phase != LLAMA_DECODE_PHASE_GENERATION))));
    };
    // refill the head (HEADLOAN) and hot experts once the prompt scratch is back to its boot size and pool is trimmed
    auto ink_cache_refill = [&]() {
        const bool want_head = !ink_armed && ink_headloan && ink_headloan->is_lent() &&
                (ink_refill || n_tokens == 0 || ++ink_head_retry % 64 == 0);
        const bool want_cache = ink_refill && moe_cache != nullptr;
        if (!want_head && !want_cache) {
            return true;
        }
        if (want_head) {
            synchronize();
        }
        const int64_t t0 = ggml_time_us();
        for (ggml_backend_t backend : backend_ptrs) {
            auto dev = ggml_backend_get_device(backend);
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            using trim_fn  = size_t (*)(ggml_backend_t);
            using reset_fn = bool (*)(ggml_backend_t);
            auto reg   = ggml_backend_dev_backend_reg(dev);
            auto trim  = (trim_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim");
            auto reset = (reset_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset");
            // the temporary pool grew with the prompt ubatches: give it back before the head and banks are allocated
            if (trim && reset && reset(backend)) {
                trim(backend);
            }
        }
        for (auto & res : gf_res_prev) {
            res.reset();
        }
        gf_res_prev_active = nullptr;
        // [HEADLOAN] restore the head after prompt scratch shrink and pool trim, before CACHELOAN sizes itself
        if (want_head) {
            const int64_t t_head0 = ggml_time_us();
            if (ink_headloan->restore()) {
                LLAMA_LOG_WARN("%s: [HEADLOAN] head uploaded again in %.1f ms%s\n", __func__,
                        (ggml_time_us() - t_head0)/1000.0, ink_refill ? "" : " (retry)");
                sched_need_reserve = true;
            }
        }
        if (ink_refill) {
            ubloan_release("decode"); // fork (UBLOAN): the prompt rows go back before the cache sizes its regrow
        }
        if (!want_cache) {
            return true;
        }
        // fork (CACHELOAN): at the small reserve the cache takes the free VRAM less a decode margin
        // (LLAMA_INK_LOAN_MARGIN_MIB, default 256: the CUDA pool of decode and short-prompt chunks)
        static const size_t loan_margin_base = [] {
            const char * e = getenv("LLAMA_INK_LOAN_MARGIN_MIB");
            const long v = e && e[0] ? strtol(e, nullptr, 10) : 256;
            return (size_t) std::max(64l, v) << 20;
        }();
        // fork (SMALLFIT / --fit-target): keep fit_margin_free_mib + 128 MiB guard free at decode (+ 64 MiB vision scratch).
        // Multi-slot (-np > 1) decode reserves scale roughly linearly with slots, so reserve extra per slot above boot.
        const llama_smallfit_cfg sf = llama_smallfit_get();
        const char * mmproj_loan_env = getenv("LLAMA_MOE_CACHE_AUTO_MMPROJ_MIB");
        const size_t mmproj_scratch = (mmproj_loan_env && mmproj_loan_env[0] && atof(mmproj_loan_env) > 0.0)
                ? (size_t(64) << 20)
                : 0;
        const size_t slot_loan_extra = cparams.n_parallel > 1
                ? (size_t) (cparams.n_parallel - 1) * (size_t(640) << 20)
                : 0;
        const size_t fit_keep_bytes = cparams.fit_margin_free_mib > 0
                ? ((((size_t) cparams.fit_margin_free_mib + 128u) << 20) + mmproj_scratch)
                : 0;
        // fork (PROMPTOOM): + 512 MiB once a cut was needed (another process grabs VRAM: keep room for the prompt rows
        // and the CUDA pool beside the cache instead of cutting it again on every request)
        const size_t loan_margin = std::max(llama_smallfit_loan_margin(sf, loan_margin_base), fit_keep_bytes) +
                slot_loan_extra + prompt_oom_extra;
        auto gpu_free = [&]() {
            size_t free = 0, total = 0;
            for (ggml_backend_t backend : backend_ptrs) {
                if (backend == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
                auto dev = ggml_backend_get_device(backend);
                if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    ggml_backend_dev_memory(dev, &free, &total);
                    break;
                }
            }
            return free;
        };
        const size_t size0 = moe_cache->size();
        bool grown = false;
        bool skip_refill = false;
        size_t headroom_want = 0; // fork (ING-S1c item 1): the refill's own size when the banks were prearmed at the cap
        // fork (PLOAN): the kept bank pages count as free, as with the whole cache lent (the same resize as PLOAN off)
        const bool ploan_part = llama_ink_ploan_on() && moe_cache->partial();
        const bool defer_peer_loan = pp_warm_async ||
                (compute_peer && compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                 compute_peer->decode_phase == LLAMA_DECODE_PHASE_PROMPT);
        if (ink_loan && sched_reserve_tokens == ink_loan_rows && !defer_peer_loan) {
            pp_overlap_pending_loan = false;
            const size_t cap  = llama_moe_cache_host_expert_bytes(model) + (size_t(64) << 20);
            if (ink_swa_kv && !ink_swa_small && ink_loan_stays(false)) {
                // fork (SWA-GROW): the cells past n_swa + the loan rows go to the cache, when the loan grows with them,
                // the cache is short of its cap without them, and this call stays on the loan (no shrink-then-regrow)
                const size_t free_now = gpu_free() + (ploan_part ? moe_cache->kept_bytes() : 0);
                const size_t gain  = (size_t) (ink_swa_boot - ink_swa_dec)*ink_swa_kv->swa_cell_bytes();
                const size_t free0 = free_now + gain;
                if (std::min(cap, free_now > loan_margin ? free_now - loan_margin : 0) < cap &&
                        std::min(cap, free0 > loan_margin ? free0 - loan_margin : 0) > ink_loan_boot) {
                    ink_swa_set(true, "decode");
                }
            }
            const size_t free = gpu_free() + (ploan_part ? moe_cache->kept_bytes() : 0);
            const size_t want = std::min(cap, free > loan_margin ? free - loan_margin : 0);
            // fork (ING-S1c item 1, LLAMA_MOE_KVTAIL_HEADROOM=1, default off, under LLAMA_MOE_KVTAIL=1 and elastic KV): banks
            // sized at the cap with only `want` of them mapped; the rest are retired tail slots that a take-again maps as
            // the KV frees VRAM, with no refill. Not possible (logged by the cache when it engages): the plain `want`.
            static const bool kvtail_headroom = [] {
                const char * k = getenv("LLAMA_MOE_KVTAIL");
                const char * e = getenv("LLAMA_MOE_KVTAIL_HEADROOM");
                return k && atoi(k) == 1 && e && atoi(e) == 1;
            }();
            const bool headroom = kvtail_headroom && want > ink_loan_boot && want < cap && elastic_kv && elastic_kv->elastic_on() &&
                    !elastic_kv->elastic_paged();
            bool sized = headroom && moe_cache->resize(cap) && moe_cache->kvtail_prearm(ink_loan_boot, want);
            headroom_want = sized ? want : 0;
            // fork (PLOAN F1): a partial loan whose kept banks still fit is not rebuilt for a small grow: a resize to
            // another slot count drops the kept pages and refills every slot (VRAM jitter of one slot, or a grow of a
            // few MiB). LLAMA_INK_PLOAN_BAND_MIB (default 256) is the largest grow skipped; 0 = always resize.
            static const size_t ploan_band = [] {
                const char * e = getenv("LLAMA_INK_PLOAN_BAND_MIB");
                return (size_t) (e && e[0] ? std::max(0, atoi(e)) : 256) << 20;
            }();
            const size_t cur = moe_cache->size();
            const bool ploan_keep = !sized && ploan_part && cur > ink_loan_boot && want >= cur && want - cur <= ploan_band;
            if (ploan_keep) {
                LLAMA_LOG_WARN("%s: [CACHELOAN] PLOAN keeps %.0f MiB (want %.0f MiB, within the %zu MiB band): kept banks stay mapped\n",
                        __func__, cur/1048576.0, want/1048576.0, ploan_band >> 20);
            }
            sized = sized || ploan_keep || (want > ink_loan_boot && moe_cache->resize(want));
            if (sized) {
                grown = moe_cache->size() > ink_loan_boot;
            } else if (want < (size_t(256) << 20)) {
                skip_refill = true;
                if (ploan_part) {
                    moe_cache->suspend();
                }
            } else if (want < ink_loan_boot) {
                if (!moe_cache->resize(want)) {
                    skip_refill = true;
                    if (ploan_part) {
                        moe_cache->suspend();
                    }
                }
            } else if (!moe_cache->resize(ink_loan_boot) && moe_cache->size() > want) {
                skip_refill = true;
                if (ploan_part) {
                    moe_cache->suspend();
                }
            }
            if (!grown) {
                ink_swa_set(false, "loan not grown");
            }
            if (skip_refill) {
                LLAMA_LOG_WARN("%s: [CACHELOAN] resize %.0f -> 0 MiB (suspended; free %.0f MiB at the %u-row reserve, margin %.0f MiB)\n", __func__,
                        size0/1048576.0, free/1048576.0, ink_loan_rows, loan_margin/1048576.0);
            } else {
                LLAMA_LOG_WARN("%s: [CACHELOAN] resize %.0f -> %.0f MiB (free %.0f MiB at the %u-row reserve, margin %.0f MiB)\n", __func__,
                        size0/1048576.0, moe_cache->size()/1048576.0, free/1048576.0, ink_loan_rows, loan_margin/1048576.0);
            }
        } else if (ink_loan && defer_peer_loan) {
            if (moe_cache->size() != ink_loan_boot) {
                moe_cache->resize(ink_loan_boot);
            }
            if (sched_reserve_tokens == ink_loan_rows) {
                pp_overlap_pending_loan = true;
                LLAMA_LOG_INFO("%s: [CACHELOAN] deferring cache grow while MTP peer finishes prompt catch-up\n", __func__);
            }
        } else if (ink_loan && moe_cache->size() != ink_loan_boot) {
            moe_cache->resize(ink_loan_boot);
            LLAMA_LOG_WARN("%s: [CACHELOAN] resize %.0f -> %.0f MiB (boot size, reserve %u rows)\n", __func__,
                    size0/1048576.0, moe_cache->size()/1048576.0, sched_reserve_tokens);
        }
        // fork (REFILLPIPE): the refill goes through the streamer's pinned staging workers and copy stream (one synchronous
        // pageable copy per run of experts reached about half of PCIe). Same bytes. Default ON;
        // LLAMA_INK_REFILL_PIPE=0 = the plain copies (kill switch).
        static const bool refill_pipe = [] {
            const char * e = getenv("LLAMA_INK_REFILL_PIPE");
            return !(e && e[0]) || atoi(e) != 0;
        }();
        llama_moe_cache::uploader up;
        bool piped = false;
        if (refill_pipe && ink_stream && !ink_stream->armed()) {
            up = [this, &piped](const std::vector<llama_moe_cache::copy_op> & ops) {
                std::vector<llama_ink_stream::upload> list;
                list.reserve(ops.size());
                for (const auto & op : ops) {
                    list.push_back({ op.dst, op.offs, op.src, op.len });
                }
                const bool done = ink_stream->upload_wait(list);
                piped = piped || done;
                return done;
            };
        }
        double copy_ms = 0.0;
        bool resumed_partial = false;
        auto resume = [&]() {
            const bool part = moe_cache->partial();
            const int64_t t = ggml_time_us();
            const bool r = moe_cache->resume(up);
            copy_ms += (ggml_time_us() - t)/1000.0;
            if (r) {
                resumed_partial = part;
            }
            return r;
        };
        bool ok = !skip_refill && resume();
        if (!ok && headroom_want > 0) {
            // fork (ING-S1c item 1 rev3): the cap-sized VMM banks did not allocate. The cache disarmed and allocated nothing
            // (no cap-sized plain banks): the plain refill size, as with the flag unset, then the fallback below.
            moe_cache->resize(headroom_want);
            grown = moe_cache->size() > ink_loan_boot;
            LLAMA_LOG_WARN("%s: [KVTAIL] HEADROOM: the cap-sized banks did not allocate: refill at %.0f MiB, no headroom\n", __func__,
                    moe_cache->size()/1048576.0);
            ok = resume();
        }
        if (!ok && grown) {
            // fallback (WDDM can refuse a large allocation right after the frees): the boot size
            moe_cache->resize(ink_loan_boot);
            grown = false;
            ink_swa_set(false, "loan not grown");
            LLAMA_LOG_WARN("%s: [CACHELOAN] resize back to %.0f MiB: the grown banks did not allocate\n", __func__, moe_cache->size()/1048576.0);
            ok = resume();
        }
        if (!ok && ink_loan && !skip_refill) {
            // fork (ELASTICON): the boot size did not allocate either (another process took VRAM): a smaller cache from the
            // free VRAM less the margin, halved up to 3 times, before decode falls back to host experts for the whole cache
            // PROMPTOOM (flag on): the boot size not allocating means another process holds VRAM: keep 512 MiB more free
            // (prompt rows, CUDA pool) from now on
            static const bool oom_flag = [] { const char * e = getenv("LLAMA_PROMPT_OOM_EVICT"); return e && atoi(e) != 0; }();
            if (oom_flag) {
                prompt_oom_extra = size_t(512) << 20;
            }
            size_t target = gpu_free();
            const size_t margin_b = loan_margin + (oom_flag && loan_margin < prompt_oom_extra + loan_margin_base ? prompt_oom_extra : 0);
            target = target > margin_b ? target - margin_b : 0;
            const size_t size_b = moe_cache->size();
            for (int i = 0; i < 4 && !ok && target >= (size_t(256) << 20) && target < size_b; ++i, target /= 2) {
                ok = moe_cache->resize(target) && resume(); // the refill's own upload path (pinned staging, timed)
            }
            if (ok) {
                grown = false;
                LLAMA_LOG_WARN("%s: [CACHELOAN] refill below the boot size: %.0f MiB (boot %.0f MiB did not allocate)\n", __func__,
                        moe_cache->size()/1048576.0, ink_loan_boot/1048576.0);
            }
        }
        if (!ok) {
            ink_loan_grown   = false;
            ink_loan_regrown = false;
            ink_swa_set(false, "no refill");
            LLAMA_LOG_ERROR("%s: [INKSTREAM] no VRAM to refill the MoE cache; decode runs its experts on the host until it fits\n", __func__);
            return true;
        }
        // fork (ING-S1, LLAMA_MOE_KVTAIL=1, off by default): with elastic KV the grown part of the cache sits on VRAM the
        // KV takes back as the context fills. Its slots become tail slots: the KV then gets them back slot by slot
        // (elastic_kv_make_room) instead of through a rebuild of the whole cache. Armed before the reserve below, so every
        // graph built from here keeps to the slots that survive a give-back. False (and nothing changes) with the flag unset.
        if (grown && elastic_kv && elastic_kv->elastic_on() && !elastic_kv->elastic_paged()) {
            moe_cache->kvtail_arm(ink_loan_boot);
        }
        // the reserve above ran without the cache (its expert ops on the host): reserve again with it
        sched_need_reserve = true;
        if (grown) {
            // invariant: the reserve with the cache fits and leaves half the margin, else back to the boot size
            bool fits = true;
            try {
                sched_reserve();
                // Reserve any attached MTP peer now so its compute buffer fit is verified inside the margin below.
                if (compute_peer && compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer->sched) {
                    compute_peer->sampler_reserve_check();
                    if (compute_peer->sched_need_reserve) {
                        compute_peer->sched_reserve();
                    }
                }
            } catch (const std::exception & e) {
                LLAMA_LOG_WARN("%s: [CACHELOAN] reserve with the grown cache failed: %s\n", __func__, e.what());
                fits = false;
            }
            const size_t free = gpu_free();
            const size_t min_free_after = cparams.fit_margin_free_mib > 0 ? loan_margin : loan_margin/2;
            if (!fits || free < min_free_after) {
                moe_cache->suspend();
                moe_cache->resize(ink_loan_boot);
                grown = false;
                ink_swa_set(false, "loan not grown");
                LLAMA_LOG_WARN("%s: [CACHELOAN] resize back to %.0f MiB (free after the reserve %.0f MiB)\n", __func__,
                        moe_cache->size()/1048576.0, free/1048576.0);
                if (!resume()) {
                    ink_loan_grown   = false;
                    ink_loan_regrown = false;
                    if (compute_peer && compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                        compute_peer->sched_need_reserve = true;
                    }
                    LLAMA_LOG_ERROR("%s: [INKSTREAM] no VRAM to refill the MoE cache; decode runs its experts on the host until it fits\n", __func__);
                    return true;
                }
                sched_need_reserve = true;
                if (compute_peer && compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
                    compute_peer->sched_need_reserve = true;
                }
            } else {
                LLAMA_LOG_WARN("%s: [CACHELOAN] grown cache %.0f MiB, %.0f MiB free after the %u-row reserve\n", __func__,
                        moe_cache->size()/1048576.0, free/1048576.0, sched_reserve_tokens);
                if (sf.on) {
                    LLAMA_LOG_WARN("%s: [SMALLFIT] FIT decode: expert cache %.0f MiB (boot %.0f); free %.0f MiB after the reserve, "
                            "loan margin %.0f = line margin %.0f + guard %.0f; KV records mapped %.0f MiB%s; window cache %u cells\n",
                            __func__, moe_cache->size()/1048576.0,
                            ink_loan_boot/1048576.0, free/1048576.0, loan_margin/1048576.0, sf.margin_mib, sf.guard_mib,
                            elastic_kv ? elastic_kv->elastic_mapped()/1048576.0 : 0.0, elastic_kv ? " (elastic)" : " (all, not elastic)",
                            ink_swa_kv ? (ink_swa_small ? ink_swa_dec : ink_swa_boot) : 0u);
                }
            }
        }
        ink_loan_grown   = grown;
        ink_loan_regrown = false; // fork (ING-S1c): a refill sizes the loan itself
        const double ms = (ggml_time_us() - t0)/1000.0;
        ink_loan_refill_ms = ink_loan_refill_ms > 0 ? 0.5*(ink_loan_refill_ms + ms) : ms;
        LLAMA_LOG_WARN("%s: [INKSTREAM] MoE cache refilled in %.1f ms (bank alloc + copies %.1f ms%s)\n", __func__, ms, copy_ms,
                piped ? ", staged pipe" : "");
        if (llama_ink_ploan_on()) {
            int32_t n_up = 0, n_filled = 0;
            size_t bytes = 0;
            double map_ms = 0.0;
            moe_cache->last_resume(&n_up, &n_filled, &bytes, &map_ms);
            LLAMA_LOG_WARN("%s: [PLOAN] refill %d of %d slots (%.0f MiB) in %.1f ms, %.1f ms of it %s (%s)\n", __func__, n_up,
                    n_filled, bytes/1048576.0, copy_ms, map_ms, resumed_partial ? "page remap" : "bank alloc",
                    resumed_partial ? "partial: the kept slots stayed" : "full");
        }
        return true;
    };
    // fork: n_tokens contains only the incoming rows after prompt-cache reuse.
    uint32_t rows = 512;
    // fork VRAMFIT: writing-phase scratch is 16 rows instead of 512 (LLAMA_DECODE_SCRATCH_ROWS=N, 1..512;
    // 0 turns it off). Home set of three 2026-10-22: 80.43 / 86.53 / 80.26 tok/s with reserve 1024.
    // Only the explicit return to writing (n_tokens == 0, after every allocation exists) shrinks to N; writing
    // batches of at most N rows then keep it, and any larger batch grows back to the normal rows through the
    // usual borrow from the expert cache. Startup warmup batches never shrink it. 0 or unset keeps 512.
    static const uint32_t decode_rows = [] {
        const char * text = getenv("LLAMA_DECODE_SCRATCH_ROWS");
        const long value = text && text[0] ? strtol(text, nullptr, 10) : 16;
        return value > 0 && value <= 512 ? (uint32_t) value : 0u;
    }();
    // fork Q418 (UBKEEP): LLAMA_UB_KEEP unset = keep the owned prompt reserve through decode for a model without
    // experts (no expert cache wants the memory back); 1 = any model, 0 = off. HOME 3090 Ti P76 24dense, 3K prompt +
    // 16-token reply: RC21 29.9 tok/s (shrink + regrow per request) vs v0.7.5.2 105.6, LLAMA_UB_KEEP=1 102.0.
    static const int ub_keep_env = [] {
        const char * e = getenv("LLAMA_UB_KEEP");
        return e && e[0] ? (e[0] == '1' ? 1 : 0) : -1;
    }();
    bool ub_keep = false;
    if (ub_keep_env >= 0) {
        ub_keep = (ub_keep_env == 1);
    } else if (model.hparams.n_expert == 0) {
        if (small_card_vram_cache < 0) {
            bool small_card_vram = false;
            for (ggml_backend_t backend : backend_ptrs) {
                if (backend == backend_tsplit_sampler) {
                    continue;
                }
                auto dev = ggml_backend_get_device(backend);
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                    continue;
                }
                size_t free_b = 0, total_b = 0;
                ggml_backend_dev_memory(dev, &free_b, &total_b);
                if (total_b > 0 && total_b < ((size_t) 16u << 30)) {
                    small_card_vram = true;
                    break;
                }
            }
            small_card_vram_cache = small_card_vram ? 1 : 0;
        }
        ub_keep = (small_card_vram_cache == 0);
    }
    // fork F1 (V07QW): a short single-sequence prompt on the target (a chat or agent follow-up after a long turn)
    // keeps the writing scratch and runs as ceil(n / decode_rows) writing-sized ubatches through the expert cache,
    // the same path a follow-up of at most decode_rows tokens already takes. Growing to 512 rows for it lent cache
    // memory, ran the call on streamed host experts and refilled the cache after it: 14.5 s for 17 tokens and
    // 20.6 s for 25 tokens after a 100K turn, against 0.12 s for 16 tokens. LLAMA_SMALL_PROMPT_ROWS=N (0..3072,
    // default 512) is the largest such call; 0 restores the old grow. Only while device expert dispatch is active
    // (b1_cache_device_prepare reported ready > 0 and no prepare is pending): without it 16-row expert nodes take
    // the host-copy path (a fresh server stalled on a 1000-row first prompt kept at 16 rows), so the call grows.
    static const uint32_t small_rows = [] {
        const char * text = getenv("LLAMA_SMALL_PROMPT_ROWS");
        const long value = text && text[0] ? strtol(text, nullptr, 10) : 512;
        return value >= 0 && value <= 3072 ? (uint32_t) value : 512u;
    }();
    // fork V07QW A7: while the tables are pending, only calls up to LLAMA_PENDING_PUBLISH_ROWS (17..3072, default
    // 256) keep the writing scratch. Above it the grow to 512 rows is faster than 16-row chunks: after a 100K turn
    // 512 rows took 4.08 s kept small against 2.99 s grown, 100 rows 1.07 s against 2.36 s (lines cross near 320).
    static const uint32_t pending_rows = [] {
        const char * text = getenv("LLAMA_PENDING_PUBLISH_ROWS");
        const long value = text && text[0] ? strtol(text, nullptr, 10) : 256;
        return value >= 17 && value <= 3072 ? (uint32_t) value : 256u;
    }();
    // The helper (MTP) shares the target compute buffer: its catch-up for the same call keeps writing-sized ubatches
    // too while the target is at writing size, so it fits the existing buffer instead of growing it outside the cache.
    // fork (SURGE-PROMPT, F1 for Inkling with resident experts, 24ink): LLAMA_INK_SMALL_PROMPT_ROWS=N (17..3072, unset or
    // 0 = off). A single-sequence follow-up of decode_rows+1..N rows on an Inkling 2 context with no host experts (no MoE
    // cache, no streamer) keeps the writing scratch and runs as decode_rows-row ubatches, instead of growing the scratch
    // to 512+ rows (a full re-reserve of the prompt graph and compute buffer) and shrinking it again when the reply
    // starts. Same kernels as a verify round of that width; batch-split rounding only.
    static const uint32_t ink_small_rows = [] {
        const char * text = getenv("LLAMA_INK_SMALL_PROMPT_ROWS");
        const long value = text && text[0] ? strtol(text, nullptr, 10) : 0;
        return value >= 17 && value <= 3072 ? (uint32_t) value : 0u;
    }();
    const bool ink_small_prompt = ink_small_rows && decode_rows && alone && !moe_cache && !ink_stream &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && phase != LLAMA_DECODE_PHASE_GENERATION &&
            (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP) &&
            sched_reserve_tokens <= decode_rows && n_tokens > decode_rows && n_tokens <= ink_small_rows;
    static std::atomic<int> ink_small_logged{-1};
    if (ink_small_prompt && llama_log_once(ink_small_logged)) {
        LLAMA_LOG_WARN("%s: [INKSMALLPROMPT] follow-ups of %u..%u rows keep the %u-row writing scratch (LLAMA_INK_SMALL_PROMPT_ROWS)\n",
                __func__, decode_rows + 1, ink_small_rows, decode_rows);
    }
    static const uint32_t mtp_rows = [] {
        const char * text = getenv("LLAMA_MTP_SCRATCH_ROWS");
        const long value = text && text[0] ? strtol(text, nullptr, 10) : 8; // default 8; =0 turns it off
        return value > 0 && value <= 16 ? (uint32_t) value : 0u;
    }();
    const uint32_t mtp_keep_rows = mtp_rows && mtp_rows < decode_rows ? mtp_rows : decode_rows;
    const bool can_chunk_mtp = cparams.n_rs_seq == 0 || mtp_keep_rows > cparams.n_rs_seq + 1;
    const uint32_t peer_loan_cap = compute_peer && compute_peer->ink_loan
        ? (compute_peer->ink_loan_grown && !compute_peer->moe_cache_det && small_rows > 0
            ? std::max<uint32_t>(compute_peer->ink_loan_rows, std::min(small_rows, compute_peer->ink_loan_cross(small_rows)))
            : std::max<uint32_t>(decode_rows, compute_peer->ink_loan_rows))
        : 0u;
    const bool peer_loan_small = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer != nullptr && alone &&
        compute_peer->ink_loan && !compute_peer->moe_cache_det && can_chunk_mtp &&
        n_tokens > mtp_keep_rows && n_tokens <= peer_loan_cap &&
        sched_reserve_tokens <= mtp_keep_rows &&
        compute_peer->sched_reserve_tokens <= std::max(decode_rows, compute_peer->ink_loan_rows) &&
        ((compute_peer->b1_cache_device_active.load(std::memory_order_acquire) &&
          !compute_peer->b1_cache_device_pending.load(std::memory_order_acquire)) ||
         compute_peer->moe_cache != nullptr);
    // MCDET: the drafter's short-prompt check ignores the main context's cache loan (a held loan must not change the split)
    const bool small_prompt = ink_small_prompt || peer_loan_small || (decode_rows && small_rows && alone &&
            sched_reserve_tokens <= decode_rows && n_tokens > decode_rows && n_tokens <= small_rows &&
            ((cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
              (b1_cache_device_pending.load(std::memory_order_acquire) ? b1_pending_publish_enabled() && n_tokens <= pending_rows
                                                                       : b1_cache_device_active.load(std::memory_order_acquire))) || // pending: decode() publishes
             (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer && can_chunk_mtp &&
              ((compute_peer->b1_cache_device_active.load(std::memory_order_acquire) &&
                !compute_peer->b1_cache_device_pending.load(std::memory_order_acquire)) ||
               compute_peer->moe_cache != nullptr) &&
              compute_peer->sched_reserve_tokens <=
                    std::max(decode_rows, compute_peer->ink_loan_grown && !compute_peer->moe_cache_det ? compute_peer->ink_loan_rows : 0u))));
    static std::atomic<int> small_logged{-1};
    if (decode_rows && small_rows && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && llama_log_once(small_logged)) {
        LLAMA_LOG_INFO("%s: short prompts of %u..%u rows keep the %u-row writing scratch (LLAMA_SMALL_PROMPT_ROWS)\n",
                __func__, decode_rows + 1, small_rows, decode_rows);
    }
    const bool mtp_peer_cache = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer != nullptr &&
            (compute_peer->moe_cache != nullptr || compute_peer->ink_loan);
    const bool mtp_shrink_decode = phase == LLAMA_DECODE_PHASE_GENERATION && mtp_peer_cache && alone &&
            n_tokens <= mtp_keep_rows;
    if (decode_rows && (n_tokens == 0 || small_prompt || mtp_shrink_decode ||
            (sched_reserve_tokens <= decode_rows && n_tokens <= decode_rows))) {
        rows = decode_rows;
        // fork ROUNDPREP: LLAMA_MTP_SCRATCH_ROWS=N (1..16; default 8; 0 = off) gives the helper (MTP guesser) a
        // smaller writing scratch than the target's. At 16 rows the helper's attention is past the fused route's
        // 8-row limit, so its reserve sizes the generic route, which keeps 16-bit copies of the whole helper
        // history behind the output (216 MiB at 110,784 cells). Writing batches never exceed 8 helper rows
        // (catch-up is at most the accepted guesses + 1), and those run the fused route at any reserve, so the
        // kernels and the words are the same; only the scratch size changes. A larger writing batch (two users)
        // grows back to the normal writing rows above.
        if (mtp_rows && mtp_rows < decode_rows && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                (n_tokens == 0 || mtp_shrink_decode ||
                 (sched_reserve_tokens <= mtp_rows && (n_tokens <= mtp_rows || peer_loan_small || small_prompt)))) {
            rows = mtp_rows;
        }
    }
    if (alone && n_tokens > 512 && cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT &&
            decode_phase == LLAMA_DECODE_PHASE_PROMPT) {
        // fork: a large parent prompt submits bounded draft handoff pieces.
        rows = std::min(cparams.n_ubatch, std::max(n_tokens, sched_reserve_tokens));
        if (g_pp_overlap_active.load(std::memory_order_acquire) > 0) {
            rows = std::min(rows, pp_overlap_rows()); // PP-1: the refill owns the rest of the card
        }
    } else if (ubdefault && single_seq_batch && dynamic_ubatch && sched_cache_mode == 0 && !moe_cache && n_tokens > 512 &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !b1_cache_device_active) {
        // fork UBDEFAULT: without an expert cache any single-sequence prompt above 512 rows runs at its own size
        // (rounded up to 512) up to the ceiling — even when other slots already hold KV cells (multi-user prefill);
        // ub_fit_rows below strictly bounds rows to free VRAM / ceiling.
        // fork Q418 (UBTOP): with the keep on, ask for the ceiling instead, so one owned reserve serves every prompt and
        // reply: each new size cost a full re-reserve (0.35-0.7 s; P76 cold 1,023 / 1,165 / 2,044-token reads 1151 /
        // 1016 / 1139 tok/s vs 1903 / 1773 / 1895 in v0.7.5.2). The exact fit still steps down near full context.
        rows = std::min(cparams.n_ubatch, std::max(ub_keep ? cparams.n_ubatch : GGML_PAD(n_tokens, 512u), sched_reserve_tokens));
    } else if (alone && n_tokens > 3072) {
        rows = n_tokens < 16384 ? std::min(2048u, n_tokens) : std::min(cparams.n_ubatch, n_tokens);
        // fork INKPF3: an Inkling 2 server batch of 4096 (-b/-ub 4096) ran as 2048-row ubatches under the rule above
        // (only batches of >= 16384 tokens reach n_ubatch). LLAMA_INK_PROMPT_ROWS=N lets an Inkling batch run at up to
        // N rows (still capped by n_ubatch and the dynamic ceiling below); 0 or unset = the rule above.
        static const uint32_t ink_rows = [] {
            const char * text = getenv("LLAMA_INK_PROMPT_ROWS");
            const long value = text && text[0] ? strtol(text, nullptr, 10) : 0;
            return value > 0 && value <= 16384 ? (uint32_t) value : 0u;
        }();
        if (ink_rows && (model.arch == LLM_ARCH_INKLING2 || model.arch == LLM_ARCH_INKLING2_LOOP) &&
                cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !b1_cache_device_active) {
            // only ever raises rows (never below the rule above); no expert-cache borrow on small cards
            rows = std::max(rows, std::min({cparams.n_ubatch, ink_rows, std::max(GGML_PAD(n_tokens, 512u), sched_reserve_tokens)}));
        }
    } else if (alone && dynamic_ubatch && rows == 512 && n_tokens > 512 && model.hparams.swa_type != LLAMA_SWA_TYPE_NONE &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !b1_cache_device_active && swa_full_rows_enabled(model.arch)) {
        // fork INKPREFILL: the SWA cache is sized n_swa + n_ubatch, so 512-row pieces of a server batch still attend
        // over all n_swa + n_ubatch cells (Inkling 2 Mini at ub 2048: 3,072 cells, not 1,536) and pay that mask and
        // attention work twice. Run the batch at its own size up to n_ubatch; the dynamic ceiling below still caps it.
        // 32K cold prefill, 3090, fused mask: 1,763 tok/s at 512 rows vs 2,226 at 2,048. LLAMA_LADDER_SWA_ROWS=0 off.
        // Rounded up to 512 and never below the current reserve, so a batch tail or a follow-up does not re-reserve;
        // not while the expert cache is live (a bigger scratch would borrow from it: small cards with offload).
        rows = std::min(cparams.n_ubatch, std::max(GGML_PAD(n_tokens, 512u), sched_reserve_tokens));
    }
    rows = std::min(rows, cparams.n_ubatch);
    if (ubdefault && dynamic_ubatch && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            g_pp_overlap_active.load(std::memory_order_acquire) == 0 && compute_peer != nullptr &&
            compute_peer->sched_reserve_ubfit && compute_peer->sched_reserve_tokens >= 256 &&
            compute_peer->decode_phase != LLAMA_DECODE_PHASE_GENERATION) {
        // Stay within the donor's fitted prompt rung so MTP reuses donor_arena instead of
        // allocating a larger private compute buffer when ub_fit_rows stepped the target down.
        rows = std::min(rows, compute_peer->sched_reserve_tokens);
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer != nullptr && compute_peer->ub_loan_active &&
            compute_peer->ub_peer_rows > 0) {
        // fork (UBPEER): while the target's compute is in the KV-tail loan this helper runs on its own buffer, which the
        // loan check sized at ub_peer_rows: stay there (larger prompt pieces run in several ubatches)
        rows = std::min(rows, compute_peer->ub_peer_rows);
    }
    if (ink_rows_cap && !ink_armed) {
        rows = std::min(rows, 512u);
    }
    if (ink_swa_small && !ink_armed && !ink_loan_grown && !ink_refill && n_tokens > ink_loan_rows) {
        // fork (SWA-GROW): the loan went back without the window cache (the elastic KV shrank the cache) and this call
        // may need more cells than the decode size
        ink_swa_set(false, "loan returned");
    }
    if (ink_loan && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !ink_armed && (ink_refill || ink_loan_grown)) {
        // fork (CACHELOAN): the refill call and, while the cache holds the loan, decode and short single-sequence prompts
        // (up to the crossover) run at the small reserve; anything else first gives the loan back (boot size)
        // the switch to generation (set_decode_phase) comes without a batch: alone when at most one sequence has cells
        const bool loan_alone = ink_loan_alone();
        if (ink_loan_stays(ink_loan_grown)) {
            rows = ink_loan_rows;
            if (n_tokens > ink_loan_rows && phase != LLAMA_DECODE_PHASE_GENERATION) {
                ink_loan_chunk_t0 = ggml_time_us();
                ink_loan_chunk_n  = (n_tokens + ink_loan_rows - 1) / ink_loan_rows;
                LLAMA_LOG_INFO("%s: [CACHELOAN] %u-token prompt in %u chunks of %u rows through the cache\n", __func__,
                        n_tokens, ink_loan_chunk_n, ink_loan_rows);
            }
        } else if (ink_loan_grown) {
            // fork (ING-S1c item 4 rev2, LLAMA_MOE_KVTAIL_REGROW=1): a loan that came back by a REGROW take-again goes back
            // the way it came: its tail slots retire down to the floor (unmap only, no suspend, no resize, no re-upload).
            // Anything short of the boot size: the old shrink. rev5: UNTESTED, reached only when the streamer does not arm
            // for this prompt (ink_stream_take returned false: the SWAGROW window or the expert slots did not allocate; or
            // the streamer is off after 2 failures / not ok). A prompt above the
            // crossover alone otherwise goes through ink_stream_take (whole cache lent, the refill resets the loan), and
            // several sequences have no elastic KV, so no REGROW. Not a speed path; kept as that fallback's cheaper give-back.
            if (ink_loan_regrown && moe_cache && !moe_cache->suspended() && moe_cache->kvtail_droppable() > 0) {
                const size_t size0 = moe_cache->size();
                const int64_t t0 = ggml_time_us();
                synchronize(); // rev3: as elastic_kv_make_room: no graph in flight reads a slot that goes
                moe_cache->kvtail_drop(moe_cache->kvtail_droppable());
                if (moe_cache->size() <= ink_loan_boot) {
                    ink_loan_grown = false;
                    ink_swa_set(false, "loan returned (REGROW tail)");
                    sched_need_reserve = true;
                    LLAMA_LOG_WARN("%s: [KVTAIL] REGROW give-back: %.0f -> %.0f MiB by retiring tail slots in %.1f ms (no re-upload)\n",
                            __func__, size0/1048576.0, moe_cache->size()/1048576.0, (ggml_time_us() - t0)/1000.0);
                }
            }
            ink_loan_regrown = false;
            if (ink_loan_grown) {
                ink_loan_shrink(loan_alone ? (phase == LLAMA_DECODE_PHASE_GENERATION ? "verify batch above decode reserve" :
                        "prompt above the crossover, streamer off") : "shared slots");
            }
        }
    }
    if (ink_armed && n_tokens > 32) {
        // fork (INKSTREAM): each ubatch streams every visit's experts once, so the larger the ubatch the fewer bytes
        // per token. Rounded up to 512 and never below the current reserve (a batch tail keeps the scratch); the
        // dynamic ceiling below still gives rows back when the card runs short.
        rows = std::min(cparams.n_ubatch, std::max(GGML_PAD(n_tokens, 512u), sched_reserve_tokens));
    }
    // fork: packed prefill grows single-layer graphs, not a full-model MoE graph.
    const char * packed = getenv("LLAMA_B1_FFN");
    // the single-layer graphs below need B1, which needs one GPU
    const bool one_gpu = model.n_devices() <= 1;
    if (one_gpu && !ink_armed && alone && n_tokens >= 16384 && packed && packed[0] == '1' &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && model.arch == LLM_ARCH_QWEN4EXP &&
            loras->empty() && model.exl3_sides.empty() && model.hadamard_inverses.empty() && model.n_layer_loop_slots == 0) {
        rows = std::min(512u, cparams.n_ubatch);
        b1_ffn_scratch_active = true;
    }
    const char * layer_reserve = getenv("LLAMA_B1_LAYER_RESERVE");
    const char * layer_major = getenv("LLAMA_B1");
    if (one_gpu && !ink_armed && !b1_ffn_scratch_active && alone && n_tokens >= 16384 && layer_reserve && layer_reserve[0] == '1' &&
            layer_major && layer_major[0] == '1' && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            model.arch == LLM_ARCH_QWEN4EXP && loras->empty() && model.exl3_sides.empty() &&
            model.hadamard_inverses.empty() && model.n_layer_loop_slots == 0) {
        rows = std::min(512u, cparams.n_ubatch);
        b1_layer_scratch_active = true;
    }
    if (dynamic_ubatch && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            !b1_ffn_scratch_active && !b1_layer_scratch_active) {
        const bool prompt = phase == LLAMA_DECODE_PHASE_PROMPT ||
                (phase == LLAMA_DECODE_PHASE_UNKNOWN && n_tokens > std::max(64u, cparams.n_seq_max));
        int64_t & deadline = prompt ? dynamic_ubatch_pp_check_us : dynamic_ubatch_decode_check_us;
        const int64_t now = ggml_time_us();
        if (!dynamic_ubatch_rows) {
            dynamic_ubatch_rows = 256;
            while (dynamic_ubatch_rows < 4096 && dynamic_ubatch_rows * 2 <= cparams.n_ubatch) {
                dynamic_ubatch_rows *= 2;
            }
        }
        // fork UBDEFAULT: without an expert cache each prompt reserve is sized exactly (ub_fit_rows below: free
        // memory, then the KV-tail loan, then the next rung down), so the ceiling stays put and this free-memory
        // heuristic only runs where the expert cache shares the card (small cards, unchanged).
        // fork: LLAMA_UB_LADDER_TARGET (default off; =1 turns it on; measured neutral at the gate). A prompt check sizes the return from
        // the rows this call asks for (capped by the ceiling), not the ceiling itself: a short call (the 505-token
        // server warmup asks 512 rows) no longer halves the ceiling before the first long prompt. A call that would
        // grow the scratch past its reserve is checked at once, not at the next 2 s deadline.
        static const bool target_on = [] { const char * e = getenv("LLAMA_UB_LADDER_TARGET"); return e && e[0] && atoi(e) != 0; }();
        static const bool hold = [] { const char * e = getenv("LLAMA_UB_LADDER_HOLD"); return !e || !e[0] || atoi(e) != 0; }();
        const uint32_t want = rows;
        const bool target = target_on && hold && prompt;
        // the rows a prompt check sizes the return for: the ceiling, or (TARGET) this call's rows under it
        const uint32_t sized = target ? std::min(dynamic_ubatch_rows, std::max(want, 1u)) : dynamic_ubatch_rows;
        uint32_t call_cap = UINT32_MAX; // TARGET only: this call's rows cap (the ceiling itself is applied below)
        if ((!ubdefault || sched_cache_mode != 0) && (now >= deadline || (target && sched_reserve_tokens && sized > sched_reserve_tokens))) {
            deadline = now + (prompt ? 2000000 : 10000000);
            bool cut = false;
            bool grow = true;
            bool gpu = false;
            bool low_any = false;
            double cut_free = 0.0, cut_need = 0.0;
            uint32_t cut_alloc = 0;
            const uint32_t next = std::min(std::min(cparams.n_ubatch, 4096u), dynamic_ubatch_rows * 2);
            // fork: LLAMA_UB_LADDER_HOLD (default on). The 2 GiB margin gates growth only: rows that the last prompt
            // reserve already held fit again, so a big -c that leaves less than the margin free (262K: 1.3 GiB) no
            // longer halves the prompt rows to 256 (-30% prompt at 100K fill). A cut needs free < floor (512 MiB, or
            // the small-card margin), or a return to the ceiling that would not fit in free - floor, sized from the
            // last prompt reserve (not the 16-row writing scratch). Writing-phase checks never cut. =0 restores the
            // old cut at the full margin.
            if (hold && dynamic_ubatch_pp_bytes.size() != backend_ptrs.size()) {
                dynamic_ubatch_pp_bytes.assign(backend_ptrs.size(), 0);
            }
            auto gpu_floors = [&](size_t total, size_t & out_margin, size_t & out_shrink_floor, size_t & out_grow_floor) {
                const size_t card_limit = (size_t) 23552 << 20;
                const size_t cap_guard  = (total > card_limit && total <= ((size_t) 26u << 30))
                    ? (total - card_limit + (size_t(64) << 20)) : 0;
                const size_t fit_guard  = cparams.fit_margin_free_mib > 0 ? ((size_t) cparams.fit_margin_free_mib << 20) : 0;
                const size_t base_margin = total >= (size_t(16) << 30) ? size_t(2) << 30 : size_t(64) << 20;
                out_margin       = std::max(base_margin, std::max(cap_guard, fit_guard));
                out_shrink_floor = std::max(std::min(base_margin, size_t(512) << 20), cap_guard);
                out_grow_floor   = std::max(out_shrink_floor, fit_guard);
            };
            auto cand_need_bytes = [&](size_t bi, uint32_t cand_rows, uint32_t allocated, size_t bytes, bool use_target) -> double {
                double need = double(bytes) * (cand_rows - std::min(cand_rows, allocated)) / allocated;
                if (dynamic_ubatch_pp_rows > 0 && dynamic_ubatch_pp_bytes[bi] > 0) {
                    const double pp = double(dynamic_ubatch_pp_bytes[bi]) *
                            std::max(1.0, double(cand_rows) / dynamic_ubatch_pp_rows);
                    need = std::max(0.0, pp - double(bytes));
                    if (use_target && cand_rows < dynamic_ubatch_pp_rows && allocated < cand_rows && pp > double(bytes)) {
                        need = (pp - double(bytes)) * (cand_rows - allocated) / (dynamic_ubatch_pp_rows - allocated);
                    }
                }
                return need;
            };
            for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
                if (backend_ptrs[bi] == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
                auto backend = backend_ptrs[bi];
                auto dev = ggml_backend_get_device(backend);
                if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
                gpu = true;
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                size_t margin = 0, shrink_floor = 0, grow_floor = 0;
                gpu_floors(total, margin, shrink_floor, grow_floor);
                // fork: budget from allocated rows, which may be writing-sized after a turn.
                const size_t bytes = ggml_backend_sched_get_buffer_size(sched.get(), backend);
                const uint32_t allocated = std::max(1u, sched_reserve_tokens ? sched_reserve_tokens : cparams.n_ubatch);
                const double extra = double(bytes) * (next - std::min(next, allocated)) / allocated;
                const double current_extra = double(bytes) *
                        (dynamic_ubatch_rows - std::min(dynamic_ubatch_rows, allocated)) / allocated;
                if (!hold) {
                    cut = cut || free < margin;
                    cut = cut || (dynamic_ubatch_rows > allocated &&
                            current_extra + margin + (size_t(64) << 20) >= double(free));
                } else if (prompt) {
                    const double need = cand_need_bytes(bi, sized, allocated, bytes, target);
                    const bool low = free < shrink_floor;
                    const bool over = sized > allocated && (free < grow_floor || need + grow_floor >= double(free));
                    if ((low || over) && !cut) {
                        cut_free = double(free); cut_need = need; cut_alloc = allocated;
                    }
                    low_any = low_any || low;
                    cut = cut || low || over;
                }
                grow = grow && free > margin && extra + (size_t(64) << 20) < double(free - margin);
            }
            // Before cutting the dynamic prompt ceiling on a prompt transition, trim idle CUDA pool memory once
            // so cached temporaries from a prior turn's decode/prefill never cause a permanent Turn-2+ ub drop.
            if (gpu && !ink_armed && cut && prompt) {
                bool synced = false;
                bool trimmed_any = false;
                for (auto backend : backend_ptrs) {
                    if (backend == backend_tsplit_sampler) { continue; }
                    auto dev = ggml_backend_get_device(backend);
                    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
                    auto reg   = ggml_backend_dev_backend_reg(dev);
                    auto reset = (bool (*)(ggml_backend_t))   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_graph_reset");
                    auto trim  = (size_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_pool_trim");
                    if (reset && trim) {
                        if (!synced) {
                            synced = true;
                            synchronize();
                            detach_compute_borrower();
                            for (auto & res : gf_res_prev) { if (res) { res->reset(); } }
                            gf_res_prev_active = nullptr;
                        }
                        if (reset(backend) && trim(backend) > 0) {
                            trimmed_any = true;
                        }
                    }
                }
                if (trimmed_any) {
                    cut = false;
                    low_any = false;
                    grow = true;
                    cut_free = 0.0; cut_need = 0.0; cut_alloc = 0;
                    for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
                        if (backend_ptrs[bi] == backend_tsplit_sampler) { continue; }
                        auto backend = backend_ptrs[bi];
                        auto dev = ggml_backend_get_device(backend);
                        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
                        size_t free = 0, total = 0;
                        ggml_backend_dev_memory(dev, &free, &total);
                        size_t margin = 0, shrink_floor = 0, grow_floor = 0;
                        gpu_floors(total, margin, shrink_floor, grow_floor);
                        const size_t bytes = ggml_backend_sched_get_buffer_size(sched.get(), backend);
                        const uint32_t allocated = std::max(1u, sched_reserve_tokens ? sched_reserve_tokens : cparams.n_ubatch);
                        const double current_extra = double(bytes) *
                                (dynamic_ubatch_rows - std::min(dynamic_ubatch_rows, allocated)) / allocated;
                        const double extra = double(bytes) * (next - std::min(next, allocated)) / allocated;
                        if (!hold) {
                            cut = cut || free < margin;
                            cut = cut || (dynamic_ubatch_rows > allocated &&
                                    current_extra + margin + (size_t(64) << 20) >= double(free));
                        } else {
                            const double need = cand_need_bytes(bi, sized, allocated, bytes, target);
                            const bool low = free < shrink_floor;
                            const bool over = sized > allocated && (free < grow_floor || need + grow_floor >= double(free));
                            if ((low || over) && !cut) {
                                cut_free = double(free); cut_need = need; cut_alloc = allocated;
                            }
                            low_any = low_any || low;
                            cut = cut || low || over;
                        }
                        grow = grow && free > margin && extra + (size_t(64) << 20) < double(free - margin);
                    }
                }
            }
            const uint32_t previous = dynamic_ubatch_rows;
            const uint32_t min_rows = std::max(256u, cparams.n_seq_max);
            auto rows_within_floors = [&](uint32_t cand_rows, bool use_target) -> bool {
                for (size_t bi = 0; bi < backend_ptrs.size(); ++bi) {
                    if (backend_ptrs[bi] == backend_tsplit_sampler) { continue; }
                    auto backend = backend_ptrs[bi];
                    auto dev = ggml_backend_get_device(backend);
                    if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
                    size_t free = 0, total = 0;
                    ggml_backend_dev_memory(dev, &free, &total);
                    size_t margin = 0, shrink_floor = 0, grow_floor = 0;
                    gpu_floors(total, margin, shrink_floor, grow_floor);
                    const size_t bytes = ggml_backend_sched_get_buffer_size(sched.get(), backend);
                    const uint32_t allocated = std::max(1u, sched_reserve_tokens ? sched_reserve_tokens : cparams.n_ubatch);
                    if (!hold) {
                        const double extra_c = double(bytes) * (cand_rows - std::min(cand_rows, allocated)) / allocated;
                        if (free < margin || (cand_rows > allocated && extra_c + margin + (size_t(64) << 20) >= double(free))) {
                            return false;
                        }
                    } else if (prompt) {
                        if (free < shrink_floor) {
                            return false;
                        }
                        if (cand_rows > allocated) {
                            const double need = cand_need_bytes(bi, cand_rows, allocated, bytes, use_target);
                            if (free < grow_floor || need + grow_floor >= double(free)) {
                                return false;
                            }
                        }
                    }
                }
                return true;
            };
            if (gpu && ink_armed) {
                // fork (INKSTREAM): pick the largest power-of-two ceiling that fits outright instead of one halving
                // per check (one halving left a 2048 -> 1024 step that overran an 8 GB card by ~190 MiB). Besides the
                // linear compute-buffer growth, mul_mat_id takes its gathered rows (expert inputs, gate_up and down
                // outputs, f32, top-k per token) from the CUDA pool at compute time, outside the reserved buffer:
                // charged for any ceiling above the current reserve, with 25% slack.
                const auto & hp = model.hparams;
                uint32_t ff_max = 0;
                for (uint32_t il = 0; il < hp.n_layer(); ++il) { ff_max = std::max(ff_max, hp.n_ff_exp(il)); }
                const double per_row = 1.25 * 4.0 * hp.n_expert_used_max() * (hp.n_embd + 3.0 * ff_max);
                const uint32_t allocated = std::max(1u, sched_reserve_tokens ? sched_reserve_tokens : cparams.n_ubatch);
                uint32_t pick = 512;
                double log_free = 0.0, log_need = 0.0; // the smallest ceiling above 512 that was tried
                // [RUNG] LLAMA_INK_STREAM_RUNG=N or HI:LO (multiples of 128, 128..2048; unset/0 = halving): the ceilings
                // step down by N rows (HI above 1024 rows, LO at or below), so a card whose free VRAM sits between two
                // powers of two (8 GB with the head lent: 1,536) streams fewer bytes per prompt token. Hysteresis
                // (LLAMA_INK_STREAM_HOLD=N checks, default 8, 0 = off): a rise needs one more step of bytes spare; a
                // lowered ceiling holds N checks or until free VRAM rises by more than one step.
                const uint32_t rung_hi = ink_rung_env(0), rung_lo = ink_rung_env(1), rung_hold = ink_rung_env(2);
                auto step_of = [&](uint32_t r) { return r > 1024 ? rung_hi : rung_lo; };
                auto next_of = [&](uint32_t r) { return r > 1024 ? (r > 1024 + rung_hi ? r - rung_hi : 1024u) : (r > 512 + rung_lo ? r - rung_lo : 512u); };
                const uint32_t prev_rows = dynamic_ubatch_rows;
                const bool first_pick = ink_rung_changes == 0; // the take resets the ceiling to the top: its first cut arms no hold
                double free_min = 1e30, step_bytes = 0.0;
                // fork (PLOAN): the kept bank pages count as free (the ceiling of the whole cache lent); what they
                // block is given back when the reserve or its pool rows do not fit (below)
                const size_t ploan_kept = llama_ink_ploan_on() && moe_cache && moe_cache->partial() ? moe_cache->kept_bytes() : 0;
                for (uint32_t r = std::min(cparams.n_ubatch, 4096u); r > 512; r = rung_hi ? next_of(r) : r / 2) {
                    bool fits = true, fits_bare = true;
                    for (auto backend : backend_ptrs) {
                        if (backend == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
                        auto dev = ggml_backend_get_device(backend);
                        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
                        size_t free = 0, total = 0;
                        ggml_backend_dev_memory(dev, &free, &total);
                        free += ploan_kept;
                        const double fit_margin = cparams.fit_margin_free_mib > 0 ? double((size_t) cparams.fit_margin_free_mib << 20) : 0.0;
                        const double margin = std::max(double(total >= (size_t(16) << 30) ? size_t(2) << 30 : size_t(64) << 20), fit_margin) +
                                double(size_t(64) << 20);
                        const double bytes = double(ggml_backend_sched_get_buffer_size(sched.get(), backend));
                        const double sb = rung_hi ? (bytes / allocated + per_row) * step_of(r) : 0.0; // one step's bytes
                        free_min = std::min(free_min, double(free));
                        if (r > prev_rows) { step_bytes = sb; } // ends as the step just above the current ceiling
                        if (r > allocated) {
                            const double spare = rung_hi && rung_hold && r > prev_rows && !first_pick ? sb : 0.0;
                            // fork (UBLOAN): a ceiling above the rows the KV holds also pays for its growth
                            log_free = double(free); log_need = bytes * (r - allocated) / allocated + per_row * r + margin +
                                    double(ubloan_grow_bytes(r));
                            fits = fits && log_need + spare < double(free);
                            fits_bare = fits_bare && log_need < double(free);
                        } else {
                            // at or below the reserve: its pool is in use and counted in free; a smaller ceiling
                            // gets back its share of the compute buffer
                            // [AUDIT3 d194] a rung at or below the reserve that does not fit does not fit bare either:
                            // without this, fits_bare stayed true and the hold below took prev_rows unchecked
                            const double floor_keep = std::max(double(size_t(64) << 20), fit_margin);
                            const bool ok = floor_keep < double(free) + bytes * (allocated - r) / allocated;
                            fits = fits && ok;
                            fits_bare = fits_bare && ok;
                        }
                    }
                    if (fits) { pick = r; break; }
                    if (fits_bare && r > prev_rows) { pick = prev_rows; break; } // a rise short of its spare keeps the ceiling
                }
                if (rung_hi && rung_hold && !first_pick) {
                    if (pick < prev_rows) {
                        ink_rung_hold = rung_hold; ink_rung_hold_free = free_min;
                    } else if (pick > prev_rows && ink_rung_hold > 0 && free_min <= ink_rung_hold_free + step_bytes) {
                        pick = prev_rows; --ink_rung_hold; // a lowered ceiling holds
                    } else if (ink_rung_hold > 0) {
                        ink_rung_hold = pick > prev_rows ? 0 : ink_rung_hold - 1; // free VRAM rose by a step: hold ends
                    }
                }
                dynamic_ubatch_rows = std::min(pick, std::max(512u, std::min(cparams.n_ubatch, 4096u)));
                if (rung_hi && dynamic_ubatch_rows != prev_rows) {
                    LLAMA_LOG_WARN("%s: [RUNG] t=%.3f s ceiling %u -> %u rows (change %u this prompt, free %.0f MiB, hold %u)\n", __func__,
                            (ggml_time_us() - ink_stream_t0_us)/1e6, prev_rows, dynamic_ubatch_rows, ++ink_rung_changes, free_min/1048576.0, ink_rung_hold);
                }
                if (log_need > 0.0) {
                    LLAMA_LOG_WARN("%s: [INKSTREAM] ceiling %u rows (reserved %u; next step needs %.0f MiB, free %.0f MiB)\n",
                                   __func__, dynamic_ubatch_rows, allocated, log_need / 1048576.0, log_free / 1048576.0);
                }
            } else if (gpu && cut && target && !low_any && sized < dynamic_ubatch_rows) {
                // TARGET: this call's rows under the ceiling do not fit: halve down to floors, keep the ceiling for later prompts
                call_cap = std::max(min_rows, sized / 2);
                while (call_cap > min_rows && !rows_within_floors(call_cap, true)) {
                    call_cap = std::max(min_rows, call_cap / 2);
                }
                LLAMA_LOG_WARN("%s: dynamic prompt call %u -> %u rows (ceiling %u kept; reserve %u, free %.0f MiB, need %.0f MiB)\n",
                        __func__, sized, call_cap, dynamic_ubatch_rows, cut_alloc, cut_free / 1048576.0, cut_need / 1048576.0);
            } else if (gpu && cut) {
                dynamic_ubatch_rows = std::max(min_rows, dynamic_ubatch_rows / 2);
                while (dynamic_ubatch_rows > min_rows && !rows_within_floors(dynamic_ubatch_rows, false)) {
                    dynamic_ubatch_rows = std::max(min_rows, dynamic_ubatch_rows / 2);
                }
            } else if (gpu && grow) {
                dynamic_ubatch_rows = next;
            }
            if (previous != dynamic_ubatch_rows) {
                if (dynamic_ubatch_rows < previous) {
                    LLAMA_LOG_WARN("%s: dynamic prompt ceiling %u -> %u rows (call %u rows, reserve %u, free %.0f MiB, need %.0f MiB, prompt reserve %u rows)\n",
                            __func__, previous, dynamic_ubatch_rows, want, cut_alloc, cut_free / 1048576.0, cut_need / 1048576.0,
                            dynamic_ubatch_pp_rows);
                } else {
                    LLAMA_LOG_INFO("%s: dynamic prompt ceiling %u -> %u rows\n", __func__, previous, dynamic_ubatch_rows);
                }
            }
        }
        if (prompt) { rows = std::min({rows, dynamic_ubatch_rows, call_cap}); }
        // fork (UBSTEP): with the fine ladder, prompt rows stay at or under the largest KLD-proven size
        // (LLAMA_UB_STEP_FINE_MAX, default 1536); flag off: no cap
        if (prompt && llama_ub_step_fine_on() && rows > llama_ub_fine_max()) {
            if (!ub_cap_logged) {
                ub_cap_logged = true;
                LLAMA_LOG_WARN("%s: [UBSTEP] prompt ubatch capped at %u rows (-ub %u; LLAMA_UB_STEP_FINE_MAX=<rows> overrides)\n",
                        __func__, llama_ub_fine_max(), cparams.n_ubatch);
            }
            rows = llama_ub_fine_max();
        }
    }
    // fork SCRATCHHOLD: the first writing call after a prompt gave the prompt scratch back (1,024 -> 512 rows at 24 GB)
    // and the next prompt over 512 rows grew it again. That is two scheduler reserves per request: ~85 ms before the
    // first prompt ubatch and ~50 ms before the first token (3090 Ti, Inkling 2 Mini 24ink), each freeing and
    // re-pinning the host compute buffer and re-planning the graph. With no expert cache, streamer, layer-major
    // lending, KV-tail loan or helper scratch, nothing takes the returned memory, so a call that fits one ubatch at
    // either size keeps the larger owned reserve. The ubatch split is unchanged (one ubatch either way), and a ladder
    // cut below the reserve still shrinks it. Opt-in (port, default off): LLAMA_SCRATCH_HOLD=1; unset or 0 = the
    // give-back. Off with elastic KV (LLAMA_ELASTIC_KV=1): its KV pages compete for the returned memory.
    static const bool scratch_hold = [] {
        const char * e  = getenv("LLAMA_SCRATCH_HOLD");
        const char * kv = getenv("LLAMA_ELASTIC_KV");
        return (e && e[0] && atoi(e) != 0) && !(kv && kv[0] && atoi(kv) != 0);
    }();
    if (scratch_hold && n_tokens > 0 && rows < sched_reserve_tokens && n_tokens <= rows &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            !ub_loan_active && !sched_need_reserve && !elastic_kv &&
            !(dynamic_ubatch && dynamic_ubatch_rows > 0 && dynamic_ubatch_rows < sched_reserve_tokens) &&
            !moe_cache && sched_cache_mode == 0 && !ink_stream && !b1 && !compute_peer &&
            mtp_scratch_clients.empty() && !b1_cache_device_active &&
            !b1_ffn_scratch_active && !b1_layer_scratch_active) {
        static std::atomic<bool> scratch_hold_logged{false};
        if (!scratch_hold_logged.exchange(true, std::memory_order_relaxed)) {
            LLAMA_LOG_WARN("%s: [SCRATCHHOLD] keeping %u-row prompt scratch across %u-token call (LLAMA_SCRATCH_HOLD=1)\n",
                    __func__, sched_reserve_tokens, n_tokens);
        }
        rows = sched_reserve_tokens;
    }
    const bool trim_packed = n_tokens == 0 && (b1_ffn_scratch_active || b1_layer_scratch_active);
    // fork UBDEFAULT: a reserve sized over the used cells covers this call only while the cells it can address stay
    // inside the bound; otherwise re-reserve (the bound is recomputed below) before any graph of this call is built.
    if (ub_bound_cells && ub_bound_cache->reserve_cells(n_tokens) > ub_bound_cells) {
        sched_need_reserve = true;
    }
    // fork UBDEFAULT: without an expert cache nothing else on the card wants the compute memory back, so an owned
    // prompt reserve stays through decode and short follow-ups instead of shrinking to the writing scratch and growing
    // again on the next prompt (two re-reserves per request: P76 24dense 16-token reply after 3K 123.7 -> 93.7 tok/s).
    // A KV-tail loan is still returned when the prompt ends; a pending reserve keeps the smaller rows.
    // Default (Q418 UBKEEP, ub_keep above): on for a model without experts, off for MoE (not speed-gated on Inkling).
    if (ub_keep && ubdefault && dynamic_ubatch && sched_cache_mode == 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            !b1_ffn_scratch_active && !b1_layer_scratch_active && !ub_loan_active && !sched_need_reserve &&
            rows < sched_reserve_tokens && (alone || n_tokens <= std::max(decode_rows, cparams.n_seq_max))) {
        // shared-slot prompt batches keep their own split (512 rows), so it does not depend on the previous request
        static std::atomic<int> keep_logged{-1};
        if (llama_log_once(keep_logged)) {
            LLAMA_LOG_INFO("%s: dynamic ub keeps the owned %u-row prompt reserve through decode (no expert cache; "
                    "LLAMA_UB_KEEP)\n", __func__, sched_reserve_tokens);
        }
        rows = sched_reserve_tokens;
    }
    // fork UBDEFAULT: a KV-tail loan lives only while the same prompt rows keep running and the cells this call
    // writes (plus the loan's guard) stay clear of the lent tail; anything else gives it back first.
    if (ub_loan_active && (rows != sched_reserve_tokens || trim_packed || sched_need_reserve ||
                (ub_loan_cache && !ub_loan_cache->scratch_safe(n_tokens)) ||
                (ub_loan_peer_cache && !ub_loan_peer_cache->scratch_safe(n_tokens)) ||
                (b1 && (int64_t) n_tokens >= llama_b1_min_tokens()))) {
        ub_loan_end();
    }
    if (rows == sched_reserve_tokens && !trim_packed && !sched_need_reserve) {
        if (ink_armed) {
            ink_stream_tokens += n_tokens;
        }
        return ink_cache_refill();
    }
    synchronize();
    for (ggml_backend_t backend : backend_ptrs) {
        auto dev = ggml_backend_get_device(backend);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        using reset_fn = bool (*)(ggml_backend_t);
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
        // fork: a non-CUDA GPU backend has no CUDA graphs holding scratch addresses; resize it like the CPU backends.
        if (reset && !reset(backend)) {
            LLAMA_LOG_ERROR("%s: cannot reset graphs on %s before scratch resize\n", __func__, ggml_backend_name(backend));
            return false;
        }
    }
    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_prev_active = nullptr;
    const uint32_t previous = sched_reserve_tokens;
    const char * suspend_early = getenv("LLAMA_B1_EARLY_CACHE_SUSPEND");
    const char * suspend_cache = getenv("LLAMA_B1_MOE_CACHE_SUSPEND");
    const bool suspend_prompt_cache = b1 && alone && n_tokens >= 16384 &&
        (b1_ffn_scratch_active || b1_layer_scratch_active) && suspend_early && suspend_early[0] == '1' &&
        suspend_cache && suspend_cache[0] == '1';
    // fork UBDEFAULT: size prompt rows above the boot/fit reserve exactly before allocating (free memory under the
    // 23,552 MiB card line, else the unused KV tail, else the next rung down) instead of letting the allocator
    // run into the margin or fail. Only without an expert cache (that path keeps its cache-trim borrow).
    const uint32_t fit_floor = std::min(cparams.n_ubatch, std::max(llama_ub_fit_rows_cfg(), cparams.n_seq_max));
    const bool exact_fit = ubdefault && dynamic_ubatch && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && sched_cache_mode == 0 &&
            !b1_ffn_scratch_active && !b1_layer_scratch_active && n_tokens > 0;
    if (ubdefault && dynamic_ubatch && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && n_tokens > 512 && !ub_path_logged) {
        ub_path_logged = true;
        LLAMA_LOG_INFO("%s: dynamic ub ceiling %u: %s (expert cache mode %d)\n", __func__, cparams.n_ubatch,
                exact_fit ? "exact fit per rung (free memory, then KV-tail loan, then next rung)" : "expert-cache trim heuristic",
                sched_cache_mode);
    }
    const uint32_t want = rows;
    // A rung that did not fit (or failed in the loan) is not measured again for 60 s: free memory only moves when
    // other processes allocate, and a failed attempt costs a full reserve on every ubatch.
    // A rung above the fit rows is sized over the used cells plus this call and the loan guard's later calls of the
    // same prompt (8 batches), so one reserve covers several calls; the whole cache only when that bound reaches it.
    // Not with a helper sharing the compute or another KV scratch user (the same conditions as the loan).
    ub_bound_next_cache = nullptr;
    ub_bound_next = 0;
    if (exact_fit && rows > fit_floor && llama_ub_bound_enabled() && compute_peer == nullptr &&
            mtp_scratch_clients.empty() && !mtp_scratch_active && b1_kv_backend == nullptr && !b1) {
        if (auto * kv = llama_sj_kvarn_cache(memory.get())) {
            const uint64_t guard = (uint64_t) n_tokens + 8ull * std::max(cparams.n_ubatch, cparams.n_batch);
            const uint32_t cells = kv->reserve_cells((uint32_t) std::min<uint64_t>(guard, UINT32_MAX - 1024));
            if (cells < kv->get_size()) {
                ub_bound_next_cache = kv;
                ub_bound_next = cells;
            }
        }
    }
    // A memo taken over a smaller used-cells bound does not cover a larger one (the masks grow with it).
    // fork (VISROT): not while a reclaimable projector is resident: the memo was measured without it (or before an
    // eviction could help), so this rung is measured again and ub_fit_rows may evict it.
    const bool memo_hit = exact_fit && want == ub_memo_want && ggml_time_us() - ub_memo_us < 60ll * 1000 * 1000 &&
            (ub_memo_bound == 0 || (ub_bound_next != 0 && ub_bound_next <= ub_memo_bound)) && !vram_reclaim_held();
    if (memo_hit) {
        rows = ub_memo_rows;
    } else if (exact_fit && rows > fit_floor) {
        rows = ub_fit_rows(rows, fit_floor, n_tokens, alone);
    }
    // fork (VISROT, log only): the prompt ubatch chosen and whether the projector is on the card (one line per change)
    if (vram_reclaim_cb != nullptr && exact_fit && n_tokens > 512) {
        const bool held = vram_reclaim_held();
        if (rows != vram_reclaim_log_rows || held != vram_reclaim_log_held) {
            vram_reclaim_log_rows = rows;
            vram_reclaim_log_held = held;
            LLAMA_LOG_INFO("%s: [VISROT] prompt ubatch %u rows (ceiling %u), image projector %s\n", __func__, rows,
                    cparams.n_ubatch, held ? "resident" : "evicted");
        }
    }
    if (rows <= fit_floor) {
        ub_bound_next_cache = nullptr; // the fit rows keep the whole-cache reserve, as at boot
        ub_bound_next = 0;
    }
    if (ubdefault && rows == sched_reserve_tokens && !trim_packed && !sched_need_reserve) {
        // the current reserve stays: keep its bound
        ub_bound_next_cache = ub_bound_cache;
        ub_bound_next = ub_bound_cells;
        return true;
    }
    // fork (PROMPTOOM, LLAMA_PROMPT_OOM_EVICT=1, default off): when even the floor rows do not fit (another process took
    // VRAM after the cache refilled, e.g. a desktop app), the expert cache gives up 512 MiB per try (rebuilt at the smaller
    // size, hottest experts kept), 3 tries, then it is suspended (experts on the host); the reserve is retried after each.
    // Only with the prompt streamer and the cache loan: their refill (after the next streamed prompt, and every 64 calls
    // while suspended) sizes the cache again from the free VRAM. Without them the call fails as before.
    static const bool prompt_oom_evict = [] { const char * e = getenv("LLAMA_PROMPT_OOM_EVICT"); return e && atoi(e) != 0; }();
    int prompt_oom_tries = 0;
    struct reserve_retry_guard {
        bool & active;
        ~reserve_retry_guard() { active = false; }
    } reserve_retry_guard_ { sched_reserve_retry };
    sched_reserve_retry = true;
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer != nullptr &&
            rows > mtp_keep_rows && compute_peer->ink_loan_grown) {
        if (compute_peer->prompt_warm_running() && !compute_peer->prompt_warm_join()) {
            throw std::runtime_error("expert cache refill failed");
        }
        if (compute_peer->ink_loan_grown) {
            compute_peer->ink_loan_shrink("MTP scratch growth");
        }
    }
    for (;;) {
        sched_reserve_tokens = rows;
        sched_need_reserve = true;
        try {
            sched_reserve(suspend_prompt_cache);
            break;
        } catch (const std::exception & error) {
            if (llama_ink_ploan_on() && ink_armed && moe_cache && moe_cache->partial()) {
                // fork (PLOAN): never a smaller rung for the kept banks: lend them too and retry these rows
                LLAMA_LOG_WARN("%s: [PLOAN] %u-row reserve failed beside the kept banks: %s\n", __func__, rows, error.what());
                ink_ploan_give_back("the prompt reserve did not fit");
                continue;
            }
            if (!dynamic_ubatch || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
                if (ub_loan_active) { ub_loan_end(); }
                // several devices: a card with little free memory gets smaller prompt chunks, not a failed request
                if (model.n_devices() <= 1 || rows <= 512) { throw; }
                rows = std::max(512u, rows / 2);
                LLAMA_LOG_WARN("%s: prompt scratch does not fit, trying %u rows\n", __func__, rows);
                continue;
            }
            const bool fine = llama_ub_step_fine_on() ||
                    (llama_q4_mtp_ub_enabled(model) && compute_peer != nullptr &&
                     compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP); // UBSTEP / fork (Q4ARCH-G4)
            const uint32_t floor = fine ? llama_ub_fine_floor(std::min(cparams.n_ubatch, std::max(256u, cparams.n_seq_max)), cparams.n_ubatch)
                                        : std::min(cparams.n_ubatch, std::max(256u, cparams.n_seq_max));
            LLAMA_LOG_WARN("%s: dynamic scratch %u rows failed%s: %s\n", __func__, rows,
                    ub_loan_active ? " in the KV loan" : "", error.what());
            if (ub_loan_active) { ub_loan_end(); }
            if (rows <= floor && prompt_oom_evict && prompt_oom_tries < 4 && prompt_oom_cut("reserve", rows, ++prompt_oom_tries, true)) {
                continue;
            }
            if (rows <= floor) { sched_need_reserve = true; ink_cache_refill(); return false; }
            rows = llama_ub_step_next(rows, floor, fine);
            if (!ubdefault || sched_cache_mode != 0) { dynamic_ubatch_rows = rows; }
            if (exact_fit && rows > fit_floor) {
                rows = ub_fit_rows(rows, fit_floor, n_tokens, alone);
            }
            if (rows <= fit_floor) {
                ub_bound_next_cache = nullptr;
                ub_bound_next = 0;
            }
        }
    }
    if (llama_ink_ploan_on() && ink_armed && moe_cache) {
        // fork (PLOAN): learn the armed reserve at these rows (the next take's estimate); the mul_mat_id pool rows are
        // taken at compute time outside it: with the kept banks short of them (plus the small-card ceiling margin),
        // lend the banks too
        for (ggml_backend_t backend : backend_ptrs) {
            if (backend == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
            auto dev = ggml_backend_get_device(backend);
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            size_t & m = ink_ploan_reserve[rows];
            m = std::max(m, ggml_backend_sched_get_buffer_size(sched.get(), backend));
            if (moe_cache->partial()) {
                const auto & hp = model.hparams;
                uint32_t ff_max = 0;
                for (uint32_t il = 0; il < hp.n_layer(); ++il) { ff_max = std::max(ff_max, hp.n_ff_exp(il)); }
                const double per_row = 1.25 * 4.0 * hp.n_expert_used_max() * (hp.n_embd + 3.0 * ff_max);
                size_t free = 0, total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                // + the INKB1 scratch, allocated after this check (ink_b1_prepare)
                const double need = per_row*std::min(rows, std::max(1u, n_tokens)) + double(size_t(128) << 20) +
                        double(ink_ploan_b1_bytes(rows, n_tokens, seq));
                if (double(free) < need) {
                    char why[160];
                    snprintf(why, sizeof(why), "%.0f MiB free after the %u-row reserve, the pool rows and INKB1 need %.0f MiB",
                            free/1048576.0, rows, need/1048576.0);
                    ink_ploan_give_back(why);
                }
            }
            break;
        }
    }
    // Only owned-memory rungs are remembered: a lent rung is re-lent (or stepped down) on the next call.
    if (exact_fit && !memo_hit && !ub_loan_active) {
        if (rows < want) {
            ub_memo_want = want;
            ub_memo_rows = rows;
            ub_memo_bound = ub_bound_next;
            ub_memo_us = ggml_time_us();
        } else if (want == ub_memo_want) {
            ub_memo_want = 0;
        }
    }
    if (rows < previous || trim_packed) {
        b1_cache_needs_refresh = true;
    }
    if (trim_packed) {
        b1_ffn_scratch_active = false;
        b1_layer_scratch_active = false;
    }
    LLAMA_LOG_INFO("%s: turn scratch %u -> %u rows, %u uncached tokens, %s, %s\n", __func__, previous, rows,
            n_tokens, cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT ? "target" : "draft", alone ? "alone" : "shared slots");
    if (ink_armed) {
        ink_stream_tokens += n_tokens;
        if (rows != previous) {
            LLAMA_LOG_WARN("%s: [INKSTREAM] prompt ubatch %u rows (was %u)\n", __func__, rows, previous);
        }
        ink_stream_rows_max = std::max(ink_stream_rows_max, rows);
    }
    return ink_cache_refill();
}

// fork (PLOAN): the VRAM a streamed prompt of n_tokens needs beside the kept banks, and the bank bytes it can keep
static size_t llama_ink_ploan_margin() {
    static const size_t v = (size_t) std::max(0, [] { const char * e = getenv("LLAMA_INK_PLOAN_MARGIN_MIB"); return e && e[0] ? atoi(e) : 1024; }()) << 20;
    return v;
}

size_t llama_context::ink_ploan_b1_bytes(uint32_t rows, uint32_t n_tokens, llama_seq_id seq) const {
    // the INKB1 carries and kept inputs of every ubatch of the call (ink_b1_prepare's group slot, one group)
    static const bool on = [] { const char * e = getenv("LLAMA_INK_B1"); return e && atoi(e) != 0; }();
    static const int64_t cap = [] { const char * e = getenv("LLAMA_INK_B1_GROUP"); return e ? atoll(e) : 0ll; }();
    const int32_t n_rows = model.ink_b1_carry_rows();
    auto * mem = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get());
    if (!on || rows == 0 || n_tokens == 0 || n_rows <= 0 || !mem || !mem->get_mem_attn() || !mem->get_mem_attn()->get_swa()) {
        return 0;
    }
    size_t n_ub = (n_tokens + rows - 1)/rows;
    if (n_ub < 2) {
        return 0;
    }
    if (cap > 0) {
        n_ub = std::min(n_ub, (size_t) cap);
    }
    ggml_backend_buffer_type_t buft = nullptr;
    for (ggml_backend_t be : backend_ptrs) {
        if (be == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
        auto * dev = ggml_backend_get_device(be);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            buft = ggml_backend_get_default_buffer_type(be);
            break;
        }
    }
    if (!buft) {
        return 0;
    }
    const size_t  align  = ggml_backend_buft_get_alignment(buft);
    const int64_t T_max  = std::min(rows, n_tokens);
    const size_t  carry  = GGML_PAD((size_t) model.hparams.n_embd*T_max*n_rows*sizeof(float), align);
    const int64_t depth  = (seq >= 0 ? (int64_t) memory->seq_pos_max(seq) + 1 : 0) + (int64_t) n_tokens;
    const int64_t n_swa_cells = mem->get_mem_attn()->get_swa()->get_size();
    const int64_t extent = model.hparams.n_relative_extent;
    const int64_t depth_pad = GGML_PAD(depth, 256);
    const int64_t base_in = (depth <= extent + 2*T_max ? depth_pad*6 : 0) + (depth_pad/32 + 1)*4;
    const size_t  input  = (size_t) ((GGML_PAD(n_swa_cells, 256)*6 + base_in)*GGML_PAD(T_max, 64)) +
            llm_graph_input_mem_hybrid_iswa_rel::INK_B1_N_ROLES*align;
    return n_ub*(carry + input);
}

void llama_context::ink_ploan_give_back(const char * why) {
    if (!moe_cache || !moe_cache->partial()) {
        return;
    }
    const size_t kept = moe_cache->kept_bytes();
    moe_cache->suspend(); // frees the kept pages (the device is idle first)
    LLAMA_LOG_WARN("%s: [PLOAN] give back: %s; the kept %.0f MiB of banks are lent too\n", __func__, why, kept/1048576.0);
}

bool llama_context::ink_stream_take(uint32_t n_tokens, llama_seq_id seq) {
    synchronize();
    pp_overlap_pending_loan = false;
    const int64_t t_take0 = ggml_time_us();
    if (!ink_stream->prepare()) {
        ink_stream_fails = 2;
        return false;
    }
    size_t lent = 0;
    if (llama_ink_ploan_on() && moe_cache) {
        // fork (PLOAN): keep = free + banks - need, need = 2 slots + the compute reserve growth to the prompt's rung +
        // the INKB1 scratch + margin. The reserve at a rung is the one measured on an earlier armed prompt, else the
        // current one scaled to the rung (from >= 512 rows), else unknown: keep nothing. LLAMA_INK_PLOAN_KEEP_MIB=N forces.
        static const long force = [] { const char * e = getenv("LLAMA_INK_PLOAN_KEEP_MIB"); return e && e[0] ? strtol(e, nullptr, 10) : -1l; }();
        ggml_backend_t gpu = nullptr;
        for (ggml_backend_t be : backend_ptrs) {
            if (be == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
            auto * dev = ggml_backend_get_device(be);
            if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                gpu = be;
                break;
            }
        }
        size_t free = 0, total = 0;
        if (gpu) {
            ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free, &total);
        }
        uint32_t top = 256;
        while (top < 4096 && top*2 <= cparams.n_ubatch) {
            top *= 2;
        }
        const uint32_t rung = std::min({ top, cparams.n_ubatch, std::max(GGML_PAD(std::max(n_tokens, 1u), 512u), sched_reserve_tokens) });
        const size_t cur = gpu ? ggml_backend_sched_get_buffer_size(sched.get(), gpu) : 0;
        size_t est = SIZE_MAX;
        const char * src = "unknown";
        // a measured rung at or above this one as is, else the largest one below scaled up (both over-estimate)
        if (auto it = ink_ploan_reserve.lower_bound(rung); it != ink_ploan_reserve.end()) {
            est = it->second;
            src = it->first == rung ? "measured" : "measured above";
        } else if (!ink_ploan_reserve.empty() && ink_ploan_reserve.rbegin()->first >= 512) {
            est = (size_t) ((double) ink_ploan_reserve.rbegin()->second*rung/ink_ploan_reserve.rbegin()->first);
            src = "scaled";
        } else if (sched_reserve_tokens >= 512) {
            est = (size_t) ((double) cur*rung/sched_reserve_tokens);
            src = "scaled";
        }
        // LLAMA_ELASTIC_KV: this call's KV records are mapped before the take (elastic_kv_prepare); the next call of
        // this size maps up to depth + n_tokens more positions (+ page rounding and the 128 MiB default margin)
        size_t kv_more = 0;
        if (elastic_kv && elastic_kv->elastic_on() && !elastic_kv->elastic_paged()) { // WIN0LOAN: position-based, one stream
            const uint64_t depth = seq >= 0 ? (uint64_t) std::max<llama_pos>(0, memory->seq_pos_max(seq) + 1) : 0;
            const uint32_t want  = elastic_kv->elastic_groups_for((uint32_t) std::min<uint64_t>(UINT32_MAX, depth + 3ull*n_tokens));
            const uint32_t have  = elastic_kv->elastic_groups();
            kv_more = want > have ? elastic_kv->elastic_bytes(want - have) + (size_t(192) << 20) : 0;
        }
        const size_t bank = moe_cache->size();
        size_t need = SIZE_MAX, keep = 0;
        if (gpu && est != SIZE_MAX) {
            need = 2*ink_stream->slot_bytes() + (est > cur ? est - cur : 0) + ink_ploan_b1_bytes(rung, n_tokens, seq) +
                    kv_more + llama_ink_ploan_margin();
            if (ink_swa_small && ink_swa_kv) {
                // fork (SWA-GROW): the window cache takes its boot cells back before the streamer arms
                need += (size_t) (ink_swa_boot - ink_swa_dec)*ink_swa_kv->swa_cell_bytes();
            }
            keep = free + bank > need ? std::min(bank, free + bank - need) : 0;
        }
        if (force >= 0) {
            keep = std::min(bank, (size_t) force << 20);
        }
        lent = moe_cache->suspend_keep(keep);
        LLAMA_LOG_WARN("%s: [PLOAN] take: keep %.0f of %.0f MiB, lent %.0f MiB (need est %.0f MiB for %u tokens; rung %u rows, "
                "reserve %.0f MiB %s, KV %.0f MiB, free %.0f MiB%s)\n", __func__, moe_cache->kept_bytes()/1048576.0, bank/1048576.0,
                lent/1048576.0, need == SIZE_MAX ? -1.0 : need/1048576.0, n_tokens, rung, est == SIZE_MAX ? -1.0 : est/1048576.0,
                src, kv_more/1048576.0, free/1048576.0, force >= 0 ? ", LLAMA_INK_PLOAN_KEEP_MIB" : "");
    } else {
        lent = moe_cache ? moe_cache->suspend() : 0;
    }
    sched_need_reserve = true; // any graph built so far reads the banks: rebuild (the resize path drops the old graphs)
    bool swa_boot = ink_swa_set(false, "prompt"); // fork (SWA-GROW): prompt ubatches need the boot window cache
    if (!swa_boot && ink_swa_small && llama_ink_ploan_on() && moe_cache && moe_cache->partial()) {
        ink_ploan_give_back("the window cache did not grow back beside them");
        swa_boot = ink_swa_set(false, "prompt");
    }
    if (!swa_boot) {
        // the cache comes back as it was (grown, beside the small window cache); this prompt keeps the normal path
        if (moe_cache && !moe_cache->resume()) {
            LLAMA_LOG_ERROR("%s: [INKSTREAM] cannot refill the MoE cache (retried on the next calls)\n", __func__);
        }
        LLAMA_LOG_WARN("%s: [SWAGROW] the window cache did not grow back; the streamer is not armed\n", __func__);
        return false;
    }
    bool armed = ink_stream->arm();
    if (!armed && llama_ink_ploan_on() && moe_cache && moe_cache->partial()) {
        ink_ploan_give_back("the expert slots did not allocate beside them");
        armed = ink_stream->arm();
    }
    if (!armed) {
        if (moe_cache && ink_swa_kv && ink_loan_grown) {
            // fork (SWA-GROW): the loan was measured beside the small window cache, which is at its boot size now
            moe_cache->resize(ink_loan_boot);
            ink_loan_grown   = false;
            ink_loan_regrown = false;
        }
        if (moe_cache && !moe_cache->resume()) {
            LLAMA_LOG_ERROR("%s: [INKSTREAM] cannot refill the MoE cache (retried on the next calls)\n", __func__);
        }
        ink_stream_fails++;
        LLAMA_LOG_WARN("%s: [INKSTREAM] streamer not armed (%d), this prompt keeps the normal path\n", __func__, ink_stream_fails);
        return false;
    }
    ink_stream_fails = 0;
    ink_rung_changes = 0; ink_rung_hold = 0; // [RUNG] counts per prompt
    // [HEADLOAN] the prompt needs the head for its last row only: it runs from host memory while the streamer is armed
    // (not when a draft model shares the head tensor)
    const bool head_lent = ink_headloan && !model.output_borrowed && ink_headloan->lend();
    // the ladder was cut while the cache held the card: start the prompt ceiling high again and check it now; the cut
    // test below gives rows back if the lent VRAM does not fund them
    if (dynamic_ubatch) {
        dynamic_ubatch_rows = 256;
        while (dynamic_ubatch_rows < 4096 && dynamic_ubatch_rows * 2 <= cparams.n_ubatch) {
            dynamic_ubatch_rows *= 2;
        }
        dynamic_ubatch_pp_check_us = 0;
    }
    sched_need_reserve = true; // the graph reads the slots now
    ink_stream_tokens   = 0;
    ink_stream_rows_max = 0;
    ink_stream_t0_us    = ggml_time_us();
    {
        const double ms = (ink_stream_t0_us - t_take0)/1000.0;
        ink_loan_take_ms = ink_loan_take_ms > 0 ? 0.5*(ink_loan_take_ms + ms) : ms;
    }
    LLAMA_LOG_WARN("%s: [INKSTREAM] prompt: MoE cache lent (%.0f MiB), 2 expert slots of %.1f MiB armed%s\n", __func__,
            lent/1048576.0, ink_stream->slot_bytes()/1048576.0, head_lent ? ", head lent [HEADLOAN]" : "");
    return true;
}

bool llama_context::ink_stream_release(const char * why) {
    synchronize();
    ink_stream->disarm();
    const llama_ink_stream_stats st = ink_stream->take_stats();
    sched_need_reserve = true; // the graph reads the MoE cache again
    const double t = (ggml_time_us() - ink_stream_t0_us)/1e6;
    char d2d[96] = "";
    if (llama_ink_ploan_on()) {
        snprintf(d2d, sizeof(d2d), ", %.2f GiB d2d from kept banks", st.bytes_d2d/1073741824.0); // fork (PLOAN)
    }
    LLAMA_LOG_WARN("%s: [INKSTREAM] prompt done (%s): %llu tokens in %.2f s (%.1f tok/s), ubatch up to %u rows%s, "
            "%llu visit uploads, %.2f GiB streamed, %.1f ms host wait%s\n", __func__, why,
            (unsigned long long) ink_stream_tokens, t, t > 0 ? ink_stream_tokens/t : 0.0, ink_stream_rows_max,
            ink_rung_env(0) ? (" (" + std::to_string(ink_rung_changes) + " ceiling changes [RUNG])").c_str() : "",
            (unsigned long long) st.uploads, st.bytes_h2d/1073741824.0, st.t_wait_us/1000.0, d2d);
    ink_b1_log_prompt();
    if (ink_stream_tokens > 0 && ink_stream_rows_max > 0) {
        const double n_ub = (double) ((ink_stream_tokens + ink_stream_rows_max - 1) / ink_stream_rows_max);
        const double ms   = t*1000.0/n_ub;
        ink_loan_pass_ms = ink_loan_pass_ms > 0 ? 0.5*(ink_loan_pass_ms + ms) : ms;
    }
    return true;
}

// fork (INKB1): layer-major prompt of a looped model, see llama-context.h. Returns 4 when this call runs layer-major
// (every ubatch applied and saved, the carries made), 0 for the normal order (nothing applied), 5 for the normal order
// after the applies were given back (the memory context must be made again). LLAMA_INK_B1=1 turns it on;
// LLAMA_INK_B1_GROUP=N caps the ubatches per group; LLAMA_INK_B1_MARGIN_MIB (default 768) is the VRAM kept free beside
// the carries and input copies.
int llama_context::ink_b1_prepare(llama_memory_context_i * mctx, const llama_batch_ext & batch_inp) {
    static const bool on = [] { const char * e = getenv("LLAMA_INK_B1"); return e && atoi(e) != 0; }();
    if (!on || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || !ink_stream || !ink_stream->armed()) {
        return 0;
    }
    auto normal = [&](const char * why) {
        ink_b1.normal_calls++;
        ink_b1.normal_why = why;
        return 0;
    };
    auto * hctx = dynamic_cast<llama_memory_hybrid_iswa_context *>(mctx);
    const int32_t n_rows = model.ink_b1_carry_rows();
    if (!hctx || n_rows <= 0 || hctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
        return normal("not a looped model on a hybrid iSWA memory");
    }
    const size_t n_ub = hctx->ink_b1_n_ubatch();
    if (n_ub < 2) {
        return normal("one ubatch");
    }
    bool layer_inp = false;
    for (bool b : cparams.embeddings_layer_inp) {
        layer_inp = layer_inp || b;
    }
    if (cparams.embeddings || cparams.embeddings_nextn || cparams.embeddings_nextn_dev || cparams.embeddings_layer_inp_dev ||
            layer_inp || layer_inp_dev || cparams.pipeline_parallel || !cparams.causal_attn || mtp_hidden.enabled ||
            mtp_hidden_source || mtp_feedback.active || mtp_pipe.active || d1 || ple_pf || ubatch_rows_cb ||
            mctx->has_kv_stream_targets()) {
        return normal("a feature that reads every layer of a ubatch (embeddings, drafter features, MTP)");
    }
    if (loras && ink_stream->has_lora(*loras)) {
        return normal("a LoRA adapter targets streamed routed experts");
    }
    llama_seq_id seq = -1;
    for (const auto & tok : batch_inp.tokens) {
        if (tok.seq_ids.size() != 1 || (seq >= 0 && *tok.seq_ids.begin() != seq) || tok.embd_row >= 0 || tok.state_row >= 0) {
            return normal("several sequences or embedding rows");
        }
        seq = *tok.seq_ids.begin();
    }
    for (llama_seq_id s = 0; s < (llama_seq_id) n_seq_max(); ++s) {
        if (s != seq && memory->seq_pos_max(s) >= 0) {
            return normal("other sequences in the memory");
        }
    }
    auto * sj  = llama_sj_kvarn_cache(memory.get());
    auto * mem = dynamic_cast<llama_memory_hybrid_iswa *>(memory.get());
    if (seq < 0 || !sj || !sj->is_sj_kvarn() || !mem || !mem->get_mem_attn()) {
        return normal("the full-attention cache is not SJ-KVaRN");
    }
    if (!hctx->ink_b1_supported()) {
        return normal("the memory has no per-ubatch views (shared SWA cells, SJ-KVaRN SWA cache, recurrent ring)");
    }
    ggml_backend_t gpu = nullptr;
    int n_gpu = 0;
    for (ggml_backend_t be : backend_ptrs) {
        if (be == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
        auto * dev = ggml_backend_get_device(be);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            gpu = be;
            ++n_gpu;
        }
    }
    if (n_gpu != 1) {
        return normal("not one GPU");
    }

    // group size from the free VRAM: per slot one carry and the kept inputs of its ubatch (SWA mask F16 + relative
    // positions I32 over the SWA cells; the full-attention cache's dense inputs while it is shallow, and its packed
    // far mask), with the cells padded to 256 and the rows to 64
    const int64_t n_embd = model.hparams.n_embd;
    uint32_t T_max = 0;
    for (size_t u = 0; u < n_ub; ++u) {
        T_max = std::max(T_max, hctx->ink_b1_ubatch_tokens(u));
    }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(gpu);
    const size_t align = ggml_backend_buft_get_alignment(buft);
    const size_t carry_slot = GGML_PAD((size_t) n_embd*T_max*n_rows*sizeof(float), align);
    const int64_t depth  = (int64_t) memory->seq_pos_max(seq) + 1 + (int64_t) batch_inp.tokens.size();
    const int64_t n_swa_cells = mem->get_mem_attn()->get_swa()->get_size();
    const int64_t extent = model.hparams.n_relative_extent;
    const int64_t depth_pad = GGML_PAD(depth, 256);
    const int64_t base_in = (depth <= extent + 2*(int64_t) T_max ? depth_pad*6 : 0) + (depth_pad/32 + 1)*4;
    const size_t input_slot = (size_t) ((GGML_PAD(n_swa_cells, 256)*6 + base_in)*GGML_PAD((int64_t) T_max, 64)) +
            llm_graph_input_mem_hybrid_iswa_rel::INK_B1_N_ROLES*align;
    static const int64_t margin_mib = [] { const char * e = getenv("LLAMA_INK_B1_MARGIN_MIB"); return e ? atoll(e) : 768ll; }();
    static const int64_t cap = [] { const char * e = getenv("LLAMA_INK_B1_GROUP"); return e ? atoll(e) : 0ll; }();
    // nothing of an earlier call may hold card memory while this one measures it
    ink_b1_end();
    ink_b1.carry.clear();
    ink_b1.inputs.clear();
    ink_b1.carry_buf.reset();
    ink_b1.ctx.reset();
    size_t free_vram = 0, total_vram = 0;
    ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free_vram, &total_vram);
    if (llama_ink_ploan_on() && moe_cache && moe_cache->partial()) {
        // fork (PLOAN): the groups of the whole cache lent; when the kept banks make them smaller, lend those too
        auto group_of = [&](size_t free) {
            const int64_t r = (int64_t) free - (margin_mib << 20);
            size_t g = r > 0 ? (size_t) (r / (int64_t) (carry_slot + input_slot)) : 0;
            g = std::min(g, n_ub);
            g = cap > 0 ? std::min(g, (size_t) cap) : g;
            return g < 2 ? (size_t) 0 : (n_ub + (n_ub + g - 1)/g - 1)/((n_ub + g - 1)/g);
        };
        if (group_of(free_vram) < group_of(free_vram + moe_cache->kept_bytes())) {
            char why[128];
            snprintf(why, sizeof(why), "INKB1 groups of %zu ubatches need them (%zu beside them)",
                    group_of(free_vram + moe_cache->kept_bytes()), group_of(free_vram));
            ink_ploan_give_back(why);
            ggml_backend_dev_memory(ggml_backend_get_device(gpu), &free_vram, &total_vram);
        }
    }
    const int64_t room = (int64_t) free_vram - (margin_mib << 20);
    size_t g_max = room > 0 ? (size_t) (room / (int64_t) (carry_slot + input_slot)) : 0;
    g_max = std::min(g_max, n_ub);
    if (cap > 0) {
        g_max = std::min(g_max, (size_t) cap);
    }
    if (g_max < 2) {
        if (ink_b1.normal_calls == 0) LLAMA_LOG_INFO("%s: [INKB1] normal order: %zu ubatches of up to %u rows need %.0f MiB per group slot, free %.0f MiB "
                "(margin %lld MiB)\n", __func__, n_ub, T_max, (carry_slot + input_slot)/1048576.0, free_vram/1048576.0,
                (long long) margin_mib);
        return normal(cap == 1 ? "LLAMA_INK_B1_GROUP=1" : "VRAM for two group slots");
    }
    // equal groups: ceil(n_ub / groups) ubatches each
    const size_t n_groups = (n_ub + g_max - 1)/g_max;
    const size_t G = (n_ub + n_groups - 1)/n_groups;

    ggml_context_ptr ctx;
    {
        ggml_init_params ip = { (n_ub + 1)*ggml_tensor_overhead(), nullptr, true };
        ctx.reset(ggml_init(ip));
    }
    ggml_backend_buffer_ptr buf(ctx ? ggml_backend_buft_alloc_buffer(buft, G*carry_slot) : nullptr);
    if (!buf) {
        LLAMA_LOG_WARN("%s: [INKB1] cannot allocate %.0f MiB of carries, normal order\n", __func__, G*carry_slot/1048576.0);
        return normal("carry allocation failed");
    }
    std::vector<ggml_tensor *> carry(n_ub, nullptr);
    char * base = (char *) ggml_backend_buffer_get_base(buf.get());
    for (size_t u = 0; u < n_ub; ++u) {
        carry[u] = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, n_embd, hctx->ink_b1_ubatch_tokens(u), n_rows);
        ggml_format_name(carry[u], "ink_b1_carry_%zu", u);
        if (ggml_backend_tensor_alloc(buf.get(), carry[u], base + (u % G)*carry_slot) != GGML_STATUS_SUCCESS) {
            return normal("carry allocation failed");
        }
    }

    std::vector<std::array<ink_b1_input, 5>> inputs(G);

    // apply every ubatch now, saving each memory view (the normal order applies them in the same order). Until a
    // graph starts, the applies can be given back exactly (cells, heads, recurrent slots, SJ-KVaRN bookkeeping and
    // records), so a call that cannot run layer-major takes the normal order instead of losing the sequence.
    if (!hctx->ink_b1_undo_mark()) {
        return normal("the full-attention cells of the call are not fresh (no exact undo)");
    }
    sj->b1_sj_begin(seq);
    auto give_back = [&]() {
        hctx->ink_b1_undo();
        sj->b1_sj_rewind();
    };
    bool applied = true;
    try {
        size_t n_applied = 0;
        do {
            if (!hctx->apply()) {
                LLAMA_LOG_ERROR("%s: [INKB1] failed to apply memory context of ubatch %zu\n", __func__, n_applied);
                break;
            }
            hctx->ink_b1_save();
            ++n_applied;
        } while (hctx->next());
        // a short SJ-KVaRN record pool shows here (b1_sj_save could not take the records, the seek fails)
        applied = n_applied == n_ub && hctx->ink_b1_seek(0);
    } catch (...) {
        give_back();
        throw;
    }
    if (!applied) {
        give_back();
        ink_b1.normal_calls++;
        ink_b1.normal_why = "the per-ubatch views could not be made (SJ-KVaRN record pool?); applies given back";
        LLAMA_LOG_WARN("%s: [INKB1] the per-ubatch memory views could not be made: applies given back, normal order\n", __func__);
        return 5;
    }

    ink_b1.active    = true;
    ink_b1.n_ub      = n_ub;
    ink_b1.G         = G;
    ink_b1.slot      = 0;
    ink_b1.seq       = seq;
    ink_b1.backend   = gpu;
    ink_b1.ctx       = std::move(ctx);
    ink_b1.carry_buf = std::move(buf);
    ink_b1.carry     = std::move(carry);
    ink_b1.inputs    = std::move(inputs);
    ink_b1.input_budget = input_slot;
    ink_b1.n_started = 0;
    ink_b1.calls++;
    ink_b1.groups   += n_groups;
    ink_b1.ubatches += n_ub;
    ink_b1.g_max     = std::max(ink_b1.g_max, G);
    ink_b1.carry_bytes_max = std::max(ink_b1.carry_bytes_max, G*carry_slot);
    LLAMA_LOG_DEBUG("%s: [INKB1] layer-major call: %zu ubatches of up to %u rows in %zu groups of %zu, carries %.0f MiB "
            "(%d rows x %lld B per token), free %.0f MiB\n", __func__, n_ub, T_max, n_groups, G, G*carry_slot/1048576.0,
            n_rows, (long long) (n_embd*sizeof(float)), free_vram/1048576.0);
    return 4;
}

// [INKB1] the first ubatch of a group: graph positions 0 .. n_layer - 2 for every ubatch of the group, position by
// position (the decode loop runs the last one, which makes the outputs)
bool llama_context::ink_b1_run_prefix(llama_memory_context_i * mctx, size_t ub0, ggml_status & status) {
    auto * hctx = static_cast<llama_memory_hybrid_iswa_context *>(mctx);
    const size_t ub1 = std::min(ub0 + ink_b1.G, ink_b1.n_ub);
    const llm_graph_type gtype = ctx_type_to_graph_type(cparams.ctx_type);
    // the graphs of the previous group are done with the input copies before this group's first graphs replace them
    ggml_backend_sched_synchronize(sched.get());
    for (auto & slot : ink_b1.inputs) {
        for (auto & in : slot) {
            in.filled = false;
        }
    }
    status = GGML_STATUS_FAILED;
    const int32_t n_pos = (int32_t) model.hparams.n_layer();
    for (int32_t p = 0; p + 1 < n_pos; ++p) {
        const int32_t il = model.ink_b1_visit_slot(p);
        for (size_t u = ub0; u < ub1; ++u) {
            if (!hctx->ink_b1_seek(u)) {
                LLAMA_LOG_ERROR("%s: [INKB1] cannot seek to ubatch %zu\n", __func__, u);
                return false;
            }
            n_outputs = 0;
            ink_b1.slot = u - ub0;
            b1_cur = { true, p, p + 1, ink_b1.carry[u], nullptr, 0, il };
            const auto * res = process_ubatch(hctx->get_ubatch(), gtype, hctx, status);
            b1_cur = {};
            if (!res) {
                return false;
            }
            ink_b1.graphs++;
            // in-call checkpoints: this graph wrote visit slot il of ubatch u (a later ubatch overwrites those rows)
            capture_ubatch(hctx->get_ubatch(), il, il + 1);
        }
    }
    if (!hctx->ink_b1_seek(ub0)) {
        LLAMA_LOG_ERROR("%s: [INKB1] cannot seek to ubatch %zu\n", __func__, ub0);
        return false;
    }
    status = GGML_STATUS_SUCCESS;
    return true;
}

bool llama_context::ink_b1_next(llama_memory_context_i * mctx, size_t i) {
    return i < ink_b1.n_ub && static_cast<llama_memory_hybrid_iswa_context *>(mctx)->ink_b1_seek(i);
}

static llm_graph_input_mem_hybrid_iswa_rel * ink_b1_mem_input(llm_graph_result * res) {
    for (auto & input : res->inputs) {
        if (auto * inp = dynamic_cast<llm_graph_input_mem_hybrid_iswa_rel *>(input.get())) {
            return inp;
        }
    }
    return nullptr;
}

// [INKB1] before the scheduler allocates a one-visit graph: the inputs its ubatch's earlier graphs kept are bound to
// their copies on the card (the scheduler places a tensor that has a buffer on that buffer's backend, the allocator
// skips it, and set_input leaves it alone)
void llama_context::ink_b1_bind(llm_graph_result * res) {
    auto * inp = ink_b1_mem_input(res);
    if (!inp || ink_b1.slot >= ink_b1.inputs.size()) {
        return;
    }
    auto & slot = ink_b1.inputs[ink_b1.slot];
    uint32_t bound = 0;
    for (int r = 0; r < llm_graph_input_mem_hybrid_iswa_rel::INK_B1_N_ROLES; ++r) {
        ggml_tensor * t = inp->ink_b1_role(r);
        const ink_b1_input & in = slot[r];
        if (!t || !in.filled || t->buffer || t->data || t->view_src || t->type != in.type ||
                !std::equal(t->ne, t->ne + GGML_MAX_DIMS, in.ne)) {
            continue;
        }
        if (ggml_backend_tensor_alloc(in.buf.get(), t, ggml_backend_buffer_get_base(in.buf.get())) != GGML_STATUS_SUCCESS) {
            continue;
        }
        bound |= 1u << r;
        if (r == 4) {
            inp->ink_b1_far_end = in.far_end;
        }
        ink_b1.bound++;
    }
    inp->ink_b1_bound = bound;
}

// [INKB1] after set_inputs: copy the large inputs this graph filled on the host to the card for its ubatch's later
// graphs. A copy that cannot be made leaves that input to be filled again by each graph (slower, same values).
void llama_context::ink_b1_capture(llm_graph_result * res) {
    ink_b1.n_started++; // the inputs are set: from here on the graph may run, the applies can no longer be given back
    auto * inp = ink_b1_mem_input(res);
    if (!inp || ink_b1.slot >= ink_b1.inputs.size()) {
        return;
    }
    auto & slot = ink_b1.inputs[ink_b1.slot];
    for (int r = 0; r < llm_graph_input_mem_hybrid_iswa_rel::INK_B1_N_ROLES; ++r) {
        ggml_tensor * t = inp->ink_b1_role(r);
        ink_b1_input & in = slot[r];
        if (!t || in.filled || (inp->ink_b1_bound & (1u << r)) || !t->buffer || !t->data || t->view_src ||
                !ggml_backend_buffer_is_host(t->buffer) || !ggml_is_contiguous(t)) {
            continue;
        }
        const size_t nb = ggml_nbytes(t);
        // the slot's copies stay within the bytes the group size was planned for (a larger input, e.g. the dense
        // full-attention mask of a deep cache without the near/far split, is filled by every graph instead)
        size_t held = nb;
        for (int k = 0; k < llm_graph_input_mem_hybrid_iswa_rel::INK_B1_N_ROLES; ++k) {
            if (k != r && slot[k].buf) {
                held += ggml_backend_buffer_get_size(slot[k].buf.get());
            }
        }
        if (held > ink_b1.input_budget) {
            continue;
        }
        if (!in.buf || ggml_backend_buffer_get_size(in.buf.get()) < nb) {
            in.buf.reset();
            in.buf.reset(ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(ink_b1.backend), nb));
            if (!in.buf) {
                continue;
            }
        }
        // a deferred sequence-prefix mask is filled on the card from row counts at copy time: fill its host bytes now
        if (t->type == GGML_TYPE_F16) {
            llama_kq_mask_deferred_fill_host(t);
        }
        ggml_tensor dst = *t;
        dst.buffer   = in.buf.get();
        dst.data     = ggml_backend_buffer_get_base(in.buf.get());
        dst.view_src = nullptr;
        ggml_backend_tensor_set(&dst, t->data, 0, nb);
        in.filled  = true;
        in.type    = t->type;
        std::copy(t->ne, t->ne + GGML_MAX_DIMS, in.ne);
        in.far_end = r == 4 ? inp->ink_b1_far_end : 0;
        ink_b1.input_bytes_max = std::max(ink_b1.input_bytes_max, nb);
    }
}

// [INKB1] the end of a layer-major call (or its failure): the last graph is done with the carries and copies
void llama_context::ink_b1_end() {
    if (!ink_b1.active) {
        return;
    }
    ggml_backend_sched_synchronize(sched.get());
    ink_b1.active = false;
    ink_b1.carry.clear();
    ink_b1.inputs.clear();
    ink_b1.carry_buf.reset();
    ink_b1.ctx.reset();
    ink_b1.slot = 0;
}

// [INKB1] a layer-major call that cannot finish (failure or exception): no binds, carries or kept inputs outlive it,
// and the memory is left as the normal order expects. true: no graph had started, the applies were given back (the
// memory is as before the call); false: the sequence was cleared. Either way nothing of the call is kept.
bool llama_context::ink_b1_abandon(llama_memory_context_i * mctx) noexcept {
    b1_cur = {};
    const bool   give_back = ink_b1.n_started == 0;
    const size_t n_ub      = ink_b1.n_ub;
    const llama_seq_id seq = ink_b1.seq;
    ink_b1_end();
    try {
        auto * hctx = static_cast<llama_memory_hybrid_iswa_context *>(mctx);
        auto * sj   = llama_sj_kvarn_cache(memory.get());
        if (give_back) {
            hctx->ink_b1_undo();
            if (sj) {
                sj->b1_sj_rewind();
            }
            return true;
        }
        // the cells of the last apply (what the memory holds after the call) before the clear
        hctx->ink_b1_seek(n_ub - 1);
        LLAMA_LOG_WARN("%s: [INKB1] removing memory module entries for seq_id = %d, pos = [0, +inf)\n", __func__, seq);
        memory->seq_rm(seq, -1, -1);
    } catch (...) {
        LLAMA_LOG_ERROR("%s: [INKB1] exception while giving the memory back\n", __func__);
    }
    return false;
}

// [INKB1] once per streamed prompt (at the streamer's release): calls, groups and visit graphs; with the INKSTREAM
// line above (visit uploads, GiB streamed) this shows the sweeps saved
void llama_context::ink_b1_log_prompt() {
    static const bool on = [] { const char * e = getenv("LLAMA_INK_B1"); return e && atoi(e) != 0; }();
    if (!on) {
        return;
    }
    const std::string why = ink_b1.normal_why ? std::string(" (last: ") + ink_b1.normal_why + ")" : std::string();
    LLAMA_LOG_WARN("%s: [INKB1] prompt: %llu layer-major calls, %llu ubatches in %llu groups (up to %zu per group): %llu "
            "visit sweeps instead of %llu, %llu one-visit graphs (%llu re-plans), %llu inputs read from card copies, carries "
            "up to %.0f MiB; %llu normal-order calls%s\n", __func__,
            (unsigned long long) ink_b1.calls, (unsigned long long) ink_b1.ubatches, (unsigned long long) ink_b1.groups,
            ink_b1.g_max, (unsigned long long) ink_b1.groups, (unsigned long long) ink_b1.ubatches,
            (unsigned long long) ink_b1.graphs, (unsigned long long) ink_b1.reallocs, (unsigned long long) ink_b1.bound,
            ink_b1.carry_bytes_max/1048576.0, (unsigned long long) ink_b1.normal_calls, why.c_str());
    ink_b1.calls = ink_b1.groups = ink_b1.ubatches = ink_b1.graphs = ink_b1.bound = ink_b1.normal_calls = ink_b1.reallocs = 0;
    ink_b1.g_max = 0;
    ink_b1.carry_bytes_max = ink_b1.input_bytes_max = 0;
    ink_b1.normal_why = nullptr;
}

// fork (CACHELOAN): the largest prompt that runs in chunks of the small reserve through the grown cache. From the measured
// costs: n/rows chunks against lending the cache, streamed ubatches and the refill; ink_min until both were measured.
// LLAMA_INK_LOAN_MIN_ROWS=N fixes it.
uint32_t llama_context::ink_loan_cross(uint32_t ink_min) const {
    static const long fixed = [] {
        const char * e = getenv("LLAMA_INK_LOAN_MIN_ROWS");
        return e && e[0] ? strtol(e, nullptr, 10) : -1l;
    }();
    // MCDET: a warm context must stream exactly the prompts a cold one streams, so the opt-in
    // LLAMA_INK_LOAN_MIN_ROWS crossover does not apply there either
    if (fixed >= 0 && !moe_cache_det) {
        return (uint32_t) std::max<long>(ink_loan_rows, std::min<long>(fixed, ink_min));
    }
    // fork (SURGE-cache, MCDET): a crossover from measured times makes the ubatch split of a prompt depend on history
    if (moe_cache_det || ink_loan_chunk_ms <= 0 || ink_loan_pass_ms <= 0) {
        return ink_min;
    }
    const uint32_t rows_s = std::max(512u, std::min(cparams.n_ubatch, 4096u));
    for (uint32_t n = ink_loan_rows + 1; n <= ink_min; ++n) {
        const double chunk  = ((n + ink_loan_rows - 1) / ink_loan_rows)*ink_loan_chunk_ms;
        const double stream = ink_loan_take_ms + ink_loan_refill_ms + ((n + rows_s - 1) / rows_s)*ink_loan_pass_ms;
        if (chunk > stream) {
            return n - 1;
        }
    }
    return ink_min;
}

// fork (CACHELOAN): give the loan back before a call that needs the normal reserve (boot cache size)
void llama_context::ink_loan_shrink(const char * why) {
    synchronize();
    pp_overlap_pending_loan = false;
    const int64_t t0 = ggml_time_us();
    for (ggml_backend_t backend : backend_ptrs) {
        auto dev = ggml_backend_get_device(backend);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        using reset_fn = bool (*)(ggml_backend_t);
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
        if (reset) {
            reset(backend);
        }
    }
    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_prev_active = nullptr;
    const size_t size0 = moe_cache->size();
    moe_cache->suspend();
    moe_cache->resize(ink_loan_boot);
    ink_swa_set(false, why); // fork (SWA-GROW): the window cache takes its boot cells back before the cache refills
    const bool ok = moe_cache->resume();
    ink_loan_grown   = false;
    ink_loan_regrown = false;
    sched_need_reserve = true;
    LLAMA_LOG_WARN("%s: [CACHELOAN] resize %.0f -> %.0f MiB (%s) in %.1f ms%s\n", __func__, size0/1048576.0,
            moe_cache->size()/1048576.0, why, (ggml_time_us() - t0)/1000.0, ok ? "" : ", refill failed (retried)");
}

// fork UBDEFAULT: pick the prompt rows for this reserve. Each rung from `rows` down to `floor` is sized with the
// real graph (no allocation). It is taken when the compute fits in free memory under the 23,552 MiB card line
// (plus 128 MiB for kernel temporaries, the same headroom the turn-scratch borrow uses), or when the whole GPU
// compute buffer fits in the unused tail of the KV cache (ub_loan_begin). Otherwise the next rung down is tried.
uint32_t llama_context::ub_fit_rows(uint32_t rows, uint32_t floor, uint32_t n_tokens, bool allow_loan) {
    if (!memory || model.no_alloc()) {
        return rows;
    }
    llama_kv_reserve_bound bound(ub_bound_next ? ub_bound_next_cache : nullptr, ub_bound_next);
    auto mctx = memory->init_full();
    if (!mctx) {
        return rows;
    }
    const char * loan_env = getenv("LLAMA_UB_KV_LOAN");
    // fork (UBPEER, COORD 12-04): a built-in MTP helper that shares this compute may stay attached during the loan. It
    // cannot use the lent buffer (ggml-alloc never adopts a borrowed donor buffer), so it allocates its own compute
    // buffer of its reserve size; the loan is taken only when that size plus the headroom fits in owned free memory.
    // Opt-in (LLAMA_UB_LOAN_PEER=1) for v0.8.0.5: no measured gain yet (Qwen4 runs B1, which keeps the loan off anyway).
    // Unset or 0 = old rule (no loan with a helper). Another KV-scratch user still keeps the plain path.
    const char * peer_env = getenv("LLAMA_UB_LOAN_PEER");
    const bool peer_loan = compute_peer != nullptr && compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            ((peer_env && atoi(peer_env) != 0) ||
             // fork (QW4NEXT merge, COORD 12-04): the Q4ARCH-G4 T6 MTP-on prompt batches (default on for Qwen4, measured with
             // the peer loan on) keep the peer loan on for Qwen4 unless LLAMA_UB_LOAN_PEER=0; every other model keeps the
             // v0.8.0.5 opt-in rule (LLAMA_UB_LOAN_PEER=1)
             (llama_q4_mtp_ub_enabled(model) && !(peer_env && peer_env[0] == '0')));
    // fork (Q4ARCH-G4): allow Qwen4 MTP prompt ubatches below LLAMA_B1_MIN_TOKENS to take a mixed KV-tail loan
    // while B1 is idle; b1_prepare() releases any loan before B1 starts.
    const bool q4_mtp_ub = llama_q4_mtp_ub_enabled(model) && peer_loan;
    const bool b1_may_run = b1 != nullptr && (int64_t) n_tokens >= llama_b1_min_tokens();
    const bool loan_ok = allow_loan && !(loan_env && loan_env[0] == '0') && (compute_peer == nullptr || peer_loan) && mtp_scratch_clients.empty() &&
            !mtp_scratch_active && b1_kv_backend == nullptr && (!b1 || (q4_mtp_ub && !b1_may_run));
    // The helper is measured at the loan floor rows (the target's boot reserve rows, the donor size it shares otherwise);
    // while the loan is out its prompt rows are capped there (prompt_buffers_resize), so this is what it allocates.
    if (loan_ok && peer_loan && ub_peer_need.empty() && ub_peer_tries < 3) {
        if (!ub_peer_need_measure(std::max<uint32_t>(64, floor))) {
            ub_peer_need.clear();
            ub_peer_rows = 0;
            ub_peer_tries++;
        }
    }
    // a helper whose reserve could not be measured keeps the plain path
    const bool peer_known = !peer_loan || ub_peer_need.size() == backend_ptrs.size();
    const bool tight = (mtp_prefill_async || mtp_reserve_tight) && !cparams.embeddings &&
            (!cparams.embeddings_nextn || cparams.embeddings_nextn_masked);
    const uint32_t first = rows;
    // fork (UBSTEP): LLAMA_UB_STEP_FINE=1 tops a short KV loan up with owned chunks and tries 3072/1536/768 rungs
    const bool step_fine = llama_ub_step_fine_on();
    const char * loan_off_why = loan_ok && peer_known ? nullptr : loan_ok ? "the MTP helper's compute size could not be measured" :
            !allow_loan ? "multi-user shared slots (owned VRAM only)" :
            (loan_env && loan_env[0] == '0') ? "LLAMA_UB_KV_LOAN=0" :
            (b1_kv_backend != nullptr || b1) ? "B1 layer-major prefill owns the KV scratch" :
            (!mtp_scratch_clients.empty() || mtp_scratch_active) ? "an MTP KV scratch user" :
            "a helper context shares this compute";
    size_t first_need_mib = 0;          // need at the -ub rung (log only)
    // log only: the user's -ub (the fine cap may have lowered `first` below it)
    const uint32_t ub_shown = step_fine && cparams.n_ubatch > first ? cparams.n_ubatch : first;
    const char * last_why = nullptr;    // last loan decline (log only)
    // gf_res_reserve was sized for the last reserve (512 rows at boot); several arches budget nodes per row.
    gf_res_reserve.reset(new llm_graph_result(graph_max_nodes(rows)));
    std::vector<size_t> sizes(backend_ptrs.size());
    // fork (PLOAN): the kept bank pages count as free; a rung that fits only with them gets them lent too
    size_t ploan_kept = llama_ink_ploan_on() && moe_cache && moe_cache->partial() ? moe_cache->kept_bytes() : 0;
    bool trimmed_peer = false;
    bool reclaimed = false; // fork (VISROT)
    for (;;) {
        std::fill(sizes.begin(), sizes.end(), 0);
        const uint32_t outputs = tight ? 0 : std::min(rows, ubloan_outputs_max());
        auto * gf = graph_reserve(rows, cparams.n_seq_max, outputs, mctx.get(), true, sizes.data());
        bool fits = gf != nullptr;
        bool fits_owned = fits;
        size_t gpu = SIZE_MAX;
        int n_gpu = 0;
        size_t need_mib = 0, free_mib = 0;
        bool head_ok = true;
        size_t loan_avail = 0, loan_headroom = 0; // fork (UBSTEP): the GPU's numbers, for the owned top-up budget
        for (size_t i = 0; gf && i < backend_ptrs.size(); ++i) {
            if (backend_ptrs[i] == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
            auto dev = ggml_backend_get_device(backend_ptrs[i]);
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            ++n_gpu;
            gpu = i;
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(dev, &free, &total);
            const size_t card_limit = (size_t) 23552 << 20;
            size_t ink_pool_extra = 0;
            if (ink_stream && ink_stream->armed()) {
                const auto & hp = model.hparams;
                uint32_t ff_max = 0;
                for (uint32_t il = 0; il < hp.n_layer(); ++il) { ff_max = std::max(ff_max, hp.n_ff_exp(il)); }
                const double per_row = 1.25 * 4.0 * hp.n_expert_used_max() * (hp.n_embd + 3.0 * ff_max);
                ink_pool_extra = (size_t) (per_row * rows);
            }
            size_t headroom = std::max<size_t>(256u << 20, total > card_limit ? total - card_limit + (192u << 20) : 0);
            if (total > 0 && total < ((size_t) 20u << 30)) {
                // On small cards (<20 GB), preserve the fit's verified free margin plus pool/graph cushion
                // so higher dynamic ub rungs stay within headed/headless card caps.
                // When INKSTREAM is armed, ink_pool_extra already accounts for routed activation scratch.
                const uint32_t slack_mib = (ink_stream && ink_stream->armed()) ? 192u : 320u;
                const size_t fit_guard = ((size_t) cparams.fit_margin_free_mib + slack_mib) << 20;
                headroom = std::max<size_t>(headroom, std::max<size_t>((size_t) 384u << 20, fit_guard));
            }
            headroom += ink_pool_extra;
            // Account for mtp_hidden handoff staging growth outside the compute graph so dynamic ub rungs
            // stay strictly <= GPU total - 1,024 MiB (eliminating +9/+15 MiB overshoots at cliff edges).
            size_t handoff_growth = 0;
            if (mtp_hidden.ring && ubatch_rows_cb && !mtp_ingraph.active && dev == model.dev_output()) {
                const size_t hb = GGML_PAD(((size_t) rows + 1) * model.hparams.n_embd_nextn() * sizeof(float), 2u << 20);
                const size_t cur_hb = mtp_hidden.buf ? ggml_backend_buffer_get_size(mtp_hidden.buf.get()) : 0;
                handoff_growth = hb > cur_hb ? hb - cur_hb : 0;
            }
            // The current compute buffer is released before the new one is allocated.
            const size_t held = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            const size_t avail = free + held + ploan_kept;
            need_mib = std::max(need_mib, (sizes[i] + handoff_growth + headroom) >> 20);
            free_mib = avail >> 20;
            fits = fits && sizes[i] + handoff_growth + headroom <= avail;
            fits_owned = fits_owned && sizes[i] + handoff_growth + headroom <= avail - ploan_kept;
            // A loan moves only the graph buffer; pool temporaries still need the headroom in free memory.
            // UBPEER: so does the MTP helper's own compute buffer (it cannot share the lent one).
            // fork (Q4ARCH-G4): also account for mtp_hidden handoff staging above ub_peer_need's 64 MiB pad so peak stays <= 23,552 MiB.
            const size_t handoff_extra = (q4_mtp_ub && handoff_growth > (64u << 20)) ? handoff_growth - (64u << 20) : 0;
            const size_t peer_need = (peer_loan && peer_known ? ub_peer_need[i] : 0) + handoff_extra;
            head_ok = head_ok && headroom + peer_need <= avail;
            loan_avail = avail > peer_need ? avail - peer_need : 0;
            loan_headroom = headroom;
        }
        if (rows == first) {
            first_need_mib = need_mib;
        }
        if (fits) {
            if (rows != first) {
                LLAMA_LOG_INFO("%s: dynamic ub %u -> %u rows (fits in free memory: need %zu MiB, free %zu MiB)\n",
                        __func__, first, rows, need_mib, free_mib);
                // fork (UBSTEP, log only): a -ub that is not honored is visible without -v (one line per change)
                if (ub_warn_first != first || ub_warn_rows != rows) {
                    ub_warn_first = first;
                    ub_warn_rows = rows;
                    LLAMA_LOG_WARN("%s: -ub %u not honored: prompt ubatch %u rows (%u rows need %zu MiB incl. headroom, "
                            "free %zu MiB; last KV loan decline: %s%s)\n", __func__, ub_shown, rows, first, first_need_mib, free_mib,
                            last_why ? last_why : "none",
                            step_fine ? "" : "; LLAMA_UB_STEP_FINE=1 tries finer rungs and a topped-up loan");
                }
            }
            if (ploan_kept > 0 && !fits_owned) {
                ink_ploan_give_back("the exact-fit rung needs them");
            }
            return rows;
        }
        // The floor is the boot reserve size: it always fits in owned memory, never lend for it.
        if (rows <= floor) {
            if (floor != first && (ub_warn_first != first || ub_warn_rows != floor)) {
                ub_warn_first = first;
                ub_warn_rows = floor;
                LLAMA_LOG_WARN("%s: -ub %u not honored: prompt ubatch %u rows (floor; %u rows need %zu MiB incl. headroom, "
                        "free %zu MiB; last KV loan decline: %s)\n", __func__, ub_shown, floor, first, first_need_mib, free_mib,
                        last_why ? last_why : "none");
            }
            return floor;
        }
        // Once per fit on a single GPU, detach peer caches and trim unused CUDA pool before stepping down ub
        // so prior-turn temporaries never cause a Turn-2/3 ub cliff (with or without an MTP peer).
        if (!trimmed_peer && n_gpu == 1 && gpu != SIZE_MAX) {
            trimmed_peer = true;
            synchronize();
            detach_compute_borrower();
            for (auto & res : gf_res_prev) { if (res) { res->reset(); } }
            gf_res_prev_active = nullptr;
            auto * dev = ggml_backend_get_device(backend_ptrs[gpu]);
            auto reset = (bool (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
            auto trim  = (size_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_pool_trim");
            if (reset && trim && reset(backend_ptrs[gpu])) {
                const size_t released = trim(backend_ptrs[gpu]);
                if (released > 0) {
                    LLAMA_LOG_INFO("%s: [UB-TRIM] trimmed %.2f MiB unused CUDA pool before ub step-down\n", __func__, released / 1048576.0);
                    continue;
                }
            }
            if (q4_mtp_ub) {
                continue;
            }
        }
        if (gf && loan_ok && peer_known && head_ok && n_gpu == 1 && ploan_kept > 0) {
            // fork (PLOAN): the KV-tail loan's pool temporaries need the kept pages free, as with the whole cache lent
            ink_ploan_give_back("the KV-tail loan needs them");
            ploan_kept = 0;
        }
        const char * why = loan_off_why ? loan_off_why : !gf ? "graph reserve failed" : !head_ok ? "headroom above free memory" :
                n_gpu != 1 ? "not exactly one GPU" : nullptr;
        // fork (UBSTEP): owned chunks may top the loan up to free memory minus the headroom
        const size_t owned_budget = (step_fine || q4_mtp_ub) && loan_avail > loan_headroom ? loan_avail - loan_headroom : 0;
        if (gf && loan_ok && peer_known && head_ok && n_gpu == 1 && ub_loan_begin(rows, n_tokens, gpu, sizes[gpu], gf, owned_budget, &why)) {
            if (rows != first && (ub_warn_first != first || ub_warn_rows != rows)) { // log only
                ub_warn_first = first; ub_warn_rows = rows;
                LLAMA_LOG_WARN("%s: -ub %u not honored: prompt ubatch %u rows in the KV loan (%u rows need %zu MiB incl. headroom, free %zu MiB; last decline: %s)\n",
                        __func__, ub_shown, rows, first, first_need_mib, free_mib, last_why ? last_why : "none");
            }
            return rows;
        }
        // fork (VISROT): a resident image projector (llama-server --mmproj-rotate) leaves the card before the ladder
        // steps down (once per fit, after the free-memory and KV-loan tries); this rung is measured again. The server
        // puts it back when the next image is encoded.
        if (!reclaimed && gf && vram_reclaim_held()) {
            reclaimed = true;
            synchronize();
            const size_t freed = vram_reclaim_cb(vram_reclaim_ud, true);
            LLAMA_LOG_WARN("%s: [VISROT] image projector evicted for a %u-row prompt ubatch (need %zu MiB incl. headroom, "
                    "free %zu MiB before, %zu MiB freed)\n", __func__, rows, need_mib, free_mib, freed >> 20);
            continue;
        }
        const uint32_t next = llama_ub_step_next(rows, floor, step_fine || q4_mtp_ub);
        last_why = why ? why : "declined";
        LLAMA_LOG_INFO("%s: dynamic ub step down %u -> %u rows (need %zu MiB incl. headroom, free %zu MiB, no KV loan: %s)\n",
                __func__, rows, next, need_mib, free_mib, last_why);
        rows = next;
    }
}

// fork UBDEFAULT: lend the unused KV tail to the target's prompt compute (Jake 11-20 design: the ub starts high
// and the context takes the space back as it fills). Same mechanism as the MTP prefill scratch (scratch_borrow +
// ggml_backend_sched_set_buffers). Only the graph compute buffer moves; the backend pool stays owned.
// fork (UBPEER): the MTP helper's compute reserve size per backend, measured with the helper's own reserve shape (its
// reserve rows, outputs as its sched_reserve uses them, its full memory). The helper re-reserves afterwards (its graph
// state was reset by the measurement; the loan's target reserve detaches it anyway).
bool llama_context::ub_peer_need_measure(uint32_t rows) {
    llama_context * peer = compute_peer;
    if (!peer || !peer->memory || !peer->sched || peer->backend_ptrs.size() != backend_ptrs.size()) {
        return false;
    }
    auto mctx = peer->memory->init_full();
    if (!mctx) {
        return false;
    }
    const uint32_t n_tokens = std::min({peer->cparams.n_ctx, peer->cparams.n_ubatch, rows});
    const uint32_t n_seqs = peer->cparams.n_seq_max;
    const bool tight = (peer->mtp_prefill_async || peer->mtp_reserve_tight) && !peer->cparams.embeddings &&
        (!peer->cparams.embeddings_nextn || peer->cparams.embeddings_nextn_masked);
    const uint32_t n_outputs = tight ? 0 : std::min(n_tokens, peer->ubloan_outputs_max());
    // the helper's reserve keeps the larger of its prompt and its generation graph (sched_reserve), so measure both
    std::vector<size_t> pp(peer->backend_ptrs.size(), 0), tg(peer->backend_ptrs.size(), 0);
    peer->synchronize();
    auto * gf_pp = peer->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get(), true, pp.data());
    const uint32_t n_tg = std::min<uint32_t>(std::max<uint32_t>(n_seqs, 64), peer->cparams.n_ubatch);
    auto * gf_tg = gf_pp ? peer->graph_reserve(n_tg, n_seqs, n_tg, mctx.get(), true, tg.data()) : nullptr;
    peer->sched_need_reserve = true;
    if (!gf_pp || !gf_tg) {
        return false;
    }
    // + 64 MiB per device for what the reserve does not size (the MTP hidden-state handoff ring may grow, pool rounding)
    ub_peer_need.assign(pp.size(), 0);
    size_t total = 0;
    for (size_t i = 0; i < pp.size(); ++i) {
        const auto dev = ggml_backend_get_device(peer->backend_ptrs[i]);
        const bool gpu = dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU;
        ub_peer_need[i] = std::max(pp[i], tg[i]) + (gpu ? (64u << 20) : 0);
        total += ub_peer_need[i];
    }
    ub_peer_rows = n_tokens;
    LLAMA_LOG_INFO("%s: MTP helper compute %.1f MiB at %u prompt rows (own buffer while the KV-tail loan is out, its prompt "
            "rows capped there; LLAMA_UB_LOAN_PEER=1 opt-in)\n", __func__, total / 1048576.0, n_tokens);
    return true;
}

bool llama_context::ub_loan_begin(uint32_t rows, uint32_t n_tokens, size_t gpu, size_t bytes, ggml_cgraph * gf,
        size_t owned_budget, const char ** why) {
    auto * cache = llama_sj_kvarn_cache(memory.get());
    if (!cache || !bytes || !gf) {
        if (why) { *why = !cache ? "no single attention KV cache to lend from" : "empty compute graph"; }
        return false;
    }
    auto * backend = backend_ptrs[gpu];
    auto * buft = backend_buft[gpu];
    size_t chunk_bytes = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        auto * node = ggml_graph_node(gf, i);
        if (!node->view_src && !node->data && ggml_backend_sched_get_tensor_backend(sched.get(), node) == backend) {
            chunk_bytes = std::max(chunk_bytes, ggml_backend_buft_get_alloc_size(buft, node));
        }
    }
    if (!chunk_bytes) {
        if (why) { *why = "no GPU compute tensor"; }
        return false;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t largest = chunk_bytes;
    // The lent tail starts past every cell this call writes plus later calls of the same prompt (8 batches).
    const uint64_t guard64 = (uint64_t) n_tokens + 8ull * std::max(rows, cparams.n_batch);
    const uint32_t guard = (uint32_t) std::min<uint64_t>(guard64, UINT32_MAX - 1024);
    const bool q4_mtp_ub = llama_q4_mtp_ub_enabled(model) && compute_peer != nullptr &&
            compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    if (llama_ub_step_fine_on() || q4_mtp_ub) {
        // UBSTEP: the mixed plan's owned chunk holds every tensor the KV chunks cannot. Inputs/leaves are not graph
        // nodes, but GPU consumers get a copy in this compute buffer (e.g. the KQ mask at depth), so size from them too.
        size_t largest_all = largest;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            auto * node = ggml_graph_node(gf, i);
            if (ggml_backend_sched_get_tensor_backend(sched.get(), node) != backend) {
                continue;
            }
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                const ggml_tensor * src = node->src[k];
                if (src && !src->view_src && !src->data && (src->op == GGML_OP_NONE || (src->flags & GGML_TENSOR_FLAG_INPUT))) {
                    largest_all = std::max(largest_all, ggml_backend_buft_get_alloc_size(buft, src));
                }
            }
        }
        if (!q4_mtp_ub) {
            return ub_loan_begin_fine(rows, cache, backend, buft, bytes, largest_all, guard, owned_budget, why);
        }
        // fork (Q4ARCH-G4): try 8-batch guard first, then tighter guards at high fill; co-borrow draft KV up to 32 chunks
        auto * peer_cache = llama_sj_kvarn_cache(compute_peer->memory.get());
        const uint32_t guards[3] = {
            guard,
            (uint32_t) std::min<uint64_t>((uint64_t) n_tokens + rows, UINT32_MAX - 1024),
            std::min<uint32_t>(n_tokens, UINT32_MAX - 1024),
        };
        for (int gi = 0; gi < 3; ++gi) {
            if (gi > 0 && guards[gi] >= guards[gi - 1]) { continue; }
            if (ub_loan_begin_fine(rows, cache, backend, buft, bytes, largest_all, guards[gi], owned_budget, why,
                        32, 1, peer_cache, true)) {
                return true;
            }
        }
        return false;
    }
    // Fewest, largest chunks first (inputs and leaves are not in the node scan; big chunks leave room to pack),
    // then smaller ones while the per-layer KV tails cannot hold a chunk; at most 16 views.
    std::vector<ggml_backend_buffer_ptr> views;
    size_t chunks = 0;
    size_t views_got = 0; // fork (UBSTEP): views the last try got (log only)
    for (size_t parts : {2u, 4u, 8u, 12u}) {
        chunk_bytes = GGML_PAD(std::max(largest + (largest >> 2), bytes / parts), alignment);
        chunks = (bytes + chunk_bytes - 1) / chunk_bytes + 2;
        if (chunks > 16) {
            break;
        }
        views = cache->scratch_borrow(buft, chunk_bytes, chunks, 0, guard,
                [](void * user) { static_cast<llama_context *>(user)->ub_loan_end(); }, this);
        views_got = views.size();
        if (views.size() >= chunks) {
            break;
        }
        if (!views.empty()) {
            cache->scratch_release();
            views.clear();
        }
    }
    if (views.empty() || views.size() < chunks) {
        if (why) {
            // log only: the base loan needs every chunk in the KV tails (LLAMA_UB_STEP_FINE=1 tops it up)
            const char * tw = nullptr;
            const auto tails = cache->scratch_tails(buft, guard, &tw);
            size_t loanable = 0, biggest = 0;
            for (size_t t : tails) { loanable += t; biggest = std::max(biggest, t); }
            static thread_local char buf[256];
            snprintf(buf, sizeof(buf), "%s: compute %.0f MiB, loanable %.0f MiB in %zu KV tails (largest %.0f MiB), "
                    "%zu of %zu chunks of %.0f MiB fit", tw ? tw : "the KV tails cannot hold the chunks",
                    bytes / 1048576.0, loanable / 1048576.0, tails.size(), biggest / 1048576.0, views_got, chunks,
                    chunk_bytes / 1048576.0);
            *why = buf;
        }
        return false;
    }
    ub_loan_cache = cache;
    ub_loan_backend = backend;
    ub_loan_views = std::move(views);
    ub_loan_active = true;
    // The lent buffers are placed by the next sched_reserve, also when the rows did not change.
    sched_need_reserve = true;
    LLAMA_LOG_INFO("%s: dynamic ub %u rows: compute %.2f MiB lent from the unused KV tail (%zu x %.2f MiB, guard %u "
            "tokens; LLAMA_UB_KV_LOAN=0 off)\n", __func__, rows, bytes / 1048576.0, chunks, chunk_bytes / 1048576.0, guard);
    return true;
}

// fork (UBSTEP, LLAMA_UB_STEP_FINE=1): the chunk size is fitted to the KV tails (so a 230 MiB tail holds two chunks
// of 115 MiB, not one of 116), and chunks the tails cannot hold are allocated fresh within free memory minus the
// headroom. The current compute buffer is released first (the fit counted it as free, as for a plain reserve).
bool llama_context::ub_loan_begin_fine(uint32_t rows, llama_kv_cache * cache, ggml_backend_t backend,
        ggml_backend_buffer_type_t buft, size_t bytes, size_t largest, uint32_t guard, size_t owned_budget, const char ** why,
        size_t max_chunks, size_t slack, llama_kv_cache * peer_cache, bool q4_mix_fill) {
    static thread_local char buf[320];
    const char * tw = nullptr;
    const size_t use_slack = slack > 0 ? slack : llama_ub_step_fine_slack();
    auto tails = cache->scratch_tails(buft, guard, &tw);
    if (peer_cache && peer_cache != cache) {
        const auto p_tails = peer_cache->scratch_tails(buft, guard, nullptr);
        tails.insert(tails.end(), p_tails.begin(), p_tails.end());
    }
    if (tails.empty()) {
        if (why) { *why = tw ? tw : "no unused KV tail"; }
        return false;
    }
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    llama_ub_loan_plan_t plan = llama_ub_loan_plan(bytes, largest, alignment, tails, owned_budget, max_chunks, use_slack);
    if (!plan.ok) {
        // UBSTEP: the equal plan needs chunks >= 1.25x the largest tensor; when no tail holds one, the tails take
        // tail-sized chunks and one owned chunk takes the big tensors (mixed plan, same owned budget)
        const llama_ub_loan_plan_t mixed = llama_ub_loan_plan_mixed(bytes, largest, alignment, tails, owned_budget, max_chunks, use_slack);
        if (mixed.ok) {
            plan = mixed;
        } else if (why) {
            snprintf(buf, sizeof(buf), "%s; mixed: %s: compute %.0f MiB, loanable %.0f MiB in %zu KV tails, largest tensor %.0f MiB, "
                    "owned budget %.0f MiB", plan.why, mixed.why, bytes / 1048576.0, plan.kv_bytes / 1048576.0, tails.size(),
                    largest / 1048576.0, owned_budget / 1048576.0);
            *why = buf;
        }
    }
    if (!plan.ok) {
        return false;
    }
    // fork (Q4ARCH-G4): Qwen4 keeps res_hc (128 MiB) live beside ffn_down_exps (256 MiB); size the owned chunk up to
    // owned_budget and borrow all available KV tails (0 extra VRAM) so mixed-chunk packing never overflows.
    size_t desired_owned = plan.owned_chunk;
    if (q4_mix_fill && plan.mixed) {
        size_t fit_c = 0;
        for (size_t u : tails) { fit_c += u / plan.chunk; }
        const size_t owned_cap = llama_ub_align_down(owned_budget, alignment);
        const size_t big_floor = llama_ub_align_up(2 * largest + (largest >> 1), alignment);
        if (owned_cap >= plan.owned_chunk) {
            desired_owned = std::min(owned_cap, std::max(plan.owned_chunk, big_floor));
            plan.owned_chunk = desired_owned;
        }
        plan.n_kv = std::min(fit_c, max_chunks - 2);
        plan.n_total = plan.n_kv + 1;
    }
    const size_t want_kv = plan.mixed ? plan.n_kv : plan.n_total;
    auto cancel_cb = [](void * user) { static_cast<llama_context *>(user)->ub_loan_end(); };
    auto views = cache->scratch_borrow(buft, plan.chunk, want_kv, 0, guard, cancel_cb, this);
    const bool main_borrowed = !views.empty();
    bool peer_borrowed = false;
    if (peer_cache && peer_cache != cache && views.size() < want_kv) {
        auto pviews = peer_cache->scratch_borrow(buft, plan.chunk, want_kv - views.size(), 0, guard, cancel_cb, this);
        peer_borrowed = !pviews.empty();
        for (auto & v : pviews) { views.push_back(std::move(v)); }
    }
    const size_t planned_kv = plan.n_kv;
    if (!llama_ub_loan_regrade(plan, views.size(), alignment, owned_budget, max_chunks)) {
        if (main_borrowed) { cache->scratch_release(); }
        if (peer_borrowed) { peer_cache->scratch_release(); }
        if (why) {
            snprintf(buf, sizeof(buf), "KV tails gave %zu of %zu planned chunks of %.0f MiB; owned top-up %zu x %.0f MiB, budget %.0f MiB%s",
                    views.size(), planned_kv, plan.chunk / 1048576.0, plan.n_owned, plan.owned_chunk / 1048576.0,
                    owned_budget / 1048576.0, plan.mixed ? " (mixed plan)" : "");
            *why = buf;
        }
        return false;
    }
    if (q4_mix_fill && plan.mixed) {
        const size_t owned_cap = llama_ub_align_down(owned_budget, alignment);
        if (owned_cap >= plan.owned_chunk) {
            plan.owned_chunk = std::min(owned_cap, std::max(plan.owned_chunk, desired_owned));
        }
    }
    const size_t n_kv = plan.n_kv;
    const size_t n_owned = plan.n_owned;
    std::vector<ggml_backend_buffer_ptr> owned;
    if (n_owned > 0) {
        // fork (Q4ARCH-G4): detach any helper referencing donor_arena first so releasing target compute actually frees it
        detach_compute_borrower();
        // release the current compute buffer before the owned chunks are allocated (as ub_loan_end does)
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());
            for (auto & res : gf_res_prev) {
                if (res) {
                    res->reset();
                }
            }
            gf_res_prev_active = nullptr;
            if (gf_res_reserve) {
                gf_res_reserve->reset();
            }
            auto * dev = ggml_backend_get_device(backend);
            using reset_fn = bool (*)(ggml_backend_t);
            auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
            GGML_ASSERT(!reset || reset(backend));
            ggml_backend_sched_reset(sched.get());
            GGML_ASSERT(ggml_backend_sched_set_buffer(sched.get(), backend, nullptr));
        }
        sched_need_reserve = true;
        for (size_t i = 0; i < n_owned; ++i) {
            ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(buft, plan.owned_chunk);
            if (!b) {
                owned.clear();
                if (main_borrowed) { cache->scratch_release(); }
                if (peer_borrowed) { peer_cache->scratch_release(); }
                if (why) { *why = "owned top-up allocation failed"; }
                return false;
            }
            owned.emplace_back(b);
        }
    }
    ub_loan_cache = main_borrowed ? cache : nullptr;
    ub_loan_peer_cache = peer_borrowed ? peer_cache : nullptr;
    ub_loan_backend = backend;
    ub_loan_views = std::move(views);
    ub_loan_owned = std::move(owned);
    ub_loan_active = true;
    sched_need_reserve = true;
    // log: WARN (visible without -v) when the loan shape changes, INFO otherwise; the gate greps "[UBSTEP] KV loan"
    size_t * last_key = ub_loan_log_key;
    const bool changed = last_key[0] != rows || last_key[1] != n_kv || last_key[2] != n_owned || last_key[3] != plan.owned_chunk;
    last_key[0] = rows; last_key[1] = n_kv; last_key[2] = n_owned; last_key[3] = plan.owned_chunk;
    llama_log_internal(changed ? GGML_LOG_LEVEL_WARN : GGML_LOG_LEVEL_INFO, "%s: [UBSTEP] KV loan engaged: prompt ubatch %u rows: compute %.2f MiB, "
            "%zu KV chunks x %.2f MiB lent from the unused KV tail (loanable %.0f MiB) + %zu owned x %.2f MiB (%s plan, "
            "largest tensor %.0f MiB, owned budget %.0f MiB, guard %u tokens; %s off)\n", __func__, rows,
            bytes / 1048576.0, n_kv, plan.chunk / 1048576.0, plan.kv_bytes / 1048576.0, n_owned, plan.owned_chunk / 1048576.0,
            plan.mixed ? "mixed" : "equal", largest / 1048576.0, owned_budget / 1048576.0, guard,
            q4_mix_fill ? "LLAMA_Q4_MTP_UB=0" : "LLAMA_UB_STEP_FINE=0");
    return true;
}

void llama_context::ub_loan_end() {
    if (!ub_loan_active) {
        return;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr;
        if (gf_res_reserve) {
            gf_res_reserve->reset();
        }
        auto * dev = ggml_backend_get_device(ub_loan_backend);
        using reset_fn = bool (*)(ggml_backend_t);
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
        GGML_ASSERT(!reset || reset(ub_loan_backend));
        ggml_backend_sched_reset(sched.get());
        GGML_ASSERT(ggml_backend_sched_set_buffer(sched.get(), ub_loan_backend, nullptr));
    }
    // Attention can read masked padding before it applies the mask. Remove scratch NaNs from unused KV.
    for (auto & view : ub_loan_views) {
        ggml_backend_buffer_clear(view.get(), 0);
    }
    ub_loan_views.clear();
    ub_loan_owned.clear(); // fork (UBSTEP): owned top-up chunks (never KV memory), empty unless LLAMA_UB_STEP_FINE=1
    ub_loan_active = false;
    ub_loan_backend = nullptr;
    auto * cache = ub_loan_cache;
    auto * peer_cache = ub_loan_peer_cache;
    ub_loan_cache = nullptr;
    ub_loan_peer_cache = nullptr;
    if (cache) { cache->scratch_release(); }
    if (peer_cache) { peer_cache->scratch_release(); }
    sched_need_reserve = true;
    LLAMA_LOG_INFO("%s: dynamic ub KV loan returned\n", __func__);
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    const llama_ple_warm_activity_guard ple_warm_guard;
    h_nextn_dev_last_written = false;
    gdn_fold_wait(); // [FOLDAHEAD] the fold writes the checkpoint rows this decode reads
    LLAMA_HOSTPROF_SCOPE(model.arch == LLM_ARCH_DFLASH ? "dft.decode" : "tgt.decode");
    // Wait for any in-flight async DSpine inject before warm join, memory updates, phase switches, or graph prep.
    if (pipe_inject_pending) {
        synchronize();
    }
    if (!prompt_warm_join()) {
        return -2;
    }
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && compute_peer != nullptr &&
            compute_peer->prompt_warm_running()) {
        const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
        if (shared_experts && strcmp(shared_experts, "1") == 0 && !compute_peer->prompt_warm_join()) {
            return -2;
        }
    }
    // one-shot tag: read on entry, clear on every return, including the encode fallback and errors
    const enum llama_decode_phase tagged =
            (next_decode_phase == LLAMA_DECODE_PHASE_PROMPT || next_decode_phase == LLAMA_DECODE_PHASE_GENERATION)
                    ? next_decode_phase
                    : LLAMA_DECODE_PHASE_UNKNOWN;
    sampler_reserve_check(); // fork SAMPKEEP: a sampler change of the same composition keeps the reserve
    // fork PPLAN: the prompt-rows hint is one-shot like the phase tag
    call_prompt_rows = next_prompt_rows;
    struct decode_phase_reset {
        llama_context * ctx;
        ~decode_phase_reset() {
            ctx->next_decode_phase = LLAMA_DECODE_PHASE_UNKNOWN;
            ctx->next_prompt_rows  = 0;
            ctx->call_prompt_rows  = 0;
        }
    } phase_reset{this};

    if (!mtp_feedback.active) {
        mtp_feedback.valid = false;
    }
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    decode_call_phase = tagged;
    struct moe_keep_reset {
        llama_context * ctx;
        ~moe_keep_reset() {
            ctx->decode_call_phase = LLAMA_DECODE_PHASE_UNKNOWN;
            // drop a trunk map so a later encode, or the next untagged call, cannot see it
            ctx->sync_moe_keep();
        }
    } keep_reset{this};
    sync_moe_keep();

    // in-call checkpoints: a request is for this call only; an older one's copies are dropped here
    if (!ckpt_armed) {
        ckpt_caps.clear();
    }
    ckpt_armed = false;
    ckpt_sel   = -1;

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const bool has_state_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].state_row >= 0;
    if (has_state_row && !supports_state_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read state rows (needs an MTP context and an h_nextn device buffer in ctx_state_src)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                const auto sampler = sampling.samplers.find(seq_id);
                if (seq_output_count[seq_id] > 1 && sampler != sampling.samplers.end()) {
                    // multi-row (speculative verification) sampling needs every sampler of the chain on the backend:
                    // a partially offloaded chain would leave rows unsampled and abort in the graph build
                    if (!llama_sampler_backend_rows_ready(sampler->second)) {
                        LLAMA_LOG_ERROR("%s: backend sampler '%s' requires at most one output token per sequence (seq_id %d had %d)\n",
                                __func__, llama_sampler_name(sampler->second), seq_id, seq_output_count[seq_id]);
                        return -1;
                    }
                }
            }
        }
    }

    llama_hostprof::push(model.arch == LLM_ARCH_DFLASH ? "dft.prep" : "tgt.prep");
    struct hostprof_prep_pop { bool on = true; void done() { if (on) { llama_hostprof::pop(); on = false; } } ~hostprof_prep_pop() { done(); } } hostprof_prep;
    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // [PLEPF] start reading the PLE pages of a prompt call; stopped when the call returns
    ple_pf_init();
    struct ple_pf_guard {
        llama_ple_prefetch * p = nullptr;
        ~ple_pf_guard() {
            if (p) {
                p->stop();
            }
        }
    } ple_pf_g;
    // LLAMA_PLE_PF_LATE=1: start the reads after b1_prepare, so its host pins and output buffers
    // (which can push freshly read PLE pages out of the page cache) are already in place
    static const bool ple_pf_late = [] { const char * e = getenv("LLAMA_PLE_PF_LATE"); return e && atoi(e) != 0; }();
    if (ple_pf && !ple_pf_late && ple_pf->start(batch_inp, balloc->get_batch().pos[0])) {
        ple_pf_g.p = ple_pf.get();
    }

    if (auto * kv = llama_sj_kvarn_cache(memory.get()); kv && !kv->scratch_safe(n_tokens_all)) {
        kv->scratch_cancel();
    }
    if (auto * hybrid = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
        if (auto * kv = hybrid->get_mem_idx(); kv && !kv->scratch_safe(n_tokens_all)) {
            kv->scratch_cancel();
        }
    }

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR(
                "%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) &&
                "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    struct b1_cache_guard {
        llama_context & ctx;
        ~b1_cache_guard() { ctx.b1_cache_resume(); }
    } b1_cache_guard_ { *this };
    pp_setup_clock pp_dec;
    if (ink_stream) {
        ink_stream->drop_residents(); // CORERES: elastic KV, the ladder and B1 size this call without the regions of the last one
    }
    if (elastic_kv) {
        elastic_kv->elastic_clear_oom();
        if (!elastic_kv_prepare(batch_inp)) {
            return -2;
        }
    }
    // fork (WIN0LOAN / ELASTICMEM): the MTP draft context is idle before a target decode (and after the KV mapped
    // what this call needs): its window loan grows into free memory (not while elastic KV map is capped) or gives back
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && compute_peer != nullptr && compute_peer->dloan_kv != nullptr) {
        const bool allow_grow = !(elastic_kv && elastic_kv->elastic_is_map_capped());
        compute_peer->dloan_tick(allow_grow);
    }
    // fork (UBLOAN): streamed-prompt reserves carry n_seq_max output rows, not one per row (the logits of a
    // 2048-row reserve are 1.5 GiB); a call with more outputs gets the full reserve back for its duration
    if (ubloan_sj && !ubloan_off) {
        const bool full = n_outputs_all > std::max(1u, cparams.n_seq_max);
        if (full != ubloan_out_full) {
            ubloan_out_full = full;
            sched_need_reserve = sched_need_reserve || (ink_stream && ink_stream->armed()); // else the take reserves
        }
    }
    if (!prompt_buffers_resize(n_tokens_all, &batch_inp, tagged)) {
        return -2;
    }
    pp_dec.mark("scratch_resize");
    b1_cache_collect = false;
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && n_tokens_all > 3072 &&
            (sched_reserve_tokens > 512 || b1_ffn_scratch_active || b1_layer_scratch_active)) {
        b1_cache_begin();
        b1_cache_collect = b1_cache_warm_enabled && b1_cache_collect_wanted();
    }
    struct cache_capture_guard {
        bool & active;
        ~cache_capture_guard() { active = false; }
    } cache_capture_guard_ { b1_cache_collect };
    // Packed B1 reserves a small full-model graph and grows phase graphs on demand.
    // Its causal attention/shared-expert chunks still use the requested turn size.
    uint32_t turn_ubatch = (b1_ffn_scratch_active || b1_layer_scratch_active) ? cparams.n_ubatch :
            (sched_reserve_tokens ? std::min(cparams.n_ubatch, sched_reserve_tokens) : cparams.n_ubatch);
    // [SPLITOVL] verify windows: smaller ubatches pipelined over the cards, one event set per window
    split_ovl.win_end.clear();
    split_ovl.win_waited  = 0;
    split_ovl.win_pending = false;
    split_ovl.win_ok      = split_ovl.enabled && split_ovl.window > 0 && n_outputs_all > 0 &&
        sampling.samplers.empty() && !b1_ffn_scratch_active && !b1_layer_scratch_active &&
        (uint32_t) n_tokens_all > split_ovl.window &&
        // a recurrent rollback ring keeps each sequence's last n_rs_seq rows in one ubatch: no window can be smaller
        split_ovl.window > cparams.n_rs_seq;
    if (split_ovl.win_ok) {
        turn_ubatch = std::min(turn_ubatch, split_ovl.window);
    }
    // fork (UBLOAN): outside a streamed prompt a KV grown by this guard goes back once the calls fit the decode size
    if (ubloan_sj && !ubloan_off && ubloan_cur > ubloan_dec && !(ink_stream && ink_stream->armed()) &&
            std::min<uint32_t>(turn_ubatch, n_tokens_all) <= ubloan_dec) {
        ubloan_release("decode");
    }
    // fork (UBLOAN): the KV must hold this call's ubatches; when it cannot grow, the ubatches stay at its size
    if (ubloan_sj && !ubloan_fit(std::min<uint32_t>(turn_ubatch, n_tokens_all), "ubatch")) {
        if (b1_ffn_scratch_active || b1_layer_scratch_active) {
            LLAMA_LOG_ERROR("%s: [UBLOAN] the KV holds %u-row ubatches, this layer-major call needs %u\n", __func__, ubloan_cur,
                    std::min<uint32_t>(turn_ubatch, n_tokens_all));
            return -2;
        }
        LLAMA_LOG_WARN("%s: [UBLOAN] ubatch %u -> %u rows (the KV did not grow)\n", __func__, turn_ubatch, ubloan_cur);
        turn_ubatch = ubloan_cur;
    }

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();
    mtp_chain_h.pending = false;
    if (mtp_hidden.enabled) {
        mtp_hidden.captured.assign(n_tokens_all, false);
    }

    if (mtp_scratch_active && sched_need_reserve) {
        mtp_scratch_end();
    }
    sched_reserve();
    mtp_scratch_prepare(n_outputs_all == 0);
    pp_dec.mark("sched_reserve");

    auto * bookkeep_perf = llama_bookkeep_context_bucket(cparams.ctx_type);
    llama_bookkeep_stage_timer bookkeep_memory(bookkeep_perf ? &bookkeep_perf->memory_init_layout_host_us : nullptr);
    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, turn_ubatch, embd_all); // upstream: non-causal graphs split with every row as output
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                }
                break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (elastic_kv && elastic_kv->elastic_oom_seq() >= 0) {
                        // fork (ELASTICMEM): paged elastic KV could not map the next records for this seq; do not
                        // grow other buffers or fail with -2, return 1 so the server stops only that slot.
                        LLAMA_LOG_WARN("%s: [ELASTICKV-MU] no VRAM for next records of seq %d (batch size %d)\n",
                                __func__, elastic_kv->elastic_oom_seq(), balloc->get_n_tokens());
                        return 1;
                    }
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__,
                                            balloc->get_n_tokens());

                            continue;
                        }
                    }

                    if (ubloan_sj && ubloan_cur < ubloan_top && ubloan_full("memory slot")) {
                        // fork (UBLOAN): a ubatch the decode-size KV cannot hold: -ub size, retry
                        sched_reserve();
                        continue;
                    }
                    if (ink_swa_small) {
                        // fork (SWA-GROW): a ubatch the decode-sized window cache cannot hold: boot size, retry once
                        ink_swa_full("memory slot");
                        if (!ink_swa_small) {
                            sched_reserve();
                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__,
                                   balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__,
                                    balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    bookkeep_memory.next(nullptr);
    pp_dec.mark("init_batch");
    // reserve output buffer
    if (output_reserve(n_outputs_all, n_tokens_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };
    pp_dec.mark("output_reserve");

    // [B1] layer-major prefill: plan the call and apply every ubatch up front, or give lent experts back first
    int b1_mode = b1_prepare(mctx.get(), batch_inp, n_tokens_all, n_outputs_all);
    while (b1_mode == 2 || b1_mode == 3) {
        const uint32_t smaller = b1_mode == 3 ?
            llama_b1::smaller_tail_ubatch(std::min(turn_ubatch, n_tokens_all)) :
            llama_b1::smaller_ubatch(turn_ubatch);
        GGML_ASSERT(smaller > 0 && smaller < turn_ubatch);
        LLAMA_LOG_INFO("%s: [B1] layer scratch did not fit; retrying ubatch %u -> %u before prompt state apply\n",
                __func__, turn_ubatch, smaller);
        turn_ubatch = smaller;
        mctx.reset();
        mctx = memory->init_batch(*balloc, turn_ubatch, embd_all);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: [B1] cannot prepare smaller prompt ubatches\n", __func__);
            return -2;
        }
        b1_mode = b1_prepare(mctx.get(), batch_inp, n_tokens_all, n_outputs_all);
    }
    // fork (INKB1): layer-major prompt of a looped model on the expert streamer (LLAMA_INK_B1=1); 4 = every ubatch
    // applied and saved, the carries made
    if (b1_mode == 0) {
        b1_mode = ink_b1_prepare(mctx.get(), batch_inp);
        if (b1_mode == 5) {
            // the applies were given back: the normal order with a fresh memory context
            mctx.reset();
            mctx = memory->init_batch(*balloc, turn_ubatch, embd_all);
            if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: [INKB1] cannot prepare the normal-order ubatches\n", __func__);
                return -2;
            }
            b1_mode = 0;
        }
    }
    // fork (CORERES, LLAMA_INK_CORERES=N): resident core layers from the VRAM left once this call's buffers are sized,
    // keeping LLAMA_INK_CORERES_KEEP_MIB (default 768) plus the CUDA pool rows of mul_mat_id at this ubatch free
    if (ink_stream && ink_stream->armed()) {
        static const size_t keep_base = (size_t) std::max(0, [] { const char * e = getenv("LLAMA_INK_CORERES_KEEP_MIB"); return e ? atoi(e) : 768; }()) << 20;
        const auto & hp = model.hparams;
        uint32_t ff_max = 0;
        for (uint32_t il = 0; il < hp.n_layer(); ++il) { ff_max = std::max(ff_max, hp.n_ff_exp(il)); }
        const double per_row = 1.25 * 4.0 * hp.n_expert_used_max() * (hp.n_embd + 3.0 * ff_max);
        ink_stream->place_residents(keep_base + (size_t) (per_row * std::min<uint32_t>(turn_ubatch, std::max<uint32_t>(1, n_tokens_all))));
    }
    // [INKB1] an exception out of a layer-major call: abandon it (binds, carries, kept inputs, swapped SWA cells)
    struct ink_b1_unwind {
        llama_context * lctx;
        llama_memory_context_i * mctx;
        ~ink_b1_unwind() {
            if (mctx && lctx->ink_b1.active) {
                lctx->ink_b1_abandon(mctx);
            }
        }
    } ink_b1_unwind_ { this, b1_mode == 4 ? mctx.get() : nullptr };
    pp_dec.mark("b1_prepare");
    hostprof_prep.done();
    if (ple_pf && ple_pf_late && b1_mode >= 0 && ple_pf->start(batch_inp, balloc->get_batch().pos[0])) {
        ple_pf_g.p = ple_pf.get();
    }
    if (b1_mode == 1) {
        pp_dec.print(__func__);
    }
    if (b1_mode < 0) {
        b1_cache_counts.clear();
        b1_cache_readbacks = 0;
        return b1_mode;
    }
    if (b1_mode == 0 && (b1_ffn_scratch_active || b1_layer_scratch_active) && turn_ubatch > sched_reserve_tokens) {
        // Eligibility and lending can fail after the memory context was prepared.
        // No views were applied on that path; rebuild them at the safe normal size.
        {
            llama_bookkeep_stage_timer bookkeep_fallback(bookkeep_perf ? &bookkeep_perf->memory_init_layout_host_us : nullptr);
            mctx = memory->init_batch(*balloc, sched_reserve_tokens, embd_all);
        }
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: cannot prepare normal chunks after packed B1 fallback\n", __func__);
            return -2;
        }
        LLAMA_LOG_INFO("%s: layer-sized B1 fallback uses %u-token normal chunks\n", __func__, sched_reserve_tokens);
    }
    // [PP12] a long prompt on the normal path: log chunks, expert bytes uploaded and wall time when the call ends
    struct pp_normal_log {
        bool on = false;
        uint32_t tokens = 0, chunks = 0, max_chunk = 0;
        uint64_t up0 = 0, cc0 = 0, cb0 = 0;
        int64_t t0 = 0;
        ~pp_normal_log() {
            if (!on) {
                return;
            }
            const double s = (ggml_time_us() - t0) / 1e6;
            const uint64_t up = g_pp_upload_bytes.load(std::memory_order_relaxed) - up0;
            LLAMA_LOG_WARN("%s: [B1] normal prefill: %u tokens in %u chunks (largest %u), uploaded %.2f GiB of host "
                    "experts via the copy callback (%.2f GiB/chunk), %llu copies served by the MoE cache, %.1f s (%.0f tok/s)\n",
                    "decode", tokens, chunks, max_chunk, up / 1073741824.0, chunks ? up / 1073741824.0 / chunks : 0.0,
                    (unsigned long long) (g_pp_cache_copies.load(std::memory_order_relaxed) - cc0), s, s > 0 ? tokens / s : 0.0);
            const uint64_t cb = g_pp_cache_bytes.load(std::memory_order_relaxed) - cb0;
            if (cb > 0) {
                LLAMA_LOG_WARN("%s: [B1] normal prefill: %.2f GiB of arena experts copied from MoE cache banks (%.2f GiB/chunk)\n",
                        "decode", cb / 1073741824.0, chunks ? cb / 1073741824.0 / chunks : 0.0);
            }
        }
    } pp_nlog;
    if (b1_mode == 0 && b1 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && n_tokens_all >= 1024) {
        pp_nlog.on = true;
        pp_nlog.tokens = n_tokens_all;
        pp_nlog.up0 = g_pp_upload_bytes.load(std::memory_order_relaxed);
        pp_nlog.cc0 = g_pp_cache_copies.load(std::memory_order_relaxed);
        pp_nlog.cb0 = g_pp_cache_bytes.load(std::memory_order_relaxed);
        pp_nlog.t0 = ggml_time_us();
    }
    // expert cache only: a dense model has no host experts, so it neither prepares nor warns
    if (b1_mode == 0 && model.hparams.n_expert > 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && (n_tokens_all <= 8 ||
            (b1_cache_device_pending && sched_reserve_tokens <= 16 && b1_pending_publish_enabled()))) {
        // At writing scratch with tables pending, the call is either 9-16 rows or a short prompt that
        // prompt_buffers_resize kept at writing size because this publish follows the output reserve above.
        b1_cache_warm();
        b1_cache_device_prepare();
        // Only a model with experts has host experts to fall back to, and sched_reserve_tokens == 0 means the scratch
        // was never resized (full ubatch), so no call was "kept" small. A dense model used to log this on every
        // writing call of at most 8 rows; nothing ran on the host there.
        if (model.hparams.n_expert > 0 && sched_reserve_tokens > 0 && n_tokens_all > sched_reserve_tokens &&
                !b1_cache_device_active) {
            LLAMA_LOG_WARN("%s: device expert prepare failed before a %u-row call kept at %u scratch rows; it runs on "
                    "host experts (LLAMA_PENDING_PUBLISH=0 restores the grow)\n", __func__, n_tokens_all, sched_reserve_tokens);
        }
    }
    llama_seq_id b1_seq      = -1;
    llama_pos    b1_pos0     = 0;
    int32_t      b1_final_l0 = 0;
    size_t       b1_i        = 0;
    if (b1_mode == 1) {
        b1_seq = *batch_inp.tokens[0].seq_ids.begin();
        b1_pos0 = balloc->seq_pos_min(b1_seq);
        b1_final_l0 = b1->final_l0();
        // B1 is a prompt path. Its ubatches can be narrower than the 64-row keep guard,
        // so the tag is forced before any of those ubatches are computed.
        decode_call_phase = LLAMA_DECODE_PHASE_PROMPT;
        sync_moe_keep();
    }
    // on a failure every ubatch of the call is incomplete: drop the whole batch from the memory
    auto b1_fail = [&](ggml_status st) -> int {
        b1_cur = {};
        if (!b1_kv_scratch_release()) { throw std::runtime_error("cannot return B1 KV scratch"); }
        b1_kv_scratch_enabled = false; b1_lend_scratch = false;
        b1_end(true);
        b1_cache_counts.clear();
        b1_cache_readbacks = 0;
        // SJ-KVaRN: layers stopped at different ubatches, so ring rows below b1_pos0 may already be overwritten in
        // some layers and sealed groups disagree between layers; only a full clear of the sequence is exact
        const bool sj_on = llama_sj_kvarn_cache(memory.get()) && llama_sj_kvarn_cache(memory.get())->is_sj_kvarn();
        const llama_pos rm0 = sj_on ? -1 : b1_pos0;
        LLAMA_LOG_WARN("%s: [B1] removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, b1_seq, std::max<llama_pos>(0, rm0));
        if (!memory->seq_rm(b1_seq, rm0, -1)) {
            memory->seq_rm(b1_seq, -1, -1);
        }
        if (mtp_ingraph.active && mtp_ingraph.wrote_dft && mtp_ingraph.ctx_dft) {
            // fork (Q4ARCH-G4): keep draft memory consistent with B1 whole-batch rollback
            ggml_backend_sched_synchronize(sched.get());
            auto * dmem = mtp_ingraph.ctx_dft->get_memory();
            if (dmem && !dmem->seq_rm(mtp_ingraph.seq_id, b1_pos0, -1)) {
                dmem->seq_rm(mtp_ingraph.seq_id, -1, -1);
            }
            mtp_ingraph.wrote_dft = false;
            mtp_ingraph.cur_mode = llm_mtp_ingraph_params::MODE_OFF;
            mtp_ingraph.cur_crop_carry_only = false;
            mtp_ingraph.cur_mctx_dft.reset();
        }
        switch (st) {
            case GGML_STATUS_ABORTED:      return 2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            default:                       return -3;
        }
    };

    // [INKB1] on a failure the layers stopped at different ubatches: the applies are given back if no graph had
    // started, else the sequence is cleared. Nothing of the call is kept either way, so never 2 (an abort), which
    // tells the caller that the ubatches before the failing one are in the memory.
    auto ink_b1_fail = [&](ggml_status st) -> int {
        ink_b1_abandon(mctx.get());
        return st == GGML_STATUS_ALLOC_FAILED ? -2 : -3;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    // [V082-TOOLSAMP] Reset per-batch last GPU logits row map (snap_buf stays allocated across steps)
    last_logits.gpu_row.assign((size_t) std::max<int64_t>(n_outputs_all, 0), -1);
    last_logits.host_copied.assign((size_t) std::max<int64_t>(n_outputs_all, 0), 0u);


    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    layer_inp_dev_call = cparams.embeddings_layer_inp_dev && layer_inp_dev != nullptr && (int64_t) n_tokens_all <= layer_inp_dev->ne[1];
    struct layer_inp_dev_guard {
        bool & active;
        ~layer_inp_dev_guard() { active = false; }
    } layer_inp_dev_guard_ { layer_inp_dev_call };

    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    bool            async_dev_inject = false;
    const bool      has_feedback_src = mtp_feedback.active && !mtp_feedback.use_previous && mtp_feedback.src_row >= 0;
    llama_context * state_src     = (has_state_row || has_feedback_src) ? cparams.ctx_state_src : nullptr;
    ggml_backend_t  state_backend = nullptr;
    const bool is_dspark_draft = model.arch == LLM_ARCH_DFLASH && model.hparams.dspark_markov_rank > 0 &&
            batch_inp.n_embd == 0 && !has_embd_row;
    const bool      cap_ok = h_nextn_dev_batch_cap <= 0 ||
            (!mtp_hidden.enabled && ubatch_rows_cb == nullptr && b1_mode == 0 &&
             (int64_t) n_tokens_all <= get_h_nextn_dev_batch_cap());
    const bool      write_h_nextn = cparams.embeddings_nextn_dev && h_nextn_dev != nullptr && !is_dspark_draft &&
            !mtp_ingraph.active && cap_ok;
    h_nextn_dev_in_decode    = true;
    h_nextn_dev_write_cur    = write_h_nextn;
    h_nextn_dev_last_written = false;
    struct h_nextn_dev_guard {
        bool & in_decode;
        bool & write_cur;
        ~h_nextn_dev_guard() { in_decode = false; write_cur = false; }
    } h_nextn_dev_guard_ { h_nextn_dev_in_decode, h_nextn_dev_write_cur };
    {
        LLAMA_HOSTPROF_SCOPE("ctx.inject_wait");
        if (inject_src) {
            inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
            if (inject_backend) {
                // Only use device-side stream wait in PIPE=1 on decode-sized injects (<= 64 rows) and a single CUDA GPU
                // matching layer_inp_dev; prompt prefill chunks keep the exact PIPE=0 path without inter-chunk syncs.
                bool single_matching_cuda_gpu = false;
                if (dspine_pipe_mode() == 1 && n_tokens_all <= 64 && !compute_is_shared() &&
                        std::strncmp(ggml_backend_name(inject_backend), "CUDA", 4) == 0) {
                    int n_gpu = 0;
                    ggml_backend_dev_t only_gpu = nullptr;
                    for (const auto & b : backends) {
                        if (b.get() == backend_tsplit_sampler) {
                            continue; // [TSPLITBS] sampler-only card, not a compute GPU
                        }
                        ggml_backend_dev_t d = ggml_backend_get_device(b.get());
                        if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                            n_gpu++;
                            only_gpu = d;
                        }
                    }
                    single_matching_cuda_gpu = (n_gpu == 1 && only_gpu == inject_src->layer_inp_dev_dev);
                }
                // DEVWAIT (port, default off): LLAMA_INJECT_DEVICE_WAIT=1 also puts the wait on our stream for any CUDA
                // inject (the host can queue the target's next batch while this one finishes); unset or 0 waits on the host.
                static const bool dev_wait_env = [] { const char * e = getenv("LLAMA_INJECT_DEVICE_WAIT"); return e && atoi(e) != 0; }();
                ggml_backend_dev_t idev = ggml_backend_get_device(inject_backend);
                ggml_backend_reg_t ireg = idev ? ggml_backend_dev_backend_reg(idev) : nullptr;
                if (single_matching_cuda_gpu) {
                    ggml_backend_event_wait(inject_backend, inject_src->ev_layer_inp_written.get());
                    async_dev_inject = true;
                } else if (dev_wait_env && compute_peer == nullptr && ireg && strcmp(ggml_backend_reg_name(ireg), "CUDA") == 0) {
                    ggml_backend_event_wait(inject_backend, inject_src->ev_layer_inp_written.get());
                } else {
                    // wait on the host: a device-side wait would stall our queue for the whole target batch,
                    // which trips the Metal command buffer timeout on long prompts
                    ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
                }
            } else {
                inject_src->synchronize();
            }
        }
        if (layer_inp_dev_call && ev_layer_inp_read && ev_layer_inp_read_recorded) {
            // do not overwrite rows the reader has not consumed yet
            ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
        }

        // ordering for the h_nextn device buffer, as for the layer input buffer
        if (state_src && state_src != this) {
            state_backend = backend_from_dev(state_src->h_nextn_dev_dev);
            if (state_src->ev_h_nextn_written_recorded) {
                if (state_backend && (!compute_is_shared() || llama_q4p_round_enabled() || llama_q4s_win_enabled()) &&
                        std::strncmp(ggml_backend_name(state_backend), "CUDA", 4) == 0) {
                    ggml_backend_event_wait(state_backend, state_src->ev_h_nextn_written.get());
                } else {
                    ggml_backend_event_synchronize(state_src->ev_h_nextn_written.get());
                }
            } else {
                state_src->synchronize();
            }
        }
        if (write_h_nextn && ev_h_nextn_read_recorded) {
            ggml_backend_event_wait(h_nextn_backend, ev_h_nextn_read.get());
        }
    }

    do {
        if (b1_mode == 1) {
            if (b1->is_group_first(b1_i)) {
                b1->pass_begin(b1_i);
                ggml_status st_pre = GGML_STATUS_SUCCESS;
                if (!b1_run_prefix(mctx.get(), b1_i, st_pre)) {
                    return b1_fail(st_pre);
                }
            }
            b1_cur = { true, b1_final_l0, -1, b1_final_l0 > 0 ? b1->carry(b1_i) : nullptr };
            if (b1_final_l0 > 0 && b1->carry_on_host()) {
                b1->carry_load_final(b1_i); // [PP12]
            }
        }
        if (b1_mode == 4) {
            // [INKB1] a group's first ubatch runs every visit but the last for the whole group; then each ubatch of
            // the group runs the last visit, which makes its outputs
            if (b1_i % ink_b1.G == 0) {
                ggml_status st_pre = GGML_STATUS_SUCCESS;
                if (!ink_b1_run_prefix(mctx.get(), b1_i, st_pre)) {
                    if (st_pre != GGML_STATUS_ALLOC_FAILED || ink_b1.n_started > 0) {
                        return ink_b1_fail(st_pre);
                    }
                    // the first one-visit graph did not fit and nothing ran: give the applies back and run this call
                    // in the normal order with a fresh memory context
                    const size_t n_groups = (ink_b1.n_ub + ink_b1.G - 1)/ink_b1.G;
                    ink_b1.calls--;
                    ink_b1.groups   -= n_groups;
                    ink_b1.ubatches -= ink_b1.n_ub;
                    ink_b1.normal_calls++;
                    ink_b1.normal_why = "the first one-visit graph did not fit; applies given back";
                    ink_b1_abandon(mctx.get());
                    ink_b1_unwind_.mctx = nullptr;
                    LLAMA_LOG_WARN("%s: [INKB1] the first one-visit graph did not fit: applies given back, normal order\n", __func__);
                    mctx.reset();
                    mctx = memory->init_batch(*balloc, turn_ubatch, embd_all);
                    if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
                        LLAMA_LOG_ERROR("%s: [INKB1] cannot prepare the normal-order ubatches\n", __func__);
                        return -2;
                    }
                    b1_mode = 0;
                }
            }
            if (b1_mode == 4) {
                const int32_t p_last = (int32_t) model.hparams.n_layer() - 1;
                ink_b1.slot = b1_i % ink_b1.G;
                b1_cur = { true, p_last, p_last + 1, ink_b1.carry[b1_i], nullptr, 0, model.ink_b1_visit_slot(p_last) };
            }
        }

        const auto & ubatch = mctx->get_ubatch();
        if (pp_nlog.on) {
            ++pp_nlog.chunks;
            pp_nlog.max_chunk = std::max(pp_nlog.max_chunk, ubatch.n_tokens);
        }

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        // between ubatches of the ordinary path, a set abort check can stop the decode before this ubatch runs; it
        // is then handled like an aborted ubatch (its positions are removed, the earlier ubatches stay, returns 2)
        bool ubatch_abort = false;
        if (b1_mode == 0 && ubatch_abort_cb && n_tokens_prev > 0) {
            // an async backend (CUDA) can be several ubatches ahead of the host: wait for the earlier ubatches, so the
            // check sees a cancel that came while they ran and nothing is still running if the decode stops here
            ggml_backend_sched_synchronize(sched.get());
            ubatch_abort = ubatch_abort_cb(ubatch_abort_cb_user);
        }
        if (ubatch_abort) {
            status = GGML_STATUS_ABORTED;
        }

        // fork (Q4ARCH-G4): per-ubatch in-graph MTP prompt prepare + rollback guard
        bool mtp_ig_applied = false;
        llama_pos mtp_ig_pos0 = -1;
        struct mtp_ig_ub_guard {
            llama_context * lctx;
            bool & applied;
            llama_pos & pos0;
            bool committed = false;
            ~mtp_ig_ub_guard() { if (!committed) { lctx->mtp_ingraph_ubatch_rollback(applied, pos0); } }
        } mtp_ig_guard { this, mtp_ig_applied, mtp_ig_pos0, false };
        bool mtp_ig_prep_fail = false;
        if (mtp_ingraph.active && !ubatch_abort && !mtp_ingraph_ubatch_prepare(ubatch, n_outputs, mtp_ig_applied, mtp_ig_pos0)) {
            status = GGML_STATUS_ALLOC_FAILED;
            mtp_ig_prep_fail = true;
        }

        // [B1] the last range holds a streamed layer only when it is the last layer; match the normal path's CPU
        // choice for an ubatch whose last-layer FFN rows are too few to offload
        const bool b1_home = !mtp_ig_prep_fail && b1_mode == 1 && b1->layer_streamed(b1_final_l0) &&
            !b1->host_rows_on_gpu(b1_final_rows(n_outputs, ubatch.n_tokens));
        if (b1_home) {
            b1->ubatch_home(b1_final_l0, true);
        }

        const int64_t t_compute0 = b1_mode == 1 ? ggml_time_us() : 0;
        const auto * res = (ubatch_abort || mtp_ig_prep_fail) ? nullptr :
                process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);
        if (b1_mode == 1) {
            const int64_t compute_us = ggml_time_us() - t_compute0;
            b1_compute_submit_us += compute_us;
            b1->pass_compute(b1_i, compute_us);
        }

        if (b1_home) {
            b1->ubatch_home(b1_final_l0, false);
        }

        if (b1_mode == 1) {
            b1_cur = {};
            if (!res) {
                return b1_fail(status);
            }
            if (b1->is_group_last(b1_i)) {
                b1->layer_end(b1_final_l0);
            }
        }
        if (b1_mode == 4) {
            b1_cur = {};
            if (!res) {
                return ink_b1_fail(status);
            }
            ++ink_b1.graphs;
        }

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s,
                               pos_min[s]);

                if (!memory->seq_rm(s, pos_min[s], -1)) {
                    memory->seq_rm(s, -1, -1);
                }
            }

            switch (status) {
                case GGML_STATUS_ABORTED:
                    return 2;
                case GGML_STATUS_ALLOC_FAILED:
                    return -2;
                case GGML_STATUS_FAILED:
                    return -3;
                case GGML_STATUS_SUCCESS:
                    GGML_ABORT("should not happen");
            }
        }

        // in-call checkpoints: the normal path ran every layer, B1's last range the layers from b1_final_l0 on, INKB1's
        // last graph the slot of the last visit (ink_b1_run_prefix took the others)
        if (mtp_ingraph.active) {
            mtp_ig_guard.committed = true;
            mtp_ingraph_ubatch_commit(ubatch);
        }
        if (b1_mode == 4) {
            const int32_t il_last = model.ink_b1_visit_slot((int32_t) model.hparams.n_layer() - 1);
            capture_ubatch(ubatch, il_last, il_last + 1);
        } else {
            capture_ubatch(ubatch, b1_mode == 1 ? b1_final_l0 : 0, -1);
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings ? res->get_embd() : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

        if (mtp_hidden.enabled && t_h_nextn && !cparams.embeddings_nextn_masked) {
            mtp_prefill_capture(t_h_nextn, ubatch);
        }
        // [PREFILLFAST] LLAMA_MTP_B1_HANDOFF: stage this ubatch's rows for the helper when it is one contiguous run
        bool handoff_ub = false;
        if (mtp_hidden.ring && ubatch_rows_cb && t_h_nextn && !cparams.embeddings_nextn_masked && embd_nextn.data &&
                cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && ubatch.data && ubatch.n_tokens > 0 &&
                ubatch.n_tokens <= cparams.n_ubatch && ubatch.data->batch_idxs.size() == ubatch.n_tokens &&
                ubatch.data->batch_idxs[0] == n_tokens_prev) {
            const auto & idxs = ubatch.data->batch_idxs;
            handoff_ub = true;
            for (uint32_t j = 1; j < ubatch.n_tokens && handoff_ub; ++j) {
                handoff_ub = idxs[j] == idxs[0] + (int32_t) j;
            }
            if (handoff_ub) {
                mtp_handoff_capture(t_h_nextn, ubatch);
            }
        }
        // the helper reads the staged rows; the host keeps only each ubatch's last row (the next carry), and the
        // call's final ubatch in full (later draft rounds read rows from it)
        const bool handoff_last_only = handoff_ub && n_tokens_prev + (int64_t) ubatch.n_tokens < (int64_t) n_tokens_all;
        if (mtp_feedback.active) {
            mtp_device_feedback_capture(t_h_nextn, ubatch);
        }

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        const bool raw_logits_copied = logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers);
        // [HEADTOPK] a graph whose logit rows stay on the card is only built when every output row has a top-k chain
        GGML_ASSERT(!(raw_logits_copied && res->logits_internal) && "HEADTOPK: raw logits requested from a graph that keeps them internal");
        if (raw_logits_copied) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev * n_vocab;

            if (n_outputs) {
                // chain mode: logits are [2, n_chain] pairs, not [n_vocab, n_outputs]
                const size_t extract_bytes =
                    cparams.mtp_chain ? ggml_nbytes(t_logits) : (size_t) n_outputs * n_vocab * sizeof(float);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, extract_bytes);
                if (!cparams.mtp_chain && (size_t) (n_outputs_prev + n_outputs) <= last_logits.host_copied.size()) {
                    for (int32_t k = 0; k < n_outputs; ++k) {
                        last_logits.host_copied[(size_t) (n_outputs_prev + k)] = 1u;
                    }
                }
            }
        }

        // [V082-TOOLSAMP] Snapshot GPU logits on-card (async D2D, 0 PCIe D2H) ONLY when an attached backend sampler
        // may require full logits for grammar/rbudget fallback. Context-owned buffer stays valid across B1/VGRAPH/DFlash.
        bool any_needs_full_logits = false;
        if (!raw_logits_copied && !sampling.samplers.empty()) {
            for (const auto & entry : sampling.samplers) {
                if (llama_sampler_chain_needs_full_logits(entry.second)) {
                    any_needs_full_logits = true;
                    break;
                }
            }
        }
        if (any_needs_full_logits && t_logits && n_outputs > 0 && !res->logits_internal && !cparams.mtp_chain &&
                res->t_logits_ids == nullptr && t_logits->type == GGML_TYPE_F32 &&
                t_logits->ne[0] == (int64_t) n_vocab && t_logits->ne[1] >= n_outputs && ggml_is_contiguous(t_logits)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            ggml_backend_buffer_t src_buf = t_logits->view_src ? t_logits->view_src->buffer : t_logits->buffer;
            constexpr int32_t k_max_snap_rows = 32;
            bool snap_copied = false;
            if (backend_res != nullptr && src_buf != nullptr && t_logits->data != nullptr &&
                    n_outputs_all <= k_max_snap_rows && (n_outputs_prev + n_outputs) <= n_outputs_all) {
                const int32_t want_cap = std::max<int32_t>((int32_t) n_outputs_all, last_logits.snap_cap_rows);
                if (last_logits.snap_tensor == nullptr || last_logits.snap_backend != backend_res ||
                        last_logits.snap_cap_rows < (int32_t) n_outputs_all ||
                        last_logits.snap_tensor->ne[0] != (int64_t) n_vocab) {
                    if (last_logits.snap_backend != nullptr) {
                        ggml_backend_synchronize(last_logits.snap_backend);
                    }
                    last_logits.snap_buf.reset();
                    last_logits.snap_ctx.reset();
                    last_logits.snap_tensor   = nullptr;
                    last_logits.snap_backend  = nullptr;
                    last_logits.snap_cap_rows = 0;
                    last_logits.fb_gf         = nullptr;

                    last_logits.snap_ctx.reset(ggml_init({ ggml_tensor_overhead() * 2, nullptr, true }));
                    if (last_logits.snap_ctx) {
                        ggml_tensor * st = ggml_new_tensor_2d(last_logits.snap_ctx.get(), GGML_TYPE_F32, n_vocab, want_cap);
                        ggml_set_name(st, "toolsamp_logits_snap");
                        last_logits.snap_buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(
                                last_logits.snap_ctx.get(), ggml_backend_get_default_buffer_type(backend_res)));
                        if (last_logits.snap_buf) {
                            last_logits.snap_tensor   = st;
                            last_logits.snap_backend  = backend_res;
                            last_logits.snap_cap_rows = want_cap;
                        } else {
                            last_logits.snap_ctx.reset();
                        }
                    }
                }
                if (last_logits.snap_tensor != nullptr && last_logits.snap_backend == backend_res) {
                    ggml_tensor src_v = *t_logits;
                    src_v.buffer   = src_buf;
                    src_v.view_src = nullptr;
                    src_v.ne[1]    = n_outputs;
                    src_v.ne[2]    = 1;
                    src_v.ne[3]    = 1;
                    src_v.nb[2]    = src_v.nb[1] * (size_t) n_outputs;
                    src_v.nb[3]    = src_v.nb[2];

                    ggml_tensor dst_v = *last_logits.snap_tensor;
                    dst_v.view_src = nullptr;
                    dst_v.data     = (char *) last_logits.snap_tensor->data + (size_t) n_outputs_prev * last_logits.snap_tensor->nb[1];
                    dst_v.ne[1]    = n_outputs;
                    dst_v.ne[2]    = 1;
                    dst_v.ne[3]    = 1;
                    dst_v.nb[2]    = dst_v.nb[1] * (size_t) n_outputs;
                    dst_v.nb[3]    = dst_v.nb[2];

                    ggml_backend_tensor_copy_async(backend_res, backend_res, &src_v, &dst_v);
                    for (int32_t k = 0; k < n_outputs && (size_t) (n_outputs_prev + k) < last_logits.gpu_row.size(); ++k) {
                        last_logits.gpu_row[(size_t) (n_outputs_prev + k)] = (int32_t) (n_outputs_prev + k);
                    }
                    snap_copied = true;
                }
            }
            if (!snap_copied && backend_res != nullptr && logits.data != nullptr) {
                float * logits_out = logits.data + n_outputs_prev * n_vocab;
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0,
                        (size_t) n_outputs * n_vocab * sizeof(float));
                for (int32_t k = 0; k < n_outputs && (size_t) (n_outputs_prev + k) < last_logits.host_copied.size(); ++k) {
                    last_logits.host_copied[(size_t) (n_outputs_prev + k)] = 1u;
                }
            }
        }

        // opt-in LoopCD-Logits: copy reference-pass logits into pre-reserved buffer (no DMA realloc)
        auto * t_logits_ref = res->get_logits_ref();
        if (raw_logits_copied && t_logits_ref && !cparams.mtp_chain &&
                t_logits_ref->ne[0] == (int64_t) n_vocab && t_logits_ref->ne[1] == n_outputs &&
                logits_ref.size() >= (size_t) (n_outputs_prev + n_outputs) * n_vocab &&
                logits_ref_applied.size() >= (size_t) (n_outputs_prev + n_outputs)) {
            ggml_backend_t backend_ref = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits_ref);
            GGML_ASSERT(backend_ref != nullptr);
            ggml_backend_tensor_get_async(backend_ref, t_logits_ref, logits_ref.data() + (size_t) n_outputs_prev * n_vocab, 0,
                    (size_t) n_outputs * n_vocab * sizeof(float));
            for (int32_t k = 0; k < n_outputs; ++k) {
                logits_ref_applied[(size_t) (n_outputs_prev + k)] = 0;
            }
        } else if (raw_logits_copied && !logits_ref_applied.empty()) {
            for (int32_t k = 0; k < n_outputs && (size_t) (n_outputs_prev + k) < logits_ref_applied.size(); ++k) {
                logits_ref_applied[(size_t) (n_outputs_prev + k)] = 1;
            }
        }

        // [D1] full-vocab rows of this ubatch: copy their post-norm hidden rows (res->t_embd, before any pooled swap)
        if (d1 && raw_logits_copied && !cparams.mtp_chain && res->t_logits_ids == nullptr) {
            ggml_tensor * th = res->get_embd();
            const bool has_h = th && th->type == GGML_TYPE_F32 && ggml_is_contiguous(th) &&
                    th->ne[0] == d1->head->n_embd && th->ne[1] == n_outputs &&
                    t_logits->ne[0] == (int64_t) n_vocab && t_logits->ne[1] == n_outputs;
            if (has_h) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), th);
                GGML_ASSERT(backend_h != nullptr);
                ggml_backend_tensor_get_async(backend_h, th, d1->h_row(n_outputs_prev), 0,
                        (size_t) n_outputs * d1->head->n_embd * sizeof(float));
            }
            d1->mark_copied(n_outputs_prev, n_outputs, has_h);
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float *        embd_out   = embd.data + n_outputs_prev * n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT(n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs) * n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0,
                                                          n_outputs * n_embd_out * sizeof(float));
                        }
                    }
                    break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(),
                                                          (n_embd_out * seq_idx) * sizeof(float),
                                                          n_embd_out * sizeof(float));
                        }
                    }
                    break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(),
                                                          (n_cls_out * seq_idx) * sizeof(float),
                                                          n_cls_out * sizeof(float));
                        }
                    }
                    break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool    masked = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev : n_tokens_prev;

            // the device buffer replaces the host extraction, see build_h_nextn_dev()
            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE && !mtp_feedback.active &&
                    !write_h_nextn) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd         = hparams.n_embd_nextn();
                float *        embd_nextn_out = embd_nextn.data + offset * n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                bool staged_chain_h_dev = false;
                if ((llama_q4p_round_enabled() || llama_q4s_win_enabled()) && cparams.mtp_chain && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
                        model.arch == LLM_ARCH_QWEN4EXP && masked && !output_file && offset == 0 &&
                        n_rows <= LLAMA_MTP_QWEN4EXP_CHAIN_MAX && t_h_nextn->type == GGML_TYPE_F32 &&
                        ggml_is_contiguous(t_h_nextn) &&
                        std::strncmp(ggml_backend_name(backend_h), "CUDA", 4) == 0) {
                    if (!mtp_chain_h.rows) {
                        mtp_chain_h.ctx.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
                        if (mtp_chain_h.ctx) {
                            mtp_chain_h.rows = ggml_new_tensor_2d(mtp_chain_h.ctx.get(), GGML_TYPE_F32, n_embd, LLAMA_MTP_QWEN4EXP_CHAIN_MAX);
                            mtp_chain_h.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(
                                    mtp_chain_h.ctx.get(), ggml_backend_get_default_buffer_type(backend_h)));
                            if (mtp_chain_h.buf) {
                                mtp_chain_h.backend = backend_h;
                            } else {
                                mtp_chain_h.rows = nullptr;
                            }
                        }
                    }
                    if (mtp_chain_h.rows && mtp_chain_h.backend == backend_h && t_h_nextn->ne[0] == mtp_chain_h.rows->ne[0]) {
                        ggml_tensor dst_v = *mtp_chain_h.rows;
                        dst_v.ne[1]    = n_rows;
                        dst_v.nb[2]    = dst_v.nb[1] * (size_t) n_rows;
                        dst_v.nb[3]    = dst_v.nb[2];
                        dst_v.view_src = nullptr;
                        ggml_backend_tensor_copy_async(backend_h, backend_h, t_h_nextn, &dst_v);
                        mtp_chain_h.n_rows  = n_rows;
                        mtp_chain_h.offset  = offset;
                        mtp_chain_h.pending = true;
                        staged_chain_h_dev  = true;
                    }
                }
                if (!staged_chain_h_dev) {
                    if (handoff_last_only && !masked) {
                        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out + (n_rows - 1)*n_embd,
                                (size_t) (n_rows - 1)*n_embd*sizeof(float), n_embd*sizeof(float));
                    } else {
                        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                    }
                }
                const char * reclaim = getenv("LLAMA_MOE_OUTPUT_RECLAIM");
                if (output_file && reclaim && strcmp(reclaim, "1") == 0) {
                    ggml_backend_sched_synchronize(sched.get());
                    const size_t begin = (const char *) embd_nextn_out - (const char *) output_file->data;
                    output_file->release(begin, (size_t) n_rows * n_embd * sizeof(float));
                    LLAMA_LOG_DEBUG("%s: released completed MTP output offset=%zu bytes=%zu\n", __func__,
                            begin, (size_t) n_rows * n_embd * sizeof(float));
                }
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (res->t_greedy_rows) {
            ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), res->t_greedy_rows);
            // Coalesce adjacent rows, including all rows of a single-sequence MTP verification.
            for (size_t i = 0; i < res->greedy_rows.size();) {
                const uint32_t first = res->greedy_rows[i];
                uint32_t count = 1;
                while (++i < res->greedy_rows.size() && res->greedy_rows[i] == first + count) {
                    ++count;
                }
                GGML_ASSERT(n_outputs_prev + first + count <= (int64_t) sampling.sampled.size);
                ggml_backend_tensor_get_async(backend, res->t_greedy_rows,
                        sampling.sampled.data + n_outputs_prev + first,
                        first * sizeof(llama_token), count * sizeof(llama_token));
            }
        }

        // row-block sampling: copy the sampled ids of each sequence's rows (coalescing adjacent rows)
        for (const auto & [seq_id, t_sampled_rows] : res->t_sampled_rows) {
            const auto & rows = res->sampled_rows.at(seq_id);
            ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t_sampled_rows);
            GGML_ASSERT(sampling.sampled.has_data());
            for (size_t i = 0; i < rows.size();) {
                const uint32_t first = rows[i];
                const size_t   i0    = i;
                uint32_t count = 1;
                while (++i < rows.size() && rows[i] == first + count) {
                    ++count;
                }
                GGML_ASSERT(n_outputs_prev + first + count <= (int64_t) sampling.sampled.size);
                ggml_backend_tensor_get_async(backend, t_sampled_rows,
                        sampling.sampled.data + n_outputs_prev + first,
                        i0 * sizeof(llama_token), count * sizeof(llama_token));
            }
        }

        // top-k row export: K ids and logits per row land in the per-output-row strided sampling buffers
        for (const auto & [seq_id, tk] : res->t_topk_rows) {
            const auto & rows = res->sampled_rows.at(seq_id);
            ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), tk.first);
            GGML_ASSERT(sampling.logits.has_data() && sampling.candidates.has_data());
            const size_t K = tk.first->ne[0];
            for (size_t i = 0; i < rows.size();) {
                const uint32_t first = rows[i];
                const size_t   i0    = i;
                uint32_t count = 1;
                while (++i < rows.size() && rows[i] == first + count) {
                    ++count;
                }
                GGML_ASSERT(n_outputs_prev + first + count <= (int64_t) sampling.logits_count.size());
                const size_t dst = (size_t) (n_outputs_prev + first) * n_vocab;
                ggml_backend_tensor_get_2d_async(backend, tk.first, sampling.candidates.data + dst,
                        i0 * K * sizeof(int32_t), K * sizeof(int32_t), count, K * sizeof(int32_t), (size_t) n_vocab * sizeof(int32_t));
                ggml_backend_tensor_get_2d_async(backend, tk.second, sampling.logits.data + dst,
                        i0 * K * sizeof(float), K * sizeof(float), count, K * sizeof(float), (size_t) n_vocab * sizeof(float));
                for (uint32_t c = 0; c < count; ++c) {
                    sampling.candidates_count[n_outputs_prev + first + c] = K;
                    sampling.logits_count[n_outputs_prev + first + c]     = K;
                }
            }
        }

        // Copy backend sampling output if this ubatch produced any sampling tensors.
        if (has_samplers &&
            (!res->t_sampled.empty() || !res->t_sampled_probs.empty() || !res->t_sampled_logits.empty())) {
            const auto seq_to_output_row = build_seq_to_output_row(ubatch, n_outputs_prev);
            const auto stride            = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_ints(res->t_sampled, sampling.sampled, seq_to_output_row, sched.get());

            copy_tensor_async_floats(res->t_sampled_logits, sampling.logits, stride, sampling.logits_count,
                                     seq_to_output_row, sched.get());
            copy_tensor_async_floats(res->t_sampled_probs, sampling.probs, stride, sampling.probs_count,
                                     seq_to_output_row, sched.get());
            copy_tensor_async_candidates(res->t_candidates, sampling.candidates, stride, sampling.candidates_count,
                                         seq_to_output_row, sched.get());
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev += ubatch.n_tokens;
        if (split_ovl.win_ok) {
            split_overlap_record_window(ubatch.n_seqs_unq == 1 && b1_mode != 1, n_outputs_prev);
        }
        if (b1_mode == 1 && b1->is_group_last(b1_i)) {
            b1->pass_end(b1_i);
        }
        if (handoff_ub) {
            // every copy of this ubatch (staging, last host row, logits) must be complete before the helper runs
            ggml_backend_sched_synchronize(sched.get());
            ubatch_rows_cb(ubatch_rows_cb_user, (int32_t) (n_tokens_prev - ubatch.n_tokens), (int32_t) ubatch.n_tokens);
        }
    } while (b1_mode == 1 ? (++b1_i < b1->n_ub() && mctx->b1_seek(b1_i)) :
             b1_mode == 4 ? ink_b1_next(mctx.get(), ++b1_i) : mctx->next());

    if (b1_mode == 4) {
        if (b1_i != ink_b1.n_ub) {
            LLAMA_LOG_ERROR("%s: [INKB1] cannot seek to ubatch %zu of %zu\n", __func__, b1_i, ink_b1.n_ub);
            return ink_b1_fail(GGML_STATUS_FAILED);
        }
        ink_b1_end();
    }

    if (b1_mode == 1) {
        GGML_ASSERT(b1_i == b1->n_ub());
        if (!b1_kv_scratch_release()) { return b1_fail(GGML_STATUS_FAILED); }
        b1_kv_scratch_enabled = false; b1_lend_scratch = false;
        b1_end(false);
        LLAMA_LOG_INFO("%s: [B1] graph compute calls host wall %.3f ms (includes routing readbacks; overlaps expert copies)\n",
                __func__, b1_compute_submit_us / 1000.0);
    }

    // fork (INKCACHEUX) GS8, LLAMA_MOE_CACHE_BOUNDARY=1: the step is submitted, run the cache's window work now
    if (moe_cache && b1_mode != 1 && n_tokens_all <= 8 && moe_cache->boundary()) {
        moe_cache->window_end();
    }

    if (layer_inp_dev_call && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (write_h_nextn) {
        ggml_backend_event_record(ev_h_nextn_written.get(), h_nextn_backend);
        ev_h_nextn_written_recorded = true;
        h_nextn_dev_last_written = true;
    }
    if (state_src && state_src != this) {
        if (state_backend) {
            ggml_backend_event_record(state_src->ev_h_nextn_read.get(), state_backend);
            state_src->ev_h_nextn_read_recorded = true;
        } else {
            synchronize();
        }
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
            if (async_dev_inject) {
                pipe_inject_pending = true;
            }
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;
    split_ovl.win_pending = split_ovl.win_ok && !split_ovl.win_end.empty() && output_swaps.empty();
    split_ovl.win_ok      = false;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id     = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs, int32_t n_tokens) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    // Keep the logits row reservation: small sampling changes must not churn pinned memory.
    const int64_t n_outputs_max = std::max<int64_t>({(int64_t) n_outputs, (int64_t) n_seq_max(),
                                                  output_buffer_reuse ? (int64_t) n_outputs_reserved : 0});

    const auto n_batch      = cparams.n_batch;
    const auto n_vocab      = vocab.n_tokens();
    const auto n_embd       = hparams.n_embd;
    const auto n_embd_out   = hparams.n_embd_out();
    const auto n_embd_nextn = hparams.n_embd_nextn();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count        = 0;
    size_t backend_token_count        = 0;
    size_t embd_layer_inp_float_count = 0;

    // A real target batch invalidates its previous outputs. The MTP helper has already
    // copied pending/deferred hidden rows before the next target decode starts. Setter
    // calls use n_tokens == 0 and must retain those still-live outputs and their layout.
    // Keep this scoped to unmasked target hidden output; draft, embedding, training and
    // layer-extraction contexts retain their existing allocation policy.
    const char * shrink_env = std::getenv("LLAMA_MTP_OUTPUT_SHRINK");
    const bool shrink_nextn = (!shrink_env || std::strcmp(shrink_env, "0") != 0) &&
            output_buffer_reuse && n_tokens > 0 && has_embd_nextn &&
            !cparams.embeddings_nextn_masked && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
            cparams.causal_attn && !cparams.training && !has_embd &&
            std::none_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(),
                    [](bool enabled) { return enabled; });
    const size_t nextn_rows = std::max<size_t>(std::max(n_tokens, 1),
            output_buffer_reuse && !shrink_nextn ? embd_nextn.size / n_embd_nextn : 0);

    logits.size     = has_logits ? n_vocab * n_outputs_max : 0;
    embd.size       = has_embd ? n_embd_out * n_outputs_max : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_nextn * n_outputs_max : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked && !mtp_ingraph.active) {
        // Unmasked nextn needs every input row, including rows without logits.
        embd_nextn.size = (size_t) n_embd_nextn * nextn_rows;
    }

    const bool need_host_layer_inp = !cparams.embeddings_layer_inp_dev ||
            (layer_inp_dev != nullptr && layer_inp_dev->ne[1] < (int64_t) n_batch);
    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && need_host_layer_inp) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    // argmax chains (bare greedy, or greedy behind a logit-bias) export only token ids
    const bool compact_sampling = has_sampling && std::all_of(sampling.samplers.begin(), sampling.samplers.end(),
            [](const auto & entry) { return llama_sampler_is_argmax_chain(entry.second); });
    if (compact_sampling) {
        backend_token_count = n_outputs_max;
    } else if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t sampling_size = backend_float_count * sizeof(float) + backend_token_count * sizeof(llama_token);
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count) * sizeof(float) +
        (output_buffer_reuse ? 0 : sampling_size);

    const size_t prev_size_sampling = buf_sampling ? ggml_backend_buffer_get_size(buf_sampling.get()) : 0;
    const size_t new_size_sampling  = sampling_size;

    auto * buft = ggml_backend_cpu_buffer_type();
    // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
    auto * output_dev = draft_one_card_dev ? draft_one_card_dev : model.dev_output();
    auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
    if (output_dev_host_buft) {
        buft = output_dev_host_buft;
    }

    // Return a prompt-sized hidden arena only if it saves at least 256 MiB and
    // halves the allocation, avoiding pinned reallocations
    // for ordinary changes in speculative batch size. Reuse the synchronized free
    // and complete view rebind used by growth; previous outputs expire at this call.
    constexpr size_t shrink_min_bytes = (size_t) 256 * 1024 * 1024;
    const bool shrink_output = shrink_nextn && new_size <= prev_size / 2 &&
            prev_size - new_size >= shrink_min_bytes;
    if (!buf_output || prev_size < new_size || shrink_output) {
        if (buf_output) {
            // Pinned reallocations can be costly, so log both growth and substantial shrink.
            LLAMA_LOG_INFO("%s: reallocating output buffer from size %.02f MiB to %.02f MiB "
                    "(n_outputs = %d, n_outputs_max = %" PRId64 ", logits = %zu, embd = %zu, embd_nextn = %zu, layer_inp = %zu)\n",
                    __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0,
                    n_outputs, n_outputs_max, logits.size, embd.size, embd_nextn.size, embd_layer_inp_float_count);
            synchronize();

            // TODO: not needed?
            buf_output      = nullptr;
            logits.data     = nullptr;
            embd.data       = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = { nullptr, 0 };
            }
        }

        output_file.reset();
        const char * output_directory = std::getenv("LLAMA_MOE_ARENA_OUTPUT_DIR");
        if (model.moe_arena_size() && has_embd_nextn && !cparams.embeddings_nextn_masked &&
                new_size >= (256ull << 20) && output_directory && output_directory[0]) {
            try {
                output_file = std::make_unique<llama_moe_output>(new_size, output_directory);
                buf_output.reset(ggml_backend_cpu_buffer_from_ptr(output_file->data, new_size));
                LLAMA_LOG_INFO("%s: MoE temporary output %.2f MiB, file-backed original floats\n", __func__, new_size / 1048576.0);
            } catch (const std::exception & e) {
                LLAMA_LOG_ERROR("%s: %s\n", __func__, e.what());
                return 0;
            }
        } else {
            buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        }
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__,
                            new_size / (1024.0 * 1024.0));
            return 0;
        }
        if (!output_file) { ggml_backend_buffer_clear(buf_output.get(), 0); }
    }
    if (output_file && n_tokens > 0) { output_file->dirty = true; }

    // the backend sampling outputs live in their own (small) pinned buffer: samplers are installed and removed
    // per request, and their layout (compact greedy vs full chain) must not reallocate the logits block above
    if (output_buffer_reuse && has_sampling && (!buf_sampling || prev_size_sampling < new_size_sampling)) {
        if (buf_sampling) {
            LLAMA_LOG_INFO("%s: reallocating sampling buffer from size %.02f MiB to %.02f MiB "
                    "(n_outputs = %d, n_outputs_max = %" PRId64 ", compact = %d, sampling floats = %zu, sampling tokens = %zu)\n",
                    __func__, prev_size_sampling / 1024.0 / 1024.0, new_size_sampling / 1024.0 / 1024.0,
                    n_outputs, n_outputs_max, (int) compact_sampling, backend_float_count, backend_token_count);
        }
        synchronize();

        buf_sampling = nullptr;

        buf_sampling.reset(ggml_backend_buft_alloc_buffer(buft, new_size_sampling));
        if (buf_sampling == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate sampling buffer of size %.2f MiB\n", __func__, new_size_sampling / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_sampling.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t    offset = 0;
    uint8_t * base   = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{ output_base, logits.size } : buffer_view<float>{ nullptr, 0 };
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{ (float *) (base + offset), embd.size } : buffer_view<float>{ nullptr, 0 };
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{ (float *) (base + offset), embd_nextn.size } :
                                  buffer_view<float>{ nullptr, 0 };
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && need_host_layer_inp) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{ nullptr, 0 };
        }
    }

    if (has_sampling) {
        // the sampling views are carved from buf_sampling, not from buf_output
        if (output_buffer_reuse) {
            offset = 0;
            base   = (uint8_t *) ggml_backend_buffer_get_base(buf_sampling.get());
        }

        sampling.logits = compact_sampling ? buffer_view<float>{nullptr, 0} : buffer_view<float>{(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = compact_sampling ? buffer_view<float>{nullptr, 0} : buffer_view<float>{(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = { (llama_token *) (base + offset), (size_t) n_outputs_max };
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = compact_sampling ? buffer_view<llama_token>{nullptr, 0} : buffer_view<llama_token>{(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(), sampling.logits_count.end(), 0);
        std::fill(sampling.probs_count.begin(), sampling.probs_count.end(), 0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        // [RTPORT] a pipelined step is queued before the host reads the previous step's outputs, which may already
        // sit in this buffer; both steps have the same single output row, and the copy of this step overwrites it
        if (!mtp_pipe.active) {
            std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
        }
    } else {
        sampling.logits     = { nullptr, 0 };
        sampling.probs      = { nullptr, 0 };
        sampling.sampled    = { nullptr, 0 };
        sampling.candidates = { nullptr, 0 };

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;
    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);
    n_outputs_reserved = (uint32_t) n_outputs_max;
    if (d1) {
        d1->reset(n_outputs_max); // [D1] like the logits, every row of the previous call is invalid now
    }
    if (model.arch == LLM_ARCH_INKLING2_LOOP && llama_loopcd_logits_cfg().active) {
        const size_t need = (size_t) n_outputs_max * model.vocab.n_tokens();
        if (logits_ref.size() < need) {
            synchronize(); // drain any in-flight async DMA before reallocating host buffer
            logits_ref.resize(need);
        }
        logits_ref_applied.assign(n_outputs_max, 1);
    }
    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (dspine_pipe_mode() == 0 ? cparams.embeddings_layer_inp_dev : layer_inp_dev_call) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes  = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    if (d1 && !output_swaps.empty()) {
        d1->drain(); // [EXACTHEAD] no swap while the d1 pool still writes rows
    }
    const uint64_t n_vocab      = model.vocab.n_tokens();
    const uint64_t n_embd       = model.hparams.n_embd;
    const uint64_t n_embd_out   = model.hparams.n_embd_out();
    const uint64_t n_embd_nextn = model.hparams.n_embd_nextn();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0 * n_vocab + k], logits.data[i1 * n_vocab + k]);
            }
        }

        if (d1) {
            d1->swap_rows((int64_t) i0, (int64_t) i1); // [D1] h, row state and read flag follow their logits row
        }

        if (logits_ref.size() >= (std::max(i0, i1) + 1) * n_vocab) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits_ref[i0 * n_vocab + k], logits_ref[i1 * n_vocab + k]);
            }
        }
        if (logits_ref_applied.size() > std::max(i0, i1)) {
            std::swap(logits_ref_applied[i0], logits_ref_applied[i1]);
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0 * n_embd_out + k], embd.data[i1 * n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_nextn; k++) {
                std::swap(embd_nextn.data[i0 * n_embd_nextn + k], embd_nextn.data[i1 * n_embd_nextn + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; sampling.logits.has_data() && k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; sampling.probs.has_data() && k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; sampling.candidates.has_data() && k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0], sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0], sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0], sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }

        if (last_logits.gpu_row.size() > std::max(i0, i1)) {
            std::swap(last_logits.gpu_row[i0], last_logits.gpu_row[i1]);
        }
        if (last_logits.host_copied.size() > std::max(i0, i1)) {
            std::swap(last_logits.host_copied[i0], last_logits.host_copied[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_nextn; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_nextn + k], embd_nextn.data[j*n_embd_nextn + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_KIMI_K31 || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(n_tokens * 80, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_METIS16 ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_CLEF ||
        model.arch == LLM_ARCH_CLOVER_MOE ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        model.arch == LLM_ARCH_DFLASH ||
        model.arch == LLM_ARCH_DEEPSEEK41 ||
        model.arch == LLM_ARCH_XING4_0 ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4 ||
        model.arch == LLM_ARCH_INKLING2 ||
        model.arch == LLM_ARCH_INKLING2_LOOP) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    if (mtp_chain_qwen4exp_reserve) {
        // fork: Each unrolled step builds one helper body; catch-up builds one additional front.
        res *= LLAMA_MTP_QWEN4EXP_CHAIN_MAX + 1;
    }

    // fork: build_sampling keeps our row-block chains (one chain per sampler, plus one per extra output row)
    uint32_t n_sampling_nodes = 0;
    uint32_t n_sampling_nodes_max = 0;
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        const uint32_t n_nodes = llama_sampler_backend_n_nodes(sampler);
        n_sampling_nodes += n_nodes;
        if (cparams.n_outputs_max_per_seq > 1) {
            n_sampling_nodes_max = std::max(n_sampling_nodes_max, n_nodes);
        }
    }

    const uint32_t n_sampling_outputs_max = std::min<uint64_t>(
            std::min(n_tokens, cparams.n_outputs_max),
            (uint64_t) cparams.n_seq_max * cparams.n_outputs_max_per_seq);

    res += n_sampling_nodes;
    if (n_sampling_outputs_max > 1) {
        res += (n_sampling_outputs_max - 1) * n_sampling_nodes_max;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_vg(int slot) {
    auto & res = gf_res_vg[slot];
    // a re-reserve can raise max_nodes; a width result made before it must not be rebuilt into (its reuse is already
    // blocked: gf_res_prev_active == nullptr clears plan_res)
    if (!res || res->get_max_nodes() < gf_res_reserve->get_max_nodes()) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

// VGRAPH: one line per verify width at its first allocation and its first reuse (after the CUDA graph was captured);
// the change in device free memory between the two lines of a width, and between widths, is what the slot costs.
// The compute buffer is shared by all slots, so its size only moves if a slot's graph needs more than the reserve.
void llama_context::vgraph_log_vram(const char * what, int slot) {
    size_t buf = 0;
    for (auto * b : backend_ptrs) {
        buf += ggml_backend_sched_get_buffer_size(sched.get(), b);
    }
    size_t free_b = 0, total_b = 0;
    ggml_backend_dev_t dev = backend_ptrs.empty() ? nullptr : ggml_backend_get_device(backend_ptrs[0]);
    if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        ggml_backend_dev_memory(dev, &free_b, &total_b);
    }
    if (vg_free0 == 0) {
        vg_free0 = free_b;
    }
    LLAMA_LOG_INFO("%s: VGRAPH width %d (slot %d) %s: compute buffers %.1f MiB, device free %.1f MiB (%.1f MiB used since the first VGRAPH line)\n",
        __func__, slot + 1, slot, what, buf / 1048576.0, free_b / 1048576.0, ((double) vg_free0 - (double) free_b) / 1048576.0);
}

llm_graph_result * llama_context::get_gf_res_prev(int slot) {
    const int idx = slot >= 0 ? slot : (n_outputs > 0 ? 1 : 0);
    auto & res = gf_res_prev[idx];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    pp_plan_gen++; // fork PPLAN: a reserve replaces the scheduler's plan
    // INKKV v2 with several sequences: a one-sequence prompt ubatch takes the far/near split (its [n_kv, T] far mask)
    // and a several-sequence one the row-chunked dense path; size the buffers for both (the larger per backend)
    if (n_seqs > 1 && n_tokens > n_seqs && !inkkv_dual_reserve_busy) {
        const llama_kv_cache_iswa * iswa = dynamic_cast<const llama_kv_cache_iswa *>(memory.get());
        if (!iswa) {
            if (const auto * hyb = dynamic_cast<const llama_memory_hybrid_iswa *>(memory.get())) {
                iswa = hyb->get_mem_attn();
            }
        }
        if (iswa && iswa->inkkv_near_copy() && iswa->get_base()->is_sj_kvarn()) {
            struct busy_guard { bool & b; ~busy_guard() { b = false; } } guard{inkkv_dual_reserve_busy};
            inkkv_dual_reserve_busy = true;
            std::vector<size_t> s1(sizes ? backend_ptrs.size() : 0, 0);
            // the one-sequence graph on a one-stream view (a full-cache context covers every stream)
            const auto mctx1 = memory->init_full_single_seq();
            ggml_cgraph * g1 = graph_reserve(n_tokens, 1, std::min(n_outputs, n_tokens), mctx1.get(), split_only, sizes ? s1.data() : nullptr);
            // several-sequence ubatches carry at most inkkv_mix_max() tokens per sequence (llama_kv_cache_iswa::init_batch)
            const uint32_t n_mix = std::min(n_tokens, n_seqs*llama_kv_cache_iswa::inkkv_mix_max());
            ggml_cgraph * gn = g1 ? graph_reserve(n_mix, n_seqs, std::min(n_outputs, n_mix), mctx, split_only, sizes) : nullptr;
            if (gn && sizes) {
                for (size_t i = 0; i < s1.size(); ++i) {
                    sizes[i] = std::max(sizes[i], s1[i]);
                }
            }
            return gn;
        }
    }
    const bool qwen_chain = cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP && model.arch == LLM_ARCH_QWEN4EXP && cparams.mtp_chain;
    if (qwen_chain) {
        GGML_ASSERT(n_seqs == 1);
        n_outputs = std::min(n_outputs, uint32_t(LLAMA_MTP_QWEN4EXP_CHAIN_MAX));
    }
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1 || ((mtp_prefill_async || mtp_reserve_tight) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP));

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs;  // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n",
                        __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch       ubatch = balloc.ubatch_reserve(n_tokens / n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);
    // fork: ARG2 (bl/arg2-tailchunk 410568fae) - every arch's chained MTP batch puts catch-up rows before the
    // output chain (Qwen35 too, not only Qwen4exp); a generic outputs-first mask made Qwen35 reserve all rows
    // as chain steps after a restored prompt tail and exhausted graph metadata.
    if (qwen_chain || (cparams.mtp_chain && n_seqs == 1)) {
        // fork: Chain outputs follow the catch-up prefix, unlike generic reserve outputs.
        for (uint32_t i = 0; i < n_tokens; ++i) {
            ubatch.output[i] = i >= n_tokens - n_outputs;
        }
    }

    auto * res = gf_res_reserve.get();

    // Match decode()'s per-call layer_inp_dev routing under LLAMA_DSPINE_PIPE>0 so pp and tg reserves match runtime topology.
    const bool prev_layer_inp_dev_call = layer_inp_dev_call;
    struct layer_inp_dev_reserve_guard {
        bool & active;
        bool   prev;
        ~layer_inp_dev_reserve_guard() { active = prev; }
    } layer_inp_dev_reserve_guard_ { layer_inp_dev_call, prev_layer_inp_dev_call };
    if (dspine_pipe_mode() > 0) {
        layer_inp_dev_call = cparams.embeddings_layer_inp_dev && layer_inp_dev != nullptr && (int64_t) ubatch.n_tokens <= layer_inp_dev->ne[1];
    }

    auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));
    gparams.is_reserve = true;
    gparams.mtp_tok_row = false; // [RTPORT] a reserve inside a pipelined step sizes the ordinary graph
    if (qwen_chain && n_outputs == 0) {
        gparams.cparams.mtp_chain = false;
    }

    res->reset();

    auto * gf = model.build_graph(gparams);

    if (mtp_prefill_async && n_outputs == 0) {
        mtp_prefill_place(*res);
    }

    // verify transform coverage on the pristine graph: after scheduling,
    // cross-backend copies break the producer chain the check follows
    if (gf && (!model.hadamard_rotations.empty() || !model.hadamard_inverses.empty())) {
        llama_verify_hadamard_graph(gf, model.hadamard_rotations, model.hadamard_inverses, moe_cache.get(), /*check_head=*/false, ink_stream.get());
    }
    // upstream prism.hadamard (model.hdmd): check the graph before scheduling, once (re-verify once when streamer arms)
    const bool stream_armed = ink_stream && ink_stream->armed();
    if ((!hadamard_verified || (stream_armed && !hadamard_verified_stream)) &&
            gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get(), /*check_head=*/true, ink_stream.get());
        hadamard_verified = true;
        if (stream_armed) {
            hadamard_verified_stream = true;
        }
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }
    // debug (INKSTREAM): LLAMA_GRAPH_MEM_TOP=N lists the N largest GPU-assigned graph tensors after a reserve, and the
    // GPU bytes by op, to see what scales the compute buffer with rows. Off by default.
    if (static const int top = getenv("LLAMA_GRAPH_MEM_TOP") ? atoi(getenv("LLAMA_GRAPH_MEM_TOP")) : 0; top > 0 && !split_only) {
        // the reserve ends with a sched reset (no backend ids left): split again to read them, then reset
        ggml_backend_sched_split_graph(sched.get(), gf);
        std::vector<std::pair<size_t, ggml_tensor *>> v;
        std::map<std::string, size_t> by_op;
        for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
            ggml_tensor * t = ggml_graph_node(gf, i);
            ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched.get(), t);
            auto * dev = b ? ggml_backend_get_device(b) : nullptr;
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU || t->view_src) { continue; }
            v.emplace_back(ggml_nbytes(t), t);
            by_op[ggml_op_desc(t)] += ggml_nbytes(t);
        }
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
        LLAMA_LOG_WARN("%s: [MEMTOP] tokens %u outputs %u: %zu GPU nodes\n", __func__, n_tokens, n_outputs, v.size());
        for (int i = 0; i < std::min<int>(top, (int) v.size()); ++i) {
            const ggml_tensor * t = v[i].second;
            LLAMA_LOG_WARN("%s: [MEMTOP] %8.2f MiB %-12s %-36s [%lld %lld %lld %lld] %s\n", __func__, v[i].first / 1048576.0,
                           ggml_op_desc(t), t->name, (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2],
                           (long long) t->ne[3], ggml_type_name(t->type));
        }
        for (const auto & [op, bytes] : by_op) {
            LLAMA_LOG_WARN("%s: [MEMTOP] op %-14s %10.2f MiB (sum of node sizes, not live)\n", __func__, op.c_str(), bytes / 1048576.0);
        }
        ggml_backend_sched_reset(sched.get());
    }

    return gf;
}

//
// [B1] layer-major prefill
//

static int64_t b1_ctx_env(const char * name, int64_t def) {
    const char * e = getenv(name);
    return e && *e ? atoll(e) : def;
}

bool llama_context::b1_kv_scratch_release() {
    if (!b1_kv_backend) {
        b1_kv_views.clear();
        b1_lend_views.clear();
        b1_kv_owned.reset();
        return true;
    }
    synchronize();
    auto * dev = ggml_backend_get_device(b1_kv_backend);
    using reset_fn = bool (*)(ggml_backend_t);
    auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
    if (!reset || !reset(b1_kv_backend)) { return false; }
    for (auto & res : gf_res_prev) { if (res) { res->reset(); } }
    gf_res_prev_active = nullptr;
    gf_res_reserve->reset();
    ggml_backend_sched_reset(sched.get());
    if (!ggml_backend_sched_set_buffers(sched.get(), b1_kv_backend, nullptr, 0)) { return false; }
    // Masked attention padding may be read before masking: scratch can leave NaN bit patterns.
    // Every view still covers empty storage at this synchronized layer boundary.
    for (auto & view : b1_kv_views) { ggml_backend_buffer_clear(view.get(), 0); }
    b1_kv_views.clear();
    b1_lend_views.clear();
    b1_kv_owned.reset();
    b1_kv_backend = nullptr;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
    }
    backend_buf_exp_epoch = ggml_backend_sched_get_alloc_epoch(sched.get());
    return true;
}

bool llama_context::b1_kv_scratch_bind(int32_t l0, int32_t l1, bool preflight) {
    if (!b1_kv_scratch_enabled && !b1_lend_scratch) { return true; }
    if (!b1_kv_scratch_release()) { return false; }
    size_t gpu = backend_ptrs.size();
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        if (backend_ptrs[i] == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
        auto * dev = ggml_backend_get_device(backend_ptrs[i]);
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) { gpu = i; }
    }
    if (gpu == backend_ptrs.size() || (size_t) l0 >= b1_layer_compute_bytes.size()) { return false; }
    std::vector<ggml_backend_buffer_ptr> views;
    auto * kv = b1_kv_scratch_enabled ? llama_sj_kvarn_cache(memory.get()) : nullptr;
    if (kv) {
        views = kv->b1_scratch_views(backend_buft[gpu], l1, b1_kv_prompt_cells);
        if (auto * hybrid = dynamic_cast<llama_memory_hybrid_idx *>(memory.get())) {
            if (auto * idx = hybrid->get_mem_idx()) {
                auto more = idx->b1_scratch_views(backend_buft[gpu], l1, b1_kv_prompt_cells);
                for (auto & view : more) { views.push_back(std::move(view)); }
            }
        }
    }
    // fork: the lent B1 VRAM that no slot or carry uses (an always-on expert bank lends far more than two slots need)
    std::vector<ggml_backend_buffer_t> lend_set;
    // The final range is skipped: its real graph keeps every output row (MTP handoff), larger than the bound measure,
    // and only an allocator-owned buffer can be released and regrown. Slivers below 512 MiB only fragment the graph.
    if (b1_lend_scratch && l1 < (int32_t) model.hparams.n_layer()) {
        auto more = b1->spare_views((size_t) 512 << 20, 14);
        for (auto & view : more) { lend_set.push_back(view.get()); views.push_back(std::move(view)); }
    }
    std::sort(views.begin(), views.end(), [](const ggml_backend_buffer_ptr & a, const ggml_backend_buffer_ptr & b) {
        return ggml_backend_buffer_get_size(a.get()) > ggml_backend_buffer_get_size(b.get());
    });
    if (views.size() > 14) { views.resize(14); }
    if (views.empty()) { return true; }
    struct bind_guard {
        llama_context * ctx;
        bool keep = false;
        ~bind_guard() {
            if (keep) { return; }
            ctx->b1_cur = {};
            if (!ctx->b1_kv_scratch_release()) { GGML_ABORT("cannot return B1 KV scratch after failed bind"); }
        }
    } guard {this};
    size_t borrowed = 0;
    for (auto & view : views) { borrowed += ggml_backend_buffer_get_size(view.get()); }
    b1_kv_backend = backend_ptrs[gpu];
    if (!b1_kv_scratch_release()) { return false; }
    const size_t need = b1_layer_compute_bytes[l0];
    const size_t saving = std::min(need / 4, borrowed / 2);
    size_t lend_borrowed = 0;
    for (auto & view : views) {
        if (std::find(lend_set.begin(), lend_set.end(), view.get()) != lend_set.end()) { lend_borrowed += ggml_backend_buffer_get_size(view.get()); }
    }
    // lent views take most of the layer graph; the owned buffer keeps 1/8 of it for tensors that do not pack
    const size_t lend_saving = std::min(need - need / 8, lend_borrowed - lend_borrowed / 8);
    const size_t alignment = ggml_backend_buft_get_alignment(backend_buft[gpu]);
    const uint32_t tokens = *std::max_element(b1->ubatch_sizes().begin(), b1->ubatch_sizes().end());
    const size_t max_ub = std::max_element(b1->ubatch_sizes().begin(), b1->ubatch_sizes().end()) - b1->ubatch_sizes().begin();
    auto reserve_mctx = memory->init_full_single_seq();
    if (!reserve_mctx) { return false; }
    // fork: first try a smaller owned buffer; retry with the measured full size if chunks fragment.
    for (size_t reduction : {std::max(saving, lend_saving), saving, (size_t) 0}) {
        if (!b1_kv_scratch_release()) { return false; }
        const size_t bytes = GGML_PAD(need - reduction + alignment, alignment);
        b1_kv_backend = backend_ptrs[gpu];
        b1_kv_owned.reset(ggml_backend_buft_alloc_buffer(backend_buft[gpu], bytes));
        if (!b1_kv_owned) { return false; }
        std::vector<ggml_backend_buffer_t> chunks;
        for (auto & view : views) { chunks.push_back(view.get()); }
        chunks.push_back(b1_kv_owned.get());
        synchronize();
        for (auto & res : gf_res_prev) { if (res) { res->reset(); } }
        gf_res_prev_active = nullptr;
        ggml_backend_sched_reset(sched.get());
        // Binding discards the previous owned compute buffer only after all its work is complete.
        if (!ggml_backend_sched_set_buffers(sched.get(), backend_ptrs[gpu], chunks.data(), chunks.size())) { return false; }
        b1_kv_backend = backend_ptrs[gpu];
        // The caller owns the layer slot through layer_begin or reserve_layer_bind.
        b1_cur = {true, l0, l1, b1->carry(max_ub), nullptr, 0};
        auto * graph = graph_reserve(tokens, 1, std::min(tokens, b1_kv_outputs), reserve_mctx.get());
        b1_cur = {};
        gf_res_reserve->reset();
        ggml_backend_sched_reset(sched.get());
        if (graph) {
            for (auto & view : views) {
                const bool lent = std::find(lend_set.begin(), lend_set.end(), view.get()) != lend_set.end();
                (lent ? b1_lend_views : b1_kv_views).push_back(std::move(view));
            }
            guard.keep = true;
            for (size_t i = 0; i < backend_ptrs.size(); ++i) {
                backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            }
            backend_buf_exp_epoch = ggml_backend_sched_get_alloc_epoch(sched.get());
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(ggml_backend_get_device(b1_kv_backend), &free, &total);
            LLAMA_LOG_INFO("%s: [B1] empty KV %srange [%d,%d): borrowed_capacity_bytes=%zu lent_capacity_bytes=%zu owned_bytes=%zu measured_bytes=%zu owned_reduction_bytes=%zu chunks=%zu prompt_limit=%u free_bytes=%zu total_bytes=%zu\n",
                    __func__, preflight ? "preflight " : "", l0, l1, borrowed, lend_borrowed, bytes, need, need > bytes ? need - bytes : 0, b1_kv_views.size() + b1_lend_views.size(), b1_kv_prompt_cells, free, total);
            return true;
        }
    }
    return b1_kv_scratch_release();
}

bool llama_context::b1_reserve_legacy_layers(const std::vector<uint32_t> & sizes, int64_t n_outputs_all) {
    // The deferred plan owns real carries and expert slots. No worker, input
    // upload, graph compute, checkpoint or memory-context apply runs here.
    bool success = false;
    struct probe_guard {
        llama_context * ctx;
        bool & success;
        ~probe_guard() {
            ctx->b1->reserve_layer_restore();
            ctx->b1_cur = {};
            if (!ctx->b1_kv_scratch_release()) { GGML_ABORT("cannot return B1 preflight KV scratch"); }
            ctx->gf_res_reserve->reset();
            for (auto & res : ctx->gf_res_prev) { if (res) { res->reset(); } }
            ctx->gf_res_prev_active = nullptr;
            ggml_backend_sched_reset(ctx->sched.get());
            if (!success) {
                ctx->b1_kv_scratch_enabled = false; ctx->b1_lend_scratch = false;
                ggml_backend_sched_reset_compute(ctx->sched.get());
            }
        }
    } guard { this, success };
    b1_legacy_deficit = 0;
    try {
        synchronize();
        size_t gpu_index = backend_ptrs.size();
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            if (backend_ptrs[i] == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
            const auto dev = ggml_backend_get_device(backend_ptrs[i]);
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
            if (gpu_index != backend_ptrs.size()) { return false; }
            gpu_index = i;
            using reset_fn = bool (*)(ggml_backend_t);
            auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
            if (!reset || !reset(backend_ptrs[i])) { return false; }
        }
        if (gpu_index == backend_ptrs.size() || sizes.empty()) { return false; }
        const size_t max_ub = std::max_element(sizes.begin(), sizes.end()) - sizes.begin();
        const uint32_t tokens = sizes[max_ub];
        const uint32_t outputs = (uint32_t) std::min<int64_t>(tokens, std::max<int64_t>(1, n_outputs_all));
        auto reserve_mctx = memory->init_full_single_seq();
        if (!reserve_mctx) { return false; }
        const int32_t final_l0 = b1->final_l0();
        b1_layer_compute_bytes.assign(model.hparams.n_layer(), 0);
        int32_t worst_l0 = -1, worst_l1 = -1;
        std::vector<size_t> maximum(backend_ptrs.size(), 0);
        for (int32_t l0 = 0; l0 < (int32_t) model.hparams.n_layer(); ) {
            const int32_t l1 = l0 < final_l0 ? b1->range_end(l0) : model.hparams.n_layer();
            b1->reserve_layer_bind(l0);
            b1_cur = { true, l0, l1, b1->carry(max_ub), nullptr, 0 };
            std::vector<size_t> measured(backend_ptrs.size(), 0);
            if (!graph_reserve(tokens, 1, outputs, reserve_mctx.get(), true, measured.data())) { return false; }
            b1->reserve_layer_restore();
            b1_cur = {};
            b1_layer_compute_bytes[l0] = measured[gpu_index];
            if (worst_l0 < 0 || measured[gpu_index] > maximum[gpu_index]) {
                worst_l0 = l0;
                worst_l1 = l1;
            }
            for (size_t i = 0; i < maximum.size(); ++i) { maximum[i] = std::max(maximum[i], measured[i]); }
            LLAMA_LOG_INFO("%s: [B1] legacy range [%d,%d) %u rows: GPU %.2f MiB\n", __func__, l0, l1, tokens,
                    measured[gpu_index] / 1048576.0);
            l0 = l1;
        }
        auto dev = ggml_backend_get_device(backend_ptrs[gpu_index]);
        size_t free = 0, total = 0;
        ggml_backend_dev_memory(dev, &free, &total);
        const size_t card_limit = (size_t) 23552 << 20;
        const size_t keep = std::max<size_t>(
                // same keep as the plan (llama-b1.cpp): the env may lower it too, else the plan takes the VRAM this check then misses
                (size_t) std::max<int64_t>(512, b1->keep_override_mib >= 0 ? b1->keep_override_mib : b1_ctx_env("LLAMA_B1_KEEP_FREE_MIB", 1536)) << 20,
                total > card_limit ? total - card_limit + (64u << 20) : 0);
        // fork: lent, unused B1 VRAM covers most of the layer graph (see b1_kv_scratch_bind); only the owned rest needs free VRAM
        size_t lend_spare = 0;
        if (b1_lend_scratch) {
            for (auto & view : b1->spare_views((size_t) 512 << 20, 14)) { lend_spare += ggml_backend_buffer_get_size(view.get()); }
        }
        const size_t lend_cover = std::min(maximum[gpu_index] - maximum[gpu_index] / 8, lend_spare - lend_spare / 8);
        const size_t need = maximum[gpu_index] - lend_cover + keep;
        // The layer graph needs a second loan after carries/expert slots are
        // allocated. Re-probe physical free after each trim; a logical slot shrink
        // may need another bounded trim to cross the physical allocation boundary.
        constexpr int max_layer_loan_attempts = 4;
        size_t retry_loan_floor = 0;
        for (int attempt = 1; attempt <= max_layer_loan_attempts && need > free; ++attempt) {
            const size_t free_before = free;
            const size_t requested = std::max(need - free, retry_loan_floor);
            b1_cache_needs_refresh = true;
            const size_t released = ggml_backend_sched_moe_cache_trim(sched.get(), requested);
            LLAMA_LOG_INFO("%s: [B1] legacy layer scratch borrowed %.2f MiB (requested %.2f MiB)\n", __func__,
                    released / 1048576.0, requested / 1048576.0);
            ggml_backend_dev_memory(dev, &free, &total);
            LLAMA_LOG_INFO("%s: [B1] legacy loan probe attempt=%d requested_bytes=%zu released_bytes=%zu free_before=%zu free_after=%zu actual_free_gain_bytes=%zu actual_free_loss_bytes=%zu remaining_bytes=%zu fit=%d\n",
                    __func__, attempt, requested, released, free_before, free, free > free_before ? free - free_before : 0, free_before > free ? free_before - free : 0, need > free ? need - free : 0, need <= free);
            // fork: a logical shrink may stay inside one physical allocation.
            retry_loan_floor = released > 0 && free <= free_before ? (size_t) 2 << 20 : 0;
            if (need > free && released == 0 && free <= free_before) {
                LLAMA_LOG_WARN("%s: [B1] legacy cache loan made no logical or physical progress\n", __func__);
                break;
            }
        }
        LLAMA_LOG_INFO("%s: [B1] legacy layer fit: range [%d,%d), compute %.2f MiB (lent spare covers %.2f MiB), free %.2f MiB, keep %.2f MiB\n",
                __func__, worst_l0, worst_l1, maximum[gpu_index] / 1048576.0, lend_cover / 1048576.0, free / 1048576.0, keep / 1048576.0);
        if (need > free) { b1_legacy_deficit = need - free; return false; }
        b1->reserve_layer_bind(worst_l0);
        b1_cur = { true, worst_l0, worst_l1, b1->carry(max_ub), nullptr, 0 };
        if ((b1_kv_scratch_enabled && b1_ctx_env("LLAMA_B1_KV_PREFLIGHT", 0) != 0) || lend_cover > 0) {
            if (!b1_kv_scratch_bind(worst_l0, worst_l1, true)) { return false; }
        }
        // No offered views means that the ordinary physical preflight is still required.
        if (!b1_kv_backend && !graph_reserve(tokens, 1, outputs, reserve_mctx.get())) { return false; }
        b1->reserve_layer_restore();
        b1_cur = {};
        for (size_t i = 0; i < maximum.size(); ++i) {
            const size_t actual = ggml_backend_sched_get_buffer_size(sched.get(), backend_ptrs[i]);
            backend_buf_exp_size[i] = actual;
            LLAMA_LOG_INFO("%s: [B1] legacy reserved %s: %.2f MiB (range maximum %.2f MiB)\n", __func__,
                    ggml_backend_name(backend_ptrs[i]), actual / 1048576.0, maximum[i] / 1048576.0);
        }
        backend_buf_exp_epoch = ggml_backend_sched_get_alloc_epoch(sched.get());
        ggml_backend_dev_memory(dev, &free, &total);
        // Allocator padding and physical pool growth are only known after the
        // real reserve. Keep its live compute buffers, and lend only the measured
        // remaining deficit before any worker, input upload or state apply. Logical
        // slot progress permits a bounded retry across allocation granularity.
        LLAMA_LOG_INFO("%s: [B1] legacy post-allocation fit: free_bytes=%zu keep_bytes=%zu remaining_bytes=%zu fit=%d\n",
                __func__, free, keep, keep > free ? keep - free : 0, keep <= free);
        constexpr int max_post_alloc_loan_attempts = 4;
        size_t post_alloc_retry_loan_floor = 0;
        for (int attempt = 1; attempt <= max_post_alloc_loan_attempts && keep > free; ++attempt) {
            const size_t free_before = free;
            const size_t requested = std::max(keep - free, post_alloc_retry_loan_floor);
            b1_cache_needs_refresh = true;
            const size_t released = ggml_backend_sched_moe_cache_trim(sched.get(), requested);
            ggml_backend_dev_memory(dev, &free, &total);
            LLAMA_LOG_INFO("%s: [B1] legacy post-allocation loan probe attempt=%d requested_bytes=%zu released_bytes=%zu free_before=%zu free_after=%zu actual_free_gain_bytes=%zu actual_free_loss_bytes=%zu remaining_bytes=%zu fit=%d\n",
                    __func__, attempt, requested, released, free_before, free, free > free_before ? free - free_before : 0, free_before > free ? free_before - free : 0, keep > free ? keep - free : 0, keep <= free);
            // fork: a logical shrink may stay inside one physical allocation.
            post_alloc_retry_loan_floor = released > 0 && free <= free_before ? (size_t) 2 << 20 : 0;
            if (keep > free && released == 0 && free <= free_before) {
                LLAMA_LOG_WARN("%s: [B1] legacy post-allocation cache loan made no logical or physical progress\n", __func__);
                break;
            }
        }
        if (free < keep) { b1_legacy_deficit = keep - free; return false; }
        success = true;
        return true;
    } catch (const std::exception & e) {
        LLAMA_LOG_WARN("%s: [B1] legacy layer probe failed: %s\n", __func__, e.what());
        return false;
    }
}

int llama_context::b1_prepare(llama_memory_context_i * mctx, const llama_batch_ext & batch_inp, uint32_t n_tokens_all, int64_t n_outputs_all) {
    if (!b1_tried) {
        b1_tried = true;
        b1_env   = b1_ctx_env("LLAMA_B1", 0) != 0;
        if (b1_env) {
            const char * why = nullptr;
            ggml_backend_t gpu = nullptr;
            int n_gpu = 0;
            for (auto & be : backends) {
                if (be.get() == backend_tsplit_sampler) {
                    continue; // [TSPLITBS] sampler-only card, not a compute GPU
                }
                ggml_backend_dev_t d = ggml_backend_get_device(be.get());
                if (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                    ++n_gpu;
                    gpu = be.get();
                }
            }
            if (model.arch != LLM_ARCH_QWEN4EXP) {
                why = "only qwen4exp builds layer-range graphs";
            } else if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
                why = "this is a draft (MTP) context; only the main context reads prompts layer-major";
            } else if (n_gpu != 1) {
                why = "it needs exactly one GPU";
            } else if (cparams.embeddings) {
                why = "the context computes embeddings";
            } else if (!cparams.op_offload) {
                why = "op offload is off, so the normal path computes the experts in RAM on the CPU";
            } else if (model.n_layer_loop_slots > 0) {
                why = "the looped core (LLAMA_LOOP_ADAPTER) runs its layers out of order";
            }
            if (why) {
                LLAMA_LOG_WARN("%s: [B1] LLAMA_B1 is set but layer-major prefill is off: %s\n", __func__, why);
            } else {
                b1 = std::make_unique<llama_b1>(model, gpu);
                b1->set_small_card(small_prompt_card);
                if (!b1->ok()) {
                    b1.reset();
                }
            }
        }
    }
    if (!b1) {
        return 0;
    }

    bool released_ub_loan = false;
    auto normal = [&]() -> int {
        b1_cache_resume();
        if (b1->dirty() && !b1->refill()) {
            LLAMA_LOG_ERROR("%s: [B1] cannot restore the lent expert layers\n", __func__);
            return -3;
        }
        if (released_ub_loan && sched_need_reserve) {
            sched_reserve_tokens = std::min(sched_reserve_tokens ? sched_reserve_tokens : cparams.n_ubatch, 512u);
            sched_reserve();
        }
        return 0;
    };

    // per call: the conditions another component may have changed since construction
    const bool cache_allocated = moe_cache_allocated_bytes() > 0;
    if (cache_allocated || std::any_of(cparams.embeddings_layer_inp.begin(), cparams.embeddings_layer_inp.end(),
                [](bool b) { return b; })) {
        if (!b1_off_logged) {
            b1_off_logged = true;
            LLAMA_LOG_WARN("%s: [B1] prompts take the normal path: %s\n", __func__,
                cache_allocated ? "the context MoE cache has GPU banks (--moe-cache-mib 0 frees them)" :
                "layer inputs are being extracted");
        }
        return normal();
    }

    // one sequence; batches that mix slots take the normal path
    llama_seq_id seq = -1;
    for (const auto & tok : batch_inp.tokens) {
        if (tok.seq_ids.size() != 1) {
            return normal();
        }
        const llama_seq_id s = *tok.seq_ids.begin();
        if (seq < 0) {
            seq = s;
        } else if (s != seq) {
            return normal();
        }
    }

    const std::vector<uint32_t> sizes = mctx->b1_ubatch_sizes();
    // auto threshold: shorter calls take the normal path. A one-ubatch call also runs layer-major: it moves the same
    // expert bytes as the normal path but overlaps the copies with compute (the server sends the last n_ubatch + 4
    // prompt tokens as their own calls for its context checkpoints)
    const int64_t min_tok = b1_ctx_env("LLAMA_B1_MIN_TOKENS", 16384);
    // fork: let a short continuation of a long prompt use B1, without lowering the fresh-prompt threshold.
    const int64_t tail_min = b1_ctx_env("LLAMA_B1_TAIL_MIN_TOKENS", 0);
    const bool short_tail = small_prompt_card && tail_min >= 512 &&
            (int64_t) n_tokens_all >= tail_min && (int64_t) n_tokens_all < min_tok &&
            balloc->seq_pos_min(seq) >= min_tok;
    if (sizes.empty() || ((int64_t) n_tokens_all < min_tok && !short_tail)) {
        return normal();
    }
    if (!mctx->b1_supported()) {
        if (!b1_off_logged) {
            b1_off_logged = true;
            LLAMA_LOG_WARN("%s: [B1] prompts take the normal path: the memory cannot replay its ubatches layer by layer "
                "(rollback ring, --gdn-replay, KV block streaming or a full cache)\n", __func__);
        }
        return normal();
    }

    // fork: retained state in another slot conservatively forbids borrowing.
    bool others = false;
    for (llama_seq_id s = 0; s < (llama_seq_id) n_seq_max() && !others; ++s) {
        others = s != seq && memory->seq_pos_max(s) >= 0;
    }
    if (others) {
        return normal();
    }
    // fork: shrink short tails before any cache loan or memory state change.
    if (short_tail && b1_ctx_env("LLAMA_B1_TAIL_UBATCH", 0) == 512 &&
            *std::max_element(sizes.begin(), sizes.end()) > 512) {
        LLAMA_LOG_INFO("%s: [B1] short continuation requests 512-row ubatches before prompt state apply\n", __func__);
        return 3;
    }
    if (short_tail) {
        LLAMA_LOG_INFO("%s: [B1] trying short continuation: %u tokens at position %d (tail minimum %lld)\n",
                __func__, n_tokens_all, balloc->seq_pos_min(seq), (long long) tail_min);
    }
    size_t lend_cap = SIZE_MAX;
    const int64_t lend_mib = b1_ctx_env("LLAMA_B1_LEND_MIB", -1);
    if (lend_mib >= 0) {
        lend_cap = std::min(lend_cap, (size_t) lend_mib << 20);
    }

    // tokens per group (S): 0 = the whole call
    const int64_t s_tok = b1_ctx_env("LLAMA_B1_GROUP", 0);
    uint32_t group_ub = 0;
    if (s_tok > 0) {
        group_ub = (uint32_t) std::max<int64_t>(1, (s_tok + cparams.n_ubatch/2)/cparams.n_ubatch);
    }

    // the last layer is cropped to the output rows before its FFN; when even all outputs together are too few for the
    // scheduler to copy RAM experts to the GPU, the normal path computes that layer's RAM experts on the CPU in every
    // ubatch, so B1 leaves them home (same result, one layer less to stream). Otherwise ubatch_home() matches it per ubatch.
    const bool final_home = !b1->host_rows_on_gpu(b1_final_rows(n_outputs_all, n_tokens_all));
    pp_setup_clock pp_clock;
    // the MoE expert cache (--moe-cache) keeps the free VRAM above its reserve once it has run, which leaves B1 no
    // room when the experts are in RAM. Opt-in (LLAMA_B1_MOE_CACHE_SUSPEND=1): free its pool for this call when no
    // other sequence decodes from it; b1_end makes it again and it refills from decode. Off by default because the
    // refilled pool serves different experts than a pool that stayed warm, so later steps can differ in rounding.
    if (!b1_mc_suspended) {
        b1_mc_suspended = !others && !pp_keep_experts_on() && b1_ctx_env("LLAMA_B1_MOE_CACHE_SUSPEND", 0) != 0 &&
                          b1_cache_graph_reset() && ggml_backend_sched_moe_cache_suspend(sched.get());
    }
    if (b1_mc_suspended) {
        b1_cache_needs_refresh = true;
        LLAMA_LOG_WARN("%s: [B1] MoE expert cache suspended for this call\n", __func__);
    }
    const char * rotate = getenv("LLAMA_MOE_CACHE_RELEASE_PROMPT");
    size_t borrow = 0;
    const bool rotating = rotate && rotate[0] == '1';
    const bool packed_ffn = rotating && b1_ctx_env("LLAMA_B1_FFN", 0) != 0 && loras->empty() &&
        model.exl3_sides.empty() && model.hadamard_inverses.empty() && n_tokens_all <= (1u << 20) &&
        model.hparams.n_embd <= 65536 && model.hparams.n_expert <= 4096 && model.hparams.n_expert_used() <= 128;
    b1->set_ffn_enabled(packed_ffn);
    const bool lean_legacy = b1_layer_scratch_active && !packed_ffn;
    const bool adaptive_passes = !packed_ffn && llama_b1::adaptive_passes_enabled(small_prompt_card);
    b1_kv_scratch_enabled = false; b1_lend_scratch = false;
    const bool kv_cold = memory->seq_pos_max(seq) < 0;

    pp_clock.mark("suspend");
    // fork (Q4ARCH-G4): release any dynamic-ub KV loan before B1 plans or binds KV scratch
    if (ub_loan_active) {
        ub_loan_end();
        released_ub_loan = true;
    }
    detach_compute_borrower();
    bool planned = b1->begin(sizes, group_ub, lend_cap, final_home, rotating ? &borrow : nullptr, lean_legacy);
    pp_clock.mark("plan");
    if (!planned && borrow > 0) {
        synchronize();
        ggml_backend_dev_t loan_device = nullptr;
        for (ggml_backend_t backend : backend_ptrs) {
            if (backend == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
            auto dev = ggml_backend_get_device(backend);
            if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }
            loan_device = dev;
            using reset_fn = bool (*)(ggml_backend_t);
            auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
            if (!reset || !reset(backend)) {
                return normal();
            }
        }
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr;
        ggml_backend_sched_reset(sched.get());
        if (!loan_device) { return normal(); }
        b1_cache_needs_refresh = true;
        // Loaned slot bytes and physical free VRAM can differ at allocation
        // granularity. Allow bounded logical progress across that boundary, and
        // re-probe the full group, never a smaller post-loan plan.
        constexpr int max_loan_attempts = 4;
        size_t retry_loan_floor = 0;
        for (int attempt = 1; attempt <= max_loan_attempts && !planned && borrow > 0; ++attempt) {
            size_t free_before = 0, free_after = 0, total = 0;
            ggml_backend_dev_memory(loan_device, &free_before, &total);
            const size_t requested = std::max(borrow, retry_loan_floor);
            const size_t released = ggml_backend_sched_moe_cache_trim(sched.get(), requested);
            ggml_backend_dev_memory(loan_device, &free_after, &total);
            LLAMA_LOG_INFO("%s: B1 scratch borrowed %.2f MiB from runtime experts (requested %.2f MiB)\n", __func__, released / 1048576.0, requested / 1048576.0);
            planned = b1->begin(sizes, group_ub, lend_cap, final_home, &borrow, lean_legacy);
            LLAMA_LOG_INFO("%s: [B1] loan probe attempt=%d requested_bytes=%zu released_bytes=%zu free_before=%zu free_after=%zu actual_free_gain_bytes=%zu actual_free_loss_bytes=%zu remaining_bytes=%zu fit=%d\n",
                    __func__, attempt, requested, released, free_before, free_after, free_after > free_before ? free_after - free_before : 0, free_before > free_after ? free_before - free_after : 0, borrow, planned);
            // fork: a logical shrink may stay inside one physical allocation.
            retry_loan_floor = released > 0 && free_after <= free_before ? (size_t) 2 << 20 : 0;
            if (!planned && borrow > 0 && released == 0 && free_after <= free_before) {
                LLAMA_LOG_WARN("%s: [B1] cache loan made no logical or physical progress; using normal prefill\n", __func__);
                break;
            }
        }
    }
    if (!planned && pp_keep_experts_on() && b1_ctx_env("LLAMA_B1_MOE_CACHE_SUSPEND", 0) != 0 &&
            b1_cache_graph_reset() && ggml_backend_sched_moe_cache_suspend(sched.get())) {
        b1_mc_suspended = true;
        b1_cache_needs_refresh = true;
        LLAMA_LOG_WARN("%s: [B1] retained experts do not fit; using full streaming\n", __func__);
        planned = b1->begin(sizes, group_ub, lend_cap, final_home, nullptr, lean_legacy);
    }
    if (!planned) {
        return normal();
    }
    if (lean_legacy) {
        // detach_compute_borrower() has synchronized the serialized helper, removed
        // its donor and invalidated its allocator. It cannot retain these views;
        // its next reserve runs only after this decode returns all B1 scratch.
        // Device-prefill hidden rows have independent storage, outside KV views.
        const bool peer_detached = !compute_peer ||
            (cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
             compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
             !compute_peer->mtp_prefill_async && !compute_peer->mtp_scratch_active &&
             (compute_peer->sampler_reserve_check(), compute_peer->sched_need_reserve));
        b1_kv_scratch_enabled = kv_cold && peer_detached && mtp_scratch_clients.empty() && n_tokens_all <= UINT32_MAX - 512 && b1->n_groups() == 1 && b1_ctx_env("LLAMA_B1_KV_SCRATCH", 0) != 0;
        b1_lend_scratch = peer_detached && mtp_scratch_clients.empty() && n_tokens_all <= UINT32_MAX - 512 && b1->n_groups() == 1 && b1_ctx_env("LLAMA_B1_LEND_SCRATCH", 0) != 0;
        b1_kv_prompt_cells = n_tokens_all + 512;
        b1_kv_outputs = (uint32_t) std::max<int64_t>(1, std::min<int64_t>(n_tokens_all, n_outputs_all));
        const bool kv_scratch_wanted = b1_kv_scratch_enabled, lend_wanted = b1_lend_scratch;
        bool reserved = (b1->n_groups() == 1 || adaptive_passes) && b1_reserve_legacy_layers(sizes, n_outputs_all);
        // fork: the plan sizes carries and slots before the layer graph is measured. When the graph then lacks VRAM,
        // plan once more leaving that deficit free: the plan lends more resident experts (refilled after the prompt)
        // instead of allocating fresh VRAM. Opt-in: LLAMA_B1_REPLAN=1.
        // Allocation rounding can leave the re-plan a little short, so up to three re-plans add each new deficit.
        // [KEEPAUTO] opt-in LLAMA_B1_KEEP_AUTO_MIN_MIB=N (>= 512): when no plan fits with the normal keep reserve,
        // lower the keep in 128 MiB steps down to N and plan again (each step with the usual re-plans). Default off.
        const int64_t keep_start = b1_ctx_env("LLAMA_B1_KEEP_FREE_MIB", 1536);
        const int64_t keep_min   = b1_ctx_env("LLAMA_B1_KEEP_AUTO_MIN_MIB", 0);
        for (int64_t keep_try = keep_start; ; ) {
        size_t extra = 0;
        for (int attempt = 0; attempt < 3 && !reserved && b1_legacy_deficit > 0 && b1_ctx_env("LLAMA_B1_REPLAN", 0) != 0; ++attempt) {
            extra += b1_legacy_deficit + ((size_t) 64 << 20);
            LLAMA_LOG_WARN("%s: [B1] re-plan leaving %.1f MiB more free for the layer graph\n", __func__, extra / 1048576.0);
            b1->set_extra_keep(extra);
            // [REFIT] the same plan would come back if it already had slack: cap its fresh VRAM below the failed plan's.
            // LLAMA_B1_REPLAN_SHRINK=0 = extra keep only (old behavior).
            if (b1_ctx_env("LLAMA_B1_REPLAN_SHRINK", 1) != 0) {
                const size_t prev = b1->last_fresh(), cut = b1_legacy_deficit + ((size_t) 64 << 20);
                size_t cap = prev > cut ? prev - cut : 0;
                // A cut below the smallest host carry plan would refuse a plan that fits, because free VRAM can be higher at
                // the re-plan (3XS at 12 GB: cap 1150 MiB, one slot + carry 1377.5 MiB, 5154 MiB free, 3269 MiB needed by the
                // graph + keep). Step down one plan size instead; the extra keep still limits what the plan may take.
                // With keep auto on, refusal stays: a lower keep then finds the async plan (10 GB route 2, the measured path).
                if (keep_min < 512 && b1->carry_on_host() && cap < b1->carry_step_min()) {
                    cap = b1->carry_step_below(prev);
                }
                b1->set_fresh_cap(cap);
                LLAMA_LOG_WARN("%s: [B1] re-plan caps fresh VRAM at %.1f MiB (was %.1f MiB, short %.1f MiB)\n", __func__,
                        cap / 1048576.0, prev / 1048576.0, b1_legacy_deficit / 1048576.0);
            }
            b1->hold_carry_pin(true);
            const bool replanned = b1->begin(sizes, group_ub, lend_cap, final_home, nullptr, lean_legacy);
            b1->hold_carry_pin(false);
            b1->drop_carry_spare();
            b1->set_extra_keep(0);
            b1->set_fresh_cap(SIZE_MAX);
            if (!replanned || (b1->n_groups() != 1 && !adaptive_passes)) {
                break;
            }
            b1_kv_scratch_enabled = kv_scratch_wanted && b1->n_groups() == 1;
            b1_lend_scratch = lend_wanted && b1->n_groups() == 1;
            reserved = b1_reserve_legacy_layers(sizes, n_outputs_all);
        }
        keep_try -= 128;
        if (reserved || keep_min < 512 || keep_try < keep_min) {
            break;
        }
        b1->set_keep_override(keep_try);
        LLAMA_LOG_WARN("%s: [B1] keep auto: planning again with a %lld MiB VRAM keep reserve (min %lld)\n", __func__,
                (long long) keep_try, (long long) keep_min);
        b1->hold_carry_pin(true);
        const bool kplanned = b1->begin(sizes, group_ub, lend_cap, final_home, nullptr, lean_legacy);
        b1->hold_carry_pin(false);
        b1->drop_carry_spare();
        b1_legacy_deficit = 0;
        if (kplanned && (b1->n_groups() == 1 || adaptive_passes)) {
            b1_kv_scratch_enabled = kv_scratch_wanted && b1->n_groups() == 1;
            b1_lend_scratch = lend_wanted && b1->n_groups() == 1;
            reserved = b1_reserve_legacy_layers(sizes, n_outputs_all);
        }
        }
        if (b1->keep_override_mib >= 0) {
            LLAMA_LOG_WARN("%s: [B1] keep auto: %s with a %lld MiB keep reserve\n", __func__, reserved ? "one pass fits" : "no fit",
                    (long long) b1->keep_override_mib);
            b1->set_keep_override(-1);
        }
        if (!reserved) {
            b1_kv_scratch_enabled = false; b1_lend_scratch = false;
            LLAMA_LOG_WARN("%s: [B1] legacy layer reservation failed before applying prompt state\n", __func__);
            b1_end(true);
            const int result = normal();
            // A short continuation can be smaller than the ordinary 2048-row
            // retry floor. Split it before state apply, down to 512 rows only.
            if (result == 0 && adaptive_passes && short_tail &&
                    llama_b1::smaller_tail_ubatch(*std::max_element(sizes.begin(), sizes.end())) > 0) {
                return 3;
            }
            if (result == 0 && adaptive_passes && llama_b1::smaller_ubatch(*std::max_element(sizes.begin(), sizes.end())) > 0) {
                return 2;
            }
            return result;
        }
        pp_clock.mark("legacy_reserve");
        b1->start_streaming();
        pp_clock.mark("start_streaming");
    }

    // apply every ubatch now, saving each memory view
    auto * sj = llama_sj_kvarn_cache(memory.get());
    if (sj && !sj->is_sj_kvarn()) {
        sj = nullptr;
    }
    if (sj) {
        sj->b1_sj_begin(seq);
    }
    pp_clock.mark("sj_begin");
    size_t n_applied = 0;
    do {
        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: [B1] failed to apply memory context of ubatch %zu\n", __func__, n_applied);
            b1_end(true);
            if (sj) {
                sj->b1_sj_rewind();
            }
            if (!memory->seq_rm(seq, balloc->seq_pos_min(seq), -1)) {
                memory->seq_rm(seq, -1, -1);
            }
            return -3;
        }
        mctx->b1_save();
        ++n_applied;
    } while (mctx->next());

    if (n_applied != sizes.size() || !mctx->b1_seek(0)) {
        LLAMA_LOG_ERROR("%s: [B1] the memory context did not keep its ubatch views\n", __func__);
        b1_end(true);
        if (sj) {
            sj->b1_sj_rewind();
        }
        if (!memory->seq_rm(seq, balloc->seq_pos_min(seq), -1)) {
            memory->seq_rm(seq, -1, -1);
        }
        return -3;
    }

    pp_clock.mark("apply_views");
    b1_compute_submit_us = 0;
    b1_cache_begin();
    b1_cache_collect = b1_cache_warm_enabled && b1_cache_collect_wanted();
    pp_clock.mark("cache_begin");

    LLAMA_LOG_WARN("%s: [B1] layer-major prefill of %u tokens: %zu ubatches, %zu groups of %zu, %s\n", __func__,
            n_tokens_all, sizes.size(), b1->n_groups(), b1->group_ub(), others ? "other sequences present" : "alone");
    if (!pp_setup_on()) {
        b1_memory_trim("B1 prepared");
    }
    pp_clock.print(__func__);
    return 1;
}

// [PREFILLFAST] LLAMA_B1_CACHE_COLLECT=0: do not read back the prompt's expert routing during the
// layer-major prefill. Collecting installs a per-node host callback for the whole prompt pass: every
// ffn_moe_topk node splits the layer graph, waits for a read-back, and turns off CUDA graphs (~2.2 s
// at 100K). With GGML_MOE_CACHE_PROFILE_GLOBAL=1 the post-prompt warm ranks experts by the saved
// profile and ignores these counts, so the warm is the same. The split also stops the CUDA backend
// fusing the routing ops across it, so collect-off runs the fused routing math that every other
// decode uses; tokens then differ by rounding only (identical with GGML_CUDA_DISABLE_FUSION=1 in
// both arms). Default (owner ruling 2026-10-21): no read-back when GGML_MOE_CACHE_PROFILE_GLOBAL=1, because the warm
// then ignores the counts; without the global profile the warm still needs them, so collection stays on.
// LLAMA_B1_CACHE_COLLECT=1 / =0 forces either way.
bool llama_context::b1_cache_collect_wanted() {
    static const bool wanted = [] {
        const char * e = getenv("LLAMA_B1_CACHE_COLLECT");
        if (e && e[0]) {
            return strcmp(e, "0") != 0;
        }
        const char * g = getenv("GGML_MOE_CACHE_PROFILE_GLOBAL");
        return !(g && strcmp(g, "1") == 0);
    }();
    return wanted;
}

void llama_context::b1_cache_begin() {
    b1_cache_warm_enabled = b1_ctx_env("LLAMA_B1_CACHE_WARM", 0) != 0 ||
        b1_ctx_env("LLAMA_MOE_CACHE_RELEASE_PROMPT", 0) != 0;
    const size_t n_layers = model.hparams.n_layer();
    const size_t n_experts = model.hparams.n_expert;
    if (b1_cache_warm_enabled && b1_cache_counts.empty()) {
        b1_cache_readbacks = 0;
        if (n_experts == 0 || n_experts > 4096 || n_layers > (1u << 20) / n_experts) {
            b1_cache_warm_enabled = false;
        } else {
            try {
                b1_cache_counts.assign(n_layers, std::vector<uint64_t>(n_experts, 0));
            } catch (...) {
                b1_cache_warm_enabled = false;
            }
        }
    }
}

bool llama_context::b1_cache_eval(ggml_tensor * tensor, bool ask, void * user_data) {
    auto & ctx = *static_cast<llama_context *>(user_data);
    int layer = -1;
    int parsed = 0;
    int source_layer = -1;
    int target_layer = -1;
    const bool host_prefetch = ctx.cparams.moe_prefetch != 0 && !llama_moe_prefetch_async_enabled();
    const bool predicted = host_prefetch &&
        sscanf(tensor->name, "moe_prefetch-%d-%d%n", &source_layer, &target_layer, &parsed) == 2 &&
        parsed > 0 && tensor->name[parsed] == '\0' && source_layer >= 0 && target_layer > source_layer &&
        target_layer - source_layer <= 3 && (size_t) target_layer < ctx.model.layers.size() &&
        tensor->type == GGML_TYPE_I32 && tensor->ne[0] > 0 && tensor->ne[0] <= 64 &&
        tensor->ne[1] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1 && ggml_is_contiguous(tensor);
    parsed = 0;
    int observed_layer = -1;
    const bool entry = host_prefetch &&
        sscanf(tensor->name, "moe_prefetch_layer_start-%d%n", &observed_layer, &parsed) == 1 &&
        parsed > 0 && tensor->name[parsed] == '\0' && tensor->ne[1] > 0 && tensor->ne[1] <= 8;
    parsed = 0;
    const size_t max_bytes = 64u << 20;
    const bool valid_shape = tensor->ne[0] > 0 && tensor->ne[1] > 0 &&
        (uint64_t) tensor->ne[0] <= max_bytes / sizeof(int32_t) &&
        tensor->nb[1] >= (size_t) tensor->ne[0] * sizeof(int32_t) && tensor->nb[1] <= max_bytes &&
        (uint64_t) tensor->ne[1] <= max_bytes / tensor->nb[1];
    const bool routed = valid_shape && sscanf(tensor->name, "ffn_moe_topk-%d%n", &layer, &parsed) == 1 &&
        parsed > 0 && tensor->name[parsed] == '\0' && layer >= 0 && (size_t) layer < ctx.model.layers.size() &&
        tensor->type == GGML_TYPE_I32 && tensor->nb[0] == sizeof(int32_t) && tensor->ne[2] == 1 && tensor->ne[3] == 1 &&
        ggml_nbytes(tensor) <= (64u << 20);
    if (ask) {
        const bool user_need = ctx.cparams.cb_eval && ctx.cparams.cb_eval(tensor, true, ctx.cparams.cb_eval_user_data);
        if (user_need) {
            ctx.b1_cache_user_node = tensor;
        }
        return (routed && (ctx.b1_cache_collect || (host_prefetch && tensor->ne[1] <= 8))) || predicted || entry || user_need;
    }
    if (host_prefetch) {
        const auto api = ggml_moe_cache_active();
        if (entry && api.prefetch_observe) {
            api.prefetch_observe(nullptr, observed_layer, nullptr, 0);
        }
        if ((predicted || (routed && tensor->ne[1] <= 8)) && tensor->ne[0] <= 64) {
            int32_t ids[512];
            const size_t row_bytes = tensor->ne[0] * sizeof(int32_t);
            ggml_backend_tensor_get_2d(tensor, ids, 0, row_bytes, tensor->ne[1], tensor->nb[1], row_bytes);
            if (predicted && api.prefetch && tensor->buffer && !ggml_backend_buffer_is_host(tensor->buffer)) {
                const auto & future = ctx.model.layers[target_layer];
                ggml_moe_cache_tensor_desc descs[3] = {};
                ggml_tensor * weights[] = {future.ffn_gate_up_exps, future.ffn_up_exps, future.ffn_gate_exps, future.ffn_down_exps};
                int count = 0;
                for (auto * w : weights) {
                    if (!w || !w->buffer || !ggml_backend_buffer_is_host(w->buffer)) {
                        continue;
                    }
                    if (count < 3) {
                        descs[count++] = {w->name, w->data, w->nb[2], w->ne[0], w->ne[1], w->ne[2], (int32_t) w->type};
                    }
                }
                api.prefetch(nullptr, descs, count, ids, (int) tensor->ne[0], source_layer, target_layer, ctx.cparams.moe_prefetch < 0);
            } else if (routed && api.prefetch_observe) {
                api.prefetch_observe(nullptr, layer, ids, (int) (tensor->ne[0] * tensor->ne[1]));
            }
        }
    }
    if (routed && ctx.b1_cache_collect && (size_t) layer < ctx.b1_cache_counts.size()) {
        try {
            // argsort_top_k is normally a ten-row view of the full expert
            // sort. Its token stride still covers every expert. Read only
            // the selected rows, rather than the unused gaps between tokens.
            // valid_shape bounds the source span; keep the compact allocation
            // and its multiplication independently bounded as well.
            const size_t row_bytes = (size_t) tensor->ne[0] * sizeof(int32_t);
            const size_t n_tokens = (size_t) tensor->ne[1];
            GGML_ASSERT(row_bytes > 0 && row_bytes <= max_bytes);
            GGML_ASSERT(n_tokens <= max_bytes / row_bytes);
            std::vector<int32_t> ids((row_bytes / sizeof(int32_t)) * n_tokens);
            ggml_backend_tensor_get_2d(tensor, ids.data(), 0, row_bytes,
                    n_tokens, tensor->nb[1], row_bytes);
            auto & counts = ctx.b1_cache_counts[layer];
            for (int64_t token = 0; token < tensor->ne[1]; ++token) {
                for (int64_t rank = 0; rank < tensor->ne[0]; ++rank) {
                    const int32_t expert = ids[(size_t) token * (size_t) tensor->ne[0] + (size_t) rank];
                    if (expert >= 0 && (size_t) expert < counts.size() && counts[expert] < UINT64_MAX) {
                        ++counts[expert];
                    }
                }
            }
            ++ctx.b1_cache_readbacks;
        } catch (...) {
            ctx.b1_cache_warm_enabled = false;
            ctx.b1_cache_counts.clear();
            ctx.b1_cache_readbacks = 0;
            LLAMA_LOG_WARN("%s: prompt cache warm disabled after routing capture allocation failure\n", __func__);
        }
    }
    if (ctx.b1_cache_user_node == tensor) {
        ctx.b1_cache_user_node = nullptr;
        return ctx.cparams.cb_eval(tensor, false, ctx.cparams.cb_eval_user_data);
    }
    return true;
}

// Explicit GENERATION is the application handoff after all peer contexts have been allocated.
// A target constructor/reserve must never spend the draft model's still-free card memory.
void llama_context::b1_cache_profile_load() {
    if (sched_cache_mode == 0 || moe_cache != nullptr) {
        b1_cache_profile_attempted = true;
        return;
    }
    const char * profile = getenv("GGML_MOE_CACHE_PROFILE_LOAD");
    if (b1_cache_profile_attempted || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT ||
            model.no_alloc() || !profile || !profile[0]) {
        return;
    }
    b1_cache_profile_attempted = true;
    synchronize();
    try {
        std::vector<ggml_moe_cache_tensor_desc> tensors;
        for (const auto & entry : model.tensors_by_name) {
            int layer = -1;
            int parsed = 0;
            ggml_tensor * tensor = entry.second;
            if (sscanf(entry.first.c_str(), "blk.%d.%n", &layer, &parsed) != 1 || parsed <= 0 ||
                    entry.first.find("_exps") == std::string::npos || layer < 0 || (uint32_t) layer >= model.hparams.n_layer() ||
                    !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer) || !tensor->data ||
                    (moe_cache && moe_cache->owns(tensor)) ||
                    tensor->ne[2] != model.hparams.n_expert || tensor->ne[3] != 1 || (!ggml_is_contiguous_2(tensor) || tensor->nb[1] != ggml_row_size(tensor->type, tensor->ne[0])) ||
                    !ggml_moe_cache_wtype_supported(tensor->type)) {
                continue;
            }
            tensors.push_back({tensor->name, tensor->data, tensor->nb[2], tensor->ne[0], tensor->ne[1], tensor->ne[2], (int32_t) tensor->type});
        }
        const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
        if (shared_experts && strcmp(shared_experts, "1") == 0 && compute_peer &&
                compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            for (const auto & entry : compute_peer->model.tensors_by_name) {
                ggml_tensor * tensor = entry.second;
                if (!tensor || entry.first.find("_exps") == std::string::npos ||
                        !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer) || !tensor->data ||
                        (moe_cache && moe_cache->owns(tensor)) ||
                        (compute_peer->moe_cache && compute_peer->moe_cache->owns(tensor)) ||
                        tensor->ne[2] != compute_peer->model.hparams.n_expert || tensor->ne[3] != 1 ||
                        !ggml_is_contiguous_2(tensor) || tensor->nb[1] != ggml_row_size(tensor->type, tensor->ne[0]) ||
                        !ggml_moe_cache_wtype_supported(tensor->type)) {
                    continue;
                }
                const auto duplicate = std::find_if(tensors.begin(), tensors.end(), [&](const ggml_moe_cache_tensor_desc & d) {
                    return d.data == tensor->data;
                });
                if (duplicate == tensors.end()) {
                    tensors.push_back({tensor->name, tensor->data, tensor->nb[2], tensor->ne[0], tensor->ne[1], tensor->ne[2], (int32_t) tensor->type});
                }
            }
        }
        if (tensors.empty()) {
            return;
        }
        for (ggml_backend_t backend : backend_ptrs) {
            if (backend == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
            auto * device = ggml_backend_get_device(backend);
            if (device && ggml_backend_dev_type(device) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                model.moe_resident_init(device, tensors.data(), (int) tensors.size());
                break;
            }
        }
        const char * device = getenv("GGML_MOE_CACHE_DEVICE");
        const bool want_device = device && strcmp(device, "1") == 0;
        b1_cache_device_pending.store(want_device, std::memory_order_release);
        if (want_device) {
            b1_cache_device_active.store(false, std::memory_order_release);
        }
        ggml_backend_sched_moe_cache_warm(sched.get(), tensors.data(), nullptr, (int) tensors.size());
    } catch (const std::bad_alloc &) {
        LLAMA_LOG_WARN("%s: profile warm skipped after host allocation failure\n", __func__);
    }
}

bool llama_context::b1_cache_warm_prepare(b1_warm_job & job) {
    if (sched_cache_mode == 0 || moe_cache != nullptr) {
        b1_cache_counts.clear();
        b1_cache_readbacks = 0;
        b1_cache_needs_refresh = false;
        return false;
    }
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || (!b1_cache_needs_refresh && b1_cache_counts.empty())) {
        return false;
    }
    b1_cache_begin();
    if (b1_cache_counts.empty()) {
        return false;
    }
    for (const auto & entry : model.tensors_by_name) {
        int layer = -1;
        int parsed = 0;
        ggml_tensor * tensor = entry.second;
        if (sscanf(entry.first.c_str(), "blk.%d.%n", &layer, &parsed) != 1 || parsed <= 0 ||
            entry.first.find("_exps") == std::string::npos || layer < 0 || (size_t) layer >= b1_cache_counts.size() ||
            !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer) || !tensor->data ||
            (moe_cache && moe_cache->owns(tensor)) ||
            tensor->ne[2] != (int64_t) b1_cache_counts[layer].size() || tensor->ne[3] != 1 ||
            (!ggml_is_contiguous_2(tensor) || tensor->nb[1] != ggml_row_size(tensor->type, tensor->ne[0])) || !ggml_moe_cache_wtype_supported(tensor->type)) {
            continue;
        }
        job.tensors.push_back({tensor->name, tensor->data, tensor->nb[2], tensor->ne[0], tensor->ne[1], tensor->ne[2], (int32_t) tensor->type});
        job.tensor_layers.push_back(layer);
    }
    bool has_peer_host = false;
    const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
    if (shared_experts && strcmp(shared_experts, "1") == 0 && compute_peer &&
            compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        for (const auto & entry : compute_peer->model.tensors_by_name) {
            ggml_tensor * tensor = entry.second;
            if (tensor && entry.first.find("_exps") != std::string::npos &&
                    tensor->buffer && ggml_backend_buffer_is_host(tensor->buffer) && tensor->data &&
                    !(moe_cache && moe_cache->owns(tensor)) &&
                    !(compute_peer->moe_cache && compute_peer->moe_cache->owns(tensor)) &&
                    tensor->ne[2] == compute_peer->model.hparams.n_expert && tensor->ne[3] == 1 &&
                    ggml_is_contiguous_2(tensor) && tensor->nb[1] == ggml_row_size(tensor->type, tensor->ne[0]) &&
                    ggml_moe_cache_wtype_supported(tensor->type)) {
                has_peer_host = true;
                break;
            }
        }
    }
    if (job.tensors.empty() && !has_peer_host && !b1_cache_device_pending && !b1_cache_device_active) {
        b1_cache_counts.clear();
        b1_cache_readbacks = 0;
        b1_cache_needs_refresh = false;
        return false;
    }
    // Restore resets the scheduler even when it returns no bytes. Its
    // rewritten cross-backend source tensors live in that reset arena,
    // so reuse requires a fresh model graph on both legacy and device paths.
    synchronize();
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;
    const size_t returned = ggml_backend_sched_moe_cache_restore(sched.get());
    LLAMA_LOG_INFO("%s: returned %.2f MiB to runtime expert cache\n", __func__, returned / 1048576.0);
    // Defer table publication until the prompt outputs have been consumed
    // and the next generation decode has resized its output buffer.
    const char * device = getenv("GGML_MOE_CACHE_DEVICE");
    const bool want_device = device && strcmp(device, "1") == 0;
    b1_cache_device_pending.store(want_device, std::memory_order_release);
    if (want_device) {
        b1_cache_device_active.store(false, std::memory_order_release);
    }
    job.readbacks = b1_cache_readbacks;
    job.counts_storage = std::move(b1_cache_counts);
    b1_cache_counts.clear();
    b1_cache_readbacks = 0;
    b1_cache_needs_refresh = false;
    job.counts.reserve(job.tensor_layers.size());
    for (int layer : job.tensor_layers) {
        job.counts.push_back(job.counts_storage[layer].data());
    }
    return true;
}

void llama_context::b1_cache_warm() {
    b1_warm_job job;
    try {
        if (!b1_cache_warm_prepare(job)) {
            return;
        }
        const int queued = ggml_backend_sched_moe_cache_warm(sched.get(), job.tensors.data(), job.counts.data(), (int) job.tensors.size());
        LLAMA_LOG_INFO("%s: [B1] cache warm: %zu tensors, %llu synchronized routing readbacks, %d fills queued\n", __func__,
                       job.tensors.size(), (unsigned long long) job.readbacks, queued);
    } catch (...) {
        LLAMA_LOG_WARN("%s: prompt cache warm skipped after allocation failure\n", __func__);
        b1_cache_counts.clear();
        b1_cache_readbacks = 0;
        b1_cache_needs_refresh = false;
    }
}

// This generation-sized decode has already consumed the prompt outputs and
// resized its output arena. Pin exact cold weights only now, before its graph.
void llama_context::b1_cache_device_prepare() {
    if (sched_cache_mode == 0 || moe_cache != nullptr) {
        b1_cache_device_pending = false;
        return;
    }
    if (!b1_cache_device_pending || cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT) {
        return;
    }
    b1_cache_device_pending = false;
    const char * enabled = getenv("GGML_MOE_CACHE_DEVICE");
    if (!enabled || strcmp(enabled, "1") != 0) {
        return;
    }
    try {
        std::vector<ggml_moe_cache_tensor_desc> prepare_tensors;
        for (const auto & entry : model.tensors_by_name) {
            int layer = -1;
            int parsed = 0;
            ggml_tensor * tensor = entry.second;
            if (sscanf(entry.first.c_str(), "blk.%d.%n", &layer, &parsed) != 1 || parsed <= 0 ||
                    entry.first.find("_exps") == std::string::npos || layer < 0 || (uint32_t)layer >= model.hparams.n_layer() ||
                    !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer) || !tensor->data ||
                    (moe_cache && moe_cache->owns(tensor)) ||
                    tensor->ne[2] != model.hparams.n_expert || tensor->ne[3] != 1 || (!ggml_is_contiguous_2(tensor) || tensor->nb[1] != ggml_row_size(tensor->type, tensor->ne[0])) ||
                    !ggml_moe_cache_wtype_supported(tensor->type)) {
                continue;
            }
            prepare_tensors.push_back({tensor->name, tensor->data, tensor->nb[2], tensor->ne[0], tensor->ne[1], tensor->ne[2], (int32_t)tensor->type});
        }
        const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
        if (shared_experts && strcmp(shared_experts, "1") == 0 && compute_peer &&
                compute_peer->cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
            for (const auto & entry : compute_peer->model.tensors_by_name) {
                ggml_tensor * tensor = entry.second;
                if (!tensor || entry.first.find("_exps") == std::string::npos ||
                        !tensor->buffer || !ggml_backend_buffer_is_host(tensor->buffer) || !tensor->data ||
                        (moe_cache && moe_cache->owns(tensor)) ||
                        (compute_peer->moe_cache && compute_peer->moe_cache->owns(tensor)) ||
                        tensor->ne[2] != compute_peer->model.hparams.n_expert || tensor->ne[3] != 1 ||
                        !ggml_is_contiguous_2(tensor) || tensor->nb[1] != ggml_row_size(tensor->type, tensor->ne[0]) ||
                        !ggml_moe_cache_wtype_supported(tensor->type)) {
                    continue;
                }
                const auto duplicate = std::find_if(prepare_tensors.begin(), prepare_tensors.end(), [&](const ggml_moe_cache_tensor_desc & d) {
                    return d.data == tensor->data;
                });
                if (duplicate == prepare_tensors.end()) {
                    prepare_tensors.push_back({tensor->name, tensor->data, tensor->nb[2], tensor->ne[0], tensor->ne[1], tensor->ne[2], (int32_t)tensor->type});
                }
            }
        }
        if (prepare_tensors.empty()) {
            return;
        }
        // Both captured CUDA graphs and cached model graphs can retain old
        // cache addresses. Refuse activation unless all can be invalidated.
        if (!b1_cache_graph_reset()) {
            LLAMA_LOG_WARN("%s: device prepare skipped: graph reset unavailable\n", __func__);
            return;
        }
        ggml_backend_sched_reset(sched.get());
        std::vector<ggml_moe_cache_tensor_desc> & tensors = prepare_tensors;
        const int64_t started = ggml_time_us();
        const int ready = ggml_backend_sched_moe_cache_device_prepare(sched.get(), tensors.data(), (int)tensors.size());
        LLAMA_LOG_INFO("%s: deferred device expert prepare: tensors=%zu ready=%d elapsed_ms=%.3f phase=post-output-reserve-pregraph\n",
                __func__, tensors.size(), ready, (ggml_time_us() - started) / 1000.0);
        b1_cache_device_active = ready > 0;
        if (ready > 0) {
            LLAMA_LOG_INFO("%s: device expert dispatch activated; response graphs invalidated\n", __func__);
        }
    } catch (const std::bad_alloc &) {
        LLAMA_LOG_WARN("%s: deferred device prepare skipped after host allocation failure\n", __func__);
    }
}

int64_t llama_context::b1_final_rows(int64_t n_out, int64_t n_tok) const {
    // fork (Q4ARCH-G4): skipped in-graph MTP prompt ubatches crop the final layer to the 1 carry row
    if (mtp_ingraph.active && mtp_ingraph.cur_mode == llm_mtp_ingraph_params::MODE_SKIP && mtp_ingraph.cur_crop_carry_only) {
        return std::max<int64_t>(n_out, 1);
    }
    // the graph crops the last layer to the output rows before its FFN unless the nextn hidden state needs every row
    return !cparams.embeddings_nextn || cparams.embeddings_nextn_masked ? n_out : n_tok;
}

void llama_context::b1_end(bool failed) {
    b1->end(failed);
    b1_cache_resume();
}

bool llama_context::b1_cache_graph_reset() {
    const char * shared_experts = getenv("GGML_MOE_CACHE_MTP_SHARED");
    if (shared_experts && strcmp(shared_experts, "1") == 0 && compute_peer &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && !compute_peer->b1_cache_graph_reset()) {
        return false;
    }
    if (shared_experts && strcmp(shared_experts, "1") == 0 && compute_peer &&
            cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT && compute_peer->sched) {
        ggml_backend_sched_reset(compute_peer->sched.get());
        compute_peer->sched_need_reserve = true;
    }
    synchronize();
    // Cached CUDA graphs can retain pool addresses even after model graph metadata is discarded.
    for (ggml_backend_t backend : backend_ptrs) {
        auto dev = ggml_backend_get_device(backend);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        using reset_fn = bool (*)(ggml_backend_t);
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
        if (!reset || !reset(backend)) {
            return false;
        }
    }
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;
    return true;
}

void llama_context::b1_cache_resume() {
    if (!b1_mc_suspended) {
        return;
    }
    // Suspension required this hook, so it must remain available until the session is restored.
    GGML_ASSERT(b1_cache_graph_reset());
    ggml_backend_sched_moe_cache_resume(sched.get());
    b1_mc_suspended = false;
}

bool llama_context::b1_run_prefix(llama_memory_context_i * mctx, size_t ub0, ggml_status & status) {
    const int32_t l_final = b1->final_l0();
    const size_t  ub1     = b1->group_end(ub0);
    const llm_graph_type gtype = ctx_type_to_graph_type(cparams.ctx_type);
    // Opt-in host timeline: no extra device waits or changes to graph execution.
    // 2 = also print every ubatch of every layer (1 prints ubatches of layers 0-1 only).
    static const int pp_level = [] {
        const char * e = getenv("LLAMA_PP_LAYERS");
        return e ? atoi(e) : 0;
    }();
    static const bool pp_layers = pp_level != 0;

    status = GGML_STATUS_FAILED;
    for (int32_t l0 = 0; l0 < l_final; ) {
        const int64_t pp_t0 = pp_layers ? ggml_time_us() : 0;
        const int64_t pp_compute0 = b1_compute_submit_us;
        const int64_t pp_inputs0 = b1_pp_inputs_us, pp_submit0 = b1_pp_submit_us;
#if defined(__linux__)
        struct rusage pp_before = {}, pp_after = {};
        const bool pp_usage = pp_layers && getrusage(RUSAGE_SELF, &pp_before) == 0;
#endif
        const int32_t l1 = b1->range_end(l0);
        if (!b1->layer_begin(l0) || !b1_kv_scratch_bind(l0, l1)) {
            return false;
        }
        const int64_t pp_bound = pp_layers ? ggml_time_us() : 0;
        for (size_t u = ub0; u < ub1; ++u) {
            if (!mctx->b1_seek(u)) {
                LLAMA_LOG_ERROR("%s: [B1] cannot seek to ubatch %zu\n", __func__, u);
                return false;
            }
            n_outputs = 0;
            b1_cur = { true, l0, l1, b1->carry(u), b1->ffn(u), b1->ffn_enabled() ? 1 : 0 };
            // a short ubatch: the normal path computes the RAM experts of this layer on the CPU, so B1 does too
            const bool home = b1->layer_streamed(l0) && !b1->host_rows_on_gpu(mctx->get_ubatch().n_tokens);
            if (home) {
                b1->ubatch_home(l0, true);
            }
            if (b1->carry_on_host() && l0 > 0) {
                b1->carry_load(u); // [PP12] this range reads the hidden state the previous range stored
            } else if (b1->carry_on_host()) {
                b1->carry_write_begin(u); // [PP12A] layer 0 writes the slot without reading it
            }
            const int64_t t_compute0 = ggml_time_us();
            const int64_t u_inputs0 = b1_pp_inputs_us, u_submit0 = b1_pp_submit_us;
            const auto * res = process_ubatch(mctx->get_ubatch(), gtype, mctx, status);
            const int64_t compute_us = ggml_time_us() - t_compute0;
            b1_compute_submit_us += compute_us;
            b1->pass_compute(u, compute_us);
            if (pp_level >= 2 || (pp_layers && l0 < 2)) {
                LLAMA_LOG_INFO("%s: [PP] layer=%d ubatch=%zu graph_host_ms=%.3f inputs_ms=%.3f submit_ms=%.3f\n", __func__, l0, u,
                        compute_us / 1000.0, (b1_pp_inputs_us - u_inputs0) / 1000.0, (b1_pp_submit_us - u_submit0) / 1000.0);
            }
            if (home) {
                b1->ubatch_home(l0, false);
            }
            b1_cur = {};
            if (!res) {
                return false;
            }
            if (b1->carry_on_host()) {
                b1->carry_store(u);
                if (b1->carry_async_on()) {
                    // [PP12A] the slot u just freed next serves ubatch u + 2 in visiting order (this range, or
                    // wrapped into the next range, which always reads its carry); only when it maps to the same slot
                    size_t t = u + 2;
                    bool reads = l0 > 0;
                    if (t >= ub1) {
                        t = ub0 + (t - ub1);
                        reads = true;
                    }
                    if (t < ub1 && t % 2 == u % 2 && reads) {
                        b1->carry_prefetch(t);
                    }
                }
            }
            capture_ubatch(mctx->get_ubatch(), l0, l1);
        }
        if (b1->ffn_enabled()) {
            if (!b1->ffn_gather() || !mctx->b1_seek(ub0)) {
                return false;
            }
            size_t busiest = 0, pieces = 0, used_experts = 0;
            for (const auto & rows : b1->ffn_group()->expert_rows) {
                busiest = std::max(busiest, rows.size());
                pieces += (rows.size() + b1->ffn_group()->max_rows - 1) / b1->ffn_group()->max_rows;
                used_experts += !rows.empty();
            }
            LLAMA_LOG_INFO("%s: [B1] whole-prompt FFN layer %d: %zu experts, busiest %zu rows, %zu GEMM pieces\n", __func__, l0, used_experts, busiest, pieces);
            int64_t t_compute = 0;
            int64_t compute_us = 0;
            auto * ffn_group = b1->ffn_group();
            const size_t graphs = ffn_group->grouped_mmid ? ffn_group->buckets.size() :
                    (pieces + ffn_group->piece_count - 1) / ffn_group->piece_count;
            if (ffn_group->grouped_mmid) {
                LLAMA_LOG_INFO("%s: [B1] grouped routed-row GEMMs: %zu buckets, max %u rows\n", __func__, graphs, ffn_group->routed_rows);
            }
            for (size_t graph = 0; graph < graphs; ++graph) {
                ffn_group->piece_first = graph * ffn_group->piece_count;
                ffn_group->bucket_index = graph;
                b1_cur = { true, l0, l1, b1->carry(ub0), b1->ffn_group(), 2 };
                t_compute = ggml_time_us();
                auto * packed = process_ubatch(mctx->get_ubatch(), gtype, mctx, status);
                compute_us = ggml_time_us() - t_compute;
                b1_compute_submit_us += compute_us;
                b1->pass_compute(ub0, compute_us);
                b1_cur = {};
                if (!packed) {
                    return false;
                }
            }
            for (size_t u = ub0; u < ub1; ++u) {
                if (!mctx->b1_seek(u)) {
                    return false;
                }
                b1_cur = { true, l0, l1, b1->carry(u), b1->ffn(u), 3 };
                t_compute = ggml_time_us();
                auto * tail = process_ubatch(mctx->get_ubatch(), gtype, mctx, status);
                compute_us = ggml_time_us() - t_compute;
                b1_compute_submit_us += compute_us;
                b1->pass_compute(u, compute_us);
                b1_cur = {};
                if (!tail) {
                    return false;
                }
            }
        }
        b1->layer_end(l0);
        b1_memory_trim("B1 layer complete");
        if (pp_layers) {
            LLAMA_LOG_INFO("%s: [PP] layer=%d end=%d host_wall_ms=%.3f bind_ms=%.3f graph_host_ms=%.3f ple=%d\n",
                    __func__, l0, l1, (ggml_time_us() - pp_t0) / 1000.0, (pp_bound - pp_t0) / 1000.0,
                    (b1_compute_submit_us - pp_compute0) / 1000.0, (int) model.hparams.is_ple(l0));
            LLAMA_LOG_INFO("%s: [PP] layer=%d inputs_ms=%.3f submit_ms=%.3f\n", __func__, l0,
                    (b1_pp_inputs_us - pp_inputs0) / 1000.0, (b1_pp_submit_us - pp_submit0) / 1000.0);
            if (pp_phase_on()) {
                LLAMA_LOG_INFO("%s: [PP] layer=%d seal_ms=%.3f pre_ms=%.3f sched_reset_ms=%.3f build_ms=%.3f alloc_ms=%.3f\n", __func__,
                        l0, pp_phase_us[0] / 1000.0, pp_phase_us[1] / 1000.0, pp_phase_us[2] / 1000.0, pp_phase_us[3] / 1000.0,
                        pp_phase_us[4] / 1000.0);
                for (auto & us : pp_phase_us) { us = 0; }
            }
#if defined(__linux__)
            if (pp_usage && getrusage(RUSAGE_SELF, &pp_after) == 0) {
                auto ms = [](const timeval & t) { return t.tv_sec * 1000.0 + t.tv_usec / 1000.0; };
                LLAMA_LOG_INFO("%s: [PP] layer=%d process_minflt=%ld process_majflt=%ld process_user_ms=%.3f process_sys_ms=%.3f\n",
                        __func__, l0, pp_after.ru_minflt - pp_before.ru_minflt, pp_after.ru_majflt - pp_before.ru_majflt,
                        ms(pp_after.ru_utime) - ms(pp_before.ru_utime), ms(pp_after.ru_stime) - ms(pp_before.ru_stime));
            }
#endif
        }
        l0 = l1;
    }

    // The final output range can reuse the card space used by the packed expert inputs and accumulator.
    b1->ffn_release();
    if (!mctx->b1_seek(ub0) || !b1->layer_begin(l_final) || !b1_kv_scratch_bind(l_final, model.hparams.n_layer())) {
        status = GGML_STATUS_FAILED;
        return false;
    }
    status = GGML_STATUS_SUCCESS;
    return true;
}

llm_graph_params llama_context::graph_params(llm_graph_result *             res,
                                             const llama_ubatch &           ubatch,
                                             const llama_memory_context_i * mctx,
                                             llm_graph_type                 gtype) const {
    llm_graph_params p = {
        /*.model       =*/ &model,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.hadamard_rotations =*/ &model.hadamard_rotations,
        /*.hadamard_inverses  =*/ &model.hadamard_inverses,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.prec_policy =*/ &model.prec_policy,
        /*.hdmd        =*/ model.hdmd.rot.empty() ? nullptr : &model.hdmd,
        /*.layer_inp_dev =*/ (dspine_pipe_mode() == 0 || layer_inp_dev_call) ? layer_inp_dev : nullptr,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.h_nextn_dev   =*/ (cparams.embeddings_nextn_dev && h_nextn_dev != nullptr && !mtp_ingraph.active && (!h_nextn_dev_in_decode || h_nextn_dev_write_cur) && !(model.arch == LLM_ARCH_DFLASH && model.hparams.dspark_markov_rank > 0 && ubatch.token != nullptr)) ? h_nextn_dev : nullptr,
        /*.h_nextn_src   =*/ supports_state_row() ? cparams.ctx_state_src->get_h_nextn_dev() : nullptr,
        /*.samplers    =*/ sampling.samplers,
        /*.draft_vocab =*/ draft_vocab.bypass ? nullptr : draft_vocab.ids,
        /*.draft_vocab_compact =*/ draft_vocab.bypass ? nullptr : draft_vocab.compact,
        /*.draft_vocab_compact_src =*/ draft_vocab.compact_src,
        /*.draft_vocab_warned =*/ &draft_vocab.warned,
        /*.mtp_chain_samp =*/ &mtp_chain_samp,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
    p.ple_pf = ple_pf.get();
    p.pf_upload = &pf_upload;
    p.moe_stream = ink_stream && ink_stream->armed() ? ink_stream.get() : nullptr;
    p.moe_peer = moe_peer.get();
    p.backend_sampler = backend_tsplit_sampler;
    p.draft_vocab_backend = draft_vocab.ids ? draft_vocab_tsplit_backend : nullptr;
    p.mtp_tok_row = mtp_pipe.active;
    p.moe_onepath_live = ggml_moe_bank_onepath_live();
    p.gdn_state_dst = &gdn_state_dst_stats;
    p.weight_remap = draft_one_card_weights.empty() ? nullptr : &draft_one_card_weights;
    if (mtp_ingraph.active && mtp_ingraph.cur_mode != llm_mtp_ingraph_params::MODE_OFF) {
        // fork (Q4ARCH-G4): pass per-ubatch in-graph MTP mode to qwen4exp target graph
        p.mtp_ingraph.mode = mtp_ingraph.cur_mode;
        p.mtp_ingraph.carry = mtp_ingraph.carry;
        p.mtp_ingraph.mctx_dft = mtp_ingraph.cur_mctx_dft.get();
        p.mtp_ingraph.mem_dft = mtp_ingraph.ctx_dft ? mtp_ingraph.ctx_dft->get_memory() : nullptr;
        p.mtp_ingraph.crop_to_carry_only = mtp_ingraph.cur_crop_carry_only;
    }
    if (b1_cur.active) {
        p.b1_il0   = b1_cur.il0;
        p.b1_il1   = b1_cur.il1;
        p.b1_carry = b1_cur.carry;
        p.b1_ffn = b1_cur.ffn;
        p.b1_ffn_phase = b1_cur.ffn_phase;
    }
    return p;
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);
    lctx->pp_plan_gen++; // fork PPLAN: any re-plan replaces a prompt plan

    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    // [INKB1] the one-visit graphs change shape at every visit: counted in the prompt line, not logged one by one
    if (lctx->ink_b1.active) {
        lctx->ink_b1.reallocs++;
        return;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

bool llama_context::prompt_plan(const llama_ubatch & ubatch, const llama_memory_context_i * mctx, llm_graph_result * res,
        const llm_graph_params & gparams) {
    // Opt-in (LLAMA_PROMPT_PLAN=1): the first gate (3090 Ti, NQ 24ink) failed. The deeper plan made the compute buffer
    // look larger to the dynamic ubatch ladder, which cut the prompt rows 1024 -> 512 (-23% prefill at 32K/100K), and the
    // real graph's topology differs from the sizing graph at some n_kv (two misses). Kept for a ladder-aware redo.
    // Only for contexts whose caller sends llama_set_next_prompt_rows() (the server), prompt-sized ubatches, and cards
    // without the expert cache / streamer (their prompt scratch is sized by the lend).
    static const bool on = [] { const char * e = getenv("LLAMA_PROMPT_PLAN"); return e && e[0] && atoi(e) != 0; }();
    if (!on || pp_plan_off || !pp_hinted || mctx == nullptr || ubatch.n_tokens < 256 || mtp_ingraph.active ||
            cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || cparams.pipeline_parallel || b1_cur.active || moe_cache ||
            (ink_stream && ink_stream->armed()) || kv_stream_phase_arena.configured || cparams.kv_stream_arena_mib != 0) {
        return false;
    }
    // the attention KV contexts of this ubatch
    llama_kv_cache_context * kb = nullptr;
    llama_kv_cache_context * ks = nullptr;
    const llama_kv_cache_iswa_context * iswa = nullptr;
    if (const auto * hi = dynamic_cast<const llama_memory_hybrid_iswa_context *>(mctx)) {
        iswa = hi->get_attn();
    } else if (const auto * hy = dynamic_cast<const llama_memory_hybrid_context *>(mctx)) {
        kb = const_cast<llama_kv_cache_context *>(hy->get_attn());
    } else if (const auto * is = dynamic_cast<const llama_kv_cache_iswa_context *>(mctx)) {
        iswa = is;
    } else if (const auto * kc = dynamic_cast<const llama_kv_cache_context *>(mctx)) {
        kb = const_cast<llama_kv_cache_context *>(kc);
    }
    if (iswa) {
        kb = const_cast<llama_kv_cache_context *>(iswa->get_base());
        ks = const_cast<llama_kv_cache_context *>(iswa->get_swa());
    }
    if (!kb) {
        return false;
    }
    const uint32_t extra = call_prompt_rows > 0 ? (uint32_t) call_prompt_rows : 0u;
    const uint32_t cb = kb->get_n_kv();
    const uint32_t cs = ks ? ks->get_n_kv() : 0;
    const uint32_t tb = std::max(cb, kb->n_kv_ahead(extra));
    const uint32_t ts = ks ? std::max(cs, ks->n_kv_ahead(extra)) : 0;
    if (tb == cb && ts == cs) {
        return false; // the deepest graph of this prompt: the usual plan is exact
    }
    if (pp_plan_at == pp_plan_gen && cb <= pp_plan_base && cs <= pp_plan_swa && ubatch.n_tokens <= pp_plan_rows) {
        return false; // the plan made earlier in this prompt still covers this graph
    }
    const int64_t t0 = ggml_time_us();
    // the same ubatch, built at the depth the prompt reaches; only its tensor sizes are used
    const uint32_t ob = kb->set_n_kv_plan(tb);
    const uint32_t os = ks ? ks->set_n_kv_plan(ts) : 0;
    // sizing-only graph, never executed: built from the same params as before LLAMA_GDN_STATE_DST (is_reserve untouched);
    // only the per-context engage stats pointer is dropped, so this build neither logs nor counts as an engaged build
    llm_graph_params gparams_plan = gparams;
    gparams_plan.gdn_state_dst = nullptr;
    ggml_cgraph * gs = model.build_graph(gparams_plan);
    if (gs && (mtp_hidden_source || mtp_feedback.active)) {
        mtp_prefill_place(*res); // the same backend placement as the real graph, so the split matches
    }
    bool ok = gs != nullptr && ggml_backend_sched_reserve(sched.get(), gs);
    kb->set_n_kv_plan(ob);
    if (ks) {
        ks->set_n_kv_plan(os);
    }
    res->reset();
    ggml_backend_sched_reset(sched.get());
    pp_plan_gen++;
    if (!ok) {
        pp_plan_off = true;
        pp_plan_at  = UINT64_MAX;
        LLAMA_LOG_WARN("%s: [PPLAN] sizing the prompt buffers for n_kv %u (swa %u) failed; per-ubatch planning from here\n",
                __func__, tb, ts);
        return false;
    }
    pp_plan_at   = pp_plan_gen;
    pp_plan_base = tb;
    pp_plan_swa  = ts;
    pp_plan_rows = ubatch.n_tokens;
    if (++pp_plan_count <= 4) {
        LLAMA_LOG_INFO("%s: [PPLAN] prompt buffers planned for n_kv %u (swa %u, now %u / %u) at %u rows in %.1f ms\n",
                __func__, tb, ts, cb, cs, ubatch.n_tokens, (ggml_time_us() - t0)/1000.0);
    }
    return true;
}

ggml_status llama_context::graph_compute(ggml_cgraph * gf, bool batched, bool cpu_lite) {
    // HOSTOVL: a CPU part of a few light rows gains nothing from a thread team and its end barrier can stall for a
    // scheduler slice (llama-host-pipe.h)
    int               n_threads = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp        = batched ? threadpool_batch : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg               = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(
            reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    // (cpu_lite: the CPU backend alone runs on one thread; other host backends such as BLAS keep the team)
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        set_n_threads_fn.second(set_n_threads_fn.first, cpu_lite && set_n_threads_fn.first == backend_cpu ? 1 : n_threads);
    }

    copy_experts.reset();
    if (moe_cache) {
        moe_cache->og_prepare(); // fork (ONEGRAPH): no-op unless LLAMA_MOE_ONEGRAPH=1
    }
    ggml_h2d_budget_round(); // HOSTKV08-INK: no-op unless GGML_H2D_BUDGET_MIB is set

    LLAMA_HOSTPROF_SCOPE(model.arch == LLM_ARCH_DFLASH ? "dft.compute_submit" : "tgt.compute_submit");
    auto * bookkeep_perf = llama_bookkeep_context_bucket(cparams.ctx_type);
    const auto bookkeep_snapshot = [&]() -> std::array<uint64_t, 10> {
        const auto p = ggml_backend_sched_get_bookkeep_perf(sched.get());
        return { p.session_host_us, p.transition_host_us, p.input_copy_host_us,
                 p.user_input_sync_host_us, p.cpu_compute_host_us, p.gpu_compute_host_us,
                 p.other_compute_host_us, p.cpu_split_calls, p.gpu_split_calls, p.other_split_calls };
    };
    const auto bookkeep_before = bookkeep_perf ? bookkeep_snapshot() : std::array<uint64_t, 10>{};
    sched_sync_pending = true;
    ev_peer_compute_recorded = false;
    ev_peer_h_nextn_only = false;
    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (bookkeep_perf) {
        const auto after = bookkeep_snapshot();
        for (size_t i = 0; i < after.size(); ++i) {
            bookkeep_perf->backend_submit[i].fetch_add(after[i] - bookkeep_before[i], std::memory_order_relaxed);
        }
    }
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }
    if (cpu_lite) {
        // the CPU splits ran inline above; later direct CPU graphs (e.g. SJ-KVaRN maintenance) keep the real count
        for (const auto & set_n_threads_fn : set_n_threads_fns) {
            if (set_n_threads_fn.first == backend_cpu) {
                set_n_threads_fn.second(set_n_threads_fn.first, n_threads);
            }
        }
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_copy_mtp_inputs(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // [PPIMPL] LLAMA_KQ_MASK_DEVICE (and LLAMA_NK_DEV_MASK): a deferred sequence-prefix mask is filled on the card from
    // its row counts, in stream order (no host wait, no mask copy). Otherwise its host buffer is filled now and the normal copy follows.
    const bool nk_dev_mask = llama_nk_dev_mask_enabled();
    if ((llama_kq_mask_device_enabled() || nk_dev_mask) && src->type == GGML_TYPE_F16) {
        if (src->view_src != nullptr) {
            // a view of a deferred mask (row chunks, per-stream nodes): the record is keyed on the whole tensor, so
            // fill its host bytes before any part of it is copied (no-op without a pending record)
            llama_kq_mask_deferred_fill_host(src->view_src);
        }
        thread_local std::vector<int32_t> n_visible;
        int64_t n_kv = 0;
        const char * tag = nullptr;
        bool has_host_ref = false;
        if (llama_kq_mask_deferred_get(src, n_visible, &n_kv, &tag, &has_host_ref)) {
            using fill_fn = bool (*)(ggml_backend_t, ggml_tensor *, const int32_t *, int64_t, int64_t);
            auto * dev  = ggml_backend_get_device(backend);
            auto * reg  = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            fill_fn fill = nullptr;
            if (reg && nk_dev_mask) {
                fill = (fill_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_nk_fill_prefix_mask");
            }
            if (!fill && reg) {
                fill = (fill_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fill_prefix_mask");
            }
            if (fill && ggml_nbytes(dst) == ggml_nbytes(src) && fill(backend, dst, n_visible.data(), (int64_t) n_visible.size(), n_kv)) {
                if (nk_dev_mask && has_host_ref && llama_nk_dev_mask_check_enabled()) {
                    ggml_backend_synchronize(backend);
                    const size_t nbytes = ggml_nbytes(dst);
                    const int64_t n_rows = (int64_t) n_visible.size();
                    thread_local std::vector<uint16_t> dev_buf;
                    dev_buf.resize(nbytes / sizeof(uint16_t));
                    ggml_backend_tensor_get(dst, dev_buf.data(), 0, nbytes);
                    const uint16_t * cpu_buf = (const uint16_t *) src->data;
                    static std::atomic<int64_t> g_ok{0}, g_fail{0}, g_ok_nc{0}, g_ok_sj{0}, g_ok_c{0};
                    const char * tname = tag ? tag : "?";
                    if (std::memcmp(dev_buf.data(), cpu_buf, nbytes) == 0) {
                        const int64_t ok_n = g_ok.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (std::strcmp(tname, "kq_noncausal") == 0) {
                            g_ok_nc.fetch_add(1, std::memory_order_relaxed);
                        } else if (std::strcmp(tname, "sj_far") == 0) {
                            g_ok_sj.fetch_add(1, std::memory_order_relaxed);
                        } else {
                            g_ok_c.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (ok_n == 1 || (ok_n % 256) == 0) {
                            LLAMA_LOG_WARN("[NK_DEV_MASK_CHECK] OK #%lld tag=%s n_rows=%lld n_kv=%lld nv0=%d nv_last=%d (nc=%lld sj=%lld c=%lld fail=%lld)\n",
                                    (long long) ok_n, tname, (long long) n_rows, (long long) n_kv,
                                    n_rows > 0 ? n_visible[0] : 0, n_rows > 0 ? n_visible[(size_t) (n_rows - 1)] : 0,
                                    (long long) g_ok_nc.load(std::memory_order_relaxed),
                                    (long long) g_ok_sj.load(std::memory_order_relaxed),
                                    (long long) g_ok_c.load(std::memory_order_relaxed),
                                    (long long) g_fail.load(std::memory_order_relaxed));
                        }
                    } else {
                        const int64_t fail_n = g_fail.fetch_add(1, std::memory_order_relaxed) + 1;
                        int64_t bad_r = -1, bad_c = -1;
                        uint16_t dev_v = 0, cpu_v = 0;
                        for (int64_t r = 0; r < n_rows && bad_r < 0; ++r) {
                            for (int64_t c = 0; c < n_kv; ++c) {
                                const size_t idx = (size_t) (r * n_kv + c);
                                if (dev_buf[idx] != cpu_buf[idx]) {
                                    bad_r = r;
                                    bad_c = c;
                                    dev_v = dev_buf[idx];
                                    cpu_v = cpu_buf[idx];
                                    break;
                                }
                            }
                        }
                        LLAMA_LOG_ERROR("[NK_DEV_MASK_CHECK] MISMATCH #%lld tag=%s n_rows=%lld n_kv=%lld row=%lld col=%lld dev=0x%04x cpu=0x%04x (ok=%lld)\n",
                                (long long) fail_n, tname, (long long) n_rows, (long long) n_kv,
                                (long long) bad_r, (long long) bad_c, (unsigned) dev_v, (unsigned) cpu_v,
                                (long long) g_ok.load(std::memory_order_relaxed));
                    }
                }
                return true;
            }
            llama_kq_mask_deferred_fill_host(src);
            return false;
        }
    }

    // fork: Retain each MTP input snapshot until the logical catch-up batch completes.
    if (((lctx->mtp_prefill_async && lctx->mtp_hidden_source) || lctx->mtp_scratch_active) &&
            ggml_backend_buffer_is_host(src->buffer) && ggml_is_contiguous(src) &&
            ggml_backend_get_device(backend) == (lctx->mtp_scratch_active ? lctx->model.dev_output() :
                ggml_backend_get_device(lctx->mtp_hidden_source->mtp_hidden.backend))) {
        auto & uploads = lctx->mtp_input_uploads;
        const size_t index = lctx->mtp_input_upload_next++;
        if (index == uploads.size()) {
            uploads.emplace_back();
        }
        const size_t size = ggml_nbytes(src);
        if (!uploads[index] || ggml_backend_buffer_get_size(uploads[index].get()) < size) {
            auto * buft = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend));
            uploads[index].reset(ggml_backend_buft_alloc_buffer(buft ? buft : ggml_backend_cpu_buffer_type(), size));
            if (!uploads[index]) {
                throw std::runtime_error("failed to allocate MTP input snapshot");
            }
        }
        void * data = ggml_backend_buffer_get_base(uploads[index].get());
        std::memcpy(data, src->data, size);
        ggml_backend_tensor_set_async(backend, dst, data, 0, size);
        return true;
    }
    return false;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // fork (INKSTREAM): the visit maps of the prompt expert streamer
    if (lctx->ink_stream && lctx->ink_stream->copy(backend, src, dst)) {
        return true;
    }

    // [INKTSPLIT] under -sm tensor the host experts of a batch the cache does not serve are copied whole to every card
    // (dst is replicated). The meta backend's async write takes offset 0 only, so the per-expert writes below go
    // through the synchronous one; the scheduler synchronized the backend before this callback.
    const bool ink_tsplit = lctx->model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && llm_ink_tsplit_on();
    const auto upload = [&](const void * data, size_t offset, size_t size) {
        if (ink_tsplit) {
            ggml_backend_synchronize(backend);
            ggml_backend_tensor_set(dst, data, offset, size);
        } else {
            ggml_backend_tensor_set_async(backend, dst, data, offset, size);
        }
    };
    // Layer split: experts that are resident on this card are copied on the card, not uploaded again.
    if (lctx->b1_cache_device_active && lctx->model.n_devices() > 1 && src->ne[3] == 1 && src->data &&
            strstr(src->name, "_exps.weight") && ggml_graph_n_nodes(graph) > 0) {
        const auto * node = ggml_graph_node(graph, 0);
        if (node->op == GGML_OP_MUL_MAT_ID && node->src[0] == dst) {
            const auto * ids = node->src[2];
            std::vector<int32_t> data(ggml_nbytes(ids) / sizeof(int32_t));
            std::vector<uint8_t> used((size_t) src->ne[2], 0);
            if (!data.empty()) {
                ggml_backend_tensor_get_async(backend, ids, data.data(), 0, ggml_nbytes(ids));
                ggml_backend_synchronize(backend);
            }
            bool valid = true;
            for (int64_t token = 0; token < ids->ne[1] && valid; ++token) {
                for (int64_t rank = 0; rank < ids->ne[0]; ++rank) {
                    const int32_t id = data[(token * ids->nb[1] + rank * ids->nb[0]) / sizeof(int32_t)];
                    if (id < 0 || id >= src->ne[2]) {
                        valid = false;
                        break;
                    }
                    used[id] = 1;
                }
            }
            if (valid && ggml_backend_sched_moe_cache_device_copy(lctx->sched.get(), backend, dst, src->data,
                        used.data(), src->ne[2], dst->nb[2])) {
                return true;
            }
        }
    }

    // fork: pack arena expert planes without copying the intervening roles.
    const size_t expert_bytes = src->nb[1] * src->ne[1];
    if (src->ne[3] == 1 && src->nb[2] != dst->nb[2] && dst->nb[2] == expert_bytes &&
            strstr(src->name, "_exps.weight") && ggml_is_contiguous_2(src) &&
            src->nb[1] == ggml_row_size(src->type, src->ne[0])) {
        std::vector<bool> used((size_t)src->ne[2], true);
        const auto * node = ggml_graph_n_nodes(graph) ? ggml_graph_node(graph, 0) : nullptr;
        if (node && node->op == GGML_OP_MUL_MAT_ID && node->src[0] == dst) {
            const auto * ids = node->src[2];
            std::vector<int32_t> data(ggml_nbytes(ids) / sizeof(int32_t));
            ggml_backend_tensor_get_async(backend, ids, data.data(), 0, ggml_nbytes(ids));
            ggml_backend_synchronize(backend);
            std::fill(used.begin(), used.end(), false);
            for (int64_t token = 0; token < ids->ne[1]; ++token) {
                for (int64_t rank = 0; rank < ids->ne[0]; ++rank) {
                    const int32_t id = data[(token * ids->nb[1] + rank * ids->nb[0]) / sizeof(int32_t)];
                    GGML_ASSERT(id >= 0 && id < src->ne[2]);
                    used[id] = true;
                }
            }
        }
        // fork (REL0806 item 7): with several slots, experts resident in the context cache banks are copied on the
        // GPU instead of uploaded from host RAM. -np 1 keeps the old upload path unless LLAMA_ARENA_CACHE_COPY=1
        // (=0 turns it off everywhere).
        static const int arena_cache_env = [] {
            const char * v = getenv("LLAMA_ARENA_CACHE_COPY");
            return v && *v ? atoi(v) : -1;
        }();
        const bool from_cache = lctx->moe_cache && (arena_cache_env < 0 ? lctx->cparams.n_seq_max > 1 : arena_cache_env > 0);
        for (int64_t e = 0; e < src->ne[2]; ++e) {
            if (used[e]) {
                if (from_cache && lctx->moe_cache->copy_experts(backend, src, dst, e, e) > 0) {
                    g_pp_cache_bytes.fetch_add(expert_bytes, std::memory_order_relaxed);
                } else {
                    upload((const char *)src->data + e * src->nb[2], e * dst->nb[2], expert_bytes);
                    g_pp_upload_bytes.fetch_add(expert_bytes, std::memory_order_relaxed);
                }
                if (e + 1 < src->ne[2]) {
                    static const uint8_t padding[512] = {};
                    upload(padding, (e + 1) * dst->nb[2], std::min(expert_bytes, sizeof(padding)));
                }
            }
        }
        return true;
    }

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        g_pp_cache_copies.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                GGML_ASSERT(id >= 0 && id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    const llama_moe_copy_dense_table & dense = llama_moe_copy_dense_get();
    size_t dense_gap    = 0;
    size_t dense_cached = 0;
    if (dense.on || (dense.cached && lctx->moe_cache) || dense.cal) {
        const int kind = llama_ink_host_pinned(src->data, ggml_nbytes(src)) ? 1 : 0;
        dense_gap    = dense.gap_bytes[kind];
        dense_cached = dense.gap_bytes[2];
        if (dense.cal) {
            // CAL alone only measures and logs: both rows stay 0 below unless their own flag is on
            const size_t cal = llama_copy_dense_calibrate(backend, src, dst, kind);
            if (cal > 0) {
                dense_gap    = cal;
                dense_cached = 2*cal; // a re-upload saves two calls (device copy + second upload)
            }
        }
        dense_gap    = dense.on ? dense_gap : 0;
        dense_cached = dense.cached && lctx->moe_cache ? dense_cached : 0;
        // engagement proof of the path itself (a row may bridge nothing on a model): once per process
        static std::atomic<int> shown{-1};
        if (llama_log_once(shown)) {
            LLAMA_LOG_INFO("%s: [COPYDENSE] ACTIVE: gap row %zu KiB (%s), cached row %zu KiB (%s), calibration %s, expert %.1f KiB\n",
                    __func__, dense_gap >> 10, dense.on ? "on" : "off", dense_cached >> 10,
                    dense.cached ? (lctx->moe_cache ? "on" : "on, no MoE cache") : "off", dense.cal ? "on" : "off", expert_size/1024.0);
        }
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }
        // fork (GS12, LLAMA_MOE_COPY_DENSE=1, default off): also carry short gaps of unused experts so two runs go up as
        // one copy (llama-moe-copy-dense.h). A gap expert the MoE cache holds is copied on the device like a used one.
        if (dense_gap > 0) {
            const llama_moe_copy_dense_run run = llama_moe_copy_dense_extend(st.used, n_expert, first, expert_size, dense_gap);
            GGML_ASSERT(run.last >= last && run.last < n_expert && st.used[run.last]);
            last = run.last;
            if (run.n_gaps > 0) {
                static std::atomic<uint64_t> n_gaps{0}, n_bytes{0};
                const uint64_t b  = n_bytes.fetch_add((uint64_t) run.gap_experts*expert_size) + (uint64_t) run.gap_experts*expert_size;
                const uint64_t g1 = n_gaps.fetch_add((uint64_t) run.n_gaps) + (uint64_t) run.n_gaps;
                const uint64_t g0 = g1 - (uint64_t) run.n_gaps;
                // only when a gap was bridged: at the 1st, 64th, 4,096th, ... gap of the process
                for (uint64_t mark = 1; mark != 0 && mark <= g1; mark <<= 6) {
                    if (mark > g0) {
                        LLAMA_LOG_INFO("%s: [COPYDENSE] ENGAGED: %llu gaps of unused experts bridged (%llu copies saved), "
                                "%.1f MiB of gap bytes uploaded; table %zu / %zu KiB (pageable / page-locked)\n", __func__,
                                (unsigned long long) g1, (unsigned long long) g1, b/1048576.0,
                                dense.gap_bytes[0] >> 10, dense.gap_bytes[1] >> 10);
                        break;
                    }
                }
            }
        }

        // the experts in the MoE cache are copied from device memory, the others are uploaded
        int64_t next = first;
        if (dense_cached > 0) {
            // fork (GS12 cached-gap row, LLAMA_MOE_COPY_DENSE_CACHED=1, default off): short cached stretches inside a
            // pending upload go up with it, bounded per pending upload (llama-moe-copy-dense.h)
            int64_t n_reup = 0;
            next = llama_moe_copy_dense_cached_run(first, last, expert_size, dense_cached,
                [&](int64_t e) { return lctx->moe_cache->peek_experts(backend, src, e, last); },
                [&](int64_t e, int64_t l) { return lctx->moe_cache->copy_experts(backend, src, dst, e, l); },
                [&](int64_t from, int64_t to) {
                    ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + from*expert_size, from*expert_size, (to - from)*expert_size);
                    g_pp_upload_bytes.fetch_add((to - from)*expert_size, std::memory_order_relaxed);
                }, &n_reup);
            if (n_reup > 0) {
                static std::atomic<uint64_t> n_reup_all{0};
                const uint64_t r1 = n_reup_all.fetch_add((uint64_t) n_reup) + (uint64_t) n_reup;
                if (llama_copy_dense_log_mark(r1 - (uint64_t) n_reup, r1)) {
                    LLAMA_LOG_INFO("%s: [COPYDENSE] CACHED ENGAGED: %llu cached experts re-uploaded with their run "
                            "(this run: %lld, %.1f KiB); row %zu KiB\n", __func__, (unsigned long long) r1,
                            (long long) n_reup, n_reup*expert_size/1024.0, dense_cached >> 10);
                }
            }
        }
        for (int64_t e = first; e <= last && lctx->moe_cache && dense_cached == 0; ) {
            const int64_t n = lctx->moe_cache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            if (next < e) {
                upload((const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
                g_pp_upload_bytes.fetch_add((e - next)*expert_size, std::memory_order_relaxed);
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            upload((const uint8_t *) src->data + offset, offset, size);
            g_pp_upload_bytes.fetch_add(size, std::memory_order_relaxed);
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        if (strcmp(name, "moe_prefetch_gpu") == 0 && il >= 0) {
            for (const auto & backend : backends) {
                if (ggml_backend_get_device(backend.get()) == model.dev_layer(il) &&
                        ggml_backend_supports_op(backend.get(), cur)) {
                    ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                    break;
                }
            }
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        if (ubatch.n_tokens < 32 || full_offload) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
  public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override { size_written += size; }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override { return size_written; }

  private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override { return size_written; }

  private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };

    std::vector<write_info> winfos;
};

// [CKPTASYNC] state bytes go to pinned staging; device tensor slices are async D2H copies on their device's compute
// backend (stream order snapshots the state before the next ubatch writes it). A host-buffer tensor first waits for the
// queued compute (sync_all), as the synchronous path does.
class llama_io_write_async : public llama_io_write_i {
public:
    llama_io_write_async(uint8_t * p, size_t len, std::function<ggml_backend_t(ggml_backend_dev_t)> backend_of,
            std::function<void()> sync_all) : ptr(p), buf_size(len), backend_of(std::move(backend_of)), sync_all(std::move(sync_all)) {}

    void write(const void * src, size_t size) override {
        if (size > buf_size) { throw std::runtime_error("unexpectedly reached end of buffer"); }
        memcpy(ptr, src, size); ptr += size; size_written += size; buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) { throw std::runtime_error("unexpectedly reached end of buffer"); }
        ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;
        if (ggml_backend_buffer_is_host(buf)) {
            if (!synced) { sync_all(); synced = true; }
            ggml_backend_tensor_get(tensor, ptr, offset, size);
        } else {
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf));
            ggml_backend_t be = dev ? backend_of(dev) : nullptr;
            if (be && ggml_backend_buffer_get_type(buf) == ggml_backend_dev_buffer_type(dev)) {
                ggml_backend_tensor_get_async(be, tensor, ptr, offset, size);
            } else { // not a plain device buffer (split, multi-buffer): the synchronous copy
                if (!synced) { sync_all(); synced = true; }
                ggml_backend_tensor_get(tensor, ptr, offset, size);
            }
        }
        ptr += size; size_written += size; buf_size -= size;
    }

    size_t n_bytes() override { return size_written; }

private:
    uint8_t * ptr;
    size_t buf_size = 0, size_written = 0;
    bool synced = false;
    std::function<ggml_backend_t(ggml_backend_dev_t)> backend_of;
    std::function<void()> sync_all;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

    size_t n_left() override {
        return buf_size;
    }

  private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };

    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
  public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override { return size_written; }

  private:
    llama_file *         file;
    size_t               size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
  public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override { return size_read; }

    // the sequence/session data runs to the end of the file, so an optional suffix section can be detected
    size_t n_left() override {
        const size_t pos = file->tell();
        return pos < file->size() ? file->size() - pos : 0;
    }

  private:
    llama_file *         file;
    size_t               size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

// Packed caches can contain F16 sink bytes inside a quantized staging tensor.
static ggml_tensor * llama_io_view_bytes(ggml_context * ctx, ggml_tensor * tensor, size_t offset, size_t size) {
    GGML_ASSERT(offset <= ggml_nbytes(tensor) && size <= ggml_nbytes(tensor) - offset);
    auto * view = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, size);
    view->view_src = tensor;
    view->view_offs = offset;
    return view;
}

class llama_io_write_device : public llama_io_write_i {
  public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) :
        ptr(p),
        buf_size(len),
        mbufs(mbufs) {}

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/2 * mbuf.n_tensors * ggml_tensor_overhead(),
                /*.mem_buffer =*/NULL,
                /*.no_alloc   =*/true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(llama_io_view_bytes(mbuf.ctx.get(), winfo.tensor, winfo.offset, winfo.size));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), GGML_TYPE_I8, winfo.size));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    // fork: a split QSA checkpoint needs authoritative RAM bytes, not a second card window.
                    auto * copy_buft = llama_buft_is_qsa_split(buft) ? ggml_backend_cpu_buffer_type() : buft;
                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), copy_buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(copy_buft),
                                   mbuf_cur.total_size / 1024.0 / 1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({ tensor, ptr, size, offset });
    }

    size_t n_bytes() override { return size_written; }

  private:
    uint8_t * ptr;
    size_t    buf_size     = 0;
    size_t    size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t *     ptr;
        size_t        size;
        size_t        offset;
    };

    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
  public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) :
        ptr(p),
        buf_size(len),
        mbufs(mbufs) {}

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/mbuf.n_tensors * ggml_tensor_overhead(),
                /*.mem_buffer =*/NULL,
                /*.no_alloc   =*/true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(llama_io_view_bytes(mbuf.ctx.get(), rinfo.tensor, rinfo.offset, rinfo.size));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                auto * src_v = llama_io_view_bytes(ctx_scratch, src_t, src_off, n_copy);
                ggml_backend_view_init(src_v);
                auto * dst_v = llama_io_view_bytes(ctx_scratch, dst_t, dst_off, n_copy);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({ tensor, ptr, size, offset });
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

    // host-side bytes left (tensor bytes live in the device copies), enough to detect an optional suffix header
    size_t n_left() override {
        return buf_size;
    }

  private:
    const uint8_t * ptr;
    size_t          buf_size  = 0;
    size_t          size_read = 0;

    struct read_info {
        ggml_tensor *   tensor;
        const uint8_t * ptr;
        size_t          size;
        size_t          offset;
    };

    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    gdn_fold_wait(); // [FOLDAHEAD]
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    gdn_fold_wait(); // [FOLDAHEAD]
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

uint8_t * llama_context::ckpt_capture::blob_data() {
    return blob_file ? static_cast<uint8_t *>(blob_file->data) : blob.data();
}

const uint8_t * llama_context::ckpt_capture::blob_data() const {
    return blob_file ? static_cast<const uint8_t *>(blob_file->data) : blob.data();
}

size_t llama_context::ckpt_capture::blob_size() const {
    return blob_file ? blob_file->size : blob.size();
}

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (ckpt_sel >= 0 && seq_id == ckpt_seq && (flags & ~LLAMA_STATE_SEQ_FLAGS_IDX_TAIL) == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) { // [GH171] the captured blob has no tail section
        return ckpt_caps[ckpt_sel].blob_size();
    }

    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

bool llama_context::ckpt_async_enabled() {
    static const bool on = [] { const char * e = getenv("LLAMA_CKPT_ASYNC"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

void llama_context::ckpt_async_finish() {
    bool any = false;
    for (auto & c : ckpt_async) { any = any || c.pending; }
    if (!any) {
        return;
    }
    for (auto & c : ckpt_async) {
        if (c.pending) {
            ggml_backend_event_synchronize(c.ev); // its copies only, so a pipelined MTP step keeps running
            memcpy(c.dst, ggml_backend_buffer_get_base(c.buf), c.size);
            c.pending = false;
        }
    }
}

size_t llama_context::state_seq_get_data_async(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    gdn_fold_wait(); // [FOLDAHEAD]
    if (!sched || pipe_inject_pending || (ckpt_sel >= 0 && seq_id == ckpt_seq) || !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
            (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) || model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return 0;
    }
    ggml_backend_dev_t gpu = nullptr;
    for (const auto & be : backends) {
        if (be.get() == backend_tsplit_sampler) { continue; } // [TSPLITBS] sampler-only card
        auto * dev = ggml_backend_get_device(be.get());
        if (dev && ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) { gpu = dev; break; }
    }
    if (!gpu || !ggml_backend_dev_host_buffer_type(gpu)) {
        return 0;
    }
    for (auto & c : ckpt_async) {
        if (c.pending && c.dst == dst) { ckpt_async_finish(); break; } // the same destination again: land the older copy first
    }
    ckpt_async_slot * slot = nullptr;
    for (auto & c : ckpt_async) { if (!c.pending) { slot = &c; break; } }
    if (!slot) {
        ckpt_async_finish();
        slot = &ckpt_async[0];
    }
    if (!slot->buf || ggml_backend_buffer_get_size(slot->buf) < size) {
        if (slot->buf) { ggml_backend_buffer_free(slot->buf); }
        slot->buf = ggml_backend_buft_alloc_buffer(ggml_backend_dev_host_buffer_type(gpu), size);
        if (!slot->buf) {
            return 0;
        }
    }
    auto backend_of = [this](ggml_backend_dev_t dev) -> ggml_backend_t {
        for (const auto & be : backends) { if (ggml_backend_get_device(be.get()) == dev) { return be.get(); } }
        return nullptr;
    };
    ggml_backend_t gpu_be = backend_of(gpu);
    if (!slot->ev) { slot->ev = ggml_backend_event_new(gpu); }
    if (!slot->ev || !gpu_be) {
        return 0;
    }
    llama_io_write_async io((uint8_t *) ggml_backend_buffer_get_base(slot->buf), size, backend_of,
            [this]() { ggml_backend_sched_synchronize(sched.get()); });
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));
        const size_t n = state_seq_write_data(io, seq_id, flags);
        if (n == 0) {
            ggml_backend_sched_synchronize(sched.get()); // copies already queued may still read the staging
            return 0;
        }
        for (const auto & be : backends) { // one event after every device's copies (single-GPU: the compute stream)
            if (ggml_backend_get_device(be.get()) != gpu && ggml_backend_get_device(be.get()) &&
                    ggml_backend_dev_type(ggml_backend_get_device(be.get())) == GGML_BACKEND_DEVICE_TYPE_GPU) {
                ggml_backend_synchronize(be.get());
            }
        }
        ggml_backend_event_record(slot->ev, gpu_be);
        slot->dst = dst; slot->size = n; slot->pending = true;
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) {
            LLAMA_LOG_WARN("%s: [CKPTASYNC] engaged: async checkpoint copies on %s (%.2f MiB; LLAMA_CKPT_ASYNC=0 = off)\n",
                    __func__, ggml_backend_dev_name(gpu), n / 1048576.0);
        }
        return n;
    } catch (const std::exception & err) {
        ggml_backend_sched_synchronize(sched.get());
        LLAMA_LOG_WARN("%s: [CKPTASYNC] async checkpoint copy not taken (%s): synchronous copy\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    gdn_fold_wait(); // [FOLDAHEAD]
    if (pipe_inject_pending) {
        synchronize();
    }
    if (ckpt_sel >= 0 && seq_id == ckpt_seq && (flags & ~LLAMA_STATE_SEQ_FLAGS_IDX_TAIL) == LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) { // [GH171] the captured blob has no tail section
        const auto & capture = ckpt_caps[ckpt_sel];
        if (size < capture.blob_size()) {
            LLAMA_LOG_ERROR("%s: error saving state: unexpectedly reached end of buffer\n", __func__);
            return 0;
        }
        if (capture.blob_file) {
            capture.blob_file->flush();
            llama_copy_moe_output(dst, capture.blob_data(), capture.blob_size());
        } else {
            memcpy(dst, capture.blob_data(), capture.blob_size());
        }
        return capture.blob_size();
    }

    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

// in-call checkpoints: lays out the PARTIAL_ONLY state like llama_io_write_host would write it, without reading the
// tensors (fill), or checks that a later layout is the same one (check)
class llama_io_write_layout : public llama_io_write_i {
  public:
    llama_io_write_layout(uint8_t * blob, size_t capacity, std::vector<llama_context::ckpt_write> & writes, bool check, bool file_backed) :
        blob(blob), capacity(capacity), writes(writes), check(check), file_backed(file_backed) {}

    void write(const void * src, size_t size) override {
        if (off > capacity || size > capacity - off) { throw std::runtime_error("checkpoint layout exceeds size pass"); }
        if (check) {
            same = same && (file_backed ? llama_compare_moe_output(blob + off, src, size) : memcmp(blob + off, src, size)) == 0;
        } else if (file_backed) {
            llama_write_moe_output(blob + off, src, size);
        } else {
            memcpy(blob + off, src, size);
        }
        off += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (off > capacity || size > capacity - off) { throw std::runtime_error("checkpoint tensor exceeds size pass"); }
        if (check) {
            same = same && iw < writes.size() && writes[iw].t == tensor && writes[iw].offset == offset &&
                writes[iw].size == size && writes[iw].blob_off == off;
            ++iw;
        } else {
            writes.push_back({ tensor, offset, size, off, -1 });
        }
        off += size;
    }

    size_t n_bytes() override { return off; }

    // check mode: the layout matched the earlier one exactly
    bool matched() const { return same && iw == writes.size() && off == capacity; }

  private:
    uint8_t * const                         blob;
    const size_t                            capacity;
    std::vector<llama_context::ckpt_write> & writes;
    const bool check;
    const bool file_backed;

    size_t off  = 0;
    size_t iw   = 0;
    bool   same = true;
};

// [INKB1] the SWA cache of a hybrid iSWA memory whose full-attention cache is SJ-KVaRN (its PARTIAL_ONLY state holds no
// full-attention rows), else nullptr
const llama_kv_cache * llama_context::capture_swa() const {
    // port: only with INKB1 (LLAMA_INK_B1=1); otherwise capture_mem() answers as the cand base
    static const bool ink_b1_on = [] { const char * e = getenv("LLAMA_INK_B1"); return e && atoi(e) != 0; }();
    if (!ink_b1_on) {
        return nullptr;
    }
    const auto * hi = dynamic_cast<const llama_memory_hybrid_iswa *>(memory.get());
    if (hi == nullptr || hi->get_mem_attn() == nullptr || hi->get_mem_recr() == nullptr) {
        return nullptr;
    }
    const auto * base = hi->get_mem_attn()->get_base();
    return base != nullptr && base->is_sj_kvarn() ? hi->get_mem_attn()->get_swa() : nullptr;
}

const llama_memory_recurrent * llama_context::capture_mem() const {
    // PARTIAL_ONLY is exactly the recurrent state for these memories (the hybrid ones skip their attention cache and
    // indexer); under gdn_replay the checkpoint state and the ingredient ring rows travel in the replay section, and
    // capture_ubatch copies them per layer like the conv and state rows
    const llama_memory_recurrent * mem_recr = nullptr;
    if (const auto * hyb = dynamic_cast<const llama_memory_hybrid *>(memory.get())) {
        mem_recr = hyb->get_mem_recr();
    } else if (const llama_kv_cache * swa = capture_swa()) {
        // [INKB1] hybrid iSWA on SJ-KVaRN: PARTIAL_ONLY is the SWA window and the recurrent state, both per layer
        (void) swa;
        mem_recr = static_cast<const llama_memory_hybrid_iswa *>(memory.get())->get_mem_recr();
    } else {
        mem_recr = dynamic_cast<const llama_memory_recurrent *>(memory.get());
    }
    if (mem_recr == nullptr) {
        return nullptr;
    }
    return mem_recr;
}

int32_t llama_context::gdn_fold_ahead(const llama_seq_id * seqs, int32_t n_seqs) {
    if (!llama_memory_recurrent::fold_ahead_enabled() || gdn_fold.off || seqs == nullptr || n_seqs <= 0 || !memory ||
            model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return 0;
    }
    llama_memory_recurrent * mem = llama_fold_mem_recr(memory.get());
    if (mem == nullptr || !mem->gdn_replay) {
        return 0;
    }
    // the previous decode wrote the ring and the checkpoint rows on this context's streams: done before another
    // stream reads them (the caller has normally synchronized already, sampling the verify); an earlier fold too
    gdn_fold_wait();
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }

    // per seq and GDN layer the fold adds about 13 tensors (4 conts of views, the q scale, the op, 2 views, the copy):
    // size the context for every listed seq on every layer so many slots cannot overflow a fixed pool
    const size_t max_nodes = std::max<size_t>(16384, 1024 + (size_t) n_seqs * (size_t) model.hparams.n_layer() * 16);
    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * max_nodes + ggml_graph_overhead_custom(max_nodes, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * gctx = ggml_init(ip);
    if (gctx == nullptr) {
        return 0;
    }
    ggml_cgraph * gf = ggml_new_graph_custom(gctx, max_nodes, false);
    ggml_backend_dev_t dev = nullptr;
    const std::vector<llama_seq_id> done = mem->fold_ahead_build(gctx, gf, seqs, n_seqs, &dev);
    if (done.empty() || dev == nullptr) {
        ggml_free(gctx);
        return 0;
    }
    if (gdn_fold.backend == nullptr) {
        gdn_fold.backend = ggml_backend_dev_init(dev, "stream_priority=low");
        gdn_fold.galloc  = gdn_fold.backend ? ggml_gallocr_new(ggml_backend_get_default_buffer_type(gdn_fold.backend)) : nullptr;
        if (gdn_fold.galloc == nullptr) {
            LLAMA_LOG_WARN("%s: LLAMA_GDN_FOLD_AHEAD=1: no backend for the fold on %s, the verify keeps its in-graph replay\n",
                    __func__, ggml_backend_dev_name(dev));
            gdn_fold.off = true;
            ggml_free(gctx);
            return 0;
        }
    }
    if (!ggml_gallocr_alloc_graph(gdn_fold.galloc, gf)) {
        LLAMA_LOG_WARN("%s: LLAMA_GDN_FOLD_AHEAD=1: fold graph allocation failed, the verify keeps its in-graph replay\n", __func__);
        gdn_fold.off = true;
        ggml_free(gctx);
        return 0;
    }
    // nothing is committed before the launch: a failure here leaves the checkpoint rows partly folded, so it is fatal
    if (ggml_backend_graph_compute_async(gdn_fold.backend, gf) != GGML_STATUS_SUCCESS) {
        GGML_ABORT("LLAMA_GDN_FOLD_AHEAD=1: fold graph compute failed");
    }
    mem->fold_ahead_commit(done);
    gdn_fold.ctx     = gctx;
    gdn_fold.pending = true;
    gdn_fold.n_seq  += done.size();
    gdn_fold.n_round++;
    if (gdn_fold.n_round == 1) {
        LLAMA_LOG_WARN("%s: LLAMA_GDN_FOLD_AHEAD=1: accepted-prefix GDN fold runs on a side stream during drafting "
                "(first fold: %zu seqs, %d graph nodes on %s)\n", __func__, done.size(), ggml_graph_n_nodes(gf), ggml_backend_dev_name(dev));
    }
    if ((gdn_fold.n_round & 1023) == 0) {
        gdn_fold_log_counts();
    }
    return (int32_t) done.size();
}

// [FOLDAHEAD] running totals (every 1024 fold graphs and at context teardown): launched fold graphs, folded seqs, and
// verify ubatches that took the prefix-free form (the saving: no masked ring prefix in the verify op)
void llama_context::gdn_fold_log_counts() const {
    if (gdn_fold.n_round == 0) {
        return;
    }
    LLAMA_LOG_INFO("%s: LLAMA_GDN_FOLD_AHEAD=1: %llu fold graphs, %llu seqs, %llu prefix-free verify ubatches\n", __func__,
            (unsigned long long) gdn_fold.n_round, (unsigned long long) gdn_fold.n_seq,
            (unsigned long long) llama_memory_recurrent::fold_ahead_noprefix_count());
}

void llama_context::gdn_fold_wait() {
    if (!gdn_fold.pending) {
        return;
    }
    ggml_backend_synchronize(gdn_fold.backend);
    ggml_free(gdn_fold.ctx);
    gdn_fold.ctx     = nullptr;
    gdn_fold.pending = false;
}

bool llama_context::is_gdn_replay() const {
    const llama_memory_recurrent * mem_recr = capture_mem();
    if (mem_recr == nullptr) {
        if (const auto * hyb_iswa = dynamic_cast<const llama_memory_hybrid_iswa *>(memory.get())) {
            mem_recr = hyb_iswa->get_mem_recr();
        }
    }
    return mem_recr != nullptr && mem_recr->gdn_replay;
}

int32_t llama_context::capture_arm(llama_seq_id seq_id, const llama_pos * n_tokens, int32_t n) {
    ckpt_caps.clear();
    ckpt_sel   = -1;
    ckpt_armed = false;
    ckpt_seq   = -1;
    ckpt_size_hint.store(0, std::memory_order_release);
    if (n <= 0) {
        return 0;
    }
    if (capture_mem() == nullptr || seq_id < 0) {
        return -1;
    }
    ckpt_seq = seq_id;
    ckpt_caps.resize(n);
    for (int32_t i = 0; i < n; ++i) {
        ckpt_caps[i].n_tokens = n_tokens[i];
    }
    ckpt_armed = true;
    return 0;
}

int32_t llama_context::capture_min_tail() const {
    const auto * mem_recr = capture_mem();
    if (mem_recr == nullptr) {
        return -1;
    }
    // split_equal keeps the last n_rs_seq + 1 tokens of a sequence in one ubatch
    return mem_recr->n_rs_seq > 0 ? (int32_t) mem_recr->n_rs_seq + 1 : 1;
}

bool llama_context::capture_select(int32_t k, llama_pos * pos_min, llama_pos * pos_max) {
    ckpt_sel = -1;
    if (k < 0 || k >= (int32_t) ckpt_caps.size()) {
        return false;
    }
    const auto & c = ckpt_caps[k];
    if (c.failed || !c.laid_out) {
        return false;
    }
    for (size_t il = 0; il < c.layer_done.size(); ++il) {
        if (!c.layer_done[il]) {
            return false;
        }
    }
    ckpt_sel = k;
    if (pos_min) {
        *pos_min = c.pos_min;
    }
    if (pos_max) {
        *pos_max = c.pos_max;
    }
    return true;
}

void llama_context::capture_ubatch(const llama_ubatch & ubatch, int32_t il0, int32_t il1) {
    if (ckpt_caps.empty() || ubatch.n_tokens == 0) {
        return;
    }

    // the token count this ubatch ends at; a ubatch of another sequence fails the request
    llama_pos p_end = -1;
    bool      other = false;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != ckpt_seq) {
            other = true;
        } else {
            p_end = std::max<llama_pos>(p_end, ubatch.pos[i] + 1);
        }
    }

    const auto * mem_recr = capture_mem();
    const llama_kv_cache * swa = capture_swa();
    const int32_t n_recr  = (int32_t) mem_recr->r_l.size();
    const int32_t n_layer = swa ? std::max<int32_t>(n_recr, (int32_t) model.hparams.n_layer()) : n_recr;
    if (il1 < 0 || il1 > n_layer) {
        il1 = n_layer;
    }

    for (auto & c : ckpt_caps) {
        if (c.failed) {
            continue;
        }
        if (other) {
            LLAMA_LOG_WARN("%s: in-call checkpoint at %d dropped: a ubatch holds another sequence\n", __func__, c.n_tokens);
            c.failed = true;
            continue;
        }
        if (c.n_tokens != p_end) {
            continue;
        }

        // the rows are written by the graph that just ran
        ggml_backend_sched_synchronize(sched.get());

        // the memory's bookkeeping is now that of the ubatch just computed, so it lays out the state the way a call
        // ending here would write it; every later layer range must find the same layout
        {
            try {
                if (!c.laid_out) {
                    // Size first: vector growth otherwise doubles large recurrent
                    // states and touches rows that later layer ranges will fill.
                    const size_t bytes = state_seq_get_size(ckpt_seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    const char * directory = std::getenv("LLAMA_MOE_ARENA_OUTPUT_DIR");
                    if (model.moe_arena_size() && directory && bytes >= (64ull << 20)) {
                        c.blob_file = std::make_unique<llama_moe_output>(bytes, directory);
                        LLAMA_LOG_INFO("%s: MoE checkpoint at %d: %.2f MiB file-backed, original state bytes\n",
                                __func__, c.n_tokens, bytes/1048576.0);
                    } else {
                        c.blob.resize(bytes);
                    }
                    if (bytes > ckpt_size_hint.load(std::memory_order_relaxed)) {
                        ckpt_size_hint.store(bytes, std::memory_order_release);
                    }
                }
                llama_io_write_layout io(c.blob_data(), c.blob_size(), c.writes, c.laid_out, c.blob_file != nullptr);
                io.write(&io_magic, sizeof(io_magic));
                io.write(&ckpt_seq, sizeof(ckpt_seq));
                state_seq_write_data(io, ckpt_seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                if (io.n_bytes() != c.blob_size()) {
                    throw std::runtime_error("checkpoint layout disagrees with size pass");
                }
                if (c.laid_out && !io.matched()) {
                    throw std::runtime_error("the state layout changed between layer ranges");
                }
            } catch (const std::exception & err) {
                LLAMA_LOG_WARN("%s: in-call checkpoint at %d dropped: %s\n", __func__, c.n_tokens, err.what());
                c.failed = true;
                continue;
            }
        }
        if (!c.laid_out) {
            c.laid_out = true;
            c.pos_min  = memory->seq_pos_min(ckpt_seq);
            c.pos_max  = memory->seq_pos_max(ckpt_seq);
            c.layer_done.assign(n_layer, 1);
            // gdn_replay: the checkpoint state and the ingredient ring of a layer are that layer's rows too
            auto layer_tensor = [&](const ggml_tensor * t, int32_t il) {
                return t != nullptr && il < n_recr && (t == mem_recr->r_l[il] || t == mem_recr->s_l[il] || t == mem_recr->p_l[il] ||
                    (il < (int32_t) mem_recr->s_ckpt_l.size() && t == mem_recr->s_ckpt_l[il]) ||
                    (il < (int32_t) mem_recr->ingr_l.size()   && t == mem_recr->ingr_l[il]));
            };
            for (int32_t il = 0; il < n_layer; ++il) {
                if ((il < n_recr && (mem_recr->r_l[il] || mem_recr->s_l[il] || mem_recr->p_l[il])) || (swa && swa->has_layer(il))) {
                    c.layer_done[il] = 0;
                }
            }
            for (auto & w : c.writes) {
                if (swa) {
                    w.il = swa->layer_of_tensor(w.t); // [INKB1] a SWA window row
                }
                for (int32_t il = 0; il < n_layer && w.il < 0; ++il) {
                    if (layer_tensor(w.t, il)) {
                        w.il = il;
                    }
                }
                if (w.il < 0) {
                    LLAMA_LOG_WARN("%s: in-call checkpoint at %d dropped: a state row is not a layer's\n", __func__, c.n_tokens);
                    c.failed = true;
                    break;
                }
            }
            if (c.failed) {
                continue;
            }
        }

        // copy the rows of the layers this graph computed
        for (const auto & w : c.writes) {
            if (w.il >= il0 && w.il < il1) {
                ggml_backend_tensor_get(w.t, c.blob_data() + w.blob_off, w.offset, w.size);
                if (c.blob_file) { c.blob_file->dirty = true; }
            }
        }
        for (int32_t il = il0; il < il1; ++il) {
            c.layer_done[il] = 1;
        }
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id          seq_id,
                                         const uint8_t *       src,
                                         size_t                size,
                                         llama_state_seq_flags flags) {
    gdn_fold_wait(); // [FOLDAHEAD]
    if (pipe_inject_pending) {
        synchronize();
    }
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char *  filepath,
                                    llama_token * tokens_out,
                                    size_t        n_token_capacity,
                                    size_t *      n_token_count_out) {
    gdn_fold_wait(); // [FOLDAHEAD]
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count,
                            n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io(&file);
        const size_t       n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__,
                            n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    gdn_fold_wait(); // [FOLDAHEAD]
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id  seq_id,
                                          const char *  filepath,
                                          llama_token * tokens_out,
                                          size_t        n_token_capacity,
                                          size_t *      n_token_count_out,
                                   llama_state_seq_flags flags) {
    gdn_fold_wait(); // [FOLDAHEAD]
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic,
                            version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__,
                            n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    try {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, flags);
        if (nread != state_size) {
            throw std::runtime_error("invalid sequence state length");
        }
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to restore sequence state: %s\n", __func__, err.what());
        if (memory) {
            memory->seq_rm(seq_id, -1, -1);
        }
        return 0;
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id        seq_id,
                                          const char *        filepath,
                                          const llama_token * tokens,
                                          size_t              n_token_count,
                                          llama_state_seq_flags flags) {
    gdn_fold_wait(); // [FOLDAHEAD]
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, flags);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    if (!prompt_warm_join()) { // PP-1: a restore never runs beside the expert refill
        throw std::runtime_error("expert cache refill failed");
    }
    ink_swa_full("state read"); // fork (SWA-GROW): a saved window may hold more cells than the decode size
    ubloan_full("state read"); // fork (UBLOAN): a saved ring/window may hold more rows than the decode size
    mtp_feedback.valid = false;
    std::fill(mtp_hidden.carry_pos.begin(), mtp_hidden.carry_pos.end(), -2);
    mtp_hidden.captured.clear();
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(
                format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (!prompt_warm_join()) { // PP-1: a restore never runs beside the expert refill
        throw std::runtime_error("expert cache refill failed");
    }
    ink_swa_full("state read"); // fork (SWA-GROW): a saved window may hold more cells than the decode size
    ubloan_full("state read"); // fork (UBLOAN): a saved ring/window may hold more rows than the decode size
    mtp_feedback.valid = false;
    if (seq_id >= 0 && (size_t) seq_id < mtp_hidden.carry_pos.size()) {
        mtp_hidden.carry_pos[seq_id] = -2;
    }
    mtp_hidden.captured.clear();
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us = ggml_time_us();
    t_eval_us = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;
    gdn_state_dst_stats.builds_since_reset.store(0, std::memory_order_relaxed);

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

void llama_context::perf_print_gdn_state_dst(const char * fn) const {
    if (model.no_alloc()) {
        return;
    }
    const uint64_t builds      = gdn_state_dst_stats.builds.load(std::memory_order_relaxed);
    const uint64_t since_reset = gdn_state_dst_stats.builds_since_reset.load(std::memory_order_relaxed);
    const uint64_t nodes       = gdn_state_dst_stats.nodes.load(std::memory_order_relaxed);
    const char *   env         = getenv("LLAMA_GDN_STATE_DST");
    const bool     env_on      = env != nullptr && atoi(env) != 0;
    if (builds == 0 && !(env_on && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
        return;
    }
    LLAMA_LOG_INFO("%s: [GDNSTATEDST] summary: engaged_builds=%" PRIu64 " since_reset=%" PRIu64 " nodes=%" PRIu64 "\n",
            fn, builds, since_reset, nodes);
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_peer) {
        for (const auto & [buft, size] : moe_peer->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    // [HEADLOAN] (#247-FIT) the head the loader kept in host memory runs from a VRAM copy of its own: the fit dry run
    // (no context loan yet) and a live loan count it on the device, so the fit does not hand those bytes to KV or cache
    if (model.output_host_loan && model.output && model.dev_output() &&
            (ink_headloan || (model.no_alloc() && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                              model.output->buffer && ggml_backend_buffer_is_host(model.output->buffer))) &&
            !(ink_headloan && ink_headloan->is_lent())) {
        ggml_backend_buffer_type_t dbuft = ggml_backend_dev_buffer_type(model.dev_output());
        ret[dbuft].model += ink_headloan ? ink_headloan->bytes() : ggml_backend_buft_get_alloc_size(dbuft, model.output);
    }
    // Mirrored copy of a Meta-split target output head for DSpine / plain DFlash drafters:
    // count its real per-card bytes in both the no_alloc fit dry run (0-byte placeholder buffer)
    // and live contexts so --fit (-c 0) subtracts it before sizing context against the VRAM cap.
    if (cparams.output_dev != nullptr && output_dev_buf != nullptr) {
        ggml_backend_buffer_type_t dbuft = ggml_backend_buffer_get_type(output_dev_buf.get());
        const size_t live_bytes = ggml_backend_buffer_get_size(output_dev_buf.get());
        ret[dbuft].model += live_bytes > 0 ? live_bytes : ggml_backend_buft_get_alloc_size(dbuft, cparams.output_dev);
    }
    // Single-card in-model MTP mirrored weights (GGML_TS_DRAFT_ONE_CARD): report exact bytes on the target GPU
    // in both no_alloc dry runs (0-byte placeholder buffer) and live contexts.
    if (draft_one_card_buf != nullptr && draft_one_card_mirrored_bytes > 0) {
        ggml_backend_buffer_type_t dbuft = ggml_backend_buffer_get_type(draft_one_card_buf.get());
        ret[dbuft].model += draft_one_card_mirrored_bytes;
    }
    // ... and its draft shortlist (id map + compact head): live buffer size, or the fit pass estimate
    if (draft_one_card_dev != nullptr) {
        if (draft_vocab.buf != nullptr) {
            ret[ggml_backend_buffer_get_type(draft_vocab.buf.get())].model += ggml_backend_buffer_get_size(draft_vocab.buf.get());
        } else if (draft_one_card_vocab_est_bytes > 0) {
            ret[ggml_backend_dev_buffer_type(draft_one_card_dev)].model += draft_one_card_vocab_est_bytes;
        }
    } else if (llama_draft_head_q4_enabled()) {
        // fork (Q4ARCH-G4): account for the Q4 compact draft head outside draft_one_card_dev (live and no_alloc fit)
        if (draft_vocab.compact != nullptr && draft_vocab.buf != nullptr) {
            ret[ggml_backend_buffer_get_type(draft_vocab.buf.get())].context += ggml_backend_buffer_get_size(draft_vocab.buf.get());
        } else if (draft_vocab.compact_est_bytes > 0 && draft_vocab.compact_est_buft != nullptr) {
            ret[draft_vocab.compact_est_buft].context += draft_vocab.compact_est_bytes;
        }
    }
    // [FOLDAHEAD] LLAMA_GDN_FOLD_AHEAD=1: the fold graph's buffer (live size once allocated, else the worst case) plus a
    // fixed allowance for the extra backend instance (its stream and pool scratch; 32 MiB, an ESTIMATE: the gate's
    // VRAM peak is the check)
    if (memory && llama_memory_recurrent::fold_ahead_enabled() && model.split_mode() != LLAMA_SPLIT_MODE_TENSOR) {
        if (const llama_memory_recurrent * mr = llama_fold_mem_recr(memory.get()); mr && mr->gdn_replay) {
            auto [fbuft, fbytes] = mr->fold_ahead_bytes(cparams.n_seq_max);
            if (fbuft == nullptr && !model.devices.empty()) {
                fbuft = ggml_backend_dev_buffer_type(model.devices[0].dev);
            }
            if (gdn_fold.galloc) {
                fbytes = std::max(fbytes, ggml_gallocr_get_buffer_size(gdn_fold.galloc, 0));
            }
            if (fbuft) {
                ret[fbuft].compute += fbytes + (size_t) 32 * 1024 * 1024;
            }
        }
    }
    if (mtp_hidden.buf) {
        ret[ggml_backend_buffer_get_type(mtp_hidden.buf.get())].context += ggml_backend_buffer_get_size(mtp_hidden.buf.get());
    }
    if (mtp_feedback.buf) {
        ret[ggml_backend_buffer_get_type(mtp_feedback.buf.get())].context += ggml_backend_buffer_get_size(mtp_feedback.buf.get());
    }
    if (buf_layer_inp_dev) {
        ret[ggml_backend_buffer_get_type(buf_layer_inp_dev.get())].context += ggml_backend_buffer_get_size(buf_layer_inp_dev.get());
    }
    if (buf_h_nextn_dev) {
        ret[ggml_backend_buffer_get_type(buf_h_nextn_dev.get())].context += ggml_backend_buffer_get_size(buf_h_nextn_dev.get());
    }
    if (embd_dev_buf) {
        ret[ggml_backend_buffer_get_type(embd_dev_buf.get())].model += ggml_backend_buffer_get_size(embd_dev_buf.get());
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += backend_buf_exp_size[i];
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return;  // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return;  // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(), model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch == 0);
    GGML_ASSERT(n_batch % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx                    = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter    = lopt_params.param_filter;
    void *                 param_filter_ud = lopt_params.param_filter_ud;

    //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd, param_filter, param_filter_ud);
    llama_set_param(model->pos_embd, param_filter, param_filter_ud);
    llama_set_param(model->tok_norm, param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b, param_filter, param_filter_ud);
    llama_set_param(model->output_norm, param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b, param_filter, param_filter_ud);
    llama_set_param(model->output, param_filter, param_filter_ud);
    llama_set_param(model->output_b, param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls, param_filter, param_filter_ud);
    llama_set_param(model->cls_b, param_filter, param_filter_ud);
    llama_set_param(model->cls_out, param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b, param_filter, param_filter_ud);
    llama_set_param(model->cls_norm, param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer) / sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(ggml_opt_dataset_t               dataset,
                                   ggml_opt_result_t                result,
                                   const std::vector<llama_token> & tokens,
                                   const std::vector<llama_token> & labels_sparse,
                                   llama_batch &                    batch,
                                   ggml_opt_epoch_callback          callback,
                                   bool                             train,
                                   int64_t                          idata_in_loop,
                                   int64_t                          ndata_in_loop,
                                   int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(), n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token[pos_batch]     = tokens[pos_ctx + pos_batch];
            batch.pos[pos_batch]       = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]  = 1;
            batch.seq_id[pos_batch][0] = 0;
            batch.logits[pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        {
            llama_batch_compat compat(this, batch);
            if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all, n_tokens_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            if (gf && (!model.hadamard_rotations.empty() || !model.hadamard_inverses.empty())) {
                llama_verify_hadamard_graph(gf, model.hadamard_rotations, model.hadamard_inverses);
            }

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta =
                    4 * size_gf * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/size_meta,
                    /*.mem_buffer =*/nullptr,
                    /*.no_alloc   =*/true,
                };
                ctx_compute_opt = ggml_init(params);
            }

            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef,
                                            (pos_ubatch * labels->ne[0] + labels_sparse[ilabel]) * sizeof(float),
                                            sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch) / n_ubatch + 1,
                         ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(ggml_opt_dataset_t      dataset,
                              ggml_opt_result_t       result_train,
                              ggml_opt_result_t       result_eval,
                              int64_t                 idata_split,
                              ggml_opt_epoch_callback callback_train,
                              ggml_opt_epoch_callback callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch, n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const int64_t  ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch       batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token> tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start  = ggml_time_us();
    int64_t ndata_in_loop = idata_split * ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train         = true;
        const int64_t  idata_in_loop = idata * ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx * sizeof(llama_token), labels_sparse.data(),
                                        idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch, callback_train, train, idata_in_loop,
                       ndata_in_loop, t_loop_start);
    }

    t_loop_start  = ggml_time_us();
    ndata_in_loop = (ndata - idata_split) * ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train         = false;
        const int64_t  idata_in_loop = (idata - idata_split) * ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx * sizeof(llama_token), labels_sparse.data(),
                                        idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch, callback_eval, train, idata_in_loop,
                       ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.gdn_replay                  =*/ false,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.type_s                      =*/ GGML_TYPE_F32,
        /*.moe_cache_mode              =*/ LLAMA_MOE_CACHE_MODE_UNSPECIFIED,
        /*.moe_prefetch                =*/ 0,
        /*.moe_cache_budget_mib        =*/ 0,
        /*.moe_skip_tail               =*/ 0,
        /*.moe_skip_mass               =*/ false,
        /*.moe_cache_size              =*/ 0,
        /*.moe_cache_cpu_share         =*/ 0.0f,
        /*.moe_draft_keep              =*/ -1,
        /*.moe_keep_map                =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.sj_kvarn_bits_k                =*/ 0,
        /*.sj_kvarn_bits_v                =*/ 0,
        /*.sj_kvarn_tail                  =*/ 4096,
        /*.sj_kvarn_sink                  =*/ 128,
        /*.sj_kvarn_body_type             =*/ GGML_TYPE_F32,
        /*.sj_kvarn_sink_type             =*/ GGML_TYPE_F16,
        /*.sj_kvarn_staging_type          =*/ GGML_TYPE_TQ6_0,
        /*.sj_kvarn_tail_max              =*/ 8192,
        /*.sj_kvarn_edge_layers           =*/ 0,
        /*.sj_kvarn_edge_bits_k           =*/ 4,
        /*.sj_kvarn_edge_bits_v           =*/ 4,
        /*.sj_kvarn_edge_body_type        =*/ GGML_TYPE_COUNT,
        /*.sj_kvarn_flush_chunk           =*/ 0,
        /*.kv_gpu_tokens                 =*/ 0,
        /*.sj_kvarn_transform             =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
        /*.draft_vocab_map             =*/ nullptr,
        /*.draft_vocab_hot             =*/ 0,
        /*.kv_stream_arena_mib         =*/ 0,
        /*.draft_attn_window           =*/ 0,
        /*.draft_attn_sink             =*/ 0,
        /*.n_ctx_seq_cap               =*/ 0,
        /*.draft_attn_window_max       =*/ 0,
        /*.n_parallel                  =*/ 0,
        /*.fit_margin_free_mib         =*/ 0,
        /*.dspine_pipe_mode            =*/ -1,
    };

    return result;
}

llama_context * llama_init_from_model(llama_model * model, llama_context_params params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if (model->arch == LLM_ARCH_QWEN4EXP && model->hparams.indexer_top_k > 0) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for Qwen4 QSA attention\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: Qwen4 QSA sparse attention requires flash_attn to be enabled (-fa on / auto; cannot run with -fa off)\n", __func__);
            return nullptr;
        }
    }

    if (params.type_s != GGML_TYPE_F32 && params.type_s != GGML_TYPE_BF16 && params.type_s != GGML_TYPE_F16 &&
        params.type_s != GGML_TYPE_Q8_0) {
        LLAMA_LOG_ERROR("%s: recurrent state cache type %s is not supported (f32, bf16, f16, q8_0)\n", __func__, ggml_type_name(params.type_s));
        return nullptr;
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__,
                        ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (params.type_k == GGML_TYPE_TURBO2_0) {
        LLAMA_LOG_ERROR("%s: turbo2 is a V-only cache type; pick a different K cache type (q8_0, turbo4, turbo5, turbo6)\n", __func__);
        return nullptr;
    }

    // the adaptive tail is a SJ-KVaRN-only setting; the 8192 default must not block non-SJ-KVaRN caches
    if (params.sj_kvarn_tail_max > 0 && params.sj_kvarn_bits_k == 0 && params.sj_kvarn_bits_v == 0) {
        params.sj_kvarn_tail_max = 0;
    }

    // SJ-KVaRN region-aware cache: staged sink + tail, sealed low-bit body
    // tiered body: the edge tier (first/last sj_kvarn_edge_layers cache layers) resolves its codec by the same auto rule
    // (trellis only for a trellis-capable pair and only when the body codec is auto or trellis)
    if (params.sj_kvarn_edge_body_type == GGML_TYPE_COUNT) {
        const int pair = (params.sj_kvarn_edge_bits_k << 8) | params.sj_kvarn_edge_bits_v;
        const bool trellis_pair = pair == ((3 << 8) | 3) || pair == ((3 << 8) | 2) || pair == ((2 << 8) | 2);
        const bool trellis_ok = params.sj_kvarn_body_type == GGML_TYPE_COUNT || params.sj_kvarn_body_type == GGML_TYPE_I16;
        params.sj_kvarn_edge_body_type = (params.sj_kvarn_edge_layers > 0 && trellis_pair && trellis_ok) ? GGML_TYPE_I16 : GGML_TYPE_F32;
    }
    if (params.sj_kvarn_body_type == GGML_TYPE_COUNT) {
        // auto body codec: the trellis body (built-in trained codebooks) for the 3/3, 3/2 and 2/2 pairs, scalar records otherwise
        const int pair = (params.sj_kvarn_bits_k << 8) | params.sj_kvarn_bits_v;
        const bool trellis_pair = pair == ((3 << 8) | 3) || pair == ((3 << 8) | 2) || pair == ((2 << 8) | 2);
        params.sj_kvarn_body_type = trellis_pair ? GGML_TYPE_I16 : GGML_TYPE_F32;
    }
    if (params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0) {
        {
            const int pair = (params.sj_kvarn_bits_k << 8) | params.sj_kvarn_bits_v;
            const bool lower_pair = pair == ((4 << 8) | 3) || pair == ((3 << 8) | 3) || pair == ((4 << 8) | 2) || pair == ((2 << 8) | 4) || pair == ((3 << 8) | 2) || pair == ((2 << 8) | 2);
            const bool trellis    = params.sj_kvarn_body_type == GGML_TYPE_I16;
            // scalar bodies: 4/4 plus the lower-bit pairs; trellis bodies (sjkvarn4t / auto): 4/4, 3/3, 3/2 and 2/2 (a 4-bit side of a
            // low-bit pair would be read as scalar by the low-bit tile loader)
            const bool trellis_pair = pair == ((3 << 8) | 3) || pair == ((3 << 8) | 2) || pair == ((2 << 8) | 2);
            const bool ok = pair == ((4 << 8) | 4) || (lower_pair && (!trellis || trellis_pair));
            if (!ok) {
                LLAMA_LOG_ERROR("%s: SJ-KVaRN cache: unsupported K/V pair %d/%d for the %s body; supported pairs: %s\n",
                        __func__, params.sj_kvarn_bits_k, params.sj_kvarn_bits_v, trellis ? "trellis" : "scalar",
                        trellis ? "4/4, 3/3, 3/2, 2/2; use --sjkvarn-body-type sjkvarn4 for scalar 4/3, 4/2 or 2/4" : "4/4, 4/3, 3/3, 4/2, 2/4, 3/2, 2/2");
                return nullptr;
            }
        }
        if (params.sj_kvarn_edge_layers > 0) {
            const int pair = (params.sj_kvarn_edge_bits_k << 8) | params.sj_kvarn_edge_bits_v;
            const bool ok = pair == ((4 << 8) | 4) || pair == ((4 << 8) | 3) || pair == ((3 << 8) | 3) || pair == ((4 << 8) | 2) || pair == ((2 << 8) | 4) || pair == ((3 << 8) | 2) || pair == ((2 << 8) | 2);
            // audit 2026-10-03: an explicit I16 (trellis) edge tier is valid only where the main tier allows a trellis body (4/4, 3/3,
            // 3/2, 2/2); for 4/3, 4/2, 2/4 the 4-bit side would be sealed as sjkvarn4t and read as scalar nibbles by the low-bit loader
            const bool edge_trellis_ok = pair == ((4 << 8) | 4) || pair == ((3 << 8) | 3) || pair == ((3 << 8) | 2) || pair == ((2 << 8) | 2);
            if (params.sj_kvarn_edge_body_type == GGML_TYPE_I16 && !edge_trellis_ok) {
                LLAMA_LOG_ERROR("%s: SJ-KVaRN tiered body: a trellis edge tier needs a 4/4, 3/3, 3/2 or 2/2 edge pair (got %u/%u)\n",
                        __func__, params.sj_kvarn_edge_bits_k, params.sj_kvarn_edge_bits_v);
                return nullptr;
            }
            if (!ok || params.sj_kvarn_body_type == GGML_TYPE_TURBO4_0 || (params.sj_kvarn_edge_body_type != GGML_TYPE_F32 && params.sj_kvarn_edge_body_type != GGML_TYPE_I16)) {
                LLAMA_LOG_ERROR("%s: SJ-KVaRN tiered body: edge pair must be one of 4/4, 4/3, 3/3, 4/2, 2/4, 3/2, 2/2 (got %u/%u) and the body codec cannot be turbo4\n",
                        __func__, params.sj_kvarn_edge_bits_k, params.sj_kvarn_edge_bits_v);
                return nullptr;
            }
        }
        if (model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) {
            LLAMA_LOG_ERROR("%s: SJ-KVaRN cache does not support MLA models\n", __func__);
            return nullptr;
        }
        // INKKV (opt-in until gated): LLAMA_INKKV_RING=q8_0 keeps the Inkling SJ-KVaRN ring/tail (and sink) in q8_0
        // instead of the TQ6_0 ring + F16 sink default; unset or any other value keeps the default. An explicit F16
        // staging type is kept.
        if ((model->arch == LLM_ARCH_INKLING2 || model->arch == LLM_ARCH_INKLING2_LOOP) &&
                params.sj_kvarn_staging_type == GGML_TYPE_TQ6_0) {
            const char * e = getenv("LLAMA_INKKV_RING");
            if (e && std::string(e) == "q8_0") {
                params.sj_kvarn_staging_type = GGML_TYPE_Q8_0;
                params.sj_kvarn_sink_type    = GGML_TYPE_COUNT;
            }
        }
        if (llama_inkkv_kunrot_switch() && !llama_inkkv_kunrot_tq6_ring() && params.sj_kvarn_staging_type == GGML_TYPE_TQ6_0 &&
                (model->arch == LLM_ARCH_INKLING2 || model->arch == LLM_ARCH_INKLING2_LOOP)) {
            // INKKV candidate A: the TQ6 ring codes the rotated basis; an un-rotated K goes to a q8_0 ring (sink inherits)
            LLAMA_LOG_INFO("%s: LLAMA_INKKV_KUNROT: SJ-KVaRN staging tq6_0 -> q8_0 (K un-rotated)\n", __func__);
            params.sj_kvarn_staging_type = GGML_TYPE_Q8_0;
            params.sj_kvarn_sink_type    = GGML_TYPE_COUNT;
        }
        if (params.sj_kvarn_staging_type != GGML_TYPE_F16 && params.sj_kvarn_staging_type != GGML_TYPE_Q8_0 && params.sj_kvarn_staging_type != GGML_TYPE_TQ6_0) {
            LLAMA_LOG_ERROR("%s: SJ-KVaRN staging type must be f16, q8_0 or tq6_0\n", __func__);
            return nullptr;
        }
        if (params.sj_kvarn_body_type != GGML_TYPE_F32 && params.sj_kvarn_body_type != GGML_TYPE_TURBO4_0 && params.sj_kvarn_body_type != GGML_TYPE_I16) {
            LLAMA_LOG_ERROR("invalid sealed body codec\n");
            return nullptr;
        }
        if (params.sj_kvarn_sink_type != GGML_TYPE_COUNT && params.sj_kvarn_sink_type != GGML_TYPE_F16) {
            LLAMA_LOG_ERROR("%s: SJ-KVaRN sink type must inherit staging or be f16\n", __func__);
            return nullptr;
        }
        if (params.sj_kvarn_sink_type == GGML_TYPE_F16 && params.sj_kvarn_staging_type == GGML_TYPE_Q8_0) {
            LLAMA_LOG_ERROR("%s: independent F16 SJ-KVaRN sink requires TQ6 staging\n", __func__);
            return nullptr;
        }
        if (params.sj_kvarn_staging_type == GGML_TYPE_F16) {
            params.sj_kvarn_sink_type = GGML_TYPE_COUNT;
        }
        params.type_k = params.sj_kvarn_staging_type;
        params.type_v = params.sj_kvarn_staging_type;
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: SJ-KVaRN cache requires flash attention\n", __func__);
            return nullptr;
        }
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (params.sj_kvarn_tail_max != 0 && (params.sj_kvarn_tail_max < params.sj_kvarn_tail || params.sj_kvarn_tail_max % 128 != 0)) {
            LLAMA_LOG_ERROR("%s: SJ-KVaRN tail-max must be aligned to 128 and >= tail\n", __func__);
            return nullptr;
        }
        if (params.sj_kvarn_sink == 0 || params.sj_kvarn_sink % 64 != 0 || params.sj_kvarn_tail % 128 != 0) {
            LLAMA_LOG_ERROR("%s: SJ-KVaRN cache: sink must be a positive multiple of 64 and tail a multiple of 128 (got %u / %u)\n",
                    __func__, params.sj_kvarn_sink, params.sj_kvarn_tail);
            return nullptr;
        }
    }

    // LSA (opt-in, lossy): refuse, before anything is allocated, a cache LSA cannot serve or a sub-feature that would
    // silently do nothing on it (llama_lsa_check_cache); the edge tier of a tiered SJ-KVaRN body is checked too. MTP
    // draft contexts are not checked: the draft layer has no map, so LSA never runs there
    if (params.ctx_type != LLAMA_CONTEXT_TYPE_MTP) {
        const bool sj = params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0;
        std::string why = llama_lsa_check_cache(params.sj_kvarn_bits_k, params.sj_kvarn_bits_v, params.sj_kvarn_body_type,
                params.type_k, params.type_v);
        if (why.empty() && sj && params.sj_kvarn_edge_layers > 0) {
            why = llama_lsa_check_cache(params.sj_kvarn_edge_bits_k, params.sj_kvarn_edge_bits_v,
                    params.sj_kvarn_edge_body_type, params.type_k, params.type_v);
            if (!why.empty()) {
                why = "edge tier: " + why;
            }
        }
        if (why.empty() && sj && llama_lsa_cfg().mode != llama_lsa_config::OFF && model->hparams.swa_type != LLAMA_SWA_TYPE_NONE &&
                model->arch != LLM_ARCH_INKLING2 && model->arch != LLM_ARCH_INKLING2_LOOP && model->arch != LLM_ARCH_DFLASH) {
            // SJ on both iSWA halves: the SWA half is a bounded ring, and LSA-SJ assumes one cell per position
            why = "SJ-KVaRN on a sliding-window (iSWA) model";
        }
        if (why.empty()) {
            why = llama_lsa_check_streams(params.n_seq_max); // LLAMA_LSA_MULTI: stream = sequence id < 64
        }
        if (!why.empty()) {
            LLAMA_LOG_ERROR("%s: LSA refused for this KV cache: %s\n", __func__, why.c_str());
            return nullptr;
        }
    }
    // (after the LSA check, so a refusal reports the LSA reason first)
    if (params.sj_kvarn_bits_k > 0 || params.sj_kvarn_bits_v > 0) {
        const bool inkling = model->arch == LLM_ARCH_INKLING2 || model->arch == LLM_ARCH_INKLING2_LOOP ||
                (model->arch == LLM_ARCH_DFLASH && model->hparams.dspark_markov_rank > 0 && model->hparams.swa_type != LLAMA_SWA_TYPE_NONE);
        if (!inkling && model->hparams.n_layer_kv_from_start >= 0 &&
                (uint32_t) model->hparams.n_layer_kv_from_start < model->hparams.n_layer_all) {
            // KV-shared layers (Gemma 3n, Gemma 4 with shared_kv_layers > 0) reach the SJ-KVaRN attention path with no
            // K/V of their own; that path needs the layer's K/V
            LLAMA_LOG_ERROR("%s: SJ-KVaRN cache does not support KV-shared layers (%u of %u layers share KV)\n", __func__,
                    model->hparams.n_layer_all - (uint32_t) model->hparams.n_layer_kv_from_start, model->hparams.n_layer_all);
            return nullptr;
        }
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (!model->hparams.has_kv(il) || model->hparams.is_recr(il)) {
                continue;
            }
            if (inkling) {
                // INKKV: Inkling's SWA layers keep an F16 cache; the full-attention layers pack two 128-channel KV heads
                // into one 256-channel row (llama_kv_cache_iswa)
                if (model->hparams.is_swa(il)) {
                    continue;
                }
                if (model->hparams.n_embd_head_k(il) == 128 && model->hparams.n_embd_head_v(il) == 128 &&
                        model->hparams.n_head_kv(il) % 2 == 0) {
                    continue;
                }
            }
            const uint32_t D = model->hparams.n_embd_head_k(il);
            if ((D != 256 && D != 512) || model->hparams.n_embd_head_v(il) != D) {
                LLAMA_LOG_ERROR("%s: SJ-KVaRN cache requires equal 256- or 512-channel K/V heads (layer %u has %u/%u)\n", __func__,
                        il, D, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
            const bool edge = params.sj_kvarn_edge_layers > 0 &&
                    (il < params.sj_kvarn_edge_layers || il + params.sj_kvarn_edge_layers >= model->hparams.n_layer());
            if (D == 512 && ((edge ? params.sj_kvarn_edge_bits_k : params.sj_kvarn_bits_k) != 4 ||
                             (edge ? params.sj_kvarn_edge_bits_v : params.sj_kvarn_bits_v) != 4 ||
                             (edge ? params.sj_kvarn_edge_body_type : params.sj_kvarn_body_type) != GGML_TYPE_F32 ||
                             (params.sj_kvarn_transform && params.sj_kvarn_transform[0]))) {
                LLAMA_LOG_ERROR("%s: 512-channel SJ-KVaRN requires scalar K4/V4 and the standard rotation\n", __func__);
                return nullptr;
            }
        }
    }

    // TurboQuant cache types require flash attention — auto-enable if disabled
    if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED &&
        (params.type_k == GGML_TYPE_TURBO2_0 || params.type_k == GGML_TYPE_TURBO3_0 || params.type_k == GGML_TYPE_TURBO4_0 || params.type_k == GGML_TYPE_TQ6_0 || params.type_k == GGML_TYPE_TQ5_0 ||
         params.type_v == GGML_TYPE_TURBO2_0 || params.type_v == GGML_TYPE_TURBO3_0 || params.type_v == GGML_TYPE_TURBO4_0 || params.type_v == GGML_TYPE_TQ6_0 || params.type_v == GGML_TYPE_TQ5_0)) {
        LLAMA_LOG_WARN("%s: turbo cache types require flash_attn — enabling automatically\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }

    const bool fp8_cache = params.type_k == GGML_TYPE_F8_E4M3 || params.type_v == GGML_TYPE_F8_E4M3;
    // Direct cache consumers do not use the shared attention scaling helpers.
    if (fp8_cache && (model->hparams.is_mla() ||
            model->arch == LLM_ARCH_DEEPSEEK32 ||
            model->arch == LLM_ARCH_DEEPSEEK4 ||
            model->arch == LLM_ARCH_DEEPSEEK41 ||
            model->arch == LLM_ARCH_GLM_DSA ||
            model->arch == LLM_ARCH_GLM5_NEXT ||
            model->arch == LLM_ARCH_DOTS3NOTE ||
            model->arch == LLM_ARCH_MISTRAL_LARGE4 ||
            model->arch == LLM_ARCH_HY_V4 ||
            model->arch == LLM_ARCH_MINIMAX_M3 ||
            model->arch == LLM_ARCH_QWEN4EXP ||
            model->arch == LLM_ARCH_DFLASH)) {
        LLAMA_LOG_ERROR("%s: FP8 cache is not supported for architecture '%s'\n", __func__, llm_arch_name(model->arch));
        return nullptr;
    }

    if (fp8_cache) {
        for (uint32_t il = 0; il < model->hparams.n_layer_all; ++il) {
            if (!model->hparams.has_kv(il)) {
                continue;
            }

            for (ggml_tensor * scale : { model->layers[il].k_cache_s, model->layers[il].v_cache_s }) {
                if (!scale || !scale->data) {
                    continue;
                }

                float value;
                ggml_backend_tensor_get(scale, &value, 0, sizeof(value));
                if (!std::isfinite(value) || value == 0.0f) {
                    LLAMA_LOG_ERROR("%s: FP8 cache scale '%s' must be finite and nonzero\n", __func__, ggml_get_name(scale));
                    return nullptr;
                }
            }
        }
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        const bool k_is_turbo = (params.type_k == GGML_TYPE_TURBO2_0 ||
                                 params.type_k == GGML_TYPE_TURBO3_0 ||
                                 params.type_k == GGML_TYPE_TURBO4_0 ||
                                 params.type_k == GGML_TYPE_TQ6_0 || params.type_k == GGML_TYPE_TQ5_0);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            uint32_t head_k = model->hparams.n_embd_head_k(il);
            // Turbo types zero-pad heads to next multiple of 128 in llama-kv-cache.cpp
            if (k_is_turbo && head_k % 128 != 0) {
                head_k = ((head_k + 127) / 128) * 128;
            }
            if (head_k % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n", __func__,
                                ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        const bool v_is_turbo = (params.type_v == GGML_TYPE_TURBO2_0 ||
                                 params.type_v == GGML_TYPE_TURBO3_0 ||
                                 params.type_v == GGML_TYPE_TURBO4_0 ||
                                 params.type_v == GGML_TYPE_TQ6_0 || params.type_v == GGML_TYPE_TQ5_0);
        const bool is_mla = model->hparams.is_mla();
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            uint32_t head_v = model->hparams.n_embd_head_v(il);
            // Turbo types zero-pad; MLA has no separate V cache (V = view of K)
            if (v_is_turbo && !is_mla && head_v % 128 != 0) {
                head_v = ((head_v + 127) / 128) * 128;
            }
            if (head_v % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n", __func__,
                                ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

// TREE1SEQ: plain KV cache or supported hybrid GDN + plain KV cache (N1/N2)
ggml_backend_sched_t llama_context::get_tree_commit_sched(size_t min_nodes) {
    if (tree_commit_sched && tree_commit_sched_max_nodes >= min_nodes) {
        return tree_commit_sched.get();
    }
    const size_t cap = std::max<size_t>(min_nodes, 2048);
    tree_commit_sched.reset(ggml_backend_sched_new(
        backend_ptrs.data(),
        backend_buft.data(),
        backend_ptrs.size(),
        cap,
        /*parallel=*/ false,
        /*op_offload=*/ cparams.op_offload));
    tree_commit_sched_max_nodes = tree_commit_sched ? cap : 0;
    return tree_commit_sched.get();
}

const char * llama_tree1seq_unsupported(llama_context * ctx) {
    llama_memory_t mem = ctx ? ctx->get_memory() : nullptr;
    auto * kv  = dynamic_cast<llama_kv_cache *>(mem);
    auto * hyb = kv == nullptr ? dynamic_cast<llama_memory_hybrid *>(mem) : nullptr;
    if (kv == nullptr && hyb == nullptr) {
        return "the memory is neither a plain KV cache nor a supported hybrid GDN+KV cache (iSWA not handled)";
    }
    if (ctx->get_cparams().fused_kv_rows) {
        return "kv_rows (LLAMA_KV_ROWS=1: the KQ mask holds selected rows, not cells)";
    }
    return kv != nullptr ? kv->tree1seq_unsupported() : hyb->tree1seq_unsupported();
}

bool llama_tree1seq_set(llama_context * ctx, llama_seq_id seq, const int32_t * parent, int32_t n_cols) {
    llama_memory_t mem = ctx ? ctx->get_memory() : nullptr;
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        if (ctx->get_cparams().fused_kv_rows) {
            kv->tree1seq_arm(seq, nullptr, 0); // drops an earlier arm
            return false;
        }
        return kv->tree1seq_arm(seq, parent, n_cols);
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        if (ctx->get_cparams().fused_kv_rows) {
            return false; // kv_rows: see llama_tree1seq_unsupported
        }
        return hyb->tree1seq_arm(seq, parent, n_cols);
    }
    return false;
}

const char * llama_tree1seq_declined(llama_context * ctx, llama_seq_id seq) {
    llama_memory_t mem = ctx ? ctx->get_memory() : nullptr;
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        return kv->tree1seq_declined(seq);
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return hyb->get_mem_attn()->tree1seq_declined(seq);
    }
    return nullptr;
}

bool llama_tree1seq_commit(llama_context * ctx, llama_seq_id seq, const int32_t * path_cols, int32_t n) {
    llama_memory_t mem = ctx ? ctx->get_memory() : nullptr;
    if (ctx && mem) {
        ctx->synchronize(); // the verify graph is done before its rows move
    }
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        return kv->tree1seq_commit(seq, path_cols, n, ctx);
    }
    if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return hyb->tree1seq_commit(ctx, seq, path_cols, n);
    }
    return false;
}

int32_t llama_gdn_fold_ahead(llama_context * ctx, const llama_seq_id * seqs, int32_t n_seqs) {
    return ctx ? ctx->gdn_fold_ahead(seqs, n_seqs) : 0;
}

void llama_gdn_fold_wait(llama_context * ctx) {
    if (ctx) {
        ctx->gdn_fold_wait();
    }
}

size_t llama_model_rs_seq_bytes(const llama_model * model, ggml_type type_s, bool gdn_replay) {
    if (model == nullptr) {
        return 0;
    }
    const bool all = llm_arch_is_recurrent(model->arch);
    if (!all && !llm_arch_is_hybrid(model->arch)) {
        return 0;
    }
    const auto & hp = model->hparams;
    size_t bytes = 0;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (!all && !hp.is_recr(il)) {
            continue;
        }
        bytes += (size_t) hp.n_embd_r(il) * sizeof(float); // conv state rows are always F32
        if (hp.ple_conv_state() > 0 && hp.is_ple(il)) {
            bytes += (size_t) hp.ple_conv_state() * sizeof(float); // PLE conv rows share the (1 + n_rs_seq) layout
        }
        const uint32_t ingr = gdn_replay ? hp.n_embd_s_ingredient(il) : 0;
        bytes += ingr > 0 ? (size_t) ingr * sizeof(float) : ggml_row_size(all ? GGML_TYPE_F32 : type_s, hp.n_embd_s(il));
    }
    return bytes;
}

bool llama_gdn_replay_enabled(const llama_context * ctx) {
    return ctx != nullptr && ctx->is_gdn_replay();
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(llama_context * ctx, ggml_threadpool_t threadpool, ggml_threadpool_t threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

void llama_set_decode_phase(llama_context * ctx, enum llama_decode_phase phase) {
    ctx->set_decode_phase(phase);
}

void llama_set_next_decode_phase(llama_context * ctx, enum llama_decode_phase phase) {
    ctx->set_next_decode_phase(phase);
}

void llama_set_next_prompt_rows(llama_context * ctx, int32_t n_rows_after) {
    if (ctx) {
        ctx->set_next_prompt_rows(n_rows_after);
    }
}

void llama_set_decode_phase_async(llama_context * ctx, enum llama_decode_phase phase) {
    ctx->set_decode_phase_async(phase);
}

bool llama_prompt_warm_join(llama_context * ctx) {
    return ctx ? ctx->prompt_warm_join() : true;
}

bool llama_prompt_overlap_enabled(void) {
    return pp_overlap_on();
}

int32_t llama_moe_cache_decode_capacity(const llama_context * ctx) {
    const auto & model = ctx->get_model();
    const auto & hp = model.hparams;
    uint32_t routes = 0;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        routes = std::max(routes, hp.n_expert_used(il));
    }
    if (routes == 0) {
        return 0;
    }
    // Device tables are deliberately prepared only after a small decode reserves
    // its outputs. Their absence must not disable the budget needed to reach it.
    std::vector<int32_t> types;
    for (const auto & entry : model.tensors_by_name) {
        const auto * tensor = entry.second;
        if (entry.first.find("_exps") != std::string::npos && tensor->buffer &&
                ggml_backend_buffer_is_host(tensor->buffer) && tensor->ne[2] == hp.n_expert &&
                ggml_moe_cache_wtype_supported(tensor->type) &&
                std::find(types.begin(), types.end(), (int32_t) tensor->type) == types.end()) {
            types.push_back((int32_t) tensor->type);
        }
    }
    return ggml_backend_sched_moe_cache_decode_capacity(ctx->get_sched(), routes, types.data(), (int) types.size());
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_ubatch_abort_callback(llama_context * ctx, bool (*cb)(void * user), void * user) {
    ctx->ubatch_abort_cb      = cb;
    ctx->ubatch_abort_cb_user = cb ? user : nullptr;
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

// fork (INKCACHEUX): see llama-ext.h
void llama_context::moe_cache_request_end() {
    if (moe_cache) {
        moe_cache->request_end();
    }
    if (vram_ledger) {
        vram_ledger->log_summary("request_end");
    }
}

void llama_moe_cache_request_end(llama_context * ctx) {
    if (ctx) {
        ctx->moe_cache_request_end();
    }
}

void llama_synchronize(llama_context * ctx) {
    if (!ctx) {
        return;
    }
    if (!ctx->sync_held.load(std::memory_order_acquire) && !ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return;
    }
    ctx->synchronize();
}

void llama_synchronize_hold(llama_context * ctx, bool hold) {
    if (!ctx) {
        return;
    }
    if (hold) {
        if (!ctx->prompt_warm_join()) {
            LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
            return;
        }
        ctx->synchronize();
    }
    ctx->sync_held.store(hold, std::memory_order_release);
}

void llama_context::sched_release() {
    if (!sched || kv_stream_phase_arena.configured) {
        return;
    }

    // Hand the per-ubatch compute buffers back. Drain any in-flight GPU work,
    // detach borrowed/helper scratch and active KV loans, and drop captured
    // CUDA graphs before releasing the compute allocator's buffers.
    //
    // Nothing is lost: sched_reserve() runs at the top of both encode() and
    // decode(), so the next call rebuilds the graphs from the same worst-case
    // parameters. The caller only pays the reserve, not a reload.
    if (!prompt_warm_join()) {
        LLAMA_LOG_WARN("%s: prompt warm thread failed before releasing compute buffers\n", __func__);
        return;
    }
    synchronize();
    mtp_scratch_end();
    detach_compute_borrower();
    if (ub_loan_active) {
        ub_loan_end();
    }

    for (ggml_backend_t backend : backend_ptrs) {
        auto * dev = ggml_backend_get_device(backend);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            continue;
        }
        using reset_fn = bool (*)(ggml_backend_t);
        auto reset = (reset_fn) ggml_backend_reg_get_proc_address(
                ggml_backend_dev_backend_reg(dev), "ggml_backend_cuda_graph_reset");
        if (reset && !reset(backend)) {
            LLAMA_LOG_WARN("%s: could not reset CUDA graphs before releasing compute buffers\n", __func__);
            return;
        }
    }

    for (auto & res : gf_res_prev) {
        res.reset();
    }
    if (gf_res_reserve) {
        gf_res_reserve->reset();
    }
    gf_res_prev_active = nullptr;
    sched_need_reserve = true;

    if (!ggml_backend_sched_reset_compute(sched.get())) {
        LLAMA_LOG_WARN("%s: could not release the compute buffers\n", __func__);
        return;
    }

    LLAMA_LOG_INFO("%s: released the compute buffers\n", __func__);
}

void llama_sched_release(llama_context * ctx) {
    if (ctx) {
        ctx->sched_release();
    }
}

void llama_context::set_vram_reclaim(llama_vram_reclaim_cb cb, void * user_data) {
    vram_reclaim_cb = cb;
    vram_reclaim_ud = cb ? user_data : nullptr;
    vram_reclaim_log_rows = 0;
    if (cb) {
        ub_memo_want = 0; // a memo taken without the caller's memory in the picture is stale
    }
}

void llama_set_vram_reclaim(llama_context * ctx, llama_vram_reclaim_cb cb, void * user_data) {
    if (ctx) {
        ctx->set_vram_reclaim(cb, user_data);
    }
}

float * llama_get_logits(llama_context * ctx) {
    if (!ctx || !ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return nullptr;
    }
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    if (!ctx || (!ctx->sync_held.load(std::memory_order_acquire) && !ctx->prompt_warm_join())) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return nullptr;
    }
    // [SPLITOVL] after a windowed verify decode, wait only for the window that holds row i
    if (!ctx->split_overlap_wait_row(i)) {
        ctx->synchronize_read(); // [EXACTHEAD] reader
    }

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

bool llama_loopcd_is_active(const llama_context * ctx) {
    return ctx != nullptr && ctx->get_model().arch == LLM_ARCH_INKLING2_LOOP && llama_loopcd_logits_cfg().active;
}

void llama_loopcd_apply_ith(llama_context * ctx, int32_t i, bool is_thinking) {
    if (!llama_loopcd_is_active(ctx)) {
        return;
    }
    ctx->synchronize();
    ctx->apply_loopcd_ith(i, is_thinking);
}

float * llama_get_embeddings(llama_context * ctx) {
    if (!ctx || !ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return nullptr;
    }
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    if (!ctx || !ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return nullptr;
    }
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    if (!ctx || !ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return nullptr;
    }
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

bool llama_set_embeddings_nextn_dev(llama_context * ctx, bool value) {
    return ctx->set_embeddings_nextn_dev(value);
}

bool llama_set_embeddings_nextn_dev_cap(llama_context * ctx, int64_t max_batch_rows) {
    return ctx ? ctx->set_embeddings_nextn_dev_cap(max_batch_rows) : false;
}

int64_t llama_h_nextn_dev_batch_cap(const llama_context * ctx) {
    return ctx ? ctx->get_h_nextn_dev_batch_cap() : 0;
}

bool llama_h_nextn_dev_last_valid(const llama_context * ctx) {
    return ctx ? ctx->get_h_nextn_dev_last_valid() : false;
}

bool llama_get_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, float * out) {
    return ctx->get_h_nextn_rows(row0, n_rows, out);
}

bool llama_set_embeddings_nextn_rows(llama_context * ctx, int64_t row0, int64_t n_rows, const float * data) {
    return ctx->set_h_nextn_rows(row0, n_rows, data);
}

bool llama_copy_embeddings_nextn_dev(llama_context * ctx, int64_t dst_row, int64_t src_row, int64_t n_rows) {
    return ctx ? ctx->copy_h_nextn_dev(dst_row, src_row, n_rows) : false;
}

int64_t llama_h_nextn_dev_rows(const llama_context * ctx) {
    return ctx ? ctx->get_h_nextn_dev_rows() : 0;
}

bool llama_set_ctx_state_src(llama_context * ctx, llama_context * ctx_src) {
    return ctx->set_ctx_state_src(ctx_src);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

int32_t llama_layer_inp_dev_rows(const llama_context * ctx) {
    return ctx ? ctx->get_layer_inp_dev_rows() : 0;
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_dspark_walk(llama_context * ctx, int32_t n) {
    ctx->set_dspark_walk(n);
}

void llama_set_dspark_ids_out(llama_context * ctx, bool on) {
    ctx->set_dspark_ids_out(on);
}

void llama_set_dspark_sample(llama_context * ctx, int32_t k, float temp, const float * noise, size_t n) {
    ctx->set_dspark_sample(k, temp, noise, n);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

bool llama_model_supports_mtp_chain(const llama_model * model) {
    const char * enabled = std::getenv("LLAMA_MTP_QWEN4EXP_CHAIN");
    const bool qwen_on = (enabled && std::strcmp(enabled, "1") == 0) ||
        (llama_q4p_round_enabled() && !(enabled && std::strcmp(enabled, "0") == 0));
    return model != nullptr && (model->arch == LLM_ARCH_QWEN35 ||
            (model->arch == LLM_ARCH_QWEN4EXP && qwen_on));
}

bool llama_model_uses_shared_position_draft(const llama_model * model) {
    return model != nullptr && model->arch == LLM_ARCH_GEMMA4_ASSISTANT;
}

void llama_set_mtp_chain(llama_context * ctx, bool value) {
    ctx->set_mtp_chain(value);
}

void llama_set_mtp_chain_sampling(llama_context * ctx, int32_t top_k, float temp, float top_p, float min_p, const float * u, int32_t n_u) {
    ctx->set_mtp_chain_sampling(top_k, temp, top_p, min_p, u, n_u);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

enum ggml_type llama_get_kv_cache_type_k(const struct llama_context * ctx) {
    if (!ctx) {
        return GGML_TYPE_COUNT;
    }

    return ctx->get_kv_type_k();
}

enum ggml_type llama_get_kv_cache_type_v(const struct llama_context * ctx) {
    if (!ctx) {
        return GGML_TYPE_COUNT;
    }

    return ctx->get_kv_type_v();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    if (!ctx || !ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return nullptr;
    }
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    if (!ctx || !ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return nullptr;
    }
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

bool llama_release_embeddings_nextn(llama_context * ctx, int32_t first, int32_t count) {
    return ctx && ctx->release_embeddings_nextn(first, count);
}

bool llama_copy_embeddings_nextn(llama_context * ctx, float * dst, int32_t first, int32_t count) {
    if (!ctx) { return false; }
    ctx->synchronize();
    return ctx->copy_embeddings_nextn(dst, first, count);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    if (!ctx || !ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return nullptr;
    }
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

void llama_draft_vocab_observe(llama_context * ctx, const llama_token * toks, size_t n) {
    ctx->draft_vocab_observe(toks, n);
}

int32_t llama_draft_vocab_observe_live(llama_context * ctx, const llama_token * toks, size_t n) {
    return ctx->draft_vocab_observe_live(toks, n);
}

int32_t llama_draft_vocab_refresh(llama_context * ctx) {
    return ctx->draft_vocab_refresh();
}

int32_t llama_draft_vocab_reset(llama_context * ctx) {
    return ctx->draft_vocab_reset();
}

int32_t llama_draft_vocab_n_hot(const llama_context * ctx) {
    return ctx->draft_vocab_n_hot();
}

size_t llama_draft_vocab_n_candidates(const llama_context * ctx) {
    return ctx->draft_vocab_n_candidates();
}

float llama_draft_vocab_coverage(llama_context * ctx, const llama_token * toks, size_t n) {
    return ctx->draft_vocab_coverage(toks, n);
}

bool llama_draft_vocab_set_bypass(llama_context * ctx, bool bypass) {
    return ctx->draft_vocab_set_bypass(bypass);
}

bool llama_draft_vocab_bypassed(const llama_context * ctx) {
    return ctx->draft_vocab_bypassed();
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_read(); // [EXACTHEAD] reader

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_read(); // [EXACTHEAD] reader

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_read(); // [EXACTHEAD] reader

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_read(); // [EXACTHEAD] reader

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_read(); // [EXACTHEAD] reader

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_read(); // [EXACTHEAD] reader

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize_read(); // [EXACTHEAD] reader

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

llama_bookkeep_context_perf llama_perf_bookkeep_context(const llama_context * ctx) {
    llama_bookkeep_context_perf result;
    auto * perf = ctx ? llama_bookkeep_context_bucket(ctx->get_cparams().ctx_type) : nullptr;
    if (perf) {
        result.bucket          = ctx->get_cparams().ctx_type == LLAMA_CONTEXT_TYPE_MTP ? 1 : 0;
        result.sync_calls      = perf->sync_calls.load(std::memory_order_relaxed);
        result.sync_host_us    = perf->sync_host_us.load(std::memory_order_relaxed);
        result.copy_calls      = perf->copy_calls.load(std::memory_order_relaxed);
        result.copy_bytes      = perf->copy_bytes.load(std::memory_order_relaxed);
        result.copy_host_us    = perf->copy_host_us.load(std::memory_order_relaxed);
        result.release_calls   = perf->release_calls.load(std::memory_order_relaxed);
        result.release_host_us = perf->release_host_us.load(std::memory_order_relaxed);
        result.memory_init_layout_host_us = perf->memory_init_layout_host_us.load(std::memory_order_relaxed);
        result.graph_prepare_host_us      = perf->graph_prepare_host_us.load(std::memory_order_relaxed);
        result.set_inputs_host_us         = perf->set_inputs_host_us.load(std::memory_order_relaxed);
        result.peer_sync_host_us          = perf->peer_sync_host_us.load(std::memory_order_relaxed);
        result.graph_submit_host_us       = perf->graph_submit_host_us.load(std::memory_order_relaxed);
        result.graph_rebuild_calls        = perf->graph_rebuild_calls.load(std::memory_order_relaxed);
        result.graph_reuse_calls          = perf->graph_reuse_calls.load(std::memory_order_relaxed);
        for (size_t i = 0; i < perf->backend_submit.size(); ++i) {
            result.backend_submit[i] = perf->backend_submit[i].load(std::memory_order_relaxed);
        }
    }
    return result;
}

llama_sampler_output llama_get_sampler_output_ith(llama_context * ctx, int32_t idx) {
    ctx->synchronize_read(); // [EXACTHEAD] reader

    return ctx->get_sampler_output_ith(idx);
}

bool llama_context::get_logits_row_on_demand(int32_t idx, float * dst, int32_t n_vocab_req) {
    synchronize_read();
    output_reorder();

    const int32_t n_vocab = (int32_t) model.vocab.n_tokens();
    if (!dst || n_vocab_req != n_vocab) {
        return false;
    }

    int64_t j = -1;
    try {
        j = output_resolve_row(idx);
    } catch (const std::exception &) {
        return false;
    }

    std::lock_guard<std::mutex> lk(last_logits.fb_mtx);

    if ((size_t) j < last_logits.host_copied.size() && last_logits.host_copied[(size_t) j] && logits.data != nullptr) {
        std::memcpy(dst, logits.data + j * n_vocab, (size_t) n_vocab * sizeof(float));
        return true;
    }

    if (last_logits.snap_tensor != nullptr && last_logits.snap_backend != nullptr &&
            last_logits.snap_tensor->buffer != nullptr && last_logits.snap_tensor->data != nullptr &&
            (size_t) j < last_logits.gpu_row.size() && last_logits.gpu_row[(size_t) j] >= 0) {
        const int32_t gpu_row = last_logits.gpu_row[(size_t) j];
        const size_t  offset  = (size_t) gpu_row * last_logits.snap_tensor->nb[1];
        ggml_backend_tensor_get(last_logits.snap_tensor, dst, offset, (size_t) n_vocab * sizeof(float));
        return true;
    }

    if (logits.data != nullptr && sampling.samplers.empty()) {
        std::memcpy(dst, logits.data + j * n_vocab, (size_t) n_vocab * sizeof(float));
        return true;
    }

    return false;
}

bool llama_context::sample_row_masked_gpu(
                 int32_t   idx,
          const uint32_t * bitmask,
                 int32_t   n_words,
    const llama_logit_bias * biases,
                  size_t   n_biases,
           const int32_t * pen_ids,
           const int32_t * pen_counts,
                 int32_t   n_pen,
                   float   pen_repeat,
                   float   pen_freq,
                   float   pen_present,
                 int32_t   top_k,
             llama_token * out_ids,
                   float * out_logits,
                 int32_t * out_count) {
    synchronize_read();
    output_reorder();

    const int32_t n_vocab = (int32_t) model.vocab.n_tokens();
    if (!bitmask || n_words < (n_vocab + 31) / 32 || !out_ids || !out_count || top_k < 0 || top_k > 64) {
        return false;
    }
    if (top_k > 0 && !out_logits) {
        return false;
    }

    int64_t j = -1;
    try {
        j = output_resolve_row(idx);
    } catch (const std::exception &) {
        return false;
    }

    std::lock_guard<std::mutex> lk(last_logits.fb_mtx);

    if (last_logits.snap_tensor == nullptr || last_logits.snap_backend == nullptr ||
            last_logits.snap_tensor->buffer == nullptr || last_logits.snap_tensor->data == nullptr ||
            (size_t) j >= last_logits.gpu_row.size() || last_logits.gpu_row[(size_t) j] < 0) {
        return false;
    }
    ggml_backend_buffer_t src_buf = last_logits.snap_tensor->buffer;

    const int32_t gpu_row = last_logits.gpu_row[(size_t) j];
    const int32_t want_k  = std::min<int32_t>(top_k, n_vocab);
    const int32_t want_nb = (int32_t) n_biases;
    const int32_t want_cp = n_pen > 0 ? std::max<int32_t>(64, std::max<int32_t>(n_pen, last_logits.fb_cap_pen)) : 0;

    const bool need_rebuild =
        last_logits.fb_gf       == nullptr ||
        last_logits.fb_backend  != last_logits.snap_backend ||
        last_logits.fb_n_vocab  != n_vocab ||
        last_logits.fb_n_biases != want_nb ||
        (n_pen > 0)             != (last_logits.fb_cap_pen > 0) ||
        (n_pen > last_logits.fb_cap_pen) ||
        last_logits.fb_top_k    != want_k;

    if (need_rebuild) {
        last_logits.fb_gf = nullptr;
        constexpr size_t max_nodes = 64;
        struct ggml_init_params gparams = {
            /*.mem_size   =*/ max_nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(max_nodes, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_new { ggml_init(gparams) };
        if (!ctx_new) {
            return false;
        }
        auto * gctx = ctx_new.get();
        auto * gf   = ggml_new_graph_custom(gctx, max_nodes, false);

        ggml_tensor * row_alias = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, n_vocab, 1);
        ggml_set_name(row_alias, "toolsamp_fb_row");
        row_alias->buffer = src_buf;
        row_alias->data   = (char *) last_logits.snap_tensor->data + (size_t) gpu_row * last_logits.snap_tensor->nb[1];

        ggml_tensor * t_bm = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, (n_vocab + 31) / 32, 1);
        ggml_set_name(t_bm, "toolsamp_fb_bitmask");
        ggml_set_input(t_bm);

        ggml_tensor * cur = ggml_sampler_grammar_bitmask(gctx, row_alias, t_bm);
        ggml_set_name(cur, "toolsamp_fb_masked");

        ggml_tensor * t_bvals = nullptr;
        ggml_tensor * t_bidxs = nullptr;
        if (want_nb > 0) {
            t_bvals = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 1, want_nb);
            ggml_set_name(t_bvals, "toolsamp_fb_bias_vals");
            ggml_set_input(t_bvals);

            t_bidxs = ggml_new_tensor_1d(gctx, GGML_TYPE_I32, want_nb);
            ggml_set_name(t_bidxs, "toolsamp_fb_bias_idxs");
            ggml_set_input(t_bidxs);

            ggml_tensor * brow = ggml_fill(gctx, ggml_new_tensor_2d(gctx, GGML_TYPE_F32, 1, n_vocab), 0.0f);
            brow = ggml_set_rows(gctx, brow, t_bvals, t_bidxs);
            cur  = ggml_add(gctx, cur, ggml_reshape_2d(gctx, brow, n_vocab, 1));
        }

        ggml_tensor * t_pmeta = nullptr;
        ggml_tensor * t_pbase = nullptr;
        ggml_tensor * t_pnode = nullptr;
        if (want_cp > 0) {
            t_pmeta = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 4, 1);
            ggml_set_name(t_pmeta, "toolsamp_fb_pen_meta");
            ggml_set_input(t_pmeta);

            t_pbase = ggml_new_tensor_2d(gctx, GGML_TYPE_I32, 2, want_cp);
            ggml_set_name(t_pbase, "toolsamp_fb_pen_base");
            ggml_set_input(t_pbase);

            t_pnode = ggml_sampler_penalties_rows(gctx, cur, t_pmeta, t_pbase, pen_repeat, pen_freq, pen_present);
            ggml_set_name(t_pnode, "toolsamp_fb_pen_out");
            cur = t_pnode;
        }

        ggml_tensor * t_oids  = nullptr;
        ggml_tensor * t_ovals = nullptr;
        if (want_k == 0) {
            t_oids = ggml_argmax(gctx, cur);
            ggml_set_name(t_oids, "toolsamp_fb_argmax");
            ggml_set_output(t_oids);
            ggml_build_forward_expand(gf, t_oids);
        } else {
            t_oids = ggml_top_k(gctx, cur, want_k);
            ggml_set_name(t_oids, "toolsamp_fb_topk_ids");
            ggml_set_output(t_oids);

            ggml_tensor * cur_rows = ggml_reshape_2d(gctx, cur, 1, n_vocab);
            ggml_tensor * idx_1d   = ggml_reshape_1d(gctx, t_oids, want_k);
            t_ovals = ggml_get_rows(gctx, cur_rows, idx_1d);
            ggml_set_name(t_ovals, "toolsamp_fb_topk_vals");
            ggml_set_output(t_ovals);

            ggml_build_forward_expand(gf, t_oids);
            ggml_build_forward_expand(gf, t_ovals);
        }

        auto * dev = ggml_backend_get_device(last_logits.snap_backend);
        if (dev != nullptr) {
            for (int ni = 0; ni < ggml_graph_n_nodes(gf); ++ni) {
                if (!ggml_backend_dev_supports_op(dev, ggml_graph_node(gf, ni))) {
                    return false;
                }
            }
        }

        ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(last_logits.snap_backend);
        if (!last_logits.fb_allocr || last_logits.fb_backend != last_logits.snap_backend) {
            last_logits.fb_allocr.reset(ggml_gallocr_new(buft));
        }
        if (!last_logits.fb_allocr || !ggml_gallocr_alloc_graph(last_logits.fb_allocr.get(), gf)) {
            return false;
        }

        last_logits.fb_ctx       = std::move(ctx_new);
        last_logits.fb_backend   = last_logits.snap_backend;
        last_logits.fb_n_vocab   = n_vocab;
        last_logits.fb_n_biases  = want_nb;
        last_logits.fb_cap_pen   = want_cp;
        last_logits.fb_top_k     = want_k;
        last_logits.fb_row_alias = row_alias;
        last_logits.fb_bitmask   = t_bm;
        last_logits.fb_bias_vals = t_bvals;
        last_logits.fb_bias_idxs = t_bidxs;
        last_logits.fb_pen_meta  = t_pmeta;
        last_logits.fb_pen_base  = t_pbase;
        last_logits.fb_pen_node  = t_pnode;
        last_logits.fb_out_ids   = t_oids;
        last_logits.fb_out_vals  = t_ovals;
        last_logits.fb_gf        = gf;
    }

    // Point row alias directly at the owned GPU logits snapshot row (zero D2H copy!)
    last_logits.fb_row_alias->buffer = src_buf;
    last_logits.fb_row_alias->data   = (char *) last_logits.snap_tensor->data + (size_t) gpu_row * last_logits.snap_tensor->nb[1];

    const int32_t req_words = (n_vocab + 31) / 32;
    ggml_backend_tensor_set(last_logits.fb_bitmask, bitmask, 0, (size_t) req_words * sizeof(uint32_t));

    if (want_nb > 0) {
        std::vector<float>   bvals((size_t) want_nb);
        std::vector<int32_t> bidxs((size_t) want_nb);
        for (int32_t i = 0; i < want_nb; ++i) {
            bvals[(size_t) i] = biases[i].bias;
            bidxs[(size_t) i] = biases[i].token;
        }
        ggml_backend_tensor_set(last_logits.fb_bias_vals, bvals.data(), 0, (size_t) want_nb * sizeof(float));
        ggml_backend_tensor_set(last_logits.fb_bias_idxs, bidxs.data(), 0, (size_t) want_nb * sizeof(int32_t));
    }

    if (last_logits.fb_pen_node != nullptr) {
        std::memcpy(&last_logits.fb_pen_node->op_params[1], &pen_repeat,  sizeof(float));
        std::memcpy(&last_logits.fb_pen_node->op_params[2], &pen_freq,    sizeof(float));
        std::memcpy(&last_logits.fb_pen_node->op_params[3], &pen_present, sizeof(float));

        const int32_t meta[4] = { -1, -1, -1, n_pen };
        ggml_backend_tensor_set(last_logits.fb_pen_meta, meta, 0, sizeof(meta));
        if (n_pen > 0) {
            std::vector<int32_t> base((size_t) n_pen * 2);
            for (int32_t i = 0; i < n_pen; ++i) {
                base[(size_t) i * 2 + 0] = pen_ids[i];
                base[(size_t) i * 2 + 1] = pen_counts[i];
            }
            ggml_backend_tensor_set(last_logits.fb_pen_base, base.data(), 0, (size_t) n_pen * 2 * sizeof(int32_t));
        }
    }

    if (ggml_backend_graph_compute(last_logits.snap_backend, last_logits.fb_gf) != GGML_STATUS_SUCCESS) {
        return false;
    }

    if (want_k == 0) {
        int32_t best_id = 0;
        ggml_backend_tensor_get(last_logits.fb_out_ids, &best_id, 0, sizeof(int32_t));
        out_ids[0] = best_id;
        *out_count = 1;
    } else {
        ggml_backend_tensor_get(last_logits.fb_out_ids,  out_ids,    0, (size_t) want_k * sizeof(int32_t));
        ggml_backend_tensor_get(last_logits.fb_out_vals, out_logits, 0, (size_t) want_k * sizeof(float));
        *out_count = want_k;
    }
    return true;
}

bool llama_context_sample_row_masked_gpu(
        struct llama_context * ctx,
                     int32_t   idx,
              const uint32_t * bitmask,
                     int32_t   n_words,
        const llama_logit_bias * biases,
                      size_t   n_biases,
               const int32_t * pen_ids,
               const int32_t * pen_counts,
                     int32_t   n_pen,
                       float   pen_repeat,
                       float   pen_freq,
                       float   pen_present,
                     int32_t   top_k,
                 llama_token * out_ids,
                       float * out_logits,
                     int32_t * out_count) {
    if (!ctx) {
        return false;
    }
    return ctx->sample_row_masked_gpu(
        idx, bitmask, n_words, biases, n_biases,
        pen_ids, pen_counts, n_pen, pen_repeat, pen_freq, pen_present,
        top_k, out_ids, out_logits, out_count);
}

bool llama_context_get_logits_row_on_demand(
        struct llama_context * ctx,
                     int32_t   idx,
                       float * dst,
                     int32_t   n_vocab) {
    if (!ctx) {
        return false;
    }
    return ctx->get_logits_row_on_demand(idx, dst, n_vocab);
}

struct ggml_cgraph * llama_graph_reserve(struct llama_context * ctx,
                                         uint32_t               n_tokens,
                                         uint32_t               n_seqs,
                                         uint32_t               n_outputs) {
    auto                     memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(llama_context *       ctx,
                                llama_adapter_lora ** adapters,
                                size_t                n_adapters,
                                float *               scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(llama_context * ctx,
                               const float *   data,
                               size_t          len,
                               int32_t         n_embd,
                               int32_t         il_start,
                               int32_t         il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(llama_memory_t mem,
                         llama_seq_id   seq_id_src,
                         llama_seq_id   seq_id_dst,
                         llama_pos      p0,
                         llama_pos      p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

// fork: finish the queued memory work (cross-stream KV copies, shifts) now instead of at the next decode, and wait for
// the device, so the source sequence may change afterwards. Only called by opt-in server paths (LLAMA_CACHE_BORROW).
bool llama_memory_update(llama_context * ctx) {
    if (!ctx) { return false; }
    bool success = false;
    try {
        ctx->memory_update(false, &success);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: %s\n", __func__, err.what());
        success = false;
    }
    ctx->synchronize();
    return success;
}

void llama_memory_seq_keep(llama_memory_t mem, llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(llama_memory_t mem, llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(llama_memory_t mem, llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(llama_memory_t mem, llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

// llama state API

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx,
                           const char *    path_session,
                           llama_token *   tokens_out,
                           size_t          n_token_capacity,
                           size_t *        n_token_count_out) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return false;
    }
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context *     ctx,
                           const char *        path_session,
                           const llama_token * tokens,
                           size_t              n_token_count) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return false;
    }
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->ckpt_async_finish(); // [CKPTASYNC] the caller may resize or swap a destination next
    return ctx->state_seq_get_size(seq_id, flags & ~LLAMA_STATE_SEQ_FLAGS_ASYNC);
}

void llama_state_seq_flush(llama_context * ctx) {
    if (ctx) {
        if (!ctx->prompt_warm_join()) {
            LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
            return;
        }
        ctx->ckpt_async_finish();
    }
}

size_t llama_state_seq_get_data_ext(llama_context *       ctx,
                                    uint8_t *             dst,
                                    size_t                size,
                                    llama_seq_id          seq_id,
                                    llama_state_seq_flags flags) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    const bool async = (flags & LLAMA_STATE_SEQ_FLAGS_ASYNC) != 0;
    flags &= ~LLAMA_STATE_SEQ_FLAGS_ASYNC;
    if (async && llama_context::ckpt_async_enabled()) {
        if (const size_t n = ctx->state_seq_get_data_async(seq_id, dst, size, flags)) {
            return n;
        }
    }
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}

int32_t llama_state_seq_capture_arm(llama_context * ctx, llama_seq_id seq_id, const llama_pos * n_tokens, int32_t n) {
    return ctx->capture_arm(seq_id, n_tokens, n);
}

int32_t llama_state_seq_capture_min_tail(llama_context * ctx) {
    return ctx->capture_min_tail();
}

size_t llama_state_seq_capture_size(llama_context * ctx) {
    return ctx->capture_size();
}

bool llama_state_seq_capture_select(llama_context * ctx, int32_t k, llama_pos * pos_min, llama_pos * pos_max) {
    return ctx->capture_select(k, pos_min, pos_max);
}

size_t llama_state_seq_set_data_ext(llama_context *       ctx,
                                    const uint8_t *       src,
                                    size_t                size,
                                    llama_seq_id          seq_id,
                                    llama_state_seq_flags flags) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_set_data_upto(llama_context *       ctx,
                                     const uint8_t *       src,
                                     size_t                size,
                                     llama_seq_id          seq_id,
                                     llama_state_seq_flags flags,
                                     llama_pos             pos_end) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->synchronize();

    // only a plain top-level KV cache can drop the tail without desynchronizing a paired SWA/recurrent/indexer cache
    const bool plain_kv = dynamic_cast<const llama_kv_cache *>(ctx->get_memory()) != nullptr;
    llama_kv_state_read_pos_end_scope scope(seq_id >= 0 && plain_kv && (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) == 0 ? pos_end : 0);
    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context *     ctx,
                                 const char *        filepath,
                                 llama_seq_id        seq_id,
                                 const llama_token * tokens,
                                 size_t              n_token_count) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx,
                                 const char *    filepath,
                                 llama_seq_id    dest_seq_id,
                                 llama_token *   tokens_out,
                                 size_t          n_token_capacity,
                                 size_t *        n_token_count_out) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_save_file_ext(llama_context *       ctx,
                                     const char *          filepath,
                                     llama_seq_id          seq_id,
                                     const llama_token *   tokens,
                                     size_t                n_token_count,
                                     llama_state_seq_flags flags) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file_ext(llama_context *       ctx,
                                     const char *          filepath,
                                     llama_seq_id          dest_seq_id,
                                     llama_token *         tokens_out,
                                     size_t                n_token_capacity,
                                     size_t *              n_token_count_out,
                                     llama_state_seq_flags flags) {
    if (!ctx->prompt_warm_join()) {
        LLAMA_LOG_ERROR("%s: expert cache refill failed\n", __func__);
        return 0;
    }
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    gdn_fold_wait(); // [FOLDAHEAD]
    static const bool reuse_enabled = [] {
        const char * value = std::getenv("LLAMA_MTP_COMPAT_REUSE");
        return value && std::strcmp(value, "1") == 0; // opt-in until gated (PR #51 proposes default on)
    }();
    if (reuse_enabled && cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
            !cparams.training && !cparams.embeddings && !cparams.mtp_chain && !ple_pf &&
            llama_batch_compat::can_reuse_mtp(batch_inp, cparams.n_batch, model.hparams.n_embd_nextn())) {
        if (!mtp_compat_reuse) {
            mtp_compat_reuse = std::make_unique<llama_batch_ext>(this);
            LLAMA_LOG_INFO("%s: bounded MTP catch-up compatibility reuse enabled\n", __func__);
        }
        // The compatibility vectors are read only on the host by decode/allocr.
        // balloc owns a deep copy before any graph input upload, and graph/memory
        // snapshots own their separate llama_ubatch::data. No GPU fence is needed
        // to clear this independent translation buffer after the prior call.
        llama_batch_compat::reset(*mtp_compat_reuse, batch_inp);
        return decode(*mtp_compat_reuse);
    }
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(llama_context * ctx, llama_batch batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(llama_context * ctx, llama_batch batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                   __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval,
                   1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
                   __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval,
                   1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms),
                   (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
    ctx->perf_print_gdn_state_dst(__func__);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(struct llama_context *  ctx,
                     ggml_opt_dataset_t      dataset,
                     ggml_opt_result_t       result_train,
                     ggml_opt_result_t       result_eval,
                     int64_t                 idata_split,
                     ggml_opt_epoch_callback callback_train,
                     ggml_opt_epoch_callback callback_eval) {
    ctx->opt_epoch(dataset, result_train, result_eval, idata_split, callback_train, callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}

void llama_context::ple_pf_init() {
    if (!ple_pf_tried) {
        ple_pf_tried = true;
        ple_pf = llama_ple_prefetch::create(model, cparams.n_ubatch);
    }
}

void llama_context::ple_pf_hint(const llama_token * tokens, size_t n, llama_pos pos0) {
    if (cparams.ctx_type == LLAMA_CONTEXT_TYPE_MTP) {
        return;
    }
    ple_pf_init();
    if (ple_pf) {
        ple_pf->hint(tokens, n, pos0);
    }
}

void llama_ple_prefetch_hint(llama_context * ctx, const llama_token * tokens, int32_t n_tokens, llama_pos pos0) {
    if (ctx && tokens && n_tokens > 0) {
        ctx->ple_pf_hint(tokens, (size_t) n_tokens, pos0);
    }
}
