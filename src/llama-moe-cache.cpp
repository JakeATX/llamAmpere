#include "llama-moe-cache.h"
#include "llama-moe-bucket.h"
#include "llama-ext.h"
#include "llama-moe-kvtail.h"
#include "llama-kv-moe-lend.h"
#include "llama-moe-cache-policy.h"
#include "llama-moe-warmboot-profile.h"
#include "llama-moe-ramlock.h"
#include "llama-moe-reserve.h"
#include "llama-moe-prefetch.h"

#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"
#include "llama-ink-host.h"
#include "llama-moe-nvme.h"
#include "llama-moe-ram-tier.h"
#include "llama-moe-onegraph.h"
#include "llama-moe-og-exact.h"
#include "llama-moe-og-cpu-split.h"
#include "llama-moe-cache-lru.h"
#include "llama-moe-cache-pack.h"
#include "llama-moe-cache-code-det.h"
#include "llama-moe-idle-prefetch.h"
#include "llama-compact-draft-moe.h"
#include "llama-batch.h"
#include "ggml-h2d-budget.h"
#include "ggml-defaults.h"
#include "../ggml/src/ggml-backend-impl.h" // [EP2] ggml_backend_is_meta, ggml_backend_meta_simple_backend, ggml_backend_meta_mirrored_simple_tensor

#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

// A FITQ blob holds one record per expert, each with its own code, at offsets from a table at the start of the blob: nb[2] is
// not an expert's size and a bank made from the tensor's shape is not large enough. Neither the cache nor the streamer takes them.
// A real FITQ expert cache would need per-expert record sizes, slots sized for the largest record, a table in the bank
// that is rewritten when residency changes, and kernels that accept records of different codes placed in any order.
static bool llama_moe_cache_decline_fitq(const ggml_tensor * t) {
    if (!ggml_type_is_fitq(t->type)) {
        return false;
    }
    static std::once_flag logged;
    std::call_once(logged, []() {
        LLAMA_LOG_INFO("llama_moe_cache: FITQ expert tensors are not cached or streamed; experts kept in host memory run on the CPU\n");
    });
    return true;
}

// gate, up, down or gate_up, down (for B2 / N-bucket split layers, each bucket b in [0, bucket_count())
// is resolved independently so models with multiple buckets on host cache all of them).
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts_bucket(const llama_layer & layer, int bucket_idx) {
    std::vector<ggml_tensor *> res;
    if (layer.has_moe_bucket_split()) {
        if (bucket_idx < 0 || bucket_idx >= layer.bucket_count()) {
            return res;
        }
        for (ggml_tensor * t : { layer.bucket_gate_up(bucket_idx), layer.bucket_gate(bucket_idx),
                                 layer.bucket_up(bucket_idx), layer.bucket_down(bucket_idx) }) {
            if (t != nullptr) {
                if (ggml_type_is_exl3_nt(t->type) || llama_moe_cache_decline_fitq(t)) {
                    return {};
                }
                res.push_back(t);
            }
        }
        return res;
    }
    if (bucket_idx != 0) {
        return res;
    }
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            if (ggml_type_is_exl3_nt(t->type) || llama_moe_cache_decline_fitq(t)) {
                return {};
            }
            res.push_back(t);
        }
    }
    return res;
}

// Both switches are OFF when unset (gate pending), so LLAMA_DEFAULTS=legacy is the old path without a check here. A default flip
// must return !ggml_defaults_legacy() when unset and move the row in common/arch-defaults.cpp from "watch" to a legacy_off row.
// LLAMA_MOE_CACHE_TIGHT_PACK=1 changes which experts are resident. It is token-exact only with the prior bonus 0
// (--moe-cache-prior 0) and the CPU split 0 (GGML_MOE_CPU_SPLIT=0): both make the output depend on residency.
static bool llama_moe_cache_tight_pack_enabled() {
    static const bool on = llama_moe_cache_switch_on(getenv("LLAMA_MOE_CACHE_TIGHT_PACK"));
    return on;
}

static bool llama_moe_cache_verify_d2d_enabled() {
    static const bool on = llama_moe_cache_switch_on(getenv("LLAMA_MOE_VERIFY_D2D_PROMOTE"));
    return on;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

// Verify ordinary backend MUL_MAT_ID supports this layer's bank geometry before reserving VRAM banks,
// matching build_moe_cache_slots() so unsupported expert layouts (e.g. *_U2_512) are not cached dead.
static bool llama_moe_cache_backend_supports_layer(
        ggml_backend_t backend,
        const llama_layer & layer,
        const std::vector<ggml_tensor *> & experts,
        int32_t n_expert_used) {
    if (!backend || experts.empty() || n_expert_used <= 0) {
        return false;
    }
    const ggml_init_params params = {
        /*.mem_size   =*/ (experts.size() * 4 + 2) * ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx0(ggml_init(params));
    if (!ctx0) {
        return false;
    }
    const int64_t n_slots = std::max<int64_t>(1, n_expert_used);
    ggml_tensor * ids = ggml_new_tensor_2d(ctx0.get(), GGML_TYPE_I32, n_expert_used, 1);
    for (const ggml_tensor * t : experts) {
        ggml_tensor * probe_w = ggml_new_tensor_3d(ctx0.get(), t->type, t->ne[0], t->ne[1], n_slots);
        ggml_tensor * b = ggml_new_tensor_3d(ctx0.get(), GGML_TYPE_F32, t->ne[0],
                t == layer.ffn_down_exps ? n_expert_used : 1, 1);
        ggml_tensor * op = ggml_mul_mat_id(ctx0.get(), probe_w, b, ids);
        if (!ggml_backend_supports_op(backend, op)) {
            return false;
        }
    }
    return true;
}

}

// fork (INKSMALL2): bytes of host-resident experts the cache could hold, each looped (shared) layer counted once.
// Used by the context to size the cache when --moe-cache-mib is not given. 0 = no layer keeps all experts on the host.
size_t llama_moe_cache_host_expert_bytes(const llama_model & model, llama_moe_cache_layer_scope scope) {
    if (model.hparams.n_expert == 0) {
        return 0;
    }
    const size_t n_trunk = model.hparams.n_layer();
    size_t total = 0;
    std::vector<std::vector<ggml_tensor *>> seen;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        if (scope == LLAMA_MOE_CACHE_SCOPE_TRUNK_ONLY && il >= n_trunk) {
            continue;
        }
        if (scope == LLAMA_MOE_CACHE_SCOPE_MTP_ONLY && il < n_trunk) {
            continue;
        }
        const auto & layer = model.layers[il];
        for (int b = 0; b < (layer.has_moe_bucket_split() ? layer.bucket_count() : 1); ++b) {
            auto experts = llama_moe_cache_layer_experts_bucket(layer, b);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight) ||
                std::find(seen.begin(), seen.end(), experts) != seen.end()) {
                continue;
            }
            seen.push_back(experts);
            for (const ggml_tensor * t : experts) {
                total += t->nb[1] * t->ne[1] * t->ne[2];
            }
        }
    }
    return total;
}

size_t llama_moe_cache_single_expert_bytes(const llama_model & model, llama_moe_cache_layer_scope scope) {
    if (model.hparams.n_expert == 0) {
        return 0;
    }
    const size_t n_trunk = model.hparams.n_layer();
    for (size_t il = 0; il < model.layers.size(); ++il) {
        if (scope == LLAMA_MOE_CACHE_SCOPE_TRUNK_ONLY && il >= n_trunk) {
            continue;
        }
        if (scope == LLAMA_MOE_CACHE_SCOPE_MTP_ONLY && il < n_trunk) {
            continue;
        }
        const auto & layer = model.layers[il];
        for (int b = 0; b < (layer.has_moe_bucket_split() ? layer.bucket_count() : 1); ++b) {
            auto experts = llama_moe_cache_layer_experts_bucket(layer, b);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            size_t one = 0;
            for (const ggml_tensor * t : experts) {
                one += t->nb[1] * t->ne[1];
            }
            if (one > 0) {
                return one;
            }
        }
    }
    return 0;
}

static bool llama_moe_cache_is_host_weight_with_data(const ggml_tensor * t) {
    return t->data != nullptr && llama_moe_cache_is_host_weight(t);
}

void llama_moe_cache_host_expert_bytes_by_dev(
        const llama_layer * layers,
        size_t n_layers,
        const size_t * layer_dev_idx,
        const uint8_t * selected_layers,
        size_t n_selected,
        size_t n_devices,
        size_t * out_dev_host_bytes) {
    if (out_dev_host_bytes == nullptr || n_devices == 0) {
        return;
    }
    std::fill_n(out_dev_host_bytes, n_devices, size_t{0});
    if (layers == nullptr || layer_dev_idx == nullptr || n_layers == 0) {
        return;
    }
    std::set<const void *> seen_host_ptrs;
    for (size_t il = 0; il < n_layers; ++il) {
        if (selected_layers != nullptr && (il >= n_selected || selected_layers[il] == 0)) {
            continue;
        }
        const size_t di = layer_dev_idx[il];
        if (di >= n_devices) {
            continue;
        }
        const auto & ly = layers[il];
        for (int b = 0; b < (ly.has_moe_bucket_split() ? ly.bucket_count() : 1); ++b) {
            const auto exps = llama_moe_cache_layer_experts_bucket(ly, b);
            if (exps.empty() || !std::all_of(exps.begin(), exps.end(), llama_moe_cache_is_host_weight_with_data)) {
                continue;
            }
            for (const ggml_tensor * w : exps) {
                if (seen_host_ptrs.insert(w->data).second) {
                    out_dev_host_bytes[di] += w->nb[1] * w->ne[1] * w->ne[2];
                }
            }
        }
    }
}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        size_t host_bytes = 0; // host experts of the layers it caches
        size_t free_bytes = 0; // free VRAM snapshot at init (0 if unknown or dry-run)
        size_t budget     = 0; // resolved byte budget for this device
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
        bool elastic = false; // fork (PLOAN): buf is a VMM buffer whose pages can be unmapped

        // [CACHE-PRIOR] persistent non-elastic context/buffer for [n_expert] F32 router prior tensors
        // (kept separate from ctx/buf so resize(), suspend()/resume(), and KVTAIL can never invalidate or unmap them)
        ggml_context_ptr prior_ctx;
        ggml_backend_buffer_ptr prior_buf;
        size_t prior_buf_size = 0;

        // 2-slot pinned host staging for async prior_bias uploads (LLAMA_MOE_PRIOR_ASYNC_UPLOAD, default ON)
        ggml_backend_buffer_t prior_stage_buf[2]     = { nullptr, nullptr };
        ggml_backend_event_t  prior_stage_ev[2]      = { nullptr, nullptr };
        bool                  prior_stage_pending[2] = { false, false };
        int                   prior_stage_slot       = 0;
        size_t                prior_stage_cap        = 0;
        bool                  prior_stage_failed     = false;

        // per-device ONEGRAPH worker scratch (each GPU worker accesses only its own device's layers)
        std::vector<int32_t> og_ids;
        std::vector<moe_cache_lru::fill> og_fills, og_cpu;
        void * og_ram_stage       = nullptr; // pinned ONEGRAPH staging buffer (only when tiny ram_tier has <64 slots/pool)
        size_t og_ram_stage_bytes = 0;
        struct ram_stage_tag {
            const void * ptr    = nullptr;
            int32_t      layer  = -1;
            int32_t      proj   = -1;
            int32_t      expert = -1;
            size_t       bytes  = 0;
        };
        std::vector<ram_stage_tag> og_ram_stage_tags;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        int32_t n_canon = 0;              // layers that own their experts (looped layers reuse a canonical layer's)
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        std::vector<size_t> slot_bytes;   // [INKTSPLIT] per ref tensor: bytes of one slot on a device (dev_expert_bytes)
        size_t host_bytes = 0;
        int32_t max_n_expert  = 0;        // max experts per layer across layers in this group (LRU key stride)
        int32_t max_slots_cap = 0;        // sum of canonical layer expert counts (or (ne+1)/2 for EP2)
        int32_t n_slots = 0;
        int32_t nw_busy = 0;
        moe_cache_lru lru;
        moe_cache_lru::policy_snapshot verify_pre_snap; // Blocker #7: pre-round policy snapshot for accepted-only verify reconciliation
        std::vector<int32_t> verify_vstage_key;         // [n_vstage] LRU key currently residing in bank slot n_slots + vi (-1 = empty/invalid)
        int32_t verify_vstage_cursor = 0;               // ring cursor across layers sharing this group's vstage tail
        void clear_verify_vstage() {
            std::fill(verify_vstage_key.begin(), verify_vstage_key.end(), -1);
            verify_vstage_cursor = 0;
        }
        // [EP2] per-card disjoint LRUs (GPU 0: even experts, GPU 1: odd experts) & static uncached pass map
        moe_cache_lru ep2_lru[2];
        std::vector<std::vector<int32_t>> ep2_slot_maps[2];
        ggml_tensor * ep2_pass_map = nullptr;
        bool has_bucket_split = false;
        // [PP-CACHE-FILL] in-flight multi-projection empty-slot reservations during large-batch prefill
        std::vector<int32_t> pp_slot_of;     // [layers.size() * n_expert], -1 if unreserved (allocated lazily)
        std::vector<uint8_t> pp_mask_of;     // [layers.size() * n_expert], bitmask of filled projections ip
        std::vector<int32_t> pp_active_keys; // keys currently reserved awaiting remaining projections
        llama_moe_belady_table belady;       // LLAMA_MOE_BELADY_LOOKAHEAD next-use hints of lru / ep2_lru
    };

    struct layer {
        int32_t ig = -1;                    // -1 if the layer is not cached
        int32_t n_expert = 0;               // logical expert count of this layer's cached bucket (<= group::max_n_expert)
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
        ggml_tensor * decode_weights = nullptr; // [SSD-SKIP] decode router weights [1, n_used, n_tokens] (null on prompts)
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
    };

    // [XBYTE] (LLAMA_SPEC_XBYTE=1, default off): decode lookups (<= 8 rows) split by row index. A row is charged the
    // experts it selects that are not resident before the lookup and not already selected by an earlier row of the same
    // lookup (row 0 = the real token, rows 1.. = draft rows), i.e. the extra experts that row makes the step copy.
    // Counted before plan() changes anything; workers add, the drafter reads deltas after its decode synchronized.
    static constexpr int32_t xbyte_rows = 8;
    const bool xbyte_on = [] {
        const char * e = getenv("LLAMA_SPEC_XBYTE");
        return e != nullptr && strcmp(e, "1") == 0;
    }();
    struct xbyte_row {
        std::atomic<uint64_t> misses{0};
        std::atomic<uint64_t> bytes{0};
        std::atomic<uint64_t> lookups{0};
    };
    xbyte_row xbyte_stats[xbyte_rows];

    // fork (INKOFFLOAD / MOE-RAM-TIER): LLAMA_MOE_CACHE_MAX_BATCH raises the largest ubatch that runs through the cache
    // (default 32; 512 when the bounded hot-expert RAM tier is active on non-EP2 so 33..512-token prompts stay on
    // O_DIRECT reads. Under EP2, sched_copy_experts already uses O_DIRECT ram_tier + GPU-local D2D cache reuse, so
    // keeping max_batch = 32 preserves VRAM cache residency and avoids copy_ep2 thrash/races on 512-row prompt chunks).
    const int64_t max_batch = [] {
        const char * env = getenv("LLAMA_MOE_CACHE_MAX_BATCH");
        const bool ep2_env = getenv("LLAMA_DSV41_EP2") != nullptr && atoi(getenv("LLAMA_DSV41_EP2")) != 0;
        const long long def = (!ep2_env && llama_moe_ram_tier_global() != nullptr) ? 512 : 32;
        const long long v = env ? atoll(env) : def;
        return (int64_t) std::max(1LL, std::min(v, 65536LL));
    }();

    int32_t n_expert_used;
    size_t  n_model_layers = 0;
    size_t  n_target_layers = 0;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    // [PP-CACHE-FILL] Populate empty MoE cache slots during large-batch prefill on multi-GPU layer split
    // (fill-only, never evicts). Fixes severe PCIe re-upload slowdown when B1 is single-GPU only.
    // Kill switch: LLAMA_MOE_CACHE_PP_FILL=0 (or LLAMA_DEFAULTS=legacy); =1 forces ON even on 1 GPU.
    const int pp_fill_env = [] {
        const char * e = getenv("LLAMA_MOE_CACHE_PP_FILL");
        return e && e[0] ? (atoi(e) != 0 ? 1 : 0) : -1;
    }();
    bool   pp_fill_logged   = false;
    size_t stats_pp_filled  = 0;
    size_t stats_pp_fill_b  = 0;
    size_t stats_pp_discard = 0;
    std::atomic<size_t> pp_pending_total{0};

    bool pp_fill_enabled() const {
        if (pp_fill_env >= 0) {
            return pp_fill_env != 0;
        }
        return !ggml_defaults_legacy() && devices.size() > 1;
    }

    // [PP-DIRECT] Direct in-place VRAM-cache reads for 100%-resident layers during large-batch prefill
    // (> max_batch). Eliminates copy_experts() VRAM->VRAM D2D copies, input_cpy staging, and ids D2H syncs
    // with zero eviction and zero LRU mutation. Kill switch: LLAMA_MOE_CACHE_PP_DIRECT=0 (or LLAMA_DEFAULTS=legacy).
    mutable std::atomic<bool>     pp_direct_logged{false};
    mutable std::atomic<uint64_t> stats_pp_direct_hits{0};

    bool pp_direct_enabled() const {
        return llama_moe_reserve::mgpu_pp_direct_enabled(devices.size());
    }

    bool pp_direct_eligible() const {
        return pp_direct_enabled() && !is_suspended && !is_partial && !tsplit && !ep2 &&
                !cpu_tier_on && !stage_on && !round_on && !nowait_on && !det_on &&
                ram_tier == nullptr && nvme == nullptr && !kvtail.armed() &&
                trace == nullptr && ramlock == nullptr;
    }

    bool pp_direct_layer_ready(int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
        if (!pp_direct_eligible() || il < 0 || il >= (int32_t) layers.size()) {
            return false;
        }
        const layer & l = layers[il];
        if (l.ig < 0 || l.slot_map == nullptr) {
            return false;
        }
        const group & g = groups[l.ig];
        if (g.n_slots <= 0 || g.lru.n_slots != g.n_slots || g.lru.n_dead != 0 ||
                g.banks.empty() || g.banks[0] == nullptr ||
                l.slot_map->ne[1] < g.lru.exp_limit(canon[il])) {
            return false;
        }
        if (!llama_moe_cache_pp_direct_bounds_ok(g.banks[0]->ne[2], n_tokens, std::max<int64_t>(n_expert_used, this->n_expert_used), max_batch)) {
            return false;
        }
        llama_moe_og * dev_og = og_for_dev(g.id);
        std::unique_lock<std::mutex> og_lock;
        if (dev_og != nullptr) {
            og_lock = std::unique_lock<std::mutex>(dev_og->mu);
        }
        return g.n_slots > 0 && g.lru.n_slots == g.n_slots && g.lru.n_dead == 0 &&
                g.lru.layer_all_resident(canon[il]);
    }

    bool pp_direct_all_ready(int64_t n_tokens, int64_t n_expert_used) const {
        if (n_tokens <= max_batch || !pp_direct_eligible() ||
                pp_pending_total.load(std::memory_order_acquire) != 0) {
            return false;
        }
        for (const auto & kv : layer_of) {
            if (kv.second.second) {
                return false; // CPU-split expert layer is not eligible for pipelined PP-DIRECT
            }
        }
        bool any_layer = false;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots <= 0 || g.lru.n_slots != g.n_slots || g.lru.n_dead != 0 ||
                    g.banks.empty() || g.banks[0] == nullptr) {
                return false;
            }
            if (!llama_moe_cache_pp_direct_bounds_ok(
                    g.banks[0]->ne[2], n_tokens, std::max<int64_t>(n_expert_used, this->n_expert_used), max_batch)) {
                return false;
            }
            llama_moe_og * dev_og = og_for_dev(g.id);
            std::unique_lock<std::mutex> og_lock;
            if (dev_og != nullptr) {
                og_lock = std::unique_lock<std::mutex>(dev_og->mu);
            }
            if (g.n_slots <= 0 || g.lru.n_slots != g.n_slots || g.lru.n_dead != 0 ||
                    !g.pp_active_keys.empty()) {
                return false;
            }
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                const int32_t ci = canon[il];
                if (l.slot_map == nullptr || l.slot_map->ne[1] < g.lru.exp_limit(ci) ||
                        !g.lru.layer_all_resident(ci)) {
                    return false;
                }
                any_layer = true;
            }
        }
        for (const layer & l : layers) {
            if (l.ig < 0 && !l.experts.empty()) {
                return false;
            }
        }
        return any_layer;
    }

    std::string pp_direct_not_ready_reason(int64_t n_tokens, int64_t n_expert_used) const {
        if (n_tokens <= max_batch) {
            return "n_tokens=" + std::to_string(n_tokens) + " <= max_batch=" + std::to_string(max_batch);
        }
        if (!pp_direct_eligible()) {
            return "pp_direct_eligible=false";
        }
        const size_t pending = pp_pending_total.load(std::memory_order_acquire);
        if (pending != 0) {
            return "pp_pending_total=" + std::to_string(pending);
        }
        for (const auto & kv : layer_of) {
            if (kv.second.second) {
                return "CPU-split layer " + std::to_string(kv.second.first);
            }
        }
        bool any_layer = false;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots <= 0 || g.lru.n_slots != g.n_slots || g.lru.n_dead != 0 ||
                    g.banks.empty() || g.banks[0] == nullptr) {
                return "group " + std::to_string(ig) + " invalid (n_slots=" + std::to_string(g.n_slots) +
                       ", n_dead=" + std::to_string(g.lru.n_dead) + ")";
            }
            if (!llama_moe_cache_pp_direct_bounds_ok(
                    g.banks[0]->ne[2], n_tokens, std::max<int64_t>(n_expert_used, this->n_expert_used), max_batch)) {
                return "group " + std::to_string(ig) + " pp_direct_bounds_ok=false (bank_ne2=" +
                       std::to_string(g.banks[0]->ne[2]) + ", n_tokens=" + std::to_string(n_tokens) + ")";
            }
            llama_moe_og * dev_og = og_for_dev(g.id);
            std::unique_lock<std::mutex> og_lock;
            if (dev_og != nullptr) {
                og_lock = std::unique_lock<std::mutex>(dev_og->mu);
            }
            if (g.n_slots <= 0 || g.lru.n_slots != g.n_slots || g.lru.n_dead != 0) {
                return "group " + std::to_string(ig) + " invalid under lock (n_dead=" + std::to_string(g.lru.n_dead) + ")";
            }
            if (!g.pp_active_keys.empty()) {
                return "group " + std::to_string(ig) + " pp_active_keys=" + std::to_string(g.pp_active_keys.size());
            }
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                const int32_t ci = canon[il];
                const int32_t lim = g.lru.exp_limit(ci);
                if (l.slot_map == nullptr || l.slot_map->ne[1] < lim) {
                    return "layer " + std::to_string(il) + " missing slot_map";
                }
                if (!g.lru.layer_all_resident(ci)) {
                    int32_t present = 0;
                    const int32_t * slots = g.lru.slot_map[ci];
                    for (int32_t e = 0; e < lim; ++e) {
                        if (slots != nullptr && slots[e] >= 0 && slots[e] < g.lru.n_slots) {
                            present++;
                        }
                    }
                    return "layer " + std::to_string(il) + " incomplete: " + std::to_string(present) + "/" +
                           std::to_string(lim) + " (missing=" +
                           std::to_string(lim - present) + ", group=" + std::to_string(ig) +
                           ", g_n_slots=" + std::to_string(g.n_slots) + ")";
                }
                any_layer = true;
            }
        }
        for (size_t il = 0; il < layers.size(); ++il) {
            if (layers[il].ig < 0 && !layers[il].experts.empty()) {
                return "layer " + std::to_string(il) + " uncached";
            }
        }
        return any_layer ? std::string() : std::string("no cached MoE layers");
    }

    bool pp_direct_backfill_missing(int64_t n_tokens, int64_t n_expert_used) {
        if (n_tokens <= max_batch || !pp_direct_eligible() || !pp_fill_enabled()) {
            return false;
        }
        auto group_full_cap_ok = [&](size_t ig, std::vector<int32_t> & canon_layers) -> bool {
            const group & g = groups[ig];
            if (g.id < 0 || (size_t) g.id >= devices.size() || devices[g.id].backend == nullptr) {
                return false;
            }
            if (g.n_slots <= 0 || g.lru.n_slots != g.n_slots || g.lru.n_dead != 0 ||
                    g.lru.n_expert <= 0 || g.banks.empty() || g.banks[0] == nullptr) {
                return false;
            }
            if (!llama_moe_cache_pp_direct_bounds_ok(
                    g.banks[0]->ne[2], n_tokens, std::max<int64_t>(n_expert_used, this->n_expert_used), max_batch)) {
                return false;
            }
            canon_layers.clear();
            for (int32_t il : g.layers) {
                if (il < 0 || (size_t) il >= layers.size()) {
                    return false;
                }
                const layer & l = layers[il];
                const int32_t ci = canon[il];
                if (l.slot_map == nullptr || l.slot_map->ne[1] < g.lru.exp_limit(ci)) {
                    return false;
                }
                canon_layers.push_back(ci);
            }
            std::sort(canon_layers.begin(), canon_layers.end());
            canon_layers.erase(std::unique(canon_layers.begin(), canon_layers.end()), canon_layers.end());
            if (canon_layers.empty()) {
                return false;
            }
            int64_t need_slots = 0;
            for (int32_t ci : canon_layers) {
                need_slots += (int64_t) g.lru.exp_limit(ci);
            }
            if ((int64_t) g.n_slots < need_slots) {
                static std::atomic<bool> short_logged{false};
                if (!short_logged.exchange(true, std::memory_order_relaxed)) {
                    LLAMA_LOG_WARN("llama_moe_cache: [PP-DIRECT-BACKFILL] skipped: group %zu short of full capacity (g_n_slots=%d < needed=%lld, n_canon=%zu, max_n_expert=%d)\n",
                            ig, g.n_slots, (long long) need_slots, canon_layers.size(), g.lru.n_expert);
                }
                return false;
            }
            for (int32_t ci : canon_layers) {
                const layer & cl = layers[ci];
                const int32_t lim = g.lru.exp_limit(ci);
                if (cl.experts.empty() || cl.experts.size() > 8 || cl.experts.size() != g.banks.size()) {
                    return false;
                }
                for (size_t ip = 0; ip < cl.experts.size(); ++ip) {
                    const ggml_tensor * w = cl.experts[ip];
                    const ggml_tensor * bank = g.banks[ip];
                    if (w == nullptr || w->data == nullptr || w->buffer == nullptr ||
                            !ggml_backend_buffer_is_host(w->buffer) ||
                            bank == nullptr || bank->data == nullptr ||
                            w->type != bank->type || w->ne[0] != bank->ne[0] || w->ne[1] != bank->ne[1] ||
                            w->ne[2] < lim ||
                            w->nb[0] != bank->nb[0] || w->nb[1] != bank->nb[1] || w->nb[2] < bank->nb[2]) {
                        return false; // nb[2] may be larger: the arena stores gate, up and down of an expert side by side
                    }
                }
            }
            return true;
        };

        // Fast read-only eligibility & already-resident check (zero quiesce / zero sync in steady state).
        for (const auto & kv : layer_of) {
            if (kv.second.second) {
                return false;
            }
        }
        for (const layer & l : layers) {
            if (l.ig < 0 && !l.experts.empty()) {
                return false;
            }
        }
        bool any_layer = false;
        bool need_fill = pp_pending_total.load(std::memory_order_acquire) != 0;
        std::vector<std::vector<int32_t>> all_canon(groups.size());
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (!group_full_cap_ok(ig, all_canon[ig])) {
                return false;
            }
            any_layer = true;
            const group & g = groups[ig];
            llama_moe_og * dev_og = og_for_dev(g.id);
            std::unique_lock<std::mutex> og_lock;
            if (dev_og != nullptr) {
                og_lock = std::unique_lock<std::mutex>(dev_og->mu);
            }
            if (!g.pp_active_keys.empty()) {
                need_fill = true;
                continue;
            }
            for (int32_t ci : all_canon[ig]) {
                if (!g.lru.layer_all_resident(ci)) {
                    need_fill = true;
                    break;
                }
            }
        }
        if (!any_layer) {
            return false;
        }
        if (!need_fill) {
            return true;
        }

        if (prefetch) {
            prefetch->wait();
        }
        // Hold all device ONEGRAPH locks in ascending device order (quiesces workers, pauses prefetch, marks dirty).
        og_guard og = og_hold(true);
        if (!pp_direct_eligible() || !pp_fill_enabled()) {
            return false;
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (!group_full_cap_ok(ig, all_canon[ig])) {
                return false;
            }
        }

        // Sync every GPU device once before discarding pending slots or writing empty bank slots.
        std::vector<bool> dev_synced(devices.size(), false);
        for (const group & g : groups) {
            if (!dev_synced[(size_t) g.id]) {
                ggml_backend_synchronize(devices[g.id].backend);
                dev_synced[(size_t) g.id] = true;
            }
        }
        for (group & g : groups) {
            pp_fill_discard_pending_group(g);
        }

        struct backfill_run {
            size_t  ig;
            int32_t ci;
            int32_t e0;
            int32_t s0;
            int32_t n;
        };
        std::vector<backfill_run> runs;
        std::vector<std::pair<size_t, int32_t>> popped;
        std::vector<bool> dev_touched(devices.size(), false);
        size_t n_filled = 0;
        size_t n_bytes  = 0;
        size_t n_layers_filled = 0;

        auto rollback_popped = [&]() {
            for (size_t i = popped.size(); i > 0; --i) {
                groups[popped[i - 1].first].lru.push_empty_slot(popped[i - 1].second);
            }
            popped.clear();
        };

        // Pass 1: pop empty slots for all missing experts before submitting any DMA.
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            for (int32_t ci : all_canon[ig]) {
                const int32_t * slots = g.lru.slot_map[ci];
                if (slots == nullptr) {
                    rollback_popped();
                    return false;
                }
                std::vector<std::pair<int32_t, int32_t>> todo;
                const int32_t lim = g.lru.exp_limit(ci);
                for (int32_t e = 0; e < lim; ++e) {
                    if (slots[e] != g.lru.empty) {
                        continue;
                    }
                    const int32_t s = g.lru.pop_empty_slot();
                    if (s < 0) {
                        LLAMA_LOG_WARN("llama_moe_cache: [PP-DIRECT-BACKFILL] aborted: no empty slot for layer %d expert %d (group %zu)\n",
                                ci, e, ig);
                        rollback_popped();
                        return false;
                    }
                    popped.emplace_back(ig, s);
                    todo.emplace_back(e, s);
                }
                if (todo.empty()) {
                    continue;
                }
                n_layers_filled++;
                for (size_t i = 0; i < todo.size(); ) {
                    const int32_t e0 = todo[i].first;
                    const int32_t s0 = todo[i].second;
                    int32_t n = 1;
                    while (i + (size_t) n < todo.size() &&
                            todo[i + (size_t) n].first == e0 + n &&
                            todo[i + (size_t) n].second == s0 + n) {
                        n++;
                    }
                    runs.push_back({ ig, ci, e0, s0, n });
                    i += (size_t) n;
                }
            }
        }
        if (runs.empty()) {
            return true;
        }

        // Pass 2: submit coalesced H2D uploads per group stream (GPU0 and GPU1 overlap when host weights are pinned).
        for (const backfill_run & r : runs) {
            group & g = groups[r.ig];
            const layer & cl = layers[r.ci];
            ggml_backend_t be = devices[g.id].backend;
            dev_touched[(size_t) g.id] = true;
            for (size_t ip = 0; ip < cl.experts.size(); ++ip) {
                const ggml_tensor * w = cl.experts[ip];
                ggml_tensor * bank = g.banks[ip];
                const size_t expert_size = bank->nb[2];
                const size_t copy_bytes  = (size_t) r.n * expert_size;
                const uint8_t * src = (const uint8_t *) w->data + (size_t) r.e0 * w->nb[2];
                if (w->nb[2] == expert_size) {
                    ggml_backend_tensor_set_async(be, bank, src, (size_t) r.s0 * expert_size, copy_bytes);
                } else {
                    ggml_backend_tensor_set_2d_async(be, bank, src, (size_t) r.s0 * expert_size, expert_size, (size_t) r.n,
                            expert_size, w->nb[2]);
                }
                n_bytes += copy_bytes;
            }
        }
        // Wait for every touched GPU DMA to finish strictly before exposing slot_map entries.
        for (size_t id = 0; id < devices.size(); ++id) {
            if (dev_touched[id] && devices[id].backend != nullptr) {
                ggml_backend_synchronize(devices[id].backend);
            }
        }
        // Pass 3: commit all filled slots into g.lru / slot_map.
        for (const backfill_run & r : runs) {
            group & g = groups[r.ig];
            for (int32_t k = 0; k < r.n; ++k) {
                g.lru.commit_empty_slot(r.s0 + k, r.ci, r.e0 + k);
                n_filled++;
            }
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu);
            stats_pp_filled += n_filled;
            stats_pp_fill_b += n_bytes;
        }
        prior_dirty_all = true;
        slot_invariant_check("pp_direct_backfill");
        LLAMA_LOG_WARN("llama_moe_cache: [PP-DIRECT-BACKFILL] filled %zu missing experts (%.1f MiB) across %zu layers for 100%% residency (cold=0; LLAMA_MOE_CACHE_PP_FILL=0 or LLAMA_MOE_CACHE_PP_DIRECT=0 disables)\n",
                n_filled, n_bytes / 1048576.0, n_layers_filled);
        return true;
    }

    uint64_t pp_direct_sig(int64_t n_tokens, int64_t n_expert_used) const {
        if (n_tokens <= max_batch || !pp_direct_eligible()) {
            return 0;
        }
        const bool exact_mask = layers.size() <= 63;
        uint64_t sig = exact_mask ? 0ULL : 14695981039346656037ULL;
        bool any_ready = false;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots <= 0 || g.lru.n_slots != g.n_slots || g.lru.n_dead != 0 ||
                    g.banks.empty() || g.banks[0] == nullptr) {
                continue;
            }
            if (!llama_moe_cache_pp_direct_bounds_ok(g.banks[0]->ne[2], n_tokens, std::max<int64_t>(n_expert_used, this->n_expert_used), max_batch)) {
                continue;
            }
            llama_moe_og * dev_og = og_for_dev(g.id);
            std::unique_lock<std::mutex> og_lock;
            if (dev_og != nullptr) {
                og_lock = std::unique_lock<std::mutex>(dev_og->mu);
            }
            if (g.n_slots <= 0 || g.lru.n_slots != g.n_slots || g.lru.n_dead != 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                const layer & l = layers[il];
                const int32_t ci = canon[il];
                const bool ready = l.slot_map != nullptr && l.slot_map->ne[1] >= g.lru.exp_limit(ci) &&
                        g.lru.layer_all_resident(ci);
                if (exact_mask) {
                    if (ready) {
                        sig |= (1ULL << il);
                        any_ready = true;
                    }
                } else {
                    sig ^= (uint64_t) (il + 1) * (ready ? 0x9e3779b97f4a7c15ULL : 0x517cc1b727220a95ULL);
                    sig *= 1099511628211ULL;
                    any_ready = any_ready || ready;
                }
            }
        }
        return any_ready ? (sig | (1ULL << 63)) : 0ULL;
    }

    void pp_fill_discard_pending_group(group & g) {
        if (g.pp_active_keys.empty()) {
            return;
        }
        size_t n_disc = 0;
        // Return in reverse reservation order so low slot indices remain at the front of list 0.
        for (size_t i = g.pp_active_keys.size(); i > 0; --i) {
            const int32_t key = g.pp_active_keys[i - 1];
            const int32_t s   = g.pp_slot_of[(size_t) key];
            if (s >= 0) {
                g.lru.push_empty_slot(s);
                g.pp_slot_of[(size_t) key] = -1;
                g.pp_mask_of[(size_t) key] = 0;
                n_disc++;
            }
        }
        const size_t n_keys = g.pp_active_keys.size();
        g.pp_active_keys.clear();
        if (n_keys > 0) {
            pp_pending_total.fetch_sub(n_keys, std::memory_order_release);
        }
        if (n_disc > 0) {
            std::lock_guard<std::mutex> slk(stats_mu);
            stats_pp_discard += n_disc;
        }
    }

    void pp_fill_discard_pending() {
        for (group & g : groups) {
            pp_fill_discard_pending_group(g);
        }
    }

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    // fork (INKOFFLOAD): canon[il] is the first layer with the same expert tensors as il. Looped models (Inkling 2)
    // run one physical layer several times per token; its visits share one LRU key space and one slot array, so a
    // physical expert is cached once. LLAMA_MOE_CACHE_LOOP_SHARE=0 keys every visit on its own (the old behaviour).
    std::vector<int32_t> canon;
    std::vector<uint8_t> belady_revisit; // [layer] 1 if a later visit in the same token runs the same physical layer
    bool belady_in_ram_tier = false;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    uint8_t xbyte_first[LLAMA_MAX_EXPERTS]; // first selecting row, legacy copy() only

    float    cpu_share   = 0.0f;
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero      = 0; // zero slots per group
    bool     cpu_tier_on = false; // true only when slot_map_cpu / cpu_map host tensors are used

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;
    // fork (EXPTRACE-REPLAY): LLAMA_MOE_CACHE_TRACE_SCORES=<file> (needs the trace, off by default): one record per trace record
    // with the router selection scores of a lookup of <= 8 rows (the argsort input, kept alive by the graph), for an offline
    // replay of the decode router bias (LLAMA_MOE_CACHE_PRIOR_BONUS); nullptr when unset
    FILE * trace_scores = nullptr;
    size_t trace_scores_n = 0, trace_scores_miss = 0; // records with scores, small lookups without (no reachable argsort input)
    std::vector<float> trace_scores_buf;

    // fork (#130, RAMLOCK): LLAMA_MOE_RAM_LOCK_GIB, nullptr when unset (see llama-moe-ramlock.h)
    std::unique_ptr<llama_moe_ramlock> ramlock;

    // fork (R4, NEXTPF): LLAMA_MOE_CACHE_NEXT_PREFETCH, nullptr when unset (see llama-moe-prefetch.h); stopped in ~impl()
    std::unique_ptr<llama_moe_prefetch> prefetch;
    std::vector<uint32_t> pf_pred;    // [n_expert] == pf_gen: predicted for the next layer
    uint32_t pf_gen = 0;
    std::vector<int32_t> pf_experts;
    std::vector<moe_cache_lru::fill> pf_fills;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;
    // [PP-DIRECT] retain pinned-host flag for diagnostics; slot_map uploads stay stream-ordered via set_async.
    bool   buf_host_is_pinned = false;

    // pinned staging buffer for selected-expert D2H readback in copy()
    ggml_backend_buffer_ptr buf_ids;
    int32_t * ids_pinned = nullptr;
    size_t ids_pinned_bytes = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    bool is_suspended = false; // fork (INKSTREAM): banks freed for a streamed prompt

    // fork (PLOAN, LLAMA_INK_PLOAN=1, off by default): the banks sit in one VMM buffer (one device). A streamed prompt
    // then keeps the first keep_n[g] slots of each bank of group g mapped (suspend_keep) and the streamer copies those
    // experts device to device; resume() maps the rest again and uploads only the dropped slots.
    using elastic_buft_fn   = ggml_backend_buffer_type_t (*)(ggml_backend_dev_t);
    using elastic_set_fn    = bool   (*)(ggml_backend_buffer_t, const size_t *, const size_t *, int);
    using elastic_mapped_fn = size_t (*)(ggml_backend_buffer_t);
    const bool ploan_on = [] { const char * e = getenv("LLAMA_INK_PLOAN"); return e && atoi(e) == 1; }();
    ggml_backend_buffer_type_t buft_elastic = nullptr; // set only with ploan_on, one device
    elastic_set_fn    el_set    = nullptr;
    elastic_mapped_fn el_mapped = nullptr;
    bool is_partial = false;
    std::vector<int32_t> keep_n; // [group] kept slots while partial

    // fork (ING-S1, LLAMA_MOE_KVTAIL=1, off by default; llama-moe-kvtail.h): expert slots on the unwritten KV tail.
    // The banks sit in a VMM buffer (one device). Once the context arms it after a grown CACHELOAN refill, the slots
    // above the count the boot size would have are tail slots: kvtail_drop() retires the highest ones and unmaps their
    // pages for the KV (no bank rebuild, no upload, the graphs stay); kvtail_grow() maps retired slots again, empty.
    // A resize() ends it (new banks, every slot live). Not with LLAMA_INK_PLOAN, ONEGRAPH or a trace.
    using elastic_page_fn  = size_t (*)(ggml_backend_buffer_t);
    using elastic_first_fn = void   (*)(const size_t *, const size_t *, int);
    elastic_first_fn el_first = nullptr;
    elastic_first_fn el_solid = nullptr; // ggml_backend_cuda_elastic_solid_ranges (nullptr: older backend, per-page maps)
    const bool kvtail_on = [] { const char * e = getenv("LLAMA_MOE_KVTAIL"); return e && atoi(e) == 1; }();
    // On-demand KV-to-MoE lending (v0.9.3, LLAMA_KV_MOE_LEND=0 off, LLAMA_DEFAULTS=legacy off):
    // set only when the context actually has an elastic KV buffer with unmapped boot tail, so non-lending
    // models (e.g. vision models using VISDYN MoE borrow) keep plain CUDA banks.
    bool kv_lend_on       = false;
    bool kvtail_blocks_og = false;
    // fork (ING-S1c, LLAMA_MOE_KVTAIL_PLOAN=1, default off, only read under LLAMA_MOE_KVTAIL=1): tail slots together with
    // LLAMA_INK_PLOAN=1. A streamed prompt keeps a mapped prefix of the LIVE slots only (keep_n <= live), and the resume of
    // a partial loan maps the live ranges again instead of the whole bank (retired slots stay the KV's).
    const bool kvtail_ploan = [] { const char * e = getenv("LLAMA_MOE_KVTAIL_PLOAN"); return e && atoi(e) == 1; }();
    bool kvtail_ploan_ok() const { return !ploan_on || ((kvtail_on || kv_lend_on) && kvtail_ploan); }
    // fork (ING-S1c item 1, LLAMA_MOE_KVTAIL_HEADROOM=1, default off, under LLAMA_MOE_KVTAIL=1): see kvtail_prearm()
    const bool kvtail_headroom = [] { const char * e = getenv("LLAMA_MOE_KVTAIL_HEADROOM"); return e && atoi(e) == 1; }();
    bool kvtail_pre = false; // armed by kvtail_prearm() on banks not allocated yet: the resume checks the planned offsets
    size_t kvtail_pre_live = 0; // live bytes kvtail_prearm() left (the refill's size): a take-again past it is the item's gain
    size_t kvtail_n_past = 0, kvtail_n_ploan_keep = 0, kvtail_n_ploan_resume = 0; // engage counters (rev2)
    bool   kvtail_ok = false; // kvtail_init() found what the tail needs (one CUDA device, VMM entry points, no ONEGRAPH / trace)
    elastic_page_fn  el_page = nullptr;
    llama_moe_kvtail kvtail; // groups parallel to `groups`; armed() only between kvtail_arm() and the next resize()
    size_t kvtail_n_drop = 0, kvtail_n_grow = 0, kvtail_n_retired = 0, kvtail_n_moved = 0;
    // policy: before a give-back, up to this many of the hottest experts in the slots that go (per group) take the place
    // of colder experts in slots that stay, uploaded again from their host copies. LLAMA_MOE_KVTAIL_HOT (default 64, 0 =
    // off: the experts of the retired slots just become misses).
    const int32_t kvtail_hot = [] {
        const char * e = getenv("LLAMA_MOE_KVTAIL_HOT");
        return (int32_t) std::max(0l, std::min(4096l, e && e[0] ? strtol(e, nullptr, 10) : 64l));
    }();
    // LLAMA_MOE_KVTAIL_D2D=1 (default off, only read under LLAMA_MOE_KVTAIL): a hot move copies the expert from the slot
    // that goes to the slot that stays on the device (one bank-to-bank copy per weight, one sync per give-back) instead of
    // uploading it again from its host copy (~3.4 MB over PCIe each). Same bytes either way.
    const bool kvtail_d2d = [] {
        const char * e = getenv("LLAMA_MOE_KVTAIL_D2D");
        return e != nullptr && atoi(e) != 0;
    }();
    size_t kvtail_n_moved_d2d = 0;
    bool   kvtail_d2d_logged  = false;
    bool elastic_warned = false;
    int32_t res_n_up = 0, res_n_all = 0; // the last resume(): slots uploaded, of the filled slots
    size_t  res_bytes = 0;
    int64_t res_map_us = 0;              // the last resume(): page map (partial) or bank alloc (full) time

    // fork (SURGE-cache, round admission; LLAMA_MOE_CACHE_ROUND=1, off by default). Once the cache is full, a decode
    // miss is computed on the CPU from the host experts instead of being uploaded on the spot (the graph's CPU part,
    // as with --moe-cache-cpu-share 1). After the last layer of the window (one decode ubatch) has been served, the
    // experts the CPU computed are ranked by their decayed use count and the hottest are uploaded in place of the
    // coldest cached ones: at most LLAMA_MOE_CACHE_ROUND_SWAPS (16) per window, LLAMA_MOE_CACHE_ROUND_BOOST (4) times
    // that while a backlog lasts (the previous round left candidates that would still beat the coldest slot).
    // An expert routed once qualifies when its count beats the coldest cached expert's decayed count.
    bool     round_on    = false;
    int32_t  round_swaps = 16;
    int32_t  round_boost = 4;
    int32_t  round_prev_il = -1;               // layer of the previous lookup: a lower or equal one starts a window
    std::vector<std::vector<int32_t>> round_cand; // [group] keys the CPU computed in this window
    std::vector<uint32_t> round_mark;          // [n_layer*n_expert] == round_gen when the key is in round_cand
    uint32_t round_gen = 1;
    std::vector<uint8_t> round_backlog;        // [group]
    size_t   round_n = 0, round_n_swaps = 0, round_n_backlog = 0;

    // fork (INKMISS, R3): LLAMA_MOE_CACHE_ROUND=1 is staged admission (see moe_cache_lru::n_stage): decode misses are
    // uploaded as before, on the spot, but only the ones that beat their victim enter the cache, at most
    // LLAMA_MOE_CACHE_ROUND_SWAPS per window (x LLAMA_MOE_CACHE_ROUND_BOOST after a window that ran out); the others go
    // to LLAMA_MOE_CACHE_ROUND_STAGE (default 2 x n_expert_used) staging slots. No CPU part, so no extra graph splits
    // and no CPU expert compute (the old design, 4.8 vs ~29 tok/s, is LLAMA_MOE_CACHE_ROUND=2: round_on below).
    bool     stage_on = false;
    int32_t  n_stage  = 0;
    float    pair_margin = 0.0f;                // S2-SWAP-POLICY: LLAMA_MOE_CACHE_PAIR=<CRF margin>
    int32_t  stage_first_il = -1;               // a window starts at the lookup of this layer

    // fork (INKMISS, S2-NOWAIT; LLAMA_MOE_CACHE_NOWAIT=1 with ROUND=1, off by default): the misses a window staged only
    // because its budget was spent are uploaded into the cache at the next window start on a copy stream; the slots
    // being written are never victims, and a lookup that selects one makes the compute stream wait for the copy event
    // (a device-side wait, the host never blocks; one batch in flight, synchronized at the following window start).
    // Fast with page-locked host experts (LLAMA_INK_HOST_PIN): from file pages each copy is staged by the driver.
    bool     nowait_on = false;
    ggml_backend_t       nw_backend = nullptr;  // copy stream on the cache's device
    ggml_backend_event_t nw_event   = nullptr;
    bool     nw_pending = false;
    size_t   nw_n_batches = 0, nw_n_swaps = 0, nw_n_waits = 0;
    size_t   stage_n_staged = 0, stage_n_admitted = 0;

    // fork (INKMISS, S2-SWAP-POLICY seeding): LLAMA_MOE_CACHE_SEED=<file> fills the empty cache at boot with the hottest
    // experts of a saved profile; LLAMA_MOE_CACHE_SEED_SAVE=<file> writes the decayed use counts at exit.
    std::string seed_save;

    // fork (SURGE-cache, MCDET; LLAMA_MOE_CACHE_DET=1, off by default): no miss is computed on the CPU (its last bits
    // differ from the GPU's), so a request's output does not depend on what earlier requests left in the cache.
    bool     det_on = false;

    // fork (SURGE-PROMPT, PROMPTPOL mid-size prompt policy): LLAMA_MOE_CACHE_FEWROW_CPU=R (1..64, unset or 0 = off).
    // In a ubatch of at least LLAMA_MOE_CACHE_FEWROW_MIN_TOKENS rows (default 17: prompt chunks, not decode or verify),
    // a missed expert that only R or fewer of its tokens route to is computed on the CPU from the host experts (where
    // it lives) instead of being uploaded over PCIe into the cache, which also keeps it from evicting the experts that
    // decode uses. Misses with more rows are uploaded as before. It needs the zero slots of the CPU-share path, so it
    // adds n_expert_used zero slots per group (the cache holds that many fewer experts). Smaller ubatches keep the graph
    // without a CPU part, so decode runs the same kernels as with the flag off. Rounding-level: a CPU-computed expert
    // sums in another order than the GPU one.
    const int32_t fewrow_r = [] {
        const char * e = getenv("LLAMA_MOE_CACHE_FEWROW_CPU");
        if (e && strcmp(e, "auto") == 0) {
            return (int32_t) 64; // SPLITCAL: the zero slots of the tier; the rows come from calibrate()
        }
        const long v = e && e[0] ? strtol(e, nullptr, 10) : 0;
        return (int32_t) std::clamp(v, 0l, 64l);
    }();
    const int64_t fewrow_min = [] {
        const char * e = getenv("LLAMA_MOE_CACHE_FEWROW_MIN_TOKENS");
        const long v = e && e[0] ? strtol(e, nullptr, 10) : 17;
        return (int64_t) std::clamp(v, 2l, 65536l);
    }();
    bool fewrow_op_offload = true; // the scheduler offloads large host-weight ops (see set_op_offload)
    // fork (SPLITCAL): LLAMA_MOE_CACHE_FEWROW_CPU=auto: plan() gets the rows calibrate() picks (0 until then)
    const bool fewrow_auto = [] {
        const char * e = getenv("LLAMA_MOE_CACHE_FEWROW_CPU");
        return e && strcmp(e, "auto") == 0;
    }();
    int32_t fewrow_use = fewrow_auto ? 0 : fewrow_r;
    bool    cal_alloc  = false; // the banks are allocated (not a dry run)

    // fork (INKCACHEUX): GS1 controls, GS4 heat profile, #249/GS9 miss split, GS8 boundary (llama-moe-cache-policy.h)
    llama_moe_cache_controls   ux;
    llama_moe_cache_heat       heat;
    llama_moe_warmboot_profile warmboot;
    llama_moe_split_policy     split;
    stats req_small, req_large; // stats at the previous request end
    // fork (NVMETIER, LLAMA_MOE_NVME_TIER=1): the uploads read the host experts from the RAM tier, which reads the
    // missing ones from the model file; nullptr (the default) reads them from the mapping as before
    llama_moe_nvme_tier * nvme = llama_moe_nvme_global();
    // fork (MOE-RAM-TIER, issue #196): bounded hot-expert RAM pool with O_DIRECT cold misses & optional CUDA pinning.
    // nullptr when inactive (zero overhead on normal models that fit in RAM).
    // The reference keeps the tier alive when a second model with a tier of its own replaces the global one.
    std::shared_ptr<llama_moe_ram_tier> ram_tier_ref = llama_moe_ram_tier_global_shared();
    llama_moe_ram_tier                * ram_tier     = ram_tier_ref.get();
    mutable std::vector<uint8_t> ram_stage_buf; // ephemeral staging buffer when tiny RAM tier is saturated

    // Cold-SSD low-weight expert skipping (decode only; prompt processing stays 100% lossless).
    //   LLAMA_MOE_SSD_SKIP_BUDGET=0.15      max cumulative weight share dropped among cold SSD misses (0 = off)
    //   LLAMA_MOE_SSD_SKIP_RANK_FLOOR=4     top-K ranked experts ALWAYS protected per token (default 4)
    //   LLAMA_MOE_SSD_SKIP_RENORM=0|1       0 = unscaled kept weights (default), 1 = rescale by total/kept
    const float ssd_skip_budget = [] {
        const char * e = getenv("LLAMA_MOE_SSD_SKIP_BUDGET");
        if (!e || !e[0]) { return 0.0f; }
        char * end = nullptr;
        const float v = strtof(e, &end);
        return (end != e && v > 0.0f) ? std::clamp(v, 0.0f, 0.50f) : 0.0f;
    }();
    const int32_t ssd_skip_rank_floor = [] {
        const char * e = getenv("LLAMA_MOE_SSD_SKIP_RANK_FLOOR");
        return (e && e[0]) ? std::clamp(atoi(e), 1, 64) : 4;
    }();
    const bool ssd_skip_renorm = [] {
        const char * e = getenv("LLAMA_MOE_SSD_SKIP_RENORM");
        return e != nullptr && atoi(e) != 0;
    }();
    std::vector<float>   ssd_w_in;
    std::vector<float>   ssd_w_out;
    std::vector<uint8_t> ssd_fast;
    std::vector<uint8_t> ssd_drop;
    std::vector<int32_t> ssd_kept_ids;
    std::vector<std::pair<int32_t, int32_t>> ssd_dropped_slots;
    // [B2][SSD-SKIP] Per-model-layer joint state across hot/cold bucket callbacks sharing one decode_weights tensor.
    struct ssd_b2_layer_state {
        const ggml_tensor *  weights_ptr = nullptr;
        int32_t              first_il    = -1;
        std::vector<float>   orig_weights;
        std::vector<uint8_t> dropped_mask;
    };
    std::vector<ssd_b2_layer_state> ssd_b2_state;
    uint64_t ssd_skip_routes      = 0;
    uint64_t ssd_skip_cold_routes = 0;
    uint64_t ssd_skip_dropped_r   = 0;
    uint64_t ssd_skip_dropped_e   = 0;
    uint64_t ssd_skip_saved_bytes = 0;
    // host bytes of an upload: the RAM tier copy when the tier is on
    const uint8_t * host_src(const ggml_tensor * w, size_t offs, size_t size) const {
        const uint8_t * p = (const uint8_t *) w->data + offs;
        if (nvme != nullptr) {
            if (const void * q = nvme->ensure(p, size)) {
                return (const uint8_t *) q;
            }
        }
        return p;
    }
    // Upload a single expert [e] of `w` into `bank` slot [s] through ram_tier (DMA from pinned pool, or O_DIRECT stage).
    void ram_tier_upload_expert(ggml_backend_t backend, ggml_tensor * bank, const ggml_tensor * w,
                                int32_t e, int32_t s, bool async) {
        const size_t expert_size = bank->nb[2];
        const uint8_t * host_p = (const uint8_t *) w->data + (size_t) e * w->nb[2];
        const void * src = ram_tier->lookup_resident(host_p, expert_size);
        if (src == nullptr) {
            src = ram_tier->ensure(host_p, expert_size);
        }
        if (src != nullptr) {
            if (async && !tsplit) {
                ggml_backend_tensor_set_async(backend, bank, src, (size_t) s * expert_size, expert_size);
            } else {
                ggml_backend_tensor_set(bank, src, (size_t) s * expert_size, expert_size);
            }
            return;
        }
        if (ram_tier->contains(host_p, expert_size)) {
            if (ram_stage_buf.size() < expert_size) {
                ram_stage_buf.resize(expert_size);
            }
            if (ram_tier->read(host_p, expert_size, ram_stage_buf.data())) {
                // Synchronous upload so ram_stage_buf can be reused safely on the next expert.
                ggml_backend_tensor_set(bank, ram_stage_buf.data(), (size_t) s * expert_size, expert_size);
                return;
            }
        }
        if (async && !tsplit) {
            ggml_backend_tensor_set_async(backend, bank, host_p, (size_t) s * expert_size, expert_size);
        } else {
            ggml_backend_tensor_set(bank, host_p, (size_t) s * expert_size, expert_size);
        }
    }
    // [EP2] Upload a single expert [e] of `w` into native CUDA `simple_bank` slot [s] on `simple_be` (async DMA from pinned RAM tier).
    void ram_tier_upload_expert_simple(ggml_backend_t simple_be, ggml_tensor * simple_bank, const ggml_tensor * w,
                                       int32_t e, int32_t s, bool allow_async) {
        const size_t expert_size = simple_bank->nb[2];
        const uint8_t * host_p = (const uint8_t *) w->data + (size_t) e * w->nb[2];
        const void * src = ram_tier->lookup_resident(host_p, expert_size);
        if (src == nullptr) {
            src = ram_tier->ensure(host_p, expert_size);
        }
        if (src != nullptr) {
            if (allow_async && simple_be != nullptr) {
                ggml_backend_tensor_set_async(simple_be, simple_bank, src, (size_t) s * expert_size, expert_size);
            } else {
                ggml_backend_tensor_set(simple_bank, src, (size_t) s * expert_size, expert_size);
            }
            return;
        }
        if (ram_tier->contains(host_p, expert_size)) {
            if (ram_stage_buf.size() < expert_size) {
                ram_stage_buf.resize(expert_size);
            }
            if (ram_tier->read(host_p, expert_size, ram_stage_buf.data())) {
                if (simple_be != nullptr) {
                    ggml_backend_synchronize(simple_be);
                }
                ggml_backend_tensor_set(simple_bank, ram_stage_buf.data(), (size_t) s * expert_size, expert_size);
                return;
            }
        }
        if (allow_async && simple_be != nullptr) {
            ggml_backend_tensor_set_async(simple_be, simple_bank, host_p, (size_t) s * expert_size, expert_size);
        } else {
            ggml_backend_tensor_set(simple_bank, host_p, (size_t) s * expert_size, expert_size);
        }
    }
    // fork (ONEGRAPH, LLAMA_MOE_ONEGRAPH=1, off by default): decode lookups on the GPU, misses served by a host worker
    // (llama-moe-onegraph.h). Declared last: it stops its worker before the rest of the cache goes away.
    // [INKTSPLIT] -sm tensor with LLAMA_INK_TSPLIT=1: the one device is the meta device and the banks are allocated in
    // its buffer type, so each bank is cut like the expert weight it caches (llama_meta_device_get_split_state) and
    // every card holds its slice of every cached expert. The slot table, the LRU and the hit / miss counts stay single
    // and on the host: all cards hold the same slots, so the routing is the same on all of them. Sizes are per card
    // (the largest slice). Uploads are synchronous whole-expert writes (the meta buffer cuts them per card; its async
    // write takes offset 0 and one segment only). Off under the split, follow-ups:
    //   - ONEGRAPH / MOE_OG_SLOTS (device-side lookup, one consumer of the host records)
    //   - PLOAN and the elastic (VMM) banks, resize() (CACHELOAN, elastic KV, SWA grow)
    //   - CPU share, round admission on the CPU, the few-row CPU tier, SPLITCAL (CPU part next to a split bank)
    //   - NOWAIT and NEXTPF (uploads on a copy stream / ahead of the lookup: async offset writes)
    //   - bank-to-device copies for large batches (copy_experts: a split source into a replicated copy)
    //   - REFILLPIPE uploader on resume (async); peer experts and the prompt streamer are refused by their owners
    bool tsplit = false;
    bool tsplit_resize_logged = false;
    // [EP2] DeepSeek-V4.1 expert-parallel MoE over P2P (LLAMA_DSV41_EP2=1, 2-card -sm tensor):
    // intact un-sliced banks on both cards with disjoint even (GPU 0) / odd (GPU 1) LRUs and concurrent dual-GPU H2D.
    bool ep2 = false;
    bool ep2_logged = false;
    ggml_backend_t ep2_backends[2] = { nullptr, nullptr };
    std::vector<int32_t> ep2_ids[2];
    std::vector<moe_cache_lru::fill> ep2_fills[2];
    std::vector<moe_cache_lru::fill> ep2_cpu[2];
    std::vector<int32_t> ep2_upload_map[2];
    uint64_t ep2_calls   = 0;
    uint64_t ep2_toks    = 0;
    double   ep2_sync_s  = 0.0;
    double   ep2_ram_s   = 0.0;
    double   ep2_h2d_s   = 0.0;

    // [CACHE-PRIOR] Decode-only additive router selection bonus for VRAM / warm Host RAM-tier experts (default OFF).
    // Device tensors [n_expert] F32 live in each device's persistent prior_buf (1 KiB/layer; immune to resize/KVTAIL).
    float    prior_vram_bonus = 0.0f;
    float    prior_ram_bonus  = 0.0f;
    int32_t  prior_protect_top = 0;
    float    prior_margin_tau  = 0.0f;
    std::vector<float> prior_layer_scale; // empty = all 1.0f (bit-identical default)
    llama_code_mode_config  prior_code_cfg;
    std::vector<uint8_t>    prior_code_table;
    mutable llama_code_mode_tracker prior_code_tracker;
    mutable std::mutex      prior_code_mu;
    mutable bool            prior_code_dyn_logged = false;
    bool     prior_on         = false;
    bool     prior_engaged_logged = false;
    bool     prior_compact_warmup_gate = false;
    int32_t  prior_compact_warmup_pct  = 100;
    bool     prior_compact_warm_logged = false;
    bool     prior_dirty_all  = false;
    int32_t  prior_n_expert   = 0;
    uint64_t prior_last_ram_gen = 0;
    std::vector<ggml_tensor *>         prior_bias;       // [n_model_layers] F32 [n_expert] on device
    std::vector<int32_t>               prior_dev_id;     // [n_model_layers] owning device index (-1 if none)
    std::vector<std::vector<uint16_t>> prior_b2_perm;     // [n_model_layers] bucket perm table (empty if monolithic)
    std::vector<uint8_t>               prior_b2_legacy;   // [n_model_layers] true iff legacy 0x8000u 2-bucket encoding
    std::vector<std::array<uint8_t, LLAMA_MOE_MAX_BUCKETS>> prior_b2_gpu; // [n_model_layers][b] true iff uncached bucket permanently on GPU
    bool                               prior_decode_tag = false; // GENERATION tag of the current llama_decode()
    bool                               prior_exec_on    = false; // this compute multiplies the prior by 1 (snapshot valid)
    std::vector<std::vector<uint8_t>>  prior_res_snap;   // residency consumed by this compute's router (copy of prior_bucket_res)
    std::vector<std::vector<int32_t>>  prior_canon_members; // [canonical cil] -> cil of every visit sharing it (lazy)
    std::vector<uint8_t>               prior_layer_dirty; // [n_model_layers] residency changed in a callback: upload at the next input step
    std::vector<uint8_t>               prior_layer_on;   // [n_model_layers] this compute's graph attached the prior to the layer
    std::vector<int32_t>               prior_nz_snap;    // [n_model_layers] nonzero bonus entries the router consumed
    std::vector<std::vector<float>>    prior_host;       // [n_model_layers][n_expert] latest uploaded bonus
    std::vector<std::vector<uint8_t>>  prior_bucket_res; // [layers.size()][n_bucket] pre-step residency (0/1/2)
    std::vector<uint8_t>               prior_tmp_res;
    std::vector<std::pair<int32_t, int32_t>> prior_upd;
    uint64_t prior_total_picks = 0;
    uint64_t prior_vram_picks  = 0;
    uint64_t prior_ram_picks   = 0;
    uint64_t prior_cold_picks  = 0;
    mutable std::mutex   prior_og_mu; // protects ONEGRAPH worker <-> main thread prior dirty marks & pick stats
    bool                 prior_og_dirty_all = false;
    std::vector<uint8_t> prior_og_dirty;

    static float parse_prior_env(const char * name) {
        const char * v = getenv(name);
        if (v == nullptr || v[0] == '\0') {
            return 0.0f;
        }
        char * end = nullptr;
        const float f = strtof(v, &end);
        if (end == v || !std::isfinite(f) || f <= 0.0f) {
            return 0.0f;
        }
        return std::min(f, 10.0f);
    }

    uint8_t cache_prior_bucket_residency(int32_t cil, int32_t b_slot, int b_idx) const {
        const size_t mil = (size_t) cil % n_model_layers;
        if (cil < 0 || cil >= (int32_t) layers.size() || layers[cil].ig < 0) {
            // Uncached bucket: ONLY treat as VRAM-resident if we explicitly verified non-host GPU residency at init.
            const bool perm_gpu = (mil < prior_b2_gpu.size() && b_idx >= 0 && b_idx < LLAMA_MOE_MAX_BUCKETS &&
                                   prior_b2_gpu[mil][(size_t) b_idx] != 0);
            return perm_gpu ? 2u : 0u;
        }
        const int32_t ci = canon[cil];
        const layer & l  = layers[cil];
        const group & g  = groups[l.ig];
        const int32_t ne = ep2 ? g.ep2_lru[0].exp_limit(ci) : g.lru.exp_limit(ci);
        if (b_slot < 0 || b_slot >= ne) {
            return 0u;
        }
        const bool in_vram = ep2
            ? (g.ep2_lru[b_slot & 1].slot_map[ci][b_slot] < g.n_slots)
            : (g.lru.slot_map[ci][b_slot] < g.n_slots);
        if (in_vram) {
            return 2u;
        }
        if (prior_ram_bonus > 0.0f && ram_tier != nullptr) {
            bool any_managed = false;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t expert_size = g.banks[ip]->nb[2];
                const uint8_t * host_p = (const uint8_t *) w->data + (size_t) b_slot * w->nb[2];
                if (!ram_tier->contains(host_p, expert_size)) {
                    continue;
                }
                any_managed = true;
                if (ram_tier->lookup_resident(host_p, expert_size) == nullptr) {
                    return 0u;
                }
            }
            if (any_managed) {
                return 1u;
            }
        }
        return 0u;
    }

    float cache_prior_layer_scale_at(int32_t model_il) const {
        if (prior_layer_scale.empty()) {
            return 1.0f;
        }
        if (model_il < 0 || (size_t) model_il >= prior_layer_scale.size()) {
            return 0.0f;
        }
        return prior_layer_scale[(size_t) model_il];
    }

    bool cache_prior_prepare_layer(int32_t model_il) {
        if (!prior_on || model_il < 0 || (size_t) model_il >= prior_bias.size() || prior_bias[model_il] == nullptr) {
            return false;
        }
        const float ls = cache_prior_layer_scale_at(model_il);
        if (ls <= 0.0f) {
            auto & hbuf = prior_host[model_il];
            std::fill(hbuf.begin(), hbuf.end(), 0.0f);
            return false;
        }
        const int32_t did = prior_dev_id[model_il];
        if (did < 0 || (size_t) did >= devices.size() || !devices[did].prior_buf) {
            return false;
        }
        prior_tmp_res.assign((size_t) prior_n_expert, 0u);
        const auto & perm = prior_b2_perm[model_il];
        if (!perm.empty()) {
            const bool legacy_b2 = ((size_t) model_il < prior_b2_legacy.size() && prior_b2_legacy[model_il] != 0u);
            for (int32_t e = 0; e < prior_n_expert; ++e) {
                const int b_idx     = llama_moe_bucket_id_of(perm[(size_t) e], legacy_b2);
                const int32_t bslot = (int32_t) llama_moe_bucket_slot_of(perm[(size_t) e], legacy_b2);
                const int32_t tcil  = model_il + b_idx * (int32_t) n_model_layers;
                const uint8_t r     = cache_prior_bucket_residency(tcil, bslot, b_idx);
                prior_tmp_res[(size_t) e] = r;
                if ((size_t) tcil < prior_bucket_res.size() && (size_t) bslot < prior_bucket_res[tcil].size()) {
                    prior_bucket_res[tcil][(size_t) bslot] = r;
                }
            }
        } else {
            for (int32_t e = 0; e < prior_n_expert; ++e) {
                const uint8_t r = cache_prior_bucket_residency(model_il, e, 0);
                prior_tmp_res[(size_t) e] = r;
                if ((size_t) model_il < prior_bucket_res.size() && (size_t) e < prior_bucket_res[model_il].size()) {
                    prior_bucket_res[model_il][(size_t) e] = r;
                }
            }
        }
        auto & hbuf = prior_host[model_il];
        llama_moe_cache_prior_fill_bonus(prior_tmp_res.data(), prior_n_expert, prior_vram_bonus * ls, prior_ram_bonus * ls, hbuf.data());
        return true;
    }

    void cache_prior_upload_layer(int32_t model_il, bool sync_write) {
        if (!prior_on || model_il < 0 || (size_t) model_il >= prior_bias.size() || prior_bias[model_il] == nullptr) {
            return;
        }
        const int32_t did = prior_dev_id[model_il];
        if (did < 0 || (size_t) did >= devices.size() || !devices[did].prior_buf) {
            return;
        }
        ggml_backend_t backend = devices[did].backend;
        const auto & hbuf = prior_host[model_il];
        const size_t nbytes = hbuf.size() * sizeof(float);
        if (sync_write) {
            if (ep2) {
                for (int d = 0; d < 2; ++d) {
                    ggml_tensor * st = ggml_backend_meta_mirrored_simple_tensor(backend, prior_bias[model_il], (size_t) d);
                    GGML_ASSERT(st != nullptr);
                    ggml_backend_tensor_set(st, hbuf.data(), 0, nbytes);
                }
            } else {
                ggml_backend_tensor_set(prior_bias[model_il], hbuf.data(), 0, nbytes);
            }
        } else {
            if (ep2) {
                for (int d = 0; d < 2; ++d) {
                    ggml_tensor * st = ggml_backend_meta_mirrored_simple_tensor(backend, prior_bias[model_il], (size_t) d);
                    GGML_ASSERT(st != nullptr);
                    ggml_backend_tensor_set_async(ep2_backends[d], st, hbuf.data(), 0, nbytes);
                }
            } else {
                ggml_backend_tensor_set_async(backend, prior_bias[model_il], hbuf.data(), 0, nbytes);
            }
        }
    }

    void cache_prior_refresh_layer(int32_t model_il, bool sync_write) {
        if (cache_prior_prepare_layer(model_il)) {
            cache_prior_upload_layer(model_il, sync_write);
        }
    }

    void cache_prior_refresh_all(bool sync_write) {
        if (!prior_on) {
            return;
        }
        // the RAM residency generation is read BEFORE the scan: a change that completes while the layers are read stays
        // detectable (gen != last) at the next refresh instead of being acknowledged without being uploaded
        const uint64_t gen_before = ram_tier != nullptr ? ram_tier->stats().residency_gen : 0;
        for (size_t mil = 0; mil < prior_bias.size(); ++mil) {
            if (prior_bias[mil] != nullptr) {
                cache_prior_refresh_layer((int32_t) mil, sync_write);
            }
        }
        if (ram_tier != nullptr) {
            prior_last_ram_gen = gen_before;
        }
        prior_dirty_all = false;
        std::fill(prior_layer_dirty.begin(), prior_layer_dirty.end(), 0u);
        {
            std::lock_guard<std::mutex> plk(prior_og_mu);
            prior_og_dirty_all = false;
            std::fill(prior_og_dirty.begin(), prior_og_dirty.end(), 0u);
        }
    }

    // Prepare pending residency refreshes into prior_host[] (no CUDA calls, safe under og_hold).
    void cache_prior_prepare_pending(std::vector<int32_t> & to_upload) {
        to_upload.clear();
        if (!prior_on || is_suspended) {
            return;
        }
        {
            std::lock_guard<std::mutex> plk(prior_og_mu);
            if (prior_og_dirty_all) {
                prior_dirty_all = true;
                prior_og_dirty_all = false;
            }
            const size_t n = std::min(prior_layer_dirty.size(), prior_og_dirty.size());
            for (size_t i = 0; i < n; ++i) {
                if (prior_og_dirty[i] != 0u) {
                    prior_layer_dirty[i] = 1u;
                    prior_og_dirty[i] = 0u;
                }
            }
        }
        // generation read before the scan (see refresh_all): a change during the scan is seen again next time
        const uint64_t gen_before = ram_tier != nullptr ? ram_tier->stats().residency_gen : 0;
        const bool ram_evicted = prior_ram_bonus > 0.0f && ram_tier != nullptr && gen_before != prior_last_ram_gen;
        if (ram_evicted) {
            prior_last_ram_gen = gen_before;
        }
        prior_dirty_all = prior_dirty_all || ram_evicted;
        llama_moe_cache_prior_drain(prior_layer_dirty, prior_dirty_all, [&](int32_t mil) {
            if (cache_prior_prepare_layer(mil)) {
                to_upload.push_back(mil);
            }
        });
    }

    // ONEGRAPH worker callback: account picks against the pre-compute snapshot and mark mutated layers dirty
    // (called under dev_og->mu BEFORE og_upd keys are remapped to og_n_expert stride and BEFORE rec->done releases the GPU).
    void cache_prior_og_note(int32_t cil, const int32_t * sel_ids, size_t n_sel,
                             const moe_cache_lru & lru_for_keys,
                             const std::vector<std::pair<int32_t, int32_t>> & og_upd) {
        const int32_t model_il = (int32_t) ((size_t) cil % n_model_layers);
        if (model_il < 0 || (size_t) model_il >= prior_bias.size() || prior_bias[model_il] == nullptr) {
            return;
        }
        std::lock_guard<std::mutex> plk(prior_og_mu);
        if (prior_exec_on && (size_t) model_il < prior_layer_on.size() && prior_layer_on[(size_t) model_il] != 0 &&
                (size_t) cil < prior_res_snap.size() && !prior_res_snap[cil].empty()) {
            const auto & bres = prior_res_snap[cil];
            for (size_t i = 0; i < n_sel; ++i) {
                const int32_t e = sel_ids[i];
                if (e < 0 || (size_t) e >= bres.size()) {
                    continue;
                }
                prior_total_picks++;
                if (bres[(size_t) e] >= 2u) {
                    prior_vram_picks++;
                } else if (bres[(size_t) e] == 1u) {
                    prior_ram_picks++;
                } else {
                    prior_cold_picks++;
                }
            }
        }
        if (og_upd.empty()) {
            return;
        }
        auto mark_canon = [&](int32_t canon_cil) {
            if (canon_cil < 0 || (size_t) canon_cil >= prior_canon_members.size()) {
                return;
            }
            for (int32_t c : prior_canon_members[(size_t) canon_cil]) {
                const size_t omil = (size_t) c % n_model_layers;
                if (omil < prior_og_dirty.size()) {
                    prior_og_dirty[omil] = 1u;
                }
            }
        };
        if ((size_t) model_il < prior_og_dirty.size()) {
            prior_og_dirty[(size_t) model_il] = 1u;
        }
        mark_canon(canon[cil]);
        for (const auto & kv : og_upd) {
            const int32_t kl = lru_for_keys.key_layer(kv.first);
            mark_canon(kl >= 0 && (size_t) kl < canon.size() ? canon[kl] : kl);
        }
    }

    static bool cache_prior_async_upload_enabled() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_MOE_PRIOR_ASYNC_UPLOAD");
            if (e != nullptr && e[0] != '\0') {
                return atoi(e) != 0;
            }
            return !ggml_defaults_legacy();
        }();
        return on;
    }

    bool cache_prior_ensure_stage(device & d, size_t need_bytes) {
        if (d.prior_stage_failed || d.backend == nullptr || need_bytes == 0) {
            return false;
        }
        if (d.prior_stage_buf[0] != nullptr && d.prior_stage_buf[1] != nullptr && d.prior_stage_cap >= need_bytes) {
            return true;
        }
        ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
        if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
            d.prior_stage_failed = true;
            return false;
        }
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (host_buft == nullptr) {
            d.prior_stage_failed = true;
            return false;
        }
        const size_t alloc_sz = (need_bytes + 4095u) & ~size_t(4095u);
        for (int s = 0; s < 2; ++s) {
            if (d.prior_stage_pending[s] && d.prior_stage_ev[s] != nullptr) {
                ggml_backend_event_synchronize(d.prior_stage_ev[s]);
                d.prior_stage_pending[s] = false;
            }
            if (d.prior_stage_buf[s] != nullptr) {
                ggml_backend_buffer_free(d.prior_stage_buf[s]);
                d.prior_stage_buf[s] = nullptr;
            }
            d.prior_stage_buf[s] = ggml_backend_buft_alloc_buffer(host_buft, alloc_sz);
            if (d.prior_stage_buf[s] == nullptr) {
                d.prior_stage_failed = true;
                return false;
            }
            if (d.prior_stage_ev[s] == nullptr) {
                d.prior_stage_ev[s] = ggml_backend_event_new(dev);
                if (d.prior_stage_ev[s] == nullptr) {
                    d.prior_stage_failed = true;
                    return false;
                }
            }
        }
        d.prior_stage_cap = alloc_sz;
        return true;
    }

    void cache_prior_upload_batch(const std::vector<int32_t> & to_upload) {
        if (to_upload.empty()) {
            return;
        }
        if (ep2 || !cache_prior_async_upload_enabled() || prior_n_expert <= 0 || n_model_layers == 0) {
            for (int32_t mil : to_upload) {
                cache_prior_upload_layer(mil, true);
            }
            return;
        }
        const size_t layer_bytes = (size_t) prior_n_expert * sizeof(float);
        const size_t total_bytes = n_model_layers * layer_bytes;
        // Single-pass per-device async H2D from a 2-slot pinned host ring: eliminates ~15 synchronous
        // cudaStreamSynchronize stalls per verify round (~100 us/rd) while remaining stream-ordered before verify.
        std::vector<int32_t> touched_devs;
        for (int32_t mil : to_upload) {
            if (mil < 0 || (size_t) mil >= prior_bias.size() || prior_bias[mil] == nullptr) {
                continue;
            }
            const int32_t did = prior_dev_id[mil];
            if (did < 0 || (size_t) did >= devices.size() || !devices[did].prior_buf) {
                continue;
            }
            if (std::find(touched_devs.begin(), touched_devs.end(), did) == touched_devs.end()) {
                touched_devs.push_back(did);
            }
        }
        for (int32_t did : touched_devs) {
            device & d = devices[did];
            if (!cache_prior_ensure_stage(d, total_bytes)) {
                for (int32_t mil : to_upload) {
                    if (mil >= 0 && (size_t) mil < prior_dev_id.size() && prior_dev_id[mil] == did) {
                        cache_prior_upload_layer(mil, true);
                    }
                }
                continue;
            }
            const int slot = d.prior_stage_slot;
            if (d.prior_stage_pending[slot]) {
                ggml_backend_event_synchronize(d.prior_stage_ev[slot]);
                d.prior_stage_pending[slot] = false;
            }
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(d.prior_stage_buf[slot]);
            for (int32_t mil : to_upload) {
                if (mil < 0 || (size_t) mil >= prior_bias.size() || prior_bias[mil] == nullptr || prior_dev_id[mil] != did) {
                    continue;
                }
                const auto & hbuf = prior_host[mil];
                const size_t nbytes = hbuf.size() * sizeof(float);
                uint8_t * dst_p = base + (size_t) mil * layer_bytes;
                std::memcpy(dst_p, hbuf.data(), nbytes);
                ggml_backend_tensor_set_async(d.backend, prior_bias[mil], dst_p, 0, nbytes);
            }
            ggml_backend_event_record(d.prior_stage_ev[slot], d.backend);
            d.prior_stage_pending[slot] = true;
            d.prior_stage_slot ^= 1;
        }
    }

    void cache_prior_snapshot() {
        if (prior_res_snap.size() != prior_bucket_res.size()) {
            prior_res_snap = prior_bucket_res;
        } else {
            for (size_t i = 0; i < prior_bucket_res.size(); ++i) {
                if (prior_res_snap[i].size() != prior_bucket_res[i].size()) {
                    prior_res_snap[i] = prior_bucket_res[i];
                } else if (!prior_bucket_res[i].empty()) {
                    std::memcpy(prior_res_snap[i].data(), prior_bucket_res[i].data(), prior_bucket_res[i].size());
                }
            }
        }
        if (!prior_engaged_logged) {
            for (size_t mil = 0; mil < prior_host.size() && mil < prior_nz_snap.size(); ++mil) {
                int nz = 0;
                for (float v : prior_host[mil]) {
                    nz += v > 0.0f ? 1 : 0;
                }
                prior_nz_snap[mil] = nz;
            }
        }
    }

    void cache_prior_account_and_refresh(int32_t cil, const int32_t * sel_ids, size_t n_sel, int64_t n_tok,
                                         const moe_cache_lru & lru_for_keys) {
        if (n_tok > LLAMA_MOE_CACHE_PRIOR_MAX_TOKENS) {
            prior_dirty_all = true;
            prior_upd.clear();
            return;
        }
        const int32_t model_il = (int32_t) ((size_t) cil % n_model_layers);
        if (model_il < 0 || (size_t) model_il >= prior_bias.size() || prior_bias[model_il] == nullptr) {
            return;
        }
        // Account picks only for a compute whose router consumed the prior (scale 1), against the snapshot the router saw
        // (a B2 layer's second bucket callback must not see the first bucket's refresh).
        if (prior_exec_on && (size_t) model_il < prior_layer_on.size() && prior_layer_on[(size_t) model_il] != 0 &&
                (size_t) cil < prior_res_snap.size() && !prior_res_snap[cil].empty()) {
            const auto & bres = prior_res_snap[cil];
            if (!prior_engaged_logged) {
                const int nz = prior_nz_snap[model_il];
                if (nz > 0) {
                    prior_engaged_logged = true;
                    LLAMA_LOG_WARN("%s: [CACHE-PRIOR] ENGAGED at layer %d (vram_bonus=%.4f, ram_bonus=%.4f, margin_tau=%.4f, nonzero_experts=%d/%d)\n",
                            __func__, model_il, prior_vram_bonus, prior_ram_bonus, prior_margin_tau, nz, prior_n_expert);
                }
            }
            for (size_t i = 0; i < n_sel; ++i) {
                const int32_t e = sel_ids[i];
                if (e < 0 || (size_t) e >= bres.size()) {
                    continue;
                }
                prior_total_picks++;
                if (bres[(size_t) e] >= 2u) {
                    prior_vram_picks++;
                } else if (bres[(size_t) e] == 1u) {
                    prior_ram_picks++;
                } else {
                    prior_cold_picks++;
                }
            }
        }
        // Refresh every visit (model layer) that shares a canonical cache layer with a changed one: this layer's own
        // canonical set (it just admitted/touched experts) and every canonical layer a plan() evicted from. A looped layer's
        // visits share expert tensors and LRU keys but each owns a prior tensor.
        std::vector<int32_t> touched;
        auto refresh_canon = [&](int32_t canon_cil) {
            if (prior_canon_members.empty()) {
                prior_canon_members = llama_moe_cache_canon_members(canon);
            }
            if (canon_cil < 0 || (size_t) canon_cil >= prior_canon_members.size()) {
                return;
            }
            for (int32_t c : prior_canon_members[(size_t) canon_cil]) {
                const int32_t omil = (int32_t) ((size_t) c % n_model_layers);
                if (std::find(touched.begin(), touched.end(), omil) == touched.end()) {
                    touched.push_back(omil);
                    prior_layer_dirty[(size_t) omil] = 1u; // uploaded at the next compute's input step, never mid-compute
                }
            }
        };
        touched.push_back(model_il);
        prior_layer_dirty[(size_t) model_il] = 1u;
        refresh_canon(canon[cil]);
        for (const auto & kv : prior_upd) {
            const int32_t kl = lru_for_keys.key_layer(kv.first);
            refresh_canon(kl >= 0 && (size_t) kl < canon.size() ? canon[kl] : kl);
        }
        prior_upd.clear();
    }
    // bytes one cached expert of the host tensor t takes on a device: the whole expert, or under the split the
    // largest per-card slice of it
    size_t dev_expert_bytes(const llama_model & model, const ggml_tensor * t) const {
        const size_t full = t->nb[1]*t->ne[1];
        if (!tsplit) {
            return full;
        }
        const llama_meta_device_get_split_state_userdata & ud = model.get_split_state_ud;
        const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(t, const_cast<void *>((const void *) &ud));
        if (ss.axis < 0 || ss.axis >= GGML_MAX_DIMS || t->ne[ss.axis] == 0) {
            return full; // replicated
        }
        int64_t ne_max = 0;
        for (size_t j = 0; j < ud.n_devices; ++j) {
            int64_t ne_j = 0;
            for (size_t s = 0; s < ss.n_segments; ++s) {
                ne_j += ss.ne[s*ud.n_devices + j]*ss.nr[s];
            }
            ne_max = std::max(ne_max, ne_j);
        }
        return full*(size_t) ne_max/(size_t) t->ne[ss.axis];
    }

    int32_t og_n_expert = 0;
    bool    og_early = false;
    bool    og_verify = false;
    bool    spec_cache_on = false; // LLAMA_MOE_SPEC_CACHE=1
    bool    verify_d2d_logged = false;
    const bool tight_pack_on = llama_moe_cache_tight_pack_enabled();
    const bool verify_d2d_on = llama_moe_cache_verify_d2d_enabled();
    uint64_t verify_d2d_slots = 0;
    uint64_t verify_d2d_bytes = 0;
    uint64_t verify_reread_slots = 0;
    uint64_t verify_reread_bytes = 0;
    std::vector<size_t> tight_pack_leftover_slots_by_dev;
    std::mutex verify_mu; // protects verify_widths/verify_routes/verify_rows when og_for_dev(0) == nullptr
    int32_t og_id_limit = GGML_MOE_OG_MAX_IDS;
    std::map<int32_t, int32_t> verify_widths;
    std::vector<int32_t> verify_rows;
    size_t verify_lookups = 0;
    size_t verify_promotions = 0;
    std::vector<llama_moe_cache_verify_routes> verify_routes;
    int32_t og_pf_k = 0;
    int32_t og_pf_budget = 0;
    int32_t n_pf = 0; // ping-pong async prefetch slots appended to each bank when ONEGRAPH prefetch is active
    bool    og_idle_pf_on = false; // LLAMA_MOE_IDLE_PREFETCH=1 (default OFF)
    bool    arc_on = false;        // LLAMA_MOE_CACHE_ARC=1 (default OFF)
    llama_moe_belady_config belady_cfg; // LLAMA_MOE_BELADY_LOOKAHEAD=1 (default OFF)
    int32_t n_vstage = 0; // fork (NANO-EXACT-PF B5/S1): temporary verify staging slots (0 unless LLAMA_NANO_EXACT_PF_VERIFY=1)
    llama_moe_verify_tx_tracker verify_tx;
    struct verify_tx_layer {
        uint64_t             tx_gen        = 0;
        int32_t              il            = -1;
        int32_t              ig            = -1;
        int32_t              ci            = -1;
        bool                 advance       = true;
        bool                 is_replay     = false;
        int32_t              n_rows        = 0;
        int32_t              n_skip_prefix = 0; // Blocker #6: leading already-accounted replay prefix rows
        int32_t              n_guaranteed  = 1;
        int32_t              n_used        = 0;
        int32_t              ids[GGML_MOE_OG_MAX_IDS] = {};
        std::vector<int32_t> ids_vec;           // non-empty for wide copy-mode replay batches (> 64 IDs)
    };
    struct detached_verify_tx {
        int32_t                      seq_id = -1;
        uint64_t                     token  = 0;
        std::vector<verify_tx_layer> layers;
    };
    std::vector<verify_tx_layer>                 pending_verify_tx; // protected by og->mu
    std::unordered_map<uint64_t, detached_verify_tx> detached_verify_txs; // Blocker #5: detached before intervening graph (0 inferred credit)
    std::atomic<bool>                            has_pending_verify_tx{false};
    std::atomic<bool>                            has_detached_verify_tx{false};
    std::atomic<bool>                            submitted_verify_active{false};
    int32_t                                      submitted_verify_seq_id      = -1;
    uint64_t                                     submitted_verify_gen         = 0;
    int32_t                                      submitted_verify_skip_prefix = 0;
    int32_t                                      submitted_verify_rows        = 0;
    int32_t                                      submitted_verify_guaranteed  = 0;
    bool                                         submitted_verify_is_replay   = false;
    std::atomic<uint32_t>        verify_unsup_logged{0};
    bool    og_pf_paused = false;
    std::mutex stats_mu; // protects stats_small / stats_large across per-device ONEGRAPH workers
    // Multi-GPU ONEGRAPH shared portable host-expert pins (declared before og_devs so pins outlive every worker)
    void (*og_shared_unpin)(void *) = nullptr;
    std::vector<void *> og_shared_pins;
    std::vector<std::unique_ptr<llama_moe_og>> og_devs;
    std::unique_ptr<llama_moe_og_cpu_pool>     og_cs_pool; // indexed by device id

    void og_ram_stage_clear() {
        for (auto & d : devices) {
            if (d.og_ram_stage != nullptr) {
                llama_ink_host_free(d.og_ram_stage, d.og_ram_stage_bytes);
                d.og_ram_stage       = nullptr;
                d.og_ram_stage_bytes = 0;
            }
        }
    }

    void og_shared_pins_clear() {
        if (og_shared_unpin != nullptr) {
            for (void * tok : og_shared_pins) {
                og_shared_unpin(tok);
            }
        }
        og_shared_pins.clear();
        og_shared_unpin = nullptr;
    }

    bool og_any() const {
        for (const auto & p : og_devs) {
            if (p) {
                return true;
            }
        }
        return false;
    }

    llama_moe_og * og_for_dev(int32_t id) const {
        return id >= 0 && (size_t) id < og_devs.size() ? og_devs[id].get() : nullptr;
    }

#ifdef LLAMA_MOE_CACHE_TEST
    impl() : n_expert_used(1) {}
#endif

    bool    compact_drafter = false;
    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, bool ploan, int32_t moe_prefetch,
         const std::vector<std::pair<ggml_backend_dev_t, size_t>> & dev_budgets, bool kv_lend_banks,
         llama_moe_cache_layer_scope scope, bool compact_drafter_in) :
            n_expert_used(model.hparams.n_expert_used_max()),
            n_model_layers(model.layers.size()),
            n_target_layers(model.hparams.n_layer()),
            layers(model.has_moe_bucket_splits ? model.layers.size() * (size_t) model.max_moe_buckets() : model.layers.size()),
            cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)),
            kv_lend_on(!compact_drafter_in && kv_lend_banks),
            kvtail_blocks_og(!compact_drafter_in && kvtail_on && !kv_lend_banks),
            ssd_b2_state(model.has_moe_bucket_splits ? model.layers.size() : 0),
            compact_drafter(compact_drafter_in) {
        auto cache_layer_experts = [&](size_t cil) {
            return llama_moe_cache_layer_experts_bucket(model.layers[cil % n_model_layers], (int) (cil / n_model_layers));
        };
        const bool ink_tsplit = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && llm_ink_tsplit_on(); // [INKTSPLIT]
        ep2 = model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && model.arch == LLM_ARCH_DEEPSEEK41 && llm_dsv41_ep2_on(); // [EP2]
        tsplit = ink_tsplit || ep2;
        for (size_t i = 0; i < backends.size(); ++i) {
            const auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backends[i]));
            if (dev_type == GGML_BACKEND_DEVICE_TYPE_GPU || dev_type == GGML_BACKEND_DEVICE_TYPE_IGPU ||
                    (tsplit && dev_type == GGML_BACKEND_DEVICE_TYPE_META)) {
                auto & d = devices.emplace_back();
                d.backend = backends[i];
                d.buft    = bufts[i];
            }
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR && !tsplit) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (ep2) {
            if (devices.size() != 1 || !ggml_backend_is_meta(devices[0].backend) ||
                    ggml_backend_meta_n_backends(devices[0].backend) != 2) {
                throw std::runtime_error("LLAMA_DSV41_EP2=1 requires exactly 2 tensor-split GPU devices");
            }
            ep2_backends[0] = ggml_backend_meta_simple_backend(devices[0].backend, 0);
            ep2_backends[1] = ggml_backend_meta_simple_backend(devices[0].backend, 1);
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        if (!compact_drafter) {
            ux.from_env((int32_t) n_model_layers); // fork (INKCACHEUX) GS1
            if (scope == LLAMA_MOE_CACHE_SCOPE_MTP_ONLY) {
                ux.floor_tokens = 0; // the round size is that of the main model
            }
        }
        const char * loop_share_env = getenv("LLAMA_MOE_CACHE_LOOP_SHARE");
        const bool loop_share = loop_share_env == nullptr || strcmp(loop_share_env, "0") != 0;
        canon.resize(layers.size());
        for (size_t il = 0; il < layers.size(); ++il) {
            canon[il] = (int32_t) il;
            if (!loop_share) {
                continue;
            }
            const auto experts = cache_layer_experts(il);
            for (size_t jl = 0; jl < il && !experts.empty(); ++jl) {
                if (cache_layer_experts(jl) == experts) {
                    canon[il] = (int32_t) jl;
                    break;
                }
            }
        }

        belady_revisit.assign(layers.size(), 0);
        for (size_t il = 0; il < layers.size(); ++il) {
            for (size_t jl = il + 1; jl < layers.size(); ++jl) {
                if (canon[jl] == canon[il]) {
                    belady_revisit[il] = 1;
                    break;
                }
            }
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        const char * cpu_exl3 = getenv("GGML_CPU_EXL3");
        const bool native_cpu_exl3 = cpu_exl3 && strcmp(cpu_exl3, "1") == 0;
        for (size_t il = 0; il < layers.size(); ++il) {
            const size_t model_il = il % n_model_layers;
            if (scope == LLAMA_MOE_CACHE_SCOPE_TRUNK_ONLY && model_il >= n_target_layers) {
                continue;
            }
            if (scope == LLAMA_MOE_CACHE_SCOPE_MTP_ONLY && model_il < n_target_layers) {
                continue;
            }
            auto experts = cache_layer_experts(il);
            if (experts.empty() ||
                (native_cpu_exl3 && std::any_of(experts.begin(), experts.end(), [](const ggml_tensor * t) { return ggml_exl3_bits(t->type) != 0; })) ||
                !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight) ||
                !ux.layer_selected((int32_t) ((size_t) canon[il] % n_model_layers))) { // fork (INKCACHEUX) GS1: a looped layer's visits follow its first visit
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(model_il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            if (ep2) {
                for (const ggml_tensor * t : experts) {
                    if (!ggml_backend_meta_ep2_type_supported(t->type)) {
                        throw std::runtime_error(std::string("LLAMA_DSV41_EP2=1 does not support expert weight type ") + ggml_type_name(t->type));
                    }
                }
            }
            if (!llama_moe_cache_backend_supports_layer(devices[id].backend, model.layers[model_il], experts, n_expert_used)) {
                continue;
            }
            const bool merge_ne2 = tight_pack_on && !ep2;
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts, merge_ne2); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                for (const ggml_tensor * t : experts) {
                    it->slot_bytes.push_back(dev_expert_bytes(model, t));
                }
            }
            if (model.layers[model_il].has_moe_bucket_split()) {
                it->has_bucket_split = true;
            }
            const int32_t layer_ne = (int32_t) experts[0]->ne[2];
            layers[il].n_expert = layer_ne;
            it->layers.push_back(il);
            if (canon[il] != (int32_t) il) {
                // a later visit of a looped layer: same host experts, counted once
                const auto it_c = std::find(it->layers.begin(), it->layers.end(), canon[il]);
                if (it_c == it->layers.end()) {
                    // canonical layer cached in another group (another device): its bindings own these host
                    // tensors, so this visit is not cached
                    it->layers.pop_back();
                    if (it->layers.empty()) {
                        groups.erase(it);
                    }
                }
                continue;
            }
            it->n_canon++;
            it->max_n_expert  = std::max(it->max_n_expert, layer_ne);
            it->max_slots_cap += ep2 ? ((layer_ne + 1) / 2) : layer_ne;
            for (const ggml_tensor * t : experts) {
                // EXL3 experts: nb[2] can exceed nb[1]*ne[1], so size an expert by its rows
                const size_t bytes = t->nb[1] * t->ne[1] * t->ne[2];
                it->host_bytes         += bytes;
                devices[id].host_bytes += bytes;
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        {
            const char * e = getenv("LLAMA_MOE_CACHE_ROUND");
            const int round_mode = e ? atoi(e) : 0;
            round_on = round_mode == 2;                 // fork (INKMISS): the old CPU-computed design
            stage_on = round_mode != 0 && round_mode != 2; // 1 (any other non-zero value too)
            if (tsplit && stage_on) {
                // [INKTSPLIT] R14: staged admission (stage_on, separate from the mode-2 CPU round) is untested under tensor split
                // (banks cut per card, one host slot table): disabled there until a gate covers it
                LLAMA_LOG_INFO("%s: [INKTSPLIT] LLAMA_MOE_CACHE_ROUND=%d staged admission disabled under tensor split (untested)\n", __func__, round_mode);
                stage_on = false;
            }
            const char * d = getenv("LLAMA_MOE_CACHE_DET");
            det_on = d && atoi(d) != 0;
            if (det_on) {
                round_on = false;
            }
            if (stage_on) {
                const char * st = getenv("LLAMA_MOE_CACHE_ROUND_STAGE");
                n_stage = std::clamp(st && st[0] ? atoi(st) : 2*n_expert_used, n_expert_used, 64*n_expert_used);
            }
            if (const char * pm = getenv("LLAMA_MOE_CACHE_PAIR"); pm && pm[0]) {
                pair_margin = std::max(0.0f, (float) atof(pm));
                if (!stage_on && !round_on) {
                    LLAMA_LOG_WARN("%s: [MCROUND] LLAMA_MOE_CACHE_PAIR=%s ignored: requires LLAMA_MOE_CACHE_ROUND=1 or 2\n", __func__, pm);
                }
            }
            if (const char * nw = getenv("LLAMA_MOE_CACHE_NOWAIT"); nw && atoi(nw) != 0) {
                if (stage_on && ram_tier == nullptr) {
                    nowait_on = true;
                } else {
                    LLAMA_LOG_WARN("%s: [MCROUND] LLAMA_MOE_CACHE_NOWAIT=%s ignored: %s\n", __func__, nw,
                            ram_tier != nullptr ? "off under the hot-expert RAM tier" : "requires LLAMA_MOE_CACHE_ROUND=1");
                }
            }
            if (const char * ss = getenv("LLAMA_MOE_CACHE_SEED_SAVE"); ss && ss[0]) {
                seed_save = ss;
            }
            if (const char * w = getenv("LLAMA_MOE_CACHE_ROUND_SWAPS"); w && w[0]) {
                round_swaps = std::max(1, atoi(w));
            }
            if (const char * b = getenv("LLAMA_MOE_CACHE_ROUND_BOOST"); b && b[0]) {
                round_boost = std::max(1, atoi(b));
            }
        }
        if (tsplit) {
            // [INKTSPLIT] no CPU part and no copy stream next to a split bank (see tsplit)
            if (cpu_share > 0.0f || round_on || fewrow_r > 0) {
                LLAMA_LOG_INFO("%s: [INKTSPLIT] CPU share, CPU round admission and the few-row CPU tier are off under tensor split: every miss is uploaded\n", __func__);
            }
            if (nowait_on) {
                LLAMA_LOG_INFO("%s: [INKTSPLIT] LLAMA_MOE_CACHE_NOWAIT is off under tensor split: uploads are synchronous\n", __func__);
            }
            cpu_share   = this->cpu_share = 0.0f;
            round_on    = false;
            nowait_on   = false;
            fewrow_use  = 0;
        }
        cpu_tier_on = !tsplit && ((cpu_share > 0.0f && !det_on) || round_on || fewrow_r > 0);
        n_zero = (cpu_tier_on || (!tsplit && ssd_skip_budget > 0.0f && !og_skip_on)) // og_skip_on: the device skip needs no zero slots (they would switch ONEGRAPH off)
            ? std::min<int32_t>(n_expert_used, 64) : 0; // merge: cache + prompt + ssd-skip zero-slot users
        if (compact_drafter) {
            // Compact MoE drafter uses its own dedicated routing policy (never inherits trunk LLAMA_MOE_CACHE_PRIOR_*).
            // Default: dynamic warm-up (100% unbiased until hot GPU slots populate) -> zero-PCIe-miss resident-only
            // draft routing (100% lossless for verified target output because verification uses exact target p/q).
            const auto routing = llama_compact_draft_moe_routing_from_env();
            prior_vram_bonus = routing.bonus;
            prior_ram_bonus  = 0.0f;
            prior_protect_top = 0;
            prior_margin_tau  = 0.0f;
            prior_compact_warmup_gate = routing.wait_until_warm;
            prior_compact_warmup_pct  = routing.warmup_pct;
            prior_n_expert = (int32_t) model.hparams.n_expert;
            prior_on       = (prior_vram_bonus > 0.0f) && prior_n_expert > 0 && (!tsplit || ep2);
            if (prior_on && !no_alloc) {
                LLAMA_LOG_WARN("%s: [COMPACT-MOE-DRAFTER] draft router policy=%s (vram_bonus=%.1f, warmup_pct=%d%%; "
                        "prompt/warm-up unbiased, steady-state drafting zero-PCIe-miss)\n",
                        __func__, routing.mode_name, prior_vram_bonus, prior_compact_warmup_pct);
            }
        } else {
        prior_vram_bonus = parse_prior_env("LLAMA_MOE_CACHE_PRIOR_BONUS");
        prior_ram_bonus  = parse_prior_env("LLAMA_MOE_CACHE_PRIOR_RAM_BONUS");
        prior_protect_top = 0;
        if (const char * pt = getenv("LLAMA_MOE_CACHE_PRIOR_PROTECT_TOP"); pt && pt[0]) {
            char * end = nullptr;
            errno = 0;
            const long v = strtol(pt, &end, 10);
            if (errno != 0 || end == pt || *end != '\0' || v < 0 || v > 64) {
                if (!no_alloc) {
                    LLAMA_LOG_WARN("%s: [CACHE-PRIOR] bad LLAMA_MOE_CACHE_PRIOR_PROTECT_TOP '%s' (want 0..64): using 0\n",
                            __func__, pt);
                }
            } else {
                prior_protect_top = (int32_t) v;
            }
        }
        if (prior_ram_bonus > 0.0f && ram_tier == nullptr) {
            if (!no_alloc) {
                LLAMA_LOG_WARN("%s: [CACHE-PRIOR] LLAMA_MOE_CACHE_PRIOR_RAM_BONUS=%.4f ignored: RAM tier inactive\n",
                        __func__, prior_ram_bonus);
            }
            prior_ram_bonus = 0.0f;
        }
        prior_n_expert = (int32_t) model.hparams.n_expert;
        prior_on       = (prior_vram_bonus > 0.0f || prior_ram_bonus > 0.0f) && prior_n_expert > 0 && (!tsplit || ep2);
        if (prior_on && prior_protect_top >= n_expert_used && n_expert_used > 0) {
            if (!no_alloc) {
                LLAMA_LOG_WARN("%s: [CACHE-PRIOR] LLAMA_MOE_CACHE_PRIOR_PROTECT_TOP=%d >= n_expert_used=%d: disabling cache prior (all picks stay unbiased)\n",
                        __func__, prior_protect_top, n_expert_used);
            }
            prior_on = false;
        }
        prior_margin_tau = 0.0f;
        if (const char * mt = getenv("LLAMA_MOE_CACHE_PRIOR_MARGIN_TAU"); mt && mt[0]) {
            char * end = nullptr;
            errno = 0;
            const float v = strtof(mt, &end);
            if (errno != 0 || end == mt || *end != '\0' || !std::isfinite(v) || v < 0.0f || v > 10.0f) {
                if (!no_alloc) {
                    LLAMA_LOG_WARN("%s: [CACHE-PRIOR] bad LLAMA_MOE_CACHE_PRIOR_MARGIN_TAU '%s' (want finite float in [0, 10]): using 0 (off)\n",
                            __func__, mt);
                }
            } else if (v > 0.0f) {
                if (!prior_on) {
                    if (!no_alloc) {
                        LLAMA_LOG_WARN("%s: [CACHE-PRIOR] LLAMA_MOE_CACHE_PRIOR_MARGIN_TAU=%.4f ignored: cache prior is inactive\n",
                                __func__, v);
                    }
                } else if (n_expert_used <= 0 || n_expert_used >= prior_n_expert) {
                    if (!no_alloc) {
                        LLAMA_LOG_WARN("%s: [CACHE-PRIOR] LLAMA_MOE_CACHE_PRIOR_MARGIN_TAU=%.4f ignored: n_expert_used=%d >= n_expert=%d\n",
                                __func__, v, n_expert_used, prior_n_expert);
                    }
                } else {
                    prior_margin_tau = v;
                    if (!no_alloc) {
                        LLAMA_LOG_WARN("%s: [CACHE-PRIOR] margin_tau active: tau=%.4f (token boundary gate: p_k - p_{k+1} < tau)\n",
                                __func__, prior_margin_tau);
                    }
                }
            }
        }
        prior_layer_scale.clear();
        if (const char * ls_env = getenv("LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE"); ls_env && ls_env[0]) {
            if (!prior_on) {
                if (!no_alloc) {
                    LLAMA_LOG_WARN("%s: [CACHE-PRIOR] LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE ignored: cache prior is inactive\n", __func__);
                }
            } else {
                std::string ls_msg;
                if (!llama_moe_cache_prior_parse_layer_scale(ls_env, (int32_t) n_model_layers, prior_layer_scale, ls_msg)) {
                    if (!no_alloc) {
                        LLAMA_LOG_WARN("%s: [CACHE-PRIOR] bad LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE (%s): using uniform 1.0\n",
                                __func__, ls_msg.c_str());
                    }
                    prior_layer_scale.clear();
                } else {
                    if (!ls_msg.empty() && !no_alloc) {
                        LLAMA_LOG_WARN("%s: [CACHE-PRIOR] LLAMA_MOE_CACHE_PRIOR_LAYER_SCALE: %s\n",
                                __func__, ls_msg.c_str());
                    }
                    float min_s = prior_layer_scale[0];
                    float max_s = prior_layer_scale[0];
                    int active_n = 0;
                    for (float s : prior_layer_scale) {
                        min_s = std::min(min_s, s);
                        max_s = std::max(max_s, s);
                        if (s > 0.0f) { ++active_n; }
                    }
                    if (!no_alloc) {
                        LLAMA_LOG_WARN("%s: [CACHE-PRIOR] layer_scale active: min=%.3f max=%.3f active_layers=%d/%zu\n",
                                __func__, min_s, max_s, active_n, prior_layer_scale.size());
                    }
                    if (active_n == 0) {
                        prior_on = false;
                    }
                }
            }
        }
        if (prior_on && !no_alloc) {
            LLAMA_LOG_WARN("%s: [CACHE-PRIOR] decode-only router prior configured: vram_bonus=%.4f ram_bonus=%.4f protect_top=%d margin_tau=%.4f (prompt processing 100%% unbiased)\n",
                    __func__, prior_vram_bonus, prior_ram_bonus, prior_protect_top, prior_margin_tau);
        }
        prior_code_cfg = llama_code_mode_config_from_env();
        if (prior_code_cfg.enabled) {
            if (!prior_on) {
                if (!no_alloc) {
                    LLAMA_LOG_WARN("%s: [CACHE-PRIOR-CODE-DYN] LLAMA_MOE_CACHE_PRIOR_CODE_DYN=1 ignored: cache prior is inactive\n", __func__);
                }
                prior_code_cfg.enabled = false;
            } else if (prior_code_cfg.protect_low >= prior_code_cfg.protect_high ||
                       prior_code_cfg.protect_high >= n_expert_used) {
                if (!no_alloc) {
                    LLAMA_LOG_WARN("%s: [CACHE-PRIOR-CODE-DYN] invalid protect range [%d, %d] for n_expert_used=%d (want 0 <= low < high < K): disabling dynamic mode\n",
                            __func__, prior_code_cfg.protect_low, prior_code_cfg.protect_high, n_expert_used);
                }
                prior_code_cfg.enabled = false;
            } else {
                prior_code_tracker.configure(prior_code_cfg);
                if (!no_alloc) {
                    const uint32_t n_vocab = model.vocab.n_tokens();
                    prior_code_table.assign(n_vocab, 0u);
                    char buf[256];
                    size_t n_flagged = 0;
                    for (uint32_t id = 0; id < n_vocab; ++id) {
                        const llama_token tok = (llama_token) id;
                        if (model.vocab.is_control(tok) || model.vocab.is_unknown(tok) || model.vocab.is_unused(tok)) {
                            continue;
                        }
                        const bool is_ud = model.vocab.is_user_defined(tok);
                        const int32_t n = model.vocab.token_to_piece(tok, buf, (int32_t) sizeof(buf), 0, is_ud);
                        if (n > 0 && (size_t) n <= sizeof(buf)) {
                            const uint8_t f = llama_code_tok_is_code_piece(std::string_view(buf, (size_t) n));
                            prior_code_table[id] = f;
                            n_flagged += f;
                        }
                    }
                    LLAMA_LOG_WARN("%s: [CACHE-PRIOR-CODE-DYN] enabled: code_toks=%zu/%u (%.1f%%) prot=%d->%d attack=%.2f decay=%.3f enter=%.2f exit=%.2f scale=%.2f->%.2f\n",
                            __func__, n_flagged, n_vocab,
                            n_vocab > 0 ? 100.0 * (double) n_flagged / (double) n_vocab : 0.0,
                            prior_code_cfg.protect_low, prior_code_cfg.protect_high,
                            prior_code_cfg.alpha_up, prior_code_cfg.decay,
                            prior_code_cfg.enter_thresh, prior_code_cfg.exit_thresh,
                            prior_code_cfg.scale_prose, prior_code_cfg.scale_code);
                }
            }
        }
        }
        if (ssd_skip_budget > 0.0f && og_skip_on && !no_alloc) {
            LLAMA_LOG_WARN("%s: [OG-SKIP] low-weight cold-route skipping on the DEVICE inside ONEGRAPH (decode only, lossy): rank_floor=%d budget=%.2f, unscaled weights\n",
                    __func__, ssd_skip_rank_floor, ssd_skip_budget);
        } else if (ssd_skip_budget > 0.0f && !no_alloc) {
            LLAMA_LOG_WARN("%s: [SSD-SKIP] cold-SSD low-weight expert skipping ON (decode only): rank_floor=%d budget=%.2f renorm=%d (%s; prompt processing 100%% lossless)\n",
                    __func__, ssd_skip_rank_floor, ssd_skip_budget, (int) ssd_skip_renorm,
                    ssd_skip_renorm ? "rescaled total/kept" : "unscaled");
        }
        if (stage_on) {
            LLAMA_LOG_WARN("%s: [MCROUND] staged admission on: %d staging slots per group, %d admissions per window (x%d after "
                    "a window that ran out), pair margin %.2f%s\n", __func__, n_stage, round_swaps, round_boost, pair_margin,
                    nowait_on ? ", background promotion on a copy stream (NOWAIT)" : "");
        }
        if (round_on) {
            round_cand.assign(groups.size(), {});
            round_backlog.assign(groups.size(), 0);
            round_mark.assign(layers.size()*(size_t) model.hparams.n_expert, 0);
            LLAMA_LOG_WARN("%s: [MCROUND] round admission on: decode misses on the CPU, %d swaps per window (x%d under a backlog), pair margin %.2f\n",
                    __func__, round_swaps, round_boost, pair_margin);
        }
        const char * trace_env = getenv("LLAMA_MOE_CACHE_TRACE");
        const bool trace_requested = trace_env != nullptr && trace_env[0] != '\0';
        // fork: exact Nano lookups use the demand bank itself, with capacity checked for the entire ubatch.
        // LLAMA_MOE_SPEC_CACHE=1 extends accepted-only verify refresh to other models and to lookups without ONEGRAPH.
        // One device only: every device's worker appends to the one verify_routes list under its own lock.
        const char * spec = getenv("LLAMA_NANO_SPEC_CACHE");
        const char * spec_gen = getenv("LLAMA_MOE_SPEC_CACHE");
        const bool spec_gen_on = spec_gen && strcmp(spec_gen, "1") == 0;
        spec_cache_on = spec_gen_on && devices.size() == 1;
        if (spec_gen_on && devices.size() != 1 && !compact_drafter) {
            LLAMA_LOG_WARN("%s: LLAMA_MOE_SPEC_CACHE=1 ignored: %zu devices, verify refresh runs on one device only\n", __func__, devices.size());
        }
        og_verify = !compact_drafter && devices.size() == 1 && (spec_cache_on || (model.graph_family() == LLM_ARCH_NEMOCHONK && spec && strcmp(spec, "1") == 0));
        arc_on = llama_moe_cache_arc_enabled();
        belady_cfg = llama_moe_belady_config::from_env();
        const bool want_idle_pf = !compact_drafter && llama_moe_idle_prefetch_enabled() && (moe_prefetch != 0 || model.graph_family() == LLM_ARCH_NEMOCHONK);
        if (!compact_drafter && llama_moe_idle_prefetch_enabled() && !want_idle_pf) {
            LLAMA_LOG_WARN("%s: [IDLE-PF] LLAMA_MOE_IDLE_PREFETCH=1 ignored: this architecture submits ONEGRAPH prefetch only with --moe-prefetch\n", __func__);
        }
        const bool exact_placement = !compact_drafter && llama_moe_og_exact_placement_ok(devices.size(), model.split_mode() == LLAMA_SPLIT_MODE_TENSOR, model.has_moe_bucket_splits, layers.size());
        const bool exact_pf_active_cfg = (!compact_drafter && model.graph_family() == LLM_ARCH_NEMOCHONK && llama_moe_og_exact_enabled() && exact_placement);
        if (want_idle_pf && exact_pf_active_cfg) {
            LLAMA_LOG_WARN("%s: [IDLE-PF] LLAMA_MOE_IDLE_PREFETCH=1 deferred while LLAMA_NANO_EXACT_PF=1 is active "
                    "(exact-PF uses its own router-first copy stream; idle-PF currently hooks the ONEGRAPH staging ring)\n", __func__);
        }
        // Generalized early ONEGRAPH demand dispatch: LLAMA_MOE_OG_EARLY_DEMAND (alias LLAMA_NANO_EARLY_DEMAND).
        // Default ON for 1-GPU ONEGRAPH host-MoE models with a pre-attention parallel MoE shortcut (hc_moe_read != nullptr)
        // without requiring manual --moe-prefetch; =0 or LLAMA_DEFAULTS=legacy disables. Strictly gated on
        // has_parallel_moe_shortcut so architectures without a pre-attention shortcut (e.g. qwen4exp) keep predictive
        // ONEGRAPH-PF (--moe-prefetch) untouched.
        const char * early_env = getenv("LLAMA_MOE_OG_EARLY_DEMAND");
        if (early_env == nullptr || early_env[0] == '\0') {
            early_env = getenv("LLAMA_NANO_EARLY_DEMAND");
        }
        const bool early_explicit = early_env != nullptr && early_env[0] != '\0';
        const bool early_req = early_explicit ? (atoi(early_env) != 0) : !ggml_defaults_legacy();
        const bool has_parallel_moe_shortcut = std::any_of(model.layers.begin(), model.layers.end(),
                [](const auto & l) { return l.hc_moe_read != nullptr; });
        const bool early_eligible = !no_alloc && !tsplit && devices.size() == 1 && !kvtail_ok &&
                n_zero == 0 && !round_on && !stage_on && fewrow_r == 0 && !trace_requested &&
                ram_tier == nullptr && !exact_pf_active_cfg && !want_idle_pf;
        if (early_explicit && early_req && !has_parallel_moe_shortcut && !no_alloc) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] LLAMA_MOE_OG_EARLY_DEMAND=1 ignored: model has no pre-attention parallel MoE shortcut (hc_moe_read)\n", __func__);
        }
        og_early = !compact_drafter && early_eligible && early_req && has_parallel_moe_shortcut;
        if (og_early && moe_prefetch != 0 && !no_alloc) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] exact early demand active and supersedes predictive ONEGRAPH-PF (--moe-prefetch %d); set LLAMA_MOE_OG_EARLY_DEMAND=0 to use predictive prefetch\n",
                    __func__, moe_prefetch);
        }
        if (og_early || og_verify) {
            og_id_limit = GGML_MOE_OG_RECORD_IDS;
        }
        if (!compact_drafter && !og_early && (moe_prefetch != 0 || want_idle_pf) && !no_alloc && !tsplit && devices.size() == 1 && !kvtail_ok &&
                n_zero == 0 && !round_on && !stage_on && fewrow_r == 0 && !trace_requested &&
                ram_tier == nullptr &&
                !exact_pf_active_cfg &&
                layers.size() <= GGML_MOE_OG_PF_MAX_LAYERS &&
                llama_moe_og::mode((model.graph_family() == LLM_ARCH_QWEN4EXP && !kvtail_ok) || (model.graph_family() == LLM_ARCH_NEMOCHONK && model.nano_og_auto)) == 1) {
            const char * kv = getenv("LLAMA_MOE_PREFETCH_K");
            const char * bv = getenv("LLAMA_MOE_PREFETCH_BUDGET");
            og_idle_pf_on = want_idle_pf;
            if (og_idle_pf_on) {
                const int32_t ring_slots = llama_moe_idle_prefetch_slots();
                const int32_t def_budget = std::max<int32_t>(1, ring_slots / GGML_MOE_OG_PF_SETS);
                og_pf_k = (kv && kv[0]) ? std::clamp(atoi(kv), 1, GGML_MOE_OG_PF_MAX_K) : std::max<int32_t>(llama_moe_idle_prefetch_k(), def_budget);
                og_pf_budget = (bv && bv[0]) ? std::clamp(atoi(bv), 1, og_pf_k) : std::min<int32_t>(def_budget, og_pf_k);
            } else {
                og_pf_k = (kv && kv[0]) ? std::clamp(atoi(kv), 1, GGML_MOE_OG_PF_MAX_K) : 8;
                og_pf_budget = (bv && bv[0]) ? std::clamp(atoi(bv), 1, og_pf_k) : std::min<int32_t>(2, og_pf_k);
            }
            n_pf = GGML_MOE_OG_PF_SETS * og_pf_budget;
        }
        if (!compact_drafter && og_pf_k == 0 && !no_alloc && !tsplit && devices.size() == 1 && !kvtail_ok &&
                n_zero == 0 && !round_on && !stage_on && fewrow_r == 0 && !trace_requested &&
                model.graph_family() == LLM_ARCH_NEMOCHONK && llama_moe_og_exact_verify_enabled() && exact_placement &&
                llama_moe_og::mode(model.nano_og_auto) == 1) {
            n_vstage = llama_moe_og_exact_vstage_slots();
            n_pf = n_vstage; // share bank tail-slot allocation (legacy ONEGRAPH-PF is off when exact-PF is on)
        }
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (size_t ip = 0; ip < g.ref.size(); ++ip) {
                res += GGML_PAD(g.slot_bytes[ip]*(n_slots + n_zero + n_stage + n_pf + 1), alignment); // [INKTSPLIT] per card under the split
            }
            if (ep2 && !g.ref.empty()) {
                const int64_t pmap_ne = g.max_n_expert + (g.has_bucket_split ? 1 : 0);
                res += GGML_PAD((size_t) pmap_ne * sizeof(int32_t), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (!no_alloc && !tsplit) {
                size_t free = 0;
                size_t total = 0;
                ggml_backend_dev_memory(dev, &free, &total);
                d.free_bytes = free;
            }
            if (split_by_free) {
                size_t free = d.free_bytes;
                size_t total = 0;
                if (free == 0) {
                    ggml_backend_dev_memory(dev, &free, &total);
                }
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // Resolve per-device byte budgets:
        //  1) If caller provided explicit per-device auto budgets (dev_budgets), use each device's own budget directly
        //     so asymmetric or VRAM-tight GPUs never throttle roomier GPUs.
        //  2) Otherwise (explicit --moe-cache-mib N), distribute total `size` across active GPUs via water-filling so
        //     surplus from a GPU that saturates its host experts redistributes to GPUs that still have uncached experts.
        if (!dev_budgets.empty()) {
            for (device & d : devices) {
                ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
                for (const auto & kv : dev_budgets) {
                    if (kv.first == dev) {
                        d.budget = kv.second;
                        break;
                    }
                }
            }
        } else if (devices.size() == 1 || tsplit) {
            for (device & d : devices) {
                d.budget = d.host_bytes > 0 ? (size_t) ((double) size * d.split / split_sum) : 0;
            }
        } else {
            std::vector<llama_moe_cache_dev_explicit_input> ein(devices.size());
            for (size_t id = 0; id < devices.size(); ++id) {
                ein[id].split      = devices[id].split;
                ein[id].host_bytes = devices[id].host_bytes;
                ein[id].free_bytes = devices[id].free_bytes;
            }
            const std::vector<size_t> ebudgets = llama_moe_cache_plan_explicit_budgets(ein, size, size_t(64) << 20);
            for (size_t id = 0; id < devices.size(); ++id) {
                devices[id].budget = ebudgets[id];
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
            if (const char * sp = getenv("LLAMA_MOE_CACHE_TRACE_SCORES"); sp != nullptr && *sp != '\0') {
                if (prior_on) {
                    // the argsort input would carry the bias: a replay needs the unbiased scores
                    LLAMA_LOG_WARN("%s: [EXPTRACE] LLAMA_MOE_CACHE_TRACE_SCORES ignored with LLAMA_MOE_CACHE_PRIOR_BONUS / _RAM_BONUS on "
                            "(record the scores without the router prior)\n", __func__);
                } else {
                    trace_scores = fopen(sp, "wb");
                    if (trace_scores == nullptr) {
                        fclose(trace); // the dtor does not run for a throwing ctor
                        trace = nullptr;
                        throw std::runtime_error(std::string("failed to open the MoE cache score trace ") + sp);
                    }
                    const uint32_t n_layer_u = (uint32_t) layers.size();
                    fwrite("MCS1", 1, 4, trace_scores);
                    fwrite(&n_layer_u, sizeof(n_layer_u), 1, trace_scores);
                    LLAMA_LOG_WARN("%s: [EXPTRACE] router selection scores of <= 8-row lookups -> %s (one record per trace record)\n", __func__, sp);
                }
            }
        } else if (const char * sp = getenv("LLAMA_MOE_CACHE_TRACE_SCORES"); sp != nullptr && *sp != '\0' && !no_alloc) {
            LLAMA_LOG_WARN("%s: [EXPTRACE] LLAMA_MOE_CACHE_TRACE_SCORES needs LLAMA_MOE_CACHE_TRACE: off\n", __func__);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        // When a device's budget covers the exact sum of max_slots across all of its groups, hand each group its
        // exact alloc_size(g, max_slots) so proportional double rounding can never leave any group 1 slot short.
        std::vector<size_t> dev_full_alloc(devices.size(), 0);
        std::vector<bool>   dev_full_ok(devices.size(), true);
        for (const group & g : groups) {
            if (g.id < 0 || (size_t) g.id >= devices.size() || g.ref.empty() || g.ref[0] == nullptr) {
                if (g.id >= 0 && (size_t) g.id < devices.size()) {
                    dev_full_ok[(size_t) g.id] = false;
                }
                continue;
            }
            const int32_t ms = g.max_slots_cap;
            const size_t need = alloc_size(g, ms);
            if (need > SIZE_MAX - dev_full_alloc[(size_t) g.id]) {
                dev_full_ok[(size_t) g.id] = false;
            } else {
                dev_full_alloc[(size_t) g.id] += need;
            }
        }
        std::vector<int32_t> floor_slots; // [slot floor] per group, empty: the shares below stay as they are
        if (ux.floor_tokens > 0 && !ep2) {
            std::vector<int32_t> n(groups.size(), 0);
            for (size_t ig = 0; ig < groups.size(); ++ig) { // the shares, as in the loop below
                const group & g = groups[ig];
                const device & d = devices[g.id];
                const int32_t max_slots = g.max_slots_cap;
                const size_t  budget    = dev_full_ok[(size_t) g.id] && d.budget >= dev_full_alloc[(size_t) g.id] ? alloc_size(g, max_slots) :
                    d.host_bytes > 0 ? (size_t) ((double) d.budget*g.host_bytes/d.host_bytes) : 0;
                while (n[ig] < max_slots && alloc_size(g, n[ig] + 1) <= budget) {
                    n[ig]++;
                }
            }
            if (apply_slot_floor(n, alloc_size, "at start")) {
                floor_slots = std::move(n);
            }
        }
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t max_slots = g.max_slots_cap;
            const size_t  full_need = alloc_size(g, max_slots);
            const size_t  budget    = (dev_full_ok[(size_t) g.id] && d.budget >= dev_full_alloc[(size_t) g.id])
                    ? full_need
                    : (d.host_bytes > 0 ? (size_t) ((double) d.budget * g.host_bytes / d.host_bytes) : 0);
            size_t grow_lim = budget; // the byte budget the demand slots grow into (S3: reserved prefetch slots must not eat the minimum)
            if (ux.slots > 0) {
                g.n_slots = std::min(ux.slots, max_slots); // fork (INKCACHEUX) GS1: slot-count form
                if (alloc_size(g, g.n_slots) > budget) {
                    LLAMA_LOG_WARN("%s: [CACHEUX] %d slots for %zu layers take %.1f MiB, over the %.1f MiB the fit gave this group "
                            "(the slot count bypasses the fit; the context may not fit)\n", __func__, g.n_slots, g.layers.size(),
                            alloc_size(g, g.n_slots)/1048576.0, budget/1048576.0);
                }
            } else if (const double mib = ux.dev_budget_mib(g.id); mib >= 0.0) {
                const size_t dev_b = (size_t) (mib * 1024.0 * 1024.0);
                const size_t b = (dev_full_ok[(size_t) g.id] && dev_b >= dev_full_alloc[(size_t) g.id])
                        ? full_need
                        : (size_t) (mib*1024.0*1024.0*g.host_bytes/d.host_bytes); // GS1: MiB per GPU
                grow_lim = b;
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= b) {
                    g.n_slots++;
                }
            } else if (!floor_slots.empty()) {
                g.n_slots = floor_slots[(size_t) (&g - groups.data())];
            } else {
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                    g.n_slots++;
                }
            }
            if (g.n_slots < n_expert_used && n_pf > 0 && ux.slots <= 0) {
                // the optional prefetch/verify tail slots took the bytes the experts of one token need: drop them, size again
                LLAMA_LOG_WARN("%s: %s off: reserving %d tail slots per group left %d demand slots (< %d experts per token)\n",
                        __func__, n_vstage > 0 ? "[NANO-EXACT-PF-VERIFY]" : "[ONEGRAPH-PF]", n_pf, g.n_slots, n_expert_used);
                n_pf = 0; og_pf_k = 0; og_pf_budget = 0; n_vstage = 0; og_idle_pf_on = false;
                g.n_slots = 0;
                while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= grow_lim) {
                    g.n_slots++;
                }
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
        }
        if (tight_pack_on && ux.slots <= 0 && !ep2) {
            std::vector<int32_t> packed(groups.size(), 0);
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                packed[ig] = groups[ig].n_slots;
            }
            tight_pack_leftover_slots_by_dev.assign(devices.size(), 0);
            for (size_t id = 0; id < devices.size(); ++id) {
                const double mib = ux.dev_budget_mib((int32_t) id);
                const size_t cap = mib >= 0.0 ? (size_t) (mib * 1024.0 * 1024.0) : devices[id].budget;
                tight_pack_leftover_slots_by_dev[id] = llama_moe_cache_fill_leftover(groups, (int32_t) id, cap, packed, alloc_size);
            }
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                groups[ig].n_slots = packed[ig];
            }
        }
        for (group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            const int32_t n_expert = g.max_n_expert;
            g.lru.init((int32_t) layers.size(), n_expert, g.n_slots);
            g.lru.layer_n_expert.assign(layers.size(), 0);
            for (int32_t il : g.layers) {
                g.lru.layer_n_expert[(size_t) il] = layers[il].n_expert;
            }
            g.verify_vstage_key.assign((size_t) std::max<int32_t>(0, n_vstage), -1);
            g.verify_vstage_cursor = 0;
            if (arc_on) {
                g.lru.set_arc(true);
            }
            if (belady_cfg.enabled) {
                // groups no longer changes, the pointers stay valid
                g.belady.init((int32_t) layers.size(), n_expert, true, belady_cfg.horizon);
                g.lru.belady = &g.belady;
                g.ep2_lru[0].belady = &g.belady;
                g.ep2_lru[1].belady = &g.belady;
            }
            if (ep2) {
                for (int d = 0; d < 2; ++d) {
                    g.ep2_lru[d].init((int32_t) layers.size(), n_expert, g.n_slots);
                    g.ep2_lru[d].layer_n_expert = g.lru.layer_n_expert;
                    if (arc_on) {
                        g.ep2_lru[d].set_arc(true);
                    }
                }
            }
            init_stage(g);
            n_tensors[g.id] += g.ref.size()*(1 + g.layers.size()) + (ep2 ? 1 : 0);
            n_tensors_host  += g.layers.size()*(cpu_tier_on ? 3 : 1); // slot maps and CPU map (zero-slot CPU tier only)
        }
        if (n_tensors_host == 0) {
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }
        std::vector<size_t> n_prior_tensors(devices.size(), 0);
        if (prior_on) {
            prior_bias.assign(n_model_layers, nullptr);
            prior_dev_id.assign(n_model_layers, -1);
            prior_b2_perm.assign(n_model_layers, {});
            prior_b2_legacy.assign(n_model_layers, 0u);
            prior_b2_gpu.assign(n_model_layers, {});
            prior_nz_snap.assign(n_model_layers, 0);
            prior_layer_on.assign(n_model_layers, 0u);
            prior_layer_dirty.assign(n_model_layers, 0u);
            prior_og_dirty.assign(n_model_layers, 0u);
            prior_canon_members = llama_moe_cache_canon_members(canon);
            prior_host.assign(n_model_layers, {});
            prior_bucket_res.assign(layers.size(), {});
            for (const group & g : groups) {
                if (g.n_slots == 0) {
                    continue;
                }
                for (int32_t cil : g.layers) {
                    prior_bucket_res[(size_t) cil].assign((size_t) layers[cil].n_expert, 0u);
                    const size_t mil = (size_t) cil % n_model_layers;
                    if (prior_dev_id[mil] < 0) {
                        prior_dev_id[mil] = g.id;
                        n_prior_tensors[g.id] += 1;
                    }
                }
            }
            for (size_t mil = 0; mil < n_model_layers; ++mil) {
                if (!model.layers[mil].has_moe_bucket_split()) {
                    continue;
                }
                auto tensor_on_gpu = [](const ggml_tensor * w) {
                    return w != nullptr && w->buffer != nullptr &&
                           !ggml_backend_buft_is_host(ggml_backend_buffer_get_type(w->buffer));
                };
                // every participating projection must be device-resident (merged gate_up, or gate + up, and down)
                const llama_layer & ly = model.layers[mil];
                auto bucket_flags = [&](std::initializer_list<const ggml_tensor *> ts) {
                    std::vector<uint8_t> f;
                    for (const ggml_tensor * t : ts) {
                        if (t != nullptr) {
                            f.push_back(tensor_on_gpu(t) ? 1u : 0u);
                        }
                    }
                    return f;
                };
                prior_b2_legacy[mil] = ly.ffn_exps_legacy_b2 ? 1u : 0u;
                for (int b = 0; b < ly.bucket_count(); ++b) {
                    prior_b2_gpu[mil][(size_t) b] = llama_moe_cache_prior_all_resident(bucket_flags(
                            { ly.bucket_gate_up(b), ly.bucket_gate(b), ly.bucket_up(b), ly.bucket_down(b) })) ? 1u : 0u;
                }
            }
        }
        if (arc_on) {
            LLAMA_LOG_WARN("%s: [MOE-ARC] scan-resistant ARC replacement enabled (LLAMA_MOE_CACHE_ARC=1, %zu group(s))\n",
                    __func__, groups.size());
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
            if (n_prior_tensors[id] > 0) {
                devices[id].prior_ctx = init_ctx(n_prior_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        if (!no_alloc && !tsplit && devices.size() == 1) {
            ggml_backend_dev_t dev0 = ggml_backend_get_device(devices[0].backend);
            ggml_backend_reg_t reg = dev0 ? ggml_backend_dev_backend_reg(dev0) : nullptr;
            using host_weights_buft_fn = ggml_backend_buffer_type_t (*)(int);
            auto fn = reg ? (host_weights_buft_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_get_host_weights_buffer_type_dev") : nullptr;
            if (fn) {
                for (size_t di = 0; di < ggml_backend_reg_dev_count(reg); ++di) {
                    if (ggml_backend_reg_dev_get(reg, di) == dev0) {
                        if (ggml_backend_buffer_type_t pbuft = fn((int) di)) {
                            buft_host = pbuft;
                        }
                        break;
                    }
                }
            }
            if (ggml_backend_buffer_type_t pinstage = dev0 ? ggml_backend_dev_host_buffer_type(dev0) : nullptr) {
                const size_t pin_bytes = (size_t) std::max<int64_t>(64, (int64_t) n_expert_used * 8) * sizeof(int32_t);
                buf_ids.reset(ggml_backend_buft_alloc_buffer(pinstage, pin_bytes));
                if (buf_ids && ggml_backend_buffer_get_type(buf_ids.get()) == pinstage) {
                    ids_pinned = (int32_t *) ggml_backend_buffer_get_base(buf_ids.get());
                    ids_pinned_bytes = pin_bytes;
                } else {
                    buf_ids.reset();
                }
            }
        }
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + n_stage + n_pf + 1);
                GGML_ASSERT(bank->nb[2] == t->nb[1] * t->ne[1]);
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            if (ep2) {
                const int64_t pmap_ne = g.max_n_expert + (g.has_bucket_split ? 1 : 0);
                g.ep2_pass_map = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 1, pmap_ne);
                ggml_format_name(g.ep2_pass_map, "moe_cache.ep2_pass_map.%zu", ig);
            }
            for (int32_t il : g.layers) {
                const size_t model_il = (size_t) il % n_model_layers;
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = cache_layer_experts((size_t) il);
                for (size_t ip = 0; ip < l.experts.size() && canon[il] == il; ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero + n_stage + n_pf, bank->nb[1], bank->nb[2], 0);
                    ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
                }
                const int64_t map_rows = l.n_expert + (model.layers[model_il].has_moe_bucket_split() ? 1 : 0);
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, map_rows);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (cpu_tier_on) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, map_rows);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, map_rows);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }
        if (prior_on) {
            for (size_t mil = 0; mil < n_model_layers; ++mil) {
                if (prior_dev_id[mil] < 0) {
                    continue;
                }
                const int32_t did = prior_dev_id[mil];
                ggml_context * pctx = devices[did].prior_ctx.get();
                prior_bias[mil] = ggml_new_tensor_1d(pctx, GGML_TYPE_F32, prior_n_expert);
                ggml_format_name(prior_bias[mil], "moe_cache.prior_bias-%zu", mil);
                prior_host[mil].assign((size_t) prior_n_expert, 0.0f);
                ggml_tensor * p_src = model.layers[mil].ffn_exps_perm_down ? model.layers[mil].ffn_exps_perm_down : model.layers[mil].ffn_exps_perm;
                if (!no_alloc && model.layers[mil].has_moe_bucket_split() && p_src != nullptr) {
                    prior_b2_perm[mil].resize((size_t) prior_n_expert);
                    ggml_backend_tensor_get(p_src, prior_b2_perm[mil].data(), 0,
                            (size_t) prior_n_expert * sizeof(uint16_t));
                }
            }
            for (device & d : devices) {
                if (!d.prior_ctx) {
                    continue;
                }
                d.prior_buf = llama_memory_bufs::alloc_buf(d.prior_ctx.get(), d.buft, no_alloc, "MoE cache prior");
                if (!no_alloc) {
                    ggml_backend_buffer_clear(d.prior_buf.get(), 0);
                    d.prior_buf_size = ggml_backend_buffer_get_size(d.prior_buf.get());
                }
            }
        }

        for (size_t il = 0; stage_on && il < layers.size() && stage_first_il < 0; ++il) {
            stage_first_il = layers[il].ig >= 0 ? (int32_t) il : -1; // fork (INKMISS, R3): window start
        }

        if (ploan_on && ploan && !no_alloc && tsplit) {
            LLAMA_LOG_INFO("%s: [INKTSPLIT] PLOAN (elastic banks) is off under tensor split\n", __func__);
        } else if (ploan_on && ploan && !no_alloc) {
            ploan_init(); // fork (PLOAN): only with a prompt streamer (the context says so)
        }
        if ((kvtail_on && ploan && !no_alloc) || (kv_lend_on && !tsplit && !ep2 && !no_alloc)) {
            kvtail_init(); // VMM banks for tail-slot KV lending; graceful no-op if VMM unavailable
        }
        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            if (buft_elastic && alloc_elastic(d)) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        if (!no_alloc) {
            sd_manage();
        }
        try {
            buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        } catch (...) {
            if (buft_host == ggml_backend_cpu_buffer_type()) {
                throw;
            }
            buft_host = ggml_backend_cpu_buffer_type();
            buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        }
        buf_host_is_pinned = (buft_host != ggml_backend_cpu_buffer_type());
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                if (ep2) {
                    for (int d = 0; d < 2; ++d) {
                        g.ep2_slot_maps[d].assign(layers.size(), {});
                    }
                }
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        if (layers[il].slot_map->ne[1] == layers[il].n_expert + 1) {
                            slots[layers[il].n_expert] = -1; // [B2] sentinel row for skipped other-bucket routes
                        }
                        if (canon[il] == il) {
                            g.lru.slot_map[il] = slots; // visits of a looped layer plan and upload this one
                            if (ep2) {
                                const int32_t ne = (int32_t) layers[il].slot_map->ne[1];
                                for (int d = 0; d < 2; ++d) {
                                    g.ep2_slot_maps[d][il].assign(ne, g.ep2_lru[d].empty);
                                    if (ne == layers[il].n_expert + 1) {
                                        g.ep2_slot_maps[d][il][layers[il].n_expert] = -1;
                                    }
                                    g.ep2_lru[d].slot_map[il] = g.ep2_slot_maps[d][il].data();
                                }
                            }
                        }
                    }
                }
            }
            if (ep2) {
                init_ep2_pass_maps();
            }
            // two warm starts (MCS1 seed, MCH1 heat) fill the same slots from zero: both would map two experts to one slot.
            // Reject them together, one log line; the cache then starts empty.
            const char * seed_env = getenv("LLAMA_MOE_CACHE_SEED");
            const char * heat_env = getenv("LLAMA_MOE_CACHE_HEAT");
            warm_conflict = seed_env && seed_env[0] && heat_env && heat_env[0];
            if (warm_conflict) {
                LLAMA_LOG_WARN("%s: [MCSEED] LLAMA_MOE_CACHE_SEED and LLAMA_MOE_CACHE_HEAT are both set: both are ignored (they would fill the same slots); the cache starts empty\n", __func__);
            } else if (seed_env && seed_env[0]) {
                seed_load(seed_env);
                slot_invariant_check("seed");
            }
            if (const char * prior_env = getenv("LLAMA_MOE_CACHE_PRIOR"); prior_env && prior_env[0]) {
                prior_load(model, prior_env);
            }
        }

        if (!no_alloc) {
            if (model.moe_arena_size() == 0 && ram_tier == nullptr) {
                ramlock = llama_moe_ramlock::from_env((int32_t) layers.size(), (int32_t) model.hparams.n_expert);
            } else if (const char * g = getenv("LLAMA_MOE_RAM_LOCK_GIB"); g && atof(g) > 0.0) {
                LLAMA_LOG_WARN("%s: [RAMLOCK] skipped: host experts are already managed by %s\n", __func__,
                        ram_tier != nullptr ? "the bounded hot-expert RAM tier" : "the MoE arena");
            }
            if (ramlock) {
                for (const group & g : groups) {
                    for (int32_t il : g.layers) {
                        if (canon[il] == il) {
                            ramlock->add_layer(il, layers[il].experts);
                        }
                    }
                }
                ramlock->start();
            }
            prefetch = llama_moe_prefetch::from_env((int32_t) layers.size());
            if (prefetch && (tsplit || ram_tier != nullptr)) {
                LLAMA_LOG_INFO("%s: NEXTPF (uploads ahead of the lookup) is off under %s\n", __func__,
                        ram_tier != nullptr ? "the hot-expert RAM tier" : "tensor split");
                prefetch.reset();
            }
            if (prefetch && prior_on) {
                LLAMA_LOG_WARN("%s: [NEXTPF] off: not with the Cache-Prior (its uploads change residency after the prior refresh)\n", __func__);
                prefetch.reset();
            }
            if (prefetch && (round_on || det_on)) {
                LLAMA_LOG_WARN("%s: [NEXTPF] off: not with LLAMA_MOE_CACHE_ROUND / LLAMA_MOE_CACHE_DET\n", __func__);
                prefetch.reset();
            }
            if (prefetch) {
                pf_pred.assign(model.hparams.n_expert, 0);
                LLAMA_LOG_WARN("%s: [NEXTPF] decode lookups upload up to %d experts of the next layer ahead (LLAMA_MOE_CACHE_NEXT_PREFETCH)\n",
                        __func__, prefetch->budget());
            }
        }

        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        ux_init(model, no_alloc); // fork (INKCACHEUX)

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            if (ep2) {
                LLAMA_LOG_WARN("%s: [EP2] DeepSeek-V4.1 expert-parallel over P2P ON (LLAMA_DSV41_EP2=1): %.2f MiB/card (%.2f MiB combined unique experts across 2 GPUs; GPU 0 = even, GPU 1 = odd, concurrent dual-GPU async H2D)\n",
                        __func__, d.buf_size / 1048576.0, 2.0 * d.buf_size / 1048576.0);
            } else if (tsplit) {
                LLAMA_LOG_INFO("%s: [INKTSPLIT] tensor split: the banks are cut like the experts they cache (the size above is per card), "
                        "one host slot table for all cards, synchronous uploads\n", __func__);
            }
            if (fewrow_r > 0 && !tsplit) {
                LLAMA_LOG_WARN("%s: [FEWROW] misses routed to <= %d%s rows of a ubatch of >= %lld rows are computed on the CPU "
                        "(LLAMA_MOE_CACHE_FEWROW_CPU), %d zero slots per group\n", __func__, fewrow_r, fewrow_auto ? " (auto: set by [SPLITCAL])" : "",
                        (long long) fewrow_min, n_zero);
            }
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/std::max<int32_t>(1, g.max_slots_cap),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                    if (g.n_canon != (int32_t) g.layers.size()) {
                        LLAMA_LOG_INFO("%s: %2zu layer visits share the experts of %d physical layers (LLAMA_MOE_CACHE_LOOP_SHARE=0 disables)\n",
                            __func__, g.layers.size(), g.n_canon);
                    }
                }
            }
            if (tight_pack_on) {
                const size_t leftover_dev = id < tight_pack_leftover_slots_by_dev.size() ? tight_pack_leftover_slots_by_dev[id] : 0;
                LLAMA_LOG_INFO("%s: [TIGHT-PACK] device %zu: %zu bank group(s), +%zu leftover slot(s) recovered (LLAMA_MOE_CACHE_TIGHT_PACK=0 disables)\n",
                    __func__, id, (size_t) std::count_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == (int32_t) id && g.n_slots > 0; }),
                    leftover_dev);
            }
        }
        og_init(model, no_alloc);
        warmboot_init(model, no_alloc);
        if (prior_on && !no_alloc) {
            cache_prior_refresh_all(true);
        }
        belady_attach_ram_tier();
    }

    // The RAM tier takes one table, so it is attached only when a single group is cached. Called last in the
    // constructor: the destructor, which detaches, does not run if the constructor throws.
    void belady_attach_ram_tier() {
        if (!belady_cfg.enabled || ram_tier == nullptr) {
            return;
        }
        int32_t ig_cached = -1;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            if (groups[ig].n_slots > 0) {
                if (ig_cached >= 0) {
                    LLAMA_LOG_INFO("%s: [BELADY] several cached groups, the RAM tier keeps its CLOCK order\n", __func__);
                    return;
                }
                ig_cached = (int32_t) ig;
            }
        }
        if (ig_cached < 0) {
            return;
        }
        std::vector<std::pair<const void *, int32_t>> host_layers;
        for (int32_t il : groups[ig_cached].layers) {
            if (canon[il] != il) {
                continue;
            }
            for (const ggml_tensor * w : layers[il].experts) {
                host_layers.emplace_back(w->data, il);
            }
        }
        ram_tier->set_belady_table(&groups[ig_cached].belady, host_layers);
        belady_in_ram_tier = true;
    }

    // fork (ONEGRAPH): one or more devices (-sm layer), every active group sized with one expert count,
    // no zero slots (CPU share, round admission, few-row tier) and no trace.
    // On multi-GPU (issue #123): each active GPU gets its own llama_moe_og worker, ring, and device map while
    // sharing one portable page-locked host expert registration table (kill switch: LLAMA_MOE_ONEGRAPH_MULTI=0).
    void og_init(const llama_model & model, bool no_alloc) {
        const bool explicit_og = llama_moe_og::is_explicit();
        // NANOOG: per model; the loader chose the anonymous load for this Nano, so a decline below is logged (explicit_og logs)
        const bool nano_auto = model.graph_family() == LLM_ARCH_NEMOCHONK && model.nano_og_auto;
        const bool want_exact_pf = !compact_drafter && model.graph_family() == LLM_ARCH_NEMOCHONK && llama_moe_og_exact_enabled() &&
                llama_moe_og_exact_placement_ok(devices.size(), model.split_mode() == LLAMA_SPLIT_MODE_TENSOR, model.has_moe_bucket_splits, layers.size());
        const int want_og = llama_moe_og::mode((model.graph_family() == LLM_ARCH_QWEN4EXP && !(kvtail_ok && kvtail_blocks_og)) || nano_auto);
        if (want_og == 0) {
            if (want_exact_pf && !no_alloc) {
                LLAMA_LOG_WARN("%s: [NANO-EXACT-PF] off: requires LLAMA_MOE_ONEGRAPH=1\n", __func__);
            }
            return;
        }
        if (want_exact_pf && want_og != 1 && !no_alloc) {
            LLAMA_LOG_WARN("%s: [NANO-EXACT-PF] off: requires LLAMA_MOE_ONEGRAPH=1 (got mode %d)\n", __func__, want_og);
        }
        if (tsplit) {
            if ((explicit_og || nano_auto || want_exact_pf) && !no_alloc) {
                LLAMA_LOG_INFO("%s: [INKTSPLIT] ONEGRAPH is off under tensor split: lookups go through the host slot table\n", __func__);
            }
            return;
        }
        if (no_alloc || (kvtail_ok && kvtail_blocks_og) || n_zero > 0 || round_on || stage_on || fewrow_r > 0 || trace != nullptr) {
            if ((explicit_og || nano_auto || want_exact_pf) && !no_alloc) {
                LLAMA_LOG_WARN("%s: [ONEGRAPH] off: needs no CPU share, KVTAIL, round/staged admission, few-row tier or trace\n", __func__);
            }
            return;
        }
        std::vector<int32_t> active_ids;
        for (size_t i = 0; i < devices.size(); ++i) {
            if (devices[i].ctx) {
                active_ids.push_back((int32_t) i);
            }
        }
        og_n_expert = 0;
        for (const group & g : groups) {
            if (g.n_slots > 0 && !g.ref.empty()) {
                og_n_expert = std::max(og_n_expert, g.max_n_expert);
            }
        }
        const bool ok = !active_ids.empty() && og_n_expert > 0;
        if (!ok) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] off: no active cached expert group\n", __func__);
            return;
        }
        if (active_ids.size() > 1) {
            const char * multi_og = getenv("LLAMA_MOE_ONEGRAPH_MULTI");
            if (multi_og && strcmp(multi_og, "0") == 0) {
                LLAMA_LOG_INFO("%s: [ONEGRAPH] multi-GPU disabled by LLAMA_MOE_ONEGRAPH_MULTI=0: using host slot tables\n", __func__);
                return;
            }
        }

        // When the bounded hot-expert RAM tier is active and a pool has fewer slots than a single
        // ONEGRAPH batch copy cap, allocate a small per-device pinned staging buffer so each GPU's
        // worker can stage O_DIRECT reads without ever pinning the full model file mapping.
        if (ram_tier != nullptr && ram_tier->min_pool_slots() < (size_t) GGML_MOE_OG_MAX_COPY) {
            std::vector<size_t> max_tuple_dev(devices.size(), 0);
            for (const layer & l : layers) {
                if (l.ig < 0) {
                    continue;
                }
                const int32_t dev_id = groups[l.ig].id;
                if (dev_id < 0 || (size_t) dev_id >= devices.size()) {
                    continue;
                }
                size_t tuple_bytes = 0;
                for (const ggml_tensor * w : l.experts) {
                    tuple_bytes += w->nb[1] * w->ne[1];
                }
                max_tuple_dev[dev_id] = std::max(max_tuple_dev[dev_id], tuple_bytes);
            }
            const size_t max_og_exp = std::min<size_t>((size_t) og_id_limit, (size_t) og_n_expert);
            for (int32_t id : active_ids) {
                const size_t need_stage = max_tuple_dev[id] > 0
                    ? ((max_og_exp * (max_tuple_dev[id] + 256) + 4095) & ~(size_t) 4095)
                    : 0;
                if (need_stage > (64ull << 20)) {
                    LLAMA_LOG_WARN("%s: [ONEGRAPH] off: bounded RAM tier pool has only %zu slots (< %d) and staging would need %.1f MiB; using regular MoE cache path\n",
                            __func__, ram_tier->min_pool_slots(), GGML_MOE_OG_MAX_COPY, need_stage / 1048576.0);
                    og_ram_stage_clear();
                    return;
                }
                if (need_stage > 0) {
                    devices[id].og_ram_stage = llama_ink_host_alloc(need_stage);
                    if (devices[id].og_ram_stage == nullptr) {
                        LLAMA_LOG_WARN("%s: [ONEGRAPH] off: failed to allocate %.1f MiB staging buffer for RAM tier\n",
                                __func__, need_stage / 1048576.0);
                        og_ram_stage_clear();
                        return;
                    }
                    devices[id].og_ram_stage_bytes = need_stage;
                }
            }
        }

        // Helper: collect and page-merge host expert ranges for all cached layers (filter_dev < 0) or one device.
        // When the bounded hot-expert RAM tier is active, register ONLY its bounded pool buffers (plus any
        // per-device staging buffer) instead of pinning the full model file mapping!
        auto collect_merged_pins = [&](int32_t filter_dev) {
            struct pin_range {
                ggml_backend_buffer_t buf;
                void * data;
                size_t size;
            };
            std::vector<pin_range> pins;
            std::set<const void *> seen;
            for (const layer & l : layers) {
                if (l.ig < 0) {
                    continue;
                }
                if (filter_dev >= 0 && groups[l.ig].id != filter_dev) {
                    continue;
                }
                for (const ggml_tensor * w : l.experts) {
                    const size_t span = llama_moe_og_tensor_span(w);
                    if (span > 0 && seen.insert(w->data).second) {
                        if (ram_tier == nullptr || !ram_tier->contains(w->data, span)) {
                            pins.push_back({ w->buffer, w->data, span });
                        }
                    }
                }
            }
            if (ram_tier != nullptr) {
                for (const auto & pr : ram_tier->pin_ranges()) {
                    if (pr.first != nullptr && pr.second > 0 && seen.insert(pr.first).second) {
                        pins.push_back({ nullptr, pr.first, pr.second });
                    }
                }
                for (int32_t id : active_ids) {
                    if (filter_dev >= 0 && filter_dev != id) {
                        continue;
                    }
                    if (devices[id].og_ram_stage != nullptr && devices[id].og_ram_stage_bytes > 0 &&
                            seen.insert(devices[id].og_ram_stage).second) {
                        pins.push_back({ nullptr, devices[id].og_ram_stage, devices[id].og_ram_stage_bytes });
                    }
                }
            }
            // CUDA pins whole pages: adjacent or page-sharing tensors in the same buffer are registered as one
            std::sort(pins.begin(), pins.end(), [](const pin_range & a, const pin_range & b) {
                return a.buf != b.buf ? a.buf < b.buf : a.data < b.data;
            });
            const uintptr_t page_mask = ~(uintptr_t) 4095;
            std::vector<std::pair<void *, size_t>> merged;
            ggml_backend_buffer_t prev_buf = nullptr;
            for (const auto & p : pins) {
                const uintptr_t b = (uintptr_t) p.data;
                if (!merged.empty() && p.buf != nullptr && p.buf == prev_buf) {
                    const uintptr_t mb = (uintptr_t) merged.back().first;
                    const uintptr_t me = mb + merged.back().second;
                    const uintptr_t me_page_end = ((me - 1) & page_mask) + 4096;
                    if (b <= me_page_end) {
                        merged.back().second = std::max(me, b + p.size) - mb;
                        continue;
                    }
                }
                merged.emplace_back(p.data, p.size);
                prev_buf = p.buf;
            }
            return merged;
        };

        og_devs.resize(devices.size());
        if (active_ids.size() == 1) {
            const int32_t id = active_ids[0];
            auto merged = collect_merged_pins(-1);
            const bool exact_pf_arg = want_exact_pf && want_og == 1;
            const bool want_cs = !compact_drafter && llama_moe_og_cpu_pool::enabled() && want_og == 1 && !exact_pf_arg &&
                    ram_tier == nullptr && model.graph_family() == LLM_ARCH_NEMOCHONK;
            og_devs[id].reset(llama_moe_og::create(devices[id].backend, devices[id].buft, og_n_expert, (int32_t) layers.size(), merged,
                [this, id](const ggml_moe_og_rec & rec, std::vector<ggml_moe_og_copy> & copies,
                           std::vector<std::pair<int32_t, int32_t>> & upd,
                           ggml_moe_og_cs_slot * cs_slot) { return og_serve(id, rec, copies, upd, cs_slot); },
                [this, id](int32_t * table) { og_snapshot(id, table); },
                want_og, exact_pf_arg ? 0 : og_pf_k, exact_pf_arg ? 0 : og_pf_budget, /*pre_pinned=*/false, exact_pf_arg,
                exact_pf_arg ? false : og_idle_pf_on, want_cs));
            if (want_cs && og_devs[id] && og_devs[id]->cpu_split_active()) {
                auto pool = std::make_unique<llama_moe_og_cpu_pool>();
                int n_reg = 0;
                for (size_t il = 0; il < layers.size(); ++il) {
                    const layer & l = layers[il];
                    if (l.ig < 0 || l.experts.size() != 2) { continue; }
                    const ggml_tensor * up = nullptr;
                    const ggml_tensor * dn = nullptr;
                    for (const ggml_tensor * w : l.experts) {
                        if (!w) { continue; }
                        if (strstr(w->name, "up_exps") != nullptr) { up = w; }
                        else if (strstr(w->name, "down_exps") != nullptr) { dn = w; }
                    }
                    if (up && dn && pool->register_layer((int32_t) il, up, dn, model.hparams.relu_clamp)) {
                        ++n_reg;
                    }
                }
                if (n_reg > 0 && pool->start_and_probe(og_early)) {
                    og_cs_pool = std::move(pool);
                    if (ggml_moe_og_cs_ring * csr = og_devs[id]->cpu_split_ring()) {
                        csr->min_misses = og_cs_pool->min_misses();
                    }
                } else {
                    LLAMA_LOG_WARN("%s: [ONEGRAPH-CPU-SPLIT] off: no eligible Nano layers registered (%d)\n", __func__, n_reg);
                }
            }
            if (og_early && og_devs[id] && want_og == 1) {
                LLAMA_LOG_INFO("%s: [ONEGRAPH] exact early demand enabled (up to %d routes per bank; LLAMA_MOE_OG_EARLY_DEMAND=0 disables)\n",
                        __func__, og_id_limit);
            }
            if (og_devs[id] && og_devs[id]->prefetch_active()) {
                og_pf_build_remap(model, og_devs[id].get(), devices[id].buft);
                og_pf_refresh(true);
                LLAMA_LOG_WARN("%s: [ONEGRAPH-PF] async layer-ahead expert prefetch on: k=%d budget=%d sets=%d (%d bank tail slots/group)\n",
                        __func__, og_pf_k, og_pf_budget, GGML_MOE_OG_PF_SETS, n_pf);
            } else if (og_devs[id] && og_devs[id]->exact_pf_active() && n_vstage > 0 && og_pf_k == 0 && n_pf >= n_vstage) {
                og_devs[id]->set_verify_serve(n_vstage,
                    [this, id](const ggml_moe_og_rec & rec, int32_t n_guaranteed,
                               int32_t n_skip_prefix, bool is_replay,
                               std::vector<ggml_moe_og_copy> & copies,
                               std::vector<std::pair<int32_t, int32_t>> & upd,
                               int32_t * out_slots, int32_t & has_out_slots,
                               llama_moe_og_verify_stats * vstats) {
                        return og_serve_verify(id, rec, n_guaranteed, n_skip_prefix, is_replay,
                                copies, upd, out_slots, has_out_slots, vstats);
                    });
                LLAMA_LOG_WARN("%s: [NANO-EXACT-PF-VERIFY] on: verify-aware MTP admission active (%d temporary staging slots/group, kill switch LLAMA_NANO_EXACT_PF_VERIFY=0)\n",
                        __func__, n_vstage);
            } else if (!og_devs[id]) {
                og_ram_stage_clear();
            }
            if (og_devs[id] && ram_tier != nullptr) {
                og_devs[id]->set_ram_src_resolver(
                    [this, id](int32_t il, int32_t ip, int32_t expert, size_t bytes) -> const void * {
                        return og_resolve_ram_src(id, il, ip, expert, bytes);
                    });
            }
            og_refresh_layer_geoms(/*lock_mu=*/true);
            return;
        }

        // Multi-GPU ONEGRAPH: register the merged union of all cached host experts portably ONCE so adjacent layers
        // assigned to different GPUs never collide on a shared 4 KiB page boundary, then give each active GPU its own
        // llama_moe_og instance using per-device mapped aliases.
        const int32_t first_id = active_ids[0];
        ggml_backend_dev_t dev0 = ggml_backend_get_device(devices[first_id].backend);
        ggml_backend_reg_t reg0 = dev0 ? ggml_backend_dev_backend_reg(dev0) : nullptr;
        auto pin_fn = reg0 ? (void * (*)(ggml_backend_t, void *, size_t, void **)) ggml_backend_reg_get_proc_address(reg0,
                "ggml_backend_cuda_moe_og_pin_alias") : nullptr;
        og_shared_unpin = reg0 ? (void (*)(void *)) ggml_backend_reg_get_proc_address(reg0,
                "ggml_backend_cuda_moe_og_unpin_token") : nullptr;
        if (!pin_fn || !og_shared_unpin) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] multi-GPU off: backend cannot register portable host expert ranges\n", __func__);
            og_shared_unpin = nullptr;
            og_devs.clear();
            og_ram_stage_clear();
            return;
        }
        auto all_merged = collect_merged_pins(-1);
        if (!llama_moe_og::pin_room(all_merged)) {
            og_shared_unpin = nullptr;
            og_devs.clear();
            og_ram_stage_clear();
            return;
        }
        og_shared_pins.reserve(all_merged.size());
        for (const auto & p : all_merged) {
            void * dev_ptr = nullptr;
            void * tok = pin_fn(devices[first_id].backend, p.first, p.second, &dev_ptr);
            if (!tok || dev_ptr == nullptr) {
                LLAMA_LOG_WARN("%s: [ONEGRAPH] multi-GPU off: failed to page-lock shared host expert range (%.1f MiB at %p)\n",
                        __func__, p.second / 1048576.0, p.first);
                og_shared_pins_clear();
                og_devs.clear();
                og_ram_stage_clear();
                return;
            }
            og_shared_pins.push_back(tok);
        }

        bool all_ok = true;
        for (int32_t id : active_ids) {
            auto dev_merged = collect_merged_pins(id);
            og_devs[id].reset(llama_moe_og::create(devices[id].backend, devices[id].buft, og_n_expert, (int32_t) layers.size(), dev_merged,
                [this, id](const ggml_moe_og_rec & rec, std::vector<ggml_moe_og_copy> & copies,
                           std::vector<std::pair<int32_t, int32_t>> & upd,
                           ggml_moe_og_cs_slot * cs_slot) { return og_serve(id, rec, copies, upd, cs_slot); },
                [this, id](int32_t * table) { og_snapshot(id, table); },
                want_og, /*pf_k=*/0, /*pf_budget=*/0, /*pre_pinned=*/true));
            if (!og_devs[id]) {
                all_ok = false;
                break;
            }
            if (ram_tier != nullptr) {
                og_devs[id]->set_ram_src_resolver(
                    [this, id](int32_t il, int32_t ip, int32_t expert, size_t bytes) -> const void * {
                        return og_resolve_ram_src(id, il, ip, expert, bytes);
                    });
            }
        }
        if (!all_ok) {
            LLAMA_LOG_WARN("%s: [ONEGRAPH] multi-GPU init failed on a device: falling back to host slot tables\n", __func__);
            og_devs.clear();
            og_shared_pins_clear();
            og_ram_stage_clear();
            return;
        }
        og_refresh_layer_geoms(/*lock_mu=*/true);
        LLAMA_LOG_WARN("%s: [ONEGRAPH] multi-GPU on: per-device GPU-anchored lookups active on %zu devices (LLAMA_MOE_ONEGRAPH_MULTI=0 disables)\n",
                __func__, active_ids.size());
    }

    const void * og_resolve_ram_src(int32_t dev_id, int32_t il, int32_t ip, int32_t expert, size_t bytes) const {
        if (ram_tier == nullptr || dev_id < 0 || dev_id >= (int32_t) devices.size() ||
                il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];
        if (ip < 0 || (size_t) ip >= l.experts.size()) {
            return nullptr;
        }
        const ggml_tensor * w = l.experts[ip];
        if (!w || !w->data || expert < 0 || expert >= w->ne[2]) {
            return nullptr;
        }
        const uint8_t * host_p = (const uint8_t *) w->data + (size_t) expert * w->nb[2];
        if (const void * res = ram_tier->lookup_resident(host_p, bytes)) {
            return res;
        }
        const device & dev = devices[dev_id];
        for (const auto & tag : dev.og_ram_stage_tags) {
            if (tag.layer == il && tag.proj == ip && tag.expert == expert && tag.bytes == bytes) {
                return tag.ptr;
            }
        }
        if (!ram_tier->contains(host_p, bytes)) {
            return host_p;
        }
        return nullptr;
    }

    void og_refresh_layer_geoms(bool lock_mu) {
        for (size_t id = 0; id < og_devs.size(); ++id) {
            llama_moe_og * dev_og = og_devs[id].get();
            if (!dev_og || dev_og->active_mode() != 1) {
                continue;
            }
            std::vector<llama_moe_og_layer_geom> geoms(layers.size());
            for (size_t il = 0; il < layers.size(); ++il) {
                const layer & l = layers[il];
                if (l.ig < 0 || is_suspended) {
                    continue;
                }
                const group & g = groups[l.ig];
                if (g.id != (int32_t) id || g.n_slots <= 0 || g.banks.size() != l.experts.size() ||
                        l.experts.empty() || l.experts.size() > (size_t) LLAMA_MOE_OG_EXACT_MAX_BANKS) {
                    continue;
                }
                llama_moe_og_layer_geom lg;
                for (int32_t gl : g.layers) {
                    if (gl >= 0 && gl < (int32_t) canon.size() && canon[gl] == gl) {
                        lg.group_rows.push_back(gl);
                        if (gl < GGML_MOE_OG_PF_MAX_LAYERS) {
                            lg.group_row_mask[gl >> 6] |= (1ULL << (gl & 63));
                        }
                    }
                }
                bool ok = true;
                bool have_down = false;
                int32_t next_non_down = 1;
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const ggml_tensor * b = g.banks[ip];
                    if (!w || !b || !b->data || b->nb[2] == 0 || b->ne[2] < g.n_slots) {
                        ok = false;
                        break;
                    }
                    llama_moe_og_proj_geom & pr = lg.proj[lg.n_proj++];
                    pr.bank_base   = (uint64_t) (uintptr_t) b->data;
                    pr.bank_stride = (uint64_t) b->nb[2];
                    pr.max_slots   = (int32_t) b->ne[2];
                    const bool is_dn = (strstr(w->name, "down_exps") != nullptr) || (ip + 1 == l.experts.size() && !have_down);
                    pr.is_down = is_dn;
                    if (is_dn && !have_down) {
                        pr.bank_slot_idx = 0;
                        have_down = true;
                    } else if (next_non_down < LLAMA_MOE_OG_EXACT_MAX_BANKS) {
                        pr.bank_slot_idx = next_non_down++;
                    }
                    pr.ram_tier = (ram_tier != nullptr);
                    if (!pr.ram_tier && w->data != nullptr && w->nb[2] > 0) {
                        pr.host_base   = (uint64_t) (uintptr_t) w->data;
                        pr.host_stride = (uint64_t) w->nb[2];
                        pr.host_bytes  = (uint64_t) llama_moe_og_tensor_span(w);
                    }
                }
                if (ok && lg.n_proj > 0) {
                    geoms[il] = lg;
                }
            }
            dev_og->set_layer_geoms(std::move(geoms), lock_mu);
        }
    }

    // fork (PFPRIOR): read just the router entries, excluding the optional sentinel.
    static std::vector<int32_t> bucket_ids(const llama_layer & ml, int bucket_idx, int32_t n_route) {
        const ggml_tensor * map = ml.bucket_map(bucket_idx);
        const ggml_tensor * bank = ml.bucket_down(bucket_idx);
        if (!bank || !map || !map->buffer || !map->data || map->type != GGML_TYPE_F32 || !ggml_is_contiguous(map) ||
                map->ne[0] < n_route || n_route <= 0 || bank->ne[2] <= 0 || bank->ne[2] > n_route) {
            return {};
        }
        std::vector<float> raw(n_route);
        ggml_backend_tensor_get(map, raw.data(), 0, raw.size() * sizeof(float));
        std::vector<int32_t> ids(n_route, -1);
        for (int32_t e = 0; e < n_route; ++e) {
            const float v = raw[e];
            if (v != -1.0f) {
                if (!(v >= 0 && v < (float) bank->ne[2]) || v != std::floor(v)) {
                    return {};
                }
                ids[e] = (int32_t) v;
            }
        }
        return ids;
    }

    // PFPRIOR: split hot/cold banks. The router scores all n_expert experts, the cache rows hold one bank each in local ids,
    // so the prefetch node maps router ids through the layer's bucket map (the same F32 [n_expert + 1] map the lookups use).
    void og_pf_build_remap(const llama_model & model, llama_moe_og * og, ggml_backend_buffer_type_t buft) {
        if (!model.has_moe_bucket_splits || og == nullptr) {
            return;
        }
        const int32_t n_route = (int32_t) model.hparams.n_expert;
        const int32_t n_rows  = (int32_t) layers.size();
        if (n_route <= 0 || n_route > 512) {
            LLAMA_LOG_WARN("%s: [PFPRIOR] %d router experts (> 512): prefetch stays off on split banks\n", __func__, n_route);
            return;
        }
        std::vector<int32_t> table((size_t) n_route * n_rows, -1);
        std::vector<uint8_t> needs((size_t) n_rows, 0);
        int32_t n_split_rows = 0;
        for (int32_t r = 0; r < n_rows; ++r) {
            const size_t model_il = (size_t) r % n_model_layers;
            const int    b_idx    = (int) ((size_t) r / n_model_layers);
            const llama_layer & ml = model.layers[model_il];
            if (!ml.has_moe_bucket_split() || b_idx >= ml.bucket_count()) {
                continue; // old rule: the scores must be exactly as wide as the map
            }
            if (canon[r] != r || layers[r].ig < 0) {
                continue;
            }
            needs[r] = 1;
            const auto ids = bucket_ids(ml, b_idx, n_route);
            if (ids.empty()) {
                continue;
            }
            std::copy(ids.begin(), ids.end(), table.begin() + (size_t) r * n_route);
            n_split_rows++;
        }
        if (og->set_pf_remap(buft, n_route, table, needs)) {
            LLAMA_LOG_WARN("%s: [PFPRIOR] prefetch remap table on: %d split hot/cold cache rows, router %d -> bank map %d experts\n",
                    __func__, n_split_rows, n_route, og_n_expert);
        } else {
            LLAMA_LOG_WARN("%s: [PFPRIOR] prefetch remap table could not be set: prefetch is a no-op on split banks\n", __func__);
        }
    }

    // PFPRIOR: two prefetches of one layer (hot and cold bank) must not share the tail slots of one bank group: the second
    // record would overwrite slots the first one's lookup may read. True if both rows are in one group and one slot set.
    bool og_prefetch_shares_tail(int32_t il_a, int32_t il_b) const {
        if (il_a < 0 || il_b < 0 || il_a >= (int32_t) layers.size() || il_b >= (int32_t) layers.size()) {
            return false;
        }
        if (layers[il_a].ig < 0 || layers[il_a].ig != layers[il_b].ig) {
            return false;
        }
        return ggml_moe_og_pf_set(il_a) == ggml_moe_og_pf_set(il_b);
    }

    void og_pf_refresh(bool enable) {
        llama_moe_og * pf_og = nullptr;
        for (const auto & p : og_devs) {
            if (p && p->prefetch_active()) {
                pf_og = p.get();
                break;
            }
        }
        if (!pf_og) {
            return;
        }
        std::vector<ggml_moe_og_pf_layer> pf_layers(layers.size());
        memset(pf_layers.data(), 0, pf_layers.size() * sizeof(ggml_moe_og_pf_layer));
        for (size_t il = 0; il < layers.size(); ++il) {
            const layer & l = layers[il];
            if (l.ig < 0 || is_suspended) {
                continue;
            }
            const group & g = groups[l.ig];
            if (g.n_slots <= 0 || g.banks.size() != l.experts.size() || l.experts.size() > GGML_MOE_OG_PF_MAX_T) {
                continue;
            }
            ggml_moe_og_pf_layer & pl = pf_layers[il];
            pl.set = ggml_moe_og_pf_set((int32_t) il);
            for (int32_t other : g.layers) {
                if (ggml_moe_og_pf_set(other) == pl.set) {
                    pl.tail = other;
                    break;
                }
            }
            pl.n_tensors = (int32_t) l.experts.size();
            pl.pf_base   = g.n_slots + n_zero + n_stage;
            pl.k_pf      = og_pf_k;
            pl.n_expert  = g.lru.exp_limit(il);
            bool ok = true;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const ggml_tensor * b = g.banks[ip];
                if (!w || !w->data || !b || !b->data) {
                    ok = false;
                    break;
                }
                pl.host_base[ip]   = (uint64_t) (uintptr_t) w->data;
                pl.host_stride[ip] = (uint64_t) w->nb[2];
                pl.bank_base[ip]   = (uint64_t) (uintptr_t) b->data;
                pl.bank_stride[ip] = (uint64_t) b->nb[2];
                pl.copy_bytes[ip]  = (uint64_t) b->nb[2];
            }
            if (!ok) {
                pl.n_tensors = 0;
            }
        }
        pf_og->pf_set_layers(pf_layers, enable && !is_suspended);
        og_pf_paused = !(enable && !is_suspended);
    }

    bool record_verify(int32_t il, int32_t ci, int32_t used, const std::vector<int32_t> & routes) {
        // An exact transaction replays its own accepted rows, including on ordinary lookup fallback.
        if (verify_rows.empty() || submitted_verify_active.load(std::memory_order_acquire) ||
                il != ci || used <= 0 || routes.size() != verify_rows.size()*used) {
            return false;
        }
        verify_routes.push_back({ ci, used, routes, verify_rows });
        ++verify_lookups;
        return true;
    }

    // lookahead hints from the routes of one lookup; a looped layer ages once per token, on its first visit
    void belady_note(group & g, int32_t il, int32_t ci, const int32_t * sel_ids, int64_t n_tokens, int32_t n_used) {
        if (!g.belady.active) {
            return;
        }
        if (il == ci) {
            g.belady.advance_layer(ci, 1);
        }
        g.belady.record_verify_window(ci, sel_ids, (int32_t) n_tokens, n_used, belady_revisit[il] != 0);
    }

    // fork (ONEGRAPH): the worker's half of copy(): same plan, the GPU does the copies (plus optional CPU-split misses)
    int og_serve(int32_t dev_id, const ggml_moe_og_rec & rec, std::vector<ggml_moe_og_copy> & copies,
                 std::vector<std::pair<int32_t, int32_t>> & upd, ggml_moe_og_cs_slot * cs_slot = nullptr) {
        const int32_t il = rec.layer;
        if (is_suspended || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || rec.n_used <= 0 ||
                rec.n_ids <= 0 || rec.n_ids > og_id_limit || rec.n_ids % rec.n_used != 0) {
            return 0;
        }
        const int32_t ci = canon[il];
        layer & l = layers[il];
        group & g = groups[l.ig];
        if (g.n_slots == 0 || g.id != dev_id) {
            return 0;
        }
        pp_fill_discard_pending_group(g);
        g.clear_verify_vstage();
        device & dev = devices[dev_id];
        if ((size_t) rec.n_ids > sizeof(rec.ids)/sizeof(rec.ids[0])) {
            GGML_ABORT("invalid ONEGRAPH route count %d", rec.n_ids);
        }
        if (xbyte_on) {
            xbyte_count(g, ci, rec.ids, (size_t) rec.n_ids, rec.n_used);
        }

        // ONEGRAPH CPU-split: partition missed experts between host CPU pool and GPU PCIe upload without evicting VRAM slots.
        size_t n_cpu_exp = 0;
        int32_t eff_ids[GGML_MOE_OG_RECORD_IDS];
        for (int32_t i = 0; i < rec.n_ids; ++i) { eff_ids[i] = rec.ids[i]; }
        if (cs_slot != nullptr && cs_slot->seq == rec.seq) {
            for (int32_t i = 0; i < rec.n_ids; ++i) { cs_slot->route_to_cpu[i] = -1; }
            cs_slot->n_route = 0;
            const bool can_cs = og_cs_pool && og_cs_pool->layer_ok(il) && ram_tier == nullptr &&
                    verify_rows.empty() && rec.n_used > 0 && (rec.n_ids % rec.n_used) == 0 &&
                    (rec.n_ids / rec.n_used) <= GGML_MOE_OG_CS_MAX_TOKENS &&
                    rec.n_ids <= GGML_MOE_OG_CS_MAX_ROUTES;
            if (can_cs) {
                const int32_t * smap = g.lru.slot_map[ci];
                std::vector<llama_moe_og_cs_plan_item> misses;
                misses.reserve(16);
                for (int32_t i = 0; i < rec.n_ids; ++i) {
                    const int32_t e = rec.ids[i];
                    if (e < 0 || e >= l.n_expert || smap[e] < g.n_slots) { continue; }
                    bool found = false;
                    for (auto & m : misses) {
                        if (m.expert == e) { m.count++; found = true; break; }
                    }
                    if (!found) { misses.push_back({ e, 1 }); }
                }
                std::vector<int32_t> cpu_exps;
                og_cs_pool->plan_split(il, misses, cpu_exps);
                if (!cpu_exps.empty()) {
                    llama_moe_og_cs_job job;
                    job.seq      = rec.seq;
                    job.layer    = il;
                    job.n_exp    = (int32_t) cpu_exps.size();
                    job.n_tokens = rec.n_ids / rec.n_used;
                    job.slot     = cs_slot;
                    int32_t nr = 0;
                    for (int32_t ei = 0; ei < job.n_exp; ++ei) {
                        const int32_t e = cpu_exps[ei];
                        job.expert[ei] = e;
                        job.first[ei]  = nr;
                        for (int32_t q = 0; q < rec.n_ids; ++q) {
                            if (rec.ids[q] == e) {
                                cs_slot->route_to_cpu[q] = (int8_t) nr;
                                job.tok_of[nr]           = q / rec.n_used;
                                eff_ids[q]               = -1;
                                ++nr;
                            }
                        }
                    }
                    job.first[job.n_exp] = nr;
                    job.n_route          = nr;
                    cs_slot->n_route     = nr;
                    n_cpu_exp            = (size_t) job.n_exp;
                    og_cs_pool->submit(job);
                } else {
                    ggml_moe_og_store_rel(&cs_slot->done, rec.seq);
                }
            } else {
                ggml_moe_og_store_rel(&cs_slot->done, rec.seq);
            }
        }

        dev.og_ids.clear();
        dev.og_ids.reserve(rec.n_ids);
        for (int32_t i = 0; i < rec.n_ids; ++i) {
            if (eff_ids[i] >= 0 && eff_ids[i] < l.n_expert) {
                dev.og_ids.push_back(eff_ids[i]);
            }
        }
        if (!verify_rows.empty() && ci == il && verify_rows.size() == (size_t) (rec.n_ids / rec.n_used)) {
            dev.og_ids.assign(eff_ids, eff_ids + rec.n_ids);
        }
        const bool verify = record_verify(il, ci, rec.n_used, dev.og_ids);
        if (dev.og_ids.empty()) {
            if (n_cpu_exp > 0) {
                std::lock_guard<std::mutex> slk(stats_mu);
                stats & st = (size_t) rec.n_ids <= (size_t) 8 * n_expert_used ? stats_small : stats_large;
                st.misses += n_cpu_exp;
                st.cpu    += n_cpu_exp;
            }
            return 0;
        }
        size_t n_hit = 0;
        auto no_cpu = [](size_t) { return (size_t) 0; };
        // Preserve full [n_tok, n_used] batch shape (including -1 masked/skipped/CPU routes) so CRF clock aging,
        // Belady window boundaries, heat.add_rows(), and warmboot see true token counts instead of collapsing to 1.
        const int64_t plan_tok = rec.n_ids / rec.n_used;
        const int32_t plan_used = rec.n_used;
        // Fallback routes come from graph outputs. Undo ordinary execution residency before crediting accepted rows.
        const bool replay_capture = submitted_verify_active.load(std::memory_order_relaxed) && submitted_verify_gen == 0;
        if (replay_capture && !g.verify_pre_snap.valid) {
            g.lru.save_policy_snapshot(g.verify_pre_snap);
        }
        belady_note(g, il, ci, eff_ids, plan_tok, plan_used);
        if (!g.lru.plan(ci, eff_ids, (size_t) rec.n_ids, plan_tok, plan_used, n_zero, no_cpu, dev.og_fills, dev.og_cpu, n_hit, ci == il, 0, &upd, verify ? verify_rows.data() : nullptr)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (prior_on) {
            cache_prior_og_note(il, dev.og_ids.data(), dev.og_ids.size(), g.lru, upd);
        }
        if (g.lru.n_expert != og_n_expert) {
            // Remap LRU keys (row * g.lru.n_expert + e) into the ONEGRAPH device table stride (row * og_n_expert + e).
            for (auto & u : upd) {
                const int32_t u_il = g.lru.key_layer(u.first);
                const int32_t u_e  = g.lru.key_expert(u.first);
                u.first = u_il * og_n_expert + u_e;
            }
        }
        size_t bytes = 0;
        dev.og_ram_stage_tags.clear();
        if (ram_tier != nullptr && !dev.og_fills.empty()) {
            // GPU is spinning waiting on rec.need == 1, so every prior og_serve copy has 100% completed.
            ram_tier->epoch();
            std::vector<std::pair<const void *, size_t>> want;
            want.reserve(l.experts.size() * dev.og_fills.size());
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t expert_size = g.banks[ip]->nb[2];
                for (const auto & f : dev.og_fills) {
                    want.emplace_back((const uint8_t *) w->data + (size_t) f.expert * w->nb[2], expert_size);
                }
            }
            ram_tier->ensure_many(want);
            size_t stage_off = 0;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = bank->nb[2];
                for (const auto & f : dev.og_fills) {
                    const uint8_t * host_p = (const uint8_t *) w->data + (size_t) f.expert * w->nb[2];
                    const void * src = ram_tier->lookup_resident(host_p, expert_size);
                    if (src == nullptr) {
                        if (ram_tier->contains(host_p, expert_size)) {
                            if (dev.og_ram_stage != nullptr && stage_off + expert_size <= dev.og_ram_stage_bytes) {
                                uint8_t * dst_s = (uint8_t *) dev.og_ram_stage + stage_off;
                                if (ram_tier->read(host_p, expert_size, dst_s)) {
                                    src = dst_s;
                                    dev.og_ram_stage_tags.push_back({ dst_s, il, (int32_t) ip, f.expert, expert_size });
                                    stage_off += (expert_size + 63u) & ~(size_t) 63u;
                                }
                            }
                        } else {
                            src = host_p;
                        }
                    }
                    copies.push_back({ (uint64_t) (uintptr_t) src,
                                       (uint64_t) (uintptr_t) ((uint8_t *) bank->data + (size_t) f.slot * expert_size),
                                       (uint64_t) expert_size });
                    bytes += expert_size;
                }
            }
        } else {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = bank->nb[2];
                for (size_t i = 0; i < dev.og_fills.size();) {
                    size_t n = 1;
                    while (w->nb[2] == expert_size && i + n < dev.og_fills.size() && dev.og_fills[i + n].expert == dev.og_fills[i].expert + (int32_t) n &&
                            dev.og_fills[i + n].slot == dev.og_fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    copies.push_back({ (uint64_t) (uintptr_t) ((const uint8_t *) w->data + dev.og_fills[i].expert*w->nb[2]),
                                       (uint64_t) (uintptr_t) ((uint8_t *) bank->data + dev.og_fills[i].slot*expert_size), (uint64_t) (n*expert_size) });
                    bytes += n*expert_size;
                    i += n;
                }
            }
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu);
            stats & st = (size_t) rec.n_ids <= (size_t) 8*n_expert_used ? stats_small : stats_large;
            st.hits   += n_hit;
            st.misses += dev.og_fills.size() + n_cpu_exp;
            st.cpu    += n_cpu_exp;
            st.bytes  += bytes;
            const llama_moe_og * dev_og = og_for_dev(dev_id);
            const bool exact_exec = dev_og != nullptr && dev_og->exact_pf_active() && dev_og->in_exact_serve();
            if (!replay_capture && heat.on() && llama_moe_og_should_observe_heat(exact_exec, plan_tok)) {
                heat.observe(ci, dev.og_ids.data(), dev.og_ids.size());
                heat.add_rows(ci, plan_tok);
            }
            if (!replay_capture && warmboot.active() && llama_moe_og_should_observe_heat(exact_exec, plan_tok)) {
                warmboot.observe(ci, dev.og_ids.data(), dev.og_ids.size(), plan_tok);
            }
        }
        ggml_h2d_budget_demand(bytes); // HOSTKV08-INK: no-op unless GGML_H2D_BUDGET_MIB is set
        return dev.og_fills.empty() ? 0 : 1;
    }

    // fork (NANO-EXACT-PF Section 9): verify-aware MTP multi-row serve callback (2..6 rows on Nano).
    // Preserves raw rec.ids[0..rec.n_ids-1] row structure, stages single-row speculative-only misses in
    // [g.n_slots, g.n_slots + n_vstage) without mutating slot_map, and emits resolved out_slots[].
    int og_serve_verify(int32_t dev_id, const ggml_moe_og_rec & rec, int32_t n_guaranteed,
                        int32_t n_skip_prefix, bool is_replay,
                        std::vector<ggml_moe_og_copy> & copies,
                        std::vector<std::pair<int32_t, int32_t>> & upd,
                        int32_t * out_slots, int32_t & has_out_slots,
                        llama_moe_og_verify_stats * vstats) {
        has_out_slots = 0;
        const int32_t il = rec.layer;
        if (is_suspended || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || rec.n_used <= 0 ||
                rec.n_ids <= 0 || rec.n_ids > GGML_MOE_OG_MAX_IDS || rec.n_ids % rec.n_used != 0) {
            return 0;
        }
        const int32_t ci = canon[il];
        layer & l = layers[il];
        group & g = groups[l.ig];
        if (g.n_slots == 0 || g.id != dev_id) {
            return 0;
        }
        pp_fill_discard_pending_group(g);
        device & dev = devices[dev_id];
        size_t n_hit = 0;
        const int32_t n_rows = rec.n_ids / rec.n_used;
        const int32_t n_skip = std::clamp(n_skip_prefix, 0, n_rows);
        const int32_t n_guar = n_guaranteed > 0 ? std::min(n_guaranteed, n_rows - n_skip) : 1;
        // Blocker #7: snapshot permanent policy state once per group before the first verify/replay layer of the round.
        const bool had_snap = g.verify_pre_snap.valid;
        if (!had_snap) {
            g.lru.save_policy_snapshot(g.verify_pre_snap);
        }
        if (!g.lru.plan_verify(ci, rec.ids, rec.n_ids, rec.n_used, n_guar, n_vstage, dev.og_fills, out_slots, n_hit,
                &upd, vstats, n_skip, is_replay, verify_d2d_on ? &g.verify_vstage_cursor : nullptr)) {
            if (!had_snap) {
                g.verify_pre_snap.valid = false;
            }
            return 0; // B2/B5: caller rejects unsatisfied miss (sticky ring->error) instead of silent cache pollution
        }
        if (verify_d2d_on && !g.verify_vstage_key.empty()) {
            const int32_t vs_cap = (int32_t) g.verify_vstage_key.size();
            for (const auto & f : dev.og_fills) {
                if (f.slot >= g.n_slots && f.slot < g.n_slots + vs_cap) {
                    g.verify_vstage_key[(size_t) (f.slot - g.n_slots)] = g.lru.make_key(ci, f.expert);
                }
            }
        }
        if (prior_on && !upd.empty()) {
            std::lock_guard<std::mutex> plk(prior_og_mu);
            prior_og_dirty_all = true;
        }
        if (is_replay && vstats) {
            ++vstats->replay_lookups;
        }
        // B5 + Blocker #6: record per-row selections stamped with the submitted round generation & skip prefix.
        verify_tx_layer tx;
        tx.tx_gen        = submitted_verify_gen;
        tx.il            = il;
        tx.ig            = l.ig;
        tx.ci            = ci;
        tx.advance       = (ci == il);
        tx.is_replay     = is_replay;
        tx.n_rows        = n_rows;
        tx.n_skip_prefix = n_skip;
        tx.n_guaranteed  = n_guar;
        tx.n_used        = rec.n_used;
        memcpy(tx.ids, rec.ids, (size_t) rec.n_ids * sizeof(int32_t));
        pending_verify_tx.push_back(std::move(tx));
        has_pending_verify_tx.store(true, std::memory_order_release);
        if (g.lru.n_expert != og_n_expert) {
            for (auto & u : upd) {
                const int32_t u_il = g.lru.key_layer(u.first);
                const int32_t u_e  = g.lru.key_expert(u.first);
                u.first = u_il * og_n_expert + u_e;
            }
        }
        size_t bytes = 0;
        dev.og_ram_stage_tags.clear();
        if (ram_tier != nullptr && !dev.og_fills.empty()) {
            ram_tier->epoch();
            std::vector<std::pair<const void *, size_t>> want;
            want.reserve(l.experts.size() * dev.og_fills.size());
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t expert_size = g.banks[ip]->nb[2];
                for (const auto & f : dev.og_fills) {
                    want.emplace_back((const uint8_t *) w->data + (size_t) f.expert * w->nb[2], expert_size);
                }
            }
            ram_tier->ensure_many(want);
            size_t stage_off = 0;
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = bank->nb[2];
                for (const auto & f : dev.og_fills) {
                    const uint8_t * host_p = (const uint8_t *) w->data + (size_t) f.expert * w->nb[2];
                    const void * src = ram_tier->lookup_resident(host_p, expert_size);
                    if (src == nullptr) {
                        if (ram_tier->contains(host_p, expert_size)) {
                            if (dev.og_ram_stage != nullptr && stage_off + expert_size <= dev.og_ram_stage_bytes) {
                                uint8_t * dst_s = (uint8_t *) dev.og_ram_stage + stage_off;
                                if (ram_tier->read(host_p, expert_size, dst_s)) {
                                    src = dst_s;
                                    dev.og_ram_stage_tags.push_back({ dst_s, il, (int32_t) ip, f.expert, expert_size });
                                    stage_off += (expert_size + 63u) & ~(size_t) 63u;
                                }
                            }
                        } else {
                            src = host_p;
                        }
                    }
                    copies.push_back({ (uint64_t) (uintptr_t) src,
                                       (uint64_t) (uintptr_t) ((uint8_t *) bank->data + (size_t) f.slot * expert_size),
                                       (uint64_t) expert_size });
                    bytes += expert_size;
                }
            }
        } else {
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = bank->nb[2];
                for (size_t i = 0; i < dev.og_fills.size();) {
                    size_t n = 1;
                    while (w->nb[2] == expert_size && i + n < dev.og_fills.size() &&
                            dev.og_fills[i + n].expert == dev.og_fills[i].expert + (int32_t) n &&
                            dev.og_fills[i + n].slot == dev.og_fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    copies.push_back({ (uint64_t) (uintptr_t) ((const uint8_t *) w->data + dev.og_fills[i].expert * w->nb[2]),
                                       (uint64_t) (uintptr_t) ((uint8_t *) bank->data + dev.og_fills[i].slot * expert_size),
                                       (uint64_t) (n * expert_size) });
                    bytes += n * expert_size;
                    i += n;
                }
            }
        }
        if (vstats != nullptr) {
            vstats->copied_bytes += (uint64_t) bytes;
        }
        {
            std::lock_guard<std::mutex> slk(stats_mu);
            stats_small.hits   += n_hit;
            stats_small.misses += dev.og_fills.size();
            stats_small.bytes  += bytes;
        }
        ggml_h2d_budget_demand(bytes);
        if (!dev.og_fills.empty()) {
            has_out_slots = 1;
            return 1;
        }
        return 0;
    }

    // fork (ONEGRAPH): the slot maps of the canonical layers owned by dev_id (looped visits read their canonical row)
    void og_snapshot(int32_t dev_id, int32_t * table) const {
        for (const group & g : groups) {
            if (g.n_slots == 0 || g.id != dev_id) {
                continue;
            }
            for (int32_t il : g.layers) {
                if (canon[il] == il && g.lru.slot_map[il] != nullptr) {
                    int32_t * dst_row = table + (size_t) il * og_n_expert;
                    const int32_t row_ne = std::min(layers[il].n_expert, og_n_expert);
                    if (row_ne < og_n_expert) {
                        std::fill(dst_row + row_ne, dst_row + og_n_expert, -1);
                    }
                    memcpy(dst_row, g.lru.slot_map[il], (size_t) row_ne * sizeof(int32_t));
                }
            }
        }
    }

    // fork (ONEGRAPH skip, flag LLAMA_MOE_OG_SKIP=1, off by default): the SSD-skip rule runs on the device inside the ONEGRAPH lookup, so it stacks
    // with the page-locked path (the host skip needs zero slots, which switch ONEGRAPH off). Same knobs: LLAMA_MOE_SSD_SKIP_BUDGET / _RANK_FLOOR.
    const bool og_skip_on = [] { const char * e = getenv("LLAMA_MOE_OG_SKIP"); return e && e[0] && atoi(e) == 1; }();
    ggml_tensor * og_slots(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_used,
            ggml_tensor * skip_weights = nullptr, ggml_tensor * x_latent = nullptr) const {
        if (is_suspended || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || n_tokens < 1 || n_tokens > 8 ||
                n_tokens*n_used > og_id_limit || n_tokens*n_expert_used > og_id_limit || ggml_nelements(ids) != n_tokens*n_used) {
            return nullptr;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        if (!dev_og || dev_og->active_mode() != 1 ||
                (ggml_nelements(ids) > GGML_MOE_OG_MAX_IDS && g.ref.size()*ggml_nelements(ids) > GGML_MOE_OG_MAX_COPY)) {
            return nullptr;
        }
        ggml_tensor * xl = (x_latent && og_cs_pool && og_cs_pool->layer_ok(il) && dev_og->cpu_split_active()) ? x_latent : nullptr;
        ggml_tensor * node = g.n_slots > 0 ? dev_og->slots(ctx, ids, canon[il], il, g.n_slots, (int32_t) n_used, xl) : nullptr;
        if (node && skip_weights && og_skip_on && ssd_skip_budget > 0.0f && ggml_nelements(skip_weights) == ggml_nelements(ids) &&
                skip_weights->type == GGML_TYPE_F32 && ggml_is_contiguous(skip_weights)) {
            node = ggml_moe_og_slots_skip(ctx, node, skip_weights, ssd_skip_budget, ssd_skip_rank_floor);
        }
        return node;
    }

    size_t og_expert_bytes(int32_t il) const {
        if (il < 0 || (size_t) il >= layers.size() || layers[il].ig < 0) {
            return 0;
        }
        const group & g = groups[layers[il].ig];
        size_t total = 0;
        for (const ggml_tensor * b : g.banks) {
            if (b) {
                total += (size_t) b->nb[2];
            }
        }
        return total;
    }

    bool og_joint_skip_ok(int32_t il_leader, int32_t il_partner) const {
        if (is_suspended || !og_skip_on || !(ssd_skip_budget > 0.0f) ||
                il_leader < 0 || il_leader >= (int32_t) layers.size() ||
                il_partner < 0 || il_partner >= (int32_t) layers.size() ||
                layers[il_leader].ig < 0 || layers[il_partner].ig < 0 ||
                il_leader == il_partner) {
            return false;
        }
        const group & g0 = groups[layers[il_leader].ig];
        const group & g1 = groups[layers[il_partner].ig];
        if (g0.id != g1.id || g0.n_slots <= 0 || g1.n_slots <= 0 ||
                canon[il_partner] < 0 || canon[il_partner] >= 16384 || il_partner >= 65536 ||
                og_expert_bytes(il_leader) == 0 || og_expert_bytes(il_partner) == 0) {
            return false;
        }
        const llama_moe_og * dev_og = og_for_dev(g0.id);
        return dev_og != nullptr && dev_og->active_mode() == 1 && !dev_og->exact_pf_active();
    }

    bool og_skip_set_joint_leader(ggml_tensor * leader_og, ggml_tensor * partner_ids, int32_t il_leader, int32_t il_partner) const {
        if (!leader_og || !partner_ids || leader_og->src[3] == nullptr || leader_og->src[6] != nullptr ||
                !og_joint_skip_ok(il_leader, il_partner) ||
                partner_ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(partner_ids) ||
                ggml_nelements(partner_ids) != ggml_nelements(leader_og->src[0])) {
            return false;
        }
        const group & g1 = groups[layers[il_partner].ig];
        const float self_b = (float) og_expert_bytes(il_leader);
        const float part_b = (float) og_expert_bytes(il_partner);
        int32_t * p = (int32_t *) leader_og->op_params;
        p[12] = ggml_moe_og_skip_pack_joint(GGML_MOE_OG_SKIP_MODE_LEADER, canon[il_partner], il_partner);
        p[13] = g1.n_slots;
        memcpy(p + 14, &self_b, sizeof(self_b));
        memcpy(p + 15, &part_b, sizeof(part_b));
        leader_og->src[6] = partner_ids;
        return true;
    }

    bool og_skip_set_joint_follower(ggml_tensor * follower_og, ggml_tensor * leader_og, int32_t follower_offset) const {
        if (!follower_og || !leader_og || follower_og->src[3] != nullptr || follower_og->src[6] != nullptr ||
                leader_og->src[6] == nullptr || follower_offset < 0 || follower_offset >= GGML_MOE_OG_PF_MAX_LAYERS ||
                ggml_moe_og_skip_joint_mode(((const int32_t *) leader_og->op_params)[12]) != GGML_MOE_OG_SKIP_MODE_LEADER ||
                ggml_nelements(follower_og->src[0]) != ggml_nelements(leader_og->src[0])) {
            return false;
        }
        int32_t * p = (int32_t *) follower_og->op_params;
        p[12] = ggml_moe_og_skip_pack_joint(GGML_MOE_OG_SKIP_MODE_FOLLOWER, follower_offset, 0);
        p[13] = 0;
        p[14] = 0;
        p[15] = 0;
        follower_og->src[6] = leader_og;
        return true;
    }

    bool og_cpu_split_layer_ok(int32_t il) const {
        if (is_suspended || !og_cs_pool || !og_cs_pool->layer_ok(il) || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return false;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return dev_og != nullptr && dev_og->cpu_split_active();
    }

    ggml_tensor * og_cpu_join(ggml_context * ctx, ggml_tensor * experts, int32_t il, int64_t n_used) const {
        if (!og_cpu_split_layer_ok(il)) {
            return nullptr;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return dev_og->cpu_join(ctx, experts, canon[il], il, g.n_slots, (int32_t) n_used);
    }

    ggml_tensor * og_prefetch(ggml_context * ctx, ggml_tensor * pred_ids, int32_t tgt_il) const {
        if (is_suspended || tgt_il < 0 || tgt_il >= (int32_t) layers.size() || layers[tgt_il].ig < 0) {
            return nullptr;
        }
        const group & g = groups[layers[tgt_il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        if (!dev_og || dev_og->active_mode() != 1 || !dev_og->prefetch_active()) {
            return nullptr;
        }
        return g.n_slots > 0 ? dev_og->prefetch(ctx, pred_ids, canon[tgt_il], tgt_il, g.n_slots) : nullptr;
    }

    bool og_exact_active(int32_t il) const {
        if (is_suspended || !ggml_moe_og_exact_layer_fits(layers.size(), il) || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return false;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return g.n_slots > 0 && dev_og != nullptr && dev_og->exact_pf_active();
    }

    bool og_exact_layer_banks(int32_t il, ggml_tensor * & down_bank, ggml_tensor * & up_bank, ggml_tensor * & gate_bank) const {
        down_bank = nullptr;
        up_bank   = nullptr;
        gate_bank = nullptr;
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return false;
        }
        const layer & l = layers[il];
        const group & g = groups[l.ig];
        if (g.banks.size() != l.experts.size() || g.banks.empty() || g.banks.size() > (size_t) LLAMA_MOE_OG_EXACT_MAX_BANKS) {
            return false;
        }
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            ggml_tensor * w = l.experts[ip];
            ggml_tensor * b = g.banks[ip];
            if (!w || !b) {
                return false;
            }
            const bool is_dn = (strstr(w->name, "down_exps") != nullptr) || (ip + 1 == l.experts.size() && down_bank == nullptr);
            if (is_dn && down_bank == nullptr) {
                down_bank = b;
            } else if (up_bank == nullptr) {
                up_bank = b;
            } else if (gate_bank == nullptr) {
                gate_bank = b;
            } else {
                return false;
            }
        }
        return down_bank != nullptr;
    }

    bool og_exact_supports_layer(int32_t il, const ggml_tensor * up, const ggml_tensor * down, int64_t n_used) const {
        if (!og_exact_active(il) || up == nullptr || down == nullptr || n_used < 1 || n_used > GGML_MOE_OG_MAX_IDS ||
                n_expert_used > GGML_MOE_OG_MAX_IDS) {
            return false;
        }
        ggml_tensor * down_b = nullptr, * up_b = nullptr, * gate_b = nullptr;
        if (!og_exact_layer_banks(il, down_b, up_b, gate_b)) {
            return false;
        }
        if (llama_moe_og_exact_proj_enabled() && up_b == nullptr && gate_b == nullptr) {
            return false;
        }
        if (get_cpu_map(il, 1) != nullptr || get_slot_map(il, 1, n_used, false) == nullptr) {
            return false;
        }
        ggml_backend_t be = backend(il);
        if (be == nullptr) {
            return false;
        }
        ggml_tensor * up_c   = get_experts(up);
        ggml_tensor * down_c = get_experts(down);
        if (up_c == nullptr || down_c == nullptr) {
            return false;
        }
        const ggml_init_params params = { 8 * ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr probe_ctx(ggml_init(params));
        if (!probe_ctx) {
            return false;
        }
        ggml_tensor * probe_ids = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, n_used, 1);
        ggml_tensor * b_up      = ggml_new_tensor_3d(probe_ctx.get(), GGML_TYPE_F32, up_c->ne[0],   1,      1);
        ggml_tensor * b_down    = ggml_new_tensor_3d(probe_ctx.get(), GGML_TYPE_F32, down_c->ne[0], n_used, 1);
        return ggml_backend_supports_op(be, ggml_mul_mat_id(probe_ctx.get(), up_c,   b_up,   probe_ids)) &&
               ggml_backend_supports_op(be, ggml_mul_mat_id(probe_ctx.get(), down_c, b_down, probe_ids));
    }

    ggml_tensor * og_exact_begin(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_used, bool proj_pipe = false) const {
        if (!og_exact_active(il) || n_tokens != 1 || n_used < 1 || n_used > GGML_MOE_OG_MAX_IDS ||
                n_expert_used > GGML_MOE_OG_MAX_IDS || ids == nullptr || ggml_nelements(ids) != n_used) {
            return nullptr;
        }
        ggml_tensor * down_b = nullptr, * up_b = nullptr, * gate_b = nullptr;
        if (!og_exact_layer_banks(il, down_b, up_b, gate_b)) {
            return nullptr;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return dev_og->exact_begin(ctx, ids, canon[il], il, g.n_slots, (int32_t) n_used, down_b, up_b, gate_b, proj_pipe);
    }

    ggml_tensor * og_exact_wait(ggml_context * ctx, ggml_tensor * begin_slots, int32_t il, int64_t n_tokens, int64_t n_used, ggml_tensor * ids_keep = nullptr) const {
        if (!og_exact_active(il) || n_tokens != 1 || n_used < 1 || n_used > GGML_MOE_OG_MAX_IDS ||
                n_expert_used > GGML_MOE_OG_MAX_IDS || begin_slots == nullptr || ggml_nelements(begin_slots) != n_used) {
            return nullptr;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return dev_og->exact_wait(ctx, begin_slots, canon[il], il, g.n_slots, (int32_t) n_used, ids_keep);
    }

    ggml_tensor * og_exact_wait_up(ggml_context * ctx, ggml_tensor * begin_slots, int32_t il, int64_t n_tokens, int64_t n_used, ggml_tensor * ids_keep = nullptr) const {
        if (!og_exact_active(il) || n_tokens != 1 || n_used < 1 || n_used > GGML_MOE_OG_MAX_IDS ||
                n_expert_used > GGML_MOE_OG_MAX_IDS || begin_slots == nullptr || ggml_nelements(begin_slots) != n_used) {
            return nullptr;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return dev_og->exact_wait_up(ctx, begin_slots, canon[il], il, g.n_slots, (int32_t) n_used, ids_keep);
    }

    ggml_tensor * og_exact_wait_down(ggml_context * ctx, ggml_tensor * up_slots, int32_t il, int64_t n_tokens, int64_t n_used) const {
        if (!og_exact_active(il) || n_tokens != 1 || n_used < 1 || n_used > GGML_MOE_OG_MAX_IDS ||
                n_expert_used > GGML_MOE_OG_MAX_IDS || up_slots == nullptr || ggml_nelements(up_slots) != n_used) {
            return nullptr;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return dev_og->exact_wait_down(ctx, up_slots, canon[il], il, g.n_slots, (int32_t) n_used);
    }

    bool og_exact_verify_enabled() const {
        if (is_suspended || n_vstage <= 0 || og_pf_k != 0 || n_pf < n_vstage || !llama_moe_og_exact_verify_enabled()) {
            return false;
        }
        for (const auto & p : og_devs) {
            if (p && p->exact_verify_active()) {
                return true;
            }
        }
        return false;
    }

    bool og_exact_verify_active(int32_t il) const {
        if (!og_exact_active(il) || n_vstage <= 0 || og_pf_k != 0 || n_pf < n_vstage) {
            return false;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return dev_og != nullptr && dev_og->exact_verify_active();
    }

    // Should-Fix #1: preflight ALL cached routed layers against the exact constraints enforced by
    // get_slot_map() and build_moe_cache_slots() before binding verify metadata to a ubatch.
    bool og_exact_verify_preflight(
            int32_t   n_tokens,
            int32_t   n_skip_prefix,
            int32_t   n_guaranteed,
            int32_t   n_used_max,
            bool      is_replay,
            int32_t & out_reject_reason) const {
        out_reject_reason = LLAMA_MOE_VR_NONE;
        const bool shape_ok = n_tokens >= 2 && n_tokens <= 8 && n_used_max >= 1 &&
                n_skip_prefix >= 0 && n_skip_prefix <= GGML_MOE_OG_VERIFY_META_SKIP_MASK &&
                ggml_moe_og_verify_shape_valid(n_tokens, n_guaranteed,
                        ggml_moe_og_verify_pack_meta(n_skip_prefix, is_replay ? 1 : 0)) != 0;
        if (!og_exact_verify_enabled() || !shape_ok) {
            out_reject_reason = LLAMA_MOE_VR_OTHER;
            return false;
        }
        const int64_t total_ids = (int64_t) n_tokens * std::max<int64_t>(n_expert_used, n_used_max);
        if (total_ids > GGML_MOE_OG_MAX_IDS) {
            out_reject_reason = LLAMA_MOE_VR_WIDTH;
            return false;
        }
        const int32_t vstage = og_exact_vstage_slots();
        if (!is_replay && (int64_t) (n_tokens - n_guaranteed) * n_used_max > vstage) {
            out_reject_reason = LLAMA_MOE_VR_VSTAGE;
            return false;
        }
        int32_t n_routed = 0;
        for (int32_t il = 0; il < (int32_t) n_target_layers; ++il) {
            const layer & l = layers[il];
            if (l.ig < 0 || groups[l.ig].n_slots == 0) {
                continue;
            }
            n_routed++;
            if (!og_exact_verify_active(il) || get_cpu_map(il, n_tokens) != nullptr) {
                out_reject_reason = LLAMA_MOE_VR_OTHER;
                return false;
            }
            const group & g = groups[l.ig];
            const int32_t n_cap      = kvtail.armed() ? kvtail.groups[l.ig].n_live : g.n_slots;
            const int32_t live_slots = g.n_slots - g.lru.n_dead;
            const int64_t ep_lim     = l.slot_map ? (ep2 ? (l.slot_map->ne[1] + 1) / 2 : l.slot_map->ne[1]) : 0;
            if (!llama_moe_og_verify_layer_fits(n_tokens, n_used_max, ep_lim, max_batch, n_cap, live_slots, vstage, is_replay) ||
                    get_slot_map(il, n_tokens, n_used_max, false) == nullptr) {
                out_reject_reason = LLAMA_MOE_VR_OTHER;
                return false;
            }
            ggml_tensor * down_b = nullptr, * up_b = nullptr, * gate_b = nullptr;
            if (!og_exact_layer_banks(il, down_b, up_b, gate_b)) {
                out_reject_reason = LLAMA_MOE_VR_GRAPH;
                return false;
            }
            ggml_backend_t be = backend(il);
            if (be == nullptr) {
                out_reject_reason = LLAMA_MOE_VR_GRAPH;
                return false;
            }
            const ggml_init_params p = { (6 + 2 * l.experts.size()) * ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr probe_ctx(ggml_init(p));
            if (!probe_ctx) {
                out_reject_reason = LLAMA_MOE_VR_GRAPH;
                return false;
            }
            ggml_tensor * probe_ids    = ggml_new_tensor_2d(probe_ctx.get(), GGML_TYPE_I32, n_used_max, n_tokens);
            ggml_tensor * probe_ids_1d = ggml_reshape_1d(probe_ctx.get(), probe_ids, ggml_nelements(probe_ids));
            ggml_tensor * probe_ogv    = og_exact_verify(probe_ctx.get(), probe_ids_1d, il, n_tokens, n_used_max,
                    n_guaranteed, n_skip_prefix, is_replay);
            std::vector<ggml_tensor *> cached_exps;
            std::vector<uint8_t>       exp_is_dn;
            cached_exps.reserve(l.experts.size());
            exp_is_dn.reserve(l.experts.size());
            for (const ggml_tensor * w : l.experts) {
                ggml_tensor * experts = get_experts(w);
                if (experts == nullptr) {
                    out_reject_reason = LLAMA_MOE_VR_GRAPH;
                    return false;
                }
                cached_exps.push_back(experts);
                exp_is_dn.push_back(strstr(w->name, "down_exps") != nullptr ? 1u : 0u);
            }
            if (!llama_moe_og_exact_preflight_layer_ops(
                    be, probe_ctx.get(), probe_ogv, probe_ids,
                    cached_exps.data(), exp_is_dn.data(), cached_exps.size())) {
                out_reject_reason = LLAMA_MOE_VR_GRAPH;
                return false;
            }
        }
        if (n_routed <= 0) {
            out_reject_reason = LLAMA_MOE_VR_OTHER;
            return false;
        }
        return true;
    }

    int32_t og_exact_vstage_slots() const {
        return (og_pf_k == 0 && n_pf >= n_vstage) ? n_vstage : 0;
    }

    int32_t og_exact_min_live_slots() const {
        int32_t res = -1;
        for (const group & g : groups) {
            if (g.n_slots <= 0) {
                continue;
            }
            const int32_t live = g.n_slots - g.lru.n_dead;
            if (res < 0 || live < res) {
                res = live;
            }
        }
        return res;
    }

    void og_exact_verify_note_unsupported(int32_t reason, int32_t n_tokens, int32_t n_guaranteed, int32_t n_used) {
        if (reason == LLAMA_MOE_VR_NONE) {
            return;
        }
        for (auto & p : og_devs) {
            if (p && p->exact_verify_active()) {
                p->record_verify_unsupported(reason);
                break;
            }
        }
        const uint32_t bit = 1u << (uint32_t) (reason & 7);
        if ((verify_unsup_logged.fetch_or(bit, std::memory_order_relaxed) & bit) == 0u) {
            if (reason == LLAMA_MOE_VR_WIDTH) {
                LLAMA_LOG_WARN("llama_moe_cache: [NANO-EXACT-PF-VERIFY] verification fallback, verify width=%d x top-%d=%d exceeds %d-ID ONEGRAPH limit\n",
                        n_tokens, n_used, n_tokens * n_used, GGML_MOE_OG_MAX_IDS);
            } else if (reason == LLAMA_MOE_VR_VSTAGE) {
                LLAMA_LOG_WARN("llama_moe_cache: [NANO-EXACT-PF-VERIFY] verification fallback, verify width=%d (guaranteed=%d, worst-case spec=%d > vstage=%d, raise LLAMA_NANO_EXACT_PF_VSTAGE to cover)\n",
                        n_tokens, n_guaranteed, (n_tokens - n_guaranteed) * n_used, og_exact_vstage_slots());
            } else if (reason == LLAMA_MOE_VR_GRAPH) {
                LLAMA_LOG_WARN("llama_moe_cache: [NANO-EXACT-PF-VERIFY] verification fallback, graph construction fell back on one or more routed layers (width=%d, guaranteed=%d)\n",
                        n_tokens, n_guaranteed);
            } else {
                LLAMA_LOG_WARN("llama_moe_cache: [NANO-EXACT-PF-VERIFY] verification fallback, unsupported verify batch shape/mode/capacity (width=%d, guaranteed=%d)\n",
                        n_tokens, n_guaranteed);
            }
        }
    }

    // Blocker #6: bind submitted verify/replay owner & generation synchronously BEFORE graph_compute_async so an early
    // async commit always synchronizes and drains the worker before checking pending_verify_tx.
    void og_exact_verify_submit(int32_t seq_id, uint64_t gen, int32_t n_guaranteed, int32_t n_total,
                                int32_t n_skip_prefix = 0, bool is_replay = false) {
        std::vector<std::unique_lock<std::mutex>> locks;
        for (const auto & p : og_devs) {
            if (p && p->active_mode() == 1) {
                // Generation zero borrows ordinary records. Drain older all-hit requests before opening its snapshot.
                if (gen == 0) {
                    p->quiesce();
                }
                locks.emplace_back(p->mu);
            }
        }
        submitted_verify_rows        = n_total;
        submitted_verify_guaranteed  = n_guaranteed;
        submitted_verify_seq_id      = seq_id;
        submitted_verify_gen         = gen;
        submitted_verify_skip_prefix = std::max<int32_t>(0, n_skip_prefix);
        submitted_verify_is_replay   = is_replay;
        submitted_verify_active.store(true, std::memory_order_release);
    }

    ggml_tensor * og_exact_verify(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_used,
                                  int32_t n_guaranteed = 1, int32_t n_skip_prefix = 0, bool is_replay = false) const {
        const bool shape_ok = n_tokens >= 2 && n_tokens <= 8 && n_used >= 1 &&
                n_skip_prefix >= 0 && n_skip_prefix <= GGML_MOE_OG_VERIFY_META_SKIP_MASK &&
                ggml_moe_og_verify_shape_valid(n_tokens, n_guaranteed,
                        ggml_moe_og_verify_pack_meta(n_skip_prefix, is_replay ? 1 : 0)) != 0;
        if (!og_exact_verify_active(il) || !shape_ok ||
                (!is_replay && (n_tokens - n_guaranteed) * n_used > og_exact_vstage_slots()) ||
                n_tokens * n_used > GGML_MOE_OG_MAX_IDS || n_tokens * n_expert_used > GGML_MOE_OG_MAX_IDS ||
                ids == nullptr || ggml_nelements(ids) != n_tokens * n_used) {
            return nullptr;
        }
        ggml_tensor * down_b = nullptr, * up_b = nullptr, * gate_b = nullptr;
        if (!og_exact_layer_banks(il, down_b, up_b, gate_b)) {
            return nullptr;
        }
        const group & g = groups[layers[il].ig];
        llama_moe_og * dev_og = og_for_dev(g.id);
        return dev_og->exact_verify(ctx, ids, canon[il], il, g.n_slots, (int32_t) n_used, n_guaranteed,
                down_b, up_b, gate_b, n_skip_prefix, is_replay);
    }

    void og_exact_verify_upload_ops(
            group                                               & g,
            const std::vector<moe_cache_lru::bank_reconcile_op> & ops,
            uint64_t                                            & reconciled_slots,
            uint64_t                                            & reconciled_bytes,
            const std::vector<int32_t>                          * phys_key_of = nullptr,
            bool                                                  allow_vstage = false) {
        if (ops.empty() || is_suspended || g.id < 0 || g.id >= (int32_t) devices.size() || devices[g.id].buf == nullptr) {
            return;
        }
        const std::vector<moe_cache_lru::bank_reconcile_op> * host_ops_ptr = &ops;
        std::vector<moe_cache_lru::bank_reconcile_op> host_ops;
        if (verify_d2d_on && !tsplit && !ep2 && devices[g.id].backend != nullptr &&
                (allow_vstage || phys_key_of != nullptr)) {
            ggml_backend_t be = devices[g.id].backend;
            std::vector<uint8_t> is_dst((size_t) std::max<int32_t>(0, g.n_slots), 0u);
            for (const auto & op : ops) {
                if (op.slot >= 0 && op.slot < g.n_slots) {
                    is_dst[(size_t) op.slot] = 1u;
                }
            }
            std::unordered_map<int32_t, int32_t> phys_slot_by_key;
            bool phys_map_built = false;
            auto find_gpu_src_slot = [&](int32_t key, int32_t dst_slot) -> int32_t {
                if (allow_vstage) {
                    for (size_t vi = 0; vi < g.verify_vstage_key.size(); ++vi) {
                        if (g.verify_vstage_key[vi] == key) {
                            const int32_t vs = g.n_slots + (int32_t) vi;
                            if (vs != dst_slot) {
                                return vs;
                            }
                        }
                    }
                }
                if (phys_key_of != nullptr) {
                    if (!phys_map_built) {
                        const int32_t lim = std::min<int32_t>((int32_t) phys_key_of->size(), g.n_slots);
                        phys_slot_by_key.reserve(ops.size() * 2 + 8);
                        for (int32_t s = 0; s < lim; ++s) {
                            if (is_dst[(size_t) s] == 0u && (*phys_key_of)[(size_t) s] >= 0) {
                                phys_slot_by_key.emplace((*phys_key_of)[(size_t) s], s);
                            }
                        }
                        phys_map_built = true;
                    }
                    const auto it = phys_slot_by_key.find(key);
                    if (it != phys_slot_by_key.end() && it->second != dst_slot) {
                        return it->second;
                    }
                }
                return -1;
            };
            host_ops.reserve(ops.size());
            uint64_t n_d2d_ops = 0;
            uint64_t n_d2d_b   = 0;
            for (const auto & op : ops) {
                const layer & l = layers[op.il];
                const int32_t ci = canon[op.il];
                const int32_t key = g.lru.make_key(ci, op.expert);
                const int32_t src_slot = find_gpu_src_slot(key, op.slot);
                bool can_d2d = src_slot >= 0 && op.slot >= 0 && op.slot < g.n_slots;
                if (can_d2d) {
                    for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
                        const ggml_tensor * bank = g.banks[ip];
                        if (bank == nullptr || bank->data == nullptr || src_slot >= bank->ne[2] || op.slot >= bank->ne[2]) {
                            can_d2d = false;
                            break;
                        }
                    }
                }
                if (can_d2d) {
                    uint64_t op_bytes = 0;
                    for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
                        ggml_tensor * bank = g.banks[ip];
                        ggml_reset(ctx_views.get());
                        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], 1,
                                bank->nb[1], bank->nb[2], (size_t) src_slot * bank->nb[2]);
                        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], 1,
                                bank->nb[1], bank->nb[2], (size_t) op.slot * bank->nb[2]);
                        ggml_backend_view_init(src_view);
                        ggml_backend_view_init(dst_view);
                        ggml_backend_tensor_copy_async(be, be, src_view, dst_view);
                        op_bytes += (uint64_t) bank->nb[2];
                    }
                    reconciled_slots++;
                    reconciled_bytes += op_bytes;
                    verify_d2d_slots++;
                    verify_d2d_bytes += op_bytes;
                    n_d2d_ops++;
                    n_d2d_b += op_bytes;
                } else {
                    host_ops.push_back(op);
                }
            }
            if (n_d2d_ops > 0) {
                // Ensure stream-ordered D2D promotions land before any cudaStreamPerThread host upload or reuse.
                ggml_backend_synchronize(be);
                if (!verify_d2d_logged) {
                    verify_d2d_logged = true;
                    LLAMA_LOG_WARN("llama_moe_cache: [VERIFY-D2D] engaged: promoted %llu slot(s) (%.2f MiB) GPU->GPU from vstage/bank without PCIe/NVMe re-read (LLAMA_MOE_VERIFY_D2D_PROMOTE=0 disables)\n",
                            (unsigned long long) n_d2d_ops, n_d2d_b / 1048576.0);
                }
            }
            host_ops_ptr = &host_ops;
        }
        const auto & h_ops = *host_ops_ptr;
        if (h_ops.empty()) {
            return;
        }
        const uint64_t pre_slots = reconciled_slots;
        const uint64_t pre_bytes = reconciled_bytes;
        if (ram_tier != nullptr) {
            ram_tier->epoch();
            std::vector<std::pair<const void *, size_t>> want;
            want.reserve(h_ops.size() * g.banks.size());
            for (const auto & op : h_ops) {
                const layer & l = layers[op.il];
                for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    want.emplace_back((const uint8_t *) w->data + (size_t) op.expert * w->nb[2], (size_t) g.banks[ip]->nb[2]);
                }
            }
            ram_tier->ensure_many(want);
            for (const auto & op : h_ops) {
                const layer & l = layers[op.il];
                for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
                    ggml_tensor * bank = g.banks[ip];
                    if (bank != nullptr && bank->data != nullptr) {
                        ram_tier_upload_expert(nullptr, bank, l.experts[ip], op.expert, op.slot, false);
                        reconciled_bytes += (uint64_t) bank->nb[2];
                    }
                }
                reconciled_slots++;
            }
            ram_tier->epoch();
        } else if (nvme != nullptr) {
            for (const auto & op : h_ops) {
                const layer & l = layers[op.il];
                for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
                    ggml_tensor * bank = g.banks[ip];
                    if (bank != nullptr && bank->data != nullptr) {
                        nvme_refill.push_back({ l.experts[ip], bank, op.expert, op.slot });
                        nvme_refill_bytes += bank->nb[2];
                        reconciled_bytes  += (uint64_t) bank->nb[2];
                    }
                }
                reconciled_slots++;
                if (nvme_refill_bytes >= nvme_refill_batch) {
                    nvme_refill_flush();
                }
            }
            nvme_refill_flush();
        } else {
            for (size_t i = 0; i < h_ops.size();) {
                size_t n = 1;
                while (i + n < h_ops.size() &&
                        h_ops[i + n].il == h_ops[i].il &&
                        h_ops[i + n].expert == h_ops[i].expert + (int32_t) n &&
                        h_ops[i + n].slot == h_ops[i].slot + (int32_t) n) {
                    n++;
                }
                const layer & l = layers[h_ops[i].il];
                for (size_t ip = 0; ip < l.experts.size() && ip < g.banks.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    if (bank == nullptr || bank->data == nullptr) {
                        continue;
                    }
                    const size_t expert_size = bank->nb[2];
                    if (w->nb[2] == expert_size) {
                        ggml_backend_tensor_set(bank,
                                (const uint8_t *) w->data + (size_t) h_ops[i].expert * w->nb[2],
                                (size_t) h_ops[i].slot * expert_size,
                                n * expert_size);
                    } else {
                        for (size_t k = 0; k < n; ++k) {
                            ggml_backend_tensor_set(bank,
                                    (const uint8_t *) w->data + (size_t) (h_ops[i].expert + (int32_t) k) * w->nb[2],
                                    (size_t) (h_ops[i].slot + (int32_t) k) * expert_size,
                                    expert_size);
                        }
                    }
                    reconciled_bytes += (uint64_t) (n * expert_size);
                }
                reconciled_slots += (uint64_t) n;
                i += n;
            }
        }
        verify_reread_slots += reconciled_slots - pre_slots;
        verify_reread_bytes += reconciled_bytes - pre_bytes;
    }

    bool og_exact_verify_collect(int32_t seq_id, llama_moe_verify_armed & arm) {
        if (arm.collected != arm.n_total || arm.routes.empty() || is_suspended) {
            return false;
        }
        const og_guard lock = og_hold(false);
        detached_verify_tx tx;
        tx.seq_id = seq_id;
        tx.token = arm.token;
        std::vector<bool> seen(layers.size());
        for (auto & route : arm.routes) {
            const int32_t il = route.layer;
            if (il < 0 || il >= (int32_t) n_target_layers || seen[il] || layers[il].ig < 0 ||
                    route.used < 1 || route.ids.size() != (size_t) arm.n_total * route.used) {
                return false;
            }
            seen[il] = true;
            const auto & g = groups[layers[il].ig];
            if (route.used > g.n_slots - g.lru.n_dead) {
                return false;
            }
            for (int32_t id : route.ids) {
                if (id < 0 || id >= layers[il].n_expert) {
                    return false;
                }
            }
            tx.layers.emplace_back();
            auto & step = tx.layers.back();
            step.tx_gen = arm.token;
            step.il = il;
            step.ig = layers[il].ig;
            step.ci = canon[il];
            step.advance = step.ci == il;
            step.n_rows = arm.n_total;
            step.n_skip_prefix = arm.n_skip_prefix;
            step.n_guaranteed = arm.n_guaranteed;
            step.n_used = route.used;
            step.ids_vec = std::move(route.ids);
        }
        for (size_t il = 0; il < n_target_layers; ++il) {
            if (layers[il].ig >= 0 && groups[layers[il].ig].n_slots > 0 && !seen[il]) {
                return false;
            }
        }
        if (!detached_verify_txs.emplace(arm.token, std::move(tx)).second) {
            return false;
        }
        has_detached_verify_tx.store(true, std::memory_order_release);
        return true;
    }

    bool verify_submission_complete() const {
        if (!submitted_verify_gen || pending_verify_tx.empty()) {
            return false;
        }
        std::vector<bool> seen(n_target_layers);
        for (const auto & tx : pending_verify_tx) {
            if (tx.tx_gen != submitted_verify_gen || tx.il < 0 || (size_t) tx.il >= n_target_layers || seen[tx.il] ||
                    tx.n_rows != submitted_verify_rows || tx.n_guaranteed != submitted_verify_guaranteed ||
                    tx.n_skip_prefix != submitted_verify_skip_prefix || tx.is_replay != submitted_verify_is_replay) {
                return false;
            }
            seen[tx.il] = true;
        }
        for (size_t il = 0; il < n_target_layers; ++il) {
            if (layers[il].ig >= 0 && groups[layers[il].ig].n_slots > 0 && !seen[il]) {
                return false;
            }
        }
        return true;
    }

    // Blocker #5: detach any active submitted verify round before an intervening graph runs.
    // NEVER infers acceptance: rolls back any temporary execution-slot borrows back to verify_pre_snap
    // (0 ops in pure-staging rounds) and preserves recorded route rows keyed by token for explicit caller commit/cancel.
    void og_exact_verify_detach(int32_t seq_id, uint64_t token) {
        if (!submitted_verify_active.load(std::memory_order_acquire) &&
                !has_pending_verify_tx.load(std::memory_order_acquire)) {
            return;
        }
        const og_guard og_lock = og_hold(false);
        if (token != 0) {
            if (!submitted_verify_active.load(std::memory_order_relaxed) ||
                    submitted_verify_seq_id != seq_id || submitted_verify_gen != token) {
                return;
            }
        } else if (!submitted_verify_active.load(std::memory_order_relaxed) && pending_verify_tx.empty()) {
            return;
        }
        const bool complete = verify_submission_complete();
        const int32_t  det_seq = submitted_verify_seq_id;
        const uint64_t det_tok = submitted_verify_gen;
        submitted_verify_seq_id      = -1;
        submitted_verify_gen         = 0;
        submitted_verify_skip_prefix = 0;
        submitted_verify_is_replay   = false;
        submitted_verify_active.store(false, std::memory_order_release);

        bool any_err = false;
        for (const auto & p : og_devs) {
            if (p && p->has_error()) {
                any_err = true;
                break;
            }
        }
        std::vector<moe_cache_lru::bank_reconcile_op> ops;
        uint64_t dummy_slots = 0, dummy_bytes = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            g.clear_verify_vstage();
            if (!g.verify_pre_snap.valid) {
                continue;
            }
            const std::vector<int32_t> pre_keys = g.lru.key_of;
            bool map_changed = false;
            g.lru.rollback_verify_to_snapshot(g.verify_pre_snap, ops, map_changed);
            g.verify_pre_snap.valid = false;
            if (is_suspended) {
                if (is_partial && ig < keep_n.size()) {
                    llama_moe_og_invalidate_kept_prefix(keep_n[ig], pre_keys.data(), g.lru.key_of.data(), g.n_slots);
                }
            } else if (!any_err) {
                og_exact_verify_upload_ops(g, ops, dummy_slots, dummy_bytes, &pre_keys, /*allow_vstage=*/false);
            }
            g.clear_verify_vstage();
            if (map_changed) {
                if (prior_on) {
                    prior_dirty_all = true;
                }
                if (llama_moe_og * dev_og = og_for_dev(g.id)) {
                    dev_og->mark_dirty();
                }
            }
        }
        if (!any_err && complete) {
            detached_verify_txs.emplace(det_tok, detached_verify_tx{ det_seq, det_tok, std::move(pending_verify_tx) });
            has_detached_verify_tx.store(true, std::memory_order_release);
        }
        pending_verify_tx.clear();
        has_pending_verify_tx.store(false, std::memory_order_release);
    }

    // Blocker #7: explicitly cancel ALL active and detached verify transactions BEFORE suspension, partial-loan
    // retained-range selection, or bank resize. Rolls back & physically materializes any borrowed permanent slots
    // while banks are still active/unsuspended (or shrinks keep_n if already partially suspended).
    void og_exact_verify_cancel_all() {
        verify_tx.cancel_all();
        if (!submitted_verify_active.load(std::memory_order_acquire) &&
                !has_pending_verify_tx.load(std::memory_order_acquire) &&
                !has_detached_verify_tx.load(std::memory_order_acquire)) {
            return;
        }
        const og_guard og_lock = og_hold(false);
        submitted_verify_seq_id      = -1;
        submitted_verify_gen         = 0;
        submitted_verify_skip_prefix = 0;
        submitted_verify_is_replay   = false;
        submitted_verify_active.store(false, std::memory_order_release);

        bool any_err = false;
        for (const auto & p : og_devs) {
            if (p && p->has_error()) { any_err = true; break; }
        }
        std::vector<moe_cache_lru::bank_reconcile_op> ops;
        uint64_t dummy_slots = 0, dummy_bytes = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            g.clear_verify_vstage();
            if (!g.verify_pre_snap.valid) {
                continue;
            }
            const std::vector<int32_t> pre_keys = g.lru.key_of;
            bool map_changed = false;
            g.lru.rollback_verify_to_snapshot(g.verify_pre_snap, ops, map_changed);
            g.verify_pre_snap.valid = false;
            if (is_suspended) {
                if (is_partial && ig < keep_n.size()) {
                    llama_moe_og_invalidate_kept_prefix(keep_n[ig], pre_keys.data(), g.lru.key_of.data(), g.n_slots);
                }
            } else if (!any_err) {
                og_exact_verify_upload_ops(g, ops, dummy_slots, dummy_bytes, &pre_keys, /*allow_vstage=*/false);
            }
            g.clear_verify_vstage();
            if (map_changed) {
                if (prior_on) {
                    prior_dirty_all = true;
                }
                if (llama_moe_og * dev_og = og_for_dev(g.id)) {
                    dev_og->mark_dirty();
                }
            }
        }
        pending_verify_tx.clear();
        has_pending_verify_tx.store(false, std::memory_order_release);
        detached_verify_txs.clear();
        has_detached_verify_tx.store(false, std::memory_order_release);
    }

    // B5 + Blocker #5/#6: drain submitted GPU work and host worker via og_hold BEFORE checking empty,
    // require explicit (seq_id, token) ownership (rejecting stale/unrelated tokens without disturbing other owners),
    // and apply permanent updates ONLY for n_accepted_rows >= 0 (NEVER inferring acceptance).
    bool og_exact_verify_commit(int32_t seq_id, uint64_t token, int32_t n_accepted_rows) {
        if (token == 0 || n_accepted_rows < 0) {
            return false;
        }
        if (!submitted_verify_active.load(std::memory_order_acquire) &&
                !has_pending_verify_tx.load(std::memory_order_acquire) &&
                !has_detached_verify_tx.load(std::memory_order_acquire)) {
            return false;
        }
        // Always quiesce GPU & drain host worker watermark BEFORE checking active/detached tx tables.
        const og_guard og_lock = og_hold(false);
        const bool is_active = submitted_verify_active.load(std::memory_order_relaxed) &&
                submitted_verify_seq_id == seq_id && submitted_verify_gen == token;
        if (!is_active) {
            const auto dit = detached_verify_txs.find(token);
            if (dit == detached_verify_txs.end() || dit->second.seq_id != seq_id) {
                return false; // unrelated sequence or stale generation token: leave all other owners untouched
            }
            detached_verify_tx dtx = std::move(dit->second);
            detached_verify_txs.erase(dit);
            has_detached_verify_tx.store(!detached_verify_txs.empty(), std::memory_order_release);

            if (n_accepted_rows == 0 || dtx.layers.empty()) {
                return n_accepted_rows == 0; // explicit cancel after intervening graph: ZERO credit, ZERO mutation
            }
            bool any_err = false;
            for (const auto & p : og_devs) {
                if (p && p->has_error()) { any_err = true; break; }
            }
            if (any_err) {
                return false;
            }
            uint64_t sum_acc = 0, sum_rej = 0, reconciled_slots = 0, reconciled_bytes = 0;
            size_t n_layers_tx = 0;
            std::vector<std::vector<moe_cache_lru::verify_replay_step>> group_steps(groups.size());
            for (const auto & tx : dtx.layers) {
                if (tx.ig < 0 || tx.ig >= (int32_t) groups.size() || groups[tx.ig].n_slots == 0) {
                    continue;
                }
                const int32_t pfx   = std::clamp(tx.n_skip_prefix, 0, tx.n_rows);
                const int32_t avail = tx.n_rows - pfx;
                const int32_t k_acc = std::clamp(n_accepted_rows, 0, avail);
                moe_cache_lru::verify_replay_step st;
                st.ci            = tx.ci;
                st.advance       = tx.advance;
                st.n_rows        = tx.n_rows;
                st.n_guaranteed  = tx.n_guaranteed;
                st.n_used        = tx.n_used;
                st.ids           = tx.ids_vec.empty() ? tx.ids : tx.ids_vec.data();
                st.n_skip_prefix = pfx;
                group_steps[tx.ig].push_back(st);
                sum_acc += (uint64_t) k_acc;
                sum_rej += (uint64_t) (avail - k_acc);
                n_layers_tx++;
            }
            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                if (group_steps[ig].empty()) {
                    continue;
                }
                const std::vector<int32_t> pre_keys = g.lru.key_of;
                bool map_changed = false;
                g.lru.reconcile_verify_commit_detached(
                        group_steps[ig].data(),
                        group_steps[ig].size(),
                        n_accepted_rows,
                        ops,
                        map_changed);
                if (is_suspended) {
                    if (is_partial && ig < keep_n.size()) {
                        // Blocker #7: invalidate any retained prefix slot whose ownership changed without materialization
                        llama_moe_og_invalidate_kept_prefix(keep_n[ig], pre_keys.data(), g.lru.key_of.data(), g.n_slots);
                    }
                } else {
                    og_exact_verify_upload_ops(g, ops, reconciled_slots, reconciled_bytes, nullptr, /*allow_vstage=*/false);
                }
                g.clear_verify_vstage();
                if (map_changed) {
                    if (prior_on) {
                        prior_dirty_all = true;
                    }
                    if (llama_moe_og * dev_og = og_for_dev(g.id)) {
                        dev_og->mark_dirty();
                    }
                }
                if (heat.on() || warmboot.active()) {
                    std::lock_guard<std::mutex> slk(stats_mu);
                    for (const auto & st : group_steps[ig]) {
                        const int32_t pfx   = std::clamp(st.n_skip_prefix, 0, st.n_rows);
                        const int32_t k_acc = std::clamp(n_accepted_rows, 0, st.n_rows - pfx);
                        if (k_acc > 0 && st.ids != nullptr && st.n_used > 0) {
                            if (heat.on()) {
                                heat.observe(st.ci, st.ids + (size_t) pfx * (size_t) st.n_used, (size_t) k_acc * (size_t) st.n_used);
                                heat.add_rows(st.ci, k_acc);
                            }
                            if (warmboot.active()) {
                                warmboot.observe(st.ci, st.ids + (size_t) pfx * (size_t) st.n_used, (size_t) k_acc * (size_t) st.n_used, k_acc);
                            }
                        }
                    }
                }
            }
            if (n_layers_tx > 0) {
                for (auto & p : og_devs) {
                    if (p && p->exact_verify_active()) {
                        p->record_verify_commit(1ULL,
                                sum_acc / (uint64_t) n_layers_tx,
                                sum_rej / (uint64_t) n_layers_tx,
                                reconciled_slots,
                                reconciled_bytes);
                        break;
                    }
                }
            }
            return n_layers_tx > 0;
        }

        const bool complete = verify_submission_complete();
        const uint64_t commit_gen = submitted_verify_gen;
        submitted_verify_seq_id      = -1;
        submitted_verify_gen         = 0;
        submitted_verify_skip_prefix = 0;
        submitted_verify_is_replay   = false;
        submitted_verify_active.store(false, std::memory_order_release);
        if (pending_verify_tx.empty()) {
            for (group & g : groups) {
                g.verify_pre_snap.valid = false;
                g.clear_verify_vstage();
            }
            has_pending_verify_tx.store(false, std::memory_order_release);
            return false;
        }
        bool any_err = false;
        for (const auto & p : og_devs) {
            if (p && p->has_error()) {
                any_err = true;
                break;
            }
        }
        if (!complete) {
            n_accepted_rows = 0;
        }
        if (!any_err) {
            uint64_t sum_acc          = 0;
            uint64_t sum_rej          = 0;
            uint64_t reconciled_slots = 0;
            uint64_t reconciled_bytes = 0;
            size_t   n_layers_tx      = 0;

            std::vector<std::vector<moe_cache_lru::verify_replay_step>> group_steps(groups.size());
            for (const auto & tx : pending_verify_tx) {
                if (commit_gen != 0 && tx.tx_gen != commit_gen) {
                    continue;
                }
                if (tx.ig < 0 || tx.ig >= (int32_t) groups.size()) {
                    continue;
                }
                if (groups[tx.ig].n_slots == 0) {
                    continue;
                }
                const int32_t pfx   = std::clamp(tx.n_skip_prefix, 0, tx.n_rows);
                const int32_t avail = tx.n_rows - pfx;
                const int32_t k_acc = std::clamp(n_accepted_rows, 0, avail);
                moe_cache_lru::verify_replay_step st;
                st.ci            = tx.ci;
                st.advance       = tx.advance;
                st.n_rows        = tx.n_rows;
                st.n_guaranteed  = tx.n_guaranteed;
                st.n_used        = tx.n_used;
                st.ids           = tx.ids_vec.empty() ? tx.ids : tx.ids_vec.data();
                st.n_skip_prefix = pfx;
                group_steps[tx.ig].push_back(st);
                sum_acc += (uint64_t) k_acc;
                sum_rej += (uint64_t) (avail - k_acc);
                n_layers_tx++;
            }

            std::vector<moe_cache_lru::bank_reconcile_op> ops;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                if (!g.verify_pre_snap.valid) {
                    continue;
                }
                const std::vector<int32_t> pre_keys = g.lru.key_of;
                bool map_changed = false;
                g.lru.reconcile_verify_commit(
                        g.verify_pre_snap,
                        group_steps[ig].data(),
                        group_steps[ig].size(),
                        n_accepted_rows,
                        ops,
                        map_changed);
                g.verify_pre_snap.valid = false;

                if (is_suspended) {
                    if (is_partial && ig < keep_n.size()) {
                        // Blocker #7: invalidate any retained prefix slot whose ownership changed without materialization
                        llama_moe_og_invalidate_kept_prefix(keep_n[ig], pre_keys.data(), g.lru.key_of.data(), g.n_slots);
                    }
                } else {
                    og_exact_verify_upload_ops(g, ops, reconciled_slots, reconciled_bytes, &pre_keys, /*allow_vstage=*/true);
                }
                g.clear_verify_vstage();
                if (map_changed) {
                    if (prior_on) {
                        prior_dirty_all = true;
                    }
                    if (llama_moe_og * dev_og = og_for_dev(g.id)) {
                        dev_og->mark_dirty();
                    }
                }
                if ((heat.on() || warmboot.active()) && !group_steps[ig].empty()) {
                    std::lock_guard<std::mutex> slk(stats_mu);
                    for (const auto & st : group_steps[ig]) {
                        const int32_t pfx   = std::clamp(st.n_skip_prefix, 0, st.n_rows);
                        const int32_t k_acc = std::clamp(n_accepted_rows, 0, st.n_rows - pfx);
                        if (k_acc > 0 && st.ids != nullptr && st.n_used > 0) {
                            if (heat.on()) {
                                heat.observe(st.ci, st.ids + (size_t) pfx * (size_t) st.n_used, (size_t) k_acc * (size_t) st.n_used);
                                heat.add_rows(st.ci, k_acc);
                            }
                            if (warmboot.active()) {
                                warmboot.observe(st.ci, st.ids + (size_t) pfx * (size_t) st.n_used, (size_t) k_acc * (size_t) st.n_used, k_acc);
                            }
                        }
                    }
                }
            }
            if (n_layers_tx > 0) {
                for (auto & p : og_devs) {
                    if (p && p->exact_verify_active()) {
                        p->record_verify_commit(1ULL,
                                sum_acc / (uint64_t) n_layers_tx,
                                sum_rej / (uint64_t) n_layers_tx,
                                reconciled_slots,
                                reconciled_bytes);
                        break;
                    }
                }
            }
        } else {
            for (group & g : groups) {
                g.verify_pre_snap.valid = false;
                g.clear_verify_vstage();
            }
        }
        pending_verify_tx.clear();
        has_pending_verify_tx.store(false, std::memory_order_release);
        return complete && !any_err;
    }

    // fork (ONEGRAPH): the regular paths change the maps or the banks only with the worker(s) idle and their uploads done
    struct og_guard {
        std::vector<std::unique_lock<std::mutex>> locks;
    };

    og_guard og_hold(bool changes) {
        og_guard guard;
        for (size_t id = 0; id < og_devs.size(); ++id) {
            llama_moe_og * dev_og = og_devs[id].get();
            if (!dev_og || dev_og->active_mode() != 1) {
                continue;
            }
            dev_og->quiesce();
            if (changes) {
                dev_og->pf_pause();
                og_pf_paused = true;
                dev_og->mark_dirty();
            }
            guard.locks.emplace_back(dev_og->mu);
        }
        return guard;
    }

    std::unique_lock<std::mutex> og_hold_dev(int32_t id, bool changes) {
        llama_moe_og * dev_og = og_for_dev(id);
        if (!dev_og || dev_og->active_mode() != 1) {
            return {};
        }
        dev_og->quiesce();
        if (changes) {
            dev_og->pf_pause();
            og_pf_paused = true;
            dev_og->mark_dirty();
        }
        return std::unique_lock<std::mutex>(dev_og->mu);
    }

    ggml_backend_t backend(int32_t il) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return devices[groups[layers[il].ig].id].backend;
    }

    int32_t layer_for_experts(const ggml_tensor * w, int32_t model_il) const {
        if (w == nullptr) {
            return -1;
        }
        const auto it = bindings.find(w);
        return llama_moe_cache_resolve_layer(it == bindings.end() ? -1 : it->second.il, model_il, n_model_layers);
    }

    // fork (INKMISS): staging and admission state of a group's LRU (after every lru.init)
    void init_stage(group & g) {
        if (!stage_on) {
            return;
        }
        g.lru.n_stage      = n_stage;
        g.lru.stage_base   = g.n_slots + n_zero;
        g.lru.admit_margin = pair_margin;
        g.lru.admit_budget = round_swaps;
        g.lru.declined_budget = false;
        g.lru.declined.clear();
        if (nowait_on) {
            g.lru.busy.assign(g.n_slots, 0);
            g.lru.busy_gen = 0;
        }
    }

    // fork (INKMISS, S2-NOWAIT): the background batch in flight is done (host wait; it was queued a window ago)
    void nowait_drain() {
        if (!nw_pending) {
            return;
        }
        ggml_backend_event_synchronize(nw_event);
        nw_pending = false;
        for (group & g : groups) {
            g.nw_busy = 0;
            if (!g.lru.busy.empty() && ++g.lru.busy_gen == 0) {
                std::fill(g.lru.busy.begin(), g.lru.busy.end(), 0);
                g.lru.busy_gen = 1;
            }
        }
    }

    bool nowait_init() {
        if (nw_backend) {
            return true;
        }
        int32_t n_dev = 0;
        ggml_backend_dev_t dev = nullptr;
        for (const device & d : devices) {
            if (d.ctx) {
                n_dev++;
                dev = ggml_backend_get_device(d.backend);
            }
        }
        if (n_dev != 1) {
            dev = nullptr;
        }
        ggml_backend_dev_props props;
        if (dev) {
            ggml_backend_dev_get_props(dev, &props);
        }
        if (!dev || !props.caps.events || !props.caps.async) {
            LLAMA_LOG_WARN("%s: [MCROUND] NOWAIT needs one device with events and async copies: off\n", __func__);
            nowait_on = false;
            return false;
        }
        nw_backend = ggml_backend_dev_init(dev, nullptr);
        nw_event   = nw_backend ? ggml_backend_event_new(dev) : nullptr;
        if (!nw_event) {
            LLAMA_LOG_WARN("%s: [MCROUND] NOWAIT: no copy stream or event: off\n", __func__);
            if (nw_backend) {
                ggml_backend_free(nw_backend);
                nw_backend = nullptr;
            }
            nowait_on = false;
            return false;
        }
        return true;
    }

    // fork (INKMISS, R3 + S2-NOWAIT): a new window: reset each group's budget (boosted after a window that ran out) and
    // promote in the background what the last window had to stage for lack of budget. Called right after copy() has
    // synchronized the compute stream, so no queued kernel still reads a victim slot.
    void stage_window(int64_t n_tokens) {
        nowait_drain();
        bool any_swap = false;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            moe_cache_lru & lru = g.lru;
            const bool backlog = lru.declined_budget;
            lru.admit_budget    = backlog ? round_swaps*round_boost : round_swaps;
            lru.declined_budget = false;
            if (n_tokens > 8 || !nowait_on || g.n_slots == 0 || lru.declined.empty() || is_suspended || !nowait_init()) {
                lru.declined.clear();
                continue;
            }
            const int32_t max_busy = std::max<int32_t>(0, g.n_slots - (int32_t) std::min<int64_t>(n_tokens*n_expert_used, lru.n_expert));
            const int32_t swap_cap = std::min(round_swaps, max_busy);
            if (swap_cap <= 0) {
                lru.declined.clear();
                continue;
            }
            auto crf_now = [&](int32_t key) { return lru.decayed_crf(lru.key_layer(key), key); };
            std::vector<std::pair<float, int32_t>> rank;
            std::sort(lru.declined.begin(), lru.declined.end());
            lru.declined.erase(std::unique(lru.declined.begin(), lru.declined.end()), lru.declined.end());
            for (int32_t key : lru.declined) {
                if (lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] >= lru.n_slots) {
                    rank.push_back({ crf_now(key), key });
                }
            }
            lru.declined.clear();
            std::sort(rank.begin(), rank.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            if (++lru.seen_gen == 0) { // nothing is selected now
                std::fill(lru.seen.begin(), lru.seen.end(), 0);
                lru.seen_gen = 1;
            }
            if (++lru.busy_gen == 0) {
                std::fill(lru.busy.begin(), lru.busy.end(), 0);
                lru.busy_gen = 1;
            }
            int32_t n_swap = 0;
            for (size_t i = 0; i < rank.size() && n_swap < swap_cap; ++i) {
                const int32_t key = rank[i].second;
                const int32_t s   = lru.victim(lru.key_layer(key));
                const int32_t old = lru.key_of[s];
                if (old >= 0 && crf_now(old) + pair_margin >= rank[i].first) {
                    break; // the coldest slot is as hot: so is every later candidate's victim
                }
                if (old >= 0) {
                    lru.slot_map[lru.key_layer(old)][lru.key_expert(old)] = lru.empty;
                } else {
                    lru.n_filled++;
                }
                const int32_t il = lru.key_layer(key);
                const int32_t e  = lru.key_expert(key);
                lru.key_of[s]       = key;
                lru.slot_map[il][e] = s;
                lru.move(s, lru.class_of(key));
                lru.busy[s] = lru.busy_gen;
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    ggml_backend_tensor_set_async(nw_backend, bank, (const uint8_t *) w->data + e*w->nb[2], s*bank->nb[2], bank->nb[2]);
                    stats_small.bytes += bank->nb[2];
                }
                n_swap++;
                prior_dirty_all = true; // [CACHE-PRIOR] out-of-band admission: re-derive the bonuses before the next compute
            }
            g.nw_busy = n_swap;
            if (n_swap > 0) {
                any_swap = true;
                nw_n_swaps += n_swap;
            }
        }
        if (any_swap) {
            ggml_backend_event_record(nw_event, nw_backend);
            nw_pending = true;
            nw_n_batches++;
        }
    }

    // fork (INKMISS, S2-SWAP-POLICY seeding): profile = "MCS1", u32 n_layer, u32 n_records, then (i32 layer, i32 expert,
    // f32 decayed use count) per record
    void seed_write(const std::string & path) const {
        if (ep2) {
            LLAMA_LOG_WARN("%s: [EP2] LLAMA_MOE_CACHE_SEED_SAVE skipped under EP2\n", __func__);
            return;
        }
        FILE * f = fopen(path.c_str(), "wb");
        if (!f) {
            LLAMA_LOG_WARN("%s: [MCSEED] cannot write %s\n", __func__, path.c_str());
            return;
        }
        struct rec { int32_t il, e; float v; };
        std::vector<rec> recs;
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            for (int32_t il : g.layers) {
                if (canon[il] != il) {
                    continue;
                }
                const int32_t lim = g.lru.exp_limit(il);
                for (int32_t e = 0; e < lim; ++e) {
                    const int32_t key = g.lru.make_key(il, e);
                    if (g.lru.last_use[key] >= 0) {
                        const float v = g.lru.decayed_crf(il, key);
                        if (v > 0.0f) {
                            recs.push_back({ il, e, v });
                        }
                    }
                }
            }
        }
        const uint32_t hdr[2] = { (uint32_t) layers.size(), (uint32_t) recs.size() };
        fwrite("MCS1", 1, 4, f);
        fwrite(hdr, sizeof(uint32_t), 2, f);
        for (const rec & r : recs) {
            fwrite(&r.il, sizeof(int32_t), 1, f);
            fwrite(&r.e,  sizeof(int32_t), 1, f);
            fwrite(&r.v,  sizeof(float),   1, f);
        }
        fclose(f);
        LLAMA_LOG_INFO("%s: [MCSEED] %zu expert use counts written to %s\n", __func__, recs.size(), path.c_str());
    }

    bool warm_conflict = false; // MCS1 seed and MCH1 heat both requested

    // PFPRIOR: a persistent expert prior. The MCS1 seed and the HEAT warm start only fill the empty cache at boot and set
    // CRF values that decay with a 128-token half-life: a long prompt (100K tokens of prefill) evicts and decays them before
    // the first decode token, so they cannot move the decode hit rate. This prior instead gives the calibration-hottest
    // experts of each cache group a class floor (LLAMA_MOE_CACHE_PRIOR_CLASS, default the top class) for the whole run.
    //   LLAMA_MOE_CACHE_PRIOR=<file>        text lines "<model layer> <router expert id> <count>" ('#' = comment), router id
    //                                       space (0..n_expert-1 of the model), e.g. calibration routing counts
    //   LLAMA_MOE_CACHE_PRIOR_KEEP=<f>      share of each group's slots that may carry the floor (default 0.25, 0..1)
    //   LLAMA_MOE_CACHE_PRIOR_CLASS=<c>     the floor class (1..7, default 7)
    // Split hot/cold layers map router ids through the layer's bucket maps to (cache row, bank-local id). Only the cache
    // residency changes (which experts stay in VRAM); every expert is computed from its own bytes, so outputs are unchanged.
    void prior_load(const llama_model & model, const char * path) {
        if (ep2 || tsplit) {
            LLAMA_LOG_WARN("%s: [PFPRIOR] LLAMA_MOE_CACHE_PRIOR skipped under tensor split\n", __func__);
            return;
        }
        // Residency controls which experts run on the CPU (different rounding) or get dropped on SSD misses.
        if (cpu_tier_on || ssd_skip_budget > 0.0f) {
            LLAMA_LOG_WARN("%s: [PFPRIOR] cache prior off with CPU miss computation or SSD skipping\n", __func__);
            return;
        }
        std::ifstream f(path);
        if (!f) {
            LLAMA_LOG_WARN("%s: [PFPRIOR] cannot read the prior %s: off\n", __func__, path);
            return;
        }
        double keep = 0.25;
        if (const char * k = getenv("LLAMA_MOE_CACHE_PRIOR_KEEP"); k && k[0]) {
            char * end = nullptr;
            const double v = strtod(k, &end);
            if (end && *end == 0 && std::isfinite(v) && v >= 0.0 && v <= 1.0) {
                keep = v;
            } else {
                LLAMA_LOG_WARN("%s: [PFPRIOR] bad LLAMA_MOE_CACHE_PRIOR_KEEP '%s' (want 0..1): using %.2f\n", __func__, k, keep);
            }
        }
        int floor_cls = moe_cache_lru::n_class - 1;
        if (const char * c = getenv("LLAMA_MOE_CACHE_PRIOR_CLASS"); c && c[0]) {
            char * end = nullptr;
            const long v = strtol(c, &end, 10);
            if (end && *end == 0 && v >= 1 && v <= moe_cache_lru::n_class - 1) {
                floor_cls = (int) v;
            } else {
                LLAMA_LOG_WARN("%s: [PFPRIOR] bad LLAMA_MOE_CACHE_PRIOR_CLASS '%s' (want 1..%d): using %d\n", __func__, c,
                        moe_cache_lru::n_class - 1, floor_cls);
            }
        }
        double soft_mult = 1.0;
        if (const char * sm = getenv("LLAMA_MOE_CACHE_PRIOR_SOFT_MULT"); sm && sm[0]) {
            char * end = nullptr;
            errno = 0;
            const double v = strtod(sm, &end);
            if (errno == 0 && end && *end == 0 && std::isfinite(v) && v >= 1.0 && v <= 1024.0) {
                soft_mult = v;
            } else {
                LLAMA_LOG_WARN("%s: [PFPRIOR] bad LLAMA_MOE_CACHE_PRIOR_SOFT_MULT '%s' (want 1..1024): using 1.0\n", __func__, sm);
            }
        }
        const int32_t n_route = (int32_t) model.hparams.n_expert;
        // bucket maps of split layers, read once: router id -> local id (or -1) for each bucket
        std::vector<std::vector<int32_t>> bmap[LLAMA_MOE_MAX_BUCKETS];
        for (int b = 0; b < LLAMA_MOE_MAX_BUCKETS; ++b) bmap[b].resize(n_model_layers);
        for (size_t il = 0; il < n_model_layers; ++il) {
            const llama_layer & ml = model.layers[il];
            if (!ml.has_moe_bucket_split()) {
                continue;
            }
            for (int b = 0; b < ml.bucket_count(); ++b) {
                bmap[b][il] = bucket_ids(ml, b, n_route);
            }
        }
        std::vector<std::unordered_map<int32_t, double>> cand(groups.size());
        size_t n_lines = 0, n_used = 0, n_bad = 0, n_skip = 0;
        std::string line;
        while (std::getline(f, line)) {
            n_lines++;
            int32_t il, e;
            double c;
            if (!llama_moe_cache_parse_prior(line, il, e, c) || (size_t) il >= n_model_layers || e >= n_route) {
                n_bad++;
                continue;
            }
            if (!(c > 0.0)) {
                continue;
            }
            int32_t cil = il;
            int32_t loc = e;
            if (model.layers[il].has_moe_bucket_split()) {
                const int n_b = model.layers[il].bucket_count();
                bool found = false;
                for (int b = n_b - 1; b >= 0; --b) {
                    if (!bmap[b][il].empty() && bmap[b][il][e] >= 0) {
                        cil += b * (int32_t) n_model_layers;
                        loc = bmap[b][il][e];
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    n_skip++;
                    continue;
                }
            }
            if (cil < 0 || cil >= (int32_t) layers.size() || layers[cil].ig < 0) {
                n_skip++;
                continue;
            }
            group & g = groups[layers[cil].ig];
            if (g.n_slots <= 0 || loc < 0 || loc >= layers[cil].n_expert) {
                n_skip++;
                continue;
            }
            // Resolve the visit's router id before accumulating counts on its shared physical key.
            double & total = cand[layers[cil].ig][g.lru.make_key(canon[cil], loc)];
            total += c;
            if (!std::isfinite(total)) {
                n_bad++;
            }
            n_used++;
        }
        if (f.bad() || !f.eof() || n_bad > 0 || n_used == 0) {
            LLAMA_LOG_WARN("%s: [PFPRIOR] %s: %zu bad lines, %zu usable of %zu: prior off\n", __func__, path, n_bad, n_used, n_lines);
            return;
        }
        size_t n_floor = 0, n_groups = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            auto & v = cand[ig];
            if (g.n_slots <= 0 || v.empty()) {
                continue;
            }
            std::vector<std::pair<double, int32_t>> u;
            u.reserve(v.size());
            for (const auto & p : v) {
                u.emplace_back(p.second, p.first);
            }
            std::sort(u.begin(), u.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            if (keep == 0.0) {
                continue;
            }
            auto & lru = g.lru;
            lru.prior_rank.assign(lru.crf.size(), 0);
            lru.prior_class = floor_cls;
            lru.prior_soft_mult = (float) soft_mult;
            lru.prior_keep = keep;
            lru.prior_limit = (int32_t) (keep * g.n_slots);
            for (size_t k = 0; k < u.size(); ++k) {
                lru.prior_rank[u[k].second] = (int32_t) k + 1;
            }
            // Only move seeded keys whose class changed, preserving the others' recency.
            for (int32_t s = 0; s < lru.n_slots; ++s) {
                const int32_t key = lru.key_of[s];
                if (key >= 0 && lru.list_of[s] >= 0 && lru.class_of(key) != lru.list_of[s]) {
                    lru.move(s, lru.class_of(key));
                    if (lru.arc_enabled && (size_t) s < lru.arc_is_scan_slot.size()) {
                        lru.arc_is_scan_slot[s] = 0;
                    }
                }
            }
            if (lru.prior_limit == 0) {
                continue;
            }
            n_floor += std::min(u.size(), (size_t) lru.prior_limit);
            n_groups++;
        }
        if (n_floor == 0) {
            LLAMA_LOG_WARN("%s: [PFPRIOR] cache prior has no protected keys at this cache size (keep %.2f)\n", __func__, keep);
            return;
        }
        if (soft_mult > 1.0) {
            LLAMA_LOG_WARN("%s: [PFPRIOR] cache prior ENGAGED from %s: %zu experts in %zu groups get soft decay %.2fx (keep %.2f of each "
                    "group's slots; %zu lines, %zu mapped, %zu not cached)\n", __func__, path, n_floor, n_groups, soft_mult, keep, n_lines,
                    n_used, n_skip);
        } else {
            LLAMA_LOG_WARN("%s: [PFPRIOR] cache prior ENGAGED from %s: %zu experts in %zu groups get class floor %d (keep %.2f of each "
                    "group's slots; %zu lines, %zu mapped, %zu not cached)\n", __func__, path, n_floor, n_groups, floor_cls, keep, n_lines,
                    n_used, n_skip);
        }
    }

    // the slot map and the slot owners agree both ways, for every group: slot s holds key k <=> slot_map[layer(k)][expert(k)] == s.
    // Returns the number of broken entries (0 = consistent); slot_invariant_check aborts on any (a broken map would make a demand
    // for one expert read another expert's bytes, silently). Not checked here: list membership / links, bank bytes, the device snapshot.
    size_t slot_invariant_bad(const group & g) const {
        const moe_cache_lru & lru = g.lru;
        size_t bad = 0;
        if ((int32_t) lru.key_of.size() != lru.n_slots || lru.n_slots != g.n_slots || lru.empty != g.n_slots) { bad++; } // exact owner-vector length, slot count, empty sentinel
        const int32_t n_s = std::min<int32_t>((int32_t) lru.key_of.size(), lru.n_slots);
        int32_t n_owned = 0;
        for (int32_t s = 0; s < n_s; ++s) {
            const int32_t key = lru.key_of[s];
            if (key < -1) { bad++; continue; } // -1 is the only empty owner
            if (key < 0) {
                continue;
            }
            n_owned++;
            const int32_t il = lru.key_layer(key);
            if (il >= (int32_t) lru.slot_map.size() || lru.slot_map[il] == nullptr || lru.slot_map[il][lru.key_expert(key)] != s) {
                bad++;
            }
        }
        if (n_owned != lru.n_filled) { bad++; } // the filled count is the owner count
        for (int32_t il : g.layers) {
            if (canon[il] != il) {
                continue;
            }
            if (il >= (int32_t) lru.slot_map.size() || lru.slot_map[il] == nullptr) { bad++; continue; } // the canonical map must exist
            const int32_t lim = lru.exp_limit(il);
            for (int32_t e = 0; e < lim; ++e) {
                const int32_t s = lru.slot_map[il][e];
                if (s == lru.empty) { continue; } // the only valid "not cached" value
                // a cached expert is in [0, n_slots) and owns the slot; anything else (-1 is the GPU's masked-route value) is corrupt
                if (s < 0 || s >= n_s || lru.key_of[s] != lru.make_key(il, e)) {
                    bad++;
                }
            }
        }
        return bad;
    }
    void slot_invariant_check(const char * where) const {
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            const size_t bad = slot_invariant_bad(g);
            if (bad != 0) {
                LLAMA_LOG_ERROR("%s: [MCINV] %s: %zu broken slot-map entries (a slot's owner and the map disagree)\n", __func__, where, bad);
                GGML_ABORT("MoE cache slot map is inconsistent");
            }
        }
    }

    void seed_load(const char * path) {
        prior_dirty_all = true; // [CACHE-PRIOR]
        if (ep2) {
            LLAMA_LOG_WARN("%s: [EP2] LLAMA_MOE_CACHE_SEED skipped under EP2\n", __func__);
            return;
        }
        FILE * f = fopen(path, "rb");
        if (!f) {
            LLAMA_LOG_WARN("%s: [MCSEED] no profile at %s, the cache starts empty\n", __func__, path);
            return;
        }
        char magic[4] = {};
        uint32_t hdr[2] = {};
        bool ok = fread(magic, 1, 4, f) == 4 && memcmp(magic, "MCS1", 4) == 0 && fread(hdr, sizeof(uint32_t), 2, f) == 2 &&
                hdr[0] == (uint32_t) layers.size();
        size_t n_seeded = 0;
        for (uint32_t i = 0; ok && i < hdr[1]; ++i) {
            int32_t il = -1, e = -1;
            float v = 0.0f;
            ok = fread(&il, sizeof(il), 1, f) == 1 && fread(&e, sizeof(e), 1, f) == 1 && fread(&v, sizeof(v), 1, f) == 1;
            if (!ok || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0 || canon[il] != il || !std::isfinite(v) || !(v > 0.0f)) {
                continue;
            }
            group & g = groups[layers[il].ig];
            if (g.n_slots == 0 || e < 0 || e >= layers[il].n_expert) {
                continue;
            }
            const int32_t key = g.lru.make_key(il, e);
            g.lru.crf[key]      = v;
            g.lru.last_use[key] = 0;
        }
        fclose(f);
        if (!ok) {
            LLAMA_LOG_WARN("%s: [MCSEED] %s is not a profile of this model, ignored\n", __func__, path);
            for (group & g : groups) {
                std::fill(g.lru.crf.begin(), g.lru.crf.end(), 0.0f);
                std::fill(g.lru.last_use.begin(), g.lru.last_use.end(), -1);
            }
            return;
        }
        // the hottest keys of each group fill its slots, in key order (consecutive experts in consecutive slots)
        for (group & g : groups) {
            moe_cache_lru & lru = g.lru;
            if (g.n_slots == 0 || lru.n_filled > 0) {
                continue;
            }
            std::vector<std::pair<float, int32_t>> rank;
            for (int32_t il : g.layers) {
                const int32_t lim = lru.exp_limit(il);
                for (int32_t e = 0; canon[il] == il && e < lim; ++e) {
                    const int32_t key = lru.make_key(il, e);
                    if (lru.last_use[key] == 0) {
                        rank.push_back({ lru.crf[key], key });
                    }
                }
            }
            std::sort(rank.begin(), rank.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            rank.resize(std::min(rank.size(), (size_t) g.n_slots));
            std::sort(rank.begin(), rank.end(), [](const auto & a, const auto & b) { return a.second < b.second; });
            for (size_t k = 0; k < rank.size(); ++k) {
                const int32_t key = rank[k].second;
                const int32_t s   = (int32_t) k;
                lru.crf[key]  = std::max(1.0f, lru.crf[key]); // a cached key has class >= 0
                lru.key_of[s] = key;
                lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = s;
                lru.move(s, lru.class_of(key));
                lru.n_filled++;
                const layer & l = layers[lru.key_layer(key)];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    if (ram_tier != nullptr) {
                        ram_tier_upload_expert(devices[g.id].backend, bank, w, lru.key_expert(key), s, false);
                    } else {
                        ggml_backend_tensor_set(bank, (const uint8_t *) w->data + lru.key_expert(key)*w->nb[2], s*bank->nb[2], bank->nb[2]);
                    }
                }
            }
            n_seeded += rank.size();
        }
        LLAMA_LOG_WARN("%s: [MCSEED] %zu experts seeded from %s (LLAMA_MOE_CACHE_SEED)\n", __func__, n_seeded, path);
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        // MCT2 = MCT1 plus one expert count per listed layer, written only when a group mixes counts
        bool mixed = false;
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                mixed = mixed || layers[il].n_expert != g.max_n_expert;
            }
        }
        fwrite(mixed ? "MCT2" : "MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.max_n_expert);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            for (int32_t il : g.layers) {
                if (mixed) {
                    u32(layers[il].n_expert);
                }
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(t->nb[2]);
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    // fork (EXPTRACE-REPLAY) score record: i32 layer, rows, scores per row (0 = none), then rows*scores f32. sel = the lookup's
    // ids (copy()); the scores are the input of the argsort/top-k the ids come from, read only when the graph marked it an
    // output (llm_graph_context::build_moe_ffn does with the score trace on), so its memory still holds this compute's values.
    void write_trace_scores(int32_t il, const ggml_tensor * sel, int64_t n_tok) {
        const ggml_tensor * src = nullptr;
        if (sel != nullptr && n_tok >= 1 && n_tok <= 8) {
            const ggml_tensor * t = sel->src[0];
            for (int hop = 0; t != nullptr && hop < 8; ++hop) {
                if (t->op == GGML_OP_ARGSORT || t->op == GGML_OP_TOP_K) {
                    src = t->src[0];
                    break;
                }
                if (t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_CONT && t->op != GGML_OP_CPY) {
                    break;
                }
                t = t->src[0];
            }
            if (src != nullptr && (src->type != GGML_TYPE_F32 || src->ne[1] != n_tok || src->ne[2] != 1 || src->ne[3] != 1 ||
                    !ggml_is_contiguous(src) || !(src->flags & GGML_TENSOR_FLAG_OUTPUT) || src->buffer == nullptr || src->data == nullptr)) {
                src = nullptr;
            }
            trace_scores_miss += src == nullptr ? 1 : 0;
        }
        const int32_t n_sc = src != nullptr ? (int32_t) src->ne[0] : 0;
        const int32_t rec[3] = { il, (int32_t) n_tok, n_sc };
        fwrite(rec, sizeof(int32_t), 3, trace_scores);
        if (src != nullptr) {
            trace_scores_buf.resize((size_t) n_sc * (size_t) n_tok);
            ggml_backend_tensor_get(src, trace_scores_buf.data(), 0, trace_scores_buf.size() * sizeof(float));
            fwrite(trace_scores_buf.data(), sizeof(float), trace_scores_buf.size(), trace_scores);
            trace_scores_n++;
        }
    }

    ~impl() {
        // Stop every ONEGRAPH worker before tearing down shared pins, staging buffers, banks, or logging final stats.
        if (og_cs_pool) {
            for (auto & p : og_devs) {
                if (p) { p->quiesce(); }
            }
            og_cs_pool->drain();
            const ggml_moe_og_cs_ring * csr = nullptr;
            for (const auto & p : og_devs) {
                if (p && p->cpu_split_ring()) { csr = p->cpu_split_ring(); break; }
            }
            og_cs_pool->log_summary(csr);
        }
        og_devs.clear();
        og_cs_pool.reset();
        og_shared_pins_clear();
        og_ram_stage_clear();
        if (belady_in_ram_tier) {
            ram_tier->set_belady_table(nullptr);
        }
        if (prefetch) {
            prefetch->wait();
            LLAMA_LOG_WARN("llama_moe_cache: [NEXTPF] %zu experts uploaded ahead in %zu rounds (%.2f MiB), %zu of them used (%.1f%%)\n",
                    prefetch->n_prefetched, prefetch->n_rounds, prefetch->n_bytes/1024.0/1024.0, prefetch->n_used,
                    prefetch->n_prefetched ? 100.0*prefetch->n_used/prefetch->n_prefetched : 0.0);
            prefetch.reset();
        }
        if (!seed_save.empty()) {
            seed_write(seed_save);
        }
        if (nw_backend) {
            nowait_drain();
            ggml_backend_synchronize(nw_backend);
            ggml_backend_event_free(nw_event);
            ggml_backend_free(nw_backend);
        }
        for (device & d : devices) {
            for (int s = 0; s < 2; ++s) {
                if (d.prior_stage_pending[s] && d.prior_stage_ev[s] != nullptr) {
                    ggml_backend_event_synchronize(d.prior_stage_ev[s]);
                    d.prior_stage_pending[s] = false;
                }
                if (d.prior_stage_ev[s] != nullptr) {
                    ggml_backend_event_free(d.prior_stage_ev[s]);
                    d.prior_stage_ev[s] = nullptr;
                }
                if (d.prior_stage_buf[s] != nullptr) {
                    ggml_backend_buffer_free(d.prior_stage_buf[s]);
                    d.prior_stage_buf[s] = nullptr;
                }
            }
        }
        if (arc_on) {
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const moe_cache_lru & lru = groups[ig].lru;
                if (groups[ig].n_slots <= 0 || !lru.arc_enabled) {
                    continue;
                }
                LLAMA_LOG_WARN("llama_moe_cache: [MOE-ARC] group %zu: target=%d T1=%d T2=%d B1=%d B2=%d "
                        "b1_hits=%llu b2_hits=%llu scan_batches=%llu scan_hits=%llu scan_misses=%llu floor_saves=%llu\n",
                        ig, lru.arc_target, lru.arc_t1_len, lru.arc_t2_len, lru.arc_b1_len, lru.arc_b2_len,
                        (unsigned long long) lru.arc_b1_hits, (unsigned long long) lru.arc_b2_hits,
                        (unsigned long long) lru.arc_scan_batches, (unsigned long long) lru.arc_scan_hits,
                        (unsigned long long) lru.arc_scan_misses, (unsigned long long) lru.arc_floor_saves);
            }
        }
        if (belady_cfg.enabled) {
            uint64_t hint_updates = 0;
            uint64_t evicts = 0;
            for (const group & g : groups) {
                hint_updates += g.belady.hint_updates;
                evicts += g.lru.belady_evicts + g.ep2_lru[0].belady_evicts + g.ep2_lru[1].belady_evicts;
            }
            LLAMA_LOG_INFO("llama_moe_cache: [BELADY] horizon=%u hint_updates=%llu belady_evicts=%llu\n",
                    (unsigned) belady_cfg.horizon, (unsigned long long) hint_updates, (unsigned long long) evicts);
        }
        log_stats();
        split.log_summary();
        if (heat.on()) {
            std::lock_guard<std::mutex> slk(stats_mu);
            heat.save();
        }
        if (warmboot.active()) {
            llama_moe_warmboot_snapshot wb_snap;
            {
                std::lock_guard<std::mutex> slk(stats_mu);
                wb_snap = warmboot.snapshot_session();
            }
            warmboot.save_snapshot(wb_snap);
        }
        if (trace != nullptr) {
            fclose(trace);
        }
        if (trace_scores != nullptr) {
            LLAMA_LOG_WARN("llama_moe_cache: [EXPTRACE] %zu score records written, %zu lookups of <= 8 rows without reachable scores\n",
                    trace_scores_n, trace_scores_miss);
            fclose(trace_scores);
        }
    }

    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (is_suspended || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
        // With tail slots armed, cap at current live slots (n_live); kvtail_drop() signals graph/plan reset whenever n_live
        // drops below max_batch * n_expert_used so cached graphs never assume a larger live capacity.
        const int32_t n_cap = kvtail.armed() ? kvtail.groups[l.ig].n_live : groups[l.ig].n_slots;
        const int64_t ep_lim = ep2 ? (l.slot_map->ne[1] + 1) / 2 : l.slot_map->ne[1];
        if (n_tokens == 0) {
            return nullptr;
        }
        if (n_tokens > max_batch) {
            return !cpu_part && pp_direct_layer_ready(il, n_tokens, n_expert_used) ? l.slot_map : nullptr;
        }
        if (std::min(n_tokens*n_expert_used, ep_lim) > n_cap) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        if (fewrow_r > 0 && cpu_share == 0.0f) {
            // few-row tier only: no CPU part below the prompt-chunk size, and with op offload off the scheduler keeps
            // the CPU part on the CPU whatever the batch size
            if (n_tokens < fewrow_min || fewrow_use == 0) { // fewrow_use 0: LLAMA_MOE_CACHE_FEWROW_CPU=auto picked no rows
                return nullptr;
            }
            if (!fewrow_op_offload) {
                return layers[il].cpu_map;
            }
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w) const {
        if (is_suspended) {
            return nullptr;
        }
        const auto it = bindings.find(w);
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    // down banks of gate-less experts that the CUDA backend may hold channel-major for the exact-zero sparse
    // ReLU^2 down (moe-sparse-down-bank.cu). Every writer of such a bank must convert what it writes: the buffer
    // interface and the ONEGRAPH / exact-PF copy kernels do; the raw host-thread prefetch copies, the VMM banks
    // (PLOAN, elastic, tail lending) and the split / expert-parallel banks do not, so those keep row-major banks.
    std::vector<uint8_t> sd_group_on;

    void sd_manage() {
        sd_group_on.assign(groups.size(), 0);
        if (is_suspended || is_partial || tsplit || ep2 || kvtail_ok || ploan_on || buft_elastic != nullptr || og_pf_k > 0 || og_idle_pf_on) {
            return;
        }
        using manage_fn = bool (*)(const ggml_tensor *, bool);
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots == 0 || g.banks.size() != 2 || g.ref.size() != 2 || devices[g.id].elastic ||
                    strstr(g.ref[0]->name, "ffn_up_exps") == nullptr || strstr(g.ref[1]->name, "ffn_down_exps") == nullptr) {
                continue;
            }
            ggml_backend_dev_t dev = devices[g.id].backend ? ggml_backend_get_device(devices[g.id].backend) : nullptr;
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            auto manage = reg ? (manage_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_moe_sparse_down_manage") : nullptr;
            sd_group_on[ig] = manage != nullptr && g.banks[1]->buffer != nullptr && manage(g.banks[1], true) ? 1 : 0;
        }
    }

    bool bank_is_sparse_down(const ggml_tensor * w) const {
        if (is_suspended || is_partial) {
            return false;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end() || it->second.ip != 1 || it->second.il < 0 || (size_t) it->second.il >= layers.size()) {
            return false;
        }
        const int32_t ig = layers[it->second.il].ig;
        return ig >= 0 && (size_t) ig < sd_group_on.size() && sd_group_on[ig] != 0;
    }

    bool owns(const ggml_tensor * w) const {
        return bindings.find(w) != bindings.end();
    }

    // fork (GS12 cached-gap row): the run copy_experts would copy, without copying (no stats)
    int64_t peek_experts(ggml_backend_t backend, const ggml_tensor * w, int64_t e, int64_t last) {
        if (is_suspended) {
            return 0;
        }
        nowait_drain();
        if (prefetch) {
            prefetch->wait();
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        std::unique_lock<std::mutex> og_lock;
        if (llama_moe_og * dev_og = og_for_dev(g.id)) {
            og_lock = std::unique_lock<std::mutex>(dev_og->mu);
        }
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }
        return n;
    }

    bool snapshot_vram_experts(const ggml_tensor * w_up, const ggml_tensor * w_down, llama_moe_cache_vram_view & out) const {
        out = {};
        if (is_suspended || is_partial || tsplit || !w_up || !w_down) {
            return false;
        }
        const auto it_up = bindings.find(w_up);
        const auto it_dn = bindings.find(w_down);
        if (it_up == bindings.end() || it_dn == bindings.end()) {
            return false;
        }
        const binding & b_up = it_up->second;
        const binding & b_dn = it_dn->second;
        if (b_up.il != b_dn.il || b_up.il < 0 || (size_t) b_up.il >= layers.size()) {
            return false;
        }
        const int32_t ig = layers[(size_t) b_up.il].ig;
        if (ig < 0 || (size_t) ig >= groups.size()) {
            return false;
        }
        const group & g = groups[(size_t) ig];
        if (g.n_slots <= 0 || b_up.ip < 0 || b_dn.ip < 0 ||
                (size_t) b_up.ip >= g.banks.size() || (size_t) b_dn.ip >= g.banks.size()) {
            return false;
        }
        std::unique_lock<std::mutex> og_lock;
        if (llama_moe_og * dev_og = og_for_dev(g.id)) {
            og_lock = std::unique_lock<std::mutex>(dev_og->mu);
        }
        const int32_t * slots = g.lru.slot_map[(size_t) b_up.il];
        const int32_t layer_ne = layers[(size_t) b_up.il].n_expert;
        if (!slots || layer_ne <= 0) {
            return false;
        }
        out.bank_up   = g.banks[(size_t) b_up.ip];
        out.bank_down = g.banks[(size_t) b_dn.ip];
        out.n_slots   = g.n_slots;
        out.n_expert  = layer_ne;
        out.slot_of_expert.resize((size_t) layer_ne);
        for (int32_t e = 0; e < layer_ne; ++e) {
            const int32_t s = slots[e];
            out.slot_of_expert[(size_t) e] = (s >= 0 && s < g.n_slots) ? s : -1;
        }
        return true;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        if (is_suspended || tsplit) { // [INKTSPLIT] dst is replicated, the banks are split: the caller uploads from the host
            return 0;
        }
        nowait_drain(); // fork (INKMISS): a large batch reads the banks without the lookup's event wait
        if (prefetch) {
            prefetch->wait(); // the banks it reads may be in flight
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        std::unique_lock<std::mutex> og_lock;
        if (llama_moe_og * dev_og = og_for_dev(g.id)) {
            og_lock = std::unique_lock<std::mutex>(dev_og->mu); // fork (ONEGRAPH): reads the slot maps the worker writes
        }

        // large batches only read the cache, so the experts used in generation stay in it
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    void fill_experts_from_dst(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t first, int64_t last) {
        if (!pp_fill_enabled() || is_suspended || is_partial || tsplit || ep2 || cpu_tier_on ||
                stage_on || round_on || nowait_on || det_on || ram_tier != nullptr || nvme != nullptr ||
                kvtail.armed() || dst == nullptr || dst->data == nullptr || dst->buffer == nullptr ||
                ggml_backend_buffer_is_host(dst->buffer) || first < 0 || last < first) {
            return;
        }
        if (prefetch) {
            prefetch->wait();
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return;
        }
        const binding & b = it->second;
        if (b.il < 0 || (size_t) b.il >= layers.size() || canon[b.il] != b.il) {
            return;
        }
        layer & l = layers[b.il];
        if (l.ig < 0 || l.experts.empty() || l.experts.size() > 8 || b.ip < 0 || (size_t) b.ip >= l.experts.size()) {
            return;
        }
        group & g = groups[l.ig];
        if (backend != devices[g.id].backend || g.n_slots <= 0 || g.lru.n_slots != g.n_slots) {
            return;
        }

        // Acquire dev_og->mu before inspecting n_filled / pp_active_keys so steady-state full ubatches stay O(1)
        // with zero quiesce. When live empty slots remain (or pending reservations exist), upgrade through
        // og_hold_dev(g.id, true) (unlocking first so quiesce cannot deadlock) to pause prefetch and mark the
        // ONEGRAPH device slot map dirty before mutating g.lru / slot_map.
        llama_moe_og * dev_og = og_for_dev(g.id);
        std::unique_lock<std::mutex> og_lock;
        if (dev_og != nullptr) {
            og_lock = std::unique_lock<std::mutex>(dev_og->mu);
        }
        if (is_suspended || is_partial || kvtail.armed() || g.n_slots <= 0 || g.lru.n_slots != g.n_slots) {
            return;
        }
        if (g.lru.n_filled >= g.lru.n_slots - g.lru.n_dead && g.pp_active_keys.empty()) {
            return;
        }
        if (dev_og != nullptr && dev_og->active_mode() == 1) {
            og_lock.unlock();
            og_lock = og_hold_dev(g.id, true);
            if (is_suspended || is_partial || kvtail.armed() || g.n_slots <= 0 || g.lru.n_slots != g.n_slots) {
                return;
            }
            if (g.lru.n_filled >= g.lru.n_slots - g.lru.n_dead && g.pp_active_keys.empty()) {
                return;
            }
        }

        ggml_tensor * bank = g.banks[b.ip];
        if (bank == nullptr || bank->data == nullptr ||
                w->nb[2] != bank->nb[2] || dst->type != bank->type ||
                dst->ne[0] != bank->ne[0] || dst->ne[1] != bank->ne[1] ||
                dst->nb[0] != bank->nb[0] || dst->nb[1] != bank->nb[1] || dst->nb[2] != bank->nb[2] ||
                last >= layers[b.il].n_expert || last >= dst->ne[2]) {
            return;
        }
        int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr) {
            return;
        }

        if (g.pp_slot_of.empty()) {
            const size_t n_keys = g.lru.crf.size();
            g.pp_slot_of.assign(n_keys, -1);
            g.pp_mask_of.assign(n_keys, 0);
        }
        if (!pp_fill_logged) {
            pp_fill_logged = true;
            LLAMA_LOG_WARN("llama_moe_cache: [PP-CACHE-FILL] engaged (LLAMA_MOE_CACHE_PP_FILL=1, devices=%zu): "
                    "populating empty MoE cache slots during prefill (fill-only, never evicts)\n",
                    devices.size());
        }

        const uint8_t bit       = (uint8_t) (1u << b.ip);
        const uint8_t full_mask = (uint8_t) ((1u << l.experts.size()) - 1u);

        // Pass 1: collect (expert, reserved_slot) pairs needing this projection (fill-only: never evicts).
        std::vector<std::pair<int64_t, int32_t>> todo;
        todo.reserve((size_t) (last - first + 1));
        for (int64_t e = first; e <= last; ++e) {
            if (slots[e] != g.lru.empty) {
                continue;
            }
            const int32_t key = g.lru.make_key(b.il, (int32_t) e);
            int32_t s = g.pp_slot_of[(size_t) key];
            if (s < 0) {
                s = g.lru.pop_empty_slot();
                if (s < 0) {
                    continue; // group is full: keep resident experts untouched
                }
                g.pp_slot_of[(size_t) key] = s;
                g.pp_mask_of[(size_t) key] = 0;
                g.pp_active_keys.push_back(key);
                pp_pending_total.fetch_add(1, std::memory_order_release);
            }
            if ((g.pp_mask_of[(size_t) key] & bit) != 0) {
                continue;
            }
            todo.emplace_back(e, s);
        }
        if (todo.empty()) {
            return;
        }

        // Pass 2: coalesce consecutive (e + k, s + k) runs into single async D2D copies on backend's stream
        // (ordered strictly after the caller's H2D upload into dst on the same stream).
        size_t committed = 0;
        for (size_t i = 0; i < todo.size(); ) {
            const int64_t e0 = todo[i].first;
            const int32_t s0 = todo[i].second;
            int64_t n = 1;
            while (i + (size_t) n < todo.size() &&
                    todo[i + (size_t) n].first == e0 + n &&
                    todo[i + (size_t) n].second == s0 + (int32_t) n) {
                n++;
            }
            ggml_reset(ctx_views.get());
            ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  (size_t) e0 * dst->nb[2]);
            ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], (size_t) s0 * bank->nb[2]);
            ggml_backend_view_init(src_view);
            ggml_backend_view_init(dst_view);
            ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);
            stats_pp_fill_b += ggml_nbytes(dst_view);

            for (int64_t k = 0; k < n; ++k) {
                const int32_t e   = (int32_t) (e0 + k);
                const int32_t s   = s0 + (int32_t) k;
                const int32_t key = g.lru.make_key(b.il, e);
                g.pp_mask_of[(size_t) key] |= bit;
                if (g.pp_mask_of[(size_t) key] == full_mask) {
                    g.lru.commit_empty_slot(s, b.il, e);
                    g.pp_slot_of[(size_t) key] = -1;
                    g.pp_mask_of[(size_t) key] = 0;
                    committed++;
                    stats_pp_filled++;
                }
            }
            i += (size_t) n;
        }
        if (committed > 0) {
            g.pp_active_keys.erase(
                    std::remove_if(g.pp_active_keys.begin(), g.pp_active_keys.end(),
                            [&](int32_t k) { return g.pp_slot_of[(size_t) k] < 0; }),
                    g.pp_active_keys.end());
            pp_pending_total.fetch_sub(committed, std::memory_order_release);
            prior_dirty_all = true; // [CACHE-PRIOR] make prefill-filled experts visible on first decode step
        }
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const int32_t ci      = canon[il];
        const bool    has_cpu = it->second.second;
        if (prefetch) {
            prefetch->wait(); // uploads ahead write the banks this lookup plans over
        }
        if (nvme != nullptr) {
            nvme->epoch(); // the uploads of earlier lookups have left the host buffers (pageable copies)
        }
        layer & l = layers[il];
        group & g = groups[l.ig];

        GGML_ASSERT(backend == devices[g.id].backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // of the [n_expert_used, n_tokens] ids, see build_moe_cache_slots

        const int32_t n_used = (int32_t) sel->src[0]->ne[0];
        const int64_t n_tok  = sel->src[0]->ne[1];

        const size_t sel_ne    = ggml_nelements(sel);
        const size_t sel_bytes = ggml_nbytes(sel);

        if (ep2) {
            return copy_ep2(backend, dst, graph, il, ci, l, g, sel, n_tok, n_used, sel_ne, sel_bytes);
        }

        // [PP-DIRECT] Large-batch direct VRAM-cache read: every expert of canon[il] is resident in [0, g.n_slots).
        // Skip ids D2H readback, backend synchronize, lru.plan(), weight uploads, and ONEGRAPH mark_dirty().
        if (n_tok > max_batch) {
            llama_moe_og * dev_og = og_for_dev(g.id);
            std::unique_lock<std::mutex> og_lock;
            if (dev_og != nullptr) {
                og_lock = std::unique_lock<std::mutex>(dev_og->mu);
            }
            const int64_t bank_ne2 = (!g.banks.empty() && g.banks[0] != nullptr) ? g.banks[0]->ne[2] : 0;
            GGML_ASSERT(!has_cpu && pp_direct_eligible() &&
                    g.n_slots > 0 && g.lru.n_slots == g.n_slots && g.lru.n_dead == 0 &&
                    l.slot_map != nullptr && ggml_nbytes(dst) == ggml_nbytes(l.slot_map) &&
                    llama_moe_cache_pp_direct_bounds_ok(bank_ne2, n_tok, std::max<int64_t>(n_used, this->n_expert_used), max_batch) &&
                    g.lru.layer_all_resident(ci) &&
                    "[PP-DIRECT] invalid or incomplete layer reached copy() with n_tok > max_batch");
            // [PP-DIRECT] Large-batch direct VRAM-cache read: every expert of canon[il] is resident in [0, g.n_slots).
            // Skip ids D2H readback, backend synchronize, lru.plan(), weight uploads, and ONEGRAPH mark_dirty().
            // Always stream-order via ggml_backend_tensor_set_async on backend's stream (after sched->events[b][cur_copy]
            // wait in ggml_backend_sched_copy_input): sync ggml_backend_tensor_set runs on cudaStreamPerThread and can
            // race with an earlier copy slot reading dst under prefill-only n_copies=2. Slot maps are immutable during
            // warm PP-DIRECT (zero eviction, zero LRU mutation, ONEGRAPH never writes slot_map[]).
            ggml_backend_tensor_set_async(backend, dst, g.lru.slot_map[ci], 0, ggml_nbytes(l.slot_map));
            if (!pp_direct_logged.exchange(true, std::memory_order_relaxed)) {
                LLAMA_LOG_WARN("llama_moe_cache: [PP-DIRECT] engaged (devices=%zu, layer=%d, n_tok=%lld, n_slots=%d): "
                        "direct in-place VRAM bank read (zero copy_experts, zero eviction; LLAMA_MOE_CACHE_PP_DIRECT=0 disables)\n",
                        devices.size(), il, (long long) n_tok, g.n_slots);
            }
            stats_pp_direct_hits.fetch_add(1, std::memory_order_relaxed);
            return true;
        }

        // Cold-SSD low-weight skipping (decode only): verify decode_weights was computed in an earlier split.
        bool try_ssd_skip = ssd_skip_budget > 0.0f && !has_cpu && n_zero > 0 &&
                n_tok >= 1 && n_tok <= 8 && n_used > ssd_skip_rank_floor &&
                l.decode_weights != nullptr && l.decode_weights->data != nullptr && l.decode_weights->buffer != nullptr &&
                l.decode_weights->type == GGML_TYPE_F32 && ggml_is_contiguous(l.decode_weights) &&
                (size_t) ggml_nelements(l.decode_weights) == sel_ne;
        if (try_ssd_skip) {
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node == l.decode_weights || (l.decode_weights->view_src != nullptr && node == l.decode_weights->view_src)) {
                    try_ssd_skip = false;
                    break;
                }
            }
        }

        const bool is_b2_model = !ssd_b2_state.empty() && n_model_layers > 0;
        const size_t b2_model_il = is_b2_model ? ((size_t) il % n_model_layers) : 0;
        bool b2_second = false;
        if (try_ssd_skip && is_b2_model) {
            const auto & st = ssd_b2_state[b2_model_il];
            b2_second = (st.weights_ptr == l.decode_weights && st.first_il != il && st.orig_weights.size() == sel_ne);
        }

        ids.resize(sel_ne);
        if (try_ssd_skip && !b2_second) {
            ssd_w_in.resize(sel_ne);
            ggml_backend_tensor_get_async(backend, l.decode_weights, ssd_w_in.data(), 0, sel_ne * sizeof(float));
        }
        if (ids_pinned != nullptr && sel_bytes <= ids_pinned_bytes) {
            ggml_backend_tensor_get_async(backend, sel, ids_pinned, 0, sel_bytes);
            ggml_backend_synchronize(backend);
            memcpy(ids.data(), ids_pinned, sel_bytes);
        } else {
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, sel_bytes);
            ggml_backend_synchronize(backend);
        }
        if (ram_tier != nullptr) {
            // Backend is synchronized above: every prior H2D copy from the RAM tier has completed.
            ram_tier->epoch();
        }
        if (split.active()) {
            split.on_ids(il, sel->src[0]->ne[1]); // fork (INKCACHEUX) #249: layer interval, ids to ids
        }
        const std::unique_lock<std::mutex> og_lock = og_hold_dev(g.id, true); // fork (ONEGRAPH): no-op unless on
        pp_fill_discard_pending_group(g);
        g.clear_verify_vstage();

        if (trace != nullptr) {
            write_trace(il, n_used);
            if (trace_scores != nullptr) {
                write_trace_scores(il, sel, n_tok);
            }
        }
        if (ramlock) {
            ramlock->observe(ci, ids.data(), ids.size());
        }
        const bool pf_decode = prefetch && sel->src[0]->ne[1] <= 8;
        if (pf_decode) {
            prefetch->account(ci, ids.data(), ids.size());
            prefetch->record(ci, ids.data(), ids.size());
        }

        // fork (SURGE-cache): a window starts at a lookup of a layer at or below the previous one; rank the last one first
        if (round_on) {
            if (il <= round_prev_il) {
                run_rounds();
            }
            round_prev_il = il;
        }
        // fork (INKMISS, R3): same windows for staged admission; only decode ubatches (<= 8 rows) are admission-controlled
        const bool staged = stage_on && sel->src[0]->ne[1] <= 8;
        if (stage_on && il == stage_first_il) {
            stage_window(sel->src[0]->ne[1]); // the first cached layer in graph order (looped models revisit lower layers mid-token)
        }
        const int32_t budget_keep = g.lru.admit_budget;
        if (stage_on && !staged) {
            g.lru.admit_budget = -1;
        }
        if (nw_pending && (!staged || (int64_t) g.n_slots - g.nw_busy < std::min<int64_t>(sel->src[0]->ne[1]*n_expert_used, g.lru.n_expert))) {
            nowait_drain();
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        // (round admission: all of them, as far as zero slots allow; MCDET: none)
        // (round admission: all decode misses, ubatches of <= 8 rows; larger ones upload as before)
        const uint32_t share_full = round_on ? (sel->src[0]->ne[1] <= 8 ? 65536u : 0u) : det_on ? 0u : cpu_share_q;
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots - g.lru.n_dead ? share_full : 0;
        const bool split_on = split.active() && share_q > 0 && !round_on && sel->src[0]->ne[1] <= 8; // fork (INKCACHEUX) #249/GS9: decode rows only (the fit's samples)
        auto n_cpu = [&](size_t n_miss) {
            if (split_on) {
                return split.n_cpu(n_miss, l.cpu_acc);
            }
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        const int32_t few_rows = has_cpu && fewrow_use > 0 && sel->src[0]->ne[1] >= fewrow_min &&
                g.lru.n_filled == g.lru.n_slots - g.lru.n_dead ? fewrow_use : 0;

        ssd_dropped_slots.clear();
        bool did_ssd_skip = false;
        if (try_ssd_skip) {
            ssd_fast.resize(sel_ne);
            ssd_drop.resize(sel_ne);
            ssd_w_out.resize(sel_ne);
            const int32_t * slots = g.lru.slot_map[ci];
            uint64_t valid_routes = 0;
            uint64_t cold_routes  = 0;
            for (size_t i = 0; i < sel_ne; ++i) {
                const int32_t e = ids[i];
                bool is_fast = true;
                if (e >= 0 && e < l.n_expert) {
                    valid_routes++;
                    if (slots[e] < g.n_slots) {
                        is_fast = true; // VRAM hit
                    } else if (ram_tier != nullptr) {
                        // Fast if every ram_tier-managed projection of expert e is resident in the bounded RAM tier.
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            const size_t expert_size = g.banks[ip]->nb[2];
                            const uint8_t * host_p = (const uint8_t *) w->data + (size_t) e * w->nb[2];
                            if (ram_tier->contains(host_p, expert_size) &&
                                    ram_tier->lookup_resident(host_p, expert_size) == nullptr) {
                                is_fast = false;
                                break;
                            }
                        }
                    } else {
                        is_fast = false;
                    }
                }
                ssd_fast[i] = is_fast ? 1 : 0;
                cold_routes += is_fast ? 0 : 1;
            }
            ssd_skip_routes      += valid_routes;
            ssd_skip_cold_routes += cold_routes;
            const float   * w_src      = ssd_w_in.data();
            const uint8_t * prior_drop = nullptr;
            if (is_b2_model) {
                auto & st = ssd_b2_state[b2_model_il];
                if (b2_second) {
                    w_src      = st.orig_weights.data();
                    prior_drop = st.dropped_mask.data();
                } else {
                    st.weights_ptr  = l.decode_weights;
                    st.first_il     = il;
                    st.orig_weights = ssd_w_in;
                    st.dropped_mask.assign(sel_ne, 0);
                }
            }
            int n_dropped = llama_moe_ssd_skip_reconcile_and_weights(
                    ids.data(), w_src, ssd_fast.data(),
                    (int) n_tok, n_used, ssd_skip_budget, ssd_skip_rank_floor, ssd_skip_renorm,
                    ssd_drop.data(), ssd_w_out.data(), prior_drop);
            if (n_dropped > 0) {
                // Assign distinct zero slots per token for every dropped expert; un-drop if zero slots ever run out.
                std::vector<uint64_t> tok_zero((size_t) n_tok, 0);
                std::vector<int32_t> dropped_uniq;
                for (size_t i = 0; i < sel_ne; ++i) {
                    if (!ssd_drop[i]) { continue; }
                    const int32_t e = ids[i];
                    if (std::find(dropped_uniq.begin(), dropped_uniq.end(), e) == dropped_uniq.end()) {
                        dropped_uniq.push_back(e);
                    }
                }
                bool any_undropped = false;
                for (int32_t e : dropped_uniq) {
                    uint64_t used_mask = 0;
                    for (int64_t t = 0; t < n_tok; ++t) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (ids[(size_t) t * n_used + k] == e) {
                                used_mask |= tok_zero[t];
                            }
                        }
                    }
                    int32_t z = 0;
                    while (z < n_zero && z < 64 && ((used_mask >> z) & 1ull)) {
                        z++;
                    }
                    if (z >= n_zero || z >= 64) {
                        for (size_t i = 0; i < sel_ne; ++i) {
                            if (ids[i] == e && ssd_drop[i]) {
                                ssd_drop[i] = 0;
                                n_dropped--;
                                any_undropped = true;
                            }
                        }
                        continue;
                    }
                    for (int64_t t = 0; t < n_tok; ++t) {
                        for (int32_t k = 0; k < n_used; ++k) {
                            if (ids[(size_t) t * n_used + k] == e) {
                                tok_zero[t] |= (1ull << z);
                            }
                        }
                    }
                    ssd_dropped_slots.emplace_back(e, g.n_slots + z);
                }
                if (any_undropped && n_dropped > 0) {
                    for (int64_t t = 0; t < n_tok; ++t) {
                        const size_t base = (size_t) t * n_used;
                        double tot_w = 0.0, kept_w = 0.0;
                        bool tok_d = false;
                        for (int32_t k = 0; k < n_used; ++k) {
                            tot_w += (double) w_src[base + k];
                            const bool is_d = ssd_drop[base + k] != 0 || (prior_drop != nullptr && prior_drop[base + k] != 0);
                            if (is_d) { tok_d = true; } else { kept_w += (double) w_src[base + k]; }
                        }
                        const float sc = (tok_d && ssd_skip_renorm && kept_w > 0.0) ? (float) (tot_w / kept_w) : 1.0f;
                        for (int32_t k = 0; k < n_used; ++k) {
                            const bool is_d = ssd_drop[base + k] != 0 || (prior_drop != nullptr && prior_drop[base + k] != 0);
                            ssd_w_out[base + k] = is_d ? 0.0f : w_src[base + k] * sc;
                        }
                    }
                }
                if (n_dropped > 0 && !ssd_dropped_slots.empty()) {
                    did_ssd_skip = true;
                    ssd_kept_ids.clear();
                    ssd_kept_ids.reserve(sel_ne - (size_t) n_dropped);
                    for (size_t i = 0; i < sel_ne; ++i) {
                        if (!ssd_drop[i]) {
                            ssd_kept_ids.push_back(ids[i]);
                        }
                    }
                    size_t tuple_bytes = 0;
                    for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                        tuple_bytes += g.banks[ip]->nb[2];
                    }
                    ssd_skip_dropped_r   += (uint64_t) n_dropped;
                    ssd_skip_dropped_e   += (uint64_t) ssd_dropped_slots.size();
                    ssd_skip_saved_bytes += (uint64_t) ssd_dropped_slots.size() * (uint64_t) tuple_bytes;
                }
            }
            if (is_b2_model) {
                auto & st = ssd_b2_state[b2_model_il];
                if (b2_second) {
                    st.weights_ptr = nullptr;
                    st.first_il    = -1;
                } else {
                    st.dropped_mask = ssd_drop;
                }
            }
        }

        // Fallback graph outputs retain the routes independently of this temporary execution plan.
        const bool copy_replay_capture = g.n_slots > 0 &&
                submitted_verify_active.load(std::memory_order_acquire) && submitted_verify_gen == 0 &&
                n_tok > 0 && n_used > 0 && ids.size() == (size_t) n_tok * (size_t) n_used;
        if (copy_replay_capture && !g.verify_pre_snap.valid) {
            g.lru.save_policy_snapshot(g.verify_pre_snap);
        }
        const size_t xbyte_upload = xbyte_on ? xbyte_count(g, ci, ids.data(), ids.size(), n_used, xbyte_first) : 0;
        if (ids.size() == (size_t) n_tok * (size_t) n_used) {
            belady_note(g, il, ci, ids.data(), n_tok, n_used);
        }
        if (did_ssd_skip) {
            auto no_cpu = [](size_t) { return (size_t) 0; };
            prior_upd.clear();
            if (!g.lru.plan(ci, ssd_kept_ids.data(), ssd_kept_ids.size(), n_tok, (int32_t) ssd_kept_ids.size(), 0, no_cpu, fills, cpu, n_hit, ci == il, 0, prior_on ? &prior_upd : nullptr)) {
                GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
            }
            for (const auto & [e, zslot] : ssd_dropped_slots) {
                g.lru.slot_map[ci][e] = zslot;
            }
            ggml_backend_tensor_set_async(backend, l.decode_weights, ssd_w_out.data(), 0, sel_ne * sizeof(float));
        } else {
            const bool verify = record_verify(il, ci, n_used, ids);
            prior_upd.clear();
            if (!g.lru.plan(ci, ids.data(), ids.size(), n_tok, n_used, n_zero, n_cpu, fills, cpu, n_hit, ci == il, few_rows, prior_on ? &prior_upd : nullptr, verify ? verify_rows.data() : nullptr)) {
                GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
            }
        }
        if (stage_on) {
            if (staged) {
                for (const auto & f : fills) {
                    const bool st = f.slot >= g.lru.stage_base;
                    stage_n_staged   += st ? 1 : 0;
                    stage_n_admitted += st ? 0 : 1;
                }
            } else {
                g.lru.admit_budget = budget_keep;
            }
            // fork (INKMISS, S2-NOWAIT): a selected expert whose slot the copy stream is still writing: the compute stream
            // waits for the batch (on the device)
            if (nw_pending) {
                const int32_t * slots = g.lru.slot_map[ci];
                for (int32_t e : g.lru.uniq) {
                    const int32_t sl = slots[e];
                    if (sl < g.lru.n_slots && g.lru.is_busy(sl)) {
                        ggml_backend_event_wait(backend, nw_event);
                        nw_n_waits++;
                        break;
                    }
                }
            }
        }
        if (xbyte_upload) {
            // fork: CPU and SSD-skipped misses don't upload. Only the final fill list incurs transfer cost.
            for (const auto & f : fills) {
                if (f.expert >= 0 && f.expert < LLAMA_MAX_EXPERTS) {
                    xbyte_stats[xbyte_first[f.expert]].bytes.fetch_add(xbyte_upload, std::memory_order_relaxed);
                }
            }
        }
        if (split_on) {
            split.record(cpu.size(), fills.size());
        }
        if (!copy_replay_capture && (heat.on() || warmboot.active()) && sel->src[0]->ne[1] <= 8) {
            std::lock_guard<std::mutex> slk(stats_mu);
            if (heat.on()) {
                heat.observe(ci, ids.data(), ids.size()); // fork (INKCACHEUX) GS4: decode rows only
                heat.add_rows(ci, sel->src[0]->ne[1]);
            }
            if (warmboot.active()) {
                warmboot.observe(ci, ids.data(), ids.size(), sel->src[0]->ne[1]);
            }
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
                if (round_on && sel->src[0]->ne[1] <= 8) { // decode misses only (a prompt tier may share the CPU part)
                    const int32_t key = g.lru.make_key(ci, f.expert);
                    if (round_mark[key] != round_gen) {
                        round_mark[key] = round_gen;
                        round_cand[l.ig].push_back(key);
                    }
                }
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        size_t bytes = 0;
        if (ram_tier != nullptr && !fills.empty()) {
            std::vector<std::pair<const void *, size_t>> want;
            want.reserve(l.experts.size() * fills.size());
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t expert_size = g.banks[ip]->nb[2];
                for (const auto & f : fills) {
                    want.emplace_back((const uint8_t *) w->data + (size_t) f.expert * w->nb[2], expert_size);
                }
            }
            ram_tier->ensure_many(want);
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = bank->nb[2];
                for (const auto & f : fills) {
                    ram_tier_upload_expert(backend, bank, w, f.expert, f.slot, true);
                    bytes += expert_size;
                }
            }
        } else {
            if (nvme != nullptr && !fills.empty()) {
                // fork (NVMETIER): read every missing expert of the layer into the RAM tier at once (parallel reads)
                std::vector<std::pair<const void *, size_t>> want;
                for (const ggml_tensor * w : l.experts) {
                    for (const auto & f : fills) {
                        want.emplace_back((const uint8_t *) w->data + f.expert*w->nb[2], (size_t) w->nb[2]);
                    }
                }
                nvme->ensure_many(want);
            }
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                const size_t expert_size = bank->nb[2];
                for (size_t i = 0; i < fills.size();) {
                    size_t n = 1;
                    while (w->nb[2] == expert_size && i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                        n++;
                    }
                    const uint8_t * src = nvme ? host_src(w, fills[i].expert*w->nb[2], n*expert_size) : (const uint8_t *) w->data + fills[i].expert*w->nb[2];
                    if (tsplit) {
                        // [INKTSPLIT] whole experts at a slot offset: the meta buffer cuts the write per card. Synchronous:
                        // the backend was synchronized after the ids were read and nothing was queued on it since.
                        ggml_backend_tensor_set(bank, src, fills[i].slot*expert_size, n*expert_size);
                    } else {
                        ggml_backend_tensor_set_async(backend, bank, src, fills[i].slot*expert_size, n*expert_size);
                    }
                    bytes += n*expert_size;
                    i += n;
                }
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
        ggml_h2d_budget_demand(bytes); // HOSTKV08-INK: no-op unless GGML_H2D_BUDGET_MIB is set

        // the next copy synchronizes the backend before it changes the slot map again
        ggml_backend_tensor_set_async(backend, dst, g.lru.slot_map[ci], 0, ggml_nbytes(l.slot_map));
        if (prior_on) {
            cache_prior_account_and_refresh(il, ids.data(), ids.size(), n_tok, g.lru);
        }

        if (pf_decode) {
            prefetch_next(il, ci, g);
        }

        return true;
    }

    // [EP2] Expert-parallel copy callback: disjoint even (GPU 0) / odd (GPU 1) LRUs, concurrent dual-GPU async H2D,
    // and per-card slot maps with -1 for peer-owned and SSD-dropped experts (0 extra VRAM, 0 peer weight reads).
    bool copy_ep2(ggml_backend_t backend, ggml_tensor * dst, ggml_cgraph * graph,
                  int32_t il, int32_t ci, layer & l, group & g,
                  const ggml_tensor * sel, int64_t n_tok, int32_t n_used,
                  size_t sel_ne, size_t sel_bytes) {
        const int n_nodes = ggml_graph_n_nodes(graph);
        bool try_ssd_skip = ssd_skip_budget > 0.0f &&
                n_tok >= 1 && n_tok <= 8 && n_used > ssd_skip_rank_floor &&
                l.decode_weights != nullptr && l.decode_weights->data != nullptr && l.decode_weights->buffer != nullptr &&
                ggml_backend_buffer_is_meta(l.decode_weights->buffer) &&
                l.decode_weights->type == GGML_TYPE_F32 && ggml_is_contiguous(l.decode_weights) &&
                (size_t) ggml_nelements(l.decode_weights) == sel_ne;
        if (try_ssd_skip) {
            for (int i = 0; i < n_nodes; ++i) {
                const ggml_tensor * node = ggml_graph_node(graph, i);
                if (node == l.decode_weights || (l.decode_weights->view_src != nullptr && node == l.decode_weights->view_src)) {
                    try_ssd_skip = false;
                    break;
                }
            }
        }

        const bool is_b2_model = !ssd_b2_state.empty() && n_model_layers > 0;
        const size_t b2_model_il = is_b2_model ? ((size_t) il % n_model_layers) : 0;
        bool b2_second = false;
        if (try_ssd_skip && is_b2_model) {
            const auto & st = ssd_b2_state[b2_model_il];
            b2_second = (st.weights_ptr == l.decode_weights && st.first_il != il && st.orig_weights.size() == sel_ne);
        }

        ids.resize(sel_ne);
        const auto ep2_t0 = std::chrono::steady_clock::now();
        if (try_ssd_skip && !b2_second) {
            ssd_w_in.resize(sel_ne);
            ggml_backend_tensor_get_async(backend, l.decode_weights, ssd_w_in.data(), 0, sel_ne * sizeof(float));
        }
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, sel_bytes);
        ggml_backend_synchronize(backend); // synchronizes BOTH GPU 0 & GPU 1 before reusing RAM-tier / bank slots
        const auto ep2_t1 = std::chrono::steady_clock::now();
        ep2_sync_s += std::chrono::duration<double>(ep2_t1 - ep2_t0).count();
        ep2_calls++;
        ep2_toks += (uint64_t) n_tok;
        if (ram_tier != nullptr) {
            ram_tier->epoch();
        }
        if (trace != nullptr) {
            write_trace(il, n_used);
            if (trace_scores != nullptr) {
                write_trace_scores(il, nullptr, n_tok); // EP2: no scores (an empty record keeps the files aligned)
            }
        }
        if (ramlock) {
            ramlock->observe(ci, ids.data(), ids.size());
        }

        // [B2] Separate logical bucket expert count from slot_map->ne[1] (which includes the -1 sentinel row on B2 split layers).
        const int32_t n_map    = (int32_t) l.slot_map->ne[1];
        const int32_t n_expert = l.n_expert;
        bool did_ssd_skip = false;
        if (try_ssd_skip) {
            ssd_fast.resize(sel_ne);
            ssd_drop.resize(sel_ne);
            ssd_w_out.resize(sel_ne);
            uint64_t valid_routes = 0;
            uint64_t cold_routes  = 0;
            for (size_t i = 0; i < sel_ne; ++i) {
                const int32_t e = ids[i];
                bool is_fast = true;
                if (e >= 0 && e < n_expert) {
                    valid_routes++;
                    const int d = e & 1;
                    if (g.ep2_lru[d].slot_map[ci][e] < g.n_slots) {
                        is_fast = true; // VRAM hit on owning card d
                    } else if (ram_tier != nullptr) {
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            const ggml_tensor * w = l.experts[ip];
                            const size_t expert_size = g.banks[ip]->nb[2];
                            const uint8_t * host_p = (const uint8_t *) w->data + (size_t) e * w->nb[2];
                            if (ram_tier->contains(host_p, expert_size) &&
                                    ram_tier->lookup_resident(host_p, expert_size) == nullptr) {
                                is_fast = false;
                                break;
                            }
                        }
                    } else {
                        is_fast = false;
                    }
                }
                ssd_fast[i] = is_fast ? 1 : 0;
                cold_routes += is_fast ? 0 : 1;
            }
            ssd_skip_routes      += valid_routes;
            ssd_skip_cold_routes += cold_routes;
            const float   * w_src      = ssd_w_in.data();
            const uint8_t * prior_drop = nullptr;
            if (is_b2_model) {
                auto & st = ssd_b2_state[b2_model_il];
                if (b2_second) {
                    w_src      = st.orig_weights.data();
                    prior_drop = st.dropped_mask.data();
                } else {
                    st.weights_ptr  = l.decode_weights;
                    st.first_il     = il;
                    st.orig_weights = ssd_w_in;
                    st.dropped_mask.assign(sel_ne, 0);
                }
            }
            const int n_dropped = llama_moe_ssd_skip_reconcile_and_weights(
                    ids.data(), w_src, ssd_fast.data(),
                    (int) n_tok, n_used, ssd_skip_budget, ssd_skip_rank_floor, ssd_skip_renorm,
                    ssd_drop.data(), ssd_w_out.data(), prior_drop);
            if (n_dropped > 0) {
                did_ssd_skip = true;
                std::vector<int32_t> dropped_uniq;
                for (size_t i = 0; i < sel_ne; ++i) {
                    if (ssd_drop[i] && std::find(dropped_uniq.begin(), dropped_uniq.end(), ids[i]) == dropped_uniq.end()) {
                        dropped_uniq.push_back(ids[i]);
                    }
                }
                size_t tuple_bytes = 0;
                for (size_t ip = 0; ip < g.banks.size(); ++ip) {
                    tuple_bytes += g.banks[ip]->nb[2];
                }
                ssd_skip_dropped_r   += (uint64_t) n_dropped;
                ssd_skip_dropped_e   += (uint64_t) dropped_uniq.size();
                ssd_skip_saved_bytes += (uint64_t) dropped_uniq.size() * (uint64_t) tuple_bytes;
                ggml_backend_tensor_set_async(backend, l.decode_weights, ssd_w_out.data(), 0, sel_ne * sizeof(float));
            }
            if (is_b2_model) {
                auto & st = ssd_b2_state[b2_model_il];
                if (b2_second) {
                    st.weights_ptr = nullptr;
                    st.first_il    = -1;
                } else {
                    st.dropped_mask = ssd_drop;
                }
            }
        }

        if (ids.size() == (size_t) n_tok * (size_t) n_used) {
            belady_note(g, il, ci, ids.data(), n_tok, n_used);
        }
        const bool ep2_verify = !did_ssd_skip && record_verify(il, ci, n_used, ids);
        ep2_ids[0].clear();
        ep2_ids[1].clear();
        std::vector<int32_t> ep2_row_ids[2];
        if (ep2_verify) {
            ep2_row_ids[0].assign((size_t) n_tok * (size_t) n_used, -1);
            ep2_row_ids[1].assign((size_t) n_tok * (size_t) n_used, -1);
        }
        for (size_t i = 0; i < sel_ne; ++i) {
            if (did_ssd_skip && ssd_drop[i]) {
                continue;
            }
            const int32_t e = ids[i];
            if (e >= 0 && e < n_expert) {
                const int d = e & 1;
                ep2_ids[d].push_back(e);
                if (ep2_verify && i < ep2_row_ids[d].size()) {
                    ep2_row_ids[d][i] = e;
                }
            }
        }

        auto no_cpu = [](size_t) { return (size_t) 0; };
        size_t n_hit_tot = 0;
        size_t n_miss_tot = 0;
        prior_upd.clear();
        for (int d = 0; d < 2; ++d) {
            ep2_fills[d].clear();
            ep2_cpu[d].clear();
            if (ep2_ids[d].empty()) {
                continue;
            }
            size_t n_hit_d = 0;
            const int32_t * plan_ids  = ep2_verify ? ep2_row_ids[d].data() : ep2_ids[d].data();
            const size_t    plan_nids = ep2_verify ? ep2_row_ids[d].size() : ep2_ids[d].size();
            const int32_t   plan_used = ep2_verify ? n_used : (int32_t) ep2_ids[d].size();
            if (!g.ep2_lru[d].plan(ci, plan_ids, plan_nids, n_tok,
                    plan_used, 0, no_cpu, ep2_fills[d], ep2_cpu[d], n_hit_d, ci == il, 0, prior_on ? &prior_upd : nullptr,
                    ep2_verify ? verify_rows.data() : nullptr)) {
                GGML_ABORT("[EP2] MoE cache on card %d is too small for the experts selected in layer %d", d, il);
            }
            n_hit_tot  += n_hit_d;
            n_miss_tot += ep2_fills[d].size();
        }

        size_t bytes = 0;
        const bool any_fills = !ep2_fills[0].empty() || !ep2_fills[1].empty();
        if (ram_tier != nullptr && any_fills) {
            std::vector<std::pair<const void *, size_t>> want;
            want.reserve(l.experts.size() * (ep2_fills[0].size() + ep2_fills[1].size()));
            for (int d = 0; d < 2; ++d) {
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    const size_t expert_size = g.banks[ip]->nb[2];
                    for (const auto & f : ep2_fills[d]) {
                        want.emplace_back((const uint8_t *) w->data + (size_t) f.expert * w->nb[2], expert_size);
                    }
                }
            }
            const auto ep2_tr0 = std::chrono::steady_clock::now();
            ram_tier->ensure_many(want);
            const auto ep2_tr1 = std::chrono::steady_clock::now();
            ep2_ram_s += std::chrono::duration<double>(ep2_tr1 - ep2_tr0).count();
            // Enqueue async H2D uploads concurrently on GPU 0 and GPU 1 (independent PCIe Gen4 x8 links).
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t expert_size = g.banks[ip]->nb[2];
                for (int d = 0; d < 2; ++d) {
                    if (ep2_fills[d].empty()) {
                        continue;
                    }
                    ggml_tensor * simple_bank = ggml_backend_meta_mirrored_simple_tensor(backend, g.banks[ip], (size_t) d);
                    GGML_ASSERT(simple_bank != nullptr);
                    for (const auto & f : ep2_fills[d]) {
                        ram_tier_upload_expert_simple(ep2_backends[d], simple_bank, w, f.expert, f.slot, true);
                        bytes += expert_size;
                    }
                }
            }
            const auto ep2_tr2 = std::chrono::steady_clock::now();
            ep2_h2d_s += std::chrono::duration<double>(ep2_tr2 - ep2_tr1).count();
        } else if (any_fills) {
            if (nvme != nullptr) {
                std::vector<std::pair<const void *, size_t>> want;
                for (int d = 0; d < 2; ++d) {
                    for (const ggml_tensor * w : l.experts) {
                        for (const auto & f : ep2_fills[d]) {
                            want.emplace_back((const uint8_t *) w->data + (size_t) f.expert * w->nb[2], (size_t) w->nb[2]);
                        }
                    }
                }
                nvme->ensure_many(want);
            }
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w = l.experts[ip];
                const size_t expert_size = g.banks[ip]->nb[2];
                for (int d = 0; d < 2; ++d) {
                    if (ep2_fills[d].empty()) {
                        continue;
                    }
                    ggml_tensor * simple_bank = ggml_backend_meta_mirrored_simple_tensor(backend, g.banks[ip], (size_t) d);
                    GGML_ASSERT(simple_bank != nullptr);
                    for (size_t i = 0; i < ep2_fills[d].size(); ) {
                        size_t n = 1;
                        while (w->nb[2] == expert_size && i + n < ep2_fills[d].size() &&
                                ep2_fills[d][i + n].expert == ep2_fills[d][i].expert + (int32_t) n &&
                                ep2_fills[d][i + n].slot   == ep2_fills[d][i].slot   + (int32_t) n) {
                            n++;
                        }
                        const uint8_t * src = nvme
                            ? host_src(w, (size_t) ep2_fills[d][i].expert * w->nb[2], n * expert_size)
                            : (const uint8_t *) w->data + (size_t) ep2_fills[d][i].expert * w->nb[2];
                        ggml_backend_tensor_set_async(ep2_backends[d], simple_bank, src, (size_t) ep2_fills[d][i].slot * expert_size, n * expert_size);
                        bytes += n * expert_size;
                        i += n;
                    }
                }
            }
        }

        // Build per-card slot maps: owning card gets valid bank slot for kept experts, -1 for peer, SSD-dropped, and B2 sentinel rows.
        for (int d = 0; d < 2; ++d) {
            ep2_upload_map[d].assign((size_t) n_map, -1);
            const int32_t * slots = g.ep2_lru[d].slot_map[ci];
            for (int32_t e : ep2_ids[d]) {
                const int32_t sl = slots[e];
                GGML_ASSERT(sl >= 0 && sl < g.n_slots);
                ep2_upload_map[d][e] = sl;
            }
            ggml_tensor * simple_dst = ggml_backend_meta_mirrored_simple_tensor(backend, dst, (size_t) d);
            GGML_ASSERT(simple_dst != nullptr);
            ggml_backend_tensor_set_async(ep2_backends[d], simple_dst, ep2_upload_map[d].data(), 0, (size_t) n_map * sizeof(int32_t));
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit_tot;
        st.misses += n_miss_tot;
        st.bytes  += bytes;
        ggml_h2d_budget_demand(bytes);
        if (prior_on) {
            cache_prior_account_and_refresh(il, ids.data(), ids.size(), n_tok, g.ep2_lru[0]);
        }

        if (!ep2_logged) {
            ep2_logged = true;
            LLAMA_LOG_WARN("%s: [EP2] ENGAGED at layer %d (n_tok=%lld, card0_routes=%zu, card1_routes=%zu, misses=%zu/%zu)\n",
                    __func__, il, (long long) n_tok, ep2_ids[0].size(), ep2_ids[1].size(), ep2_fills[0].size(), ep2_fills[1].size());
        }
        return true;
    }

    void init_ep2_pass_maps() {
        if (!ep2) {
            return;
        }
        for (group & g : groups) {
            if (g.ep2_pass_map == nullptr || g.n_slots == 0) {
                continue;
            }
            const int32_t ne    = (int32_t) g.ref[0]->ne[2];
            const int32_t n_map = (int32_t) g.ep2_pass_map->ne[1];
            std::vector<int32_t> pmap(n_map, -1);
            for (int d = 0; d < 2; ++d) {
                for (int32_t e = 0; e < ne; ++e) {
                    pmap[e] = ((e & 1) == d) ? e : -1;
                }
                if (n_map > ne) {
                    pmap[ne] = -1; // [B2] sentinel row for skipped other-bucket routes
                }
                ggml_tensor * st = ggml_backend_meta_mirrored_simple_tensor(devices[g.id].backend, g.ep2_pass_map, (size_t) d);
                GGML_ASSERT(st != nullptr);
                ggml_backend_tensor_set(st, pmap.data(), 0, pmap.size() * sizeof(int32_t));
            }
        }
    }

    ggml_tensor * get_ep2_pass_map(int32_t il) const {
        if (!ep2 || is_suspended || il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        return groups[layers[il].ig].ep2_pass_map;
    }

    bool ep2_copy_expert(int dev_idx, ggml_backend_t simple_be, const ggml_tensor * w, ggml_tensor * simple_dst, int64_t e) {
        if (!ep2 || is_suspended || dev_idx < 0 || dev_idx > 1 || simple_be == nullptr || simple_dst == nullptr) {
            return false;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return false;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        const int32_t * slots = g.ep2_lru[dev_idx].slot_map[b.il];
        if (slots == nullptr || e < 0 || e >= g.ep2_lru[dev_idx].n_expert || slots[e] < 0 || slots[e] >= g.n_slots) {
            return false;
        }
        ggml_tensor * simple_bank = ggml_backend_meta_mirrored_simple_tensor(devices[g.id].backend, g.banks[b.ip], (size_t) dev_idx);
        if (simple_bank == nullptr) {
            return false;
        }
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), simple_bank, simple_bank->ne[0], simple_bank->ne[1], 1,
                simple_bank->nb[1], simple_bank->nb[2], (size_t) slots[e] * simple_bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), simple_dst, simple_dst->ne[0], simple_dst->ne[1], 1,
                simple_dst->nb[1], simple_dst->nb[2], (size_t) e * simple_dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(simple_be, simple_be, src_view, dst_view);
        stats_copy.hits  += 1;
        stats_copy.bytes += ggml_nbytes(src_view);
        return true;
    }

    // fork (R4, NEXTPF): see llama-moe-prefetch.h. Runs after the plan of layer il (seen = its selection), so victims
    // skip its selected experts; the uploads go to slots that nothing on the device reads before the next lookup.
    void prefetch_next(int32_t il, int32_t ci, group & g) {
        const int32_t nl = il + 1;
        if (nl >= (int32_t) layers.size() || layers[nl].ig != layers[il].ig) {
            return;
        }
        const int32_t cn = canon[nl];
        int32_t * slots = g.lru.slot_map[cn];
        const std::vector<int32_t> & pred = prefetch->predicted(cn);
        if (cn == ci || slots == nullptr || pred.empty()) {
            return;
        }
        if (++pf_gen == 0) {
            std::fill(pf_pred.begin(), pf_pred.end(), 0);
            pf_gen = 1;
        }
        for (int32_t e : pred) {
            pf_pred[e] = pf_gen;
        }
        moe_cache_lru & lru = g.lru;
        auto keep = [&](int32_t s) {
            const int32_t key = lru.key_of[s];
            return key >= 0 && lru.key_layer(key) == cn && pf_pred[lru.key_expert(key)] == pf_gen;
        };
        pf_fills.clear();
        pf_experts.clear();
        // HOSTKV08-INK (GGML_H2D_BUDGET_MIB, default off): an expert is prefetched only while the round's shared
        // host-to-device budget grants all its bytes (ggml-h2d-budget.h); asked before a victim slot is taken
        size_t pf_expert_bytes = 0;
        if (ggml_h2d_budget_on()) {
            for (size_t ip = 0; ip < layers[nl].experts.size(); ++ip) {
                pf_expert_bytes += g.banks[ip]->nb[2];
            }
        }
        for (int32_t e : pred) {
            if (slots[e] < g.n_slots) {
                continue; // cached (a slot >= n_slots is empty or a zero slot of a CPU miss)
            }
            if ((int32_t) pf_fills.size() >= prefetch->budget()) {
                break;
            }
            if (pf_expert_bytes > 0 && ggml_h2d_budget_take(GGML_H2D_CLASS_EXPERT_PREFETCH, pf_expert_bytes, pf_expert_bytes) == 0) {
                break;
            }
            const int32_t s = lru.victim_keep(ci, keep);
            if (s < 0) {
                break;
            }
            if (lru.key_of[s] >= 0) {
                lru.slot_map[lru.key_layer(lru.key_of[s])][lru.key_expert(lru.key_of[s])] = lru.empty;
            } else {
                lru.n_filled++;
            }
            const int32_t key = lru.make_key(cn, e);
            lru.key_of[s] = key;
            slots[e]      = s;
            lru.move(s, lru.class_of(key));
            pf_fills.push_back({ e, s });
            pf_experts.push_back(e);
        }
        if (pf_fills.empty()) {
            return;
        }
        std::vector<llama_moe_prefetch::job> jobs;
        const layer & ln = layers[nl];
        for (size_t ip = 0; ip < ln.experts.size(); ++ip) {
            const ggml_tensor * w    = ln.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
            const size_t expert_size = bank->nb[2];
            for (size_t i = 0; i < pf_fills.size();) {
                size_t n = 1;
                while (w->nb[2] == expert_size && i + n < pf_fills.size() && pf_fills[i + n].expert == pf_fills[i].expert + (int32_t) n &&
                        pf_fills[i + n].slot == pf_fills[i].slot + (int32_t) n) {
                    n++;
                }
                jobs.push_back({ bank, (const uint8_t *) w->data + pf_fills[i].expert*w->nb[2], pf_fills[i].slot*expert_size, n*expert_size });
                i += n;
            }
        }
        prefetch->n_prefetched += pf_fills.size();
        prefetch->mark(cn, pf_experts);
        prefetch->submit(std::move(jobs));
    }

    // fork (SURGE-cache, round admission): see round_on. Runs at the first lookup of a window, when the device has
    // finished the previous window (copy() synchronizes before it reads the ids), so the banks can be written.
    void run_rounds() {
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            std::vector<int32_t> & cand = round_cand[ig];
            if (g.n_slots == 0 || cand.empty()) {
                round_backlog[ig] = 0;
                cand.clear();
                continue;
            }
            moe_cache_lru & lru = g.lru;
            auto crf_now = [&](int32_t key) { return lru.decayed_crf(lru.key_layer(key), key); };
            std::vector<std::pair<float, int32_t>> rank;
            rank.reserve(cand.size());
            for (int32_t key : cand) {
                if (lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] >= lru.n_slots) {
                    rank.push_back({ crf_now(key), key });
                }
            }
            cand.clear();
            // hottest first; ties by key, so the order does not depend on the order of the lookups
            std::sort(rank.begin(), rank.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            const int32_t budget = round_backlog[ig] ? round_swaps*round_boost : round_swaps;
            // nothing is selected during a round: a fresh generation clears is_selected() for every slot
            if (++lru.seen_gen == 0) {
                std::fill(lru.seen.begin(), lru.seen.end(), 0);
                lru.seen_gen = 1;
            }
            ggml_backend_t backend = devices[g.id].backend;
            int32_t n_swap = 0;
            size_t  i = 0;
            for (; i < rank.size() && n_swap < budget; ++i) {
                const int32_t key = rank[i].second;
                const int32_t s   = lru.victim(lru.key_layer(key));
                const int32_t old = lru.key_of[s];
                if (old >= 0 && crf_now(old) + pair_margin >= rank[i].first) {
                    break; // the coldest cached expert is at least as hot: so is every later candidate's victim
                }
                if (old >= 0) {
                    lru.slot_map[lru.key_layer(old)][lru.key_expert(old)] = lru.empty;
                } else {
                    lru.n_filled++;
                }
                const int32_t il = lru.key_layer(key);
                const int32_t e  = lru.key_expert(key);
                lru.key_of[s]       = key;
                lru.slot_map[il][e] = s;
                lru.move(s, lru.class_of(key));
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    if (ram_tier != nullptr) {
                        ram_tier_upload_expert(backend, bank, w, e, s, true);
                    } else {
                        const uint8_t * src = nvme ? host_src(w, e*w->nb[2], bank->nb[2]) : (const uint8_t *) w->data + e*w->nb[2];
                        ggml_backend_tensor_set_async(backend, bank, src, s*bank->nb[2], bank->nb[2]);
                    }
                    stats_small.bytes += bank->nb[2];
                }
                n_swap++;
                prior_dirty_all = true; // [CACHE-PRIOR] out-of-band admission: re-derive the bonuses before the next compute
            }
            // a backlog: the budget ran out while the next candidate would still have beaten the coldest slot
            bool backlog = false;
            if (n_swap == budget && i < rank.size()) {
                const int32_t s   = lru.victim(lru.key_layer(rank[i].second));
                const int32_t old = lru.key_of[s];
                backlog = old < 0 || crf_now(old) + pair_margin < rank[i].first;
            }
            round_backlog[ig] = backlog ? 1 : 0;
            round_n++;
            round_n_swaps   += n_swap;
            round_n_backlog += backlog ? 1 : 0;
        }
        if (++round_gen == 0) {
            std::fill(round_mark.begin(), round_mark.end(), 0);
            round_gen = 1;
        }
    }

    // fork (PLOAN): the VMM buffer type of the one device that holds banks and its page calls; else PLOAN stays off
    void ploan_init() {
        const device * one = nullptr;
        int n_dev = 0;
        for (const device & d : devices) {
            if (d.ctx) {
                one = &d;
                n_dev++;
            }
        }
        ggml_backend_dev_t dev = one ? ggml_backend_get_device(one->backend) : nullptr;
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto get_buft = reg ? (elastic_buft_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_buffer_type") : nullptr;
        el_set    = reg ? (elastic_set_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_set_ranges") : nullptr;
        el_mapped = reg ? (elastic_mapped_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_mapped") : nullptr;
        buft_elastic = n_dev == 1 && get_buft && el_set && el_mapped ? get_buft(dev) : nullptr;
        if (buft_elastic) {
            LLAMA_LOG_WARN("%s: [PLOAN] on: MoE cache banks in a VMM buffer; a streamed prompt keeps a mapped prefix of each bank\n", __func__);
        } else {
            LLAMA_LOG_WARN("%s: [PLOAN] off: needs one CUDA device with VMM for the banks (%d devices hold banks)\n", __func__, n_dev);
        }
    }

    // fork (PLOAN): the banks of d in a VMM buffer; false (logged once): the caller takes the plain buffer type
    bool alloc_elastic(device & d) {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), buft_elastic);
        d.elastic = buf != nullptr;
        if (!buf) {
            if (!elastic_warned) {
                elastic_warned = true;
                LLAMA_LOG_WARN("%s: [PLOAN] the VMM banks did not allocate: plain banks (prompts lend the whole cache)\n", __func__);
            }
            return false;
        }
        d.buf.reset(buf);
        return true;
    }

    // fork (PLOAN): bytes of one slot of a group (all its banks)
    static size_t slot_bytes(const group & g) {
        size_t res = 0;
        for (const ggml_tensor * t : g.ref) {
            res += t->nb[1]*t->ne[1];
        }
        return res;
    }

    size_t suspend_locked() {
        size_t freed = 0;
        for (device & d : devices) {
            if (!d.buf || !d.ctx) {
                continue;
            }
            // fork (PLOAN): a partial loan frees the pages it kept mapped
            // fork (ING-S1): so do armed tail slots: the retired ones hold no pages
            freed += (is_partial || kvtail.armed()) && d.elastic ? el_mapped(d.buf.get()) : ggml_backend_buffer_get_size(d.buf.get());
            d.buf.reset();
            for (ggml_tensor * t = ggml_get_first_tensor(d.ctx.get()); t; t = ggml_get_next_tensor(d.ctx.get(), t)) {
                t->data   = nullptr;
                t->buffer = nullptr;
            }
        }
        is_suspended = true;
        is_partial   = false;
        sd_group_on.clear();
        for (group & g : groups) {
            g.clear_verify_vstage();
        }
        return freed;
    }

    size_t suspend_keep(size_t keep_bytes) {
        // Blocker #7: cancel & materialize any rolled-back verify borrows BEFORE selecting retained ranges!
        og_exact_verify_cancel_all();
        device * one = nullptr;
        int n_dev = 0;
        for (device & d : devices) {
            if (d.ctx) {
                one = &d;
                n_dev++;
            }
        }
        if (keep_bytes == 0 || n_dev != 1 || !one->buf || !one->elastic || !el_set || !el_mapped) {
            return suspend();
        }
        nowait_drain(); // no background copy into the banks while the streamer reads them
        if (prefetch) {
            prefetch->wait();
        }
        const og_guard og_lock = og_hold(true); // fork (ONEGRAPH): no-op unless on
        if (is_suspended) {
            return 0;
        }
        pp_fill_discard_pending();
        // each group keeps the same share of its slots, about keep_bytes in all
        size_t all = 0;
        for (const group & g : groups) {
            all += (size_t) g.n_slots*slot_bytes(g);
        }
        const double f = all > 0 ? std::min(1.0, (double) keep_bytes/all) : 0.0;
        keep_n.assign(groups.size(), 0);
        std::vector<size_t> off, len;
        const char * base = (const char *) ggml_backend_buffer_get_base(one->buf.get());
        int32_t n_kept = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            keep_n[ig] = std::min(g.n_slots, (int32_t) (f*g.n_slots));
            if (kvtail.armed()) {
                keep_n[ig] = std::min(keep_n[ig], kvtail.groups[ig].n_live); // fork (ING-S1c): retired slots hold no pages
            }
            n_kept += keep_n[ig];
            for (const ggml_tensor * bank : g.banks) {
                off.push_back((size_t) ((const char *) bank->data - base));
                len.push_back((size_t) keep_n[ig]*bank->nb[2]);
            }
        }
        const size_t before = el_mapped(one->buf.get());
        if (n_kept == 0 || !el_set(one->buf.get(), off.data(), len.data(), (int) off.size())) {
            keep_n.clear();
            return suspend_locked();
        }
        if (kvtail.armed()) {
            const size_t n = ++kvtail_n_ploan_keep;
            LLAMA_LOG_WARN("%s: [KVTAIL] PLOAN-KEEP: partial loan of an armed tail keeps live slots only, %d slots (%zu times)\n",
                    __func__, n_kept, n);
        }
        // the banks keep their pointers and the kept slots their experts; readers see the cache suspended
        is_suspended = true;
        is_partial   = true;
        return before - el_mapped(one->buf.get());
    }

    size_t kept_bytes() const {
        size_t res = 0;
        for (const device & d : devices) {
            res += is_partial && d.buf && d.elastic ? el_mapped(d.buf.get()) : 0;
        }
        return res;
    }

    const int32_t * kept_slots(const ggml_tensor * w, ggml_tensor ** bank, int32_t * n_keep) const {
        if (!is_partial) {
            return nullptr;
        }
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return nullptr;
        }
        const binding & b = it->second;
        const int32_t ig = layers[b.il].ig;
        if (ig < 0 || ig >= (int32_t) keep_n.size() || keep_n[ig] <= 0 || groups[ig].lru.slot_map[b.il] == nullptr) {
            return nullptr;
        }
        *bank   = groups[ig].banks[b.ip];
        *n_keep = keep_n[ig];
        return groups[ig].lru.slot_map[b.il];
    }

    size_t suspend() {
        // Blocker #7: explicitly cancel any outstanding verify transactions before full suspension.
        og_exact_verify_cancel_all();
        if (ploan_on && is_suspended && !is_partial) { // port: PLOAN only, off = the cand base's path
            return 0;
        }
        nowait_drain(); // fork (INKMISS): no background copy into banks about to be freed
        if (prefetch) {
            prefetch->wait();
        }
        const og_guard og_lock = og_hold(true); // fork (ONEGRAPH): no-op unless on
        if (ploan_on && is_suspended && !is_partial) {
            return 0;
        }
        pp_fill_discard_pending();
        return suspend_locked();
    }

    // debug: read every filled slot of every bank back and compare it with the expert's bytes in host memory
    size_t debug_check_slots(size_t * n_checked) {
        *n_checked = 0;
        size_t bad = 0;
        if (is_suspended || ep2 || tsplit) {
            return 0;
        }
        std::vector<uint8_t> got;
        for (group & g : groups) {
            for (int32_t s = 0; s < g.n_slots; ++s) {
                const int32_t key = g.lru.key_of[s];
                if (key < 0) {
                    continue;
                }
                const layer & l = layers[g.lru.key_layer(key)];
                const int32_t e = g.lru.key_expert(key);
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w = l.experts[ip];
                    if (!w->buffer || !ggml_backend_buffer_is_host(w->buffer)) {
                        continue;
                    }
                    const size_t n = g.banks[ip]->nb[2];
                    got.resize(n);
                    ggml_backend_tensor_get(g.banks[ip], got.data(), (size_t) s * n, n);
                    bad += memcmp(got.data(), (const uint8_t *) w->data + (size_t) e * w->nb[2], n) != 0;
                    ++*n_checked;
                }
            }
        }
        return bad;
    }

    // ---- fork (ING-S1, LLAMA_MOE_KVTAIL): tail slots, see llama-moe-kvtail.h ----

    void kvtail_init() {
        if (!kvtail_ploan_ok()) {
            // LLAMA_INK_PLOAN keeps its own mapped prefix of the VMM banks: kvtail_arm() refuses
            if (kvtail_on) {
                LLAMA_LOG_WARN("%s: [KVTAIL] off: not with LLAMA_INK_PLOAN=1\n", __func__);
            }
            return;
        }
        const device * one = nullptr;
        int n_dev = 0;
        for (const device & d : devices) {
            if (d.ctx) {
                one = &d;
                n_dev++;
            }
        }
        ggml_backend_dev_t dev = one ? ggml_backend_get_device(one->backend) : nullptr;
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto get_buft = reg ? (elastic_buft_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_buffer_type") : nullptr;
        el_set    = reg ? (elastic_set_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_set_ranges") : nullptr;
        el_mapped = reg ? (elastic_mapped_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_mapped") : nullptr;
        el_page   = reg ? (elastic_page_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_page") : nullptr;
        el_first  = reg ? (elastic_first_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_first_ranges") : nullptr;
        el_solid  = reg ? (elastic_first_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_elastic_solid_ranges") : nullptr;
        const bool og_ok = !kvtail_blocks_og || !llama_moe_og::requested();
        const bool ok = n_dev == 1 && !tsplit && !ep2 && get_buft && el_set && el_mapped && el_page && el_first && og_ok && trace == nullptr;
        // fork (ING-S1c): with PLOAN on (LLAMA_MOE_KVTAIL_PLOAN) a refusal here keeps PLOAN's own VMM banks
        buft_elastic = ok ? get_buft(dev) : ploan_on ? buft_elastic : nullptr;
        kvtail_ok    = ok && buft_elastic != nullptr;
        if (!kvtail_ok && ploan_on) {
            LLAMA_LOG_WARN("%s: [KVTAIL] off: needs one CUDA device with VMM for the banks, no trace (%d devices hold banks); "
                           "LLAMA_INK_PLOAN keeps its own banks\n", __func__, n_dev);
        } else if (kvtail_ok) {
            LLAMA_LOG_INFO("%s: [KV-MOE-LEND] MoE cache VMM banks ready (%s; LLAMA_KV_MOE_LEND=0 off)\n",
                    __func__, kvtail_on ? "LLAMA_MOE_KVTAIL=1" : "on-demand KV lending");
        } else if (kvtail_on) {
            LLAMA_LOG_WARN("%s: [KVTAIL] off: needs one CUDA device with VMM for the banks, no ONEGRAPH, no trace (%d devices hold banks)\n", __func__, n_dev);
        } else {
            LLAMA_LOG_INFO("%s: [KV-MOE-LEND] VMM banks unavailable (%d device(s), tsplit=%d, ep2=%d, vmm=%d): lending disabled cleanly\n",
                    __func__, n_dev, tsplit ? 1 : 0, ep2 ? 1 : 0, (get_buft && dev && get_buft(dev) != nullptr) ? 1 : 0);
        }
    }

    // the one device whose VMM banks hold the tail slots, nullptr if there is none now
    device * kvtail_device() {
        device * one = nullptr;
        int n_dev = 0;
        for (device & d : devices) {
            if (d.ctx) {
                one = &d;
                n_dev++;
            }
        }
        return n_dev == 1 && one->buf && one->elastic && el_set && el_mapped && el_page ? one : nullptr;
    }

    // every slot is live again in the LRU (the caller rebuilds or maps the banks whole)
    void kvtail_disarm() {
        prior_dirty_all = true; // [CACHE-PRIOR] tail slots change residency: re-derive every layer's bonus before the next compute
        if (!kvtail.armed()) {
            return;
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            groups[ig].verify_pre_snap.valid = false;
            for (int32_t s = groups[ig].n_slots - 1; s >= kvtail.groups[ig].n_live; --s) {
                llama_moe_kvtail_revive(groups[ig].lru, s);
            }
            if (groups[ig].lru.arc_enabled) {
                groups[ig].lru.arc_sync_lengths_force();
            }
        }
        kvtail.clear();
        kvtail_pre      = false;
        kvtail_pre_live = 0;
    }

    // fork (ING-S1c item 1, LLAMA_MOE_KVTAIL_HEADROOM=1): on a suspended cache right after a resize() to more than fits
    // (the cap): the banks have that many slots, but only the slots a cache of live_bytes would have are live, the rest
    // start retired and the floor is the share of floor_bytes, as kvtail_arm() sets it. The resume then maps only the
    // live ranges (offsets planned the way the VMM allocation lays out the banks: one buffer, tensors in context order at
    // the buffer type's alignment, views skipped), and kvtail_grow() can later map slots past the refill size with no
    // refill. false: not possible here, nothing changed (the caller resizes to live_bytes).
    bool kvtail_prearm(size_t floor_bytes, size_t live_bytes_want) {
        prior_dirty_all = true; // [CACHE-PRIOR] tail slots change residency: re-derive every layer's bonus before the next compute
        if (!kvtail_on || !kvtail_headroom || !kvtail_ok || !kvtail_ploan_ok() || og_any() || trace != nullptr || !is_suspended || is_partial ||
                kvtail.armed() || groups.empty() || !buft_elastic || !el_first || !el_page || !el_set || !el_mapped) {
            return false;
        }
        device * one = nullptr;
        int n_dev = 0;
        for (device & d : devices) {
            if (d.ctx) {
                one = &d;
                n_dev++;
            }
        }
        const size_t cur = bank_bytes();
        if (n_dev != 1 || one->buf || live_bytes_want >= cur || floor_bytes >= live_bytes_want) {
            return false;
        }
        // offsets as the default allocator lays the context out (llama_moe_kvtail_plan_offsets, tested on the CPU)
        std::vector<const ggml_tensor *> ts;
        std::vector<size_t> sz, offs;
        for (ggml_tensor * t = ggml_get_first_tensor(one->ctx.get()); t; t = ggml_get_next_tensor(one->ctx.get(), t)) {
            ts.push_back(t);
            sz.push_back(t->view_src == nullptr && t->data == nullptr ? ggml_backend_buft_get_alloc_size(buft_elastic, t) : 0);
        }
        if (!llama_moe_kvtail_plan_offsets(sz, ggml_backend_buft_get_alignment(buft_elastic), ggml_backend_buft_get_max_size(buft_elastic), offs)) {
            return false; // several buffers: no single offset space
        }
        std::unordered_map<const ggml_tensor *, size_t> plan;
        for (size_t i = 0; i < ts.size(); ++i) {
            if (sz[i] > 0) {
                plan[ts[i]] = offs[i];
            }
        }
        llama_moe_kvtail t;
        t.page = size_t(2) << 20; // provisional (the usual VMM granularity): the buffer's own page replaces it at the resume
        bool any = false;
        for (const group & g : groups) {
            llama_moe_kvtail_group tg;
            tg.n_slots = g.n_slots;
            tg.n_pad   = n_zero + n_stage + n_pf + 1;
            if (g.n_slots > 0) {
                auto count = [&](size_t bytes) { // the slots a cache of `bytes` gives this group (its share, as resize())
                    return llama_moe_kvtail_count_slots(bytes, cur, n_expert_used, g.n_slots,
                                                        [&](int32_t n) { return group_bytes(g, n); });
                };
                tg.n_floor = count(floor_bytes);
                tg.n_live  = std::max(tg.n_floor, count(live_bytes_want));
                for (const ggml_tensor * bank : g.banks) {
                    const auto it = plan.find(bank);
                    if (it == plan.end()) {
                        return false;
                    }
                    tg.banks.push_back({ it->second, (size_t) bank->nb[2] });
                    // the same row/alloc padding past the bank kvtail_arm() maps (the planned size is the alloc size)
                    const size_t nbytes = ggml_nbytes(bank);
                    const size_t alloc  = ggml_backend_buft_get_alloc_size(buft_elastic, bank);
                    tg.bank_pad.push_back(alloc > nbytes ? alloc - nbytes : 0);
                }
                any = any || tg.n_live < g.n_slots;
            }
            t.groups.push_back(std::move(tg));
        }
        if (!any) {
            return false;
        }
        og_exact_verify_cancel_all();
        const og_guard og_lock = og_hold(true);
        int32_t n_moved = 0, n_lost = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            groups[ig].verify_pre_snap.valid = false;
            moe_cache_lru & lru = groups[ig].lru;
            // the experts resize(want) would have kept (lowest eviction score, its formula) go below n_live first: the
            // resize to the cap laid the slots out by key, so the retire would otherwise drop the highest layers
            std::vector<double> score(groups[ig].n_slots, 0.0);
            for (int32_t s = 0; s < groups[ig].n_slots; ++s) {
                const int32_t key = lru.key_of[s];
                if (key >= 0 && lru.list_of[s] >= 0) {
                    const int64_t age = lru.clock[lru.key_layer(key)] - lru.last_use[key];
                    score[s] = std::ldexp((double) age, -(int) lru.list_of[s]);
                }
            }
            n_moved += llama_moe_kvtail_keep_best(lru, t.groups[ig].n_live, groups[ig].n_slots, score);
            for (int32_t s = groups[ig].n_slots - 1; s >= t.groups[ig].n_live; --s) {
                n_lost += lru.key_of[s] >= 0 ? 1 : 0;
                llama_moe_kvtail_retire(lru, s); // a colder expert the resize kept there becomes a miss
            }
            if (lru.arc_enabled) {
                lru.arc_sync_lengths_force();
            }
        }
        kvtail          = std::move(t);
        kvtail_pre      = true;
        kvtail_pre_live = live_bytes();
        LLAMA_LOG_WARN("%s: [KVTAIL] HEADROOM: banks of %.0f MiB, %.0f MiB live, floor %.0f MiB: the rest maps as VRAM frees "
                       "(%d hot experts moved below the live count, %d colder ones dropped)\n", __func__,
                cur/1048576.0, live_bytes()/1048576.0, floor_bytes/1048576.0, n_moved, n_lost);
        return true;
    }

    // the slots above the counts a cache of floor_bytes would have become tail slots; false: none, or not possible here
    bool kvtail_arm(size_t floor_bytes) {
        prior_dirty_all = true; // [CACHE-PRIOR] tail slots change residency: re-derive every layer's bonus before the next compute
        if (kvtail.armed()) {
            return true; // same banks as when it was armed (a resize disarms)
        }
        const bool kvtail_allow = kvtail_on || kv_lend_on;
        const bool og_ok = !kvtail_blocks_og || !og_any();
        device * one = kvtail_allow && kvtail_ploan_ok() && (!ploan_on || kvtail_ok) && og_ok && !tsplit && !ep2 &&
                trace == nullptr && !is_suspended && !groups.empty() ? kvtail_device() : nullptr;
        const size_t cur = bank_bytes();
        if (one == nullptr || floor_bytes >= cur) {
            return false;
        }
        llama_moe_kvtail t;
        t.page = el_page(one->buf.get());
        if (t.page == 0) {
            return false;
        }
        const char * base = (const char *) ggml_backend_buffer_get_base(one->buf.get());
        bool any = false;
        for (const group & g : groups) {
            llama_moe_kvtail_group tg;
            tg.n_slots = g.n_slots;
            tg.n_live  = g.n_slots;
            tg.n_pad   = n_zero + n_stage + n_pf + 1;
            if (g.n_slots > 0) {
                // the share of floor_bytes this group has now, as resize() would give it
                const size_t budget = (size_t) ((double) floor_bytes*group_bytes(g, g.n_slots)/cur);
                int32_t n = std::min(g.n_slots, n_expert_used);
                while (n < g.n_slots && group_bytes(g, n + 1) <= budget) {
                    n++;
                }
                tg.n_floor = n;
                for (const ggml_tensor * bank : g.banks) {
                    const size_t nbytes = ggml_nbytes(bank);
                    const size_t alloc  = ggml_backend_buffer_get_alloc_size(one->buf.get(), bank);
                    tg.banks.push_back({ (size_t) ((const char *) bank->data - base), (size_t) bank->nb[2] });
                    tg.bank_pad.push_back(alloc > nbytes ? alloc - nbytes : 0);
                }
                any = any || n < g.n_slots;
            }
            t.groups.push_back(std::move(tg));
        }
        if (!any) {
            return false;
        }
        if (ux.floor_tokens > 0) { // the slots that stay when the lent ones have gone back
            std::vector<int32_t> n;
            for (const auto & tg : t.groups) {
                n.push_back(tg.n_floor);
            }
            if (apply_slot_floor(n, [&](const group & g, int32_t slots) { return group_bytes(g, slots); }, "for the part that is not lent")) {
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    t.groups[ig].n_floor = std::min(n[ig], t.groups[ig].n_slots);
                }
            }
        }
        kvtail = std::move(t);
        LLAMA_LOG_WARN("%s: [KVTAIL] ENGAGED: %.0f of %.0f MiB of the MoE cache are tail slots (floor %.0f MiB, %zu KiB pages)\n", __func__,
                kvtail.droppable()/1048576.0, cur/1048576.0, floor_bytes/1048576.0, kvtail.page/1024);
        return true;
    }

    // policy of a give-back: group g keeps slots [0, n_keep) and loses [n_keep, n_live). The hottest experts of the
    // slots that go (by decayed use count, at most kvtail_hot) replace the experts victim() would evict first among the
    // slots that stay, while they are hotter than those. Each moved expert is one synchronous upload from its host copy
    // (LLAMA_MOE_KVTAIL_D2D=1: one device copy from the slot that goes, one sync per call).
    void kvtail_keep_hot(group & g, int32_t n_keep, int32_t n_live) {
        moe_cache_lru & lru = g.lru;
        if (kvtail_hot <= 0 || nvme != nullptr || ram_tier != nullptr || n_keep <= 0) {
            return; // (the RAM tier of LLAMA_MOE_NVME_TIER reads through its own batches: no moves there)
        }
        auto heat = [&](int32_t key) { return lru.decayed_crf(lru.key_layer(key), key); };
        ggml_backend_t be  = devices[g.id].backend;
        const bool     d2d = kvtail_d2d && be != nullptr;
        std::vector<std::pair<float, int32_t>> hot; // (heat, slot)
        for (int32_t s = n_keep; s < n_live; ++s) {
            if (lru.key_of[s] >= 0) {
                hot.push_back({ heat(lru.key_of[s]), s });
            }
        }
        std::sort(hot.begin(), hot.end(), [](const auto & a, const auto & b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
        hot.resize(std::min(hot.size(), (size_t) kvtail_hot));
        for (const auto & h : hot) {
            const int32_t s   = h.second;
            const int32_t key = lru.key_of[s];
            // the coldest slot that stays (no plan is running: layer -1 selects nothing)
            const int32_t v = lru.victim_keep(-1, [&](int32_t q) { return q >= n_keep || lru.is_busy(q); });
            if (v < 0) {
                break;
            }
            const int32_t old = lru.key_of[v];
            if (old >= 0 && heat(old) >= h.first) {
                break; // the rest of the list is colder still
            }
            if (old >= 0) {
                lru.slot_map[lru.key_layer(old)][lru.key_expert(old)] = lru.empty;
            } else {
                lru.n_filled++;
            }
            const int32_t il = lru.key_layer(key);
            const int32_t e  = lru.key_expert(key);
            const int dst_cls = lru.arc_enabled
                    ? (lru.list_of[s] == moe_cache_lru::ARC_LIST_T2 ? moe_cache_lru::ARC_LIST_T2 : moe_cache_lru::ARC_LIST_T1)
                    : lru.class_of(key);
            if (lru.arc_enabled && (size_t) v < lru.arc_is_scan_slot.size() && (size_t) s < lru.arc_is_scan_slot.size()) {
                lru.arc_is_scan_slot[v] = lru.arc_is_scan_slot[s];
            }
            lru.key_of[v] = key;
            lru.slot_map[il][e] = v;
            lru.move(v, dst_cls);
            lru.key_of[s] = -1; // the old slot is unused now; the caller retires it
            lru.n_filled--;
            const layer & l = layers[il];
            for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                const ggml_tensor * w    = l.experts[ip];
                ggml_tensor       * bank = g.banks[ip];
                if (d2d) {
                    // slot s is still mapped here: the caller retires and unmaps it after this returns
                    ggml_reset(ctx_views.get());
                    ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], 1, bank->nb[1], bank->nb[2], s*bank->nb[2]);
                    ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], 1, bank->nb[1], bank->nb[2], v*bank->nb[2]);
                    ggml_backend_view_init(src_view);
                    ggml_backend_view_init(dst_view);
                    ggml_backend_tensor_copy_async(be, be, src_view, dst_view);
                } else {
                    ggml_backend_tensor_set(bank, (const uint8_t *) w->data + e*w->nb[2], v*bank->nb[2], bank->nb[2]);
                }
            }
            kvtail_n_moved++;
            kvtail_n_moved_d2d += d2d ? 1 : 0;
        }
        if (d2d) {
            ggml_backend_synchronize(be); // every move lands before the retired pages are unmapped
            if (!kvtail_d2d_logged && kvtail_n_moved_d2d > 0) {
                kvtail_d2d_logged = true; // runtime engagement marker (the exit stats line may be lost on a slow shutdown)
                LLAMA_LOG_INFO("llama_moe_cache: [KVTAIL] D2D engaged: first hot moves done as device copies (%zu)\n", kvtail_n_moved_d2d);
            }
        }
    }

    // give back at least `bytes` (as far as the floor allows): returns the bytes unmapped
    size_t kvtail_drop(size_t bytes, bool * needs_graph_reset = nullptr) {
        if (needs_graph_reset != nullptr) {
            *needs_graph_reset = false;
        }
        prior_dirty_all = true; // [CACHE-PRIOR] tail slots change residency: re-derive every layer's bonus before the next compute
        device * one = kvtail.armed() && !is_suspended && bytes > 0 ? kvtail_device() : nullptr;
        if (one == nullptr) {
            return 0;
        }
        std::vector<int32_t> out;
        kvtail.plan_drop(bytes, out);
        const std::vector<int32_t> live = kvtail.live();
        if (out == live) {
            return 0;
        }
        nowait_drain(); // no background copy into a slot that goes
        if (prefetch) {
            prefetch->wait();
        }
        // Cancel any pending ONEGRAPH verify transactions before retiring tail slots so no rollback
        // can ever restore a retired slot into slot_map or list_of.
        og_exact_verify_cancel_all();
        const og_guard og_lock = og_hold(true);
        pp_fill_discard_pending();
        bool graph_reset = false;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            groups[ig].verify_pre_snap.valid = false;
            int64_t ep_lim = 0;
            for (int32_t il : groups[ig].layers) {
                if (layers[il].slot_map != nullptr) {
                    const int64_t lim = ep2 ? (layers[il].slot_map->ne[1] + 1) / 2 : layers[il].slot_map->ne[1];
                    ep_lim = std::max(ep_lim, lim);
                }
            }
            if (llama_kv_moe_lend_needs_graph_reset(live[ig], out[ig], max_batch, n_expert_used, ep_lim)) {
                graph_reset = true;
            }
            kvtail_keep_hot(groups[ig], out[ig], live[ig]);
            for (int32_t s = live[ig] - 1; s >= out[ig]; --s) {
                kvtail_n_retired += groups[ig].lru.key_of[s] >= 0 ? 1 : 0;
                llama_moe_kvtail_retire(groups[ig].lru, s); // the expert reads as a miss from the next lookup on
            }
            if (groups[ig].lru.arc_enabled) {
                groups[ig].lru.arc_sync_lengths_force();
            }
        }
        // only unmaps: set_ranges synchronizes the device first, so no kernel or upload in flight touches the pages
        std::vector<size_t> off, len;
        kvtail.ranges(out, off, len);
        const size_t before = el_mapped(one->buf.get());
        const bool unmap_ok = el_set(one->buf.get(), off.data(), len.data(), (int) off.size());
        GGML_ASSERT(unmap_ok && "kvtail_drop: unmap-only VMM set_ranges failed");
        kvtail.set_live(out);
        kvtail_n_drop++;
        if (needs_graph_reset != nullptr) {
            *needs_graph_reset = graph_reset;
        }
        const size_t after = el_mapped(one->buf.get());
        return before > after ? before - after : 0;
    }

    // a whole-cache loan (suspended) the KV grew into during the prompt: the tail slots its records now hold are retired
    // before the resume maps the banks again, so that the live ranges fit in `free` less `margin` (as far as the floor
    // allows; llama_moe_kvtail::plan_resume_fit). Nothing is mapped while suspended: only the slot accounting changes (the
    // retired slots' experts read as misses and the resume uploads the live slots only). Returns the bytes the resume
    // will map less.
    size_t kvtail_fit_suspended(size_t free, size_t margin) {
        if (!kvtail.armed() || !is_suspended || is_partial) {
            return 0;
        }
        const size_t live_b = kvtail.mapped();
        std::vector<int32_t> out;
        if (!kvtail.plan_resume_fit(free, margin, out)) {
            return 0;
        }
        const std::vector<int32_t> live = kvtail.live();
        prior_dirty_all = true; // [CACHE-PRIOR] tail slots change residency: re-derive every layer's bonus before the next compute
        og_exact_verify_cancel_all();
        const og_guard og_lock = og_hold(true);
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            groups[ig].verify_pre_snap.valid = false;
            for (int32_t s = live[ig] - 1; s >= out[ig]; --s) {
                kvtail_n_retired += groups[ig].lru.key_of[s] >= 0 ? 1 : 0;
                llama_moe_kvtail_retire(groups[ig].lru, s);
            }
            if (groups[ig].lru.arc_enabled) {
                groups[ig].lru.arc_sync_lengths_force();
            }
        }
        kvtail.set_live(out);
        kvtail_n_drop++;
        const size_t after = kvtail.mapped();
        return live_b > after ? live_b - after : 0;
    }

    // map retired slots again within `bytes`: returns the bytes mapped (0: none fit, or the map failed and nothing changed)
    size_t kvtail_grow(size_t bytes) {
        prior_dirty_all = true; // [CACHE-PRIOR] tail slots change residency: re-derive every layer's bonus before the next compute
        device * one = kvtail.armed() && !is_suspended ? kvtail_device() : nullptr;
        if (one == nullptr) {
            return 0;
        }
        std::vector<int32_t> out;
        kvtail.plan_grow(bytes, out);
        const std::vector<int32_t> live = kvtail.live();
        if (out == live) {
            return 0;
        }
        std::vector<size_t> off, len;
        kvtail.ranges(out, off, len);
        const size_t before = el_mapped(one->buf.get());
        if (!el_set(one->buf.get(), off.data(), len.data(), (int) off.size())) {
            return 0;
        }
        og_exact_verify_cancel_all();
        const og_guard og_lock = og_hold(true);
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            groups[ig].verify_pre_snap.valid = false;
            for (int32_t s = out[ig] - 1; s >= live[ig]; --s) {
                llama_moe_kvtail_revive(groups[ig].lru, s); // unused: the next misses fill it before anything is evicted
            }
            if (groups[ig].lru.arc_enabled) {
                groups[ig].lru.arc_sync_lengths_force();
            }
        }
        kvtail.set_live(out);
        kvtail_n_grow++;
        if (kvtail_pre_live > 0 && live_bytes() > kvtail_pre_live) {
            // fork (ING-S1c item 1): HEADROOM's own gain: a take-again past the size the refill mapped (no refill)
            const size_t n = ++kvtail_n_past;
            LLAMA_LOG_WARN("%s: [KVTAIL] HEADROOM-GROW: %.0f MiB live, past the refill's %.0f MiB with no refill (%zu times)\n", __func__,
                    live_bytes()/1048576.0, kvtail_pre_live/1048576.0, n);
        }
        return el_mapped(one->buf.get()) - before;
    }

    // bank bytes in use: without the retired tail slots
    size_t live_bytes() const {
        if (!kvtail.armed()) {
            return bank_bytes();
        }
        size_t res = 0;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            res += groups[ig].n_slots > 0 ? group_bytes(groups[ig], kvtail.groups[ig].n_live) : 0;
        }
        return res;
    }

    // fork (CACHELOAN): bytes of the banks of a group with n slots
    size_t group_bytes(const group & g, int32_t n) const {
        const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
        size_t res = 0;
        for (size_t ip = 0; ip < g.ref.size(); ++ip) {
            res += GGML_PAD(g.slot_bytes[ip]*(n + n_zero + n_stage + n_pf + 1), alignment); // [INKTSPLIT] per card under the split
        }
        if (ep2 && !g.ref.empty()) {
            res += GGML_PAD((size_t) (g.max_n_expert + (g.has_bucket_split ? 1 : 0)) * sizeof(int32_t), alignment);
        }
        return res;
    }

    size_t bank_bytes() const {
        size_t res = 0;
        for (const group & g : groups) {
            res += g.n_slots > 0 ? group_bytes(g, g.n_slots) : 0;
        }
        return res;
    }

    // [slot floor] LLAMA_MOE_CACHE_SLOT_FLOOR=1: llama_moe_cache_slot_floor for the groups of each device, n = slots per group
    template<typename F>
    bool apply_slot_floor(std::vector<int32_t> & n, F && bytes, const char * when) const {
        if (ux.floor_tokens <= 0 || ep2) {
            return false;
        }
        bool changed = false;
        for (int32_t id = 0; id < (int32_t) devices.size(); ++id) {
            std::vector<llama_moe_cache_floor_group> fg;
            std::vector<size_t> at;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                const group & g = groups[ig];
                if (g.id != id || g.ref.empty()) {
                    continue;
                }
                const int32_t n_expert = g.max_n_expert;
                const int32_t n_lookup = n_expert + (g.has_bucket_split ? 1 : 0); // the rows of the slot map
                fg.push_back({ n[ig], llama_moe_cache_floor_slots(ux.floor_tokens, n_expert_used, n_lookup), g.max_slots_cap });
                at.push_back(ig);
            }
            const auto before = fg;
            const bool moved  = llama_moe_cache_slot_floor(fg, [&](size_t i, int32_t slots) { return (size_t) bytes(groups[at[i]], slots); });
            int32_t n_low = 0, n_raised = 0, n_given = 0;
            for (size_t i = 0; i < fg.size(); ++i) {
                n_low    += before[i].slots < before[i].floor;
                n_raised += std::max(0, fg[i].slots - before[i].slots);
                n_given  += std::max(0, before[i].slots - fg[i].slots);
                n[at[i]]  = fg[i].slots;
            }
            if (n_low > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: slot floor %s, %d tokens a round: %d of %zu groups were below it, %s (%d slots more, %d fewer elsewhere)\n",
                        when, ux.floor_tokens, n_low, fg.size(), moved ? "raised" : "the cache is too small for all of them, nothing changed", n_raised, n_given);
            }
            changed = changed || moved;
        }
        return changed;
    }

    // fork (CACHELOAN): while suspended, give each group the share of `size` it has now and keep its experts with the
    // lowest eviction score (the ones victim() would take last). The banks are rebuilt, so the views change: the graphs
    // that read them must be rebuilt. One device, no CPU share (zero slots), no trace: otherwise false and nothing changes.
    bool resize(size_t size) {
        // fork (SURGE-cache): zero slots (CPU misses) are fine under round admission: the banks are cleared on resume
        // the few-row tier keeps its zero slots through a resize: resume() clears the new banks, so they read zero again
        if (tsplit) {
            if (!tsplit_resize_logged) {
                LLAMA_LOG_INFO("%s: [INKTSPLIT] the MoE cache keeps its boot size under tensor split (no resize)\n", __func__);
                tsplit_resize_logged = true;
            }
            return false;
        }
        if (!is_suspended || (cpu_tier_on && n_zero > 0 && !round_on && !(fewrow_r > 0 && cpu_share == 0.0f)) || trace != nullptr || groups.empty() ||
                ux.slots > 0 || !ux.dev_mib.empty()) { // fork (INKCACHEUX) GS1: an explicit slot count / MiB list stays
            return false;
        }
        nowait_drain();
        // Blocker #7: clear any pending/detached verify transactions before rebuilding bank slots.
        og_exact_verify_cancel_all();
        const og_guard og_lock = og_hold(true); // fork (ONEGRAPH): no-op unless on
        pp_fill_discard_pending();
        int32_t n_dev = 0;
        for (const device & d : devices) {
            n_dev += d.ctx ? 1 : 0;
        }
        if (n_dev != 1) {
            return false;
        }
        kvtail_disarm(); // fork (ING-S1): the caller sizes whole banks from here; a no-op unless armed
        const size_t cur = bank_bytes();
        std::vector<int32_t> want(groups.size());
        bool change = false;
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            const group & g = groups[ig];
            if (g.n_slots == 0) {
                return false;
            }
            const size_t  budget    = (size_t) ((double) size*group_bytes(g, g.n_slots)/cur);
            const int32_t max_slots = g.max_slots_cap;
            int32_t n = n_expert_used;
            if (group_bytes(g, n) > budget) {
                return false;
            }
            while (n < max_slots && group_bytes(g, n + 1) <= budget) {
                n++;
            }
            want[ig] = n;
        }
        apply_slot_floor(want, [&](const group & g, int32_t n) { return group_bytes(g, n); }, "after a resize");
        if (tight_pack_on && !ep2) {
            llama_moe_cache_fill_leftover(groups, groups[0].id, size, want, [&](const group & g, int32_t n) { return group_bytes(g, n); });
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            change = change || want[ig] != groups[ig].n_slots;
        }
        if (!change) {
            return true; // fork (PLOAN): a partial loan stays, resume() refills only its dropped slots
        }
        if (is_partial) {
            suspend_locked(); // fork (PLOAN): the slots move, so the kept pages go too
        }

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            moe_cache_lru & lru = g.lru;
            const bool    was_arc    = lru.arc_enabled;
            const int32_t old_slots  = lru.n_slots;
            const int32_t old_target = lru.arc_target;
            // the filled slots in list order (classes low to high, each least recently used first) and their scores
            std::vector<std::pair<int32_t, int>> order;
            std::vector<std::pair<double, int32_t>> score;
            for (int c = 0; c < moe_cache_lru::n_class; ++c) {
                int32_t pos = 0;
                for (int32_t s = lru.head[c]; s >= 0; s = lru.next[s], ++pos) {
                    const int32_t key = lru.key_of[s];
                    if (key >= 0) {
                        order.emplace_back(key, c);
                        if (was_arc) {
                            // Preserve PFPRIOR floor > T2 MRU > T1 MRU (lower score = keep).
                            const double tier = lru.is_prior_floor(key) ? -3.0 : (c == moe_cache_lru::ARC_LIST_T2 ? -2.0 : -1.0);
                            score.push_back({ tier - (double) pos * 1e-7, key });
                        } else {
                            const int64_t age  = lru.clock[lru.key_layer(key)] - lru.last_use[key];
                            const double  base = std::ldexp((double) age, -c);
                            const double  mult = lru.is_prior_soft(key) ? (double) lru.prior_soft_mult : 1.0;
                            score.push_back({ base / mult, key });
                        }
                    }
                }
            }
            const size_t n_keep = std::min(order.size(), (size_t) want[ig]);
            std::sort(score.begin(), score.end());
            std::vector<int32_t> keep(n_keep);
            for (size_t k = 0; k < n_keep; ++k) {
                keep[k] = score[k].second;
            }
            std::sort(keep.begin(), keep.end()); // consecutive experts of a layer in consecutive slots: one upload

            std::vector<int32_t *> maps     = lru.slot_map;
            std::vector<float>     crf      = std::move(lru.crf);
            std::vector<int64_t>   last_use = std::move(lru.last_use);
            std::vector<int64_t>   clock    = std::move(lru.clock);
            lru.init((int32_t) maps.size(), lru.n_expert, want[ig]);
            if (was_arc) {
                lru.arc_target = old_slots > 0 ? std::clamp<int32_t>((int32_t) ((int64_t) old_target * want[ig] / old_slots), 0, want[ig]) : 0;
            }
            lru.slot_map = maps;
            lru.crf      = std::move(crf);
            lru.last_use = std::move(last_use);
            lru.clock    = std::move(clock);
            for (int32_t il : g.layers) {
                int32_t * slots = (int32_t *) layers[il].slot_map->data;
                std::fill(slots, slots + layers[il].slot_map->ne[1], lru.empty);
                if (layers[il].slot_map->ne[1] == layers[il].n_expert + 1) {
                    slots[layers[il].n_expert] = -1; // [B2] sentinel row for skipped other-bucket routes
                }
            }
            for (size_t k = 0; k < n_keep; ++k) {
                lru.key_of[k] = keep[k];
                lru.slot_map[lru.key_layer(keep[k])][lru.key_expert(keep[k])] = (int32_t) k;
            }
            lru.n_filled = (int32_t) n_keep;
            for (const auto & [key, cls] : order) {
                const int32_t s = lru.slot_map[lru.key_layer(key)][lru.key_expert(key)];
                if (s < lru.n_slots) {
                    lru.move(s, (was_arc || og_verify) ? cls : lru.class_of(key)); // unconfirmed fills can have historical CRF but still belong to class zero
                }
            }
            g.n_slots = want[ig];
            g.verify_pre_snap.valid = false;
            g.clear_verify_vstage();
            init_stage(g); // fork (INKMISS): the staging slots follow the new slot count
            if (round_on) {
                round_cand[ig].clear(); // the candidates' slot state was rebuilt
                round_backlog[ig] = 0;
                // cpu_experts stay: the next lookup of each layer resets their cpu_map entries before it sets new ones
            }
        }

        // new banks and views on the device
        for (size_t id = 0; id < devices.size(); ++id) {
            device & d = devices[id];
            if (!d.ctx) {
                continue;
            }
            size_t n_tensors = 0;
            for (const group & g : groups) {
                n_tensors += g.id == (int32_t) id ? g.ref.size()*(1 + g.layers.size()) : 0;
            }
            ggml_init_params params = { n_tensors*ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr ctx(ggml_init(params));
            if (!ctx) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            d.buf_size = 0;
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                if (g.id != (int32_t) id) {
                    continue;
                }
                g.banks.clear();
                for (const ggml_tensor * t : g.ref) {
                    ggml_tensor * bank = ggml_new_tensor_3d(ctx.get(), t->type, t->ne[0], t->ne[1], g.n_slots + n_zero + n_stage + n_pf + 1);
                    GGML_ASSERT(bank->nb[2] == t->nb[1] * t->ne[1]);
                    ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                    g.banks.push_back(bank);
                }
                for (int32_t il : g.layers) {
                    const layer & l = layers[il];
                    for (size_t ip = 0; ip < l.experts.size() && canon[il] == il; ++ip) {
                        ggml_tensor * bank   = g.banks[ip];
                        ggml_tensor * cached = ggml_view_3d(ctx.get(), bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero + n_stage + n_pf, bank->nb[1], bank->nb[2], 0);
                        ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                        bindings[l.experts[ip]].cached = cached;
                    }
                }
                d.buf_size += group_bytes(g, g.n_slots);
            }
            d.ctx = std::move(ctx);
        }
        return true;
    }

    bool resume(const llama_moe_cache::uploader & up) {
        if (!is_suspended) {
            return true;
        }
        const og_guard og_lock = og_hold(true); // fork (ONEGRAPH): no-op unless on
        // fork (PLOAN): a partial loan maps its dropped pages again (they read the clear value, zero) and uploads only
        // the slots from keep_n on; a failed map leaves it as it was (still suspended)
        std::vector<int32_t> first(groups.size(), 0);
        const int64_t t_map = ploan_on ? ggml_time_us() : 0;
        if (is_partial) {
            for (device & d : devices) {
                if (!d.buf || !d.ctx || !d.elastic) {
                    continue;
                }
                const size_t off = 0, len = ggml_backend_buffer_get_size(d.buf.get());
                // fork (ING-S1c, armed tail with PLOAN): the live ranges only, the retired slots' VRAM is the KV's
                std::vector<size_t> toff(1, off), tlen(1, len);
                if (kvtail.armed()) {
                    kvtail.ranges(kvtail.live(), toff, tlen);
                }
                if (!el_set(d.buf.get(), toff.data(), tlen.data(), (int) toff.size())) {
                    // a full loan from here: the kept pages go too and the retry allocates the banks whole
                    LLAMA_LOG_WARN("%s: [PLOAN] mapping the lent bank pages again failed: the kept banks are lent too (retried later)\n", __func__);
                    suspend_locked();
                    return false;
                }
                if (kvtail.armed()) {
                    const size_t n = ++kvtail_n_ploan_resume;
                    LLAMA_LOG_WARN("%s: [KVTAIL] PLOAN-RESUME: partial loan back on the live ranges only (%zu times)\n", __func__, n);
                }
            }
            first = keep_n;
        }
        for (device & d : devices) {
            if (d.buf || !d.ctx) {
                continue;
            }
            const bool tail = kvtail.armed() && buft_elastic && el_first;
            if (tail) {
                // fork (ING-S1): the banks come back with the retired slots unmapped (their VRAM is the KV's now):
                // same context, so the same offsets as when the tail was armed
                std::vector<size_t> off, len;
                kvtail.ranges(kvtail.live(), off, len);
                el_first(off.data(), len.data(), (int) off.size());
                // the floor slots (and pads) are never unmapped while the tail is armed (kvtail_drop stops at n_floor;
                // a resize disarms): the backend may back them with large allocations, so that this map and the unmap
                // of the next loan are ~50 calls instead of one per 2 MiB page (~0.2 s each way at 12 GiB). Not with a
                // partial loan (PLOAN keeps any pages) or banks prearmed at the cap (their plan is remapped below).
                // Opt-in (LLAMA_MOE_KVTAIL_SOLID=1); off: one allocation per page as before.
                static const bool solid_on = [] { const char * e = getenv("LLAMA_MOE_KVTAIL_SOLID"); return e && atoi(e) == 1; }();
                if (el_solid && solid_on && !ploan_on && !kvtail_pre) {
                    std::vector<int32_t> floor(kvtail.groups.size());
                    for (size_t ig = 0; ig < kvtail.groups.size(); ++ig) {
                        floor[ig] = kvtail.groups[ig].n_floor;
                    }
                    std::vector<size_t> foff, flen;
                    kvtail.ranges(floor, foff, flen);
                    el_solid(foff.data(), flen.data(), (int) foff.size());
                }
            }
            // fork (ING-S1c item 1 rev3): banks prearmed at the cap never fall back to plain banks of that size (every host
            // expert, which on WDDM can spill into system memory): nothing is allocated, the tail disarms, the caller sizes again
            ggml_backend_buffer_t buf = buft_elastic && alloc_elastic(d) ? d.buf.release() :
                (kvtail_pre || kvtail.armed()) ? nullptr : ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft);
            if (tail) {
                el_first(nullptr, nullptr, -1); // not consumed when the VMM buffer was not tried
                if (el_solid) {
                    el_solid(nullptr, nullptr, -1);
                }
            }
            if (!buf) {
                if (kvtail_pre || kvtail.armed()) {
                    LLAMA_LOG_WARN("%s: [KVTAIL] HEADROOM: the VMM banks did not allocate: no plain banks at the cap, tail disarmed\n", __func__);
                    kvtail_disarm();
                }
                // free what was allocated so far, the context stays suspended
                for (device & o : devices) {
                    if (o.buf && o.ctx) {
                        o.buf.reset();
                        for (ggml_tensor * t = ggml_get_first_tensor(o.ctx.get()); t; t = ggml_get_next_tensor(o.ctx.get(), t)) {
                            t->data   = nullptr;
                            t->buffer = nullptr;
                        }
                    }
                }
                return false;
            }
            d.buf.reset(buf);
            d.buf_size = ggml_backend_buffer_get_size(buf);
            ggml_backend_buffer_clear(buf, 0);
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            if (kvtail_pre && kvtail.armed() && d.elastic) {
                // fork (ING-S1c item 1): the page and bank offsets of the buffer the plan was made for; a moved bank
                // is mapped by its real offset by the set below (which also unmaps the planned pages it does not keep)
                const size_t pg = el_page(buf);
                kvtail.page = pg > 0 ? pg : kvtail.page;
                const char * base = (const char *) ggml_backend_buffer_get_base(buf);
                size_t n_moved = 0;
                for (size_t ig = 0; ig < groups.size(); ++ig) {
                    for (size_t ib = 0; ib < kvtail.groups[ig].banks.size(); ++ib) {
                        const size_t real = (size_t) ((const char *) groups[ig].banks[ib]->data - base);
                        n_moved += real != kvtail.groups[ig].banks[ib].first ? 1 : 0;
                        kvtail.groups[ig].banks[ib].first = real;
                        // the real buffer's padding past the bank (as kvtail_arm()), in case it differs from the plan's
                        if (ib < kvtail.groups[ig].bank_pad.size()) {
                            const size_t nbytes = ggml_nbytes(groups[ig].banks[ib]);
                            const size_t alloc  = ggml_backend_buffer_get_alloc_size(buf, groups[ig].banks[ib]);
                            kvtail.groups[ig].bank_pad[ib] = alloc > nbytes ? alloc - nbytes : 0;
                        }
                    }
                }
                if (n_moved > 0) {
                    LLAMA_LOG_WARN("%s: [KVTAIL] HEADROOM: %zu banks are not at their planned offsets: mapped at the real ones\n", __func__, n_moved);
                }
            }
            const bool was_pre = kvtail_pre;
            kvtail_pre = false;
            if (kvtail.armed()) {
                // fork (ING-S1): the retired slots hold no pages (a no-op after the allocation above); with plain
                // banks (the VMM buffer did not allocate) every slot is live again
                std::vector<size_t> off, len;
                kvtail.ranges(kvtail.live(), off, len);
                if (!d.elastic) {
                    kvtail_disarm();
                } else if (!el_set(buf, off.data(), len.data(), (int) off.size())) {
                    // VMM buffer still has unmapped retired pages: never disarm and revive slots on it
                    LLAMA_LOG_WARN("%s: [KVTAIL] mapping the live bank ranges failed at resume: tail disarmed\n", __func__);
                    kvtail_disarm();
                    for (device & o : devices) {
                        if (o.buf && o.ctx) {
                            o.buf.reset();
                            for (ggml_tensor * t = ggml_get_first_tensor(o.ctx.get()); t; t = ggml_get_next_tensor(o.ctx.get(), t)) {
                                t->data   = nullptr;
                                t->buffer = nullptr;
                            }
                        }
                    }
                    return false;
                }
            }
            if (was_pre) {
                LLAMA_LOG_WARN("%s: [KVTAIL] HEADROOM mapped: %.0f MiB of a %.0f MiB bank buffer%s\n", __func__,
                        (kvtail.armed() && d.elastic ? el_mapped(buf) : d.buf_size)/1048576.0, d.buf_size/1048576.0,
                        kvtail.armed() ? "" : " (tail refused at the resume: every slot is live)");
            }
        }
        // the experts the slots held, consecutive slots of consecutive experts of one layer in one upload; with an
        // uploader (REFILLPIPE) the runs go to it as one list, else (or when it declines) one synchronous copy each
        std::vector<llama_moe_cache::copy_op> ops;
        bool use_up = (bool) up && !tsplit; // [INKTSPLIT] the uploader's copy stream writes at offsets: synchronous copies
        auto put = [&](ggml_tensor * bank, const ggml_tensor * w, const void * src, size_t offs, size_t len) {
            if (use_up && w->buffer && ggml_backend_buffer_is_host(w->buffer)) {
                ops.push_back({ bank, offs, src, len });
            } else {
                use_up = false;
                ggml_backend_tensor_set(bank, src, offs, len);
            }
        };
        if (ploan_on) {
            res_n_up = res_n_all = 0;
            res_bytes  = 0;
            res_map_us = ggml_time_us() - t_map;
        }
        if (ep2) {
            init_ep2_pass_maps();
            for (size_t ig = 0; ig < groups.size(); ++ig) {
                group & g = groups[ig];
                for (int d = 0; d < 2; ++d) {
                    const moe_cache_lru & lru = g.ep2_lru[d];
                    for (int32_t s = first[ig]; s < g.n_slots; ++s) {
                        const int32_t key = lru.key_of[s];
                        if (key < 0) {
                            continue;
                        }
                        const int32_t il = lru.key_layer(key);
                        const int32_t e  = lru.key_expert(key);
                        const layer & l = layers[il];
                        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                            ggml_tensor * simple_bank = ggml_backend_meta_mirrored_simple_tensor(devices[g.id].backend, g.banks[ip], (size_t) d);
                            GGML_ASSERT(simple_bank != nullptr);
                            if (nvme != nullptr || ram_tier != nullptr) {
                                nvme_refill.push_back({ l.experts[ip], simple_bank, e, s });
                                nvme_refill_bytes += simple_bank->nb[2];
                            } else {
                                const ggml_tensor * w = l.experts[ip];
                                const size_t expert_size = simple_bank->nb[2];
                                ggml_backend_tensor_set(simple_bank, (const uint8_t *) w->data + (size_t) e * w->nb[2], (size_t) s * expert_size, expert_size);
                            }
                        }
                        if ((nvme != nullptr || ram_tier != nullptr) && nvme_refill_bytes >= nvme_refill_batch) {
                            nvme_refill_flush();
                        }
                    }
                }
            }
            if (nvme != nullptr || ram_tier != nullptr) {
                nvme_refill_flush();
            }
            is_suspended = false;
            is_partial   = false;
            sd_manage();
            og_pf_refresh(true);
            og_refresh_layer_geoms(/*lock_mu=*/false);
            return true;
        }
        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            const moe_cache_lru & lru = g.lru;
            for (int32_t s = first[ig]; s < g.n_slots; ) {
                const int32_t key = lru.key_of[s];
                if (key < 0) {
                    s++;
                    continue;
                }
                const int32_t il = lru.key_layer(key);
                const int32_t e  = lru.key_expert(key);
                int32_t n = 1;
                while (s + n < g.n_slots && lru.key_of[s + n] == key + n && lru.key_layer(key + n) == il) {
                    n++;
                }
                if (ploan_on) {
                    res_n_up  += n;
                    res_bytes += (size_t) n*slot_bytes(g);
                }
                const layer & l = layers[il];
                if (nvme != nullptr || ram_tier != nullptr) {
                    // fork (NVMETIER / MOE-RAM-TIER): queued, read through the bounded RAM tier in parallel batches below
                    for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                        for (int32_t k = 0; k < n; ++k) {
                            nvme_refill.push_back({ l.experts[ip], g.banks[ip], e + k, s + k });
                            nvme_refill_bytes += g.banks[ip]->nb[2];
                        }
                    }
                    if (nvme_refill_bytes >= nvme_refill_batch) {
                        nvme_refill_flush();
                    }
                    s += n;
                    continue;
                }
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    const size_t expert_size = bank->nb[2];
                    if (w->nb[2] == expert_size) {
                        put(bank, w, (const uint8_t *) w->data + e*w->nb[2], s*expert_size, n*expert_size);
                    } else {
                        for (int32_t k = 0; k < n; ++k) {
                            put(bank, w, (const uint8_t *) w->data + (e + k)*w->nb[2], (s + k)*expert_size, expert_size);
                        }
                    }
                }
                s += n;
            }
        }
        if (nvme != nullptr || ram_tier != nullptr) {
            nvme_refill_flush();
        }
        if (!ops.empty() && !(use_up && up(ops))) {
            for (const auto & op : ops) {
                ggml_backend_tensor_set(op.dst, op.src, op.offs, op.len);
            }
        }
        if (ploan_on) {
            for (const group & g : groups) {
                for (int32_t s = 0; s < g.n_slots; ++s) {
                    res_n_all += g.lru.key_of[s] >= 0 ? 1 : 0;
                }
            }
        }
        is_suspended = false;
        is_partial   = false;
        sd_manage();
        if (prior_on) {
            cache_prior_refresh_all(true);
        }
        og_pf_refresh(true);
        og_refresh_layer_geoms(/*lock_mu=*/false);
        return true;
    }

    // fork (NVMETIER): resume() uploads from the RAM tier, in batches of up to 256 MiB read in parallel (synchronous
    // uploads, so a batch may leave the tier once it is on the device)
    struct nvme_upload { const ggml_tensor * w; ggml_tensor * bank; int32_t e; int32_t s; };
    std::vector<nvme_upload> nvme_refill;
    size_t nvme_refill_bytes = 0;
    static constexpr size_t nvme_refill_batch = 256u << 20;
    void nvme_refill_flush() {
        if (nvme_refill.empty()) {
            return;
        }
        if (ram_tier != nullptr) {
            ram_tier->epoch();
            std::vector<std::pair<const void *, size_t>> want;
            want.reserve(nvme_refill.size());
            for (const auto & u : nvme_refill) {
                want.emplace_back((const uint8_t *) u.w->data + (size_t) u.e * u.w->nb[2], (size_t) u.bank->nb[2]);
            }
            ram_tier->ensure_many(want);
            for (const auto & u : nvme_refill) {
                ram_tier_upload_expert(nullptr, u.bank, u.w, u.e, u.s, false);
            }
            nvme_refill.clear();
            nvme_refill_bytes = 0;
            ram_tier->epoch();
            return;
        }
        nvme->epoch();
        std::vector<std::pair<const void *, size_t>> want;
        want.reserve(nvme_refill.size());
        for (const auto & u : nvme_refill) {
            want.emplace_back((const uint8_t *) u.w->data + u.e*u.w->nb[2], (size_t) u.bank->nb[2]);
        }
        nvme->ensure_many(want);
        for (const auto & u : nvme_refill) {
            const size_t expert_size = u.bank->nb[2];
            ggml_backend_tensor_set(u.bank, host_src(u.w, u.e*u.w->nb[2], expert_size), u.s*expert_size, expert_size);
        }
        nvme_refill.clear();
        nvme_refill_bytes = 0;
        nvme->epoch();
    }

    // [XBYTE] ONEGRAPH uploads every miss. Legacy copy() needs the row of each expert after plan() chooses the CPU share.
    size_t xbyte_count(const group & g, int32_t ci, const int32_t * ids, size_t n_ids, int32_t n_used, uint8_t * first = nullptr) {
        if (ids == nullptr || n_used <= 0 || n_ids == 0 || n_ids % (size_t) n_used != 0 ||
                n_ids / (size_t) n_used > (size_t) xbyte_rows) {
            return 0;
        }
        size_t tuple = 0;
        for (const ggml_tensor * b : g.banks) {
            tuple += b ? b->nb[2] : 0;
        }
        const int32_t n_rows = (int32_t) (n_ids / (size_t) n_used);
        bool seen[LLAMA_MAX_EXPERTS] = {};
        for (int32_t r = 0; r < n_rows; ++r) {
            uint64_t miss = 0;
            for (int32_t k = 0; k < n_used; ++k) {
                const int32_t e = ids[(size_t) r*n_used + k];
                if (e < 0 || e >= g.lru.exp_limit(ci) || e >= LLAMA_MAX_EXPERTS || seen[e]) {
                    continue;
                }
                seen[e] = true;
                if (first) {
                    first[e] = (uint8_t) r;
                }
                miss += g.lru.resident(ci, e) ? 0 : 1;
            }
            xbyte_stats[r].lookups.fetch_add(1, std::memory_order_relaxed);
            if (miss > 0) {
                xbyte_stats[r].misses.fetch_add(miss, std::memory_order_relaxed);
                if (!first) {
                    xbyte_stats[r].bytes.fetch_add(miss*tuple, std::memory_order_relaxed);
                }
            }
        }
        return tuple;
    }

    void log_stats() const {
        ggml_h2d_budget_log(); // HOSTKV08-INK: one line when GGML_H2D_BUDGET_MIB is set
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
        };
        if (og_verify) {
            LLAMA_LOG_INFO("llama_moe_cache: verify lookups = %zu, accepted suffix promotions = %zu\n", verify_lookups, verify_promotions);
        }
        if (verify_d2d_on && verify_d2d_slots + verify_reread_slots > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: [VERIFY-D2D] commit materializations: %llu D2D promoted (%.2f MiB), %llu host/RAM/NVMe re-read (%.2f MiB)\n",
                    (unsigned long long) verify_d2d_slots, verify_d2d_bytes / 1048576.0,
                    (unsigned long long) verify_reread_slots, verify_reread_bytes / 1048576.0);
        }
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stage_on) {
            LLAMA_LOG_INFO("llama_moe_cache: [MCROUND] staged admission: %zu decode misses admitted, %zu staged; NOWAIT %zu batches, "
                "%zu background swaps, %zu device waits\n", stage_n_admitted, stage_n_staged, nw_n_batches, nw_n_swaps, nw_n_waits);
        }
        if (round_n > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: [MCROUND] %zu rounds, %zu swaps (%.2f per round), %zu rounds under a backlog\n",
                round_n, round_n_swaps, (double) round_n_swaps/round_n, round_n_backlog);
        }
        if (kvtail_n_drop + kvtail_n_grow > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: [KVTAIL] %zu give-backs (%zu experts retired, %zu hot experts moved to kept slots, %zu of them on the device), %zu take-agains\n",
                kvtail_n_drop, kvtail_n_retired, kvtail_n_moved, kvtail_n_moved_d2d, kvtail_n_grow);
        }
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
        if (stats_pp_filled > 0 || stats_pp_discard > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: prefill cache fill: %zu experts cached (%.2f MiB D2D), %zu pending discarded\n",
                    stats_pp_filled, stats_pp_fill_b/1024.0/1024.0, stats_pp_discard);
        }
        const uint64_t pp_direct_hits = stats_pp_direct_hits.load(std::memory_order_relaxed);
        if (pp_direct_hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: [PP-DIRECT] %llu large-batch layer lookups served directly in-place from VRAM banks\n",
                    (unsigned long long) pp_direct_hits);
        }
        if (nvme != nullptr) {
            nvme->print_stats("MoE cache");
        }
        if (ram_tier != nullptr) {
            ram_tier->print_stats("MoE cache");
        }
        if (ep2 && ep2_calls > 0) {
            const double steps = (double) ep2_calls / (double) std::max<size_t>(1, layers.size());
            LLAMA_LOG_WARN("llama_moe_cache: [EP2-TIMING] calls=%llu (~%.1f steps, mean_bs=%.2f): sync=%.2fs (%.2f ms/step) ram_ssd=%.2fs (%.2f ms/step) h2d_enq=%.2fs (%.2f ms/step)\n",
                    (unsigned long long) ep2_calls, steps,
                    (double) ep2_toks / (double) ep2_calls,
                    ep2_sync_s, steps > 0 ? 1000.0 * ep2_sync_s / steps : 0.0,
                    ep2_ram_s,  steps > 0 ? 1000.0 * ep2_ram_s  / steps : 0.0,
                    ep2_h2d_s,  steps > 0 ? 1000.0 * ep2_h2d_s  / steps : 0.0);
        }
        if (ssd_skip_budget > 0.0f && ssd_skip_routes > 0) {
            LLAMA_LOG_WARN("llama_moe_cache: [SSD-SKIP] decode routes=%llu cold_ssd_misses=%llu dropped_routes=%llu (%.1f%% of cold misses) dropped_experts=%llu saved=%.2f MiB (rank_floor=%d budget=%.2f renorm=%d)\n",
                    (unsigned long long) ssd_skip_routes,
                    (unsigned long long) ssd_skip_cold_routes,
                    (unsigned long long) ssd_skip_dropped_r,
                    ssd_skip_cold_routes ? 100.0 * (double) ssd_skip_dropped_r / (double) ssd_skip_cold_routes : 0.0,
                    (unsigned long long) ssd_skip_dropped_e,
                    ssd_skip_saved_bytes / 1048576.0,
                    ssd_skip_rank_floor, ssd_skip_budget, (int) ssd_skip_renorm);
        }
        if (prior_on) {
            std::lock_guard<std::mutex> plk(prior_og_mu);
            if (prior_total_picks > 0) {
                const double tot = (double) prior_total_picks;
                LLAMA_LOG_WARN("llama_moe_cache: [CACHE-PRIOR] decode picks=%llu (vram_prior=%llu [%.1f%%], ram_prior=%llu [%.1f%%], cold=%llu [%.1f%%]) vram_bonus=%.4f ram_bonus=%.4f\n",
                        (unsigned long long) prior_total_picks,
                        (unsigned long long) prior_vram_picks, 100.0 * (double) prior_vram_picks / tot,
                        (unsigned long long) prior_ram_picks,  100.0 * (double) prior_ram_picks  / tot,
                        (unsigned long long) prior_cold_picks, 100.0 * (double) prior_cold_picks / tot,
                        prior_vram_bonus, prior_ram_bonus);
            }
        }
    }

    // fork (INKCACHEUX): end of the constructor. GS1 log, #249/GS9 policy, GS4 profile load and warm slots.
    void ux_init(const llama_model & model, bool no_alloc) {
        if (ux.any() || ux.req_stats || ux.boundary) {
            std::string sel;
            for (size_t il = 0; il < ux.layers.size(); ++il) {
                sel += ux.layers[il] ? '1' : '0';
            }
            LLAMA_LOG_WARN("%s: [CACHEUX] controls: slots %d, per-GPU MiB %s, layers %s, request stats %d, boundary %d\n", __func__,
                    ux.slots, ux.dev_mib.empty() ? "off" : "list", sel.empty() ? "all" : sel.c_str(), ux.req_stats, ux.boundary);
        }
        split.init(cpu_share);
        cal_alloc = !no_alloc;
        if (fewrow_auto && no_alloc) {
            fewrow_use = fewrow_r; // dry run (fit): reserve the graph with the CPU part, calibrate() runs on the real load
        }
        if (const char * h = getenv("LLAMA_MOE_CACHE_HEAT"); !h || !h[0] || groups.empty() || warm_conflict) {
            return;
        }
        for (const group & g : groups) {
            if (g.lru.n_filled > 0) { // another warm start already placed experts: never mix two (slots would be handed out twice)
                LLAMA_LOG_WARN("%s: [HEAT] the cache is already populated: LLAMA_MOE_CACHE_HEAT ignored\n", __func__);
                return;
            }
        }
        if (ep2) {
            LLAMA_LOG_WARN("%s: [EP2] LLAMA_MOE_CACHE_HEAT skipped under EP2\n", __func__);
            return;
        }
        llama_moe_cache_fp fp;
        for (const group & g : groups) {
            for (int32_t il : g.layers) {
                if (g.n_slots > 0 && canon[il] == il) {
                    for (const ggml_tensor * t : layers[il].experts) {
                        fp.add_tensor(il, t);
                    }
                }
            }
        }
        heat.init((int32_t) layers.size(), (int32_t) model.hparams.n_expert, fp.h);
        if (!heat.on() || no_alloc || !heat.load()) {
            return;
        }
        const std::vector<float> rate = heat.rates();
        // a key used with probability p per decode row settles at a CRF of about p/(1 - 2^(-1/half-life))
        const float crf_per_rate = 1.0f/(1.0f - std::exp2(-1.0f/moe_cache_lru::crf_half_life));
        size_t n_warm = 0, bytes = 0;
        for (group & g : groups) {
            moe_cache_lru & lru = g.lru;
            if (g.n_slots == 0 || lru.n_expert != (int32_t) model.hparams.n_expert) {
                continue;
            }
            std::vector<std::pair<float, int32_t>> rank;
            for (int32_t il : g.layers) {
                if (canon[il] != il || lru.slot_map[il] == nullptr) {
                    continue;
                }
                const int32_t lim = lru.exp_limit(il);
                for (int32_t e = 0; e < lim; ++e) {
                    const int32_t key = lru.make_key(il, e);
                    if (rate[key] > 0.0f) {
                        lru.crf[key]      = std::max(1.0f, rate[key]*crf_per_rate);
                        lru.last_use[key] = -1; // age 1 at clock 0: the class orders the first evictions, not the layer
                        rank.push_back({ rate[key], key });
                    }
                }
            }
            std::sort(rank.begin(), rank.end(), [](const auto & a, const auto & b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            std::vector<int32_t> keep;
            for (size_t i = 0; i < rank.size() && keep.size() < (size_t) g.n_slots; ++i) {
                keep.push_back(rank[i].second);
            }
            std::sort(keep.begin(), keep.end()); // consecutive experts of a layer in consecutive slots: one upload
            for (size_t s = 0; s < keep.size(); ++s) {
                const int32_t key = keep[s];
                lru.key_of[s] = key;
                lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = (int32_t) s;
            }
            // GS4: into the LRU lists coldest first, so head[c] (the next eviction in class c) is the coldest kept
            // expert of that class and not the lowest layer (slots stay in key order for the coalesced uploads)
            for (size_t i = keep.size(); i-- > 0; ) {
                const int32_t key = rank[i].second;
                lru.move(lru.slot_map[lru.key_layer(key)][lru.key_expert(key)], lru.class_of(key));
            }
            lru.n_filled = (int32_t) keep.size();
            for (size_t s = 0; s < keep.size(); ) {
                const int32_t key = keep[s];
                const int32_t il  = lru.key_layer(key);
                const int32_t e   = lru.key_expert(key);
                size_t n = 1;
                while (s + n < keep.size() && keep[s + n] == key + (int32_t) n && lru.key_layer(key + (int32_t) n) == il) {
                    n++;
                }
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    const size_t expert_size = bank->nb[2];
                    for (size_t k = 0; k < n; ) {
                        if (ram_tier != nullptr) {
                            ram_tier_upload_expert(nullptr, bank, w, e + (int32_t) k, (int32_t) (s + k), false);
                            bytes += expert_size;
                            k++;
                        } else {
                            size_t run = w->nb[2] == expert_size ? n - k : 1;
                            ggml_backend_tensor_set(bank, (const uint8_t *) w->data + (e + k)*w->nb[2], (s + k)*expert_size, run*expert_size);
                            bytes += run*expert_size;
                            k += run;
                        }
                    }
                }
                s += n;
            }
            n_warm += keep.size();
        }
        LLAMA_LOG_WARN("%s: [HEAT] warm start: %zu experts placed from the profile, %.2f MiB uploaded\n", __func__,
                n_warm, bytes/1024.0/1024.0);
        slot_invariant_check("heat");
    }

    // Persistent hot-expert warm-boot profile: runs after og_init() so host experts are already pinned
    // when ONEGRAPH is active, enabling full-speed bulk async pinned DMA transfers into GPU banks.
    void warmboot_init(const llama_model & model, bool no_alloc) {
        if (no_alloc || groups.empty() || ep2) {
            return;
        }
        const char * seed_env = getenv("LLAMA_MOE_CACHE_SEED");
        const char * heat_env = getenv("LLAMA_MOE_CACHE_HEAT");
        bool any_filled = false;
        for (const group & g : groups) {
            if (g.lru.n_filled > 0) {
                any_filled = true;
                break;
            }
        }
        const bool has_conflict = warm_conflict || any_filled ||
                (seed_env && seed_env[0]) || (heat_env && heat_env[0]);

        llama_moe_warmboot_identity id;
        id.arch_id        = (uint32_t) model.arch;
        id.n_model_layers = (uint32_t) n_model_layers;
        id.n_cache_layers = (uint32_t) layers.size();
        id.n_expert_total = (uint32_t) model.hparams.n_expert;
        id.layer_n_expert.assign(layers.size(), 0u);

        llama_moe_warmboot_fingerprint_builder fp;
        fp.add_model_meta(id.arch_id, model.arch_name(), id.n_model_layers, id.n_cache_layers,
                id.n_expert_total, (uint32_t) n_expert_used, (uint32_t) model.ftype(), (uint64_t) model.size());
        for (size_t cil = 0; cil < layers.size(); ++cil) {
            if (layers[cil].ig < 0 || canon[cil] != (int32_t) cil) {
                continue;
            }
            const group & g = groups[layers[cil].ig];
            if (g.n_slots == 0 || g.max_n_expert <= 0) {
                continue;
            }
            id.layer_n_expert[cil] = (uint32_t) layers[cil].n_expert;
            for (const ggml_tensor * t : layers[cil].experts) {
                if (t == nullptr) {
                    continue;
                }
                const bool can_sample = ram_tier == nullptr && nvme == nullptr && t->data != nullptr &&
                        t->buffer != nullptr && ggml_backend_buffer_is_host(t->buffer);
                const size_t nbytes = ggml_nbytes(t);
                fp.add_tensor_desc((int32_t) cil, t->name, (int32_t) t->type, t->ne,
                        (uint64_t) t->nb[2], (uint64_t) nbytes,
                        can_sample ? t->data : nullptr, can_sample ? nbytes : 0);
            }
        }
        id.fingerprint = fp.finish();

        const llama_moe_warmboot_config cfg = llama_moe_warmboot_config::resolve_from_env(
                id.fingerprint, has_conflict, det_on);
        if (!warmboot.init(id, cfg)) {
            return;
        }
        if (!warmboot.load()) {
            return;
        }

        const int64_t t0_us = ggml_time_us();
        size_t n_warm = 0;
        size_t bytes  = 0;
        std::vector<uint8_t> dev_async_dirty(devices.size(), 0u);

        for (group & g : groups) {
            moe_cache_lru & lru = g.lru;
            if (g.n_slots == 0 || lru.n_filled > 0 || lru.n_expert <= 0) {
                continue;
            }
            std::vector<int32_t> canon_layers;
            canon_layers.reserve(g.layers.size());
            for (int32_t il : g.layers) {
                if (canon[il] == il && lru.slot_map[il] != nullptr) {
                    canon_layers.push_back(il);
                }
            }
            if (canon_layers.empty()) {
                continue;
            }
            // Seed LFU/CRF scores for every expert with nonzero profile frequency so initial
            // eviction ordering reflects cross-session usage from the very first token.
            for (int32_t il : canon_layers) {
                const int32_t lim = lru.exp_limit(il);
                for (int32_t e = 0; e < lim; ++e) {
                    const float sc = warmboot.loaded_score(il, e);
                    if (sc > 0.0f) {
                        const int32_t key = lru.make_key(il, e);
                        lru.crf[key]      = llama_moe_warmboot_profile::score_to_initial_crf(sc, moe_cache_lru::crf_half_life);
                        lru.last_use[key] = -1;
                    }
                }
            }

            const std::vector<llama_moe_warmboot_plan_entry> ranked = warmboot.select_group_top_k(canon_layers, g.n_slots);
            if (ranked.empty()) {
                continue;
            }

            // Place selected experts in ascending (layer, expert) order so contiguous experts
            // coalesce into large bulk pinned DMA transfers into the GPU bank.
            std::vector<int32_t> keep;
            keep.reserve(ranked.size());
            for (const auto & entry : ranked) {
                keep.push_back(lru.make_key(entry.layer, entry.expert));
            }
            std::sort(keep.begin(), keep.end());

            for (size_t s = 0; s < keep.size(); ++s) {
                const int32_t key = keep[s];
                lru.key_of[s] = key;
                lru.slot_map[lru.key_layer(key)][lru.key_expert(key)] = (int32_t) s;
            }
            // Insert into LRU lists coldest-first so head[c] holds the coldest pre-populated expert.
            for (size_t i = ranked.size(); i-- > 0; ) {
                const int32_t key  = lru.make_key(ranked[i].layer, ranked[i].expert);
                const int32_t slot = lru.slot_map[ranked[i].layer][ranked[i].expert];
                if (lru.arc_enabled) {
                    const int dst_list = lru.crf[key] >= 2.0f ? moe_cache_lru::ARC_LIST_T2 : moe_cache_lru::ARC_LIST_T1;
                    lru.move(slot, dst_list);
                } else {
                    lru.move(slot, lru.class_of(key));
                }
            }
            lru.n_filled = (int32_t) keep.size();
            if (lru.arc_enabled) {
                lru.arc_sync_lengths_force();
            }

            ggml_backend_t dev_backend = devices[g.id].backend;
            for (size_t s = 0; s < keep.size(); ) {
                const int32_t key = keep[s];
                const int32_t il  = lru.key_layer(key);
                const int32_t e   = lru.key_expert(key);
                size_t n = 1;
                while (s + n < keep.size() && keep[s + n] == key + (int32_t) n && lru.key_layer(key + (int32_t) n) == il) {
                    n++;
                }
                const layer & l = layers[il];
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    const ggml_tensor * w    = l.experts[ip];
                    ggml_tensor       * bank = g.banks[ip];
                    const size_t expert_size = bank->nb[2];
                    for (size_t k = 0; k < n; ) {
                        if (ram_tier != nullptr) {
                            ram_tier_upload_expert(nullptr, bank, w, e + (int32_t) k, (int32_t) (s + k), false);
                            bytes += expert_size;
                            k++;
                        } else if (nvme != nullptr) {
                            ggml_backend_tensor_set(bank, host_src(w, (size_t) (e + k) * w->nb[2], expert_size),
                                    (s + k) * expert_size, expert_size);
                            bytes += expert_size;
                            k++;
                        } else {
                            const size_t run = w->nb[2] == expert_size ? n - k : 1;
                            const uint8_t * src = (const uint8_t *) w->data + (size_t) (e + k) * w->nb[2];
                            if (tsplit) {
                                ggml_backend_tensor_set(bank, src, (s + k) * expert_size, run * expert_size);
                            } else {
                                ggml_backend_tensor_set_async(dev_backend, bank, src, (s + k) * expert_size, run * expert_size);
                                dev_async_dirty[g.id] = 1u;
                            }
                            bytes += run * expert_size;
                            k += run;
                        }
                    }
                }
                s += n;
            }
            n_warm += keep.size();
        }

        for (size_t dev_i = 0; dev_i < devices.size(); ++dev_i) {
            if (dev_async_dirty[dev_i]) {
                ggml_backend_synchronize(devices[dev_i].backend);
            }
        }
        if (n_warm > 0) {
            prior_dirty_all = true;
            for (auto & dev_og : og_devs) {
                if (dev_og) {
                    dev_og->mark_dirty();
                }
            }
            slot_invariant_check("warmboot");
            const double elapsed_ms = (double) (ggml_time_us() - t0_us) / 1000.0;
            LLAMA_LOG_INFO("%s: [WARMBOOT] loaded %s (sessions=%llu, rows=%llu): pre-populated %zu experts (%.2f MiB) in %.1f ms\n",
                    __func__, warmboot.path().c_str(),
                    (unsigned long long) warmboot.loaded_sessions(),
                    (unsigned long long) warmboot.loaded_total_rows(),
                    n_warm, bytes / 1048576.0, elapsed_ms);
        }
    }

    // fork (INKCACHEUX) GS8: a decode step has been submitted; run the window work now, while the device computes the
    // tail of the step, instead of at the first lookup of the next step. Same decisions: nothing plans in between.
    // The bank writes queue on the device stream behind the step that is still running.
    void window_end() {
        if (!ux.boundary || is_suspended) {
            return;
        }
        if (round_on && round_prev_il >= 0) {
            run_rounds();
            round_prev_il = -1; // the next lookup starts a window without running the rounds again
        }
        if (split.active()) {
            split.window_end();
        }
    }

    // fork (SPLITCAL): LLAMA_MOE_CACHE_SPLIT_CAL / LLAMA_MOE_CACHE_FEWROW_CPU=auto, nothing runs with both unset.
    // Times, per group, MUL_MAT_ID of 8 host experts (the real types; GGML_CPU_AI4_AVX2 as set) on a CPU backend at
    // 1..64 rows per expert, and the upload of 8 experts into a scratch buffer on the cache's device (the copy path of
    // a miss). Per-expert medians of 5, groups weighted by their layers. Seeds the split fit (1 row, decode threads)
    // and picks the few-row R (prompt threads): the most rows whose CPU time stays below the upload.
    void calibrate(int32_t n_threads, int32_t n_threads_batch) {
        const bool want_split = split.active() && split.cal_want;
        const bool time_split = want_split && !(split.cal_c > 0.0);
        if ((!want_split && !fewrow_auto) || !cal_alloc || is_suspended || groups.empty() || tsplit) { // [INKTSPLIT] no CPU part
            return;
        }
        if (want_split && !time_split && !fewrow_auto) {
            split.seed(split.cal_c, split.cal_g);
            return;
        }
        ggml_backend_dev_t cdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_ptr cpu_be(cdev ? ggml_backend_dev_init(cdev, nullptr) : nullptr);
        if (!cpu_be) {
            LLAMA_LOG_WARN("llama_moe_cache: [SPLITCAL] no CPU backend, calibration skipped\n");
            return;
        }
        auto set_nt = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cdev), "ggml_backend_set_n_threads");
        constexpr int n_rows = 7, n_rep = 5;
        static const int rows_b[n_rows] = { 1, 2, 4, 8, 16, 32, 64 };
        auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
        int64_t ctr = 0; // experts in turn, so the timings read them from memory, not from the CPU caches
        double wsum = 0.0, c1 = 0.0, up = 0.0, cb[n_rows] = {};
        for (const group & g : groups) {
            if (g.n_slots == 0) {
                continue;
            }
            const int64_t n_exp = g.ref[0]->ne[2];
            const int     K     = (int) std::min<int64_t>(8, n_exp);
            auto cpu_ms = [&](int rows, int nth) {
                if (set_nt) {
                    set_nt(cpu_be.get(), std::max(1, nth));
                }
                ggml_init_params ip = { ggml_tensor_overhead()*16 + ggml_graph_overhead(), nullptr, true };
                ggml_context_ptr ctx(ggml_init(ip));
                ggml_tensor * tid = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, K, rows);
                ggml_cgraph * gf = ggml_new_graph(ctx.get());
                std::vector<ggml_tensor *> xs;
                for (ggml_tensor * w : g.ref) { // as in the FFN: gate/up read one row per token, down one per expert
                    xs.push_back(ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, w->ne[0], w == g.ref.back() ? K : 1, rows));
                    ggml_build_forward_expand(gf, ggml_mul_mat_id(ctx.get(), w, xs.back(), tid));
                }
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), cpu_be.get()));
                if (!buf) {
                    return -1.0;
                }
                for (ggml_tensor * x : xs) {
                    std::vector<float> v(ggml_nelements(x));
                    for (size_t i = 0; i < v.size(); ++i) {
                        v[i] = 0.01f*(float) ((i*2654435761u >> 16) % 201) - 1.0f;
                    }
                    ggml_backend_tensor_set(x, v.data(), 0, ggml_nbytes(x));
                }
                std::vector<int32_t> idv((size_t) K*rows);
                std::vector<double> t;
                for (int r = 0; r <= n_rep; ++r) { // the first run warms up
                    for (int j = 0; j < K; ++j, ++ctr) {
                        for (int k = 0; k < rows; ++k) {
                            idv[(size_t) k*K + j] = (int32_t) (ctr % n_exp);
                        }
                    }
                    ggml_backend_tensor_set(tid, idv.data(), 0, ggml_nbytes(tid));
                    const int64_t t0 = ggml_time_us();
                    ggml_backend_graph_compute(cpu_be.get(), gf);
                    if (r > 0) {
                        t.push_back((ggml_time_us() - t0)/1000.0/K);
                    }
                }
                return median(t);
            };
            // upload: K experts as the copy path writes them (one copy per expert tensor), then wait
            const device & d = devices[g.id];
            size_t e_bytes = 0;
            for (const ggml_tensor * w : g.ref) {
                e_bytes += w->nb[2];
            }
            double u = -1.0;
            {
                ggml_init_params ip = { ggml_tensor_overhead()*2, nullptr, true };
                ggml_context_ptr ctx(ggml_init(ip));
                ggml_tensor * dst = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I8, (int64_t) (e_bytes*K));
                ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), d.buft));
                if (buf) {
                    std::vector<double> t;
                    for (int r = 0; r <= n_rep; ++r) {
                        const int64_t t0 = ggml_time_us();
                        size_t off = 0;
                        for (int j = 0; j < K; ++j, ++ctr) {
                            for (const ggml_tensor * w : g.ref) {
                                ggml_backend_tensor_set_async(d.backend, dst, (const uint8_t *) w->data + (ctr % n_exp)*w->nb[2], off, w->nb[2]);
                                off += w->nb[2];
                            }
                        }
                        ggml_backend_synchronize(d.backend);
                        if (r > 0) {
                            t.push_back((ggml_time_us() - t0)/1000.0/K);
                        }
                    }
                    u = median(t);
                }
            }
            double gc1 = -1.0, gcb[n_rows];
            std::string line;
            for (int i = 0; i < n_rows; ++i) {
                gcb[i] = fewrow_auto || (i == 0 && n_threads == n_threads_batch) ? cpu_ms(rows_b[i], n_threads_batch) : -1.0;
                if (gcb[i] >= 0.0) {
                    line += " " + std::to_string(rows_b[i]) + ":" + std::to_string(gcb[i]).substr(0, 6);
                }
            }
            if (time_split) {
                gc1 = n_threads == n_threads_batch && gcb[0] >= 0.0 ? gcb[0] : cpu_ms(1, n_threads);
            }
            LLAMA_LOG_WARN("llama_moe_cache: [SPLITCAL] group %s x%zu layers, %.2f MiB per expert: CPU ms per expert by rows"
                    "%s (%d threads), 1 row %.4f ms (%d threads), upload %.4f ms\n", ggml_type_name(g.ref.back()->type),
                    g.layers.size(), e_bytes/1048576.0, line.empty() ? " -" : line.c_str(), n_threads_batch, gc1, n_threads, u);
            bool rows_ok = true;
            for (int i = 0; i < n_rows; ++i) {
                rows_ok = rows_ok && (!fewrow_auto || gcb[i] > 0.0);
            }
            if (u <= 0.0 || (time_split && gc1 <= 0.0) || !rows_ok) {
                LLAMA_LOG_WARN("llama_moe_cache: [SPLITCAL] timing failed (no scratch buffer on %s?), calibration skipped\n",
                        ggml_backend_buft_name(d.buft));
                return;
            }
            const double wgt = (double) g.layers.size();
            wsum += wgt;
            c1   += wgt*gc1;
            up   += wgt*u;
            for (int i = 0; i < n_rows; ++i) {
                cb[i] += wgt*gcb[i];
            }
        }
        if (wsum <= 0.0) {
            return;
        }
        up /= wsum;
        if (want_split) {
            split.seed(time_split ? c1/wsum : split.cal_c, time_split ? up : split.cal_g);
        }
        if (fewrow_auto) {
            // CPU time at r rows, linear between the timed rows
            int32_t R = 0;
            for (int32_t r = 1; r <= rows_b[n_rows - 1]; ++r) {
                int i = 0;
                while (i + 2 < n_rows && rows_b[i + 1] < r) {
                    ++i;
                }
                const double a = cb[i]/wsum, b = cb[i + 1]/wsum;
                const double c = a + (b - a)*std::clamp((double) (r - rows_b[i])/(rows_b[i + 1] - rows_b[i]), 0.0, 1.0);
                if (c >= up) {
                    break;
                }
                R = r;
            }
            fewrow_use = std::min(R, fewrow_r);
            LLAMA_LOG_WARN("llama_moe_cache: [SPLITCAL] few-row tier: CPU %.4f ms at 1 row, %.4f ms at 64 rows, upload %.4f ms "
                    "per expert -> LLAMA_MOE_CACHE_FEWROW_CPU=auto is R = %d%s\n", cb[0]/wsum, cb[n_rows - 1]/wsum, up, fewrow_use,
                    fewrow_use == 0 ? " (every miss uploads; the zero slots per group stay allocated and idle)" : "");
        }
    }

    // fork (INKCACHEUX): a request ended (server). GS1 per-request line, GS4 periodic save.
    void request_end() {
        // the ONEGRAPH workers update the counters from their own threads: let them consume every published lookup, then read under the mutex
        if (ux.req_stats) {
            for (const auto & og : og_devs) {
                if (og) {
                    og->quiesce();
                }
            }
        }
        llama_moe_warmboot_snapshot wb_snap;
        bool wb_try_save = false;
        {
            std::lock_guard<std::mutex> stats_lk(stats_mu);
            if (ux.req_stats) {
                auto line = [](const char * name, const stats & now, stats & prev) {
                    const size_t hits = now.hits - prev.hits, misses = now.misses - prev.misses;
                    const size_t cpu  = now.cpu - prev.cpu, bytes = now.bytes - prev.bytes;
                    prev = now;
                    if (hits + misses == 0) {
                        return;
                    }
                    LLAMA_LOG_WARN("llama_moe_cache: request %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                            name, hits, misses, cpu, 100.0*hits/(hits + misses), bytes/1024.0/1024.0);
                };
                line("decode", stats_small, req_small);
                line("prompt", stats_large, req_large);
            }
            if (heat.on()) {
                heat.maybe_save();
            }
            if (warmboot.active()) {
                wb_snap = warmboot.snapshot_session();
                wb_try_save = true;
            }
        }
        if (wb_try_save) {
            warmboot.maybe_save_snapshot(wb_snap);
        }
    }
};

#ifdef LLAMA_MOE_CACHE_TEST
// Exercise the real bank rebuild and upload with a host buffer in place of device storage.
bool llama_moe_cache::test_rejected_resize() {
    impl cache;
    cache.og_verify = true;
    cache.ctx_host.reset(ggml_init({ 4096 + 2*ggml_tensor_overhead(), nullptr, false }));
    auto * w = ggml_new_tensor_3d(cache.ctx_host.get(), GGML_TYPE_F32, 64, 1, 4);
    auto * map = ggml_new_tensor_2d(cache.ctx_host.get(), GGML_TYPE_I32, 1, 5);
    auto * slots = (int32_t *) map->data;
    std::fill_n(slots, 4, 3);
    slots[4] = -1;
    for (int i = 0; i < 4*64; ++i) {
        ((float *) w->data)[i] = (float) i;
    }
    auto & d = cache.devices.emplace_back();
    d.buft = ggml_backend_cpu_buffer_type();
    d.ctx.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
    auto & g = cache.groups.emplace_back();
    g.id = 0;
    g.layers = { 0 };
    g.n_canon = 1;
    g.max_n_expert = 4;
    g.max_slots_cap = 4;
    g.n_slots = 3;
    g.ref = { w };
    g.slot_bytes = { w->nb[2] };
    g.banks = { ggml_new_tensor_3d(d.ctx.get(), w->type, 64, 1, 4) };
    d.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(d.ctx.get(), d.buft));
    cache.canon = { 0 };
    auto & layer = cache.layers.emplace_back();
    layer.n_expert = 4;
    layer.slot_map = map;
    layer.experts = { w };

    auto & lru = g.lru;
    lru.init(1, 4, 3);
    lru.slot_map[0] = slots;
    lru.crf[2] = 8.0f; // evicted before, now refilled speculatively
    const llama_moe_cache_verify_routes routes = { 0, 1, { 0, 1, 2 }, { -1, 1, 2 } };
    size_t hits = 0;
    if (!lru.plan(0, routes.ids.data(), 3, 3, 1, 0, [](size_t) { return size_t(0); },
                  cache.fills, cache.cpu, hits, true, 0, nullptr, routes.rows.data())) {
        return false;
    }
    routes.accept(0, 1, 4, [&](int e) { lru.use(0, e); }, [&] { ++lru.clock[0]; });
    if (lru.class_of(1) != 0 || !cache.suspend() || !cache.resize(cache.group_bytes(g, 4)) || !cache.resume(nullptr)) {
        return false;
    }
    for (int e = 0; e < 3; ++e) {
        if (slots[e] != e || lru.list_of[e] != 0 ||
                memcmp((char *) g.banks[0]->data + e*w->nb[2], (char *) w->data + e*w->nb[2], w->nb[2]) != 0) {
            return false;
        }
    }
    return lru.n_slots == 4 && slots[3] == 4 && slots[4] == -1 && lru.clock[0] == 1 &&
           lru.crf[1] == 0.0f && lru.crf[2] == 8.0f && lru.head[0] == 3 && lru.next[3] == 2;
}
#endif

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, bool ploan, int32_t moe_prefetch,
                                 const std::vector<std::pair<ggml_backend_dev_t, size_t>> & dev_budgets, bool kv_lend_banks,
                                 llama_moe_cache_layer_scope scope, bool compact_drafter) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, ploan, moe_prefetch, dev_budgets, kv_lend_banks, scope, compact_drafter)) {
}

size_t llama_moe_cache::total_slots() const {
    size_t n = 0;
    for (const auto & g : pimpl->groups) {
        if (g.n_slots > 0) {
            n += (size_t) g.n_slots;
        }
    }
    return n;
}

size_t llama_moe_cache::total_host_experts() const {
    size_t n = 0;
    for (const auto & g : pimpl->groups) {
        if (g.n_slots > 0 && !g.ref.empty() && g.ref[0] != nullptr) {
            n += (size_t) g.max_slots_cap;
        }
    }
    return n;
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_backend_t llama_moe_cache::backend(int32_t il) const {
    return pimpl->backend(il);
}

int32_t llama_moe_cache::layer_for_experts(const ggml_tensor * w, int32_t model_il) const {
    return pimpl->layer_for_experts(w, model_il);
}

ggml_tensor * llama_moe_cache::get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
    return pimpl->get_slot_map(il, n_tokens, n_expert_used, cpu_part);
}

int64_t llama_moe_cache::get_max_batch() const {
    return pimpl->max_batch;
}

bool llama_moe_cache::pp_direct_enabled() const {
    return pimpl->pp_direct_enabled();
}

bool llama_moe_cache::pp_direct_eligible() const {
    return pimpl->pp_direct_eligible();
}

bool llama_moe_cache::pp_fill_pending() const {
    return pimpl->pp_pending_total.load(std::memory_order_acquire) != 0;
}

size_t llama_moe_cache::pp_fill_pending_count() const {
    return pimpl->pp_pending_total.load(std::memory_order_acquire);
}

bool llama_moe_cache::pp_direct_all_ready(int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->pp_direct_all_ready(n_tokens, n_expert_used);
}

std::string llama_moe_cache::pp_direct_not_ready_reason(int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->pp_direct_not_ready_reason(n_tokens, n_expert_used);
}

bool llama_moe_cache::pp_direct_backfill_missing(int64_t n_tokens, int64_t n_expert_used) {
    return pimpl->pp_direct_backfill_missing(n_tokens, n_expert_used);
}

uint64_t llama_moe_cache::pp_direct_sig(int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->pp_direct_sig(n_tokens, n_expert_used);
}

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w) const {
    return pimpl->get_experts(w);
}

bool llama_moe_cache::owns(const ggml_tensor * w) const {
    return pimpl->owns(w);
}

ggml_tensor * llama_moe_cache::get_cpu_map(int32_t il, int64_t n_tokens) const {
    return pimpl->get_cpu_map(il, n_tokens);
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

void llama_moe_cache::fill_experts_from_dst(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t first, int64_t last) {
    pimpl->fill_experts_from_dst(backend, w, dst, first, last);
}

int64_t llama_moe_cache::peek_experts(ggml_backend_t backend, const ggml_tensor * w, int64_t e, int64_t last) {
    return pimpl->peek_experts(backend, w, e, last);
}

bool llama_moe_cache::snapshot_vram_experts(const ggml_tensor * w_up, const ggml_tensor * w_down, llama_moe_cache_vram_view & out) const {
    return pimpl->snapshot_vram_experts(w_up, w_down, out);
}

size_t llama_moe_cache::suspend() {
    return pimpl->suspend();
}

bool llama_moe_cache::bank_is_sparse_down(const ggml_tensor * w) const {
    return pimpl->bank_is_sparse_down(w);
}

bool llama_moe_cache::resume(const uploader & up) {
    return pimpl->resume(up);
}

bool llama_moe_cache::resize(size_t size) {
    return pimpl->resize(size);
}

size_t llama_moe_cache::size() const {
    return pimpl->live_bytes(); // fork (ING-S1): == bank_bytes() unless tail slots are retired
}

bool llama_moe_cache::kvtail_arm(size_t floor_bytes) {
    return pimpl->kvtail_arm(floor_bytes);
}

bool llama_moe_cache::kvtail_prearm(size_t floor_bytes, size_t live_bytes) {
    return pimpl->kvtail_prearm(floor_bytes, live_bytes);
}

size_t llama_moe_cache::kvtail_drop(size_t bytes, bool * needs_graph_reset) {
    return pimpl->kvtail_drop(bytes, needs_graph_reset);
}

size_t llama_moe_cache::kvtail_live_bytes() const {
    return pimpl->kvtail.armed() ? pimpl->kvtail.mapped() : 0;
}

size_t llama_moe_cache::kvtail_fit_suspended(size_t free, size_t margin) {
    return pimpl->kvtail_fit_suspended(free, margin);
}

size_t llama_moe_cache::kvtail_grow(size_t bytes) {
    return pimpl->kvtail_grow(bytes);
}

size_t llama_moe_cache::kvtail_droppable() const {
    return pimpl->kvtail.droppable();
}

size_t llama_moe_cache::kvtail_retired() const {
    return pimpl->kvtail.retired();
}

bool llama_moe_cache::kvtail_armed() const {
    return pimpl->kvtail.armed();
}

bool llama_moe_cache::kvtail_supported() const {
    return pimpl->kvtail_ok && pimpl->kvtail_device() != nullptr;
}

int32_t llama_moe_cache::kvtail_live_slots() const {
    int32_t total = 0;
    if (pimpl->kvtail.armed()) {
        for (const auto & g : pimpl->kvtail.groups) {
            total += g.n_live;
        }
    } else {
        for (const auto & g : pimpl->groups) {
            total += g.n_slots;
        }
    }
    return total;
}

int32_t llama_moe_cache::kvtail_total_slots() const {
    int32_t total = 0;
    for (const auto & g : pimpl->groups) {
        total += g.n_slots;
    }
    return total;
}

int32_t llama_moe_cache::kvtail_floor_slots() const {
    int32_t total = 0;
    if (pimpl->kvtail.armed()) {
        for (const auto & g : pimpl->kvtail.groups) {
            total += g.n_floor;
        }
    }
    return total;
}

size_t llama_moe_cache::kvtail_mapped_bytes() const {
    if (auto * one = pimpl->kvtail_device()) {
        return pimpl->el_mapped(one->buf.get());
    }
    return pimpl->is_suspended ? 0 : pimpl->bank_bytes();
}

size_t llama_moe_cache::debug_check_slots(size_t * n_checked) {
    return pimpl->debug_check_slots(n_checked);
}

bool llama_moe_cache::suspended() const {
    return pimpl->is_suspended;
}

bool llama_moe_cache::elastic_capable() const {
    if (pimpl->buft_elastic != nullptr) {
        return true;
    }
    for (const auto & d : pimpl->devices) {
        if (d.elastic) {
            return true;
        }
    }
    return false;
}

size_t llama_moe_cache::suspend_keep(size_t keep_bytes) {
    return pimpl->suspend_keep(keep_bytes);
}

bool llama_moe_cache::partial() const {
    return pimpl->is_partial;
}

const int32_t * llama_moe_cache::kept_slots(const ggml_tensor * w, ggml_tensor ** bank, int32_t * n_keep) const {
    return pimpl->kept_slots(w, bank, n_keep);
}

size_t llama_moe_cache::kept_bytes() const {
    return pimpl->kept_bytes();
}

void llama_moe_cache::last_resume(int32_t * n_up, int32_t * n_filled, size_t * bytes, double * map_ms) const {
    *n_up     = pimpl->res_n_up;
    *n_filled = pimpl->res_n_all;
    *bytes    = pimpl->res_bytes;
    *map_ms   = pimpl->res_map_us/1000.0;
}

void llama_moe_cache::set_op_offload(bool on) {
    pimpl->fewrow_op_offload = on;
}

void llama_moe_cache::window_end() {
    pimpl->window_end();
}

bool llama_moe_cache::boundary() const {
    return pimpl->ux.boundary;
}

// fork: the scheduler can reorder sequences or split the view into several ubatches.
void llama_moe_cache::verify_batch(const std::vector<int32_t> & indices) {
    if (pimpl->verify_widths.empty()) {
        return;
    }
    auto * og = pimpl->og_for_dev(0);
    if (og && og->active_mode() != 1) {
        og = nullptr;
    }
    if (og && !pimpl->verify_rows.empty()) {
        og->quiesce(); // finish all-hit records before changing their row mapping
    }
    std::lock_guard<std::mutex> lock(og ? og->mu : pimpl->verify_mu);
    auto & rows = pimpl->verify_rows;
    rows.clear();
    for (int32_t i : indices) {
        auto it = pimpl->verify_widths.upper_bound(i);
        if (it != pimpl->verify_widths.begin()) {
            --it;
            if (i > it->first && i - it->first < it->second) {
                rows.push_back(i);
                continue;
            }
        }
        rows.push_back(-1);
    }
}

bool llama_moe_cache::verify(int32_t root, int32_t width, int32_t kept) {
    if (!pimpl->og_verify) {
        return false;
    }
    auto * og = pimpl->og_for_dev(0);
    if (og && og->active_mode() != 1) {
        og = nullptr;
    }
    if (!og && !pimpl->spec_cache_on) {
        return false; // without ONEGRAPH only with LLAMA_MOE_SPEC_CACHE=1
    }
    auto & widths = pimpl->verify_widths;
    if (og && width == 0 && !widths.empty()) {
        og->quiesce(); // a failed decode may still have pending records
    }
    std::lock_guard<std::mutex> lock(og ? og->mu : pimpl->verify_mu);
    if (width == 0) {
        widths.clear();
        pimpl->verify_routes.clear();
        pimpl->verify_rows.clear();
        return true;
    }
    if (root < 0 || width < 2 || width > 8) {
        return false;
    }
    if (kept == 0) {
        widths[root] = width;
        return true;
    }
    auto it = widths.find(root);
    if (it == widths.end() || it->second != width || kept < 1 || kept > width) {
        return false;
    }
    if (kept > 1 && !pimpl->is_suspended) {
        for (const auto & routes : pimpl->verify_routes) {
            const int32_t il = routes.layer;
            auto & g = pimpl->groups[pimpl->layers[il].ig];
            if (pimpl->ep2) {
                routes.accept(root, kept, pimpl->layers[il].n_expert, [&](int32_t e) {
                    ++pimpl->verify_promotions;
                    auto & elru = g.ep2_lru[e & 1];
                    const int32_t key = elru.make_key(il, e);
                    elru.use(il, key);
                    const int32_t slot = elru.slot_map[il][e];
                    if (slot >= 0 && slot < elru.n_slots) {
                        elru.move(slot, elru.class_of(key));
                    }
                }, [&] {
                    ++g.ep2_lru[0].clock[il];
                    ++g.ep2_lru[1].clock[il];
                });
            } else {
                auto & lru = g.lru;
                routes.accept(root, kept, lru.exp_limit(il), [&](int32_t e) {
                    ++pimpl->verify_promotions;
                    const int32_t key = lru.make_key(il, e);
                    lru.use(il, key);
                    const int32_t slot = lru.slot_map[il][e];
                    if (slot >= 0 && slot < lru.n_slots) {
                        lru.move(slot, lru.class_of(key));
                    }
                }, [&] {
                    ++lru.clock[il];
                });
            }
        }
    }
    widths.erase(it);
    if (widths.empty()) {
        pimpl->verify_routes.clear();
        pimpl->verify_rows.clear();
    }
    return true;
}

void llama_moe_cache::request_end() {
    pimpl->request_end();
}

ggml_tensor * llama_moe_cache::og_slots(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_expert_used,
        ggml_tensor * skip_weights, ggml_tensor * x_latent) const {
    return pimpl->og_slots(ctx, ids, il, n_tokens, n_expert_used, skip_weights, x_latent);
}

bool llama_moe_cache::og_cpu_split_layer_ok(int32_t il) const {
    return pimpl->og_cpu_split_layer_ok(il);
}

ggml_tensor * llama_moe_cache::og_cpu_join(ggml_context * ctx, ggml_tensor * experts, int32_t il, int64_t n_expert_used) const {
    return pimpl->og_cpu_join(ctx, experts, il, n_expert_used);
}

bool llama_moe_cache::og_skip_enabled() const {
    return pimpl->og_skip_on && pimpl->ssd_skip_budget > 0.0f;
}

bool llama_moe_cache::og_joint_skip_ok(int32_t il_leader, int32_t il_partner) const {
    return pimpl->og_joint_skip_ok(il_leader, il_partner);
}

bool llama_moe_cache::og_skip_set_joint_leader(ggml_tensor * leader_og, ggml_tensor * partner_ids, int32_t il_leader, int32_t il_partner) const {
    return pimpl->og_skip_set_joint_leader(leader_og, partner_ids, il_leader, il_partner);
}

bool llama_moe_cache::og_skip_set_joint_follower(ggml_tensor * follower_og, ggml_tensor * leader_og, int32_t follower_offset) const {
    return pimpl->og_skip_set_joint_follower(follower_og, leader_og, follower_offset);
}

ggml_tensor * llama_moe_cache::og_prefetch(ggml_context * ctx, ggml_tensor * pred_ids, int32_t tgt_il) const {
    return pimpl->og_prefetch(ctx, pred_ids, tgt_il);
}

int32_t llama_moe_cache::og_id_limit() const {
    return pimpl->og_id_limit;
}

bool llama_moe_cache::og_nano_enabled() const {
    return (pimpl->og_early || pimpl->og_verify) && og_enabled();
}

bool llama_moe_cache::og_early_demand() const {
    return pimpl->og_early && og_enabled();
}

bool llama_moe_cache::og_prefetch_shares_tail(int32_t il_a, int32_t il_b) const {
    return pimpl->og_prefetch_shares_tail(il_a, il_b);
}

bool llama_moe_cache::needs_bucket_order(int32_t il) const {
    if (il < 0 || pimpl->n_model_layers == 0 || (size_t) il >= pimpl->n_model_layers) {
        return false;
    }
    const size_t n_b = pimpl->layers.size() / pimpl->n_model_layers;
    if (n_b < 2) {
        return false;
    }
    for (size_t b0 = 0; b0 < n_b; ++b0) {
        const int32_t ig = pimpl->layers[(size_t) il + b0 * pimpl->n_model_layers].ig;
        if (ig < 0 || !(pimpl->groups[ig].lru.prior_keep > 0 || og_prefetch_active())) {
            continue;
        }
        for (size_t b1 = b0 + 1; b1 < n_b; ++b1) {
            if (pimpl->layers[(size_t) il + b1 * pimpl->n_model_layers].ig == ig) {
                return true;
            }
        }
    }
    return false;
}

bool llama_moe_cache::og_prefetch_active() const {
    for (const auto & p : pimpl->og_devs) {
        if (p && p->prefetch_active()) {
            return true;
        }
    }
    return false;
}

bool llama_moe_cache::og_idle_prefetch_active() const {
    for (const auto & p : pimpl->og_devs) {
        if (p && p->idle_prefetch_active()) {
            return true;
        }
    }
    return false;
}

int32_t llama_moe_cache::og_prefetch_k() const {
    for (const auto & p : pimpl->og_devs) {
        if (p && p->prefetch_active()) {
            return p->prefetch_k();
        }
    }
    return 0;
}

bool llama_moe_cache::og_exact_active(int32_t il) const {
    return pimpl->og_exact_active(il);
}

bool llama_moe_cache::og_exact_supports_layer(int32_t il, const ggml_tensor * up, const ggml_tensor * down, int64_t n_expert_used) const {
    return pimpl->og_exact_supports_layer(il, up, down, n_expert_used);
}

ggml_tensor * llama_moe_cache::og_exact_begin(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_expert_used, bool proj_pipe) const {
    return pimpl->og_exact_begin(ctx, ids, il, n_tokens, n_expert_used, proj_pipe);
}

ggml_tensor * llama_moe_cache::og_exact_wait(ggml_context * ctx, ggml_tensor * begin_slots, int32_t il, int64_t n_tokens, int64_t n_expert_used, ggml_tensor * ids_keep) const {
    return pimpl->og_exact_wait(ctx, begin_slots, il, n_tokens, n_expert_used, ids_keep);
}

ggml_tensor * llama_moe_cache::og_exact_wait_up(ggml_context * ctx, ggml_tensor * begin_slots, int32_t il, int64_t n_tokens, int64_t n_expert_used, ggml_tensor * ids_keep) const {
    return pimpl->og_exact_wait_up(ctx, begin_slots, il, n_tokens, n_expert_used, ids_keep);
}

ggml_tensor * llama_moe_cache::og_exact_wait_down(ggml_context * ctx, ggml_tensor * up_slots, int32_t il, int64_t n_tokens, int64_t n_expert_used) const {
    return pimpl->og_exact_wait_down(ctx, up_slots, il, n_tokens, n_expert_used);
}

bool llama_moe_cache::og_exact_verify_enabled() const {
    return pimpl->og_exact_verify_enabled();
}

bool llama_moe_cache::og_exact_verify_active(int32_t il) const {
    return pimpl->og_exact_verify_active(il);
}

bool llama_moe_cache::og_exact_verify_preflight(int32_t n_tokens, int32_t n_skip_prefix, int32_t n_guaranteed,
        int32_t n_used_max, bool is_replay, int32_t & out_reject_reason) const {
    return pimpl->og_exact_verify_preflight(n_tokens, n_skip_prefix, n_guaranteed, n_used_max, is_replay, out_reject_reason);
}

int32_t llama_moe_cache::og_exact_vstage_slots() const {
    return pimpl->og_exact_vstage_slots();
}

int32_t llama_moe_cache::og_exact_min_live_slots() const {
    return pimpl->og_exact_min_live_slots();
}

ggml_tensor * llama_moe_cache::og_exact_verify(ggml_context * ctx, ggml_tensor * ids, int32_t il, int64_t n_tokens, int64_t n_expert_used,
        int32_t n_guaranteed, int32_t n_skip_prefix, bool is_replay) const {
    return pimpl->og_exact_verify(ctx, ids, il, n_tokens, n_expert_used, n_guaranteed, n_skip_prefix, is_replay);
}

void llama_moe_cache::og_exact_verify_submit(int32_t seq_id, uint64_t token, int32_t n_guaranteed, int32_t n_total,
        int32_t n_skip_prefix, bool is_replay) {
    pimpl->og_exact_verify_submit(seq_id, token, n_guaranteed, n_total, n_skip_prefix, is_replay);
}

bool llama_moe_cache::og_stats(int32_t il, llama_moe_og_stats & out) {
    out = {};
    if (il < 0 || il >= (int32_t) pimpl->layers.size() || pimpl->layers[il].ig < 0) {
        return false;
    }
    auto & g = pimpl->groups[pimpl->layers[il].ig];
    auto * og = pimpl->og_for_dev(g.id);
    if (!og || !g.n_slots) {
        return false;
    }
    og->quiesce();
    out.verify = og->get_verify_stats();
    og->get_exact_stats(out.exact);
    std::lock_guard<std::mutex> lock(og->mu);
    out.slots = g.n_slots;
    out.clock = g.lru.clock[pimpl->canon[il]];
    out.filled = g.lru.n_filled;
    out.visits = og->n_visits;
    out.evictions = og->n_evictions;
    std::lock_guard<std::mutex> stats_lock(pimpl->stats_mu);
    out.misses = pimpl->stats_small.misses;
    return true;
}

bool llama_moe_cache::og_exact_verify_collect(int32_t seq_id, llama_moe_verify_armed & arm) {
    return pimpl->og_exact_verify_collect(seq_id, arm);
}

void llama_moe_cache::og_exact_verify_detach(int32_t seq_id, uint64_t token) {
    pimpl->og_exact_verify_detach(seq_id, token);
}

llama_moe_verify_tx_tracker & llama_moe_cache::verify_tracker() {
    return pimpl->verify_tx;
}

void llama_moe_cache::og_exact_verify_cancel_all() {
    pimpl->og_exact_verify_cancel_all();
}

bool llama_moe_cache::og_exact_verify_commit(int32_t seq_id, uint64_t token, int32_t n_accepted_rows) {
    return pimpl->og_exact_verify_commit(seq_id, token, n_accepted_rows);
}

void llama_moe_cache::og_exact_verify_note_unsupported(int32_t reason, int32_t n_tokens, int32_t n_guaranteed, int32_t n_used) {
    pimpl->og_exact_verify_note_unsupported(reason, n_tokens, n_guaranteed, n_used);
}

bool llama_moe_cache::og_enabled() const {
    for (const auto & p : pimpl->og_devs) {
        if (p && p->active_mode() == 1) { // pin-only (=2) keeps the regular lookups: nothing to check or wait for
            return true;
        }
    }
    return false;
}

bool llama_moe_cache::xbyte_row_stats(uint64_t * misses, uint64_t * bytes, uint64_t * lookups, int32_t n_rows) const {
    if (!pimpl->xbyte_on || pimpl->ep2) {
        return false;
    }
    for (int32_t r = 0; r < n_rows; ++r) {
        const bool in = r < impl::xbyte_rows;
        if (misses)  { misses[r]  = in ? pimpl->xbyte_stats[r].misses.load(std::memory_order_relaxed)  : 0; }
        if (bytes)   { bytes[r]   = in ? pimpl->xbyte_stats[r].bytes.load(std::memory_order_relaxed)   : 0; }
        if (lookups) { lookups[r] = in ? pimpl->xbyte_stats[r].lookups.load(std::memory_order_relaxed) : 0; }
    }
    return true;
}

void llama_moe_cache::og_check_result() {
    for (const auto & p : pimpl->og_devs) {
        if (p) {
            p->check_result();
        }
    }
}
void llama_moe_cache::og_prepare() {
    // Blocker #5: NEVER infer acceptance from another graph starting; detach any active unclosed verify round
    // (rolling back temporary execution-slot borrows with 0 credit) while preserving route rows for explicit commit.
    pimpl->og_exact_verify_detach(-1, 0);
    // Discard any incomplete multi-projection prefill reservations before ONEGRAPH runs or checks invariants.
    if (pimpl->pp_pending_total.load(std::memory_order_acquire) != 0) {
        const impl::og_guard og_lock = pimpl->og_hold(false);
        pimpl->pp_fill_discard_pending();
    }
    // [CACHE-PRIOR] no refresh here: the only refresh of a compute is in the synchronized prior input step
    // (cache_prior_exec_begin), immediately before the snapshot, so the router's bonuses and the accounting snapshot are the
    // same bytes. KNOWN LIMITATION: a RAM-tier or KVTAIL residency change that completes after that step and before the
    // graph runs is picked up at the NEXT compute (the router then uses slightly older bonuses than the live residency: a
    // late or missing bonus, never a wrong expert weight).
    bool any_pf = false;
    for (const auto & p : pimpl->og_devs) {
        if (p && p->prefetch_active()) {
            any_pf = true;
            break;
        }
    }
    if (!pimpl->is_suspended && any_pf && pimpl->og_pf_paused) {
        pimpl->og_pf_refresh(true);
    }
    for (const auto & p : pimpl->og_devs) {
        if (p) {
            p->prepare();
        }
    }
}

void llama_moe_cache::calibrate(int32_t n_threads, int32_t n_threads_batch) {
    pimpl->calibrate(n_threads, n_threads_batch);
}

bool llama_moe_cache::trace_scores_enabled() const {
    return pimpl->trace_scores != nullptr;
}

bool llama_moe_cache::ssd_skip_enabled() const {
    return pimpl->ssd_skip_budget > 0.0f;
}

bool llama_moe_cache::cache_prior_enabled() const {
    return pimpl->prior_on;
}

bool llama_moe_cache::is_compact_drafter() const {
    return pimpl->compact_drafter;
}

int32_t llama_moe_cache::cache_prior_protect_top() const {
    return pimpl->prior_code_cfg.enabled ? pimpl->prior_code_cfg.protect_low : pimpl->prior_protect_top;
}

bool llama_moe_cache::cache_prior_code_dyn_enabled() const {
    return pimpl->prior_on && pimpl->prior_code_cfg.enabled;
}

int32_t llama_moe_cache::cache_prior_protect_top_high() const {
    return pimpl->prior_code_cfg.enabled ? pimpl->prior_code_cfg.protect_high : pimpl->prior_protect_top;
}

float llama_moe_cache::cache_prior_margin_tau() const {
    return pimpl->prior_on ? pimpl->prior_margin_tau : 0.0f;
}

void llama_moe_cache::cache_prior_code_reset(int32_t seq_id) const {
    if (!pimpl->prior_code_cfg.enabled) {
        return;
    }
    std::lock_guard<std::mutex> clk(pimpl->prior_code_mu);
    pimpl->prior_code_tracker.reset_seq(seq_id);
}

ggml_tensor * llama_moe_cache::get_cache_prior_bias(int32_t model_il) const {
    if (!pimpl->prior_on || pimpl->is_suspended || model_il < 0 || (size_t) model_il >= pimpl->prior_bias.size()) {
        return nullptr;
    }
    if (pimpl->cache_prior_layer_scale_at(model_il) <= 0.0f) {
        return nullptr;
    }
    return pimpl->prior_bias[(size_t) model_il];
}

void llama_moe_cache::cache_prior_set_decode(bool generation) const {
    pimpl->prior_decode_tag = generation;
    std::lock_guard<std::mutex> plk(pimpl->prior_og_mu);
    std::fill(pimpl->prior_layer_on.begin(), pimpl->prior_layer_on.end(), 0u);
    pimpl->prior_exec_on    = false; // no snapshot is valid until a graph input marks this compute eligible
}

float llama_moe_cache::cache_prior_exec_begin(int64_t n_tokens, const std::vector<int32_t> & layers) const {
    llama_ubatch tmp{};
    tmp.n_tokens = (uint32_t) std::max<int64_t>(0, n_tokens);
    return cache_prior_exec_begin_ex(&tmp, layers, nullptr, nullptr);
}

float llama_moe_cache::cache_prior_exec_begin_ex(
        const llama_ubatch * ubatch, const std::vector<int32_t> & layers,
        float * out_prot_sel, float * out_prot_inv) const {
    impl & m = *pimpl;
    const int64_t n_tokens = ubatch ? (int64_t) ubatch->n_tokens : 0;
    const bool on = m.prior_on && !m.is_suspended && llama_moe_cache_prior_eligible(m.prior_decode_tag, n_tokens);

    float eff_scale = on ? 1.0f : 0.0f;
    float prot_sel  = 0.0f;
    float prot_inv  = 1.0f;
    if (m.prior_code_cfg.enabled) {
        llama_code_mode_output co;
        {
            std::lock_guard<std::mutex> clk(m.prior_code_mu);
            co = m.prior_code_tracker.update(
                    on,
                    ubatch ? ubatch->token    : nullptr,
                    ubatch ? ubatch->pos      : nullptr,
                    ubatch ? ubatch->n_seq_id : nullptr,
                    ubatch ? ubatch->seq_id   : nullptr,
                    n_tokens,
                    m.prior_code_table);
        }
        eff_scale = on ? co.eff_scale : 0.0f;
        prot_sel  = on ? co.prot_sel  : 0.0f;
        prot_inv  = on ? co.prot_inv  : 1.0f;
        if (on && co.in_code && !m.prior_code_dyn_logged) {
            m.prior_code_dyn_logged = true;
            LLAMA_LOG_WARN("%s: [CACHE-PRIOR-CODE-DYN] ENGAGED (code_score=%.3f, protect_top=%d, eff_scale=%.3f)\n",
                    __func__, co.code_score, co.protect_top, eff_scale);
        }
    }
    if (out_prot_sel) { *out_prot_sel = prot_sel; }
    if (out_prot_inv) { *out_prot_inv = prot_inv; }

    std::vector<int32_t> to_upload;
    int32_t og_log_il = -1;
    int32_t og_log_nz = 0;
    {
        // Quiesce and hold active ONEGRAPH workers while reading slot_map & updating prior_res_snap (zero-cost when ONEGRAPH is off).
        const impl::og_guard og_lock = on ? m.og_hold(false) : impl::og_guard{};
        if (on && m.prior_compact_warmup_gate) {
            int64_t total_slots  = 0;
            int64_t filled_slots = 0;
            bool    all_layers_ready = true;
            for (const impl::group & g : m.groups) {
                if (g.n_slots <= 0) {
                    continue;
                }
                total_slots += g.n_slots;
                for (int32_t cil : g.layers) {
                    if (m.canon[(size_t) cil] != cil) {
                        continue;
                    }
                    const int32_t * sm = g.lru.slot_map[(size_t) cil];
                    int64_t layer_filled = 0;
                    if (sm != nullptr) {
                        const int32_t lim = g.lru.exp_limit(cil);
                        for (int32_t e = 0; e < lim; ++e) {
                            if (sm[e] >= 0 && sm[e] < g.n_slots) {
                                layer_filled++;
                            }
                        }
                    }
                    filled_slots += layer_filled;
                    if (layer_filled < m.n_expert_used) {
                        all_layers_ready = false;
                    }
                }
            }
            const int64_t need_slots = std::max<int64_t>(
                    m.n_expert_used,
                    (total_slots * std::clamp<int64_t>(m.prior_compact_warmup_pct, 10, 100) + 99) / 100);
            if (total_slots <= 0 || !all_layers_ready || filled_slots < need_slots) {
                eff_scale = 0.0f;
            } else if (!m.prior_compact_warm_logged) {
                m.prior_compact_warm_logged = true;
                LLAMA_LOG_WARN("%s: [COMPACT-MOE-DRAFTER] hot cache warm (%lld/%lld slots populated) -> "
                        "resident-only zero-PCIe-miss draft routing ACTIVE\n",
                        __func__, (long long) filled_slots, (long long) total_slots);
            }
        }
        const bool apply_prior = on && eff_scale > 0.0f;
        if (apply_prior) {
            m.cache_prior_prepare_pending(to_upload);
            m.cache_prior_snapshot();
        }
        {
            std::lock_guard<std::mutex> plk(m.prior_og_mu);
            m.prior_exec_on = apply_prior;
            std::fill(m.prior_layer_on.begin(), m.prior_layer_on.end(), 0u);
            if (apply_prior) {
                for (int32_t il : layers) {
                    if (il >= 0 && (size_t) il < m.prior_layer_on.size()) {
                        m.prior_layer_on[(size_t) il] = 1u;
                        if (og_log_il < 0 && !m.prior_engaged_logged && m.og_any() &&
                                (size_t) il < m.prior_nz_snap.size() && m.prior_nz_snap[(size_t) il] > 0) {
                            og_log_il = il;
                            og_log_nz = m.prior_nz_snap[(size_t) il];
                        }
                    }
                }
            }
        }
    }
    m.cache_prior_upload_batch(to_upload);
    if (og_log_il >= 0) {
        m.prior_engaged_logged = true;
        LLAMA_LOG_WARN("%s: [CACHE-PRIOR] ENGAGED at layer %d (vram_bonus=%.4f, ram_bonus=%.4f, protect_top=%d, margin_tau=%.4f, code_dyn=%d, nonzero_experts=%d/%d, onegraph=1)\n",
                __func__, og_log_il, m.prior_vram_bonus, m.prior_ram_bonus, m.prior_protect_top, m.prior_margin_tau, (int) m.prior_code_cfg.enabled, og_log_nz, m.prior_n_expert);
    }
    return eff_scale;
}

bool llama_moe_cache::cache_prior_admits(int32_t model_il, int64_t n_tokens, int64_t n_expert_used) const {
    const impl & m = *pimpl;
    if (!m.prior_on || m.is_suspended || model_il < 0 || m.n_model_layers == 0 || n_tokens > m.max_batch) {
        return false;
    }
    bool any = false;
    for (size_t cil = (size_t) model_il; cil < m.layers.size(); cil += m.n_model_layers) {
        if (m.layers[cil].ig < 0) {
            continue; // uncached bucket: no callback, its residency is permanent (or cold) and was set at init
        }
        if (m.get_slot_map((int32_t) cil, n_tokens, n_expert_used, false) == nullptr) {
            return false;
        }
        any = true;
    }
    return any;
}

void llama_moe_cache::set_decode_weights(int32_t il, ggml_tensor * weights) const {
    if (il >= 0 && (size_t) il < pimpl->layers.size()) {
        pimpl->layers[il].decode_weights = weights;
    }
}

bool llama_moe_cache::is_ep2() const {
    return pimpl->ep2;
}

ggml_tensor * llama_moe_cache::get_ep2_pass_map(int32_t il) const {
    return pimpl->get_ep2_pass_map(il);
}

bool llama_moe_cache::ep2_copy_expert(int dev_idx, ggml_backend_t simple_be, const ggml_tensor * w, ggml_tensor * simple_dst, int64_t e) {
    return pimpl->ep2_copy_expert(dev_idx, simple_be, w, simple_dst, e);
}

size_t llama_moe_cache::allocated_bytes() const {
    size_t bytes = 0;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            bytes += d.elastic ? pimpl->el_mapped(d.buf.get()) : ggml_backend_buffer_get_size(d.buf.get());
        }
        if (d.prior_buf) {
            bytes += ggml_backend_buffer_get_size(d.prior_buf.get());
        }
    }
    return bytes;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            // fork (ING-S1c item 1): a HEADROOM bank buffer is reserved at the cap: report the mapped bytes
            const bool head = pimpl->kvtail_headroom && pimpl->kvtail.armed() && d.elastic && pimpl->el_mapped;
            res[ggml_backend_buffer_get_type(d.buf.get())] += head ? pimpl->el_mapped(d.buf.get()) : d.buf_size;
        }
        if (d.prior_buf) {
            res[ggml_backend_buffer_get_type(d.prior_buf.get())] += d.prior_buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}

size_t llama_model_host_expert_bytes(const struct llama_model * model) {
    return model ? llama_moe_cache_host_expert_bytes(*model) : 0;
}

static size_t llama_moe_cache_total_expert_bytes(const llama_model & model) {
    if (model.hparams.n_expert == 0) {
        return 0;
    }
    size_t total = 0;
    std::vector<std::vector<ggml_tensor *>> seen;
    for (const auto & layer : model.layers) {
        for (int b = 0; b < (layer.has_moe_bucket_split() ? layer.bucket_count() : 1); ++b) {
            auto experts = llama_moe_cache_layer_experts_bucket(layer, b);
            if (experts.empty() || std::find(seen.begin(), seen.end(), experts) != seen.end()) {
                continue;
            }
            seen.push_back(experts);
            for (const ggml_tensor * t : experts) {
                total += t->nb[1] * t->ne[1] * t->ne[2];
            }
        }
    }
    return total;
}

size_t llama_model_total_expert_bytes(const struct llama_model * model) {
    return model ? llama_moe_cache_total_expert_bytes(*model) : 0;
}
