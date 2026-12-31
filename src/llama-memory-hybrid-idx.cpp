#include "llama-memory-hybrid-idx.h"
#include "llama-hydra.h"

#include "ggml-tree1seq.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cerrno>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>


//
// llama_memory_hybrid_idx
//

namespace {

// fork: keep the original path available for exact token comparisons.
bool kpool_incremental() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_MTP_POOL_INCREMENTAL");
        return value == nullptr || std::atoi(value) != 0;  // default on (owner 2026-10-22); 0 turns it off
    }();
    return enabled;
}

// The last padded pool is always unused; use coarse 2048-pool buckets to curb CUDA graph recaptures.
uint32_t kpool_pad(uint32_t n_pool) {
    return std::max<uint32_t>(2048u, GGML_PAD(n_pool + 1, 2048u));
}

}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // fork: cache pool inputs with the layout, including B1 snapshots.
        std::vector<int32_t> pool_cells;
        std::vector<int32_t> pool_idxs;
        std::vector<llama_pos> pool_end;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;
    std::vector<uint32_t> rep_count;

    // Persistent compact pool slot allocator keyed by representative cell, tied to rep_count.
    uint32_t compact_n_slots   = 0;
    uint32_t compact_tree_base = 0;
    uint32_t compact_tree_cap  = 0;
    uint32_t compact_dead_slot = 0;
    uint32_t compact_next_slot = 0;
    uint32_t compact_n_live    = 0;
    std::vector<int32_t>  compact_slot_of_rep;
    std::vector<uint32_t> compact_free_slots;
    std::vector<uint8_t>  compact_slot_live;
    std::vector<uint32_t> compact_slot_refs; // total pool references per compact slot (CoW across streams shares a slot)

    bool has_compact() const {
        return !compact_slot_of_rep.empty();
    }

    void ensure_init(size_t n_rep_total, bool compact, uint32_t capacity, uint32_t tree_extra) {
        if (rep_count.empty()) {
            rep_count.assign(n_rep_total, 0);
        } else {
            GGML_ASSERT(rep_count.size() == n_rep_total);
        }
        if (compact && compact_slot_of_rep.empty()) {
            GGML_ASSERT(capacity >= tree_extra + 2);
            compact_dead_slot = capacity - 1;
            compact_n_slots   = capacity - 1 - tree_extra;
            compact_tree_base = compact_n_slots;
            compact_tree_cap  = tree_extra;
            compact_next_slot = 0;
            compact_n_live    = 0;
            compact_slot_of_rep.assign(n_rep_total, -1);
            compact_free_slots.clear();
            compact_slot_live.assign(capacity, 0);
            compact_slot_refs.assign(capacity, 0);
        }
    }

    uint32_t alloc_raw_slot() {
        uint32_t slot = 0;
        if (!compact_free_slots.empty()) {
            slot = compact_free_slots.back();
            compact_free_slots.pop_back();
        } else {
            GGML_ASSERT(compact_next_slot < compact_n_slots);
            slot = compact_next_slot++;
        }
        GGML_ASSERT(slot < compact_n_slots);
        GGML_ASSERT(compact_slot_live[slot] == 0 && compact_slot_refs[slot] == 0);
        compact_slot_live[slot] = 1;
        ++compact_n_live;
        return slot;
    }

    void free_unused_raw_slot(uint32_t slot) {
        GGML_ASSERT(slot < compact_n_slots);
        GGML_ASSERT(compact_slot_live[slot] != 0 && compact_slot_refs[slot] == 0);
        compact_free_slots.push_back(slot);
        compact_slot_live[slot] = 0;
        GGML_ASSERT(compact_n_live > 0);
        --compact_n_live;
    }

    void retain_rep_slot(int32_t rep) {
        GGML_ASSERT(rep >= 0 && (size_t) rep < rep_count.size());
        ++rep_count[rep];
        if (!has_compact()) {
            return;
        }
        int32_t slot = compact_slot_of_rep[rep];
        if (slot < 0) {
            slot = (int32_t) alloc_raw_slot();
            compact_slot_of_rep[rep] = slot;
        } else {
            GGML_ASSERT((uint32_t) slot < compact_n_slots && compact_slot_live[slot] != 0);
        }
        ++compact_slot_refs[slot];
    }

    void release_rep(int32_t rep) {
        GGML_ASSERT(rep >= 0 && (size_t) rep < rep_count.size());
        auto & refs = rep_count[rep];
        GGML_ASSERT(refs > 0);
        --refs;
        if (!has_compact()) {
            return;
        }
        const int32_t slot = compact_slot_of_rep[rep];
        GGML_ASSERT(slot >= 0 && (uint32_t) slot < compact_n_slots && compact_slot_live[slot] != 0);
        if (refs == 0) {
            compact_slot_of_rep[rep] = -1;
        }
        GGML_ASSERT(compact_slot_refs[slot] > 0);
        if (--compact_slot_refs[slot] == 0) {
            free_unused_raw_slot((uint32_t) slot);
        }
    }

    void reset_slot_pool_if_empty() {
        if (!has_compact() || n_pool_real != 0) {
            return;
        }
        GGML_ASSERT(compact_n_live == 0);
        compact_next_slot = 0;
        compact_free_slots.clear();
        std::fill(compact_slot_live.begin(), compact_slot_live.end(), 0);
        std::fill(compact_slot_refs.begin(), compact_slot_refs.end(), 0);
    }
};

// What the indexer caches put on each card behind the attention cache: one pooled F16 key per indexer_kpool cells, or without compact pools every
// row of every cell. An upper bound: Q8_0 pools are smaller.
static llama_sj_kvarn_config count_indexer(llama_sj_kvarn_config cfg, const llama_model & model, const llama_memory_i::layer_filter_cb & filter_idx,
        uint32_t kv_size, uint32_t n_seq_max, bool offload, ggml_backend_dev_t dev_override) {
    const auto & hp = model.hparams;
    if (!cfg.enabled() || !filter_idx || !offload) {
        return cfg;
    }
    const char * compact = std::getenv("LLAMA_QSA_POOL_COMPACT");
    const bool pooled = compact && std::atoi(compact) != 0 && model.graph_family() == LLM_ARCH_QWEN4EXP && hp.indexer_kpool > 1;
    const size_t rows = pooled ? size_t(kv_size/hp.indexer_kpool)*n_seq_max + 2 : size_t(kv_size)*n_seq_max*std::max<uint32_t>(1, hp.indexer_kpool_row);
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        ggml_backend_dev_t dev = filter_idx(il) ? (dev_override ? dev_override : model.dev_layer(il)) : nullptr;
        if (dev) {
            cfg.beside[dev] += rows*hp.indexer_head_size*sizeof(ggml_fp16_t);
        }
    }
    return cfg;
}

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   gdn_replay_req,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx,
      llama_sj_kvarn_config   sj_kvarn,
                   uint32_t   idx_ring_win,
         ggml_backend_dev_t   dev_override) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, gdn_replay_req, offload, unified,
        filter_attn, filter_recr,
        0, nullptr, 0, count_indexer(sj_kvarn, model, filter_idx, kv_size, n_seq_max, offload, dev_override), dev_override),
    compact_pool([&] {
        const char * value = std::getenv("LLAMA_QSA_POOL_COMPACT");
        const char * inc   = std::getenv("LLAMA_MTP_POOL_INCREMENTAL");
        const bool incremental = inc == nullptr || std::atoi(inc) != 0;
        const bool rotating = type_k == GGML_TYPE_TURBO2_0 || type_k == GGML_TYPE_TURBO3_0 ||
                type_k == GGML_TYPE_TURBO4_0 || type_k == GGML_TYPE_TQ5_0 || type_k == GGML_TYPE_TQ6_0;
        // fork (Q4ARCH-G4): allow compact indexer pool + host raw keys on Qwen4 MTP (saves 62 MiB VRAM at -c 131072);
        // LLAMA_Q4_MTP_UB=0 restores the prior uncompacted MTP indexer buffer.
        const char * q4_mtp = std::getenv("LLAMA_Q4_MTP_UB");
        const bool mtp_compact = offload && (q4_mtp == nullptr || std::atoi(q4_mtp) != 0);
        // Allow compact GPU indexer pool + host raw keys even on windowed QSA rings (n_swa > 0, e.g. MTP
        // draft windows) so windowed MTP does not fall back to uncompacted 2x F16 GPU indexer storage.
        return value && std::atoi(value) != 0 && incremental && filter_idx &&
                model.graph_family() == LLM_ARCH_QWEN4EXP && (!filter_idx(model.hparams.n_layer()) || mtp_compact) &&
                model.hparams.indexer_kpool_by_order && model.hparams.indexer_kpool > 1 &&
                model.hparams.indexer_kpool_row == 2 &&
                (sj_kvarn.enabled() || rotating || type_k == GGML_TYPE_F16);
    }()),
    host_raw([&] {
        const char * cow = std::getenv("LLAMA_Q4_KV_COW");
        if (cow && std::atoi(cow) != 0 && compact_pool && get_mem_attn()->has_cow_pages()) {
            return false;
        }
        const char * value = std::getenv("LLAMA_QSA_RAW_HOST");
        return compact_pool && (!value || std::atoi(value) != 0);
    }()),
    pool_q8([&] {
        // SWA MTP draft rings use I32[4] two-range masks and stay on F16 compact pools;
        // trunk QSA contexts (n_swa == 0) use Q8_0 + WHT-128 INT8 TC at >= 1M ctx or LLAMA_QSA_POOL_Q8=1.
        if (!compact_pool || n_swa > 0 || swa_type != LLAMA_SWA_TYPE_NONE ||
                model.hparams.indexer_head_size % ggml_blck_size(GGML_TYPE_Q8_0) != 0) {
            return false;
        }
        const char * value = std::getenv("LLAMA_QSA_POOL_Q8");
        if (value && value[0] != '\0') {
            return std::atoi(value) != 0;
        }
        // Optional allocated-context cutover threshold in tokens (total_ctx = kv_size * active streams,
        // matching pool_storage capacity). Default: auto-engage at >= 1,048,576 total ctx (1M), saving
        // ~300 MiB VRAM on Qwen4-35B while keeping <=512K bit-identical to F16 unless LLAMA_QSA_POOL_Q8=1.
        // Set LLAMA_QSA_POOL_Q8=0 to disable unconditionally, or LLAMA_QSA_POOL_Q8_MIN_CTX=<tokens> to tune.
        const char * min_ctx_env = std::getenv("LLAMA_QSA_POOL_Q8_MIN_CTX");
        uint64_t thresh = 1048576ull;
        if (min_ctx_env && min_ctx_env[0] != '\0') {
            if (min_ctx_env[0] < '0' || min_ctx_env[0] > '9') {
                return false;
            }
            char * end = nullptr;
            errno = 0;
            const unsigned long long parsed = std::strtoull(min_ctx_env, &end, 10);
            if (errno != 0 || end == min_ctx_env || *end != '\0' || parsed == 0ull) {
                return false;
            }
            thresh = (uint64_t) parsed;
        }
        const bool unified_idx = unified && !sj_kvarn.enabled();
        const uint64_t total_ctx = (uint64_t) kv_size * (unified_idx ? 1u : n_seq_max);
        return total_ctx >= thresh;
    }()),
    pool_q8_rot([&] {
        if (!pool_q8 || model.hparams.indexer_head_size != 128) {
            return false;
        }
        const char * value = std::getenv("LLAMA_QSA_POOL_Q8_ROT");
        if (value && value[0] != '\0') {
            return std::atoi(value) != 0;
        }
        // Default ON when pool_q8 is active on d=128 and fused pool update is not disabled
        // (eliminates Q8_0 E21 KLD penalty: -0.00045 vs F16); LLAMA_QSA_POOL_Q8_ROT=0 disables it.
        const char * pu = std::getenv("LLAMA_QSA_POOL_UPDATE");
        if (pu && pu[0] != '\0' && std::atoi(pu) == 0) {
            return false;
        }
        return true;
    }()),
    idx_ring_rows([&] {
        const bool unified_idx = unified && !sj_kvarn.enabled();
        if (!compact_pool || !filter_idx || n_swa > 0 || swa_type != LLAMA_SWA_TYPE_NONE ||
                (unified_idx && n_seq_max > 1)) {
            return 0u;
        }
        const char * value = std::getenv("LLAMA_QSA_IDX_RING");
        if (value && std::atoi(value) == 0) {
            return 0u;
        }
        const uint32_t win  = std::max<uint32_t>(idx_ring_win, 512u);
        const uint32_t cand = GGML_PAD(std::max<uint32_t>(8192u, 2u * win + model.hparams.indexer_kpool + 64u), 256u);
        return kv_size > cand ? cand : 0u;
    }()),
    selfcommit_mode(std::max(llama_selfcommit_mode(), llama_q4s_win_mode())),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 && !compact_pool ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        // the indexer gathers its raw keys with GET_ROWS. The WHT-rotating KV types (turbo*, tq5_0, tq6_0, and the
        // SJ-KVaRN staging type) rotate on write and have no GET_ROWS kernel on any backend, so their indexer keys stay
        // f16. With SJ-KVaRN the attention cache keeps one stream per sequence, and the indexer must use the same
        // streams, since cell j is the same token in both.
        const bool rotating_k = type_k == GGML_TYPE_TURBO2_0 || type_k == GGML_TYPE_TURBO3_0 || type_k == GGML_TYPE_TURBO4_0 ||
                                type_k == GGML_TYPE_TQ5_0    || type_k == GGML_TYPE_TQ6_0;
        ggml_type type_k_idx = sj_kvarn.enabled() || rotating_k ? GGML_TYPE_F16 : type_k;
        ggml_type type_v_idx = sj_kvarn.enabled() || rotating_k ? GGML_TYPE_F16 : type_v; // no V rows are cached
        // NemoChonk: indexer keys are 8-bit in the reference model (dsa.fp8_indexer; Jake 12-17: Q8_0 default on every target).
        // Q8_0 and Q4_0 both have GET_ROWS / SET_ROWS kernels and Ampere INT8 TC / DP4A lightning-indexer scorers on CUDA
        // (plus CPU reference support), and are non-rotating so they sit cleanly beside an SJ-KVaRN 4/4 attention cache.
        // Opt-in override: LLAMA_NANO_IDX_KV_TYPE=f16|q8_0|q4_0 (legacy LLAMA_NC_IDX_TYPE also honored when unset).
        if (model.graph_family() == LLM_ARCH_NEMOCHONK) {
            const char * env_nano = std::getenv("LLAMA_NANO_IDX_KV_TYPE");
            const char * env_nc   = std::getenv("LLAMA_NC_IDX_TYPE");
            bool invalid_env = false;
            bool unaligned   = false;
            const ggml_type nc_type = llama_nano_idx_kv_type_parse(
                    env_nano, env_nc, model.hparams.indexer_head_size, &invalid_env, &unaligned);
            const char * active_env_name = (env_nano && env_nano[0]) ? "LLAMA_NANO_IDX_KV_TYPE" : "LLAMA_NC_IDX_TYPE";
            const char * active_env_val  = (env_nano && env_nano[0]) ? env_nano : (env_nc ? env_nc : "");
            if (invalid_env) {
                LLAMA_LOG_WARN("%s: ignoring invalid %s='%s' (valid: f16|q8_0|q4_0); using %s\n",
                        __func__, active_env_name, active_env_val, ggml_type_name(nc_type));
            } else if (unaligned) {
                LLAMA_LOG_WARN("%s: %s='%s' requires indexer_head_size (%u) divisible by block size; falling back to %s\n",
                        __func__, active_env_name, active_env_val, model.hparams.indexer_head_size, ggml_type_name(nc_type));
            }
            type_k_idx = type_v_idx = nc_type;
        }
        const bool      unified_idx = unified && !sj_kvarn.enabled();

        if (llama_nemochonk_idx_unified_trap(model.graph_family(), model.split_mode(), unified, sj_kvarn.enabled(), sj_kvarn.shared_pool, n_seq_max)) {
            const char * ok_env = std::getenv("LLAMA_NC_IDX_UNIFIED_OK");
            const bool allow_override = ok_env != nullptr && std::atoi(ok_env) != 0;
            LLAMA_LOG_WARN("%s: --kv-unified with SJ-KVaRN on nemochonk -sm tensor allocates %u separate indexer streams "
                    "of %u cells each (%ux indexer VRAM; shared indexer pool not yet supported); omit --kv-unified for exact 1x indexer allocation\n",
                    __func__, n_seq_max, kv_size, n_seq_max);
            if (!allow_override) {
                throw std::runtime_error(format(
                        "nemochonk -sm tensor with SJ-KVaRN does not support --kv-unified for n_seq_max=%u "
                        "(would allocate %ux indexer VRAM = %u streams x %u cells); omit --kv-unified or set LLAMA_NC_IDX_UNIFIED_OK=1 to override",
                        n_seq_max, n_seq_max, n_seq_max, kv_size));
            }
        }

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells, type = %s\n", __func__, kv_size, ggml_type_name(type_k_idx));

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k_idx, type_v_idx, /* v_trans = */ false, offload, unified_idx,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_", 0, nullptr, 0, llama_sj_kvarn_config(), host_raw,
            /* is_indexer = */ false, /* dev_override = */ dev_override, idx_ring_rows);
    }()) {
    if (mem_idx) {
        mem_idx->set_pad_peer(get_mem_attn()); // cell j is the same token in both caches, so n_kv must match
    }
    if (compact_pool) {
        if (idx_ring_rows > 0 && mem_idx && !mem_idx->get_layer_ids().empty()) {
            const uint32_t nl_idx = (uint32_t) mem_idx->get_layer_ids().size();
            const size_t row_b    = mem_idx->get_k_storage(mem_idx->get_layer_ids()[0])->nb[1];
            const double saved_mib = double((uint64_t) (mem_idx->get_size() - idx_ring_rows) * mem_idx->get_n_stream() * nl_idx * row_b) / 1048576.0;
            LLAMA_LOG_INFO("%s: [QWG-IDXRING] rolling raw key ring active: %u rows/stream (logical %u, %u stream(s), saves %.2f MiB host RAM)\n",
                    __func__, idx_ring_rows, mem_idx->get_size(), mem_idx->get_n_stream(), saved_mib);
        }
        pool_storage.resize(model.hparams.n_layer_all, nullptr);
        const uint32_t kv_cells_stream = mem_idx->get_size();
        for (uint32_t il : mem_idx->get_layer_ids()) {
            auto * raw = mem_idx->get_k_storage(il);
            GGML_ASSERT(raw->type == GGML_TYPE_F16 && raw->ne[2] >= 1 &&
                        raw->ne[1] == (int64_t) (idx_ring_rows > 0 ? idx_ring_rows : kv_cells_stream) &&
                        (raw->ne[2] == 1 || raw->nb[2] == raw->nb[1]*(size_t) raw->ne[1]));
            const uint64_t n_cells    = (uint64_t) kv_cells_stream * raw->ne[2];
            const uint64_t n_pool_max = uint64_t(kv_cells_stream / get_kpool()) * n_seq_max;
            const uint64_t tree_extra = get_mem_recr()->q4s_tree_enabled() ? GGML_TREE1SEQ_MAX_COLS : 0;
            const uint64_t cap        = std::min<uint64_t>(n_cells, n_pool_max) + tree_extra + 2;
            GGML_ASSERT(cap <= UINT32_MAX - 64);
            compact_capacity = (uint32_t) cap;
            ggml_context_ptr ctx(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
            if (!ctx) {
                throw std::runtime_error("failed to create compact indexer pool context");
            }
            const ggml_type pooled_type = pool_q8 ? GGML_TYPE_Q8_0 : raw->type;
            GGML_ASSERT(pooled_type != GGML_TYPE_Q8_0 || raw->ne[0] % ggml_blck_size(GGML_TYPE_Q8_0) == 0);
            auto * pooled = ggml_new_tensor_2d(ctx.get(), pooled_type, raw->ne[0], (int64_t) cap);
            ggml_format_name(pooled, "idx_pool_compact_%u", il);
            // Raw F16 history may live on the host, but scored pools retain their original device.
            ggml_backend_dev_t pool_dev = dev_override ? dev_override : model.dev_layer(il);
            const auto buft = host_raw && offload ? ggml_backend_dev_buffer_type(pool_dev) :
                    ggml_backend_buffer_get_type(raw->buffer);
            // no_alloc: a zero-size dummy buffer is attached to the tensor (throws on failure)
            ggml_backend_buffer_ptr buffer = llama_memory_bufs::alloc_buf(ctx.get(), buft, no_alloc, "compact indexer pool");
            if (!no_alloc) {
                ggml_backend_buffer_clear(buffer.get(), 0);
            }
            LLAMA_LOG_INFO("%s: layer %u compact indexer pool (%s%s): %lld rows, %.3f MiB (raw rows retained on %s)\n",
                    __func__, il, ggml_type_name(pooled_type), pool_q8_rot ? "+wht128" : "", (long long) pooled->ne[1],
                    ggml_backend_buffer_get_size(buffer.get())/1048576.0, host_raw ? "host" : "original backend");
            pool_storage[il] = pooled;
            pool_buffers.emplace_back(std::move(ctx), std::move(buffer));
        }
    }

    if (selfcommit_mode != 0 && mem_idx && get_kpool() > 0 && kpool_incremental() && !is_kpool_windowed() &&
            (llama_q4s_win_enabled() || !filter_idx || !filter_idx(model.hparams.n_layer()))) {
        ggml_backend_dev_t dev = nullptr;
        bool single_cuda = !mem_idx->get_layer_ids().empty();
        for (uint32_t il : mem_idx->get_layer_ids()) {
            auto * raw = mem_idx->get_k_storage(il);
            ggml_backend_dev_t ldev = nullptr;
            if (compact_pool && pool_storage[il] && pool_storage[il]->buffer) {
                ldev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(pool_storage[il]->buffer));
            } else if (raw && raw->buffer) {
                ldev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(raw->buffer));
            } else if (offload) {
                ldev = dev_override ? dev_override : model.dev_layer(il);
            }
            const char * reg = ldev ? ggml_backend_reg_name(ggml_backend_dev_backend_reg(ldev)) : "";
            if (!ldev || std::strcmp(reg, "CUDA") != 0) {
                single_cuda = false;
                break;
            }
            if (dev == nullptr) {
                dev = ldev;
            } else if (dev != ldev) {
                single_cuda = false;
                break;
            }
        }
        const uint64_t n_pool_max = uint64_t(mem_idx->get_size() / get_kpool()) * mem_idx->get_n_seq_max();
        if (single_cuda && dev && n_pool_max <= UINT32_MAX - 2048u) {
            const uint32_t cap = kpool_pad((uint32_t) n_pool_max);
            const uint64_t bytes = (uint64_t) cap * (1u + get_kpool()) * sizeof(int32_t);
            if (bytes <= (8u << 20)) {
                ggml_context_ptr ctx(ggml_init({ 2 * ggml_tensor_overhead(), nullptr, true }));
                if (ctx) {
                    ggml_tensor * cells = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, (int64_t) cap);
                    ggml_tensor * idxs  = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, (int64_t) get_kpool(), (int64_t) cap);
                    ggml_set_name(cells, "idx_dev_pool_cells");
                    ggml_set_name(idxs,  "idx_dev_pool_idxs");
                    const auto buft = ggml_backend_dev_buffer_type(dev);
                    ggml_backend_buffer_ptr buf = llama_memory_bufs::alloc_buf(ctx.get(), buft, no_alloc, "qsa dev kpool");
                    if (!no_alloc) {
                        ggml_backend_buffer_clear(buf.get(), 0);
                        LLAMA_LOG_WARN("[SELFCOMMIT] QSA persistent device kpool delta upload active (cap=%u pools, %.2f KiB VRAM, mode=%s)\n",
                                cap, ggml_backend_buffer_get_size(buf.get()) / 1024.0, selfcommit_mode == 2 ? "check" : "on");
                    }
                    dev_kpool_dev    = dev;
                    dev_kpool_cap    = cap;
                    dev_kpool_ctx    = std::move(ctx);
                    dev_kpool_buffer = std::move(buf);
                    dev_pool_cells   = cells;
                    dev_pool_idxs    = idxs;
                }
            }
        }
    }
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    cow_write_failure = -1;
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    llama_pfdiag_kv_begin(balloc.get_n_tokens());
    do {
        balloc.split_reset();
        balloc.set_split_pos_grid(get_mem_attn()->get_sj_kvarn_split_grid()); // [#197] full grid mode only

        // [TAG_GDN_REPLAY_SPLIT]
        auto rsplit = get_mem_recr()->make_replay_split(balloc);

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq    = get_mem_recr()->n_rs_seq;
                const uint32_t n_keep_tail = std::max<uint32_t>(n_rs_seq > 0 ? n_rs_seq + 1 : 0, get_mem_recr()->tree1seq_armed_cols());

                const bool allow_seq_gap = get_mem_attn()->is_hydra_active() && !unified && get_mem_attn()->is_sj_kvarn_nonseq_ok();
                ubatch = balloc.split_equal(n_ubatch, !unified, n_keep_tail, rsplit.fn(),
                        rsplit.strict_fn(), rsplit.n_mixed_min(), rsplit.set_fn(), allow_seq_gap);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            rsplit.advance(ubatch, balloc.get_split_cut());

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        llama_pfdiag_kv_mark(0);
        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        llama_pfdiag_kv_mark(1);
        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        // Reserve private pages before any ubatch commits cells or recurrent state.
        cow_write_failure = get_mem_attn()->prepare_cow_writes(heads_attn);
        if (cow_write_failure < 0 && mem_idx) {
            cow_write_failure = mem_idx->prepare_cow_writes(heads_idx);
        }
        if (cow_write_failure >= 0) {
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        get_mem_attn()->tree1seq_plan(ubatches, heads_attn);
        if (mem_idx) {
            mem_idx->tree1seq_plan(ubatches, heads_idx);
            for (const auto & ub : ubatches) {
                for (uint32_t i = 0; i < ub.n_seqs_unq; ++i) {
                    const llama_seq_id seq = ub.seq_id_unq[i];
                    const char * why_attn = get_mem_attn()->tree1seq_declined(seq);
                    const char * why_idx  = mem_idx->tree1seq_declined(seq);
                    if (why_attn != nullptr && why_idx == nullptr) {
                        mem_idx->tree1seq_set_declined(seq, why_attn);
                    } else if (why_idx != nullptr && why_attn == nullptr) {
                        get_mem_attn()->tree1seq_set_declined(seq, why_idx);
                    }
                }
            }
        }

        const size_t pf_n_ub = ubatches.size();
        auto pf_res = std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
        llama_pfdiag_kv_mark(5);
        llama_pfdiag_kv_report("hybrid_idx", pf_n_ub);
        return pf_res;
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

// fork (Q4ARCH-G4): prepare one already-split single-seq ubatch on the draft hybrid-idx memory
llama_memory_context_ptr llama_memory_hybrid_idx::init_single_ubatch(const llama_ubatch & ubatch_in) {
    if (ubatch_in.n_tokens == 0) {
        return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    std::vector<llama_ubatch> ubatches;
    ubatches.push_back(ubatch_in);

    if (!get_mem_recr()->prepare(ubatches)) {
        return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    auto heads_attn = get_mem_attn()->prepare(ubatches);
    if (heads_attn.empty()) {
        return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    llama_kv_cache::slot_info_vec_t heads_idx;
    if (mem_idx) {
        heads_idx = heads_attn;
    }

    return std::make_unique<llama_memory_hybrid_idx_context>(
            this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full_single_seq() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, true);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        if (data) {
            for (auto & entry : pool_buffers) {
                ggml_backend_buffer_clear(entry.second.get(), 0);
            }
        }
        if (kpool_lay) {
            for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
                idx_ring_drop_seq_layout(s);
            }
            ++kpool_reset_gen;
        }
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    if (seq_id < 0 || p0 <= 0) {
        ++kpool_reset_gen;
    }
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    static const bool diag = [] { const char * e = getenv("LLAMA_GH171_DIAG"); return e && atoi(e) != 0; }();
    if (has_idx_ring() && !idx_ring_can_rm(seq_id, p0, p1)) {
        if (diag) {
            LLAMA_LOG_WARN("%s: [GH171DIAG] idx ring refused seq %d [%d, %d) (attn pos %d..%d, recr pos %d..%d)\n", __func__, seq_id, p0, p1,
                    get_mem_attn()->seq_pos_min(seq_id), get_mem_attn()->seq_pos_max(seq_id),
                    get_mem_recr()->seq_pos_min(seq_id), get_mem_recr()->seq_pos_max(seq_id));
        }
        return false;
    }

    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        if (diag) {
            LLAMA_LOG_WARN("%s: [GH171DIAG] recurrent refused seq %d [%d, %d) (recr pos %d..%d)\n", __func__, seq_id, p0, p1,
                    get_mem_recr()->seq_pos_min(seq_id), get_mem_recr()->seq_pos_max(seq_id));
        }
        return false;
    }

    // the attention cache can refuse too (SJ-KVaRN: a range inside the sealed records), so the indexer follows it
    if (!get_mem_attn()->seq_rm(seq_id, p0, p1)) {
        if (diag) {
            LLAMA_LOG_WARN("%s: [GH171DIAG] attention refused seq %d [%d, %d) (attn pos %d..%d)\n", __func__, seq_id, p0, p1,
                    get_mem_attn()->seq_pos_min(seq_id), get_mem_attn()->seq_pos_max(seq_id));
        }
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        // fork (bookkeep): a no-op removal leaves all pooled keys valid.
        static const bool bookkeep_kv = [] {
            const char * e = getenv("LLAMA_BOOKKEEP_KV");
            return !(e && strcmp(e, "0") == 0);  // default on (owner 2026-10-22); 0 turns it off
        }();
        const auto * positions = bookkeep_kv && seq_id >= 0 ? &mem_idx->get_cells(seq_id).seq_pos_get(seq_id) : nullptr;
        const size_t size_before = positions ? positions->size() : 0;
        mem_idx->seq_rm(seq_id, p0, p1);
        if (!positions || positions->size() != size_before) {
            mem_idx_stale_set(seq_id, stale);
        }
    }

    return true;
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    const bool unified_pre = !mem_idx || mem_idx->get_n_stream() == 1;
    const uint32_t strm_src_pre = (!mem_idx || unified_pre) ? 0u : mem_idx->get_stream(seq_id_src);
    const uint32_t strm_dst_pre = (!mem_idx || unified_pre) ? 0u : mem_idx->get_stream(seq_id_dst);
    // Cross-stream CoW requires each stream to map strictly 1:1 with its sequence and have a clean pool suffix
    // (or live raw ring coverage on any unpooled tail).
    const bool cow_eligible = mem_idx && !unified_pre && seq_id_src != seq_id_dst && strm_src_pre != strm_dst_pre &&
            compact_pool && get_kpool() > 0 && kpool_lay != nullptr &&
            !kpool_lay->seqs[seq_id_src].cells.empty() && kpool_lay->seqs[seq_id_src].strm == strm_src_pre &&
            mem_idx_stale[seq_id_src] == POS_CLEAN;
    if (has_idx_ring() && mem_idx && seq_id_src != seq_id_dst && !cow_eligible) {
        const auto & sp = mem_idx->get_cells(strm_src_pre).seq_pos_get(seq_id_src);
        for (const auto & pc : sp) {
            if (!mem_idx->has_idx_ring_cell(strm_src_pre, pc.second)) {
                throw std::runtime_error("QWG-IDXRING: cannot copy sequence whose pooled history expired from the raw ring");
            }
        }
    }

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        const bool unified = mem_idx->get_n_stream() == 1;
        const uint32_t strm_src = unified ? 0u : mem_idx->get_stream(seq_id_src);
        const uint32_t strm_dst = unified ? 0u : mem_idx->get_stream(seq_id_dst);
        const bool can_cow = !unified && seq_id_src != seq_id_dst && strm_src != strm_dst &&
                compact_pool && get_kpool() > 0 && kpool_lay != nullptr;

        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);

        if (can_cow && idx_ring_copy_seq_layout(seq_id_src, seq_id_dst, strm_src, strm_dst)) {
            return;
        }
        if (seq_id_src != seq_id_dst && kpool_lay != nullptr) {
            idx_ring_drop_seq_layout(seq_id_dst);
        }
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        const bool unified = mem_idx->get_n_stream() == 1;
        const uint32_t strm_keep = unified ? 0u : mem_idx->get_stream(seq_id);
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (s != seq_id && (unified || (s < (llama_seq_id) mem_idx->get_n_stream() && mem_idx->get_stream(s) == strm_keep))) {
                idx_ring_drop_seq_layout(s);
                mem_idx_stale_set(s, 0);
            }
        }
        if (!has_idx_ring()) {
            // every other sequence loses its cells, so their layouts must rebuild
            mem_idx_stale_set(-1, 0);
        } else {
            ++kpool_reset_gen;
        }
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (has_idx_ring() && mem_idx && shift != 0 && seq_id >= 0 && seq_id < LLAMA_MAX_SEQ) {
        const llama_pos p0_norm = std::max<llama_pos>(p0, 0);
        const llama_pos p1_norm = p1 < 0 ? std::numeric_limits<llama_pos>::max() : p1;
        if (p0_norm < p1_norm) {
            const uint32_t strm = mem_idx->get_n_stream() == 1 ? 0u : mem_idx->get_stream(seq_id);
            const auto & cells = mem_idx->get_cells(strm);
            const auto & sp = cells.seq_pos_get(seq_id);
            if (!sp.empty()) {
                const uint32_t max_used_p1 = cells.used_max_p1();
                const auto it0 = sp.lower_bound(std::make_pair(p0_norm, 0u));
                const auto it1 = p1_norm == std::numeric_limits<llama_pos>::max()
                        ? sp.end() : sp.lower_bound(std::make_pair(p1_norm, 0u));

                if (it0 != it1) {
                    if (shift < 0) {
                        const int64_t neg_shift_64 = -(int64_t) shift;
                        if ((int64_t) it0->first < neg_shift_64) {
                            const llama_pos p_del_end = neg_shift_64 >= (int64_t) p1_norm
                                    ? p1_norm : (llama_pos) neg_shift_64;
                            if (!idx_ring_can_rm_seq(seq_id, p0_norm, p_del_end)) {
                                throw std::runtime_error("QWG-IDXRING: seq_add negative shift deleting raw ring cells is not supported");
                            }
                        }
                    }

                    if (max_used_p1 > idx_ring_rows / 2u || sp.size() > idx_ring_rows / 2u) {
                        const bool suffix_shift = it1 == sp.end();
                        const bool keeps_order = it0 == sp.begin() || (it0->first + shift > std::prev(it0)->first);
                        if (!suffix_shift || !keeps_order) {
                            throw std::runtime_error("QWG-IDXRING: non-suffix or reordering seq_add past half-ring is not supported");
                        }
                    }

                    const llama_pos p_edit = shift < 0 ? p0_norm + shift : p0_norm;
                    const llama_pos stale = std::min(mem_idx_stale_pos(seq_id, p_edit), mem_idx_stale[seq_id]);
                    auto it_beg = sp.begin();
                    const uint32_t kpool = get_kpool();
                    if (kpool > 0 && kpool_lay != nullptr) {
                        const auto & sq = kpool_lay->seqs[seq_id];
                        if (!sq.cells.empty() && sq.strm == strm && sq.pos_min == sp.begin()->first && stale > sq.pos_min) {
                            const size_t keep = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale,
                                    [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; }) - sq.pools.begin();
                            if (keep > 0) {
                                const size_t covered_end = (size_t) sq.pools[keep - 1] + kpool;
                                if (covered_end <= sq.cells.size() && sq.cells[covered_end - 1].first < stale) {
                                    it_beg = sp.upper_bound(sq.cells[covered_end - 1]);
                                }
                            }
                        }
                    }
                    size_t n_unpooled = 0;
                    for (auto it = it_beg; it != sp.end(); ++it) {
                        if (!mem_idx->has_idx_ring_cell(strm, it->second)) {
                            throw std::runtime_error("QWG-IDXRING: seq_add over overwritten raw ring cells is not supported");
                        }
                        ++n_unpooled;
                    }
                    if (n_unpooled > idx_ring_rows / 2u && max_used_p1 > idx_ring_rows / 2u) {
                        throw std::runtime_error("QWG-IDXRING: seq_add unpooled span exceeds rolling ring window");
                    }
                }
            }
        }
    }
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (has_idx_ring() && d != 1) {
        const uint32_t strm = mem_idx->get_n_stream() == 1 ? 0u : mem_idx->get_stream(seq_id);
        const auto & sp = mem_idx->get_cells(strm).seq_pos_get(seq_id);
        for (const auto & pc : sp) {
            if (!mem_idx->has_idx_ring_cell(strm, pc.second)) {
                throw std::runtime_error("QWG-IDXRING: seq_div over overwritten raw ring cells is not supported");
            }
        }
    }
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    for (const auto & entry : pool_buffers) {
        const auto buft = ggml_backend_buffer_get_type(entry.second.get());
        // a no_alloc pool holds a zero-size dummy buffer: report the simulated size
        mb[buft] += ggml_backend_buffer_get_base(entry.second.get()) == nullptr ? ggml_backend_alloc_ctx_tensors_from_buft_size(entry.first.get(), buft) :
                ggml_backend_buffer_get_size(entry.second.get());
    }
    if (dev_kpool_buffer) {
        const auto buft = ggml_backend_buffer_get_type(dev_kpool_buffer.get());
        mb[buft] += ggml_backend_buffer_get_base(dev_kpool_buffer.get()) == nullptr ? ggml_backend_alloc_ctx_tensors_from_buft_size(dev_kpool_ctx.get(), buft) :
                ggml_backend_buffer_get_size(dev_kpool_buffer.get());
    }
    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if (get_mem_attn()->is_hydra_active() && seq_id < 0) {
        throw std::runtime_error("LLAMA_TSPLIT_HYDRA: whole-context hybrid_idx state_write (seq_id == -1) is not supported; save per sequence");
    }
    llama_hydra_read_dev_guard hydra_read_guard(get_mem_attn()->is_hydra_active() ? seq_id : -1);
    // Mirror llama_memory_hybrid_idx::state_read 1-to-1: when PARTIAL_ONLY is set on a windowed (SWA)
    // non-SJ-KVaRN attention cache (e.g. MTP draft window), mem_attn MUST be serialized too (llama_kv_cache
    // itself skips PARTIAL_ONLY when swa_type == NONE), otherwise state_read reads mem_recr bytes as mem_attn.
    const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
    const bool skip_attn = partial && get_mem_attn()->is_sj_kvarn() && !get_mem_attn()->is_sj_kvarn_swa();
    if (!skip_attn) {
        get_mem_attn()->state_write(io, seq_id, flags);
    }
    get_mem_recr()->state_write(io, seq_id, flags);
    state_write_sj_exact(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        if (has_idx_ring()) {
            std::vector<std::vector<uint32_t>> saved_cells;
            mem_idx->state_write_idx_ring_meta(io, seq_id, flags, saved_cells);
            if (!partial || mem_idx->get_swa_type() != LLAMA_SWA_TYPE_NONE) {
                state_write_qsa_compact(io, seq_id, saved_cells);
            }
        } else {
            mem_idx->state_write(io, seq_id, flags);
        }
    }

    // [GH171] last: a suffix that readers without it never reach (the buffer ends before it)
    if (idx_ring_tail_section(flags) && seq_id >= 0) {
        state_write_idx_ring_tail(io, seq_id);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        // fork: an SJ-KVaRN attention cache is skipped under PARTIAL_ONLY (its checkpoint is the [#240] SJ_EXACT
        // section below), as state_write skips it - must stay in step with that gate
        const bool skip_attn = partial && get_mem_attn()->is_sj_kvarn() && !get_mem_attn()->is_sj_kvarn_swa();
        if (!skip_attn) {
            get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);
        }

        get_mem_recr()->state_read(io, seq_id, flags);
        // [#240] PARTIAL_ONLY only; the indexer section after it is empty then unless the caches are SWA (upstream e467e5b5e)
        state_read_sj_exact(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            // (PARTIAL_ONLY: the caches apply the flag themselves, upstream e467e5b5e)
            if (!sinfos_attn.empty()) {
                mem_idx->state_mirror_cell_ext(*get_mem_attn(), sinfos_attn);
                if (has_idx_ring()) {
                    if (!partial || mem_idx->get_swa_type() != LLAMA_SWA_TYPE_NONE) {
                        state_read_qsa_compact(io, seq_id, sinfos_attn);
                    }
                } else {
                    mem_idx_stale_set(seq_id, 0);
                }
            }
            // [GH171] the raw indexer keys of the checkpoint's newest cells (written after everything above)
            if (partial && has_idx_ring() && mem_idx->get_swa_type() == LLAMA_SWA_TYPE_NONE && seq_id >= 0 && io.n_left() > 0) {
                state_read_idx_ring_tail(io, seq_id);
            }
        }
        io.finish();
    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        idx_ring_drop_seq_layout(seq_id);
        ++kpool_reset_gen;
        mem_idx_stale_set(seq_id, 0);
    }
}

const char * llama_memory_hybrid_idx::tree1seq_unsupported() const {
    if (const char * why = llama_memory_hybrid::tree1seq_unsupported()) {
        return why;
    }
    if (mem_idx != nullptr) {
        if (!get_mem_recr()->q4s_tree_enabled()) {
            return "qwen4exp QSA indexer tree verify requires LLAMA_Q4S_TREE=1";
        }
        if (const char * why = mem_idx->tree1seq_unsupported()) {
            return why;
        }
        if (get_kpool() > 0 && !get_kpool_by_order()) {
            return "position-mode k-pool indexer tree verify not supported";
        }
    }
    return nullptr;
}

bool llama_memory_hybrid_idx::tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols) {
    if (parent == nullptr || n_cols <= 0) {
        if (mem_idx) {
            mem_idx->tree1seq_disarm(seq);
        }
        return llama_memory_hybrid::tree1seq_arm(seq, nullptr, 0);
    }
    if (tree1seq_unsupported() != nullptr) {
        return false;
    }
    if (!llama_memory_hybrid::tree1seq_arm(seq, parent, n_cols)) {
        return false;
    }
    if (mem_idx && !mem_idx->tree1seq_arm(seq, parent, n_cols)) {
        llama_memory_hybrid::tree1seq_arm(seq, nullptr, 0);
        return false;
    }
    return true;
}

bool llama_memory_hybrid_idx::tree1seq_armed(llama_seq_id seq) const {
    return llama_memory_hybrid::tree1seq_armed(seq) && (!mem_idx || mem_idx->tree1seq_armed(seq));
}

void llama_memory_hybrid_idx::tree1seq_check_batch(const llama_batch & batch) {
    llama_memory_hybrid::tree1seq_check_batch(batch);
    if (mem_idx) {
        mem_idx->tree1seq_check_batch(batch);
    }
}

bool llama_memory_hybrid_idx::tree1seq_commit(llama_context * lctx, llama_seq_id seq, const int32_t * path_cols, int32_t n) {
    if (!get_mem_recr()->tree1seq_commit(lctx, seq, path_cols, n)) {
        return false;
    }
    const llama_pos pos0 = mem_idx ? mem_idx->tree1seq_pos0(seq) : -1;
    const bool ok_attn = get_mem_attn()->tree1seq_commit(seq, path_cols, n, lctx);
    if (mem_idx) {
        const bool ok_idx = mem_idx->tree1seq_commit(seq, path_cols, n, lctx);
        mem_idx_stale_set(seq, pos0 >= 0 ? mem_idx_stale_pos(seq, pos0) : 0);
        return ok_attn && ok_idx;
    }
    return ok_attn;
}

bool llama_memory_hybrid_idx::ahead_can_stage(llama_seq_id seq_id, llama_pos base_pos, int32_t n_extra) const {
    if (has_idx_ring()) {
        return false;
    }
    if (!get_mem_attn() || !get_mem_attn()->ahead_can_stage(seq_id, base_pos, n_extra)) {
        return false;
    }
    if (!get_mem_recr() || !get_mem_recr()->ahead_can_stage(seq_id, base_pos)) {
        return false;
    }
    if (mem_idx && !mem_idx->ahead_can_stage(seq_id, base_pos, n_extra)) {
        return false;
    }
    return true;
}

bool llama_memory_hybrid_idx::ahead_commit_rows(llama_seq_id seq_id, llama_pos base_pos, int32_t n_keep_catchup,
        int32_t scratch_cell, bool keep_draft_row, llama_context * lctx) {
    const int32_t total = n_keep_catchup + (keep_draft_row ? 1 : 0);
    if (!ahead_can_stage(seq_id, base_pos, total)) {
        return false;
    }
    const bool ok_attn = get_mem_attn()->ahead_commit_rows(seq_id, base_pos, n_keep_catchup, scratch_cell, keep_draft_row, lctx);
    if (!ok_attn) {
        return false;
    }
    if (mem_idx) {
        const bool ok_idx = mem_idx->ahead_commit_rows(seq_id, base_pos, n_keep_catchup, scratch_cell, keep_draft_row, lctx);
        if (!ok_idx) {
            return false;
        }
        mem_idx_stale_set(seq_id, base_pos > 0 ? mem_idx_stale_pos(seq_id, base_pos) : 0);
    }
    return get_mem_recr()->ahead_commit_rows(seq_id, base_pos, total);
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

// fork (Q4ARCH-G4): keep attention and indexer sink counts identical so apply_ubatch and state save/restore stay in lockstep;
// a windowed indexer cache mirrors mem_attn: both then keep the whole dry run of prepare(), also under the first-fit placement.
void llama_memory_hybrid_idx::set_swa_sink(uint32_t n) {
    get_mem_attn()->set_swa_sink(n);
    if (mem_idx) {
        mem_idx->set_swa_sink(n);
        if (is_kpool_windowed()) {
            get_mem_attn()->set_swa_dryrun_keep(true);
            mem_idx->set_swa_dryrun_keep(true);
        }
    }
}

ggml_tensor * llama_memory_hybrid_idx::get_pool_storage(int32_t il) const {
    return compact_pool ? pool_storage.at(il) : nullptr;
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    struct tree_pool {
        int32_t               rep       = -1;
        std::vector<uint32_t> members;
        llama_pos             first_pos = 0;
        llama_kv_cell_ext     first_ext = {};
    };
    struct tree_col {
        std::vector<uint32_t> vis_tpools;
        std::vector<int32_t>  tail_cells;
    };
    struct tree_state {
        bool                   active      = false;
        llama_seq_id           seq         = -1;
        uint32_t               n_pre_pools = 0;
        uint32_t               col0_cell   = 0;
        std::vector<tree_pool> pools;
        std::vector<tree_col>  cols;
        std::vector<int32_t>   ub_to_col;
    };

    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;
    std::vector<uint32_t> new_pools;
    bool sparse_marks = false; // fork: incremental states need only the changed pool indices, including B1 snapshots

    uint32_t n_pool_real = 0;
    uint32_t n_new_pre   = 0;
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps

    tree_state tree;
};

namespace {

bool kpool_validate() {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_MTP_POOL_VALIDATE");
        return value != nullptr && std::atoi(value) != 0;
    }();
    return enabled;
}

void kpool_scan(llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t kpool, bool by_order, bool align_zero = false) {
    size_t j = sq.j_next;
    if (by_order) {
        for (; j + kpool <= sq.cells.size(); j += kpool) {
            sq.pools.push_back((uint32_t) j);
        }
    } else {
        // fork (Q4ARCH-G4): windowed rings align pools to absolute position 0 so SWA evictions never shift existing pools
        const llama_pos origin = align_zero ? 0 : sq.pos_min;
        while (j + kpool <= sq.cells.size()) {
            const llama_pos p0 = sq.cells[j].first;
            if ((p0 - origin) % (llama_pos) kpool != 0) {
                ++j;
                continue;
            }
            bool ok = true;
            for (uint32_t k = 1; k < kpool; ++k) {
                if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                sq.pools.push_back((uint32_t) j);
                j += kpool;
            } else {
                ++j;
            }
        }
    }
    sq.j_next = j;
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

struct llama_memory_hybrid_idx::dev_kpool_sync_state {
    bool                 valid         = false;
    bool                 logged_delta  = false;
    ggml_backend_t       backend       = nullptr;
    uint64_t             reset_gen     = 0;
    uint32_t             n_pool_synced = 0;
    uint32_t             n_pool_real   = 0;
    uint32_t             n_kv          = 0;
    bool                 compact       = false;
    int32_t              dummy_cell    = 0;
    std::array<uint32_t, LLAMA_MAX_SEQ> seq_pool_count = {};
    std::array<uint8_t,  LLAMA_MAX_SEQ> seq_in_ub      = {};
    std::vector<int32_t> host_cells;
    std::vector<int32_t> host_idxs;
};

llama_memory_hybrid_idx::dev_kpool_sync_state & llama_memory_hybrid_idx::get_dev_kpool_sync() {
    if (!dev_kpool_sync) {
        dev_kpool_sync = std::make_unique<dev_kpool_sync_state>();
    }
    return *dev_kpool_sync;
}

const int32_t * llama_memory_hybrid_idx_context::get_dev_kpool_host_cells() const {
    if (!mem) {
        return nullptr;
    }
    const auto & sync = mem->get_dev_kpool_sync();
    return sync.valid ? sync.host_cells.data() : nullptr;
}

const int32_t * llama_memory_hybrid_idx_context::get_dev_kpool_host_idxs() const {
    if (!mem) {
        return nullptr;
    }
    const auto & sync = mem->get_dev_kpool_sync();
    return sync.valid ? sync.host_idxs.data() : nullptr;
}

uint32_t llama_memory_hybrid_idx_context::get_dev_kpool_n_pool_real() const {
    if (!mem) {
        return 0;
    }
    const auto & sync = mem->get_dev_kpool_sync();
    return sync.valid ? sync.n_pool_real : 0;
}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools are fixed by the positions relative to the sequence's first one, so the layout survives a plain
// append. A sequence edit can regroup them, and mem_idx_stale tells us it happened.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update(
        const llama_kv_cache::tree1seq_view * tv) {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;
    const bool incremental = kpool_incremental();

    if (incremental) {
        const uint32_t tree_extra = get_mem_recr()->q4s_tree_enabled() ? GGML_TREE1SEQ_MAX_COLS : 0;
        lay.ensure_init((size_t) mem_idx->get_size()*n_stream_kv, compact_pool, compact_capacity, tree_extra);
    }

    auto truncate = [&](llama_seq_id s, kpool_layout::seq & sq, size_t count, bool suffix_rollback) {
        if (count < sq.pools.size()) {
            if (suffix_rollback && count > 0) {
                kpool_seq_dirty_from[s] = std::min(kpool_seq_dirty_from[s], (uint32_t) count);
            } else {
                ++kpool_reset_gen;
            }
        }
        if (incremental) {
            for (size_t i = sq.pool_cells.size(); i > count; --i) {
                lay.release_rep(sq.pool_cells[i - 1]);
            }
            sq.pool_cells.resize(count);
            sq.pool_idxs.resize(count*kpool);
            sq.pool_end.resize(count);
        }
        sq.pools.resize(count);
    };

    lay.n_pool_real = 0;

    const bool by_order   = get_kpool_by_order();
    const bool align_zero = is_kpool_windowed();

    std::array<bool, LLAMA_MAX_SEQ> seq_active  = {};
    std::array<bool, LLAMA_MAX_SEQ> seq_scanned = {};
    std::array<std::vector<int32_t>, LLAMA_MAX_SEQ> seq_reps_to_retain;

    // Pass 1: apply suffix rollbacks, incremental SWA front evictions, and fallback rebuild diffs across all
    // sequences first so every vanished pool releases its compact slot before Pass 2 allocates any new slots.
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            truncate(s, sq, 0, false);
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        const bool filter_tree = tv != nullptr && s == tv->seq;
        const auto sp_end      = filter_tree ? sp.lower_bound(std::make_pair(tv->pos0, 0u)) : sp.end();
        const size_t sp_size   = filter_tree ? (sp.size() - (size_t) std::distance(sp_end, sp.end())) : sp.size();
        const bool sp_empty    = sp_size == 0;

        if (sq.cells.empty() && sp_empty) {
            continue;
        }
        seq_active[s] = true;

        const uint32_t strm = unified ? 0 : mem_idx->get_stream(s);
        const bool same_strm = sq.strm == strm;
        bool same_origin = !sq.cells.empty() && !sp_empty &&
                sq.pos_min == sp.begin()->first && same_strm;
        const bool swa_nosink_advance = is_kpool_windowed() && mem_idx->get_swa_sink() == 0 &&
                !sq.cells.empty() && !sp_empty && same_strm && sp.begin()->first > sq.pos_min;

        bool suffix_rebuilt = false;
        if (incremental && (same_origin || swa_nosink_advance) &&
                mem_idx_stale[s] != POS_CLEAN && mem_idx_stale[s] > sq.pos_min) {
            const llama_pos stale = filter_tree ? std::min(mem_idx_stale[s], tv->pos0) : mem_idx_stale[s];
            const size_t prefix = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, 0u)) - sq.cells.begin();
            const size_t keep = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale,
                    [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; }) - sq.pools.begin();
            truncate(s, sq, keep, !filter_tree);
            if (filter_tree) {
                ++kpool_reset_gen;
            }

            // Only starts overlapping the edited suffix can change their pool membership.
            const size_t restart = prefix > kpool - 1 ? prefix - (kpool - 1) : 0;
            sq.j_next = std::max(keep == 0 ? size_t(0) : (size_t) sq.pools.back() + kpool,
                    std::min(sq.j_next, restart));
            sq.cells.resize(prefix);
            for (auto it = sp.lower_bound(std::make_pair(stale, 0u)); it != sp_end; ++it) {
                sq.cells.push_back(*it);
            }
            suffix_rebuilt = true;
        }

        sq.strm = strm;

        if (mem_idx_stale[s] == POS_CLEAN && !sq.cells.empty() && !sp_empty && same_strm &&
                (same_origin || swa_nosink_advance)) {
            if (!filter_tree || sq.cells.back().first < tv->pos0) {
                for (auto it = sp.upper_bound(sq.cells.back()); it != sp_end; ++it) {
                    sq.cells.push_back(*it);
                }
            }
        }

        // Incremental SWA sliding-window eviction: on a windowed ring (align_zero == true), steady-state
        // evictions drop only the oldest non-sink cells right after [0, n_swa_sink). Run this for BOTH
        // clean appends AND post-rollback suffix edits (draft reject + catch-up SWA wrap) so wrapped
        // speculative rounds stay O(1) and never trigger a full rebuild or scramble compact GPU slots.
        if (is_kpool_windowed() && !filter_tree && same_strm && !sq.cells.empty() && !sp_empty &&
                (mem_idx_stale[s] == POS_CLEAN || suffix_rebuilt) && sq.cells.size() > sp_size) {
            const size_t n_drop = sq.cells.size() - sp_size;
            const llama_pos sink_pos = (llama_pos) mem_idx->get_swa_sink();
            const size_t sink_end = sink_pos > 0
                    ? (size_t) (std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(sink_pos, 0u)) - sq.cells.begin())
                    : 0u;
            const auto sp_post = sink_pos > 0 ? sp.lower_bound(std::make_pair(sink_pos, 0u)) : sp.begin();
            const bool sink_ok = (sink_end == 0 && sp_post == sp.begin()) ||
                    (sink_end > 0 && sp_post != sp.begin() &&
                     sq.cells[0] == *sp.begin() && sq.cells[sink_end - 1] == *std::prev(sp_post) &&
                     std::distance(sp.begin(), sp_post) == (ptrdiff_t) sink_end);
            const bool in_bounds = sink_end + n_drop <= sq.j_next && sink_end + n_drop < sq.cells.size();
            const bool stale_after_drop = mem_idx_stale[s] == POS_CLEAN ||
                    (in_bounds && sink_end + n_drop > 0 && sq.cells[sink_end + n_drop - 1].first < mem_idx_stale[s]);
            if (sink_ok && in_bounds && stale_after_drop &&
                    sp_post != sp_end && sq.cells[sink_end + n_drop] == *sp_post &&
                    sq.cells.back() == *std::prev(sp_end)) {
                sq.cells.erase(sq.cells.begin() + sink_end, sq.cells.begin() + sink_end + n_drop);
                const size_t p_beg = (size_t) (std::lower_bound(sq.pools.begin(), sq.pools.end(), sink_end,
                        [&](uint32_t j, size_t cut) { return (size_t) j + kpool <= cut; }) - sq.pools.begin());
                size_t p_end = p_beg;
                while (p_end < sq.pools.size() && (size_t) sq.pools[p_end] < sink_end + n_drop) {
                    ++p_end;
                }
                if (p_end > p_beg) {
                    if (incremental) {
                        for (size_t k = p_beg; k < p_end; ++k) {
                            lay.release_rep(sq.pool_cells[k]);
                        }
                        sq.pool_cells.erase(sq.pool_cells.begin() + p_beg, sq.pool_cells.begin() + p_end);
                        sq.pool_end.erase(sq.pool_end.begin() + p_beg, sq.pool_end.begin() + p_end);
                        sq.pool_idxs.erase(sq.pool_idxs.begin() + p_beg * kpool, sq.pool_idxs.begin() + p_end * kpool);
                    }
                    sq.pools.erase(sq.pools.begin() + p_beg, sq.pools.begin() + p_end);
                    ++kpool_reset_gen;
                }
                for (size_t k = p_beg; k < sq.pools.size(); ++k) {
                    sq.pools[k] -= (uint32_t) n_drop;
                }
                if (p_beg == sq.pools.size()) {
                    // All post-sink pools were erased: restart kpool_scan right after the last surviving pool
                    // so sq.j_next matches a fresh kpool_scan even when < kpool trailing cells remain.
                    sq.j_next = sq.pools.empty() ? size_t(0) : (size_t) sq.pools.back() + kpool;
                } else {
                    sq.j_next -= n_drop;
                }
                sq.pos_min = sq.cells.front().first;
                same_origin = true;
            }
        }

        // the appended tail accounts for every cell only if nothing before it was dropped, but an edit can
        // regroup a sequence without changing its cell count, so a stale sequence must rebuild regardless
        if (sq.cells.size() != sp_size || (!suffix_rebuilt && mem_idx_stale[s] != POS_CLEAN) ||
                (incremental && !same_origin)) {
            if (!sq.cells.empty() || !sp.empty()) {
                ++kpool_reset_gen;
                if (!sq.cells.empty()) {
                    ++kpool_full_rebuilds;
                }
            }
            sq.cells.assign(sp.begin(), sp_end);
            if (incremental && lay.has_compact() && !sq.pool_cells.empty()) {
                // Preserve existing GPU compact slot mappings for all surviving pool reps during any fallback
                // rebuild: release only vanished reps now (Pass 1) and retain only new reps in Pass 2 so
                // surviving pooled keys in GPU pool_storage are never shifted or scrambled.
                std::vector<int32_t> old_reps = std::move(sq.pool_cells);
                sq.pools.clear();
                sq.pool_cells.clear();
                sq.pool_end.clear();
                sq.pool_idxs.clear();
                sq.j_next  = 0;
                sq.pos_min = sp_empty ? 0 : sp.begin()->first;

                kpool_scan(sq, kpool, by_order, align_zero);
                sq.pool_cells.reserve(sq.pools.size());
                sq.pool_end.reserve(sq.pools.size());
                sq.pool_idxs.reserve(sq.pools.size() * kpool);
                for (size_t i = 0; i < sq.pools.size(); ++i) {
                    const uint32_t start = sq.pools[i];
                    const int32_t rep = (int32_t) ((size_t) sq.strm * mem_idx->get_size() + sq.cells[start + kpool - 1].second);
                    sq.pool_cells.push_back(rep);
                    sq.pool_end.push_back(sq.cells[start + kpool - 1].first);
                    for (uint32_t k = 0; k < kpool; ++k) {
                        sq.pool_idxs.push_back((int32_t) sq.cells[start + k].second);
                    }
                }

                std::vector<std::pair<int32_t, llama_pos>> new_sorted;
                new_sorted.reserve(sq.pool_cells.size());
                for (size_t i = 0; i < sq.pool_cells.size(); ++i) {
                    new_sorted.emplace_back(sq.pool_cells[i], sq.pool_end[i]);
                }
                std::sort(old_reps.begin(), old_reps.end());
                std::sort(new_sorted.begin(), new_sorted.end(),
                        [](const auto & a, const auto & b) { return a.first < b.first; });
                size_t io = 0, in = 0;
                while (io < old_reps.size() && in < new_sorted.size()) {
                    if (old_reps[io] == new_sorted[in].first) {
                        const int32_t rep = old_reps[io];
                        const int32_t slot = lay.compact_slot_of_rep[rep];
                        // Break cross-stream CoW sharing if this surviving rep is stale and will be re-pooled
                        // so compact_pool_inputs never scatters into a slot shared with another stream.
                        const bool break_cow = mem_idx_stale[s] != POS_CLEAN &&
                                new_sorted[in].second >= mem_idx_stale[s] &&
                                slot >= 0 && lay.compact_slot_refs[slot] != lay.rep_count[rep];
                        if (break_cow) {
                            lay.release_rep(rep);
                            seq_reps_to_retain[s].push_back(rep);
                        }
                        ++io;
                        ++in;
                    } else if (old_reps[io] < new_sorted[in].first) {
                        lay.release_rep(old_reps[io++]);
                    } else {
                        seq_reps_to_retain[s].push_back(new_sorted[in++].first);
                    }
                }
                while (io < old_reps.size()) {
                    lay.release_rep(old_reps[io++]);
                }
                while (in < new_sorted.size()) {
                    seq_reps_to_retain[s].push_back(new_sorted[in++].first);
                }
                seq_scanned[s] = true;
            } else {
                truncate(s, sq, 0, false);
                sq.j_next  = 0;
                sq.pos_min = sp_empty ? 0 : sp.begin()->first;
            }
        }
    }

    // Pass 2: scan appended pools and retain compact slots for genuinely new reps after all Pass-1 releases.
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (!seq_active[s]) {
            continue;
        }
        auto & sq = lay.seqs[s];

        if (seq_scanned[s]) {
            for (int32_t rep : seq_reps_to_retain[s]) {
                lay.retain_rep_slot(rep);
            }
        } else {
            kpool_scan(sq, kpool, by_order, align_zero);

            if (incremental) {
                for (size_t i = sq.pool_cells.size(); i < sq.pools.size(); ++i) {
                    const uint32_t start = sq.pools[i];
                    const int32_t rep = (int32_t) ((size_t) sq.strm*mem_idx->get_size() + sq.cells[start + kpool - 1].second);
                    sq.pool_cells.push_back(rep);
                    lay.retain_rep_slot(rep);
                    sq.pool_end.push_back(sq.cells[start + kpool - 1].first);
                    for (uint32_t k = 0; k < kpool; ++k) {
                        sq.pool_idxs.push_back((int32_t) sq.cells[start + k].second);
                    }
                }
            }
        }

        lay.n_pool_real += (uint32_t) sq.pools.size();

        if (incremental && kpool_validate()) {
            const auto & cells = mem_idx->get_cells(unified ? 0 : s);
            const auto & sp    = cells.seq_pos_get(s);
            const bool filter_tree = tv != nullptr && s == tv->seq;
            const auto sp_end      = filter_tree ? sp.lower_bound(std::make_pair(tv->pos0, 0u)) : sp.end();
            const bool sp_empty    = (filter_tree ? (sp.size() - (size_t) std::distance(sp_end, sp.end())) : sp.size()) == 0;
            kpool_layout::seq reference;
            reference.pos_min = sp_empty ? 0 : sp.begin()->first;
            reference.cells.assign(sp.begin(), sp_end);
            kpool_scan(reference, kpool, by_order, align_zero);
            if (reference.cells != sq.cells || reference.pools != sq.pools ||
                    reference.pos_min != sq.pos_min || reference.j_next != sq.j_next) {
                GGML_ABORT("incremental pool layout mismatch: sequence %d stale position %d", s, mem_idx_stale[s]);
            }
        }
    }

    if (incremental) {
        lay.reset_slot_pool_if_empty();
    }

    if (incremental && kpool_validate()) {
        std::vector<uint32_t> reference(lay.rep_count.size(), 0);
        std::vector<uint32_t> slot_refs(lay.compact_slot_refs.size(), 0);
        for (const auto & sq : lay.seqs) {
            for (uint32_t j : sq.pools) {
                const size_t rep = (size_t) sq.strm*mem_idx->get_size() + sq.cells[j + kpool - 1].second;
                ++reference[rep];
                if (lay.has_compact()) {
                    const int32_t slot = lay.compact_slot_of_rep[rep];
                    GGML_ASSERT(slot >= 0 && (uint32_t) slot < lay.compact_n_slots);
                    ++slot_refs[slot];
                }
            }
        }
        GGML_ASSERT(reference == lay.rep_count && "incremental pool representative counts differ");
        if (lay.has_compact()) {
            GGML_ASSERT(slot_refs == lay.compact_slot_refs && "compact slot reference counts differ");
            uint32_t live_cnt = 0;
            for (uint32_t s = 0; s < lay.compact_n_slots; ++s) {
                GGML_ASSERT(lay.compact_slot_live[s] == (slot_refs[s] > 0 ? 1 : 0));
                live_cnt += lay.compact_slot_live[s];
            }
            GGML_ASSERT(live_cnt == lay.compact_n_live);
        }
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem, bool single_seq) :
    llama_memory_hybrid_context(mem, single_seq),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ single_seq ? 1u : mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), single_seq)) {
    if (kpool_track()) {
        mem->kpool_layout_update();
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t tree_extra = mem->get_mem_recr()->q4s_tree_enabled() ? GGML_TREE1SEQ_MAX_COLS : 0;
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max() + tree_extra;
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_new_pre = st.n_pool_real;
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        llama_kv_cache::tree1seq_view tv;
        const bool tree_live = mem->get_mem_idx()->tree1seq_get_live(&get_ubatch(), tv);
        mem->kpool_layout_update(tree_live ? &tv : nullptr);
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch(), tree_live ? &tv : nullptr);
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::update_needs_reserve() const {
    return llama_memory_hybrid_context::update_needs_reserve() ||
           (ctx_idx && ctx_idx->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE && ctx_idx->update_needs_reserve());
}

bool llama_memory_hybrid_idx_context::b1_supported() const {
    return llama_memory_hybrid_context::b1_supported() && (!ctx_idx || ctx_idx->b1_supported());
}

void llama_memory_hybrid_idx_context::b1_save() {
    llama_memory_hybrid_context::b1_save();
    if (ctx_idx) {
        ctx_idx->b1_save();
    }
    if (b1_st.size() <= i_cur) {
        b1_st.resize(i_cur + 1);
        b1_lay.resize(i_cur + 1);
    }
    if (kpool_track() && kpool_st && i_kpool == i_cur) {
        b1_st[i_cur]  = std::make_shared<kpool_state>(*kpool_st);
        b1_lay[i_cur] = std::make_shared<llama_memory_hybrid_idx::kpool_layout>(mem->kpool_layout_get());
    }
}

bool llama_memory_hybrid_idx_context::b1_seek(size_t i) {
    if (!llama_memory_hybrid_context::b1_seek(i) || (ctx_idx && !ctx_idx->b1_seek(i))) {
        return false;
    }
    i_cur = i;
    if (kpool_track()) {
        if (i >= b1_st.size() || !b1_st[i] || !b1_lay[i]) {
            return false;
        }
        b1_st_cur  = b1_st[i].get();
        b1_lay_cur = b1_lay[i].get();
        i_kpool    = i;
    }
    return true;
}

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx_context::kpool_lay_cur() const {
    return b1_lay_cur ? *b1_lay_cur : mem->kpool_layout_get();
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd, ggml_tensor * compact) : ctx(ctx) {
    if (compact) {
        GGML_ASSERT(k->ne[0] == n_embd && k->ne[2] >= 1 && (k->ne[2] == 1 || k->nb[2] == k->nb[1]*(size_t) k->ne[1]));
        key_gate = ggml_view_2d(ctx, k, n_embd, k->ne[1]*k->ne[2], k->nb[1], 0);
        pooled = compact;
        return;
    }
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd, mem->get_pool_storage(il));
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;
    st.sparse_marks = kpool_incremental();

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed.
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch, const llama_kv_cache::tree1seq_view * tv) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new_pre   = 0;
    st.n_new       = 0;
    st.new_pools.clear();
    st.tree = kpool_state::tree_state();
    if (tv != nullptr) {
        st.tree.active    = true;
        st.tree.seq       = tv->seq;
        st.tree.col0_cell = tv->col_cell[0];
        st.tree.ub_to_col.assign(ubatch.n_tokens, -1);
        for (int32_t c = 0; c < tv->n_cols; ++c) {
            GGML_ASSERT(tv->col_ub[c] >= 0 && (uint32_t) tv->col_ub[c] < ubatch.n_tokens);
            st.tree.ub_to_col[tv->col_ub[c]] = c;
        }
    }
    st.sparse_marks = kpool_incremental();
    if (!st.sparse_marks) {
        if (++st.generation == 0) {
            std::fill(st.is_new.begin(),  st.is_new.end(),  0);
            std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
            st.generation = 1;
        }
        st.is_new.resize(lay.n_pool_real, 0);
        st.rep_gen.resize((size_t) kv_size*idx->get_n_stream(), 0);
    }

    // fork: ordinary decode changes zero or one pool. Keep these representatives on the stack, with a hash set
    // only for larger batches so prefill never searches a growing vector once per token.
    std::array<size_t, 16> small_reps;
    size_t n_small_reps = 0;
    std::unordered_set<size_t> large_reps;
    auto insert_rep = [&](size_t rep) {
        if (!large_reps.empty()) {
            return large_reps.insert(rep).second;
        }
        if (std::find(small_reps.begin(), small_reps.begin() + n_small_reps, rep) != small_reps.begin() + n_small_reps) {
            return false;
        }
        if (n_small_reps < small_reps.size()) {
            small_reps[n_small_reps++] = rep;
            return true;
        }
        large_reps.reserve(2*small_reps.size());
        large_reps.insert(small_reps.begin(), small_reps.end());
        return large_reps.insert(rep).second;
    };

    // The generic tensor reference also consumes new_pools for sparse states, so independently check the marking
    // decisions against the original dense representative/pool maps when validation is requested.
    const bool validate_marks = st.sparse_marks && kpool_validate();
    std::vector<uint32_t> reference_reps;
    std::vector<uint32_t> reference_new;
    if (validate_marks) {
        reference_reps.resize((size_t) kv_size*idx->get_n_stream(), 0);
        reference_new.resize(lay.n_pool_real, 0);
    }

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // a pool is marked once per rep: sequences sharing cells (a seq_cp, or tokens decoded for several sequences)
    // share their pools, whose single pooled row they all read through pool_cells, so the scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const auto & sq  = lay.seqs[s];
        const size_t rep = (size_t) sq.strm*kv_size + sq.cells[sq.pools[k] + kpool - 1].second;
        bool fresh;
        if (st.sparse_marks) {
            fresh = insert_rep(rep);
            if (validate_marks) {
                const bool expected = reference_reps[rep] == 0;
                if (expected) {
                    reference_reps[rep] = 1;
                    reference_new[pool_start[s] + k] = 1;
                }
                if (fresh != expected) {
                    GGML_ABORT("incremental pool mark mismatch: sequence %d pool %zu representative %zu", s, k, rep);
                }
            }
            if (fresh) {
                st.new_pools.push_back(pool_start[s] + k);
            }
        } else {
            fresh = st.rep_gen[rep] != st.generation;
            if (fresh) {
                st.rep_gen[rep] = st.generation;
                st.is_new[pool_start[s] + k] = st.generation;
            }
        }
        if (fresh) {
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.n_pool_real && (st.sparse_marks || ip == st.is_new.size()));

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (st.tree.active && st.tree.ub_to_col[i] >= 0) {
            continue;
        }
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    st.n_new_pre = st.n_new;

    if (st.tree.active) {
        const auto & sq = lay.seqs[tv->seq];
        const uint32_t N_pre = (uint32_t) sq.cells.size();
        const uint32_t P_pre = (uint32_t) sq.pools.size();
        const uint32_t r_pre = N_pre % kpool;
        GGML_ASSERT(by_order && P_pre == N_pre / kpool);
        st.tree.n_pre_pools = P_pre;

        // Every tree column u with (r_pre + depth[u] + 1) % kpool == 0 uniquely completes one
        // candidate pool along u's root-to-u ancestor path, with distinct rep cell col_cell[u].
        std::vector<int32_t> col_tpool_idx(tv->n_cols, -1);
        for (int32_t c = 0; c < tv->n_cols; ++c) {
            const uint32_t M_c = r_pre + (uint32_t) tv->depth[c] + 1;
            if (M_c % kpool != 0) {
                continue;
            }
            kpool_state::tree_pool tp;
            tp.members.resize(kpool);
            int32_t cur = c;
            uint32_t above = 0;
            for (int32_t step = (int32_t) kpool - 1; step >= 0; --step) {
                if (cur >= 0) {
                    tp.members[step] = tv->col_cell[cur];
                    if (step == 0) {
                        tp.first_pos = tv->pos0 + tv->depth[cur];
                    }
                    cur = tv->parent[cur];
                } else {
                    ++above;
                    GGML_ASSERT(above <= N_pre);
                    const auto & pc = sq.cells[N_pre - above];
                    tp.members[step] = pc.second;
                    if (step == 0) {
                        tp.first_pos = pc.first;
                    }
                }
            }
            tp.first_ext = idx->get_cells(tv->seq).ext_get(tp.members[0]);
            tp.rep = (int32_t) ((size_t) sq.strm * kv_size + tv->col_cell[c]);
            col_tpool_idx[c] = (int32_t) st.tree.pools.size();
            st.tree.pools.push_back(std::move(tp));
        }

        st.tree.cols.resize(tv->n_cols);
        for (int32_t c = 0; c < tv->n_cols; ++c) {
            auto & col = st.tree.cols[c];
            for (int32_t cur = c; cur >= 0; cur = tv->parent[cur]) {
                if (col_tpool_idx[cur] >= 0) {
                    col.vis_tpools.push_back((uint32_t) col_tpool_idx[cur]);
                }
            }
            std::reverse(col.vis_tpools.begin(), col.vis_tpools.end());
            const uint32_t M_c = r_pre + (uint32_t) tv->depth[c] + 1;
            const uint32_t n_tail = M_c % kpool;
            col.tail_cells.assign(kpool - 1, -1);
            int32_t cur = c;
            uint32_t above = 0;
            for (uint32_t k = 0; k < n_tail; ++k) {
                if (cur >= 0) {
                    col.tail_cells[k] = (int32_t) tv->col_cell[cur];
                    cur = tv->parent[cur];
                } else {
                    ++above;
                    GGML_ASSERT(above <= N_pre);
                    col.tail_cells[k] = (int32_t) sq.cells[N_pre - above].second;
                }
            }
        }

        st.n_pool_real = lay.n_pool_real + (uint32_t) st.tree.pools.size();
        st.n_new       = st.n_new_pre + (uint32_t) st.tree.pools.size();
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    const uint32_t n_pool_max_base = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t n_pool_max      = n_pool_max_base + (st.tree.active ? GGML_TREE1SEQ_MAX_COLS : 0u);
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq;
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad(st.n_pool_real) - 1, n_pool_max})});
    if (mem->has_compact_pool()) {
        // Keep one dead row beyond live pools; never scatter padding over a live pool.
        GGML_ASSERT(st.n_new <= st.n_pool_real && lay.n_pool_real <= n_pool_max_base);
        GGML_ASSERT(!st.tree.active || st.tree.pools.size() <= lay.compact_tree_cap);
        GGML_ASSERT(lay.compact_n_slots >= lay.compact_n_live);
        st.n_new_g = std::min(st.n_new_g, st.n_new + (lay.compact_n_slots - lay.compact_n_live));
    }
    std::sort(st.new_pools.begin(), st.new_pools.end());
    if (validate_marks) {
        std::vector<uint32_t> expected;
        for (uint32_t i = 0; i < reference_new.size(); ++i) {
            if (reference_new[i] != 0) {
                expected.push_back(i);
            }
        }
        if (st.new_pools != expected || st.n_new_pre != expected.size()) {
            GGML_ABORT("incremental pool marks differ from dense reference: %u pools, %zu expected", st.n_new_pre, expected.size());
        }
    }
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return b1_st_cur ? *b1_st_cur : *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_pad(kpool_cur().n_pool_real);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

bool llama_memory_hybrid_idx_context::use_kpool_store_only() const {
    static const bool enabled = [] {
        const char * value = std::getenv("LLAMA_MTP_POOL_STORE_ONLY");
        return value == nullptr || std::atoi(value) != 0;  // default on (owner 2026-10-22); 0 turns it off
    }();
    return enabled && kpool_incremental();
}

// fork: compact slots follow stable representative slot assignments, safe across multi-sequence appends and edits.
void llama_memory_hybrid_idx_context::compact_pool_inputs(ggml_tensor * pool_cells, ggml_tensor * new_pool_rep, bool pad_neg1) const {
    if (!mem->has_compact_pool()) {
        return;
    }
    const auto & st  = kpool_cur();
    const auto & lay = kpool_lay_cur();
    const uint32_t capacity  = mem->get_compact_capacity();
    const uint32_t dead_slot = lay.compact_dead_slot;
    GGML_ASSERT(capacity >= 2 && dead_slot == capacity - 1 && lay.compact_n_slots <= dead_slot);
    GGML_ASSERT(st.n_new <= st.n_pool_real && st.n_new <= st.n_new_g);
    GGML_ASSERT(lay.compact_n_live <= lay.compact_n_slots);
    GGML_ASSERT(pad_neg1 || st.n_new_g - st.n_new <= lay.compact_n_slots - lay.compact_n_live);
    GGML_ASSERT(new_pool_rep->type == GGML_TYPE_I64 && ggml_is_contiguous(new_pool_rep));
    GGML_ASSERT(new_pool_rep->ne[0] == st.n_new_g && ggml_backend_buffer_is_host(new_pool_rep->buffer));

    const uint32_t n_pool_committed = st.tree.active ? lay.n_pool_real : st.n_pool_real;
    const uint32_t n_new_committed  = st.tree.active ? st.n_new_pre    : st.n_new;

    if (pool_cells) {
        GGML_ASSERT(pool_cells->type == GGML_TYPE_I32 && ggml_is_contiguous(pool_cells));
        GGML_ASSERT(pool_cells->ne[0] > st.n_pool_real && ggml_backend_buffer_is_host(pool_cells->buffer));
        auto * cells = (int32_t *) pool_cells->data;
        for (uint32_t i = 0; i < n_pool_committed; ++i) {
            const int32_t rep = cells[i];
            GGML_ASSERT(rep >= 0 && (size_t) rep < lay.compact_slot_of_rep.size());
            const int32_t slot = lay.compact_slot_of_rep[rep];
            GGML_ASSERT(slot >= 0 && (uint32_t) slot < lay.compact_n_slots);
            cells[i] = slot;
        }
        for (uint32_t i = n_pool_committed; i < st.n_pool_real; ++i) {
            const uint32_t q = i - n_pool_committed;
            GGML_ASSERT(q < lay.compact_tree_cap);
            cells[i] = (int32_t) (lay.compact_tree_base + q);
        }
        for (uint32_t i = st.n_pool_real; i < (uint32_t) pool_cells->ne[0]; ++i) {
            cells[i] = (int32_t) dead_slot;
        }
    }

    auto * reps = (int64_t *) new_pool_rep->data;
    for (uint32_t out = 0; out < n_new_committed; ++out) {
        const int64_t rep = reps[out];
        GGML_ASSERT(rep >= 0 && (size_t) rep < lay.compact_slot_of_rep.size());
        const int32_t slot = lay.compact_slot_of_rep[rep];
        GGML_ASSERT(slot >= 0 && (uint32_t) slot < lay.compact_n_slots);
        // Never scatter into a slot still shared CoW-style by another stream.
        GGML_ASSERT(lay.compact_slot_refs[slot] == lay.rep_count[rep]);
        reps[out] = slot;
    }
    for (uint32_t out = n_new_committed; out < st.n_new; ++out) {
        const uint32_t q = out - n_new_committed;
        GGML_ASSERT(q < lay.compact_tree_cap);
        reps[out] = (int64_t) (lay.compact_tree_base + q);
    }
    if (pad_neg1) {
        for (uint32_t out = st.n_new; out < st.n_new_g; ++out) {
            reps[out] = -1;
        }
    } else {
        uint32_t pad_slot = 0;
        for (uint32_t out = st.n_new; out < st.n_new_g; ++out) {
            while (pad_slot < lay.compact_n_slots && lay.compact_slot_live[pad_slot] != 0) {
                ++pad_slot;
            }
            GGML_ASSERT(pad_slot < lay.compact_n_slots);
            reps[out] = pad_slot++;
        }
    }
}

// fork: a KV-only helper graph reads no historic pool maps, visibility masks or tails. Fill only the new pool
// writes from the cached layout, with exactly the same global members, representatives, M-RoPE rows and padding.
void llama_memory_hybrid_idx_context::set_input_kpool_store(ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, bool pad_neg1) const {
    GGML_ASSERT(use_kpool_store_only());
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    const auto & st = kpool_cur();
    const auto & lay = kpool_lay_cur();
    const uint32_t kpool = mem->get_kpool();
    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t raw_stride = mem->has_idx_ring() ? mem->get_idx_ring_rows() : kv_size;
    const int64_t n_cells = (int64_t) kv_size*mem->get_mem_idx()->get_n_stream();
    const uint32_t n_new_g = st.n_new_g;
    GGML_ASSERT(st.n_new <= n_new_g);
    GGML_ASSERT(new_pool_idxs && ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(new_pool_idxs->type == GGML_TYPE_I32 && ggml_is_contiguous(new_pool_idxs));
    GGML_ASSERT(new_pool_idxs->ne[0] == kpool && new_pool_idxs->ne[1] == n_new_g);
    GGML_ASSERT(new_pool_rep && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->type == GGML_TYPE_I64 && ggml_is_contiguous(new_pool_rep));
    GGML_ASSERT(new_pool_rep->ne[0] == n_new_g);
    GGML_ASSERT(new_pool_pos && ggml_backend_buffer_is_host(new_pool_pos->buffer));
    GGML_ASSERT(new_pool_pos->type == GGML_TYPE_I32 && ggml_is_contiguous(new_pool_pos));
    GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    GGML_ASSERT(st.new_pools.size() == st.n_new && lay.rep_count.size() == (size_t) n_cells);

    const bool validate = kpool_validate();
    ggml_context_ptr reference_ctx;
    ggml_backend_buffer_ptr reference_buffer;
    std::array<ggml_tensor *, 3> expected = {};
    const std::array<ggml_tensor *, 3> actual = { new_pool_idxs, new_pool_rep, new_pool_pos };
    if (validate) {
        // Validation deliberately allocates the original full inputs and calls the unmodified reference fill.
        // Its buffers belong only to this CPU comparison and can never alias the graph's live store inputs.
        reference_ctx.reset(ggml_init({ 7*ggml_tensor_overhead(), nullptr, true }));
        GGML_ASSERT(reference_ctx != nullptr);
        const uint32_t n_pool = get_n_kpool();
        auto * cells = ggml_new_tensor_1d(reference_ctx.get(), GGML_TYPE_I32, n_pool);
        auto * idxs = ggml_new_tensor_2d(reference_ctx.get(), GGML_TYPE_I32, kpool, n_pool);
        auto * mask = ggml_new_tensor_2d(reference_ctx.get(), GGML_TYPE_I32, mem->is_kpool_windowed() ? 4 : 2, ubatch->n_tokens);
        auto * tail = ggml_new_tensor_2d(reference_ctx.get(), GGML_TYPE_I32, kpool - 1, ubatch->n_tokens);
        auto * ref_idx = ggml_dup_tensor(reference_ctx.get(), new_pool_idxs);
        auto * ref_rep = ggml_dup_tensor(reference_ctx.get(), new_pool_rep);
        auto * ref_pos = ggml_dup_tensor(reference_ctx.get(), new_pool_pos);
        reference_buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(reference_ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(reference_buffer != nullptr);
        set_input_kpool_impl(cells, idxs, mask, tail, nullptr, ref_idx, ref_rep, ubatch, ref_pos, false, pad_neg1);
        expected = { ref_idx, ref_rep, ref_pos };
        // Every destination byte starts different from the independent reference, so omitted writes cannot pass.
        for (size_t i = 0; i < actual.size(); ++i) {
            const auto * want = (const uint8_t *) expected[i]->data;
            auto * got = (uint8_t *) actual[i]->data;
            const size_t size = ggml_nbytes(actual[i]);
            for (size_t j = 0; j < size; ++j) {
                got[j] = (uint8_t) ~want[j];
            }
        }
    }

    int64_t raw_dummy_cell = 0;
    if (!pad_neg1 && mem->has_idx_ring()) {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        raw_dummy_cell = (int64_t) sq.strm*raw_stride + (it->second % raw_stride);
    }

    auto * nidx = (int32_t *) new_pool_idxs->data;
    auto * nrep = (int64_t *) new_pool_rep->data;
    auto * npos = (int32_t *) new_pool_pos->data;
    // All four position planes include zeroed stable-graph padding.
    std::fill(npos, npos + 4*n_new_g, 0);
    uint32_t start = 0;
    uint32_t i_new = 0;
    // This scans the fixed sequence table and only the pools changed by this ubatch, never the historic pools.
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        GGML_ASSERT(sq.pool_cells.size() == sq.pools.size() && sq.pool_idxs.size() == sq.pools.size()*kpool);
        const uint32_t end = start + (uint32_t) sq.pools.size();
        while (i_new < st.new_pools.size() && st.new_pools[i_new] < end) {
            GGML_ASSERT(st.new_pools[i_new] >= start);
            const uint32_t pi = st.new_pools[i_new] - start;
            const uint32_t j = sq.pools[pi];
            for (uint32_t k = 0; k < kpool; ++k) {
                const uint32_t c_mem = (uint32_t) sq.pool_idxs[(size_t) pi*kpool + k];
                nidx[(size_t) i_new*kpool + k] = (int32_t) ((int64_t) sq.strm*raw_stride + (mem->has_idx_ring() ? (c_mem % raw_stride) : c_mem));
            }
            nrep[i_new] = sq.pool_cells[pi];
            const uint32_t c = sq.cells[j].second;
            const auto & ext = mem->get_mem_idx()->get_cells(s).ext_get(c);
            npos[0*n_new_g + i_new] = sq.cells[j].first;
            npos[1*n_new_g + i_new] = ext.y;
            npos[2*n_new_g + i_new] = ext.x;
            npos[3*n_new_g + i_new] = sq.cells[j].first;
            ++i_new;
        }
        start = end;
    }
    GGML_ASSERT(start == st.n_pool_real && i_new == st.n_new);

    // Keep the generic fill's smallest unused destinations, in ascending order. Representatives shared by several
    // sequences remain protected by rep_count; every padded entry has a distinct scatter destination.
    int64_t pad_cell = 0;
    for (; i_new < n_new_g; ++i_new) {
        if (pad_neg1) {
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i_new*kpool + k] = 0;
            }
            nrep[i_new] = -1;
        } else {
            while (pad_cell < n_cells && lay.rep_count[pad_cell] != 0) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_cells);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i_new*kpool + k] = mem->has_idx_ring() ? (int32_t) raw_dummy_cell : (int32_t) pad_cell;
            }
            nrep[i_new] = pad_cell++;
        }
    }

    compact_pool_inputs(nullptr, new_pool_rep, pad_neg1);

    if (validate) {
        const char * names[] = { "new_pool_idxs", "new_pool_rep", "new_pool_pos" };
        for (size_t i = 0; i < actual.size(); ++i) {
            const auto * want = (const uint8_t *) expected[i]->data;
            const auto * got = (const uint8_t *) actual[i]->data;
            const size_t size = ggml_nbytes(actual[i]);
            if (std::memcmp(want, got, size) != 0) {
                size_t offset = 0;
                while (offset < size && want[offset] == got[offset]) {
                    ++offset;
                }
                GGML_ABORT("store-only pool input mismatch: %s byte %zu sequence %d position %d (expected %u, got %u)",
                        names[i], offset, ubatch->seq_id[0][0], ubatch->pos[0], (unsigned) want[offset], (unsigned) got[offset]);
            }
        }
        // A regression counts this marker per real fill, so a graph silently falling back cannot pass.
        LLAMA_LOG_DEBUG("%s: MTP pool store-only inputs validated (%u real, %u slots)\n", __func__, st.n_new, n_new_g);
    }
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, bool pad_neg1) const {
    const bool incremental = kpool_incremental();

    if (incremental && kpool_validate()) {
        std::array<ggml_tensor *, 8> tensors = { pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_rep, new_pool_pos };
        const char * names[] = { "pool_cells", "pool_idxs", "pool_mask", "tail_idxs", "sel_mask", "new_pool_idxs", "new_pool_rep", "new_pool_pos" };
        std::array<std::vector<uint8_t>, 8> reference;
        set_input_kpool_impl(pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_rep, ubatch, new_pool_pos, false, pad_neg1);
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (tensors[i] != nullptr) {
                const size_t size = ggml_nbytes(tensors[i]);
                const auto * data = (const uint8_t *) tensors[i]->data;
                if (size > 0) {
                    reference[i].assign(data, data + size);
                }
            }
        }
        // Poison from the captured reference only after all tensors have been saved, before the optimized fill.
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (!reference[i].empty()) {
                auto * data = (uint8_t *) tensors[i]->data;
                for (size_t j = 0; j < reference[i].size(); ++j) {
                    data[j] = (uint8_t) ~reference[i][j];
                }
            }
        }
        set_input_kpool_impl(pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_rep, ubatch, new_pool_pos, true, pad_neg1);
        for (size_t i = 0; i < tensors.size(); ++i) {
            if (!reference[i].empty() && std::memcmp(reference[i].data(), tensors[i]->data, reference[i].size()) != 0) {
                const auto * data = (const uint8_t *) tensors[i]->data;
                size_t offset = 0;
                while (reference[i][offset] == data[offset]) {
                    ++offset;
                }
                const size_t token = i >= 2 && i <= 4 ? offset/(reference[i].size()/ubatch->n_tokens) : 0;
                GGML_ABORT("incremental pool input mismatch: %s byte %zu sequence %d position %d (expected %u, got %u)",
                        names[i], offset, ubatch->seq_id[token][0], ubatch->pos[token], (unsigned) reference[i][offset], (unsigned) data[offset]);
            }
        }
        return;
    }
    set_input_kpool_impl(pool_cells, pool_idxs, pool_mask, tail_idxs, sel_mask, new_pool_idxs, new_pool_rep, ubatch, new_pool_pos, incremental, pad_neg1);
}

void llama_memory_hybrid_idx_context::set_input_kpool_impl(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, bool incremental, bool pad_neg1) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = kpool_lay_cur();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool           by_order   = mem->get_kpool_by_order();
    const bool           align_zero = mem->is_kpool_windowed();
    const uint32_t       n_swa      = mem->get_mem_idx()->get_n_swa();
    const llama_swa_type swa_type   = mem->get_mem_idx()->get_swa_type();
    const llama_pos      n_swa_sink = (llama_pos) mem->get_mem_idx()->get_swa_sink();

    GGML_ASSERT(n_pool == kpool_pad(st.n_pool_real));
    GGML_ASSERT(st.sparse_marks ? st.new_pools.size() == st.n_new_pre : st.is_new.size() == lay.n_pool_real);
    // an I32 pool_mask is a range mask: [lo, hi) (ne[0]==2) or [lo0, hi0, lo1, hi1) (ne[0]==4, windowed SWA + sinks)
    GGML_ASSERT((pool_mask->type == GGML_TYPE_I32 ? (pool_mask->ne[0] == 2 || pool_mask->ne[0] == 4) :
            pool_mask->ne[0] == (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();
    const uint32_t raw_stride = mem->has_idx_ring() ? mem->get_idx_ring_rows() : kv_size;
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };
    auto raw_gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*raw_stride + (mem->has_idx_ring() ? (cell % raw_stride) : cell);
    };

    // Sequences present in this ubatch, pools of absent sequences must fall on the scatter sentinel row.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    int64_t raw_dummy_cell = 0;
    if (st.tree.active) {
        const auto & sq_tree = lay.seqs[st.tree.seq];
        dummy_cell = gcell(sq_tree, st.tree.col0_cell);
        raw_dummy_cell = raw_gcell(sq_tree, st.tree.col0_cell);
    } else {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
        raw_dummy_cell = raw_gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            if (st.tree.active && st.tree.ub_to_col[i] >= 0) {
                rank[i] = -1;
                continue;
            }
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    if (!incremental) {
        pool_end.reserve(n_pool);
    }

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        // All four position planes include zeroed stable-graph padding.
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    uint32_t i_new = 0;
    auto emit_new = [&](llama_seq_id s, size_t pi) {
        const auto & sq = lay.seqs[s];
        const uint32_t j = sq.pools[pi];
        GGML_ASSERT(i_new < n_new);
        for (uint32_t k = 0; k < kpool; ++k) {
            nidx[(size_t) i_new*kpool + k] = (int32_t) raw_gcell(sq, sq.cells[j + k].second);
        }
        nrep[i_new] = gcell(sq, sq.cells[j + kpool - 1].second);
        if (npos != nullptr) {
            // a pooled key is rotated to the M-RoPE position of its first member
            const uint32_t c = sq.cells[j].second;
            const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
            npos[0*n_new_g + i_new] = sq.cells[j].first;
            npos[1*n_new_g + i_new] = e.y;
            npos[2*n_new_g + i_new] = e.x;
            npos[3*n_new_g + i_new] = sq.cells[j].first;
        }
        ++i_new;
    };

    uint32_t n_pool_real = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        const uint32_t start = n_pool_real;
        seq_pool_start[s] = start;
        n_pool_real += (uint32_t) sq.pools.size();
        GGML_ASSERT(n_pool_real < n_pool);

        const bool inert = n_stream_kv > 1 && !seq_in_ub[s];
        if (incremental) {
            GGML_ASSERT(sq.pool_cells.size() == sq.pools.size() && sq.pool_idxs.size() == sq.pools.size()*kpool);
            if (!sq.pools.empty()) {
                std::memcpy(pcell + start, sq.pool_cells.data(), sq.pool_cells.size()*sizeof(int32_t));
                if (inert) {
                    std::fill(pidx + (size_t) start*kpool, pidx + (size_t) n_pool_real*kpool, sentinel);
                } else {
                    std::memcpy(pidx + (size_t) start*kpool, sq.pool_idxs.data(), sq.pool_idxs.size()*sizeof(int32_t));
                }
            }
            while (i_new < st.new_pools.size() && st.new_pools[i_new] < n_pool_real) {
                GGML_ASSERT(st.new_pools[i_new] >= start);
                emit_new(s, st.new_pools[i_new] - start);
            }
        } else {
            for (size_t pi = 0; pi < sq.pools.size(); ++pi) {
                const uint32_t j  = sq.pools[pi];
                const uint32_t ip = start + (uint32_t) pi;
                pcell[ip] = (int32_t) gcell(sq, sq.cells[j + kpool - 1].second);
                for (uint32_t k = 0; k < kpool; ++k) {
                    pidx[(size_t) ip*kpool + k] = inert ? sentinel : (int32_t) sq.cells[j + k].second;
                }
                if (st.sparse_marks ? std::binary_search(st.new_pools.begin(), st.new_pools.end(), ip) :
                        st.is_new[ip] == st.generation) {
                    emit_new(s, pi);
                }
                pool_end.push_back(sq.cells[j + kpool - 1].first);
            }
        }
    }
    const uint32_t tree_pool_base = n_pool_real;
    if (st.tree.active) {
        GGML_ASSERT(i_new == st.n_new_pre);
        const auto & sq_tree = lay.seqs[st.tree.seq];
        for (size_t q = 0; q < st.tree.pools.size(); ++q) {
            const auto & tp = st.tree.pools[q];
            const uint32_t ip = tree_pool_base + (uint32_t) q;
            GGML_ASSERT(ip < n_pool);
            pcell[ip] = tp.rep;
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) tp.members[k];
                nidx[(size_t) i_new*kpool + k] = (int32_t) raw_gcell(sq_tree, tp.members[k]);
            }
            nrep[i_new] = tp.rep;
            if (npos != nullptr) {
                npos[0*n_new_g + i_new] = tp.first_pos;
                npos[1*n_new_g + i_new] = tp.first_ext.y;
                npos[2*n_new_g + i_new] = tp.first_ext.x;
                npos[3*n_new_g + i_new] = tp.first_pos;
            }
            ++i_new;
        }
        n_pool_real += (uint32_t) st.tree.pools.size();
        GGML_ASSERT(n_pool_real == st.n_pool_real && n_pool_real < n_pool);
    }
    GGML_ASSERT(i_new == n_new);

    // Padded entries re-pool cells whose pooled slot is never read: only the reps of complete pools are read.
    // Each entry takes its own cell, entries sharing one would write it from several threads in the scatter.
    if (n_new_g > n_new) {
        std::vector<int64_t> reps;
        if (!incremental || st.tree.active) {
            reps.assign(pcell, pcell + n_pool_real);
            std::sort(reps.begin(), reps.end());
        }

        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i) {
            if (pad_neg1) {
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = 0;
                }
                nrep[i] = -1;
            } else {
                while (pad_cell < (int64_t) kv_size*n_stream_kv && (incremental && !st.tree.active ?
                        lay.rep_count[pad_cell] != 0 : std::binary_search(reps.begin(), reps.end(), pad_cell))) {
                    ++pad_cell;
                }
                GGML_ASSERT(pad_cell < (int64_t) kv_size*n_stream_kv);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i*kpool + k] = mem->has_idx_ring() ? (int32_t) raw_dummy_cell : (int32_t) pad_cell;
                }
                nrep[i] = pad_cell++;
            }
        }
    }

    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();

            if (st.tree.active && st.tree.ub_to_col[i] >= 0) {
                if constexpr (std::is_same_v<T, int32_t>) {
                    GGML_ABORT("TREE1SEQ QSA requires non-range pool_mask");
                } else {
                    const auto & col = st.tree.cols[st.tree.ub_to_col[i]];
                    const T keep = llama_cast<T>(0.0f);
                    const T drop = llama_cast<T>(-INFINITY);

                    T * row = data + (size_t) i*n_pool;
                    std::fill(row, row + n_pool, drop);
                    std::fill(row + p0, row + p0 + st.tree.n_pre_pools, keep);
                    for (uint32_t q : col.vis_tpools) {
                        row[tree_pool_base + q] = keep;
                    }

                    if (gm != nullptr) {
                        const uint32_t nv  = st.tree.n_pre_pools + (uint32_t) col.vis_tpools.size();
                        const uint32_t nvc = std::min(nv, n_top);
                        float * grow = gm + (size_t) i*n_sel;
                        std::fill(grow,                      grow + (size_t) nvc*kpool,   0.0f);
                        std::fill(grow + (size_t) nvc*kpool, grow + (size_t) n_top*kpool, -INFINITY);
                    }
                }
                continue;
            }

            const auto & ends = incremental ? lay.seqs[s].pool_end : pool_end;
            const auto first = ends.begin() + (incremental ? 0 : p0);
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(first, first + (p1 - p0), p) - first);

            if constexpr (std::is_same_v<T, int32_t>) {
                const int64_t m_stride = pool_mask->ne[0];
                uint32_t n_vis = nv;
                if (n_swa == 0 || swa_type == LLAMA_SWA_TYPE_NONE) {
                    data[(size_t) m_stride*i + 0] = (int32_t) p0;
                    data[(size_t) m_stride*i + 1] = (int32_t) (p0 + nv);
                    if (m_stride == 4) {
                        data[(size_t) m_stride*i + 2] = (int32_t) (p0 + nv);
                        data[(size_t) m_stride*i + 3] = (int32_t) (p0 + nv);
                    }
                } else {
                    // Windowed ring exact visibility in O(log N): sinks [0, n_sink_vis) + active SWA window
                    // [first_live, nv), excluding lazy-evicted expired pools between them bit-for-bit with F16.
                    const auto & sq = lay.seqs[s];
                    uint32_t n_sink_vis = 0;
                    if (n_swa_sink > 0 && nv > 0) {
                        uint32_t lo = 0, hi = nv;
                        while (lo < hi) {
                            const uint32_t mid = lo + (hi - lo) / 2;
                            if (sq.cells[sq.pools[mid]].first < n_swa_sink) {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        n_sink_vis = lo;
                    }
                    uint32_t first_live = n_sink_vis;
                    {
                        uint32_t lo = n_sink_vis, hi = nv;
                        while (lo < hi) {
                            const uint32_t mid = lo + (hi - lo) / 2;
                            if (llama_hparams::is_masked_swa(n_swa, swa_type, first[mid], p)) {
                                lo = mid + 1;
                            } else {
                                hi = mid;
                            }
                        }
                        first_live = lo;
                    }
                    if (m_stride == 4) {
                        if (first_live == n_sink_vis) {
                            // Contiguous (no expired gap): collapse into range 0, leave range 1 empty.
                            data[(size_t) 4*i + 0] = (int32_t) p0;
                            data[(size_t) 4*i + 1] = (int32_t) (p0 + nv);
                            data[(size_t) 4*i + 2] = (int32_t) (p0 + nv);
                            data[(size_t) 4*i + 3] = (int32_t) (p0 + nv);
                        } else {
                            data[(size_t) 4*i + 0] = (int32_t) p0;
                            data[(size_t) 4*i + 1] = (int32_t) (p0 + n_sink_vis);
                            data[(size_t) 4*i + 2] = (int32_t) (p0 + first_live);
                            data[(size_t) 4*i + 3] = (int32_t) (p0 + nv);
                        }
                    } else {
                        GGML_ASSERT(n_sink_vis == 0 && "I32[2] range mask cannot represent SWA sinks with expired gap");
                        data[(size_t) 2*i + 0] = (int32_t) (p0 + first_live);
                        data[(size_t) 2*i + 1] = (int32_t) (p0 + nv);
                    }
                    n_vis = n_sink_vis + (nv - first_live);
                }
                if (gm != nullptr) {
                    const uint32_t nvc = std::min(n_vis, n_top);
                    float * grow = gm + (size_t) i*n_sel;
                    std::fill(grow,                      grow + (size_t) nvc*kpool,   0.0f);
                    std::fill(grow + (size_t) nvc*kpool, grow + (size_t) n_top*kpool, -INFINITY);
                }
                continue;
            } else {
                const T keep = llama_cast<T>(0.0f);
                const T drop = llama_cast<T>(-INFINITY);

                T * row = data + (size_t) i*n_pool;
                std::fill(row, row + n_pool, drop);
                if (n_swa == 0 || swa_type == LLAMA_SWA_TYPE_NONE) {
                    std::fill(row + p0, row + p0 + nv, keep);
                } else {
                    // fork (Q4ARCH-G4): windowed ring visibility: keep sinks and pools whose end is inside the SWA window
                    const auto & sq = lay.seqs[s];
                    uint32_t n_vis = 0;
                    for (uint32_t pi = 0; pi < nv; ++pi) {
                        const llama_pos ps = sq.cells[sq.pools[pi]].first;
                        const llama_pos pe = first[pi];
                        if (ps < n_swa_sink || !llama_hparams::is_masked_swa(n_swa, swa_type, pe, p)) {
                            row[p0 + pi] = keep;
                            ++n_vis;
                        }
                    }
                    if (gm != nullptr) {
                        const uint32_t nvc = std::min(n_vis, n_top);
                        float * grow = gm + (size_t) i*n_sel;
                        std::fill(grow,                      grow + (size_t) nvc*kpool,   0.0f);
                        std::fill(grow + (size_t) nvc*kpool, grow + (size_t) n_top*kpool, -INFINITY);
                    }
                    continue;
                }
            }

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_I32) {
        fill_mask((int32_t *) pool_mask->data);
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        if (st.tree.active && st.tree.ub_to_col[i] >= 0) {
            const auto & col = st.tree.cols[st.tree.ub_to_col[i]];
            for (uint32_t k = 0; k < kpool - 1; ++k) {
                const int32_t c = col.tail_cells[k];
                const bool real = c >= 0;
                tidx[(size_t) i*(kpool - 1) + k] = real ? c : sentinel;
                if (gm != nullptr && n_sel % kpool != 0) {
                    gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
                }
            }
            continue;
        }

        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - (align_zero ? (llama_pos) 0 : sq.pos_min) + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }
    compact_pool_inputs(pool_cells, new_pool_rep, pad_neg1);
}

void llama_memory_hybrid_idx_context::set_input_kpool_dev(
        ggml_backend_t       backend,
        ggml_tensor        * pool_mask,
        ggml_tensor        * tail_idxs,
        ggml_tensor        * new_pool_idxs,
        ggml_tensor        * new_pool_rep,
        const llama_ubatch * ubatch,
        ggml_tensor        * new_pool_pos,
        bool                 pad_neg1) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr && mem->has_dev_kpool());
    GGML_ASSERT(backend != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));

    const uint32_t kpool = mem->get_kpool();
    const uint32_t n_kv  = get_idx()->get_n_kv();

    const auto & st  = kpool_cur();
    const auto & lay = kpool_lay_cur();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = get_n_kpool();
    const uint32_t n_new    = st.n_new;
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();
    const bool compact  = mem->has_compact_pool();

    ggml_tensor * dev_cells = mem->get_dev_pool_cells();
    ggml_tensor * dev_idxs  = mem->get_dev_pool_idxs();
    GGML_ASSERT(dev_cells != nullptr && dev_idxs != nullptr);
    GGML_ASSERT((int64_t) n_pool <= dev_cells->ne[0] && (int64_t) n_pool <= dev_idxs->ne[1] && dev_idxs->ne[0] == (int64_t) kpool);
    GGML_ASSERT(st.sparse_marks && st.new_pools.size() == st.n_new);
    GGML_ASSERT(pool_mask->ne[0] == (pool_mask->type == GGML_TYPE_I32 ? 2 : (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool * n_new_g);
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4 * (int64_t) n_new_g);
    }

    const uint32_t kv_size     = mem->get_mem_idx()->get_size();
    const uint32_t raw_stride  = mem->has_idx_ring() ? mem->get_idx_ring_rows() : kv_size;
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();
    const int32_t  sentinel    = (int32_t) n_kv;

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm * kv_size + cell;
    };
    auto raw_gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm * raw_stride + (mem->has_idx_ring() ? (cell % raw_stride) : cell);
    };

    std::array<uint8_t, LLAMA_MAX_SEQ> seq_in_ub = {};
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    int64_t dummy_cell = 0;
    int64_t raw_dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
        raw_dummy_cell = raw_gcell(sq, it->second);
    }

    std::vector<int64_t> rank;
    if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();
        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    int32_t * nidx = (int32_t *) new_pool_idxs->data;
    int64_t * nrep = (int64_t *) new_pool_rep->data;
    int32_t * npos = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4 * n_new_g, 0);
    }

    uint32_t i_new = 0;
    auto emit_new = [&](llama_seq_id s, size_t pi) {
        const auto & sq = lay.seqs[s];
        const uint32_t j = sq.pools[pi];
        GGML_ASSERT(i_new < n_new);
        for (uint32_t k = 0; k < kpool; ++k) {
            nidx[(size_t) i_new * kpool + k] = (int32_t) raw_gcell(sq, sq.cells[j + k].second);
        }
        nrep[i_new] = gcell(sq, sq.cells[j + kpool - 1].second);
        if (npos != nullptr) {
            const uint32_t c = sq.cells[j].second;
            const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
            npos[0 * n_new_g + i_new] = sq.cells[j].first;
            npos[1 * n_new_g + i_new] = e.y;
            npos[2 * n_new_g + i_new] = e.x;
            npos[3 * n_new_g + i_new] = sq.cells[j].first;
        }
        ++i_new;
    };

    std::array<uint32_t, LLAMA_MAX_SEQ> seq_pool_start = {};
    uint32_t n_pool_real = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        const uint32_t start = n_pool_real;
        seq_pool_start[s] = start;
        n_pool_real += (uint32_t) sq.pools.size();
        GGML_ASSERT(n_pool_real < n_pool);
        GGML_ASSERT(sq.pool_cells.size() == sq.pools.size() && sq.pool_idxs.size() == sq.pools.size() * kpool);
        while (i_new < st.new_pools.size() && st.new_pools[i_new] < n_pool_real) {
            GGML_ASSERT(st.new_pools[i_new] >= start);
            emit_new(s, st.new_pools[i_new] - start);
        }
    }
    GGML_ASSERT(i_new == n_new);

    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i) {
            if (pad_neg1) {
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i * kpool + k] = 0;
                }
                nrep[i] = -1;
            } else {
                while (pad_cell < (int64_t) kv_size * n_stream_kv && lay.rep_count[pad_cell] != 0) {
                    ++pad_cell;
                }
                GGML_ASSERT(pad_cell < (int64_t) kv_size * n_stream_kv);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i * kpool + k] = mem->has_idx_ring() ? (int32_t) raw_dummy_cell : (int32_t) pad_cell;
                }
                nrep[i] = pad_cell++;
            }
        }
    }

    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            const auto & ends = lay.seqs[s].pool_end;
            const uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1) / kpool)) :
                (uint32_t) (std::upper_bound(ends.begin(), ends.begin() + (p1 - p0), p) - ends.begin());

            if constexpr (std::is_same_v<T, int32_t>) {
                data[(size_t) 2 * i + 0] = (int32_t) p0;
                data[(size_t) 2 * i + 1] = (int32_t) (p0 + nv);
            } else {
                const T keep = llama_cast<T>(0.0f);
                const T drop = llama_cast<T>(-INFINITY);
                T * row = data + (size_t) i * n_pool;
                std::fill(row, row + n_pool, drop);
                std::fill(row + p0, row + p0 + nv, keep);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_I32) {
        fill_mask((int32_t *) pool_mask->data);
    } else if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - (mem->is_kpool_windowed() ? (llama_pos) 0 : sq.pos_min) + 1) % (llama_pos) kpool);

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            if (k < n_tail && by_order) {
                cell = (int32_t) sq.cells[rank[i] - k].second;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                }
            }
            tidx[(size_t) i * (kpool - 1) + k] = cell;
        }
    }

    compact_pool_inputs(nullptr, new_pool_rep, pad_neg1);

    // Stream-ordered delta upload into the persistent device k-pool map tables.
    using upload_offset_fn_t = bool (*)(ggml_backend_t, const void *, ggml_tensor *, size_t, size_t);
    using upload_flush_fn_t  = void (*)(ggml_backend_t);
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto upload_offset_fn = (upload_offset_fn_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_upload_host_small_offset");
    auto upload_flush_fn  = (upload_flush_fn_t)  ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_upload_flush");

    auto upload_slice = [&](ggml_tensor * dst, const void * src, size_t dst_offset, size_t size) {
        if (size == 0) {
            return;
        }
        if (upload_offset_fn && upload_offset_fn(backend, src, dst, dst_offset, size)) {
            return;
        }
        if (upload_flush_fn) {
            upload_flush_fn(backend);
        }
        ggml_backend_synchronize(backend);
        ggml_backend_tensor_set(dst, src, dst_offset, size);
    };

    auto map_cell = [&](int32_t rep) -> int32_t {
        if (!compact) {
            return rep;
        }
        GGML_ASSERT(rep >= 0 && (size_t) rep < lay.compact_slot_of_rep.size());
        const int32_t slot = lay.compact_slot_of_rep[rep];
        GGML_ASSERT(slot >= 0 && (uint32_t) slot < lay.compact_dead_slot);
        return slot;
    };

    auto & sync = mem->get_dev_kpool_sync();
    bool can_delta = sync.valid &&
            sync.backend == backend &&
            sync.reset_gen == mem->get_kpool_reset_gen() &&
            sync.n_pool_synced == n_pool &&
            sync.n_kv == n_kv &&
            sync.compact == compact &&
            !b1_st_cur && !b1_lay_cur &&
            (n_stream_kv == 1 || sync.seq_in_ub == seq_in_ub);
    int delta_seq = -1;
    if (can_delta) {
        bool saw_change = false;
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const uint32_t prev  = sync.seq_pool_count[s];
            const uint32_t cur   = (uint32_t) lay.seqs[s].pools.size();
            const uint32_t dirty = mem->get_kpool_seq_dirty_from(s);
            const bool changed   = (cur != prev) || (dirty < prev);
            if (saw_change && (prev > 0 || cur > 0)) {
                can_delta = false;
                break;
            }
            if (changed) {
                saw_change = true;
                delta_seq = s;
            }
        }
    }

    if (can_delta) {
        if (!sync.logged_delta) {
            sync.logged_delta = true;
            LLAMA_LOG_WARN("[SELFCOMMIT] QSA dev kpool delta fast path engaged (0 B on non-boundary tokens, %u B on pool boundary/tail rollback)\n",
                    (1u + kpool) * (uint32_t) sizeof(int32_t));
        }
        if (delta_seq >= 0) {
            const auto & sq = lay.seqs[delta_seq];
            const uint32_t sq_prev     = sync.seq_pool_count[delta_seq];
            const uint32_t sq_cur      = (uint32_t) sq.pools.size();
            const uint32_t sq_dirty    = mem->get_kpool_seq_dirty_from(delta_seq);
            const uint32_t sq_lo       = std::min(std::min(sq_prev, sq_cur), sq_dirty);
            const uint32_t p_beg       = seq_pool_start[delta_seq] + sq_lo;
            const uint32_t p_end_new   = seq_pool_start[delta_seq] + sq_cur;
            const uint32_t p_end_patch = std::max(p_end_new, sync.n_pool_real);
            GGML_ASSERT(p_end_new == n_pool_real);
            GGML_ASSERT(p_end_patch < n_pool);

            const bool inert = n_stream_kv > 1 && !seq_in_ub[delta_seq];
            for (uint32_t ip = p_beg; ip < p_end_new; ++ip) {
                const uint32_t pi = sq_lo + (ip - p_beg);
                sync.host_cells[ip] = map_cell(sq.pool_cells[pi]);
                int32_t * dst_row = sync.host_idxs.data() + (size_t) ip * kpool;
                if (inert) {
                    std::fill(dst_row, dst_row + kpool, sentinel);
                } else {
                    std::memcpy(dst_row, sq.pool_idxs.data() + (size_t) pi * kpool, (size_t) kpool * sizeof(int32_t));
                }
            }
            for (uint32_t ip = p_end_new; ip < p_end_patch; ++ip) {
                sync.host_cells[ip] = sync.dummy_cell;
                int32_t * dst_row = sync.host_idxs.data() + (size_t) ip * kpool;
                std::fill(dst_row, dst_row + kpool, sentinel);
            }
            if (p_end_patch > p_beg) {
                const size_t n_delta = p_end_patch - p_beg;
                upload_slice(dev_cells, sync.host_cells.data() + p_beg,
                        (size_t) p_beg * sizeof(int32_t), n_delta * sizeof(int32_t));
                upload_slice(dev_idxs, sync.host_idxs.data() + (size_t) p_beg * kpool,
                        (size_t) p_beg * kpool * sizeof(int32_t), n_delta * kpool * sizeof(int32_t));
            }

            sync.n_pool_real = p_end_new;
            sync.seq_pool_count[delta_seq] = sq_cur;
        }
        mem->kpool_seq_dirty_clear();
    } else {
        sync.host_cells.resize(n_pool);
        sync.host_idxs.resize((size_t) n_pool * kpool);
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            const auto & sq = lay.seqs[s];
            const uint32_t start = seq_pool_start[s];
            const uint32_t cnt   = (uint32_t) sq.pools.size();
            sync.seq_pool_count[s] = cnt;
            if (cnt == 0) {
                continue;
            }
            if (compact) {
                for (uint32_t pi = 0; pi < cnt; ++pi) {
                    sync.host_cells[start + pi] = map_cell(sq.pool_cells[pi]);
                }
            } else {
                std::memcpy(sync.host_cells.data() + start, sq.pool_cells.data(), (size_t) cnt * sizeof(int32_t));
            }
            const bool inert = n_stream_kv > 1 && !seq_in_ub[s];
            int32_t * dst_rows = sync.host_idxs.data() + (size_t) start * kpool;
            if (inert) {
                std::fill(dst_rows, dst_rows + (size_t) cnt * kpool, sentinel);
            } else {
                std::memcpy(dst_rows, sq.pool_idxs.data(), (size_t) cnt * kpool * sizeof(int32_t));
            }
        }
        const int32_t pad_cell_val = compact ? (int32_t) lay.compact_dead_slot : (int32_t) dummy_cell;
        std::fill(sync.host_cells.begin() + n_pool_real, sync.host_cells.end(), pad_cell_val);
        std::fill(sync.host_idxs.begin() + (size_t) n_pool_real * kpool, sync.host_idxs.end(), sentinel);

        upload_slice(dev_cells, sync.host_cells.data(), 0, (size_t) n_pool * sizeof(int32_t));
        upload_slice(dev_idxs,  sync.host_idxs.data(),  0, (size_t) n_pool * kpool * sizeof(int32_t));

        sync.valid         = true;
        sync.backend       = backend;
        sync.reset_gen     = mem->get_kpool_reset_gen();
        sync.n_pool_synced = n_pool;
        sync.n_pool_real   = n_pool_real;
        sync.n_kv          = n_kv;
        sync.compact       = compact;
        sync.dummy_cell    = pad_cell_val;
        sync.seq_in_ub     = seq_in_ub;
        mem->kpool_seq_dirty_clear();
    }

    if (mem->get_selfcommit_mode() == 2) {
        if (upload_flush_fn) {
            upload_flush_fn(backend);
        }
        ggml_backend_synchronize(backend);

        std::vector<int32_t> got_cells(n_pool);
        std::vector<int32_t> got_idxs((size_t) n_pool * kpool);
        ggml_backend_tensor_get(dev_cells, got_cells.data(), 0, (size_t) n_pool * sizeof(int32_t));
        ggml_backend_tensor_get(dev_idxs,  got_idxs.data(),  0, (size_t) n_pool * kpool * sizeof(int32_t));

        ggml_context_ptr ref_ctx(ggml_init({ 8 * ggml_tensor_overhead(), nullptr, true }));
        GGML_ASSERT(ref_ctx != nullptr);
        ggml_tensor * ref_cells    = ggml_new_tensor_1d(ref_ctx.get(), GGML_TYPE_I32, n_pool);
        ggml_tensor * ref_idxs     = ggml_new_tensor_2d(ref_ctx.get(), GGML_TYPE_I32, kpool, n_pool);
        ggml_tensor * ref_mask     = ggml_dup_tensor(ref_ctx.get(), pool_mask);
        ggml_tensor * ref_tail     = ggml_dup_tensor(ref_ctx.get(), tail_idxs);
        ggml_tensor * ref_new_idxs = ggml_dup_tensor(ref_ctx.get(), new_pool_idxs);
        ggml_tensor * ref_new_rep  = ggml_dup_tensor(ref_ctx.get(), new_pool_rep);
        ggml_tensor * ref_new_pos  = new_pool_pos ? ggml_dup_tensor(ref_ctx.get(), new_pool_pos) : nullptr;
        ggml_backend_buffer_ptr ref_buf(ggml_backend_alloc_ctx_tensors_from_buft(ref_ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(ref_buf != nullptr);

        set_input_kpool_impl(ref_cells, ref_idxs, ref_mask, ref_tail, nullptr, ref_new_idxs, ref_new_rep,
                ubatch, ref_new_pos, false, pad_neg1);

        auto check_exact = [&](const char * name, const ggml_tensor * want_t, const ggml_tensor * got_t) {
            if (!want_t) {
                return;
            }
            const size_t nb = ggml_nbytes(want_t);
            if (std::memcmp(want_t->data, got_t->data, nb) != 0) {
                GGML_ABORT("[SELFCOMMIT=check] kpool host input mismatch on %s (n_pool=%u, n_pool_real=%u)",
                        name, n_pool, n_pool_real);
            }
        };
        check_exact("pool_mask",     ref_mask,     pool_mask);
        check_exact("tail_idxs",     ref_tail,     tail_idxs);
        check_exact("new_pool_idxs", ref_new_idxs, new_pool_idxs);
        check_exact("new_pool_rep",  ref_new_rep,  new_pool_rep);
        check_exact("new_pool_pos",  ref_new_pos,  new_pool_pos);

        const auto * want_cells = (const int32_t *) ref_cells->data;
        const auto * want_idxs  = (const int32_t *) ref_idxs->data;
        for (uint32_t ip = 0; ip < n_pool_real; ++ip) {
            if (got_cells[ip] != want_cells[ip]) {
                GGML_ABORT("[SELFCOMMIT=check] dev_pool_cells[%u] mismatch: got=%d want=%d (n_pool_real=%u)",
                        ip, got_cells[ip], want_cells[ip], n_pool_real);
            }
        }
        const int64_t max_cell = compact ? (int64_t) mem->get_compact_capacity() : (int64_t) kv_size * n_stream_kv;
        for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
            if (compact) {
                if (got_cells[ip] != (int32_t) lay.compact_dead_slot) {
                    GGML_ABORT("[SELFCOMMIT=check] dev_pool_cells[%u] pad mismatch: got=%d want=%u",
                            ip, got_cells[ip], lay.compact_dead_slot);
                }
            } else if (got_cells[ip] != sync.dummy_cell || got_cells[ip] < 0 || got_cells[ip] >= max_cell) {
                GGML_ABORT("[SELFCOMMIT=check] dev_pool_cells[%u] pad invalid: got=%d dummy=%d max=%lld",
                        ip, got_cells[ip], sync.dummy_cell, (long long) max_cell);
            }
        }
        if (std::memcmp(got_idxs.data(), want_idxs, (size_t) n_pool * kpool * sizeof(int32_t)) != 0) {
            size_t bad = 0;
            while (bad < (size_t) n_pool * kpool && got_idxs[bad] == want_idxs[bad]) {
                ++bad;
            }
            GGML_ABORT("[SELFCOMMIT=check] dev_pool_idxs[%zu] mismatch: got=%d want=%d (n_pool=%u, n_pool_real=%u)",
                    bad, got_idxs[bad], want_idxs[bad], n_pool, n_pool_real);
        }
    }
}

namespace {

static constexpr uint32_t LLAMA_QSA_COMPACT_MAGIC     = 0x43505351u; // "QSPC"
static constexpr uint32_t LLAMA_QSA_COMPACT_END_MAGIC = 0x45505351u; // "QSPE"
static constexpr uint32_t LLAMA_QSA_COMPACT_VERSION   = 1u;

template <typename Fn>
void qsa_coalesce_slot_runs(const std::vector<uint32_t> & slots, size_t row_bytes, Fn && fn) {
    size_t i = 0;
    while (i < slots.size()) {
        size_t j = i + 1;
        while (j < slots.size() && slots[j] == slots[j - 1] + 1) {
            ++j;
        }
        fn((size_t) slots[i] * row_bytes, (j - i) * row_bytes);
        i = j;
    }
}

} // namespace

bool llama_memory_hybrid_idx::idx_ring_can_rm_seq(llama_seq_id s, llama_pos p0, llama_pos p1) const {
    if (!has_idx_ring() || !mem_idx || s < 0 || s >= (llama_seq_id) mem_idx->get_n_seq_max()) {
        return true;
    }
    const bool unified = mem_idx->get_n_stream() == 1;
    if (!unified && s >= (llama_seq_id) mem_idx->get_n_stream()) {
        return true;
    }
    p0 = std::max<llama_pos>(p0, 0);
    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }
    if (p0 >= p1) {
        return true;
    }

    const uint32_t strm = unified ? 0u : mem_idx->get_stream(s);
    const auto & cells = mem_idx->get_cells(strm);
    const auto & sp = cells.seq_pos_get(s);
    if (sp.empty()) {
        return true;
    }

    auto it0 = sp.lower_bound(std::make_pair(p0, 0u));
    if (it0 == sp.end() || it0->first >= p1) {
        return true;
    }
    auto it1 = p1 == std::numeric_limits<llama_pos>::max() ? sp.end() : sp.lower_bound(std::make_pair(p1, 0u));
    if (it0 == sp.begin() && it1 == sp.end()) {
        return true;
    }

    const uint32_t max_used_p1 = cells.used_max_p1();
    if (it1 != sp.end()) {
        // Interior holes or prefix trims free low cells before surviving high cells; permit only before
        // half-ring occupancy so subsequent batches cannot wrap and collide with live/regrouped ring slots.
        if (max_used_p1 > idx_ring_rows / 2u || sp.size() > idx_ring_rows / 2u) {
            return false;
        }
    } else if (max_used_p1 > idx_ring_rows / 2u) {
        // Once past half-ring, suffix cuts require a contiguous [0 .. n_surv - 1] prefix below all removed cells
        // so find_slot resumes monotonically at n_surv without reusing low indices that alias live high cells.
        if (cells.get_used() != sp.size() || max_used_p1 != sp.size()) {
            return false;
        }
        size_t   n_rem       = 0;
        uint32_t min_rm_cell = std::numeric_limits<uint32_t>::max();
        for (auto it = it0; it != sp.end(); ++it) {
            ++n_rem;
            if (it->second < min_rm_cell) {
                min_rm_cell = it->second;
            }
        }
        const size_t n_surv = sp.size() - n_rem;
        if (min_rm_cell < n_surv) {
            return false;
        }
    }

    // Only surviving cells outside intact clean pools ending < min(p0, mem_idx_stale[s]) can require raw keys.
    auto check_from = sp.begin();
    const uint32_t kpool = get_kpool();
    if (kpool > 0 && kpool_lay != nullptr) {
        const auto & sq = kpool_lay->seqs[s];
        const llama_pos stale = std::min(p0, mem_idx_stale[s]);
        if (!sq.cells.empty() && sq.strm == strm && sq.pos_min == sp.begin()->first && stale > sq.pos_min) {
            const size_t keep = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale,
                    [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; }) - sq.pools.begin();
            if (keep > 0) {
                const size_t covered_end = (size_t) sq.pools[keep - 1] + kpool;
                if (covered_end <= sq.cells.size() && sq.cells[covered_end - 1].first < stale) {
                    check_from = sp.upper_bound(sq.cells[covered_end - 1]);
                }
            }
        }
    }

    size_t n_unpooled_surv = 0;
    for (auto it = check_from; it != sp.end(); ++it) {
        if (it->first >= p0 && it->first < p1) {
            if (it1 == sp.end()) {
                break;
            }
            continue;
        }
        if (!mem_idx->has_idx_ring_cell(strm, it->second)) {
            return false;
        }
        ++n_unpooled_surv;
    }
    // Keep enough ring headroom so a full max-window append cannot overwrite surviving unpooled cells.
    if (n_unpooled_surv > idx_ring_rows / 2u) {
        return false;
    }
    return true;
}

bool llama_memory_hybrid_idx::idx_ring_can_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) const {
    if (!has_idx_ring() || !mem_idx) {
        return true;
    }
    if (seq_id < 0) {
        if (p0 <= 0 && p1 < 0) {
            return true;
        }
        for (llama_seq_id s = 0; s < (llama_seq_id) mem_idx->get_n_seq_max(); ++s) {
            if (!idx_ring_can_rm_seq(s, p0, p1)) {
                return false;
            }
        }
        return true;
    }
    return idx_ring_can_rm_seq(seq_id, p0, p1);
}

void llama_memory_hybrid_idx::idx_ring_drop_seq_layout(llama_seq_id seq_id) {
    if (!kpool_lay || seq_id < 0 || seq_id >= LLAMA_MAX_SEQ) {
        return;
    }
    auto & lay = *kpool_lay;
    auto & sq = lay.seqs[seq_id];
    for (int32_t rep : sq.pool_cells) {
        lay.release_rep(rep);
    }
    GGML_ASSERT(lay.n_pool_real >= (uint32_t) sq.pools.size());
    lay.n_pool_real -= (uint32_t) sq.pools.size();
    sq = kpool_layout::seq();
    lay.reset_slot_pool_if_empty();
}

bool llama_memory_hybrid_idx::idx_ring_copy_seq_layout(
        llama_seq_id src, llama_seq_id dst, uint32_t strm_src, uint32_t strm_dst) {
    if (!kpool_lay || !mem_idx || !compact_pool || get_kpool() == 0 || src == dst || strm_src == strm_dst) {
        return false;
    }
    if (src < 0 || src >= LLAMA_MAX_SEQ || dst < 0 || dst >= LLAMA_MAX_SEQ) {
        return false;
    }
    auto & lay = *kpool_lay;
    const auto & sq_src = lay.seqs[src];
    if (sq_src.cells.empty() || sq_src.strm != strm_src || mem_idx_stale[src] != POS_CLEAN) {
        return false;
    }

    idx_ring_drop_seq_layout(dst);

    const uint32_t kv_size = mem_idx->get_size();
    const uint32_t tree_extra = get_mem_recr()->q4s_tree_enabled() ? GGML_TREE1SEQ_MAX_COLS : 0;
    lay.ensure_init((size_t) kv_size * mem_idx->get_n_stream(), compact_pool, compact_capacity, tree_extra);

    auto & sq_dst = lay.seqs[dst];
    sq_dst.pos_min   = sq_src.pos_min;
    sq_dst.strm      = strm_dst;
    sq_dst.cells     = sq_src.cells;
    sq_dst.pools     = sq_src.pools;
    sq_dst.pool_idxs = sq_src.pool_idxs;
    sq_dst.pool_end  = sq_src.pool_end;
    sq_dst.j_next    = sq_src.j_next;
    sq_dst.pool_cells.reserve(sq_src.pool_cells.size());

    for (size_t i = 0; i < sq_src.pool_cells.size(); ++i) {
        const int32_t rep_src = sq_src.pool_cells[i];
        GGML_ASSERT(rep_src >= 0 && (size_t) rep_src < lay.rep_count.size());
        const uint32_t local_rep = (uint32_t) ((size_t) rep_src - (size_t) strm_src * kv_size);
        const int32_t rep_dst = (int32_t) ((size_t) strm_dst * kv_size + local_rep);
        GGML_ASSERT(rep_dst >= 0 && (size_t) rep_dst < lay.rep_count.size());
        sq_dst.pool_cells.push_back(rep_dst);
        ++lay.rep_count[rep_dst];
        if (lay.has_compact()) {
            const int32_t slot = lay.compact_slot_of_rep[rep_src];
            GGML_ASSERT(slot >= 0 && (uint32_t) slot < lay.compact_n_slots && lay.compact_slot_live[slot] != 0);
            GGML_ASSERT(lay.compact_slot_of_rep[rep_dst] < 0);
            lay.compact_slot_of_rep[rep_dst] = slot;
            ++lay.compact_slot_refs[slot];
        }
    }
    lay.n_pool_real += (uint32_t) sq_dst.pools.size();
    mem_idx_stale[dst] = POS_CLEAN;
    ++kpool_reset_gen;
    return true;
}

void llama_memory_hybrid_idx::state_write_qsa_compact(
        llama_io_write_i & io, llama_seq_id seq_id, const std::vector<std::vector<uint32_t>> & saved_cells) const {
    GGML_ASSERT(mem_idx && compact_pool && has_idx_ring() && get_kpool_by_order());

    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;
    const uint32_t kpool       = get_kpool();
    const uint32_t idx_dim     = (uint32_t) hparams_idx.indexer_head_size;
    const uint32_t pool_type   = (uint32_t) (pool_q8 ? (pool_q8_rot ? ((uint32_t) GGML_TYPE_Q8_0 | 0x10000u) : (uint32_t) GGML_TYPE_Q8_0) : (uint32_t) GGML_TYPE_F16);
    const auto &   layer_ids   = mem_idx->get_layer_ids();
    const uint32_t n_layers    = (uint32_t) layer_ids.size();

    GGML_ASSERT(saved_cells.size() == n_stream_kv);
    GGML_ASSERT(n_layers > 0 && kpool > 0 && get_kpool_by_order());

    struct saved_pool_export {
        uint32_t src_slot = 0;
        std::vector<uint32_t> member_ords;
    };
    struct saved_seq_export {
        llama_seq_id seq       = -1;
        uint32_t     strm      = 0;
        uint8_t      is_clean  = 1;
        int64_t      stale_pos = 0;
        std::vector<saved_pool_export> pools;
    };

    auto find_ord = [&](uint32_t strm, uint32_t cell) -> int64_t {
        const auto & v = saved_cells[strm];
        auto it = std::lower_bound(v.begin(), v.end(), cell);
        return (it != v.end() && *it == cell) ? (int64_t) (it - v.begin()) : -1;
    };

    std::vector<saved_seq_export> seq_exports;
    std::vector<uint32_t> unique_src_slots;

    const llama_seq_id s_beg = seq_id >= 0 ? seq_id : 0;
    const llama_seq_id s_end = seq_id >= 0 ? seq_id : (llama_seq_id) LLAMA_MAX_SEQ - 1;
    for (llama_seq_id s = s_beg; s <= s_end; ++s) {
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            continue;
        }
        const uint32_t strm = unified ? 0u : mem_idx->get_stream(s);
        const auto & cells = mem_idx->get_cells(strm);
        const auto & sp = cells.seq_pos_get(s);
        if (sp.empty() || saved_cells[strm].empty()) {
            continue;
        }

        saved_seq_export exp;
        exp.seq  = s;
        exp.strm = strm;
        if (!kpool_lay || kpool_lay->seqs[s].cells.empty() || kpool_lay->seqs[s].strm != strm) {
            // Sequence has live cells whose k-pool layout is stale/unbuilt (e.g., right after seq_add/non-CoW seq_cp).
            exp.is_clean  = 0;
            exp.stale_pos = 0;
            seq_exports.push_back(std::move(exp));
            continue;
        }

        const auto & sq = kpool_lay->seqs[s];
        const llama_pos stale = mem_idx_stale[s];
        exp.is_clean  = stale == POS_CLEAN ? 1u : 0u;
        exp.stale_pos = stale == POS_CLEAN ? 0 : (int64_t) stale;

        for (size_t pi = 0; pi < sq.pools.size(); ++pi) {
            if (stale != POS_CLEAN && sq.pool_end[pi] >= stale) {
                exp.is_clean  = 0;
                exp.stale_pos = (int64_t) stale;
                break;
            }
            const uint32_t j = sq.pools[pi];
            saved_pool_export pe;
            pe.member_ords.resize(kpool);
            bool members_ok = true;
            for (uint32_t k = 0; k < kpool; ++k) {
                const uint32_t c = sq.cells[j + k].second;
                const int64_t ord = find_ord(strm, c);
                if (ord < 0 || !cells.seq_has(c, s)) {
                    members_ok = false;
                    break;
                }
                pe.member_ords[k] = (uint32_t) ord;
            }
            if (!members_ok) {
                exp.is_clean  = 0;
                exp.stale_pos = (int64_t) sq.cells[j].first;
                break;
            }
            const int32_t rep = sq.pool_cells[pi];
            GGML_ASSERT(rep >= 0 && (size_t) rep < kpool_lay->compact_slot_of_rep.size());
            const int32_t slot = kpool_lay->compact_slot_of_rep[rep];
            if (slot < 0) {
                exp.is_clean  = 0;
                exp.stale_pos = (int64_t) sq.cells[j].first;
                break;
            }
            pe.src_slot = (uint32_t) slot;
            unique_src_slots.push_back(pe.src_slot);
            exp.pools.push_back(std::move(pe));
        }
        if (exp.is_clean && (exp.pools.size() != sp.size() / kpool || sq.cells.size() != sp.size())) {
            exp.is_clean  = 0;
            exp.stale_pos = exp.pools.size() * kpool < sp.size()
                    ? (int64_t) std::next(sp.begin(), exp.pools.size() * kpool)->first
                    : 0;
        }
        seq_exports.push_back(std::move(exp));
    }

    std::sort(unique_src_slots.begin(), unique_src_slots.end());
    unique_src_slots.erase(std::unique(unique_src_slots.begin(), unique_src_slots.end()), unique_src_slots.end());

    // Live raw ring rows (sorted ascending by physical raw row for coalesced tensor reads)
    struct live_raw_entry {
        uint32_t phys_row;
        uint32_t ord;
    };
    std::vector<std::vector<live_raw_entry>> live_raw(n_stream_kv);
    for (uint32_t s = 0; s < n_stream_kv; ++s) {
        const auto & sc = saved_cells[s];
        for (uint32_t ord = 0; ord < (uint32_t) sc.size(); ++ord) {
            const uint32_t c = sc[ord];
            if (mem_idx->has_idx_ring_cell(s, c)) {
                const uint32_t phys_row = s * idx_ring_rows + (c % idx_ring_rows);
                live_raw[s].push_back({ phys_row, ord });
            }
        }
        std::sort(live_raw[s].begin(), live_raw[s].end(),
                [](const live_raw_entry & a, const live_raw_entry & b) { return a.phys_row < b.phys_row; });
    }

    const uint32_t n_unique_slots = (uint32_t) unique_src_slots.size();
    const uint32_t n_seqs_saved   = (uint32_t) seq_exports.size();

    io.write(&LLAMA_QSA_COMPACT_MAGIC,   sizeof(uint32_t));
    io.write(&LLAMA_QSA_COMPACT_VERSION, sizeof(uint32_t));
    io.write(&pool_type,                 sizeof(uint32_t));
    io.write(&idx_dim,                   sizeof(uint32_t));
    io.write(&kpool,                     sizeof(uint32_t));
    io.write(&n_layers,                  sizeof(uint32_t));
    io.write(&idx_ring_rows,             sizeof(uint32_t));
    io.write(&n_unique_slots,            sizeof(uint32_t));
    io.write(&n_seqs_saved,              sizeof(uint32_t));

    // Write ALL metadata (sequence pool maps + live raw ring maps) BEFORE tensor data so reads can
    // validate every structural and unpooled-coverage invariant prior to mutating slots or tensors.
    for (const auto & exp : seq_exports) {
        const uint32_t n_pools = (uint32_t) exp.pools.size();
        io.write(&exp.seq,       sizeof(llama_seq_id));
        io.write(&exp.strm,      sizeof(uint32_t));
        io.write(&exp.is_clean,  sizeof(uint8_t));
        io.write(&exp.stale_pos, sizeof(int64_t));
        io.write(&n_pools,       sizeof(uint32_t));
        for (const auto & pe : exp.pools) {
            auto it = std::lower_bound(unique_src_slots.begin(), unique_src_slots.end(), pe.src_slot);
            GGML_ASSERT(it != unique_src_slots.end() && *it == pe.src_slot);
            const uint32_t u_idx = (uint32_t) (it - unique_src_slots.begin());
            io.write(&u_idx, sizeof(uint32_t));
            io.write(pe.member_ords.data(), kpool * sizeof(uint32_t));
        }
    }

    io.write(&n_stream_kv, sizeof(uint32_t));
    for (uint32_t s = 0; s < n_stream_kv; ++s) {
        const uint32_t n_raw = (uint32_t) live_raw[s].size();
        io.write(&s,     sizeof(uint32_t));
        io.write(&n_raw, sizeof(uint32_t));
        for (const auto & e : live_raw[s]) {
            io.write(&e.ord, sizeof(uint32_t));
        }
    }

    if (n_unique_slots > 0) {
        for (uint32_t il : layer_ids) {
            ggml_tensor * t = pool_storage.at(il);
            GGML_ASSERT(t != nullptr && t->buffer != nullptr && ggml_backend_buffer_get_base(t->buffer) != nullptr);
            const size_t row_b = t->nb[1];
            GGML_ASSERT(row_b == ggml_row_size(t->type, t->ne[0]));
            qsa_coalesce_slot_runs(unique_src_slots, row_b, [&](size_t off, size_t bytes) {
                io.write_tensor(t, off, bytes);
            });
        }
    }

    for (uint32_t il : layer_ids) {
        ggml_tensor * k_tensor = mem_idx->get_k_storage(il);
        GGML_ASSERT(k_tensor != nullptr && k_tensor->buffer != nullptr && ggml_backend_buffer_get_base(k_tensor->buffer) != nullptr);
        const size_t raw_row_b = k_tensor->nb[1];
        GGML_ASSERT(raw_row_b == ggml_row_size(k_tensor->type, k_tensor->ne[0]));
        for (uint32_t s = 0; s < n_stream_kv; ++s) {
            std::vector<uint32_t> phys_rows;
            phys_rows.reserve(live_raw[s].size());
            for (const auto & e : live_raw[s]) {
                phys_rows.push_back(e.phys_row);
            }
            qsa_coalesce_slot_runs(phys_rows, raw_row_b, [&](size_t off, size_t bytes) {
                io.write_tensor(k_tensor, off, bytes);
            });
        }
    }

    io.write(&LLAMA_QSA_COMPACT_END_MAGIC, sizeof(uint32_t));
}

void llama_memory_hybrid_idx::state_read_qsa_compact(
        llama_io_read_i & io, llama_seq_id seq_id, const llama_kv_cache::slot_info_vec_t & sinfos_attn) {
    GGML_ASSERT(mem_idx && compact_pool && has_idx_ring() && get_kpool_by_order());

    uint32_t magic = 0, version = 0, pool_type = 0, idx_dim = 0, kpool = 0, n_layers = 0;
    uint32_t raw_stride_saved = 0, n_unique_slots = 0, n_seqs_saved = 0;
    io.read(&magic,            sizeof(uint32_t));
    io.read(&version,          sizeof(uint32_t));
    io.read(&pool_type,        sizeof(uint32_t));
    io.read(&idx_dim,          sizeof(uint32_t));
    io.read(&kpool,            sizeof(uint32_t));
    io.read(&n_layers,         sizeof(uint32_t));
    io.read(&raw_stride_saved, sizeof(uint32_t));
    io.read(&n_unique_slots,   sizeof(uint32_t));
    io.read(&n_seqs_saved,     sizeof(uint32_t));

    const uint32_t expect_pool_type = (uint32_t) (pool_q8 ? (pool_q8_rot ? ((uint32_t) GGML_TYPE_Q8_0 | 0x10000u) : (uint32_t) GGML_TYPE_Q8_0) : (uint32_t) GGML_TYPE_F16);
    const auto &   layer_ids        = mem_idx->get_layer_ids();
    if (magic != LLAMA_QSA_COMPACT_MAGIC || version != LLAMA_QSA_COMPACT_VERSION) {
        throw std::runtime_error("QSA compact state: invalid section magic or version");
    }
    if (pool_type != expect_pool_type || idx_dim != (uint32_t) hparams_idx.indexer_head_size ||
            kpool != get_kpool() || n_layers != (uint32_t) layer_ids.size() || raw_stride_saved == 0) {
        throw std::runtime_error("QSA compact state: incompatible indexer configuration");
    }

    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;
    const uint32_t kv_size     = mem_idx->get_size();
    const uint32_t n_seq_max   = mem_idx->get_n_seq_max();

    if (sinfos_attn.size() != n_stream_kv) {
        throw std::runtime_error("QSA compact state: stream count mismatch with restored layout");
    }
    if (n_unique_slots > compact_capacity) {
        throw std::runtime_error("QSA compact state: slot count exceeds compact pool capacity");
    }
    if (n_seqs_saved > LLAMA_MAX_SEQ || (seq_id >= 0 && n_seqs_saved > 1)) {
        throw std::runtime_error("QSA compact state: invalid sequence record count");
    }

    int32_t single_dst_strm = -1;
    if (seq_id >= 0) {
        for (uint32_t s = 0; s < n_stream_kv; ++s) {
            if (!sinfos_attn[s].empty()) {
                if (single_dst_strm >= 0 || sinfos_attn[s].n_stream() != 1) {
                    throw std::runtime_error("QSA compact state: unexpected multi-stream layout for single sequence");
                }
                single_dst_strm = (int32_t) s;
            }
        }
    }

    struct prepped_seq_rec {
        llama_seq_id target_seq  = -1;
        uint32_t     target_strm = 0;
        uint8_t      is_clean    = 1;
        int64_t      stale_pos   = 0;
        std::vector<std::pair<llama_pos, uint32_t>> cells;
        std::vector<uint32_t>  pool_j0;
        std::vector<uint32_t>  pool_u_idx;
        std::vector<int32_t>   pool_reps;
        std::vector<int32_t>   pool_idxs;
        std::vector<llama_pos> pool_end;
    };

    std::vector<prepped_seq_rec> seq_recs(n_seqs_saved);
    std::vector<uint8_t> u_used(n_unique_slots, 0);
    std::array<uint8_t, LLAMA_MAX_SEQ> seen_seq = {};
    for (uint32_t i = 0; i < n_seqs_saved; ++i) {
        llama_seq_id saved_seq = -1;
        uint32_t     saved_strm = 0, n_pools = 0;
        uint8_t      is_clean = 1;
        int64_t      stale_pos = 0;
        io.read(&saved_seq,  sizeof(llama_seq_id));
        io.read(&saved_strm, sizeof(uint32_t));
        io.read(&is_clean,   sizeof(uint8_t));
        io.read(&stale_pos,  sizeof(int64_t));
        io.read(&n_pools,    sizeof(uint32_t));

        if (is_clean > 1) {
            throw std::runtime_error("QSA compact state: invalid is_clean flag");
        }
        if (is_clean ? stale_pos != 0 : (stale_pos < 0 || stale_pos >= (int64_t) POS_CLEAN)) {
            throw std::runtime_error("QSA compact state: invalid stale_pos value");
        }

        auto & sr = seq_recs[i];
        if (seq_id >= 0) {
            if (single_dst_strm < 0) {
                throw std::runtime_error("QSA compact state: pool records present for empty restored layout");
            }
            sr.target_seq  = seq_id;
            sr.target_strm = (uint32_t) single_dst_strm;
        } else {
            if (saved_seq < 0 || (uint32_t) saved_seq >= n_seq_max || saved_strm >= n_stream_kv) {
                throw std::runtime_error("QSA compact state: invalid sequence or stream id");
            }
            if (!unified && saved_strm != mem_idx->get_stream(saved_seq)) {
                throw std::runtime_error("QSA compact state: stream mismatch for non-unified sequence");
            }
            sr.target_seq  = saved_seq;
            sr.target_strm = saved_strm;
        }
        if (seen_seq[sr.target_seq]) {
            throw std::runtime_error("QSA compact state: duplicate sequence record");
        }
        seen_seq[sr.target_seq] = 1;

        if (sinfos_attn[sr.target_strm].empty()) {
            if (n_pools > 0) {
                throw std::runtime_error("QSA compact state: pools saved for empty destination stream");
            }
        } else {
            const auto & dst_cells = sinfos_attn[sr.target_strm].idxs[0];
            if ((uint64_t) n_pools * kpool > dst_cells.size()) {
                throw std::runtime_error("QSA compact state: pool count exceeds restored cells");
            }
        }

        sr.is_clean  = is_clean;
        sr.stale_pos = stale_pos;
        const auto & cells = mem_idx->get_cells(sr.target_strm);
        const auto & sp = cells.seq_pos_get(sr.target_seq);
        sr.cells.assign(sp.begin(), sp.end());
        if ((uint64_t) n_pools * kpool > sr.cells.size()) {
            throw std::runtime_error("QSA compact state: pool count exceeds restored sequence cells");
        }
        if (is_clean && n_pools != sr.cells.size() / kpool) {
            throw std::runtime_error("QSA compact state: clean record pool count omits sequence pools");
        }
        sr.pool_j0.resize(n_pools);
        sr.pool_u_idx.resize(n_pools);
        sr.pool_reps.resize(n_pools);
        sr.pool_idxs.resize((size_t) n_pools * kpool);
        sr.pool_end.resize(n_pools);

        const size_t n_dst_cells = sinfos_attn[sr.target_strm].empty() ? 0 : sinfos_attn[sr.target_strm].idxs[0].size();
        for (uint32_t p = 0; p < n_pools; ++p) {
            uint32_t u_idx = 0;
            io.read(&u_idx, sizeof(uint32_t));
            if (u_idx >= n_unique_slots) {
                throw std::runtime_error("QSA compact state: unique slot index out of bounds");
            }
            std::vector<uint32_t> member_ords(kpool);
            io.read(member_ords.data(), kpool * sizeof(uint32_t));
            for (uint32_t k = 0; k < kpool; ++k) {
                if (member_ords[k] >= n_dst_cells) {
                    throw std::runtime_error("QSA compact state: member ordinal out of bounds");
                }
            }
            const auto & dst_cells = sinfos_attn[sr.target_strm].idxs[0];
            const uint32_t c0 = dst_cells[member_ords[0]];
            const int64_t  j0 = kpool_rank(sr.cells, cells.pos_get(c0), c0);
            if (j0 != (int64_t) p * kpool || (size_t) j0 + kpool > sr.cells.size()) {
                throw std::runtime_error("QSA compact state: pool member rank mismatch or non-contiguous prefix");
            }
            for (uint32_t k = 0; k < kpool; ++k) {
                const uint32_t ck = dst_cells[member_ords[k]];
                if (sr.cells[(size_t) j0 + k].second != ck) {
                    throw std::runtime_error("QSA compact state: pool members are not contiguous in sequence order");
                }
                sr.pool_idxs[(size_t) p * kpool + k] = (int32_t) ck;
            }
            sr.pool_j0[p]    = (uint32_t) j0;
            sr.pool_u_idx[p] = u_idx;
            sr.pool_end[p]   = sr.cells[(size_t) j0 + kpool - 1].first;
            sr.pool_reps[p]  = (int32_t) ((size_t) sr.target_strm * kv_size + sr.cells[(size_t) j0 + kpool - 1].second);
            u_used[u_idx]    = 1;
        }
    }

    if (seq_id >= 0) {
        if (single_dst_strm >= 0 && n_seqs_saved == 0) {
            throw std::runtime_error("QSA compact state: missing sequence record for non-empty restored state");
        }
    } else {
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            const uint32_t strm = unified ? 0u : mem_idx->get_stream(s);
            if (!mem_idx->get_cells(strm).seq_pos_get(s).empty() && !seen_seq[s]) {
                throw std::runtime_error("QSA compact state: missing sequence record in whole-context restore");
            }
        }
    }

    for (uint32_t u = 0; u < n_unique_slots; ++u) {
        if (!u_used[u]) {
            throw std::runtime_error("QSA compact state: unreferenced compact slot in saved payload");
        }
    }

    uint32_t n_live_streams = 0;
    io.read(&n_live_streams, sizeof(uint32_t));
    if (n_live_streams == 0 || n_live_streams > LLAMA_MAX_SEQ || (seq_id < 0 && n_live_streams != n_stream_kv)) {
        throw std::runtime_error("QSA compact state: invalid live raw stream count");
    }

    struct live_raw_restore {
        uint32_t target_strm = 0;
        std::vector<uint32_t> dst_cells;
        std::vector<uint32_t> sorted_cells;
        std::vector<uint32_t> phys_rows;
    };
    std::vector<live_raw_restore> raw_restores(n_live_streams);
    bool saw_single_raw = false;
    for (uint32_t s = 0; s < n_live_streams; ++s) {
        uint32_t saved_strm = 0, n_raw = 0;
        io.read(&saved_strm, sizeof(uint32_t));
        io.read(&n_raw,      sizeof(uint32_t));
        if (seq_id < 0 && saved_strm != s) {
            throw std::runtime_error("QSA compact state: saved stream id mismatch in whole-context restore");
        }
        if (n_raw > idx_ring_rows) {
            throw std::runtime_error("QSA compact state: live raw ring rows exceed target ring window");
        }
        auto & rr = raw_restores[s];
        if (n_raw == 0) {
            continue;
        }
        if (seq_id >= 0) {
            if (single_dst_strm < 0 || saw_single_raw) {
                throw std::runtime_error("QSA compact state: unexpected raw stream layout for single sequence");
            }
            saw_single_raw = true;
            rr.target_strm = (uint32_t) single_dst_strm;
        } else {
            if (s >= n_stream_kv || sinfos_attn[s].empty()) {
                throw std::runtime_error("QSA compact state: raw rows present for empty restored stream");
            }
            rr.target_strm = s;
        }
        const auto & dst_cells = sinfos_attn[rr.target_strm].idxs[0];
        if (n_raw > dst_cells.size()) {
            throw std::runtime_error("QSA compact state: raw row count exceeds restored cells");
        }
        rr.dst_cells.resize(n_raw);
        rr.phys_rows.resize(n_raw);
        std::vector<uint8_t> seen_ring_slot(idx_ring_rows, 0);
        for (uint32_t j = 0; j < n_raw; ++j) {
            uint32_t ord = 0;
            io.read(&ord, sizeof(uint32_t));
            if (ord >= dst_cells.size()) {
                throw std::runtime_error("QSA compact state: live raw cell ordinal out of bounds");
            }
            const uint32_t c = dst_cells[ord];
            const uint32_t ring_slot = c % idx_ring_rows;
            if (seen_ring_slot[ring_slot]) {
                throw std::runtime_error("QSA compact state: aliasing live raw ring cell in payload");
            }
            seen_ring_slot[ring_slot] = 1;
            rr.dst_cells[j] = c;
            rr.phys_rows[j] = rr.target_strm * idx_ring_rows + ring_slot;
        }
        rr.sorted_cells = rr.dst_cells;
        std::sort(rr.sorted_cells.begin(), rr.sorted_cells.end());
    }

    // Verify every cell that must be pooled or re-pooled after restore has a live raw row in raw_restores.
    for (const auto & sr : seq_recs) {
        size_t unpooled_start = 0;
        if (sr.is_clean) {
            unpooled_start = sr.pool_j0.size() * kpool;
        } else {
            const llama_pos stale = (llama_pos) sr.stale_pos;
            if (!sr.cells.empty() && stale > sr.cells.begin()->first) {
                size_t keep = 0;
                while (keep < sr.pool_end.size() && sr.pool_end[keep] < stale) {
                    ++keep;
                }
                unpooled_start = keep * kpool;
            }
        }
        const live_raw_restore * stream_raw = nullptr;
        for (const auto & rr : raw_restores) {
            if (!rr.dst_cells.empty() && rr.target_strm == sr.target_strm) {
                stream_raw = &rr;
                break;
            }
        }
        for (size_t idx = unpooled_start; idx < sr.cells.size(); ++idx) {
            const uint32_t c = sr.cells[idx].second;
            if (!stream_raw || !std::binary_search(stream_raw->sorted_cells.begin(), stream_raw->sorted_cells.end(), c)) {
                throw std::runtime_error("QSA compact state: missing live raw key for unpooled tail or stale cell");
            }
        }
    }

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }
    auto & lay = *kpool_lay;
    const uint32_t tree_extra = get_mem_recr()->q4s_tree_enabled() ? GGML_TREE1SEQ_MAX_COLS : 0;
    lay.ensure_init((size_t) kv_size * n_stream_kv, compact_pool, compact_capacity, tree_extra);

    // Verify representative -> unique-slot consistency before mutating any layout or slot pool.
    {
        std::vector<int32_t> rep_u_check(lay.rep_count.size(), -1);
        for (const auto & sr : seq_recs) {
            for (size_t p = 0; p < sr.pool_reps.size(); ++p) {
                const int32_t rep = sr.pool_reps[p];
                const int32_t u   = (int32_t) sr.pool_u_idx[p];
                GGML_ASSERT(rep >= 0 && (size_t) rep < rep_u_check.size());
                if (rep_u_check[rep] >= 0 && rep_u_check[rep] != u) {
                    throw std::runtime_error("QSA compact state: conflicting compact slot for shared representative");
                }
                rep_u_check[rep] = u;
            }
        }
    }

    if (seq_id < 0) {
        for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
            idx_ring_drop_seq_layout(s);
        }
    } else if (single_dst_strm >= 0 || mem_idx->get_cells(unified ? 0u : mem_idx->get_stream(seq_id)).seq_pos_get(seq_id).empty()) {
        idx_ring_drop_seq_layout(seq_id);
    }

    if (n_unique_slots > lay.compact_n_slots - lay.compact_n_live) {
        throw std::runtime_error("QSA compact state: insufficient free compact pool slots");
    }

    std::vector<uint32_t> dst_slots;
    dst_slots.reserve(n_unique_slots);
    bool committed = false;
    struct slot_rollback_guard {
        kpool_layout & lay;
        std::vector<uint32_t> & dst_slots;
        bool & committed;
        ~slot_rollback_guard() {
            if (!committed) {
                for (auto it = dst_slots.rbegin(); it != dst_slots.rend(); ++it) {
                    lay.free_unused_raw_slot(*it);
                }
                lay.reset_slot_pool_if_empty();
            }
        }
    } guard { lay, dst_slots, committed };

    for (uint32_t u = 0; u < n_unique_slots; ++u) {
        dst_slots.push_back(lay.alloc_raw_slot());
    }

    if (n_unique_slots > 0) {
        for (uint32_t il : layer_ids) {
            ggml_tensor * t = pool_storage.at(il);
            GGML_ASSERT(t != nullptr && t->buffer != nullptr && ggml_backend_buffer_get_base(t->buffer) != nullptr);
            const size_t row_b = t->nb[1];
            GGML_ASSERT(row_b == ggml_row_size(t->type, t->ne[0]));
            qsa_coalesce_slot_runs(dst_slots, row_b, [&](size_t off, size_t bytes) {
                io.read_tensor(t, off, bytes);
            });
        }
    }

    for (uint32_t il : layer_ids) {
        ggml_tensor * k_tensor = mem_idx->get_k_storage(il);
        GGML_ASSERT(k_tensor != nullptr && k_tensor->buffer != nullptr && ggml_backend_buffer_get_base(k_tensor->buffer) != nullptr);
        const size_t raw_row_b = k_tensor->nb[1];
        GGML_ASSERT(raw_row_b == ggml_row_size(k_tensor->type, k_tensor->ne[0]));
        for (const auto & rr : raw_restores) {
            qsa_coalesce_slot_runs(rr.phys_rows, raw_row_b, [&](size_t off, size_t bytes) {
                io.read_tensor(k_tensor, off, bytes);
            });
        }
    }

    uint32_t end_magic = 0;
    io.read(&end_magic, sizeof(uint32_t));
    if (end_magic != LLAMA_QSA_COMPACT_END_MAGIC) {
        throw std::runtime_error("QSA compact state: corrupt or truncated trailer");
    }

    // All reads and validations passed; bind kpool_layout atomically (no-throw).
    for (auto & sr : seq_recs) {
        auto & sq = lay.seqs[sr.target_seq];
        sq = kpool_layout::seq();
        sq.strm      = sr.target_strm;
        sq.cells     = std::move(sr.cells);
        sq.pos_min   = sq.cells.empty() ? 0 : sq.cells.begin()->first;
        sq.pools     = std::move(sr.pool_j0);
        sq.pool_idxs = std::move(sr.pool_idxs);
        sq.pool_end  = std::move(sr.pool_end);
        sq.pool_cells.reserve(sq.pools.size());

        for (size_t p = 0; p < sq.pools.size(); ++p) {
            const int32_t  rep  = sr.pool_reps[p];
            const uint32_t slot = dst_slots[sr.pool_u_idx[p]];
            sq.pool_cells.push_back(rep);
            GGML_ASSERT(rep >= 0 && (size_t) rep < lay.rep_count.size());
            ++lay.rep_count[rep];
            if (lay.compact_slot_of_rep[rep] < 0) {
                lay.compact_slot_of_rep[rep] = (int32_t) slot;
            } else {
                GGML_ASSERT(lay.compact_slot_of_rep[rep] == (int32_t) slot);
            }
            ++lay.compact_slot_refs[slot];
        }
        sq.j_next = sq.pools.empty() ? 0 : (size_t) sq.pools.back() + kpool;
        mem_idx_stale[sr.target_seq] = sr.is_clean ? POS_CLEAN : (llama_pos) sr.stale_pos;
    }

    // Reconcile idx_ring_cell strictly with the actually restored live raw rows.
    for (uint32_t s = 0; s < n_stream_kv; ++s) {
        if (!sinfos_attn[s].empty()) {
            for (const uint32_t c : sinfos_attn[s].idxs[0]) {
                mem_idx->invalidate_idx_ring_cell(s, c);
            }
        }
    }
    for (const auto & rr : raw_restores) {
        for (const uint32_t c : rr.dst_cells) {
            mem_idx->mark_idx_ring_cell(rr.target_strm, c);
        }
    }

    lay.n_pool_real = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        lay.n_pool_real += (uint32_t) lay.seqs[s].pools.size();
    }
    ++kpool_reset_gen;
    committed = true;
}

// [GH171] A prompt checkpoint of a hybrid model is PARTIAL_ONLY: it holds the recurrent state at its end n, and the
// attention and indexer caches stay live in the slot and are cut back to n on restore. With the rolling raw-key ring
// (QWG-IDXRING) that cut needs the raw indexer keys of the cells after the last pooled block below n, and the ring
// overwrites them once the sequence runs more than the ring size past n: seq_rm then refused the cut and the server
// aborted (#171, a system-prompt checkpoint 40K tokens back). The checkpoint now carries the raw keys of its newest
// cells, and the restore writes them back into their ring rows, so the cut finds them.
//   u32 magic "QIRT", u32 version 1, u32 n_cells, u32 n_layers, per layer u64 row bytes,
//   per cell: i32 pos, u32 cell; per layer: the cells' raw rows (cell order); trailer u32 section bytes, u32 magic "QIRE"
// (the trailer lets llama_sj_kvarn_ckpt_sealed_end() find an SJ-KVaRN exact section in front of it).
// Written only with LLAMA_STATE_SEQ_FLAGS_IDX_TAIL (server prompt checkpoints; in-call checkpoints copy per layer and
// stay without it). LLAMA_IDX_RING_TAIL_CKPT=0 leaves the section out (a cut that needs it is refused as before).
static constexpr uint32_t LLAMA_IDX_RING_TAIL_MAGIC = 0x54524951u; // "QIRT" (end magic: llama-kv-cache.h)

bool llama_memory_hybrid_idx::idx_ring_tail_section(llama_state_seq_flags flags) const {
    static const bool on = [] { const char * e = getenv("LLAMA_IDX_RING_TAIL_CKPT"); return !(e && atoi(e) == 0); }();
    if (!on || !(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) || !(flags & LLAMA_STATE_SEQ_FLAGS_IDX_TAIL) || !has_idx_ring() || !mem_idx ||
            mem_idx->get_swa_type() != LLAMA_SWA_TYPE_NONE) {
        return false;
    }
    // an SJ-KVaRN attention cache reads an exact-checkpoint section whenever bytes follow the recurrent state, so the
    // tail may only follow that section (a plain SJ-KVaRN grid checkpoint keeps the old layout)
    const auto * attn = get_mem_attn();
    return !attn->is_sj_kvarn() || (flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT);
}

void llama_memory_hybrid_idx::state_write_idx_ring_tail(llama_io_write_i & io, llama_seq_id seq_id) const {
    const uint32_t strm  = mem_idx->get_stream(seq_id);
    const auto &   cells = mem_idx->get_cells(seq_id);
    const auto &   sp    = cells.seq_pos_get(seq_id);
    const auto     lids  = mem_idx->get_layer_ids();

    // the cells after the last whole pool below the end, with room for a pool that is not aligned to the cell order
    const uint32_t kpool = std::max<uint32_t>(get_kpool(), 1u);
    const size_t   want  = std::min<size_t>({ sp.size(), (size_t) 2*kpool + 64, (size_t) idx_ring_rows/2 });
    std::vector<std::pair<llama_pos, uint32_t>> tail;
    tail.reserve(want);
    for (auto it = sp.rbegin(); it != sp.rend() && tail.size() < want; ++it) {
        if (!mem_idx->has_idx_ring_cell(strm, it->second)) {
            break; // older cells are no longer held either
        }
        tail.push_back(*it);
    }
    std::reverse(tail.begin(), tail.end());

    const uint32_t hdr[4] = { LLAMA_IDX_RING_TAIL_MAGIC, 1u, (uint32_t) tail.size(), (uint32_t) lids.size() };
    io.write(hdr, sizeof(hdr));
    for (uint32_t il : lids) {
        const uint64_t row = mem_idx->get_k_storage(il)->nb[1];
        io.write(&row, sizeof(row));
    }
    for (const auto & pc : tail) {
        const int32_t  pos  = pc.first;
        const uint32_t cell = pc.second;
        io.write(&pos,  sizeof(pos));
        io.write(&cell, sizeof(cell));
    }
    for (uint32_t il : lids) {
        ggml_tensor * raw = mem_idx->get_k_storage(il);
        for (const auto & pc : tail) {
            io.write_tensor(raw, (size_t) strm*raw->nb[2] + (size_t) (pc.second % idx_ring_rows)*raw->nb[1], raw->nb[1]);
        }
    }
    size_t n_bytes = sizeof(hdr) + lids.size()*sizeof(uint64_t) + tail.size()*(sizeof(int32_t) + sizeof(uint32_t));
    for (uint32_t il : lids) {
        n_bytes += tail.size()*mem_idx->get_k_storage(il)->nb[1];
    }
    const uint32_t trl[2] = { (uint32_t) (n_bytes + 2*sizeof(uint32_t)), LLAMA_IDX_RING_TAIL_END_MAGIC };
    io.write(trl, sizeof(trl));
}

void llama_memory_hybrid_idx::state_read_idx_ring_tail(llama_io_read_i & io, llama_seq_id seq_id) {
    uint32_t hdr[4];
    io.read(hdr, sizeof(hdr));
    const auto lids = mem_idx->get_layer_ids();
    if (hdr[0] != LLAMA_IDX_RING_TAIL_MAGIC || hdr[1] != 1u) {
        throw std::runtime_error("indexer ring tail: unknown section format");
    }
    if (hdr[3] != lids.size() || hdr[2] > idx_ring_rows) {
        throw std::runtime_error("indexer ring tail: saved from a different indexer cache");
    }
    for (uint32_t il : lids) {
        uint64_t row;
        io.read(&row, sizeof(row));
        if (row != (uint64_t) mem_idx->get_k_storage(il)->nb[1]) {
            throw std::runtime_error("indexer ring tail: saved from a cache with a different row layout");
        }
    }
    const uint32_t strm  = mem_idx->get_stream(seq_id);
    const auto &   cells = mem_idx->get_cells(seq_id);
    std::vector<std::pair<llama_pos, uint32_t>> tail(hdr[2]);
    // the live cache must still hold these cells at these positions (the cut keeps them), and the stream must hold this
    // sequence alone (a ring slot of a shared stream can belong to another sequence's cell); otherwise the rows are
    // skipped and a cut that needs them is refused as before
    bool live = cells.get_used() == cells.seq_pos_get(seq_id).size();
    for (auto & pc : tail) {
        int32_t pos; uint32_t cell;
        io.read(&pos,  sizeof(pos));
        io.read(&cell, sizeof(cell));
        pc = { pos, cell };
        live = live && cell < cells.size() && !cells.is_empty(cell) && cells.pos_get(cell) == pos && cells.seq_has(cell, seq_id);
    }
    // a slot may only be taken back from a cell the cut removes: one of this sequence alone, after the checkpoint's end
    const uint32_t last = tail.empty() ? 0u : tail.back().second;
    for (const auto & pc : tail) {
        const uint32_t owner = live ? mem_idx->idx_ring_slot_cell(strm, pc.second) : UINT32_MAX;
        live = live && (owner == UINT32_MAX || owner == pc.second ||
                (owner > last && owner < cells.size() && !cells.is_empty(owner) && cells.seq_has(owner, seq_id) && cells.seq_count(owner) == 1));
    }
    // all rows are read before any is written: a corrupt section leaves the ring as it was
    std::vector<std::vector<uint8_t>> rows(lids.size());
    for (size_t l = 0; l < lids.size(); ++l) {
        rows[l].resize(tail.size()*mem_idx->get_k_storage(lids[l])->nb[1]);
        io.read(rows[l].data(), rows[l].size());
    }
    uint32_t trl[2];
    io.read(trl, sizeof(trl));
    if (trl[1] != LLAMA_IDX_RING_TAIL_END_MAGIC) {
        throw std::runtime_error("indexer ring tail: corrupt section trailer");
    }
    if (!live) {
        return;
    }
    for (size_t l = 0; l < lids.size(); ++l) {
        ggml_tensor * raw = mem_idx->get_k_storage(lids[l]);
        const size_t row = raw->nb[1];
        for (size_t i = 0; i < tail.size(); ++i) {
            ggml_backend_tensor_set(raw, rows[l].data() + i*row, (size_t) strm*raw->nb[2] + (size_t) (tail[i].second % idx_ring_rows)*row, row);
        }
    }
    for (const auto & pc : tail) {
        mem_idx->mark_idx_ring_cell(strm, pc.second);
    }
}
