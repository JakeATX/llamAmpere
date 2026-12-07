#include "llama-memory-hybrid-idx.h"

#include "ggml-tree1seq.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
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
         ggml_backend_dev_t   dev_override) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, gdn_replay_req, offload, unified,
        filter_attn, filter_recr,
        0, nullptr, 0, sj_kvarn, dev_override),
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
        return value && std::atoi(value) != 0 && incremental && filter_idx && n_swa == 0 &&
                model.arch == LLM_ARCH_QWEN4EXP && (!filter_idx(model.hparams.n_layer()) || mtp_compact) &&
                model.hparams.indexer_kpool_by_order && model.hparams.indexer_kpool > 1 &&
                model.hparams.indexer_kpool_row == 2 &&
                (sj_kvarn.enabled() || rotating || type_k == GGML_TYPE_F16);
    }()),
    host_raw([&] {
        const char * value = std::getenv("LLAMA_QSA_RAW_HOST");
        return compact_pool && (!value || std::atoi(value) != 0);
    }()),
    pool_q8([&] {
        const char * value = std::getenv("LLAMA_QSA_POOL_Q8");
        return compact_pool && model.hparams.indexer_head_size % ggml_blck_size(GGML_TYPE_Q8_0) == 0 && value && std::atoi(value) != 0;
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
        const ggml_type type_k_idx = sj_kvarn.enabled() || rotating_k ? GGML_TYPE_F16 : type_k;
        const ggml_type type_v_idx = sj_kvarn.enabled() || rotating_k ? GGML_TYPE_F16 : type_v; // no V rows are cached
        const bool      unified_idx = unified && !sj_kvarn.enabled();

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells, type = %s\n", __func__, kv_size, ggml_type_name(type_k_idx));

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k_idx, type_v_idx, v_trans, offload, unified_idx,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_", 0, nullptr, 0, llama_sj_kvarn_config(), host_raw,
            /*is_indexer=*/ false, dev_override);
    }()) {
    if (mem_idx) {
        mem_idx->set_pad_peer(get_mem_attn()); // cell j is the same token in both caches, so n_kv must match
    }
    if (compact_pool) {
        pool_storage.resize(model.hparams.n_layer_all, nullptr);
        for (uint32_t il : mem_idx->get_layer_ids()) {
            auto * raw = mem_idx->get_k_storage(il);
            GGML_ASSERT(raw->type == GGML_TYPE_F16 && raw->ne[2] >= 1 &&
                        (raw->ne[2] == 1 || raw->nb[2] == raw->nb[1]*(size_t) raw->ne[1]));
            const uint64_t n_cells    = (uint64_t) raw->ne[1] * raw->ne[2];
            const uint64_t n_pool_max = uint64_t(raw->ne[1] / get_kpool()) * n_seq_max;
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
            LLAMA_LOG_INFO("%s: layer %u compact indexer pool (%s): %lld rows, %.3f MiB (raw rows retained on %s)\n",
                    __func__, il, ggml_type_name(pooled_type), (long long) pooled->ne[1],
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

                ubatch = balloc.split_equal(n_ubatch, !unified, n_keep_tail, rsplit.fn(),
                        rsplit.strict_fn(), rsplit.n_mixed_min(), rsplit.set_fn());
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
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    // the attention cache can refuse too (SJ-KVaRN: a range inside the sealed records), so the indexer follows it
    if (!get_mem_attn()->seq_rm(seq_id, p0, p1)) {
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

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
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
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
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
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        // fork: an SJ-KVaRN attention cache is skipped under PARTIAL_ONLY (its checkpoint is the [#240] SJ_EXACT
        // section below), as llama_memory_hybrid::state_write skips it - must stay in step with that gate
        if (!((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && get_mem_attn()->is_sj_kvarn())) {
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
                mem_idx_stale_set(seq_id, 0);
            }
        }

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

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

// fork (Q4ARCH-G4): keep attention and indexer sink counts identical so apply_ubatch and state save/restore stay in lockstep;
// enable dryrun_keep when mirrored by a windowed indexer cache so prepare() cannot drop cells on mem_attn while mem_idx keeps them.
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
};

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

    if (incremental && lay.rep_count.empty()) {
        lay.rep_count.resize((size_t) mem_idx->get_size()*n_stream_kv, 0);
        if (compact_pool) {
            const uint32_t tree_extra = get_mem_recr()->q4s_tree_enabled() ? GGML_TREE1SEQ_MAX_COLS : 0;
            GGML_ASSERT(compact_capacity >= tree_extra + 2);
            lay.compact_dead_slot = compact_capacity - 1;
            lay.compact_n_slots   = compact_capacity - 1 - tree_extra;
            lay.compact_tree_base = lay.compact_n_slots;
            lay.compact_tree_cap  = tree_extra;
            lay.compact_next_slot = 0;
            lay.compact_n_live    = 0;
            lay.compact_slot_of_rep.assign((size_t) mem_idx->get_size()*n_stream_kv, -1);
            lay.compact_free_slots.clear();
            lay.compact_slot_live.assign(compact_capacity, 0);
        }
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
                const int32_t rep = sq.pool_cells[i - 1];
                auto & refs = lay.rep_count[rep];
                GGML_ASSERT(refs > 0);
                if (--refs == 0 && !lay.compact_slot_of_rep.empty()) {
                    const int32_t slot = lay.compact_slot_of_rep[rep];
                    GGML_ASSERT(slot >= 0 && (uint32_t) slot < lay.compact_n_slots && lay.compact_slot_live[slot] != 0);
                    lay.compact_free_slots.push_back((uint32_t) slot);
                    lay.compact_slot_live[slot] = 0;
                    lay.compact_slot_of_rep[rep] = -1;
                    GGML_ASSERT(lay.compact_n_live > 0);
                    --lay.compact_n_live;
                }
            }
            sq.pool_cells.resize(count);
            sq.pool_idxs.resize(count*kpool);
            sq.pool_end.resize(count);
        }
        sq.pools.resize(count);
    };

    lay.n_pool_real = 0;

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

        const uint32_t strm = unified ? 0 : mem_idx->get_stream(s);
        const bool same_origin = !sq.cells.empty() && !sp_empty &&
                sq.pos_min == sp.begin()->first && sq.strm == strm;

        bool suffix_rebuilt = false;
        if (incremental && same_origin && mem_idx_stale[s] != POS_CLEAN && mem_idx_stale[s] > sq.pos_min) {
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

        if (mem_idx_stale[s] == POS_CLEAN && !sq.cells.empty() && !sp_empty &&
                sq.pos_min == sp.begin()->first) {
            if (!filter_tree || sq.cells.back().first < tv->pos0) {
                for (auto it = sp.upper_bound(sq.cells.back()); it != sp_end; ++it) {
                    sq.cells.push_back(*it);
                }
            }
        }

        // the appended tail accounts for every cell only if nothing before it was dropped, but an edit can
        // regroup a sequence without changing its cell count, so a stale sequence must rebuild regardless
        if (sq.cells.size() != sp_size || (!suffix_rebuilt && mem_idx_stale[s] != POS_CLEAN) ||
                (incremental && !same_origin)) {
            if (!sq.cells.empty() || !sp.empty()) {
                ++kpool_reset_gen;
            }
            sq.cells.assign(sp.begin(), sp_end);
            truncate(s, sq, 0, false);
            sq.j_next  = 0;
            sq.pos_min = sp_empty ? 0 : sp.begin()->first;
        }

        const bool by_order   = get_kpool_by_order();
        const bool align_zero = is_kpool_windowed();
        kpool_scan(sq, kpool, by_order, align_zero);

        if (incremental) {
            for (size_t i = sq.pool_cells.size(); i < sq.pools.size(); ++i) {
                const uint32_t start = sq.pools[i];
                const int32_t rep = (int32_t) ((size_t) sq.strm*mem_idx->get_size() + sq.cells[start + kpool - 1].second);
                sq.pool_cells.push_back(rep);
                ++lay.rep_count[rep];
                if (!lay.compact_slot_of_rep.empty() && lay.compact_slot_of_rep[rep] < 0) {
                    uint32_t slot;
                    if (!lay.compact_free_slots.empty()) {
                        slot = lay.compact_free_slots.back();
                        lay.compact_free_slots.pop_back();
                    } else {
                        GGML_ASSERT(lay.compact_next_slot < lay.compact_n_slots);
                        slot = lay.compact_next_slot++;
                    }
                    lay.compact_slot_of_rep[rep] = (int32_t) slot;
                    lay.compact_slot_live[slot]  = 1;
                    ++lay.compact_n_live;
                }
                sq.pool_end.push_back(sq.cells[start + kpool - 1].first);
                for (uint32_t k = 0; k < kpool; ++k) {
                    sq.pool_idxs.push_back((int32_t) sq.cells[start + k].second);
                }
            }
        }

        lay.n_pool_real += (uint32_t) sq.pools.size();

        if (incremental && kpool_validate()) {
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

    if (incremental && !lay.compact_slot_of_rep.empty() && lay.n_pool_real == 0) {
        lay.compact_next_slot = 0;
        lay.compact_free_slots.clear();
        std::fill(lay.compact_slot_live.begin(), lay.compact_slot_live.end(), 0);
        lay.compact_n_live = 0;
    }

    if (incremental && kpool_validate()) {
        std::vector<uint32_t> reference(lay.rep_count.size(), 0);
        for (const auto & sq : lay.seqs) {
            for (uint32_t j : sq.pools) {
                ++reference[(size_t) sq.strm*mem_idx->get_size() + sq.cells[j + kpool - 1].second];
            }
        }
        GGML_ASSERT(reference == lay.rep_count && "incremental pool representative counts differ");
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
        auto * mask = ggml_new_tensor_2d(reference_ctx.get(), GGML_TYPE_I32, 2, ubatch->n_tokens);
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
                nidx[(size_t) i_new*kpool + k] = (int32_t) ((int64_t) sq.strm*kv_size + sq.pool_idxs[(size_t) pi*kpool + k]);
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
                nidx[(size_t) i_new*kpool + k] = (int32_t) pad_cell;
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
    // an I32 pool_mask is a range mask: [lo, hi) of the visible pools per token
    GGML_ASSERT(pool_mask->ne[0] == (pool_mask->type == GGML_TYPE_I32 ? 2 : (int64_t) n_pool) && pool_mask->ne[1] == (int64_t) n_tokens);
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
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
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
    if (st.tree.active) {
        dummy_cell = gcell(lay.seqs[st.tree.seq], st.tree.col0_cell);
    } else {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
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
            nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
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
                nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq_tree, tp.members[k]);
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
                    nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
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
                // fork (Q4ARCH-G4): range mask [lo, hi) cannot encode disjoint sinks + SWA window
                GGML_ASSERT(n_swa == 0 || swa_type == LLAMA_SWA_TYPE_NONE);
                // the range mask: the visible pools are [p0, p0 + nv)
                data[(size_t) 2*i + 0] = (int32_t) p0;
                data[(size_t) 2*i + 1] = (int32_t) (p0 + nv);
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
    const uint32_t n_stream_kv = mem->get_mem_idx()->get_n_stream();
    const int32_t  sentinel    = (int32_t) n_kv;

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm * kv_size + cell;
    };

    std::array<uint8_t, LLAMA_MAX_SEQ> seq_in_ub = {};
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    int64_t dummy_cell = 0;
    {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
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
            nidx[(size_t) i_new * kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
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
                    nidx[(size_t) i * kpool + k] = (int32_t) pad_cell;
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
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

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
