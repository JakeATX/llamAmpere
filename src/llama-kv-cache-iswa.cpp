#include "llama-kv-cache-iswa.h"

#include "llama-io.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>

//
// llama_kv_cache_iswa
//

// INKKV v2: most tokens a sequence may bring to a ubatch shared with other sequences (LLAMA_INKKV_MIX_MAX, default 32)
uint32_t llama_kv_cache_iswa::inkkv_mix_max() {
    static const uint32_t v = [] {
        const char * e = getenv("LLAMA_INKKV_MIX_MAX");
        return e && *e ? (uint32_t) std::max(1, atoi(e)) : 32u;
    }();
    return v;
}

// INKKV 0.7.4 (LLAMA_INKKV_DECODE_SOLO, default 1): a sequence deeper than LLAMA_INKKV_SOLO_MIN gets ubatches of its own,
// decode included. A ubatch of several sequences cannot take the far/near split (inkkv_split_want) and falls back to the dense
// per-head bias path over the whole n_kv: 2 users x 100K decoded 51 tok/s total vs 79 with one sequence per ubatch
// (Taichi 3090 Ti, NQ + DSpark d4, 4/4). 0 = the INKKV v2 rule below (decode-sized sequences share a ubatch).
// With the multi-sequence split (LLAMA_INKKV_MULTI_SPLIT, default on) several deep sequences take the split together,
// so the default is then off (shared decode ubatches); LLAMA_INKKV_DECODE_SOLO=1 forces it on.
static bool llama_inkkv_decode_solo() {
    static const bool on = [] {
        const char * e = getenv("LLAMA_INKKV_DECODE_SOLO");
        if (!(e && *e)) {
            return !llama_inkkv_multi_split_on();
        }
        return atoi(e) != 0;
    }();
    return on;
}

// depth (a sequence's last position) from which its decode tokens get ubatches of their own: below it the dense bias is
// cheap and one shared ubatch (one weight read) wins (4 users x 16K: 143 tok/s shared vs 101 solo; 2 users x 100K: 51 vs 79)
static llama_pos llama_inkkv_solo_min() {
    static const llama_pos v = [] {
        const char * e = getenv("LLAMA_INKKV_SOLO_MIN");
        return e && *e ? (llama_pos) std::max(0, atoi(e)) : (llama_pos) 32768;
    }();
    return v;
}

// INKKV v2 (several sequences): a sequence with more than inkkv_mix_max() tokens in this batch (a prompt) gets
// ubatches of its own, which take the far/near split; only decode-sized sequences share a ubatch (the dense per-head
// bias path, whose mask grows with n_kv x ubatch). nullptr when the split is off. seq_n: per-seq token counts, owned
// by the caller for as long as the returned filter is used
llama_batch_allocr::seq_compat_fn llama_kv_cache_iswa::inkkv_mix_compat(const llama_batch_allocr & balloc, std::vector<uint32_t> & seq_n) const {
    if (!near_copy || !kv_base->is_sj_kvarn() || kv_base->get_n_stream() <= 1) {
        return nullptr;
    }
    seq_n.clear();
    const llama_batch & b = balloc.get_batch();
    for (int32_t i = 0; i < b.n_tokens; ++i) {
        for (int32_t k = 0; k < b.n_seq_id[i]; ++k) {
            const llama_seq_id s = b.seq_id[i][k];
            if (s >= 0) {
                if ((size_t) s >= seq_n.size()) {
                    seq_n.resize(s + 1, 0);
                }
                seq_n[s]++;
            }
        }
    }
    const uint32_t mx = inkkv_mix_max();
    if (llama_inkkv_decode_solo()) {
        const llama_pos dmin = llama_inkkv_solo_min();
        const llama_kv_cache * base = kv_base.get();
        return [&seq_n, mx, dmin, base](llama_seq_id a, llama_seq_id b) {
            auto n = [&](llama_seq_id s) { return s >= 0 && (size_t) s < seq_n.size() ? seq_n[s] : 0u; };
            return a == b || (n(a) <= mx && n(b) <= mx && base->seq_pos_max(a) < dmin && base->seq_pos_max(b) < dmin);
        };
    }
    return [&seq_n, mx](llama_seq_id a, llama_seq_id b) {
        auto n = [&](llama_seq_id s) { return s >= 0 && (size_t) s < seq_n.size() ? seq_n[s] : 0u; };
        return n(a) <= mx && n(b) <= mx;
    };
}

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
                     size_t kv_stream_stage_bytes,
                     void * kv_stream_phase_arena,
                     size_t kv_stream_maximum_pool_bytes,
       llama_sj_kvarn_config sj_kvarn) :
    llama_kv_cache_iswa(model, no_alloc, model.hparams, type_k, type_v, v_trans, offload, swa_full, unified,
            kv_size, n_seq_max, n_ubatch, mem_other, filter, reuse, share,
            kv_stream_stage_bytes, kv_stream_phase_arena, kv_stream_maximum_pool_bytes, sj_kvarn) {
}

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
                     size_t kv_stream_stage_bytes,
                     void * kv_stream_phase_arena,
                     size_t kv_stream_maximum_pool_bytes,
       llama_sj_kvarn_config sj_kvarn) : unified(unified) {
    if (mem_other) {
        // fork: a cache that reads another context's cells (Gemma 4 assistant drafter). SJMTP: over an SJ-KVaRN main
        // cache the drafter's halves are plain caches whose shared layers are read through the SJ-KVaRN attention path
        // (sink + ring rows, sealed records, the main cache's descriptor); LLAMA_SJMTP=0 refuses as before.
        // An SJ-KVaRN drafter cache over a plain main cache is refused (shared-cell assert in llama_kv_cache).
        const auto * o = dynamic_cast<const llama_kv_cache_iswa *>(mem_other);
        const bool other_sj = o && (o->get_base()->is_sj_kvarn() || o->get_swa()->is_sj_kvarn());
        static const bool sjmtp = [] { const char * e = getenv("LLAMA_SJMTP"); return e == nullptr || atoi(e) != 0; }();
        if (other_sj && sjmtp) {
            if (n_seq_max != 1 || o->get_base()->get_n_stream() != 1 || o->get_swa()->get_n_stream() != 1) {
                throw std::runtime_error("SJ-KVaRN: a drafter that shares the main model's KV cache (Gemma 4 assistant/MTP) "
                        "supports one sequence only (-np 1), or use a plain KV cache (e.g. -ctk q8_0 -ctv q8_0)");
            }
            LLAMA_LOG_INFO("%s: SJMTP: the drafter reads the main model's SJ-KVaRN cache (LLAMA_SJMTP=0 refuses)\n", __func__);
            sj_kvarn = llama_sj_kvarn_config{};
        } else if (other_sj || sj_kvarn.enabled()) {
            throw std::runtime_error("SJ-KVaRN: a drafter that shares the main model's KV cache (Gemma 4 assistant/MTP) "
                    "does not support SJ-KVaRN here; run without the drafter, or use a plain KV cache (e.g. -ctk q8_0 -ctv q8_0)");
        }
    }

    // INKKV v2: with SJ-KVaRN the SWA cache also holds an F16 window copy of the full-attention layers (the near part of
    // the far/near relative-bias split, llm_graph_context::build_attn_rel); set below, read by filter_swa
    bool swa_near_copy = false;

    // chain filters
    const layer_filter_cb filter_base = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return !model.hparams.is_swa(il);
    };

    const layer_filter_cb filter_swa  = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return  model.hparams.is_swa(il) || swa_near_copy;
    };

    const uint32_t size_base = kv_size;

    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    uint32_t size_swa = GGML_PAD(std::min(size_base, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        size_swa = size_base;
    }

    LLAMA_LOG_INFO("%s: creating non-SWA KV cache, size = %u cells\n", __func__, size_base);

    llama_memory_t mem_other_base = nullptr;
    if (mem_other) {
        mem_other_base = static_cast<llama_kv_cache_iswa *>(mem_other)->get_base();
    }

    llama_memory_t mem_other_swa = nullptr;
    if (mem_other) {
        mem_other_swa = static_cast<llama_kv_cache_iswa *>(mem_other)->get_swa();
    }

    // Block KV streaming: the base cache scales with context length and is
    // the one worth streaming; the SWA cache is window-bounded (small by
    // construction) and stays always-resident, UNLESS swa_full makes it
    // full-context-length too (size_swa == size_base), in which case it
    // needs streaming just as much as the base cache does. Concurrently
    // streaming both requires the phase arena to support more than one
    // lease at once, which it doesn't yet (see get_kv_stream_targets() and
    // the multi-cache streaming plan) - forwarding the same
    // kv_stream_phase_arena to both here is safe today only because no
    // caller reaches the swa_full branch with streaming enabled yet.
    // fork (INKKV): SJ-KVaRN on the full-attention half. Its kernels take 256-wide heads; a 128-wide head cache with an
    // even KV head count is stored as half as many 256-wide heads (two neighbouring KV heads per row, the same bytes
    // per token), and the graph packs Q into the matching half of the 256 lanes (llm_graph_context::build_attn_rel).
    // The SWA half (window-sized) keeps a plain cache: F16 unless LLAMA_INKKV_SWA_TYPE names another type (see below).
    const llama_hparams * hparams_base = &hparams;
    ggml_type type_k_swa = type_k;
    ggml_type type_v_swa = type_v;
    // SJ-KVaRN on both halves: models other than Inkling and the Inkling DSpark drafter (INKKV above) seal the
    // full-attention half and keep bounded, unsealed SJ staging slots on the SWA half (256- or 512-channel heads).
    const bool sj_both = sj_kvarn.enabled() && model.arch != LLM_ARCH_INKLING2 && model.arch != LLM_ARCH_INKLING2_LOOP &&
            model.arch != LLM_ARCH_DFLASH;
    if (sj_kvarn.enabled() && !sj_both) {
        bool pack = false;
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if ((!filter || filter(il)) && !hparams.is_swa(il) && hparams.n_embd_head_k(il) == 128 && hparams.n_embd_head_v(il) == 128 &&
                    hparams.n_head_kv(il) % 2 == 0) {
                pack = true;
            }
        }
        if (sj_kvarn.bits_k != 4 || sj_kvarn.bits_v != 4 || sj_kvarn.body_type == GGML_TYPE_I16 ||
                sj_kvarn.body_type == GGML_TYPE_TURBO4_0 || sj_kvarn.edge_layers != 0 || !sj_kvarn.transform.empty()) {
            throw std::runtime_error("SJ-KVaRN on an iSWA model (Inkling): only 4/4 with the scalar sjkvarn4 body is supported "
                                     "(no trellis / turbo4 bodies, edge tiers or WUSH transforms)");
        }
        if (pack) {
            hparams_base_sj = std::make_unique<llama_hparams>(hparams);
            hparams_base_sj->n_embd_head_k_full = 256;
            hparams_base_sj->n_embd_head_v_full = 256;
            for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
                if ((!filter || filter(il)) && !hparams.is_swa(il)) {
                    GGML_ASSERT(hparams.n_embd_head_k(il) == 128 && hparams.n_head_kv(il) % 2 == 0 && "INKKV: mixed head sizes");
                    hparams_base_sj->n_head_kv_arr[il] = hparams.n_head_kv(il)/2;
                }
            }
            hparams_base = hparams_base_sj.get();
            LLAMA_LOG_INFO("%s: SJ-KVaRN full-attention cache: 128-wide heads packed in pairs as 256-wide heads\n", __func__);
            const char * e = getenv("LLAMA_INKKV_SPLIT");
            swa_near_copy = !(e && *e && atoi(e) == 0) && hparams.n_swa > 0 && hparams.n_relative_extent == hparams.n_swa && hparams.swa_type == LLAMA_SWA_TYPE_STANDARD &&
                    !swa_full; // never a full-context F16 copy; one window copy per sequence stream
            near_copy = swa_near_copy;
            if (swa_near_copy) {
                LLAMA_LOG_INFO("%s: INKKV far/near split: the SWA cache keeps a window copy of the full-attention layers "
                        "(LLAMA_INKKV_SPLIT=0 = off)\n", __func__);
            }
        }
        type_k_swa = GGML_TYPE_F16;
        type_v_swa = GGML_TYPE_F16;
        if (const char * e = getenv("LLAMA_INKKV_SWA_TYPE"); e && *e) {
            // f16 and q8_0 keep the fused rel-bias decode kernel (inkattn); the others run the generic flash attention
            const std::string t = e;
            bool found = false;
            for (ggml_type c : {GGML_TYPE_F16, GGML_TYPE_Q8_0, GGML_TYPE_TQ6_0, GGML_TYPE_TQ5_0, GGML_TYPE_Q4_0, GGML_TYPE_TURBO4_0}) {
                if (t == ggml_type_name(c)) {
                    type_k_swa = type_v_swa = c;
                    found = true;
                }
            }
            if (!found) {
                throw std::runtime_error("LLAMA_INKKV_SWA_TYPE: expected f16, q8_0, tq6_0, tq5_0, q4_0 or turbo4");
            }
        }
        LLAMA_LOG_INFO("%s: SJ-KVaRN on the non-SWA layers only; SWA cache K/V type %s\n", __func__, ggml_type_name(type_k_swa));
    }

    kv_base = std::make_unique<llama_kv_cache>(
            model, no_alloc, *hparams_base, type_k, type_v,
            v_trans, offload, unified, size_base, n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, mem_other_base, filter_base, reuse, share,
            "", kv_stream_stage_bytes, kv_stream_phase_arena, kv_stream_maximum_pool_bytes, sj_kvarn);

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    const bool swa_is_full_length = size_swa == size_base;
    // SJ-KVaRN on both halves (not INKKV): SWA has no permanent sink; its slots hold only the visible window and
    // ubatch headroom. INKKV keeps a plain SWA cache.
    llama_sj_kvarn_config sj_swa;
    if (sj_both) {
        sj_swa = sj_kvarn;
        sj_swa.sink_type = GGML_TYPE_COUNT;
    }
    kv_swa = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k_swa, type_v_swa,
            v_trans, offload, unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, mem_other_swa, filter_swa, reuse, share,
            "", swa_is_full_length ? kv_stream_stage_bytes : 0,
            swa_is_full_length ? kv_stream_phase_arena : nullptr,
            swa_is_full_length ? kv_stream_maximum_pool_bytes : 0, sj_swa);
    if (sj_both) {
        kv_base->set_sj_kvarn_empty_restore_clear(true);
    }
}

void llama_kv_cache_iswa::clear(bool data) {
    kv_base->clear(data);
    kv_swa ->clear(data);
}

bool llama_kv_cache_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Check the retained window before changing either half of an SJ cache (SJ-KVaRN on both halves).
    if (kv_base->is_sj_kvarn() && kv_swa->is_sj_kvarn()) {
        return kv_swa->sj_kvarn_swa_can_rm(seq_id, p0, p1) &&
               kv_base->seq_rm(seq_id, p0, p1) && kv_swa->seq_rm(seq_id, p0, p1);
    }
    bool res = true;

    if (kv_base->is_sj_kvarn()) {
        // INKKV: an SJ-KVaRN cache refuses holes and cuts inside sealed records; leave the SWA cache untouched then
        if (!kv_base->seq_rm(seq_id, p0, p1)) {
            return false;
        }
        return kv_swa->seq_rm(seq_id, p0, p1);
    }

    res = res & kv_base->seq_rm(seq_id, p0, p1);
    res = res & kv_swa ->seq_rm(seq_id, p0, p1);

    return res;
}

void llama_kv_cache_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_base->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_kv_cache_iswa::seq_keep(llama_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_swa ->seq_keep(seq_id);
}

void llama_kv_cache_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_swa ->seq_add(seq_id, p0, p1, shift);
}

void llama_kv_cache_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_swa ->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_kv_cache_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // the base cache is a superset of the SWA cache, so we can just check the SWA cache
    return kv_swa->seq_pos_min(seq_id);
}

llama_pos llama_kv_cache_iswa::seq_pos_max(llama_seq_id seq_id) const {
    return kv_swa->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_base->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

bool llama_kv_cache_iswa::has_kv_stream_targets() const {
    return kv_base->has_kv_stream_targets() || kv_swa->has_kv_stream_targets();
}

std::vector<llama_kv_stream_target> llama_kv_cache_iswa::get_kv_stream_targets() const {
    std::vector<llama_kv_stream_target> targets = kv_base->get_kv_stream_targets();
    for (auto & target : kv_swa->get_kv_stream_targets()) {
        targets.push_back(target);
    }
    return targets;
}

llama_memory_context_ptr llama_kv_cache_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // first try simple split
    do {
        if (!unified) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_base.size() == sinfos_swa.size());

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches));
    } while (false);

    // INKKV v2 (several sequences): prompts get ubatches of their own (inkkv_mix_compat)
    std::vector<uint32_t> seq_n;
    const llama_batch_allocr::seq_compat_fn compat = embd_all ? nullptr : inkkv_mix_compat(balloc, seq_n);

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, !unified, 0, compat);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_base.size() == sinfos_swa.size());

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches));
    } while (false);

    // TODO: if we fail again, we should attempt different splitting strategies
    //       but to do that properly, we first have to refactor the batches to be more flexible

    return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_full() {
    return std::make_unique<llama_kv_cache_iswa_context>(this);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_full_single_seq() {
    return std::make_unique<llama_kv_cache_iswa_context>(this, true);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_iswa_context>(this, lctx, optimize);
}

bool llama_kv_cache_iswa::get_can_shift() const {
    return kv_base->get_can_shift() &&
           kv_swa->get_can_shift() &&
           kv_base->get_size() == kv_swa->get_size();
}

void llama_kv_cache_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if ((flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT) && kv_base->is_sj_kvarn() && kv_swa->is_sj_kvarn()) {
        // fork: exact checkpoints need both caches, with the seal trailer last for the server (SJ-KVaRN on both
        // halves; INKKV keeps the order below).
        kv_swa->state_write(io, seq_id, flags);
        kv_base->state_write(io, seq_id, flags);
        return;
    }
    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && kv_base->is_sj_kvarn() && kv_swa->is_sj_kvarn()) {
        // fork: a partial (non-exact) checkpoint holds only the SWA half; state_read restores the full-attention
        // half only when a suffix follows (as on fn/sj512). INKKV and plain caches keep cand's order below.
        kv_swa->state_write(io, seq_id, flags);
        return;
    }

    kv_base->state_write(io, seq_id, flags);
    kv_swa ->state_write(io, seq_id, flags);
}

void llama_kv_cache_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if ((flags & (LLAMA_STATE_SEQ_FLAGS_SJ_EXACT | LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) && kv_base->is_sj_kvarn() && kv_swa->is_sj_kvarn()) {
        kv_swa->state_read(io, seq_id, flags);
        // fork: server restores omit SJ_EXACT; older partial states have no suffix.
        if ((flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT) || io.n_left() > 0) {
            kv_base->state_read(io, seq_id, flags | LLAMA_STATE_SEQ_FLAGS_SJ_EXACT);
        }
        return;
    }

    kv_base->state_read(io, seq_id, flags);
    kv_swa ->state_read(io, seq_id, flags);
}

llama_kv_cache * llama_kv_cache_iswa::get_base() const {
    return kv_base.get();
}

llama_kv_cache * llama_kv_cache_iswa::get_swa() const {
    return kv_swa.get();
}

//
// llama_kv_cache_iswa_context
//

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv, bool single_seq) :
    ctx_base(single_seq ? kv->get_base()->init_full_single_seq() : kv->get_base()->init_full()),
    ctx_swa (single_seq ? kv->get_swa ()->init_full_single_seq() : kv->get_swa ()->init_full()),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        llama_context * lctx,
        bool optimize) :
    ctx_base(kv->get_base()->init_update(lctx, optimize)),
    ctx_swa (kv->get_swa ()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        slot_info_vec_t sinfos_base,
        slot_info_vec_t sinfos_swa,
        std::vector<llama_ubatch> ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_base(new llama_kv_cache_context(kv->get_base(), std::move(sinfos_base), this->ubatches)),
    ctx_swa (new llama_kv_cache_context(kv->get_swa (), std::move(sinfos_swa),  this->ubatches)),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context:: ~llama_kv_cache_iswa_context() = default;

bool llama_kv_cache_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_base->next();
    ctx_swa ->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_base->apply();
    res = res & ctx_swa ->apply();

    return res;
}

llama_memory_status llama_kv_cache_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

bool llama_kv_cache_iswa_context::has_kv_stream_targets() const {
    return ctx_base->has_kv_stream_targets() || ctx_swa->has_kv_stream_targets();
}

std::vector<llama_kv_stream_active_target> llama_kv_cache_iswa_context::get_kv_stream_active_targets() const {
    if (status != LLAMA_MEMORY_STATUS_SUCCESS) {
        return {};
    }
    std::vector<llama_kv_stream_active_target> targets = ctx_base->get_kv_stream_active_targets();
    for (auto & target : ctx_swa->get_kv_stream_active_targets()) {
        targets.push_back(target);
    }
    return targets;
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_base() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_base.get());
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_swa()  const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa.get());
}
