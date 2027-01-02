#include "llama-kv-cache-iswa.h"
#include "llama-slot-gap.h"
#include "llama-verify-ragged.h"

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

// SJ-KVaRN on the full-attention layers only, the window layers in a plain F16 cache (LLAMA_SJKV_GLIM_GLOBAL_ONLY=1): the
// layout of the single-pass 4/4 reader. It is chosen by shape: a standard sliding window without relative positions, 4/4 with
// the scalar body, and every full-attention layer with 128-wide K/V heads stored as head pairs, 16 query heads per KV head
// (the reader takes packed nodes of 32 query heads per 256-wide KV head). Anything else keeps SJ-KVaRN on both halves.
static bool llama_sj_global_only_shape(const llama_model & model, const llama_sj_kvarn_config & sj,
        const llama_kv_cache_iswa::layer_filter_cb & filter) {
    const llama_hparams & hp = model.hparams;
    if (!sj.enabled() || !llama_sj_kvarn_pair128_enabled() || hp.mix_enabled || model.arch == LLM_ARCH_DFLASH ||
            hp.swa_type != LLAMA_SWA_TYPE_STANDARD || hp.n_swa == 0 || hp.n_relative_extent != 0 ||
            sj.bits_k != 4 || sj.bits_v != 4 || sj.body_type == GGML_TYPE_I16 || sj.body_type == GGML_TYPE_TURBO4_0 ||
            sj.edge_layers != 0 || !sj.transform.empty()) {
        return false;
    }
    bool any = false;
    for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
        if ((filter && !filter(il)) || !hp.has_kv(il) || hp.is_recr(il) || hp.is_swa(il)) {
            continue;
        }
        if (hp.n_embd_head_k(il) != 128 || hp.n_embd_head_v(il) != 128 || hp.n_head_kv(il) % 2 != 0 ||
                hp.n_head(il) != 16*hp.n_head_kv(il)) {
            return false;
        }
        any = true;
    }
    return any;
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
       llama_sj_kvarn_config sj_kvarn,
                     uint32_t base_window,
                     uint32_t base_sink,
                     uint32_t n_draft_rows) :
    llama_kv_cache_iswa(model, no_alloc, model.hparams, type_k, type_v, v_trans, offload, swa_full, unified,
            kv_size, n_seq_max, n_ubatch, mem_other, filter, reuse, share,
            kv_stream_stage_bytes, kv_stream_phase_arena, kv_stream_maximum_pool_bytes, sj_kvarn, base_window, base_sink, n_draft_rows) {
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
       llama_sj_kvarn_config sj_kvarn,
                     uint32_t base_window,
                     uint32_t base_sink,
                     uint32_t n_draft_rows) : unified(unified) {
    if (mem_other) {
        // fork: a cache that reads another context's cells (Gemma 4 assistant drafter). SJMTP: over an SJ-KVaRN main
        // cache the drafter's halves are plain caches whose shared layers are read through the SJ-KVaRN attention path
        // (sink + ring rows, sealed records, the main cache's descriptor); LLAMA_SJMTP=0 refuses as before.
        // An SJ-KVaRN drafter cache over a plain main cache is refused (shared-cell assert in llama_kv_cache).
        const auto * o = dynamic_cast<const llama_kv_cache_iswa *>(mem_other);
        const bool other_sj = o && (o->get_base()->is_sj_kvarn() || o->get_swa()->is_sj_kvarn());
        static const bool sjmtp = [] { const char * e = getenv("LLAMA_SJMTP"); return e == nullptr || atoi(e) != 0; }();
        if (other_sj && sjmtp) {
            // one stream per sequence on both sides: a drafter row of sequence s reads stream s, its descriptor row and its group table
            if ((unified && n_seq_max != 1) || o->get_base()->get_n_stream() != n_seq_max || o->get_swa()->get_n_stream() != n_seq_max ||
                    o->get_swa_mid() != nullptr) {
                throw std::runtime_error("SJ-KVaRN: a drafter that shares the main model's KV cache (Gemma 4 assistant/MTP) "
                        "needs as many sequences as the main model, or use a plain KV cache (e.g. -ctk q8_0 -ctv q8_0)");
            }
            // LLAMA_TSPLIT_SJKV_HEADS: a head-split main cache holds only this device's KV heads (sink + ring rows, body
            // records, descriptor head count), so the drafter must run each shared layer's attention on the same heads:
            // its Q rows split by whole KV groups with the main cache's per-device head count (llama-model.cpp sjkv_heads)
            const uint32_t hkv_base = o->get_base()->sj_kvarn_heads_local();
            const uint32_t hkv_swa  = o->get_swa()->sj_kvarn_heads_local();
            if (o->get_base()->has_sj_kvarn_mixed_split() || o->get_swa()->has_sj_kvarn_mixed_split()) {
                throw std::runtime_error("LLAMA_TSPLIT_SJKV_HEADS: shared-KV drafter is not supported over a mixed-split "
                        "SJ-KVaRN cache; set LLAMA_TSPLIT_SJKV_HEADS=0 to run replicated");
            }
            if ((hkv_base != 0 || hkv_swa != 0) && n_seq_max != 1) {
                throw std::runtime_error("LLAMA_TSPLIT_SJKV_HEADS: a drafter that shares the main model's head-split SJ-KVaRN cache "
                        "supports one sequence only (-np 1), or use a plain KV cache (e.g. -ctk q8_0 -ctv q8_0)");
            }
            if (hkv_base != 0 || hkv_swa != 0) {
                // every way out is a named error: an unsplit, un-offloaded (-ngld 0 / partial -ngld), overridden (-ot) or
                // differently ordered / disjoint (-devd) drafter would otherwise read half the heads or hit a meta assert
                const auto & hp = model.hparams;
                const size_t n_dev = model.get_split_state_ud.n_devices;
                auto refuse = [&](int32_t il, int32_t il_src, const char * why) {
                    const std::string where = il < 0 ? std::string("the drafter shares the main model's head-split SJ-KVaRN cache") :
                            format("drafter layer %d reads the main model's head-split SJ-KVaRN layer %d", il, il_src);
                    throw std::runtime_error(format("LLAMA_TSPLIT_SJKV_HEADS: %s, but %s; the drafter must be fully offloaded on the "
                            "same -sm tensor devices in the same order (no -ngld < all, no -ot on its attention, -devd = -dev, even -ts). "
                            "Set LLAMA_TSPLIT_SJKV_HEADS=0 (attention replicated) or run without the drafter", where.c_str(), why));
                };
                if (model.split_mode() != LLAMA_SPLIT_MODE_TENSOR || n_dev < 2 || !offload) {
                    refuse(-1, -1, "the drafter is not offloaded with -sm tensor on 2+ devices");
                }
                // same meta device: same simple devices in the same order (the meta backend compares them in order)
                auto same_meta = [](ggml_backend_dev_t a, ggml_backend_dev_t b) {
                    if (a == nullptr || b == nullptr || ggml_backend_dev_type(a) != GGML_BACKEND_DEVICE_TYPE_META ||
                            ggml_backend_dev_type(b) != GGML_BACKEND_DEVICE_TYPE_META) {
                        return false;
                    }
                    const size_t n = ggml_backend_meta_device_n_devs(a);
                    if (n != ggml_backend_meta_device_n_devs(b)) {
                        return false;
                    }
                    for (size_t j = 0; j < n; ++j) {
                        if (ggml_backend_meta_device_simple_dev(a, j) != ggml_backend_meta_device_simple_dev(b, j)) {
                            return false;
                        }
                    }
                    return true;
                };
                uint32_t n_checked = 0;
                for (uint32_t il = 0; il < hp.n_layer_all; ++il) {
                    const int32_t il_src = share ? share((int32_t) il) : -1;
                    if (il_src < 0) {
                        continue;
                    }
                    const llama_kv_cache * src = hp.is_swa(il) ? o->get_swa() : o->get_base();
                    const uint32_t hkv = hp.is_swa(il) ? hkv_swa : hkv_base;
                    if (!src->has_layer(il_src) || hkv == 0) {
                        refuse(il, il_src, "that layer is not in the matching head-split cache (sliding-window vs full)");
                    }
                    const llama_hparams & hp_src = src->get_hparams();
                    if (hp_src.n_embd_head_k(il_src) != hp.n_embd_head_k(il) || hp_src.n_embd_head_v(il_src) != hp.n_embd_head_v(il) ||
                            hp_src.n_head_kv(il_src) != hp.n_head_kv(il)) {
                        refuse(il, il_src, "its head size or KV head count differs from the drafter layer's");
                    }
                    if ((uint32_t) il >= model.layers.size() || model.layers[il].wq == nullptr || model.layers[il].wo == nullptr) {
                        refuse(il, il_src, "the drafter layer has no separate attn_q / attn_output weight");
                    }
                    const ggml_backend_dev_t dst_dev = model.dev_layer(il);
                    if (!same_meta(dst_dev, src->layer_k_dev(il_src))) {
                        refuse(il, il_src, "the drafter layer is not on the main cache's -sm tensor device (offload / -devd order)");
                    }
                    const ggml_tensor * wq = model.layers[il].wq;
                    const ggml_tensor * wo = model.layers[il].wo;
                    // attn_q_norm / rope_freqs act on the head-split Q: they must sit on the same device as attn_q
                    for (const ggml_tensor * w : { wq, wo, (const ggml_tensor *) model.layers[il].attn_q_norm,
                                                   (const ggml_tensor *) model.layers[il].rope_freqs }) {
                        if (w != nullptr && w->buffer != nullptr &&
                                !same_meta(dst_dev, ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)))) {
                            refuse(il, il_src, "a drafter attention weight (attn_q / attn_output / attn_q_norm / rope_freqs) sits outside the -sm tensor device (-ot / partial -ngld)");
                        }
                    }
                    auto * ud = const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud);
                    const int64_t n_gqa = hp.n_head(il)/std::max<uint32_t>(1, hp.n_head_kv(il));
                    const int64_t rows_q = (int64_t) hkv*n_gqa*hp.n_embd_head_k(il); // Q rows per device (attn_q axis 1)
                    const int64_t rows_o = (int64_t) hkv*n_gqa*hp.n_embd_head_v(il); // attn_output input per device (axis 0)
                    const ggml_backend_meta_split_state ssq = llama_meta_device_get_split_state(wq, ud);
                    const ggml_backend_meta_split_state sso = llama_meta_device_get_split_state(wo, ud);
                    bool ok = n_gqa > 0 && hp.n_head_kv(il)*1u == hkv*n_dev &&
                            ssq.axis == GGML_BACKEND_SPLIT_AXIS_1 && ssq.n_segments == 1 && ssq.nr[0] == 1 &&
                            sso.axis == GGML_BACKEND_SPLIT_AXIS_0 && sso.n_segments == 1 && sso.nr[0] == 1;
                    for (size_t j = 0; ok && j < n_dev; ++j) {
                        ok = ssq.ne[j] == rows_q && sso.ne[j] == rows_o;
                    }
                    if (!ok) {
                        refuse(il, il_src, "the drafter's attn_q / attn_output are not split by the same KV heads per device");
                    }
                    n_checked++;
                }
                if (n_checked == 0) {
                    refuse(-1, -1, "no shared drafter layer could be checked");
                }
                LLAMA_LOG_INFO("%s: LLAMA_TSPLIT_SJKV_HEADS: the drafter reads the head-split SJ-KVaRN cache in place "
                        "(%u layers checked; %u full / %u sliding-window KV heads per device)\n", __func__, n_checked, hkv_base, hkv_swa);
            }
            // the mirror image: over a replicated main SJ cache under -sm tensor the drafter's attention must be replicated
            // too, else each card pairs its Q heads with the wrong KV heads (draft acceptance 0, decode ~2.7x slower;
            // output stays correct because drafts are verified). common loads the Gemma 4 assistant that way; warn for
            // any other loader rather than refuse a setup that runs.
            if (hkv_base == 0 && hkv_swa == 0 && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR &&
                    model.get_split_state_ud.n_devices > 1) {
                for (uint32_t il = 0; il < model.hparams.n_layer_all; ++il) {
                    if (!share || share((int32_t) il) < 0 || (uint32_t) il >= model.layers.size() || model.layers[il].wq == nullptr) {
                        continue;
                    }
                    const ggml_backend_meta_split_state ss = llama_meta_device_get_split_state(model.layers[il].wq,
                            const_cast<llama_meta_device_get_split_state_userdata *>(&model.get_split_state_ud));
                    if (ss.axis != GGML_BACKEND_SPLIT_AXIS_MIRRORED) {
                        LLAMA_LOG_WARN("%s: SJMTP: the drafter's attention (layer %u) is split across devices but the main "
                                "SJ-KVaRN cache is replicated: drafts will mostly be rejected (load the drafter with "
                                "llama_model_params.sj_kvarn = true and sjkv_heads_veto = true)\n", __func__, il);
                        break;
                    }
                }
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

    const layer_filter_cb filter_swa_mid = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return model.hparams.is_swa_mid(il);
    };

    const layer_filter_cb filter_swa  = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        if (model.hparams.is_swa_mid(il)) {
            return false;
        }

        return model.hparams.is_swa(il) || swa_near_copy;
    };

    uint32_t size_base = kv_size;

    // fork (DSPARKWIN): a windowed non-SWA half is a ring of window + sink cells per sequence (+ one ubatch of
    // headroom, as for the SWA half below); 64-bit math and the context cap keep absurd values from wrapping.
    // The window never drops below the SWA window, so the base cache still holds every position the SWA cache does.
    // A ring no smaller than the context is the off path (full cache, no window).
    bool base_ring = false;
    uint32_t n_swa_base = 0;
    if (base_window > 0 && sj_kvarn.enabled()) {
        LLAMA_LOG_WARN("%s: a windowed full-attention cache needs a plain KV cache; SJ-KVaRN is on, the window is ignored\n", __func__);
    } else if (base_window > 0) {
        const uint32_t w = std::max(base_window, hparams.n_swa);
        const uint64_t n_seq_ring = unified ? n_seq_max : 1;
        const uint64_t ring = GGML_PAD(((uint64_t) w + base_sink)*n_seq_ring + n_ubatch, 256);
        if (ring < kv_size) {
            base_ring  = true;
            n_swa_base = w;
            size_base  = (uint32_t) ring;
            LLAMA_LOG_INFO("%s: windowed non-SWA cache: n_swa = %u, sink = %u, size = %u cells (ctx %u)\n",
                    __func__, n_swa_base, base_sink, size_base, kv_size);
        } else {
            LLAMA_LOG_INFO("%s: non-SWA window %u + sink %u covers the context %u: full cache\n", __func__, w, base_sink, kv_size);
        }
    }

    bool has_swa_mid = false;
    if (hparams.n_swa_mid > 0) {
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (filter_swa_mid(il)) {
                has_swa_mid = true;
                break;
            }
        }
    }


    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    // fork (UBLOAN): with an SJ-KVaRN base and a plain window cache (Inkling), the window cache is created for the
    // decode-size rows; the context grows it for a prompt (SWA-GROW resize) and gives the cells back after
    const uint32_t n_ub_swa = sj_kvarn.enabled() && llama_ubloan_kv_ok(sj_kvarn, unified ? 1 : n_seq_max) && !swa_full &&
            (model.graph_family() == LLM_ARCH_INKLING2 || model.graph_family() == LLM_ARCH_INKLING2_LOOP) ? std::min(n_ubatch, sj_kvarn.ring_ubatch) : n_ubatch;
    // in one pool a sequence keeps its window behind its drafts until they are accepted (llama_kv_cache::prepare): room for these rows
    // beside the windows and one ubatch, else such batches need smaller ubatches. LLAMA_SWA_DRAFT_ROOM=0 = no room
    const uint32_t n_room = n_seq_max > 1 && !(getenv("LLAMA_SWA_DRAFT_ROOM") && atoi(getenv("LLAMA_SWA_DRAFT_ROOM")) == 0) ? std::min(n_draft_rows, n_ubatch) : 0;
    uint32_t size_swa = GGML_PAD(std::min(size_base, hparams.n_swa*(unified ? n_seq_max : 1) + n_ub_swa + (unified ? n_room : 0)), 256);
    uint32_t size_swa_mid = has_swa_mid
        ? GGML_PAD(std::min(size_base, hparams.n_swa_mid*(unified ? n_seq_max : 1) + n_ubatch + (unified ? n_room : 0)), 256)
        : 0;

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        size_swa = size_base;
        if (has_swa_mid) {
            size_swa_mid = size_base;
        }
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

    llama_memory_t mem_other_swa_mid = nullptr;
    if (mem_other) {
        mem_other_swa_mid = static_cast<llama_kv_cache_iswa *>(mem_other)->get_swa_mid();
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
    // full-attention half and keep bounded, unsealed SJ staging slots on the SWA half (256- or 512-channel heads; 128-channel
    // heads as head pairs, see llama_kv_cache).
    static const bool glim_global_only = getenv("LLAMA_SJKV_GLIM_GLOBAL_ONLY") != nullptr && atoi(getenv("LLAMA_SJKV_GLIM_GLOBAL_ONLY")) != 0;
    const bool global_only = glim_global_only && !has_swa_mid && !base_ring && llama_sj_global_only_shape(model, sj_kvarn, filter);
    const bool sj_both = sj_kvarn.enabled() && model.graph_family() != LLM_ARCH_INKLING2 && model.graph_family() != LLM_ARCH_INKLING2_LOOP &&
            model.arch != LLM_ARCH_DFLASH && !global_only;
    if (sj_both && (has_swa_mid || base_ring)) {
        throw std::runtime_error("SJ-KVaRN on both iSWA halves: no mid sliding tier or windowed full-attention cache");
    }
    if (sj_kvarn.enabled() && !sj_both) {
        bool pack = false;
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if ((!filter || filter(il)) && !hparams.is_swa(il) && hparams.n_embd_head_k(il) == 128 && hparams.n_embd_head_v(il) == 128 &&
                    hparams.n_head_kv(il) % 2 == 0) {
                pack = true;
            }
        }
        if (global_only) {
            pack = false; // let llama_kv_cache pack 128->256 head pairs on kv_base while kv_swa stays plain F16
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
            // f16 and q8_0 keep the fused rel-bias decode kernel (inkattn; the KV rotation default skips Inkling SWA caches,
            // an explicit LLAMA_ATTN_ROT_K/V_OVERRIDE=1 rotates them and drops to the generic flash attention); the others run the generic flash attention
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

    if (sj_kvarn.enabled() && offload && !sj_both && !mem_other) { // the window cache comes behind the base cache
        const size_t cells = size_t(size_swa)*(unified ? 1 : n_seq_max);
        for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
            if (hparams.has_kv(il) && filter_swa(il) && model.dev_layer(il)) {
                sj_kvarn.beside[model.dev_layer(il)] += cells*(ggml_row_size(type_k_swa, hparams.n_embd_k_gqa(il)) + ggml_row_size(type_v_swa, hparams.n_embd_v_gqa(il)));
            }
        }
    }

    kv_base = std::make_unique<llama_kv_cache>(
            model, no_alloc, *hparams_base, type_k, type_v,
            v_trans, offload, unified, size_base, n_seq_max,
            n_swa_base, base_ring ? LLAMA_SWA_TYPE_STANDARD : LLAMA_SWA_TYPE_NONE, mem_other_base, filter_base, reuse, share,
            "", base_ring ? 0 : kv_stream_stage_bytes, base_ring ? nullptr : kv_stream_phase_arena,
            base_ring ? 0 : kv_stream_maximum_pool_bytes, sj_kvarn);
    if (base_ring) {
        kv_base->set_swa_sink(base_sink);
    }

    // INKKV shared SWA staging (several sequences, SJ-KVaRN base): one unified SWA cell pool of n_seq x window + one
    // ubatch instead of window + ubatch per stream (the base cache keeps its streams); the SWA masks then have one
    // stream (build_attn_inp_kq_mask). Default OFF (gate pending): LLAMA_INKKV_SWA_SHARED=1 turns it on; unset/0 =
    // per-stream SWA caches. The mask holes of the first build came from the prepare() dry run, which did not put back
    // the cells a later ubatch purged (llama-kv-dryrun.h; LLAMA_INKKV_SWA_DRYRUN_KEEP=0 = that old dry run).
    bool swa_unified = unified;
    if (!unified && !swa_full && sj_kvarn.enabled() && !sj_both && n_seq_max > 1 && hparams.n_swa > 0) {
        const char * e = getenv("LLAMA_INKKV_SWA_SHARED");
        if (e && *e && atoi(e) != 0) {
            swa_unified = true;
            size_swa = GGML_PAD(std::min<uint32_t>(size_base*n_seq_max, hparams.n_swa*n_seq_max + n_ubatch + n_room), 256);
            LLAMA_LOG_INFO("%s: INKKV shared SWA staging: one SWA cell pool for %u sequences (LLAMA_INKKV_SWA_SHARED=1; unset = "
                    "per-stream)\n", __func__, n_seq_max);
        }
    }
    swa_shared = swa_unified && !unified;

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    const bool swa_is_full_length = size_swa == kv_size; // fork (DSPARKWIN): the context, not a windowed base ring
    // SJ-KVaRN on both halves (not INKKV): SWA has no permanent sink; its slots hold only the visible window and
    // ubatch headroom. INKKV keeps a plain SWA cache.
    llama_sj_kvarn_config sj_swa;
    if (sj_both) {
        sj_swa = sj_kvarn;
        sj_swa.sink_type = GGML_TYPE_COUNT;
        sj_swa.elastic_mu_owner = false; // fork (ELASTICMEM): SWA sub-cache keeps 100% map
    }
    kv_swa = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k_swa, type_v_swa,
            v_trans, offload, swa_unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, mem_other_swa, filter_swa, reuse, share,
            "", swa_is_full_length ? kv_stream_stage_bytes : 0,
            swa_is_full_length ? kv_stream_phase_arena : nullptr,
            swa_is_full_length ? kv_stream_maximum_pool_bytes : 0, sj_swa);
    if (sj_both) {
        kv_base->set_sj_kvarn_empty_restore_clear(true);
    }
    if (swa_shared) {
        kv_swa->set_first_fit(true);
    }
    kv_swa->set_swa_full(swa_full);
    if (hparams.n_relative == 0) { // relative positions are built for all cells
        kv_swa->allow_window_view();
    }

    if (has_swa_mid) {
        LLAMA_LOG_INFO("%s: creating SWA-mid KV cache (n_swa_mid = %u), size = %u cells, type %s/%s\n",
                __func__, hparams.n_swa_mid, size_swa_mid, ggml_type_name(type_k_swa), ggml_type_name(type_v_swa));
        const bool swa_mid_is_full_length = size_swa_mid == size_base;
        kv_swa_mid = std::make_unique<llama_kv_cache>(
                model, no_alloc, hparams, type_k_swa, type_v_swa,
                v_trans, offload, unified, size_swa_mid, n_seq_max,
                hparams.n_swa_mid, hparams.swa_type, mem_other_swa_mid, filter_swa_mid, reuse, share,
                "", swa_mid_is_full_length ? kv_stream_stage_bytes : 0,
                swa_mid_is_full_length ? kv_stream_phase_arena : nullptr,
                swa_mid_is_full_length ? kv_stream_maximum_pool_bytes : 0);
    }
}

void llama_kv_cache_iswa::clear(bool data) {
    kv_base->clear(data);
    kv_swa ->clear(data);
    if (kv_swa_mid) {
        kv_swa_mid->clear(data);
    }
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
        res = kv_swa->seq_rm(seq_id, p0, p1);
        if (kv_swa_mid) {
            res = res & kv_swa_mid->seq_rm(seq_id, p0, p1);
        }
        return res;
    }

    res = res & kv_base->seq_rm(seq_id, p0, p1);
    res = res & kv_swa ->seq_rm(seq_id, p0, p1);
    if (kv_swa_mid) {
        res = res & kv_swa_mid->seq_rm(seq_id, p0, p1);
    }

    return res;
}

void llama_kv_cache_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_base->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    if (kv_swa_mid) {
        kv_swa_mid->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    }
}

void llama_kv_cache_iswa::seq_keep(llama_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_swa ->seq_keep(seq_id);
    if (kv_swa_mid) {
        kv_swa_mid->seq_keep(seq_id);
    }
}

void llama_kv_cache_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_swa ->seq_add(seq_id, p0, p1, shift);
    if (kv_swa_mid) {
        kv_swa_mid->seq_add(seq_id, p0, p1, shift);
    }
}

void llama_kv_cache_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_swa ->seq_div(seq_id, p0, p1, d);
    if (kv_swa_mid) {
        kv_swa_mid->seq_div(seq_id, p0, p1, d);
    }
}

llama_pos llama_kv_cache_iswa::seq_pos_min(llama_seq_id seq_id) const {
    const llama_pos p_swa = kv_swa->seq_pos_min(seq_id);
    if (!kv_swa_mid) {
        return p_swa;
    }
    const llama_pos p_mid = kv_swa_mid->seq_pos_min(seq_id);
    return (p_swa < 0 || p_mid < 0) ? -1 : std::max(p_swa, p_mid);
}

llama_pos llama_kv_cache_iswa::seq_pos_max(llama_seq_id seq_id) const {
    const llama_pos p_swa = kv_swa->seq_pos_max(seq_id);
    if (!kv_swa_mid) {
        return p_swa;
    }
    const llama_pos p_mid = kv_swa_mid->seq_pos_max(seq_id);
    return (p_swa < 0 || p_mid < 0) ? -1 : std::min(p_swa, p_mid);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_base->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    if (kv_swa_mid) {
        for (const auto & buft_size : kv_swa_mid->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }
    return mb;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_iswa::kv_tier_unmapped_growth() const {
    return kv_base ? kv_base->kv_tier_unmapped_growth() : std::map<ggml_backend_buffer_type_t, size_t>{};
}

bool llama_kv_cache_iswa::kv_tier_ub_headroom(
        ggml_backend_dev_t dev,
        uint32_t pending_tokens,
        const uint32_t * seq_pending,
        size_t n_seq_pending,
        size_t * full_stage1_out,
        size_t * min_headroom_out,
        bool   * stage1_active_out) const {
    if (kv_base) {
        return kv_base->kv_tier_ub_headroom(dev, pending_tokens, seq_pending, n_seq_pending, full_stage1_out, min_headroom_out, stage1_active_out);
    }
    return llama_memory_i::kv_tier_ub_headroom(dev, pending_tokens, seq_pending, n_seq_pending, full_stage1_out, min_headroom_out, stage1_active_out);
}

bool llama_kv_cache_iswa::has_kv_stream_targets() const {
    return kv_base->has_kv_stream_targets() || kv_swa->has_kv_stream_targets() ||
           (kv_swa_mid && kv_swa_mid->has_kv_stream_targets());
}

std::vector<llama_kv_stream_target> llama_kv_cache_iswa::get_kv_stream_targets() const {
    std::vector<llama_kv_stream_target> targets = kv_base->get_kv_stream_targets();
    for (auto & target : kv_swa->get_kv_stream_targets()) {
        targets.push_back(target);
    }
    if (kv_swa_mid) {
        for (auto & target : kv_swa_mid->get_kv_stream_targets()) {
            targets.push_back(target);
        }
    }
    return targets;
}

bool llama_kv_cache_iswa::sync_shared_mirrors(llama_context * ctx_other) {
    bool synced = kv_base->sync_shared_mirrors(ctx_other);
    synced |= kv_swa->sync_shared_mirrors(ctx_other);
    if (kv_swa_mid) {
        synced |= kv_swa_mid->sync_shared_mirrors(ctx_other);
    }
    return synced;
}

bool llama_kv_cache_iswa::shared_meta_all_mirrored() const {
    return kv_base->shared_meta_all_mirrored() && kv_swa->shared_meta_all_mirrored() &&
           (!kv_swa_mid || kv_swa_mid->shared_meta_all_mirrored());
}

size_t llama_kv_cache_iswa::shared_mirror_bytes() const {
    size_t bytes = kv_base->shared_mirror_bytes() + kv_swa->shared_mirror_bytes();
    if (kv_swa_mid) {
        bytes += kv_swa_mid->shared_mirror_bytes();
    }
    return bytes;
}

llama_memory_context_ptr llama_kv_cache_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // first try simple split
    const auto simple = [&](const uint32_t n_ub, const llama_kv_cache::drafts mode, uint32_t & no_room) -> llama_memory_context_ptr {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ub);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            return nullptr;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            return nullptr;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches, mode);
        if (sinfos_swa.empty()) {
            no_room = kv_swa->drafts_no_room();
            return nullptr;
        }

        llama_kv_cache::slot_info_vec_t sinfos_swa_mid;
        if (kv_swa_mid) {
            sinfos_swa_mid = kv_swa_mid->prepare(ubatches, mode);
            if (sinfos_swa_mid.empty()) {
                no_room = kv_swa_mid->drafts_no_room();
                return nullptr;
            }
            assert(sinfos_base.size() == sinfos_swa_mid.size());
        }

        assert(sinfos_base.size() == sinfos_swa.size());

        tree1seq_plan(ubatches, sinfos_base, sinfos_swa, sinfos_swa_mid); // TREE1SEQ: no-op unless armed

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches), std::move(sinfos_swa_mid));
    };

    if (unified) { // else: requires equal splits, so we skip the simple split
        auto res = draft_split.run(balloc.get_batch(), n_ubatch, simple);
        if (res) {
            return res;
        }
    }

    // INKKV v2 (several sequences): prompts get ubatches of their own (inkkv_mix_compat)
    // TREE1SEQ: keep armed trees whole in mixed batches (group equal-row sequences, never slice a tree across ubatches)
    std::vector<uint32_t> seq_n;
    std::vector<uint32_t> tree_seq_n;
    llama_batch_allocr::seq_compat_fn compat = embd_all ? nullptr : inkkv_mix_compat(balloc, seq_n);
    if (!embd_all && (kv_base->tree1seq_has_any() || kv_swa->tree1seq_has_any())) {
        compat = kv_base->tree1seq_mix_compat(balloc, n_ubatch, tree_seq_n, compat);
    }
    const uint32_t tree_cols_max = !embd_all
            ? std::max(kv_base->tree1seq_armed_cols(), kv_swa->tree1seq_armed_cols())
            : 0u;
    const uint32_t tree_keep_tail = (tree_cols_max > 0 && tree_cols_max < n_ubatch) ? tree_cols_max : 0u;
    // [SLOT_GAP] busy slots around an idle one in one ubatch
    const bool allow_seq_gap = llama_slot_gap_mode() >= 2 && !unified && !embd_all && !kv_swa_mid && compat == nullptr &&
            kv_base->slot_gap_half_ok() && kv_swa->slot_gap_half_ok();

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        // LLAMA_VERIFY_RAGGED: no iswa-only graph takes a ragged ubatch yet (the Inkling 2 hybrid memory does): rows max 0
        balloc.set_split_ragged(0, 0);
        while (true) {
            auto ubatch = embd_all ? (kv_base->nc_seq_group_on() ? balloc.split_seq_group(n_ubatch) : balloc.split_seq(n_ubatch))
                                    : balloc.split_equal(n_ubatch, !unified, tree_keep_tail, compat, nullptr, 0, nullptr, allow_seq_gap);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }
        balloc.set_split_ragged(0, 0);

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

        llama_kv_cache::slot_info_vec_t sinfos_swa_mid;
        if (kv_swa_mid) {
            sinfos_swa_mid = kv_swa_mid->prepare(ubatches);
            if (sinfos_swa_mid.empty()) {
                break;
            }
            assert(sinfos_base.size() == sinfos_swa_mid.size());
        }

        assert(sinfos_base.size() == sinfos_swa.size());

        tree1seq_plan(ubatches, sinfos_base, sinfos_swa, sinfos_swa_mid); // TREE1SEQ: no-op unless armed

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches), std::move(sinfos_swa_mid));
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
           kv_base->get_size() == kv_swa->get_size() &&
           (!kv_swa_mid || (kv_swa_mid->get_can_shift() && kv_base->get_size() == kv_swa_mid->get_size()));
}

uint32_t llama_kv_cache_iswa::state_back_max(llama_seq_id seq_id) const {
    const uint32_t n = kv_swa->swa_back_max(seq_id);
    return kv_swa_mid ? std::min(n, kv_swa_mid->swa_back_max(seq_id)) : n;
}

void llama_kv_cache_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    if ((flags & (LLAMA_STATE_SEQ_FLAGS_SJ_EXACT | LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) && kv_base->is_sj_kvarn()) {
        // fork: a checkpoint holds the windows, and an exact one the seal state and open rows of the full-attention half
        // behind them, with the seal trailer last for the server (SJ-KVaRN on both halves or on the full-attention one
        // alone; the hybrid iSWA memory orders its parts itself)
        kv_swa->state_write(io, seq_id, flags);
        if (kv_swa_mid) {
            kv_swa_mid->state_write(io, seq_id, flags);
        }
        if (flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT) {
            kv_base->state_write(io, seq_id, flags);
        }
        return;
    }

    kv_base->state_write(io, seq_id, flags);
    kv_swa ->state_write(io, seq_id, flags);
    if (kv_swa_mid) {
        kv_swa_mid->state_write(io, seq_id, flags);
    }
}

void llama_kv_cache_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if ((flags & (LLAMA_STATE_SEQ_FLAGS_SJ_EXACT | LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) && kv_base->is_sj_kvarn()) {
        kv_swa->state_read(io, seq_id, flags);
        if (kv_swa_mid) {
            try {
                kv_swa_mid->state_read(io, seq_id, flags);
            } catch (...) {
                kv_swa->state_clear(seq_id);
                throw;
            }
        }
        // fork: server restores omit SJ_EXACT; older partial states have no suffix.
        if ((flags & LLAMA_STATE_SEQ_FLAGS_SJ_EXACT) || io.n_left() > 0) {
            try {
                kv_base->state_read(io, seq_id, flags | LLAMA_STATE_SEQ_FLAGS_SJ_EXACT);
            } catch (...) {
                kv_swa->state_clear(seq_id);
                if (kv_swa_mid) {
                    kv_swa_mid->state_clear(seq_id);
                }
                throw;
            }
        }
        return;
    }

    const bool partial = (flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) != 0;

    kv_base->state_read(io, seq_id, flags);
    try {
        kv_swa->state_read(io, seq_id, flags);
    } catch (...) {
        if (!partial) {
            kv_base->state_clear(seq_id);
        }
        throw;
    }
    if (kv_swa_mid) {
        try {
            kv_swa_mid->state_read(io, seq_id, flags);
        } catch (...) {
            kv_swa->state_clear(seq_id);
            if (!partial) {
                kv_base->state_clear(seq_id);
            }
            throw;
        }
    }
}

llama_kv_cache * llama_kv_cache_iswa::get_base() const {
    return kv_base.get();
}

llama_kv_cache * llama_kv_cache_iswa::get_swa() const {
    return kv_swa.get();
}

llama_kv_cache * llama_kv_cache_iswa::get_swa_mid() const {
    return kv_swa_mid.get();
}

//
// llama_kv_cache_iswa_context
//

static llama_memory_status iswa_combine_status(
        const llama_memory_context_ptr & a,
        const llama_memory_context_ptr & b,
        const llama_memory_context_ptr & c) {
    llama_memory_status s = llama_memory_status_combine(a->get_status(), b->get_status());
    return c ? llama_memory_status_combine(s, c->get_status()) : s;
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv, bool single_seq) :
    ctx_base   (single_seq ? kv->get_base()->init_full_single_seq() : kv->get_base()->init_full()),
    ctx_swa    (single_seq ? kv->get_swa ()->init_full_single_seq() : kv->get_swa ()->init_full()),
    ctx_swa_mid(kv->get_swa_mid() ? (single_seq ? kv->get_swa_mid()->init_full_single_seq() : kv->get_swa_mid()->init_full()) : nullptr),
    status     (iswa_combine_status(ctx_base, ctx_swa, ctx_swa_mid)) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        llama_context * lctx,
        bool optimize) :
    ctx_base   (kv->get_base()->init_update(lctx, optimize)),
    ctx_swa    (kv->get_swa ()->init_update(lctx, optimize)),
    ctx_swa_mid(kv->get_swa_mid() ? kv->get_swa_mid()->init_update(lctx, optimize) : nullptr),
    status     (iswa_combine_status(ctx_base, ctx_swa, ctx_swa_mid)) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        slot_info_vec_t sinfos_base,
        slot_info_vec_t sinfos_swa,
        std::vector<llama_ubatch> ubatches,
        slot_info_vec_t sinfos_swa_mid) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_base   (new llama_kv_cache_context(kv->get_base(), std::move(sinfos_base), this->ubatches)),
    ctx_swa    (new llama_kv_cache_context(kv->get_swa (), std::move(sinfos_swa),  this->ubatches)),
    ctx_swa_mid(kv->get_swa_mid() ? new llama_kv_cache_context(kv->get_swa_mid(), std::move(sinfos_swa_mid), this->ubatches) : nullptr),
    status     (iswa_combine_status(ctx_base, ctx_swa, ctx_swa_mid)) {
}

llama_kv_cache_iswa_context:: ~llama_kv_cache_iswa_context() = default;

bool llama_kv_cache_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_base->next();
    ctx_swa ->next();
    if (ctx_swa_mid) {
        ctx_swa_mid->next();
    }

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
    if (ctx_swa_mid) {
        res = res & ctx_swa_mid->apply();
    }

    return res;
}

bool llama_kv_cache_iswa_context::update_needs_reserve() const {
    return (ctx_base    && ctx_base   ->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE && ctx_base   ->update_needs_reserve()) ||
           (ctx_swa     && ctx_swa    ->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE && ctx_swa    ->update_needs_reserve()) ||
           (ctx_swa_mid && ctx_swa_mid->get_status() != LLAMA_MEMORY_STATUS_NO_UPDATE && ctx_swa_mid->update_needs_reserve());
}

llama_memory_status llama_kv_cache_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

bool llama_kv_cache_iswa_context::has_kv_stream_targets() const {
    return ctx_base->has_kv_stream_targets() || ctx_swa->has_kv_stream_targets() ||
           (ctx_swa_mid && ctx_swa_mid->has_kv_stream_targets());
}

std::vector<llama_kv_stream_active_target> llama_kv_cache_iswa_context::get_kv_stream_active_targets() const {
    if (status != LLAMA_MEMORY_STATUS_SUCCESS) {
        return {};
    }
    std::vector<llama_kv_stream_active_target> targets = ctx_base->get_kv_stream_active_targets();
    for (auto & target : ctx_swa->get_kv_stream_active_targets()) {
        targets.push_back(target);
    }
    if (ctx_swa_mid) {
        for (auto & target : ctx_swa_mid->get_kv_stream_active_targets()) {
            targets.push_back(target);
        }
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

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_swa_mid() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa_mid.get());
}

bool llama_kv_cache_iswa_context::ink_b1_supported() const {
    // port: a mid-window SWA cache (ctx_swa_mid) has no per-ubatch cell swap here, so INKB1 takes the normal order
    if (status != LLAMA_MEMORY_STATUS_SUCCESS || ubatches.empty() || ctx_swa_mid) {
        return false;
    }
    const auto * swa = get_swa();
    return get_base()->b1_supported() && swa->b1_ready() && !swa->is_sj_kvarn() && swa->b1_cells_supported();
}

void llama_kv_cache_iswa_context::ink_b1_save() {
    static_cast<llama_kv_cache_context *>(ctx_base.get())->b1_save();
    static_cast<llama_kv_cache_context *>(ctx_swa.get())->b1_save_cells();
}

bool llama_kv_cache_iswa_context::ink_b1_undo_mark() {
    return static_cast<llama_kv_cache_context *>(ctx_base.get())->b1_undo_mark(false) &&
           static_cast<llama_kv_cache_context *>(ctx_swa.get())->b1_undo_mark(true);
}

void llama_kv_cache_iswa_context::ink_b1_undo() {
    static_cast<llama_kv_cache_context *>(ctx_base.get())->b1_undo();
    static_cast<llama_kv_cache_context *>(ctx_swa.get())->b1_undo();
}

bool llama_kv_cache_iswa_context::ink_b1_seek(size_t i) {
    if (i >= ubatches.size() || !static_cast<llama_kv_cache_context *>(ctx_base.get())->b1_seek(i) ||
            !static_cast<llama_kv_cache_context *>(ctx_swa.get())->b1_seek_cells(i)) {
        return false;
    }
    i_next = i;
    return true;
}

//
// TREE1SEQ on an iSWA cache: the tree is armed in every half (base, SWA and the mid SWA tier), each half patches
// its own KQ mask with the ancestor drops (the sliding window only hides cells further back than the tree depth) and
// commit compacts the accepted path in every half. A decline in any half declines the round in all of them, so the
// chain fallback stays consistent across halves.
//

const char * llama_kv_cache_iswa::tree1seq_unsupported() const {
    if (near_copy || swa_shared) {
        return "iSWA near-copy / shared SWA cache";
    }
    if (const char * why = kv_base->tree1seq_unsupported()) {
        return why;
    }
    if (const char * why = kv_swa->tree1seq_unsupported()) {
        return why;
    }
    if (kv_swa_mid) {
        if (const char * why = kv_swa_mid->tree1seq_unsupported()) {
            return why;
        }
    }
    return nullptr;
}

bool llama_kv_cache_iswa::tree1seq_arm(llama_seq_id seq, const int32_t * parent, int32_t n_cols) {
    if (parent == nullptr || n_cols < 1 || tree1seq_unsupported() != nullptr) {
        kv_base->tree1seq_disarm(seq);
        kv_swa->tree1seq_disarm(seq);
        if (kv_swa_mid) {
            kv_swa_mid->tree1seq_disarm(seq);
        }
        return false;
    }
    bool ok = kv_base->tree1seq_arm(seq, parent, n_cols) && kv_swa->tree1seq_arm(seq, parent, n_cols);
    if (ok && kv_swa_mid) {
        ok = kv_swa_mid->tree1seq_arm(seq, parent, n_cols);
    }
    if (!ok) {
        kv_base->tree1seq_disarm(seq);
        kv_swa->tree1seq_disarm(seq);
        if (kv_swa_mid) {
            kv_swa_mid->tree1seq_disarm(seq);
        }
    }
    return ok;
}

bool llama_kv_cache_iswa::tree1seq_armed(llama_seq_id seq) const {
    return kv_base->tree1seq_armed(seq) && kv_swa->tree1seq_armed(seq) && (!kv_swa_mid || kv_swa_mid->tree1seq_armed(seq));
}

void llama_kv_cache_iswa::tree1seq_check_batch(const llama_batch & batch) {
    kv_base->tree1seq_check_batch(batch);
    kv_swa->tree1seq_check_batch(batch);
    if (kv_swa_mid) {
        kv_swa_mid->tree1seq_check_batch(batch);
    }
    // a half that dropped its arm (the batch breaks the layout) drops it in all halves: the round is a chain round
    std::vector<llama_seq_id> drop;
    for (llama_seq_id s = 0; s < (llama_seq_id) LLAMA_MAX_SEQ; ++s) {
        const bool b = kv_base->tree1seq_armed(s);
        const bool w = kv_swa->tree1seq_armed(s);
        const bool m = kv_swa_mid ? kv_swa_mid->tree1seq_armed(s) : b;
        if ((b || w || m) && !(b && w && m)) {
            drop.push_back(s);
        }
    }
    for (llama_seq_id s : drop) {
        kv_base->tree1seq_disarm(s);
        kv_swa->tree1seq_disarm(s);
        if (kv_swa_mid) {
            kv_swa_mid->tree1seq_disarm(s);
        }
    }
}

void llama_kv_cache_iswa::tree1seq_plan(const std::vector<llama_ubatch> & ubatches,
        const llama_kv_cache::slot_info_vec_t & sinfos_base,
        const llama_kv_cache::slot_info_vec_t & sinfos_swa,
        const llama_kv_cache::slot_info_vec_t & sinfos_swa_mid) {
    if (!kv_base->tree1seq_has_any() && !kv_swa->tree1seq_has_any()) {
        return;
    }
    kv_base->tree1seq_plan(ubatches, sinfos_base);
    kv_swa->tree1seq_plan(ubatches, sinfos_swa);
    if (kv_swa_mid) {
        kv_swa_mid->tree1seq_plan(ubatches, sinfos_swa_mid);
    }
}

const char * llama_kv_cache_iswa::tree1seq_declined(llama_seq_id seq) {
    const char * why = kv_base->tree1seq_declined(seq);
    if (why == nullptr) {
        why = kv_swa->tree1seq_declined(seq);
    }
    if (why == nullptr && kv_swa_mid) {
        why = kv_swa_mid->tree1seq_declined(seq);
    }
    if (why != nullptr) {
        kv_base->tree1seq_set_declined(seq, why);
        kv_swa->tree1seq_set_declined(seq, why);
        if (kv_swa_mid) {
            kv_swa_mid->tree1seq_set_declined(seq, why);
        }
    }
    return why;
}

bool llama_kv_cache_iswa::tree1seq_commit(llama_context * lctx, llama_seq_id seq, const int32_t * path_cols, int32_t n) {
    tree1seq_declined(seq); // one decline (any half) declines every half before the rows move
    bool ok = kv_base->tree1seq_commit(seq, path_cols, n, lctx);
    ok = kv_swa->tree1seq_commit(seq, path_cols, n, lctx) && ok;
    if (kv_swa_mid) {
        ok = kv_swa_mid->tree1seq_commit(seq, path_cols, n, lctx) && ok;
    }
    return ok;
}

bool llama_kv_cache_iswa_context::tree1seq_live(const llama_ubatch * ubatch) const {
    if (status != LLAMA_MEMORY_STATUS_SUCCESS) {
        return false;
    }
    return (ctx_base && ctx_base->tree1seq_live(ubatch)) || (ctx_swa && ctx_swa->tree1seq_live(ubatch)) ||
           (ctx_swa_mid && ctx_swa_mid->tree1seq_live(ubatch));
}
