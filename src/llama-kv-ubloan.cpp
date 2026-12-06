// fork (UBLOAN): small-card prompt ubatches above the decode size without paying for them in decode.
// The KV rows that scale with -ub (the SJ-KVaRN ring of the full-attention layers: tail + group + 2 x ub rows; the
// plain window cache of the SWA layers: n_swa + ub cells) are created for the decode-size rows (LLAMA_UBLOAN_ROWS,
// default 1024). A streamed prompt grows them out of the MoE cache it has lent (INKSTREAM take) up to the rows the
// call needs (at most -ub), and the switch back to decode (INKSTREAM release, before CACHELOAN sizes the regrow) gives
// them back. The SJ-KVaRN restore grid stays at the decode-size rows, so a cut is within the reach of the decode-size
// ring and window (as with -ub at that size). LLAMA_UBLOAN=1 turns it on (default off).

#include "llama-kv-cache.h"

#include "llama-impl.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <cstring>

// one predicate for the base cache (ring + grid) and the iswa (window size): both shrink, or neither
bool llama_ubloan_kv_ok(const llama_sj_kvarn_config & c, uint32_t n_stream) {
    if (c.ring_ubatch == 0 || c.ring_ubatch >= c.n_ubatch || n_stream != 1) {
        return false;
    }
    const char * grid = getenv("LLAMA_SJKVARN_SEAL_GRID");
    const char * noseal = getenv("LLAMA_SJKVARN_NOSEAL");
    if ((grid && atoi(grid) == 1) || (noseal && *noseal)) {
        return false; // the full grid mode cuts ubatches at -ub lines; NOSEAL layers keep whole-context rings
    }
    // (review 1 asked for tail_max <= tail + rows for the replay over the decode-size grid; the shipped tail_max 8192
    // fails it, so restore identity is left to the identity row's restore cells instead of turning UBLOAN off)
    return true;
}

uint32_t llama_kv_cache::ubloan_geom_cap(uint32_t rows) const {
    return GGML_PAD(std::max(sj_kvarn.tail, sj_kvarn.tail_max) + sj_kvarn.group + 2*rows +
                    (sj_kvarn_split_grid ? sj_kvarn.group : 0), 128);
}

const char * llama_kv_cache::ubloan_why_not() const {
    if (ubloan_dec == 0) {
        return "off for this cache";
    }
    if (ctxs_bufs.no_alloc) {
        return "no-alloc cache";
    }
    if (!sj_kvarn.enabled() || sj_kvarn_swa || sj_kvarn_noseal) {
        return "not an SJ-KVaRN ring cache";
    }
    if (n_stream != 1 || sj_kvarn_paged || sj_kvarn_st.size() != 1) {
        return "more than one KV stream";
    }
    if (other != nullptr) {
        return "the cache reads another cache's tensors";
    }
    if (kv_stream_runtime.runtime != nullptr) {
        return "block KV streaming";
    }
    if (scratch.user != nullptr) {
        return "the KV tail is lent as scratch";
    }
    if (sj_kvarn_hkv_local != 0) {
        return "head-split KV (tensor split)";
    }
    if (layers.empty()) {
        return "no layers";
    }
    ggml_backend_buffer_type_t buft = nullptr;
    for (const auto & layer : layers) {
        if (!layer.k || !layer.v || layer.shared || layer.k->ne[2] != 1 || layer.v->ne[2] != 1 ||
                layer.k_stream.size() != 1 || layer.v_stream.size() != 1 || !layer.k->buffer || !layer.v->buffer) {
            return "a layer with shared, paged or multi-stream K/V";
        }
        if (ggml_backend_buffer_is_host(layer.k->buffer) || ggml_backend_buffer_is_host(layer.v->buffer)) {
            return "K/V not on the GPU";
        }
        ggml_backend_buffer_type_t bk = ggml_backend_buffer_get_type(layer.k->buffer);
        if ((buft && bk != buft) || ggml_backend_buffer_get_type(layer.v->buffer) != bk) {
            return "K/V in more than one buffer type";
        }
        buft = bk;
    }
    const auto & st = sj_kvarn_st[0];
    if (st.B_pending != st.B) {
        return "a seal is pending";
    }
    return nullptr;
}

size_t llama_kv_cache::ubloan_bytes(uint32_t rows) const {
    if (ubloan_dec == 0 || layers.empty()) {
        return 0;
    }
    const uint32_t extra = sj_kvarn_kv_rows - sj_kvarn.sink - sj_kvarn_cap; // the appended F16 sink, if any
    const size_t kv_rows = (size_t) sj_kvarn.sink + ubloan_geom_cap(rows) + extra;
    size_t res = 0;
    for (const auto & layer : layers) {
        res += kv_rows*(layer.k ? layer.k->nb[1] : 0);
        res += kv_rows*(layer.v ? layer.v->nb[1] : 0);
    }
    return res;
}

bool llama_kv_cache::ubloan_can_resize(uint32_t rows) const {
    if (ubloan_dec == 0 || ubloan_why_not()) {
        return false;
    }
    rows = std::min(std::max(rows, ubloan_dec), ubloan_top);
    const auto & st = sj_kvarn_st[0];
    return !(st.N > st.B && st.N - st.B > ubloan_geom_cap(rows));
}

bool llama_kv_cache::ubloan_resize(uint32_t rows) {
    if (ubloan_dec == 0) {
        return false;
    }
    rows = std::min(std::max(rows, ubloan_dec), ubloan_top);
    if (rows == ubloan_cur) {
        return true;
    }
    if (const char * why_not = ubloan_why_not()) {
        LLAMA_LOG_WARN("%s: [UBLOAN] the SJ-KVaRN ring cannot be resized now (%s)\n", __func__, why_not);
        return false;
    }
    auto & st = sj_kvarn_st[0];
    const uint32_t S       = sj_kvarn.sink;
    const uint32_t cap_old = sj_kvarn_cap;
    const uint32_t cap_new = ubloan_geom_cap(rows);
    if (ubloan_boot.k.empty()) {
        // the first resize leaves the boot tensors (sized for ubloan_dec rows): they stay allocated for the way back
        GGML_ASSERT(ubloan_cur == ubloan_dec);
        for (const auto & layer : layers) {
            ubloan_boot.k.push_back(layer.k);
            ubloan_boot.v.push_back(layer.v);
            ubloan_boot.ks.push_back(layer.k_stream[0]);
            ubloan_boot.vs.push_back(layer.v_stream[0]);
        }
        ubloan_extra_rows = sj_kvarn_kv_rows - S - cap_old;
    }
    const uint32_t extra   = ubloan_extra_rows;
    const uint32_t kv_rows = S + cap_new + extra;
    const uint32_t N       = st.N;
    // the unsealed rows [B, N) must stay exact; sealed rows below B stay in the ring only as far as it reaches
    if (N > st.B && N - st.B > cap_new) {
        LLAMA_LOG_WARN("%s: [UBLOAN] %u unsealed rows do not fit a %u-row ring; size unchanged\n", __func__, N - st.B, cap_new);
        return false;
    }
    const uint32_t lo_new = std::max({ st.ring_lo, S, N > cap_new ? N - cap_new : 0u });

    // the target tensors: the boot ones, or a new buffer for more rows
    ggml_context_ptr        nctx;
    ggml_backend_buffer_ptr nbuf;
    ubloan_tensors tgt;
    if (rows == ubloan_dec) {
        tgt = ubloan_boot;
    } else {
        ggml_init_params params = {
            /*.mem_size   =*/ (4*layers.size() + 4)*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        nctx.reset(ggml_init(params));
        if (!nctx) {
            return false;
        }
        for (const auto & layer : layers) {
            ggml_tensor * k = ggml_new_tensor_3d(nctx.get(), layer.k->type, layer.k->ne[0], kv_rows, 1);
            ggml_tensor * v = ggml_new_tensor_3d(nctx.get(), layer.v->type, layer.v->ne[0], kv_rows, 1);
            ggml_set_name(k, layer.k->name);
            ggml_set_name(v, layer.v->name);
            tgt.k.push_back(k);
            tgt.v.push_back(v);
            tgt.ks.push_back(ggml_view_2d(nctx.get(), k, k->ne[0], kv_rows, k->nb[1], 0));
            tgt.vs.push_back(ggml_view_2d(nctx.get(), v, v->ne[0], kv_rows, v->nb[1], 0));
        }
        nbuf.reset(ggml_backend_alloc_ctx_tensors_from_buft(nctx.get(), ggml_backend_buffer_get_type(layers[0].k->buffer)));
        if (!nbuf) {
            LLAMA_LOG_WARN("%s: [UBLOAN] no VRAM for a %u-row ring (%.1f MiB); size unchanged\n", __func__, cap_new,
                    ubloan_bytes(rows)/1048576.0);
            return false;
        }
        ggml_backend_buffer_clear(nbuf.get(), 0); // as at boot: no NaN in rows a masked attention reads
    }

    // the live rows: the sinks, the ring positions [lo_new, N) at their new rows, the appended F16 sink
    struct seg { uint32_t src, dst, n; };
    std::vector<seg> segs;
    if (S > 0) {
        segs.push_back({ 0, 0, S });
    }
    for (uint32_t p = lo_new; p < N;) {
        const uint32_t ro = S + (p - S) % cap_old;
        const uint32_t rn = S + (p - S) % cap_new;
        const uint32_t m  = std::min({ N - p, S + cap_old - ro, S + cap_new - rn });
        segs.push_back({ ro, rn, m });
        p += m;
    }
    if (extra > 0) {
        segs.push_back({ S + cap_old, S + cap_new, extra });
    }
    {
        constexpr size_t n_batch = 256; // copies per batch (one context of views)
        ggml_init_params params = {
            /*.mem_size   =*/ 2*n_batch*ggml_tensor_overhead(),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        std::vector<ggml_tensor *> srcs, dsts;
        ggml_context_ptr vctx;
        auto flush = [&]() {
            if (!srcs.empty()) {
                ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), srcs.size());
            }
            srcs.clear();
            dsts.clear();
            vctx.reset();
        };
        for (const auto & sg : segs) {
            for (size_t l = 0; l < layers.size(); ++l) {
                const std::pair<ggml_tensor *, ggml_tensor *> pairs[2] = { { layers[l].k, tgt.k[l] }, { layers[l].v, tgt.v[l] } };
                for (const auto & [src, out] : pairs) {
                    if (srcs.size() == n_batch) {
                        flush();
                    }
                    if (!vctx) {
                        vctx.reset(ggml_init(params));
                        GGML_ASSERT(vctx && "UBLOAN: no host memory for the copy views");
                    }
                    ggml_tensor * vs = ggml_view_2d(vctx.get(), src, src->ne[0], sg.n, src->nb[1], (size_t) sg.src*src->nb[1]);
                    ggml_tensor * vd = ggml_view_2d(vctx.get(), out, out->ne[0], sg.n, out->nb[1], (size_t) sg.dst*out->nb[1]);
                    ggml_backend_view_init(vs);
                    ggml_backend_view_init(vd);
                    srcs.push_back(vs);
                    dsts.push_back(vd);
                }
            }
        }
        flush();
    }

    // install; a previous grown buffer goes last (its rows were the source above)
    for (size_t l = 0; l < layers.size(); ++l) {
        layers[l].k = tgt.k[l];
        layers[l].v = tgt.v[l];
        layers[l].k_stream[0] = tgt.ks[l];
        layers[l].v_stream[0] = tgt.vs[l];
    }
    const uint32_t rows_old = ubloan_cur;
    std::swap(ubloan_ctx, nctx);
    std::swap(ubloan_buf, nbuf);
    nbuf.reset();
    nctx.reset();
    sj_kvarn_cap      = cap_new;
    sj_kvarn_kv_rows  = kv_rows;
    st.ring_lo        = lo_new;
    ubloan_cur        = rows;
    // the seal graphs hold the old K/V views
    sj_kvarn_maintenance_graphs.clear();
    b1_sj_graphs.clear();
    LLAMA_LOG_INFO("%s: [UBLOAN] SJ-KVaRN ring %u -> %u rows (ubatch rows %u -> %u), %u positions, ring from %u\n", __func__,
            cap_old, cap_new, rows_old, rows, N, lo_new);
    return true;
}

// ---- context side ----------------------------------------------------------------------------------------------------

#include "llama-context.h"
#include "llama-ink-stream.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-model.h"

#include <cstdlib>

bool llama_ubloan_wanted(uint32_t n_ubatch, uint32_t n_seq_max, uint32_t & rows); // also declared in llama-context.cpp

bool llama_ubloan_wanted(uint32_t n_ubatch, uint32_t n_seq_max, uint32_t & rows) {
    const char * e = getenv("LLAMA_UBLOAN");
    if (!(e && atoi(e) != 0) || n_seq_max != 1) {
        return false;
    }
    // the streamer and the cache loan give the VRAM for the prompt rows; SWA-GROW owns the window cache when on
    for (const char * off : { "LLAMA_INK_STREAM", "LLAMA_INK_CACHE_LOAN" }) {
        const char * v = getenv(off);
        if (v && strcmp(v, "0") == 0) {
            return false;
        }
    }
    const char * sg = getenv("LLAMA_INK_SWA_GROW");
    if (sg && atoi(sg) != 0) {
        return false;
    }
    const char * r = getenv("LLAMA_UBLOAN_ROWS");
    const long v = r && r[0] ? strtol(r, nullptr, 10) : 1024;
    rows = v >= 256 && v <= 65536 ? (uint32_t) GGML_PAD(v, 256) : 1024u;
    return rows < n_ubatch;
}

static llama_kv_cache_iswa * llama_ubloan_iswa(llama_memory_i * memory) {
    if (auto * hy = dynamic_cast<llama_memory_hybrid_iswa *>(memory)) {
        return hy->get_mem_attn();
    }
    return dynamic_cast<llama_kv_cache_iswa *>(memory);
}

uint32_t llama_context::ubloan_swa_cells(uint32_t rows) const {
    return GGML_PAD(std::min(ubloan_ctx_cells, model.hparams.n_swa + rows), 256);
}

void llama_context::ubloan_init() {
    if (cparams.ctx_type != LLAMA_CONTEXT_TYPE_DEFAULT || !memory || model.no_alloc()) {
        return;
    }
    llama_kv_cache_iswa * iswa = llama_ubloan_iswa(memory.get());
    llama_kv_cache * base = iswa ? iswa->get_base() : nullptr;
    if (!iswa) {
        // not managed here: a plain or hybrid SJ cache created at the decode rows goes back to -ub for good
        llama_kv_cache * kv = dynamic_cast<llama_kv_cache *>(memory.get());
        if (!kv) {
            if (auto * hy = dynamic_cast<llama_memory_hybrid *>(memory.get())) {
                kv = hy->get_mem_attn();
            }
        }
        if (kv && kv->ubloan_on()) {
            const bool ok = kv->ubloan_resize(kv->ubloan_rows_top());
            LLAMA_LOG_WARN("%s: [UBLOAN] LLAMA_UBLOAN=1 but this KV is not managed (Inkling iSWA only): off, ring %s -ub %u rows\n",
                    __func__, ok ? "back to" : "FAILED to grow to", kv->ubloan_rows_top());
            if (!ok) {
                throw std::runtime_error("[UBLOAN] an unmanaged SJ-KVaRN ring could not grow back to -ub");
            }
        }
        return;
    }
    if (!base || !base->ubloan_on()) {
        uint32_t rows = 0;
        if (base && base->is_sj_kvarn() && llama_ubloan_wanted(cparams.n_ubatch, cparams.n_seq_max, rows)) {
            LLAMA_LOG_WARN("%s: [UBLOAN] LLAMA_UBLOAN=1 but the KV config keeps -ub rows (seal grid 1, NOSEAL or several "
                    "streams; rows %u): off\n", __func__, rows);
        }
        return; // LLAMA_UBLOAN unset, or the cache was not created for it
    }
    const uint32_t dec = base->ubloan_rows_dec();
    const uint32_t top = base->ubloan_rows_top();
    ubloan_ctx_cells = base->get_size();
    llama_kv_cache * swa = iswa->get_swa();
    // the window first, whatever happens to the ring: a window left at the decode size must still grow with it
    const char * off = nullptr;
    bool win_stuck = false; // a decode-size window that cannot resize: every ubatch stays at the decode rows
    if (swa && !swa->is_sj_kvarn() && swa->get_size() != ubloan_swa_cells(top)) {
        if (swa->get_size() != ubloan_swa_cells(dec)) {
            off = "the window cache is not at the decode size";
            win_stuck = swa->get_size() < ubloan_swa_cells(top);
        } else if (const char * why_swa = swa->swa_resize_why_not()) {
            off = why_swa;
            win_stuck = true;
        } else {
            ubloan_swa = swa;
        }
    }
    if (!off && !ink_loan) {
        off = "the cache loan (CACHELOAN) is off";
    } else if (!off) {
        off = base->ubloan_why_not();
    }
    ubloan_sj    = base;
    ubloan_dec   = ubloan_cur = dec;
    ubloan_top   = top;
    if (off) {
        ubloan_off = true;
        if (win_stuck) {
            // the ring stays at the decode rows too; the decode() guard keeps every ubatch there
            ubloan_top = dec;
            LLAMA_LOG_WARN("%s: [UBLOAN] LLAMA_UBLOAN=1 but %s; ubatches are capped at %u rows\n", __func__, off, dec);
            return;
        }
        // the cache was created at the decode size: without the loan it grows now and stays at -ub
        LLAMA_LOG_WARN("%s: [UBLOAN] LLAMA_UBLOAN=1 but %s; the KV goes to -ub %u rows for good\n", __func__, off, top);
        if (!ubloan_set(top, "off")) {
            ubloan_top = ubloan_cur; // prompt ubatches stay at the size the KV holds
            LLAMA_LOG_WARN("%s: [UBLOAN] the KV stays at %u rows: prompt ubatches are capped there\n", __func__, ubloan_cur);
        }
        return;
    }
    const double ring_mib = (base->ubloan_bytes(top) - base->ubloan_bytes(dec))/1048576.0;
    const double win_mib  = ubloan_swa ? (double) (ubloan_swa_cells(top) - ubloan_swa_cells(dec))*ubloan_swa->swa_cell_bytes()/1048576.0 : 0.0;
    LLAMA_LOG_WARN("%s: [UBLOAN] on: KV ring + window at %u ubatch rows outside prompts, -ub %u inside them (%.0f MiB less KV in "
            "decode: SJ ring %.0f, window %.0f; grid %u); a streamed prompt grows them in the lent MoE cache (LLAMA_UBLOAN=0 = off)\n",
            __func__, dec, top, ring_mib + win_mib, ring_mib, win_mib, base->get_sj_kvarn_pos_grid());
}

bool llama_context::ubloan_set(uint32_t rows, const char * why) {
    if (!ubloan_sj) {
        return false;
    }
    rows = std::min(std::max(rows, ubloan_dec), ubloan_top);
    if (rows == ubloan_cur) {
        return true;
    }
    if (!prompt_warm_join()) { // a background expert refill never runs beside the realloc
        LLAMA_LOG_WARN("%s: [UBLOAN] the expert refill failed; KV size unchanged (%s)\n", __func__, why);
        return false;
    }
    if (!ubloan_sj->ubloan_can_resize(rows)) {
        return false; // a pending seal or too many unsealed rows: retried on a later call, no graph reset now
    }
    const int64_t t0 = ggml_time_us();
    ubloan_graphs_reset();

    const uint32_t from = ubloan_cur;
    const size_t   b0   = ubloan_sj->ubloan_bytes(from) + (ubloan_swa ? ubloan_swa->get_size()*ubloan_swa->swa_cell_bytes() : 0);
    // the window first on a grow (its cells are larger), the ring first on a shrink: a failure leaves both at `from`
    bool ok = true;
    if (rows > from) {
        ok = (!ubloan_swa || ubloan_swa->swa_resize(ubloan_swa_cells(rows))) && ubloan_sj->ubloan_resize(rows);
    } else {
        ok = ubloan_sj->ubloan_resize(rows) && (!ubloan_swa || ubloan_swa->swa_resize(ubloan_swa_cells(rows)));
    }
    if (!ok) {
        // back to one size for both (the smaller of the two is what every ubatch must fit)
        const uint32_t ring = ubloan_sj->ubloan_rows();
        if (ubloan_swa && ubloan_swa->get_size() != ubloan_swa_cells(ring)) {
            ubloan_swa->swa_resize(ubloan_swa_cells(ring));
        }
        const bool same = !ubloan_swa || ubloan_swa->get_size() == ubloan_swa_cells(ring);
        ubloan_cur = same ? ring : std::min(ring, from);
        if (!same) {
            ubloan_sj->ubloan_resize(ubloan_cur);
        }
    } else {
        ubloan_cur = rows;
    }
    const size_t b1 = ubloan_sj->ubloan_bytes(ubloan_cur) + (ubloan_swa ? ubloan_swa->get_size()*ubloan_swa->swa_cell_bytes() : 0);
    LLAMA_LOG_WARN("%s: [UBLOAN] KV %u -> %u ubatch rows (%s, %s%.0f MiB; SJ ring %u rows, window %u cells) in %.1f ms%s\n", __func__,
            from, ubloan_cur, why, b1 >= b0 ? "+" : "-", (b1 >= b0 ? b1 - b0 : b0 - b1)/1048576.0, ubloan_sj->get_sj_kvarn_capacity(),
            ubloan_swa ? ubloan_swa->get_size() : 0u, (ggml_time_us() - t0)/1000.0, ok ? "" : ": FAILED, size kept");
    return ok;
}

bool llama_context::ubloan_fit(uint32_t rows, const char * why) {
    if (!ubloan_sj || rows <= ubloan_cur) {
        return true;
    }
    return ubloan_set(std::min(ubloan_top, (uint32_t) GGML_PAD(rows, 256)), why) && ubloan_cur >= rows;
}

void llama_context::ubloan_release(const char * why) {
    if (ubloan_sj && !ubloan_off && ubloan_cur > ubloan_dec) {
        ubloan_set(ubloan_dec, why);
    }
}

bool llama_context::ubloan_full(const char * why) {
    if (!ubloan_sj || ubloan_cur >= ubloan_top) {
        return true;
    }
    // as SWA-GROW: while the cache holds the loan the VRAM for -ub rows is in it, so the loan goes back first
    if (ink_loan_grown && !(ink_stream && ink_stream->armed())) {
        prompt_warm_join(); // the refill thread never runs beside the shrink
        ink_loan_shrink(why);
        ubloan_regrow = true; // the next call outside a streamed prompt refills the loan (prompt_buffers_resize)
    }
    return ubloan_set(ubloan_top, why);
}

size_t llama_context::ubloan_grow_bytes(uint32_t rows) const {
    if (!ubloan_sj || ubloan_off || rows <= ubloan_cur) {
        return 0;
    }
    rows = std::min(ubloan_top, (uint32_t) GGML_PAD(rows, 256));
    // from the decode size the ring is a new buffer beside the boot tensors (kept for the way back): all of it
    size_t b = ubloan_cur == ubloan_dec ? ubloan_sj->ubloan_bytes(rows) : ubloan_sj->ubloan_bytes(rows) - ubloan_sj->ubloan_bytes(ubloan_cur);
    if (ubloan_swa && ubloan_swa_cells(rows) > ubloan_swa->get_size()) {
        b += size_t(ubloan_swa_cells(rows) - ubloan_swa->get_size())*ubloan_swa->swa_cell_bytes();
    }
    return b;
}

uint32_t llama_context::ubloan_outputs_max() const {
    // only for streamed prompts of a plain text context: an embeddings or MTP context reads every row
    const bool tight = ubloan_sj && !ubloan_off && !ubloan_out_full && ink_stream && ink_stream->armed() &&
            !cparams.embeddings && !cparams.embeddings_nextn;
    return tight ? std::min(cparams.n_outputs_max, std::max(1u, cparams.n_seq_max)) : cparams.n_outputs_max;
}

void llama_context::ubloan_graphs_reset() {
    synchronize();
    // the CUDA graphs and the reused graphs hold the old K/V tensors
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
    for (auto & res : gf_res_vg) { // VGRAPH results hold K/V views too
        res.reset();
    }
    gf_res_prev_active = nullptr;
    sched_need_reserve = true;
}
