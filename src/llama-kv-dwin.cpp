// fork (WIN0LOAN): the MTP draft window of a multi-sequence unified draft cache moves between a floor and a ceiling.
// The fit and the boot size count only the floor window (the preset's 4096 ring), so the drafter never costs the user
// context. The context's draft loan (llama-context.cpp, draft_loan_*) grows the cache's cells into device memory nobody
// else uses and gives them back; this file only picks the window that the cells hold now: before every batch is placed,
// the largest window in [floor, ceiling] that fits the cells with every live sequence plus its new tokens.
// A smaller window only masks cells (find_slot reuses masked cells), so a window step down needs no copy; a step up
// lets later positions stay longer (positions already dropped stay dropped). The drafter changes only the speed:
// the target's output and the verify rule do not depend on the window.

#include "llama-kv-cache.h"

#include "llama-impl.h"

#include <algorithm>

void llama_kv_cache::dwin_init(uint32_t floor, uint32_t max, uint32_t slack, uint32_t cap_max) {
    if (floor == 0 || max <= floor || n_stream != 1 || n_seq_max < 2 || swa_type != LLAMA_SWA_TYPE_STANDARD ||
            sj_kvarn.enabled()) {
        LLAMA_LOG_WARN("%s: [DLOAN] not a multi-sequence unified plain window cache: the draft window stays %u\n", __func__, n_swa);
        return;
    }
    dwin_floor     = floor;
    dwin_max       = max;
    dwin_slack     = slack;
    dwin_cap_floor = get_size();
    dwin_cap_max   = std::max(cap_max, dwin_cap_floor);
    dwin_logged    = n_swa;
    LLAMA_LOG_INFO("%s: [DLOAN] draft window %u..%u (floor = fit and boot size, %u cells; up to %u cells as memory allows)\n",
            __func__, dwin_floor, dwin_max, dwin_cap_floor, dwin_cap_max);
}

uint64_t llama_kv_cache::dwin_need(uint32_t W, const std::vector<uint32_t> & n_new, uint32_t extra_per_seq) const {
    const auto & cells = v_cells[0];
    const uint64_t sink = n_swa_sink;
    uint64_t need = dwin_slack;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        const llama_pos pmax = cells.seq_pos_max((llama_seq_id) s);
        const uint64_t add = (s < n_new.size() ? n_new[s] : 0);
        uint64_t len = (pmax >= 0 ? (uint64_t) pmax + 1 : 0) + add;
        if (len == 0) {
            continue;
        }
        len += extra_per_seq;
        // sinks + the window of positions above them (live cells of a trimmed sequence are fewer: this over-counts)
        need += std::min(len, sink) + std::min<uint64_t>(len > sink ? len - sink : 0, W);
    }
    return need;
}

uint32_t llama_kv_cache::dwin_fit(uint32_t n_cells, const std::vector<uint32_t> & n_new, uint32_t extra_per_seq) const {
    if (!dwin_on()) {
        return n_swa;
    }
    if (dwin_need(dwin_max, n_new, extra_per_seq) <= n_cells) {
        return dwin_max;
    }
    if (dwin_need(dwin_floor, n_new, extra_per_seq) > n_cells) {
        return dwin_floor; // as at boot: the floor ring is all there is
    }
    // need() grows with W: the largest W in [floor, max) that fits; 256-position steps keep the log quiet
    uint32_t lo = dwin_floor, hi = dwin_max;
    while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo)/2;
        if (dwin_need(mid, n_new, extra_per_seq) <= n_cells) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    return std::max(dwin_floor, lo/256*256);
}

uint32_t llama_kv_cache::dwin_longest() const {
    const auto & cells = v_cells[0];
    uint32_t res = 0;
    for (uint32_t s = 0; s < n_seq_max; ++s) {
        res = std::max<uint32_t>(res, (uint32_t) (cells.seq_pos_max((llama_seq_id) s) + 1));
    }
    return res;
}

ggml_backend_dev_t llama_kv_cache::dwin_device() const {
    if (ctxs_bufs.bufs.empty() || !ctxs_bufs.bufs[0].second || ggml_backend_buffer_is_host(ctxs_bufs.bufs[0].second.get())) {
        return nullptr;
    }
    return ggml_backend_buft_get_device(ggml_backend_buffer_get_type(ctxs_bufs.bufs[0].second.get()));
}

uint32_t llama_kv_cache::dwin_apply(const std::vector<uint32_t> & n_new, const char * why, uint32_t n_cells) {
    if (!dwin_on()) {
        return n_swa;
    }
    const uint32_t W = dwin_fit(n_cells ? n_cells : get_size(), n_new);
    if (W != n_swa) {
        // a log line when the window halves or doubles against the last logged value (and every floor/ceiling hit)
        const bool log = W >= 2*dwin_logged || 2*W <= dwin_logged || W == dwin_floor || W == dwin_max;
        if (log && W != dwin_logged) {
            LLAMA_LOG_INFO("%s: [DLOAN] draft window %u -> %u (%u cells, longest sequence %u, %s)\n", __func__, n_swa, W,
                    n_cells ? n_cells : get_size(), dwin_longest(), why);
            dwin_logged = W;
        }
        n_swa = W;
    }
    return W;
}
