// fork (WIN0LOAN, Jake 12-04): the MTP drafter's KV window is lent device memory nobody else uses and gives it back.
// Context first: the fit and the boot size count the floor window only (the 24dense preset's 4096 ring), so the
// drafter never costs the user context. After boot, before each target decode (the draft context is idle then),
// dloan_tick() grows the draft window cache's cells into free device memory above a keep line while the cells limit
// the window (llama-kv-dwin.cpp picks the window the cells hold before every batch), and gives cells back toward the
// floor when free memory drops under half the keep line (another allocation took it: the ub ladder, the elastic KV
// records, another process). dloan_give_back() is the direct call for a cache that needs the memory now.
// Env (read once): LLAMA_DRAFT_LOAN_KEEP_MIB (default 1024: free memory the loan never takes),
// LLAMA_DRAFT_LOAN_STEP (default 16384: positions of look-ahead per sequence when it grows).
// LLAMA_DRAFT_LOAN_TEST_CYCLE=N (tests only, default 0 = off): every N-th tick gives the whole loan back to the floor,
// so an identity run exercises the shrink and the regrow on live cells.
// Gated by --spec-draft-window-max N / LLAMA_ARG_SPEC_DRAFT_WINDOW_MAX (0 = off, default: no ceiling above the floor).

#include "llama-context.h"

#include "llama-impl.h"
#include "llama-kv-cache.h"

#include <algorithm>
#include <cstdlib>

static size_t dloan_dev_free(ggml_backend_dev_t dev) {
    size_t free = 0, total = 0;
    if (dev) {
        ggml_backend_dev_memory(dev, &free, &total);
    }
    return free;
}

void llama_context::dloan_init() {
    auto * kv = dynamic_cast<llama_kv_cache *>(memory.get());
    if (kv == nullptr || !kv->dwin_on()) {
        LLAMA_LOG_WARN("%s: [DLOAN] the draft cache has no movable window: the draft window stays at its floor\n", __func__);
        return;
    }
    if (const char * no = kv->swa_resize_why_not()) {
        LLAMA_LOG_WARN("%s: [DLOAN] the draft window cache cannot be resized (%s): the window moves only inside its "
                "%u boot cells\n", __func__, no, kv->get_size());
        return;
    }
    if (kv->dwin_device() == nullptr) {
        LLAMA_LOG_WARN("%s: [DLOAN] the draft window cache is not on a GPU: no loan\n", __func__);
        return;
    }
    if (compute_peer == nullptr) {
        // the tick runs from the target's decode through the shared-compute link (LLAMA_SHARED_COMPUTE=0 cuts it)
        LLAMA_LOG_WARN("%s: [DLOAN] the draft context shares no compute with its target: no loan (the window moves only "
                "inside its %u boot cells)\n", __func__, kv->get_size());
        return;
    }
    const char * k = getenv("LLAMA_DRAFT_LOAN_KEEP_MIB");
    const char * s = getenv("LLAMA_DRAFT_LOAN_STEP");
    dloan_keep = (size_t) std::max(64l, k && k[0] ? strtol(k, nullptr, 10) : 1024l) << 20;
    dloan_step = (uint32_t) std::max(1024l, s && s[0] ? strtol(s, nullptr, 10) : 16384l);
    dloan_kv   = kv;
    LLAMA_LOG_WARN("%s: [DLOAN] on: draft window %u..%u, cells %u..%u (%.1f..%.1f MiB), keep %.0f MiB free, look-ahead %u "
            "positions per sequence (--spec-draft-window-max 0 off)\n", __func__, kv->dwin_floor_window(), kv->dwin_max_window(),
            kv->dwin_cells_floor(), kv->dwin_cells_max(), kv->dwin_cells_floor()*(double) kv->swa_cell_bytes()/1048576.0,
            kv->dwin_cells_max()*(double) kv->swa_cell_bytes()/1048576.0, dloan_keep/1048576.0, dloan_step);
}

bool llama_context::dloan_resize(uint32_t cells, const char * why) {
    llama_kv_cache * kv = dloan_kv;
    if (kv == nullptr) {
        return false;
    }
    const uint32_t cur = kv->get_size();
    cells = std::min(kv->dwin_cells_max(), std::max(kv->dwin_cells_floor(), cells));
    if (cells != kv->dwin_cells_max()) {
        cells = std::max(kv->dwin_cells_floor(), cells/256*256);
    }
    if (cells == cur) {
        return true;
    }
    if (const char * no = kv->swa_resize_why_not()) {
        LLAMA_LOG_DEBUG("%s: [DLOAN] resize %u -> %u skipped: %s\n", __func__, cur, cells, no);
        return false; // e.g. a lent KV tail or a pending shift: the next tick tries again
    }
    if (mtp_pipe.pending) {
        // LLAMA_MTP_PIPELINE: a queued draft step still reads the K/V a resize would free; the next tick tries again
        LLAMA_LOG_DEBUG("%s: [DLOAN] resize %u -> %u skipped: a pipelined draft step is pending\n", __func__, cur, cells);
        return false;
    }
    const int64_t  t0 = ggml_time_us();
    const uint32_t w0 = kv->dwin_window();
    if (cells < cur) {
        // the window first: the cells it masks are the ones the shrink may drop
        kv->dwin_apply({}, why, cells);
    }
    ubloan_graphs_reset(); // sync + CUDA graphs + reused graph results hold the old K/V
    const bool ok = kv->swa_resize(cells);
    kv->dwin_apply({}, why);
    const double cb = (double) kv->swa_cell_bytes();
    if (ok) {
        (cells > cur ? dloan_grows : dloan_shrinks)++;
    }
    LLAMA_LOG_WARN("%s: [DLOAN] draft cells %u -> %u (%.1f -> %.1f MiB), window %u -> %u, longest sequence %u, %s, %.1f ms%s\n",
            __func__, cur, kv->get_size(), cur*cb/1048576.0, kv->get_size()*cb/1048576.0, w0, kv->dwin_window(),
            kv->dwin_longest(), why, (ggml_time_us() - t0)/1000.0,
            ok ? "" : " (resize refused, size kept: e.g. masked cells shared by several sequences hold the live count up)");
    return ok;
}

size_t llama_context::dloan_give_back(size_t bytes, const char * why) {
    llama_kv_cache * kv = dloan_kv;
    if (kv == nullptr || bytes == 0) {
        return 0;
    }
    const uint32_t cur = kv->get_size();
    if (cur <= kv->dwin_cells_floor()) {
        return 0;
    }
    const size_t   cb   = std::max<size_t>(1, kv->swa_cell_bytes());
    const uint64_t drop = (bytes + cb - 1)/cb + 255; // whole 256-cell steps
    const uint32_t want = drop >= cur ? kv->dwin_cells_floor() : (uint32_t) std::max<uint64_t>(kv->dwin_cells_floor(), cur - drop);
    if (!dloan_resize(want, why)) {
        return 0;
    }
    return (size_t) (cur - kv->get_size())*cb;
}

void llama_context::dloan_tick(bool allow_grow) {
    llama_kv_cache * kv = dloan_kv;
    if (kv == nullptr) {
        return;
    }
    static const long test_cycle = [] { const char * e = getenv("LLAMA_DRAFT_LOAN_TEST_CYCLE"); return e && e[0] ? strtol(e, nullptr, 10) : 0l; }();
    static const int64_t poll_us = [] {
        const char * e = getenv("LLAMA_DLOAN_POLL_MS");
        if (e != nullptr && e[0] != '\0') {
            return std::max<int64_t>(0, strtoll(e, nullptr, 10)) * 1000;
        }
        return ggml_defaults_legacy() ? (int64_t) 0 : (int64_t) 250000;
    }();
    const uint32_t cur       = kv->get_size();
    const uint32_t floor_c   = kv->dwin_cells_floor();
    const int64_t  now       = ggml_time_us();
    const bool     want_grow = allow_grow && (now - dloan_last_us >= 1000000);
    if (test_cycle == 0) {
        // Avoid calling cudaMemGetInfo (~18 us) on every verify round when neither a grow window nor a
        // periodic external-pressure shrink check is due (internal callers use dloan_give_back directly).
        const bool want_shrink = (cur > floor_c) && (poll_us == 0 || dloan_check_last_us == 0 || (now - dloan_check_last_us) >= poll_us);
        if (!want_grow && !want_shrink) {
            return;
        }
    }
    dloan_check_last_us = now;
    const size_t free = dloan_dev_free(kv->dwin_device());
    const size_t cb   = std::max<size_t>(1, kv->swa_cell_bytes());
    // give back: something else took memory and the device is under half the keep line
    if (free < dloan_keep/2 && cur > floor_c) {
        dloan_give_back(dloan_keep - free, "device memory short");
        return;
    }
    if (test_cycle > 0 && ++dloan_ticks % (uint64_t) test_cycle == 0 && cur > floor_c) {
        dloan_resize(floor_c, "test cycle (LLAMA_DRAFT_LOAN_TEST_CYCLE)");
        dloan_last_us = 0; // the next tick may grow again at once
        return;
    }
    // fork (ELASTICMEM): do not grow the draft window while the elastic KV pool is map-capped
    if (!want_grow) {
        return;
    }
    // grow: at most once a second, while the cells (not the ceiling) limit the window within a quarter step
    dloan_last_us = now;
    if (cur >= kv->dwin_cells_max() || kv->dwin_need(kv->dwin_max_window(), {}, dloan_step/4) <= cur) {
        return;
    }
    const uint64_t want  = std::min<uint64_t>(kv->dwin_cells_max(), kv->dwin_need(kv->dwin_max_window(), {}, dloan_step));
    const uint64_t avail = free > dloan_keep ? (free - dloan_keep)/cb : 0;
    const uint64_t next  = std::min<uint64_t>(want, (uint64_t) cur + avail);
    if (next < (uint64_t) cur + 4096 && next < want) {
        return; // less than 4096 cells of room: not worth a graph reset
    }
    if (next > cur) {
        dloan_resize((uint32_t) next, "free device memory");
    }
}
