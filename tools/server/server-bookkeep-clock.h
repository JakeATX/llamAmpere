#pragma once

// fork HOSTCPU-2: LLAMA_BOOKKEEP_TIMING=1 (default off) attributes the host bookkeeping of one speculative
// round to the target and draft context counters (llama_perf_bookkeep_context), per draft width, outside the
// draft call and the verify decode. Diagnostic only: off = no snapshot, no clock read, no log line.
// Server phase times themselves come from LLAMA_HOSTPROF (srv.* scopes) and LLAMA_SPEC_OTHER_SPLIT.

#include "common.h"
#include "llama.h"
#include "src/llama-ext.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

struct server_bookkeep_clock {
    static constexpr size_t N_FIELD = 24;
    using context_times = std::array<std::array<uint64_t, N_FIELD>, 2>;

    static bool enabled() {
        static const bool on = [] {
            const char * e = getenv("LLAMA_BOOKKEEP_TIMING");
            return e && atoi(e) != 0;
        }();
        return on;
    }

    std::array<const llama_context *, 2> contexts = {};
    bool armed = false;
    bool excluding = false;
    bool draft_shared = false; // draft context shares the target bucket: no separate draft row
    context_times cursor = {}, excluded = {}, exclude_from = {};
    std::vector<context_times> by_width;

    context_times snapshot() const {
        context_times result = {};
        for (size_t c = 0; c < contexts.size(); ++c) {
            if (!contexts[c]) {
                continue;
            }
            const auto p = llama_perf_bookkeep_context(contexts[c]);
            result[c] = { p.sync_calls, p.sync_host_us, p.copy_calls, p.copy_bytes,
                          p.copy_host_us, p.release_calls, p.release_host_us,
                          p.memory_init_layout_host_us, p.graph_prepare_host_us,
                          p.set_inputs_host_us, p.peer_sync_host_us, p.graph_submit_host_us,
                          p.graph_rebuild_calls, p.graph_reuse_calls };
            for (size_t i = 0; i < 10; ++i) {
                result[c][14 + i] = p.backend_submit[i];
            }
        }
        return result;
    }

    // a round starts at the previous accept event of this slot
    void start(const llama_context * tgt, const llama_context * dft) {
        if (!enabled()) {
            return;
        }
        // a draft context in the target's counter bucket (any non-MTP drafter) would only repeat the
        // target totals: drop it, so its work shows inside the target row (draft_shared says so)
        draft_shared = tgt && dft && llama_perf_bookkeep_context(dft).bucket == llama_perf_bookkeep_context(tgt).bucket;
        contexts  = { tgt, draft_shared ? nullptr : dft };
        armed     = true;
        excluding = false;
        cursor    = snapshot();
        excluded  = {};
    }

    // the draft call and the verify decode are left out (their cost has its own columns)
    void exclude_begin() {
        if (armed && !excluding) {
            excluding    = true;
            exclude_from = snapshot();
        }
    }

    void exclude_end() {
        if (armed && excluding) {
            excluding = false;
            const auto now = snapshot();
            for (size_t c = 0; c < now.size(); ++c) {
                for (size_t i = 0; i < N_FIELD; ++i) {
                    excluded[c][i] += now[c][i] - exclude_from[c][i];
                }
            }
        }
    }

    void finish(size_t width) {
        if (!armed) {
            return;
        }
        exclude_end();
        const auto now = snapshot();
        if (by_width.size() <= width) {
            by_width.resize(width + 1);
        }
        for (size_t c = 0; c < now.size(); ++c) {
            for (size_t i = 0; i < N_FIELD; ++i) {
                by_width[width][c][i] += now[c][i] - cursor[c][i] - excluded[c][i];
            }
        }
        armed = false;
    }

    std::string context_summary(size_t width, size_t c, uint64_t rounds) const {
        const auto & p = by_width[width][c];
        return string_format("sync %.3f calls/round %.4f ms/round, nextn_copy %.3f calls/round %.0f bytes/round %.4f ms/round, reclaim %.3f calls/round %.4f ms/round",
                p[0] / double(rounds), p[1] / (1000.0 * rounds), p[2] / double(rounds),
                p[3] / double(rounds), p[4] / (1000.0 * rounds), p[5] / double(rounds), p[6] / (1000.0 * rounds));
    }

    std::string context_detail_summary(size_t width, size_t c, uint64_t rounds) const {
        const auto & p = by_width[width][c];
        return string_format("memory_init_layout %.4f ms/round, graph_prepare %.4f ms/round, set_inputs %.4f ms/round, peer_sync %.4f ms/round, graph_submit %.4f ms/round, graph_rebuild %.3f calls/round, graph_reuse %.3f calls/round, backend_session %.4f ms/round, backend_transition %.4f ms/round, backend_input_copy %.4f ms/round, backend_user_input_sync_nested %.4f ms/round, backend_cpu_compute %.4f ms/round, backend_gpu_submit %.4f ms/round, backend_other_compute %.4f ms/round, backend_cpu_splits %.3f calls/round, backend_gpu_splits %.3f calls/round, backend_other_splits %.3f calls/round",
                p[7] / (1000.0 * rounds), p[8] / (1000.0 * rounds), p[9] / (1000.0 * rounds),
                p[10] / (1000.0 * rounds), p[11] / (1000.0 * rounds),
                p[12] / double(rounds), p[13] / double(rounds),
                p[14] / (1000.0 * rounds), p[15] / (1000.0 * rounds), p[16] / (1000.0 * rounds),
                p[17] / (1000.0 * rounds), p[18] / (1000.0 * rounds), p[19] / (1000.0 * rounds), p[20] / (1000.0 * rounds),
                p[21] / double(rounds), p[22] / double(rounds), p[23] / double(rounds));
    }
};
