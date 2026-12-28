// fork (INKKV, debug): LLAMA_INKKV_SWA_CHECK=1 verifies every sliding-window attention mask against the cell positions.
// Off by default; with the env unset the one call site returns at once and nothing else here runs.
//
// For each query row (sequence s, position p) the mask must show exactly one cell for every key position q <= p that is
// inside the window (or an attention sink), every visible cell must carry s, and nothing else may be visible:
//   missing  an expected position has no visible cell (a cell evicted or reused while a row still needs it)
//   foreign  a visible cell is empty or belongs to another sequence
//   future   a visible cell is ahead of the row
//   outside  a visible cell is behind the window
//   dup      two visible cells hold the same position
// Log lines: "SWA CHECK FAIL ..." per bad row (the first 50), "SWA CHECK rows N bad M" as a running total, with
// ", cannot check K" behind it when K rows had a mask in a form this check cannot read (they are never counted as bad).
// A mask sent as a position descriptor (LLAMA_KQ_POSMASK, the default) is expanded on the host and that copy is checked:
// this covers the descriptor, not its expansion on the card.
// A context that reads the cache of another one and writes no cells (an MTP drafter) asks for positions the cache does
// not hold yet: only what the sequence has is expected there, and such rows are counted as "ahead of the cache",
// with how far ahead they were and how many of them miss anything else (those are bad as well). A context with cells of
// its own must hold every position up to the row's own one: there a missing newest cell is bad like any other.

#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-hparams.h"
#include "llama-pos-mask.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

void llama_kv_cache::check_swa_mask(const ggml_tensor * dst, const llama_ubatch * ubatch) const {
    static const bool on = [] {
        const char * e = getenv("LLAMA_INKKV_SWA_CHECK");
        return e && *e && atoi(e) != 0;
    }();
    if (!on || dst == nullptr || ubatch == nullptr || ubatch->n_tokens == 0) {
        return;
    }
    if (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED) {
        return; // causal windows only
    }

    static std::atomic<int64_t> n_rows_checked{0}, n_bad{0}, n_last{0}, n_unread{0}, n_ahead{0}, n_ahead_bad{0};
    static std::atomic<int>     n_ahead_far{0}; // most positions between a row and the newest cell of its sequence
    static std::atomic<int>     n_skipped{0};

    const bool    packed   = dst->type == GGML_TYPE_I32;
    const int64_t n_kv     = packed ? dst->op_params[0] : dst->ne[0];
    const int64_t n_strm   = dst->ne[3];
    const int64_t n_tokens = ubatch->n_tokens;
    if (n_strm < 1 || dst->ne[2] != 1 || dst->ne[1]*n_strm != n_tokens ||
            (!packed && dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32)) {
        n_unread += n_tokens;
        if (n_skipped.fetch_add(1) < 3) {
            LLAMA_LOG_WARN("%s: SWA CHECK: mask [%lld, %lld, %lld, %lld] for %lld tokens is not covered\n", __func__,
                    (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3], (long long) n_tokens);
        }
        return;
    }

    // a deferred mask (filled on the device) has only its visible intervals per row on the host
    std::vector<int32_t> n_visible;
    std::vector<ggml_gpu_mask_row> gm_rows;
    int64_t n_kv_deferred = 0;
    const bool deferred_gm = llama_gpu_mask_deferred_get(dst, gm_rows, &n_kv_deferred);
    const bool deferred    = !deferred_gm && llama_kq_mask_deferred_get(dst, n_visible, &n_kv_deferred);
    if ((deferred_gm && (int64_t) gm_rows.size() != n_tokens) ||
            (deferred && (int64_t) n_visible.size() != n_tokens)) {
        n_unread += n_tokens;
        return;
    }

    // a position descriptor leaves the host tensor unfilled: expand it into a copy, the record stays for the device
    const char * mask_data = (const char *) dst->data;
    std::vector<char> expanded;
    std::vector<int32_t> pm_desc;
    ggml_pos_mask_params pm = {};
    if (llama_pos_mask_deferred_get(dst, pm, pm_desc)) {
        if (n_strm != 1 || pm.n_rows != n_tokens || pm.n_kv != n_kv) {
            n_unread += n_tokens;
            if (n_skipped.fetch_add(1) < 3) {
                LLAMA_LOG_WARN("%s: SWA CHECK: cannot check a position descriptor of %d rows x %d cells for %lld tokens x %lld cells\n", __func__,
                        (int) pm.n_rows, (int) pm.n_kv, (long long) n_tokens, (long long) n_kv);
            }
            return;
        }
        expanded.resize(ggml_nbytes(dst));
        ggml_pos_mask_fill_host(pm, pm_desc.data(), expanded.data(), (int) ggml_type_size(dst->type), packed);
        mask_data = expanded.data();
    }

    const llama_pos sink = (llama_pos) n_swa_sink;
    std::vector<int32_t> seen;      // per position of the window, from lo
    std::vector<int32_t> seen_sink; // per sink position

    for (int64_t r = 0; r < n_tokens; ++r) {
        const llama_seq_id seq = ubatch->seq_id[r][0];
        const llama_pos    p   = ubatch->pos[r];
        if (p < 0) {
            continue;
        }
        // the cells behind this row's columns: its sequence's stream (one stream when the cache is unified)
        const auto & cells = v_cells[seq_to_stream[seq]];
        const char * row   = mask_data + r*dst->nb[1];

        auto visible = [&](int64_t j) -> bool {
            if (deferred_gm) {
                return ggml_gpu_mask_cell_visible(gm_rows[r], j);
            }
            if (deferred) {
                return j < n_visible[r];
            }
            if (packed) {
                return (((const uint32_t *) row)[j >> 5] >> (j & 31)) & 1u;
            }
            if (dst->type == GGML_TYPE_F16) {
                return !std::isinf(ggml_fp16_to_fp32(((const ggml_fp16_t *) row)[j]));
            }
            return !std::isinf(((const float *) row)[j]);
        };

        // the lowest window position this row must see
        llama_pos lo = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
        lo = std::max(lo, sink);
        const llama_pos n_sink = std::min(sink, p + 1);
        seen.assign(p >= lo ? (size_t) (p - lo + 1) : 0, 0);
        seen_sink.assign((size_t) n_sink, 0);

        int64_t foreign = 0, future = 0, outside = 0, dup = 0, missing = 0;
        const int64_t n_cols = std::min<int64_t>(n_kv, cells.size());
        for (int64_t j = 0; j < n_cols; ++j) {
            if (!visible(j)) {
                continue;
            }
            if (cells.is_empty(j) || !cells.seq_has(j, seq)) {
                ++foreign;
                continue;
            }
            const llama_pos q = cells.pos_get(j);
            if (q > p) {
                ++future;
            } else if (q < sink) {
                dup += seen_sink[q]++ ? 1 : 0;
            } else if (q < lo || llama_hparams::is_masked_swa(n_swa, swa_type, q, p)) {
                ++outside;
            } else {
                dup += seen[q - lo]++ ? 1 : 0;
            }
        }

        llama_pos q_miss = -1;
        for (llama_pos q = 0; q < n_sink; ++q) {
            if (!seen_sink[q]) {
                ++missing;
                q_miss = q_miss < 0 ? q : q_miss;
            }
        }
        const llama_pos p_max = cells.seq_pos_max(seq);
        const bool ahead = other != nullptr && p > p_max;
        const llama_pos p_have = ahead ? p_max : p;
        if (ahead) {
            ++n_ahead;
            n_ahead_far = std::max(n_ahead_far.load(), (int) (p - p_max));
        }
        for (size_t k = 0; k < seen.size(); ++k) {
            if (!seen[k] && lo + (llama_pos) k <= p_have) {
                ++missing;
                q_miss = q_miss < 0 ? lo + (llama_pos) k : q_miss;
            }
        }

        ++n_rows_checked;
        if (foreign || future || outside || dup || missing) {
            n_ahead_bad += ahead;
            if (n_bad.fetch_add(1) < 50) {
                // where the first missing position is: its cell (-1 = no cell holds it), and whether that cell is a
                // column of this mask and visible (-1 = beyond n_kv)
                int64_t j_miss = -1;
                int     v_miss = -1;
                if (q_miss >= 0) {
                    for (const auto & pc : cells.seq_pos_get(seq)) {
                        if (pc.first == q_miss) {
                            j_miss = pc.second;
                            break;
                        }
                    }
                    if (j_miss >= 0 && j_miss < n_cols) {
                        v_miss = visible(j_miss) ? 1 : 0;
                    }
                }
                LLAMA_LOG_ERROR("%s: SWA CHECK FAIL seq %d pos %d row %lld: foreign %lld future %lld outside %lld dup %lld missing %lld "
                        "(n_kv %lld, streams %lld, deferred %d); first missing pos %d cell %lld visible %d; seq pos [%d, %d], %u cells\n",
                        __func__, seq, p, (long long) r, (long long) foreign, (long long) future, (long long) outside, (long long) dup,
                        (long long) missing, (long long) n_kv, (long long) n_strm, (int) deferred, q_miss, (long long) j_miss, v_miss,
                        cells.seq_pos_min(seq), cells.seq_pos_max(seq), cells.size());
            }
        }
    }

    const int64_t n = n_rows_checked.load();
    const int64_t l = n_last.load();
    if (l == 0 || n - l >= 4096) {
        n_last = n;
        const int64_t u = n_unread.load();
        const int64_t a = n_ahead.load();
        LLAMA_LOG_INFO("%s: SWA CHECK rows %lld bad %lld%s%s\n", __func__, (long long) n, (long long) n_bad.load(),
                u > 0 ? (", cannot check " + std::to_string(u)).c_str() : "", a > 0 ? (", ahead of the cache " + std::to_string(a) + " (at most " + std::to_string(n_ahead_far.load()) +
                " positions), of them bad " + std::to_string(n_ahead_bad.load())).c_str() : "");
    }
}
