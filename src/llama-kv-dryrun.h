#pragma once

// fork (INKKV shared SWA staging): which cells a dry run of apply_ubatch() changes besides the ones the ubatch writes.
//
// llama_kv_cache::prepare() places every ubatch of a batch on the cells (find_slot + apply_ubatch) and then puts the
// cells back. It saves and restores only the cells a ubatch writes. apply_ubatch() also purges, for every sequence that
// lost a cell at position P to the ubatch, all of its cells at positions <= P (above the attention sinks), so that
// [pos_min, pos_max] stays without gaps. In a ring those cells are the ones just written. With first-fit placement in a
// pool shared by several sequences they can sit anywhere, the dry run does not put them back, and an EARLIER ubatch of
// the same batch then runs without positions that are still inside its window (mask holes).
//
// llama_kv_cells_purge_extra() lists those cells before the ubatch is applied, so the dry run can save and restore
// them as well.

#include "llama-kv-cells.h"

#include <algorithm>
#include <vector>

// cells:  one stream of the cache, before the ubatch is applied
// idxs:   the cells the ubatch writes in this stream (find_slot)
// sink:   positions below it are never purged (n_swa_sink)
// out:    the cells outside idxs that apply_ubatch() purges, ascending and without repeats
static inline void llama_kv_cells_purge_extra(
        const llama_kv_cells & cells,
        const std::vector<uint32_t> & idxs,
        llama_pos sink,
        std::vector<uint32_t> & out) {
    out.clear();

    // the highest position each sequence loses to the ubatch, as apply_ubatch: every owner of an occupied target
    // (one owner, or several when an SWA-masked shared prefix cell is reused, upstream #32309)
    llama_pos pos_max_rm[LLAMA_MAX_SEQ];
    std::fill(pos_max_rm, pos_max_rm + LLAMA_MAX_SEQ, -1);
    bool any = false;
    for (const uint32_t idx : idxs) {
        if (cells.is_empty(idx)) {
            continue;
        }
        const auto & owners = cells.seq_get_all(idx);
        for (llama_seq_id seq = 0; seq < LLAMA_MAX_SEQ; ++seq) {
            if (owners.test(seq)) {
                pos_max_rm[seq] = std::max(pos_max_rm[seq], cells.pos_get(idx));
                any = true;
            }
        }
    }
    if (!any) {
        return;
    }

    std::vector<uint32_t> written = idxs;
    std::sort(written.begin(), written.end());

    for (llama_seq_id seq = 0; seq < LLAMA_MAX_SEQ; ++seq) {
        if (pos_max_rm[seq] < 0) {
            continue;
        }
        const auto & sp = cells.seq_pos_get(seq);
        for (auto it = sp.lower_bound({ sink, 0u }); it != sp.end() && it->first <= pos_max_rm[seq]; ++it) {
            if (!std::binary_search(written.begin(), written.end(), it->second)) {
                out.push_back(it->second);
            }
        }
    }

    // a cell shared by two purged sequences is listed once
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}
