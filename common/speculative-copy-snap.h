#pragma once

// Copy-first on a recurrent target whose rollback state is large (Gated DeltaNet: Qwen 27B, 24dense), snapshot form.
//
//   LLAMA_RTB_GDNSNAP=1       (default off) a copy-first span may stand in for the built-in MTP head (one slot, no file
//                             drafter). The span is rolled back with ONE state snapshot taken before it instead of one
//                             snapshot per span token: n_rs_seq stays at the drafter's depth (no extra rollback-state
//                             memory, no ingredient replay), and the snapshot is the plane the recurrent memory already
//                             keeps for a wide verify batch (keep-base, llama-memory-recurrent.h). A span miss within
//                             the last n_rs_seq - 1 rows rolls back in place as a drafter round does; a deeper miss
//                             selects the pre-span plane and decodes the accepted prefix again (the server's replay
//                             pass). Rounds that do not copy are unchanged.
//                             The span is capped at the widest batch that keeps its pre-span plane,
//                             2 * (n_rs_seq + 1) - 1 tokens (15 at depth 7); without keep-base (LLAMA_RS_KEEP_BASE=0, or
//                             a layout that has no ring) it is capped at n_rs_seq, so every miss is in place.
//   LLAMA_RTB_GDNSNAP_SPAN=N  (default 0 = the cap above) A/B only: spans up to N tokens. A span wider than the
//                             keep-base batch saves a host checkpoint of the recurrent state before its verify.
//   LLAMA_RTB_GDNSNAP_DFT=1   (default off) the same snapshot form for a FILE drafter on a recurrent target: DFlash
//                             (24dense: DSpine b16 beside the model), one slot. Without it an explicit copy-first there
//                             raises n_rs_seq by one full GDN state per span token. The drafter context is attention
//                             only: it is trimmed with the target (common_memory::seq_rm) on a deep miss and refilled
//                             by the replay pass; DSpine keeps no per-sequence host state (get_state_size() == 0).
//                             Independent of LLAMA_RTB_GDNSNAP (which serves the MTP head alone).
//
// The verify is the copy-first one (point-mass id match on every span position), so the output law is unchanged.

#include "speculative-copy-ctl.h"

#include <algorithm>
#include <cstdint>

namespace rtb {

struct copy_snap {
    static constexpr int32_t SPAN_MAX = 128; // common_speculative_copy_params::FIRST_MAX

    static bool requested() {
        return env_on("LLAMA_RTB_GDNSNAP");
    }

    static int32_t span_env() {
        return (int32_t) env_num("LLAMA_RTB_GDNSNAP_SPAN", 0, 0, SPAN_MAX);
    }

    static bool requested_dft() {
        return env_on("LLAMA_RTB_GDNSNAP_DFT");
    }

    // the drafters the snapshot form serves: the built-in MTP head alone, with one slot
    static bool eligible(bool flag, bool mtp, bool has_dft, int32_t n_parallel) {
        return flag && mtp && !has_dft && n_parallel == 1;
    }

    // file-drafter form (LLAMA_RTB_GDNSNAP_DFT): a DFlash drafter file, one slot. (A drafter context that is itself
    // recurrent stays correct: the server then checkpoints it per wide round, as it does for any wide draft.)
    static bool eligible_dft(bool flag, bool dflash, bool has_dft, int32_t n_parallel) {
        return flag && dflash && has_dft && n_parallel == 1;
    }

    // widest span whose verify batch (span + the sampled token) keeps its pre-batch plane; keep-base needs a ring of
    // at least 3 planes (n_rs_seq >= 2)
    static int32_t keep_base_span(uint32_t n_rs_seq) {
        return n_rs_seq >= 2 ? (int32_t) (2 * (n_rs_seq + 1) - 1) : (int32_t) n_rs_seq;
    }

    // load time: the copy-first cap the context is sized for (verify output rows follow it; n_rs_seq does not)
    static int32_t clamp_first(int32_t copy_first, uint32_t n_rs_seq, int32_t span) {
        if (copy_first <= 0) {
            return 0;
        }
        const int32_t lim = span > 0 ? span : keep_base_span(n_rs_seq);
        return std::max(0, std::min(copy_first, lim));
    }

    // per round: the span cap on a target that rolls back with recurrent snapshots. keep_base_rows is what the
    // memory reports (llama_n_rs_keep_base(): 0 = off, else the widest batch that keeps its plane)
    static int32_t round_cap(uint32_t n_rs_seq, uint32_t keep_base_rows, int32_t span) {
        if (span > 0) {
            return span;
        }
        return keep_base_rows > 1 ? std::max((int32_t) n_rs_seq, (int32_t) keep_base_rows - 1) : (int32_t) n_rs_seq;
    }
};

} // namespace rtb
