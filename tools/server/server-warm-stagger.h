#pragma once

// Staggered warm prefill (BC-231). LLAMA_SERVER_WARM_STAGGER=K (default 0 = off, kill switch = unset/0).
//
// Base rule (off): a --warm-prefill task runs only while the whole server is idle and is stopped for good by the
// next request. With K > 0 the background prefill is cut into pieces that overlap other slots' writing:
//   - a warm task may start while other slots are writing (never while another slot still reads its prompt);
//   - while writers are active the warm slot adds one piece every K-th round and sits the other rounds out,
//     so a writer pays for at most one piece per K rounds;
//   - a warm task stopped by a new request (or that could not start yet) is parked and offered again.
// LLAMA_SERVER_WARM_STAGGER_PIECE=P (default 0 = one ubatch): tokens per piece while writers are active, capped at
// one ubatch. With no writer the base rule holds: one ubatch per round.
// The pieces run in the target context's own batches: no second context and no extra device, so the compute
// buffers reserved for one ubatch cover them and the VRAM fit does not move.

#include <algorithm>
#include <cstdint>
#include <cstdlib>

struct server_warm_stagger {
    int32_t  period = 0; // K, 0 = off
    int32_t  piece  = 0; // P, 0 = one ubatch
    uint64_t n_writer_rounds = 0;
    uint64_t n_pieces        = 0; // pieces batched while writers were active
    bool     engaged_logged  = false;

    enum launch_action { LAUNCH, WAIT, DROP };

    static server_warm_stagger from_env() {
        server_warm_stagger s;
        const char * k = std::getenv("LLAMA_SERVER_WARM_STAGGER");
        const char * p = std::getenv("LLAMA_SERVER_WARM_STAGGER_PIECE");
        s.period = k ? std::max(0, std::atoi(k)) : 0;
        s.piece  = p ? std::max(0, std::atoi(p)) : 0;
        return s;
    }

    bool on() const { return period > 0; }

    // what to do with a warm task for an idle slot, given the other slots that are processing
    launch_action launch_rule(int n_other_prompt, int n_other_writers) const {
        if (!on()) {
            return n_other_prompt + n_other_writers > 0 ? DROP : LAUNCH; // base: whole server idle
        }
        return n_other_prompt > 0 ? WAIT : LAUNCH;
    }

    // once per round: true = warm slots add nothing this round
    bool hold(bool writers) {
        if (!on() || !writers) {
            return false;
        }
        return n_writer_rounds++ % (uint64_t) period != 0;
    }

    // most tokens a warm slot adds in one round
    int32_t piece_tokens(bool writers, int32_t n_ubatch) const {
        if (!on() || !writers || piece <= 0) {
            return n_ubatch;
        }
        return std::min(piece, n_ubatch);
    }
};
