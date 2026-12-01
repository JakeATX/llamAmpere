#pragma once

// Staggered warm prefill (BC-231). LLAMA_SERVER_WARM_STAGGER=K (default 0 = off, kill switch = unset/0).
//
// Base rule (off): a --warm-prefill task runs only while the whole server is idle and is stopped for good by the
// next request. With K > 0 the background prefill is cut into pieces that overlap other slots' writing:
//   - a warm task may start while other slots are writing (never while another slot still reads its prompt);
//   - while writers are active the warm slot adds one piece every K-th round and sits the other rounds out,
//     so a writer pays for at most one piece per K rounds;
//   - a warm task stopped by a new request (or that could not start yet) is parked with the slot's prompt state
//     counter and offered again; if the slot's prompt is cleared, restored, erased or replaced after the park, the
//     counter advances and launch_warm_task() drops the parked task. A slot save / restore / erase also stops it for
//     good and drops any task parked for that slot.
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
    uint64_t n_pieces        = 0;  // pieces batched together with writer rows
    uint64_t n_pieces_isolated = 0; // W-REC-4 F1: staggered pieces alone in their batch because the writers sat out
                                    // for the warm slot's checkpoint-restored prompt (hybrid / recurrent models)
    int      engaged_task    = -1; // id of the last warm task whose first overlapped piece was logged

    enum launch_action { LAUNCH, WAIT, DROP };
    enum stop_reason { STOP_NEW_REQUEST, STOP_SLOT_SAVE, STOP_SLOT_RESTORE, STOP_SLOT_ERASE };

    // keep the rest of a stopped warm task for later? Only when a new request stopped it: after a save / restore /
    // erase the slot's state is no longer the conversation the task was made for.
    bool park_on_stop(stop_reason r) const {
        return on() && r == STOP_NEW_REQUEST;
    }

    // a slot action on id_slot (-1 = unknown slot) forgets the tasks parked for it; returns the number dropped.
    // ids = slot id of each parked task, keep[i] is set to false for the dropped ones
    static int drop_parked_for(const int * ids, bool * keep, int n, int id_slot) {
        int n_drop = 0;
        for (int i = 0; i < n; i++) {
            keep[i] = id_slot >= 0 && ids[i] != id_slot;
            n_drop += keep[i] ? 0 : 1;
        }
        return n_drop;
    }

    // count a piece; true = print the proof line (once per warm task). Proof is a piece that shares its batch with
    // writer rows, or (W-REC-4 F1) an isolated staggered piece: writers were active but sat out this round because the
    // warm slot reads a checkpoint-restored prompt, which runs alone in its batch; that round is still one of the
    // 1-in-K rounds the stagger gave the warm task. A piece alone in its batch for any other reason is no proof.
    bool piece_engaged(int id_task, int n_writer_rows, bool isolated_stagger = false) {
        if (!on()) {
            return false;
        }
        if (n_writer_rows > 0) {
            n_pieces++;
        } else if (isolated_stagger) {
            n_pieces_isolated++;
        } else {
            return false;
        }
        if (engaged_task == id_task) {
            return false;
        }
        engaged_task = id_task;
        return true;
    }

    static server_warm_stagger from_env() {
        server_warm_stagger s;
        const char * k = std::getenv("LLAMA_SERVER_WARM_STAGGER");
        const char * p = std::getenv("LLAMA_SERVER_WARM_STAGGER_PIECE");
        s.period = k ? std::max(0, std::atoi(k)) : 0;
        s.piece  = p ? std::max(0, std::atoi(p)) : 0;
        return s;
    }

    bool on() const { return period > 0; }

    // advance a slot's prompt state counter whenever its prompt is cleared, restored, erased or replaced
    static uint64_t next_slot_state(uint64_t state) {
        return state + 1;
    }

    // true only while the slot's prompt state matches what was recorded when the warm task was parked
    bool parked_state_matches(uint64_t parked_state, uint64_t slot_state) const {
        return on() && parked_state == slot_state;
    }

    // what to do with a parked warm task on an idle slot whose prompt state is now slot_state
    launch_action relaunch_rule(uint64_t parked_state, uint64_t slot_state, int n_other_prompt, int n_other_writers) const {
        if (!parked_state_matches(parked_state, slot_state)) {
            return DROP;
        }
        return launch_rule(n_other_prompt, n_other_writers);
    }

    // what to do with a warm task for an idle slot, given the other slots that are processing
    launch_action launch_rule(int n_other_prompt, int n_other_writers) const {
        if (!on()) {
            return n_other_prompt + n_other_writers > 0 ? DROP : LAUNCH; // base: whole server idle
        }
        return n_other_prompt > 0 ? WAIT : LAUNCH;
    }

    // a request pinned to a slot that is busy with a foreground (non-warm) task would be deferred whatever the warm
    // slots do; with the flag on it is deferred WITHOUT stopping them, so a parked warm task is not stopped and
    // relaunched on every slot release until the pinned slot frees. Off (or pinned slot free / warm / unknown): base.
    bool defer_pinned_keep_warm(bool pinned_exists, bool pinned_busy, bool pinned_warm) const {
        return on() && pinned_exists && pinned_busy && !pinned_warm;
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
