#pragma once

// Save an idle chat in the background (LLAMA_SERVER_SAVE_IDLE, off by default).
//
// Without it every idle slot is copied to host memory when the next request starts, and that request waits. With it the copy
// starts after the reply, into the pinned park pool (server-park.h), in pieces: larger ones while the server has nothing to
// do, small ones between the rounds of slots that are writing, none while a prompt is read. The queue is looked at before every
// piece, so a request waits for one piece at most. A chat that goes on drops its unfinished copy and loses nothing, because its
// slot is only read. The slot's cells are given up only when they are needed and the copy is complete; a slot taken by another
// chat too early first copies the pieces that are missing.
//
//   LLAMA_SERVER_SAVE_IDLE=1   save in the background, clear an idle slot only when its cells are needed
//   LLAMA_SERVER_SAVE_IDLE=2   the same, and with a shared KV pool a copied idle slot is cleared when another request starts
//                              (attention then no longer runs over its cells; the chat comes back from host memory)
//   LLAMA_SERVER_PARK_MIB=N    pool size; unset = chosen here by the free host memory, 0 = no pool and no background save
//   LLAMA_SERVER_SAVE_IDLE_TEST=kib,ms,check   tests: piece size, pause after each piece, compare each copy with a one-go copy
//                              and each restored chat with its copy
//
// It turns itself off, with one line that says why, when it could not help: no RAM prompt cache, too little free host memory for
// a pool, or a pool of the chosen size that could not hold one chat that fills its slot (judged by the first chat of some length).

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct server_idle_save {
    int    mode       = 0;
    size_t piece_idle = 64ull << 20; // nothing else to do
    size_t piece_busy = 16ull << 20; // between two rounds of other slots
    int    pause_ms   = 0;
    bool   check      = false;

    // the running copy
    int                  id_slot = -1;
    uint64_t             key     = 0;  // the slot's content when the copy began
    size_t               off     = 0;  // span in the pool: target state, then draft state
    size_t               n_tgt   = 0;
    size_t               n_dft   = 0;
    size_t               done    = 0;
    std::vector<uint8_t> spec;
    int64_t              t_start = 0;
    int64_t              us_copy = 0;
    int64_t              us_max  = 0;  // longest single piece
    int                  n_piece = 0;
    bool                 warm_off = false; // the warm kernel was stopped for copies while idle, start it again after the last

    // an old entry on its way from the pool to the RAM prompt cache, also in pieces
    uint64_t             out_uid = 0;
    std::vector<uint8_t> out_tgt;
    std::vector<uint8_t> out_dft;

    size_t n_all() const { return n_tgt + n_dft; }

    void read_env() {
        const char * e = std::getenv("LLAMA_SERVER_SAVE_IDLE");
        mode = e != nullptr ? std::clamp(std::atoi(e), 0, 2) : 0;
        const char * t = std::getenv("LLAMA_SERVER_SAVE_IDLE_TEST");
        int kib = 0, ms = 0, ck = 0;
        if (t != nullptr && std::sscanf(t, "%d,%d,%d", &kib, &ms, &ck) >= 1) {
            if (kib > 0) {
                piece_idle = piece_busy = (size_t) kib << 10;
            }
            pause_ms = std::max(0, ms);
            check    = ck != 0;
        }
    }

    // LLAMA_SERVER_SAVE_IDLE_TEST=...,1 is set: also read a chat back after its restore from the pool
    static bool check_env() {
        static const bool on = [] {
            server_idle_save s;
            s.read_env();
            return s.check;
        }();
        return on;
    }

    // most the pool may take when no size was given: an eighth of the RAM, at most 8 GiB, at most a quarter of what is free and
    // never the last 6 GiB; under 512 MiB none. Pinned memory cannot be swapped out, so it must not push other programs there.
    static int32_t pool_auto_mib(uint64_t total, uint64_t avail) {
        const uint64_t keep = 6ull << 30;
        const uint64_t mib  = std::min<uint64_t>({ total / 8, 8ull << 30, avail / 4, avail > keep ? avail - keep : 0 }) >> 20;
        return mib < 512 ? 0 : (int32_t) mib;
    }

    // what to allocate once the first chat is there: twice a full context at that chat's bytes per token, within the cap
    static size_t pool_bytes(size_t cap, size_t state, size_t n_tokens, size_t n_ctx) {
        const double full = n_tokens > 0 ? (double) state / (double) n_tokens * (double) std::max(n_ctx, n_tokens) : (double) state;
        const double want = std::max(1024.0 * 1024.0 * 1024.0, 2.0 * full);
        return want >= (double) cap ? cap : (size_t) want;
    }

    // host bytes of a chat that fills its slot, from one that is there: `fixed` (recurrent state, attention window) does not grow
    static size_t full_chat_bytes(size_t state, size_t fixed, size_t n_tokens, size_t n_ctx_slot) {
        const double grows = (double) (state - std::min(fixed, state));
        return (size_t) ((double) std::min(fixed, state) + (n_tokens > 0 ? grows / (double) n_tokens * (double) std::max(n_ctx_slot, n_tokens) : grows));
    }

    // chats shorter than this say too little about the size of a long one: their newest cells are kept at 16 bits
    static constexpr size_t n_tokens_judge = 2048;

    // A copy made ahead of time must not cost a chat that is kept nowhere else. What may leave the pool for a new copy:
    enum class room {
        drop, // nothing is lost: a running or newer slot holds this chat, or its slot will be taken later than the new one's
        move, // a chat without a slot: only if the RAM prompt cache takes it
        keep, // the copy of an idle slot that will be taken before the new one's
    };
    static room may_leave(bool in_slot, bool slot_idle, bool slot_has_more, bool slot_used_later) {
        return !in_slot ? room::move : !slot_idle || slot_has_more || slot_used_later ? room::drop : room::keep;
    }
};
