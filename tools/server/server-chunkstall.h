#pragma once

// SWP-CHUNKSTALL: keep the other users' decode moving while one user's long prompt is read.
// LLAMA_SERVER_CHUNKSTALL=1 (default 0 = off, kill switch = unset/0; off = bit-identical to the base).
//
// Base behaviour (off), per update_slots() round:
//   - cold prompt next to writers: the writers' rows go first, then the prompt fills the call up to n_batch, so a writer
//     gets one step per n_batch prompt tokens (Nano -np 4 on 24 GB: n_batch 4096; one step every ~4 ubatches at ub 1024);
//   - checkpoint-restored prompt (hybrid / recurrent models: any cached prefix reused with a cut): the writers sit out
//     EVERY round until the whole suffix is read (has_checkpoint_restored_prompt), i.e. they stall for the full prefill.
// On:
//   - a round that carries writer rows caps the call at `chunk` rows in total (writer rows + prompt tokens), so a writer
//     waits for at most one chunk of prompt work per step;
//   - a checkpoint-restored prompt still never shares a batch with writers (its isolation rule is kept), but the rounds
//     alternate: one round the prompt reads one chunk alone, the next round the writers step alone
//     (LLAMA_SERVER_CHUNKSTALL_RESTORED=0 keeps the base sit-out);
//   - chunk: LLAMA_SERVER_CHUNKSTALL_MAX (rows, default 0 = the context's ub ceiling, so the dynamic ub ladder still
//     runs each chunk as one full-width prompt ubatch). LLAMA_SERVER_CHUNKSTALL_TARGET_MS > 0 adds a latency target:
//     the chunk halves from MAX (never below LLAMA_SERVER_CHUNKSTALL_MIN, default 1024 rows or MAX if smaller) until the
//     predicted round time (writer step + chunk x measured ms per prompt row) fits the target. Only halvings of MAX are
//     used, so the ladder sees at most a few distinct call widths (no reserve churn), and it grows back only when the
//     larger chunk is predicted under 85% of the target (hysteresis).
// Per-user math is unchanged: each prompt token is read once, in order, at the same position; only which round reads it
// changes. Rows that end up in a different ubatch shape may round differently (same as any arrival-time difference).

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>

struct server_chunkstall {
    // ---- config (read once from the environment; tests set the fields directly)
    bool    on        = false;
    bool    restored  = true;  // alternate rounds for a checkpoint-restored prompt instead of the writers sitting out
    int32_t max_rows  = 0;     // 0 = n_ubatch
    int32_t min_rows  = 1024;
    double  target_ms = 0.0;   // 0 = fixed chunk = max

    // ---- controller state
    double  t_dec_ms   = -1.0; // EWMA of a writer-only round (draft + verify + sampling)
    double  ms_per_row = -1.0; // EWMA of the prompt cost per row in rounds that read prompt tokens
    int32_t cur        = 0;    // current chunk (rows), 0 = not picked yet
    bool    writer_turn = false; // restored-prompt alternation: the next restored round is the writers'

    // ---- counters (log only)
    uint64_t n_capped_rounds   = 0;
    uint64_t n_restored_prompt = 0;
    uint64_t n_restored_writer = 0;
    bool     engaged_logged    = false;

    static constexpr double ALPHA = 0.3;   // EWMA weight of the newest round
    static constexpr double HYST  = 0.85;  // grow only if the larger chunk is predicted <= HYST x target

    static int32_t env_i(const char * name, int32_t def) {
        const char * e = getenv(name);
        if (!e || !e[0]) {
            return def;
        }
        char * end = nullptr;
        const long v = strtol(e, &end, 10);
        if (end == e || *end != '\0' || v < 0) {
            return def;
        }
        return (int32_t) std::min<long>(v, 1L << 20);
    }

    static server_chunkstall from_env() {
        server_chunkstall c;
        c.on        = env_i("LLAMA_SERVER_CHUNKSTALL", 0) != 0;
        c.restored  = env_i("LLAMA_SERVER_CHUNKSTALL_RESTORED", 1) != 0;
        c.max_rows  = env_i("LLAMA_SERVER_CHUNKSTALL_MAX", 0);
        c.min_rows  = env_i("LLAMA_SERVER_CHUNKSTALL_MIN", 1024);
        c.target_ms = (double) env_i("LLAMA_SERVER_CHUNKSTALL_TARGET_MS", 0);
        return c;
    }

    // effective MAX / MIN for this context (n_ubatch = the target context's ub ceiling, n_batch its logical batch)
    int32_t eff_max(int32_t n_ubatch, int32_t n_batch) const {
        const int32_t m = max_rows > 0 ? max_rows : n_ubatch;
        return std::max<int32_t>(1, std::min(m, n_batch));
    }
    int32_t eff_min(int32_t n_ubatch, int32_t n_batch) const {
        return std::max<int32_t>(1, std::min(min_rows > 0 ? min_rows : 1, eff_max(n_ubatch, n_batch)));
    }

    double predict(int32_t rows) const {
        return std::max(0.0, t_dec_ms) + rows * ms_per_row;
    }

    // chunk (total call rows) for the next capped round
    int32_t pick(int32_t n_ubatch, int32_t n_batch) {
        const int32_t mx = eff_max(n_ubatch, n_batch);
        const int32_t mn = eff_min(n_ubatch, n_batch);
        if (target_ms <= 0.0 || ms_per_row <= 0.0) {
            cur = mx;
            return cur;
        }
        if (cur <= 0 || cur > mx || cur < mn) {
            cur = mx;
        }
        // shrink: largest halving of mx at or below cur that fits the target (floor mn)
        int32_t c = cur;
        while (c > mn && predict(c) > target_ms) {
            c = std::max(mn, c / 2);
        }
        if (c == cur) {
            // grow: one step at a time, only with margin
            while (c < mx) {
                const int32_t up = larger_rung(c, mx);
                if (predict(up) <= HYST * target_ms) {
                    c = up;
                } else {
                    break;
                }
            }
        }
        cur = c;
        return cur;
    }

    // the smallest halving of mx above c (c itself need not be a halving of mx); mx if c >= mx / 2
    static int32_t larger_rung(int32_t c, int32_t mx) {
        int32_t r = mx;
        while (r / 2 > c) {
            r /= 2;
        }
        return r;
    }

    // prompt tokens a capped round may still add after the writers' rows (>= 1 so a prompt always advances)
    static int32_t prompt_cap(int32_t chunk, int32_t writer_rows) {
        return std::max<int32_t>(1, chunk - std::max<int32_t>(0, writer_rows));
    }

    // feed one finished round: writer rows, prompt tokens and its wall time (batch build + decode + sampling)
    void observe(int32_t writer_rows, int32_t prompt_rows, double round_ms) {
        if (!on || round_ms <= 0.0) {
            return;
        }
        if (prompt_rows <= 0) {
            if (writer_rows > 0) {
                t_dec_ms = t_dec_ms < 0.0 ? round_ms : (1.0 - ALPHA) * t_dec_ms + ALPHA * round_ms;
            }
            return;
        }
        // no writer-only baseline yet (the prompt arrived before any writer-only round): charge the whole round to the
        // prompt rows, which over-estimates the row cost and so errs toward a smaller chunk until a baseline exists
        const double base = writer_rows > 0 && t_dec_ms > 0.0 ? t_dec_ms : 0.0;
        const double per = std::max(0.0, round_ms - base) / prompt_rows;
        ms_per_row = ms_per_row < 0.0 ? per : (1.0 - ALPHA) * ms_per_row + ALPHA * per;
    }

    // restored-prompt alternation. Returns true if the writers take this round (the restored prompt waits), false if
    // the restored prompt takes it alone. Call once per round in which a restored prompt and writers both wait.
    bool restored_round_is_writers() {
        const bool w = writer_turn;
        writer_turn = !writer_turn;
        if (w) {
            ++n_restored_writer;
        } else {
            ++n_restored_prompt;
        }
        return w;
    }
};
