#include "arg.h"
#include "common.h"
#include "ggml-backend.h"
#include "llama.h"

#include "../src/llama-context.h"
#include "../src/llama-ext.h"
#include "../src/llama-io.h"
#include "../src/llama-memory.h"
#include "../src/llama-memory-hybrid-idx.h"
#include "../src/llama-memory-hybrid-iswa.h"
#include "../src/llama-memory-recurrent.h"

#include <algorithm>
#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <limits>
#include <set>
#include <vector>

static llama_context * make_ctx_n(const common_params & params, llama_model * model, uint32_t n_seq_max) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max = n_seq_max;
    cparams.n_rs_seq  = 8;
    cparams.n_batch   = std::max(cparams.n_batch,  (uint32_t) (cparams.n_rs_seq + 1));
    cparams.n_ubatch  = std::max(cparams.n_ubatch, (uint32_t) (cparams.n_rs_seq + 1));
    return llama_init_from_model(model, cparams);
}

static llama_context * make_ctx(const common_params & params, llama_model * model) {
    return make_ctx_n(params, model, 1);
}

static bool decode_tokens(llama_context * ctx, const std::vector<llama_token> & tokens, uint32_t count) {
    llama_batch batch = llama_batch_init(count, 0, 1);
    for (uint32_t pos = 0; pos < count; ++pos) {
        common_batch_add(batch, tokens[pos], pos, { 0 }, pos + 1 == count);
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

static bool decode_one(llama_context * ctx, llama_token tok, llama_pos pos) {
    llama_batch batch = llama_batch_init(1, 0, 1);
    common_batch_add(batch, tok, pos, { 0 }, true);
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

// ---------------------------------------------------------------------------
// RB1b gates. RB1 (3772c377e) bounded the snapshot WRITER; RB1b bounds the
// READER. `set_rs_idx` clamped a rollback request to n_rs_seq -- the ring
// CAPACITY -- which says nothing about whether those slots were ever filled for
// this sequence, so a rollback into a fresh, recycled or restored sequence was
// accepted and silently restored a state that never existed. rs_valid[seq]
// tracks how many slots behind the head really hold this sequence's data.
//
// Note on reachability: in a clean single-sequence history rs_valid can never
// bind, because seq_rm's own position guard (0 < p0) already caps a rollback at
// cell.pos, and a sequence that decoded cell.pos+1 tokens has at least that many
// valid snapshots. The bound only matters on the paths where the ring holds data
// that is not this sequence's: after a state restore, after seq_cp, and after
// repeated rollbacks have consumed it. Those are exactly the cases below, and
// they are why production never tripped the old unbounded reader.
// ---------------------------------------------------------------------------

static bool decode_one_seq(llama_context * ctx, llama_token tok, llama_pos pos, llama_seq_id seq) {
    llama_batch batch = llama_batch_init(1, 0, 1);
    common_batch_add(batch, tok, pos, { seq }, true);
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

static bool decode_tokens_seq(llama_context * ctx, const std::vector<llama_token> & tokens, uint32_t count, llama_seq_id seq) {
    llama_batch batch = llama_batch_init(count, 0, 1);
    for (uint32_t pos = 0; pos < count; ++pos) {
        common_batch_add(batch, tokens[pos], pos, { seq }, pos + 1 == count);
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return ok;
}

// Roll a sequence back by `r` tokens from its current head at `head_pos`.
// [VSHIFT] the shift layout (archs without the ring and without gdn_replay) defaults to LLAMA_RS_SHIFT_SKIP: no snapshot
// shift, so a rollback is only accepted inside the last ubatch (<= n - 1) and anything deeper is refused (a re-read of
// the prompt, never wrong words). Gates D and F expect refusals there.
static const llama_memory_recurrent * recurrent_of(llama_context * ctx) {
    llama_memory_t mem = llama_get_memory(ctx);
    if (auto * r = dynamic_cast<llama_memory_recurrent *>(mem)) {
        return r;
    }
    if (auto * h = dynamic_cast<llama_memory_hybrid *>(mem)) {
        return h->get_mem_recr();
    }
    if (auto * h = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        return h->get_mem_recr();
    }
    return nullptr; // e.g. the DSV4 compressed cache: its own rollback rules
}

static bool rs_shift_skip_on(llama_context * ctx) {
    const llama_memory_recurrent * r = recurrent_of(ctx);
    return r != nullptr && r->rs_shift_skip;
}

static bool rollback_by(llama_context * ctx, llama_seq_id seq, llama_pos head_pos, uint32_t r) {
    return llama_memory_seq_rm(llama_get_memory(ctx), seq, head_pos - (llama_pos) r + 1, -1);
}

// Replay `n` tokens starting at `from` and capture the logits of each step.
static bool replay_capture(llama_context * ctx, const std::vector<llama_token> & tokens,
                           llama_pos from, uint32_t n, llama_seq_id seq, int n_vocab,
                           std::vector<std::vector<float>> & out) {
    out.assign(n, {});
    for (uint32_t i = 0; i < n; ++i) {
        const llama_pos pos = from + (llama_pos) i;
        if (!decode_one_seq(ctx, tokens[pos], pos, seq)) {
            return false;
        }
        const float * lg = llama_get_logits_ith(ctx, 0);
        if (lg == nullptr) {
            return false;
        }
        out[i].assign(lg, lg + n_vocab);
    }
    return true;
}

static bool logits_match(const std::vector<std::vector<float>> & a,
                         const std::vector<std::vector<float>> & b, float eps, const char * what) {
    if (a.size() != b.size()) {
        fprintf(stderr, "rb1b : %s replay length mismatch (%zu != %zu)\n", what, a.size(), b.size());
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].size() != b[i].size()) {
            fprintf(stderr, "rb1b : %s vocab mismatch at step %zu\n", what, i);
            return false;
        }
        for (size_t t = 0; t < a[i].size(); ++t) {
            if (std::fabs(a[i][t] - b[i][t]) > eps) {
                fprintf(stderr, "rb1b : %s logits mismatch at step %zu, token %zu (%g != %g)\n",
                        what, i, t, (double) a[i][t], (double) b[i][t]);
                return false;
            }
        }
    }
    return true;
}

static int run_rb1b_gates(const common_params & params, llama_model * model,
                          const std::vector<llama_token> & tokens, uint32_t n_rs_seq, int n_vocab) {
    constexpr float eps = 1e-5f;
    const uint32_t  n_tokens = tokens.size();
    const llama_pos head     = (llama_pos) n_tokens - 1;
    int failures = 0;

    // --- Gate A: the depth boundary on a short history, and a correction to the plan.
    // RB1b's plan phrased case (a) as "rollback on a sequence with fewer than n_rs_seq decoded
    // tokens must be REFUSED". That is not reachable, and it is not what correct behaviour would
    // be. A sequence that decoded k tokens has k valid snapshots and may legally roll back k-1 of
    // them regardless of ring capacity. And a DEEPER request cannot even reach the rs_valid bound:
    // rolling back r from head h means seq_rm(p0 = h-r+1), and the rollback branch is guarded by
    // `0 < p0`, so r = k (p0 = 0) is not a rollback at all -- it is a full erase of the sequence,
    // which falls through to the tail-invalidation path and correctly returns true. There is no
    // over-deep rollback expressible through seq_rm on a clean single-sequence history.
    //
    // So rs_valid can only ever bind where the ring holds data that is NOT this sequence's:
    // after a state restore (gate D), after seq_cp (gate C), or after rollbacks have consumed it
    // (gate B). That is exactly why the unbounded reader never tripped in production. This gate
    // pins the one thing that is checkable here -- the deepest legal rollback is still accepted,
    // i.e. rs_valid is not under-counting and silently disabling legitimate rollbacks.
    {
        const uint32_t k = std::min<uint32_t>(4, n_tokens);
        if (k < 3 || k >= n_rs_seq) {
            fprintf(stderr, "rb1b : gate A SKIP -- need 3 <= k < n_rs_seq (k=%u n_rs_seq=%u)\n", k, n_rs_seq);
        } else {
            llama_context * ctx_s = make_ctx(params, model);
            if (ctx_s == nullptr) {
                fprintf(stderr, "rb1b : gate A context init failed\n");
                return 1;
            }
            const llama_pos h = (llama_pos) k - 1;
            if (!decode_tokens_seq(ctx_s, tokens, k, 0)) {
                fprintf(stderr, "rb1b : gate A FAIL -- short decode failed\n");
                failures++;
            } else if (!rollback_by(ctx_s, 0, h, k - 1)) {
                fprintf(stderr, "rb1b : gate A FAIL -- the deepest legal rollback (%u on a %u-token "
                                "history) was refused; rs_valid is under-counting\n", k - 1, k);
                failures++;
            } else {
                fprintf(stderr, "rb1b : gate A PASS -- %u-token history accepts its deepest legal "
                                "rollback of %u\n", k, k - 1);
            }
            llama_free(ctx_s);
        }
    }

    // --- Gate B: rollbacks COMPOSE. Two seq_rm of 1 before any decode must land
    // exactly where one seq_rm of 2 lands. The old code assigned rs_idx instead
    // of adding to it, so the second rollback restored a state one token too new.
    {
        std::vector<std::vector<float>> lg_two, lg_one;
        bool ok = true;
        {   // 1 + 1, then free before the second context exists
            llama_context * ctx_two = make_ctx(params, model);
            if (ctx_two == nullptr) { fprintf(stderr, "rb1b : gate B context init failed\n"); return 1; }
            ok = decode_tokens_seq(ctx_two, tokens, n_tokens, 0) &&
                 rollback_by(ctx_two, 0, head,     1) &&
                 rollback_by(ctx_two, 0, head - 1, 1) &&
                 replay_capture(ctx_two, tokens, head - 1, 2, 0, n_vocab, lg_two);
            llama_free(ctx_two);
        }
        if (ok) {   // one shot of 2
            llama_context * ctx_one = make_ctx(params, model);
            if (ctx_one == nullptr) { fprintf(stderr, "rb1b : gate B context init failed\n"); return 1; }
            ok = decode_tokens_seq(ctx_one, tokens, n_tokens, 0) &&
                 rollback_by(ctx_one, 0, head, 2) &&
                 replay_capture(ctx_one, tokens, head - 1, 2, 0, n_vocab, lg_one);
            llama_free(ctx_one);
        }
        if (!ok) {
            fprintf(stderr, "rb1b : gate B FAIL -- a rollback that should be legal was refused, "
                            "or its replay failed\n");
            failures++;
        } else if (!logits_match(lg_two, lg_one, eps, "gate B (1+1 vs 2)")) {
            failures++;
        } else {
            fprintf(stderr, "rb1b : gate B PASS -- 1+1 composes to 2\n");
        }
    }

    // --- Gate D: a sequence restored from a state blob has NO valid snapshots of
    // its own, so a rollback must be REFUSED, not silently served from whatever
    // the ring happened to contain. After refilling the ring it must work again.
    {
        std::vector<uint8_t> blob;
        size_t got = 0;
        {
            llama_context * ctx_a = make_ctx(params, model);
            if (ctx_a == nullptr) { fprintf(stderr, "rb1b : gate D context init failed\n"); return 1; }
            if (decode_tokens_seq(ctx_a, tokens, n_tokens, 0)) {
                blob.resize(llama_state_seq_get_size(ctx_a, 0));
                got = llama_state_seq_get_data(ctx_a, blob.data(), blob.size(), 0);
            }
            llama_free(ctx_a);
        }
        llama_context * ctx_b = make_ctx(params, model);
        if (ctx_b == nullptr) {
            fprintf(stderr, "rb1b : gate D context init failed\n");
            return 1;
        }
        if (got == 0) {
            fprintf(stderr, "rb1b : gate D FAIL -- source decode or state save failed\n");
            failures++;
        } else {
            const size_t set = llama_state_seq_set_data(ctx_b, blob.data(), got, 0);
            if (set == 0) {
                fprintf(stderr, "rb1b : gate D SKIP -- state seq restore unavailable (got=%zu set=%zu)\n", got, set);
            } else if (rollback_by(ctx_b, 0, head, 2)) {
                fprintf(stderr, "rb1b : gate D FAIL -- rollback accepted on a freshly restored sequence "
                                "with no snapshots of its own\n");
                failures++;
            } else {
                // Refill the ring, then the same rollback must be accepted.
                bool ok = true;
                for (uint32_t i = 0; i < n_rs_seq && ok; ++i) {
                    ok = decode_one_seq(ctx_b, tokens[i % n_tokens], head + 1 + (llama_pos) i, 0);
                }
                const bool shift_skip = rs_shift_skip_on(ctx_b);
                if (!ok) {
                    fprintf(stderr, "rb1b : gate D FAIL -- refill decode failed\n");
                    failures++;
                } else if (shift_skip) {
                    // the refill was 1-token ubatches: under shift-skip nothing behind the head may be served
                    if (rollback_by(ctx_b, 0, head + (llama_pos) n_rs_seq, 2)) {
                        fprintf(stderr, "rb1b : gate D FAIL -- shift-skip accepted a rollback of 2 after 1-token decodes\n");
                        failures++;
                    } else {
                        fprintf(stderr, "rb1b : gate D PASS -- refused after restore, still refused after 1-token refill (shift-skip)\n");
                    }
                } else if (!rollback_by(ctx_b, 0, head + (llama_pos) n_rs_seq, 2)) {
                    fprintf(stderr, "rb1b : gate D FAIL -- rollback still refused after refilling the ring\n");
                    failures++;
                } else {
                    fprintf(stderr, "rb1b : gate D PASS -- refused after restore, accepted after refill\n");
                }
            }
        }
        llama_free(ctx_b);
    }

    // --- Gate C: seq_cp must carry the rollback bookkeeping. A branch created by seq_cp inherits the source's
    // state, so rolling the DESTINATION back must give the same thing as rolling the SOURCE back (RB1b: the
    // destination used to inherit rs_valid == 0). In llama_memory_recurrent seq_cp shares the source's tail cell,
    // and since upstream #29928 (b9acf138a) a partial seq_rm on a cell shared by several sequences is refused
    // (moving the one cell back would move every sharer): there, both destination and source must be refused.
    {
        std::vector<std::vector<float>> lg_dst, lg_ref;
        bool ok = true, skip = false, shared_rule = false, dst_refused = false, src_refused = false;
        {
            llama_context * ctx_cp = make_ctx_n(params, model, 2);
            if (ctx_cp == nullptr) {
                fprintf(stderr, "rb1b : gate C SKIP -- could not init a 2-sequence context\n");
                skip = true;
            } else {
                shared_rule = recurrent_of(ctx_cp) != nullptr;
                ok = decode_tokens_seq(ctx_cp, tokens, n_tokens, 0);
                if (ok) {
                    llama_memory_seq_cp(llama_get_memory(ctx_cp), 0, 1, -1, -1);
                }
                if (ok && shared_rule) {
                    dst_refused = !rollback_by(ctx_cp, 1, head, 2);
                    src_refused = !rollback_by(ctx_cp, 0, head, 2);
                } else {
                    ok = ok && rollback_by(ctx_cp, 1, head, 2) &&
                         replay_capture(ctx_cp, tokens, head - 1, 2, 1, n_vocab, lg_dst);
                }
                llama_free(ctx_cp);
            }
        }
        if (!skip && ok && !shared_rule) {
            llama_context * ctx_ref = make_ctx(params, model);
            if (ctx_ref == nullptr) { fprintf(stderr, "rb1b : gate C context init failed\n"); return 1; }
            ok = decode_tokens_seq(ctx_ref, tokens, n_tokens, 0) &&
                 rollback_by(ctx_ref, 0, head, 2) &&
                 replay_capture(ctx_ref, tokens, head - 1, 2, 0, n_vocab, lg_ref);
            llama_free(ctx_ref);
        }
        if (skip) {
            // already reported
        } else if (shared_rule) {
            if (!ok) {
                fprintf(stderr, "rb1b : gate C FAIL -- source decode failed\n");
                failures++;
            } else if (!dst_refused || !src_refused) {
                fprintf(stderr, "rb1b : gate C FAIL -- a rollback on a shared tail cell was accepted (dst %s, src %s)\n",
                        dst_refused ? "refused" : "accepted", src_refused ? "refused" : "accepted");
                failures++;
            } else {
                fprintf(stderr, "rb1b : gate C PASS -- rollback on the shared seq_cp tail cell refused for dst and src\n");
            }
        } else if (!ok) {
            fprintf(stderr, "rb1b : gate C FAIL -- rollback on the seq_cp destination (or the "
                            "reference) was refused, or its replay failed\n");
            failures++;
        } else if (!logits_match(lg_dst, lg_ref, eps, "gate C (seq_cp dst vs src)")) {
            failures++;
        } else {
            fprintf(stderr, "rb1b : gate C PASS -- seq_cp destination rolls back like the source\n");
        }
    }

    // --- Gate E: the negative seq_id wildcard. seq_rm(-1, -1, -1) means "every
    // sequence, whole range" and must succeed; a partial-range wildcard
    // (seq_rm(-1, p0 > 0, -1)) is a rollback that cannot be applied per sequence
    // and must be refused. Before the fix, seq_id == -1 fell through the
    // `seq_id >= n_seq_max` guard as an unsigned compare and returned false.
    {
        llama_context * ctx_e = make_ctx(params, model);
        if (ctx_e == nullptr) { fprintf(stderr, "rb1b : gate E context init failed\n"); return 1; }
        bool ok = decode_tokens_seq(ctx_e, tokens, n_tokens, 0);
        llama_memory_t mem = llama_get_memory(ctx_e);
        const bool partial_refused = ok && !llama_memory_seq_rm(mem, -1, 1, -1);
        const bool full_ok         = ok && llama_memory_seq_rm(mem, -1, -1, -1);
        const llama_pos pos_after  = ok ? llama_memory_seq_pos_max(mem, 0) : 0;
        // the context must be usable again afterwards
        const bool redecode_ok = ok && decode_tokens_seq(ctx_e, tokens, n_tokens, 0);
        llama_free(ctx_e);
        if (!ok) {
            fprintf(stderr, "rb1b : gate E FAIL -- decode failed\n");
            failures++;
        } else if (!partial_refused) {
            fprintf(stderr, "rb1b : gate E FAIL -- partial wildcard seq_rm(-1, 1, -1) was accepted\n");
            failures++;
        } else if (!full_ok || pos_after != -1) {
            fprintf(stderr, "rb1b : gate E FAIL -- seq_rm(-1, -1, -1) returned %s, pos_max after = %d\n",
                full_ok ? "true" : "false", (int) pos_after);
            failures++;
        } else if (!redecode_ok) {
            fprintf(stderr, "rb1b : gate E FAIL -- decode after seq_rm(-1, -1, -1) failed\n");
            failures++;
        } else {
            fprintf(stderr, "rb1b : gate E PASS -- seq_rm(-1,-1,-1) clears, partial wildcard refused\n");
        }
    }

    // --- Gate F: a rollback after a run of 1-token decodes restores the EXACT state. Gates A-D roll back within
    // one multi-token ubatch; here every snapshot behind the head comes from a separate 1-token ubatch, so the ring
    // must have accumulated them (DSV4 once wrote the pre-ubatch state into every plane deeper than the ubatch and
    // accepted the rollback). Prefill P tokens, decode n_single more one at a time, roll back r (in one seq_rm, and
    // as r-1 then 1), replay, and compare bitwise against a fresh context that never went past the rollback point.
    // Depths 1..max_depth and n_rs_seq must be accepted; one depth past the ring capacity (n_rs_seq + 1, still inside the
    // decoded history) must be refused, in one call and as n_rs_seq then 1 -- not skipped.
    {
        constexpr uint32_t n_single   = 8;
        constexpr uint32_t n_replay_f = 3;
        constexpr uint32_t max_depth  = 4;

        std::vector<llama_token> toks(9 + n_single + n_replay_f);
        for (size_t i = 0; i < toks.size(); ++i) {
            toks[i] = (llama_token) ((7*i + 3) % (size_t) n_vocab);
        }

        // prefill `n_prefill` in one batch, then single tokens up to (excluding) position `end`
        const auto build = [&](llama_context * ctx, uint32_t n_prefill, llama_pos end) {
            if (!decode_tokens_seq(ctx, toks, n_prefill, 0)) {
                return false;
            }
            for (llama_pos p = (llama_pos) n_prefill; p < end; ++p) {
                if (!decode_one_seq(ctx, toks[p], p, 0)) {
                    return false;
                }
            }
            return true;
        };

        int n_checked = 0;
        int n_refused = 0;
        const int failures_before = failures;
        bool shift_skip = false; // [VSHIFT] every snapshot behind the head is from a 1-token ubatch: all refused
        {
            llama_context * ctx_q = make_ctx(params, model);
            if (ctx_q == nullptr) { fprintf(stderr, "rb1b : gate F context init failed\n"); return 1; }
            shift_skip = rs_shift_skip_on(ctx_q);
            llama_free(ctx_q);
        }
        for (uint32_t n_prefill : { 3u, 9u }) {
            const llama_pos end = (llama_pos) (n_prefill + n_single); // head = end - 1
            std::vector<uint32_t> depths;
            for (uint32_t r = 1; r <= max_depth; ++r) {
                depths.push_back(r);
            }
            if (n_rs_seq > max_depth && (llama_pos) n_rs_seq < end) {
                depths.push_back(n_rs_seq);     // the deepest plane, reached only through n_single shifts
            }
            if ((llama_pos) (n_rs_seq + 1) < end) {
                depths.push_back(n_rs_seq + 1); // past the ring, p0 = end - r still > 0
            }
            for (uint32_t r : depths) {
                const bool expect_ok = r <= n_rs_seq && !shift_skip;

                std::vector<std::vector<float>> lg_ref;
                if (expect_ok) {
                    llama_context * ctx_ref = make_ctx(params, model);
                    if (ctx_ref == nullptr) { fprintf(stderr, "rb1b : gate F context init failed\n"); return 1; }
                    const bool ok = build(ctx_ref, n_prefill, end - (llama_pos) r) &&
                                    replay_capture(ctx_ref, toks, end - (llama_pos) r, n_replay_f, 0, n_vocab, lg_ref);
                    llama_free(ctx_ref);
                    if (!ok) {
                        fprintf(stderr, "rb1b : gate F FAIL -- reference decode failed (P=%u r=%u)\n", n_prefill, r);
                        failures++;
                        continue;
                    }
                }

                for (bool two_step : { false, true }) {
                    if (two_step && r < 2) {
                        continue;
                    }
                    llama_context * ctx_rb = make_ctx(params, model);
                    if (ctx_rb == nullptr) { fprintf(stderr, "rb1b : gate F context init failed\n"); return 1; }

                    bool ok = build(ctx_rb, n_prefill, end);
                    bool accepted = false;
                    if (ok) {
                        llama_memory_t mem = llama_get_memory(ctx_rb);
                        const llama_pos p0 = end - (llama_pos) r;
                        accepted = two_step ? llama_memory_seq_rm(mem, 0, p0 + 1, -1) && llama_memory_seq_rm(mem, 0, p0, -1)
                                            : llama_memory_seq_rm(mem, 0, p0, -1);
                    }

                    std::vector<std::vector<float>> lg_rb;
                    const char * mode = two_step ? "two-step" : "single";
                    if (!ok) {
                        fprintf(stderr, "rb1b : gate F FAIL -- decode failed (P=%u r=%u %s)\n", n_prefill, r, mode);
                        failures++;
                    } else if (accepted != expect_ok) {
                        fprintf(stderr, "rb1b : gate F FAIL -- rollback of %u after %u single decodes was %s "
                                        "(P=%u %s, n_rs_seq=%u)\n", r, n_single, accepted ? "accepted" : "refused",
                                        n_prefill, mode, n_rs_seq);
                        failures++;
                    } else if (!accepted) {
                        n_refused++;
                    } else if (!replay_capture(ctx_rb, toks, end - (llama_pos) r, n_replay_f, 0, n_vocab, lg_rb)) {
                        fprintf(stderr, "rb1b : gate F FAIL -- replay failed (P=%u r=%u %s)\n", n_prefill, r, mode);
                        failures++;
                    } else {
                        char what[96];
                        snprintf(what, sizeof(what), "gate F (P=%u r=%u %s vs fresh)", n_prefill, r, mode);
                        if (!logits_match(lg_rb, lg_ref, 0.0f, what)) {
                            failures++;
                        } else {
                            n_checked++;
                        }
                    }
                    llama_free(ctx_rb);
                }
            }
        }
        if (failures == failures_before) {
            fprintf(stderr, "rb1b : gate F PASS -- %d rollbacks after 1-token decodes match a fresh context exactly, "
                            "%d refused %s\n", n_checked, n_refused, shift_skip ? "(shift-skip)" : "beyond the ring");
        }
    }

    // --- Gate G: two sequences decoding 1 token each in one shared ubatch, with different pending rollbacks.
    // In the shift layout the ubatch moves the older snapshot groups of every lane by one shared amount; if that
    // amount follows the deepest pending rollback in the ubatch (seq A), the other lane (seq B, nothing pending)
    // keeps groups its rs_valid still credits, and a deep rollback on B later restores a stale state.
    // Schedule: prefill A and B together, n_single joint 1-token decodes, roll A back by rb_a, one more joint
    // 1-token decode (A replays, B advances), then roll B back by each depth in depths_b (and A by its full
    // remaining credit, plus one past it, which must be refused), replay 3 tokens of that sequence alone, and
    // compare bitwise against a fresh context that ran the same joint schedule only up to the rollback point.
    {
        constexpr uint32_t n_prefill  = 9;
        constexpr uint32_t n_single   = 8;
        constexpr uint32_t n_replay_g = 3;
        constexpr uint32_t rb_a       = 6;

        const auto tok_of = [&](llama_seq_id seq, llama_pos pos) {
            return (llama_token) ((7*(uint32_t) pos + 31*(uint32_t) seq + 3) % (uint32_t) n_vocab);
        };
        std::vector<std::vector<llama_token>> toks_g(2, std::vector<llama_token>(n_prefill + n_single + n_replay_g + 1));
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            for (size_t i = 0; i < toks_g[seq].size(); ++i) {
                toks_g[seq][i] = tok_of(seq, (llama_pos) i);
            }
        }

        const auto make_ctx_g = [&]() {
            auto cparams = common_context_params_to_llama(params);
            cparams.n_seq_max  = 2;
            cparams.n_rs_seq   = n_rs_seq;
            cparams.n_ctx      = 256;
            cparams.n_batch    = 64;
            cparams.n_ubatch   = 64;
            cparams.kv_unified = false;
            return llama_init_from_model(model, cparams);
        };

        // one batch holding (seq, first pos, count) runs; only the first token is an output, so the
        // batch is not all-output and both sequences share each equal-split ubatch
        struct run { llama_seq_id seq; llama_pos p0; uint32_t n; };
        const auto decode_joint = [&](llama_context * ctx, std::initializer_list<run> runs) {
            uint32_t n_tok = 0;
            for (const run & r : runs) {
                n_tok += r.n;
            }
            llama_batch batch = llama_batch_init(n_tok, 0, 1);
            bool first = true;
            for (const run & r : runs) {
                for (uint32_t i = 0; i < r.n; ++i) {
                    const llama_pos pos = r.p0 + (llama_pos) i;
                    common_batch_add(batch, toks_g[r.seq][pos], pos, { r.seq }, first);
                    first = false;
                }
            }
            const bool ok = llama_decode(ctx, batch) == 0;
            llama_batch_free(batch);
            return ok;
        };

        // joint prefill, then joint 1-token decodes for steps [0, n_steps)
        const auto build = [&](llama_context * ctx, uint32_t n_steps) {
            if (!decode_joint(ctx, { { 0, 0, n_prefill }, { 1, 0, n_prefill } })) {
                return false;
            }
            for (uint32_t t = 0; t < n_steps; ++t) {
                const llama_pos pos = (llama_pos) (n_prefill + t);
                if (!decode_joint(ctx, { { 0, pos, 1 }, { 1, pos, 1 } })) {
                    return false;
                }
            }
            return true;
        };

        // after build(n_single) both heads are at end - 1; A rolls back rb_a, then one joint step:
        // A's head is end - rb_a, B's head is end
        const llama_pos end    = (llama_pos) (n_prefill + n_single);

        // [VSHIFT] under shift-skip the schedule's own rollback of A (rb_a behind 1-token ubatches) is refused
        // by design, so the gate checks that refusal and stops
        bool g_shift_skip = false;
        {
            llama_context * ctx_q = make_ctx_g();
            if (ctx_q == nullptr) { fprintf(stderr, "rb1b : gate G context init failed\n"); return 1; }
            g_shift_skip = rs_shift_skip_on(ctx_q);
            if (g_shift_skip) {
                const bool built = build(ctx_q, n_single);
                if (!built) {
                    fprintf(stderr, "rb1b : gate G FAIL -- joint schedule decode failed (shift-skip)\n");
                    failures++;
                } else if (rollback_by(ctx_q, 0, end - 1, rb_a)) {
                    fprintf(stderr, "rb1b : gate G FAIL -- shift-skip accepted a rollback of %u after 1-token ubatches\n", rb_a);
                    failures++;
                } else {
                    fprintf(stderr, "rb1b : gate G PASS -- rollback of %u after shared 1-token ubatches refused (shift-skip)\n", rb_a);
                }
            }
            llama_free(ctx_q);
        }
        const llama_pos head_a = end - (llama_pos) rb_a;
        const llama_pos head_b = end;

        struct check { llama_seq_id seq; uint32_t depth; };
        std::vector<check> checks;
        if (!g_shift_skip) {
            for (uint32_t d : { 2u, 4u, n_rs_seq }) {
                checks.push_back({ 1, d });
            }
            // A: rs_valid = n_rs_seq - rb_a + 1 after the joint step; one deeper is refused
            checks.push_back({ 0, n_rs_seq - rb_a + 1 });
            checks.push_back({ 0, n_rs_seq - rb_a + 2 });
        }

        int n_checked = 0;
        int n_refused = 0;
        const int failures_before = failures;
        for (const check & c : checks) {
            const char    what_seq  = c.seq == 0 ? 'A' : 'B';
            const llama_pos head    = c.seq == 0 ? head_a : head_b;
            const llama_pos p0      = head - (llama_pos) c.depth + 1;
            const bool    expect_ok = c.seq == 1 || c.depth <= n_rs_seq - rb_a + 1;

            std::vector<std::vector<float>> lg_ref;
            if (expect_ok) {
                // the reference stops the joint schedule where the checked sequence's history ends at p0
                // (both sequences share the position line until A's rollback)
                llama_context * ctx_ref = make_ctx_g();
                if (ctx_ref == nullptr) { fprintf(stderr, "rb1b : gate G context init failed\n"); return 1; }
                const bool ok = p0 >= (llama_pos) n_prefill &&
                                build(ctx_ref, (uint32_t) (p0 - (llama_pos) n_prefill)) &&
                                replay_capture(ctx_ref, toks_g[c.seq], p0, n_replay_g, c.seq, n_vocab, lg_ref);
                llama_free(ctx_ref);
                if (!ok) {
                    fprintf(stderr, "rb1b : gate G FAIL -- reference decode failed (seq %c depth %u)\n", what_seq, c.depth);
                    failures++;
                    continue;
                }
            }

            llama_context * ctx_rb = make_ctx_g();
            if (ctx_rb == nullptr) { fprintf(stderr, "rb1b : gate G context init failed\n"); return 1; }
            llama_memory_t mem = llama_get_memory(ctx_rb);
            bool ok = build(ctx_rb, n_single) &&
                      rollback_by(ctx_rb, 0, end - 1, rb_a) &&
                      decode_joint(ctx_rb, { { 0, head_a, 1 }, { 1, head_b, 1 } });
            const bool accepted = ok && llama_memory_seq_rm(mem, c.seq, p0, -1);

            std::vector<std::vector<float>> lg_rb;
            if (!ok) {
                fprintf(stderr, "rb1b : gate G FAIL -- joint schedule failed (seq %c depth %u)\n", what_seq, c.depth);
                failures++;
            } else if (accepted != expect_ok) {
                fprintf(stderr, "rb1b : gate G FAIL -- rollback of seq %c by %u after a shared ubatch with seq A's "
                                "pending rollback of %u was %s\n", what_seq, c.depth, rb_a, accepted ? "accepted" : "refused");
                failures++;
            } else if (!accepted) {
                n_refused++;
            } else if (!replay_capture(ctx_rb, toks_g[c.seq], p0, n_replay_g, c.seq, n_vocab, lg_rb)) {
                fprintf(stderr, "rb1b : gate G FAIL -- replay failed (seq %c depth %u)\n", what_seq, c.depth);
                failures++;
            } else {
                char what[96];
                snprintf(what, sizeof(what), "gate G (seq %c depth %u vs fresh)", what_seq, c.depth);
                if (!logits_match(lg_rb, lg_ref, 0.0f, what)) {
                    failures++;
                } else {
                    n_checked++;
                }
            }
            llama_free(ctx_rb);
        }
        if (!g_shift_skip && failures == failures_before) {
            fprintf(stderr, "rb1b : gate G PASS -- %d rollbacks after a shared ubatch with different pending rollbacks "
                            "match a fresh context exactly, %d refused past the credit\n", n_checked, n_refused);
        }
    }

    // --- Gate H (PCRAM1): a sequence that is NOT in a ubatch but whose cell lies inside that ubatch's cell range
    // gets moved by find_slot: the ubatch's sequences are swapped into one contiguous run of cells and the
    // bystander lands in an "extra" cell, which build_rs re-bases to plane 0. Before the fix the bystander's older
    // snapshot groups did not travel and its rs_valid dropped to 0, so its next speculative rollback was refused
    // and the server aborted in seq_rm ("failed to remove sequence 7 with p0=599" at --parallel 8).
    // The sequential equal split only groups consecutive seq ids, so the cell order must differ from the id
    // order for this to happen: sequences 0, 2, 1 are prefilled one at a time (cells 0, 1, 2) and step one at a
    // time; then one ubatch decodes sequences 0 and 1 together, which swaps sequence 2 out of cell 1. Sequence 2
    // is then rolled back by several depths and its replay compared bitwise against a fresh context.
    {
        constexpr uint32_t n_prefill  = 9;
        constexpr uint32_t n_single   = 8;
        constexpr uint32_t n_replay_h = 3;
        constexpr llama_seq_id by     = 2; // the bystander

        const auto tok_of = [&](llama_seq_id seq, llama_pos pos) {
            return (llama_token) ((5*(uint32_t) pos + 37*(uint32_t) seq + 11) % (uint32_t) n_vocab);
        };
        std::vector<std::vector<llama_token>> toks_h(3, std::vector<llama_token>(n_prefill + n_single + n_replay_h + 2));
        for (llama_seq_id seq = 0; seq < 3; ++seq) {
            for (size_t i = 0; i < toks_h[seq].size(); ++i) {
                toks_h[seq][i] = tok_of(seq, (llama_pos) i);
            }
        }

        const auto make_ctx_h = [&]() {
            auto cparams = common_context_params_to_llama(params);
            cparams.n_seq_max  = 3;
            cparams.n_rs_seq   = n_rs_seq;
            cparams.n_ctx      = 384;
            cparams.n_batch    = 64;
            cparams.n_ubatch   = 64;
            cparams.kv_unified = false;
            return llama_init_from_model(model, cparams);
        };

        struct run { llama_seq_id seq; llama_pos p0; uint32_t n; };
        const auto decode_joint = [&](llama_context * ctx, std::initializer_list<run> runs) {
            uint32_t n_tok = 0;
            for (const run & r : runs) {
                n_tok += r.n;
            }
            llama_batch batch = llama_batch_init(n_tok, 0, 1);
            bool first = true;
            for (const run & r : runs) {
                for (uint32_t i = 0; i < r.n; ++i) {
                    const llama_pos pos = r.p0 + (llama_pos) i;
                    common_batch_add(batch, toks_h[r.seq][pos], pos, { r.seq }, first);
                    first = false;
                }
            }
            const bool ok = llama_decode(ctx, batch) == 0;
            llama_batch_free(batch);
            return ok;
        };

        // one sequence per decode, in the order 0, 2, 1, so the cells hold 0 | 2 | 1
        const auto build = [&](llama_context * ctx, uint32_t n_steps) {
            for (llama_seq_id seq : { 0, 2, 1 }) {
                if (!decode_joint(ctx, { { seq, 0, n_prefill } })) {
                    return false;
                }
            }
            for (uint32_t t = 0; t < n_steps; ++t) {
                const llama_pos pos = (llama_pos) (n_prefill + t);
                for (llama_seq_id seq : { 0, 2, 1 }) {
                    if (!decode_joint(ctx, { { seq, pos, 1 } })) {
                        return false;
                    }
                }
            }
            return true;
        };

        const llama_pos end = (llama_pos) (n_prefill + n_single); // every head is at end - 1

        // the ring layout (qwen35 / qwen35moe / qwen3next) carries the displaced sequence's history and must
        // accept. The shift layout carries it too, but [VSHIFT] credits nothing after 1-token steps (see gate I), and gdn_replay does not carry it yet.
        // A refusal is accepted on those layouts, but a rollback that restores a foreign state is still a failure
        bool ring = false;
        {
            char arch[64] = {};
            llama_model_meta_val_str(model, "general.architecture", arch, sizeof(arch));
            const std::string a = arch;
            const char * env_ring   = getenv("LLAMA_RS_RING");
            const char * env_replay = getenv("LLAMA_GDN_REPLAY");
            ring = (a == "qwen35" || a == "qwen35moe" || a == "qwen3next") &&
                   !(env_ring != nullptr && strcmp(env_ring, "0") == 0) &&
                   !(env_replay != nullptr && strcmp(env_replay, "0") != 0) && !params.gdn_replay;
        }

        int n_checked = 0;
        int n_refused = 0;
        const int failures_before = failures;
        for (uint32_t depth : { 1u, 2u, 4u, n_rs_seq }) {
            const llama_pos p0 = end - (llama_pos) depth;

            std::vector<std::vector<float>> lg_ref;
            {
                llama_context * ctx_ref = make_ctx_h();
                if (ctx_ref == nullptr) { fprintf(stderr, "rb1b : gate H context init failed\n"); return 1; }
                const bool ok = p0 >= (llama_pos) n_prefill &&
                                build(ctx_ref, (uint32_t) (p0 - (llama_pos) n_prefill)) &&
                                replay_capture(ctx_ref, toks_h[by], p0, n_replay_h, by, n_vocab, lg_ref);
                llama_free(ctx_ref);
                if (!ok) {
                    fprintf(stderr, "rb1b : gate H FAIL -- reference decode failed (depth %u)\n", depth);
                    failures++;
                    continue;
                }
            }

            llama_context * ctx_rb = make_ctx_h();
            if (ctx_rb == nullptr) { fprintf(stderr, "rb1b : gate H context init failed\n"); return 1; }
            const bool ok = build(ctx_rb, n_single) &&
                            decode_joint(ctx_rb, { { 0, end, 1 }, { 1, end, 1 } });
            const bool accepted = ok && llama_memory_seq_rm(llama_get_memory(ctx_rb), by, p0, -1);

            std::vector<std::vector<float>> lg_rb;
            if (!ok) {
                fprintf(stderr, "rb1b : gate H FAIL -- schedule failed (depth %u)\n", depth);
                failures++;
            } else if (!accepted && ring) {
                fprintf(stderr, "rb1b : gate H FAIL -- rollback by %u of the displaced bystander was refused\n", depth);
                failures++;
            } else if (!accepted) {
                n_refused++;
            } else if (!replay_capture(ctx_rb, toks_h[by], p0, n_replay_h, by, n_vocab, lg_rb)) {
                fprintf(stderr, "rb1b : gate H FAIL -- replay failed (depth %u)\n", depth);
                failures++;
            } else {
                char what[96];
                snprintf(what, sizeof(what), "gate H (displaced bystander depth %u vs fresh)", depth);
                if (!logits_match(lg_rb, lg_ref, 0.0f, what)) {
                    failures++;
                } else {
                    n_checked++;
                }
            }
            llama_free(ctx_rb);
        }
        if (failures == failures_before) {
            fprintf(stderr, "rb1b : gate H PASS (%s layout) -- %d rollbacks of a sequence displaced by another ubatch match "
                            "a fresh context exactly, %d refused\n", ring ? "ring" : "non-ring", n_checked, n_refused);
        }
    }

    // --- Gate I: gate H with a bystander whose last ubatch is a 4-token draft verification instead of 1-token steps.
    // [VSHIFT] credits only the snapshots of the last ubatch, so gate H restores nothing on the shift layout.
    // Both runs below do the same work and differ only in whether sequences 0 and 1 decode their last token in one ubatch (sequence 2 is swapped out of cell 1) or in two (it stays there).
    {
        const auto tok_of = [&](llama_seq_id seq, llama_pos pos) {
            return (llama_token) ((5*(uint32_t) pos + 37*(uint32_t) seq + 11) % (uint32_t) n_vocab);
        };
        const auto decode = [&](llama_context * ctx, std::initializer_list<llama_seq_id> seqs, llama_pos p0, llama_pos n) {
            llama_batch batch = llama_batch_init(64, 0, 1);
            for (llama_seq_id seq : seqs) {
                for (llama_pos pos = p0; pos < p0 + n; ++pos) {
                    common_batch_add(batch, tok_of(seq, pos), pos, { seq }, true);
                }
            }
            const bool ok = llama_decode(ctx, batch) == 0;
            llama_batch_free(batch);
            return ok;
        };
        std::vector<llama_token> toks_by;
        for (llama_pos pos = 0; pos < 16; ++pos) {
            toks_by.push_back(tok_of(2, pos));
        }
        int n_exact = 0, n_wrong = 0, n_refused = 0;
        for (llama_pos n_rejected : { 1, 2, 3 }) {
            const llama_pos p0 = 13 - n_rejected;
            std::vector<std::vector<float>> lg[2];
            for (int joint : { 0, 1 }) {
                auto cparams = common_context_params_to_llama(params);
                cparams.n_seq_max  = 3;
                cparams.n_rs_seq   = n_rs_seq;
                cparams.n_ctx      = 384;
                cparams.n_batch    = 64;
                cparams.n_ubatch   = 64;
                cparams.kv_unified = false;
                llama_context * ctx = llama_init_from_model(model, cparams);
                if (ctx == nullptr) { fprintf(stderr, "rb1b : gate I context init failed\n"); return 1; }
                bool ok = true;
                for (llama_seq_id seq : { 0, 2, 1 }) { ok = ok && decode(ctx, { seq }, 0, 9); } // cells hold 0 | 2 | 1
                for (llama_seq_id seq : { 0, 2, 1 }) { ok = ok && decode(ctx, { seq }, 9, 4); } // one draft each
                ok = ok && (joint ? decode(ctx, { 0, 1 }, 13, 1) : decode(ctx, { 0 }, 13, 1) && decode(ctx, { 1 }, 13, 1));
                if (ok && llama_memory_seq_rm(llama_get_memory(ctx), 2, p0, -1)) {
                    ok = replay_capture(ctx, toks_by, p0, 3, 2, n_vocab, lg[joint]);
                }
                llama_free(ctx);
                if (!ok) { fprintf(stderr, "rb1b : gate I decode failed\n"); return 1; }
            }
            char what[64];
            snprintf(what, sizeof(what), "gate I (%d of 4 tokens rejected, displaced vs not)", (int) n_rejected);
            if (lg[1].empty()) {
                n_refused++;
            } else if (logits_match(lg[1], lg[0], 0.0f, what)) {
                n_exact++;
            } else {
                n_wrong++;
                failures++;
            }
        }
        fprintf(stderr, "rb1b : gate I %s -- rollbacks of a displaced sequence: %d exact, %d wrong, %d refused\n",
                n_wrong == 0 ? "PASS" : "FAIL", n_exact, n_wrong, n_refused);
    }

    fprintf(stderr, "rb1b : %d gate failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}

struct cache_buffer_collector : llama_io_write_i {
    std::set<ggml_backend_buffer_t> buffers;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        buffers.insert(tensor->buffer);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

static llama_context * init_ctx(llama_model * model, llama_context_params cparams, uint8_t fill) {
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr || fill == 0) {
        return ctx;
    }

    // Use a full ubatch so buffer discovery preserves prefill allocation sizes.
    const uint32_t n_tokens = llama_n_ubatch(ctx);
    if (!decode_tokens(ctx, std::vector<llama_token>(n_tokens, 0), n_tokens)) {
        llama_free(ctx);
        return nullptr;
    }
    llama_synchronize(ctx);
    cache_buffer_collector collector;
    llama_get_memory(ctx)->state_write(collector);
    llama_memory_clear(llama_get_memory(ctx), true);
    if (collector.buffers.empty()) {
        fprintf(stderr, "%s : no cache buffers found\n", __func__);
        llama_free(ctx);
        return nullptr;
    }
    for (auto * buffer : collector.buffers) {
        ggml_backend_buffer_clear(buffer, fill);
    }
    return ctx;
}

static llama_context * make_ctx(const common_params & params, llama_model * model, uint8_t fill) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max = 1;
    cparams.n_rs_seq  = 8;
    cparams.n_batch   = std::max(cparams.n_batch,  (uint32_t) (cparams.n_rs_seq + 1));
    cparams.n_ubatch  = std::max(cparams.n_ubatch, (uint32_t) (cparams.n_rs_seq + 1));
    return init_ctx(model, cparams, fill);
}

static float logit_diff(float a, float b) {
    return std::isfinite(a) && std::isfinite(b) ? std::fabs(a - b) : std::numeric_limits<float>::infinity();
}

static double nmse(const float * a, const float * b, int n) {
    double mse_ab = 0.0;
    double mse_a0 = 0.0;
    for (int i = 0; i < n; i++) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            return std::numeric_limits<double>::infinity();
        }
        const double diff = (double) a[i] - b[i];
        mse_ab += diff*diff;
        mse_a0 += (double) a[i]*a[i];
    }
    return mse_a0 == 0.0 ? (mse_ab == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()) : mse_ab/mse_a0;
}

// Roll back multiple sequences, then replay them in a single batch whose
// per-seq token count exceeds n_ubatch: each seq's replay spans several
// ubatches while its rollback restore is still pending. Compared against a
// reference context that never advanced past the rollback point and decodes
// the identical replay batch.
// true when every backend the context schedules on is a CPU device (no GPU, no accelerator)
static bool ctx_all_cpu(llama_context * ctx) {
    ggml_backend_sched_t sched = ctx->get_sched();
    if (sched == nullptr) {
        return false;
    }
    for (int i = 0; i < ggml_backend_sched_get_n_backends(sched); ++i) {
        ggml_backend_dev_t dev = ggml_backend_get_device(ggml_backend_sched_get_backend(sched, i));
        if (dev == nullptr || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            return false;
        }
    }
    return true;
}

static bool test_multi_seq_split_replay(const common_params & params, llama_model * model, const int n_vocab, uint8_t fill) {
    constexpr uint32_t  n_seqs     = 2;
    constexpr uint32_t  n_ubatch   = 16;
    constexpr uint32_t  n_prompt   = 19;
    constexpr uint32_t  n_rollback = 3;
    constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
    constexpr llama_pos p0         = n_prompt - n_rollback;

    const auto make_ctx_multi = [&]() {
        auto cparams = common_context_params_to_llama(params);
        cparams.n_seq_max  = n_seqs;
        cparams.n_rs_seq   = 8;
        cparams.n_ctx      = 256;
        cparams.n_batch    = 256;
        cparams.n_ubatch   = n_ubatch;
        cparams.kv_unified = false;
        return init_ctx(model, cparams, fill);
    };

    llama_context * ctx_roll = make_ctx_multi();
    llama_context * ctx_ref  = make_ctx_multi();
    if (ctx_roll == nullptr || ctx_ref == nullptr) {
        fprintf(stderr, "%s : failed to init multi-seq contexts\n", __func__);
        return false;
    }

    const auto cleanup = [&]() {
        llama_free(ctx_roll);
        llama_free(ctx_ref);
    };

    if (llama_n_rs_seq(ctx_roll) < n_rollback) {
        fprintf(stderr, "%s : skipping because n_rs_seq is too small\n", __func__);
        cleanup();
        return true;
    }
    if (rs_shift_skip_on(ctx_roll)) {
        // [VSHIFT] the tail is one ubatch of n_rollback tokens; shift-skip only rolls back <= n - 1 of it
        fprintf(stderr, "%s : skipping under LLAMA_RS_SHIFT_SKIP (rollback of a whole ubatch is refused by design)\n", __func__);
        cleanup();
        return true;
    }

    const auto tok = [&](uint32_t seq, llama_pos pos) {
        return (llama_token) ((7*(uint32_t) pos + 31*seq + 1) % (uint32_t) n_vocab);
    };

    bool ok = true;

    // both contexts decode the identical [0, p0) prefill; only ctx_roll decodes
    // the tail, which is then rolled back so its restore is pending at replay
    for (uint32_t s = 0; s < n_seqs && ok; ++s) {
        llama_batch batch = llama_batch_init(n_prompt, 0, 1);
        for (llama_pos pos = 0; pos < (llama_pos) p0; ++pos) {
            common_batch_add(batch, tok(s, pos), pos, { (llama_seq_id) s }, false);
        }
        ok = ok && llama_decode(ctx_roll, batch) == 0;
        ok = ok && llama_decode(ctx_ref,  batch) == 0;

        common_batch_clear(batch);
        for (llama_pos pos = p0; pos < (llama_pos) n_prompt; ++pos) {
            common_batch_add(batch, tok(s, pos), pos, { (llama_seq_id) s }, false);
        }
        ok = ok && llama_decode(ctx_roll, batch) == 0;
        llama_batch_free(batch);

        ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll), (llama_seq_id) s, p0, -1);

        // upstream refuses any second partial removal while one is pending (single-use rs_idx);
        // in this tree rollbacks compose (rb1b gate B), bounded by what the ring still holds.
        // Here 8 slots were filled and 3 are pending, so a further removal of 8 (deeper than
        // the 5 remaining) must be refused and must leave the pending rollback untouched.
        ok = ok && !llama_memory_seq_rm(llama_get_memory(ctx_roll), (llama_seq_id) s,
                                        p0 - (llama_pos) llama_n_rs_seq(ctx_roll), -1);
        ok = ok && llama_memory_seq_pos_max(llama_get_memory(ctx_roll), (llama_seq_id) s) == (llama_pos) p0 - 1;
    }
    if (!ok) {
        fprintf(stderr, "%s : multi-seq prefill/rollback failed\n", __func__);
        cleanup();
        return false;
    }

    llama_batch batch = llama_batch_init(n_seqs*n_replay, 0, 1);
    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t i = 0; i < n_replay; ++i) {
            const llama_pos pos = p0 + (llama_pos) i;
            common_batch_add(batch, tok(s, pos), pos, { (llama_seq_id) s }, true);
        }
    }
    ok = llama_decode(ctx_roll, batch) == 0;
    ok = ok && llama_decode(ctx_ref, batch) == 0;
    llama_batch_free(batch);
    if (!ok) {
        fprintf(stderr, "%s : multi-seq replay decode failed\n", __func__);
        cleanup();
        return false;
    }

    // Both contexts run the identical prefill and the identical replay batch, so the only
    // difference is where ctx_roll's replay starts from: the restored rollback snapshot.
    // Exact on CPU: same ubatch shapes, same kernels, so the logits must match bit for bit.
    // On any other backend the bound is nmse <= 1e-10, which is provisional until a GPU run
    // confirms exactness (the queue owner runs it). It must stay far below what a stale
    // snapshot does here: the tiny test models barely lean on the recurrent state, and the
    // nemotron-h rollback before the snapshot shift moved the logits by only 2e-4 (nmse 3.6e-8),
    // which the old nmse <= 1e-5 bound passed.
    const bool   exact    = ctx_all_cpu(ctx_roll) && ctx_all_cpu(ctx_ref);
    const double nmse_eps = 1e-10;
    const auto mismatch = [&](float diff, double nmse_v) {
        return exact ? diff > 0.0f : !(nmse_v <= nmse_eps);
    };
    const char * rule = exact ? "exact, CPU" : "nmse <= 1e-10, non-CPU backend";

    float    diff_max  = 0.0f;
    uint32_t seq_first = 0;
    int32_t  pos_first = -1;
    double   nmse_ab   = 0.0;
    double   nmse_a0   = 0.0;
    for (uint32_t i = 0; i < n_seqs*n_replay; ++i) {
        const float * l_roll = llama_get_logits_ith(ctx_roll, i);
        const float * l_ref  = llama_get_logits_ith(ctx_ref,  i);
        if (l_roll == nullptr || l_ref == nullptr) {
            fprintf(stderr, "%s : missing multi-seq logits at index %u\n", __func__, i);
            cleanup();
            return false;
        }
        for (int t = 0; t < n_vocab; ++t) {
            const float r = l_roll[t];
            const float f = l_ref[t];
            const float diff = logit_diff(r, f);
            if (diff > 0.0f && pos_first < 0) {
                seq_first = i/n_replay;
                pos_first = p0 + (int32_t) (i%n_replay);
            }
            diff_max = std::max(diff_max, diff);
            if (std::isfinite(r) && std::isfinite(f)) {
                const double d = (double) r - f;
                nmse_ab += d*d;
                nmse_a0 += (double) r*r;
            } else {
                nmse_ab = std::numeric_limits<double>::infinity();
                nmse_a0 = 1.0;
            }
        }
    }
    const double nmse_val = nmse_a0 == 0.0 ? (nmse_ab == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()) : nmse_ab/nmse_a0;

    if (mismatch(diff_max, nmse_val)) {
        fprintf(stderr, "%s : multi-seq split replay logits mismatch (%s; max diff %g, nmse %g, first at seq %u pos %d)\n",
                __func__, rule, (double) diff_max, nmse_val, seq_first, pos_first);
        cleanup();
        return false;
    }

    fprintf(stderr, "%s : multi-seq split replay matched (%s; max diff %g, nmse %g)\n", __func__, rule, (double) diff_max, nmse_val);

    // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
    // in ctx_ref only, then compare identical seq-1-only continuations bitwise
    constexpr uint32_t n_tail = 4;

    {
        llama_batch batch_tail = llama_batch_init(n_tail, 0, 1);
        for (uint32_t i = 0; i < n_tail; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            common_batch_add(batch_tail, tok(0, pos + 7), pos, { 0 }, false);
        }
        ok = llama_decode(ctx_ref, batch_tail) == 0;
        llama_batch_free(batch_tail);
    }

    float diff_tail = 0.0f;
    double nmse_tail_ab = 0.0;
    double nmse_tail_a0 = 0.0;
    for (uint32_t i = 0; i < n_tail && ok; ++i) {
        const llama_pos pos = p0 + (llama_pos) (n_replay + i);
        llama_batch batch_one = llama_batch_init(1, 0, 1);
        common_batch_add(batch_one, tok(1, pos), pos, { 1 }, true);
        ok = llama_decode(ctx_roll, batch_one) == 0;
        ok = ok && llama_decode(ctx_ref, batch_one) == 0;
        llama_batch_free(batch_one);
        if (!ok) {
            break;
        }

        const float * l_roll = llama_get_logits_ith(ctx_roll, 0);
        const float * l_ref  = llama_get_logits_ith(ctx_ref,  0);
        ok = l_roll != nullptr && l_ref != nullptr;
        for (int t = 0; ok && t < n_vocab; ++t) {
            const float r = l_roll[t];
            const float f = l_ref[t];
            diff_tail = std::max(diff_tail, logit_diff(r, f));
            if (std::isfinite(r) && std::isfinite(f)) {
                const double d = (double) r - f;
                nmse_tail_ab += d*d;
                nmse_tail_a0 += (double) r*r;
            } else {
                nmse_tail_ab = std::numeric_limits<double>::infinity();
                nmse_tail_a0 = 1.0;
            }
        }
    }
    const double nmse_tail = nmse_tail_a0 == 0.0 ? (nmse_tail_ab == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()) : nmse_tail_ab/nmse_tail_a0;

    if (!ok || mismatch(diff_tail, nmse_tail)) {
        fprintf(stderr, "%s : seq-1-only decode leaked seq 0 state (%s; ok=%d, max diff %g, nmse %g)\n",
                __func__, rule, ok ? 1 : 0, (double) diff_tail, nmse_tail);
        cleanup();
        return false;
    }

    fprintf(stderr, "%s : seq-1-only decode independent of seq 0 (%s; max diff %g, nmse %g)\n", __func__, rule, (double) diff_tail, nmse_tail);
    cleanup();
    return true;
}

static bool test_fast_commit_verify_accept_parity(const common_params & params, llama_model * model, const int n_vocab, uint8_t fill) {
    auto make_ctx_fv = [&]() {
        auto cparams = common_context_params_to_llama(params);
        cparams.n_seq_max  = 1;
        cparams.n_rs_seq   = 4;
        cparams.n_ctx      = 128;
        cparams.n_batch    = 64;
        cparams.n_ubatch   = 64;
        cparams.kv_unified = false;
        return init_ctx(model, cparams, fill);
    };

    bool fv_active = false;
    {
        llama_context * probe = make_ctx_fv();
        if (probe == nullptr) {
            fprintf(stderr, "%s : failed to init probe context\n", __func__);
            return false;
        }
        if (llama_n_rs_seq(probe) < 4) {
            fprintf(stderr, "%s : skipping because n_rs_seq (%u) < 4\n", __func__, llama_n_rs_seq(probe));
            llama_free(probe);
            return true;
        }
        const auto * recr = recurrent_of(probe);
        fv_active = recr != nullptr && recr->fast_ssm_verify;
        llama_free(probe);
    }

    auto tok = [&](llama_pos pos) -> llama_token {
        return (llama_token) ((13u * (uint32_t) pos + 5u) % (uint32_t) n_vocab);
    };

    auto decode_span = [&](llama_context * ctx, llama_pos pos0, uint32_t count, bool logits_last) -> bool {
        llama_batch batch = llama_batch_init(count, 0, 1);
        for (uint32_t i = 0; i < count; ++i) {
            const llama_pos p = pos0 + (llama_pos) i;
            common_batch_add(batch, tok(p), p, { 0 }, logits_last && (i + 1 == count));
        }
        const bool ok = llama_decode(ctx, batch) == 0;
        llama_batch_free(batch);
        return ok;
    };

    auto check_logits = [&](const float * got, const float * ref, bool strict_exact, const char * tag) -> bool {
        if (got == nullptr || ref == nullptr) {
            fprintf(stderr, "%s : %s missing logits\n", __func__, tag);
            return false;
        }
        float diff_max = 0.0f;
        for (int t = 0; t < n_vocab; ++t) {
            diff_max = std::max(diff_max, logit_diff(got[t], ref[t]));
        }
        const double err = nmse(got, ref, n_vocab);
        if (strict_exact) {
            if (err > 1e-10) {
                fprintf(stderr, "%s : %s strict parity mismatch (max_diff=%g, nmse=%g)\n",
                        __func__, tag, (double) diff_max, err);
                return false;
            }
        } else if (!(err <= 1e-7 && diff_max <= 1e-3f)) {
            fprintf(stderr, "%s : %s verify parity mismatch (max_diff=%g, nmse=%g)\n",
                    __func__, tag, (double) diff_max, err);
            return false;
        }
        return true;
    };

    // Part A/B: Verify batch widths T = 5 (accept = 0..4) and T = 4 (accept = 0..3)
    for (uint32_t verify_w : { 5u, 4u }) {
        for (uint32_t accept = 0; accept < verify_w; ++accept) {
            const uint32_t keep     = accept + 1;
            const uint32_t rb       = verify_w - keep;
            const llama_pos pos_v2  = 14;
            const llama_pos keep_end = pos_v2 + (llama_pos) keep - 1;

            llama_context * ctx_rb  = make_ctx_fv();
            llama_context * ctx_ref = make_ctx_fv();
            if (ctx_rb == nullptr || ctx_ref == nullptr) {
                fprintf(stderr, "%s : context alloc failed\n", __func__);
                if (ctx_rb)  { llama_free(ctx_rb); }
                if (ctx_ref) { llama_free(ctx_ref); }
                return false;
            }

            bool ok = decode_span(ctx_rb, 0, 9, false) &&
                      decode_span(ctx_rb, 9, 5, false) &&
                      decode_span(ctx_rb, pos_v2, verify_w, false);
            ok = ok && decode_span(ctx_ref, 0, 9, false) &&
                       decode_span(ctx_ref, 9, 5, false) &&
                       decode_span(ctx_ref, pos_v2, keep, false);

            llama_memory_t mem_rb = llama_get_memory(ctx_rb);
            if (ok && rb > 0) {
                const bool      shift_skip   = rs_shift_skip_on(ctx_rb);
                const llama_pos over_deep_p0 = (verify_w <= 4u && !shift_skip) ? (pos_v2 - 1) : pos_v2;
                ok = llama_memory_seq_rm(mem_rb, 0, keep_end + 1, -1) &&
                     llama_memory_seq_pos_max(mem_rb, 0) == keep_end;
                // Rolling back beyond rs_valid (verify_w tokens under shift-skip, n_rs_seq+1 otherwise) -> must refuse and keep pos_max
                if (ok && (llama_memory_seq_rm(mem_rb, 0, over_deep_p0, -1) || llama_memory_seq_pos_max(mem_rb, 0) != keep_end)) {
                    fprintf(stderr, "%s : over-deep rollback after T=%u accept=%u was accepted\n",
                            __func__, verify_w, accept);
                    ok = false;
                }
            }

            if (ok) {
                ok = decode_one(ctx_rb, tok(keep_end + 1), keep_end + 1) &&
                     decode_one(ctx_ref, tok(keep_end + 1), keep_end + 1);
            }
            if (ok) {
                char tag[96];
                snprintf(tag, sizeof(tag), "T=%u accept=%u step1 (fast_verify=%d)", verify_w, accept, fv_active ? 1 : 0);
                ok = check_logits(llama_get_logits_ith(ctx_rb, 0), llama_get_logits_ith(ctx_ref, 0),
                                  rb == 0, tag);
            }

            // Follow immediately with another T = 5 verify round after rollback
            if (ok) {
                const llama_pos pos_v3 = keep_end + 2;
                ok = decode_span(ctx_rb, pos_v3, 5, true) &&
                     decode_span(ctx_ref, pos_v3, 5, true);
                if (ok) {
                    char tag[96];
                    snprintf(tag, sizeof(tag), "T=%u accept=%u follow5", verify_w, accept);
                    ok = check_logits(llama_get_logits_ith(ctx_rb, -1), llama_get_logits_ith(ctx_ref, -1),
                                      rb == 0, tag);
                }
            }

            llama_free(ctx_rb);
            llama_free(ctx_ref);
            if (!ok) {
                return false;
            }
        }
    }

    // Part C1: Composed fast-verify rollbacks (2 + 2 vs 4 for T=5, accept=0) match bitwise / 1e-10
    {
        llama_context * ctx_comp = make_ctx_fv();
        llama_context * ctx_one  = make_ctx_fv();
        if (ctx_comp == nullptr || ctx_one == nullptr) {
            fprintf(stderr, "%s : composed context alloc failed\n", __func__);
            if (ctx_comp) { llama_free(ctx_comp); }
            if (ctx_one)  { llama_free(ctx_one); }
            return false;
        }
        const bool strict_cpu = ctx_all_cpu(ctx_comp) && ctx_all_cpu(ctx_one);
        bool ok = decode_span(ctx_comp, 0, 9, false) && decode_span(ctx_comp, 9, 5, false) && decode_span(ctx_comp, 14, 5, false);
        ok = ok && decode_span(ctx_one,  0, 9, false) && decode_span(ctx_one,  9, 5, false) && decode_span(ctx_one,  14, 5, false);

        llama_memory_t m_comp = llama_get_memory(ctx_comp);
        llama_memory_t m_one  = llama_get_memory(ctx_one);
        ok = ok && llama_memory_seq_rm(m_comp, 0, 17, -1) &&
                   llama_memory_seq_rm(m_comp, 0, 15, -1) &&
                   llama_memory_seq_rm(m_one,  0, 15, -1) &&
                   llama_memory_seq_pos_max(m_comp, 0) == 14 &&
                   llama_memory_seq_pos_max(m_one,  0) == 14;
        ok = ok && decode_one(ctx_comp, tok(15), 15) &&
                   decode_one(ctx_one,  tok(15), 15);
        if (ok) {
            const float * lc = llama_get_logits_ith(ctx_comp, 0);
            const float * lo = llama_get_logits_ith(ctx_one,  0);
            if (!check_logits(lc, lo, true, "composed 2+2 vs 4")) {
                ok = false;
            } else if (strict_cpu) {
                for (int t = 0; t < n_vocab; ++t) {
                    if (logit_diff(lc[t], lo[t]) > 0.0f) {
                        fprintf(stderr, "%s : composed 2+2 vs 4 CPU bit diff at token %d\n", __func__, t);
                        ok = false;
                        break;
                    }
                }
            }
        }
        llama_free(ctx_comp);
        llama_free(ctx_one);
        if (!ok) {
            return false;
        }
    }

    // Part C2: state_write + state_read while pending_rb == 3 (T=5, accept=1) + restore into dirty ctx
    {
        llama_context * ctx_src   = make_ctx_fv();
        llama_context * ctx_dirty = make_ctx_fv();
        if (ctx_src == nullptr || ctx_dirty == nullptr) {
            fprintf(stderr, "%s : state roundtrip context alloc failed\n", __func__);
            if (ctx_src)   { llama_free(ctx_src); }
            if (ctx_dirty) { llama_free(ctx_dirty); }
            return false;
        }
        bool ok = decode_span(ctx_src, 0, 9, false) &&
                  decode_span(ctx_src, 9, 5, false) &&
                  decode_span(ctx_src, 14, 5, false) &&
                  llama_memory_seq_rm(llama_get_memory(ctx_src), 0, 16, -1); // accept=1 (keep 14..15, rb=3)

        std::vector<uint8_t> blob;
        size_t got = 0;
        if (ok) {
            blob.resize(llama_state_seq_get_size(ctx_src, 0));
            got = llama_state_seq_get_data(ctx_src, blob.data(), blob.size(), 0);
            ok = got > 0;
        }
        // Dirty target with its own ping-pong round and pending rollback before restoring
        ok = ok && decode_span(ctx_dirty, 0, 9, false) &&
                   decode_span(ctx_dirty, 9, 5, false) &&
                   llama_memory_seq_rm(llama_get_memory(ctx_dirty), 0, 11, -1);
        if (ok) {
            ok = llama_state_seq_set_data(ctx_dirty, blob.data(), got, 0) > 0;
        }
        ok = ok && decode_one(ctx_src, tok(16), 16) &&
                   decode_one(ctx_dirty, tok(16), 16);
        if (ok) {
            ok = check_logits(llama_get_logits_ith(ctx_src, 0), llama_get_logits_ith(ctx_dirty, 0),
                              true, "fast-verify state_write/read dirty");
        }
        llama_free(ctx_src);
        llama_free(ctx_dirty);
        if (!ok) {
            return false;
        }
    }

    // Part C3: Finding #1 regression - 2-token rollback from ordinary snapshots leaves r_idx == 2;
    // the immediately following T = 5 verify batch must decline fast ping-pong (preserving plane 2)
    // and match a fresh reference across both immediate logits and a follow-up verify round.
    {
        llama_context * ctx_rb  = make_ctx_fv();
        llama_context * ctx_ref = make_ctx_fv();
        if (ctx_rb == nullptr || ctx_ref == nullptr) {
            fprintf(stderr, "%s : part C3 context alloc failed\n", __func__);
            if (ctx_rb)  { llama_free(ctx_rb); }
            if (ctx_ref) { llama_free(ctx_ref); }
            return false;
        }
        // Prompt 9 + ordinary 6-token batch (> max verify width 5, fills ordinary planes 0..4),
        // then roll back 2 tokens so rs_idx == 2 before a T = 5 verify batch.
        bool ok = decode_span(ctx_rb,  0, 9, false) &&
                  decode_span(ctx_rb,  9, 6, false) &&
                  decode_span(ctx_ref, 0, 9, false) &&
                  decode_span(ctx_ref, 9, 4, false);
        llama_memory_t mem_rb = llama_get_memory(ctx_rb);
        ok = ok && llama_memory_seq_rm(mem_rb, 0, 13, -1) &&
                   llama_memory_seq_pos_max(mem_rb, 0) == 12;
        if (ok) {
            ok = decode_span(ctx_rb,  13, 5, true) &&
                 decode_span(ctx_ref, 13, 5, true);
            if (ok) {
                ok = check_logits(llama_get_logits_ith(ctx_rb, -1), llama_get_logits_ith(ctx_ref, -1),
                                  false, "r_idx=2 -> T=5");
            }
        }
        // Roll back 1 token after ordinary-path verify recovery (r_idx == 1 <= 1), decode a fresh
        // T = 5 verify round (re-entering ping-pong verify), roll back 2, and continue to verify recovery.
        if (ok) {
            ok = llama_memory_seq_rm(mem_rb, 0, 17, -1) &&
                 llama_memory_seq_pos_max(mem_rb, 0) == 16 &&
                 decode_span(ctx_rb, 17, 5, false) &&
                 llama_memory_seq_rm(mem_rb, 0, 20, -1) &&
                 llama_memory_seq_pos_max(mem_rb, 0) == 19 &&
                 decode_one(ctx_rb, tok(20), 20);
            llama_context * ctx_ref2 = make_ctx_fv();
            if (ctx_ref2 == nullptr) {
                ok = false;
            } else {
                ok = ok && decode_span(ctx_ref2, 0, 9, false) &&
                           decode_span(ctx_ref2, 9, 4, false) &&
                           decode_span(ctx_ref2, 13, 4, false) &&
                           decode_span(ctx_ref2, 17, 3, false) &&
                           decode_one(ctx_ref2, tok(20), 20);
                if (ok) {
                    ok = check_logits(llama_get_logits_ith(ctx_rb, -1), llama_get_logits_ith(ctx_ref2, -1),
                                      false, "r_idx=2 -> T=5 -> rb1 -> T=5 -> rb2");
                }
                llama_free(ctx_ref2);
            }
        }
        llama_free(ctx_rb);
        llama_free(ctx_ref);
        if (!ok) {
            return false;
        }
    }

    fprintf(stderr, "%s : verify accept=0..4 parity PASS (fast_ssm_verify=%d, fill=0x%02x)\n",
            __func__, fv_active ? 1 : 0, fill);
    return true;
}

static int test_rollback(const common_params & params, llama_model * model, uint8_t fill) {
    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int           n_vocab = llama_vocab_n_tokens(vocab);

    // TODO: use smart pointers
    llama_context * ctx_src = make_ctx(params, model, fill);
    llama_context * ctx_dst = make_ctx(params, model, fill);
    if (ctx_src == nullptr || ctx_dst == nullptr) {
        fprintf(stderr, "%s : failed to init contexts\n", __func__);
        return 1;
    }

    if (llama_n_rs_seq(ctx_src) == 0) {
        fprintf(stderr, "%s : skipping because n_rs_seq is disabled\n", __func__);
        llama_free(ctx_src);
        llama_free(ctx_dst);
        return 0;
    }

    std::vector<llama_token> tokens;
    if (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE) {
        tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
    } else {
        tokens = common_tokenize(ctx_src, "The quick brown fox jumps over the lazy dog", true);
    }
    const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src);
    constexpr uint32_t n_rollback = 3;
    if (n_rs_seq < n_rollback) {
        fprintf(stderr, "%s : skipping because n_rs_seq is too small\n", __func__);
        llama_free(ctx_src);
        llama_free(ctx_dst);
        return 0;
    }
    if (tokens.empty()) {
        fprintf(stderr, "%s : not enough prompt tokens\n", __func__);
        return 1;
    }
    tokens.resize(n_rs_seq + 1, tokens.back());

    const uint32_t  n_tokens     = tokens.size();
    const llama_pos rollback_pos = (llama_pos) n_tokens - n_rollback;

    // Decode the full prompt on the source, then roll back three positions.
    // Replaying them crosses DSV4's ratio-4 compressor boundary.
    // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
    if (!decode_tokens(ctx_src, tokens, n_tokens)) {
        fprintf(stderr, "%s : failed to decode prompt\n", __func__);
        return 1;
    }
    if (!llama_memory_seq_rm(llama_get_memory(ctx_src), 0, rollback_pos, -1)) {
        fprintf(stderr, "%s : rollback failed\n", __func__);
        return 1;
    }

    // Save the rolled-back state and restore it into a fresh context.
    common_prompt_checkpoint ckpt;
    ckpt.update_tgt(ctx_src, 0, 0);
    ckpt.load_tgt(ctx_dst, 0, 0);

    constexpr float nmse_eps = 0.0;
    std::vector<std::vector<float>> logits_src_replay(n_rollback);
    const auto replay_and_compare = [&](const char * mode) {
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src, tokens[pos], pos) ||
                !decode_one(ctx_dst, tokens[pos], pos)) {
                fprintf(stderr, "%s : %s replay failed at position %d\n", __func__, mode, pos);
                return false;
            }

            const float * logits_src = llama_get_logits_ith(ctx_src, 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst, 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                fprintf(stderr, "%s : missing %s logits at position %d\n", __func__, mode, pos);
                return false;
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);
            const double nmse_val = nmse(logits_src, logits_dst, n_vocab);
            int token_first = -1;
            for (int token = 0; token < n_vocab; ++token) {
                if (logit_diff(logits_src[token], logits_dst[token]) > 0.0f && token_first < 0) {
                    token_first = token;
                }
            }
            if (nmse_val > nmse_eps) {
                fprintf(stderr, "%s : %s logits mismatch at position %d, first token %d, nmse %g\n",
                        __func__, mode, pos, token_first, nmse_val);
                return false;
            }
        }
        return true;
    };
    if (!replay_and_compare("full")) {
        return 1;
    }

    // TODO: this test is invalid because RS rollback is only correct once after a ubatch with more than n_rs_seq tokens
    //       this is not the case here. add asserts and guardrails to prevent such attempts
    //if (!llama_memory_seq_rm(llama_get_memory(ctx_src), 0, rollback_pos, -1) ||
    //    !llama_memory_seq_rm(llama_get_memory(ctx_dst), 0, rollback_pos, -1)) {
    //    fprintf(stderr, "%s : partial rollback failed\n", __func__);
    //    return 1;
    //}

    //constexpr llama_state_seq_flags partial_flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    //common_prompt_checkpoint ckpt_partial;
    //ckpt_partial.update_tgt(ctx_src, 0, partial_flags);
    //ckpt_partial.load_tgt(ctx_dst, 0, partial_flags);

    //if (!replay_and_compare("partial")) {
    //    return 1;
    //}

    // Repeat the load into a context that already has its own rollback state:
    // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
    // non-zero at load time. The restore must wipe that state and still match.
    llama_context * ctx_dirty = make_ctx(params, model, fill);
    if (ctx_dirty == nullptr) {
        fprintf(stderr, "%s : failed to init dirty ctx\n", __func__);
        return 1;
    }

    std::vector<llama_token> noise = tokens;
    for (auto & t : noise) {
        t = (t + 1) % n_vocab;
        if (t < 0) {
            t = 0;
        }
    }
    if (!decode_tokens(ctx_dirty, noise, n_tokens)) {
        fprintf(stderr, "%s : dirty prompt decode failed\n", __func__);
        return 1;
    }
    if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty), 0, rollback_pos, -1)) {
        fprintf(stderr, "%s : dirty rollback failed\n", __func__);
        return 1;
    }

    ckpt.load_tgt(ctx_dirty, 0, 0);

    for (uint32_t i = 0; i < n_rollback; ++i) {
        const llama_pos pos = rollback_pos + i;
        if (!decode_one(ctx_dirty, tokens[pos], pos)) {
            fprintf(stderr, "%s : dirty replay failed at position %d\n", __func__, pos);
            return 1;
        }

        const float * logits_dirty = llama_get_logits_ith(ctx_dirty, 0);
        if (logits_dirty == nullptr) {
            fprintf(stderr, "%s : missing dirty logits at position %d\n", __func__, pos);
            return 1;
        }

        const double nmse_dirty = nmse(logits_src_replay[i].data(), logits_dirty, n_vocab);
        int token_first = -1;
        for (int token = 0; token < n_vocab; ++token) {
            if (logit_diff(logits_src_replay[i][token], logits_dirty[token]) > 0.0f && token_first < 0) {
                token_first = token;
            }
        }
        if (nmse_dirty > nmse_eps) {
            fprintf(stderr, "%s : dirty-ctx logits mismatch at position %d, first token %d, nmse %g\n",
                    __func__, pos, token_first, nmse_dirty);
            return 1;
        }
    }

    // fork (bookkeep): no-op suffix removals preserve pooled keys and the next decode.
    if (auto * idx = dynamic_cast<llama_memory_hybrid_idx *>(llama_get_memory(ctx_src))) {
        if (idx->get_mem_idx() && idx->get_kpool() > 0) {
            llama_pos pos = n_tokens;
            const llama_pos pooled_end = std::max<llama_pos>(pos, 2*idx->get_kpool() + 3);
            const bool optimized = common_get_env("LLAMA_BOOKKEEP_KV") == "1";
            for (; pos < pooled_end + 4; ++pos) {
                if (pos >= pooled_end) {
                    const auto stale_before = idx->mem_idx_stale_get();
                    const auto & cells = idx->get_mem_idx()->get_cells(0);
                    const auto positions_before = cells.seq_pos_get(0);
                    const llama_pos p0 = pos + (pos - pooled_end);
                    if (!llama_memory_seq_rm(llama_get_memory(ctx_src), 0, p0, -1) ||
                            cells.seq_pos_get(0) != positions_before ||
                            (optimized && idx->mem_idx_stale_get() != stale_before)) {
                        fprintf(stderr, "%s : no-op suffix removal changed indexer metadata at %d\n", __func__, pos);
                        return 1;
                    }
                }
                const llama_token token = tokens[(size_t) pos % tokens.size()];
                if (!decode_one(ctx_src, token, pos) || !decode_one(ctx_dst, token, pos)) {
                    fprintf(stderr, "%s : no-op suffix continuation decode failed at %d\n", __func__, pos);
                    return 1;
                }
                const float * a = llama_get_logits_ith(ctx_src, 0);
                const float * b = llama_get_logits_ith(ctx_dst, 0);
                if (!a || !b || nmse(a, b, n_vocab) != 0.0) {
                    fprintf(stderr, "%s : no-op suffix changed next-decode logits at %d\n", __func__, pos);
                    return 1;
                }
            }
            fprintf(stderr, "%s : no-op indexer suffix removals preserve next-decode logits after two full pools\n", __func__);
        }
    }

    fprintf(stderr, "%s : recurrent rollback checkpoint restored successfully\n", __func__);

    // RB1b reader-bound gates. Run after the original checkpoint test so a failure here is
    // unambiguously the new bookkeeping and not the pre-existing path -- and only after the
    // three contexts above are freed, because on a 27B model each rs cache is over a GiB and
    // holding the originals alive alongside the gates' own is an out-of-memory, not a result.
    llama_free(ctx_src);
    llama_free(ctx_dst);
    llama_free(ctx_dirty);

    // RB1b reader-bound gates (the contexts above are freed): n_rs_seq matches make_ctx's cparams
    if (run_rb1b_gates(params, model, tokens, 8, n_vocab) != 0) {
        return 1;
    }

    if (!test_multi_seq_split_replay(params, model, n_vocab, fill)) {
        return 1;
    }

    if (!test_fast_commit_verify_accept_parity(params, model, n_vocab, fill)) {
        return 1;
    }

    return 0;
}

static bool test_single_seq_reserve(const common_params & params, llama_model * model) {
    auto cparams = common_context_params_to_llama(params);
    cparams.n_seq_max = 2;
    cparams.kv_unified = false;
    cparams.n_ctx = 256;
    cparams.n_batch = cparams.n_ubatch = 32;
    llama_context_ptr ctx(llama_init_from_model(model, cparams));
    if (!ctx) { return false; }
    auto * memory = ctx->get_memory();
    if (!memory) { return false; }
    // Odd token counts must not be rounded to the number of configured slots.
    for (uint32_t rows : {1u, 3u, 9u}) {
        auto view = memory->init_full_single_seq();
        if (dynamic_cast<llama_memory_hybrid_idx *>(memory)) {
            const auto * idx_view = dynamic_cast<const llama_memory_hybrid_idx_context *>(view.get());
            if (!idx_view) { return false; }
            if (idx_view->get_idx() && (idx_view->get_n_stream() != 1 ||
                    idx_view->get_idx()->get_n_kv() != idx_view->get_attn()->get_n_kv())) { return false; }
        }
        if (!view || !ctx->graph_reserve(rows, 1, 1, view.get())) { return false; }
    }
    // Narrowing a reservation must not narrow the live cache or the next full view.
    auto full = memory->init_full();
    if (dynamic_cast<llama_memory_hybrid_idx *>(memory)) {
        const auto * idx_view = dynamic_cast<const llama_memory_hybrid_idx_context *>(full.get());
        if (!idx_view) { return false; }
        if (idx_view->get_idx() && idx_view->get_n_stream() != 2) { return false; }
    }
    if (!full || !ctx->graph_reserve(4, 2, 2, full.get()) ||
            memory->seq_pos_max(0) >= 0 || memory->seq_pos_max(1) >= 0) { return false; }
    fprintf(stderr, "single-sequence full-cache graph reservation PASS\n");
    return true;
}

static bool test_live_kv_fork(llama_context * ctx, const llama_model * model, bool expect_cow) {
    if (llama_kv_cow_enabled(ctx) != expect_cow) {
        fprintf(stderr, "live KV fork: expected CUDA CoW to be %s\n", expect_cow ? "enabled" : "disabled");
        return false;
    }
    const auto * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const auto prompt = common_tokenize(vocab, "The following is a list of words: apple", true, false);
    auto * memory = llama_get_memory(ctx);
    const auto * hybrid = dynamic_cast<const llama_memory_hybrid_idx *>(memory);
    if (!hybrid || !hybrid->has_idx_ring() || llama_n_seq_max(ctx) < 2) {
        fprintf(stderr, "live KV fork: requires two sequences and a wrapped raw index ring\n");
        return false;
    }
    const llama_pos prefix_size = std::max({12007u, 2*llama_n_batch(ctx) + 7, hybrid->get_idx_ring_rows() + 7});
    const auto prefill = [&](llama_seq_id seq) {
        for (llama_pos pos = 0; pos < prefix_size;) {
            const int count = std::min<llama_pos>(llama_n_batch(ctx), prefix_size - pos);
            llama_batch batch = llama_batch_init(count, 0, 1);
            for (int i = 0; i < count; ++i) {
                const llama_pos index = pos + i;
                common_batch_add(batch, index < (llama_pos) prompt.size() ? prompt[index] : prompt.back(),
                        index, {seq}, i + 1 == count);
            }
            const bool ok = llama_decode(ctx, batch) == 0;
            llama_batch_free(batch);
            if (!ok) {
                return false;
            }
            pos += count;
        }
        return true;
    };
    const auto suffix = common_tokenize(vocab, " red green blue gold", false, false);
    if (prompt.empty() || suffix.size() < 2) {
        return false;
    }

    const auto trace_path = common_get_env("LLAMA_TEST_LIVE_KV_FORK_TRACE");
    // Copy mode records the same mixed batch that CoW mode must reproduce.
    std::unique_ptr<FILE, int (*)(FILE *)> trace(
            trace_path.empty() ? nullptr : fopen(trace_path.c_str(), expect_cow ? "rb" : "wb"), fclose);
    if (!trace_path.empty() && !trace) {
        return false;
    }
    bool parity = true;
    for (llama_seq_id released : {0, 1}) {
        llama_memory_clear(memory, true);
        if (!prefill(0)) {
            return false;
        }
        llama_memory_seq_cp(memory, 0, 1, -1, -1);
        if (!llama_memory_update(ctx)) {
            return false;
        }
        if (expect_cow) {
            const auto * attn = hybrid->get_mem_attn();
            auto * key = attn->get_k_storage(attn->get_layer_ids().front());
            auto * cuda = ggml_backend_reg_by_name("CUDA");
            using fail_fn = void (*)(ggml_backend_buffer_t, int, bool);
            auto * fail = reinterpret_cast<fail_fn>(ggml_backend_reg_get_proc_address(cuda, "ggml_backend_cuda_elastic_fail_next"));
            if (!key || !fail) {
                return false;
            }
            fail(key->buffer, -1, true);
            llama_batch rejected = llama_batch_init(1, 0, 1);
            common_batch_add(rejected, suffix[1], prefix_size, {1}, true);
            const int rc = llama_decode(ctx, rejected);
            llama_batch_free(rejected);
            if (rc != 1 || llama_kv_cow_write_failure(ctx) != 1 ||
                    llama_memory_seq_pos_max(memory, 0) != prefix_size - 1 ||
                    llama_memory_seq_pos_max(memory, 1) != prefix_size - 1) {
                fprintf(stderr, "live KV fork: detach failure was not isolated to sequence 1\n");
                return false;
            }
        }
        llama_batch batch = llama_batch_init(2, 0, 1);
        for (llama_seq_id seq : {0, 1}) {
            common_batch_add(batch, suffix[seq], prefix_size, {seq}, true);
        }
        const bool ok = llama_decode(ctx, batch) == 0;
        llama_batch_free(batch);
        if (!ok) {
            return false;
        }
        std::vector<float> mixed[2];
        for (llama_seq_id seq : {0, 1}) {
            const float * logits = llama_get_logits_ith(ctx, seq);
            if (!logits) {
                return false;
            }
            mixed[seq].assign(logits, logits + n_vocab);
        }
        const llama_seq_id survivor = 1 - released;
        if (!llama_memory_seq_rm(memory, released, -1, -1) ||
                !decode_one_seq(ctx, suffix[survivor], prefix_size + 1, survivor)) {
            return false;
        }
        const float * survivor_logits = llama_get_logits_ith(ctx, 0);
        if (!survivor_logits) {
            return false;
        }
        const std::vector<float> after_release(survivor_logits, survivor_logits + n_vocab);
        if (trace) {
            const std::vector<float> * rows[] = {&mixed[0], &mixed[1], &after_release};
            for (const auto * row : rows) {
                if (expect_cow) {
                    std::vector<float> reference(row->size());
                    if (fread(reference.data(), sizeof(float), reference.size(), trace.get()) != reference.size() ||
                            std::memcmp(reference.data(), row->data(), row->size()*sizeof(float)) != 0) {
                        fprintf(stderr, "live KV fork: copy/CoW logit mismatch after release order %d\n", released);
                        return false;
                    }
                } else if (fwrite(row->data(), sizeof(float), row->size(), trace.get()) != row->size()) {
                    return false;
                }
            }
        }

        for (llama_seq_id seq : {0, 1}) {
            llama_memory_clear(memory, true);
            if (!prefill(seq) || !decode_one_seq(ctx, suffix[seq], prefix_size, seq)) {
                return false;
            }
            const float * logits = llama_get_logits_ith(ctx, 0);
            if (!logits) {
                return false;
            }
            parity &= logits_match({mixed[seq]}, {std::vector<float>(logits, logits + n_vocab)}, 0.02f, "live fork mixed suffix");
            if (seq == survivor) {
                if (!decode_one_seq(ctx, suffix[seq], prefix_size + 1, seq)) {
                    return false;
                }
                logits = llama_get_logits_ith(ctx, 0);
                if (!logits) {
                    return false;
                }
                parity &= logits_match({after_release}, {std::vector<float>(logits, logits + n_vocab)}, 0.02f, "live fork survivor");
            }
        }
    }
    if (parity) {
        fprintf(stderr, "live KV fork: divergent mixed suffixes and both release orders match independent replays\n");
    }
    // Trace mode compares identical mixed batches with and without CoW;
    // independent replay can differ even on the existing copy path.
    if (!trace) {
        return parity;
    }
    if (!expect_cow) {
        return fclose(trace.release()) == 0;
    }
    if (fgetc(trace.get()) != EOF || ferror(trace.get())) {
        return false;
    }
    fprintf(stderr, "live KV fork: copy/CoW logits match exactly for mixed suffixes and both release orders\n");
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");

    common_params params;
    params.sampling.seed = 1234;
    params.n_predict = 1;

    common_init();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) {
        return 1;
    }

    ggml_backend_load_all();

    common_init_result_ptr llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    if (model == nullptr) {
        fprintf(stderr, "%s : failed to init model\n", __func__);
        return 1;
    }

    const auto fork_test = common_get_env("LLAMA_TEST_LIVE_KV_FORK");
    if (fork_test == "1" || fork_test == "copy") {
        return test_live_kv_fork(llama_init->context(), model, fork_test == "1") ? 0 : 1;
    }

    if (!llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)) {
        fprintf(stderr, "%s : skipping for non-recurrent model\n", __func__);
        return 0;
    }

    if (common_get_env("LLAMA_TEST_B1_SINGLE_SEQ_RESERVE") == "1") {
        return test_single_seq_reserve(params, model) ? 0 : 1;
    }

    for (uint8_t fill : { 0, 0x3e }) {
        fprintf(stderr, "%s : testing with cache fill 0x%02x\n", __func__, fill);
        if (test_rollback(params, model, fill) != 0) {
            return 1;
        }
    }

    return 0;
}
