// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_arch_from_string

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

// roll back multiple sequences, then replay them in a single batch whose per-seq token count exceeds n_ubatch: each
// seq's replay spans several ubatches while its rollback restore is still pending. Compared against a reference context
// that never advanced past the rollback point and decodes the identical replay batch. Only the first replayed token of
// each seq is compared.
struct case_multi_seq_split_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "replay"; }

    const char * description() const override {
        return "replay rolled-back sequences in a batch wider than n_ubatch, against a reference context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_seqs     = 2;
        constexpr uint32_t  n_ubatch   = 16;
        constexpr uint32_t  n_prompt   = 20;
        constexpr uint32_t  n_rollback = 3;
        constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
        constexpr llama_pos p0         = n_prompt - n_rollback;

        // both contexts have the same layout, only what they decode differs
        const auto make_ctx_multi = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 512;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seqs;
            opts.n_rs_seq   = 8;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_roll = make_ctx_multi();
        llama_context_ptr ctx_ref  = make_ctx_multi();
        if (!ctx_roll || !ctx_ref) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx_roll.get()) < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        const auto tok = [&](uint32_t seq, llama_pos pos) {
            return gen_token(n_vocab, (llama_seq_id) seq, pos);
        };

        bool ok = true;

        // keep the anchor at p0 - 1 when rolling back the tail
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);

            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) n_prompt);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);

            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0, -1);

            // fork (RB1b): a second partial removal while one is pending composes with it (1 + 1 = a rollback of 2)
            //   when the snapshots reach that deep (upstream refuses it: single-use pending rollback). When accepted,
            //   re-decode the removed token so both contexts again end at p0 - 1; the replay below then also checks
            //   that the composed rollback restored the right state
            if (ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0 - 1, -1)) {
                ok = decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq prefill / rollback failed");

        // all seqs replay in a single batch
        const auto decode_replay = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (uint32_t s = 0; s < n_seqs; ++s) {
                for (uint32_t i = 0; i < n_replay; ++i) {
                    const llama_pos pos = p0 + (llama_pos) i;
                    batch.add(tok(s, pos), pos, (llama_seq_id) s, true);
                }
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        ok = decode_replay(ctx_roll.get()) && decode_replay(ctx_ref.get());
        CTX_REQUIRE(ok, "the multi-seq replay decode failed");

        // the first replayed token of each seq reads the state right after the rollback, so its
        //   logits should match; the later tokens are not compared because small state
        //   differences at the start grow with each replayed token
        // random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4
        constexpr float nmse_eps = 1e-4f;

        logits_diff diff;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t i = s*n_replay; // first replayed token of this seq

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), i);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  i);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing multi-seq logits at index %u\n", __func__, i);
                return case_result::fail();
            }

            diff.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                "multi-seq split replay logits mismatch (max diff " + std::to_string(diff.diff_max) +
                ", nmse " + std::to_string(diff.nmse()) + ", first difference at index " + std::to_string(diff.i_first) + ")");

        TLOG_INF("%s: multi-seq split replay matched (max diff %g, nmse %g)\n", __func__, (double) diff.diff_max, diff.nmse());

        // the replay above can leave the 2 contexts in slightly different states, and the tail
        //   below assumes they start from the same state - so copy the roll state into ref
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            std::vector<uint8_t> state;

            ok = ok && get_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, state);
            ok = ok && set_seq_state(ctx_ref.get(),  (llama_seq_id) s, 0, state);

            // do a second round of state save/load to negate any SWA-positioning effects
            if (ok) {
                std::vector<uint8_t> restored;
                ok = ok && get_seq_state(ctx_ref.get(), (llama_seq_id) s, 0, restored);

                // what was loaded into ref must come back out bit-identical
                CTX_REQUIRE(ok && state == restored,
                        "the seq " + std::to_string(s) + " state did not round-trip bit-exact (sizes " +
                        std::to_string(state.size()) + "/" + std::to_string(restored.size()) + ")");

                ok = ok && set_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, restored);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq state copy failed");

        // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
        //   in ctx_ref only, then compare identical seq-1-only continuations
        constexpr uint32_t n_tail = 4;

        {
            common_batch batch_tail(ctx_ref.get());
            for (uint32_t i = 0; i < n_tail; ++i) {
                const llama_pos pos = p0 + (llama_pos) (n_replay + i);
                batch_tail.add(tok(0, pos + 7), pos, 0, false);
            }
            ok = llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_tail.get()) == 0;
        }

        logits_diff diff_tail;
        for (uint32_t i = 0; i < n_tail && ok; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            ok = decode_one(ctx_roll.get(), tok(1, pos), pos, 1) &&
                 decode_one(ctx_ref.get(),  tok(1, pos), pos, 1);
            if (!ok) {
                break;
            }

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing tail logits at step %u\n", __func__, i);
                return case_result::fail();
            }

            diff_tail.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(ok && diff_tail.nmse() <= 0.0f,
                "a seq-1-only decode leaked the state of seq 0 (nmse " + std::to_string(diff_tail.nmse()) + ")");

        TLOG_INF("%s: seq-1-only decode is independent of seq 0 (max diff %g, nmse %g)\n",
                __func__, (double) diff_tail.diff_max, diff_tail.nmse());

        return case_result::pass();
    }
};

// save a rolled-back single-seq state, restore it into a fresh and into a dirty context, and
// verify exact logit matches on replay
struct case_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback"; }

    const char * description() const override {
        return "a rolled-back recurrent state restores into fresh and dirty contexts with identical replay";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx_src || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        constexpr uint32_t n_rollback = 3;
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        // Decode the full prompt on the source, then roll back three positions.
        // Replaying them crosses DSV4's ratio-4 compressor boundary.
        // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
        if (!decode_tokens(ctx_src.get(), tokens)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback failed\n", __func__);
            return case_result::fail();
        }

        // Save the rolled-back state and restore it into a fresh context.
        common_prompt_checkpoint ckpt;
        ckpt.update_tgt(ctx_src.get(), 0, 0);
        ckpt.load_tgt(ctx_dst.get(), 0, 0);

        // exact match - the same context configuration replaying the same tokens
        constexpr float nmse_eps = 0.0;

        std::vector<std::vector<float>> logits_src_replay(n_rollback);
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src.get(), tokens[pos], pos) ||
                !decode_one(ctx_dst.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_src = llama_get_logits_ith(ctx_src.get(), 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);

            const logits_diff diff = compare_logits(logits_src, logits_dst, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        // the replay ran in single-token ubatches. Upstream refuses a rollback that deep (only the last ubatch's
        //   snapshots count); this fork's layouts that keep older snapshots (shift ring, DSV4: RB1b rs_valid) accept
        //   it. Either is fine, but an accepted rollback must restore the state the replay started from
        for (llama_context * c : { ctx_src.get(), ctx_dst.get() }) {
            if (!llama_memory_seq_rm(llama_get_memory(c), 0, rollback_pos, -1)) {
                continue;
            }
            CTX_REQUIRE(decode_one(c, tokens[rollback_pos], rollback_pos), "the decode after the deep rollback failed");
            const float * l = llama_get_logits_ith(c, 0);
            CTX_REQUIRE(l != nullptr, "missing logits after the deep rollback");
            const logits_diff diff = compare_logits(logits_src_replay[0].data(), l, n_vocab);
            CTX_REQUIRE(diff.n_nan == 0 && diff.nmse() <= nmse_eps,
                    "an accepted rollback past single-token ubatches restored a wrong state (nmse " + std::to_string(diff.nmse()) + ")");
        }

        // Repeat the load into a context that already has its own rollback state:
        // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
        // non-zero at load time. The restore must wipe that state and still match.
        llama_context_ptr ctx_dirty = make_rs_ctx();
        if (!ctx_dirty) {
            return case_result::fail();
        }

        llama_tokens noise = tokens;
        for (auto & tok : noise) {
            tok = (tok + 1) % n_vocab;
            if (tok < 0) {
                tok = 0;
            }
        }
        if (!decode_tokens(ctx_dirty.get(), noise)) {
            TLOG_ERR("%s: failed to decode the dirty prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: dirty rollback failed\n", __func__);
            return case_result::fail();
        }

        ckpt.load_tgt(ctx_dirty.get(), 0, 0);

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dirty.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: dirty replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dirty = llama_get_logits_ith(ctx_dirty.get(), 0);
            if (logits_dirty == nullptr) {
                TLOG_ERR("%s: missing dirty logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_dirty, n_vocab);
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "dirty-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        TLOG_INF("%s: recurrent rollback checkpoint restored successfully\n", __func__);

        return case_result::pass();
    }
};

// after a ubatch of n tokens: a rollback past the ring (n_rs_seq + 1) is refused, and the deepest rollback upstream
// guarantees for that ubatch is accepted (the MTP verify path relies on it). This fork may accept more (RB1b rs_valid:
// the shift ring and DSV4 keep older snapshots, also across ubatches); rollback_exact checks that every rollback it
// accepts restores the exact state, so the upstream "refuse everything past the last ubatch" rule is not asserted
struct case_rollback_bound : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_bound"; }

    const char * description() const override {
        return "seq_rm refuses a rollback past the ring and accepts the rollback upstream guarantees";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);

        // the DSV4 cache rebuilds snapshot d from the state before the ubatch, so d <= n is exact;
        // the recurrent memory gets snapshots 0..n-1 from ggml_gated_delta_net, only for n <= n_rs_seq + 1
        const bool from_ubatch_start = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41;

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        for (const uint32_t n : { 1u, 2u, n_rs_seq + 1, n_rs_seq + 2 }) {
            const uint32_t r_max = from_ubatch_start ? std::min(n, n_rs_seq) : (n <= n_rs_seq + 1 ? n - 1 : 0);

            ctx = make_ctx();
            if (!ctx) {
                return case_result::fail();
            }

            const llama_pos pos_end = n_prefix + (llama_pos) n;

            CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix) &&
                        decode_gen(ctx.get(), n_vocab, 0, n_prefix, pos_end),
                    "the prefix / ubatch decode failed");

            CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) (n_rs_seq + 1), -1),
                    "rollback " + std::to_string(n_rs_seq + 1) + " (past the ring) after a " + std::to_string(n) +
                        "-token ubatch was accepted");

            if (r_max > 0) {
                CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r_max, -1),
                        "rollback " + std::to_string(r_max) + " after a " + std::to_string(n) + "-token ubatch was refused");
            }
        }

        TLOG_INF("%s: rollback bounds hold for ubatches of 1, 2, %u and %u tokens (ring refused, upstream bound accepted)\n",
                __func__, n_rs_seq + 1, n_rs_seq + 2);

        return case_result::pass();
    }
};

// decode a prompt into seq 0, share its cells with a second sequence, then keep decoding both
struct case_shared_seq_reserve : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "shared"; }

    const char * description() const override {
        return "sequences sharing cells keep decoding correctly after a seq_cp";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t n_seqs     = 2;
        constexpr uint32_t n_prompt   = 128;
        constexpr uint32_t n_continue = 32;

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_batch    = 256;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.kv_unified = 1; // only a unified cache shares cells on seq_cp

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
            TLOG_ERR("%s: prompt decode failed\n", __func__);
            return case_result::fail();
        }

        // this is what llama-batched-bench does for -pps
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

        for (uint32_t i = 0; i < n_continue; ++i) {
            const llama_pos pos = (llama_pos) (n_prompt + i);

            common_batch batch(ctx.get());
            for (uint32_t s = 0; s < n_seqs; ++s) {
                batch.add(gen_token(n_vocab, (llama_seq_id) s, pos), pos, (llama_seq_id) s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "shared-seq decode failed at step " + std::to_string(i));

            for (uint32_t s = 0; s < n_seqs; ++s) {
                const float * logits = llama_get_logits_ith(ctx.get(), (int) s);
                if (logits == nullptr) {
                    TLOG_ERR("%s: missing shared-seq logits at index %u\n", __func__, s);
                    return case_result::fail();
                }

                bool finite = true;
                for (int t_ = 0; t_ < n_vocab; ++t_) {
                    finite = finite && std::isfinite(logits[t_]);
                }

                CTX_REQUIRE(finite, "non-finite shared-seq logit at step " + std::to_string(i) + ", seq " + std::to_string(s));
            }
        }

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after seq_cp)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }
};


// every rollback seq_rm accepts must restore the exact state: after a 16-token prefix ubatch and then a ubatch of n
// tokens (mode "ub") or n single-token ubatches (mode "1x"), roll back r = 1 .. max(n, n_rs_seq + 1) (also r > n, which
// reaches back into the prefix ubatch's snapshots, and r = n, the whole last ubatch, which the keep-base layout takes)
// and decode 4 tokens from the new end; compare their logits against a fresh context that decoded the same tokens without
// the rollback (same ubatch split, cut at the new end). Every accepted r >= 2 is also tried as two pending seq_rm calls
// (r - 1, then 1 more) before the decode, held to the same bar. Coarse negative control: the same probe against the
// reference one token short must fail the bar. That control also moves the attention KV and the positions; a
// recurrent-only wrong snapshot (restore index off by one, attention KV right) is shown to fail the bar on every dummy
// model and layout by a throwaway mutation run (lane notes), not in this binary
struct case_rollback_exact : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_exact"; }

    const char * description() const override {
        return "every accepted rollback restores the state a fresh decode reaches";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;
        // bar: bit-exact. The reference uses the same ubatch split, and a restored state then gives the very same
        // logits on every dummy model (CPU). Only one row shape drifts: in mode "ub" with p_new = n_prefix + 1 the
        // reference decodes a 1-token tail ubatch (vector kernels) where the rolled-back run had a multi-token one;
        // measured <= ~1e-13 there, so those rows get nmse_eps. A tolerance does not work elsewhere: on the ring and
        // some hybrid dummies (qwen35, clover_moe, nemotron_h) a restore index off by one moves the logits by only
        // ~5e-14 .. 5e-10 (mutation run, lane notes), and the dummy weights are seeded at random per run
        constexpr double nmse_eps = 5e-10;

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr probe = make_ctx();
        if (!probe) {
            return case_result::fail();
        }
        const uint32_t n_rs_seq = llama_n_rs_seq(probe.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }
        // the bar is calibrated on host (CPU) memory; a device backend may pick other kernels for the reference's
        // different ubatch lengths (replay allows ~1.7e-5 cross-shape drift there), so do not judge it with this bar
        for (ggml_backend_buffer_t buf : llama_memory_get_buffers(llama_get_memory(probe.get()))) {
            if (buf != nullptr && !ggml_backend_buffer_is_host(buf)) {
                return case_result::skip("the bit-exact bar is calibrated for host memory");
            }
        }
        probe.reset();

        // decode positions [p0, p1) as one ubatch or one token at a time
        const auto run = [&](llama_context * ctx, bool single, llama_pos p0, llama_pos p1) {
            if (!single) {
                return p1 <= p0 || decode_gen(ctx, n_vocab, 0, p0, p1);
            }
            for (llama_pos p = p0; p < p1; ++p) {
                if (!decode_gen(ctx, n_vocab, 0, p, p + 1)) {
                    return false;
                }
            }
            return true;
        };

        // a fresh context holding [0, p) with the split of the rolled-back run, cut at p
        const auto make_ref = [&](bool single, llama_pos p) {
            llama_context_ptr ref = make_ctx();
            if (!ref) {
                return ref;
            }
            const bool ok = p <= n_prefix
                ? (p == 0 || decode_gen(ref.get(), n_vocab, 0, 0, p))
                : (decode_gen(ref.get(), n_vocab, 0, 0, n_prefix) && run(ref.get(), single, n_prefix, p));
            if (!ok) {
                ref.reset();
            }
            return ref;
        };

        // decode n_probe single tokens (the tokens of positions p_new ..) starting at position p0 and keep each
        // token's logits. DSV4 folds every 4 tokens into a compressed entry on the dummy models, so a wrong partial
        // compressor state shows only once a probe token completes a block: 4 probes always cross one
        constexpr int n_probe = 4;
        const auto probe_run = [&](llama_context * c, llama_pos p_new, llama_pos p0, std::vector<std::vector<float>> & out) {
            out.assign(n_probe, {});
            for (int i = 0; i < n_probe; ++i) {
                if (!decode_one(c, gen_token(n_vocab, 0, p_new + i), p0 + i)) {
                    return false;
                }
                const float * l = llama_get_logits_ith(c, 0);
                if (l == nullptr) {
                    return false;
                }
                out[i].assign(l, l + n_vocab);
            }
            return true;
        };
        // the worst nmse over the probe tokens; n_nan counts every token
        const auto worst = [&](const std::vector<std::vector<float>> & x, const std::vector<std::vector<float>> & y) {
            logits_diff w = compare_logits(x[0].data(), y[0].data(), n_vocab);
            for (int i = 1; i < n_probe; ++i) {
                const logits_diff di = compare_logits(x[i].data(), y[i].data(), n_vocab);
                const size_t nan = w.n_nan + di.n_nan;
                if (di.nmse() > w.nmse()) {
                    w = di;
                }
                w.n_nan = nan;
            }
            return w;
        };

        std::string report;
        int n_accepted = 0;
        bool bad = false;
        double nmse_max  = 0.0;
        double ctrl_min  = 1e30;
        int    n_ctrl_ok = 0; // controls that (wrongly) pass the bar
        int    n_ctrl    = 0; // controls judged
        int    n_composed = 0;
        for (const bool single : { false, true }) {
            for (const uint32_t n : { 1u, 2u, n_rs_seq, n_rs_seq + 1, n_rs_seq + 2, 2*n_rs_seq + 3 }) {
                const llama_pos pos_end = n_prefix + (llama_pos) n;
                for (uint32_t r = std::max(n, n_rs_seq + 1); r >= 1; --r) {
                    llama_context_ptr ctx = make_ctx();
                    CTX_REQUIRE(ctx && decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix) && run(ctx.get(), single, n_prefix, pos_end),
                            "the prefix / ubatch decode failed");
                    const llama_pos p_new = pos_end - (llama_pos) r;
                    if (!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, p_new, -1)) {
                        continue;
                    }
                    n_accepted++;

                    llama_context_ptr ref  = make_ref(single, p_new);
                    llama_context_ptr ctrl = make_ref(single, p_new - 1);
                    CTX_REQUIRE(ref && ctrl, "the reference decode failed");

                    std::vector<std::vector<float>> a, b, c;
                    CTX_REQUIRE(probe_run(ctx.get(), p_new, p_new, a) && probe_run(ref.get(), p_new, p_new, b) &&
                            probe_run(ctrl.get(), p_new, p_new - 1, c), "the probe decode failed");
                    const logits_diff d  = worst(a, b);
                    const logits_diff dc = worst(a, c);
                    const bool   tail1   = !single && p_new == n_prefix + 1;
                    const double bar     = tail1 ? nmse_eps : 0.0;
                    const bool   ok      = d.n_nan == 0 && d.nmse() <= bar;
                    // the control must fail the bit-exact bar (on tail1 rows it is reported, not required)
                    const bool   ctrl_ok = !tail1 && dc.n_nan == 0 && dc.nmse() <= bar;
                    nmse_max = std::max(nmse_max, (double) d.nmse());
                    if (!tail1) {
                        ctrl_min = std::min(ctrl_min, (double) dc.nmse());
                        n_ctrl++;
                    }
                    n_ctrl_ok += ctrl_ok ? 1 : 0;
                    char buf[128];
                    snprintf(buf, sizeof(buf), " %s n=%u r=%u nmse=%.1e ctrl=%.1e%s%s;", single ? "1x" : "ub", n, r,
                            d.nmse(), dc.nmse(), ok ? "" : " WRONG", ctrl_ok ? " CTRL-PASSED" : "");
                    report += buf;
                    bad = bad || !ok;

                    // the same rollback as two pending seq_rm calls (r - 1, then 1 more) before the decode
                    if (r >= 2) {
                        llama_context_ptr cc = make_ctx();
                        CTX_REQUIRE(cc && decode_gen(cc.get(), n_vocab, 0, 0, n_prefix) && run(cc.get(), single, n_prefix, pos_end),
                                "the prefix / ubatch decode failed");
                        if (llama_memory_seq_rm(llama_get_memory(cc.get()), 0, p_new + 1, -1) &&
                            llama_memory_seq_rm(llama_get_memory(cc.get()), 0, p_new, -1)) {
                            n_composed++;
                            std::vector<std::vector<float>> e;
                            CTX_REQUIRE(probe_run(cc.get(), p_new, p_new, e), "the composed probe decode failed");
                            const logits_diff de = worst(e, b);
                            const bool cok = de.n_nan == 0 && de.nmse() <= bar;
                            nmse_max = std::max(nmse_max, (double) de.nmse());
                            snprintf(buf, sizeof(buf), " %s n=%u r=%u-1+1 nmse=%.1e%s;", single ? "1x" : "ub", n, r - 1,
                                    de.nmse(), cok ? "" : " WRONG");
                            report += buf;
                            bad = bad || !cok;
                        }
                    }
                }
            }
        }
        TLOG_INF("%s: %d accepted rollbacks (+%d composed) checked, max nmse %.1e, min control nmse %.1e:%s\n", __func__,
                n_accepted, n_composed, nmse_max, n_ctrl ? ctrl_min : 0.0, report.c_str());
        CTX_REQUIRE(!bad, "an accepted rollback restored a wrong state:" + report);
        CTX_REQUIRE(n_accepted == 0 || n_ctrl > 0, "no control was judged:" + report);
        CTX_REQUIRE(n_ctrl_ok == 0, "the bar cannot see an off-by-one snapshot:" + report);
        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_rollback_bound>());
    cases.push_back(std::make_unique<case_rollback_exact>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>());

    return cases;
}
