#include "testing.h"

#include "llama.h"

#include "../src/llama-batch.h"
#include "../src/llama-verify-ragged.h"
#include "../src/llama-arch.h"
#include "../src/llama-hparams.h"
#include "../src/llama-memory.h"
#include "../src/llama-vocab.h"

#include <cstdlib>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

// mock memory that only provides per-sequence position ranges
struct mock_memory : public llama_memory_i {
    std::map<llama_seq_id, std::pair<llama_pos, llama_pos>> ranges; // seq_id -> [pos_min, pos_max]

    llama_memory_context_ptr init_batch(llama_batch_allocr &, uint32_t, bool) override {  GGML_ASSERT(false && "not implemented"); }
    llama_memory_context_ptr init_full() override {  GGML_ASSERT(false && "not implemented"); }
    llama_memory_context_ptr init_update(llama_context *, bool) override { GGML_ASSERT(false && "not implemented"); }

    bool get_can_shift() const override { GGML_ASSERT(false && "not implemented"); }

    void clear(bool) override { GGML_ASSERT(false && "not implemented"); }

    bool seq_rm  (llama_seq_id, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_cp  (llama_seq_id, llama_seq_id, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_keep(llama_seq_id) override { GGML_ASSERT(false && "not implemented"); }
    void seq_add (llama_seq_id, llama_pos, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_div (llama_seq_id, llama_pos, llama_pos, int) override { GGML_ASSERT(false && "not implemented");  }

    llama_pos seq_pos_min(llama_seq_id seq_id) const override {
        auto it = ranges.find(seq_id);
        return it == ranges.end() ? -1 : it->second.first;
    }

    llama_pos seq_pos_max(llama_seq_id seq_id) const override {
        auto it = ranges.find(seq_id);
        return it == ranges.end() ? -1 : it->second.second;
    }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override { return {}; }

    void state_write(llama_io_write_i &, llama_seq_id, llama_state_seq_flags) const override { GGML_ASSERT(false && "not implemented"); }
    void state_read (llama_io_read_i &,  llama_seq_id, llama_state_seq_flags) override { GGML_ASSERT(false && "not implemented"); }
};

// builds a llama_batch_ext without a llama_context
// n_vocab = 0 by default, so every token id is invalid and the tests use embeddings unless stated otherwise
struct batch_builder {
    const uint32_t n_embd;

    llama_batch_ext b;

    batch_builder(
            uint32_t n_embd = 2,
            llama_memory_i * mem = nullptr,
            llama_seq_id n_seq_max = 4,
            uint32_t n_pos_per_embd = 1,
            llama_token n_vocab = 0,
            uint32_t n_embd_inp_enc = 0)
        : n_embd(n_embd),
          b(/*n_tokens_max*/ 64, n_embd, n_embd_inp_enc > 0 ? n_embd_inp_enc : n_embd, n_seq_max, mem, n_vocab, n_pos_per_embd) {}

    // one embedding row for batch index i, values 100*i + k so ubatch contents can be traced back
    std::vector<float> row(int32_t i, uint32_t width) const {
        std::vector<float> r(width);
        for (uint32_t k = 0; k < width; ++k) {
            r[k] = 100.0f*i + k;
        }
        return r;
    }

    // embedding entry with full M-RoPE positions
    int32_t add_embd(const llama_pos * pos, std::initializer_list<llama_seq_id> seq_ids, bool output, uint32_t width = 0) {
        width = width > 0 ? width : n_embd;

        auto it = seq_ids.begin();
        const int32_t idx = b.add_token(*it);
        GGML_ASSERT(idx >= 0);
        for (++it; it != seq_ids.end(); ++it) {
            GGML_ASSERT(b.add_seq(idx, *it));
        }

        const auto r = row(idx, width);
        GGML_ASSERT(b.set_token_embd(idx, { r.data(), 1, width }));
        GGML_ASSERT(b.set_token_pos(idx, pos));
        GGML_ASSERT(b.set_output(idx, output));

        return idx;
    }

    // embedding entry with a single sequential position
    int32_t add(llama_pos p, std::initializer_list<llama_seq_id> seq_ids, bool output) {
        const llama_pos pos[GGML_MROPE_SECTIONS] = { p, 0, 0, 0 };
        return add_embd(pos, seq_ids, output);
    }

    int32_t add_tok(llama_token id, llama_pos p, llama_seq_id seq_id, bool output) {
        const int32_t idx = b.add_token(seq_id);
        GGML_ASSERT(idx >= 0);
        GGML_ASSERT(b.set_token_id(idx, id));
        GGML_ASSERT(b.set_token_pos(idx, &p));
        GGML_ASSERT(b.set_output(idx, output));
        return idx;
    }
};

static void test_init(testing & t) {
    llama_vocab vocab;

    t.test("rejects_n_seq_max_too_large", [&](testing & t) {
        batch_builder bb(2, nullptr, LLAMA_MAX_SEQ + 1);
        bb.add(0, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_invalid_token", [&](testing & t) {
        // n_vocab = 0 -> every token id is out of range
        // set_token_id() refuses such ids, so the token is poked directly to reach the init() check
        batch_builder bb;
        const int32_t idx = bb.b.add_token(0);
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);

        t.assert_true("set_token_id refuses out of range id", !bb.b.set_token_id(idx, 0));

        bb.b.tokens[idx].id = 0;
        t.assert_true("token id >= n_vocab", !ba.init(bb.b, vocab, false));

        bb.b.tokens[idx].id = -1;
        t.assert_true("negative token id", !ba.init(bb.b, vocab, false));
    });

    t.test("rejects_invalid_seq_id", [&](testing & t) {
        llama_batch_allocr ba(1);

        {
            batch_builder bb;
            t.assert_true("add_token refuses seq_id >= n_seq_max", bb.b.add_token(4) == -3);
            t.assert_true("add_token refuses negative seq_id",   bb.b.add_token(-1) == -3);
        }
        {
            // poke the seq_ids directly to reach the init() check
            batch_builder bb;
            const int32_t idx = bb.add(0, {0}, true);
            bb.b.tokens[idx].seq_ids = { 4 };
            t.assert_true("seq_id >= n_seq_max", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb;
            const int32_t idx = bb.add(0, {0}, true);
            bb.b.tokens[idx].seq_ids = { -1 };
            t.assert_true("negative seq_id", !ba.init(bb.b, vocab, false));
        }
    });

    t.test("copies_pos_seq_output", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, i == 3);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();

        t.assert_equal(4u, ba.get_n_tokens());
        t.assert_true("embedding batch", batch.embd  != nullptr);
        t.assert_true("no token ids",    batch.token == nullptr);

        for (int i = 0; i < 4; ++i) {
            t.assert_equal(i, batch.pos[i]);
            t.assert_equal(1, batch.n_seq_id[i]);
            t.assert_equal(0, batch.seq_id[i][0]);
            t.assert_equal(100.0f*i, batch.embd[i*bb.n_embd]);
        }

        t.assert_equal("only the last token is an output", 1u, ba.get_n_outputs());
        t.assert_equal(0, (int) batch.logits[0]);
        t.assert_equal(1, (int) batch.logits[3]);

        t.assert_equal(0, ba.seq_pos_min(0));
        t.assert_equal(3, ba.seq_pos_max(0));
        t.assert_equal(-1, ba.seq_pos_min(1));
    });

    t.test("output_all", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, false);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, true));
        t.assert_equal(4u, ba.get_n_outputs());
    });

    t.test("explicit_logits", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, true);
        bb.add(1, {0}, false);
        bb.add(2, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        t.assert_equal(2u, ba.get_n_outputs());

        llama_ubatch ub = ba.split_simple(10);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1, (int) ub.output[0]);
        t.assert_equal(0, (int) ub.output[1]);
        t.assert_equal(1, (int) ub.output[2]);

        const auto & out_ids = ba.get_out_ids();
        t.assert_equal((size_t) 2, out_ids.size());
        t.assert_equal(0, out_ids[0]);
        t.assert_equal(2, out_ids[1]);
    });

    t.test("pos_after_memory", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        batch_builder bb(2, &mem);
        for (int i = 0; i < 3; ++i) {
            bb.add(10 + i, {0}, false);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        t.assert_equal("pos continues after memory", 10, ba.seq_pos_min(0));
        t.assert_equal(12, ba.seq_pos_max(0));
    });

    t.test("pos_continuity_with_memory", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(1);

        {
            batch_builder bb(2, &mem);
            bb.add(10, {0}, false);
            bb.add(11, {0}, true);
            t.assert_true("pos_max + 1 is accepted", ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, &mem);
            bb.add(11, {0}, false);
            bb.add(12, {0}, true);
            t.assert_true("gap after memory is rejected", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, &mem);
            bb.add(9, {0}, false);
            bb.add(10, {0}, true);
            t.assert_true("overlap with memory is rejected", !ba.init(bb.b, vocab, false));
        }
    });

    t.test("rejects_non_continuous_positions", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, false);
        bb.add(1, {0}, false);
        bb.add(3, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_decreasing_positions", [&](testing & t) {
        batch_builder bb;
        const llama_pos    pos[7] = {4, 5, 0, 1, 6, 2, 3};
        const llama_seq_id seq[7] = {0, 0, 1, 1, 0, 1, 0};
        for (int i = 0; i < 7; ++i) {
            bb.add(pos[i], {seq[i]}, false);
        }
        // seq 0 sees positions 4,5,6,3 in batch order -> the trailing 3 decreases

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("allows_equal_positions_in_seq", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, false);
        bb.add(0, {0}, false);
        bb.add(1, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
    });

    t.test("rejects_coupled_diverged_seqs", [&](testing & t) {
        llama_batch_allocr ba(1);

        mock_memory mem;
        mem.ranges[0] = {0, 5};
        mem.ranges[1] = {2, 5}; // same pos_max, different pos_min -> diverged
        {
            batch_builder bb(2, &mem);
            bb.add(6, {0, 1}, true);
            t.assert_true(!ba.init(bb.b, vocab, false));
        }

        mem.ranges[1] = {0, 5};
        {
            batch_builder bb(2, &mem);
            bb.add(6, {0, 1}, true);
            t.assert_true(ba.init(bb.b, vocab, false));
        }
    });
}

static void test_content_types(testing & t) {
    llama_vocab vocab;

    t.test("token_and_embd_together", [&](testing & t) {
        // e.g. MTP hook batches: a token id and its embedding on the same entry
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);

        const int32_t idx = bb.b.add_token(0);
        t.assert_true(bb.b.set_token_id(idx, 3));
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();
        t.assert_true("token ids are kept",   batch.token != nullptr);
        t.assert_true("embeddings are kept",  batch.embd  != nullptr);
        t.assert_equal(3, batch.token[0]);
        t.assert_equal(0.0f, batch.embd[0]);
        t.assert_equal(1.0f, batch.embd[1]);

        llama_ubatch ub = ba.split_simple(1);
        t.assert_true(ub.token != nullptr && ub.embd != nullptr);
        t.assert_equal(3, ub.token[0]);
    });

    t.test("rejects_mixed_content_types", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);

        // entry 0: token only, entry 1: token + embd
        const llama_pos p0 = 0;
        const llama_pos p1 = 1;

        int32_t i0 = bb.b.add_token(0);
        bb.b.set_token_id(i0, 1);
        bb.b.set_token_pos(i0, &p0);

        int32_t i1 = bb.b.add_token(0);
        bb.b.set_token_id(i1, 2);
        const auto r = bb.row(i1, bb.n_embd);
        bb.b.set_token_embd(i1, { r.data(), 1, bb.n_embd });
        bb.b.set_token_pos(i1, &p1);
        bb.b.set_output(i1, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_neither_token_nor_embd", [&](testing & t) {
        batch_builder bb;
        const int32_t idx = bb.b.add_token(0);
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_embd_size_mismatch", [&](testing & t) {
        batch_builder bb; // n_embd = 2, n_embd_inp_enc = 2
        const int32_t idx = bb.b.add_token(0);
        const auto r = bb.row(idx, 8);

        t.assert_true("too small", !bb.b.set_token_embd(idx, { r.data(), 1, 1 }));
        t.assert_true("too large", !bb.b.set_token_embd(idx, { r.data(), 1, 3 }));
        t.assert_true("zero rows", !bb.b.set_token_embd(idx, { r.data(), 0, 2 }));
        t.assert_true("null data", !bb.b.set_token_embd(idx, { nullptr,  1, 2 }));
        t.assert_true("same total via a different split is accepted", bb.b.set_token_embd(idx, { r.data(), 2, 1 }));
    });

    t.test("rejects_double_embd", [&](testing & t) {
        batch_builder bb;
        const int32_t idx = bb.add(0, {0}, true);
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(!bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));
    });

    t.test("encoder_width", [&](testing & t) {
        // e.g. eagle3/dflash: extracted features are wider than the decoder input
        const uint32_t n_embd_enc = 6;
        batch_builder bb(2, nullptr, 4, 1, 0, n_embd_enc);

        const llama_pos p0 = 0;
        const llama_pos p1 = 1;
        bb.add_embd(&p0, {0}, false, n_embd_enc);
        bb.add_embd(&p1, {0}, true,  n_embd_enc);

        t.assert_equal("batch width follows the first embedding", (size_t) n_embd_enc, bb.b.n_embd);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // the ubatch uses the encoder stride: token 1 starts at offset n_embd_enc
        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(100.0f, ub.embd[n_embd_enc]);
        t.assert_equal(105.0f, ub.embd[n_embd_enc + 5]);
    });

    t.test("rejects_mixing_widths", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, 0, /*n_embd_inp_enc*/ 6);

        const llama_pos p0 = 0;
        bb.add_embd(&p0, {0}, false, 2); // first entry fixes the batch width to 2

        const int32_t idx = bb.b.add_token(0);
        const auto r = bb.row(idx, 6);
        t.assert_true(!bb.b.set_token_embd(idx, { r.data(), 1, 6 }));
    });
}

static void test_mixed(testing & t) {
    llama_vocab vocab;

    t.test("rejected_unless_allowed", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, true);

        llama_batch_allocr ba_default(1);
        t.assert_true("rejected by default", !ba_default.init(bb.b, vocab, false));

        llama_batch_allocr ba_mixed(1, true);
        t.assert_true("accepted when allowed", ba_mixed.init(bb.b, vocab, false));
    });

    t.test("layout_and_split", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, false);
        bb.add(2, {0}, false);
        bb.add_tok(5, 3, 0, true);

        llama_batch_allocr ba(1, true);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();
        t.assert_true(batch.token != nullptr && batch.embd != nullptr);

        const llama_token exp_tok[4]  = { 3, 0, 0, 5 };
        const float       exp_embd[8] = { 0, 0, 100, 101, 200, 201, 0, 0 };
        for (int i = 0; i < 4; ++i) {
            t.assert_equal(exp_tok[i], batch.token[i]);
        }
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(exp_embd[i], batch.embd[i]);
        }

        llama_ubatch ub0 = ba.split_simple(3);
        t.assert_equal(3u, ub0.n_tokens);
        t.assert_true(ub0.is_mixed());
        const int8_t exp_is_embd[3] = { 0, 1, 1 };
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(exp_is_embd[i], ub0.type[i]);
            t.assert_equal((llama_pos) i, ub0.pos[i]);
        }
        t.assert_equal(3, ub0.token[0]);
        t.assert_equal(0.0f, ub0.embd[0]);
        t.assert_equal(100.0f, ub0.embd[2]);

        // token rows only: a plain token ubatch
        llama_ubatch ub1 = ba.split_simple(3);
        t.assert_equal(1u, ub1.n_tokens);
        t.assert_true(!ub1.is_mixed());
        t.assert_true(ub1.embd == nullptr);
        t.assert_equal(5, ub1.token[0]);
        t.assert_equal((llama_pos) 3, ub1.pos[0]);

        t.assert_equal(0u, ba.split_simple(3).n_tokens);
    });

    t.test("rejects_entry_with_both", [&](testing & t) {
        // token + embd on one entry is the MTP layout
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, false);
        const int32_t idx = bb.add_tok(4, 2, 0, true);
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));

        llama_batch_allocr ba(1, true);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("mrope_pos_expanded", [&](testing & t) {
        const uint32_t n_pos = 4;
        batch_builder bb(2, nullptr, 4, n_pos, /*n_vocab*/ 10);

        bb.add_tok(3, 10, 0, false);
        const llama_pos pos1[n_pos] = { 11, 5, 7, 0 };
        bb.add_embd(pos1, {0}, true);

        llama_batch_allocr ba(n_pos, true);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        const llama_pos expected[8] = { 10, 11, 10, 5, 10, 7, 0, 0 };
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("mrope_rule_follows_first_entry", [&](testing & t) {
        const uint32_t n_pos = 4;

        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(n_pos, true);

        // token first: must start after the memory
        {
            batch_builder bb(2, &mem, 4, n_pos, /*n_vocab*/ 10);
            bb.add_tok(3, 9, 0, false);
            const llama_pos pos[n_pos] = { 10, 1, 1, 0 };
            bb.add_embd(pos, {0}, true);
            t.assert_true("token overlapping the memory is rejected", !ba.init(bb.b, vocab, false));
        }

        // embd first: can overlap the memory
        {
            batch_builder bb(2, &mem, 4, n_pos, /*n_vocab*/ 10);
            const llama_pos pos[n_pos] = { 9, 1, 1, 0 };
            bb.add_embd(pos, {0}, false);
            bb.add_tok(3, 10, 0, true);
            t.assert_true("embd overlapping the memory is allowed", ba.init(bb.b, vocab, false));
        }
    });
}

static void test_split(testing & t) {
    llama_vocab vocab;

    t.test("split_simple_chunks", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 5; ++i) {
            bb.add(i, {0}, i == 4);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_true(!ub.equal_seqs());
        t.assert_equal(1u, ub.n_seqs_unq);
        t.assert_equal(0, ub.seq_id_unq[0]);
        t.assert_equal(0, ub.seq_idx[0]);
        for (int i = 0; i < 2; ++i) {
            t.assert_equal(i, ub.pos[i]);
            t.assert_equal(1, ub.n_seq_id[i]);
            t.assert_equal(0, ub.seq_id[i][0]);
            t.assert_equal(100.0f*i, ub.embd[i*bb.n_embd]);
            t.assert_equal(100.0f*i + 1, ub.embd[i*bb.n_embd + 1]);
        }

        ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(2, ub.pos[0]);
        t.assert_equal(3, ub.pos[1]);

        ub = ba.split_simple(2);
        t.assert_equal(1u, ub.n_tokens);
        t.assert_equal(4, ub.pos[0]);
        t.assert_equal(1, (int) ub.output[0]);

        t.assert_equal(5u, ba.get_n_used());

        ub = ba.split_simple(2);
        t.assert_equal("batch is consumed", 0u, ub.n_tokens);

        const auto & out_ids = ba.get_out_ids();
        t.assert_equal((size_t) 1, out_ids.size());
        t.assert_equal(4, out_ids[0]);
    });

    t.test("split_reset_allows_resplit", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 3; ++i) {
            bb.add(i, {0}, i == 2);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        while (ba.split_simple(1).n_tokens > 0) {
        }
        t.assert_equal(3u, ba.get_n_used());

        ba.split_reset();
        t.assert_equal(0u, ba.get_n_used());

        llama_ubatch ub = ba.split_simple(10);
        t.assert_equal(3u, ub.n_tokens);
    });

    t.test("split_equal_unequal_lengths", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, i == 3);
        }
        for (int i = 0; i < 2; ++i) {
            bb.add(i, {1}, i == 1);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(8, false, 0);
        t.assert_true(ub.equal_seqs());
        t.assert_equal("both seqs advance by the shorter length", 4u, ub.n_tokens);
        t.assert_equal(2u, ub.n_seq_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seqs_unq);
        // tokens are grouped per sequence set: [s0 s0 s1 s1]
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(0, ub.seq_id[1][0]);
        t.assert_equal(1, ub.seq_id[2][0]);
        t.assert_equal(1, ub.seq_id[3][0]);
        t.assert_equal(0, ub.pos[0]);
        t.assert_equal(1, ub.pos[1]);
        t.assert_equal(0, ub.pos[2]);
        t.assert_equal(1, ub.pos[3]);

        ub = ba.split_equal(8, false, 0);
        t.assert_equal("only seq 0 remains", 2u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(2, ub.pos[0]);
        t.assert_equal(3, ub.pos[1]);

        ub = ba.split_equal(8, false, 0);
        t.assert_equal(0u, ub.n_tokens);

        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("split_equal_coupled", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0, 1}, false);
        bb.add(1, {0, 1}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, true, 0);
        t.assert_equal("sequential split rejects coupled seqs", 0u, ub.n_tokens);

        ub = ba.split_equal(4, false, 0);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal("one sequence set", 1u, ub.n_seqs);
        t.assert_equal("two unique seq ids", 2u, ub.n_seqs_unq);
        t.assert_equal(2, ub.n_seq_id[0]);
        t.assert_equal(0, ub.seq_idx[0]);
        t.assert_equal(1, ub.seq_idx[1]);
    });

    t.test("split_seq_per_sequence", [&](testing & t) {
        batch_builder bb;
        for (llama_seq_id s = 0; s < 3; ++s) {
            bb.add(0, {s}, false);
            bb.add(1, {s}, true);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        for (llama_seq_id s = 0; s < 3; ++s) {
            llama_ubatch ub = ba.split_seq(8);
            t.assert_equal(2u, ub.n_tokens);
            t.assert_equal(1u, ub.n_seqs);
            t.assert_equal(s, ub.seq_id[0][0]);
            t.assert_equal(s, ub.seq_id_unq[0]);
        }

        t.assert_equal(0u, ba.split_seq(8).n_tokens);
        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("ubatch_reserve", [&](testing & t) {
        llama_batch_allocr ba(1);

        llama_ubatch ub = ba.ubatch_reserve(3, 2);
        t.assert_equal(6u, ub.n_tokens);
        t.assert_equal(3u, ub.n_seq_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seqs_unq);
        t.assert_true(ub.equal_seqs());
        t.assert_equal(0, ub.seq_id_unq[0]);
        t.assert_equal(1, ub.seq_id_unq[1]);
        t.assert_true(ub.token != nullptr);
        t.assert_true(ub.embd == nullptr);
    });
}

static void test_udata_reuse(testing & t) {
    llama_vocab vocab;

    // n embedding rows at positions 0..n-1, output on the last one
    auto add_rows = [](batch_builder & bb, int n) {
        for (int i = 0; i < n; ++i) {
            bb.add(i, {0}, i + 1 == n);
        }
    };

    t.test("idle_block_is_reused", [&](testing & t) {
        llama_batch_allocr ba(1);
        batch_builder b1;
        add_rows(b1, 8);
        t.assert_true(ba.init(b1.b, vocab, false));
        const llama_ubatch::data_t * block = nullptr;
        const float * rows = nullptr;
        {
            const llama_ubatch ub = ba.split_simple(8);
            block = ub.data.get();
            rows  = ub.embd;
        }

        batch_builder b2;
        add_rows(b2, 8);
        t.assert_true(ba.init(b2.b, vocab, false));
        const llama_ubatch ub = ba.split_simple(8);
        t.assert_true("the idle block is taken again", ub.data.get() == block);
        t.assert_true("its rows keep their memory", ub.embd == rows);
        t.assert_equal(701.0f, ub.embd[7*b2.n_embd + 1]);
    });

    t.test("held_block_is_not_reused", [&](testing & t) {
        llama_batch_allocr ba(1);
        batch_builder bb;
        add_rows(bb, 8);
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_ubatch a = ba.split_simple(4);
        const llama_ubatch b = ba.split_simple(4);
        t.assert_true(a.data.get() != b.data.get());
        t.assert_equal(0.0f,   a.embd[0]);
        t.assert_equal(301.0f, a.embd[3*bb.n_embd + 1]);
        t.assert_equal(400.0f, b.embd[0]);
    });

    t.test("pool_keeps_at_most_4_blocks", [&](testing & t) {
        llama_batch_allocr ba(1);
        batch_builder bb;
        add_rows(bb, 6);
        t.assert_true(ba.init(bb.b, vocab, false));
        std::vector<std::weak_ptr<llama_ubatch::data_t>> blocks;
        {
            std::vector<llama_ubatch> held;
            for (int i = 0; i < 6; ++i) {
                held.push_back(ba.split_simple(1));
                blocks.push_back(held.back().data);
            }
        }
        int kept = 0;
        for (const auto & block : blocks) {
            kept += block.expired() ? 0 : 1;
        }
        t.assert_equal(4, kept);
    });

    t.test("large_block_is_not_kept", [&](testing & t) {
        // 33 rows of 1 MiB, more than a block in the pool may hold
        llama_batch_allocr ba(1);
        batch_builder bb(1u << 18);
        add_rows(bb, 33);
        t.assert_true(ba.init(bb.b, vocab, false));
        const std::weak_ptr<llama_ubatch::data_t> block = ba.split_simple(33).data;
        t.assert_true(block.expired());
    });
}

static void test_keep_tail(testing & t) {
    llama_vocab vocab;

    // batch with n_tokens[s] tokens for each seq s, output on the last token of each seq
    auto make_batch = [](batch_builder & bb, std::initializer_list<int> n_tokens) {
        llama_seq_id s = 0;
        for (int n : n_tokens) {
            for (int i = 0; i < n; ++i) {
                bb.add(i, {s}, i == n - 1);
            }
            ++s;
        }
    };

    t.test("noop_when_seqs_complete", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {2, 2});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal("both seqs fit whole", 4u, ub.n_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seq_tokens);

        t.assert_equal(0u, ba.split_equal(4, false, 2).n_tokens);
    });

    t.test("defers_seq_with_short_remainder", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {2, 3});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 2 tokens per seq: seq 0 completes, seq 1 would be left
        // with 1 < n_keep_tail remaining, so it is deferred entirely
        llama_ubatch ub = ba.split_equal(4, true, 2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(2u, ba.get_n_used());

        ub = ba.split_equal(4, true, 2);
        t.assert_equal("deferred seq comes back whole", 3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(1, ub.seq_id[0][0]);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(i, ub.pos[i]);
        }

        t.assert_equal(5u, ba.get_n_used());
        t.assert_equal(0u, ba.split_equal(4, true, 2).n_tokens);
    });

    t.test("completes_first_seq_when_all_violate", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {3, 3});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 2 tokens per seq, leaving both with 1 < n_keep_tail remaining;
        // seq 0 still fits in n_ubatch, so it is extended to completion and emitted alone
        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(3u, ub.n_seq_tokens);
        t.assert_equal(0, ub.seq_id[0][0]);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(i, ub.pos[i]);
        }
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1, ub.seq_id[0][0]);
        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("truncates_to_preserve_tail", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {5});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // 4 tokens would leave a remainder of 1, and the seq does not fit in n_ubatch,
        // so the ubatch is truncated until n_keep_tail tokens remain
        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(2, ub.pos[2]);
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(4, false, 2);
        t.assert_equal("trailing tokens stay in one ubatch", 2u, ub.n_tokens);
        t.assert_equal(3, ub.pos[0]);
        t.assert_equal(4, ub.pos[1]);
        t.assert_equal(1, (int) ub.output[1]);

        t.assert_equal(5u, ba.get_n_used());
    });

    t.test("keeps_full_ubatch_with_sufficient_remainder", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {6});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal("remainder >= n_keep_tail, no truncation", 4u, ub.n_tokens);

        ub = ba.split_equal(4, false, 2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(4, ub.pos[0]);
        t.assert_equal(5, ub.pos[1]);

        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("multi_seq_prefix_kept", [&](testing & t) {
        batch_builder bb(2, nullptr, 6);
        make_batch(bb, {3, 4});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 3 tokens per seq: seq 0 completes, seq 1 has 1 < n_keep_tail
        // remaining and is deferred even though its tokens were already gathered
        llama_ubatch ub = ba.split_equal(6, true, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(6, true, 2);
        t.assert_equal(4u, ub.n_tokens);
        t.assert_equal(1, ub.seq_id[0][0]);
        t.assert_equal(7u, ba.get_n_used());
    });
}

static void test_mrope(testing & t) {
    llama_vocab vocab;

    t.test("pos_layout_and_split", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        batch_builder bb(n_embd, nullptr, 4, n_pos);

        // M-RoPE positions per embedding: [temporal, y, x, other]
        const llama_pos pos0[n_pos] = { 10, 5, 7, 0 };
        const llama_pos pos1[n_pos] = { 11, 6, 8, 0 };
        bb.add_embd(pos0, {0}, false);
        bb.add_embd(pos1, {0}, true);

        llama_batch_allocr ba(n_pos);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(n_pos, ub.n_pos);
        t.assert_true(ub.is_pos_2d());

        // the ubatch stores positions section-major: [n_pos][n_tokens]
        const llama_pos expected[8] = {10, 11, 5, 6, 7, 8, 0, 0};
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("pos_jump_allowed", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(n_pos);

        auto try_pos = [&](llama_pos p0) {
            batch_builder bb(n_embd, &mem, 4, n_pos);

            const llama_pos pos[n_pos] = { p0, 1, 1, 0 };
            bb.add_embd(pos, {0}, true);

            return ba.init(bb.b, vocab, false);
        };

        t.assert_true("gap after memory is allowed",     try_pos(15));
        t.assert_true("overlap is allowed for embd",     try_pos(9));
        t.assert_true("pos behind memory is rejected",  !try_pos(8));
    });
}

// conversion from the old llama_batch API (llama_batch_compat::init)
static void test_compat(testing & t) {
    llama_vocab vocab;

    t.test("token_batch_explicit_fields", [&](testing & t) {
        llama_token  token[3]    = { 5, 6, 7 };
        llama_pos    pos[3]      = { 3, 4, 5 };
        int32_t      n_seq_id[3] = { 1, 1, 2 };
        llama_seq_id s0[1]       = { 1 };
        llama_seq_id s1[1]       = { 1 };
        llama_seq_id s2[2]       = { 1, 2 };
        llama_seq_id * seq_id[4] = { s0, s1, s2, nullptr };
        int8_t       logits[3]   = { 0, 1, 0 };

        llama_batch lb = {};
        lb.n_tokens = 3;
        lb.token    = token;
        lb.pos      = pos;
        lb.n_seq_id = n_seq_id;
        lb.seq_id   = seq_id;
        lb.logits   = logits;

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 3, bb.b.tokens.size());
        t.assert_true("no embeddings", bb.b.embd.empty() && bb.b.n_embd == 0);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(token[i], bb.b.tokens[i].id);
            t.assert_equal(pos[i],   bb.b.tokens[i].pos[0]);
            t.assert_true(!bb.b.tokens[i].has_embd);
            t.assert_equal(logits[i] != 0, bb.b.tokens[i].output);
        }
        t.assert_equal((size_t) 1, bb.b.tokens[0].seq_ids.size());
        t.assert_true(bb.b.tokens[0].seq_ids.count(1) == 1);
        t.assert_equal((size_t) 2, bb.b.tokens[2].seq_ids.size());
        t.assert_true(bb.b.tokens[2].seq_ids.count(1) == 1 && bb.b.tokens[2].seq_ids.count(2) == 1);

        // round trip through the allocator
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_batch & batch = ba.get_batch();
        t.assert_true(batch.token != nullptr && batch.embd == nullptr);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(token[i], batch.token[i]);
            t.assert_equal(pos[i],   batch.pos[i]);
        }
        t.assert_equal(1u, ba.get_n_outputs());
    });

    t.test("defaults_for_null_fields", [&](testing & t) {
        // llama_batch_get_one: only token and n_tokens are set
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_token token[3] = { 5, 6, 7 };
        llama_batch lb = llama_batch_get_one(token, 3);

        batch_builder bb(2, &mem, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 3, bb.b.tokens.size());
        for (int i = 0; i < 3; ++i) {
            t.assert_equal("pos continues after memory",  10 + i, bb.b.tokens[i].pos[0]);
            t.assert_equal("seq_id defaults to 0",        (size_t) 1, bb.b.tokens[i].seq_ids.size());
            t.assert_true(bb.b.tokens[i].seq_ids.count(0) == 1);
        }
        t.assert_true("only the last token is an output", !bb.b.tokens[0].output && !bb.b.tokens[1].output && bb.b.tokens[2].output);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        t.assert_equal(10, ba.seq_pos_min(0));
        t.assert_equal(12, ba.seq_pos_max(0));
    });

    t.test("auto_pos_starts_at_zero_without_memory", [&](testing & t) {
        llama_token token[2] = { 5, 6 };
        llama_batch lb = llama_batch_get_one(token, 2);

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal(0, bb.b.tokens[0].pos[0]);
        t.assert_equal(1, bb.b.tokens[1].pos[0]);
    });

    t.test("auto_pos_is_tracked_per_seq", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9}; // seq 1 is empty

        llama_token  token[4]    = { 5, 6, 7, 8 };
        int32_t      n_seq_id[4] = { 1, 1, 1, 1 };
        llama_seq_id s0[1] = { 0 };
        llama_seq_id s1[1] = { 1 };
        llama_seq_id * seq_id[5] = { s0, s1, s0, s1, nullptr };

        llama_batch lb = {};
        lb.n_tokens = 4;
        lb.token    = token;
        lb.n_seq_id = n_seq_id;
        lb.seq_id   = seq_id;

        batch_builder bb(2, &mem, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal("seq 0 continues after memory", 10, bb.b.tokens[0].pos[0]);
        t.assert_equal("seq 1 starts from 0",           0, bb.b.tokens[1].pos[0]);
        t.assert_equal(11, bb.b.tokens[2].pos[0]);
        t.assert_equal( 1, bb.b.tokens[3].pos[0]);
    });

    t.test("embd_batch_with_mrope_positions", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        float embd[2*n_embd] = { 0, 1, 100, 101 };
        // section-major layout: pos[j*n_tokens + i]
        llama_pos pos[n_pos*2] = {
            10, 11, // temporal
             5,  6, // y
             7,  8, // x
             0,  0,
        };

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.embd     = embd;
        lb.pos      = pos;

        batch_builder bb(n_embd, nullptr, 4, n_pos);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 2, bb.b.tokens.size());
        t.assert_equal("batch width", (size_t) n_embd, bb.b.n_embd);
        for (int i = 0; i < 2; ++i) {
            t.assert_true(bb.b.tokens[i].has_embd);
            t.assert_equal(LLAMA_TOKEN_NULL, bb.b.tokens[i].id);
            t.assert_equal((size_t) i*n_embd, bb.b.tokens[i].embd_off);
            for (uint32_t j = 0; j < n_pos; ++j) {
                t.assert_equal(pos[j*2 + i], bb.b.tokens[i].pos[j]);
            }
        }
        t.assert_equal(100.0f, bb.b.embd[2]);
        t.assert_equal(101.0f, bb.b.embd[3]);

        llama_batch_allocr ba(n_pos);
        t.assert_true(ba.init(bb.b, vocab, false));
        llama_ubatch ub = ba.split_simple(2);
        const llama_pos expected[8] = {10, 11, 5, 6, 7, 8, 0, 0};
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("token_and_embd_both_set", [&](testing & t) {
        // e.g. MTP hook batches
        llama_token token[2] = { 5, 6 };
        float       embd[4]  = { 0, 1, 100, 101 };
        llama_pos   pos[2]   = { 3, 4 };

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.token    = token;
        lb.embd     = embd;
        lb.pos      = pos;

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        for (int i = 0; i < 2; ++i) {
            t.assert_equal(token[i], bb.b.tokens[i].id);
            t.assert_true(bb.b.tokens[i].has_embd);
            t.assert_equal("one position per token", pos[i], bb.b.tokens[i].pos[0]);
        }
        t.assert_equal(100.0f, bb.b.embd[2]);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_batch & batch = ba.get_batch();
        t.assert_true("both kept", batch.token != nullptr && batch.embd != nullptr);
    });

    t.test("embd_row_width_override", [&](testing & t) {
        // encoder input (e.g. eagle3/dflash) is wider than the decoder input
        const uint32_t n_embd_enc = 6;
        float embd[2*n_embd_enc];
        for (int i = 0; i < 2*6; ++i) {
            embd[i] = (float) i;
        }

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.embd     = embd;

        batch_builder bb(2, nullptr, 4, 1, 0, n_embd_enc);
        llama_batch_compat::init(bb.b, lb, n_embd_enc);

        t.assert_equal((size_t) n_embd_enc, bb.b.n_embd);
        t.assert_equal((size_t) 2*n_embd_enc, bb.b.embd.size());
        t.assert_equal((size_t) n_embd_enc, bb.b.tokens[1].embd_off);
        t.assert_equal(6.0f, bb.b.embd[n_embd_enc]);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal("ubatch uses the encoder stride", 6.0f, ub.embd[n_embd_enc]);
    });
}

static void test_mtp_embd_width(testing & t) {
    t.test("mtp_keeps_n_embd_inp_and_takes_state_at_n_embd_out", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd             = 64;
        hparams.n_deepstack_layers = 2;   // makes n_embd_inp() = 64 + 64*2 = 192
        hparams.n_embd_out_impl    = 96;  // makes n_embd_out() = 96

        t.assert_equal("default context uses n_embd_inp (deepstack-aware)",
                (size_t) 192, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context keeps n_embd_inp for the token embeddings",
                (size_t) 192, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context takes the target hidden state at n_embd_out",
                (size_t) 96, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_MTP, hparams));

        t.assert_equal("default context takes no state",
                (size_t) 0, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_DEFAULT, hparams));
    });

    t.test("mtp_state_falls_back_to_n_embd_when_no_override", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd = 64; // no deepstack, no n_embd_out_impl override

        t.assert_equal((size_t) 64, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_LLAMA, hparams));
        t.assert_equal((size_t) 64, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_MTP, hparams));
    });

    t.test("dflash_uses_n_embd_inp_enc", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd              = 64;
        hparams.n_embd_inp_enc_impl = 128; // makes n_embd_inp_enc() = 128
        hparams.n_embd_out_impl     = 96;  // makes n_embd_out() = 96

        t.assert_equal("DFlash uses the encoder input width",
                (size_t) 128, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_DFLASH, hparams));

        t.assert_equal("other archs ignore n_embd_inp_enc",
                (size_t) 64, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context does not change the DFlash input width",
                (size_t) 128, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_DFLASH, hparams));
    });
}

// Catch-up compatibility storage is independent from the allocator's owned batches.
static void test_mtp_compat_reuse(testing & t) {
    struct input {
        std::vector<llama_token> token;
        std::vector<float> embd;
        std::vector<llama_pos> pos;
        std::vector<int32_t> n_seq_id;
        std::vector<llama_seq_id> seq_id;
        std::vector<llama_seq_id *> seq_ptr;
        std::vector<int8_t> output;
        llama_batch batch = {};

        input(int n, int salt) : token(n), embd(n*8), pos(n), n_seq_id(n, 1),
                seq_id(n, 0), seq_ptr(n), output(n, 0) {
            for (int i = 0; i < n; ++i) {
                token[i] = (i + salt) % 64;
                pos[i] = i + salt*100;
                seq_ptr[i] = &seq_id[i];
                for (int j = 0; j < 8; ++j) {
                    embd[i*8+j] = float(i*100 + j + salt);
                }
            }
            batch.n_tokens = n;
            batch.token = token.data();
            batch.embd = embd.data();
            batch.pos = pos.data();
            batch.n_seq_id = n_seq_id.data();
            batch.seq_id = seq_ptr.data();
            batch.logits = output.data();
        }
    };
    auto equal_ext = [](testing & t, const llama_batch_ext & a, const llama_batch_ext & b) {
        t.assert_equal(a.n_embd, b.n_embd);
        t.assert_equal(a.tokens.size(), b.tokens.size());
        t.assert_true("hidden values", a.embd == b.embd);
        for (size_t i = 0; i < a.tokens.size() && i < b.tokens.size(); ++i) {
            const auto & x = a.tokens[i];
            const auto & y = b.tokens[i];
            t.assert_equal(x.id, y.id);
            t.assert_equal(x.has_embd, y.has_embd);
            t.assert_equal(x.embd_off, y.embd_off);
            t.assert_equal(x.output, y.output);
            t.assert_equal(x.decision_order, y.decision_order);
            t.assert_true("sequence IDs", x.seq_ids == y.seq_ids);
            t.assert_true("positions", x.pos == y.pos);
        }
    };
    // Copy semantic values from the caller BEFORE translation. These expected
    // values never depend on an allocator or on the reusable translation buffer.
    struct expected_ub {
        std::vector<llama_token> token;
        std::vector<float> embd;
        std::vector<llama_pos> pos;
        std::vector<llama_seq_id> seq_id;
        std::vector<int8_t> output;
        explicit expected_ub(const input & in)
            : token(in.token.begin(), in.token.begin() + 16),
              embd(in.embd.begin(), in.embd.begin() + 16*8),
              pos(in.pos.begin(), in.pos.begin() + 16),
              seq_id(in.seq_id.begin(), in.seq_id.begin() + 16),
              output(in.output.begin(), in.output.begin() + 16) {}
    };
    auto equal_ub = [](testing & t, const llama_ubatch & a, const expected_ub & b) {
        t.assert_equal(16u, a.n_tokens);
        t.assert_equal(1u, a.n_pos);
        t.assert_true("owned data retained", a.data != nullptr);
        t.assert_true("all accessor arrays retained", a.token && a.embd && a.pos && a.output && a.n_seq_id && a.seq_id);
        if (!a.data || !a.token || !a.embd || !a.pos || !a.output || !a.n_seq_id || !a.seq_id) { return; }
        t.assert_true("owned token IDs", a.data->token == b.token);
        t.assert_true("owned hidden rows", a.data->embd == b.embd);
        t.assert_true("owned positions", a.data->pos == b.pos);
        t.assert_true("owned output flags", a.data->output == b.output);
        for (uint32_t i = 0; i < a.n_tokens && i < 16; ++i) {
            t.assert_equal(b.token[i], a.token[i]);
            t.assert_equal(b.pos[i], a.pos[i]);
            t.assert_equal(b.output[i], a.output[i]);
            t.assert_equal(1, a.n_seq_id[i]);
            t.assert_true("sequence pointer retained", a.seq_id[i] != nullptr);
            if (a.n_seq_id[i] == 1 && a.seq_id[i]) {
                t.assert_equal(b.seq_id[i], a.seq_id[i][0]);
            }
            for (int j = 0; j < 8; ++j) {
                t.assert_equal(b.embd[i*8+j], a.embd[i*8+j]);
            }
        }
    };

    t.test("bounded_eligibility", [&](testing & t) {
        input in(32, 1);
        t.assert_true(llama_batch_compat::can_reuse_mtp(in.batch, 64, 8));
        t.assert_true(!llama_batch_compat::can_reuse_mtp(in.batch, 16, 8));
        t.assert_true(!llama_batch_compat::can_reuse_mtp(in.batch, 64, 0));
        t.assert_true(!llama_batch_compat::can_reuse_mtp(in.batch, 64, size_t(-1)));
        in.output[7] = 1;
        t.assert_true(!llama_batch_compat::can_reuse_mtp(in.batch, 64, 8));
        in.output[7] = 0;
        for (int n : {-1, 0, 15, 8193}) {
            in.batch.n_tokens = n;
            t.assert_true(!llama_batch_compat::can_reuse_mtp(in.batch, 16384, 8));
        }
        in.batch.n_tokens = 32;
        auto missing = in.batch;
        missing.token = nullptr;
        t.assert_true(!llama_batch_compat::can_reuse_mtp(missing, 64, 8));
        missing = in.batch;
        missing.embd = nullptr;
        t.assert_true(!llama_batch_compat::can_reuse_mtp(missing, 64, 8));
        missing = in.batch;
        missing.logits = nullptr;
        t.assert_true(!llama_batch_compat::can_reuse_mtp(missing, 64, 8));
        // Eligibility reads only output flags, not the hypothetical hidden payload.
        in.output.resize(8192, 0);
        in.batch.logits = in.output.data();
        in.batch.n_tokens = 8192;
        t.assert_true("inclusive row/payload bounds", llama_batch_compat::can_reuse_mtp(in.batch, 8192, 4096));
        t.assert_true("payload overflow", !llama_batch_compat::can_reuse_mtp(in.batch, 8192, 4097));
    });

    t.test("grow_shrink_and_retained_ownership", [&](testing & t) {
        llama_vocab vocab;
        batch_builder cached(8, nullptr, 4, 1, 100);
        llama_batch_allocr ba(1);
        std::vector<llama_ubatch> retained;
        std::vector<expected_ub> expected;
        size_t capacity = 0;
        const float * previous = nullptr;
        for (int n : {16, 32, 16, 64, 17, 48, 16}) {
            input in(n, n);
            expected.emplace_back(in); // independent copy of the first16 rows
            batch_builder fresh(8, nullptr, 4, 1, 100);
            llama_batch_compat::init(fresh.b, in.batch);
            llama_batch_compat::reset(cached.b, in.batch);
            equal_ext(t, fresh.b, cached.b);
            t.assert_true("capacity retained", cached.b.embd.capacity() >= capacity);
            if (capacity >= size_t(n*8)) {
                t.assert_true("no reallocation while shrinking", previous == cached.b.embd.data());
            }
            capacity = cached.b.embd.capacity();
            previous = cached.b.embd.data();
            t.assert_true(ba.init(cached.b, vocab, false));
            retained.push_back(ba.split_simple(16));
            std::fill(in.embd.begin(), in.embd.end(), -1.0f);
            std::fill(in.token.begin(), in.token.end(), -1);
            std::fill(in.pos.begin(), in.pos.end(), -1);
            std::fill(cached.b.embd.begin(), cached.b.embd.end(), -2.0f);
            cached.b.clear();
            fresh.b.clear();
            for (size_t i = 0; i < retained.size(); ++i) {
                equal_ub(t, retained[i], expected[i]);
            }
        }
        input bad(32, 1);
        bad.token[0] = 101;
        llama_batch_compat::reset(cached.b, bad.batch);
        t.assert_true("invalid input rejected", !ba.init(cached.b, vocab, false));
        bad.token[0] = 1;
        llama_batch_compat::reset(cached.b, bad.batch);
        t.assert_true("valid input recovers", ba.init(cached.b, vocab, false));
        for (size_t i = 0; i < retained.size(); ++i) {
            equal_ub(t, retained[i], expected[i]);
        }
    });

    t.test("ineligible_uses_ordinary_translation", [&](testing & t) {
        input in(17, 1);
        in.batch.token = nullptr;
        in.batch.logits = nullptr;
        in.batch.pos = nullptr;
        t.assert_true(!llama_batch_compat::can_reuse_mtp(in.batch, 64, 8));
        batch_builder fresh(8), reset(8);
        llama_batch_compat::init(fresh.b, in.batch);
        llama_batch_compat::reset(reset.b, in.batch);
        equal_ext(t, fresh.b, reset.b);
        t.assert_true("default last output preserved", fresh.b.tokens.back().output);
    });
}

static void test_cached_decode_split(testing & t) {
    for (const auto & lengths : {std::pair<int, int>{5, 5}, {5, 3}, {1, 5}, {5, 1}}) {
        t.test("rollback_tail_" + std::to_string(lengths.first) + "_" + std::to_string(lengths.second), [&](testing & t) {
            batch_builder bb;
            for (int seq = 0; seq < 2; ++seq) {
                const int count = seq == 0 ? lengths.first : lengths.second;
                for (int pos = 0; pos < count; ++pos) {
                    bb.add(pos, {seq}, true);
                }
            }
            llama_vocab vocab;
            llama_batch_allocr ba(1);
            t.assert_true(ba.init(bb.b, vocab, false));
            std::vector<int> seen(lengths.first + lengths.second, 0);
            std::map<llama_seq_id, int> chunks;
            while (true) {
                auto ub = ba.split_equal(6, false, 5);
                if (ub.n_tokens == 0) { break; }
                t.assert_true(ub.n_tokens <= 6);
                for (uint32_t seq = 0; seq < ub.n_seqs; ++seq) {
                    ++chunks[ub.seq_id[seq * ub.n_seq_tokens][0]];
                }
                for (auto idx : ub.data->batch_idxs) { ++seen.at(idx); }
            }
            for (auto count : seen) { t.assert_equal(1, count); }
            t.assert_equal(1, chunks[0]);
            t.assert_equal(1, chunks[1]);
            const auto & outputs = ba.get_out_ids();
            t.assert_equal(seen.size(), outputs.size());
        });
    }
}

// LLAMA_VERIFY_RAGGED: split_equal takes unequal verify widths of several sequences as one ragged ubatch
static void test_verify_ragged(testing & t) {
    llama_vocab vocab;

    // n_tokens[s] tokens for seq s at positions 100.., output on every token (a verify batch)
    auto make_batch = [](batch_builder & bb, std::initializer_list<int> n_tokens) {
        llama_seq_id s = 0;
        for (int n : n_tokens) {
            for (int i = 0; i < n; ++i) {
                bb.add(100 + i, {s}, true);
            }
            ++s;
        }
    };

    t.test("fits", [&](testing & t) {
        t.assert_true("3 5 5 8", llama_verify_ragged_fits({3, 5, 5, 8}, 512, 8, 32));
        t.assert_true("1 8", llama_verify_ragged_fits({1, 8}, 512, 8, 32));
        t.assert_true("equal rows stay equal", !llama_verify_ragged_fits({5, 5, 5, 5}, 512, 8, 32));
        t.assert_true("one seq", !llama_verify_ragged_fits({5}, 512, 8, 32));
        t.assert_true("9 rows", !llama_verify_ragged_fits({3, 9}, 512, 8, 32));
        t.assert_true("total cap", !llama_verify_ragged_fits({8, 8, 8, 7, 2}, 512, 8, 32));
        t.assert_true("n_ubatch", !llama_verify_ragged_fits({3, 5}, 7, 8, 32));
        t.assert_true("off", !llama_verify_ragged_fits({3, 5}, 512, 0, 32));
    });

    t.test("one_ragged_ubatch", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {3, 5, 5, 8});
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        ba.set_split_ragged(LLAMA_VERIFY_RAGGED_ROWS_MAX, LLAMA_VERIFY_RAGGED_TOTAL_MAX);

        llama_ubatch ub = ba.split_equal(512, true, 0);
        t.assert_true(ub.is_ragged());
        t.assert_true(ub.equal_seqs());
        t.assert_equal(21u, ub.n_tokens);
        t.assert_equal(4u, ub.n_seqs);
        t.assert_equal(4u, ub.n_seqs_unq);
        t.assert_equal("n_seq_tokens = widest", 8u, ub.n_seq_tokens);
        const uint32_t rows[4] = {3, 5, 5, 8};
        uint32_t i = 0;
        for (uint32_t s = 0; s < 4; ++s) {
            t.assert_equal(rows[s], ub.data->seq_rows[s]);
            t.assert_equal((llama_seq_id) s, ub.seq_id_unq[s]);
            for (uint32_t r = 0; r < rows[s]; ++r, ++i) {
                t.assert_equal("stream-major rows", (llama_seq_id) s, ub.seq_id[i][0]);
                t.assert_equal((llama_pos) (100 + r), ub.pos[i]);
            }
        }
        t.assert_equal(0u, ba.split_equal(512, true, 0).n_tokens);
        t.assert_equal(21u, ba.get_n_used());
    });

    t.test("keep_tail_holds", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {2, 6});
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        ba.set_split_ragged(LLAMA_VERIFY_RAGGED_ROWS_MAX, LLAMA_VERIFY_RAGGED_TOTAL_MAX);
        llama_ubatch ub = ba.split_equal(512, true, 3);
        t.assert_true("every seq is emptied, so the tails are whole", ub.is_ragged() && ub.n_tokens == 8);
    });

    // drafter features (embd_layer_inp / unmasked nextn) are stored in ubatch row order and put back in batch order by
    // llama_context::output_reorder through ubatch.data->batch_idxs (the device copy scatters by the same idxs): with
    // round-robin batch rows the ragged ubatch (stream-major) must still map every row to its own batch token
    t.test("batch_idxs_map", [&](testing & t) {
        const int n_rows[3] = {3, 5, 1};
        batch_builder bb;
        std::vector<llama_seq_id> bseq; // batch index -> (seq, pos)
        std::vector<llama_pos>    bpos;
        for (int r = 0; r < 5; ++r) {
            for (int s = 0; s < 3; ++s) {
                if (r < n_rows[s]) {
                    t.assert_equal((int32_t) bseq.size(), bb.add(100 + r, {s}, true));
                    bseq.push_back(s);
                    bpos.push_back(100 + r);
                }
            }
        }
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        ba.set_split_ragged(LLAMA_VERIFY_RAGGED_ROWS_MAX, LLAMA_VERIFY_RAGGED_TOTAL_MAX);
        llama_ubatch ub = ba.split_equal(512, true, 0);
        t.assert_true(ub.is_ragged());
        t.assert_equal(9u, ub.n_tokens);
        const auto & bi = ub.data->batch_idxs;
        t.assert_equal((size_t) 9, bi.size());
        std::vector<int> seen(9, 0);
        bool moved = false;
        for (uint32_t i = 0; i < ub.n_tokens; ++i) {
            t.assert_true("idx in range", bi[i] >= 0 && bi[i] < 9);
            seen[bi[i]]++;
            moved = moved || bi[i] != (int32_t) i;
            t.assert_equal("row -> its batch token (seq)", bseq[bi[i]], ub.seq_id[i][0]);
            t.assert_equal("row -> its batch token (pos)", bpos[bi[i]], ub.pos[i]);
        }
        for (int k = 0; k < 9; ++k) {
            t.assert_equal("permutation", 1, seen[k]);
        }
        t.assert_true("stream-major rows differ from the round-robin batch order", moved);

        // the cycle swap of output_reorder on a row buffer tagged with the row's batch token: row j ends at batch j
        std::vector<int32_t> idx(bi.begin(), bi.end());
        std::vector<llama_pos> buf(ub.pos, ub.pos + ub.n_tokens);
        for (size_t i = 0; i < idx.size(); ++i) {
            while (idx[i] != (int32_t) i) {
                const int32_t j = idx[i];
                std::swap(buf[i], buf[j]);
                std::swap(idx[i], idx[j]);
            }
        }
        for (int k = 0; k < 9; ++k) {
            t.assert_equal("reordered row = batch row", bpos[k], buf[k]);
        }
    });

    // the equal split, as before, when ragged is off or does not fit
    auto equal_case = [&](testing & t, std::initializer_list<int> n, uint32_t rows_max, bool sequential, uint32_t want_tokens) {
        batch_builder bb;
        make_batch(bb, n);
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        ba.set_split_ragged(rows_max, LLAMA_VERIFY_RAGGED_TOTAL_MAX);
        llama_ubatch ub = ba.split_equal(512, sequential, 0);
        t.assert_true("not ragged", !ub.is_ragged());
        t.assert_equal(want_tokens, ub.n_tokens);
        t.assert_equal(want_tokens/ub.n_seqs, ub.n_seq_tokens);
    };
    t.test("off",            [&](testing & t) { equal_case(t, {3, 5}, 0, true, 6); });
    t.test("equal_rows",     [&](testing & t) { equal_case(t, {4, 4}, 8, true, 8); });
    t.test("over_rows_max",  [&](testing & t) { equal_case(t, {3, 9}, 8, true, 6); });
    t.test("not_sequential", [&](testing & t) { equal_case(t, {3, 5}, 8, false, 6); });
}

static void test_split_pos_spots(testing & t) {
    llama_vocab vocab;

    auto collect_ends = [&](llama_batch_allocr & ba, uint32_t ub, uint32_t keep_tail, bool simple) {
        std::vector<std::pair<llama_pos, llama_pos>> spans;
        while (true) {
            llama_ubatch u = simple ? ba.split_simple(ub) : ba.split_equal(ub, true, keep_tail);
            if (u.n_tokens == 0) {
                break;
            }
            spans.emplace_back(u.pos[0], u.pos[u.n_tokens - 1] + 1);
        }
        return spans;
    };

    t.test("unaligned_end_ub_spot_equal", [&](testing & t) {
        // Mirror single-pass B1 [0, n_task - 4) with ub=8, n_task=29 -> end_ub=17, end_tail=25.
        // Ubatches must be [0,8), [8,16), [16,17), [17,25) so p_end == 17 matches capture_ubatch().
        batch_builder bb;
        for (llama_pos p = 0; p < 25; ++p) {
            bb.add(p, {0}, false);
        }
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        ba.set_split_pos_spots({ 17, 8, 17 }); // unsorted + duplicate

        const auto spans = collect_ends(ba, 8, /*keep_tail=*/ 2, /*simple=*/ false);
        t.assert_equal((size_t) 4, spans.size());
        t.assert_true("[0,8)",   spans[0] == std::make_pair<llama_pos, llama_pos>(0, 8));
        t.assert_true("[8,16)",  spans[1] == std::make_pair<llama_pos, llama_pos>(8, 16));
        t.assert_true("[16,17)", spans[2] == std::make_pair<llama_pos, llama_pos>(16, 17));
        t.assert_true("[17,25)", spans[3] == std::make_pair<llama_pos, llama_pos>(17, 25));

        // split_reset() preserves spots for B1 retry at a smaller ubatch size (8 -> 4).
        ba.split_reset();
        const auto retry = collect_ends(ba, 4, /*keep_tail=*/ 2, /*simple=*/ false);
        bool saw_17 = false;
        for (const auto & sp : retry) {
            saw_17 = saw_17 || sp.second == 17;
        }
        t.assert_true("retry preserves spot 17", saw_17);
        t.assert_equal((llama_pos) 25, retry.back().second);

        // Next init() clears stale spots.
        t.assert_true(ba.init(bb.b, vocab, false));
        const auto fresh = collect_ends(ba, 8, /*keep_tail=*/ 2, /*simple=*/ false);
        t.assert_equal((size_t) 4, fresh.size());
        t.assert_true("cleared spot gives [16,23)", fresh[2] == std::make_pair<llama_pos, llama_pos>(16, 23));
    });

    t.test("unaligned_spot_with_later_aligned_spot", [&](testing & t) {
        // Unaligned end_ub=13 followed by an aligned spot at 16 within [0, 21) (ub=8).
        batch_builder bb;
        for (llama_pos p = 0; p < 21; ++p) {
            bb.add(p, {0}, false);
        }
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        ba.set_split_pos_spots({ 13, 16 });

        const auto spans = collect_ends(ba, 8, /*keep_tail=*/ 2, /*simple=*/ false);
        t.assert_equal((size_t) 4, spans.size());
        t.assert_true("[0,8)",   spans[0] == std::make_pair<llama_pos, llama_pos>(0, 8));
        t.assert_true("[8,13)",  spans[1] == std::make_pair<llama_pos, llama_pos>(8, 13));
        t.assert_true("[13,16)", spans[2] == std::make_pair<llama_pos, llama_pos>(13, 16));
        t.assert_true("[16,21)", spans[3] == std::make_pair<llama_pos, llama_pos>(16, 21));
    });

    t.test("unaligned_spot_simple", [&](testing & t) {
        batch_builder bb;
        for (llama_pos p = 0; p < 14; ++p) {
            bb.add(p, {0}, false);
        }
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        ba.set_split_pos_spots({ 5 });

        const auto spans = collect_ends(ba, 8, 0, /*simple=*/ true);
        t.assert_equal((size_t) 3, spans.size());
        t.assert_true("[0,5)",   spans[0] == std::make_pair<llama_pos, llama_pos>(0, 5));
        t.assert_true("[5,13)",  spans[1] == std::make_pair<llama_pos, llama_pos>(5, 13));
        t.assert_true("[13,14)", spans[2] == std::make_pair<llama_pos, llama_pos>(13, 14));
    });

    t.test("keep_tail_overrides_close_spot", [&](testing & t) {
        // Documents the keep_tail contract that the server's n_end - pos >= ckpt_min_tail guard depends on:
        // a spot leaving fewer than keep_tail tokens is absorbed so the tail invariant always holds.
        batch_builder bb;
        for (llama_pos p = 0; p < 21; ++p) {
            bb.add(p, {0}, false);
        }
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        ba.set_split_pos_spots({ 18 });

        const auto spans = collect_ends(ba, 8, /*keep_tail=*/ 4, /*simple=*/ false);
        t.assert_equal((size_t) 3, spans.size());
        t.assert_true("[0,8)",   spans[0] == std::make_pair<llama_pos, llama_pos>(0, 8));
        t.assert_true("[8,16)",  spans[1] == std::make_pair<llama_pos, llama_pos>(8, 16));
        t.assert_true("[16,21)", spans[2] == std::make_pair<llama_pos, llama_pos>(16, 21));
    });
}

int main(int argc, char ** argv) {
    testing t;

    // the ubatch block pool (PR #51) is opt-in: the reuse cases below need it on
#ifdef _WIN32
    _putenv_s("LLAMA_UBATCH_POOL", "1");
#else
    setenv("LLAMA_UBATCH_POOL", "1", 1);
#endif

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (!t.verbose) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("init",           test_init);
    t.test("content_types",  test_content_types);
    t.test("mixed",          test_mixed);
    t.test("compat",         test_compat);
    t.test("mtp_compat_reuse", test_mtp_compat_reuse);
    t.test("split",          test_split);
    t.test("udata_reuse",    test_udata_reuse);
    t.test("cached_decode_split", test_cached_decode_split);
    t.test("keep_tail",      test_keep_tail);
    t.test("mrope",          test_mrope);
    t.test("mtp_embd_width", test_mtp_embd_width);
    t.test("verify_ragged",  test_verify_ragged);
    t.test("split_pos_spots", test_split_pos_spots);

    return t.summary();
}
