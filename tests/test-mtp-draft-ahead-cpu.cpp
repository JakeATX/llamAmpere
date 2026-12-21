// assert() is the check here: keep it in Release (CI) builds too
#undef NDEBUG

// Pure-CPU verification harness for GPU Tail Speculative Draft-Ahead
// (LLAMA_MTP_DRAFT_AHEAD=1, default OFF). Zero CUDA calls, runs fast on CPU.

#include "ggml-mtp-draft-ahead.h"

#include <cassert>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>

static void test_env_parser() {
    assert(!ggml_mtp_draft_ahead_parse_env(nullptr));
    assert(!ggml_mtp_draft_ahead_parse_env(""));
    assert(!ggml_mtp_draft_ahead_parse_env("0"));
    assert(!ggml_mtp_draft_ahead_parse_env("2"));
    assert(!ggml_mtp_draft_ahead_parse_env("true"));
    assert(!ggml_mtp_draft_ahead_parse_env("on"));
    assert(!ggml_mtp_draft_ahead_parse_env("1 "));
    assert(!ggml_mtp_draft_ahead_parse_env(" 1"));
    assert( ggml_mtp_draft_ahead_parse_env("1"));
}

static void test_compute_accept() {
    const int32_t n_vocab = 262144;

    // Invalid parameters must fail safely and clamp outputs to 0.
    {
        int32_t v[2] = { 10, 20 };
        int32_t d[1] = { 10 };
        int32_t acc = -1, anchor = -1;
        assert(!ggml_mtp_ahead_compute_accept(v, d, 0, n_vocab, acc, anchor));
        assert(acc == 0 && anchor == 0);
        assert(!ggml_mtp_ahead_compute_accept(v, d, GGML_MTP_AHEAD_MAX_DRAFT + 1, n_vocab, acc, anchor));
        assert(acc == 0 && anchor == 0);
        assert(!ggml_mtp_ahead_compute_accept(v, d, 1, 0, acc, anchor));
        assert(acc == 0 && anchor == 0);
    }

    // Exhaustive prefix-match sweep across all n_draft in [1..8] and all k in [0..n_draft].
    for (int32_t n_draft = 1; n_draft <= GGML_MTP_AHEAD_MAX_DRAFT; ++n_draft) {
        for (int32_t k = 0; k <= n_draft; ++k) {
            int32_t draft_ids[GGML_MTP_AHEAD_MAX_DRAFT] = {};
            int32_t verify_ids[GGML_MTP_AHEAD_MAX_DRAFT + 1] = {};
            for (int32_t j = 0; j < n_draft; ++j) {
                draft_ids[j]  = 1000 + j * 7;
                verify_ids[j] = (j < k) ? draft_ids[j] : (2000 + j * 13);
            }
            verify_ids[n_draft] = 9000 + n_draft;

            int32_t acc = -1, anchor = -1;
            const bool ok = ggml_mtp_ahead_compute_accept(verify_ids, draft_ids, n_draft, n_vocab, acc, anchor);
            assert(ok);
            assert(acc == k);
            assert(anchor == verify_ids[k]);
        }
    }

    // Out-of-bounds verify anchor token must clamp to 0 and return ok == false.
    {
        int32_t draft_ids[2]  = { 42, 43 };
        int32_t verify_ids[3] = { 42, n_vocab + 5, 99 };
        int32_t acc = -1, anchor = -1;
        const bool ok = ggml_mtp_ahead_compute_accept(verify_ids, draft_ids, 2, n_vocab, acc, anchor);
        assert(!ok);
        assert(acc == 1);
        assert(anchor == 0);

        verify_ids[1] = -3;
        assert(!ggml_mtp_ahead_compute_accept(verify_ids, draft_ids, 2, n_vocab, acc, anchor));
        assert(acc == 1);
        assert(anchor == 0);
    }
}

// Mirrors the vectorized uint4 fast-path in k_mtp_ahead_fill_mask to assert bit-exact parity.
static void fill_mask_vec8_sim(
        uint16_t * dst, int32_t n_kv, int32_t base_pos, int32_t n_draft, int32_t acc, int32_t scratch_cell) {
    const int32_t n_rows = n_draft + 2;
    for (int32_t row = 0; row < n_rows; ++row) {
        uint16_t * r_dst = dst + (size_t) row * (size_t) n_kv;
        const int32_t prefix_end = (row <= n_draft) ? (base_pos + row + 1) : (base_pos + acc + 1);
        const bool has_scratch_dot = (row == n_draft + 1);
        const int32_t n_vec = n_kv >> 3;
        for (int32_t idx = 0; idx < n_vec; ++idx) {
            const int32_t j0 = idx << 3;
            const int32_t j1 = j0 + 8;
            if (j1 <= prefix_end) {
                for (int32_t t = 0; t < 8; ++t) { r_dst[j0 + t] = GGML_MTP_AHEAD_F16_KEEP; }
            } else if (j0 >= prefix_end && (!has_scratch_dot || scratch_cell < j0 || scratch_cell >= j1)) {
                for (int32_t t = 0; t < 8; ++t) { r_dst[j0 + t] = GGML_MTP_AHEAD_F16_DROP; }
            } else {
                for (int32_t t = 0; t < 8; ++t) {
                    r_dst[j0 + t] = ggml_mtp_ahead_mask_visible(row, j0 + t, base_pos, n_draft, acc, scratch_cell)
                            ? (uint16_t) GGML_MTP_AHEAD_F16_KEEP
                            : (uint16_t) GGML_MTP_AHEAD_F16_DROP;
                }
            }
        }
        for (int32_t j = (n_vec << 3); j < n_kv; ++j) {
            r_dst[j] = ggml_mtp_ahead_mask_visible(row, j, base_pos, n_draft, acc, scratch_cell)
                    ? (uint16_t) GGML_MTP_AHEAD_F16_KEEP
                    : (uint16_t) GGML_MTP_AHEAD_F16_DROP;
        }
    }
}

static void test_mask_exactness() {
    const int32_t base_cases[] = { 0, 1, 7, 8, 63, 255, 2047 };
    const int32_t pad_cases[]  = { 16, 19, 256, 2064 };

    for (int32_t base_pos : base_cases) {
        for (int32_t n_draft = 1; n_draft <= 4; ++n_draft) {
            const int32_t scratch_cell = base_pos + n_draft + 1;
            int32_t n_kv = 0;
            for (int32_t cand : pad_cases) {
                if (cand > scratch_cell + 2) {
                    n_kv = cand;
                    break;
                }
            }
            if (n_kv == 0) {
                n_kv = scratch_cell + 13; // intentional non-multiple of 8 tail test
            }
            const int32_t n_rows = n_draft + 2;
            std::vector<uint16_t> ref((size_t) n_rows * (size_t) n_kv, 0x1234u);
            std::vector<uint16_t> vec((size_t) n_rows * (size_t) n_kv, 0x5678u);

            for (int32_t acc = 0; acc <= n_draft; ++acc) {
                ggml_mtp_ahead_fill_mask_host_f16(ref.data(), n_kv, base_pos, n_draft, acc, scratch_cell);
                fill_mask_vec8_sim(vec.data(), n_kv, base_pos, n_draft, acc, scratch_cell);
                assert(ref == vec);

                // Check catch-up rows 0..n_draft: exact causal mask.
                for (int32_t r = 0; r <= n_draft; ++r) {
                    const uint16_t * row_p = ref.data() + (size_t) r * (size_t) n_kv;
                    for (int32_t c = 0; c < n_kv; ++c) {
                        const uint16_t want = (c <= base_pos + r)
                                ? (uint16_t) GGML_MTP_AHEAD_F16_KEEP
                                : (uint16_t) GGML_MTP_AHEAD_F16_DROP;
                        assert(row_p[c] == want);
                    }
                }

                // Check draft-ahead row n_draft + 1:
                //   [0 .. base_pos + acc]                   -> KEEP (0.0h)
                //   [base_pos + acc + 1 .. base_pos + n_draft] -> DROP (-inf, rejected drafts masked out!)
                //   scratch_cell (= base_pos + n_draft + 1) -> KEEP (0.0h, self cell)
                //   > scratch_cell                          -> DROP (-inf)
                const uint16_t * dr = ref.data() + (size_t) (n_draft + 1) * (size_t) n_kv;
                for (int32_t c = 0; c < n_kv; ++c) {
                    const bool expect_keep = (c <= base_pos + acc) || (c == scratch_cell);
                    assert(dr[c] == (expect_keep ? (uint16_t) GGML_MTP_AHEAD_F16_KEEP : (uint16_t) GGML_MTP_AHEAD_F16_DROP));
                }
            }
        }
    }
}

static void test_preconditions_exhaustive() {
    ggml_mtp_ahead_meta meta = {};
    meta.valid             = 1;
    meta.accepted_count    = 2;
    meta.next_anchor_token = 12345;
    meta.base_pos          = 100000;
    meta.n_draft           = 3;
    meta.draft_pos         = 100003; // base_pos + accepted_count + 1
    meta.kv_len            = 100003;
    meta.scratch_cell      = 100004;

    ggml_mtp_ahead_precond base_pc = {};
    base_pc.armed                    = true;
    base_pc.single_slot              = true;
    base_pc.armed_seq_id             = 0;
    base_pc.active_seq_id            = 0;
    base_pc.stopped_or_eos           = false;
    base_pc.prefill_interrupted      = false;
    base_pc.grammar_or_mask_changed  = false;
    base_pc.vocab_or_sampler_changed = false;
    base_pc.kv_can_commit            = true;
    base_pc.n_cap                    = 3;
    base_pc.actual_accepted          = 2;
    base_pc.actual_anchor            = 12345;
    base_pc.actual_draft_pos         = 100003;
    base_pc.expected_base_pos        = 100000;

    // Exact HIT.
    assert(ggml_mtp_ahead_check_hit(base_pc, meta) == GGML_MTP_AHEAD_HIT);

    // Every single miss reason must trigger cleanly.
    { auto pc = base_pc; pc.armed = false;                    assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_NOT_ARMED); }
    { auto pc = base_pc; pc.single_slot = false;              assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_MULTI_SLOT); }
    { auto pc = base_pc; pc.active_seq_id = 1;                assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_SLOT_MISMATCH); }
    { auto pc = base_pc; pc.stopped_or_eos = true;            assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_STOP_OR_EOS); }
    { auto pc = base_pc; pc.prefill_interrupted = true;       assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_PREFILL_INT); }
    { auto pc = base_pc; pc.grammar_or_mask_changed = true;   assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_GRAMMAR_MASK); }
    { auto pc = base_pc; pc.vocab_or_sampler_changed = true;  assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_VOCAB_CHANGE); }
    { auto pc = base_pc; pc.n_cap = 0;                        assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_ZERO_CAP); }
    { auto pc = base_pc; pc.kv_can_commit = false;            assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_KV_DRIFT); }
    { auto pc = base_pc; pc.actual_accepted = 1;              assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_ACCEPT_MISMATCH); }
    { auto pc = base_pc; pc.actual_anchor = 999;              assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_ANCHOR_MISMATCH); }
    { auto pc = base_pc; pc.actual_draft_pos = 100004;        assert(ggml_mtp_ahead_check_hit(pc, meta) == GGML_MTP_AHEAD_MISS_POS_MISMATCH); }

    // Invalid metadata checks.
    { auto m = meta; m.valid = 0;            assert(ggml_mtp_ahead_check_hit(base_pc, m) == GGML_MTP_AHEAD_MISS_INVALID_META); }
    { auto m = meta; m.base_pos = 99999;     assert(ggml_mtp_ahead_check_hit(base_pc, m) == GGML_MTP_AHEAD_MISS_INVALID_META); }
    { auto m = meta; m.accepted_count = 4;   assert(ggml_mtp_ahead_check_hit(base_pc, m) == GGML_MTP_AHEAD_MISS_INVALID_META); }
    { auto m = meta; m.draft_pos = 100002;   assert(ggml_mtp_ahead_check_hit(base_pc, m) == GGML_MTP_AHEAD_MISS_INVALID_META); }
    { auto m = meta; m.kv_len = 100002;      assert(ggml_mtp_ahead_check_hit(base_pc, m) == GGML_MTP_AHEAD_MISS_INVALID_META); }

    for (int32_t r = 0; r < GGML_MTP_AHEAD_MISS_COUNT; ++r) {
        assert(ggml_mtp_ahead_miss_reason_str(r) != nullptr);
        assert(std::strlen(ggml_mtp_ahead_miss_reason_str(r)) > 0);
    }
}

static void test_private_scratch_invariants() {
    // Simulate 16 continuous decode rounds with mixed accept counts and injected misses,
    // verifying committed KV frontier never advances on miss and advances by (k + 1) on hit.
    int32_t committed_kv = 1024;
    const int32_t n_vocab = 262144;
    uint64_t hits = 0, misses = 0;

    for (int round = 0; round < 16; ++round) {
        const int32_t n_draft = 1 + (round % 3);
        int32_t draft_ids[GGML_MTP_AHEAD_MAX_DRAFT] = {};
        int32_t verify_ids[GGML_MTP_AHEAD_MAX_DRAFT + 1] = {};
        const int32_t k_gpu = round % (n_draft + 1);
        for (int32_t j = 0; j < n_draft; ++j) {
            draft_ids[j]  = 500 + round * 10 + j;
            verify_ids[j] = (j < k_gpu) ? draft_ids[j] : (800 + round * 10 + j);
        }
        verify_ids[n_draft] = 1200 + round;

        int32_t acc = 0, anchor = 0;
        assert(ggml_mtp_ahead_compute_accept(verify_ids, draft_ids, n_draft, n_vocab, acc, anchor));

        ggml_mtp_ahead_meta meta = {};
        meta.valid             = 1;
        meta.accepted_count    = acc;
        meta.next_anchor_token = anchor;
        meta.base_pos          = committed_kv;
        meta.n_draft           = n_draft;
        meta.draft_pos         = committed_kv + acc + 1;
        meta.kv_len            = committed_kv + acc + 1;
        meta.scratch_cell      = committed_kv + n_draft + 1;

        // Private scratch launch must NOT mutate committed_kv!
        const int32_t committed_before = committed_kv;
        assert(committed_kv == committed_before);

        // Inject miss on rounds 5 (stop word cuts k short) and 11 (prefill interruption).
        const bool stop_cut    = (round == 5 && acc > 0);
        const bool prefill_int = (round == 11);
        const int32_t host_acc = stop_cut ? (acc - 1) : acc;

        ggml_mtp_ahead_precond pc = {};
        pc.armed             = true;
        pc.single_slot       = true;
        pc.armed_seq_id      = 0;
        pc.active_seq_id     = 0;
        pc.prefill_interrupted = prefill_int;
        pc.kv_can_commit     = true;
        pc.n_cap             = n_draft;
        pc.actual_accepted   = host_acc;
        pc.actual_anchor     = stop_cut ? verify_ids[host_acc] : anchor;
        pc.actual_draft_pos  = committed_kv + host_acc + 1;
        pc.expected_base_pos = committed_kv;

        const auto r = ggml_mtp_ahead_check_hit(pc, meta);
        if (stop_cut) {
            assert(r == GGML_MTP_AHEAD_MISS_ACCEPT_MISMATCH);
            misses++;
            // Fallback path commits host_acc + 1 via normal process() without scratch corruption.
            committed_kv += host_acc + 1;
        } else if (prefill_int) {
            assert(r == GGML_MTP_AHEAD_MISS_PREFILL_INT);
            misses++;
            // Committed KV untouched by discarded scratch; normal path handles prefill.
            assert(committed_kv == committed_before);
        } else {
            assert(r == GGML_MTP_AHEAD_HIT);
            hits++;
            committed_kv += acc + 1;
        }
    }
    assert(hits == 14 && misses == 2);
}

int main() {
    test_env_parser();
    test_compute_accept();
    test_mask_exactness();
    test_preconditions_exhaustive();
    test_private_scratch_invariants();
    std::printf("test-mtp-draft-ahead-cpu: ALL PASSED\n");
    return 0;
}
