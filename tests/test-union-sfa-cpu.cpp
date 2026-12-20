// Pure-CPU verification harness for [UNION-SFA]:
//   1. Flag parser & (block_id << 4) | row_bitmask encoding/decoding (including edge block_ids up to 2^28 - 2)
//   2. Union block-list construction parity: Path 1A (top_k + orig_mask) vs Path 1B (sel_mask) bit-exact
//   3. Exact mathematical equivalence of union masked online-softmax + Split-K LSE combine vs
//      independent per-row FP64 reference across N=2/3/4, 100% overlap, 100% disjoint, realistic 85-95%
//      partial overlap, empty/all-masked rows, tail lengths around BLOCK_N=32, extreme logit scales, and
//      Split-K partitions (including n_splits > n_tiles)
//   4. Contiguous same-sequence ubatch verification predicate

#include "fattn-union-sfa-common.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

static int g_failures = 0;

#define CHECK_TRUE(cond, ...)                                                           \
    do {                                                                                \
        if (!(cond)) {                                                                  \
            std::fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);                 \
            std::fprintf(stderr, __VA_ARGS__);                                          \
            std::fprintf(stderr, "\n");                                                 \
            ++g_failures;                                                               \
            return;                                                                     \
        }                                                                               \
    } while (0)

// Materialize sel_mask from (top_k, orig_mask) with the exact semantics of GGML_OP_TOP_K_MASK.
static std::vector<float> materialize_sel_mask(
        const std::vector<int32_t> & top_k,
        const std::vector<float> &   orig_mask,
        const int                    n_kv,
        const int                    n_rows,
        const int                    n_top) {
    const float ninf = -std::numeric_limits<float>::infinity();
    std::vector<float> sel((size_t) n_rows * (size_t) n_kv, ninf);
    for (int r = 0; r < n_rows; ++r) {
        for (int j = 0; j < n_top; ++j) {
            const int32_t p = top_k[(size_t) r * n_top + j];
            if (p >= 0 && p < n_kv) {
                sel[(size_t) r * n_kv + p] = orig_mask[(size_t) r * n_kv + p];
            }
        }
    }
    return sel;
}

static void test_flag_and_packing() {
    CHECK_TRUE(!ggml_cuda_union_sfa_flag_enabled(nullptr), "nullptr must be disabled");
    CHECK_TRUE(!ggml_cuda_union_sfa_flag_enabled(""), "empty must be disabled");
    CHECK_TRUE(!ggml_cuda_union_sfa_flag_enabled("0"), "0 must be disabled");
    CHECK_TRUE( ggml_cuda_union_sfa_flag_enabled("1"), "1 must be enabled");
    CHECK_TRUE(!ggml_cuda_union_sfa_flag_enabled("2"), "2 must be disabled");
    CHECK_TRUE(!ggml_cuda_union_sfa_flag_enabled("10"), "10 must be disabled");
    CHECK_TRUE(!ggml_cuda_union_sfa_flag_enabled("true"), "true must be disabled");

    const uint32_t edge_ids[] = {
        0u, 1u, 31u, 32u, 33u, 2047u, 2048u, 100000u, 1048576u,
        UNION_SFA_MAX_BLOCK_ID - 1u, UNION_SFA_MAX_BLOCK_ID
    };
    for (uint32_t blk : edge_ids) {
        for (uint32_t mask = 1u; mask <= UNION_SFA_MASK_ALL; ++mask) {
            const uint32_t packed = union_sfa_pack(blk, mask);
            CHECK_TRUE(packed != UNION_SFA_SENTINEL, "packed entry collided with sentinel for blk=%u mask=%u", blk, mask);
            CHECK_TRUE(packed < UNION_SFA_SENTINEL, "packed entry must sort strictly below sentinel");
            CHECK_TRUE(union_sfa_block_id(packed) == blk, "block_id round-trip mismatch");
            CHECK_TRUE(union_sfa_row_mask(packed) == mask, "row_mask round-trip mismatch");
            for (int r = 0; r < 4; ++r) {
                CHECK_TRUE(union_sfa_row_selected(packed, r) == (((mask >> r) & 1u) != 0u), "row_selected mismatch");
            }
        }
    }

    // Verify Split-K planner bounds across single-user and multi-user shapes.
    CHECK_TRUE(union_sfa_plan_splits(82, 1, 1, 100000, 4, 2048) == 64, "1u N=4 splits expected 64");
    CHECK_TRUE(union_sfa_plan_splits(82, 2, 1, 100000, 3, 2048) == 41, "2u N=3 splits expected 41");
    CHECK_TRUE(union_sfa_plan_splits(82, 4, 1, 100000, 2, 2048) == 21, "4u N=2 splits expected 21");
    CHECK_TRUE(union_sfa_plan_splits(82, 1, 1, 64,     2, 64)   == 2,  "tiny n_kv splits clamped to max_tiles");

    std::printf("PASS: test_flag_and_packing\n");
}

static void verify_scenario(
        const char *                 name,
        const int                    n_kv,
        const int                    n_rows,
        const int                    n_head,
        const int                    D,
        const int                    n_top,
        const std::vector<int32_t> & top_k,
        const std::vector<float> &   orig_mask,
        const std::vector<int> &     split_list,
        const float                  q_amp,
        const uint32_t               seed,
        const double                 expected_min_comp,
        const double                 expected_max_comp) {
    const int max_union = std::min(n_kv, n_rows * std::max(1, n_top));
    const std::vector<float> sel_mask = materialize_sel_mask(top_k, orig_mask, n_kv, n_rows, n_top);

    const union_sfa_build_result from_topk = union_sfa_build_from_topk_cpu(
        top_k.data(), orig_mask.data(), n_kv, n_rows, n_top, max_union);
    const union_sfa_build_result from_mask = union_sfa_build_from_mask_cpu(
        sel_mask.data(), n_kv, n_rows, max_union);

    // 1. Bit-exact parity between top_k direct union builder and mask-scan union builder.
    CHECK_TRUE(from_topk.entries == from_mask.entries,
        "%s: topk vs mask union entries mismatch (len %zu vs %zu)",
        name, from_topk.entries.size(), from_mask.entries.size());
    CHECK_TRUE(from_topk.sum_row_entries == from_mask.sum_row_entries,
        "%s: sum_row_entries mismatch (%lld vs %lld)",
        name, (long long) from_topk.sum_row_entries, (long long) from_mask.sum_row_entries);

    // 2. Strictly ascending unique block_ids, valid non-zero row masks inside [0..N-1].
    const uint32_t valid_bits = (1u << n_rows) - 1u;
    for (size_t i = 0; i < from_topk.entries.size(); ++i) {
        const uint32_t e   = from_topk.entries[i];
        const uint32_t blk = union_sfa_block_id(e);
        const uint32_t rm  = union_sfa_row_mask(e);
        CHECK_TRUE(rm != 0u && (rm & ~valid_bits) == 0u, "%s: invalid row_mask 0x%x at i=%zu", name, rm, i);
        CHECK_TRUE(blk < (uint32_t) n_kv, "%s: out-of-range blk=%u >= n_kv=%d", name, blk, n_kv);
        if (i > 0) {
            CHECK_TRUE(blk > union_sfa_block_id(from_topk.entries[i - 1]),
                "%s: union list not strictly ascending at i=%zu", name, i);
        }
    }

    const double comp = from_topk.sum_row_entries > 0
        ? (double) from_topk.entries.size() / (double) from_topk.sum_row_entries
        : 0.0;
    CHECK_TRUE(comp >= expected_min_comp - 1e-9 && comp <= expected_max_comp + 1e-9,
        "%s: compression %.4f outside expected [%.4f, %.4f]",
        name, comp, expected_min_comp, expected_max_comp);

    // 3. Random Q, K, V and exact mathematical equivalence check against independent per-row FP64 reference.
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> Q((size_t) n_rows * n_head * D);
    std::vector<float> K((size_t) n_kv * D);
    std::vector<float> V((size_t) n_kv * D);
    for (float & x : Q) x = dist(rng) * q_amp;
    for (float & x : K) x = dist(rng);
    for (float & x : V) x = dist(rng);

    const float scale = 1.0f / std::sqrt((float) D);
    std::vector<float> out_ref((size_t) n_rows * n_head * D, 0.0f);
    union_sfa_attn_indep_cpu(Q.data(), K.data(), V.data(), sel_mask.data(), n_kv, n_rows, n_head, D, scale, out_ref.data());

    float worst_abs_err = 0.0f;
    for (int n_splits : split_list) {
        std::vector<float> out_union((size_t) n_rows * n_head * D, -123.0f);
        union_sfa_attn_union_cpu(
            Q.data(), K.data(), V.data(), from_topk.entries,
            n_rows, n_head, D, scale, n_splits, UNION_SFA_BLOCK_N, out_union.data());

        for (size_t i = 0; i < out_ref.size(); ++i) {
            CHECK_TRUE(std::isfinite(out_union[i]), "%s (splits=%d): non-finite output at idx=%zu", name, n_splits, i);
            const float err = std::fabs(out_union[i] - out_ref[i]);
            if (err > worst_abs_err) {
                worst_abs_err = err;
            }
            CHECK_TRUE(err < 1e-5f,
                "%s (splits=%d): abs_err=%.3e >= 1e-5 at idx=%zu (union=%.7f ref=%.7f)",
                name, n_splits, err, i, out_union[i], out_ref[i]);
        }
    }

    std::printf("PASS: %-34s (N=%d, union=%4zu, sum_rows=%4lld, comp=%.3f, max_err=%.2e)\n",
        name, n_rows, from_topk.entries.size(), (long long) from_topk.sum_row_entries, comp, worst_abs_err);
}

static void test_union_scenarios() {
    const float zero = 0.0f;
    const float ninf = -std::numeric_limits<float>::infinity();
    const std::vector<int> splits_all = { 1, 2, 3, 7, 16, 32, 64 };

    // A. 100% overlapping rows for N = 2, 3, 4 (compression = 1/N exactly)
    for (int N : { 2, 3, 4 }) {
        const int n_kv = 512;
        const int n_top = 97; // non-multiple of BLOCK_N=32
        std::vector<float> orig((size_t) N * n_kv, zero);
        std::vector<int32_t> topk((size_t) N * n_top);
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < n_top; ++j) {
                // Intentionally unsorted order in top_k
                topk[(size_t) r * n_top + j] = (j * 5 + 3) % n_kv;
            }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "100pct_overlap_N%d_tail97", N);
        const double invN = 1.0 / (double) N;
        verify_scenario(label, n_kv, N, 16, 256, n_top, topk, orig, splits_all, 1.0f, 100u + (uint32_t) N, invN, invN);
    }

    // B. 100% disjoint rows for N = 2, 3, 4 (compression = 1.000 exactly; exercises empty tiles per row!)
    for (int N : { 2, 3, 4 }) {
        const int n_kv = 600;
        const int n_top = 65; // 65 = 2*32 + 1
        std::vector<float> orig((size_t) N * n_kv, zero);
        std::vector<int32_t> topk((size_t) N * n_top);
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < n_top; ++j) {
                topk[(size_t) r * n_top + j] = r * 120 + (n_top - 1 - j);
            }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "100pct_disjoint_N%d_tail65", N);
        verify_scenario(label, n_kv, N, 16, 256, n_top, topk, orig, splits_all, 1.0f, 200u + (uint32_t) N, 1.0, 1.0);
    }

    // C. Realistic Nano MTP partial overlap (~88-92% shared + causal tail + unique picks) for N = 2, 3, 4
    for (int N : { 2, 3, 4 }) {
        const int n_kv = 1024;
        const int n_top = 200;
        std::vector<float> orig((size_t) N * n_kv, zero);
        // Causal tail: row r can see [0 .. 900 + r]
        for (int r = 0; r < N; ++r) {
            for (int p = 901 + r; p < n_kv; ++p) {
                orig[(size_t) r * n_kv + p] = ninf;
            }
        }
        std::mt19937 rng(300u + (uint32_t) N);
        std::vector<int32_t> shared(180);
        for (int j = 0; j < 180; ++j) {
            shared[j] = j * 5;
        }
        std::vector<int32_t> topk((size_t) N * n_top);
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < 180; ++j) {
                topk[(size_t) r * n_top + j] = shared[j];
            }
            // 15 unique per-row picks + 5 out-of-causal/invalid picks to verify filtering
            for (int j = 0; j < 15; ++j) {
                topk[(size_t) r * n_top + 180 + j] = 1 + r + j * 11;
            }
            topk[(size_t) r * n_top + 195] = 900 + r;     // causal tip (visible)
            topk[(size_t) r * n_top + 196] = 901 + r;     // causally masked (-inf)
            topk[(size_t) r * n_top + 197] = -1;          // negative index (filtered)
            topk[(size_t) r * n_top + 198] = n_kv + 5;    // OOB index (filtered)
            topk[(size_t) r * n_top + 199] = shared[0];   // duplicate within row (idempotent)
            std::shuffle(topk.begin() + (size_t) r * n_top, topk.begin() + (size_t) (r + 1) * n_top, rng);
        }
        char label[64];
        std::snprintf(label, sizeof(label), "partial_overlap_causal_N%d", N);
        verify_scenario(label, n_kv, N, 16, 256, n_top, topk, orig, splits_all, 1.0f, 400u + (uint32_t) N, 0.25, 0.65);
    }

    // D. Edge tail lengths around BLOCK_N=32: union_len in {0, 1, 2, 31, 32, 33, 63, 64, 65}
    for (int tail : { 0, 1, 2, 31, 32, 33, 63, 64, 65 }) {
        const int N = 4;
        const int n_kv = 256;
        const int n_top = std::max(1, tail);
        std::vector<float> orig((size_t) N * n_kv, tail == 0 ? ninf : zero);
        std::vector<int32_t> topk((size_t) N * n_top, -1);
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < tail; ++j) {
                // Sparse pattern: row 0 gets evens, row 1 gets all, row 2 gets none if tail==33 else odds, row 3 gets last only
                const bool take = (r == 1) ||
                                  (r == 0 && (j % 2 == 0)) ||
                                  (r == 2 && tail != 33 && (j % 2 == 1)) ||
                                  (r == 3 && j == tail - 1);
                topk[(size_t) r * n_top + j] = take ? (j * 3 + 1) : -1;
            }
        }
        char label[64];
        std::snprintf(label, sizeof(label), "edge_tail_len_%d", tail);
        verify_scenario(label, n_kv, N, 8, 256, n_top, topk, orig, splits_all, 1.0f, 500u + (uint32_t) tail, 0.0, 1.0);
    }

    // E. Extreme logit magnitude stress test (q_amp = 15.0 -> logits ~ +/-40, stresses online softmax & Split-K LSE)
    {
        const int N = 4;
        const int n_kv = 512;
        const int n_top = 128;
        std::vector<float> orig((size_t) N * n_kv, zero);
        std::vector<int32_t> topk((size_t) N * n_top);
        for (int r = 0; r < N; ++r) {
            for (int j = 0; j < n_top; ++j) {
                topk[(size_t) r * n_top + j] = (j * 3 + r) % n_kv;
            }
        }
        verify_scenario("extreme_logits_online_softmax_N4", n_kv, N, 16, 256, n_top, topk, orig, splits_all, 15.0f, 999u, 0.25, 1.0);
    }

    // F. High-index block_id sort/dedup edge test near UNION_SFA_MAX_BLOCK_ID (0x0FFFFFFEu)
    {
        std::vector<uint32_t> raw = {
            union_sfa_pack(UNION_SFA_MAX_BLOCK_ID, 1u << 2),
            union_sfa_pack(0u, 1u << 0),
            union_sfa_pack(UNION_SFA_MAX_BLOCK_ID, 1u << 0),
            union_sfa_pack(UNION_SFA_MAX_BLOCK_ID - 1u, 1u << 3),
            union_sfa_pack(0u, 1u << 1),
            UNION_SFA_SENTINEL,
            union_sfa_pack(UNION_SFA_MAX_BLOCK_ID, 1u << 3),
        };
        std::sort(raw.begin(), raw.end());
        std::vector<uint32_t> merged;
        size_t i = 0;
        while (i < raw.size() && raw[i] != UNION_SFA_SENTINEL) {
            const uint32_t blk = union_sfa_block_id(raw[i]);
            uint32_t rm = union_sfa_row_mask(raw[i]);
            size_t j = i + 1;
            while (j < raw.size() && raw[j] != UNION_SFA_SENTINEL && union_sfa_block_id(raw[j]) == blk) {
                rm |= union_sfa_row_mask(raw[j]);
                ++j;
            }
            merged.push_back(union_sfa_pack(blk, rm));
            i = j;
        }
        CHECK_TRUE(merged.size() == 3, "high-id merge expected 3 unique entries, got %zu", merged.size());
        CHECK_TRUE(merged[0] == union_sfa_pack(0u, 0x3u), "high-id entry 0 mismatch");
        CHECK_TRUE(merged[1] == union_sfa_pack(UNION_SFA_MAX_BLOCK_ID - 1u, 0x8u), "high-id entry 1 mismatch");
        CHECK_TRUE(merged[2] == union_sfa_pack(UNION_SFA_MAX_BLOCK_ID, 0xDu), "high-id entry 2 mismatch");
        std::printf("PASS: high_block_id_max_28bit_merge\n");
    }

    // G. Dense-row overflow regression test (MAJOR-2): mask-scan capacity = n_kv preserves all visible cells
    // including the diagonal when a row holds > n_kv_max finite cells (e.g. mixed dense + sparse verify rows).
    {
        const int N = 3;
        const int n_kv = 300;
        const int n_head = 16;
        const int D = 256;
        std::vector<float> sel_mask((size_t) N * n_kv, ninf);
        // Row 0 is dense over [0..297], Row 1 is sparse (40 picks + diagonal 298), Row 2 is dense over [0..299].
        for (int p = 0; p <= 297; ++p) sel_mask[0 * n_kv + p] = zero;
        for (int p = 0; p < 40; ++p)   sel_mask[1 * n_kv + p * 7] = zero;
        sel_mask[1 * n_kv + 298] = zero;
        for (int p = 0; p <= 299; ++p) sel_mask[2 * n_kv + p] = zero;

        const union_sfa_build_result u = union_sfa_build_from_mask_cpu(sel_mask.data(), n_kv, N, n_kv);
        CHECK_TRUE((int) u.entries.size() == n_kv, "dense-row mask-scan must retain all %d cells, got %zu", n_kv, u.entries.size());
        CHECK_TRUE(union_sfa_block_id(u.entries.back()) == 299u && union_sfa_row_mask(u.entries.back()) == 0x4u,
            "trailing diagonal cell 299 must be retained with row-2 mask");

        std::mt19937 rng(777u);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> Q((size_t) N * n_head * D), K((size_t) n_kv * D), V((size_t) n_kv * D);
        for (float & x : Q) x = dist(rng);
        for (float & x : K) x = dist(rng);
        for (float & x : V) x = dist(rng);
        const float scale = 1.0f / std::sqrt((float) D);
        std::vector<float> out_ref((size_t) N * n_head * D, 0.0f);
        std::vector<float> out_u((size_t) N * n_head * D, 0.0f);
        union_sfa_attn_indep_cpu(Q.data(), K.data(), V.data(), sel_mask.data(), n_kv, N, n_head, D, scale, out_ref.data());
        union_sfa_attn_union_cpu(Q.data(), K.data(), V.data(), u.entries, N, n_head, D, scale, 16, UNION_SFA_BLOCK_N, out_u.data());
        float max_err = 0.0f;
        for (size_t i = 0; i < out_ref.size(); ++i) {
            max_err = std::max(max_err, std::fabs(out_u[i] - out_ref[i]));
        }
        CHECK_TRUE(max_err < 1e-5f, "dense-row mask-scan max_err=%.3e >= 1e-5", max_err);
        std::printf("PASS: dense_row_mask_scan_no_overflow  (N=%d, union=%4zu, sum_rows=%4lld, max_err=%.2e)\n",
            N, u.entries.size(), (long long) u.sum_row_entries, max_err);
    }
}

// Mirror of llm_graph_ubatch_union_sfa_contig_seqs to unit-test every accept/reject condition.
struct mock_ubatch {
    bool                 equal_seqs = true;
    bool                 ragged     = false;
    uint32_t             n_pos      = 1;
    uint32_t             n_seqs     = 1;
    uint32_t             n_seq_tok  = 2;
    std::vector<int32_t> pos;
    std::vector<int32_t> n_seq_id;
    std::vector<int32_t> seq_id_flat;
};

static bool check_mock_contig_seqs(const mock_ubatch & ub) {
    const uint32_t n_tokens = (uint32_t) ub.pos.size();
    if (!ub.equal_seqs || ub.ragged || ub.n_pos != 1 ||
            ub.n_seq_tok < 2 || ub.n_seq_tok > 4 || ub.n_seqs < 1 ||
            n_tokens != ub.n_seqs * ub.n_seq_tok ||
            ub.n_seq_id.size() != n_tokens || ub.seq_id_flat.size() != n_tokens) {
        return false;
    }
    for (uint32_t s = 0; s < ub.n_seqs; ++s) {
        const uint32_t base = s * ub.n_seq_tok;
        if (ub.n_seq_id[base] != 1) {
            return false;
        }
        const int32_t seq0 = ub.seq_id_flat[base];
        const int64_t pos0 = (int64_t) ub.pos[base];
        for (uint32_t r = 1; r < ub.n_seq_tok; ++r) {
            const uint32_t tok = base + r;
            if (ub.n_seq_id[tok] != 1 || ub.seq_id_flat[tok] != seq0 || (int64_t) ub.pos[tok] != pos0 + (int64_t) r) {
                return false;
            }
        }
    }
    return true;
}

static void test_contig_seq_predicate() {
    // Valid single-stream N=3 contiguous
    {
        mock_ubatch ub{ true, false, 1, 1, 3, { 100000, 100001, 100002 }, { 1, 1, 1 }, { 7, 7, 7 } };
        CHECK_TRUE(check_mock_contig_seqs(ub), "valid 1-stream N=3 must pass");
    }
    // Valid multi-stream (2 streams x N=4 contiguous, different base positions)
    {
        mock_ubatch ub{
            true, false, 1, 2, 4,
            { 500, 501, 502, 503, 99990, 99991, 99992, 99993 },
            { 1, 1, 1, 1, 1, 1, 1, 1 },
            { 0, 0, 0, 0, 3, 3, 3, 3 }
        };
        CHECK_TRUE(check_mock_contig_seqs(ub), "valid 2-stream N=4 must pass");
    }
    // Reject mixed seq_ids inside one stream (unified KV multi-user)
    {
        mock_ubatch ub{ true, false, 1, 1, 4, { 10, 11, 12, 13 }, { 1, 1, 1, 1 }, { 0, 0, 1, 1 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub), "mixed seq-ids inside stream must be rejected");
    }
    // Reject non-contiguous positions (gap or tree branch duplicate pos)
    {
        mock_ubatch ub_gap{ true, false, 1, 1, 3, { 100, 102, 103 }, { 1, 1, 1 }, { 0, 0, 0 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub_gap), "position gap must be rejected");
        mock_ubatch ub_tree{ true, false, 1, 1, 3, { 100, 101, 101 }, { 1, 1, 1 }, { 0, 0, 0 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub_tree), "tree sibling duplicate pos must be rejected");
    }
    // Reject N=1, N=5, multi-seq token, M-RoPE (n_pos > 1), ragged, !equal_seqs
    {
        mock_ubatch ub_n1{ true, false, 1, 1, 1, { 10 }, { 1 }, { 0 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub_n1), "N=1 must be rejected");
        mock_ubatch ub_n5{ true, false, 1, 1, 5, { 10, 11, 12, 13, 14 }, { 1, 1, 1, 1, 1 }, { 0, 0, 0, 0, 0 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub_n5), "N=5 must be rejected");
        mock_ubatch ub_mseq{ true, false, 1, 1, 2, { 10, 11 }, { 2, 2 }, { 0, 0 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub_mseq), "n_seq_id != 1 must be rejected");
        mock_ubatch ub_mrope{ true, false, 3, 1, 2, { 10, 11 }, { 1, 1 }, { 0, 0 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub_mrope), "n_pos != 1 must be rejected");
        mock_ubatch ub_rag{ true, true, 1, 1, 2, { 10, 11 }, { 1, 1 }, { 0, 0 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub_rag), "ragged must be rejected");
        mock_ubatch ub_neq{ false, false, 1, 1, 2, { 10, 11 }, { 1, 1 }, { 0, 0 } };
        CHECK_TRUE(!check_mock_contig_seqs(ub_neq), "!equal_seqs must be rejected");
    }
    std::printf("PASS: test_contig_seq_predicate\n");
}

} // namespace

int main() {
    test_flag_and_packing();
    test_union_scenarios();
    test_contig_seq_predicate();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL UNION-SFA CPU REFERENCE TESTS PASSED (0 failures)\n");
    return 0;
}
