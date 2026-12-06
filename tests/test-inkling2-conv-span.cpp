/*
 * Unit and graph-equivalence tests for LLAMA_INKLING2_CONV_SPAN=1 (single-plane wide conv-state span).
 *
 * 1. Exhaustive CPU reference tests of the span column-offset (rs_off) and rollback state machine:
 *    - Every n_rs_seq in 1..8 (K = 2..9), every ubatch width n in 1..20 (n == 1, n < K, n == K, n > K)
 *    - Every single rollback count r in 0..Kw-1 verified bit-exact against ground-truth rolling history
 *    - Refusal of out-of-range rollback r == Kw
 *    - Composed rollbacks (r1 then r2) for every valid pair and refusal past Kw - 1
 *    - Multi-sequence (4 sequences) with independent rollbacks, bystander swaps, seq_cp branch divergence,
 *      and checkpoint ('CSPN') save/restore followed by further rollback
 *
 * 2. Real GGML graph-equivalence tests (CPU by default, GPU with --cuda):
 *    - Legacy K-plane layout (Kw overlapping CPY windows + plane-index gather) vs
 *      1-plane wide span layout (1 contiguous span CPY + rs_col_off offset gather via ggml_get_rows)
 *    - Verifies exact VRAM footprint reduction (span_w / (K * n_cols))
 *    - Covers two channel slices (K and V sharing one state tensor), widths n_t = 1, 2, 3, 5, 8, 9, 16, 32,
 *      n_seqs = 1 and n_seqs = 4, mixed per-sequence rollbacks, rs_z zeroing, bystander extra-cell moves,
 *      and multi-round verify/rollback/accept sequences
 *    - Verifies ggml_backend_sched graph reuse across changing host-input rs_col_off values (0..7)
 *      with ggml_dup + zero-stride broadcast view (including CUDA graph warmup/replay under --cuda)
 */

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

struct ggml_backend_ptr {
    ggml_backend_t ptr = nullptr;
    ~ggml_backend_ptr() {
        if (ptr) {
            ggml_backend_free(ptr);
        }
    }
    ggml_backend_t get() const { return ptr; }
};

struct ggml_backend_buffer_ptr {
    ggml_backend_buffer_t ptr = nullptr;
    ~ggml_backend_buffer_ptr() {
        if (ptr) {
            ggml_backend_buffer_free(ptr);
        }
    }
    ggml_backend_buffer_t get() const { return ptr; }
};

struct ggml_backend_sched_ptr {
    ggml_backend_sched_t ptr = nullptr;
    ~ggml_backend_sched_ptr() {
        if (ptr) {
            ggml_backend_sched_free(ptr);
        }
    }
    ggml_backend_sched_t get() const { return ptr; }
};

struct ggml_gallocr_ptr {
    ggml_gallocr_t ptr = nullptr;
    ~ggml_gallocr_ptr() {
        if (ptr) {
            ggml_gallocr_free(ptr);
        }
    }
    ggml_gallocr_t get() const { return ptr; }
};

static uint64_t g_rng = 0x243f6a8885a308d3ULL;

static float rnd(float lo, float hi) {
    g_rng = g_rng * 6364136223846793005ULL + 1442695040888963407ULL;
    const float u = (float) ((g_rng >> 33) & 0xffffffu) / (float) 0x1000000u;
    return lo + u * (hi - lo);
}

static bool vec_bit_equal(const std::vector<float> & a, const std::vector<float> & b, float & max_diff, size_t & first_idx) {
    max_diff  = 0.0f;
    first_idx = 0;
    if (a.size() != b.size()) {
        max_diff = INFINITY;
        return false;
    }
    bool exact = true;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], sizeof(ua));
        std::memcpy(&ub, &b[i], sizeof(ub));
        if (ua != ub) {
            const float d = std::fabs(a[i] - b[i]);
            if (exact) {
                first_idx = i;
                exact = false;
            }
            if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
                max_diff = INFINITY;
            } else {
                max_diff = std::max(max_diff, d);
            }
        }
    }
    return exact;
}

// Mirrors llama_memory_recurrent::conv_span_offset_after_ubatch
static uint32_t conv_span_offset_after_ubatch(uint32_t n_seq_tokens, uint32_t n_rs_seq) {
    if (n_seq_tokens == 0) {
        return 0;
    }
    return std::min<uint32_t>(n_seq_tokens, n_rs_seq + 1) - 1;
}

// CPU reference model of the conv-span cell state + per-seq rs_off / rs_valid bookkeeping
struct span_ref_cache {
    uint32_t n_cols    = 3;
    uint32_t n_rs_seq  = 0;
    uint32_t span_w    = 0;
    uint32_t n_ch      = 1;
    uint32_t mem_size  = 0;
    uint32_t n_seq_max = 0;

    std::vector<float>    buf;      // [mem_size][n_ch][span_w]
    std::vector<int32_t>  tail;     // per seq -> cell index (-1 if empty)
    std::vector<uint32_t> rs_off;   // per seq -> column offset in [0, n_rs_seq]
    std::vector<uint32_t> rs_valid; // per seq -> valid rollback count in [0, rs_off]

    void init(uint32_t cols, uint32_t rs_seq, uint32_t ch, uint32_t cells, uint32_t seqs) {
        n_cols    = cols;
        n_rs_seq  = rs_seq;
        span_w    = cols + rs_seq;
        n_ch      = ch;
        mem_size  = cells;
        n_seq_max = seqs;
        buf.assign((size_t) cells * ch * span_w, 0.0f);
        tail.assign(seqs, -1);
        rs_off.assign(seqs, 0);
        rs_valid.assign(seqs, 0);
    }

    // Gather [n_cols] per channel for seq at its current rs_off
    std::vector<float> gather_seq(uint32_t seq) const {
        std::vector<float> out((size_t) n_ch * n_cols, 0.0f);
        if (tail[seq] < 0) {
            return out;
        }
        const uint32_t cell = (uint32_t) tail[seq];
        const uint32_t off  = rs_off[seq];
        for (uint32_t c = 0; c < n_ch; ++c) {
            const float * src = &buf[((size_t) cell * n_ch + c) * span_w + off];
            std::memcpy(&out[(size_t) c * n_cols], src, n_cols * sizeof(float));
        }
        return out;
    }

    // Run one ubatch of `n` tokens for `seq`, writing into `dst_cell`
    // inputs layout: [n_ch][n]
    void step_seq(uint32_t seq, uint32_t dst_cell, uint32_t n, const std::vector<float> & inputs) {
        const std::vector<float> past = gather_seq(seq);
        const uint32_t K         = n_rs_seq + 1;
        const uint32_t Kw        = std::min(n, K);
        const uint32_t span_cols = n_cols + Kw - 1;
        const uint32_t start     = n - (Kw - 1);

        for (uint32_t c = 0; c < n_ch; ++c) {
            std::vector<float> conv_x(n_cols + n);
            for (uint32_t j = 0; j < n_cols; ++j) {
                conv_x[j] = past[(size_t) c * n_cols + j];
            }
            for (uint32_t t = 0; t < n; ++t) {
                conv_x[n_cols + t] = inputs[(size_t) c * n + t];
            }
            float * dst = &buf[((size_t) dst_cell * n_ch + c) * span_w];
            for (uint32_t j = 0; j < span_cols; ++j) {
                dst[j] = conv_x[start + j];
            }
        }

        tail[seq]     = (int32_t) dst_cell;
        rs_off[seq]   = conv_span_offset_after_ubatch(n, n_rs_seq);
        rs_valid[seq] = std::min(n, K) - 1;
    }

    // Relocate a bystander cell without altering its rs_off or rs_valid
    void move_bystander_cell(uint32_t src_cell, uint32_t dst_cell) {
        const size_t row_floats = (size_t) n_ch * span_w;
        std::vector<float> tmp(row_floats);
        std::memcpy(tmp.data(), &buf[(size_t) src_cell * row_floats], row_floats * sizeof(float));
        std::memcpy(&buf[(size_t) dst_cell * row_floats], tmp.data(), row_floats * sizeof(float));
        for (uint32_t s = 0; s < n_seq_max; ++s) {
            if (tail[s] == (int32_t) src_cell) {
                tail[s] = (int32_t) dst_cell;
            }
        }
    }

    bool rollback_seq(uint32_t seq, uint32_t r) {
        if (r == 0 || r > n_rs_seq || r > rs_valid[seq]) {
            return false;
        }
        if (rs_off[seq] < r) {
            return false;
        }
        rs_off[seq]   -= r;
        rs_valid[seq] -= r;
        return true;
    }

    void copy_seq(uint32_t src, uint32_t dst) {
        tail[dst]     = tail[src];
        rs_off[dst]   = rs_off[src];
        rs_valid[dst] = rs_valid[src];
    }

    struct checkpoint {
        uint32_t marker    = 0x4353504Eu; // 'CSPN'
        uint32_t span_cols = 0;
        uint32_t off       = 0;
        uint32_t valid     = 0;
        std::vector<float> row;
    };

    checkpoint save_seq(uint32_t seq) const {
        checkpoint ck;
        ck.span_cols = span_w;
        ck.off       = rs_off[seq];
        ck.valid     = rs_valid[seq];
        const size_t row_floats = (size_t) n_ch * span_w;
        ck.row.resize(row_floats);
        std::memcpy(ck.row.data(), &buf[(size_t) tail[seq] * row_floats], row_floats * sizeof(float));
        return ck;
    }

    bool restore_seq(uint32_t seq, uint32_t dst_cell, const checkpoint & ck) {
        if (ck.marker != 0x4353504Eu || ck.span_cols != span_w) {
            return false;
        }
        if (ck.off > n_rs_seq || ck.valid > ck.off) {
            return false;
        }
        const size_t row_floats = (size_t) n_ch * span_w;
        std::memcpy(&buf[(size_t) dst_cell * row_floats], ck.row.data(), row_floats * sizeof(float));
        tail[seq]     = (int32_t) dst_cell;
        rs_off[seq]   = ck.off;
        rs_valid[seq] = ck.valid;
        return true;
    }
};

// Explicit ground-truth rolling conv state after feeding `tokens[0..count-1]` starting from `init_state`
static std::vector<float> ground_truth_state(
        const std::vector<float> & init_state,
        const std::vector<float> & inputs,
        uint32_t n_ch, uint32_t n_cols, uint32_t total_n, uint32_t keep_count) {
    std::vector<float> st = init_state;
    for (uint32_t t = 0; t < keep_count; ++t) {
        for (uint32_t c = 0; c < n_ch; ++c) {
            float * row = &st[(size_t) c * n_cols];
            for (uint32_t j = 0; j + 1 < n_cols; ++j) {
                row[j] = row[j + 1];
            }
            row[n_cols - 1] = inputs[(size_t) c * total_n + t];
        }
    }
    return st;
}

static bool test_offset_math_exhaustive() {
    const uint32_t n_cols = 3;
    const uint32_t n_ch   = 4;
    uint64_t checks = 0;

    for (uint32_t n_rs_seq = 1; n_rs_seq <= 8; ++n_rs_seq) {
        const uint32_t K = n_rs_seq + 1;
        for (uint32_t n = 1; n <= 20; ++n) {
            const uint32_t Kw = std::min(n, K);

            // Seed with a non-zero initial state by running a 5-token warmup first
            std::vector<float> warm(n_ch * 5);
            for (float & v : warm) v = rnd(-2.0f, 2.0f);
            std::vector<float> step_in(n_ch * n);
            for (float & v : step_in) v = rnd(-2.0f, 2.0f);

            const std::vector<float> zero_state(n_ch * n_cols, 0.0f);
            const std::vector<float> pre_state = ground_truth_state(zero_state, warm, n_ch, n_cols, 5, 5);

            // Check EVERY single rollback r in 0..Kw-1
            for (uint32_t r = 0; r < Kw; ++r) {
                span_ref_cache cache;
                cache.init(n_cols, n_rs_seq, n_ch, 4, 2);
                cache.step_seq(0, 0, 5, warm);
                cache.step_seq(0, 0, n, step_in);

                if (cache.rs_off[0] != Kw - 1 || cache.rs_valid[0] != Kw - 1) {
                    fprintf(stderr, "FAIL[offset_math]: n_rs_seq=%u n=%u expected off/valid=%u, got %u/%u\n",
                            n_rs_seq, n, Kw - 1, cache.rs_off[0], cache.rs_valid[0]);
                    return false;
                }
                if (r > 0 && !cache.rollback_seq(0, r)) {
                    fprintf(stderr, "FAIL[offset_math]: rollback r=%u unexpectedly refused (n_rs_seq=%u n=%u Kw=%u)\n",
                            r, n_rs_seq, n, Kw);
                    return false;
                }
                if (cache.rs_off[0] != Kw - 1 - r || cache.rs_valid[0] != Kw - 1 - r) {
                    fprintf(stderr, "FAIL[offset_math]: post-rollback off/valid mismatch (r=%u)\n", r);
                    return false;
                }
                const std::vector<float> got = cache.gather_seq(0);
                const std::vector<float> exp = ground_truth_state(pre_state, step_in, n_ch, n_cols, n, n - r);
                float max_d = 0.0f;
                size_t idx = 0;
                if (!vec_bit_equal(got, exp, max_d, idx)) {
                    fprintf(stderr, "FAIL[offset_math]: state mismatch n_rs_seq=%u n=%u r=%u max_diff=%.3e at %zu\n",
                            n_rs_seq, n, r, max_d, idx);
                    return false;
                }
                // Check boundary refusal at Kw - r (one past remaining valid)
                if (cache.rollback_seq(0, Kw - r)) {
                    fprintf(stderr, "FAIL[offset_math]: out-of-range rollback %u accepted after r=%u (Kw=%u)\n",
                            Kw - r, r, Kw);
                    return false;
                }
                checks++;
            }

            // Check EVERY composed rollback pair (r1, r2) with r1 >= 1, r2 >= 1, r1 + r2 <= Kw - 1
            for (uint32_t r1 = 1; r1 < Kw; ++r1) {
                for (uint32_t r2 = 1; r1 + r2 < Kw; ++r2) {
                    span_ref_cache cache;
                    cache.init(n_cols, n_rs_seq, n_ch, 4, 2);
                    cache.step_seq(0, 0, 5, warm);
                    cache.step_seq(0, 0, n, step_in);
                    if (!cache.rollback_seq(0, r1) || !cache.rollback_seq(0, r2)) {
                        fprintf(stderr, "FAIL[composed]: r1=%u r2=%u refused (Kw=%u)\n", r1, r2, Kw);
                        return false;
                    }
                    const std::vector<float> got = cache.gather_seq(0);
                    const std::vector<float> exp = ground_truth_state(pre_state, step_in, n_ch, n_cols, n, n - (r1 + r2));
                    float max_d = 0.0f;
                    size_t idx = 0;
                    if (!vec_bit_equal(got, exp, max_d, idx)) {
                        fprintf(stderr, "FAIL[composed]: mismatch r1=%u r2=%u n=%u n_rs_seq=%u\n", r1, r2, n, n_rs_seq);
                        return false;
                    }
                    if (cache.rollback_seq(0, Kw - (r1 + r2))) {
                        fprintf(stderr, "FAIL[composed]: over-rollback accepted after r1=%u r2=%u\n", r1, r2);
                        return false;
                    }
                    checks++;
                }
            }
        }
    }

    // Multi-sequence + bystander relocation + seq_cp divergence + checkpoint save/restore
    {
        const uint32_t n_rs_seq = 8;
        span_ref_cache cache;
        cache.init(n_cols, n_rs_seq, n_ch, 6, 4);

        std::vector<float> prompt(n_ch * 10);
        for (float & v : prompt) v = rnd(-1.0f, 1.0f);
        const std::vector<float> zero_state(n_ch * n_cols, 0.0f);

        // Seq 0 runs 10-token prompt, then seq_cp(0 -> 1, 2, 3)
        cache.step_seq(0, 0, 10, prompt);
        cache.copy_seq(0, 1);
        cache.copy_seq(0, 2);
        cache.copy_seq(0, 3);
        const std::vector<float> base = ground_truth_state(zero_state, prompt, n_ch, n_cols, 10, 10);

        // Diverge each sequence into its own cell with 8-token verify ubatch
        std::vector<std::vector<float>> v_in(4);
        for (uint32_t s = 0; s < 4; ++s) {
            v_in[s].resize(n_ch * 8);
            for (float & v : v_in[s]) v = rnd(-2.0f, 2.0f);
        }
        // seqs 1..3 share seq 0's cell 0 (copy_seq): step them first, so each reads the shared base state before
        // seq 0 writes its own step into cell 0
        for (uint32_t s = 4; s-- > 0;) {
            cache.step_seq(s, s, 8, v_in[s]);
        }

        // Apply distinct rollbacks: seq0=0, seq1=2, seq2=5, seq3=7
        const uint32_t rb[4] = { 0, 2, 5, 7 };
        for (uint32_t s = 0; s < 4; ++s) {
            if (rb[s] > 0 && !cache.rollback_seq(s, rb[s])) {
                fprintf(stderr, "FAIL[multi]: rollback %u failed for seq %u\n", rb[s], s);
                return false;
            }
        }

        // Relocate bystanders seq 2 and seq 3 into cells 4 and 5
        cache.move_bystander_cell(2, 4);
        cache.move_bystander_cell(3, 5);

        // Save seq 2 after rollback 5 (still has rs_valid == 2), restore into a fresh cache cell,
        // then roll back 2 MORE tokens (total rollback 7 = Kw - 1) and verify bit-exactness!
        const auto ck2 = cache.save_seq(2);
        span_ref_cache restored;
        restored.init(n_cols, n_rs_seq, n_ch, 6, 4);
        if (!restored.restore_seq(2, 3, ck2)) {
            fprintf(stderr, "FAIL[ckpt]: restore_seq failed\n");
            return false;
        }
        if (!restored.rollback_seq(2, 2)) {
            fprintf(stderr, "FAIL[ckpt]: post-restore rollback 2 failed (valid=%u)\n", restored.rs_valid[2]);
            return false;
        }
        {
            const std::vector<float> got = restored.gather_seq(2);
            const std::vector<float> exp = ground_truth_state(base, v_in[2], n_ch, n_cols, 8, 8 - 7);
            float max_d = 0.0f;
            size_t idx = 0;
            if (!vec_bit_equal(got, exp, max_d, idx)) {
                fprintf(stderr, "FAIL[ckpt]: post-restore rollback state mismatch\n");
                return false;
            }
            checks++;
        }

        // Verify all 4 sequences in original cache after bystander relocation
        for (uint32_t s = 0; s < 4; ++s) {
            const std::vector<float> got = cache.gather_seq(s);
            const std::vector<float> exp = ground_truth_state(base, v_in[s], n_ch, n_cols, 8, 8 - rb[s]);
            float max_d = 0.0f;
            size_t idx = 0;
            if (!vec_bit_equal(got, exp, max_d, idx)) {
                fprintf(stderr, "FAIL[multi]: seq %u mismatch after bystander move\n", s);
                return false;
            }
            checks++;
        }
    }

    printf("PASS: test_offset_math_exhaustive (%llu checks)\n", (unsigned long long) checks);
    return true;
}

// Helper: execute one Inkling-style dual-slice (K and V) conv step using either legacy K-plane layout
// or single-plane conv_span layout on `backend`. Updates the persistent state tensor in place and
// returns { history, out_k, out_v }.
struct conv_step_result {
    std::vector<float> history; // [n_cols, C, n_seqs]
    std::vector<float> out_k;   // [C_k, n_tokens]
    std::vector<float> out_v;   // [C_v, n_tokens]
};

static bool run_conv_step(
        ggml_backend_t backend,
        bool is_span,
        ggml_tensor * state,
        const ggml_tensor * w_k,
        const ggml_tensor * w_v,
        int64_t C_k,
        int64_t C_v,
        int64_t n_cols,
        int64_t n_rs_seq,
        int64_t mem_size,
        int64_t head,
        int64_t rs_z,
        int64_t n_seqs,
        int64_t n_rs,
        int64_t n_t,
        const std::vector<int32_t> & s_copy_vals,
        const std::vector<int32_t> & col_off_vals,
        const std::vector<float>   & cur_k_vals,
        const std::vector<float>   & cur_v_vals,
        conv_step_result & res) {
    const int64_t C        = C_k + C_v;
    const int64_t K        = n_rs_seq + 1;
    const int64_t Kw       = std::min(n_t, K);
    const int64_t span_w   = n_cols + n_rs_seq;
    const int64_t n_tokens = n_t * n_seqs;
    const float   scale    = 1.0f / std::sqrt(5.0f);

    ggml_init_params ip = { /*.mem_size=*/ 8 * 1024 * 1024, /*.mem_buffer=*/ nullptr, /*.no_alloc=*/ true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) {
        return false;
    }

    ggml_tensor * t_s_copy  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rs);
    ggml_tensor * t_col_off = is_span ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_seqs) : nullptr;
    ggml_tensor * t_cur_k   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C_k, n_tokens);
    ggml_tensor * t_cur_v   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C_v, n_tokens);
    ggml_set_input(t_s_copy);
    if (t_col_off) {
        ggml_set_input(t_col_off);
    }
    ggml_set_input(t_cur_k);
    ggml_set_input(t_cur_v);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, 2048, false);

    // 1. Gather conv history (mirrors build_rs vs build_rs_conv_span)
    const int64_t state_size = is_span ? C * span_w : C * n_cols;
    ggml_tensor * states = ggml_reshape_2d(ctx, state, state_size, state->ne[1]);
    ggml_tensor * state_zero = ggml_view_1d(ctx, states, state_size * (rs_z >= 0), rs_z * states->nb[1] * (rs_z >= 0));
    ggml_build_forward_expand(gf, ggml_scale_inplace(ctx, state_zero, 0.0f));

    ggml_tensor * states_all = ggml_get_rows(ctx, states, t_s_copy);
    ggml_tensor * gathered   = ggml_view_2d(ctx, states_all, state_size, n_seqs, states_all->nb[1], 0);
    ggml_build_forward_expand(gf, gathered);

    // Copy bystander extra rows [n_seqs .. n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx, states_all, state_size, n_rs - n_seqs, states_all->nb[1], n_seqs * states_all->nb[1]);
    ggml_build_forward_expand(gf, ggml_cpy(ctx, states_extra,
            ggml_view_2d(ctx, state, state_size, n_rs - n_seqs, state->nb[1], (head + n_seqs) * state->nb[1])));

    ggml_tensor * history = nullptr;
    if (is_span) {
        ggml_tensor * col_off_dev  = ggml_dup(ctx, t_col_off);
        ggml_tensor * col_off_view = ggml_view_3d(ctx, col_off_dev, 1, C, n_seqs, 0, col_off_dev->nb[0], 0);
        const size_t elem_size     = ggml_element_size(gathered);
        ggml_tensor * win_view     = ggml_view_4d(ctx, gathered,
                n_cols, K, C, n_seqs,
                elem_size, (size_t) span_w * elem_size, gathered->nb[1], 0);
        history = ggml_get_rows(ctx, win_view, col_off_view);
        ggml_build_forward_expand(gf, history);
        history = ggml_reshape_3d(ctx, history, n_cols, C, n_seqs);
    } else {
        history = ggml_reshape_3d(ctx, gathered, n_cols, C, n_seqs);
    }
    ggml_tensor * hist_out = ggml_cont(ctx, history);
    ggml_set_output(hist_out);
    ggml_build_forward_expand(gf, hist_out);

    // 2. Two conv slices (K at channel_offset 0, V at channel_offset C_k)
    auto emit_conv = [&](ggml_tensor * cur, const ggml_tensor * w, int64_t ch, int64_t ch_off) -> ggml_tensor * {
        ggml_tensor * past = ggml_view_3d(ctx, history, n_cols, ch, n_seqs, history->nb[1], history->nb[2], ch_off * history->nb[1]);
        ggml_tensor * x    = ggml_transpose(ctx, ggml_reshape_3d(ctx, cur, ch, n_t, n_seqs));
        x = ggml_concat(ctx, past, x, 0);

        const size_t row_size  = state->nb[1];
        const size_t elem_size = ggml_element_size(state);
        if (is_span) {
            const int64_t span_cols = n_cols + Kw - 1;
            const size_t  cell_offs = (size_t) head * row_size + (size_t) ch_off * (size_t) span_w * elem_size;
            ggml_tensor * span_src  = ggml_view_3d(ctx, x, span_cols, ch, n_seqs,
                    x->nb[1], x->nb[2], ggml_row_size(x->type, n_t - (Kw - 1)));
            ggml_tensor * span_dst  = ggml_view_3d(ctx, state, span_cols, ch, n_seqs,
                    (size_t) span_w * elem_size, row_size, cell_offs);
            ggml_build_forward_expand(gf, ggml_cpy(ctx, span_src, span_dst));
        } else {
            const size_t cell_offs = (size_t) head * row_size + (size_t) ch_off * (size_t) n_cols * elem_size;
            for (int64_t ww = 0; ww < Kw; ++ww) {
                ggml_tensor * win = ggml_view_3d(ctx, x, n_cols, ch, n_seqs,
                        x->nb[1], x->nb[2], ggml_row_size(x->type, n_t - (Kw - 1) + ww));
                ggml_tensor * cell = ggml_view_2d(ctx, state, n_cols * ch, n_seqs,
                        row_size, cell_offs + (size_t) (Kw - 1 - ww) * (size_t) mem_size * row_size);
                ggml_build_forward_expand(gf, ggml_cpy(ctx, win, cell));
            }
        }

        ggml_tensor * out = ggml_ssm_conv(ctx, x, const_cast<ggml_tensor *>(w));
        out = ggml_reshape_2d(ctx, out, ch, n_tokens);
        out = ggml_scale(ctx, ggml_add(ctx, cur, out), scale);
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);
        return out;
    };

    ggml_tensor * out_k = emit_conv(t_cur_k, w_k, C_k, 0);
    ggml_tensor * out_v = emit_conv(t_cur_v, w_v, C_v, C_k);

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_gallocr_ptr galloc;
    galloc.ptr = ggml_gallocr_new(buft);
    if (!galloc.get() || !ggml_gallocr_alloc_graph(galloc.get(), gf)) {
        fprintf(stderr, "FAIL: graph tensor allocation failed\n");
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(t_s_copy, s_copy_vals.data(), 0, s_copy_vals.size() * sizeof(int32_t));
    if (is_span) {
        ggml_backend_tensor_set(t_col_off, col_off_vals.data(), 0, col_off_vals.size() * sizeof(int32_t));
    }
    ggml_backend_tensor_set(t_cur_k, cur_k_vals.data(), 0, cur_k_vals.size() * sizeof(float));
    ggml_backend_tensor_set(t_cur_v, cur_v_vals.data(), 0, cur_v_vals.size() * sizeof(float));

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: graph_compute failed (is_span=%d n_t=%lld n_seqs=%lld)\n",
                (int) is_span, (long long) n_t, (long long) n_seqs);
        ggml_free(ctx);
        return false;
    }

    res.history.resize((size_t) ggml_nelements(hist_out));
    res.out_k.resize((size_t) ggml_nelements(out_k));
    res.out_v.resize((size_t) ggml_nelements(out_v));
    ggml_backend_tensor_get(hist_out, res.history.data(), 0, ggml_nbytes(hist_out));
    ggml_backend_tensor_get(out_k,    res.out_k.data(),   0, ggml_nbytes(out_k));
    ggml_backend_tensor_get(out_v,    res.out_v.data(),   0, ggml_nbytes(out_v));

    ggml_free(ctx);
    return true;
}

static bool check_step_equal(const char * tag, const conv_step_result & a, const conv_step_result & b) {
    float md = 0.0f;
    size_t idx = 0;
    if (!vec_bit_equal(a.history, b.history, md, idx)) {
        fprintf(stderr, "FAIL[%s]: history mismatch max_diff=%.3e at %zu\n", tag, md, idx);
        return false;
    }
    if (!vec_bit_equal(a.out_k, b.out_k, md, idx)) {
        fprintf(stderr, "FAIL[%s]: out_k mismatch max_diff=%.3e at %zu\n", tag, md, idx);
        return false;
    }
    if (!vec_bit_equal(a.out_v, b.out_v, md, idx)) {
        fprintf(stderr, "FAIL[%s]: out_v mismatch max_diff=%.3e at %zu\n", tag, md, idx);
        return false;
    }
    return true;
}

static bool test_ggml_conv_span_vs_legacy(ggml_backend_t backend) {
    const int64_t C_k      = 128;
    const int64_t C_v      = 128;
    const int64_t C        = C_k + C_v;
    const int64_t d_conv   = 4;
    const int64_t n_cols   = d_conv - 1;
    const int64_t n_rs_seq = 8;
    const int64_t K        = n_rs_seq + 1;
    const int64_t span_w   = n_cols + n_rs_seq;
    const int64_t mem_size = 6;

    ggml_init_params ip = { /*.mem_size=*/ 1024 * 1024, /*.mem_buffer=*/ nullptr, /*.no_alloc=*/ true };
    ggml_context * ctx_s = ggml_init(ip);
    if (!ctx_s) {
        return false;
    }

    ggml_tensor * s_legacy = ggml_new_tensor_2d(ctx_s, GGML_TYPE_F32, C * n_cols, mem_size * K);
    ggml_tensor * s_span   = ggml_new_tensor_2d(ctx_s, GGML_TYPE_F32, C * span_w, mem_size);
    ggml_tensor * w_k      = ggml_new_tensor_2d(ctx_s, GGML_TYPE_F32, d_conv, C_k);
    ggml_tensor * w_v      = ggml_new_tensor_2d(ctx_s, GGML_TYPE_F32, d_conv, C_v);

    // Verify exact memory savings ratio: 11/27 of legacy size (59.3% saved at n_rs_seq = 8)
    if (ggml_nbytes(s_span) * (size_t) (K * n_cols) != ggml_nbytes(s_legacy) * (size_t) span_w) {
        fprintf(stderr, "FAIL[vram]: unexpected byte ratio span=%zu legacy=%zu\n",
                ggml_nbytes(s_span), ggml_nbytes(s_legacy));
        ggml_free(ctx_s);
        return false;
    }

    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_ptr buf_s;
    buf_s.ptr = ggml_backend_alloc_ctx_tensors_from_buft(ctx_s, buft);
    if (!buf_s.get()) {
        ggml_free(ctx_s);
        return false;
    }

    std::vector<float> wk_host((size_t) d_conv * C_k), wv_host((size_t) d_conv * C_v);
    for (float & v : wk_host) v = rnd(-0.5f, 0.5f);
    for (float & v : wv_host) v = rnd(-0.5f, 0.5f);
    ggml_backend_tensor_set(w_k, wk_host.data(), 0, wk_host.size() * sizeof(float));
    ggml_backend_tensor_set(w_v, wv_host.data(), 0, wv_host.size() * sizeof(float));

    auto clear_states = [&]() {
        ggml_backend_tensor_memset(s_legacy, 0, 0, ggml_nbytes(s_legacy));
        ggml_backend_tensor_memset(s_span,   0, 0, ggml_nbytes(s_span));
    };

    // Subtest 2a: n_seqs = 1, every width (decode, short verify, full verify, prefill) + EVERY rollback 0..Kw-1
    const int64_t widths[] = { 1, 2, 3, 5, 8, 9, 16, 32 };
    for (int64_t n_t : widths) {
        const int64_t Kw = std::min(n_t, K);
        for (int64_t r = 0; r < Kw; ++r) {
            clear_states();

            // Step 1: fresh sequence warmup (5 tokens, rs_z = 0)
            std::vector<float> k0((size_t) C_k * 5), v0((size_t) C_v * 5);
            for (float & x : k0) x = rnd(-1.0f, 1.0f);
            for (float & x : v0) x = rnd(-1.0f, 1.0f);
            conv_step_result leg0, spn0;
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/0, /*rs_z=*/0, /*n_seqs=*/1, /*n_rs=*/1, /*n_t=*/5, { 0 }, {}, k0, v0, leg0) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/0, /*rs_z=*/0, /*n_seqs=*/1, /*n_rs=*/1, /*n_t=*/5, { 0 }, { 0 }, k0, v0, spn0) ||
                !check_step_equal("1u_warm", leg0, spn0)) {
                ggml_free(ctx_s);
                return false;
            }

            // Step 2: verify/prefill ubatch of n_t tokens (reads off = min(5, 9) - 1 = 4)
            std::vector<float> k1((size_t) C_k * n_t), v1((size_t) C_v * n_t);
            for (float & x : k1) x = rnd(-1.0f, 1.0f);
            for (float & x : v1) x = rnd(-1.0f, 1.0f);
            conv_step_result leg1, spn1;
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/0, /*rs_z=*/-1, /*n_seqs=*/1, /*n_rs=*/1, n_t, { 0 }, {}, k1, v1, leg1) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/0, /*rs_z=*/-1, /*n_seqs=*/1, /*n_rs=*/1, n_t, { 0 }, { 4 }, k1, v1, spn1) ||
                !check_step_equal("1u_step", leg1, spn1)) {
                ggml_free(ctx_s);
                return false;
            }

            // Step 3: rollback r tokens -> legacy reads plane r (r * mem_size + 0); span reads col_off = (Kw - 1) - r
            const int32_t leg_row = (int32_t) (r * mem_size + 0);
            const int32_t spn_off = (int32_t) ((Kw - 1) - r);
            std::vector<float> k2((size_t) C_k * 4), v2((size_t) C_v * 4);
            for (float & x : k2) x = rnd(-1.0f, 1.0f);
            for (float & x : v2) x = rnd(-1.0f, 1.0f);
            conv_step_result leg2, spn2;
            char tag[64];
            snprintf(tag, sizeof(tag), "1u_nt%lld_r%lld", (long long) n_t, (long long) r);
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/0, /*rs_z=*/-1, /*n_seqs=*/1, /*n_rs=*/1, /*n_t=*/4, { leg_row }, {}, k2, v2, leg2) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/0, /*rs_z=*/-1, /*n_seqs=*/1, /*n_rs=*/1, /*n_t=*/4, { 0 }, { spn_off }, k2, v2, spn2) ||
                !check_step_equal(tag, leg2, spn2)) {
                ggml_free(ctx_s);
                return false;
            }
        }
    }

    // Subtest 2b: n_seqs = 4 with mixed per-sequence rollbacks, multiple widths, and bystander cell relocation
    {
        clear_states();
        const int64_t n_seqs = 4;

        // Round 0: fresh 4-seq prompt of 9 tokens (rs_z = 0, cells 0..3)
        {
            std::vector<float> k0((size_t) C_k * 9 * n_seqs), v0((size_t) C_v * 9 * n_seqs);
            for (float & x : k0) x = rnd(-1.0f, 1.0f);
            for (float & x : v0) x = rnd(-1.0f, 1.0f);
            conv_step_result leg, spn;
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               0, 0, n_seqs, n_seqs, 9, { 0, 0, 0, 0 }, {}, k0, v0, leg) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               0, 0, n_seqs, n_seqs, 9, { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, k0, v0, spn) ||
                !check_step_equal("4u_r0", leg, spn)) {
                ggml_free(ctx_s);
                return false;
            }
        }

        // Round 1: mixed rollbacks r = {0, 1, 3, 7} after Kw=9 -> span offsets = {8, 7, 5, 1}, verify width n_t = 8
        {
            const int32_t rb[4] = { 0, 1, 3, 7 };
            std::vector<int32_t> leg_rows(4), spn_rows(4), spn_offs(4);
            for (int s = 0; s < 4; ++s) {
                leg_rows[s] = (int32_t) (rb[s] * mem_size + s);
                spn_rows[s] = s;
                spn_offs[s] = 8 - rb[s];
            }
            std::vector<float> k1((size_t) C_k * 8 * n_seqs), v1((size_t) C_v * 8 * n_seqs);
            for (float & x : k1) x = rnd(-1.0f, 1.0f);
            for (float & x : v1) x = rnd(-1.0f, 1.0f);
            conv_step_result leg, spn;
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               0, -1, n_seqs, n_seqs, 8, leg_rows, {}, k1, v1, leg) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               0, -1, n_seqs, n_seqs, 8, spn_rows, spn_offs, k1, v1, spn) ||
                !check_step_equal("4u_r1_mixed", leg, spn)) {
                ggml_free(ctx_s);
                return false;
            }
        }

        // Round 2: mixed rollbacks r = {7, 2, 0, 4} after Kw=8 -> span offsets = {0, 5, 7, 3}, decode width n_t = 1
        {
            const int32_t rb[4] = { 7, 2, 0, 4 };
            std::vector<int32_t> leg_rows(4), spn_rows(4), spn_offs(4);
            for (int s = 0; s < 4; ++s) {
                leg_rows[s] = (int32_t) (rb[s] * mem_size + s);
                spn_rows[s] = s;
                spn_offs[s] = 7 - rb[s];
            }
            std::vector<float> k2((size_t) C_k * 1 * n_seqs), v2((size_t) C_v * 1 * n_seqs);
            for (float & x : k2) x = rnd(-1.0f, 1.0f);
            for (float & x : v2) x = rnd(-1.0f, 1.0f);
            conv_step_result leg, spn;
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               0, -1, n_seqs, n_seqs, 1, leg_rows, {}, k2, v2, leg) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               0, -1, n_seqs, n_seqs, 1, spn_rows, spn_offs, k2, v2, spn) ||
                !check_step_equal("4u_r2_t1", leg, spn)) {
                ggml_free(ctx_s);
                return false;
            }
        }

        // Round 3: bystander test (cells 0 and 1 run 6-token verify; cell 2 is a bystander moved to cell 2 while
        // cell 3 moves to cell 4 as an extra row via n_rs = 4, n_seqs = 2, head = 0, then cell 4 wakes up).
        // First run a 6-token ubatch on all 4 cells so every cell has full rollback depth 5 (off = 5).
        {
            std::vector<float> k3((size_t) C_k * 6 * n_seqs), v3((size_t) C_v * 6 * n_seqs);
            for (float & x : k3) x = rnd(-1.0f, 1.0f);
            for (float & x : v3) x = rnd(-1.0f, 1.0f);
            conv_step_result leg, spn;
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               0, -1, n_seqs, n_seqs, 6, { 0, 1, 2, 3 }, {}, k3, v3, leg) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               0, -1, n_seqs, n_seqs, 6, { 0, 1, 2, 3 }, { 0, 0, 0, 0 }, k3, v3, spn) ||
                !check_step_equal("4u_r3_setup", leg, spn)) {
                ggml_free(ctx_s);
                return false;
            }
        }
        // Now 2 active lanes (cells 0, 3) placed at head = 0..1; bystander cell 1 relocated to cell 2 (n_rs = 3, n_seqs = 2).
        // Note: in legacy mode extra copy only moves plane 0 (so bystander has r = 0); in span mode the full wide span
        // moves intact, so bystander works at r = 0 AND even after a rollback (we verify r = 0 against legacy here,
        // and verify r = 4 on span directly against the pre-relocation cell).
        {
            std::vector<float> k4((size_t) C_k * 5 * 2), v4((size_t) C_v * 5 * 2);
            for (float & x : k4) x = rnd(-1.0f, 1.0f);
            for (float & x : v4) x = rnd(-1.0f, 1.0f);
            conv_step_result leg, spn;
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/0, -1, /*n_seqs=*/2, /*n_rs=*/3, /*n_t=*/5,
                               { (int32_t) (2 * mem_size + 0), (int32_t) (4 * mem_size + 3), 1 }, {}, k4, v4, leg) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/0, -1, /*n_seqs=*/2, /*n_rs=*/3, /*n_t=*/5,
                               { 0, 3, 1 }, { 3, 1 }, k4, v4, spn) ||
                !check_step_equal("4u_r4_bystander_move", leg, spn)) {
                ggml_free(ctx_s);
                return false;
            }
            // Wake up relocated bystander at cell 2 (it had off = 5 from Round 3, untouched by Round 4)
            std::vector<float> k5((size_t) C_k * 3), v5((size_t) C_v * 3);
            for (float & x : k5) x = rnd(-1.0f, 1.0f);
            for (float & x : v5) x = rnd(-1.0f, 1.0f);
            conv_step_result leg5, spn5;
            if (!run_conv_step(backend, false, s_legacy, w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/2, -1, /*n_seqs=*/1, /*n_rs=*/1, /*n_t=*/3,
                               { 2 }, {}, k5, v5, leg5) ||
                !run_conv_step(backend, true,  s_span,   w_k, w_v, C_k, C_v, n_cols, n_rs_seq, mem_size,
                               /*head=*/2, -1, /*n_seqs=*/1, /*n_rs=*/1, /*n_t=*/3,
                               { 2 }, { 5 }, k5, v5, spn5) ||
                !check_step_equal("4u_r5_bystander_wake", leg5, spn5)) {
                ggml_free(ctx_s);
                return false;
            }
        }
    }

    ggml_free(ctx_s);
    printf("PASS: test_ggml_conv_span_vs_legacy (%s)\n", ggml_backend_name(backend));
    return true;
}

// Subtest 2c: verify ggml_backend_sched graph reuse with host-input rs_col_off -> ggml_dup -> nb1=0 view
// across 10 consecutive rounds with varying rollback offsets (exercises CUDA graph warmup & replay on --cuda)
static bool test_sched_reuse(ggml_backend_t primary, ggml_backend_t cpu) {
    const int64_t C        = 128;
    const int64_t d_conv   = 4;
    const int64_t n_cols   = d_conv - 1;
    const int64_t n_rs_seq = 8;
    const int64_t K        = n_rs_seq + 1;
    const int64_t span_w   = n_cols + n_rs_seq;
    const int64_t n_seqs   = 4;
    const int64_t n_t      = 8;
    const int64_t n_tokens = n_seqs * n_t;

    ggml_backend_t backends[2];
    int n_backends = 0;
    backends[n_backends++] = primary;
    if (primary != cpu) {
        backends[n_backends++] = cpu;
    }

    ggml_backend_sched_ptr sched;
    sched.ptr = ggml_backend_sched_new(backends, nullptr, n_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);
    if (!sched.get()) {
        fprintf(stderr, "FAIL[sched]: ggml_backend_sched_new failed\n");
        return false;
    }

    ggml_init_params ip_s = { /*.mem_size=*/ 1024 * 1024, /*.mem_buffer=*/ nullptr, /*.no_alloc=*/ true };
    ggml_context * ctx_s = ggml_init(ip_s);
    ggml_tensor * state     = ggml_new_tensor_2d(ctx_s, GGML_TYPE_F32, C * span_w, n_seqs);
    ggml_tensor * state_dst = ggml_new_tensor_2d(ctx_s, GGML_TYPE_F32, C * span_w, n_seqs);
    ggml_tensor * w         = ggml_new_tensor_2d(ctx_s, GGML_TYPE_F32, d_conv, C);

    ggml_backend_buffer_ptr buf_s;
    buf_s.ptr = ggml_backend_alloc_ctx_tensors_from_buft(ctx_s, ggml_backend_get_default_buffer_type(primary));

    // Seed state with distinct known values: state[s, c, col] = (s + 1)*100 + c*0.01 + col
    std::vector<float> state_host((size_t) n_seqs * C * span_w);
    for (int64_t s = 0; s < n_seqs; ++s) {
        for (int64_t c = 0; c < C; ++c) {
            for (int64_t col = 0; col < span_w; ++col) {
                state_host[(size_t) (s * C + c) * span_w + col] = (float) (s + 1) * 100.0f + (float) c * 0.01f + (float) col;
            }
        }
    }
    std::vector<float> w_host((size_t) d_conv * C, 0.25f);
    ggml_backend_tensor_set(state, state_host.data(), 0, state_host.size() * sizeof(float));
    ggml_backend_tensor_memset(state_dst, 0, 0, ggml_nbytes(state_dst));
    ggml_backend_tensor_set(w,     w_host.data(),     0, w_host.size()     * sizeof(float));

    // Build ONE graph (including span CPY store into state_dst) and reuse it across 10 rounds
    // while changing host-input rs_col_off (exercises conv-ring fusion + CUDA graph warmup/replay)
    ggml_init_params ip_g = { /*.mem_size=*/ 4 * 1024 * 1024, /*.mem_buffer=*/ nullptr, /*.no_alloc=*/ true };
    ggml_context * ctx_g = ggml_init(ip_g);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_g, 1024, false);

    ggml_tensor * s_copy  = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I32, n_seqs);
    ggml_tensor * col_off = ggml_new_tensor_1d(ctx_g, GGML_TYPE_I32, n_seqs);
    ggml_tensor * cur     = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, C, n_tokens);
    ggml_set_input(s_copy);
    ggml_set_input(col_off);
    ggml_set_input(cur);

    ggml_tensor * wide         = ggml_get_rows(ctx_g, state, s_copy);
    ggml_tensor * col_off_dev  = ggml_dup(ctx_g, col_off);
    ggml_tensor * col_off_view = ggml_view_3d(ctx_g, col_off_dev, 1, C, n_seqs, 0, col_off_dev->nb[0], 0);
    const size_t elem_size     = ggml_element_size(wide);
    ggml_tensor * win_view     = ggml_view_4d(ctx_g, wide, n_cols, K, C, n_seqs,
            elem_size, (size_t) span_w * elem_size, wide->nb[1], 0);
    ggml_tensor * history      = ggml_get_rows(ctx_g, win_view, col_off_view);
    ggml_tensor * past         = ggml_reshape_3d(ctx_g, history, n_cols, C, n_seqs);
    ggml_tensor * past_out     = ggml_cont(ctx_g, past);
    ggml_set_output(past_out);
    ggml_build_forward_expand(gf, past_out);

    ggml_tensor * x            = ggml_concat(ctx_g, past, ggml_transpose(ctx_g, ggml_reshape_3d(ctx_g, cur, C, n_t, n_seqs)), 0);
    const int64_t Kw           = std::min(n_t, K);
    const int64_t span_cols    = n_cols + Kw - 1;
    const int64_t span_start   = n_t - (Kw - 1);
    ggml_tensor * span_src     = ggml_view_3d(ctx_g, x, span_cols, C, n_seqs,
            x->nb[1], x->nb[2], ggml_row_size(x->type, span_start));
    ggml_tensor * span_dst_v   = ggml_view_3d(ctx_g, state_dst, span_cols, C, n_seqs,
            (size_t) span_w * elem_size, state_dst->nb[1], 0);
    ggml_build_forward_expand(gf, ggml_cpy(ctx_g, span_src, span_dst_v));
    ggml_tensor * out          = ggml_ssm_conv(ctx_g, x, w);
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);

    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        fprintf(stderr, "FAIL[sched]: ggml_backend_sched_alloc_graph failed\n");
        ggml_free(ctx_g);
        ggml_free(ctx_s);
        return false;
    }

    const std::vector<int32_t> copy_ids = { 0, 1, 2, 3 };
    std::vector<float> cur_host((size_t) C * n_tokens);
    std::vector<float> got_past((size_t) n_cols * C * n_seqs);
    std::vector<float> got_dst((size_t) n_seqs * C * span_w);
    std::vector<float> got_out((size_t) C * n_tokens);

    for (int round = 0; round < 10; ++round) {
        std::vector<int32_t> offs(n_seqs);
        for (int64_t s = 0; s < n_seqs; ++s) {
            offs[s] = (int32_t) ((round + s * 2) % K);
        }
        for (int64_t s = 0; s < n_seqs; ++s) {
            for (int64_t t = 0; t < n_t; ++t) {
                for (int64_t c = 0; c < C; ++c) {
                    cur_host[(size_t) (s * n_t + t) * C + c] =
                        (float) (round + 1) * 0.5f + (float) s * 10.0f + (float) t * 0.25f + (float) c * 0.001f;
                }
            }
        }
        ggml_backend_tensor_set(s_copy,  copy_ids.data(), 0, copy_ids.size() * sizeof(int32_t));
        ggml_backend_tensor_set(col_off, offs.data(),     0, offs.size()     * sizeof(int32_t));
        ggml_backend_tensor_set(cur,     cur_host.data(), 0, cur_host.size() * sizeof(float));

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "FAIL[sched]: compute failed on round %d\n", round);
            ggml_free(ctx_g);
            ggml_free(ctx_s);
            return false;
        }

        ggml_backend_tensor_get(past_out,  got_past.data(), 0, got_past.size() * sizeof(float));
        ggml_backend_tensor_get(state_dst, got_dst.data(),  0, got_dst.size()  * sizeof(float));
        ggml_backend_tensor_get(out,       got_out.data(),  0, got_out.size()  * sizeof(float));
        for (int64_t s = 0; s < n_seqs; ++s) {
            for (int64_t c = 0; c < C; ++c) {
                std::vector<float> conv_x((size_t) (n_cols + n_t));
                for (int64_t j = 0; j < n_cols; ++j) {
                    const float got = got_past[(size_t) (s * C + c) * n_cols + j];
                    const float exp = state_host[(size_t) (s * C + c) * span_w + offs[s] + j];
                    conv_x[(size_t) j] = exp;
                    uint32_t ug = 0, ue = 0;
                    std::memcpy(&ug, &got, sizeof(ug));
                    std::memcpy(&ue, &exp, sizeof(ue));
                    if (ug != ue) {
                        fprintf(stderr, "FAIL[sched]: past round=%d s=%lld c=%lld j=%lld off=%d got=%f exp=%f\n",
                                round, (long long) s, (long long) c, (long long) j, offs[s], got, exp);
                        ggml_free(ctx_g);
                        ggml_free(ctx_s);
                        return false;
                    }
                }
                for (int64_t t = 0; t < n_t; ++t) {
                    conv_x[(size_t) (n_cols + t)] = cur_host[(size_t) (s * n_t + t) * C + c];
                }
                for (int64_t j = 0; j < span_cols; ++j) {
                    const float got = got_dst[(size_t) (s * C + c) * span_w + j];
                    const float exp = conv_x[(size_t) (span_start + j)];
                    uint32_t ug = 0, ue = 0;
                    std::memcpy(&ug, &got, sizeof(ug));
                    std::memcpy(&ue, &exp, sizeof(ue));
                    if (ug != ue) {
                        fprintf(stderr, "FAIL[sched]: state_dst round=%d s=%lld c=%lld j=%lld off=%d got=%f exp=%f\n",
                                round, (long long) s, (long long) c, (long long) j, offs[s], got, exp);
                        ggml_free(ctx_g);
                        ggml_free(ctx_s);
                        return false;
                    }
                }
                for (int64_t t = 0; t < n_t; ++t) {
                    float exp_y = 0.0f;
                    for (int64_t j = 0; j < d_conv; ++j) {
                        exp_y += conv_x[(size_t) (t + j)] * 0.25f;
                    }
                    const float got_y = got_out[(size_t) (s * n_t + t) * C + c];
                    if (std::fabs(got_y - exp_y) > 1e-4f) {
                        fprintf(stderr, "FAIL[sched]: out round=%d s=%lld c=%lld t=%lld got=%f exp=%f\n",
                                round, (long long) s, (long long) c, (long long) t, got_y, exp_y);
                        ggml_free(ctx_g);
                        ggml_free(ctx_s);
                        return false;
                    }
                }
            }
        }
    }

    ggml_free(ctx_g);
    ggml_free(ctx_s);
    printf("PASS: test_sched_reuse (%s, 10 reused rounds across offsets 0..%lld)\n",
           ggml_backend_name(primary), (long long) (K - 1));
    return true;
}

} // namespace

int main(int argc, char ** argv) {
    const bool cuda = argc == 2 && std::strcmp(argv[1], "--cuda") == 0;

    if (!test_offset_math_exhaustive()) {
        return 1;
    }

    ggml_backend_load_all();

    ggml_backend_ptr cpu;
    cpu.ptr = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (!cpu.get()) {
        fprintf(stderr, "FAIL: could not init CPU backend\n");
        return 1;
    }

    ggml_backend_ptr gpu;
    ggml_backend_t primary = cpu.get();
    if (cuda) {
        gpu.ptr = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_GPU, nullptr);
        if (!gpu.get()) {
            fprintf(stderr, "FAIL: could not init GPU backend (--cuda)\n");
            return 1;
        }
        primary = gpu.get();
    }

    if (!test_ggml_conv_span_vs_legacy(primary)) {
        return 1;
    }
    if (!test_sched_reuse(primary, cpu.get())) {
        return 1;
    }

    printf("OK: all Inkling conv-span unit and graph tests passed (%s)\n", cuda ? "CUDA" : "CPU");
    return 0;
}
