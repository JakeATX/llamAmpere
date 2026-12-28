// Bit-exact GPU parity & microbenchmark test for:
//   1. Single-Sync Batched GPU Logit Filter (top_k 1..256, leading min_p, leading top_p,
//      mixed multi-user batches, bans, ties, unaligned vocab, NaN/Inf & overflow fallback)
//   2. INT8 Tensor Core IEEE-754 Float-Bias Accumulator (0x4B400000 + FSUB 12582912.0f)
//      exhaustive bit-exactness across [-4,194,304, +4,194,304] and scaled Q4_K/Q5_K/Q6_K/IQ3_S ranges.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-logit-filter.h"
#include "llama.h"
#include "sampling.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <string>
#include <vector>

static uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static float int_as_float_host(int32_t i) {
    float f = 0.0f;
    std::memcpy(&f, &i, sizeof(f));
    return f;
}

// =================================================================================================
// Part A: Exhaustive bit-exact test for IEEE-754 float-bias I2F (0x4B400000)
// =================================================================================================
static bool test_float_bias_accumulator_exact() {
    constexpr int32_t MAGIC_I2F = 0x4B400000;
    constexpr float   MAGIC_SUB = 12582912.0f;
    constexpr int32_t LO = -(1 << 22); // -4,194,304
    constexpr int32_t HI =  (1 << 22); // +4,194,304

    for (int32_t c = LO; c <= HI; ++c) {
        const float got = int_as_float_host(MAGIC_I2F + c) - MAGIC_SUB;
        const float ref = (float) c;
        if (float_bits(got) != float_bits(ref)) {
            std::fprintf(stderr, "FAIL: float-bias I2F mismatch at c=%d: got=%g (0x%08x) ref=%g (0x%08x)\n",
                    c, (double) got, float_bits(got), (double) ref, float_bits(ref));
            return false;
        }
    }

    // Verify worst-case K-quant/IQ product ranges:
    //   Q4_K: |cc| <= 60,960, sc in [0..63]
    //   Q5_K: |cc| <= 125,984, sc in [0..63]
    //   Q6_K: |cc| <= 65,024, s in [-128..127]
    //   IQ3_S: |cc| <= 60,960, s in [1..31]
    const int32_t test_ccs[] = { -125984, -65024, -60960, -1023, -1, 0, 1, 1023, 60960, 65024, 125984 };
    for (int32_t cc : test_ccs) {
        const float fcc = int_as_float_host(MAGIC_I2F + cc) - MAGIC_SUB;
        // Q4_K / Q5_K unsigned 6-bit scale
        for (int32_t sc = 0; sc <= 63; ++sc) {
            const float fsc = int_as_float_host(MAGIC_I2F | sc) - MAGIC_SUB;
            const float got = fcc * fsc;
            const float ref = (float) (cc * sc);
            if (got != ref || (got != 0.0f && float_bits(got) != float_bits(ref))) {
                std::fprintf(stderr, "FAIL: Q4/5_K product mismatch cc=%d sc=%d got=%g ref=%g\n",
                        cc, sc, (double) got, (double) ref);
                return false;
            }
        }
        // Q6_K signed 8-bit scale (within Q6_K |cc| <= 65,024)
        if (std::abs(cc) <= 65024) {
            for (int32_t s = -128; s <= 127; ++s) {
                const float fs = int_as_float_host(MAGIC_I2F + s) - MAGIC_SUB;
                const float got = fcc * fs;
                const float ref = (float) (cc * s);
                if (got != ref || (got != 0.0f && float_bits(got) != float_bits(ref))) {
                    std::fprintf(stderr, "FAIL: Q6_K product mismatch cc=%d s=%d got=%g ref=%g\n",
                            cc, s, (double) got, (double) ref);
                    return false;
                }
            }
        }
    }

    std::printf("PASS: IEEE-754 float-bias I2F (0x4B400000) bit-exact over all %d integers [-2^22, +2^22] + K-quant scale products\n",
            HI - LO + 1);
    return true;
}

// =================================================================================================
// Part B: CPU references matching llama_sampler_{top_k,min_p,top_p}_apply
// =================================================================================================
struct cand_ref {
    int32_t id;
    float   logit;
};

static std::vector<cand_ref> cpu_ref_topk(
        const float * row, int32_t n_vocab, int32_t K, const std::vector<int32_t> & bans) {
    std::vector<cand_ref> v((size_t) n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        v[(size_t) i] = { i, row[i] };
    }
    for (int32_t b : bans) {
        if (b >= 0 && b < n_vocab) {
            v[(size_t) b].logit = -INFINITY;
        }
    }
    const int32_t keep = std::min(K, n_vocab);
    auto cmp = [](const cand_ref & a, const cand_ref & b) {
        if (a.logit != b.logit) {
            return a.logit > b.logit;
        }
        return a.id < b.id;
    };
    std::partial_sort(v.begin(), v.begin() + keep, v.end(), cmp);
    v.resize((size_t) keep);
    return v;
}

static std::vector<cand_ref> cpu_ref_minp(
        const float * row, int32_t n_vocab, float min_p, const std::vector<int32_t> & bans) {
    std::vector<float> tmp(row, row + n_vocab);
    for (int32_t b : bans) {
        if (b >= 0 && b < n_vocab) {
            tmp[(size_t) b] = -INFINITY;
        }
    }
    std::vector<llama_token_data> cur;
    common_sampler_min_p_exact(tmp.data(), n_vocab, min_p, cur);
    std::vector<cand_ref> out;
    out.reserve(cur.size());
    for (const auto & c : cur) {
        out.push_back({ c.id, c.logit });
    }
    return out;
}

static std::vector<cand_ref> cpu_ref_topp(
        const float * row, int32_t n_vocab, float top_p, int32_t min_keep, const std::vector<int32_t> & bans) {
    std::vector<llama_token_data> cur((size_t) n_vocab);
    for (int32_t i = 0; i < n_vocab; ++i) {
        cur[(size_t) i] = { i, row[i], 0.0f };
    }
    for (int32_t b : bans) {
        if (b >= 0 && b < n_vocab) {
            cur[(size_t) b].logit = -INFINITY;
        }
    }
    llama_token_data_array arr = { cur.data(), cur.size(), -1, false };
    llama_sampler * smpl = llama_sampler_init_top_p(top_p, (size_t) min_keep);
    llama_sampler_apply(smpl, &arr);
    llama_sampler_free(smpl);
    std::vector<cand_ref> out;
    out.reserve(arr.size);
    for (size_t i = 0; i < arr.size; ++i) {
        out.push_back({ arr.data[i].id, arr.data[i].logit });
    }
    return out;
}

using blf_async_fn = bool (*)(
        ggml_backend_t, const ggml_tensor *, const ggml_blf_batch_params *, void *);
using blf_fire_fn = uint64_t (*)();

static bool verify_row_exact(
        const char * label,
        const void * host_out,
        int32_t r,
        int32_t cap,
        const std::vector<cand_ref> & ref,
        bool allow_fallback_if_large) {
    const ggml_blf_row_hdr * hdr = ggml_blf_row_hdr_const(host_out, r, cap);
    if (allow_fallback_if_large && hdr->count == -1) {
        return true;
    }
    if (hdr->count != (int32_t) ref.size()) {
        std::fprintf(stderr, "FAIL [%s row %d]: count mismatch got=%d ref=%zu flags=0x%x\n",
                label, r, hdr->count, ref.size(), hdr->flags);
        return false;
    }
    const int32_t * ids = ggml_blf_row_ids_const(host_out, r, cap);
    const float   * val = ggml_blf_row_logits_const(host_out, r, cap);
    for (int32_t i = 0; i < hdr->count; ++i) {
        if (ids[i] != ref[(size_t) i].id || float_bits(val[i]) != float_bits(ref[(size_t) i].logit)) {
            std::fprintf(stderr, "FAIL [%s row %d idx %d]: got=(%d, %g) ref=(%d, %g)\n",
                    label, r, i, ids[i], (double) val[i], ref[(size_t) i].id, (double) ref[(size_t) i].logit);
            return false;
        }
    }
    return true;
}

static bool run_gpu_tests() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) {
        std::printf("SKIP: no GPU device available\n");
        return true;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto blf_async  = (blf_async_fn) ggml_backend_reg_get_proc_address(reg, "ggml_cuda_batched_logit_filter_async");
    auto blf_fires  = (blf_fire_fn)  ggml_backend_reg_get_proc_address(reg, "ggml_cuda_batched_logit_filter_fire_count");
    if (!blf_async) {
        std::printf("SKIP: CUDA batched logit filter proc not found (non-CUDA GPU backend)\n");
        return true;
    }

    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        std::fprintf(stderr, "FAIL: failed to init GPU backend\n");
        return false;
    }
    ggml_backend_buffer_type_t dev_buft  = ggml_backend_dev_buffer_type(dev);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (!host_buft) {
        host_buft = ggml_backend_cpu_buffer_type();
    }

    const size_t host_out_bytes = (size_t) GGML_BLF_MAX_ROWS * ggml_blf_row_bytes(GGML_BLF_MAX_KEEP);
    ggml_backend_buffer_t host_out_buf = ggml_backend_buft_alloc_buffer(host_buft, host_out_bytes);
    void * host_out = ggml_backend_buffer_get_base(host_out_buf);

    std::mt19937 rng(20261226u);
    std::normal_distribution<float> norm(0.0f, 3.2f);

    auto run_case = [&](const char * label, int32_t n_vocab, int32_t n_rows,
                        const std::vector<float> & h_logits,
                        const ggml_blf_batch_params & params,
                        const std::vector<std::vector<cand_ref>> & refs,
                        const std::vector<bool> & expect_fallback,
                        bool allow_topp_guard_fb = false) -> bool {
        ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_vocab, n_rows);
        ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, dev_buft);
        ggml_backend_tensor_set(t, h_logits.data(), 0, h_logits.size() * sizeof(float));
        std::memset(host_out, 0, host_out_bytes);

        const bool ok_launch = blf_async(be, t, &params, host_out);
        ggml_backend_synchronize(be);
        bool ok = ok_launch;
        if (!ok_launch) {
            std::fprintf(stderr, "FAIL [%s]: launch returned false\n", label);
        } else {
            for (int32_t r = 0; r < params.n_rows; ++r) {
                if (expect_fallback[(size_t) r]) {
                    const ggml_blf_row_hdr * hdr = ggml_blf_row_hdr_const(host_out, r, params.out_cap);
                    if (hdr->count != -1 || (hdr->flags & GGML_BLF_FLAG_FALLBACK) == 0u) {
                        std::fprintf(stderr, "FAIL [%s row %d]: expected fallback count=-1, got count=%d flags=0x%x\n",
                                label, r, hdr->count, hdr->flags);
                        ok = false;
                    }
                } else if (!verify_row_exact(label, host_out, r, params.out_cap, refs[(size_t) r], allow_topp_guard_fb)) {
                    ok = false;
                }
            }
        }
        ggml_backend_buffer_free(dbuf);
        ggml_free(ctx);
        if (ok) {
            std::printf("PASS: %s (n_rows=%d, n_vocab=%d, cap=%d)\n", label, params.n_rows, n_vocab, params.out_cap);
        }
        return ok;
    };

    bool all_ok = true;

    // 1. Batched TOP_K (1, 5, 20, 40, 64) on 8 rows x 262,144 vocab (Glimmer shape) with exact ties & bans
    {
        const int32_t V = 262144;
        const int32_t R = 8;
        std::vector<float> h((size_t) V * R);
        for (auto & x : h) { x = norm(rng); }
        // Inject exact ties on row 2 and +0.0/-0.0 ties on row 3
        for (int i = 0; i < 12; ++i) { h[(size_t) 2 * V + 1000 + i * 777] = 19.5f; }
        for (int i = 0; i < V; ++i) { h[(size_t) 3 * V + i] = -5.0f; }
        h[(size_t) 3 * V + 500]  = -0.0f;
        h[(size_t) 3 * V + 900]  = +0.0f;
        h[(size_t) 3 * V + 1200] = -0.0f;
        // Inject NaN on row 7 to verify clean fallback
        h[(size_t) 7 * V + 12345] = std::numeric_limits<float>::quiet_NaN();

        const int32_t ks[8] = { 20, 64, 20, 5, 1, 40, 20, 20 };
        ggml_blf_batch_params bp{};
        bp.n_rows  = R;
        bp.out_cap = GGML_BLF_CAP_SMALL;
        bp.n_bans  = 2;
        bp.bans[0] = 1000;
        bp.bans[1] = 1777;
        std::vector<std::vector<cand_ref>> refs(R);
        std::vector<bool> exp_fb(R, false);
        exp_fb[7] = true;
        for (int r = 0; r < R; ++r) {
            bp.rows[r].src_row  = r;
            bp.rows[r].mode     = GGML_BLF_MODE_TOP_K;
            bp.rows[r].top_k    = ks[r];
            bp.rows[r].min_keep = 1;
            std::vector<int32_t> row_bans;
            if (r == 2) {
                bp.rows[r].ban_off = 0;
                bp.rows[r].ban_cnt = 2;
                row_bans = { 1000, 1777 };
            }
            if (!exp_fb[(size_t) r]) {
                refs[(size_t) r] = cpu_ref_topk(h.data() + (size_t) r * V, V, ks[r], row_bans);
            }
        }
        all_ok &= run_case("topk_le64_glimmer_8x262k_ties_bans_nan", V, R, h, bp, refs, exp_fb);
    }

    // 2. Unaligned vocab (32,001) + TOP_K > 64 (100, 200, 256)
    {
        const int32_t V = 32001;
        const int32_t R = 4;
        std::vector<float> h((size_t) V * R);
        for (auto & x : h) { x = norm(rng); }
        const int32_t ks[4] = { 65, 100, 200, 256 };
        ggml_blf_batch_params bp{};
        bp.n_rows  = R;
        bp.out_cap = GGML_BLF_MAX_KEEP;
        std::vector<std::vector<cand_ref>> refs(R);
        std::vector<bool> exp_fb(R, false);
        for (int r = 0; r < R; ++r) {
            bp.rows[r].src_row  = r;
            bp.rows[r].mode     = GGML_BLF_MODE_TOP_K;
            bp.rows[r].top_k    = ks[r];
            bp.rows[r].min_keep = 1;
            refs[(size_t) r] = cpu_ref_topk(h.data() + (size_t) r * V, V, ks[r], {});
        }
        all_ok &= run_case("topk_65_to_256_unaligned_4x32001", V, R, h, bp, refs, exp_fb);
    }

    // 3. Leading MIN_P (PR #286 parity) on 8 rows x 131,072 (Nano shape) including bans + overflow (>256 -> fallback)
    {
        const int32_t V = 131072;
        const int32_t R = 8;
        std::vector<float> h((size_t) V * R);
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < V; ++i) {
                h[(size_t) r * V + i] = norm(rng);
            }
            // Make realistic peaked logits (10-40 strong peaks) for rows 0..6
            if (r < 7) {
                for (int p = 0; p < 15; ++p) {
                    h[(size_t) r * V + (p * 5431 + r * 97) % V] = 16.0f - 0.35f * p;
                }
            } else {
                // Row 7: 400 tokens at max -> guaranteed overflow > 256 -> must emit fallback!
                for (int p = 0; p < 400; ++p) {
                    h[(size_t) r * V + p * 17] = 20.0f;
                }
            }
        }
        ggml_blf_batch_params bp{};
        bp.n_rows  = R;
        bp.out_cap = GGML_BLF_MAX_KEEP;
        bp.n_bans  = 1;
        bp.bans[0] = 97; // ban top peak of row 1
        std::vector<std::vector<cand_ref>> refs(R);
        std::vector<bool> exp_fb(R, false);
        exp_fb[7] = true;
        const float mps[8] = { 0.05f, 0.05f, 0.10f, 0.20f, 0.50f, 1.0f, 0.05f, 0.05f };
        for (int r = 0; r < R; ++r) {
            bp.rows[r].src_row  = r;
            bp.rows[r].mode     = GGML_BLF_MODE_MIN_P;
            bp.rows[r].min_p    = mps[r];
            bp.rows[r].min_keep = 1;
            std::vector<int32_t> row_bans;
            if (r == 1) {
                bp.rows[r].ban_off = 0;
                bp.rows[r].ban_cnt = 1;
                row_bans = { 97 };
            }
            if (!exp_fb[(size_t) r]) {
                refs[(size_t) r] = cpu_ref_minp(h.data() + (size_t) r * V, V, mps[r], row_bans);
            }
        }
        all_ok &= run_case("minp_pr286_parity_8x131k_bans_overflow", V, R, h, bp, refs, exp_fb);
    }

    // 4. Leading TOP_P + Mixed Multi-User (-np 4: row 0 top_k=20, row 1 min_p=0.05, row 2 top_p=0.95, row 3 top_k=128)
    {
        const int32_t V = 131072;
        const int32_t R = 4;
        std::vector<float> h((size_t) V * R);
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < V; ++i) {
                h[(size_t) r * V + i] = norm(rng) - 6.0f;
            }
            // Peaked distribution so top_p=0.95 keeps ~12 tokens cleanly
            for (int p = 0; p < 20; ++p) {
                h[(size_t) r * V + (p * 3137 + r * 53) % V] = 18.0f - 0.55f * p;
            }
        }
        ggml_blf_batch_params bp{};
        bp.n_rows  = R;
        bp.out_cap = GGML_BLF_MAX_KEEP;

        bp.rows[0] = { 0, GGML_BLF_MODE_TOP_K, 20,  1, 1.0f,  0.0f,  0, 0 };
        bp.rows[1] = { 1, GGML_BLF_MODE_MIN_P, 0,   1, 1.0f,  0.05f, 0, 0 };
        bp.rows[2] = { 2, GGML_BLF_MODE_TOP_P, 0,   1, 0.95f, 0.0f,  0, 0 };
        bp.rows[3] = { 3, GGML_BLF_MODE_TOP_K, 128, 1, 1.0f,  0.0f,  0, 0 };

        std::vector<std::vector<cand_ref>> refs(R);
        refs[0] = cpu_ref_topk(h.data() + (size_t) 0 * V, V, 20, {});
        refs[1] = cpu_ref_minp(h.data() + (size_t) 1 * V, V, 0.05f, {});
        refs[2] = cpu_ref_topp(h.data() + (size_t) 2 * V, V, 0.95f, 1, {});
        refs[3] = cpu_ref_topk(h.data() + (size_t) 3 * V, V, 128, {});
        std::vector<bool> exp_fb(R, false);

        all_ok &= run_case("mixed_multiuser_np4_topk20_minp_topp_topk128", V, R, h, bp, refs, exp_fb, /*allow_topp_guard_fb=*/true);
    }

    // 4b. TOP_K 1..64 on kinds of rows that are hard for a threshold taken from group maxima (GGML_CUDA_AMP_TOP64=1): many ties, sorted
    //     rows, one value everywhere, fewer finite values than K, frequent tokens first, both zeros. Random widths, rows, K and bans.
    for (int it = 0; it < 36; ++it) {
        const int32_t vocabs[] = { 32000, 32001, 50257, 128256, 151936, 201088, 248320, 262144, 262208 };
        const int32_t V = vocabs[it % 9];
        const int32_t R = 1 + (int32_t) (rng() % 8);
        std::vector<float> h((size_t) V * R);
        ggml_blf_batch_params bp{};
        bp.n_rows  = R;
        bp.out_cap = it % 3 == 2 ? GGML_BLF_MAX_KEEP : GGML_BLF_CAP_SMALL;
        std::vector<std::vector<cand_ref>> refs(R);
        std::vector<bool> exp_fb(R, false);
        std::string what = "topk_le64_random";
        for (int r = 0; r < R; ++r) {
            float * row = h.data() + (size_t) r * V;
            const int kind = (int) (rng() % 8);
            what += " " + std::to_string(kind);
            for (int i = 0; i < V; ++i) {
                const float x = norm(rng);
                row[i] = kind == 1 ? std::round(x) : kind == 4 ? -3.25f : kind == 5 ? -INFINITY :
                         kind == 6 ? x - 1.2f * std::log(1.0f + i / 1000.0f) : kind == 7 ? (i & 1 ? 0.0f : -0.0f) : x;
            }
            if (kind == 2) { std::sort(row, row + V); }
            if (kind == 3) { std::sort(row, row + V, std::greater<float>()); }
            if (kind == 5) { for (int j = 0; j < 9; ++j) { row[rng() % V] = (float) j; } }
            const int32_t K = it % 4 == 0 ? 64 : 1 + (int32_t) (rng() % 64);
            bp.rows[r] = { r, GGML_BLF_MODE_TOP_K, K, 1, 1.0f, 0.0f, 0, 0 };
            std::vector<int32_t> bans;
            if (r < 4 && rng() % 2) {
                const auto top = cpu_ref_topk(row, V, 64, {});
                bp.rows[r].ban_off = bp.n_bans;
                for (int j = 0; j < 8; ++j) {
                    const int32_t id = top[(size_t) (j * 8)].id;
                    bans.push_back(id);
                    bp.bans[bp.n_bans++] = id;
                }
                bp.rows[r].ban_cnt = 8;
            }
            if (it % 6 == 5 && r == 0) {
                row[rng() % V] = it % 12 == 5 ? std::numeric_limits<float>::quiet_NaN() : INFINITY;
                exp_fb[0] = bans.empty();
                if (!bans.empty()) { row[bans[0]] = INFINITY; }
            }
            if (!exp_fb[(size_t) r]) {
                for (int i = 0; it % 6 == 5 && r == 0 && i < V; ++i) {
                    if (std::isnan(row[i]) || (row[i] == INFINITY && i != bans[0])) { row[i] = 0.5f; }
                }
                refs[(size_t) r] = cpu_ref_topk(row, V, K, bans);
            }
        }
        all_ok &= run_case(what.c_str(), V, R, h, bp, refs, exp_fb);
    }

    // 5. Microbenchmark: 8 x 262,144 (Glimmer verify) and 1 x 262,144 (Glimmer plain) and 8 x 131,072 (Nano verify)
    auto bench_shape = [&](const char * name, int32_t V, int32_t R, uint32_t mode, int32_t k, float min_p, float top_p) {
        std::vector<float> h((size_t) V * R);
        for (int r = 0; r < R; ++r) {
            for (int i = 0; i < V; ++i) { h[(size_t) r * V + i] = norm(rng) - 5.0f; }
            for (int p = 0; p < 16; ++p) { h[(size_t) r * V + p * 2003 + r] = 17.0f - 0.5f * p; }
        }
        ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, R);
        ggml_backend_buffer_t dbuf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, dev_buft);
        ggml_backend_tensor_set(t, h.data(), 0, h.size() * sizeof(float));

        ggml_blf_batch_params bp{};
        bp.n_rows  = R;
        bp.out_cap = (mode == GGML_BLF_MODE_TOP_K && k <= GGML_BLF_CAP_SMALL) ? GGML_BLF_CAP_SMALL : GGML_BLF_MAX_KEEP;
        for (int r = 0; r < R; ++r) {
            bp.rows[r] = { r, mode, k, 1, top_p, min_p, 0, 0 };
        }

        // Warmup
        for (int i = 0; i < 10; ++i) {
            blf_async(be, t, &bp, host_out);
        }
        ggml_backend_synchronize(be);

        constexpr int ITERS = 100;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) {
            blf_async(be, t, &bp, host_out);
            ggml_backend_synchronize(be);
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double blf_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / ITERS;

        // Compare against raw full-vocab D2H + sync
        ggml_backend_buffer_t raw_hbuf = ggml_backend_buft_alloc_buffer(host_buft, h.size() * sizeof(float));
        void * raw_hptr = ggml_backend_buffer_get_base(raw_hbuf);
        for (int i = 0; i < 5; ++i) {
            ggml_backend_tensor_get_async(be, t, raw_hptr, 0, h.size() * sizeof(float));
        }
        ggml_backend_synchronize(be);
        const auto r0 = std::chrono::steady_clock::now();
        for (int i = 0; i < ITERS; ++i) {
            ggml_backend_tensor_get_async(be, t, raw_hptr, 0, h.size() * sizeof(float));
            ggml_backend_synchronize(be);
        }
        const auto r1 = std::chrono::steady_clock::now();
        const double raw_d2h_us = std::chrono::duration<double, std::micro>(r1 - r0).count() / ITERS;

        std::printf("BENCH %-34s: BLF+D2H+sync = %6.1f us (%zu B D2H) vs raw_full_D2H = %6.1f us (%zu KB) [%.2fx]\n",
                name, blf_us, (size_t) R * ggml_blf_row_bytes(bp.out_cap),
                raw_d2h_us, (h.size() * sizeof(float)) / 1024, raw_d2h_us / blf_us);

        ggml_backend_buffer_free(raw_hbuf);
        ggml_backend_buffer_free(dbuf);
        ggml_free(ctx);
    };

    bench_shape("Glimmer verify 8x262K top_k=20", 262144, 8, GGML_BLF_MODE_TOP_K, 20, 0.0f, 1.0f);
    bench_shape("Glimmer plain  1x262K top_k=20", 262144, 1, GGML_BLF_MODE_TOP_K, 20, 0.0f, 1.0f);
    bench_shape("Glimmer verify 8x262K min_p=.05", 262144, 8, GGML_BLF_MODE_MIN_P, 0, 0.05f, 1.0f);
    bench_shape("Glimmer verify 8x262K top_p=.95", 262144, 8, GGML_BLF_MODE_TOP_P, 0, 0.0f, 0.95f);
    bench_shape("Nano    verify 8x131K top_k=20", 131072, 8, GGML_BLF_MODE_TOP_K, 20, 0.0f, 1.0f);
    bench_shape("Nano    plain  1x131K top_k=20", 131072, 1, GGML_BLF_MODE_TOP_K, 20, 0.0f, 1.0f);
    bench_shape("Nano    np4    4x131K top_k=20", 131072, 4, GGML_BLF_MODE_TOP_K, 20, 0.0f, 1.0f);

    if (blf_fires) {
        std::printf("BLF total fire count = %llu\n", (unsigned long long) blf_fires());
    }

    ggml_backend_buffer_free(host_out_buf);
    ggml_backend_free(be);
    return all_ok;
}

int main() {
    bool ok = true;
    ok &= test_float_bias_accumulator_exact();
    ok &= run_gpu_tests();
    if (!ok) {
        std::fprintf(stderr, "OVERALL: FAIL\n");
        return 1;
    }
    std::printf("OVERALL: PASS\n");
    return 0;
}
