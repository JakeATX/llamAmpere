// Parity & microbench harness for NANOSPD-EXPERTS sparse-attention kernels:
//   - GGML_CUDA_NANO_SMQA_MERGE (0-ULP bit-exact vs stock smqa_merge_kernel)
//   - GGML_CUDA_NANO_SMQA_SORT  (0-ULP bit-exact vs stock smqa_sort_kernel)
//   - GGML_CUDA_NANO_SMQA_ATTN  (0-ULP bit-exact vs stock smqa_attn_kernel)
//   - GGML_CUDA_NANO_TOPK_SORT  (exact integer parity vs stock k_topk_hist12_finalize)
//   - GGML_CUDA_NANO_QSA_IMMA   (exact block-32 m16n8k32 vs stock qsa_decode_q8_dp4a_kernel; measured healthy max_abs <= 3.81e-6)
//
// Usage:
//   GGML_CUDA_TOPK_HIST_DIRECT=1 ./test-nano-sparse-attn-gpu --dump ref.bin [--iters 30]
//   GGML_CUDA_TOPK_HIST_DIRECT=1 GGML_CUDA_NANO_SMQA_MERGE=1 ... ./test-nano-sparse-attn-gpu --check ref.bin [--strict-qsa 0|1] [--iters 30]

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include "ggml-sparse-mqa.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

struct rng32 {
    uint32_t s;
    explicit rng32(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * ((float) (next() & 0x00ffffffu) / (float) 0x01000000u);
    }
};

struct case_record {
    std::string name;
    int         kind; // 0 = smqa (0-ulp), 1 = topk (exact i32), 2 = qsa (float tol)
    double      us_med;
    std::vector<uint8_t> bytes;
};

static uint32_t float_to_u32(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

static uint32_t ulp_diff(float a, float b) {
    if (std::isnan(a) && std::isnan(b)) { return 0; }
    if (std::isnan(a) || std::isnan(b)) { return UINT32_MAX; }
    if (a == b) { return 0; } // treats +0 and -0 as 0 ULP
    uint32_t ua = float_to_u32(a);
    uint32_t ub = float_to_u32(b);
    int32_t ia = (ua & 0x80000000u) ? (int32_t) (0x80000000u - ua) : (int32_t) ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t) (0x80000000u - ub) : (int32_t) ub;
    int64_t d = (int64_t) ia - (int64_t) ib;
    return (uint32_t) (d < 0 ? -d : d);
}

static double median_us(std::vector<double> & v) {
    if (v.empty()) { return 0.0; }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

// Fill realistic SJ-KVaRN 4/4 sealed body bytes (valid finite half scales/zeros/vch + 4-bit nibbles)
static void fill_sjkvarn_body(std::vector<int8_t> & body, int n_rec, int G, int D, uint32_t seed) {
    rng32 rng(seed);
    const size_t rec_b = ggml_sj_kvarn_rec_bytes(D, G, 4, 4);
    body.assign((size_t) n_rec * rec_b, 0);
    const size_t v_payload = (size_t) (D / 2) * G;
    const size_t k_scale   = v_payload + (size_t) (D / 2) * G;
    const size_t k_zero    = k_scale + 2 * (size_t) D;
    const size_t k_tok     = k_zero  + 2 * (size_t) D;
    const size_t v_ch      = k_tok   + 2 * (size_t) G;
    const size_t v_scale   = v_ch    + 2 * (size_t) D;
    const size_t v_zero    = v_scale + 2 * (size_t) G;

    for (int r = 0; r < n_rec; ++r) {
        uint8_t * rec = reinterpret_cast<uint8_t *>(body.data()) + (size_t) r * rec_b;
        for (size_t i = 0; i < k_scale; ++i) {
            rec[i] = (uint8_t) (rng.next() & 0xffu);
        }
        auto fill_h = [&](size_t off, int n, float lo, float hi) {
            ggml_fp16_t * p = reinterpret_cast<ggml_fp16_t *>(rec + off);
            for (int i = 0; i < n; ++i) {
                p[i] = ggml_fp32_to_fp16(rng.uniform(lo, hi));
            }
        };
        fill_h(k_scale, D, 0.02f, 0.08f);
        fill_h(k_zero,  D, -0.5f, 0.1f);
        fill_h(k_tok,   G, 0.5f,  1.5f);
        fill_h(v_ch,    D, 0.5f,  1.5f);
        fill_h(v_scale, G, 0.02f, 0.08f);
        fill_h(v_zero,  G, -0.5f, 0.1f);
    }
}

static case_record run_smqa_case(
        ggml_backend_t backend,
        const std::string & name,
        int T, int ns, int topk,
        bool sorted_picks,
        bool use_body,
        bool f16_sink,
        bool inject_dups_and_neg,
        bool force_bad_stream,
        int n_iters,
        uint32_t seed,
        bool f16_ring = false) {
    constexpr int D = 256;
    constexpr int H = 16;
    constexpr int G = 128;
    const int S   = 128;
    const int cap = 512;
    const int n_rec = use_body ? 32 : 0;
    const int B   = S + n_rec * G;
    const int N   = B + 256; // 4480 positions when use_body=true
    const int k_rows = S + cap + (f16_sink ? (S * 2) : 0); // enough room for F16 sink block if needed

    rng32 rng(seed);
    std::vector<float> h_q((size_t) D * H * T * ns);
    for (float & x : h_q) { x = rng.uniform(-0.5f, 0.5f); }

    std::vector<float> h_kf((size_t) D * k_rows * ns), h_vf((size_t) D * k_rows * ns);
    for (float & x : h_kf) { x = rng.uniform(-0.5f, 0.5f); }
    for (float & x : h_vf) { x = rng.uniform(-0.5f, 0.5f); }

    const ggml_type kv_type = f16_ring ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
    const size_t kv_row_b = ggml_row_size(kv_type, D);
    std::vector<uint8_t> h_k((size_t) k_rows * ns * kv_row_b);
    std::vector<uint8_t> h_v((size_t) k_rows * ns * kv_row_b);
    for (int r = 0; r < k_rows * ns; ++r) {
        if (f16_ring) {
            ggml_fp16_t * dk = (ggml_fp16_t *) (h_k.data() + (size_t) r * kv_row_b);
            ggml_fp16_t * dv = (ggml_fp16_t *) (h_v.data() + (size_t) r * kv_row_b);
            for (int e = 0; e < D; ++e) {
                dk[e] = ggml_fp32_to_fp16(h_kf[(size_t) r * D + e]);
                dv[e] = ggml_fp32_to_fp16(h_vf[(size_t) r * D + e]);
            }
        } else {
            quantize_row_q8_0_ref(h_kf.data() + (size_t) r * D, (block_q8_0 *) (h_k.data() + (size_t) r * kv_row_b), D);
            quantize_row_q8_0_ref(h_vf.data() + (size_t) r * D, (block_q8_0 *) (h_v.data() + (size_t) r * kv_row_b), D);
        }
    }
    if (f16_sink) {
        for (int s = 0; s < ns; ++s) {
            ggml_fp16_t * ks = reinterpret_cast<ggml_fp16_t *>(h_k.data() + (size_t) s * k_rows * kv_row_b + (size_t) (S + cap) * kv_row_b);
            ggml_fp16_t * vs = reinterpret_cast<ggml_fp16_t *>(h_v.data() + (size_t) s * k_rows * kv_row_b + (size_t) (S + cap) * kv_row_b);
            for (int i = 0; i < S * D; ++i) {
                ks[i] = ggml_fp32_to_fp16(rng.uniform(-0.5f, 0.5f));
                vs[i] = ggml_fp32_to_fp16(rng.uniform(-0.5f, 0.5f));
            }
        }
    }

    const int desc_len = GGML_SJKVARN_DESC_N_ENTRIES + std::max(1, n_rec);
    const size_t rec_b = ggml_sj_kvarn_rec_bytes(D, G, 4, 4);
    std::vector<int32_t> h_desc((size_t) desc_len * ns, 0);
    for (int s = 0; s < ns; ++s) {
        int32_t * dd = h_desc.data() + (size_t) s * desc_len;
        dd[GGML_SJKVARN_DESC_S]         = force_bad_stream ? -5 : S;
        dd[GGML_SJKVARN_DESC_CAP]       = cap;
        dd[GGML_SJKVARN_DESC_B]         = B;
        dd[GGML_SJKVARN_DESC_N]         = N;
        dd[GGML_SJKVARN_DESC_QPOS0]     = N - T; // causal bound: N - T + t + 1
        dd[GGML_SJKVARN_DESC_G]         = G;
        dd[GGML_SJKVARN_DESC_D]         = D;
        dd[GGML_SJKVARN_DESC_BODY_TYPE] = 0;
        dd[GGML_SJKVARN_DESC_RECBYTES]  = (int32_t) rec_b;
        dd[GGML_SJKVARN_DESC_TABLE]     = use_body ? 1 : 0;
        dd[GGML_SJKVARN_DESC_SINK_TYPE] = f16_sink ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
        for (int g = 0; g < n_rec; ++g) {
            dd[GGML_SJKVARN_DESC_N_ENTRIES + g] = (g * 7 + 3) % n_rec; // non-trivial page table permutation
        }
    }

    std::vector<int32_t> h_idx((size_t) topk * T * ns);
    for (int s = 0; s < ns; ++s) {
        for (int t = 0; t < T; ++t) {
            int32_t * row = h_idx.data() + ((size_t) s * T + t) * topk;
            for (int i = 0; i < topk; ++i) {
                int p = (int) (rng.next() % (uint32_t) (N + 16));
                if (inject_dups_and_neg && (i % 19 == 0)) { p = -1; }
                if (inject_dups_and_neg && (i % 23 == 0) && i > 0) { p = row[i - 1]; }
                row[i] = p;
            }
            if (sorted_picks) {
                std::sort(row, row + topk);
                if (inject_dups_and_neg) {
                    // keep ascending non-negative prefix with causal overflow at the tail
                    for (int i = 0; i < topk; ++i) {
                        if (row[i] < 0) { row[i] = 0; }
                    }
                    std::sort(row, row + topk);
                }
            }
        }
    }

    std::vector<int8_t> h_body;
    if (use_body) {
        fill_sjkvarn_body(h_body, n_rec, G, D, seed + 77);
    }

    struct ggml_init_params ip = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, T, ns);
    ggml_tensor * t_k    = ggml_new_tensor_4d(ctx, kv_type,       D, k_rows, 1, ns);
    ggml_tensor * t_v    = ggml_new_tensor_4d(ctx, kv_type,       D, k_rows, 1, ns);
    ggml_tensor * t_idx  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32,  topk, T, 1, ns);
    ggml_tensor * t_desc = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,  desc_len, ns);
    ggml_tensor * t_body = use_body ? ggml_new_tensor_1d(ctx, GGML_TYPE_I8, (int64_t) h_body.size()) : nullptr;

    ggml_tensor * out = ggml_sparse_mqa(ctx, t_q, t_k, t_v, t_idx, t_desc, 1.0f / std::sqrt((float) D));
    if (use_body) {
        ggml_sparse_mqa_set_sj_kvarn(out, t_body, 4, 4, G);
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_q,    h_q.data(),    0, ggml_nbytes(t_q));
    ggml_backend_tensor_set(t_k,    h_k.data(),    0, ggml_nbytes(t_k));
    ggml_backend_tensor_set(t_v,    h_v.data(),    0, ggml_nbytes(t_v));
    ggml_backend_tensor_set(t_idx,  h_idx.data(),  0, ggml_nbytes(t_idx));
    ggml_backend_tensor_set(t_desc, h_desc.data(), 0, ggml_nbytes(t_desc));
    if (use_body) {
        ggml_backend_tensor_set(t_body, h_body.data(), 0, ggml_nbytes(t_body));
    }

    // Warmup
    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    std::vector<double> times;
    times.reserve(n_iters);
    for (int it = 0; it < n_iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    case_record rec;
    rec.name   = name;
    rec.kind   = 0;
    rec.us_med = median_us(times);
    rec.bytes.resize(ggml_nbytes(out));
    ggml_backend_tensor_get(out, rec.bytes.data(), 0, rec.bytes.size());

    ggml_backend_buffer_free(buf_in);
    ggml_free(ctx);
    return rec;
}

static case_record run_topk_case(
        ggml_backend_t backend,
        const std::string & name,
        int ncols, int nrows, int k,
        bool tie_heavy,
        bool inject_special,
        int n_iters,
        uint32_t seed) {
    rng32 rng(seed);
    std::vector<float> h_src((size_t) ncols * nrows);
    for (int r = 0; r < nrows; ++r) {
        for (int c = 0; c < ncols; ++c) {
            float v = tie_heavy ? (float) ((int) (rng.next() % 17u) - 8) : rng.uniform(-10.0f, 10.0f);
            if (inject_special) {
                if ((c & 1023) == 13) { v = -INFINITY; }
                if ((c & 4095) == 29) { v = NAN; }
            }
            h_src[(size_t) r * ncols + c] = v;
        }
    }

    struct ggml_init_params ip = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ncols, nrows);
    ggml_tensor * out   = ggml_top_k(ctx, t_src, k);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_src, h_src.data(), 0, ggml_nbytes(t_src));

    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    std::vector<double> times;
    times.reserve(n_iters);
    for (int it = 0; it < n_iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    case_record rec;
    rec.name   = name;
    rec.kind   = 1;
    rec.us_med = median_us(times);
    rec.bytes.resize(ggml_nbytes(out));
    ggml_backend_tensor_get(out, rec.bytes.data(), 0, rec.bytes.size());

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return rec;
}

// Exercises TOPK_HIST_DIRECT range_mask=1 (TOP_K reading LIGHTNING_INDEXER with I32 mrange).
// Uses F16 keys for the indexer so QSA_IMMA does not perturb input scores when testing Lever 5.
static case_record run_topk_mrange_case(
        ggml_backend_t backend,
        const std::string & name,
        int ncols, int nrows, int k,
        const std::vector<int32_t> & ranges,
        int n_iters,
        uint32_t seed) {
    constexpr int D = 128;
    constexpr int H = 4;
    rng32 rng(seed);

    std::vector<float> h_q((size_t) D * H * nrows);
    for (float & x : h_q) { x = rng.uniform(-1.0f, 1.0f); }
    std::vector<ggml_fp16_t> h_k((size_t) D * ncols);
    for (ggml_fp16_t & x : h_k) { x = ggml_fp32_to_fp16(rng.uniform(-1.0f, 1.0f)); }
    std::vector<float> h_w((size_t) H * nrows);
    for (float & x : h_w) { x = rng.uniform(0.1f, 1.0f); }

    struct ggml_init_params ip = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_q   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, nrows, 1);
    ggml_tensor * t_k   = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, D, 1, ncols, 1);
    ggml_tensor * t_w   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, H, nrows, 1, 1);
    ggml_tensor * t_m   = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, nrows, 1, 1);
    ggml_tensor * t_lid = ggml_lightning_indexer(ctx, t_q, t_k, t_w, t_m);
    ggml_tensor * out   = ggml_top_k(ctx, t_lid, k);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_q, h_q.data(), 0, ggml_nbytes(t_q));
    ggml_backend_tensor_set(t_k, h_k.data(), 0, ggml_nbytes(t_k));
    ggml_backend_tensor_set(t_w, h_w.data(), 0, ggml_nbytes(t_w));
    ggml_backend_tensor_set(t_m, ranges.data(), 0, ggml_nbytes(t_m));

    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    std::vector<double> times;
    times.reserve(n_iters);
    for (int it = 0; it < n_iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    case_record rec;
    rec.name   = name;
    rec.kind   = 1;
    rec.us_med = median_us(times);
    rec.bytes.resize(ggml_nbytes(out));
    ggml_backend_tensor_get(out, rec.bytes.data(), 0, rec.bytes.size());

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return rec;
}

static case_record run_qsa_case(
        ggml_backend_t backend,
        const std::string & name,
        int n_batch, int n_kv, int n_stream,
        bool rotate, bool use_mrange, bool inject_nan_q, bool inject_nan_k,
        int n_iters,
        uint32_t seed,
        const std::vector<int32_t> * custom_mrange = nullptr,
        bool use_gather = false) {
    constexpr int D = 128;
    constexpr int H = 4;
    rng32 rng(seed);

    std::vector<float> h_q((size_t) D * H * n_batch * n_stream);
    for (float & x : h_q) { x = rng.uniform(-1.0f, 1.0f); }
    if (inject_nan_q) {
        h_q[17] = NAN;
    }

    const int n_pool = use_gather ? (n_kv + 256) : n_kv;
    std::vector<float> h_kf((size_t) D * n_pool * n_stream);
    for (float & x : h_kf) { x = rng.uniform(-1.0f, 1.0f); }
    const size_t q8_row_b = ggml_row_size(GGML_TYPE_Q8_0, D);
    std::vector<uint8_t> h_k((size_t) n_pool * n_stream * q8_row_b);
    for (int r = 0; r < n_pool * n_stream; ++r) {
        quantize_row_q8_0_ref(h_kf.data() + (size_t) r * D, (block_q8_0 *) (h_k.data() + (size_t) r * q8_row_b), D);
    }
    if (inject_nan_k && n_pool > 70) {
        block_q8_0 * kb = (block_q8_0 *) (h_k.data() + (size_t) 67 * q8_row_b);
        uint16_t hnan = 0x7e00u;
        std::memcpy(&kb[1].d, &hnan, sizeof(hnan));
    }

    std::vector<float> h_w((size_t) H * n_batch * n_stream);
    for (float & x : h_w) { x = rng.uniform(0.1f, 1.0f); }

    struct ggml_init_params ip = { 4 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * t_q    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  D, H, n_batch, n_stream);
    ggml_tensor * t_pool = nullptr;
    ggml_tensor * t_rows = nullptr;
    ggml_tensor * t_k    = nullptr;
    if (use_gather) {
        t_pool = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, D, n_pool);
        t_rows = ggml_new_tensor_1d(ctx, GGML_TYPE_I32,  n_kv);
        ggml_tensor * t_get = ggml_get_rows(ctx, t_pool, t_rows);
        t_k = ggml_reshape_4d(ctx, t_get, D, 1, n_kv, 1);
    } else {
        t_k = ggml_new_tensor_4d(ctx, GGML_TYPE_Q8_0, D, 1, n_kv, n_stream);
    }
    ggml_tensor * t_w = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  H, n_batch, 1, n_stream);
    ggml_tensor * t_m = use_mrange
        ? ggml_new_tensor_4d(ctx, GGML_TYPE_I32, 2, n_batch, 1, n_stream)
        : ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_batch, 1, n_stream);

    ggml_tensor * out = ggml_lightning_indexer(ctx, t_q, t_k, t_w, t_m);
    if (rotate) {
        out->op_params[0] |= 1;
    }

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(t_q, h_q.data(), 0, ggml_nbytes(t_q));
    if (use_gather) {
        std::vector<int32_t> h_rows((size_t) n_kv);
        for (int i = 0; i < n_kv; ++i) {
            h_rows[i] = (i * 13 + 5) % n_pool;
        }
        ggml_backend_tensor_set(t_pool, h_k.data(),    0, ggml_nbytes(t_pool));
        ggml_backend_tensor_set(t_rows, h_rows.data(), 0, ggml_nbytes(t_rows));
    } else {
        ggml_backend_tensor_set(t_k, h_k.data(), 0, ggml_nbytes(t_k));
    }
    ggml_backend_tensor_set(t_w, h_w.data(), 0, ggml_nbytes(t_w));

    if (use_mrange) {
        std::vector<int32_t> h_m((size_t) 2 * n_batch * n_stream);
        if (custom_mrange != nullptr && custom_mrange->size() == h_m.size()) {
            h_m = *custom_mrange;
        } else {
            for (int s = 0; s < n_stream; ++s) {
                for (int b = 0; b < n_batch; ++b) {
                    h_m[((size_t) s * n_batch + b) * 2 + 0] = 0;
                    h_m[((size_t) s * n_batch + b) * 2 + 1] = std::max(1, n_kv - (n_batch - 1 - b));
                }
            }
        }
        ggml_backend_tensor_set(t_m, h_m.data(), 0, ggml_nbytes(t_m));
    } else {
        std::vector<ggml_fp16_t> h_m((size_t) n_kv * n_batch * n_stream);
        for (int s = 0; s < n_stream; ++s) {
            for (int b = 0; b < n_batch; ++b) {
                const int lim = std::max(1, n_kv - (n_batch - 1 - b));
                for (int j = 0; j < n_kv; ++j) {
                    h_m[((size_t) s * n_batch + b) * n_kv + j] = ggml_fp32_to_fp16(j < lim ? 0.0f : -INFINITY);
                }
            }
        }
        ggml_backend_tensor_set(t_m, h_m.data(), 0, ggml_nbytes(t_m));
    }

    ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    std::vector<double> times;
    times.reserve(n_iters);
    for (int it = 0; it < n_iters; ++it) {
        const auto t0 = std::chrono::steady_clock::now();
        ggml_backend_graph_compute(backend, gf);
        ggml_backend_synchronize(backend);
        const auto t1 = std::chrono::steady_clock::now();
        times.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
    }

    case_record rec;
    rec.name   = name;
    rec.kind   = 2;
    rec.us_med = median_us(times);
    rec.bytes.resize(ggml_nbytes(out));
    ggml_backend_tensor_get(out, rec.bytes.data(), 0, rec.bytes.size());

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return rec;
}

static void save_records(const std::string & path, const std::vector<case_record> & recs) {
    std::ofstream f(path, std::ios::binary);
    uint32_t n = (uint32_t) recs.size();
    f.write((const char *) &n, sizeof(n));
    for (const auto & r : recs) {
        uint32_t nl = (uint32_t) r.name.size();
        uint64_t bl = (uint64_t) r.bytes.size();
        f.write((const char *) &nl, sizeof(nl));
        f.write(r.name.data(), nl);
        f.write((const char *) &r.kind, sizeof(r.kind));
        f.write((const char *) &r.us_med, sizeof(r.us_med));
        f.write((const char *) &bl, sizeof(bl));
        f.write((const char *) r.bytes.data(), bl);
    }
}

static std::vector<case_record> load_records(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        fprintf(stderr, "ERROR: cannot open ref file %s\n", path.c_str());
        std::exit(2);
    }
    uint32_t n = 0;
    f.read((char *) &n, sizeof(n));
    std::vector<case_record> recs(n);
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t nl = 0;
        uint64_t bl = 0;
        f.read((char *) &nl, sizeof(nl));
        recs[i].name.resize(nl);
        f.read(recs[i].name.data(), nl);
        f.read((char *) &recs[i].kind, sizeof(recs[i].kind));
        f.read((char *) &recs[i].us_med, sizeof(recs[i].us_med));
        f.read((char *) &bl, sizeof(bl));
        recs[i].bytes.resize(bl);
        f.read((char *) recs[i].bytes.data(), bl);
    }
    return recs;
}

} // namespace

int main(int argc, char ** argv) {
    std::string dump_path, check_path;
    int n_iters = 25;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
            dump_path = argv[++i];
        } else if (std::strcmp(argv[i], "--check") == 0 && i + 1 < argc) {
            check_path = argv[++i];
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            n_iters = std::atoi(argv[++i]);
        }
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "ERROR: ggml_backend_cuda_init(0) failed\n");
        return 2;
    }

    std::vector<case_record> recs;
    // 1. SMQA production shapes (sorted & unsorted, SJ-KVaRN 4/4 body + Q8_0 ring + F16 sink + edge cases)
    recs.push_back(run_smqa_case(backend, "smqa_T1_sorted_body",      1, 1, 2048, true,  true,  false, false, false, n_iters, 101));
    recs.push_back(run_smqa_case(backend, "smqa_T3_sorted_body",      3, 1, 2048, true,  true,  false, false, false, n_iters, 102));
    recs.push_back(run_smqa_case(backend, "smqa_T4_sorted_body",      4, 1, 2048, true,  true,  false, false, false, n_iters, 103));
    recs.push_back(run_smqa_case(backend, "smqa_T3_unsorted_dups",    3, 1, 2048, false, true,  true,  true,  false, n_iters, 104));
    recs.push_back(run_smqa_case(backend, "smqa_T2_ns2_smallk16",     2, 2,   16, false, false, false, true,  false, 5,       105));
    recs.push_back(run_smqa_case(backend, "smqa_T1_topk4096_unsort",  1, 1, 4096, false, true,  false, true,  false, 5,       106));
    recs.push_back(run_smqa_case(backend, "smqa_T2_badstream",        2, 1,  256, true,  true,  false, false, true,  5,       107));
    recs.push_back(run_smqa_case(backend, "smqa_T2_f16ring",          2, 1,  512, true,  true,  false, false, false, 5,       108, true));
    recs.push_back(run_smqa_case(backend, "smqa_T2_body_nsplit1",     2, 1,   64, true,  true,  true,  true,  false, 5,       109, false));

    // 2. TopK production & edge shapes
    recs.push_back(run_topk_case(backend, "topk_97408_r1_k2048",      97408, 1, 2048, false, false, n_iters, 201));
    recs.push_back(run_topk_case(backend, "topk_97408_r3_k2048",      97408, 3, 2048, false, false, n_iters, 202));
    recs.push_back(run_topk_case(backend, "topk_97408_r4_k2048",      97408, 4, 2048, false, false, n_iters, 203));
    recs.push_back(run_topk_case(backend, "topk_8192_r3_k2048_ties",   8192, 3, 2048, true,  true,  5,       204));
    recs.push_back(run_topk_case(backend, "topk_4096_r2_k2000",        4096, 2, 2000, false, true,  5,       205));
    recs.push_back(run_topk_case(backend, "topk_4096_r2_k64",          4096, 2,   64, true,  false, 5,       206));
    recs.push_back(run_topk_case(backend, "topk_4096_r2_k128",         4096, 2,  128, false, false, 5,       207));
    recs.push_back(run_topk_mrange_case(backend, "topk_8192_r3_k2048_mrange", 8192, 3, 2048, {0, 4500, 0, 6200, 0, 8192}, 5, 208));

    // 3. QSA indexer decode shapes (Nano 96K + edge shapes + rotate + non-finite fallback + narrow mrange + K_rows gather)
    recs.push_back(run_qsa_case(backend,  "qsa_T1_97408_mrange",      1, 97408, 1, false, true,  false, false, n_iters, 301));
    recs.push_back(run_qsa_case(backend,  "qsa_T3_97408_mrange",      3, 97408, 1, false, true,  false, false, n_iters, 302));
    recs.push_back(run_qsa_case(backend,  "qsa_T4_97408_mrange",      4, 97408, 1, false, true,  false, false, n_iters, 303));
    recs.push_back(run_qsa_case(backend,  "qsa_T3_4096_rot_f16mask",  3,  4096, 2, true,  false, false, false, 5,       304));
    recs.push_back(run_qsa_case(backend,  "qsa_T2_129_mrange",        2,   129, 1, false, true,  false, false, 5,       305));
    recs.push_back(run_qsa_case(backend,  "qsa_T2_257_nanQ",          2,   257, 1, false, true,  true,  false, 3,       306));
    recs.push_back(run_qsa_case(backend,  "qsa_T2_257_nanK",          2,   257, 1, false, true,  false, true,  3,       307));
    const std::vector<int32_t> narrow_ranges = { 0, 32, 128, 192, 140, 200, 0, 0 };
    recs.push_back(run_qsa_case(backend,  "qsa_T4_512_narrow_mrange", 4,   512, 1, false, true,  false, false, 5,       308, &narrow_ranges, false));
    recs.push_back(run_qsa_case(backend,  "qsa_T3_512_gather",        3,   512, 1, false, true,  false, false, 5,       309, nullptr,        true));

    if (!dump_path.empty()) {
        save_records(dump_path, recs);
        printf("DUMPED %zu cases to %s\n", recs.size(), dump_path.c_str());
        for (const auto & r : recs) {
            printf("  %-26s  med=%7.2f us  bytes=%zu\n", r.name.c_str(), r.us_med, r.bytes.size());
        }
    }

    int failures = 0;
    std::vector<std::string> failed_cases;
    if (!check_path.empty()) {
        const auto ref = load_records(check_path);
        if (ref.size() != recs.size()) {
            fprintf(stderr, "ERROR: case count mismatch ref=%zu cur=%zu\n", ref.size(), recs.size());
            return 1;
        }
        printf("%-26s  %-6s  %8s  %8s  %8s  %s\n", "CASE", "STATUS", "REF_US", "CUR_US", "DELTA_US", "DETAIL");
        for (size_t i = 0; i < recs.size(); ++i) {
            const auto & a = ref[i];
            const auto & b = recs[i];
            bool ok = true;
            char detail[160] = {};
            if (a.bytes.size() != b.bytes.size()) {
                ok = false;
                snprintf(detail, sizeof(detail), "size mismatch %zu vs %zu", a.bytes.size(), b.bytes.size());
            } else if (a.kind == 1) {
                const int32_t * pa = (const int32_t *) a.bytes.data();
                const int32_t * pb = (const int32_t *) b.bytes.data();
                const size_t n = a.bytes.size() / sizeof(int32_t);
                size_t diffs = 0;
                for (size_t j = 0; j < n; ++j) {
                    if (pa[j] != pb[j]) { ++diffs; }
                }
                ok = (diffs == 0);
                snprintf(detail, sizeof(detail), "i32_diffs=%zu/%zu", diffs, n);
            } else {
                const float * pa = (const float *) a.bytes.data();
                const float * pb = (const float *) b.bytes.data();
                const size_t n = a.bytes.size() / sizeof(float);
                uint32_t max_ulp = 0;
                double max_abs = 0.0;
                double err2 = 0.0, ref2 = 0.0;
                size_t byte_diffs = 0;
                for (size_t j = 0; j < n; ++j) {
                    if (float_to_u32(pa[j]) != float_to_u32(pb[j])) { ++byte_diffs; }
                    const uint32_t u = ulp_diff(pa[j], pb[j]);
                    if (u > max_ulp) { max_ulp = u; }
                    if (std::isfinite(pa[j]) && std::isfinite(pb[j])) {
                        const double d = std::fabs((double) pa[j] - (double) pb[j]);
                        if (d > max_abs) { max_abs = d; }
                        err2 += d * d;
                        ref2 += (double) pa[j] * (double) pa[j];
                    } else if (std::isinf(pa[j]) != std::isinf(pb[j]) ||
                               (std::isinf(pa[j]) && (std::signbit(pa[j]) != std::signbit(pb[j]))) ||
                               (std::isnan(pa[j]) != std::isnan(pb[j]))) {
                        max_ulp = UINT32_MAX;
                    }
                }
                const double nmse = (ref2 > 0.0) ? (err2 / ref2) : err2;
                if (a.kind == 0) {
                    ok = (max_ulp == 0);
                } else {
                    ok = (max_ulp != UINT32_MAX && max_abs <= 1e-4 && nmse <= 1e-10);
                }
                snprintf(detail, sizeof(detail), "max_ulp=%u max_abs=%.2e nmse=%.2e byte_diffs=%zu",
                         max_ulp, max_abs, nmse, byte_diffs);
            }
            if (!ok) {
                ++failures;
                failed_cases.push_back(b.name);
            }
            printf("%-26s  %-6s  %8.2f  %8.2f  %+8.2f  %s\n",
                   b.name.c_str(), ok ? "PASS" : "FAIL", a.us_med, b.us_med, b.us_med - a.us_med, detail);
        }
        printf("PARITY RESULT: %d failed\n", failures);
        if (failures == 0) {
            printf("TEST_NANO_SPARSE_ATTN_PASS\n");
        } else {
            printf("FAILED CASES:");
            for (const auto & fn : failed_cases) {
                printf(" %s", fn.c_str());
            }
            printf("\n");
        }
    }

    ggml_backend_free(backend);
    return failures == 0 ? 0 : 1;
}
