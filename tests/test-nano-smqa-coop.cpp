// CUDA numerical parity & stress test for cooperative SMEM MQA KV tile sharing (GGML_OP_SPARSE_MQA).
//
// Tests real SJ-KVaRN 4/4 sealed body records (G=128, D=256, H=16) + F16/Q8_0 ring + F16 sink
// against an exact FP64 CPU reference (using ggml_sj_kvarn::decode_k_row / decode_v_row) across:
//   - T = 1, 2, 4, 8 (decode & speculative verify)
//   - ns = 1, 2, 4 (1u / 2u / 4u multi-stream)
//   - L = 1024, 8192, 32768, 98304 (up to 100K depth with page-table indirection)
//   - high pick overlap (~90% shared across T queries), disjoint picks, duplicate picks,
//     pure sealed-only splits, mixed sealed+ring+sink, empty causal picks, and bad page-table entries.
//
// Exits 77 (CTest skip) if no CUDA device is available.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "../ggml/src/ggml-sjkvarn.h"
#include "../ggml/src/ggml-sparse-mqa.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

constexpr int D = 256;
constexpr int H = 16;
constexpr int G = 128;

struct test_case {
    const char * name;
    int          T;
    int          ns;
    int          L;           // total logical KV length (S + n_groups * G + n_ring)
    int          S;           // sink rows
    int          n_ring;      // unsealed ring rows
    int          cap;         // ring capacity
    int          topk;
    ggml_type    ring_type;
    bool         f16_sink;
    bool         sealed_only_picks;
    bool         high_overlap;
    bool         inject_dups;
    bool         inject_bad_rec;
    bool         zero_causal;
};

static void compute_cpu_ref(
        const std::vector<float> & q,
        const std::vector<uint8_t> & k_ring,
        const std::vector<uint8_t> & v_ring,
        const std::vector<uint8_t> & body,
        const std::vector<int32_t> & idx,
        const std::vector<int32_t> & desc,
        int desc_len,
        int T, int ns, int topk,
        ggml_type ring_type,
        size_t kv_row_bytes,
        int k_rows,
        int n_rec,
        const ggml_sj_kvarn::layout & lay,
        float scale,
        std::vector<float> & out_ref) {
    out_ref.assign(static_cast<size_t>(ns) * T * H * D, 0.0f);
    const size_t stream_kv_bytes = static_cast<size_t>(k_rows) * kv_row_bytes;

    auto decode_ring = [&](const uint8_t * ptr, ggml_type t, float * dst) {
        if (t == GGML_TYPE_F16) {
            const ggml_fp16_t * h = reinterpret_cast<const ggml_fp16_t *>(ptr);
            for (int d = 0; d < D; ++d) {
                dst[d] = ggml_fp16_to_fp32(h[d]);
            }
        } else {
            // Q8_0: 8 blocks of 32 elements (34 bytes/block)
            for (int b = 0; b < D / 32; ++b) {
                const uint8_t * blk = ptr + static_cast<size_t>(b) * 34;
                ggml_fp16_t dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const float d_scale = ggml_fp16_to_fp32(dh);
                const int8_t * qs = reinterpret_cast<const int8_t *>(blk + 2);
                for (int i = 0; i < 32; ++i) {
                    dst[b * 32 + i] = d_scale * static_cast<float>(qs[i]);
                }
            }
        }
    };

    std::vector<float> kr(D), vr(D);
    std::vector<int32_t> picks;
    picks.reserve(static_cast<size_t>(topk));

    for (int s = 0; s < ns; ++s) {
        const int32_t * dd = desc.data() + static_cast<size_t>(s) * desc_len;
        const int S          = dd[GGML_SJKVARN_DESC_S];
        const int cap        = dd[GGML_SJKVARN_DESC_CAP];
        const int B          = dd[GGML_SJKVARN_DESC_B];
        const int N          = dd[GGML_SJKVARN_DESC_N];
        const int qpos0      = dd[GGML_SJKVARN_DESC_QPOS0];
        const int has_table  = dd[GGML_SJKVARN_DESC_TABLE];
        const bool f16_sink  = dd[GGML_SJKVARN_DESC_SINK_TYPE] == GGML_TYPE_F16;

        const uint8_t * ks = k_ring.data() + static_cast<size_t>(s) * stream_kv_bytes;
        const uint8_t * vs = v_ring.data() + static_cast<size_t>(s) * stream_kv_bytes;

        for (int t = 0; t < T; ++t) {
            const int64_t lim = std::min<int64_t>(N, static_cast<int64_t>(qpos0) + t + 1);
            picks.clear();
            const int32_t * pi = idx.data() + (static_cast<size_t>(s) * T + t) * topk;
            for (int i = 0; i < topk; ++i) {
                const int32_t p = pi[i];
                if (p >= 0 && p < lim) {
                    picks.push_back(p);
                }
            }
            std::sort(picks.begin(), picks.end());
            picks.erase(std::unique(picks.begin(), picks.end()), picks.end());

            std::vector<double> acc(static_cast<size_t>(H) * D, 0.0);
            std::vector<double> m_run(H, -INFINITY);
            std::vector<double> l_run(H, 0.0);

            for (int32_t p : picks) {
                if (p >= S && p < B) {
                    const int g  = (p - S) / G;
                    const int tk = (p - S) - g * G;
                    const int rec_i = has_table ? dd[GGML_SJKVARN_DESC_N_ENTRIES + g] : g;
                    if (rec_i < 0 || rec_i >= n_rec) {
                        continue;
                    }
                    const uint8_t * rec = body.data() + static_cast<size_t>(rec_i) * lay.bytes;
                    ggml_sj_kvarn::decode_k_row(rec, lay, tk, kr.data());
                    ggml_sj_kvarn::decode_v_row(rec, lay, tk, vr.data());
                } else {
                    const bool use_f16_sink = (p < S) && f16_sink;
                    const int r_row = (p < S) ? p : (S + (p - S) % cap);
                    const uint8_t * kptr = use_f16_sink
                        ? (ks + static_cast<size_t>(S + cap) * kv_row_bytes + static_cast<size_t>(p) * D * sizeof(ggml_fp16_t))
                        : (ks + static_cast<size_t>(r_row) * kv_row_bytes);
                    const uint8_t * vptr = use_f16_sink
                        ? (vs + static_cast<size_t>(S + cap) * kv_row_bytes + static_cast<size_t>(p) * D * sizeof(ggml_fp16_t))
                        : (vs + static_cast<size_t>(r_row) * kv_row_bytes);
                    const ggml_type rt = use_f16_sink ? GGML_TYPE_F16 : ring_type;
                    decode_ring(kptr, rt, kr.data());
                    decode_ring(vptr, rt, vr.data());
                }

                for (int h = 0; h < H; ++h) {
                    const float * qh = q.data() + ((static_cast<size_t>(s) * T + t) * H + h) * D;
                    double dot = 0.0;
                    for (int d = 0; d < D; ++d) {
                        dot += static_cast<double>(qh[d]) * static_cast<double>(kr[d]);
                    }
                    const double score = dot * static_cast<double>(scale);
                    const double m_new = std::max(m_run[h], score);
                    const double alpha = (m_run[h] == -INFINITY) ? 0.0 : std::exp(m_run[h] - m_new);
                    const double w     = std::exp(score - m_new);
                    l_run[h] = l_run[h] * alpha + w;
                    m_run[h] = m_new;
                    double * ah = acc.data() + static_cast<size_t>(h) * D;
                    for (int d = 0; d < D; ++d) {
                        ah[d] = ah[d] * alpha + w * static_cast<double>(vr[d]);
                    }
                }
            }

            for (int h = 0; h < H; ++h) {
                float * dst_h = out_ref.data() + ((static_cast<size_t>(s) * T + t) * H + h) * D;
                const double inv = (l_run[h] > 0.0) ? (1.0 / l_run[h]) : 0.0;
                const double * ah = acc.data() + static_cast<size_t>(h) * D;
                for (int d = 0; d < D; ++d) {
                    dst_h[d] = static_cast<float>(ah[d] * inv);
                }
            }
        }
    }
}

static bool run_case(
        ggml_backend_t backend,
        const test_case & tc,
        const std::vector<uint8_t> & shared_body_pool,
        int n_pool_recs,
        const ggml_sj_kvarn::layout & lay,
        std::mt19937 & rng) {
    const int n_groups = (tc.L - tc.S - tc.n_ring) / G;
    const int B        = tc.S + n_groups * G;
    const int N        = B + tc.n_ring;
    const size_t kv_row_bytes = ggml_row_size(tc.ring_type, D);
    const int extra_sink_rows = (tc.S > 0 && tc.f16_sink)
        ? static_cast<int>((static_cast<size_t>(tc.S) * D * sizeof(ggml_fp16_t) + kv_row_bytes - 1) / kv_row_bytes)
        : 0;
    const int k_rows   = tc.S + tc.cap + extra_sink_rows;
    const int desc_len = GGML_SJKVARN_DESC_N_ENTRIES + std::max(1, n_groups);
    const float scale  = 1.0f / std::sqrt(static_cast<float>(D));

    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);

    std::vector<float> q(static_cast<size_t>(tc.ns) * tc.T * H * D);
    for (float & v : q) {
        v = udist(rng) * 0.45f;
    }

    const size_t stream_kv_bytes = static_cast<size_t>(k_rows) * kv_row_bytes;
    std::vector<uint8_t> k_ring(static_cast<size_t>(tc.ns) * stream_kv_bytes, 0);
    std::vector<uint8_t> v_ring(static_cast<size_t>(tc.ns) * stream_kv_bytes, 0);

    std::vector<float> tmp_f(D);
    for (int s = 0; s < tc.ns; ++s) {
        uint8_t * ks = k_ring.data() + static_cast<size_t>(s) * stream_kv_bytes;
        uint8_t * vs = v_ring.data() + static_cast<size_t>(s) * stream_kv_bytes;
        for (int r = 0; r < tc.S + tc.cap; ++r) {
            for (int d = 0; d < D; ++d) tmp_f[d] = udist(rng) * 0.5f;
            ggml_quantize_chunk(tc.ring_type, tmp_f.data(), ks + static_cast<size_t>(r) * kv_row_bytes, 0, 1, D, nullptr);
            for (int d = 0; d < D; ++d) tmp_f[d] = udist(rng) * 0.5f;
            ggml_quantize_chunk(tc.ring_type, tmp_f.data(), vs + static_cast<size_t>(r) * kv_row_bytes, 0, 1, D, nullptr);
        }
        if (tc.S > 0 && tc.f16_sink) {
            ggml_fp16_t * sk = reinterpret_cast<ggml_fp16_t *>(ks + static_cast<size_t>(tc.S + tc.cap) * kv_row_bytes);
            ggml_fp16_t * sv = reinterpret_cast<ggml_fp16_t *>(vs + static_cast<size_t>(tc.S + tc.cap) * kv_row_bytes);
            for (int p = 0; p < tc.S * D; ++p) {
                sk[p] = ggml_fp32_to_fp16(udist(rng) * 0.5f);
                sv[p] = ggml_fp32_to_fp16(udist(rng) * 0.5f);
            }
        }
    }

    std::vector<int32_t> desc(static_cast<size_t>(tc.ns) * desc_len, 0);
    for (int s = 0; s < tc.ns; ++s) {
        int32_t * dd = desc.data() + static_cast<size_t>(s) * desc_len;
        dd[GGML_SJKVARN_DESC_S]         = tc.S;
        dd[GGML_SJKVARN_DESC_CAP]       = tc.cap;
        dd[GGML_SJKVARN_DESC_B]         = B;
        dd[GGML_SJKVARN_DESC_N]         = N;
        dd[GGML_SJKVARN_DESC_G]         = G;
        dd[GGML_SJKVARN_DESC_D]         = D;
        dd[GGML_SJKVARN_DESC_BODY_TYPE] = 0;
        dd[GGML_SJKVARN_DESC_RECBYTES]  = static_cast<int32_t>(lay.bytes);
        dd[GGML_SJKVARN_DESC_TABLE]     = 1;
        dd[GGML_SJKVARN_DESC_QPOS0]     = tc.zero_causal ? -10 : (N - tc.T);
        dd[GGML_SJKVARN_DESC_SINK_TYPE] = tc.f16_sink ? GGML_TYPE_F16 : tc.ring_type;
        for (int g = 0; g < n_groups; ++g) {
            int32_t rec_id = (g * 7 + s * 3) % n_pool_recs;
            if (tc.inject_bad_rec && g == 1) {
                rec_id = n_pool_recs + 5; // invalid page-table entry: must be safely ignored
            }
            dd[GGML_SJKVARN_DESC_N_ENTRIES + g] = rec_id;
        }
    }

    std::vector<int32_t> idx(static_cast<size_t>(tc.ns) * tc.T * tc.topk, -1);
    const int pick_lo = tc.sealed_only_picks ? tc.S : 0;
    const int pick_hi = tc.sealed_only_picks ? (B - 1) : (N - 1);
    std::uniform_int_distribution<int32_t> pdist(pick_lo, std::max(pick_lo, pick_hi));

    for (int s = 0; s < tc.ns; ++s) {
        std::vector<int32_t> shared_base(static_cast<size_t>(tc.topk));
        for (int i = 0; i < tc.topk; ++i) {
            shared_base[i] = pdist(rng);
        }
        if (tc.inject_bad_rec && n_groups > 1 && tc.topk >= 4) {
            shared_base[0] = tc.S + G + 5; // inside bad group g=1
        }
        std::sort(shared_base.begin(), shared_base.end());

        for (int t = 0; t < tc.T; ++t) {
            int32_t * row = idx.data() + (static_cast<size_t>(s) * tc.T + t) * tc.topk;
            if (tc.high_overlap) {
                for (int i = 0; i < tc.topk; ++i) {
                    row[i] = ((i + t) % 10 == 0) ? pdist(rng) : shared_base[i];
                }
            } else {
                for (int i = 0; i < tc.topk; ++i) {
                    row[i] = pdist(rng);
                }
            }
            if (tc.inject_dups && tc.topk >= 8) {
                row[1] = row[0];
                row[3] = row[2];
                row[5] = row[4];
            }
            // Deliberately keep unsorted on half the queries to test sort fallback + fast path
            if ((t & 1) == 0) {
                std::sort(row, row + tc.topk);
            }
        }
    }

    // Build ggml graph with GGML_OP_SPARSE_MQA
    struct ggml_init_params gparams = {
        /* .mem_size   = */ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(gparams);

    struct ggml_tensor * tq    = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, D, H, tc.T, tc.ns);
    struct ggml_tensor * tk    = ggml_new_tensor_4d(ctx, tc.ring_type, D, k_rows, 1, tc.ns);
    struct ggml_tensor * tv    = ggml_new_tensor_4d(ctx, tc.ring_type, D, k_rows, 1, tc.ns);
    struct ggml_tensor * tidx  = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, tc.topk, tc.T, 1, tc.ns);
    struct ggml_tensor * tdesc = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, desc_len, tc.ns);
    struct ggml_tensor * tbody = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, static_cast<int64_t>(shared_body_pool.size()));

    struct ggml_tensor * op = ggml_sparse_mqa(ctx, tq, tk, tv, tidx, tdesc, scale);
    ggml_sparse_mqa_set_sj_kvarn(op, tbody, 4, 4, G);

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, op);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        std::fprintf(stderr, "FAIL [%s]: backend alloc failed\n", tc.name);
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(tq,    q.data(),                0, ggml_nbytes(tq));
    ggml_backend_tensor_set(tk,    k_ring.data(),           0, ggml_nbytes(tk));
    ggml_backend_tensor_set(tv,    v_ring.data(),           0, ggml_nbytes(tv));
    ggml_backend_tensor_set(tidx,  idx.data(),              0, ggml_nbytes(tidx));
    ggml_backend_tensor_set(tdesc, desc.data(),             0, ggml_nbytes(tdesc));
    ggml_backend_tensor_set(tbody, shared_body_pool.data(), 0, ggml_nbytes(tbody));

    // Warmup + timed run
    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "FAIL [%s]: graph compute failed\n", tc.name);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }
    ggml_backend_synchronize(backend);

    const int n_iters = 5;
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < n_iters; ++it) {
        ggml_backend_graph_compute(backend, gf);
    }
    ggml_backend_synchronize(backend);
    const auto t1 = std::chrono::steady_clock::now();
    const double avg_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / n_iters;

    std::vector<float> out_gpu(static_cast<size_t>(tc.ns) * tc.T * H * D);
    ggml_backend_tensor_get(op, out_gpu.data(), 0, ggml_nbytes(op));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    std::vector<float> out_ref;
    compute_cpu_ref(
        q, k_ring, v_ring, shared_body_pool, idx, desc, desc_len,
        tc.T, tc.ns, tc.topk, tc.ring_type, kv_row_bytes, k_rows,
        n_pool_recs, lay, scale, out_ref);

    float max_abs = 0.0f;
    int   n_nan   = 0;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        if (!std::isfinite(out_gpu[i])) {
            ++n_nan;
            continue;
        }
        const float err = std::fabs(out_gpu[i] - out_ref[i]);
        if (err > max_abs) {
            max_abs = err;
        }
    }

    const bool ok = (n_nan == 0) && (max_abs < 1e-4f);
    std::printf("[%s] %-28s T=%d ns=%d L=%5d topk=%4d max_abs_err=%.3e avg_us=%.1f\n",
            ok ? "PASS" : "FAIL", tc.name, tc.T, tc.ns, tc.L, tc.topk, max_abs, avg_us);
    return ok;
}

} // namespace

int main() {
    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (backend == nullptr) {
        std::printf("test-nano-smqa-coop: skipped (no CUDA device)\n");
        return 77;
    }

    const ggml_sj_kvarn::layout lay = ggml_sj_kvarn::make_layout(D, G, 4, 4);
    const int n_pool_recs = 16;
    std::vector<uint8_t> body_pool(static_cast<size_t>(n_pool_recs) * lay.bytes, 0);

    std::mt19937 rng(20261225u);
    std::uniform_real_distribution<float> udist(-1.0f, 1.0f);
    std::vector<ggml_fp16_t> kh(static_cast<size_t>(G) * D);
    std::vector<ggml_fp16_t> vh(static_cast<size_t>(G) * D);
    for (int r = 0; r < n_pool_recs; ++r) {
        for (size_t i = 0; i < kh.size(); ++i) {
            kh[i] = ggml_fp32_to_fp16(udist(rng) * 0.6f);
            vh[i] = ggml_fp32_to_fp16(udist(rng) * 0.6f);
        }
        ggml_sj_kvarn::seal_group(
            kh.data(), vh.data(), D, lay, /*iters=*/ 2,
            body_pool.data() + static_cast<size_t>(r) * lay.bytes, /*trellis_body=*/ false);
    }

    const std::vector<test_case> cases = {
        // Core sweep: T = 1, 2, 4, 8 across L = 1024..98304 (100K depth)
        {"T1_L1024_f16",        1, 1,  1024, 16,  112, 256,  512, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"T2_L1024_f16",        2, 1,  1024, 16,  112, 256,  512, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"T4_L8192_f16",        4, 1,  8192, 16,  112, 256, 1024, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"T8_L32768_f16",       8, 1, 32768, 16,  112, 256, 2048, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"T1_L98304_100k",      1, 1, 98304, 16,  112, 256, 2048, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"T2_L98304_100k",      2, 1, 98304, 16,  112, 256, 2048, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"T4_L98304_100k",      4, 1, 98304, 16,  112, 256, 2048, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"T8_L98304_100k",      8, 1, 98304, 16,  112, 256, 2048, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        // Multi-user streams (2u & 4u at 100K depth)
        {"2u_T4_L98304_100k",   4, 2, 98304, 16,  112, 256, 2048, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"4u_T2_L98304_100k",   2, 4, 98304, 16,  112, 256, 2048, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        {"4u_T1_L98304_100k",   1, 4, 98304, 16,  112, 256, 2048, GGML_TYPE_F16,  true,  false, true,  false, false, false},
        // Pure sealed-body fast path + Q8_0 ring + edge cases
        {"T4_L32768_sealed",    4, 1, 32768, 16,  112, 256, 2048, GGML_TYPE_Q8_0, false, true,  true,  false, false, false},
        {"T1_L32768_sealed",    1, 1, 32768, 16,  112, 256, 2048, GGML_TYPE_Q8_0, false, true,  true,  false, false, false},
        {"T4_disjoint_dups",    4, 2,  8192, 16,  112, 256,  512, GGML_TYPE_Q8_0, true,  false, false, true,  false, false},
        {"T8_bad_rec_skip",     8, 1,  4096, 16,  112, 256,  256, GGML_TYPE_F16,  true,  false, true,  true,  true,  false},
        {"T4_zero_causal",      4, 2,  1024, 16,  112, 256,  128, GGML_TYPE_F16,  true,  false, true,  false, false, true},
    };

    int n_fail = 0;
    for (const auto & tc : cases) {
        if (!run_case(backend, tc, body_pool, n_pool_recs, lay, rng)) {
            ++n_fail;
        }
    }

    ggml_backend_free(backend);
    if (n_fail > 0) {
        std::fprintf(stderr, "test-nano-smqa-coop: %d case(s) FAILED\n", n_fail);
        return 1;
    }
    std::printf("test-nano-smqa-coop: ALL %zu CASES PASSED\n", cases.size());
    return 0;
}
