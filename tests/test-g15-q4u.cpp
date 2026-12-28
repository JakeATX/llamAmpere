// Unit tests for the 134 B compact Q4U layout, 134 B unpack, native Q4U MMQ prefill,
// and fused prefill activation quantization (skip-F32 safety).

#ifdef GGML_USE_CUDA
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include <cuda_runtime.h>

static constexpr int G15_Q4U_BLK_BYTES = 134;

int  g15_q4u_s4_check_and_pack_raw(const void * src_q4k, void * dst_q4u,
                                   int n_rows, int n_cols, cudaStream_t stream);
void g15_q4u_s4_unpack_raw(const void * src_q4u, void * dst_q4k,
                           int n_rows, int n_cols, cudaStream_t stream);
bool g15_q4u_s4_is_packed(const ggml_tensor * t);
bool g15_q4u_s4_is_compact(const ggml_tensor * t);
void g15_q4u_s4_unpack_q4k(const ggml_tensor * t, void * dst, cudaStream_t stream);
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_failures = 0;

#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: ", __FILE__, __LINE__); \
        std::fprintf(stderr, __VA_ARGS__); \
        std::fprintf(stderr, "\n"); \
        ++g_failures; \
    } \
} while (0)

static void pack_uniform_q4k_scales(uint8_t sc[12], uint8_t s0, uint8_t m0) {
    const uint8_t s_lo = (uint8_t) ((s0 & 63u) | (((s0 & 63u) >> 4) << 6));
    const uint8_t m_lo = (uint8_t) ((m0 & 63u) | (((m0 & 63u) >> 4) << 6));
    const uint8_t s_hi = (uint8_t) ((s0 & 0x0Fu) | ((m0 & 0x0Fu) << 4));
    for (int j = 0; j < 4; ++j) {
        sc[j]     = s_lo;
        sc[j + 4] = m_lo;
        sc[j + 8] = s_hi;
    }
}

static bool unpack_uniform_q4k_scales(const uint8_t sc[12], uint8_t & s0, uint8_t & m0) {
    uint8_t s[8];
    uint8_t m[8];
    for (int j = 0; j < 4; ++j) {
        s[j]     = sc[j] & 63u;
        m[j]     = sc[j + 4] & 63u;
        s[j + 4] = (uint8_t) ((sc[j + 8] & 0x0Fu) | ((sc[j] >> 6) << 4));
        m[j + 4] = (uint8_t) ((sc[j + 8] >> 4) | ((sc[j + 4] >> 6) << 4));
    }
    s0 = s[0];
    m0 = m[0];
    for (int j = 1; j < 8; ++j) {
        if (s[j] != s0 || m[j] != m0) {
            return false;
        }
    }
    return true;
}

static void test_cpu_scale_encoding() {
    for (int s0 = 0; s0 < 64; ++s0) {
        for (int m0 = 0; m0 < 64; ++m0) {
            uint8_t sc[12];
            pack_uniform_q4k_scales(sc, (uint8_t) s0, (uint8_t) m0);
            uint8_t us = 0, um = 0;
            const bool ok = unpack_uniform_q4k_scales(sc, us, um);
            CHECK(ok && us == s0 && um == m0, "scale round-trip failed for s0=%d m0=%d (got ok=%d us=%u um=%u)",
                  s0, m0, (int) ok, us, um);
            if (!ok || us != s0 || um != m0) {
                return;
            }
        }
    }
    // Perturb one sub-block scale and verify non-uniform detection.
    uint8_t sc[12];
    pack_uniform_q4k_scales(sc, 37, 19);
    sc[2] ^= 1u;
    uint8_t us = 0, um = 0;
    CHECK(!unpack_uniform_q4k_scales(sc, us, um), "expected perturbed sub-block scale to fail uniformity check");
}

#ifdef GGML_USE_CUDA

static void set_env_var(const char * name, const char * val) {
#ifdef _WIN32
    _putenv_s(name, val);
#else
    setenv(name, val, 1);
#endif
}

static std::vector<block_q4_K> make_uniform_q4k_matrix(int M, int K, uint32_t seed, bool ud_scales) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> fd(0.001f, 0.04f);
    std::uniform_int_distribution<int> ds(1, 63);
    std::uniform_int_distribution<int> dm(0, 63);
    std::uniform_int_distribution<int> dq(0, 255);

    const int n_units = K / QK_K;
    std::vector<block_q4_K> w((size_t) M * n_units);
    for (size_t i = 0; i < w.size(); ++i) {
        float d_f = fd(rng);
        float m_f = fd(rng) * 0.5f;
        uint8_t s0 = ud_scales ? (uint8_t) ds(rng) : 1u;
        uint8_t m0 = ud_scales ? (uint8_t) dm(rng) : (uint8_t) (i & 63u);
        // Scale down d when s0 is large so dequantized weights stay well-conditioned like real UD checkpoints.
        if (ud_scales) {
            d_f /= (float) s0;
            if (m0 > 0) {
                m_f /= (float) m0;
            }
        }
        w[i].d    = ggml_fp32_to_fp16(d_f);
        w[i].dmin = ggml_fp32_to_fp16(m_f);
        pack_uniform_q4k_scales(w[i].scales, s0, m0);
        for (int b = 0; b < QK_K / 2; ++b) {
            w[i].qs[b] = (uint8_t) dq(rng);
        }
    }
    return w;
}

struct err_stats {
    double max_abs  = 0.0;
    double rel_rmse = 0.0;
    int    n_nan    = 0;
};

static err_stats compare_f32(const std::vector<float> & a, const std::vector<float> & b) {
    err_stats st;
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            st.n_nan++;
            continue;
        }
        const double d = (double) a[i] - (double) b[i];
        st.max_abs = std::max(st.max_abs, std::abs(d));
        sum_sq_err += d * d;
        sum_sq_ref += (double) b[i] * (double) b[i];
    }
    st.rel_rmse = (sum_sq_ref > 0.0) ? std::sqrt(sum_sq_err / sum_sq_ref) : std::sqrt(sum_sq_err);
    return st;
}

static bool cuda_is_ampere_or_ada() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        return false;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        return false;
    }
    const int cc = prop.major * 100 + prop.minor * 10;
    return cc >= 800 && cc < 900;
}

static void test_gpu_134b_pack_unpack_roundtrip() {
    // 64 rows x 16384 cols = 4096 Q4_K blocks: cover every (s0, m0) in [0..63] x [0..63],
    // including UD-style scales where fp16(d * s0) loses mantissa bits.
    constexpr int M = 64;
    constexpr int K = 16384;
    constexpr int n_units = K / QK_K;
    const size_t n_blocks = (size_t) M * n_units;
    CHECK(n_blocks == 4096, "expected 4096 blocks");

    std::mt19937 rng(134001);
    std::uniform_int_distribution<int> dq(0, 255);
    std::vector<block_q4_K> src(n_blocks);
    int n_inexact_f16 = 0;
    for (size_t i = 0; i < n_blocks; ++i) {
        const uint8_t s0 = (uint8_t) (i & 63u);
        const uint8_t m0 = (uint8_t) ((i >> 6) & 63u);
        const float d_f  = 0.003173828125f + (float) (i % 17) * 0.00071f;
        const float dm_f = 0.001953125f    + (float) (i % 13) * 0.00053f;
        src[i].d    = ggml_fp32_to_fp16(d_f);
        src[i].dmin = ggml_fp32_to_fp16(dm_f);
        const float d_s0 = ggml_fp16_to_fp32(src[i].d) * (float) s0;
        if (ggml_fp16_to_fp32(ggml_fp32_to_fp16(d_s0)) != d_s0) {
            ++n_inexact_f16;
        }
        pack_uniform_q4k_scales(src[i].scales, s0, m0);
        for (int b = 0; b < QK_K / 2; ++b) {
            src[i].qs[b] = (uint8_t) dq(rng);
        }
    }
    CHECK(n_inexact_f16 > 1000, "test fixture should include blocks where d*s0 is not exact in fp16 (got %d)", n_inexact_f16);

    const size_t q4k_bytes = n_blocks * sizeof(block_q4_K);
    const size_t q4u_bytes = n_blocks * G15_Q4U_BLK_BYTES;
    void * d_src = nullptr;
    void * d_q4u = nullptr;
    void * d_dst = nullptr;
    CHECK(cudaMalloc(&d_src, q4k_bytes) == cudaSuccess, "cudaMalloc d_src");
    CHECK(cudaMalloc(&d_q4u, q4u_bytes) == cudaSuccess, "cudaMalloc d_q4u");
    CHECK(cudaMalloc(&d_dst, q4k_bytes) == cudaSuccess, "cudaMalloc d_dst");

    CHECK(cudaMemcpy(d_src, src.data(), q4k_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D src");
    CHECK(cudaMemset(d_dst, 0xA5, q4k_bytes) == cudaSuccess, "memset d_dst");

    const int rc = g15_q4u_s4_check_and_pack_raw(d_src, d_q4u, M, K, nullptr);
    CHECK(rc == 0, "g15_q4u_s4_check_and_pack_raw expected 0, got %d", rc);

    g15_q4u_s4_unpack_raw(d_q4u, d_dst, M, K, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync after unpack");

    std::vector<block_q4_K> dst(n_blocks);
    CHECK(cudaMemcpy(dst.data(), d_dst, q4k_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H dst");

    size_t byte_diffs = 0;
    for (size_t i = 0; i < n_blocks; ++i) {
        if (std::memcmp(&src[i], &dst[i], sizeof(block_q4_K)) != 0) {
            ++byte_diffs;
        }
    }
    CHECK(byte_diffs == 0, "134 B pack->unpack round-trip had %zu / %zu block mismatches", byte_diffs, n_blocks);

    // Verify non-uniform block rejection.
    std::vector<block_q4_K> bad = src;
    bad[n_blocks / 2].scales[1] ^= 1u;
    CHECK(cudaMemcpy(d_src, bad.data(), q4k_bytes, cudaMemcpyHostToDevice) == cudaSuccess, "H2D bad");
    const int rc_bad = g15_q4u_s4_check_and_pack_raw(d_src, d_q4u, M, K, nullptr);
    CHECK(rc_bad == 1, "expected non-uniform block rejection (rc=1), got %d", rc_bad);

    cudaFree(d_dst);
    cudaFree(d_q4u);
    cudaFree(d_src);
}

static std::vector<float> run_matmul_cpu(const std::vector<block_q4_K> & w, const std::vector<float> & x, int M, int K, int N) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_init_params p = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(p);
    ggml_tensor * tw = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, K, M);
    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * ty = ggml_mul_mat(ctx, tw, tx);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, ty);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    ggml_backend_tensor_set(tw, w.data(), 0, w.size() * sizeof(block_q4_K));
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_graph_compute(cpu, gf);
    std::vector<float> y((size_t) M * N);
    ggml_backend_tensor_get(ty, y.data(), 0, y.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return y;
}

static void test_gpu_q4u_mmq_and_compact_unpack(ggml_backend_t cuda) {
    constexpr int M = 256;
    constexpr int K = 1024;
    const std::vector<block_q4_K> w_host = make_uniform_q4k_matrix(M, K, 30701, /*ud_scales=*/true);

    ggml_init_params pw = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx_w = ggml_init(pw);
    ggml_tensor * tw = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, K, M);
    ggml_set_name(tw, "blk.0.ffn_up.weight");
    ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(ctx_w, cuda);
    ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    const size_t expected_compact = (size_t) M * (K / QK_K) * G15_Q4U_BLK_BYTES;
    const size_t alloc_sz = ggml_backend_buffer_get_alloc_size(bw, tw);
    CHECK(alloc_sz == expected_compact, "compact alloc size expected %zu, got %zu", expected_compact, alloc_sz);

    ggml_backend_tensor_set(tw, w_host.data(), 0, w_host.size() * sizeof(block_q4_K));
    CHECK(g15_q4u_s4_is_packed(tw), "expected blk.0.ffn_up.weight to be Q4U-packed on upload");
    CHECK(g15_q4u_s4_is_compact(tw), "expected blk.0.ffn_up.weight to be in 134 B compact allocation");

    // Verify g15_q4u_s4_unpack_q4k on the compact-uploaded tensor restores every Q4_K byte.
    void * d_unpacked = nullptr;
    const size_t q4k_bytes = w_host.size() * sizeof(block_q4_K);
    CHECK(cudaMalloc(&d_unpacked, q4k_bytes) == cudaSuccess, "cudaMalloc d_unpacked");
    g15_q4u_s4_unpack_q4k(tw, d_unpacked, nullptr);
    CHECK(cudaDeviceSynchronize() == cudaSuccess, "sync unpack_q4k");
    std::vector<block_q4_K> unpacked(w_host.size());
    CHECK(cudaMemcpy(unpacked.data(), d_unpacked, q4k_bytes, cudaMemcpyDeviceToHost) == cudaSuccess, "D2H unpacked");
    cudaFree(d_unpacked);
    CHECK(std::memcmp(w_host.data(), unpacked.data(), q4k_bytes) == 0,
          "compact upload -> g15_q4u_s4_unpack_q4k was not byte-exact for UD s0 != 1 blocks");

    // Test Q4U MMQ across widths covering k_mul_mat_q_q4u (N=64), k_mul_mat_q_q4u_2x4 (N=128), and tail (N=160).
    std::mt19937 rng(30702);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    for (int N : { 64, 128, 160 }) {
        std::vector<float> x((size_t) K * N);
        for (float & v : x) {
            v = norm(rng);
        }
        const std::vector<float> ref = run_matmul_cpu(w_host, x, M, K, N);

        ggml_init_params pg = { ggml_tensor_overhead() * 16 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_g = ggml_init(pg);
        ggml_tensor * tx = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, N);
        ggml_tensor * ty = ggml_mul_mat(ctx_g, tw, tx);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, ty);
        ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(ctx_g, cuda);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
        ggml_backend_graph_compute(cuda, gf);
        std::vector<float> got((size_t) M * N);
        ggml_backend_tensor_get(ty, got.data(), 0, got.size() * sizeof(float));
        ggml_backend_buffer_free(bg);
        ggml_free(ctx_g);

        const err_stats st = compare_f32(got, ref);
        CHECK(st.n_nan == 0 && st.rel_rmse < 0.015,
              "Q4U MMQ (UD s0!=1, N=%d) mismatch vs CPU ref: n_nan=%d rel_rmse=%.6f max_abs=%.6f",
              N, st.n_nan, st.rel_rmse, st.max_abs);
    }

    ggml_backend_buffer_free(bw);
    ggml_free(ctx_w);
}

static void test_gpu_q4u_fused_glu_and_skip_f32(ggml_backend_t cuda) {
    // 1. Fused gate + up + SwiGLU -> down (N=128) with UD s0 != 1 weights and skip-F32 poison check.
    constexpr int K_in  = 1024;
    constexpr int M_ff  = 512;
    constexpr int M_out = 256;
    constexpr int N     = 128;

    const auto w_gate = make_uniform_q4k_matrix(M_ff,  K_in, 30711, true);
    const auto w_up   = make_uniform_q4k_matrix(M_ff,  K_in, 30712, true);
    const auto w_down = make_uniform_q4k_matrix(M_out, M_ff, 30713, true);

    std::mt19937 rng(30714);
    std::normal_distribution<float> norm(0.0f, 0.7f);
    std::vector<float> x((size_t) K_in * N);
    for (float & v : x) {
        v = norm(rng);
    }

    auto build_and_run_ffn = [&](ggml_backend_t backend, bool with_extra_reader, bool poison_glu, bool & glu_remained_poison) {
        ggml_init_params pw = { ggml_tensor_overhead() * 16, nullptr, true };
        ggml_context * ctx_w = ggml_init(pw);
        ggml_tensor * tg = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, K_in, M_ff);
        ggml_tensor * tu = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, K_in, M_ff);
        ggml_tensor * td = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, M_ff, M_out);
        ggml_set_name(tg, "blk.1.ffn_gate.weight");
        ggml_set_name(tu, "blk.1.ffn_up.weight");
        ggml_set_name(td, "blk.1.ffn_down.weight");
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tg, w_gate.data(), 0, w_gate.size() * sizeof(block_q4_K));
        ggml_backend_tensor_set(tu, w_up.data(),   0, w_up.size()   * sizeof(block_q4_K));
        ggml_backend_tensor_set(td, w_down.data(), 0, w_down.size() * sizeof(block_q4_K));

        ggml_init_params pg = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_g = ggml_init(pg);
        ggml_tensor * tx    = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K_in, N);
        ggml_tensor * mgate = ggml_mul_mat(ctx_g, tg, tx);
        ggml_tensor * mup   = ggml_mul_mat(ctx_g, tu, tx);
        ggml_tensor * glu   = ggml_swiglu_split(ctx_g, mgate, mup);
        ggml_tensor * down  = ggml_mul_mat(ctx_g, td, glu);
        // Add a trailing node so `down` is not at the slice end (ai_analyze_skip_f32_store defense-in-depth).
        ggml_tensor * out   = ggml_scale(ctx_g, down, 1.0f);
        ggml_tensor * extra = nullptr;

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);
        if (with_extra_reader) {
            extra = ggml_scale(ctx_g, glu, 0.5f);
            ggml_build_forward_expand(gf, extra);
        }
        ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(ctx_g, backend);
        ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));

        const uint32_t kPoison = 0x7FC01234u;
        if (poison_glu) {
            std::vector<uint32_t> nan_buf((size_t) M_ff * N, kPoison);
            ggml_backend_tensor_set(glu, nan_buf.data(), 0, nan_buf.size() * sizeof(uint32_t));
        }

        ggml_backend_graph_compute(backend, gf);

        std::vector<float> y((size_t) M_out * N);
        ggml_backend_tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        if (poison_glu) {
            std::vector<uint32_t> glu_bits((size_t) M_ff * N);
            ggml_backend_tensor_get(glu, glu_bits.data(), 0, glu_bits.size() * sizeof(uint32_t));
            glu_remained_poison = true;
            for (uint32_t b : glu_bits) {
                if (b != kPoison) {
                    glu_remained_poison = false;
                    break;
                }
            }
        }
        if (extra) {
            std::vector<float> ex((size_t) M_ff * N);
            ggml_backend_tensor_get(extra, ex.data(), 0, ex.size() * sizeof(float));
            int n_bad = 0;
            for (float v : ex) {
                if (!std::isfinite(v)) {
                    ++n_bad;
                }
            }
            CHECK(n_bad == 0, "extra reader of glu saw %d non-finite values (skip_f32 did not back off)", n_bad);
        }

        ggml_backend_buffer_free(bg);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(bw);
        ggml_free(ctx_w);
        return y;
    };

    ggml_backend_t cpu = ggml_backend_cpu_init();
    bool dummy = false;
    const auto ref = build_and_run_ffn(cpu, false, false, dummy);
    ggml_backend_free(cpu);

    bool glu_poison_untouched = false;
    const auto got_skip = build_and_run_ffn(cuda, /*with_extra_reader=*/false, /*poison_glu=*/true, glu_poison_untouched);
    const err_stats st_skip = compare_f32(got_skip, ref);
    CHECK(st_skip.n_nan == 0 && st_skip.rel_rmse < 0.02,
          "Q4U fused gate+up+SwiGLU->down mismatch vs CPU: n_nan=%d rel_rmse=%.6f max_abs=%.6f",
          st_skip.n_nan, st_skip.rel_rmse, st_skip.max_abs);
    CHECK(glu_poison_untouched, "expected fused Q4U GLU->down to skip writing F32 intermediate");

    bool glu_poison_extra = false;
    const auto got_extra = build_and_run_ffn(cuda, /*with_extra_reader=*/true, /*poison_glu=*/true, glu_poison_extra);
    const err_stats st_extra = compare_f32(got_extra, ref);
    CHECK(st_extra.n_nan == 0 && st_extra.rel_rmse < 0.02,
          "Q4U fused gate+up+SwiGLU with extra reader mismatch vs CPU: n_nan=%d rel_rmse=%.6f",
          st_extra.n_nan, st_extra.rel_rmse);
    CHECK(!glu_poison_extra, "expected extra non-MMQ reader to disable skip_f32 and materialize F32");
}

static void test_gpu_g15_sandwich_and_ew_mmq(ggml_backend_t cuda) {
    // 2. Sandwich norm (RMS_NORM + MUL + ADD + RMS_NORM + MUL -> Q4U MUL_MAT) and
    //    elementwise gate (SIGMOID + MUL -> Q4U MUL_MAT) under LLAMA_G15_FUSE=1.
    constexpr int K = 4608; // npt = 5 for k_pf_g15_sandwich_reg_mmq, multiple of MATRIX_ROW_PADDING (512)
    constexpr int M = 256;
    constexpr int N = 64;

    const auto w_proj = make_uniform_q4k_matrix(M, K, 30721, true);
    std::mt19937 rng(30722);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::vector<float> x((size_t) K * N), res((size_t) K * N), post(K), gam(K), gate_in((size_t) K * N);
    for (float & v : x)       v = norm(rng);
    for (float & v : res)     v = norm(rng);
    for (float & v : post)    v = 0.8f + 0.2f * norm(rng);
    for (float & v : gam)     v = 0.9f + 0.2f * norm(rng);
    for (float & v : gate_in) v = norm(rng);

    auto run_sandwich = [&](ggml_backend_t backend, bool extra_reader, bool poison_mid, bool & mid_poison_ok) {
        ggml_init_params pw = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * ctx_w = ggml_init(pw);
        ggml_tensor * tw = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, K, M);
        ggml_set_name(tw, "blk.2.attn_q.weight");
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, w_proj.data(), 0, w_proj.size() * sizeof(block_q4_K));

        ggml_init_params pg = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_g = ggml_init(pg);
        ggml_tensor * tx   = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, N);
        ggml_tensor * tres = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, N);
        ggml_tensor * tp   = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, K);
        ggml_tensor * tg   = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, K);
        ggml_tensor * n0   = ggml_rms_norm(ctx_g, tx, 1e-6f);
        ggml_tensor * n1   = ggml_mul(ctx_g, n0, tp);
        ggml_tensor * n2   = ggml_add(ctx_g, n1, tres);
        ggml_tensor * n3   = ggml_rms_norm(ctx_g, n2, 1e-6f);
        ggml_tensor * n4   = ggml_mul(ctx_g, n3, tg);
        ggml_tensor * mm   = ggml_mul_mat(ctx_g, tw, n4);
        ggml_tensor * out  = ggml_scale(ctx_g, mm, 1.0f);
        ggml_tensor * ex   = nullptr;

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);
        ggml_build_forward_expand(gf, n2);
        if (extra_reader) {
            ex = ggml_scale(ctx_g, n4, 0.25f);
            ggml_build_forward_expand(gf, ex);
        }
        ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(ctx_g, backend);
        ggml_backend_tensor_set(tx,   x.data(),    0, x.size()    * sizeof(float));
        ggml_backend_tensor_set(tres, res.data(),  0, res.size()  * sizeof(float));
        ggml_backend_tensor_set(tp,   post.data(), 0, post.size() * sizeof(float));
        ggml_backend_tensor_set(tg,   gam.data(),  0, gam.size()  * sizeof(float));

        const uint32_t kPoison = 0x7FC02468u;
        if (poison_mid) {
            std::vector<uint32_t> nan_buf((size_t) K * N, kPoison);
            ggml_backend_tensor_set(n4, nan_buf.data(), 0, nan_buf.size() * sizeof(uint32_t));
        }

        ggml_backend_graph_compute(backend, gf);

        std::vector<float> y((size_t) M * N);
        ggml_backend_tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        if (poison_mid) {
            std::vector<uint32_t> bits((size_t) K * N);
            ggml_backend_tensor_get(n4, bits.data(), 0, bits.size() * sizeof(uint32_t));
            mid_poison_ok = true;
            for (uint32_t b : bits) {
                if (b != kPoison) {
                    mid_poison_ok = false;
                    break;
                }
            }
        }
        if (ex) {
            std::vector<float> ev((size_t) K * N);
            ggml_backend_tensor_get(ex, ev.data(), 0, ev.size() * sizeof(float));
            int n_bad = 0;
            for (float v : ev) {
                if (!std::isfinite(v)) ++n_bad;
            }
            CHECK(n_bad == 0, "sandwich extra reader saw %d non-finite values", n_bad);
        }

        ggml_backend_buffer_free(bg);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(bw);
        ggml_free(ctx_w);
        return y;
    };

    auto run_ew = [&](ggml_backend_t backend, bool extra_reader, bool poison_mid, bool & mid_poison_ok) {
        ggml_init_params pw = { ggml_tensor_overhead() * 8, nullptr, true };
        ggml_context * ctx_w = ggml_init(pw);
        ggml_tensor * tw = ggml_new_tensor_2d(ctx_w, GGML_TYPE_Q4_K, K, M);
        ggml_set_name(tw, "blk.2.attn_output.weight");
        ggml_backend_buffer_t bw = ggml_backend_alloc_ctx_tensors(ctx_w, backend);
        ggml_backend_buffer_set_usage(bw, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(tw, w_proj.data(), 0, w_proj.size() * sizeof(block_q4_K));

        ggml_init_params pg = { ggml_tensor_overhead() * 32 + ggml_graph_overhead(), nullptr, true };
        ggml_context * ctx_g = ggml_init(pg);
        ggml_tensor * ta  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, N);
        ggml_tensor * tb  = ggml_new_tensor_2d(ctx_g, GGML_TYPE_F32, K, N);
        ggml_tensor * sg  = ggml_sigmoid(ctx_g, ta);
        ggml_tensor * mul = ggml_mul(ctx_g, sg, tb);
        ggml_tensor * mm  = ggml_mul_mat(ctx_g, tw, mul);
        ggml_tensor * out = ggml_scale(ctx_g, mm, 1.0f);
        ggml_tensor * ex  = nullptr;

        ggml_cgraph * gf = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);
        if (extra_reader) {
            ex = ggml_scale(ctx_g, mul, 0.25f);
            ggml_build_forward_expand(gf, ex);
        }
        ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(ctx_g, backend);
        ggml_backend_tensor_set(ta, gate_in.data(), 0, gate_in.size() * sizeof(float));
        ggml_backend_tensor_set(tb, x.data(),       0, x.size()       * sizeof(float));

        const uint32_t kPoison = 0x7FC03579u;
        if (poison_mid) {
            std::vector<uint32_t> nan_buf((size_t) K * N, kPoison);
            ggml_backend_tensor_set(mul, nan_buf.data(), 0, nan_buf.size() * sizeof(uint32_t));
        }

        ggml_backend_graph_compute(backend, gf);

        std::vector<float> y((size_t) M * N);
        ggml_backend_tensor_get(out, y.data(), 0, y.size() * sizeof(float));
        if (poison_mid) {
            std::vector<uint32_t> bits((size_t) K * N);
            ggml_backend_tensor_get(mul, bits.data(), 0, bits.size() * sizeof(uint32_t));
            mid_poison_ok = true;
            for (uint32_t b : bits) {
                if (b != kPoison) {
                    mid_poison_ok = false;
                    break;
                }
            }
        }
        if (ex) {
            std::vector<float> ev((size_t) K * N);
            ggml_backend_tensor_get(ex, ev.data(), 0, ev.size() * sizeof(float));
            int n_bad = 0;
            for (float v : ev) {
                if (!std::isfinite(v)) ++n_bad;
            }
            CHECK(n_bad == 0, "ew_mmq extra reader saw %d non-finite values", n_bad);
        }

        ggml_backend_buffer_free(bg);
        ggml_free(ctx_g);
        ggml_backend_buffer_free(bw);
        ggml_free(ctx_w);
        return y;
    };

    ggml_backend_t cpu = ggml_backend_cpu_init();
    bool dummy = false;
    const auto ref_sw = run_sandwich(cpu, false, false, dummy);
    const auto ref_ew = run_ew(cpu, false, false, dummy);
    ggml_backend_free(cpu);

    bool sw_skip_ok = false, sw_extra_skip = false;
    const auto got_sw       = run_sandwich(cuda, false, true, sw_skip_ok);
    const auto got_sw_extra = run_sandwich(cuda, true,  true, sw_extra_skip);
    const err_stats st_sw       = compare_f32(got_sw, ref_sw);
    const err_stats st_sw_extra = compare_f32(got_sw_extra, ref_sw);
    CHECK(st_sw.n_nan == 0 && st_sw.rel_rmse < 0.015,
          "g15_sandwich_mmq mismatch vs CPU: n_nan=%d rel_rmse=%.6f", st_sw.n_nan, st_sw.rel_rmse);
    CHECK(st_sw_extra.n_nan == 0 && st_sw_extra.rel_rmse < 0.015,
          "g15_sandwich_mmq (extra reader) mismatch vs CPU: n_nan=%d rel_rmse=%.6f", st_sw_extra.n_nan, st_sw_extra.rel_rmse);
    CHECK(sw_skip_ok, "expected g15_sandwich_mmq to skip writing F32 when sole consumer is Q4U MMQ");
    CHECK(!sw_extra_skip, "expected g15_sandwich_mmq to write F32 when a non-MMQ reader exists");

    bool ew_skip_ok = false, ew_extra_skip = false;
    const auto got_ew       = run_ew(cuda, false, true, ew_skip_ok);
    const auto got_ew_extra = run_ew(cuda, true,  true, ew_extra_skip);
    const err_stats st_ew       = compare_f32(got_ew, ref_ew);
    const err_stats st_ew_extra = compare_f32(got_ew_extra, ref_ew);
    CHECK(st_ew.n_nan == 0 && st_ew.rel_rmse < 0.015,
          "g15_ew_mmq mismatch vs CPU: n_nan=%d rel_rmse=%.6f", st_ew.n_nan, st_ew.rel_rmse);
    CHECK(st_ew_extra.n_nan == 0 && st_ew_extra.rel_rmse < 0.015,
          "g15_ew_mmq (extra reader) mismatch vs CPU: n_nan=%d rel_rmse=%.6f", st_ew_extra.n_nan, st_ew_extra.rel_rmse);
    CHECK(ew_skip_ok, "expected g15_ew_mmq to skip writing F32 when sole consumer is Q4U MMQ");
    CHECK(!ew_extra_skip, "expected g15_ew_mmq to write F32 when a non-MMQ reader exists");
}

#endif // GGML_USE_CUDA

int main() {
    test_cpu_scale_encoding();

#ifdef GGML_USE_CUDA
    if (cuda_is_ampere_or_ada()) {
        set_env_var("LLAMA_G15_Q4U_S4", "1");
        set_env_var("LLAMA_G15_Q4U_S4_COMPACT", "1");
        set_env_var("LLAMA_G15_Q4U_S4_PF_STOCK", "1");
        set_env_var("LLAMA_G15_Q4U_S4_PF_STOCK_MIN", "33");
        set_env_var("LLAMA_G15_FUSE", "1");
        set_env_var("GGML_CUDA_PREFILL_FUSE_NORM_ACTQ", "1");
        set_env_var("GGML_CUDA_PREFILL_FUSE_GLU_ACTQ", "1");

        test_gpu_134b_pack_unpack_roundtrip();

        ggml_backend_t cuda = ggml_backend_cuda_init(0);
        CHECK(cuda != nullptr, "ggml_backend_cuda_init(0)");
        if (cuda) {
            test_gpu_q4u_mmq_and_compact_unpack(cuda);
            test_gpu_q4u_fused_glu_and_skip_f32(cuda);
            test_gpu_g15_sandwich_and_ew_mmq(cuda);
            ggml_backend_free(cuda);
        }
    } else {
        std::printf("test-g15-q4u: skipping Ampere/Ada GPU checks on this host\n");
    }
#endif

    if (g_failures == 0) {
        std::printf("test-g15-q4u: PASS\n");
        return 0;
    }
    std::fprintf(stderr, "test-g15-q4u: FAIL (%d failures)\n", g_failures);
    return 1;
}
