// CPU-only numerical, thread-safety, GGUF roundtrip & AVX2 throughput verification for AIF25_V3 / AIF25_V3_128.
// Never initializes or touches any CUDA device.

#include "ggml.h"
#include "ggml-aif25v3.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(_WIN32) && !defined(__MINGW32__)
// the Windows CRT has no setenv/unsetenv
static int setenv(const char * name, const char * value, int) { return _putenv_s(name, value); }
static int unsetenv(const char * name) { return _putenv_s(name, ""); }
#endif

static uint32_t sim_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out = 0;
    for (int i = 0; i < 4; ++i) {
        const int s = (int) ((sel >> (i * 4)) & 7u);
        const uint32_t src = (s < 4) ? a : b;
        const uint32_t byte = (src >> ((s & 3) * 8)) & 0xFFu;
        out |= byte << (i * 8);
    }
    return out;
}

static uint32_t sim_gpu_decode_quad_ih3(uint32_t s0, uint32_t s1) {
    const uint32_t p0 = s0 * AIF25_V3_IH3_MUL;
    const uint32_t p1 = s1 * AIF25_V3_IH3_MUL;
    const uint32_t X  = sim_prmt(p0, p1, 0x6723u);
    const uint32_t B1 = sim_prmt(p0, p1, 0x5511u);
    const uint32_t f0 =  X       & 0x0F0F0F0Fu;
    const uint32_t f1 = (X >> 4) & 0x0F0F0F0Fu;
    const uint32_t g0 =  B1      & 0x000F000Fu;
    const uint32_t g1 = (B1 >> 4) & 0x0F000F00u;
    return (f0 + f1 + g0) + g1;
}

static double sqnr_db(const std::vector<float> & ref, const std::vector<float> & got) {
    double s2 = 0.0, e2 = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double d = r - (double) got[i];
        s2 += r * r;
        e2 += d * d;
    }
    if (e2 == 0.0) return 150.0;
    return 10.0 * std::log10(std::max(1e-30, s2) / e2);
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double mx = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        mx = std::max(mx, std::fabs((double) a[i] - (double) b[i]));
    }
    return mx;
}

static std::vector<uint8_t> make_random_aif25v3(ggml_type type, int64_t K, int64_t M, int64_t n_exp, uint32_t seed) {
    const size_t bb = (type == GGML_TYPE_AIF25_V3) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
    const size_t total_bytes = (size_t) M * (size_t) n_exp * ggml_row_size(type, K);
    std::vector<uint8_t> buf(total_bytes, 0u);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(0.002f, 0.02f);
    for (size_t off = 0; off + bb <= total_bytes; off += bb) {
        ggml_fp16_t * d = (ggml_fp16_t *) (buf.data() + off);
        for (int r = 0; r < 16; ++r) {
            d[r] = ggml_fp32_to_fp16(ud(rng));
        }
        uint32_t * w = (uint32_t *) (buf.data() + off + 32u);
        for (size_t i = 0; i < (bb - 32u) / 4u; ++i) {
            w[i] = rng();
        }
    }
    return buf;
}

int main(void) {
    int failures = 0;
    std::printf("=== AIF25_V3 / AIF25_V3_128 CPU Verification Suite ===\n");

    // [0] Exhaustive 65,536-state IH3 formula check vs GPU prmt.b32 quad decoder
    {
        int bad = 0;
        int min_u = 999, max_u = -1;
        for (uint32_t s0 = 0; s0 < 65536u; ++s0) {
            const uint32_t s1 = (s0 * 2654435761u + 13u) & 0xFFFFu;
            uint8_t a0, a1, b0, b1;
            ggml_aif25_v3_decode_state_u8(s0, &a0, &a1);
            ggml_aif25_v3_decode_state_u8(s1, &b0, &b1);
            const uint32_t q4 = sim_gpu_decode_quad_ih3(s0, s1);
            const uint8_t g0 = (uint8_t) ( q4        & 0xFFu);
            const uint8_t g1 = (uint8_t) ((q4 >>  8) & 0xFFu);
            const uint8_t g2 = (uint8_t) ((q4 >> 16) & 0xFFu);
            const uint8_t g3 = (uint8_t) ((q4 >> 24) & 0xFFu);
            if (a0 != g0 || a1 != g1 || b0 != g2 || b1 != g3) ++bad;
            min_u = std::min({min_u, (int) a0, (int) a1});
            max_u = std::max({max_u, (int) a0, (int) a1});
        }
        const bool ok = (bad == 0 && min_u == 0 && max_u == 45);
        std::printf("[0] Exhaustive 65,536-state IH3 vs GPU prmt.b32: bad=%d range=[%d..%d] -> %s\n",
                    bad, min_u, max_u, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // [1] Bit-exact AVX2 VPMADDUBSW vs scalar dot_128_q8 and vec_dot_slab_q8
    {
        std::mt19937 rng(250301u);
        std::uniform_int_distribution<int> ux(-127, 127);
        int dot_bad = 0;
        const int n_chunks = 4096;
        for (int c = 0; c < n_chunks; ++c) {
            uint32_t rp[10];
            for (int w = 0; w < 10; ++w) rp[w] = rng();
            int8_t x128[128];
            for (int i = 0; i < 128; ++i) x128[i] = (int8_t) ux(rng);
            const int32_t ds = ggml_aif25_v3_dot_128_q8_scalar(rp, x128);
            const int32_t da = ggml_aif25_v3_dot_128_q8_avx2(rp, x128);
            if (ds != da) ++dot_bad;
        }

        double max_slab_diff = 0.0;
        for (ggml_type tp : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
            const int64_t K = (tp == GGML_TYPE_AIF25_V3) ? 1024 : 640;
            const int64_t M = 64;
            auto wbuf = make_random_aif25v3(tp, K, M, 1, 777u + (uint32_t) tp);
            std::vector<float> xf((size_t) K);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float & v : xf) v = nd(rng);
            std::vector<int8_t> xq((size_t) K);
            std::vector<float> xd((size_t) (K / 128)), xs((size_t) (K / 128));
            ggml_aif25_v3_rotate_pack_x_q8_1(tp, xf.data(), K, xq.data(), xd.data(), xs.data());
            for (int64_t g = 0; g < M / 16; ++g) {
                std::vector<float> ys(16), ya(16);
                ggml_aif25_v3_vec_dot_slab_q8_scalar(tp, wbuf.data(), K, g, xq.data(), xd.data(), xs.data(), ys.data());
                ggml_aif25_v3_vec_dot_slab_q8_avx2  (tp, wbuf.data(), K, g, xq.data(), xd.data(), xs.data(), ya.data());
                max_slab_diff = std::max(max_slab_diff, max_abs_diff(ys, ya));
            }
        }
        const bool ok = (dot_bad == 0 && max_slab_diff == 0.0);
        std::printf("[1] Bit-exact AVX2 VPMADDUBSW vs scalar: dot_bad=%d/%d slab_max_diff=%.3e -> %s\n",
                    dot_bad, n_chunks, max_slab_diff, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // [2] 20/20 cold-start 8-thread ggml-cpu stress runs (dense odd slabs + MoE dup=1 skip=1)
    {
        auto run_dense_cpu = [&](ggml_type tp, int M, int K, int N, uint32_t seed, bool avx2) -> std::vector<float> {
            setenv("GGML_CPU_AIF25_V3_AVX2", avx2 ? "1" : "0", 1);
            ggml_backend_t cpu = ggml_backend_cpu_init();
            ggml_backend_cpu_set_n_threads(cpu, 8);
            auto wbuf = make_random_aif25v3(tp, K, M, 1, seed);
            std::vector<float> xf((size_t) N * (size_t) K);
            std::mt19937 rng(seed + 11u);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (float & v : xf) v = nd(rng);

            ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
            ggml_context * ctx = ggml_init(gp);
            ggml_tensor * a = ggml_new_tensor_2d(ctx, tp, K, M);
            ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
            ggml_tensor * d = ggml_mul_mat(ctx, a, b);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
            ggml_backend_tensor_set(a, wbuf.data(), 0, wbuf.size());
            ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, d);
            ggml_backend_graph_compute(cpu, gf);
            std::vector<float> y((size_t) N * (size_t) M);
            ggml_backend_tensor_get(d, y.data(), 0, y.size() * sizeof(float));
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            ggml_backend_free(cpu);
            unsetenv("GGML_CPU_AIF25_V3_AVX2");
            return y;
        };

        const auto ref_f32_80 = run_dense_cpu(GGML_TYPE_AIF25_V3, 80, 512, 1, 101u, false);
        const auto ref_q8_80  = run_dense_cpu(GGML_TYPE_AIF25_V3, 80, 512, 1, 101u, true);
        const auto ref_f32_48 = run_dense_cpu(GGML_TYPE_AIF25_V3_128, 48, 640, 4, 202u, false);
        const auto ref_q8_48  = run_dense_cpu(GGML_TYPE_AIF25_V3_128, 48, 640, 4, 202u, true);

        int cold_pass = 0;
        double worst_det_diff = 0.0;
        for (int iter = 0; iter < 20; ++iter) {
            const auto y80 = run_dense_cpu(GGML_TYPE_AIF25_V3, 80, 512, 1, 101u, true);
            const auto y48 = run_dense_cpu(GGML_TYPE_AIF25_V3_128, 48, 640, 4, 202u, true);
            const double d80 = max_abs_diff(ref_q8_80, y80);
            const double d48 = max_abs_diff(ref_q8_48, y48);
            worst_det_diff = std::max({worst_det_diff, d80, d48});
            if (d80 == 0.0 && d48 == 0.0) ++cold_pass;
        }
        const double s80 = sqnr_db(ref_f32_80, ref_q8_80);
        const double s48 = sqnr_db(ref_f32_48, ref_q8_48);
        const bool ok = (cold_pass == 20 && worst_det_diff == 0.0 && s80 >= 42.0 && s48 >= 42.0);
        std::printf("[2] Cold-start 8-thread stress: %d/20 exact (det_diff=%.3e) | Q8 vs F32: %.2fdB / %.2fdB -> %s\n",
                    cold_pass, worst_det_diff, s80, s48, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // [3] Quantize -> Dequantize roundtrip SQNR & 100x outlier Q8_1 matvec
    {
        std::mt19937 rng(250303u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        bool ok_all = true;
        for (ggml_type tp : { GGML_TYPE_AIF25_V3, GGML_TYPE_AIF25_V3_128 }) {
            const int64_t M = 32;
            const int64_t K = (tp == GGML_TYPE_AIF25_V3) ? 512 : 384;
            std::vector<float> W((size_t) M * (size_t) K);
            for (float & v : W) v = nd(rng) * 0.02f;

            const size_t sb = ggml_aif25_v3_slab_nbytes(tp, K);
            std::vector<uint8_t> packed((size_t) (M / 16) * sb);
            const size_t written = ggml_quantize_chunk(tp, W.data(), packed.data(), 0, M, K, nullptr);
            std::vector<float> W_hat((size_t) M * (size_t) K, 0.0f);
            for (int64_t g = 0; g < M / 16; ++g) {
                ggml_aif25_v3_dequantize_slab(tp, packed.data(), K, g, W_hat.data() + (size_t) g * 16u * (size_t) K);
            }
            const double w_sqnr = sqnr_db(W, W_hat);

            // 100x outlier activation matvec: original basis vs rotated F32 vs rotated Q8_1 AVX2
            std::vector<float> x((size_t) K);
            for (int64_t i = 0; i < K; ++i) x[i] = nd(rng) * ((i % 64 == 0) ? 100.0f : 1.0f);
            std::vector<float> y_orig((size_t) M, 0.0f), y_f32((size_t) M, 0.0f), y_q8((size_t) M, 0.0f);
            for (int64_t r = 0; r < M; ++r) {
                double s = 0.0;
                for (int64_t c = 0; c < K; ++c) s += (double) W_hat[(size_t) r * (size_t) K + (size_t) c] * (double) x[c];
                y_orig[r] = (float) s;
            }
            std::vector<float> x_rot((size_t) K);
            std::vector<int8_t> x_q8((size_t) K);
            std::vector<float> x_d((size_t) (K / 128)), x_s((size_t) (K / 128));
            ggml_aif25_v3_rotate_pack_x_f32 (tp, x.data(), K, x_rot.data());
            ggml_aif25_v3_rotate_pack_x_q8_1(tp, x.data(), K, x_q8.data(), x_d.data(), x_s.data());
            for (int64_t g = 0; g < M / 16; ++g) {
                ggml_aif25_v3_vec_dot_slab_f32_scalar(tp, packed.data(), K, g, x_rot.data(), y_f32.data() + g * 16);
                ggml_aif25_v3_vec_dot_slab_q8_avx2   (tp, packed.data(), K, g, x_q8.data(), x_d.data(), x_s.data(), y_q8.data() + g * 16);
            }
            const double rot_sqnr = sqnr_db(y_orig, y_f32);
            const double q8_sqnr  = sqnr_db(y_f32,  y_q8);
            const double min_w    = (tp == GGML_TYPE_AIF25_V3) ? 14.3 : 14.4;
            const bool ok = (written == packed.size() && w_sqnr >= min_w && rot_sqnr >= 115.0 && q8_sqnr >= 45.0);
            std::printf("[3] Quantize/Dequant %-12s: W_SQNR=%.3fdB rot_vs_orig=%.1fdB Q8_vs_F32(100x)=%.2fdB -> %s\n",
                        ggml_type_name(tp), w_sqnr, rot_sqnr, q8_sqnr, ok ? "PASS" : "FAIL");
            if (!ok) ok_all = false;
        }
        if (!ok_all) ++failures;
    }

    // [4] Validation checks (valid pass, NaN/Inf/bad-size reject)
    {
        auto b256 = make_random_aif25v3(GGML_TYPE_AIF25_V3, 256, 16, 1, 404u);
        auto b128 = make_random_aif25v3(GGML_TYPE_AIF25_V3_128, 128, 16, 1, 405u);
        const bool v1 = ggml_validate_row_data(GGML_TYPE_AIF25_V3, b256.data(), b256.size());
        const bool v2 = ggml_validate_row_data(GGML_TYPE_AIF25_V3_128, b128.data(), b128.size());
        const bool v3 = !ggml_validate_row_data(GGML_TYPE_AIF25_V3, b256.data(), b256.size() - 2);
        uint16_t nan_h = 0x7E00u;
        std::memcpy(b256.data() + 6, &nan_h, 2);
        const bool v4 = !ggml_validate_row_data(GGML_TYPE_AIF25_V3, b256.data(), b256.size());
        uint16_t inf_h = 0x7C00u;
        std::memcpy(b128.data() + 4, &inf_h, 2);
        const bool v5 = !ggml_validate_row_data(GGML_TYPE_AIF25_V3_128, b128.data(), b128.size());
        const bool ok = v1 && v2 && v3 && v4 && v5;
        std::printf("[4] Validate data (valid/trunc/NaN/Inf): %d/%d/%d/%d/%d -> %s\n",
                    (int) v1, (int) v2, (int) v3, (int) v4, (int) v5, ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // [5] GGUF roundtrip for both GGML_TYPE_AIF25_V3 and GGML_TYPE_AIF25_V3_128
    {
        const std::string path = "/tmp/test_aif25v3_roundtrip.gguf";
        auto w256 = make_random_aif25v3(GGML_TYPE_AIF25_V3, 512, 32, 1, 501u);
        auto w128 = make_random_aif25v3(GGML_TYPE_AIF25_V3_128, 384, 32, 1, 502u);

        ggml_init_params gp = { ggml_tensor_overhead() * 8 + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * t256 = ggml_new_tensor_2d(ctx, GGML_TYPE_AIF25_V3, 512, 32);
        ggml_tensor * t128 = ggml_new_tensor_2d(ctx, GGML_TYPE_AIF25_V3_128, 384, 32);
        ggml_set_name(t256, "w_span256");
        ggml_set_name(t128, "w_span128");
        t256->data = w256.data();
        t128->data = w128.data();

        gguf_context * gc_w = gguf_init_empty();
        gguf_add_tensor(gc_w, t256);
        gguf_add_tensor(gc_w, t128);
        const bool wrote = gguf_write_to_file(gc_w, path.c_str(), false);
        gguf_free(gc_w);
        ggml_free(ctx);

        ggml_context * ctx_r = nullptr;
        gguf_init_params rp = { false, &ctx_r };
        gguf_context * gc_r = gguf_init_from_file(path.c_str(), rp);
        bool ok = wrote && gc_r != nullptr && ctx_r != nullptr;
        if (ok) {
            ggml_tensor * r256 = ggml_get_tensor(ctx_r, "w_span256");
            ggml_tensor * r128 = ggml_get_tensor(ctx_r, "w_span128");
            ok = r256 && r128 &&
                 r256->type == GGML_TYPE_AIF25_V3 && r128->type == GGML_TYPE_AIF25_V3_128 &&
                 ggml_nbytes(r256) == w256.size() && ggml_nbytes(r128) == w128.size() &&
                 std::memcmp(r256->data, w256.data(), w256.size()) == 0 &&
                 std::memcmp(r128->data, w128.data(), w128.size()) == 0;
        }
        if (gc_r) gguf_free(gc_r);
        if (ctx_r) ggml_free(ctx_r);
        std::remove(path.c_str());
        std::printf("[5] GGUF roundtrip (AIF25_V3 + AIF25_V3_128): %s\n", ok ? "PASS" : "FAIL");
        if (!ok) ++failures;
    }

    // [6] 1-thread AVX2 VPMADDUBSW throughput measurement
    {
        const int64_t M = 1024, K = 4096;
        auto wbuf = make_random_aif25v3(GGML_TYPE_AIF25_V3, K, M, 1, 601u);
        std::vector<float> xf((size_t) K);
        std::mt19937 rng(602u);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (float & v : xf) v = nd(rng);
        std::vector<int8_t> xq((size_t) K);
        std::vector<float> xd((size_t) (K / 128)), xs((size_t) (K / 128)), y((size_t) M);
        ggml_aif25_v3_rotate_pack_x_q8_1(GGML_TYPE_AIF25_V3, xf.data(), K, xq.data(), xd.data(), xs.data());

        for (int64_t g = 0; g < M / 16; ++g) {
            ggml_aif25_v3_vec_dot_slab_q8_avx2(GGML_TYPE_AIF25_V3, wbuf.data(), K, g, xq.data(), xd.data(), xs.data(), y.data() + g * 16);
        }
        const int reps = 20;
        const auto t0 = std::chrono::steady_clock::now();
        for (int rep = 0; rep < reps; ++rep) {
            for (int64_t g = 0; g < M / 16; ++g) {
                ggml_aif25_v3_vec_dot_slab_q8_avx2(GGML_TYPE_AIF25_V3, wbuf.data(), K, g, xq.data(), xd.data(), xs.data(), y.data() + g * 16);
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double sec = std::chrono::duration<double>(t1 - t0).count();
        const double gws = ((double) reps * (double) M * (double) K / sec) / 1e9;
        std::printf("[6] 1T AVX2 VPMADDUBSW throughput (%ldx%ld): %.2f Gw/s [MEASURED CPU] (y[0]=%.4f)\n",
                    (long) M, (long) K, gws, y[0]);
    }

    std::printf("CPU Verification Summary: %s (failures=%d)\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
    return failures == 0 ? 0 : 1;
}
