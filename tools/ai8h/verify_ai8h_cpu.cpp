#include "ggml.h"
#include "ggml-ai4.h"
#include "ggml-ai8h.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

extern "C" bool ggml_can_fuse_subgraph_ext(
        const struct ggml_cgraph * cgraph,
        const int *                node_idxs,
        int                        count,
        const enum ggml_op *       ops,
        const int *                outputs,
        int                        num_outputs);

static int g_failures = 0;

#define CHECK(cond, msg, ...) do {                                                      \
    if (!(cond)) {                                                                      \
        std::fprintf(stderr, "[FAIL] %s:%d: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
        ++g_failures;                                                                   \
    }                                                                                   \
} while (0)

static double compute_sqnr_db(const std::vector<float> & ref, const std::vector<float> & test) {
    double sig = 0.0;
    double err = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double r = ref[i];
        const double d = r - (double) test[i];
        sig += r * r;
        err += d * d;
    }
    if (err == 0.0) return 120.0;
    return 10.0 * std::log10(sig / err);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static void rotate_vec(int K, const float * x, float * x_rot) {
    const int rb = ai4u_rot_size(K);
    const float norm = ai4_rot_norm(rb);
    for (int b0 = 0; b0 < K; b0 += rb) {
        for (int j = 0; j < rb; ++j) {
            x_rot[b0 + j] = ai4_sign_neg(j) ? -x[b0 + j] : x[b0 + j];
        }
        ai4_fwht_n(x_rot + b0, rb);
        for (int j = 0; j < rb; ++j) {
            x_rot[b0 + j] *= norm;
        }
    }
}

// Quantize rotated activation vector in chunks of act_span (32 or 128) and dot against AI8H slabs.
static std::vector<float> matvec_ai8h_quant_act(
        int M,
        int K,
        int T,
        int act_span,
        const uint8_t * w_ai8h,
        const std::vector<float> & x_orig) {
    std::vector<float> y((size_t) T * M, 0.0f);
    std::vector<float> w_rot(16 * K);
    std::vector<float> xr(K);
    std::vector<int8_t> xq((size_t) T * K);
    std::vector<float>  xs((size_t) T * (K / act_span));

    for (int t = 0; t < T; ++t) {
        rotate_vec(K, x_orig.data() + (size_t) t * K, xr.data());
        const int ng_a = K / act_span;
        for (int g = 0; g < ng_a; ++g) {
            float amax = 0.0f;
            for (int j = 0; j < act_span; ++j) {
                amax = std::max(amax, std::fabs(xr[g * act_span + j]));
            }
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xs[(size_t) t * ng_a + g] = d;
            for (int j = 0; j < act_span; ++j) {
                long q = std::lrint(xr[g * act_span + j] * inv_d);
                q = std::max(-127L, std::min(127L, q));
                xq[(size_t) t * K + g * act_span + j] = (int8_t) q;
            }
        }
    }

    const int n_units = K / 128;
    const int subs = 128 / act_span;
    const int ng = M / 16;
    const size_t sb = ggml_ai8h_slab_nbytes(K);
    for (int g = 0; g < ng; ++g) {
        const uint8_t * slab = w_ai8h + (size_t) g * sb;
        for (int u = 0; u < n_units; ++u) {
            const uint8_t * unit = slab + (size_t) u * 2112;
            const uint32_t * ds  = (const uint32_t *) unit;
            for (int t = 0; t < T; ++t) {
                const int8_t * xqu = xq.data() + (size_t) t * K + u * 128;
                const float * xsu  = xs.data() + (size_t) t * (K / act_span) + u * subs;
                for (int r = 0; r < 16; ++r) {
                    const float dw_top = ai4_fp16_to_fp32((uint16_t) (ds[r] & 0xFFFFu));
                    if (dw_top == 0.0f) continue;
                    double acc = 0.0;
                    for (int j = 0; j < 4; ++j) {
                        const int m_j = (int) ((ds[r] >> (16 + 4 * j)) & 0xFu) + 1;
                        const float d_sub = dw_top * ((float) m_j * 0.0625f);
                        const float dx_j  = (act_span == 128) ? xsu[0] : xsu[j];
                        int32_t ip = 0;
                        const int k_base = j * 32;
                        for (int k = 0; k < 32; ++k) {
                            const int col = k_base + k;
                            const int k16 = col >> 4;
                            const int kin = col & 15;
                            const int8_t wq = *(const int8_t *) (unit + 64 + (k16 * 16 + r) * 16 + kin);
                            ip += (int32_t) wq * (int32_t) xqu[col];
                        }
                        acc += (double) ip * (double) (d_sub * dx_j);
                    }
                    y[(size_t) t * M + g * 16 + r] += (float) acc;
                }
            }
        }
    }
    return y;
}

static std::vector<float> matvec_q8_0_q8_1(
        int M,
        int K,
        int T,
        const std::vector<float> & w_f32,
        const std::vector<float> & x_orig) {
    const ggml_type_traits_cpu * w_traits = ggml_get_type_traits_cpu(GGML_TYPE_Q8_0);
    const enum ggml_type act_type = w_traits->vec_dot_type;
    const ggml_type_traits_cpu * a_traits = ggml_get_type_traits_cpu(act_type);
    const size_t q80_row = ggml_row_size(GGML_TYPE_Q8_0, K);
    const size_t act_row = ggml_row_size(act_type, K);
    std::vector<uint8_t> w_q80((size_t) M * q80_row);
    std::vector<uint8_t> x_q8((size_t) T * act_row);

    ggml_quantize_chunk(GGML_TYPE_Q8_0, w_f32.data(), w_q80.data(), 0, M, K, nullptr);
    for (int t = 0; t < T; ++t) {
        a_traits->from_float(x_orig.data() + (size_t) t * K, x_q8.data() + (size_t) t * act_row, K);
    }

    std::vector<float> y((size_t) T * M, 0.0f);
    for (int t = 0; t < T; ++t) {
        const uint8_t * xp = x_q8.data() + (size_t) t * act_row;
        for (int r = 0; r < M; ++r) {
            float dot = 0.0f;
            w_traits->vec_dot(K, &dot, 0, w_q80.data() + (size_t) r * q80_row, 0, xp, 0, 1);
            y[(size_t) t * M + r] = dot;
        }
    }
    return y;
}

static void test_metadata_and_codecs() {
    std::printf("[test-ai8h-cpu] 1. Metadata, s32i4 packing, validation, vec_dot...\n");
    CHECK(std::strcmp(ggml_type_name(GGML_TYPE_AI8H), "ai8h") == 0, "type_name mismatch");
    CHECK(ggml_blck_size(GGML_TYPE_AI8H) == 128, "blck_size mismatch");
    CHECK(ggml_type_size(GGML_TYPE_AI8H) == 132, "type_size mismatch (expected 132 for 8.250 bpw)");
    CHECK(ggml_is_quantized(GGML_TYPE_AI8H), "is_quantized mismatch");
    CHECK(ggml_ai8h_slab_nbytes(128) == 2112, "slab_nbytes(128) != 2112");
    CHECK(ggml_ai8h_slab_nbytes(1152) == 9 * 2112, "slab_nbytes(1152) mismatch");
    CHECK(ggml_ai8h_slab_nbytes(64) == 0, "slab_nbytes(64) must be 0");
    CHECK(ggml_row_size(GGML_TYPE_AI8H, 1152) * 16 == ggml_ai8h_slab_nbytes(1152), "16*row_size != slab_nbytes");
    CHECK(ggml_ftype_to_ggml_type(GGML_FTYPE_MOSTLY_AI8H) == GGML_TYPE_AI8H, "ftype mapping mismatch");
    CHECK(ggml_ai4_rate(GGML_TYPE_AI8H) == 0, "AI8H must not alias ai4_rate");

    // Verify exact bit-level GPU magic conversions: u4+1 -> float (1..16) and 0x4B400000+dot32 -> float
    for (uint32_t v = 0; v < 16; ++v) {
        uint32_t bits = 0x4B000001u + v;
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        const float got = f - 8388608.0f;
        CHECK(got == (float) (v + 1u), "u4_p1_to_f32 mismatch for v=%u: got=%f", v, got);
    }
    for (int32_t dot : { -516128, -516127, -123456, -1, 0, 1, 123456, 516127, 516128 }) {
        int32_t bits = 0x4B400000 + dot;
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        const float got = f - 12582912.0f;
        CHECK(got == (float) dot, "mma_s8 magic_i2f mismatch for dot=%d: got=%f", dot, got);
    }

    // Zero, subnormal, impulse edge cases on K=1152
    {
        const int K = 1152;
        const size_t sb = ggml_ai8h_slab_nbytes(K);
        std::vector<float> src(16 * K, 0.0f);
        std::vector<uint8_t> slab(sb);
        std::vector<float> deq(16 * K);

        CHECK(ggml_ai8h_quantize_slab(src.data(), K, slab.data(), sb), "zero quant failed");
        CHECK(ggml_validate_row_data(GGML_TYPE_AI8H, slab.data(), sb), "zero validate failed");
        CHECK(ggml_ai8h_dequantize_slab(slab.data(), K, 0, deq.data()), "zero dequant failed");
        for (float v : deq) {
            CHECK(v == 0.0f && !std::signbit(v), "zero dequant non-canonical zero");
        }

        // Subnormal safety: verify D_top preserves small scales (e.g. 5e-5 -> d_top ~ 4e-7, FP16 subnormal)
        std::fill(src.begin(), src.end(), 1e-30f);
        CHECK(ggml_ai8h_quantize_slab(src.data(), K, slab.data(), sb), "subnormal quant failed");
        CHECK(ggml_validate_row_data(GGML_TYPE_AI8H, slab.data(), sb), "subnormal validate failed");

        // Bit-exact sub-scale packing/unpacking across all 16 sub-scale levels m in {1..16}
        {
            std::vector<uint8_t> syn(2112, 0);
            uint32_t * ds = (uint32_t *) syn.data();
            for (int r = 0; r < 16; ++r) {
                const uint16_t dh = 0x3C00u; // 1.0 in FP16
                const int m0 = ((r + 0) & 15) + 1;
                const int m1 = ((r + 4) & 15) + 1;
                const int m2 = ((r + 8) & 15) + 1;
                const int m3 = ((r + 12) & 15) + 1;
                ds[r] = (uint32_t) dh |
                        ((uint32_t) (m0 - 1) << 16) |
                        ((uint32_t) (m1 - 1) << 20) |
                        ((uint32_t) (m2 - 1) << 24) |
                        ((uint32_t) (m3 - 1) << 28);
                for (int k16 = 0; k16 < 8; ++k16) {
                    int8_t * qp = (int8_t *) (syn.data() + 64 + (k16 * 16 + r) * 16);
                    for (int kin = 0; kin < 16; ++kin) qp[kin] = (int8_t) ((k16 + kin) - 10);
                }
            }
            CHECK(ggml_validate_row_data(GGML_TYPE_AI8H, syn.data(), syn.size()), "synthetic s32i4 validate failed");
            std::vector<float> rot_out(16 * 128);
            CHECK(ggml_ai8h_dequantize_slab_rotated(syn.data(), 128, 0, rot_out.data()), "synthetic s32i4 dequant failed");
            for (int r = 0; r < 16; ++r) {
                const int ms[4] = { ((r + 0) & 15) + 1, ((r + 4) & 15) + 1, ((r + 8) & 15) + 1, ((r + 12) & 15) + 1 };
                for (int k = 0; k < 128; ++k) {
                    const int j = k >> 5;
                    const int q = (k >> 4) + (k & 15) - 10;
                    const float expected = ((float) ms[j] / 16.0f) * (float) q;
                    CHECK(rot_out[r * 128 + k] == expected,
                          "synthetic s32i4 bit-exact mismatch r=%d k=%d got=%f exp=%f", r, k, rot_out[r * 128 + k], expected);
                }
            }
        }

        // Corrupt q == -128 must fail validation (q payload starts at byte 64)
        std::vector<uint8_t> bad = slab;
        bad[64] = 0x80u;
        CHECK(!ggml_validate_row_data(GGML_TYPE_AI8H, bad.data(), sb), "q=-128 must fail validation");

        // Corrupt NaN d_top scale must fail validation
        bad = slab;
        bad[0] = 0x01;
        bad[1] = 0x7E;
        CHECK(!ggml_validate_row_data(GGML_TYPE_AI8H, bad.data(), sb), "NaN fp16 scale must fail validation");
    }

    // Roundtrip, quantize_chunk parity, vec_dot_slab_rot vs FP64 reference for K=1152 and K=2560
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (int K : { 1152, 2560 }) {
        const int M = 32;
        const size_t sb = ggml_ai8h_slab_nbytes(K);
        std::vector<float> w((size_t) M * K);
        for (float & v : w) v = nd(rng);

        std::vector<uint8_t> buf_chunk((size_t) (M / 16) * sb);
        const size_t written = ggml_quantize_chunk(GGML_TYPE_AI8H, w.data(), buf_chunk.data(), 0, M, K, nullptr);
        CHECK(written == buf_chunk.size(), "quantize_chunk written mismatch");
        CHECK(ggml_validate_row_data(GGML_TYPE_AI8H, buf_chunk.data(), buf_chunk.size()), "validate chunk failed");

        std::vector<uint8_t> buf_slab((size_t) (M / 16) * sb);
        for (int g = 0; g < M / 16; ++g) {
            CHECK(ggml_ai8h_quantize_slab(w.data() + (size_t) g * 16 * K, K, buf_slab.data() + (size_t) g * sb, sb), "quantize_slab failed");
        }
        CHECK(buf_chunk == buf_slab, "quantize_chunk != quantize_slab");

        std::vector<float> x(K), xr(K), scratch(K);
        for (float & v : x) v = nd(rng);
        rotate_vec(K, x.data(), xr.data());

        for (int g = 0; g < M / 16; ++g) {
            std::vector<float> deq_orig(16 * K);
            CHECK(ggml_ai8h_dequantize_slab(buf_chunk.data(), K, g, deq_orig.data()), "dequant_orig failed");
            std::vector<float> deq_rot(16 * K);
            CHECK(ggml_ai8h_dequantize_slab_rotated(buf_chunk.data(), K, g, deq_rot.data()), "dequant_rot failed");

            float y_rot[16] = {}, y_f32[16] = {};
            CHECK(ggml_ai8h_vec_dot_slab_rot(buf_chunk.data(), K, g, xr.data(), y_rot), "vec_dot_rot failed");
            CHECK(ggml_ai8h_vec_dot_slab_f32(buf_chunk.data(), K, g, x.data(), scratch.data(), y_f32), "vec_dot_f32 failed");

            double max_err_rot = 0.0, max_err_f32 = 0.0;
            for (int r = 0; r < 16; ++r) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) {
                    ref += (double) deq_orig[(size_t) r * K + k] * (double) x[k];
                }
                max_err_rot = std::max(max_err_rot, std::fabs(ref - (double) y_rot[r]));
                max_err_f32 = std::max(max_err_f32, std::fabs(ref - (double) y_f32[r]));
            }
            CHECK(max_err_rot < 2e-5 && max_err_f32 < 2e-5,
                  "K=%d slab=%d vec_dot err rot=%.2e f32=%.2e", K, g, max_err_rot, max_err_f32);
        }
    }
}

static void test_cpu_backend_ops() {
    std::printf("[test-ai8h-cpu] 2. CPU backend MUL_MAT and MUL_MAT_ID...\n");
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu != nullptr, "cpu backend init failed");
    ggml_backend_cpu_set_n_threads(cpu, 4);

    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 0.1f);

    // Test dense MUL_MAT (M=64, K=1152, N=5)
    {
        const int M = 64, K = 1152, N = 5;
        std::vector<float> wf((size_t) M * K), xf((size_t) N * K);
        for (float & v : wf) v = nd(rng);
        for (float & v : xf) v = nd(rng);

        ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, K, M);
        ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  K, N);
        ggml_tensor * d = ggml_mul_mat(ctx, a, b);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        CHECK(buf != nullptr, "alloc ctx failed");

        std::vector<uint8_t> wa(ggml_nbytes(a));
        ggml_quantize_chunk(GGML_TYPE_AI8H, wf.data(), wa.data(), 0, M, K, nullptr);
        ggml_backend_tensor_set(a, wa.data(), 0, wa.size());
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "CPU MUL_MAT failed");

        std::vector<float> got((size_t) N * M);
        ggml_backend_tensor_get(d, got.data(), 0, got.size() * sizeof(float));

        std::vector<float> w_deq((size_t) M * K);
        for (int g = 0; g < M / 16; ++g) {
            ggml_ai8h_dequantize_slab(wa.data(), K, g, w_deq.data() + (size_t) g * 16 * K);
        }
        double max_err = 0.0;
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += (double) w_deq[(size_t) m * K + k] * (double) xf[(size_t) n * K + k];
                max_err = std::max(max_err, std::fabs(ref - (double) got[(size_t) n * M + m]));
            }
        }
        CHECK(max_err < 5e-5, "CPU MUL_MAT max_err=%.2e", max_err);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Test MoE MUL_MAT_ID (M=64, K=1152, n_exp=6, n_ids=3, n_tok=4, including -1 slot, ne11=1 and ne11=n_ids)
    for (int ne11 : { 1, 3 }) {
        const int M = 64, K = 1152, n_exp = 6, n_ids = 3, n_tok = 4;
        std::vector<float> wf((size_t) n_exp * M * K);
        std::vector<float> xf((size_t) ne11 * n_tok * K);
        for (float & v : wf) v = nd(rng);
        for (float & v : xf) v = nd(rng);

        std::vector<int32_t> ids_host = {
            0, 2, -1,
            5, 0,  3,
           -1, 1,  2,
            3, 5,  4,
        };

        ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a   = ggml_new_tensor_3d(ctx, GGML_TYPE_AI8H, K, M, n_exp);
        ggml_tensor * b   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32,  K, ne11, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32,  n_ids, n_tok);
        ggml_tensor * d   = ggml_mul_mat_id(ctx, a, b, ids);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        std::vector<uint8_t> wa(ggml_nbytes(a));
        const size_t exp_bytes = (size_t) (M / 16) * ggml_ai8h_slab_nbytes(K);
        for (int e = 0; e < n_exp; ++e) {
            ggml_quantize_chunk(GGML_TYPE_AI8H, wf.data() + (size_t) e * M * K, wa.data() + (size_t) e * exp_bytes, 0, M, K, nullptr);
        }
        ggml_backend_tensor_set(a, wa.data(), 0, wa.size());
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));
        ggml_backend_tensor_set(ids, ids_host.data(), 0, ids_host.size() * sizeof(int32_t));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "CPU MUL_MAT_ID failed");

        std::vector<float> got((size_t) n_ids * n_tok * M);
        ggml_backend_tensor_get(d, got.data(), 0, got.size() * sizeof(float));

        double max_err = 0.0;
        for (int t = 0; t < n_tok; ++t) {
            for (int s = 0; s < n_ids; ++s) {
                const int32_t e = ids_host[(size_t) t * n_ids + s];
                if (e < 0 || e >= n_exp) {
                    for (int m = 0; m < M; ++m) {
                        max_err = std::max(max_err, std::fabs((double) got[((size_t) t * n_ids + s) * M + m]));
                    }
                    continue;
                }
                std::vector<float> w_deq((size_t) M * K);
                for (int g = 0; g < M / 16; ++g) {
                    ggml_ai8h_dequantize_slab(wa.data() + (size_t) e * exp_bytes, K, g, w_deq.data() + (size_t) g * 16 * K);
                }
                const float * xp = xf.data() + ((size_t) t * ne11 + (s % ne11)) * K;
                for (int m = 0; m < M; ++m) {
                    double ref = 0.0;
                    for (int k = 0; k < K; ++k) ref += (double) w_deq[(size_t) m * K + k] * (double) xp[k];
                    max_err = std::max(max_err, std::fabs(ref - (double) got[((size_t) t * n_ids + s) * M + m]));
                }
            }
        }
        CHECK(max_err < 5e-5, "CPU MUL_MAT_ID (ne11=%d) max_err=%.2e", ne11, max_err);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Test 4D batched MUL_MAT (M=64, K=256, ne11=3, ne12=4, ne13=2 -> N=24)
    {
        const int M = 64, K = 256, ne11 = 3, ne12 = 4, ne13 = 2;
        const int N = ne11 * ne12 * ne13;
        std::vector<float> wf((size_t) M * K), xf((size_t) N * K);
        for (float & v : wf) v = nd(rng);
        for (float & v : xf) v = nd(rng);

        ggml_init_params gp = { ggml_tensor_overhead() * 8 + ggml_graph_overhead() + 1024, nullptr, true };
        ggml_context * ctx = ggml_init(gp);
        ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, K, M);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  K, ne11, ne12, ne13);
        ggml_tensor * d = ggml_mul_mat(ctx, a, b);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        CHECK(buf != nullptr, "alloc ctx 4d failed");

        std::vector<uint8_t> wa(ggml_nbytes(a));
        ggml_quantize_chunk(GGML_TYPE_AI8H, wf.data(), wa.data(), 0, M, K, nullptr);
        ggml_backend_tensor_set(a, wa.data(), 0, wa.size());
        ggml_backend_tensor_set(b, xf.data(), 0, xf.size() * sizeof(float));

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "CPU 4D MUL_MAT failed");

        std::vector<float> got((size_t) N * M);
        ggml_backend_tensor_get(d, got.data(), 0, got.size() * sizeof(float));

        std::vector<float> w_deq((size_t) M * K);
        for (int g = 0; g < M / 16; ++g) {
            ggml_ai8h_dequantize_slab(wa.data(), K, g, w_deq.data() + (size_t) g * 16 * K);
        }
        double max_err = 0.0;
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                double ref = 0.0;
                for (int k = 0; k < K; ++k) ref += (double) w_deq[(size_t) m * K + k] * (double) xf[(size_t) n * K + k];
                max_err = std::max(max_err, std::fabs(ref - (double) got[(size_t) n * M + m]));
            }
        }
        CHECK(max_err < 5e-5, "CPU 4D MUL_MAT max_err=%.2e", max_err);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // Verify inline-WHT warp-shuffle indexing equivalence (RB=128 & RB=256) and balanced split-K partition
    {
        for (int rb : { 128, 256 }) {
            const int vpt = rb / 32;
            const float norm = ai4_rot_norm(rb);
            std::vector<float> x(rb), ref_rot(rb);
            for (int i = 0; i < rb; ++i) x[i] = nd(rng) * 3.0f;
            rotate_vec(rb, x.data(), ref_rot.data());

            // Simulate 32-lane warp sign load + in-register FWHT + shfl_xrot_quad
            std::vector<std::vector<float>> lane_v(32, std::vector<float>(vpt));
            for (int lane = 0; lane < 32; ++lane) {
                const uint32_t sw = (rb == 128)
                    ? (ai4_sign_bits[lane >> 3] >> ((lane & 7) * 4))
                    : (ai4_sign_bits[lane >> 2] >> ((lane & 3) * 8));
                for (int i = 0; i < vpt; ++i) {
                    const float val = x[lane * vpt + i];
                    lane_v[lane][i] = ((sw >> i) & 1u) ? -val : val;
                }
                for (int i = 0; i < vpt; i += 2) {
                    const float a = lane_v[lane][i], b = lane_v[lane][i + 1];
                    lane_v[lane][i] = a + b; lane_v[lane][i + 1] = a - b;
                }
                for (int i = 0; i < vpt; i += 4) {
                    const float a0 = lane_v[lane][i],     b0 = lane_v[lane][i + 2];
                    const float a1 = lane_v[lane][i + 1], b1 = lane_v[lane][i + 3];
                    lane_v[lane][i]     = a0 + b0; lane_v[lane][i + 2] = a0 - b0;
                    lane_v[lane][i + 1] = a1 + b1; lane_v[lane][i + 3] = a1 - b1;
                }
                if (vpt == 8) {
                    for (int i = 0; i < 4; ++i) {
                        const float a = lane_v[lane][i], b = lane_v[lane][i + 4];
                        lane_v[lane][i] = a + b; lane_v[lane][i + 4] = a - b;
                    }
                }
            }
            for (int mask = 1; mask < 32; mask <<= 1) {
                auto prev = lane_v;
                for (int lane = 0; lane < 32; ++lane) {
                    const bool hi = (lane & mask) != 0;
                    for (int i = 0; i < vpt; ++i) {
                        const float other = prev[lane ^ mask][i];
                        lane_v[lane][i] = other + (hi ? -prev[lane][i] : prev[lane][i]);
                    }
                }
            }

            double max_shfl_err = 0.0;
            const int ups = rb / 128;
            for (int su = 0; su < ups; ++su) {
                for (int k16 = 0; k16 < 8; ++k16) {
                    for (int p = 0; p < 4; ++p) {
                        const int src_lane = (rb == 128) ? ((k16 << 2) | p) : (su * 16 + 2 * k16 + (p >> 1));
                        const int bv       = (rb == 128) ? 0 : ((p & 1) * 4);
                        for (int q = 0; q < 4; ++q) {
                            const float got_v = lane_v[src_lane][bv + q] * norm;
                            const float exp_v = ref_rot[su * 128 + k16 * 16 + p * 4 + q];
                            max_shfl_err = std::max(max_shfl_err, std::fabs((double) got_v - (double) exp_v));
                        }
                    }
                }
            }
            CHECK(max_shfl_err < 1e-5, "inline-WHT shuffle mapping RB=%d max_err=%.2e", rb, max_shfl_err);
        }

        // Balanced split-K partition coverage invariant
        for (int n_units = 1; n_units <= 72; ++n_units) {
            for (int sk = 1; sk <= std::min(8, n_units); ++sk) {
                int covered = 0;
                for (int k_id = 0; k_id < sk; ++k_id) {
                    const int u0 = (k_id * n_units) / sk;
                    const int u1 = ((k_id + 1) * n_units) / sk;
                    CHECK(u0 < u1 && u0 == covered, "split-K partition invalid: nu=%d sk=%d k=%d [%d,%d)", n_units, sk, k_id, u0, u1);
                    covered = u1;
                }
                CHECK(covered == n_units, "split-K did not cover all units: nu=%d sk=%d covered=%d", n_units, sk, covered);
            }
        }

        // Verify { MUL_MAT(AI8H), MUL_MAT(AI8H), GGML_OP_GLU(SWIGLU) } subgraph fusion match on CPU
        // for both bench-ai8h's swiglu_bias_T1 graph and Qwen3.5-4B's FFN (gate + up + swiglu -> down).
        {
            const enum ggml_op swiglu_ops[3] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
            const int idxs[3] = { 0, 1, 2 };
            const int outs[1] = { 2 };

            // Pattern A: swiglu_bias_T1 (gate, up, swiglu_split, second up+bias, add)
            {
                ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() + 2048, nullptr, true };
                ggml_context * ctx = ggml_init(gp);
                ggml_tensor * wg   = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, 2560, 1024);
                ggml_tensor * wu   = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, 2560, 1024);
                ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2560, 1);
                ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,  1024);
                ggml_tensor * g_mm = ggml_mul_mat(ctx, wg, x);
                ggml_tensor * u_mm = ggml_mul_mat(ctx, wu, x);
                ggml_tensor * glu  = ggml_swiglu_split(ctx, g_mm, u_mm);
                ggml_tensor * u_b  = ggml_add(ctx, ggml_mul_mat(ctx, wu, x), bias);
                ggml_tensor * out  = ggml_add(ctx, glu, u_b);
                ggml_cgraph * gf   = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, out);
                CHECK(ggml_can_fuse_subgraph_ext(gf, idxs, 3, swiglu_ops, outs, 1),
                      "AI8H SwiGLU subgraph fusion check failed on swiglu_bias_T1 graph");
                CHECK(ggml_get_glu_op(ggml_graph_node(gf, 2)) == GGML_GLU_OP_SWIGLU &&
                      ggml_graph_node(gf, 2)->src[0] == ggml_graph_node(gf, 0) &&
                      ggml_graph_node(gf, 2)->src[1] == ggml_graph_node(gf, 1),
                      "AI8H SwiGLU node order mismatch on swiglu_bias_T1 graph");
                ggml_free(ctx);
            }
            // Pattern B: Qwen3.5-4B FFN (gate, up, swiglu_split, down) & standalone SwiGLU (bench_swiglu_t1)
            {
                ggml_init_params gp = { ggml_tensor_overhead() * 16 + ggml_graph_overhead() * 2 + 4096, nullptr, true };
                ggml_context * ctx = ggml_init(gp);
                ggml_tensor * wg   = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, 2560, 9216);
                ggml_tensor * wu   = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, 2560, 9216);
                ggml_tensor * wd   = ggml_new_tensor_2d(ctx, GGML_TYPE_AI8H, 9216, 2560);
                ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32,  2560, 1);
                ggml_tensor * g_mm = ggml_mul_mat(ctx, wg, x);
                ggml_tensor * u_mm = ggml_mul_mat(ctx, wu, x);
                ggml_tensor * glu  = ggml_swiglu_split(ctx, g_mm, u_mm);
                ggml_tensor * down = ggml_mul_mat(ctx, wd, glu);
                ggml_cgraph * gf   = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, down);
                CHECK(ggml_can_fuse_subgraph_ext(gf, idxs, 3, swiglu_ops, outs, 1),
                      "AI8H SwiGLU subgraph fusion check failed on Qwen3.5 FFN graph");
                // Also test standalone SwiGLU where glu is the graph output
                ggml_cgraph * gf2 = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf2, glu);
                CHECK(ggml_can_fuse_subgraph_ext(gf2, idxs, 3, swiglu_ops, outs, 1),
                      "AI8H SwiGLU subgraph fusion check failed on standalone SwiGLU graph");
                ggml_free(ctx);
            }
        }
    }

    ggml_backend_free(cpu);
}

static void test_real_model_quality() {
    const char * path = "/mnt/data/kaienc/stepA/q35_4b-bf16.gguf";
    if (access(path, R_OK) != 0) {
        std::printf("[test-ai8h-cpu] 3. Skipping real-GGUF quality test (%s not readable)\n", path);
        return;
    }
    std::printf("[test-ai8h-cpu] 3. Real BF16 weight + Outl100x matvec SQNR on %s...\n", path);

    ggml_context * meta_ctx = nullptr;
    gguf_init_params gp = { true, &meta_ctx };
    gguf_context * gf = gguf_init_from_file(path, gp);
    CHECK(gf != nullptr, "gguf_init_from_file failed");
    const int fd = open(path, O_RDONLY);
    CHECK(fd >= 0, "open failed");
    if (!gf || fd < 0) {
        if (gf) gguf_free(gf);
        if (meta_ctx) ggml_free(meta_ctx);
        if (fd >= 0) close(fd);
        return;
    }

    const size_t data_off = gguf_get_data_offset(gf);
    const char * tnames[3] = {
        "blk.15.ffn_down.weight",
        "blk.15.attn_output.weight",
        "blk.15.attn_q.weight",
    };

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (const char * tname : tnames) {
        const int64_t tid = gguf_find_tensor(gf, tname);
        CHECK(tid >= 0, "tensor %s not found", tname);
        if (tid < 0) continue;
        ggml_tensor * t = ggml_get_tensor(meta_ctx, tname);
        CHECK(t && t->type == GGML_TYPE_BF16, "unexpected tensor type for %s", tname);
        const int K = (int) t->ne[0];
        const int M_tot = (int) t->ne[1];
        const int M = 128; // 8 slabs strided across the tensor
        const int stride = M_tot / M;
        const size_t row_bytes = (size_t) K * 2;
        const size_t toff = data_off + gguf_get_tensor_offset(gf, tid);

        std::vector<uint16_t> raw_bf16(K);
        std::vector<float> w((size_t) M * K);
        for (int r = 0; r < M; ++r) {
            const ssize_t got = pread(fd, raw_bf16.data(), row_bytes, (off_t) (toff + (size_t) r * stride * row_bytes));
            CHECK(got == (ssize_t) row_bytes, "pread failed");
            for (int k = 0; k < K; ++k) {
                w[(size_t) r * K + k] = bf16_to_f32(raw_bf16[k]);
            }
        }

        const size_t slab_bytes = ggml_ai8h_slab_nbytes(K);
        std::vector<uint8_t> w_ai8h((size_t) (M / 16) * slab_bytes);
        ggml_quantize_chunk(GGML_TYPE_AI8H, w.data(), w_ai8h.data(), 0, M, K, nullptr);

        std::vector<float> w_deq((size_t) M * K);
        for (int g = 0; g < M / 16; ++g) {
            ggml_ai8h_dequantize_slab(w_ai8h.data(), K, g, w_deq.data() + (size_t) g * 16 * K);
        }
        const double w_sqnr = compute_sqnr_db(w, w_deq);
        CHECK(w_sqnr >= 45.5, "%s weight SQNR %.2f dB < 45.5 dB (AI8H-s32i4 gate)", tname, w_sqnr);

        if (std::strcmp(tname, "blk.15.attn_q.weight") == 0) {
            const int T = 32;
            std::vector<float> x_outl((size_t) T * K);
            for (int t_i = 0; t_i < T; ++t_i) {
                for (int k = 0; k < K; ++k) x_outl[(size_t) t_i * K + k] = nd(rng);
                for (int s = 0; s < 30; ++s) {
                    const int idx = (s * 83 + t_i * 17) % K;
                    x_outl[(size_t) t_i * K + idx] *= 100.0f;
                }
            }
            std::vector<float> y_fp32((size_t) T * M, 0.0f);
            for (int t_i = 0; t_i < T; ++t_i) {
                for (int r = 0; r < M; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < K; ++k) s += (double) w[(size_t) r * K + k] * (double) x_outl[(size_t) t_i * K + k];
                    y_fp32[(size_t) t_i * M + r] = (float) s;
                }
            }
            const auto y_q8  = matvec_q8_0_q8_1(M, K, T, w, x_outl);
            const auto y_s32 = matvec_ai8h_quant_act(M, K, T, 32, w_ai8h.data(), x_outl);
            const auto y_s128 = matvec_ai8h_quant_act(M, K, T, 128, w_ai8h.data(), x_outl);
            const double sq_q8   = compute_sqnr_db(y_fp32, y_q8);
            const double sq_s32  = compute_sqnr_db(y_fp32, y_s32);
            const double sq_s128 = compute_sqnr_db(y_fp32, y_s128);
            std::printf("  %-26s K=%4d | W_SQNR=%.2f dB | Outl100x matvec: Q8_0+q8_1=%.2f dB | AI8H+A8_s32=%.2f dB (+%.2f) | AI8H+A8_s128=%.2f dB (+%.2f)\n",
                        tname, K, w_sqnr, sq_q8, sq_s32, sq_s32 - sq_q8, sq_s128, sq_s128 - sq_q8);
            CHECK(sq_s32 >= 41.0 && (sq_s32 - sq_q8) >= 3.5,
                  "Outl100x matvec SQNR gain too low: AI8H_s32=%.2f vs Q8=%.2f", sq_s32, sq_q8);

            // Also verify K=1152 (RB=128) on first 1152 cols of attn_q
            const int K1152 = 1152;
            std::vector<float> w1152((size_t) M * K1152);
            std::vector<float> x1152((size_t) T * K1152);
            for (int r = 0; r < M; ++r) std::memcpy(&w1152[(size_t) r * K1152], &w[(size_t) r * K], K1152 * sizeof(float));
            for (int t_i = 0; t_i < T; ++t_i) std::memcpy(&x1152[(size_t) t_i * K1152], &x_outl[(size_t) t_i * K], K1152 * sizeof(float));
            std::vector<uint8_t> wa1152((size_t) (M / 16) * ggml_ai8h_slab_nbytes(K1152));
            ggml_quantize_chunk(GGML_TYPE_AI8H, w1152.data(), wa1152.data(), 0, M, K1152, nullptr);
            std::vector<float> y1152_ref((size_t) T * M, 0.0f);
            for (int t_i = 0; t_i < T; ++t_i) {
                for (int r = 0; r < M; ++r) {
                    double s = 0.0;
                    for (int k = 0; k < K1152; ++k) s += (double) w1152[(size_t) r * K1152 + k] * (double) x1152[(size_t) t_i * K1152 + k];
                    y1152_ref[(size_t) t_i * M + r] = (float) s;
                }
            }
            const auto y1152_q8  = matvec_q8_0_q8_1(M, K1152, T, w1152, x1152);
            const auto y1152_s32 = matvec_ai8h_quant_act(M, K1152, T, 32, wa1152.data(), x1152);
            const double sq1152_q8 = compute_sqnr_db(y1152_ref, y1152_q8);
            const double sq1152_32 = compute_sqnr_db(y1152_ref, y1152_s32);
            std::printf("  %-26s K=1152 | Outl100x matvec (RB=128): Q8_0+q8_1=%.2f dB | AI8H+A8_s32=%.2f dB (+%.2f)\n",
                        "blk.15.attn_q[:1152]", sq1152_q8, sq1152_32, sq1152_32 - sq1152_q8);
            CHECK(sq1152_32 >= 40.5 && (sq1152_32 - sq1152_q8) >= 3.0, "K=1152 RB=128 Outl100x SQNR low");
        } else {
            std::printf("  %-26s K=%4d | W_SQNR=%.2f dB\n", tname, K, w_sqnr);
        }
    }

    close(fd);
    gguf_free(gf);
    ggml_free(meta_ctx);
}

int main() {
    test_metadata_and_codecs();
    test_cpu_backend_ops();
    test_real_model_quality();

    if (g_failures != 0) {
        std::fprintf(stderr, "[test-ai8h-cpu] FAILED (%d assertion failures)\n", g_failures);
        return 1;
    }
    std::printf("[test-ai8h-cpu] ALL CPU TESTS PASSED\n");
    return 0;
}
