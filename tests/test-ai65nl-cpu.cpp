// Pure CPU unit & quality tests for GGML_TYPE_AI65NL (Base-45 Sign-Magnitude Paired Non-Linear INT8).
// STRICTLY CPU-ONLY: Never initializes CUDA or loads GPU backends.

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-quants.h"
#include "gguf.h"
#include "llama.h"
#include "ggml-ai4-decode.h"
#include "../ggml/src/ggml-ai65nl.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static int g_checks = 0;

static void require(bool ok, const char * msg) {
    ++g_checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL [%d]: %s\n", g_checks, msg);
        std::exit(1);
    }
}

static double calc_sqnr_db(const float * ref, const float * test, size_t n) {
    double s_ref = 0.0;
    double s_err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = (double) ref[i];
        const double d = (double) test[i] - r;
        s_ref += r * r;
        s_err += d * d;
    }
    if (s_err <= 0.0) {
        return 200.0;
    }
    return 10.0 * std::log10(s_ref / s_err);
}

static uint32_t ref_apply_sign_4x_s8(uint32_t p0123, uint32_t bits26) {
    const uint32_t s4    = ((bits26 >> 11) & 0x3u) | ((bits26 >> 22) & 0xCu);
    const uint32_t add4  = (s4 * 0x00204081u) & 0x01010101u;
    const uint32_t mask4 = add4 * 255u;
    return (p0123 ^ mask4) + add4;
}

static void test_format_metadata(void) {
    require((int) GGML_TYPE_AI65NL == 150, "GGML_TYPE_AI65NL == 150 (test number)");
    require(std::strcmp(ggml_type_name(GGML_TYPE_AI65NL), "ai65nl") == 0, "type_name == ai65nl");
    require(ggml_blck_size(GGML_TYPE_AI65NL) == 128, "blck_size == 128");
    require(ggml_type_size(GGML_TYPE_AI65NL) == 108, "type_size == 108 (s32i4 6.750 bpw)");
    require(ggml_is_quantized(GGML_TYPE_AI65NL), "is_quantized");
    require(ggml_row_size(GGML_TYPE_AI65NL, 128) == 108, "row_size(128) == 108");
    require(ggml_row_size(GGML_TYPE_AI65NL, 1152) == 9 * 108, "row_size(1152) == 9*108");
    require(ai65nl_slab_bytes(128) == 1728, "slab_bytes(128) == 1728 (27 x 64B)");
    require(ggml_ai4_slab_nbytes(GGML_TYPE_AI65NL, 1152) == 9 * 1728, "ai4_slab_nbytes(1152)");
    require(ggml_ai4_rate(GGML_TYPE_AI65NL) == 0, "ggml_ai4_rate(AI65NL) == 0");
    require(std::strstr(llama_ftype_name(LLAMA_FTYPE_MOSTLY_AI65NL), "6.750") != nullptr,
            "llama_ftype_name(AI65NL) == 6.750 bpw");

    // Verify exact GPU 4-bit magic conversion u4_p1_to_f(v4) == float(v4 + 1) for all v4 in 0..15
    for (uint32_t v4 = 0; v4 < 16u; ++v4) {
        const uint32_t bits = 0x4B000001u + v4;
        float f;
        std::memcpy(&f, &bits, sizeof(f));
        require((f - 8388608.0f) == (float) (v4 + 1u), "u4_p1_to_f magic exact 1..16");
    }
}

static void test_fp16_and_luts(void) {
    static const uint32_t lut_h2[2048]  = AI65NL_PAIR_LUT_H2_INIT;
    static const uint16_t lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

    // 1) Exhaustive positive float -> fp16 test vs ggml_fp32_to_fp16
    for (int i = 0; i < 45; ++i) {
        const float v = (float) ai65nl_mag45[i];
        const uint16_t h_a = ai65nl_fp32_to_fp16(v);
        const uint16_t h_b = GGML_FP32_TO_FP16(v);
        require(h_a == h_b, "MAG45 fp16 conversion exact");
    }
    for (int i = 0; i < 11; ++i) {
        const float v = (float) ai65nl_bonus11[i];
        require(ai65nl_fp32_to_fp16(v) == GGML_FP32_TO_FP16(v), "BONUS11 fp16 conversion exact");
    }
    require(ai65nl_fp32_to_fp16((float) AI65NL_BONUS_HI) == GGML_FP32_TO_FP16((float) AI65NL_BONUS_HI), "BONUS_HI fp16 exact");

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> ud(1e-6f, 200.0f);
    for (int i = 0; i < 2000; ++i) {
        const float v = ud(rng);
        require(ai65nl_fp32_to_fp16(v) == GGML_FP32_TO_FP16(v), "random fp16 conversion exact");
    }
    require(ai65nl_fp32_to_fp16(0.0f) == GGML_FP32_TO_FP16(0.0f), "zero fp16 conversion exact");

    // 2) Verify all 2048 LUT entries (core 0..2024 + Bonus-23 2025..2047) & sign combinations match ai65nl_decode_pair_i
    for (int u11 = 0; u11 < 2048; ++u11) {
        const int u11_b = (u11 * 131 + 17) & 0x7FF;
        for (int sgn = 0; sgn < 4; ++sgn) {
            const uint32_t c0 = (uint32_t) ((sgn << 11) | u11);
            int q0 = 0, q1 = 0;
            ai65nl_decode_pair_i(c0, &q0, &q1);

            // Check H2 LUT + ai65a16 magic-multiplier sign XOR
            uint32_t mh2 = lut_h2[u11];
            const uint32_t sm = (c0 & 0x1800u) * 0x00080010u;
            mh2 ^= (sm & 0x80008000u);
            const float f0 = GGML_FP16_TO_FP32((uint16_t) (mh2 & 0xFFFFu));
            const float f1 = GGML_FP16_TO_FP32((uint16_t) (mh2 >> 16));
            require(f0 == (float) q0 && f1 == (float) q1, "PAIR_LUT_H2 + magic sign xor exact");

            // Check vectorized 4-byte INT8 U16 LUT + apply_sign_4x_s8 across all 4 second-pair sign combos
            for (int sgn2 = 0; sgn2 < 4; ++sgn2) {
                const uint32_t c1 = (uint32_t) ((sgn2 << 11) | u11_b);
                int q2 = 0, q3 = 0;
                ai65nl_decode_pair_i(c1, &q2, &q3);
                const uint32_t bits26 = c0 | (c1 << 13);
                const uint32_t p0123  = (uint32_t) lut_u16[u11] | ((uint32_t) lut_u16[u11_b] << 16);
                const uint32_t s32    = ref_apply_sign_4x_s8(p0123, bits26);
                const int l0 = (int) (int8_t) (s32 & 0xFFu);
                const int l1 = (int) (int8_t) ((s32 >> 8) & 0xFFu);
                const int l2 = (int) (int8_t) ((s32 >> 16) & 0xFFu);
                const int l3 = (int) (int8_t) ((s32 >> 24) & 0xFFu);
                require(l0 == q0 && l1 == q1 && l2 == q2 && l3 == q3, "PAIR_LUT_U16 + apply_sign_4x_s8 exact");
            }
        }
    }

    // 3) Verify ai65nl_nearest_mag45 O(1) LUT256 matches exact argmin |x - MAG45[m]| (up to exact midpoint ties)
    for (int step = 0; step <= 300; ++step) {
        const float ax = step * 0.43f;
        const int got = ai65nl_nearest_mag45(ax);
        float bd = std::fabs(ax - (float) ai65nl_mag45[0]);
        for (int m = 1; m < 45; ++m) {
            const float d = std::fabs(ax - (float) ai65nl_mag45[m]);
            if (d < bd) { bd = d; }
        }
        const float err_got = std::fabs(ax - (float) ai65nl_mag45[got]);
        require(err_got <= bd + 1e-6f, "ai65nl_nearest_mag45 LUT256 exact");
    }
}

static void test_bit_packing_roundtrip(void) {
    std::mt19937 rng(12345);
    std::uniform_int_distribution<int> m_dist(0, 44);
    std::uniform_int_distribution<int> s_dist(0, 1);
    std::uniform_real_distribution<float> d_dist(0.001f, 0.25f);

    const int K = 1152; // non-256 multiple, 9 units of 128
    const int units = K / 128;
    std::vector<uint8_t> slab((size_t) units * 1728, 0);
    std::vector<float> expected((size_t) 16 * K, 0.0f);

    for (int u = 0; u < units; ++u) {
        uint8_t * unit = slab.data() + (size_t) u * 1728;
        uint32_t * ds = (uint32_t *) unit;
        uint32_t * words = (uint32_t *) (unit + 64);
        std::memset(words, 0, 2 * 13 * 16 * sizeof(uint32_t));

        for (int row = 0; row < 16; ++row) {
            const uint16_t d16 = ai65nl_fp32_to_fp16(d_dist(rng));
            // Exercise ALL 16 sub-scale values m in {1..16} across rows & sub-blocks
            const int mj[4] = {
                ((row + u * 3 + 0) & 15) + 1,
                ((row + u * 5 + 4) & 15) + 1,
                ((row + u * 7 + 8) & 15) + 1,
                ((row + u * 11 + 12) & 15) + 1,
            };
            ds[row] = ai65nl_pack_ds(d16, mj[0], mj[1], mj[2], mj[3]);
            require(ai65nl_unpack_d_top(ds[row]) == GGML_FP16_TO_FP32(d16), "ds d_top roundtrip");
            for (int j = 0; j < 4; ++j) {
                require(ai65nl_unpack_m(ds[row], j) == mj[j], "ds sub-scale m_j roundtrip");
            }
            const float d_top = GGML_FP16_TO_FP32(d16);
            float dj[4];
            for (int j = 0; j < 4; ++j) {
                dj[j] = d_top * ((float) mj[j] * 0.0625f);
            }

            for (int h = 0; h < 2; ++h) {
                for (int p = 0; p < 32; ++p) {
                    const uint32_t s0 = (uint32_t) s_dist(rng), s1 = (uint32_t) s_dist(rng);
                    uint32_t code;
                    if ((p % 11) == 0) {
                        // Also exercise Bonus-23 outlier codes [2025..2047]
                        const uint32_t u11 = 2025u + (uint32_t) ((u * 32 + row + p) % 23);
                        code = ai65nl_encode_pair_u11(s0, s1, u11);
                    } else {
                        const uint32_t m0 = (uint32_t) m_dist(rng), m1 = (uint32_t) m_dist(rng);
                        code = ai65nl_encode_pair(s0, m0, s1, m1);
                    }

                    const int bit = p * 13;
                    const int wi  = bit >> 5;
                    const int bo  = bit & 31;
                    words[(h * 13 + wi) * 16 + row] |= (code << bo);
                    if (bo > 19) {
                        words[(h * 13 + wi + 1) * 16 + row] |= (code >> (32 - bo));
                    }

                    int q0 = 0, q1 = 0;
                    ai65nl_decode_pair_i(code, &q0, &q1);
                    const float dr = dj[h * 2 + (p >> 4)];
                    expected[(size_t) row * K + u * 128 + h * 64 + 2 * p + 0] = (float) q0 * dr;
                    expected[(size_t) row * K + u * 128 + h * 64 + 2 * p + 1] = (float) q1 * dr;
                }
            }

            // Also verify CUDA coop128 2-pair extraction order (p0 = nw*16 + 2*t, p2 = p0 + 8)
            for (int h = 0; h < 2; ++h) {
                const uint32_t * sw = words + h * 13 * 16;
                for (int nw = 0; nw < 2; ++nw) {
                    const float dr = dj[h * 2 + nw];
                    for (int t = 0; t < 4; ++t) {
                        const int p_arr[2] = { nw * 16 + 2 * t, nw * 16 + 8 + 2 * t };
                        for (int idx = 0; idx < 2; ++idx) {
                            const int p0   = p_arr[idx];
                            const int bit0 = p0 * 13;
                            const int wi0  = bit0 >> 5;
                            const int bo0  = bit0 & 31;
                            const int wi1  = (wi0 < 12) ? (wi0 + 1) : 12;
                            const uint32_t w0 = sw[wi0 * 16 + row];
                            const uint32_t w1 = sw[wi1 * 16 + row];
                            const uint32_t bits26 = (bo0 == 0) ? w0 : ((w0 >> bo0) | (w1 << (32 - bo0)));
                            const uint16_t c0 = (uint16_t) (bits26 & 0x1FFFu);
                            const uint16_t c1 = (uint16_t) ((bits26 >> 13) & 0x1FFFu);
                            int q0 = 0, q1 = 0, q2 = 0, q3 = 0;
                            ai65nl_decode_pair_i(c0, &q0, &q1);
                            ai65nl_decode_pair_i(c1, &q2, &q3);
                            require((float) q0 * dr == expected[(size_t) row * K + u * 128 + h * 64 + 2 * p0 + 0], "coop pair c0[0]");
                            require((float) q1 * dr == expected[(size_t) row * K + u * 128 + h * 64 + 2 * p0 + 1], "coop pair c0[1]");
                            require((float) q2 * dr == expected[(size_t) row * K + u * 128 + h * 64 + 2 * p0 + 2], "coop pair c1[0]");
                            require((float) q3 * dr == expected[(size_t) row * K + u * 128 + h * 64 + 2 * p0 + 3], "coop pair c1[1]");
                        }
                    }
                }
            }
        }
    }

    std::vector<float> got((size_t) 16 * K, 0.0f);
    ai65nl_dequantize_slab_rotated(slab.data(), got.data(), K);
    for (size_t i = 0; i < got.size(); ++i) {
        require(got[i] == expected[i], "bit-packing exact dequant round-trip == 0 error");
    }
}

static void test_wht_and_quant_quality(void) {
    std::mt19937 rng(999);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int K : {128, 256, 384, 1024, 1152, 2304}) {
        const int M = 32;
        std::vector<float> w((size_t) M * K);
        for (float & v : w) v = nd(rng);

        // Rotation invertibility check on row 0
        std::vector<float> rot(w.begin(), w.begin() + K);
        ai65nl_rotate_row(rot.data(), rot.data(), K);
        ai65nl_unrotate_row(rot.data(), K);
        const double rot_sqnr = calc_sqnr_db(w.data(), rot.data(), K);
        require(rot_sqnr > 110.0, "WHT rotate->unrotate exact orthogonality");

        // Quantize -> Dequantize SQNR check on N(0,1)
        const size_t sb = ai65nl_slab_bytes(K);
        std::vector<uint8_t> qbuf((M / 16) * sb);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_quantize_slab(w.data() + (size_t) s * 16 * K, K, qbuf.data() + (size_t) s * sb);
        }
        std::vector<float> dq((size_t) M * K);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_dequantize_slab(qbuf.data() + (size_t) s * sb, dq.data() + (size_t) s * 16 * K, K);
        }
        const double sqnr = calc_sqnr_db(w.data(), dq.data(), w.size());
        std::printf("  [CPU N(0,1)] K=%4d  AI65NL-s32i4 weight SQNR = %.2f dB\n", K, sqnr);
        require(sqnr >= 37.2, "N(0,1) AI65NL-s32i4 weight SQNR >= 37.2 dB");
    }

    // Verify D_top FP16 subnormal-safety on tiny weights (std = 3e-3 -> d_top ~ 7e-5 > FP16 normal min 6.1e-5!)
    {
        const int K = 256, M = 16;
        std::vector<float> w((size_t) M * K);
        for (float & v : w) v = nd(rng) * 3e-3f;
        std::vector<uint8_t> qbuf(ai65nl_slab_bytes(K));
        ai65nl_quantize_slab(w.data(), K, qbuf.data());
        std::vector<float> dq((size_t) M * K);
        ai65nl_dequantize_slab(qbuf.data(), dq.data(), K);
        const double sqnr = calc_sqnr_db(w.data(), dq.data(), w.size());
        std::printf("  [CPU tiny-scale D_top safety std=3e-3] K=256 SQNR = %.2f dB\n", sqnr);
        require(sqnr >= 37.0, "tiny-scale D_top avoids FP16 subnormal collapse");
    }

    // Check Outl100x weight & activation dot product accuracy
    {
        const int K = 1152, M = 32;
        std::vector<float> w((size_t) M * K);
        std::vector<float> x(K);
        for (size_t i = 0; i < w.size(); ++i) {
            w[i] = nd(rng) * ((i % 100 == 7) ? 100.0f : 1.0f);
        }
        for (int i = 0; i < K; ++i) {
            x[i] = nd(rng) * ((i % 100 == 13) ? 100.0f : 1.0f);
        }

        const size_t sb = ai65nl_slab_bytes(K);
        std::vector<uint8_t> qbuf((M / 16) * sb);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_quantize_slab(w.data() + (size_t) s * 16 * K, K, qbuf.data() + (size_t) s * sb);
        }
        std::vector<float> dq((size_t) M * K);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_dequantize_slab(qbuf.data() + (size_t) s * sb, dq.data() + (size_t) s * 16 * K, K);
        }

        std::vector<float> y_vec(M, 0.0f);
        std::vector<double> y_ref(M, 0.0);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_vec_dot_slab(qbuf.data() + (size_t) s * sb, K, x.data(), y_vec.data() + s * 16);
        }
        for (int r = 0; r < M; ++r) {
            double acc = 0.0;
            for (int c = 0; c < K; ++c) {
                acc += (double) dq[(size_t) r * K + c] * (double) x[c];
            }
            y_ref[r] = acc;
        }
        double num = 0.0, den = 0.0, max_rel = 0.0;
        for (int r = 0; r < M; ++r) {
            const double diff = std::abs((double) y_vec[r] - y_ref[r]);
            num += diff * diff;
            den += y_ref[r] * y_ref[r];
            max_rel = std::max(max_rel, diff / (std::abs(y_ref[r]) + 1e-6));
        }
        const double rel_rmse = std::sqrt(num / (den + 1e-12));
        std::printf("  [CPU Outl100x vec_dot] K=1152 rel_rmse=%.3e max_rel=%.3e\n", rel_rmse, max_rel);
        require(rel_rmse < 1e-4 && max_rel < 1e-4, "Outl100x vec_dot rel error < 1e-4");
    }
}

static void test_ggml_cpu_graph_ops(void) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    require(cpu != nullptr, "ggml_backend_cpu_init");

    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1) MUL_MAT cases: (M, N, K) including K=1152 and N=1, 9, 17
    struct CaseMM { int64_t M, N, K; };
    const CaseMM mm_cases[] = {
        { 48,  1, 1152 },
        { 64,  9, 1024 },
        { 64, 17, 2304 },
    };
    for (const auto & tc : mm_cases) {
        const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_init_params params = { ctx_buf.size(), ctx_buf.data(), true };
        ggml_context * ctx = ggml_init(params);

        ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_AI65NL, tc.K, tc.M);
        ggml_tensor * X = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, tc.K, tc.N);
        ggml_tensor * Y = ggml_mul_mat(ctx, W, X);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, Y);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        require(buf != nullptr, "alloc cpu graph tensors");

        std::vector<float> w_f32((size_t) tc.M * tc.K);
        for (float & v : w_f32) v = nd(rng) * 0.05f;
        std::vector<uint8_t> w_q(ggml_nbytes(W));
        ggml_quantize_chunk(GGML_TYPE_AI65NL, w_f32.data(), w_q.data(), 0, tc.M, tc.K, nullptr);
        ggml_backend_tensor_set(W, w_q.data(), 0, w_q.size());

        std::vector<float> x_f32((size_t) tc.N * tc.K);
        for (size_t i = 0; i < x_f32.size(); ++i) {
            x_f32[i] = nd(rng) * ((i % 97 == 5) ? 50.0f : 1.0f);
        }
        ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));

        require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "CPU MUL_MAT graph compute");

        std::vector<float> y_got((size_t) tc.N * tc.M);
        ggml_backend_tensor_get(Y, y_got.data(), 0, y_got.size() * sizeof(float));

        // Dequantize AI65NL weights and check FP64 reference
        std::vector<float> w_dq((size_t) tc.M * tc.K);
        const size_t sb = ai65nl_slab_bytes(tc.K);
        for (int64_t s = 0; s < tc.M / 16; ++s) {
            ai65nl_dequantize_slab(w_q.data() + (size_t) s * sb, w_dq.data() + (size_t) s * 16 * tc.K, tc.K);
        }

        double sum_e2 = 0.0, sum_r2 = 0.0, max_abs = 0.0;
        for (int64_t n = 0; n < tc.N; ++n) {
            for (int64_t m = 0; m < tc.M; ++m) {
                double acc = 0.0;
                for (int64_t k = 0; k < tc.K; ++k) {
                    acc += (double) w_dq[(size_t) m * tc.K + k] * (double) x_f32[(size_t) n * tc.K + k];
                }
                const double g = (double) y_got[(size_t) n * tc.M + m];
                const double diff = std::abs(g - acc);
                sum_e2 += diff * diff;
                sum_r2 += acc * acc;
                max_abs = std::max(max_abs, diff);
            }
        }
        const double rel_rmse = std::sqrt(sum_e2 / (sum_r2 + 1e-12));
        const double rms_y    = std::sqrt(sum_r2 / (double) (tc.N * tc.M));
        const double max_norm = max_abs / (rms_y + 1e-4);
        std::printf("  [CPU graph MUL_MAT] M=%3lld N=%2lld K=%4lld rel_rmse=%.3e max_norm=%.3e\n",
                    (long long) tc.M, (long long) tc.N, (long long) tc.K, rel_rmse, max_norm);
        require(rel_rmse < 1e-5 && max_norm < 1e-4, "CPU graph MUL_MAT rel_rmse < 1e-5 && max_norm < 1e-4");

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    // 2) MUL_MAT_ID graph on CPU (n_expert=8, n_used=3, n_tok=5, M=32, K=1152)
    for (int ne11 : {1, 3}) {
        const int64_t M = 32, K = 1152, n_expert = 8, n_used = 3, n_tok = 5;
        const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> ctx_buf(ctx_size);
        ggml_init_params params = { ctx_buf.size(), ctx_buf.data(), true };
        ggml_context * ctx = ggml_init(params);

        ggml_tensor * W   = ggml_new_tensor_3d(ctx, GGML_TYPE_AI65NL, K, M, n_expert);
        ggml_tensor * X   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, ne11, n_tok);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tok);
        ggml_tensor * Y   = ggml_mul_mat_id(ctx, W, X, ids);
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, Y);

        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        require(buf != nullptr, "alloc cpu MUL_MAT_ID tensors");

        std::vector<float> w_f32((size_t) n_expert * M * K);
        for (float & v : w_f32) v = nd(rng) * 0.05f;
        std::vector<uint8_t> w_q(ggml_nbytes(W));
        const size_t exp_bytes = (size_t) (M / 16) * ai65nl_slab_bytes(K);
        for (int64_t e = 0; e < n_expert; ++e) {
            ggml_quantize_chunk(GGML_TYPE_AI65NL,
                                w_f32.data() + (size_t) e * M * K,
                                w_q.data() + (size_t) e * exp_bytes,
                                0, M, K, nullptr);
        }
        ggml_backend_tensor_set(W, w_q.data(), 0, w_q.size());

        std::vector<float> x_f32((size_t) n_tok * ne11 * K);
        for (float & v : x_f32) v = nd(rng);
        ggml_backend_tensor_set(X, x_f32.data(), 0, x_f32.size() * sizeof(float));

        std::uniform_int_distribution<int32_t> edist(0, (int32_t) n_expert - 1);
        std::vector<int32_t> h_ids((size_t) n_tok * n_used);
        for (int32_t & id : h_ids) id = edist(rng);
        ggml_backend_tensor_set(ids, h_ids.data(), 0, h_ids.size() * sizeof(int32_t));

        require(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS, "CPU MUL_MAT_ID graph compute");

        std::vector<float> y_got((size_t) n_tok * n_used * M);
        ggml_backend_tensor_get(Y, y_got.data(), 0, y_got.size() * sizeof(float));

        std::vector<float> w_dq((size_t) n_expert * M * K);
        const size_t sb = ai65nl_slab_bytes(K);
        for (int64_t e = 0; e < n_expert; ++e) {
            for (int64_t s = 0; s < M / 16; ++s) {
                ai65nl_dequantize_slab(
                    w_q.data() + (size_t) e * exp_bytes + (size_t) s * sb,
                    w_dq.data() + ((size_t) e * M + (size_t) s * 16) * K,
                    K);
            }
        }

        double max_rel = 0.0;
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t u = 0; u < n_used; ++u) {
                const int e = h_ids[(size_t) t * n_used + u];
                const int64_t xs = (ne11 == 1) ? 0 : u;
                for (int64_t m = 0; m < M; ++m) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        acc += (double) w_dq[((size_t) e * M + m) * K + k] *
                               (double) x_f32[((size_t) t * ne11 + xs) * K + k];
                    }
                    const double g = (double) y_got[((size_t) t * n_used + u) * M + m];
                    const double rel = std::abs(g - acc) / (std::abs(acc) + 1e-4);
                    max_rel = std::max(max_rel, rel);
                }
            }
        }
        std::printf("  [CPU graph MUL_MAT_ID] ne11=%d M=32 K=1152 max_rel=%.3e\n", ne11, max_rel);
        require(max_rel < 1e-4, "CPU graph MUL_MAT_ID max_rel < 1e-4");

        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(cpu);
}

static bool test_real_gguf_tensor(const char * path, const char * label, bool want_non256) {
    FILE * f = std::fopen(path, "rb");
    if (!f) {
        std::printf("  [SKIP real-weight] %s not readable\n", path);
        return false;
    }

    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gparams = { /*no_alloc=*/ true, /*ctx=*/ &meta_ctx };
    struct gguf_context * gctx = gguf_init_from_file(path, gparams);
    if (!gctx || !meta_ctx) {
        std::fclose(f);
        if (gctx) gguf_free(gctx);
        return false;
    }

    const int64_t n_tensors = gguf_get_n_tensors(gctx);
    int chosen_idx = -1;
    struct ggml_tensor * chosen_t = nullptr;
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gctx, i);
        struct ggml_tensor * t = ggml_get_tensor(meta_ctx, name);
        if (!t || (t->type != GGML_TYPE_BF16 && t->type != GGML_TYPE_F16 && t->type != GGML_TYPE_F32)) {
            continue;
        }
        if ((t->ne[0] % 128) != 0 || t->ne[1] < 64) {
            continue;
        }
        if (want_non256 && (t->ne[0] % 256) == 0) {
            continue;
        }
        if (!want_non256 && (t->ne[0] % 256) != 0) {
            continue;
        }
        chosen_idx = (int) i;
        chosen_t = t;
        if (std::strstr(name, "blk.0.ffn_gate") || std::strstr(name, "blk.0.ffn_down")) {
            break;
        }
    }

    if (chosen_idx < 0 || !chosen_t) {
        std::printf("  [SKIP %s] no matching %s tensor found\n",
                    label, want_non256 ? "K%128==0 && K%256!=0" : "K%256==0");
        std::fclose(f);
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }

    const int64_t K = chosen_t->ne[0];
    const int64_t M = 64; // first 4 slabs (64 rows)
    const size_t data_off = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, chosen_idx);
    const size_t src_row_bytes = ggml_row_size(chosen_t->type, K);
    std::vector<uint8_t> raw((size_t) M * src_row_bytes);

    if (fseeko(f, (off_t) data_off, SEEK_SET) != 0 ||
            std::fread(raw.data(), 1, raw.size(), f) != raw.size()) {
        std::fclose(f);
        gguf_free(gctx);
        ggml_free(meta_ctx);
        return false;
    }
    std::fclose(f);

    std::vector<float> w_f32((size_t) M * K);
    if (chosen_t->type == GGML_TYPE_BF16) {
        const ggml_bf16_t * src = reinterpret_cast<const ggml_bf16_t *>(raw.data());
        for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = GGML_BF16_TO_FP32(src[i]);
    } else if (chosen_t->type == GGML_TYPE_F16) {
        const ggml_fp16_t * src = reinterpret_cast<const ggml_fp16_t *>(raw.data());
        for (size_t i = 0; i < w_f32.size(); ++i) w_f32[i] = GGML_FP16_TO_FP32(src[i]);
    } else {
        std::memcpy(w_f32.data(), raw.data(), w_f32.size() * sizeof(float));
    }

    std::vector<uint8_t> q_ai65((size_t) (M / 16) * ai65nl_slab_bytes(K));
    ggml_quantize_chunk(GGML_TYPE_AI65NL, w_f32.data(), q_ai65.data(), 0, M, K, nullptr);
    std::vector<float> dq_ai65((size_t) M * K);
    for (int64_t s = 0; s < M / 16; ++s) {
        ai65nl_dequantize_slab(q_ai65.data() + (size_t) s * ai65nl_slab_bytes(K),
                               dq_ai65.data() + (size_t) s * 16 * K, K);
    }
    const double sqnr_ai65 = calc_sqnr_db(w_f32.data(), dq_ai65.data(), w_f32.size());

    // Matvec Outl100x SQNR check
    std::mt19937 rng(31415);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x_outl((size_t) K);
    for (int64_t k = 0; k < K; ++k) {
        x_outl[(size_t) k] = nd(rng) * ((k % 100 == 17) ? 100.0f : 1.0f);
    }
    std::vector<float> y_ref(M, 0.0f), y_ai65(M, 0.0f);
    for (int64_t m = 0; m < M; ++m) {
        double acc = 0.0;
        for (int64_t k = 0; k < K; ++k) acc += (double) w_f32[(size_t) m * K + k] * (double) x_outl[(size_t) k];
        y_ref[(size_t) m] = (float) acc;
    }
    for (int64_t s = 0; s < M / 16; ++s) {
        ai65nl_vec_dot_slab(q_ai65.data() + (size_t) s * ai65nl_slab_bytes(K),
                            K, x_outl.data(), y_ai65.data() + (size_t) s * 16);
    }
    const double mv_sqnr_ai65 = calc_sqnr_db(y_ref.data(), y_ai65.data(), M);

    double sqnr_q6k = 0.0;
    double mv_sqnr_q6k = 0.0;
    if ((K % 256) == 0) {
        const struct ggml_type_traits * q6t = ggml_get_type_traits(GGML_TYPE_Q6_K);
        std::vector<uint8_t> q_q6k((size_t) M * ggml_row_size(GGML_TYPE_Q6_K, K));
        ggml_quantize_chunk(GGML_TYPE_Q6_K, w_f32.data(), q_q6k.data(), 0, M, K, nullptr);
        std::vector<float> dq_q6k((size_t) M * K);
        for (int64_t m = 0; m < M; ++m) {
            q6t->to_float(q_q6k.data() + (size_t) m * ggml_row_size(GGML_TYPE_Q6_K, K),
                          dq_q6k.data() + (size_t) m * K, K);
        }
        sqnr_q6k = calc_sqnr_db(w_f32.data(), dq_q6k.data(), w_f32.size());

        std::vector<float> y_q6k(M, 0.0f);
        for (int64_t m = 0; m < M; ++m) {
            double acc = 0.0;
            for (int64_t k = 0; k < K; ++k) acc += (double) dq_q6k[(size_t) m * K + k] * (double) x_outl[(size_t) k];
            y_q6k[(size_t) m] = (float) acc;
        }
        mv_sqnr_q6k = calc_sqnr_db(y_ref.data(), y_q6k.data(), M);
        std::printf("  [CPU real %s: %s K=%lld] AI65NL W=%.2f dB MV(Outl100x)=%.2f dB  |  Q6_K W=%.2f dB MV(Outl100x)=%.2f dB\n",
                    label, gguf_get_tensor_name(gctx, chosen_idx), (long long) K,
                    sqnr_ai65, mv_sqnr_ai65, sqnr_q6k, mv_sqnr_q6k);
        require(sqnr_ai65 > sqnr_q6k + 0.8, "AI65NL beats Q6_K by >0.8 dB on real weights");
    } else {
        std::printf("  [CPU real %s: %s K=%lld (non-256 MoE)] AI65NL W=%.2f dB MV(Outl100x)=%.2f dB  (Q6_K unsupported)\n",
                    label, gguf_get_tensor_name(gctx, chosen_idx), (long long) K,
                    sqnr_ai65, mv_sqnr_ai65);
    }

    require(sqnr_ai65 >= 33.0 && mv_sqnr_ai65 >= 33.0, "Real tensor AI65NL quality >= 33 dB");
    gguf_free(gctx);
    ggml_free(meta_ctx);
    return true;
}

static void test_shfl_and_s128_imma_ref(void) {
    // 1) Exhaustive 2048/2048 verification of div45 + 1-register SHFL.IDX tables (S8 and FP16 H2)
    static const uint16_t rmag_s8[32] = {
        (uint16_t)(  1u | ( 70u << 8)), (uint16_t)(  3u | ( 73u << 8)),
        (uint16_t)(  5u | ( 76u << 8)), (uint16_t)(  7u | ( 79u << 8)),
        (uint16_t)(  8u | ( 82u << 8)), (uint16_t)( 10u | ( 86u << 8)),
        (uint16_t)( 12u | ( 90u << 8)), (uint16_t)( 14u | ( 94u << 8)),
        (uint16_t)( 16u | ( 98u << 8)), (uint16_t)( 18u | (103u << 8)),
        (uint16_t)( 20u | (108u << 8)), (uint16_t)( 22u | (114u << 8)),
        (uint16_t)( 24u | (121u << 8)), (uint16_t)( 26u | (  4u << 8)),
        (uint16_t)( 28u | ( 11u << 8)), (uint16_t)( 30u | ( 19u << 8)),
        (uint16_t)( 32u | ( 27u << 8)), (uint16_t)( 34u | ( 35u << 8)),
        (uint16_t)( 36u | ( 43u << 8)), (uint16_t)( 38u | ( 55u << 8)),
        (uint16_t)( 40u | ( 62u << 8)), (uint16_t)( 42u | ( 75u << 8)),
        (uint16_t)( 44u | ( 88u << 8)), (uint16_t)( 47u | (105u << 8)),
        (uint16_t)( 49u | (127u << 8)), (uint16_t)( 51u | (127u << 8)),
        (uint16_t)( 54u | (127u << 8)), (uint16_t)( 56u | (127u << 8)),
        (uint16_t)( 59u | (127u << 8)), (uint16_t)( 61u | (127u << 8)),
        (uint16_t)( 64u | (127u << 8)), (uint16_t)( 67u | (127u << 8)),
    };
    static const uint32_t rmag_h2[32] = {
        0x54603c00u, 0x54904200u, 0x54c04500u, 0x54f04700u,
        0x55204800u, 0x55604900u, 0x55a04a00u, 0x55e04b00u,
        0x56204c00u, 0x56704c80u, 0x56c04d00u, 0x57204d80u,
        0x57904e00u, 0x44004e80u, 0x49804f00u, 0x4cc04f80u,
        0x4ec05000u, 0x50605040u, 0x51605080u, 0x52e050c0u,
        0x53c05100u, 0x54b05140u, 0x55805180u, 0x569051e0u,
        0x57f05220u, 0x57f05260u, 0x57f052c0u, 0x57f05300u,
        0x57f05360u, 0x57f053a0u, 0x57f05400u, 0x57f05430u,
    };
    static const uint32_t lut_h2[2048]  = AI65NL_PAIR_LUT_H2_INIT;
    static const uint16_t lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

    for (uint32_t u11 = 0; u11 < 2048u; ++u11) {
        const uint32_t q = (u11 * 1457u) >> 16;
        const uint32_t r = u11 - q * 45u;
        uint32_t i0 = r;
        uint32_t i1 = q;
        if (q == 45u) {
            i0 = ((r < 11u) || (r == 22u)) ? 56u : (34u + r);
            i1 = (r < 11u) ? (45u + r) : 56u;
        }
        const uint32_t m0 = (rmag_s8[i0 & 31u] >> ((i0 >> 2) & 8u)) & 0xFFu;
        const uint32_t m1 = (rmag_s8[i1 & 31u] >> ((i1 >> 2) & 8u)) & 0xFFu;
        const uint16_t got_u16 = (uint16_t) (m0 | (m1 << 8));
        require(got_u16 == lut_u16[u11], "div45 + SHFL rmag_s8 matches PAIR_LUT_U16");

        const uint32_t h0 = (i0 & 32u) ? (rmag_h2[i0 & 31u] >> 16) : (rmag_h2[i0 & 31u] & 0xFFFFu);
        const uint32_t h1 = (i1 & 32u) ? (rmag_h2[i1 & 31u] >> 16) : (rmag_h2[i1 & 31u] & 0xFFFFu);
        const uint32_t got_h2 = h0 | (h1 << 16);
        require(got_h2 == lut_h2[u11], "div45 + SHFL rmag_h2 matches PAIR_LUT_H2");
    }

    // 2) Verify A8_H_s128 packing bijection + XOR swizzle + magic_i2f K=128 INT32 accumulation + Outl100x SQNR
    for (int K : { 1152, 2304, 2048 }) {
        const int M = 32;
        const int N = 16;
        const int nk = K / 128;
        std::mt19937 rng(777 + K);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        std::vector<float> W((size_t) M * K), X((size_t) N * K);
        for (size_t i = 0; i < W.size(); ++i) W[i] = 0.05f * nd(rng);
        for (size_t i = 0; i < X.size(); ++i) {
            float v = nd(rng);
            if ((i % 100) == 17) v *= 100.0f;
            X[i] = v;
        }
        std::vector<uint8_t> Wq((size_t) M * ggml_row_size(GGML_TYPE_AI65NL, K));
        ggml_quantize_chunk(GGML_TYPE_AI65NL, W.data(), Wq.data(), 0, M, K, nullptr);

        // Rotate + pack A8_H_s128 exactly as k_ai65nl_act_s128_rot{128,256}
        std::vector<int8_t> Xq((size_t) N * K, 0);
        std::vector<float>  Xs((size_t) N * nk, 0.0f);
        std::vector<float>  Xr(K);
        for (int n = 0; n < N; ++n) {
            ai65nl_rotate_row(X.data() + (size_t) n * K, Xr.data(), K);
            for (int u = 0; u < nk; ++u) {
                float amax = 0.0f;
                for (int k = 0; k < 128; ++k) amax = std::max(amax, std::fabs(Xr[u * 128 + k]));
                const float sc = amax * (1.0f / 2032.0f); // 1/16 folded into Xs!
                Xs[(size_t) n * nk + u] = sc;
                const float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                uint32_t * out_u32 = reinterpret_cast<uint32_t *>(Xq.data() + (size_t) n * K + u * 128);
                for (int hl = 0; hl < 16; ++hl) {
                    uint32_t w0 = 0u, w1 = 0u;
                    for (int b = 0; b < 4; ++b) {
                        int q0 = std::max(-127, std::min(127, (int) std::lrintf(Xr[u * 128 + hl * 8 + b] * inv_s)));
                        int q1 = std::max(-127, std::min(127, (int) std::lrintf(Xr[u * 128 + hl * 8 + 4 + b] * inv_s)));
                        w0 |= (uint32_t) (uint8_t) (int8_t) q0 << (b * 8);
                        w1 |= (uint32_t) (uint8_t) (int8_t) q1 << (b * 8);
                    }
                    const int j = hl >> 2, h = (hl >> 1) & 1, t0 = (hl & 1) * 2, t1 = t0 + 1;
                    out_u32[t0 * 8 + j * 2 + h] = w0;
                    out_u32[t1 * 8 + j * 2 + h] = w1;
                }
            }
        }

        // Simulate IMMA K=128 accumulation + XOR swizzle readback + magic_i2f conversion
        std::vector<float> Y_imma((size_t) N * M, 0.0f);
        std::vector<float> Y_fp32((size_t) N * M, 0.0f);
        std::vector<float> Y_orig((size_t) N * M, 0.0f);
        for (int n = 0; n < N; ++n) {
            for (int m = 0; m < M; ++m) {
                double acc = 0.0;
                for (int k = 0; k < K; ++k) acc += (double) W[(size_t) m * K + k] * (double) X[(size_t) n * K + k];
                Y_orig[(size_t) n * M + m] = (float) acc;
            }
            for (int s = 0; s < M / 16; ++s) {
                ai65nl_vec_dot_slab(Wq.data() + (size_t) s * ai65nl_slab_bytes(K), K,
                                    X.data() + (size_t) n * K, Y_fp32.data() + (size_t) n * M + s * 16);
            }
        }

        for (int s = 0; s < M / 16; ++s) {
            const uint8_t * slab = Wq.data() + (size_t) s * ai65nl_slab_bytes(K);
            for (int n = 0; n < N; ++n) {
                for (int r = 0; r < 16; ++r) {
                    float acc = 0.0f;
                    for (int u = 0; u < nk; ++u) {
                        const uint8_t * unit = slab + (size_t) u * 1728;
                        const uint32_t dsr = reinterpret_cast<const uint32_t *>(unit)[r];
                        const float d = ai65nl_unpack_d_top(dsr);
                        // Swizzle Xq[n, u] into 128 B buffer via xp = p ^ (n & 7), then read back
                        uint8_t sx[128];
                        for (int p = 0; p < 8; ++p) {
                            const int xp = p ^ (n & 7);
                            std::memcpy(sx + xp * 16, Xq.data() + (size_t) n * K + u * 128 + p * 16, 16);
                        }
                        float fdot = 0.0f;
                        for (int j = 0; j < 4; ++j) {
                            const int h  = j >> 1;
                            const int jh = j & 1;
                            const uint32_t * sw = reinterpret_cast<const uint32_t *>(unit + 64) + h * 208;
                            int32_t dot_i32 = 0x4B400000;
                            for (int t = 0; t < 4; ++t) {
                                const int xp = (2 * t + (j >> 1)) ^ (n & 7);
                                const uint32_t * xv = reinterpret_cast<const uint32_t *>(sx + xp * 16);
                                const uint32_t b0 = xv[(j & 1) * 2 + 0];
                                const uint32_t b1 = xv[(j & 1) * 2 + 1];
                                auto read_s8x4 = [&](int p_pair) -> uint32_t {
                                    const int bit = p_pair * 13;
                                    const int wi  = bit >> 5;
                                    const int bo  = bit & 31;
                                    const uint32_t w0 = sw[wi * 16 + r];
                                    const uint32_t w1 = sw[((wi < 12) ? (wi + 1) : 12) * 16 + r];
                                    const uint32_t bits26 = (bo == 0) ? w0 : ((w0 >> bo) | (w1 << (32 - bo)));
                                    const uint32_t p0123 = (uint32_t) lut_u16[bits26 & 0x7FFu] |
                                                           ((uint32_t) lut_u16[(bits26 >> 13) & 0x7FFu] << 16);
                                    return ref_apply_sign_4x_s8(p0123, bits26);
                                };
                                const uint32_t a0 = read_s8x4(jh * 16 + 2 * t);
                                const uint32_t a2 = read_s8x4(jh * 16 + 2 * t + 8);
                                for (int bb = 0; bb < 4; ++bb) {
                                    dot_i32 += (int) (int8_t) ((a0 >> (bb * 8)) & 0xFFu) * (int) (int8_t) ((b0 >> (bb * 8)) & 0xFFu);
                                    dot_i32 += (int) (int8_t) ((a2 >> (bb * 8)) & 0xFFu) * (int) (int8_t) ((b1 >> (bb * 8)) & 0xFFu);
                                }
                            }
                            float fj;
                            std::memcpy(&fj, &dot_i32, sizeof(fj));
                            fj -= 12582912.0f;
                            fdot = std::fmaf(fj, (float) ai65nl_unpack_m(dsr, j), fdot);
                        }
                        acc += fdot * (d * Xs[(size_t) n * nk + u]);
                    }
                    Y_imma[(size_t) n * M + s * 16 + r] = acc;
                }
            }
        }

        double se = 0.0, sb = 0.0;
        for (size_t i = 0; i < Y_imma.size(); ++i) {
            const double d = (double) Y_imma[i] - (double) Y_fp32[i];
            se += d * d;
            sb += (double) Y_fp32[i] * (double) Y_fp32[i];
        }
        const double nmse = se / (sb + 1e-12);
        const double orig_db = calc_sqnr_db(Y_orig.data(), Y_imma.data(), Y_imma.size());
        std::printf("  [CPU A8_H_s128 IMMA-sim Outl100x] K=%4d nmse=%.2e origSQNR=%.2f dB\n", K, nmse, orig_db);
        require(nmse < 3e-5 && orig_db >= 35.0, "A8_H_s128 IMMA sim matches FP32 within 3e-5 nmse and >= 35 dB origSQNR");
    }
}

// Verify T=1 v2 inline 32-lane WHT128/WHT256, half-slab 7-word funnelshift bit-extract,
// branchless SHFL.IDX decoder, and end-to-end T=1 v2 full/half-slab dot product (nmse < 1e-12!).
static void test_t1_v2_inline_wht_and_halfslab(void) {
    static const uint32_t rmag_h2[32] = {
        0x54603c00u, 0x54904200u, 0x54c04500u, 0x54f04700u,
        0x55204800u, 0x55604900u, 0x55a04a00u, 0x55e04b00u,
        0x56204c00u, 0x56704c80u, 0x56c04d00u, 0x57204d80u,
        0x57904e00u, 0x44004e80u, 0x49804f00u, 0x4cc04f80u,
        0x4ec05000u, 0x50605040u, 0x51605080u, 0x52e050c0u,
        0x53c05100u, 0x54b05140u, 0x55805180u, 0x569051e0u,
        0x57f05220u, 0x57f05260u, 0x57f052c0u, 0x57f05300u,
        0x57f05360u, 0x57f053a0u, 0x57f05400u, 0x57f05430u,
    };
    static const uint32_t lut_h2[2048]  = AI65NL_PAIR_LUT_H2_INIT;
    static const uint16_t lut_u16[2048] = AI65NL_PAIR_LUT_U16_INIT;

    // 0. Exhaustive 2048/2048 check of 4 KB uint16_t LUT + 0x6400 (1024.0h) FP16 magic unpack
    for (uint32_t u11 = 0; u11 < 2048u; ++u11) {
        const uint32_t mu16 = (uint32_t) lut_u16[u11];
        const uint16_t h0_b = (uint16_t) (0x6400u | (mu16 & 0xFFu));
        const uint16_t h1_b = (uint16_t) (0x6400u | ((mu16 >> 8) & 0xFFu));
        const float f0 = GGML_FP16_TO_FP32(h0_b) - 1024.0f;
        const float f1 = GGML_FP16_TO_FP32(h1_b) - 1024.0f;
        const uint32_t got_h2 = (uint32_t) ai65nl_fp32_to_fp16(f0) | ((uint32_t) ai65nl_fp32_to_fp16(f1) << 16);
        require(got_h2 == lut_h2[u11], "4 KB u16 LUT + 0x6400 FP16 magic matches PAIR_LUT_H2 2048/2048");
    }

    // 1. Exhaustive 2048/2048 check of branchless SHFL.IDX formula in ai65nl_decode_pair_f2_v2
    for (uint32_t u11 = 0; u11 < 2048u; ++u11) {
        const uint32_t q = (u11 * 1457u) >> 16;
        const uint32_t r = u11 - q * 45u;
        const bool is_b  = (q == 45u);
        const bool lo_b  = (r < 11u);
        const uint32_t bi0 = (lo_b | (r == 22u)) ? 56u : (34u + r);
        const uint32_t bi1 = lo_b ? (45u + r) : 56u;
        const uint32_t i0  = is_b ? bi0 : r;
        const uint32_t i1  = is_b ? bi1 : q;
        const uint32_t w0  = rmag_h2[i0 & 31u];
        const uint32_t w1  = rmag_h2[i1 & 31u];
        const uint32_t h0  = (i0 & 32u) ? (w0 >> 16) : (w0 & 0xFFFFu);
        const uint32_t h1  = (i1 & 32u) ? (w1 >> 16) : (w1 & 0xFFFFu);
        const uint32_t got = (h0 & 0xFFFFu) | ((h1 & 0xFFFFu) << 16);
        require(got == lut_h2[u11], "branchless T1 v2 SHFL.IDX matches PAIR_LUT_H2 2048/2048");
    }

    // 2. Simulate 32-lane WHT128 and WHT256 + full-slab & half-slab direct dot vs ai65nl_vec_dot_slab
    auto sim_inline_wht128 = [](const float * X_blk, float * out128) {
        float lane_v[32][4];
        constexpr float nrm = 0.08838834764831845f;
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t sw = ai4_sign_bits[lane >> 3];
            const int sbase = (lane & 7) << 2;
            float v0 = X_blk[lane * 4 + 0] * (((sw >> (sbase + 0)) & 1u) ? -nrm : nrm);
            float v1 = X_blk[lane * 4 + 1] * (((sw >> (sbase + 1)) & 1u) ? -nrm : nrm);
            float v2 = X_blk[lane * 4 + 2] * (((sw >> (sbase + 2)) & 1u) ? -nrm : nrm);
            float v3 = X_blk[lane * 4 + 3] * (((sw >> (sbase + 3)) & 1u) ? -nrm : nrm);
            { float a = v0, b = v1; v0 = a + b; v1 = a - b; }
            { float a = v2, b = v3; v2 = a + b; v3 = a - b; }
            { float a = v0, b = v2; v0 = a + b; v2 = a - b; }
            { float a = v1, b = v3; v1 = a + b; v3 = a - b; }
            lane_v[lane][0] = v0; lane_v[lane][1] = v1; lane_v[lane][2] = v2; lane_v[lane][3] = v3;
        }
        for (int m = 1; m < 32; m <<= 1) {
            float nxt[32][4];
            for (int lane = 0; lane < 32; ++lane) {
                for (int q = 0; q < 4; ++q) {
                    const float o = lane_v[lane ^ m][q];
                    nxt[lane][q] = (lane & m) ? (o - lane_v[lane][q]) : (lane_v[lane][q] + o);
                }
            }
            std::memcpy(lane_v, nxt, sizeof(lane_v));
        }
        for (int lane = 0; lane < 32; ++lane) {
            for (int q = 0; q < 4; ++q) {
                out128[lane * 4 + q] = lane_v[lane][q];
            }
        }
    };

    auto sim_inline_wht256 = [](const float * X_blk, float * out256) {
        float lane_v[32][8];
        constexpr float nrm = 0.0625f;
        for (int lane = 0; lane < 32; ++lane) {
            const uint32_t sw = ai4_sign_bits[lane >> 2];
            const int sbase = (lane & 3) << 3;
            for (int q = 0; q < 8; ++q) {
                lane_v[lane][q] = X_blk[lane * 8 + q] * (((sw >> (sbase + q)) & 1u) ? -nrm : nrm);
            }
            for (int h = 1; h < 8; h <<= 1) {
                for (int q = 0; q < 8; ++q) {
                    if ((q & h) == 0) {
                        const float a = lane_v[lane][q], b = lane_v[lane][q + h];
                        lane_v[lane][q] = a + b;
                        lane_v[lane][q + h] = a - b;
                    }
                }
            }
        }
        for (int m = 1; m < 32; m <<= 1) {
            float nxt[32][8];
            for (int lane = 0; lane < 32; ++lane) {
                for (int q = 0; q < 8; ++q) {
                    const float o = lane_v[lane ^ m][q];
                    nxt[lane][q] = (lane & m) ? (o - lane_v[lane][q]) : (lane_v[lane][q] + o);
                }
            }
            std::memcpy(lane_v, nxt, sizeof(lane_v));
        }
        for (int lane = 0; lane < 32; ++lane) {
            for (int q = 0; q < 8; ++q) {
                out256[lane * 8 + q] = lane_v[lane][q];
            }
        }
    };

    auto funnel_r = [](uint32_t lo, uint32_t hi, uint32_t sh) -> uint32_t {
        sh &= 31u;
        return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
    };

    std::mt19937 rng(20261124);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (int K : { 1152, 2304, 8192 }) {
        const int M = 32;
        const int nk = K / 128;
        const int rb = (K % 256 == 0) ? 256 : 128;
        std::vector<float> W((size_t) M * K), X(K), Xrot_ref(K), Xrot_inline(K);
        for (size_t i = 0; i < W.size(); ++i) W[i] = nd(rng) * 0.05f;
        for (int i = 0; i < K; ++i) X[i] = nd(rng) * ((i % 97 == 11) ? 100.0f : 1.0f);

        ai65nl_rotate_row(X.data(), Xrot_ref.data(), K);
        if (rb == 256) {
            for (int b = 0; b < K; b += 256) sim_inline_wht256(X.data() + b, Xrot_inline.data() + b);
        } else {
            for (int b = 0; b < K; b += 128) sim_inline_wht128(X.data() + b, Xrot_inline.data() + b);
        }

        double se_wht = 0.0, sb_wht = 0.0;
        for (int i = 0; i < K; ++i) {
            const double d = (double) Xrot_inline[i] - (double) Xrot_ref[i];
            se_wht += d * d;
            sb_wht += (double) Xrot_ref[i] * (double) Xrot_ref[i];
        }
        const double nmse_wht = se_wht / (sb_wht + 1e-12);
        require(nmse_wht < 1e-12, "inline WHT128/WHT256 nmse < 1e-12 vs ai65nl_rotate_row");

        // Quantize slabs and compare half-slab 7-word funnelshift dot + full-slab 13-word dot vs ai65nl_vec_dot_slab
        const size_t sb = ai65nl_slab_bytes(K);
        std::vector<uint8_t> Wq((size_t) (M / 16) * sb);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_quantize_slab(W.data() + (size_t) s * 16 * K, K, Wq.data() + (size_t) s * sb);
        }

        std::vector<float> y_ref(M), y_half(M, 0.0f);
        for (int s = 0; s < M / 16; ++s) {
            ai65nl_vec_dot_slab(Wq.data() + (size_t) s * sb, K, X.data(), y_ref.data() + s * 16);
            const uint8_t * slab = Wq.data() + (size_t) s * sb;
            for (int m = 0; m < 16; ++m) {
                float total = 0.0f;
                for (int u = 0; u < nk; ++u) {
                    const uint8_t * unit = slab + (size_t) u * 1728;
                    const uint32_t dsm = reinterpret_cast<const uint32_t *>(unit)[m];
                    const float d_top = ai65nl_unpack_d_top(dsm);
                    const float * sx_u = Xrot_inline.data() + u * 128;
                    for (int q = 0; q < 4; ++q) {
                        const int h = q >> 1, hi_q = q & 1;
                        const uint32_t * words_hm = reinterpret_cast<const uint32_t *>(unit + 64) + (h * 13 + hi_q * 6) * 16 + m;
                        uint32_t w[7];
                        for (int i = 0; i < 7; ++i) w[i] = words_hm[i * 16];
                        const uint32_t sh = (uint32_t) (hi_q << 4);
                        for (int i = 0; i < 6; ++i) w[i] = funnel_r(w[i], w[i + 1], sh);
                        w[6] = funnel_r(w[6], 0u, sh);

                        float acc = 0.0f;
                        for (int p = 0; p < 16; ++p) {
                            const int bit = p * 13;
                            const int wi  = bit >> 5;
                            const int bo  = bit & 31;
                            const uint32_t raw = (bo <= 19) ? (w[wi] >> bo) : funnel_r(w[wi], w[wi + 1], (uint32_t) bo);
                            uint32_t mh2 = lut_h2[raw & 0x7FFu];
                            const uint32_t sm = (raw & 0x1800u) * 0x00080010u;
                            mh2 ^= (sm & 0x80008000u);
                            const float w0 = GGML_FP16_TO_FP32((uint16_t) (mh2 & 0xFFFFu));
                            const float w1 = GGML_FP16_TO_FP32((uint16_t) (mh2 >> 16));
                            acc = std::fmaf(w0, sx_u[q * 32 + 2 * p] * 0.0625f, acc);
                            acc = std::fmaf(w1, sx_u[q * 32 + 2 * p + 1] * 0.0625f, acc);
                        }
                        const float fm_q = (float) ai65nl_unpack_m(dsm, q);
                        total += acc * (d_top * fm_q);
                    }
                }
                y_half[s * 16 + m] = total;
            }
        }

        double se = 0.0, sden = 0.0;
        for (int i = 0; i < M; ++i) {
            const double d = (double) y_half[i] - (double) y_ref[i];
            se += d * d;
            sden += (double) y_ref[i] * (double) y_ref[i];
        }
        const double nmse_dot = se / (sden + 1e-12);
        std::printf("  [CPU T1-v2 inline-WHT%d + half-slab Outl100x] K=%4d wht_nmse=%.2e dot_nmse=%.2e\n",
                    rb, K, nmse_wht, nmse_dot);
        require(nmse_dot < 1e-12, "T1 v2 inline-WHT + half-slab dot nmse < 1e-12 vs ai65nl_vec_dot_slab");
    }
}

int main(void) {
    std::printf("test-ai65nl-cpu: running pure CPU checks...\n");
    test_format_metadata();
    test_fp16_and_luts();
    test_shfl_and_s128_imma_ref();
    test_t1_v2_inline_wht_and_halfslab();
    test_bit_packing_roundtrip();
    test_wht_and_quant_quality();
    test_ggml_cpu_graph_ops();

    test_real_gguf_tensor("/mnt/data/kaienc/stepA/q35_4b-bf16.gguf", "q35_4b-bf16", false);
    test_real_gguf_tensor("/mnt/data/inkling2/Inkling-2-Mini-truth-BF16S.gguf", "Inkling-2-Mini", true);

    std::printf("test-ai65nl-cpu: ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
