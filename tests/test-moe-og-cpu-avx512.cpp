// Standalone parity & microbenchmark suite for runtime multi-ISA CPU-in-place MoE split kernels
// (AVX-512 VBMI+VNNI, AVX2+FMA, scalar) across MXFP4, AIF25_V3/AIF25_V3_128, Q4_K, and IQ4_XS,
// plus full llama_moe_og_cpu_pool 1-barrier flow pipeline (gate-less ReLU^2 & gated SwiGLU) for T = 1..8.
//
// Usage:
//   test-moe-og-cpu-avx512          -> runs full correctness / parity / policy unit tests
//   test-moe-og-cpu-avx512 --bench  -> runs unit tests + cold-RAM DDR5 microbenchmark (E=64 experts, K1=768, F=4096)

#include "ggml.h"
#include "ggml-aif25v3.h"
#include "ggml-moe-onegraph.h"
#include "llama-moe-og-cpu-kernels.h"
#include "llama-moe-og-cpu-split.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); return 1; } } while (0)

static void set_env_var(const char * k, const char * v) {
#if defined(_WIN32)
    _putenv_s(k, v ? v : "");
#else
    if (v == nullptr) {
        unsetenv(k);
    } else {
        setenv(k, v, 1);
    }
#endif
}

struct err_metrics {
    double max_abs = 0.0;
    double cosine  = 1.0;
};

static err_metrics compare_vecs(const float * a, const float * b, size_t n) {
    err_metrics m;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = a[i];
        const double vb = b[i];
        m.max_abs = std::max(m.max_abs, std::fabs(va - vb));
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    if (na > 0.0 && nb > 0.0) {
        m.cosine = dot / (std::sqrt(na) * std::sqrt(nb));
    } else if (na == 0.0 && nb == 0.0) {
        m.cosine = 1.0;
    } else {
        m.cosine = 0.0;
    }
    return m;
}

static void fill_rand_f32(std::vector<float> & v, uint32_t seed, float scale = 1.0f, float zero_prob = 0.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, scale);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    for (float & x : v) {
        x = (zero_prob > 0.0f && ud(rng) < zero_prob) ? 0.0f : nd(rng);
    }
}

// Reference FP32 weight dequantization for a single expert matrix [R, K]
static void dequant_matrix_f32(ggml_type type, const void * data, int64_t R, int64_t K, std::vector<float> & out) {
    out.assign((size_t) R * (size_t) K, 0.0f);
    if (ggml_is_aif25_v3(type)) {
        for (int64_t g = 0; g < R / AIF25_V3_SLAB_ROWS; ++g) {
            ggml_aif25_v3_dequantize_slab(type, data, K, g, out.data() + (size_t) g * AIF25_V3_SLAB_ROWS * (size_t) K);
        }
        return;
    }
    const auto * traits = ggml_get_type_traits(type);
    const size_t rb = ggml_row_size(type, K);
    const char * base = (const char *) data;
    for (int64_t r = 0; r < R; ++r) {
        traits->to_float(base + (size_t) r * rb, out.data() + (size_t) r * (size_t) K, K);
    }
}

// =================================================================================================
// 1. Kernel-level parity tests across ISAs (AVX-512, AVX2, scalar) and T = 1, 2, 4, 8
// =================================================================================================

static int test_kernel_parity() {
    std::vector<llama_moe_cs_isa> isas = { LLAMA_MOE_CS_ISA_SCALAR };
    if (llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX2))   { isas.push_back(LLAMA_MOE_CS_ISA_AVX2); }
    if (llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX512)) { isas.push_back(LLAMA_MOE_CS_ISA_AVX512); }

    printf("=== ISA support: avx2=%d avx512-vbmi-vnni=%d ===\n",
           (int) llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX2),
           (int) llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX512));

    const int nt_cases[4] = { 1, 2, 4, 8 };
    const ggml_type types[5] = {
        GGML_TYPE_MXFP4,
        GGML_TYPE_AIF25_V3,
        GGML_TYPE_AIF25_V3_128,
        GGML_TYPE_Q4_K,
        GGML_TYPE_IQ4_XS,
    };
    const int64_t R = 64;
    const int64_t K = 768; // Nano latent dim (multiple of 256, 128, 32)

    for (ggml_type type : types) {
        std::vector<float> w_f32((size_t) R * (size_t) K);
        fill_rand_f32(w_f32, 1000u + (uint32_t) type, 0.35f);
        const size_t rb = ggml_row_size(type, K);
        std::vector<uint8_t> w_q((size_t) R * rb);
        ggml_quantize_chunk(type, w_f32.data(), w_q.data(), 0, R, K, nullptr);

        // Exact dequantized weights in FP32 for reference check
        std::vector<float> w_deq;
        dequant_matrix_f32(type, w_q.data(), R, K, w_deq);

        for (int nt : nt_cases) {
            // Prepare 8 tokens of activations (including sparse zero blocks on odd tokens to test skip_zero!)
            std::vector<std::vector<float>> x_f32(nt, std::vector<float>(K));
            for (int t = 0; t < nt; ++t) {
                fill_rand_f32(x_f32[t], 2000u + (uint32_t) type * 17u + (uint32_t) t, 1.0f);
                if (t == 0) {
                    // Zero out middle 256 elements to exercise zero-block skipping
                    std::fill(x_f32[t].begin() + 256, x_f32[t].begin() + 512, 0.0f);
                }
            }

            // Compute exact FP32 dequantized weight x FP32 activation reference
            std::vector<std::vector<float>> ref_f32(nt, std::vector<float>(R, 0.0f));
            for (int t = 0; t < nt; ++t) {
                for (int64_t r = 0; r < R; ++r) {
                    double acc = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        acc += (double) w_deq[(size_t) r * (size_t) K + (size_t) k] * (double) x_f32[t][(size_t) k];
                    }
                    ref_f32[t][(size_t) r] = (float) acc;
                }
            }

            // Run scalar first, then compare every SIMD ISA against BOTH scalar AND FP32 reference!
            std::vector<std::vector<float>> ref_scalar(nt, std::vector<float>(R, 0.0f));

            for (llama_moe_cs_isa isa : isas) {
                for (int skip_z = 0; skip_z <= 1; ++skip_z) {
                    std::vector<std::vector<float>> out(nt, std::vector<float>(R, 0.0f));
                    std::vector<float *> op(nt);
                    for (int t = 0; t < nt; ++t) { op[t] = out[t].data(); }

                    if (type == GGML_TYPE_MXFP4) {
                        std::vector<std::vector<int8_t>> yq(nt, std::vector<int8_t>(K));
                        std::vector<std::vector<float>>  yd(nt, std::vector<float>(K / 32));
                        std::vector<const int8_t *> yqp(nt);
                        std::vector<const float *>  ydp(nt);
                        for (int t = 0; t < nt; ++t) {
                            llama_moe_cs_quant_q8_0(isa, x_f32[t].data(), yq[t].data(), yd[t].data(), K);
                            yqp[t] = yq[t].data();
                            ydp[t] = yd[t].data();
                        }
                        llama_moe_cs_dot_mxfp4(isa, (const char *) w_q.data(), rb, 0, R, K, nt,
                                               yqp.data(), ydp.data(), llama_moe_cs_e8m0_half_lut(), op.data(), skip_z != 0);
                    } else if (ggml_is_aif25_v3(type)) {
                        const int span = ggml_aif25_v3_span(type);
                        const size_t slab_b = ggml_aif25_v3_slab_nbytes(type, K);
                        std::vector<std::vector<int8_t>> xq(nt, std::vector<int8_t>(K));
                        std::vector<std::vector<float>>  xd(nt, std::vector<float>(K / 128));
                        std::vector<std::vector<float>>  xs(nt, std::vector<float>(K / 128));
                        std::vector<const int8_t *> xqp(nt);
                        std::vector<const float *>  xdp(nt), xsp(nt);
                        for (int t = 0; t < nt; ++t) {
                            llama_moe_cs_aif25_prep(isa, span, x_f32[t].data(), K, xq[t].data(), xd[t].data(), xs[t].data());
                            xqp[t] = xq[t].data();
                            xdp[t] = xd[t].data();
                            xsp[t] = xs[t].data();
                        }
                        for (int64_t r = 0; r < R; r += AIF25_V3_SLAB_ROWS) {
                            std::vector<float *> sop(nt);
                            for (int t = 0; t < nt; ++t) { sop[t] = out[t].data() + r; }
                            llama_moe_cs_dot_aif25(isa, span, w_q.data() + (size_t) (r / AIF25_V3_SLAB_ROWS) * slab_b,
                                                   K, nt, xqp.data(), xdp.data(), xsp.data(), sop.data(), skip_z != 0);
                        }
                    } else {
                        std::vector<std::vector<llama_moe_cs_q8k_blk>> y(nt, std::vector<llama_moe_cs_q8k_blk>(K / 256));
                        std::vector<const llama_moe_cs_q8k_blk *> yp(nt);
                        for (int t = 0; t < nt; ++t) {
                            llama_moe_cs_quant_q8_k(isa, x_f32[t].data(), y[t].data(), K);
                            yp[t] = y[t].data();
                        }
                        if (type == GGML_TYPE_Q4_K) {
                            llama_moe_cs_dot_q4_k(isa, (const char *) w_q.data(), rb, 0, R, K, nt, yp.data(), op.data(), skip_z != 0);
                        } else {
                            llama_moe_cs_dot_iq4_xs(isa, (const char *) w_q.data(), rb, 0, R, K, nt, yp.data(), op.data(), skip_z != 0);
                        }
                    }

                    if (isa == LLAMA_MOE_CS_ISA_SCALAR && skip_z == 0) {
                        ref_scalar = out;
                    } else {
                        double worst_abs = 0.0;
                        double worst_cos = 1.0;
                        for (int t = 0; t < nt; ++t) {
                            const auto m = compare_vecs(ref_scalar[t].data(), out[t].data(), R);
                            worst_abs = std::max(worst_abs, m.max_abs);
                            worst_cos = std::min(worst_cos, m.cosine);
                        }
                        if (worst_cos < 0.999999 || worst_abs > 1e-3) {
                            fprintf(stderr, "PARITY FAIL type=%s isa=%s T=%d skip_z=%d max_abs=%.6g cos=%.9f\n",
                                    ggml_type_name(type), llama_moe_cs_isa_label(isa), nt, skip_z, worst_abs, worst_cos);
                            return 1;
                        }
                    }
                    if (skip_z == 0 && isa == isas.back()) {
                        double worst_f32_cos = 1.0;
                        for (int t = 0; t < nt; ++t) {
                            const auto mf = compare_vecs(ref_f32[t].data(), out[t].data(), R);
                            worst_f32_cos = std::min(worst_f32_cos, mf.cosine);
                        }
                        // Q8 activation quantization vs exact FP32 activation is >= 0.9999 cosine
                        CHECK(worst_f32_cos >= 0.9995);
                    }
                }
            }
        }
        printf("ok kernel parity: %-12s (T=1,2,4,8; skip_zero=0/1; all ISAs max_abs<=1e-3, cos>=0.999999)\n",
               ggml_type_name(type));
    }

    // Also verify Q8_K bit-exact integer dot product even when q8 == -128!
    {
        const int64_t Kq = 256;
        const int64_t Rq = 16;
        std::vector<float> wf((size_t) Rq * (size_t) Kq);
        fill_rand_f32(wf, 9999u, 0.5f);
        for (ggml_type t : { GGML_TYPE_Q4_K, GGML_TYPE_IQ4_XS }) {
            const size_t rb = ggml_row_size(t, Kq);
            std::vector<uint8_t> wq((size_t) Rq * rb);
            ggml_quantize_chunk(t, wf.data(), wq.data(), 0, Rq, Kq, nullptr);
            llama_moe_cs_q8k_blk y = {};
            y.d = 0.05f;
            for (int i = 0; i < 256; ++i) {
                y.qs[i] = (i % 3 == 0) ? (int8_t) -128 : (int8_t) ((i * 37) % 255 - 127);
            }
            for (int g = 0; g < 16; ++g) {
                int s = 0;
                for (int l = 0; l < 16; ++l) { s += y.qs[g * 16 + l]; }
                y.bsums[g] = (int16_t) s;
            }
            const llama_moe_cs_q8k_blk * yp[1] = { &y };
            std::vector<float> o_sc(Rq), o_s2(Rq), o_s5(Rq);
            float * op_sc[1] = { o_sc.data() };
            float * op_s2[1] = { o_s2.data() };
            float * op_s5[1] = { o_s5.data() };
            if (t == GGML_TYPE_Q4_K) {
                llama_moe_cs_dot_q4_k(LLAMA_MOE_CS_ISA_SCALAR, (const char *) wq.data(), rb, 0, Rq, Kq, 1, yp, op_sc, false);
                if (llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX2)) {
                    llama_moe_cs_dot_q4_k(LLAMA_MOE_CS_ISA_AVX2, (const char *) wq.data(), rb, 0, Rq, Kq, 1, yp, op_s2, false);
                    CHECK(compare_vecs(o_sc.data(), o_s2.data(), Rq).max_abs < 1e-4);
                }
                if (llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX512)) {
                    llama_moe_cs_dot_q4_k(LLAMA_MOE_CS_ISA_AVX512, (const char *) wq.data(), rb, 0, Rq, Kq, 1, yp, op_s5, false);
                    CHECK(compare_vecs(o_sc.data(), o_s5.data(), Rq).max_abs < 1e-4);
                }
            } else {
                llama_moe_cs_dot_iq4_xs(LLAMA_MOE_CS_ISA_SCALAR, (const char *) wq.data(), rb, 0, Rq, Kq, 1, yp, op_sc, false);
                if (llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX2)) {
                    llama_moe_cs_dot_iq4_xs(LLAMA_MOE_CS_ISA_AVX2, (const char *) wq.data(), rb, 0, Rq, Kq, 1, yp, op_s2, false);
                    CHECK(compare_vecs(o_sc.data(), o_s2.data(), Rq).max_abs < 1e-4);
                }
                if (llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX512)) {
                    llama_moe_cs_dot_iq4_xs(LLAMA_MOE_CS_ISA_AVX512, (const char *) wq.data(), rb, 0, Rq, Kq, 1, yp, op_s5, false);
                    CHECK(compare_vecs(o_sc.data(), o_s5.data(), Rq).max_abs < 1e-4);
                }
            }
        }
        printf("ok int8=-128 saturation safety verified for Q4_K and IQ4_XS\n");
    }

    return 0;
}

// =================================================================================================
// 2. End-to-end llama_moe_og_cpu_pool 1-barrier flow vs 2-barrier vs scalar parity (ReLU^2 + SwiGLU)
// =================================================================================================

struct synth_layer {
    ggml_context * ctx = nullptr;
    ggml_tensor *  gt  = nullptr;
    ggml_tensor *  up  = nullptr;
    ggml_tensor *  dn  = nullptr;
    std::vector<uint8_t> gt_buf;
    std::vector<uint8_t> up_buf;
    std::vector<uint8_t> dn_buf;
    int64_t K1 = 0, F = 0, E = 0;
    ggml_type type = GGML_TYPE_COUNT;
    bool has_gate = false;
    float relu_clamp = 16.0f;

    ~synth_layer() {
        if (ctx) { ggml_free(ctx); }
    }

    static void fill_valid_aif25_matrix(ggml_type t, uint8_t * dst, int64_t R, int64_t K, uint32_t seed) {
        const int span = ggml_aif25_v3_span(t);
        const size_t blk_b = (span == 256) ? (size_t) AIF25_V3_SPAN256_BYTES : (size_t) AIF25_V3_SPAN128_BYTES;
        const size_t slab_b = ggml_aif25_v3_slab_nbytes(t, K);
        const int64_t n_slabs = R / AIF25_V3_SLAB_ROWS;
        const int64_t n_spans = K / span;
        uint64_t st = (uint64_t) seed * 6364136223846793005ULL + 1442695040888963407ULL;
        auto next_u64 = [&]() -> uint64_t {
            st ^= st >> 12;
            st ^= st << 25;
            st ^= st >> 27;
            return st * 2685821657736338717ULL;
        };
        // Finite small positive FP16 scales (0.0156 .. 0.0625) so outputs stay well-conditioned
        static const uint16_t k_scales[8] = {
            0x2000u, 0x2200u, 0x2400u, 0x2600u, 0x2800u, 0x2A00u, 0x2C00u, 0x2E00u
        };
        for (int64_t g = 0; g < n_slabs; ++g) {
            uint8_t * slab = dst + (size_t) g * slab_b;
            for (int64_t sp = 0; sp < n_spans; ++sp) {
                uint8_t * blk = slab + (size_t) sp * blk_b;
                for (int r = 0; r < AIF25_V3_SLAB_ROWS; ++r) {
                    const uint16_t sc = k_scales[next_u64() & 7u];
                    std::memcpy(blk + (size_t) r * 2u, &sc, sizeof(sc));
                }
                uint64_t * words = (uint64_t *) (blk + AIF25_V3_SCALE_BYTES);
                const size_t n_u64 = (blk_b - AIF25_V3_SCALE_BYTES) / sizeof(uint64_t);
                for (size_t w = 0; w < n_u64; ++w) {
                    words[w] = next_u64();
                }
            }
        }
    }

    void init(ggml_type t, int64_t k1, int64_t f, int64_t e, bool gated, uint32_t seed, bool fast_bench_fill = false) {
        type = t; K1 = k1; F = f; E = e; has_gate = gated;
        ggml_init_params gp = { 16 * ggml_tensor_overhead(), nullptr, true };
        ctx = ggml_init(gp);
        up = ggml_new_tensor_3d(ctx, type, K1, F, E);
        dn = ggml_new_tensor_3d(ctx, type, F, K1, E);
        up_buf.resize(ggml_nbytes(up));
        dn_buf.resize(ggml_nbytes(dn));
        up->data = up_buf.data();
        dn->data = dn_buf.data();
        if (gated) {
            gt = ggml_new_tensor_3d(ctx, type, K1, F, E);
            gt_buf.resize(ggml_nbytes(gt));
            gt->data = gt_buf.data();
        }

        if (ggml_is_aif25_v3(type)) {
            for (int64_t ei = 0; ei < E; ++ei) {
                fill_valid_aif25_matrix(type, up_buf.data() + (size_t) ei * up->nb[2], F, K1, seed + (uint32_t) ei * 3u + 0u);
                fill_valid_aif25_matrix(type, dn_buf.data() + (size_t) ei * dn->nb[2], K1, F, seed + (uint32_t) ei * 3u + 1u);
                if (gated) {
                    fill_valid_aif25_matrix(type, gt_buf.data() + (size_t) ei * gt->nb[2], F, K1, seed + (uint32_t) ei * 3u + 2u);
                }
            }
            return;
        }

        const int64_t n_quant = fast_bench_fill ? std::min<int64_t>(E, 2) : E;
        std::vector<float> tmp_up((size_t) F * (size_t) K1);
        std::vector<float> tmp_dn((size_t) K1 * (size_t) F);
        std::vector<float> tmp_gt(gated ? (size_t) F * (size_t) K1 : 0u);
        for (int64_t ei = 0; ei < n_quant; ++ei) {
            fill_rand_f32(tmp_up, seed + (uint32_t) ei * 3u + 0u, 0.25f);
            fill_rand_f32(tmp_dn, seed + (uint32_t) ei * 3u + 1u, 0.25f);
            ggml_quantize_chunk(type, tmp_up.data(), up_buf.data() + (size_t) ei * up->nb[2], 0, F, K1, nullptr);
            ggml_quantize_chunk(type, tmp_dn.data(), dn_buf.data() + (size_t) ei * dn->nb[2], 0, K1, F, nullptr);
            if (gated) {
                fill_rand_f32(tmp_gt, seed + (uint32_t) ei * 3u + 2u, 0.25f);
                ggml_quantize_chunk(type, tmp_gt.data(), gt_buf.data() + (size_t) ei * gt->nb[2], 0, F, K1, nullptr);
            }
        }
        // For large cold-RAM bench arrays, copy valid quantized templates across distinct expert memory pages.
        for (int64_t ei = n_quant; ei < E; ++ei) {
            const int64_t src = ei % n_quant;
            std::memcpy(up_buf.data() + (size_t) ei * up->nb[2], up_buf.data() + (size_t) src * up->nb[2], up->nb[2]);
            std::memcpy(dn_buf.data() + (size_t) ei * dn->nb[2], dn_buf.data() + (size_t) src * dn->nb[2], dn->nb[2]);
            if (gated) {
                std::memcpy(gt_buf.data() + (size_t) ei * gt->nb[2], gt_buf.data() + (size_t) src * gt->nb[2], gt->nb[2]);
            }
        }
    }
};

static void run_pool_job_sync(llama_moe_og_cpu_pool & pool, int32_t layer_idx,
                              int n_exp, const int * exps, const int * counts, int n_tok,
                              const float * x_in, int64_t K1, ggml_moe_og_cs_slot & slot, uint64_t seq) {
    std::memset(&slot, 0, sizeof(slot));
    slot.seq      = seq;
    slot.done     = 0;
    slot.n_tokens = n_tok;
    slot.n_embd   = (int32_t) K1;
    std::memcpy(slot.x, x_in, (size_t) n_tok * (size_t) K1 * sizeof(float));

    llama_moe_og_cs_job job;
    job.seq      = seq;
    job.layer    = layer_idx;
    job.n_exp    = n_exp;
    job.n_tokens = n_tok;
    job.slot     = &slot;
    int nr = 0;
    for (int i = 0; i < n_exp; ++i) {
        job.expert[i] = exps[i];
        job.first[i]  = nr;
        for (int c = 0; c < counts[i]; ++c) {
            job.tok_of[nr++] = c % n_tok;
        }
    }
    job.first[n_exp] = nr;
    job.n_route      = nr;
    slot.n_route     = nr;

    pool.submit(job);
    while (ggml_moe_og_load_acq(&slot.done) < seq) {
        // spin wait
    }
}

static int test_pool_e2e_parity() {
    struct case_def {
        ggml_type type;
        bool      gated;
        const char * name;
    };
    const case_def cases[] = {
        { GGML_TYPE_MXFP4,    false, "MXFP4-ReLU2"  },
        { GGML_TYPE_AIF25_V3, false, "AIF25-ReLU2"  },
        { GGML_TYPE_Q4_K,     true,  "Q4_K-SwiGLU"  },
        { GGML_TYPE_IQ4_XS,   true,  "IQ4_XS-SwiGLU"},
    };
    const int64_t K1 = 256;
    const int64_t F  = 512;
    const int64_t E  = 8;

    std::vector<float> x_in((size_t) 8 * (size_t) K1);
    fill_rand_f32(x_in, 4242u, 1.0f);

    for (const auto & tc : cases) {
        synth_layer L;
        L.init(tc.type, K1, F, E, tc.gated, 5000u + (uint32_t) tc.type);

        // Run scalar 2-barrier reference pool
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_V2", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_ISA", "scalar");
        set_env_var("GGML_MOE_CPU_SPLIT_FLOW", "0");
        set_env_var("GGML_MOE_CPU_SPLIT_THREADS", "2");
        set_env_var("GGML_MOE_CPU_SPLIT_ALLOW_SCALAR", "1");
        llama_moe_og_cpu_pool pool_ref;
        CHECK(pool_ref.register_layer(0, L.gt, L.up, L.dn, L.relu_clamp));
        CHECK(pool_ref.start_and_probe(false));

        // Run auto-ISA all-core 1-barrier flow pool
        set_env_var("GGML_MOE_CPU_SPLIT_ISA", "auto");
        set_env_var("GGML_MOE_CPU_SPLIT_FLOW", "1");
        set_env_var("GGML_MOE_CPU_SPLIT_THREADS", nullptr);
        llama_moe_og_cpu_pool pool_fast;
        CHECK(pool_fast.register_layer(0, L.gt, L.up, L.dn, L.relu_clamp));
        CHECK(pool_fast.start_and_probe(false));

        // Test (n_exp=1, T=1), (n_exp=2, T=4 uneven), (n_exp=4, T=8 uneven -> exercises LPT & NT=8)
        struct job_shape { int n_exp; int n_tok; int exps[4]; int counts[4]; };
        const job_shape shapes[] = {
            { 1, 1, { 3, 0, 0, 0 }, { 1, 0, 0, 0 } },
            { 2, 4, { 1, 6, 0, 0 }, { 4, 2, 0, 0 } },
            { 4, 8, { 0, 2, 5, 7 }, { 1, 8, 3, 6 } },
        };

        std::unique_ptr<ggml_moe_og_cs_slot> s_ref(new ggml_moe_og_cs_slot());
        std::unique_ptr<ggml_moe_og_cs_slot> s_fast(new ggml_moe_og_cs_slot());
        uint64_t seq = 100;
        for (const auto & sh : shapes) {
            run_pool_job_sync(pool_ref,  0, sh.n_exp, sh.exps, sh.counts, sh.n_tok, x_in.data(), K1, *s_ref,  seq);
            run_pool_job_sync(pool_fast, 0, sh.n_exp, sh.exps, sh.counts, sh.n_tok, x_in.data(), K1, *s_fast, seq);
            ++seq;

            const size_t n_vals = (size_t) s_ref->n_route * (size_t) K1;
            const auto m = compare_vecs(s_ref->out, s_fast->out, n_vals);
            if (m.cosine < 0.999999 || m.max_abs > 1e-3) {
                fprintf(stderr, "POOL PARITY FAIL %s n_exp=%d T=%d max_abs=%.6g cos=%.9f\n",
                        tc.name, sh.n_exp, sh.n_tok, m.max_abs, m.cosine);
                return 1;
            }
        }
        printf("ok pool e2e 1-barrier flow parity: %-14s (threads=%d, T=1/4/8, cos>=0.999999)\n",
               tc.name, pool_fast.num_threads());
    }

    // Verify LLAMA_DEFAULTS=legacy kill switch and modern auto-buckets / max_r=8 policy
    {
        synth_layer L_hot, L_cold;
        L_hot.init(GGML_TYPE_MXFP4,    256, 512, 8, false, 7001u);
        L_cold.init(GGML_TYPE_AIF25_V3, 256, 512, 8, false, 7002u);

        // Legacy mode: 2-bucket Nano restricts to cold-only(aif25), caps threads <= 8, max_r = 2
        set_env_var("LLAMA_DEFAULTS", "legacy");
        set_env_var("GGML_MOE_CPU_SPLIT_ISA", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_FLOW", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_THREADS", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_BUCKETS", nullptr);
        llama_moe_og_cpu_pool p_leg;
        CHECK(p_leg.register_layer(0, L_hot.up, L_hot.dn, 16.0f));
        CHECK(p_leg.register_layer(1, L_cold.up, L_cold.dn, 16.0f));
        CHECK(p_leg.start_and_probe(true));
        CHECK(p_leg.num_threads() <= 8);
        CHECK(!p_leg.layer_ok(0)); // cold-only in legacy
        CHECK(p_leg.layer_ok(1));

        // Modern default: auto-enables both MXFP4 and AIF25, accepts T=8 route counts!
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_FLOOR_US", "0");
        set_env_var("GGML_MOE_CPU_SPLIT_ROUTE_US", "5");
        set_env_var("GGML_MOE_CPU_SPLIT_ADMIT2", "0");
        llama_moe_og_cpu_pool p_v2;
        CHECK(p_v2.register_layer(0, L_hot.up, L_hot.dn, 16.0f));
        CHECK(p_v2.register_layer(1, L_cold.up, L_cold.dn, 16.0f));
        CHECK(p_v2.start_and_probe(true));
        CHECK(p_v2.layer_ok(0)); // hot MXFP4 enabled!
        CHECK(p_v2.layer_ok(1)); // cold AIF25 enabled!

        std::vector<llama_moe_og_cs_plan_item> misses;
        for (int i = 0; i < 6; ++i) {
            misses.push_back({ 10 + i, 8 }); // 8 routes per expert (T=8 verify batch!)
        }
        std::vector<int32_t> chosen;
        p_v2.plan_split(0, misses, chosen);
        CHECK(!chosen.empty()); // Modern mode accepts count=8 (previously rejected by max_r=2!)

        // GGML_MOE_CPU_SPLIT_AUTO: 0 = the fixed caps (max_r = 2), 1 = no fixed caps, also with LLAMA_DEFAULTS=legacy
        for (const char * legacy : { (const char *) nullptr, "legacy" }) {
            for (const char * autocaps : { "0", "1" }) {
                set_env_var("LLAMA_DEFAULTS", legacy);
                set_env_var("GGML_MOE_CPU_SPLIT_AUTO", autocaps);
                llama_moe_og_cpu_pool p_auto;
                CHECK(p_auto.register_layer(0, L_hot.up, L_hot.dn, 16.0f));
                CHECK(p_auto.register_layer(1, L_cold.up, L_cold.dn, 16.0f));
                CHECK(p_auto.start_and_probe(true));
                p_auto.plan_split(1, misses, chosen); // the cold layer, on in both modes
                CHECK(chosen.empty() == (autocaps[0] == '0'));
            }
        }
        set_env_var("LLAMA_DEFAULTS", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_AUTO", nullptr);

        set_env_var("GGML_MOE_CPU_SPLIT_FLOOR_US", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_ROUTE_US", nullptr);
        set_env_var("GGML_MOE_CPU_SPLIT_ADMIT2", nullptr);
        printf("ok kill switch (LLAMA_DEFAULTS=legacy) & modern T=8 all-bucket plan_split verified\n");
    }

    set_env_var("LLAMA_DEFAULTS", nullptr);
    set_env_var("GGML_MOE_CPU_SPLIT_ISA", nullptr);
    set_env_var("GGML_MOE_CPU_SPLIT_FLOW", nullptr);
    set_env_var("GGML_MOE_CPU_SPLIT_THREADS", nullptr);
    set_env_var("GGML_MOE_CPU_SPLIT_ALLOW_SCALAR", nullptr);
    return 0;
}

// =================================================================================================
// 3. Cold-RAM DDR5 Microbenchmark (Mistral 5 Nano geometry: K1=768, F=4096, E=64 -> 131..206 MiB > L3)
// =================================================================================================

static void run_microbench() {
    using clk = std::chrono::steady_clock;
    const int64_t K1 = 768;
    const int64_t F  = 4096;
    const int64_t E  = 64; // 64 experts = 131..206 MiB (> 64 MiB L3 cache on 9900X -> true DDR5 streaming!)

    std::vector<float> x_in((size_t) 8 * (size_t) K1);
    fill_rand_f32(x_in, 8888u, 1.0f);

    printf("\n==========================================================================================\n");
    printf("SINGLE-CORE KERNEL COMPUTE ROOF (1 thread, 1 expert L2-resident, K1=%lld, F=%lld)\n",
           (long long) K1, (long long) F);
    printf("==========================================================================================\n");
    printf("%-22s %-8s %3s | %10s | %9s\n", "Format", "ISA", "T", "med us/exp", "eff GB/s");
    {
        const struct { ggml_type type; bool gated; const char * label; } kspecs[] = {
            { GGML_TYPE_MXFP4,    false, "MXFP4 (Nano ReLU2)"   },
            { GGML_TYPE_AIF25_V3, false, "AIF25_V3 (Nano ReLU2)" },
            { GGML_TYPE_Q4_K,     false, "Q4_K (ReLU2)"         },
            { GGML_TYPE_IQ4_XS,   false, "IQ4_XS (ReLU2)"       },
        };
        const char * k_isas[] = { "avx512", "avx2", "scalar" };
        const int    k_nts[]  = { 1, 4, 8 };
        for (const auto & sp : kspecs) {
            synth_layer L1;
            L1.init(sp.type, K1, F, 2, sp.gated, 42000u + (uint32_t) sp.type, true);
            const size_t exp_b = L1.up->nb[2] + L1.dn->nb[2];
            for (const char * isa_s : k_isas) {
                if (std::strcmp(isa_s, "avx512") == 0 && !llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX512)) { continue; }
                if (std::strcmp(isa_s, "avx2")   == 0 && !llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX2))   { continue; }
                for (int nt : k_nts) {
                    if (std::strcmp(isa_s, "scalar") == 0 && nt != 1 && nt != 4) { continue; }
                    set_env_var("LLAMA_DEFAULTS", nullptr);
                    set_env_var("GGML_MOE_CPU_SPLIT_ISA", isa_s);
                    set_env_var("GGML_MOE_CPU_SPLIT_FLOW", "1");
                    set_env_var("GGML_MOE_CPU_SPLIT_THREADS", "1");
                    set_env_var("GGML_MOE_CPU_SPLIT_ALLOW_SCALAR", "1");
                    llama_moe_og_cpu_pool pool;
                    if (!pool.register_layer(0, L1.gt, L1.up, L1.dn, L1.relu_clamp) || !pool.start_and_probe(false)) { continue; }
                    std::unique_ptr<ggml_moe_og_cs_slot> slot(new ggml_moe_og_cs_slot());
                    const int exps[1]   = { 0 };
                    const int counts[1] = { nt };
                    const int reps = (std::strcmp(isa_s, "scalar") == 0) ? 5 : 20;
                    std::vector<double> us;
                    for (int r = 0; r < 4 + reps; ++r) {
                        const auto t0 = clk::now();
                        run_pool_job_sync(pool, 0, 1, exps, counts, nt, x_in.data(), K1, *slot, (uint64_t) (r + 1));
                        const double dt = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
                        if (r >= 4) { us.push_back(dt); }
                    }
                    std::sort(us.begin(), us.end());
                    const double med = us[us.size() / 2];
                    printf("%-22s %-8s %3d | %10.1f | %9.1f\n", sp.label, isa_s, nt, med, (double) exp_b / (med * 1e3));
                }
            }
        }
    }

    printf("\n==========================================================================================\n");
    printf("COLD-RAM MICROBENCHMARK (K1=%lld, F=%lld, E=%lld experts -> >> 64 MiB L3, true DDR5)\n",
           (long long) K1, (long long) F, (long long) E);
    printf("==========================================================================================\n");

    struct bench_spec {
        ggml_type type;
        bool      gated;
        const char * label;
    };
    const bench_spec specs[] = {
        { GGML_TYPE_MXFP4,    false, "MXFP4 (Nano ReLU2)"  },
        { GGML_TYPE_AIF25_V3, false, "AIF25_V3 (Nano ReLU2)"},
        { GGML_TYPE_Q4_K,     false, "Q4_K (ReLU2)"        },
        { GGML_TYPE_IQ4_XS,   false, "IQ4_XS (ReLU2)"      },
        { GGML_TYPE_Q4_K,     true,  "Q4_K (SwiGLU)"       },
        { GGML_TYPE_IQ4_XS,   true,  "IQ4_XS (SwiGLU)"     },
    };

    const char * isa_modes[] = { "avx512", "avx2", "scalar" };
    const int nt_list[]      = { 1, 2, 4, 8 };

    for (const auto & sp : specs) {
        synth_layer L;
        L.init(sp.type, K1, F, E, sp.gated, 12345u + (uint32_t) sp.type * 10u + (sp.gated ? 1u : 0u), /*fast_bench_fill=*/true);
        const size_t exp_bytes = (L.gt ? L.gt->nb[2] : 0) + L.up->nb[2] + L.dn->nb[2];
        printf("\n--- %s | %.2f MiB/expert | working set %.1f MiB ---\n",
               sp.label, (double) exp_bytes / (1024.0 * 1024.0), (double) (exp_bytes * (size_t) E) / (1024.0 * 1024.0));
        printf("%-10s %4s %4s %4s %5s | %10s %10s | %9s\n",
               "ISA", "Thr", "Flow", "Nexp", "T", "med us/exp", "min us/exp", "med GB/s");

        auto bench_cfg = [&](const char * isa_s, int n_thr, int flow, int n_exp, int nt) {
            set_env_var("LLAMA_DEFAULTS", nullptr);
            set_env_var("GGML_MOE_CPU_SPLIT_ISA", isa_s);
            set_env_var("GGML_MOE_CPU_SPLIT_FLOW", flow ? "1" : "0");
            set_env_var("GGML_MOE_CPU_SPLIT_ALLOW_SCALAR", "1");
            char tbuf[16];
            std::snprintf(tbuf, sizeof(tbuf), "%d", n_thr);
            set_env_var("GGML_MOE_CPU_SPLIT_THREADS", tbuf);

            llama_moe_og_cpu_pool pool;
            if (!pool.register_layer(0, L.gt, L.up, L.dn, L.relu_clamp)) { return; }
            if (!pool.start_and_probe(false)) { return; }

            std::unique_ptr<ggml_moe_og_cs_slot> slot(new ggml_moe_og_cs_slot());
            const int warmup = 8;
            const int reps   = (std::strcmp(isa_s, "scalar") == 0) ? 8 : 32;
            std::vector<double> us_per_exp;
            us_per_exp.reserve(reps);
            int exps[16];
            int counts[16];
            for (int i = 0; i < n_exp; ++i) { counts[i] = nt; }

            for (int r = 0; r < warmup + reps; ++r) {
                for (int i = 0; i < n_exp; ++i) {
                    exps[i] = ((r * n_exp + i) * 7) % (int) E;
                }
                const auto t0 = clk::now();
                run_pool_job_sync(pool, 0, n_exp, exps, counts, nt, x_in.data(), K1, *slot, (uint64_t) (r + 1));
                const double us = std::chrono::duration<double, std::micro>(clk::now() - t0).count();
                if (r >= warmup) {
                    us_per_exp.push_back(us / (double) n_exp);
                }
            }
            std::sort(us_per_exp.begin(), us_per_exp.end());
            const double med = us_per_exp[us_per_exp.size() / 2];
            const double mn  = us_per_exp.front();
            const double gbps = (double) exp_bytes / (med * 1e3);
            printf("%-10s %4d %4d %4d %5d | %10.1f %10.1f | %9.1f\n",
                   isa_s, pool.num_threads(), flow, n_exp, nt, med, mn, gbps);
        };

        const int all_cores = (int) llama_moe_og_cpu_pool::discover_pool_cpus_for_test(false).size();
        const int best_thr  = std::max(1, all_cores);

        // Main ISA sweep at n_exp=4 (typical verify miss batch) across T=1,2,4,8
        for (const char * isa_s : isa_modes) {
            if (std::strcmp(isa_s, "avx512") == 0 && !llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX512)) { continue; }
            if (std::strcmp(isa_s, "avx2")   == 0 && !llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX2))   { continue; }
            for (int nt : nt_list) {
                if (std::strcmp(isa_s, "scalar") == 0 && nt != 1 && nt != 4) { continue; }
                bench_cfg(isa_s, best_thr, 1, 4, nt);
            }
        }
        // Single-expert (n_exp=1), 1-barrier vs 2-barrier, and core-scaling comparison on MXFP4 & AIF25_V3
        if (!sp.gated && (sp.type == GGML_TYPE_MXFP4 || sp.type == GGML_TYPE_AIF25_V3)) {
            const char * top_isa = llama_moe_cs_isa_supported(LLAMA_MOE_CS_ISA_AVX512) ? "avx512" : "avx2";
            bench_cfg(top_isa, best_thr, 1, 1, 1);
            bench_cfg(top_isa, best_thr, 0, 1, 1);
            bench_cfg(top_isa, best_thr, 0, 4, 1);
            if (best_thr >= 12) {
                bench_cfg(top_isa, 11, 1, 4, 1);
                bench_cfg(top_isa,  8, 1, 4, 1);
            }
        }
    }
    set_env_var("GGML_MOE_CPU_SPLIT_ISA", nullptr);
    set_env_var("GGML_MOE_CPU_SPLIT_FLOW", nullptr);
    set_env_var("GGML_MOE_CPU_SPLIT_THREADS", nullptr);
    set_env_var("GGML_MOE_CPU_SPLIT_ALLOW_SCALAR", nullptr);
}

int main(int argc, char ** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) { do_bench = true; }
    }

    if (test_kernel_parity() != 0) {
        return 1;
    }
    if (test_pool_e2e_parity() != 0) {
        return 1;
    }
    if (do_bench) {
        run_microbench();
    }
    printf("PASS test-moe-og-cpu-avx512\n");
    return 0;
}
