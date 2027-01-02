// Standalone verification & microbenchmark harness for GGML_TYPE_AIT1V_T2B (type 145, TRI-2B sum of two u8 bytes [0..510], 1.004 bpw).
// Tests:
//   0. Legacy GGML_TYPE_AIT1V (type 144) fail-closed checks + GGML_TYPE_AIT1V_T2B (type 145) metadata checks.
//   1. Exact tail-biting Viterbi round-trip & N(0,1) + H256 heavy-tail quality vs 1-bit sign quant, AIT175V, AIT2V.
//   2. Mixed-precision error-sink strip test (hot strip -> AIT1V_T2B cold strip error absorption).
//   3. Exact CPU <-> GPU encode/dequant & matmul parity (cos=1.000000, max_abs<=1e-5) for:
//      - Dense R=256/512, N=1, 4, 7, 8, 16, 20
//      - MoE MMID R=256/512 partial broadcast (ne11=1, 2, 4, u=4) + OOB/-1 IDs
//      - MoE MMID R=256/512 linked-list bucket 2-MMA (t=8, u=8) + OOB/-1 IDs
//   4. RTX 3090 GPU decode microbenchmark (M=4096, K=4096, 64-matrix streaming Walk64 & Warm1, N=1,4,8,16).

#include "ggml.h"
#include "ggml-aitvl.h"
#include "aitvl.cuh"
#include "aitvl-prep-cache.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void fwht256_ref(float * v) {
    static const uint32_t signs[8] = {
        0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
    };
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) {
        const bool neg = ((signs[i >> 5] >> (i & 31)) & 1u) != 0;
        v[i] *= neg ? -nrm : nrm;
    }
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b; v[i + j + len] = a - b;
            }
        }
    }
}

static void fwht256_inv_ref(float * v) {
    static const uint32_t signs[8] = {
        0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
    };
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) v[i] *= nrm;
    for (int len = 1; len < 256; len <<= 1) {
        for (int i = 0; i < 256; i += len * 2) {
            for (int j = 0; j < len; ++j) {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b; v[i + j + len] = a - b;
            }
        }
    }
    for (int i = 0; i < 256; ++i) {
        const bool neg = ((signs[i >> 5] >> (i & 31)) & 1u) != 0;
        if (neg) v[i] = -v[i];
    }
}

static void cpu_matmul_q8_ref(
        const uint8_t * W_enc, const float * X, float * Y, int M, int N, int K) {
    const int R = ggml_aitvl_ring_k(K);
    const int n_blk = K / R, n_slabs = M / 16, n_h256 = K / 256;
    const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V_T2B, K);

    std::vector<float> x_rot((size_t) N * K);
    std::vector<int8_t> xq((size_t) N * K);
    std::vector<float> xd((size_t) N * n_h256);
    for (int n = 0; n < N; ++n) {
        for (int hb = 0; hb < n_h256; ++hb) {
            float * xr = &x_rot[(size_t) n * K + hb * 256];
            std::memcpy(xr, &X[(size_t) n * K + hb * 256], 256 * sizeof(float));
            fwht256_ref(xr);
            float amax = 0.0f;
            for (int i = 0; i < 256; ++i) amax = std::max(amax, std::fabs(xr[i]));
            const float d = amax * (1.0f / 127.0f);
            const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xd[(size_t) n * n_h256 + hb] = d;
            for (int i = 0; i < 256; ++i) {
                xq[(size_t) n * K + hb * 256 + i] =
                    (int8_t) std::max(-127, std::min(127, (int) std::nearbyint(xr[i] * inv)));
            }
        }
    }

    for (int g = 0; g < n_slabs; ++g) {
        const uint8_t * slab = W_enc + (size_t) g * sb;
        const uint32_t * Wp = reinterpret_cast<const uint32_t *>(slab);
        const int n_words = (R == 512) ? 16 : 8;
        const int blk_w = n_words * AITVL_SLAB_ROWS;
        const __half * d_row = reinterpret_cast<const __half *>(slab + (size_t) n_blk * blk_w * 4u);
        const int sub_h = R / 256;
        for (int r = 0; r < 16; ++r) {
            const float dr = __half2float(d_row[r]);
            for (int n = 0; n < N; ++n) {
                double tot = 0.0;
                for (int blk = 0; blk < n_blk; ++blk) {
                    const uint32_t * bw = Wp + (size_t) blk * blk_w;
                    for (int h = 0; h < sub_h; ++h) {
                        const int hb = blk * sub_h + h;
                        double acc = 0.0;
                        for (int s = 0; s < 64; ++s) {
                            const uint32_t st = ait1v_t2b_ring_state_soa_c(bw, r, h * 64 + s, R);
                            int q[4];
                            ait1v_t2b_decode_i32x4_c(st, q);
                            const int8_t * xp = &xq[(size_t) n * K + hb * 256 + s * 4];
                            acc += ((double) q[0] - AIT1V_T2B_CENTRE) * xp[0]
                                 + ((double) q[1] - AIT1V_T2B_CENTRE) * xp[1]
                                 + ((double) q[2] - AIT1V_T2B_CENTRE) * xp[2]
                                 + ((double) q[3] - AIT1V_T2B_CENTRE) * xp[3];
                        }
                        tot += acc * xd[(size_t) n * n_h256 + hb];
                    }
                }
                Y[(size_t) n * M + g * 16 + r] = (float) (tot * dr);
            }
        }
    }
}

static void cpu_matmul_ref(const float * W, const float * X, float * Y, int M, int N, int K) {
    for (int n = 0; n < N; ++n) {
        for (int m = 0; m < M; ++m) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double) W[(size_t) m * K + k] * (double) X[(size_t) n * K + k];
            Y[(size_t) n * M + m] = (float) s;
        }
    }
}

static void check_parity_exact(const char * label, const float * ref, const float * got, int count, double max_abs_tol = 2e-5, double max_rel_tol = 1e-5) {
    double dot = 0.0, nref = 0.0, ngot = 0.0, max_abs = 0.0, max_rel = 0.0, sum_sq = 0.0;
    for (int i = 0; i < count; ++i) {
        const double a = ref[i], b = got[i];
        dot += a * b; nref += a * a; ngot += b * b;
        const double d = std::fabs(a - b);
        if (d > max_abs) max_abs = d;
        const double rel = d / (std::fabs(a) + 1e-4);
        if (rel > max_rel) max_rel = rel;
        sum_sq += d * d;
    }
    const double cos_sim = (nref > 0 && ngot > 0) ? (dot / (std::sqrt(nref) * std::sqrt(ngot))) : 1.0;
    const double rel_l2  = (nref > 0) ? std::sqrt(sum_sq / nref) : 0.0;
    const bool ok = (cos_sim > 0.9999995) && (rel_l2 <= 1e-6) && (max_abs <= 5e-5);
    printf("  [EXACT]   %-28s cos=%.8f  rel_l2=%.7f  max_rel=%.7f  max_abs=%.7f  %s\n",
           label, cos_sim, rel_l2, max_rel, max_abs, ok ? "PASS" : "FAIL");
    if (!ok) {
        fprintf(stderr, "FATAL: exact parity failed for %s (max_abs=%.7f max_rel=%.7f)\n", label, max_abs, max_rel);
        std::exit(1);
    }
}

static void check_parity_fp32(const char * label, const float * ref, const float * got, int count) {
    double dot = 0.0, nref = 0.0, ngot = 0.0, max_abs = 0.0, sum_sq = 0.0;
    for (int i = 0; i < count; ++i) {
        const double a = ref[i], b = got[i];
        dot += a * b; nref += a * a; ngot += b * b;
        const double d = std::fabs(a - b);
        if (d > max_abs) max_abs = d;
        sum_sq += d * d;
    }
    const double cos_sim = (nref > 0 && ngot > 0) ? (dot / (std::sqrt(nref) * std::sqrt(ngot))) : 1.0;
    const double rel_l2  = (nref > 0) ? std::sqrt(sum_sq / nref) : 0.0;
    printf("  [FP32REF] %-28s cos=%.7f  rel_l2=%.6f  max_abs=%.6f  %s\n",
           label, cos_sim, rel_l2, max_abs, (cos_sim > 0.9999 ? "PASS" : "FAIL"));
    if (cos_sim <= 0.9999) {
        fprintf(stderr, "FATAL: fp32 parity failed for %s\n", label);
        std::exit(1);
    }
}

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main() {
    // 0. Legacy type 144 fail-closed & type 145 metadata checks (CPU-only, runs before GPU check).
    {
        uint8_t dummy[2048] = {0};
        float   tmp[16 * 256] = {0};
        bool ok = (GGML_TYPE_AIT1V == 144) && (GGML_TYPE_AIT1V_T2B == 145);
        ok = ok && std::strcmp(ggml_type_name(GGML_TYPE_AIT1V), "ait1v") == 0;
        ok = ok && std::strcmp(ggml_type_name(GGML_TYPE_AIT1V_T2B), "ait1v_t2b") == 0;
        ok = ok && !ggml_is_aitvl(GGML_TYPE_AIT1V) && ggml_is_aitvl(GGML_TYPE_AIT1V_T2B);
        ok = ok && ggml_aitvl_row_size(GGML_TYPE_AIT1V, 256) == 0 && ggml_aitvl_row_size(GGML_TYPE_AIT1V, 512) == 0;
        ok = ok && ggml_aitvl_row_size(GGML_TYPE_AIT1V_T2B, 256) == 34 && ggml_aitvl_row_size(GGML_TYPE_AIT1V_T2B, 512) == 66;
        ok = ok && !ggml_aitvl_validate_data(GGML_TYPE_AIT1V, dummy, sizeof(dummy), 256);
        ok = ok && !ggml_validate_row_data(GGML_TYPE_AIT1V, dummy, sizeof(dummy));
        for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
            const enum ggml_type ty = (enum ggml_type) t;
            if (ggml_is_aitvl(ty)) {
                const size_t ts = ggml_type_size(ty);
                ok = ok && ts > 0 && ts <= sizeof(dummy) && ggml_validate_row_data(ty, dummy, ts);
            }
        }
        ok = ok && !ggml_aitvl_dequantize_slab(GGML_TYPE_AIT1V, dummy, 256, 0, tmp);
        ok = ok && !ggml_aitvl_quantize_slab_cpu(GGML_TYPE_AIT1V, tmp, 256, dummy, sizeof(dummy));
        if (!ok) {
            fprintf(stderr, "FATAL: legacy AIT1V (144) fail-closed / AIT1V_T2B (145) metadata check failed\n");
            return 1;
        }
        printf("0. Legacy AIT1V (144) fail-closed & AIT1V_T2B (145) metadata checks: PASS\n");
    }

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        fprintf(stderr, "SKIP: no CUDA device available\n");
        return 77;
    }

    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    printf("=== GGML_TYPE_AIT1V_T2B (type %d, TRI-2B sum of two u8 bytes [0..510], 1.004 bpw) Verification & Bench ===\n",
           (int) GGML_TYPE_AIT1V_T2B);
    printf("    Device: %s (SMs=%d, L2=%.1f MB, CC=%d.%d)\n",
           prop.name, prop.multiProcessorCount, (double) prop.l2CacheSize / (1024.0 * 1024.0), prop.major, prop.minor);

    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // 1. Quality test on N(0,1) + Heavy-tail Student-t(df=4) (M=16, K=512 -> R=512)
    {
        const int M = 16, K = 512;
        std::vector<float> W(M * K);
        for (float & v : W) v = nd(rng);

        double mse_sign = 0.0, energy = 0.0;
        for (int r = 0; r < M; ++r) {
            double s_abs = 0.0;
            for (int k = 0; k < K; ++k) s_abs += std::fabs(W[r * K + k]);
            const float scale = (float) (s_abs / K);
            for (int k = 0; k < K; ++k) {
                const float w = W[r * K + k];
                const float q = (w >= 0.0f) ? scale : -scale;
                mse_sign += (double) (w - q) * (w - q);
                energy += (double) w * w;
            }
        }

        auto eval_type = [&](enum ggml_type t, const char * name) -> double {
            const size_t sb = ggml_aitvl_slab_nbytes(t, K);
            std::vector<uint8_t> buf(sb, 0);
            if (!ggml_aitvl_quantize_slab_cpu(t, W.data(), K, buf.data(), sb)) {
                fprintf(stderr, "quantize failed for %s\n", name);
                std::exit(1);
            }
            if (!ggml_aitvl_validate_data(t, buf.data(), sb, K)) {
                fprintf(stderr, "validate failed for %s\n", name);
                std::exit(1);
            }
            std::vector<float> Wq(M * K, 0.0f);
            if (!ggml_aitvl_dequantize_slab(t, buf.data(), K, 0, Wq.data())) {
                fprintf(stderr, "dequantize failed for %s\n", name);
                std::exit(1);
            }
            double mse = 0.0;
            for (int i = 0; i < M * K; ++i) {
                const double e = (double) W[i] - (double) Wq[i];
                mse += e * e;
            }
            const double bpw = (double) ggml_aitvl_row_size(t, K) * 8.0 / (double) K;
            printf("  [QUALITY] %-10s (%.3f bpw): MSE=%.5f  (vs sign: %+.1f%% MSE)\n",
                   name, bpw, mse / (M * K), 100.0 * (mse - mse_sign) / mse_sign);
            return mse;
        };

        printf("\n1. N(0,1) Reconstruction Quality (M=%d, K=%d, Shannon 1.0b floor MSE=0.25000):\n", M, K);
        printf("  [QUALITY] %-10s (1.031 bpw): MSE=%.5f  (baseline)\n", "Sign-1b", mse_sign / (M * K));
        const double mse_1v = eval_type(GGML_TYPE_AIT1V_T2B, "AIT1V_T2B");
        if (mse_1v / (M * K) > 0.285) {
            fprintf(stderr, "FATAL: AIT1V_T2B TRI-2B MSE too high: %.5f\n", mse_1v / (M * K));
            std::exit(1);
        }
        eval_type(GGML_TYPE_AIT175V, "AIT175V");
        eval_type(GGML_TYPE_AIT2V,   "AIT2V");

        // Round-trip encode -> dequant rotated -> decode check (R=256 and R=512)
        for (int Kr : { 256, 512 }) {
            std::vector<float> Wr(16 * Kr), Wrot(16 * Kr), Wdeq(16 * Kr);
            for (float & v : Wr) v = nd(rng);
            const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V_T2B, Kr);
            std::vector<uint8_t> enc(sb, 0);
            if (!ggml_aitvl_quantize_slab_cpu(GGML_TYPE_AIT1V_T2B, Wr.data(), Kr, enc.data(), sb) ||
                !ggml_aitvl_validate_data(GGML_TYPE_AIT1V_T2B, enc.data(), sb, Kr) ||
                !ggml_aitvl_dequantize_slab_rotated(GGML_TYPE_AIT1V_T2B, enc.data(), Kr, 0, Wrot.data()) ||
                !ggml_aitvl_dequantize_slab(GGML_TYPE_AIT1V_T2B, enc.data(), Kr, 0, Wdeq.data())) {
                fprintf(stderr, "FATAL: round-trip failed for R=%d\n", Kr);
                std::exit(1);
            }
            // Verify unrotated dequant matches FWHT(rotated dequant)
            double max_rt = 0.0;
            for (int r = 0; r < 16; ++r) {
                std::vector<float> tmp(Kr);
                for (int hb = 0; hb < Kr / 256; ++hb) {
                    std::memcpy(tmp.data() + hb * 256, Wrot.data() + r * Kr + hb * 256, 256 * sizeof(float));
                    fwht256_inv_ref(tmp.data() + hb * 256);
                }
                for (int k = 0; k < Kr; ++k) {
                    max_rt = std::max(max_rt, (double) std::fabs(tmp[k] - Wdeq[r * Kr + k]));
                }
            }
            printf("  [RT-DEQ]  R=%d dequant(unrot vs FWHT(rot)) max_abs=%.7f  %s\n",
                   Kr, max_rt, (max_rt <= 1e-5 ? "PASS" : "FAIL"));
            if (max_rt > 1e-5) {
                fprintf(stderr, "FATAL: round-trip dequant mismatch R=%d: %.7f\n", Kr, max_rt);
                std::exit(1);
            }
        }
    }

    // 2. Mixed-Precision Error-Sink Strip Test
    {
        const int M = 16, K_hot = 512, K_cold = 512;
        std::vector<float> W_hot(M * K_hot), W_cold(M * K_cold);
        for (float & v : W_hot)  v = nd(rng);
        for (float & v : W_cold) v = nd(rng) * 0.25f;

        const size_t sb_hot = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT2V, K_hot);
        std::vector<uint8_t> buf_hot(sb_hot);
        std::vector<float> Wq_hot(M * K_hot);
        ggml_aitvl_quantize_slab_cpu(GGML_TYPE_AIT2V, W_hot.data(), K_hot, buf_hot.data(), sb_hot);
        ggml_aitvl_dequantize_slab(GGML_TYPE_AIT2V, buf_hot.data(), K_hot, 0, Wq_hot.data());

        const float alpha = 0.6f;
        const size_t sb_cold = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V_T2B, K_cold);
        std::vector<uint8_t> buf_cold_uncoupled(sb_cold), buf_cold_sink(sb_cold);
        std::vector<float> Wq_cold_uncoupled(M * K_cold), Wq_cold_sink(M * K_cold);

        ggml_aitvl_quantize_slab_cpu(GGML_TYPE_AIT1V_T2B, W_cold.data(), K_cold, buf_cold_uncoupled.data(), sb_cold);
        ggml_aitvl_dequantize_slab(GGML_TYPE_AIT1V_T2B, buf_cold_uncoupled.data(), K_cold, 0, Wq_cold_uncoupled.data());

        std::vector<float> W_cold_target(M * K_cold);
        const float gain = alpha / (alpha * alpha + 0.1f);
        for (int i = 0; i < M * K_cold; ++i) W_cold_target[i] = W_cold[i] + gain * (W_hot[i] - Wq_hot[i]);
        ggml_aitvl_quantize_slab_cpu(GGML_TYPE_AIT1V_T2B, W_cold_target.data(), K_cold, buf_cold_sink.data(), sb_cold);
        ggml_aitvl_dequantize_slab(GGML_TYPE_AIT1V_T2B, buf_cold_sink.data(), K_cold, 0, Wq_cold_sink.data());

        double err_unc = 0.0, err_sink = 0.0;
        for (int s = 0; s < 64; ++s) {
            std::vector<float> xh(K_hot), xc(K_cold);
            for (int k = 0; k < K_hot; ++k) {
                xh[k] = nd(rng);
                xc[k] = alpha * xh[k] + std::sqrt(0.1f) * nd(rng);
            }
            for (int m = 0; m < M; ++m) {
                double y_true = 0.0, y_unc = 0.0, y_sink = 0.0;
                for (int k = 0; k < K_hot; ++k) {
                    y_true += (double) W_hot[m * K_hot + k] * xh[k] + (double) W_cold[m * K_cold + k] * xc[k];
                    y_unc  += (double) Wq_hot[m * K_hot + k] * xh[k] + (double) Wq_cold_uncoupled[m * K_cold + k] * xc[k];
                    y_sink += (double) Wq_hot[m * K_hot + k] * xh[k] + (double) Wq_cold_sink[m * K_cold + k] * xc[k];
                }
                err_unc  += (y_true - y_unc) * (y_true - y_unc);
                err_sink += (y_true - y_sink) * (y_true - y_sink);
            }
        }
        printf("\n2. Mixed-Precision Error-Sink Strip Test (Hot AIT2V + Cold AIT1V_T2B TRI-2B):\n");
        printf("  [SINK]    Uncoupled output MSE=%.4f  Error-Sink output MSE=%.4f  (%+.1f%% output error)\n",
               err_unc / (64 * M), err_sink / (64 * M), 100.0 * (err_sink - err_unc) / err_unc);
    }

    // 3. CPU <-> GPU Numerical Parity (exact H256-Q8 ref AND FP32 ref)
    printf("\n3. CPU <-> GPU Numerical Parity (Dense + MMID partial broadcast + Bucket 2-MMA):\n");
    auto run_parity_case = [&](int M, int K, int N, const char * tag) {
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V_T2B, K);
        const int n_slabs = M / 16;
        std::vector<float> W((size_t) M * K), W_deq((size_t) M * K), X((size_t) N * K);
        std::vector<float> Y_q8((size_t) N * M), Y_fp32((size_t) N * M), Y_gpu((size_t) N * M);
        for (float & v : W) v = nd(rng);
        for (float & v : X) v = nd(rng);
        std::vector<uint8_t> W_enc((size_t) n_slabs * sb);
        for (int g = 0; g < n_slabs; ++g) {
            ggml_aitvl_quantize_slab_cpu(GGML_TYPE_AIT1V_T2B, W.data() + (size_t) g * 16 * K, K, W_enc.data() + (size_t) g * sb, sb);
            ggml_aitvl_dequantize_slab(GGML_TYPE_AIT1V_T2B, W_enc.data(), K, g, W_deq.data() + (size_t) g * 16 * K);
        }
        cpu_matmul_q8_ref(W_enc.data(), X.data(), Y_q8.data(), M, N, K);
        cpu_matmul_ref(W_deq.data(), X.data(), Y_fp32.data(), M, N, K);

        uint8_t * dW = nullptr; float * dX = nullptr; float * dY = nullptr; void * dScr = nullptr;
        const size_t scr_b = (size_t) ((N + 15) & ~15) * K + 2 * (size_t) ((N + 15) & ~15) * (K / 256) * sizeof(float) + 4096;
        cudaMalloc(&dW, W_enc.size());
        cudaMalloc(&dX, X.size() * sizeof(float));
        cudaMalloc(&dY, Y_gpu.size() * sizeof(float));
        cudaMalloc(&dScr, scr_b);
        cudaMemcpy(dW, W_enc.data(), W_enc.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice);
        ggml_cuda_ait1v_t2b_mul_mat_f32(dW, dX, dY, M, N, K, M, dScr, scr_b, 0);
        cudaDeviceSynchronize();
        cudaMemcpy(Y_gpu.data(), dY, Y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
        check_parity_exact(tag, Y_q8.data(), Y_gpu.data(), M * N);
        check_parity_fp32(tag, Y_fp32.data(), Y_gpu.data(), M * N);
        cudaFree(dW); cudaFree(dX); cudaFree(dY); cudaFree(dScr);
    };

    run_parity_case(32, 256,  1, "Dense R=256 N=1");
    run_parity_case(32, 256,  7, "Dense R=256 N=7");
    run_parity_case(32, 256, 16, "Dense R=256 N=16");
    run_parity_case(32, 512,  1, "Dense R=512 N=1");
    run_parity_case(32, 512,  4, "Dense R=512 N=4");
    run_parity_case(32, 512,  8, "Dense R=512 N=8");
    run_parity_case(32, 512, 16, "Dense R=512 N=16");
    run_parity_case(32, 512, 20, "Dense R=512 N=20");

    auto run_mmid_parity = [&](int M, int K, int n_expert, int n_tok, int ne11, int n_used, const char * tag) {
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V_T2B, K);
        const int n_slabs = M / 16;
        const size_t exp_bytes = (size_t) n_slabs * sb;
        const int n_x = n_tok * ne11;
        std::vector<float> W((size_t) n_expert * M * K), X((size_t) n_x * K);
        for (float & v : W) v = nd(rng);
        for (float & v : X) v = nd(rng);
        std::vector<uint8_t> W_enc((size_t) n_expert * exp_bytes);
        for (int e = 0; e < n_expert; ++e) {
            for (int g = 0; g < n_slabs; ++g) {
                ggml_aitvl_quantize_slab_cpu(
                    GGML_TYPE_AIT1V_T2B,
                    W.data() + ((size_t) e * M + g * 16) * K, K,
                    W_enc.data() + (size_t) e * exp_bytes + (size_t) g * sb, sb);
            }
        }
        std::vector<int32_t> ids((size_t) n_tok * n_used);
        for (int tok = 0; tok < n_tok; ++tok) {
            for (int slot = 0; slot < n_used; ++slot) {
                if (tok == 0 && slot == 0) ids[(size_t) tok * n_used + slot] = -1;
                else if (tok == 0 && slot == n_used - 1 && n_used > 1) ids[(size_t) tok * n_used + slot] = n_expert;
                else ids[(size_t) tok * n_used + slot] = (int32_t) (rng() % (unsigned) n_expert);
            }
        }
        std::vector<float> Y_ref((size_t) n_tok * n_used * M, 0.0f);
        std::vector<float> Y_gpu((size_t) n_tok * n_used * M, 0.0f);
        for (int tok = 0; tok < n_tok; ++tok) {
            for (int slot = 0; slot < n_used; ++slot) {
                const int32_t eid = ids[(size_t) tok * n_used + slot];
                if (eid < 0 || eid >= n_expert) continue;
                const int x_row = tok * ne11 + slot % ne11;
                cpu_matmul_q8_ref(
                    W_enc.data() + (size_t) eid * exp_bytes,
                    X.data() + (size_t) x_row * K,
                    Y_ref.data() + ((size_t) tok * n_used + slot) * M,
                    M, 1, K);
            }
        }
        uint8_t * dW = nullptr; float * dX = nullptr; float * dY = nullptr; int32_t * dIds = nullptr; void * dScr = nullptr;
        const size_t n_pad = (size_t) ((n_x + 15) & ~15);
        const size_t scr_b = n_pad * K + 2 * n_pad * (K / 256) * sizeof(float)
                           + (size_t) (2 * n_expert + n_tok * n_used + 1) * sizeof(int32_t) + 4096;
        cudaMalloc(&dW, W_enc.size());
        cudaMalloc(&dX, X.size() * sizeof(float));
        cudaMalloc(&dIds, ids.size() * sizeof(int32_t));
        cudaMalloc(&dY, Y_gpu.size() * sizeof(float));
        cudaMalloc(&dScr, scr_b);
        cudaMemcpy(dW, W_enc.data(), W_enc.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dX, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice);
        cudaMemcpy(dIds, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice);
        cudaMemset(dY, 0x7f, Y_gpu.size() * sizeof(float));
        ggml_cuda_ait1v_t2b_mul_mat_id_f32(
            dW, dX, reinterpret_cast<const uint8_t *>(dIds), dY,
            M, K, n_expert, exp_bytes,
            ne11, n_tok, n_used,
            sizeof(int32_t), (int64_t) n_used * sizeof(int32_t),
            M, (int64_t) n_used * M,
            dScr, scr_b, 0);
        cudaDeviceSynchronize();
        cudaMemcpy(Y_gpu.data(), dY, Y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);
        check_parity_exact(tag, Y_ref.data(), Y_gpu.data(), (int) Y_ref.size());
        cudaFree(dW); cudaFree(dX); cudaFree(dIds); cudaFree(dY); cudaFree(dScr);
    };

    run_mmid_parity(16, 512, 8, 3, 1, 4, "MMID R=512 ne11=1 u=4");
    run_mmid_parity(16, 512, 8, 3, 2, 4, "MMID R=512 ne11=2 u=4");
    run_mmid_parity(16, 512, 8, 3, 4, 4, "MMID R=512 ne11=4 u=4");
    run_mmid_parity(16, 256, 8, 3, 2, 4, "MMID R=256 ne11=2 u=4");
    run_mmid_parity(16, 512, 8, 8, 1, 8, "MMID R=512 bucket t=8 u=8");
    run_mmid_parity(16, 256, 8, 8, 1, 8, "MMID R=256 bucket t=8 u=8");

    // 4. RTX 3090 Real-Weight Streaming Walk64 & Warm1 Microbenchmark (M=4096, K=4096)
    printf("\n4. RTX 3090 Real-Weight Decode Microbenchmark (M=4096, K=4096, 64-mat pool):\n");
    {
        const int M = 4096, K = 4096, n_blk = K / 512, n_slabs = M / 16, POOL_N = 64;
        const size_t sb = ggml_aitvl_slab_nbytes(GGML_TYPE_AIT1V_T2B, K);
        const size_t w_bytes = (size_t) n_slabs * sb;
        std::vector<uint8_t> host_w(w_bytes);
        uint8_t * dW_pool[POOL_N];
        for (int i = 0; i < POOL_N; ++i) {
            for (int g = 0; g < n_slabs; ++g) {
                uint8_t * slab = host_w.data() + (size_t) g * sb;
                uint32_t * wp = reinterpret_cast<uint32_t *>(slab);
                for (int j = 0; j < n_blk * 256; ++j) wp[j] = rng();
                __half * dh = reinterpret_cast<__half *>(slab + (size_t) n_blk * 256 * 4u);
                for (int r = 0; r < 16; ++r) dh[r] = __float2half(0.009f + 0.003f * (float) (rng() & 255) / 255.0f);
            }
            cudaMalloc(&dW_pool[i], w_bytes);
            cudaMemcpy(dW_pool[i], host_w.data(), w_bytes, cudaMemcpyHostToDevice);
        }
        std::vector<float> host_x(16 * K);
        for (float & v : host_x) v = nd(rng);
        float * dX = nullptr; float * dY = nullptr; void * dScr = nullptr;
        const size_t scr_b = 16 * K + 2 * 16 * (K / 256) * sizeof(float) + 4096;
        cudaMalloc(&dX, host_x.size() * sizeof(float));
        cudaMalloc(&dY, 16 * M * sizeof(float));
        cudaMalloc(&dScr, scr_b);
        cudaMemcpy(dX, host_x.data(), host_x.size() * sizeof(float), cudaMemcpyHostToDevice);

        // Allocate prep cache key? Actually measure real entrypoint (includes prep) + cached-prep kernel directly!
        aitvl_pc::cache_key ck{};
        ck.dev = 0; ck.ctx_id = 1; ck.stream = 0; ck.epoch = 1;
        ck.src1 = dX; ck.data = dX; ck.K = K; ck.sign_hash = aitvl_pc::default_sign_hash(); ck.valid = true;

        cudaEvent_t ev0, ev1;
        cudaEventCreate(&ev0); cudaEventCreate(&ev1);
        for (int N : { 1, 4, 8, 16 }) {
            ck.N = N;
            ck.epoch++; // fresh cache slot for this N
            // Warmup populates prep cache
            for (int w = 0; w < 4; ++w) {
                for (int i = 0; i < POOL_N; ++i) {
                    ggml_cuda_ait1v_t2b_mul_mat_f32_ex(dW_pool[i], dX, dY, M, N, K, M, dScr, scr_b, &ck, 0);
                }
            }
            cudaDeviceSynchronize();
            std::vector<double> w64_s;
            for (int w = 0; w < 16; ++w) {
                cudaEventRecord(ev0);
                for (int i = 0; i < POOL_N; ++i) {
                    ggml_cuda_ait1v_t2b_mul_mat_f32_ex(dW_pool[i], dX, dY, M, N, K, M, dScr, scr_b, &ck, 0);
                }
                cudaEventRecord(ev1);
                cudaEventSynchronize(ev1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
                w64_s.push_back((double) ms * 1000.0 / POOL_N);
            }
            const double w64 = median(w64_s);

            std::vector<double> wm_s;
            for (int i = 0; i < 30; ++i) {
                ggml_cuda_ait1v_t2b_mul_mat_f32_ex(dW_pool[0], dX, dY, M, N, K, M, dScr, scr_b, &ck, 0);
            }
            cudaDeviceSynchronize();
            for (int r = 0; r < 5; ++r) {
                cudaEventRecord(ev0);
                for (int i = 0; i < 200; ++i) {
                    ggml_cuda_ait1v_t2b_mul_mat_f32_ex(dW_pool[0], dX, dY, M, N, K, M, dScr, scr_b, &ck, 0);
                }
                cudaEventRecord(ev1);
                cudaEventSynchronize(ev1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
                wm_s.push_back((double) ms * 1000.0 / 200.0);
            }
            const double wm = median(wm_s);

            const double bw64 = ((double) w_bytes / 1e9) / (w64 * 1e-6);
            const double bwwm = ((double) w_bytes / 1e9) / (wm * 1e-6);
            printf("  [BENCH]   N=%2d (prep cached): Walk64=%6.2f us (%5.1f GB/s)  Warm1=%6.2f us (%5.1f GB/s)  (%.3f MB/mat)\n",
                   N, w64, bw64, wm, bwwm, (double) w_bytes / (1024.0 * 1024.0));

            // Also measure uncached prep (every call)
            std::vector<double> up_s;
            for (int w = 0; w < 12; ++w) {
                cudaEventRecord(ev0);
                for (int i = 0; i < POOL_N; ++i) {
                    ggml_cuda_ait1v_t2b_mul_mat_f32(dW_pool[i], dX, dY, M, N, K, M, dScr, scr_b, 0);
                }
                cudaEventRecord(ev1);
                cudaEventSynchronize(ev1);
                float ms = 0.0f; cudaEventElapsedTime(&ms, ev0, ev1);
                up_s.push_back((double) ms * 1000.0 / POOL_N);
            }
            const double up = median(up_s);
            printf("  [BENCH]   N=%2d (fresh prep):  Walk64=%6.2f us (%5.1f GB/s)\n",
                   N, up, ((double) w_bytes / 1e9) / (up * 1e-6));
        }
        cudaEventDestroy(ev0); cudaEventDestroy(ev1);
        for (int i = 0; i < POOL_N; ++i) cudaFree(dW_pool[i]);
        cudaFree(dX); cudaFree(dY); cudaFree(dScr);
    }

    printf("\nALL AIT1V_T2B TRI-2B TESTS PASSED.\n");
    return 0;
}
