#include "ai4_v3_encode.h"
#include "ait5v_encode.h"
#include "ggml-ai4-decode.h"
#include "ggml-ait5v.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml.h"
#include "gguf.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Direct entry points exported from ggml/src/ggml-cuda/ait5v.cu
extern void ggml_cuda_ait5v_prep_q8(
        const float * X, int64_t N, int64_t K,
        int8_t * Xq, float * Xd, float * Xs,
        cudaStream_t stream);
extern void ggml_cuda_ait5v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream);
// ggml/src/ggml-cuda/ait5v-igemm.cu and ait5v-glu.cu
extern void ggml_cuda_ait5v_igemm_raw(
        const uint8_t * W, void * D, size_t D_bytes,
        const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        cudaStream_t stream);
extern void ggml_cuda_ait5v_mm_small(
        const uint8_t * const * W, float * const * Y, const int64_t * ldy, const int64_t * M, int n,
        int64_t N, int64_t K, const int8_t * Xq, const float * Xd, const float * Xs, cudaStream_t stream);
extern void ggml_cuda_ait5v_glu_small(
        const uint8_t * Wg, const uint8_t * Wu, float * Y, int64_t ldy, int64_t M, int64_t N, int64_t K,
        const int8_t * Xq, const float * Xd, const float * Xs, int glu_op, float alpha, float limit, cudaStream_t stream);

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t) b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static void check_cuda(cudaError_t err, const char * expr) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error %s: %s\n", expr, cudaGetErrorString(err));
        std::exit(1);
    }
}

static double shannon_floor_mse(double bpw) {
    return std::pow(2.0, -2.0 * bpw);
}

static void print_codec_stats(
        const char * label,
        ggml_type type,
        const float * W_ref,
        const uint8_t * enc,
        size_t enc_nbytes,
        int64_t M, int64_t K,
        double payload_bpw, double actual_bpw,
        float enc_ms) {
    std::vector<float> W_deq((size_t) M * (size_t) K, 0.0f);
    for (int64_t g = 0; g < M / 16; ++g) {
        if (!ggml_ai4_dequantize_slab(type, enc, K, g, W_deq.data() + (size_t) g * 16u * (size_t) K)) {
            fprintf(stderr, "FAIL: dequant slab %lld for %s\n", (long long) g, label);
            std::exit(2);
        }
    }
    double mse_num = 0.0, ref_pow = 0.0, dot = 0.0, deq_pow = 0.0;
    double lane_err[4] = {}, phase_err[4] = {};
    int64_t lane_cnt[4] = {}, phase_cnt[4] = {};

    std::vector<float> Y_ref((size_t) M * (size_t) K);
    std::vector<float> Y_deq((size_t) M * (size_t) K);
    ai4_v3_rotate_matrix_cpu(W_ref, Y_ref.data(), M, K, 256, nullptr);
    ai4_v3_rotate_matrix_cpu(W_deq.data(), Y_deq.data(), M, K, 256, nullptr);

    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            const size_t idx = (size_t) r * (size_t) K + (size_t) c;
            const double a = W_ref[idx];
            const double b = W_deq[idx];
            const double d = a - b;
            mse_num += d * d;
            ref_pow += a * a;
            deq_pow += b * b;
            dot     += a * b;

            const double dr = (double) Y_ref[idx] - (double) Y_deq[idx];
            const int lane = (int) (c & 3);
            const int ph   = (int) ((c >> 2) & 3);
            lane_err[lane] += dr * dr;
            lane_cnt[lane] += 1;
            phase_err[ph]  += dr * dr;
            phase_cnt[ph]  += 1;
        }
    }
    const double rel_mse = mse_num / std::max(ref_pow, 1e-30);
    const double abs_mse = mse_num / (double) ((size_t) M * (size_t) K);
    const double cos_sim = dot / std::sqrt(std::max(ref_pow * deq_pow, 1e-30));
    const double pay_eff = 100.0 * shannon_floor_mse(payload_bpw) / std::max(rel_mse, 1e-30);
    const double act_eff = 100.0 * shannon_floor_mse(actual_bpw)  / std::max(rel_mse, 1e-30);
    const double mws = (enc_ms > 0.0f) ? ((double) M * (double) K / ((double) enc_ms * 1e3)) : 0.0;

    printf("  %-26s | rel_MSE=%.7f abs_MSE=%.7f | pay_eff(%.2f)=%.2f%% act_eff(%.5f)=%.2f%% | cos=%.6f | enc=%.1f ms (%.2f Mwt/s) | bytes=%zu\n",
           label, rel_mse, abs_mse, payload_bpw, pay_eff, actual_bpw, act_eff, cos_sim, enc_ms, mws, enc_nbytes);
    if (type == GGML_TYPE_AIT5V_U2_512) {
        const double var_r = ref_pow / (double) ((size_t) M * (size_t) K);
        printf("    rot_lane_rel_MSE = [%.6f, %.6f, %.6f, %.6f]  rot_phase_rel_MSE = [%.6f, %.6f, %.6f, %.6f]\n",
               lane_err[0] / (lane_cnt[0] * var_r), lane_err[1] / (lane_cnt[1] * var_r),
               lane_err[2] / (lane_cnt[2] * var_r), lane_err[3] / (lane_cnt[3] * var_r),
               phase_err[0] / (phase_cnt[0] * var_r), phase_err[1] / (phase_cnt[1] * var_r),
               phase_err[2] / (phase_cnt[2] * var_r), phase_err[3] / (phase_cnt[3] * var_r));
    }
}

static bool run_ggml_mul_mat_parity(
        ggml_backend_t backend,
        ggml_type wtype,
        const uint8_t * W_enc, size_t W_bytes,
        const float * W_deq,
        int64_t M, int64_t K, int64_t N,
        bool adversarial_const_x,
        double & max_abs_out, double & rel_l2_out) {
    std::mt19937 rng(adversarial_const_x ? 7777u : (uint32_t) (1000 + N));
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X((size_t) N * (size_t) K);
    for (size_t i = 0; i < X.size(); ++i) {
        X[i] = adversarial_const_x ? (2.5f + 0.02f * nd(rng)) : nd(rng);
    }

    // Reference Y_ref [N, M] (row n has M outputs: Y[n, m] = dot(W_deq[m, :], X[n, :]))
    std::vector<float> Y_ref((size_t) N * (size_t) M, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t m = 0; m < M; ++m) {
            double s = 0.0;
            const float * wr = W_deq + (size_t) m * (size_t) K;
            const float * xr = X.data() + (size_t) n * (size_t) K;
            for (int64_t k = 0; k < K; ++k) s += (double) wr[k] * (double) xr[k];
            Y_ref[(size_t) n * (size_t) M + (size_t) m] = (float) s;
        }
    }

    struct ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tW = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * tX = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * tY = ggml_mul_mat(ctx, tW, tX);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(tW, W_enc, 0, W_bytes);
    ggml_backend_tensor_set(tX, X.data(), 0, X.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tY);
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> Y_gpu((size_t) N * (size_t) M);
    ggml_backend_tensor_get(tY, Y_gpu.data(), 0, Y_gpu.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < Y_ref.size(); ++i) {
        const double d = std::fabs((double) Y_gpu[i] - (double) Y_ref[i]);
        if (d > max_abs) max_abs = d;
        err2 += d * d;
        ref2 += (double) Y_ref[i] * (double) Y_ref[i];
    }
    max_abs_out = max_abs;
    rel_l2_out  = std::sqrt(err2 / std::max(ref2, 1e-30));
    return std::isfinite(rel_l2_out);
}

static bool run_ggml_mul_mat_id_parity(
        ggml_backend_t backend,
        int64_t M, int64_t K, int64_t E, int64_t n_used, int64_t N_tok,
        double & rel_l2_out) {
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t slice_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, M, K);
    std::vector<uint8_t> W_enc((size_t) E * slice_b);
    std::vector<float>   W_deq((size_t) E * (size_t) M * (size_t) K);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;

    for (int64_t e = 0; e < E; ++e) {
        std::vector<float> We((size_t) M * (size_t) K);
        for (float & v : We) v = nd(rng) * (0.5f + 0.25f * (float) e);
        if (ait5v_cuda_encode_tensor_ex(We.data(), M, K, nullptr, nullptr, opts,
                                        W_enc.data() + (size_t) e * slice_b, slice_b, nullptr, 512, 1) != 0) {
            return false;
        }
        for (int64_t g = 0; g < M / 16; ++g) {
            ggml_ai4_dequantize_slab(GGML_TYPE_AIT5V_U2_512,
                                     W_enc.data() + (size_t) e * slice_b, K, g,
                                     W_deq.data() + ((size_t) e * (size_t) M + (size_t) g * 16u) * (size_t) K);
        }
    }

    std::vector<float> X((size_t) N_tok * (size_t) K);
    for (float & v : X) v = nd(rng);

    std::vector<int32_t> ids((size_t) N_tok * (size_t) n_used);
    for (int64_t t = 0; t < N_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            // Include a negative/skipped expert ID to test id < 0 guard!
            ids[(size_t) t * (size_t) n_used + (size_t) u] = (t == 1 && u == 1) ? -1 : (int32_t) ((t + u) % E);
        }
    }

    struct ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tW  = ggml_new_tensor_3d(ctx, GGML_TYPE_AIT5V_U2_512, K, M, E);
    ggml_tensor * tX  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, N_tok);
    ggml_tensor * tID = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, N_tok);
    ggml_tensor * tY  = ggml_mul_mat_id(ctx, tW, tX, tID);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(tW,  W_enc.data(), 0, W_enc.size());
    ggml_backend_tensor_set(tX,  X.data(),     0, X.size() * sizeof(float));
    ggml_backend_tensor_set(tID, ids.data(),   0, ids.size() * sizeof(int32_t));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tY);
    ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    std::vector<float> Y_gpu((size_t) N_tok * (size_t) n_used * (size_t) M);
    ggml_backend_tensor_get(tY, Y_gpu.data(), 0, Y_gpu.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);

    double err2 = 0.0, ref2 = 0.0;
    for (int64_t t = 0; t < N_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            const int32_t eid = ids[(size_t) t * (size_t) n_used + (size_t) u];
            if (eid < 0) continue; // skipped slot
            for (int64_t m = 0; m < M; ++m) {
                double ref = 0.0;
                const float * wr = W_deq.data() + ((size_t) eid * (size_t) M + (size_t) m) * (size_t) K;
                const float * xr = X.data() + (size_t) t * (size_t) K;
                for (int64_t k = 0; k < K; ++k) ref += (double) wr[k] * (double) xr[k];
                const double got = Y_gpu[((size_t) t * (size_t) n_used + (size_t) u) * (size_t) M + (size_t) m];
                const double d = got - ref;
                err2 += d * d;
                ref2 += ref * ref;
            }
        }
    }
    rel_l2_out = std::sqrt(err2 / std::max(ref2, 1e-30));
    return std::isfinite(rel_l2_out);
}

static double bench_ggml_mul_mat_ms(
        ggml_backend_t backend,
        ggml_type wtype,
        int64_t M, int64_t K, int64_t N,
        int warmup, int iters) {
    const size_t wbytes = ai4_v3_tensor_nbytes(wtype, M, K);
    std::vector<uint8_t> W_dummy(wbytes, 0x3Cu);
    std::vector<float> X((size_t) N * (size_t) K, 0.25f);

    struct ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tW = ggml_new_tensor_2d(ctx, wtype, K, M);
    ggml_tensor * tX = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * tY = ggml_mul_mat(ctx, tW, tX);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    ggml_backend_tensor_set(tW, W_dummy.data(), 0, wbytes);
    ggml_backend_tensor_set(tX, X.data(), 0, X.size() * sizeof(float));

    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, tY);

    for (int i = 0; i < warmup; ++i) ggml_backend_graph_compute(backend, gf);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) ggml_backend_graph_compute(backend, gf);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return (double) ms / (double) iters;
}

static double bench_raw_mode_ms(
        const uint8_t * d_W, const int8_t * d_Xq, const float * d_Xd, const float * d_Xs, float * d_Y,
        int64_t M, int64_t N, int64_t K, int mode, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        ggml_cuda_ait5v_mul_mat_raw(d_W, d_Xq, d_Xd, d_Xs, d_Y, M, N, K, M, mode, nullptr);
    }
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        ggml_cuda_ait5v_mul_mat_raw(d_W, d_Xq, d_Xd, d_Xs, d_Y, M, N, K, M, mode, nullptr);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms / (double) iters;
}

static void run_glimmer_real_weights(const char * gguf_path) {
    struct gguf_init_params gp = { /*no_alloc=*/true, nullptr };
    struct gguf_context * gf = gguf_init_from_file(gguf_path, gp);
    if (!gf) {
        printf("\n[2] Real Glimmer BF16 weights: skipped (file not readable: %s)\n", gguf_path);
        return;
    }
    const int64_t nt = gguf_get_n_tensors(gf);
    int64_t picked = -1;
    std::string picked_name;
    int64_t pK = 0, pM = 0;
    for (int64_t i = 0; i < nt; ++i) {
        const char * name = gguf_get_tensor_name(gf, i);
        const ggml_type t = gguf_get_tensor_type(gf, i);
        if (t != GGML_TYPE_BF16 && t != GGML_TYPE_F16 && t != GGML_TYPE_F32) continue;
        // Look for a real transformer linear matrix with K % 512 == 0 and M >= 256
        if (std::strstr(name, "attn_q.weight") || std::strstr(name, "ffn_down.weight") ||
            std::strstr(name, "ffn_gate.weight")) {
            const size_t sz = gguf_get_tensor_size(gf, i);
            (void) sz;
            // Read dimensions via ggml_init_from_file? Easier: check with ggml ctx!
            picked = i;
            picked_name = name;
            break;
        }
    }
    gguf_free(gf);
    if (picked < 0) {
        printf("\n[2] Real Glimmer BF16 weights: no matching tensor found in %s\n", gguf_path);
        return;
    }

    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gp2 = { /*no_alloc=*/true, &meta_ctx };
    gf = gguf_init_from_file(gguf_path, gp2);
    if (!gf || !meta_ctx) return;

    struct ggml_tensor * chosen = nullptr;
    for (struct ggml_tensor * t = ggml_get_first_tensor(meta_ctx); t; t = ggml_get_next_tensor(meta_ctx, t)) {
        if ((t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) &&
            t->ne[0] >= 1024 && (t->ne[0] % 512) == 0 && t->ne[1] >= 256 && t->ne[2] == 1 &&
            (std::strstr(t->name, "blk.10.") || std::strstr(t->name, "blk.20.") || std::strstr(t->name, "blk.0."))) {
            if (std::strstr(t->name, "attn_q") || std::strstr(t->name, "ffn_down") || std::strstr(t->name, "ffn_gate")) {
                chosen = t;
                break;
            }
        }
    }
    if (!chosen) {
        gguf_free(gf);
        ggml_free(meta_ctx);
        return;
    }
    picked_name = chosen->name;
    pK = chosen->ne[0];
    pM = std::min<int64_t>(256, (chosen->ne[1] / 16) * 16);
    const int64_t tid = gguf_find_tensor(gf, picked_name.c_str());
    const size_t data_off = gguf_get_data_offset(gf) + gguf_get_tensor_offset(gf, tid);
    const ggml_type src_type = chosen->type;
    gguf_free(gf);
    ggml_free(meta_ctx);

    FILE * fp = std::fopen(gguf_path, "rb");
    if (!fp) return;
#if defined(_WIN32)
    if ((uint64_t) data_off > (uint64_t) INT64_MAX || _fseeki64(fp, (int64_t) data_off, SEEK_SET) != 0) { std::fclose(fp); return; }
#else
    if ((uint64_t) data_off > (uint64_t) INT64_MAX || fseeko(fp, (off_t) data_off, SEEK_SET) != 0) { std::fclose(fp); return; }
#endif
    std::vector<float> W((size_t) pM * (size_t) pK);
    if (src_type == GGML_TYPE_BF16) {
        std::vector<uint16_t> raw((size_t) pM * (size_t) pK);
        if (std::fread(raw.data(), 2, raw.size(), fp) != raw.size()) { std::fclose(fp); return; }
        for (size_t i = 0; i < raw.size(); ++i) W[i] = bf16_to_f32(raw[i]);
    } else if (src_type == GGML_TYPE_F16) {
        std::vector<uint16_t> raw((size_t) pM * (size_t) pK);
        if (std::fread(raw.data(), 2, raw.size(), fp) != raw.size()) { std::fclose(fp); return; }
        for (size_t i = 0; i < raw.size(); ++i) W[i] = ggml_fp16_to_fp32(raw[i]);
    } else {
        if (std::fread(W.data(), 4, W.size(), fp) != W.size()) { std::fclose(fp); return; }
    }
    std::fclose(fp);

    printf("\n[2] Real Glimmer 1.5 Weights (%s, slice %lldx%lld = %lld weights):\n",
           picked_name.c_str(), (long long) pM, (long long) pK, (long long) (pM * pK));

    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;
    float ms = 0.0f;

    {
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, pM, pK);
        std::vector<uint8_t> enc(nb);
        ait5v_cuda_encode_tensor_ex(W.data(), pM, pK, nullptr, nullptr, opts, enc.data(), nb, &ms, 1024, 1);
        print_codec_stats("AIT5V_U2_512 (s1, k1024)", GGML_TYPE_AIT5V_U2_512, W.data(), enc.data(), nb, pM, pK, 5.0, 5.03125, ms);
    }
    {
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5_U, pM, pK);
        std::vector<uint8_t> enc(nb);
        ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIT5_U, W.data(), pM, pK, nullptr, nullptr, opts, enc.data(), nb, &ms);
        print_codec_stats("AIT5_U (legacy /128)", GGML_TYPE_AIT5_U, W.data(), enc.data(), nb, pM, pK, 5.0, 5.125, ms);
    }
    {
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4_U2_512, pM, pK);
        std::vector<uint8_t> enc(nb);
        ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIT4_U2_512, W.data(), pM, pK, nullptr, nullptr, opts, enc.data(), nb, &ms);
        print_codec_stats("AIT4_U2_512 (/512)", GGML_TYPE_AIT4_U2_512, W.data(), enc.data(), nb, pM, pK, 4.0, 4.03125, ms);
    }
}

// -------------------------------------------------------------------------------------------------
// Exact-identity checks of the grouped / fused-GLU / IGEMM paths against the original kernels
// -------------------------------------------------------------------------------------------------

// random AIT5V bytes with finite fp16 row scales sized so outputs stay O(1) for N(0,1) activations
static std::vector<uint8_t> random_ait5v(int64_t M, int64_t K, std::mt19937 & rng) {
    const int64_t n_blk = K / AIT5V_BLOCK_K;
    std::vector<uint8_t> W((size_t) (M / 16) * (size_t) n_blk * AIT5V_BLOCK_BYTES);
    for (size_t i = 0; i + 4 <= W.size(); i += 4) {
        const uint32_t v = rng();
        std::memcpy(&W[i], &v, 4);
    }
    std::uniform_real_distribution<float> ud(0.75f, 1.25f);
    const float base = 1.0f / (68.0f * std::sqrt((float) K));
    for (int64_t b = 0; b < (M / 16) * n_blk; ++b) {
        ggml_fp16_t * sc = reinterpret_cast<ggml_fp16_t *>(&W[(size_t) b * AIT5V_BLOCK_BYTES]);
        for (int r = 0; r < 16; ++r) {
            sc[r] = ggml_fp32_to_fp16(base * ud(rng));
        }
    }
    return W;
}

struct dev_act {
    float  * X  = nullptr;
    int8_t * Xq = nullptr;
    float  * Xd = nullptr;
    float  * Xs = nullptr;
    dev_act(const std::vector<float> & x, int64_t N, int64_t K) {
        check_cuda(cudaMalloc(&X,  x.size() * sizeof(float)), "act X");
        check_cuda(cudaMalloc(&Xq, (size_t) N * (size_t) K), "act Xq");
        check_cuda(cudaMalloc(&Xd, (size_t) N * (size_t) (K / 256) * sizeof(float)), "act Xd");
        check_cuda(cudaMalloc(&Xs, (size_t) N * (size_t) (K / 256) * sizeof(float)), "act Xs");
        check_cuda(cudaMemcpy(X, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice), "act cpy");
        ggml_cuda_ait5v_prep_q8(X, N, K, Xq, Xd, Xs, nullptr);
    }
    ~dev_act() { cudaFree(X); cudaFree(Xq); cudaFree(Xd); cudaFree(Xs); }
};

static std::vector<float> random_x(int64_t N, int64_t K, bool adversarial, std::mt19937 & rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X((size_t) N * (size_t) K);
    for (float & v : X) v = adversarial ? (2.5f + 0.02f * nd(rng)) : nd(rng);
    return X;
}

static uint8_t * to_dev(const std::vector<uint8_t> & h) {
    uint8_t * d = nullptr;
    check_cuda(cudaMalloc(&d, h.size()), "to_dev malloc");
    check_cuda(cudaMemcpy(d, h.data(), h.size(), cudaMemcpyHostToDevice), "to_dev cpy");
    return d;
}

static std::vector<float> from_dev(const float * d, size_t n) {
    std::vector<float> h(n);
    check_cuda(cudaDeviceSynchronize(), "sync");
    check_cuda(cudaMemcpy(h.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost), "from_dev cpy");
    return h;
}

// number of bitwise-different floats
static size_t count_diff(const std::vector<float> & a, const std::vector<float> & b) {
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        bad += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return bad;
}

// The pre-SMEM-staging k_ait5v_prep_q8 (flattened job index, lane*8 float4 pair loads), kept as the bit-exact
// reference. __fdividef is the div.approx.ftz the -use_fast_math ggml-cuda build emits (they differ only for denormals).
__constant__ static const uint32_t c_ref_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

static __global__ void __launch_bounds__(128) k_prep_q8_ref(
        const float * __restrict__ X, int8_t * __restrict__ Xq, float * __restrict__ Xd, float * __restrict__ Xs,
        int64_t N, int64_t K) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t n_h256 = K >> 8;
    const int64_t job = (int64_t) blockIdx.x * 4 + warp;
    if (job >= N * n_h256) {
        return;
    }
    const int64_t tok = job / n_h256;
    const int64_t hb  = job % n_h256;

    const float * xp = X + tok * K + (hb << 8) + (lane << 3);
    const float4 f0 = __ldg(reinterpret_cast<const float4 *>(xp));
    const float4 f1 = __ldg(reinterpret_cast<const float4 *>(xp + 4));

    const uint32_t sw = c_ref_sign_bits[lane >> 2];
    const int sb = (lane & 3) << 3;
    constexpr float nrm = 0.0625f;
    const float f[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
    float v[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = f[k] * (((sw >> (sb + k)) & 1u) ? -nrm : nrm);
    }
#pragma unroll
    for (int h = 1; h <= 4; h <<= 1) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if ((k & h) == 0) {
                const float t0 = v[k] + v[k + h];
                const float t1 = v[k] - v[k + h];
                v[k] = t0;
                v[k + h] = t1;
            }
        }
    }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float o = __shfl_xor_sync(0xFFFFFFFFu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    float amax = fmaxf(
        fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
        fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));
    }
    const float d_x   = amax * (1.0f / 127.0f);
    const float inv_s = (amax > 0.0f) ? __fdividef(127.0f, amax) : 0.0f;
    uint32_t p[2] = { 0, 0 };
    int sum_q = 0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int q = max(-127, min(127, __float2int_rn(v[k] * inv_s)));
        sum_q += q;
        p[k >> 2] |= ((uint32_t) (uint8_t) (int8_t) q) << ((k & 3) * 8);
    }
    *reinterpret_cast<uint2 *>(Xq + tok * K + (hb << 8) + (lane << 3)) = make_uint2(p[0], p[1]);
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        sum_q += __shfl_xor_sync(0xFFFFFFFFu, sum_q, mask);
    }
    if (lane == 0) {
        Xd[job] = d_x;
        Xs[job] = (float) sum_q * d_x;
    }
}

static void prep_q8_ref(const float * X, int64_t N, int64_t K, int8_t * Xq, float * Xd, float * Xs) {
    const int64_t jobs = N * (K >> 8);
    k_prep_q8_ref<<<(unsigned) ((jobs + 3) / 4), 128>>>(X, Xq, Xd, Xs, N, K);
}

// prep output vs the reference kernel, bit for bit; token 0 is all zeros (amax = 0) and the last token is scaled by 1e4
static bool check_prep_exact(int64_t N, int64_t K, bool adversarial, std::mt19937 & rng) {
    std::vector<float> xh = random_x(N, K, adversarial, rng);
    std::fill(xh.begin(), xh.begin() + K, 0.0f);
    if (N > 1) {
        for (int64_t i = (N - 1) * K; i < N * K; ++i) xh[(size_t) i] *= 1e4f;
    }
    const size_t nq = (size_t) N * (size_t) K, nd = (size_t) N * (size_t) (K / 256);
    dev_act a(xh, N, K);
    int8_t * Xq = nullptr;
    float * Xd = nullptr, * Xs = nullptr;
    check_cuda(cudaMalloc(&Xq, nq), "prep ref Xq");
    check_cuda(cudaMalloc(&Xd, nd * sizeof(float)), "prep ref Xd");
    check_cuda(cudaMalloc(&Xs, nd * sizeof(float)), "prep ref Xs");
    prep_q8_ref(a.X, N, K, Xq, Xd, Xs);
    check_cuda(cudaGetLastError(), "prep ref launch");
    std::vector<int8_t> q0(nq), q1(nq);
    check_cuda(cudaDeviceSynchronize(), "prep sync");
    check_cuda(cudaMemcpy(q0.data(), Xq, nq, cudaMemcpyDeviceToHost), "prep q0");
    check_cuda(cudaMemcpy(q1.data(), a.Xq, nq, cudaMemcpyDeviceToHost), "prep q1");
    size_t bad_q = 0;
    for (size_t i = 0; i < nq; ++i) bad_q += q0[i] != q1[i];
    const size_t bad_d = count_diff(from_dev(Xd, nd), from_dev(a.Xd, nd));
    const size_t bad_s = count_diff(from_dev(Xs, nd), from_dev(a.Xs, nd));
    const bool ok = bad_q == 0 && bad_d == 0 && bad_s == 0;
    printf("  prep_q8 vs reference N=%-5lld K=%-5lld %s | Xq %zu, Xd %zu, Xs %zu differ %s\n",
           (long long) N, (long long) K, adversarial ? "(adversarial)" : "(normal)     ", bad_q, bad_d, bad_s, ok ? "PASS" : "FAIL");
    cudaFree(Xq); cudaFree(Xd); cudaFree(Xs);
    return ok;
}

static bool check_igemm_exact(int64_t M, int64_t K, int64_t N, bool adversarial, size_t d_bytes, std::mt19937 & rng) {
    const std::vector<uint8_t> Wh = random_ait5v(M, K, rng);
    uint8_t * W = to_dev(Wh);
    dev_act x(random_x(N, K, adversarial, rng), N, K);
    float * Y0 = nullptr, * Y1 = nullptr;
    void * D = nullptr;
    check_cuda(cudaMalloc(&Y0, (size_t) N * (size_t) M * sizeof(float)), "Y0");
    check_cuda(cudaMalloc(&Y1, (size_t) N * (size_t) M * sizeof(float)), "Y1");
    check_cuda(cudaMalloc(&D, d_bytes), "D");
    ggml_cuda_ait5v_mul_mat_raw(W, x.Xq, x.Xd, x.Xs, Y0, M, N, K, M, 0, nullptr);
    check_cuda(cudaMemset(Y1, 0xFF, (size_t) N * (size_t) M * sizeof(float)), "Y1 poison");
    ggml_cuda_ait5v_igemm_raw(W, D, d_bytes, x.Xq, x.Xd, x.Xs, Y1, M, M, N, K, nullptr);
    const std::vector<float> h0 = from_dev(Y0, (size_t) N * (size_t) M);
    const std::vector<float> h1 = from_dev(Y1, (size_t) N * (size_t) M);
    const size_t bad = count_diff(h0, h1);
    printf("  IGEMM vs prefill_imma %5lldx%-5lld N=%-4lld %s strips<=%zu MiB | %zu / %zu differ %s\n",
           (long long) M, (long long) K, (long long) N, adversarial ? "(adversarial)" : "(normal)     ",
           d_bytes >> 20, bad, h0.size(), bad == 0 ? "PASS" : "FAIL");
    cudaFree(W); cudaFree(Y0); cudaFree(Y1); cudaFree(D);
    return bad == 0;
}

// grouped launch over members of one activation vs one original launch per member
static bool check_group_exact(const std::vector<int64_t> & Ms, int64_t K, int64_t N, std::mt19937 & rng) {
    const int n = (int) Ms.size();
    std::vector<uint8_t *> W(n);
    std::vector<float *> Y0(n), Y1(n);
    std::vector<int64_t> ldy(Ms);
    for (int i = 0; i < n; ++i) {
        W[i] = to_dev(random_ait5v(Ms[i], K, rng));
        check_cuda(cudaMalloc(&Y0[i], (size_t) N * (size_t) Ms[i] * sizeof(float)), "gY0");
        check_cuda(cudaMalloc(&Y1[i], (size_t) N * (size_t) Ms[i] * sizeof(float)), "gY1");
    }
    dev_act x(random_x(N, K, false, rng), N, K);
    for (int i = 0; i < n; ++i) {
        ggml_cuda_ait5v_mul_mat_raw(W[i], x.Xq, x.Xd, x.Xs, Y0[i], Ms[i], N, K, Ms[i], 0, nullptr);
    }
    std::vector<const uint8_t *> Wc(W.begin(), W.end());
    ggml_cuda_ait5v_mm_small(Wc.data(), Y1.data(), ldy.data(), Ms.data(), n, N, K, x.Xq, x.Xd, x.Xs, nullptr);
    size_t bad = 0, tot = 0;
    for (int i = 0; i < n; ++i) {
        const std::vector<float> h0 = from_dev(Y0[i], (size_t) N * (size_t) Ms[i]);
        const std::vector<float> h1 = from_dev(Y1[i], (size_t) N * (size_t) Ms[i]);
        bad += count_diff(h0, h1);
        tot += h0.size();
        cudaFree(W[i]); cudaFree(Y0[i]); cudaFree(Y1[i]);
    }
    printf("  group(%d) vs separate  K=%-5lld N=%-2lld M0=%-5lld       | %zu / %zu differ %s\n",
           n, (long long) K, (long long) N, (long long) Ms[0], bad, tot, bad == 0 ? "PASS" : "FAIL");
    return bad == 0;
}

static float host_glu(int op, float g, float u) {
    if (op == 0) {
        return g / (1.0f + std::exp(-g)) * u;
    }
    const float c = 0.79788456080286535587989211986876f;
    return 0.5f * g * (1.0f + std::tanh(c * g * (1.0f + 0.044715f * g * g))) * u;
}

// fused GLU vs the original gate / up launches + host GLU (host expf / tanhf differ by ulps)
static bool check_glu_raw(int64_t M, int64_t K, int64_t N, int op, std::mt19937 & rng) {
    uint8_t * Wg = to_dev(random_ait5v(M, K, rng));
    uint8_t * Wu = to_dev(random_ait5v(M, K, rng));
    dev_act x(random_x(N, K, false, rng), N, K);
    float * Yg = nullptr, * Yu = nullptr, * Yf = nullptr;
    const size_t ny = (size_t) N * (size_t) M;
    check_cuda(cudaMalloc(&Yg, ny * sizeof(float)), "Yg");
    check_cuda(cudaMalloc(&Yu, ny * sizeof(float)), "Yu");
    check_cuda(cudaMalloc(&Yf, ny * sizeof(float)), "Yf");
    ggml_cuda_ait5v_mul_mat_raw(Wg, x.Xq, x.Xd, x.Xs, Yg, M, N, K, M, 0, nullptr);
    ggml_cuda_ait5v_mul_mat_raw(Wu, x.Xq, x.Xd, x.Xs, Yu, M, N, K, M, 0, nullptr);
    ggml_cuda_ait5v_glu_small(Wg, Wu, Yf, M, M, N, K, x.Xq, x.Xd, x.Xs, op, 1.702f, 7.0f, nullptr);
    const std::vector<float> g = from_dev(Yg, ny), u = from_dev(Yu, ny), f = from_dev(Yf, ny);
    double max_rel = 0.0;
    for (size_t i = 0; i < ny; ++i) {
        const double ref = host_glu(op, g[i], u[i]);
        max_rel = std::max(max_rel, std::fabs((double) f[i] - ref) / std::max(1e-3, std::fabs(ref)));
    }
    const bool ok = max_rel < 1e-5;
    printf("  fused %s vs gate/up   %5lldx%-5lld N=%-2lld        | max_rel=%.3g %s\n",
           op == 0 ? "SwiGLU" : "GeGLU ", (long long) M, (long long) K, (long long) N, max_rel, ok ? "PASS" : "FAIL");
    cudaFree(Wg); cudaFree(Wu); cudaFree(Yg); cudaFree(Yu); cudaFree(Yf);
    return ok;
}

// graph: {gate, up, GLU} fused (default) vs the same graph with gate marked as output (no fusion); bitwise
static bool check_glu_graph(ggml_backend_t backend, int64_t M, int64_t K, int64_t N, bool geglu, std::mt19937 & rng) {
    const std::vector<uint8_t> wg = random_ait5v(M, K, rng), wu = random_ait5v(M, K, rng);
    const std::vector<float> X = random_x(N, K, false, rng);
    std::vector<float> out[2];
    for (int pass = 0; pass < 2; ++pass) {
        struct ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        struct ggml_context * ctx = ggml_init(ip);
        ggml_tensor * tWg = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT5V_U2_512, K, M);
        ggml_tensor * tWu = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT5V_U2_512, K, M);
        ggml_tensor * tX  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
        ggml_tensor * tg  = ggml_mul_mat(ctx, tWg, tX);
        ggml_tensor * tu  = ggml_mul_mat(ctx, tWu, tX);
        ggml_tensor * tY  = geglu ? ggml_geglu_split(ctx, tg, tu) : ggml_swiglu_split(ctx, tg, tu);
        if (pass == 1) {
            ggml_set_output(tg);
        }
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        ggml_backend_tensor_set(tWg, wg.data(), 0, wg.size());
        ggml_backend_tensor_set(tWu, wu.data(), 0, wu.size());
        ggml_backend_tensor_set(tX, X.data(), 0, X.size() * sizeof(float));
        struct ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, tY);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return false;
        }
        out[pass].resize((size_t) N * (size_t) M);
        ggml_backend_tensor_get(tY, out[pass].data(), 0, out[pass].size() * sizeof(float));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    const size_t bad = count_diff(out[0], out[1]);
    printf("  graph %s fused vs unfused %5lldx%-5lld N=%-2lld    | %zu / %zu differ %s\n",
           geglu ? "GeGLU " : "SwiGLU", (long long) M, (long long) K, (long long) N, bad, out[0].size(), bad == 0 ? "PASS" : "FAIL");
    return bad == 0;
}

// graph: q / k / v MUL_MATs of one activation (grouped launch, shared prep) vs one original launch per member; bitwise
static bool check_qkv_graph(ggml_backend_t backend, const int64_t (&Ms)[3], int64_t K, int64_t N, std::mt19937 & rng) {
    std::vector<uint8_t> wh[3];
    for (int i = 0; i < 3; ++i) wh[i] = random_ait5v(Ms[i], K, rng);
    const std::vector<float> X = random_x(N, K, false, rng);

    struct ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tX = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    ggml_tensor * tW[3], * tY[3];
    for (int i = 0; i < 3; ++i) tW[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_AIT5V_U2_512, K, Ms[i]);
    for (int i = 0; i < 3; ++i) tY[i] = ggml_mul_mat(ctx, tW[i], tX);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    for (int i = 0; i < 3; ++i) ggml_backend_tensor_set(tW[i], wh[i].data(), 0, wh[i].size());
    ggml_backend_tensor_set(tX, X.data(), 0, X.size() * sizeof(float));
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int i = 0; i < 3; ++i) ggml_build_forward_expand(gf, tY[i]);
    const bool ran = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> got[3];
    for (int i = 0; i < 3 && ran; ++i) {
        got[i].resize((size_t) N * (size_t) Ms[i]);
        ggml_backend_tensor_get(tY[i], got[i].data(), 0, got[i].size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    if (!ran) {
        return false;
    }

    dev_act x(X, N, K);
    size_t bad = 0, tot = 0;
    for (int i = 0; i < 3; ++i) {
        uint8_t * W = to_dev(wh[i]);
        float * Y = nullptr;
        check_cuda(cudaMalloc(&Y, (size_t) N * (size_t) Ms[i] * sizeof(float)), "qkv Y");
        ggml_cuda_ait5v_mul_mat_raw(W, x.Xq, x.Xd, x.Xs, Y, Ms[i], N, K, Ms[i], 0, nullptr);
        const std::vector<float> ref = from_dev(Y, (size_t) N * (size_t) Ms[i]);
        bad += count_diff(ref, got[i]);
        tot += ref.size();
        cudaFree(W); cudaFree(Y);
    }
    printf("  graph q/k/v %lld/%lld/%lld K=%-5lld N=%-4lld vs separate   | %zu / %zu differ %s\n",
           (long long) Ms[0], (long long) Ms[1], (long long) Ms[2], (long long) K, (long long) N, bad, tot, bad == 0 ? "PASS" : "FAIL");
    return bad == 0;
}

template <typename F>
static double time_ms(F && f, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) f();
    check_cuda(cudaDeviceSynchronize(), "time sync");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) f();
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms / (double) iters;
}

int main(int argc, char ** argv) {
    const char * glimmer_path = (argc > 1) ? argv[1] : "/mnt/data/glim15_factory_in/dflash-Muse-Glimmer-1.5-30B-BF16.gguf";

    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    printf("=== bench-ait5v on %s (SM %d.%d) ===\n", prop.name, prop.major, prop.minor);

    // -------------------------------------------------------------------------
    // [1] Full 131,072 N(0,1) Gaussian Benchmark (256 x 512)
    // -------------------------------------------------------------------------
    const int64_t GM = 256, GK = 512;
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W_gauss((size_t) GM * (size_t) GK);
    for (float & v : W_gauss) v = nd(rng);

    printf("\n[1] 131,072 N(0,1) Gaussian Benchmark (%lldx%lld):\n", (long long) GM, (long long) GK);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;
    float ms = 0.0f;

    std::vector<uint8_t> enc_5v_s1(ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, GM, GK));
    if (ait5v_cuda_encode_tensor_ex(W_gauss.data(), GM, GK, nullptr, nullptr, opts, enc_5v_s1.data(), enc_5v_s1.size(), &ms, 1024, 1) != 0) {
        fprintf(stderr, "FAIL: ait5v_cuda_encode_tensor_ex s1\n");
        return 1;
    }
    print_codec_stats("AIT5V_U2_512 (s1, k1024)", GGML_TYPE_AIT5V_U2_512, W_gauss.data(), enc_5v_s1.data(), enc_5v_s1.size(), GM, GK, 5.0, 5.03125, ms);

    std::vector<uint8_t> enc_5v_s2(ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, GM, GK));
    if (ait5v_cuda_encode_tensor_ex(W_gauss.data(), GM, GK, nullptr, nullptr, opts, enc_5v_s2.data(), enc_5v_s2.size(), &ms, 1024, 2) != 0) {
        fprintf(stderr, "FAIL: ait5v_cuda_encode_tensor_ex s2\n");
        return 1;
    }
    print_codec_stats("AIT5V_U2_512 (s2, k1024)", GGML_TYPE_AIT5V_U2_512, W_gauss.data(), enc_5v_s2.data(), enc_5v_s2.size(), GM, GK, 5.0, 5.03125, ms);

    std::vector<uint8_t> enc_5u(ai4_v3_tensor_nbytes(GGML_TYPE_AIT5_U, GM, GK));
    if (ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIT5_U, W_gauss.data(), GM, GK, nullptr, nullptr, opts, enc_5u.data(), enc_5u.size(), &ms) != 0) {
        fprintf(stderr, "FAIL: AIT5_U cuda encode\n");
        return 1;
    }
    print_codec_stats("AIT5_U (legacy /128)", GGML_TYPE_AIT5_U, W_gauss.data(), enc_5u.data(), enc_5u.size(), GM, GK, 5.0, 5.125, ms);

    std::vector<uint8_t> enc_4u(ai4_v3_tensor_nbytes(GGML_TYPE_AIT4_U2_512, GM, GK));
    if (ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIT4_U2_512, W_gauss.data(), GM, GK, nullptr, nullptr, opts, enc_4u.data(), enc_4u.size(), &ms) != 0) {
        fprintf(stderr, "FAIL: AIT4_U2_512 cuda encode\n");
        return 1;
    }
    print_codec_stats("AIT4_U2_512 (/512)", GGML_TYPE_AIT4_U2_512, W_gauss.data(), enc_4u.data(), enc_4u.size(), GM, GK, 4.0, 4.03125, ms);

    // -------------------------------------------------------------------------
    // [2] Real Glimmer 1.5 BF16 Weights
    // -------------------------------------------------------------------------
    run_glimmer_real_weights(glimmer_path);

    // -------------------------------------------------------------------------
    // [3] Exact FP32 Reference Parity + Adversarial Center-Cancellation + MUL_MAT_ID
    // -------------------------------------------------------------------------
    printf("\n[3] CUDA Kernel Parity & Adversarial Center-Cancellation (256x1024):\n");
    const int64_t PM = 256, PK = 1024;
    std::vector<float> W_par((size_t) PM * (size_t) PK);
    for (float & v : W_par) v = nd(rng);
    std::vector<uint8_t> W_par_enc(ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, PM, PK));
    ait5v_cuda_encode_tensor_ex(W_par.data(), PM, PK, nullptr, nullptr, opts, W_par_enc.data(), W_par_enc.size(), nullptr, 512, 1);
    std::vector<float> W_par_deq((size_t) PM * (size_t) PK);
    for (int64_t g = 0; g < PM / 16; ++g) {
        ggml_ai4_dequantize_slab(GGML_TYPE_AIT5V_U2_512, W_par_enc.data(), PK, g, W_par_deq.data() + (size_t) g * 16u * (size_t) PK);
    }

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "FAIL: ggml_backend_cuda_init(0)\n");
        return 1;
    }

    const int64_t ns[] = { 1, 2, 4, 8, 16, 32, 64, 256 };
    for (int64_t n : ns) {
        double max_abs = 0.0, rel_l2 = 0.0;
        if (!run_ggml_mul_mat_parity(backend, GGML_TYPE_AIT5V_U2_512, W_par_enc.data(), W_par_enc.size(), W_par_deq.data(), PM, PK, n, false, max_abs, rel_l2)) {
            fprintf(stderr, "FAIL: parity N=%lld\n", (long long) n);
            return 1;
        }
        printf("  MUL_MAT N=%-3lld (normal)      | rel_L2=%.6f max_abs=%.5f %s\n",
               (long long) n, rel_l2, max_abs, (rel_l2 < 0.012) ? "PASS" : "FAIL");
        if (rel_l2 >= 0.012) return 1;
    }
    for (int64_t n : { 1LL, 8LL, 64LL }) {
        double max_abs = 0.0, rel_l2 = 0.0;
        if (!run_ggml_mul_mat_parity(backend, GGML_TYPE_AIT5V_U2_512, W_par_enc.data(), W_par_enc.size(), W_par_deq.data(), PM, PK, n, true, max_abs, rel_l2)) {
            fprintf(stderr, "FAIL: adversarial parity N=%lld\n", (long long) n);
            return 1;
        }
        printf("  MUL_MAT N=%-3lld (adversarial) | rel_L2=%.6f max_abs=%.5f %s\n",
               (long long) n, rel_l2, max_abs, (rel_l2 < 0.015) ? "PASS" : "FAIL");
        if (rel_l2 >= 0.015) return 1;
    }

    // Verify mode=0 (u8 x s8) vs mode=1 (s8 x s8 + ^0x80808080u) match exactly
    {
        uint8_t * d_W = nullptr;
        float * d_X = nullptr, * d_Xd = nullptr, * d_Xs = nullptr, * d_Y0 = nullptr, * d_Y1 = nullptr;
        int8_t * d_Xq = nullptr;
        const int64_t N_ab = 64;
        std::vector<float> X_ab((size_t) N_ab * (size_t) PK);
        for (float & v : X_ab) v = 1.5f + 0.5f * nd(rng);
        check_cuda(cudaMalloc(&d_W, W_par_enc.size()), "malloc d_W");
        check_cuda(cudaMalloc(&d_X, X_ab.size() * sizeof(float)), "malloc d_X");
        check_cuda(cudaMalloc(&d_Xq, (size_t) N_ab * (size_t) PK), "malloc d_Xq");
        check_cuda(cudaMalloc(&d_Xd, (size_t) N_ab * (size_t) (PK / 256) * sizeof(float)), "malloc d_Xd");
        check_cuda(cudaMalloc(&d_Xs, (size_t) N_ab * (size_t) (PK / 256) * sizeof(float)), "malloc d_Xs");
        check_cuda(cudaMalloc(&d_Y0, (size_t) N_ab * (size_t) PM * sizeof(float)), "malloc d_Y0");
        check_cuda(cudaMalloc(&d_Y1, (size_t) N_ab * (size_t) PM * sizeof(float)), "malloc d_Y1");
        check_cuda(cudaMemcpy(d_W, W_par_enc.data(), W_par_enc.size(), cudaMemcpyHostToDevice), "cpy W");
        check_cuda(cudaMemcpy(d_X, X_ab.data(), X_ab.size() * sizeof(float), cudaMemcpyHostToDevice), "cpy X");
        ggml_cuda_ait5v_prep_q8(d_X, N_ab, PK, d_Xq, d_Xd, d_Xs, nullptr);

        for (int64_t n : { 1LL, 8LL, 64LL }) {
            ggml_cuda_ait5v_mul_mat_raw(d_W, d_Xq, d_Xd, d_Xs, d_Y0, PM, n, PK, PM, 0, nullptr);
            ggml_cuda_ait5v_mul_mat_raw(d_W, d_Xq, d_Xd, d_Xs, d_Y1, PM, n, PK, PM, 1, nullptr);
            std::vector<float> h0((size_t) n * (size_t) PM), h1((size_t) n * (size_t) PM);
            check_cuda(cudaMemcpy(h0.data(), d_Y0, h0.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy Y0");
            check_cuda(cudaMemcpy(h1.data(), d_Y1, h1.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy Y1");
            double max_diff = 0.0;
            for (size_t i = 0; i < h0.size(); ++i) max_diff = std::max(max_diff, (double) std::fabs(h0[i] - h1[i]));
            printf("  u8xs8 vs s8xs8+XOR N=%-3lld   | max_abs_diff=%.6g %s\n",
                   (long long) n, max_diff, (max_diff < 1e-3) ? "PASS" : "FAIL");
            if (max_diff >= 1e-3) return 1;
        }
        cudaFree(d_W); cudaFree(d_X); cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs); cudaFree(d_Y0); cudaFree(d_Y1);
    }

    {
        double id_rel = 0.0;
        if (!run_ggml_mul_mat_id_parity(backend, 128, 512, 4, 2, 4, id_rel)) {
            fprintf(stderr, "FAIL: MUL_MAT_ID parity\n");
            return 1;
        }
        printf("  MUL_MAT_ID (E=4,u=2,T=4,neg)| rel_L2=%.6f %s\n", id_rel, (id_rel < 0.012) ? "PASS" : "FAIL");
        if (id_rel >= 0.012) return 1;
    }

    // -------------------------------------------------------------------------
    // [3b] Bit-exact identity of the IGEMM / grouped / fused-GLU paths vs the original kernels
    // -------------------------------------------------------------------------
    printf("\n[3b] Bit-exact identity vs the original kernels (Muse Glimmer 1.5 30B shapes):\n");
    {
        std::mt19937 xr(9090u);
        bool ok = true;
        const size_t big = (size_t) 48 << 20;
        ok &= check_prep_exact(1, 256, false, xr);
        ok &= check_prep_exact(3, 6656, false, xr);
        ok &= check_prep_exact(17, 4096, true, xr);
        ok &= check_prep_exact(2048, 6656, false, xr);
        ok &= check_prep_exact(2048, 19968, false, xr);
        ok &= check_prep_exact(70000, 256, false, xr);   // > 65535 tokens: chunked launch
        for (int64_t n : { 17LL, 32LL, 64LL, 128LL, 137LL, 256LL, 513LL, 2048LL }) {
            ok &= check_igemm_exact(1040, 2048, n, false, big, xr);
        }
        ok &= check_igemm_exact(1040, 2048, 137, true, big, xr);
        ok &= check_igemm_exact(1040, 2048, 513, true, big, xr);
        ok &= check_igemm_exact(1040, 2048, 513, false, (size_t) 3 * 128 * 2048, xr);   // 3 strips
        ok &= check_igemm_exact(4096, 6656, 2048, false, big, xr);
        ok &= check_igemm_exact(6656, 19968, 256, false, big, xr);

        const std::vector<int64_t> qkv = { 4096, 256, 256 };
        for (int64_t n : { 1LL, 2LL, 3LL, 4LL, 7LL, 8LL, 9LL, 13LL, 16LL }) {
            ok &= check_group_exact(qkv, 6656, n, xr);
        }
        for (int64_t n : { 1LL, 5LL, 8LL, 11LL, 16LL }) {
            ok &= check_group_exact({ 6656 }, 4096, n, xr);
        }
        for (int op : { 0, 1 }) {
            for (int64_t n : { 1LL, 2LL, 4LL, 8LL, 11LL, 16LL }) {
                ok &= check_glu_raw(2048, 6656, n, op, xr);
            }
        }
        for (bool geglu : { false, true }) {
            for (int64_t n : { 1LL, 8LL, 16LL }) {
                ok &= check_glu_graph(backend, 2048, 6656, n, geglu, xr);
            }
        }
        const int64_t qkv3[3] = { 4096, 256, 256 };
        for (int64_t n : { 1LL, 8LL, 16LL, 64LL, 256LL }) {
            ok &= check_qkv_graph(backend, qkv3, 6656, n, xr);
        }
        if (!ok) {
            fprintf(stderr, "FAIL: [3b] bit-exact identity\n");
            return 1;
        }
    }

    // -------------------------------------------------------------------------
    // [4] Real RTX 3090 Kernel Throughput Benchmark
    // -------------------------------------------------------------------------
    printf("\n[4] Kernel Throughput Benchmark (mode=0 u8xs8 vs mode=1 s8xs8+XOR vs AIT5_U vs AIT4_U2_512):\n");
    struct Shape { int64_t M, K; };
    const Shape shapes[] = { { 19968, 6656 }, { 6656, 19968 }, { 4096, 6656 }, { 256, 6656 }, { 6656, 4096 } };
    const int64_t bench_ns[] = { 1, 8, 256, 2048 };

    for (const Shape & sh : shapes) {
        const size_t w5v_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, sh.M, sh.K);
        const size_t w5u_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5_U, sh.M, sh.K);
        const size_t w4u_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4_U2_512, sh.M, sh.K);

        uint8_t * d_W = nullptr;
        int8_t * d_Xq = nullptr;
        float * d_Xd = nullptr, * d_Xs = nullptr, * d_Y = nullptr;
        check_cuda(cudaMalloc(&d_W, w5v_b), "b malloc W");
        check_cuda(cudaMemset(d_W, 0x3C, w5v_b), "b memset W");
        check_cuda(cudaMalloc(&d_Xq, 2048 * (size_t) sh.K), "b malloc Xq");
        check_cuda(cudaMemset(d_Xq, 0x11, 2048 * (size_t) sh.K), "b memset Xq");
        check_cuda(cudaMalloc(&d_Xd, 2048 * (size_t) (sh.K / 256) * sizeof(float)), "b malloc Xd");
        check_cuda(cudaMalloc(&d_Xs, 2048 * (size_t) (sh.K / 256) * sizeof(float)), "b malloc Xs");
        check_cuda(cudaMalloc(&d_Y,  2048 * (size_t) sh.M * sizeof(float)), "b malloc Y");
        void * d_D = nullptr;
        const size_t d_bytes = std::min((size_t) 48 << 20, (size_t) ((sh.M + 127) / 128) * 128 * (size_t) sh.K);
        check_cuda(cudaMalloc(&d_D, d_bytes), "b malloc D");

        for (int64_t n : bench_ns) {
            const int iters = (n >= 2048) ? 10 : (n == 256) ? 30 : 80;
            const double raw0_ms = bench_raw_mode_ms(d_W, d_Xq, d_Xd, d_Xs, d_Y, sh.M, n, sh.K, 0, 10, iters);
            const double raw1_ms = bench_raw_mode_ms(d_W, d_Xq, d_Xd, d_Xs, d_Y, sh.M, n, sh.K, 1, 10, iters);
            const double e2e_5v  = bench_ggml_mul_mat_ms(backend, GGML_TYPE_AIT5V_U2_512, sh.M, sh.K, n, 10, iters);
            const double e2e_5u  = bench_ggml_mul_mat_ms(backend, GGML_TYPE_AIT5_U,       sh.M, sh.K, n, 10, iters);
            const double e2e_4u  = bench_ggml_mul_mat_ms(backend, GGML_TYPE_AIT4_U2_512,  sh.M, sh.K, n, 10, iters);

            const double gb_5v = (double) w5v_b / (e2e_5v * 1e6);
            const double gb_5u = (double) w5u_b / (e2e_5u * 1e6);
            const double gb_4u = (double) w4u_b / (e2e_4u * 1e6);
            const double tf_5v = (2.0 * (double) sh.M * (double) sh.K * (double) n) / (e2e_5v * 1e9);
            const double u8_speedup = 100.0 * (raw1_ms - raw0_ms) / raw1_ms;

            printf("  %5lldx%-5lld N=%-3lld | raw u8=%.3f ms vs s8+XOR=%.3f ms (%+.2f%%) | e2e AIT5V=%.3f ms (%.0f GB/s, %.1f TF/s) | AIT5_U=%.3f ms (%.0f GB/s) | AIT4_512=%.3f ms (%.0f GB/s)\n",
                   (long long) sh.M, (long long) sh.K, (long long) n,
                   raw0_ms, raw1_ms, u8_speedup,
                   e2e_5v, gb_5v, tf_5v,
                   e2e_5u, gb_5u,
                   e2e_4u, gb_4u);

            // new path, kernel only: evict-first single-member launch (N <= 16) or IGEMM (N > 16)
            const uint8_t * Wc = d_W;
            const int64_t M1 = sh.M;
            const double new_ms = time_ms([&] {
                if (n <= 16) {
                    ggml_cuda_ait5v_mm_small(&Wc, &d_Y, &M1, &M1, 1, n, sh.K, d_Xq, d_Xd, d_Xs, nullptr);
                } else {
                    ggml_cuda_ait5v_igemm_raw(d_W, d_D, d_bytes, d_Xq, d_Xd, d_Xs, d_Y, sh.M, sh.M, n, sh.K, nullptr);
                }
            }, 10, iters);
            printf("  %5lldx%-5lld N=%-4lld | %s=%.3f ms (%.0f GB/s, %.1f TF/s) vs original %.3f ms (%+.1f%%)\n",
                   (long long) sh.M, (long long) sh.K, (long long) n, n <= 16 ? "ef-small" : "igemm   ",
                   new_ms, (double) w5v_b / (new_ms * 1e6), (2.0 * (double) sh.M * (double) sh.K * (double) n) / (new_ms * 1e9),
                   raw0_ms, 100.0 * (raw0_ms - new_ms) / raw0_ms);
        }
        cudaFree(d_W); cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs); cudaFree(d_Y); cudaFree(d_D);
    }

    // -------------------------------------------------------------------------
    // [4b] IGEMM vs k_ait5v_prefill_imma break-even sweep (tunes GGML_CUDA_AIT5V_IGEMM_MIN_N, default 512)
    // -------------------------------------------------------------------------
    printf("\n[4b] IGEMM (strip decode + IMMA GEMM) vs prefill_imma, kernel only:\n");
    for (const Shape & sh : { Shape{ 19968, 6656 }, Shape{ 6656, 19968 }, Shape{ 4096, 6656 }, Shape{ 6656, 4096 } }) {
        const int64_t n_max = 2048;
        const size_t w_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, sh.M, sh.K);
        const size_t d_bytes = std::min((size_t) 48 << 20, (size_t) ((sh.M + 127) / 128) * 128 * (size_t) sh.K);
        uint8_t * d_W = nullptr;
        int8_t * d_Xq = nullptr;
        float * d_Xd = nullptr, * d_Xs = nullptr, * d_Y = nullptr;
        void * d_D = nullptr;
        check_cuda(cudaMalloc(&d_W, w_b), "4b W");
        check_cuda(cudaMemset(d_W, 0x3C, w_b), "4b W set");
        check_cuda(cudaMalloc(&d_Xq, n_max * (size_t) sh.K), "4b Xq");
        check_cuda(cudaMemset(d_Xq, 0x11, n_max * (size_t) sh.K), "4b Xq set");
        check_cuda(cudaMalloc(&d_Xd, n_max * (size_t) (sh.K / 256) * sizeof(float)), "4b Xd");
        check_cuda(cudaMalloc(&d_Xs, n_max * (size_t) (sh.K / 256) * sizeof(float)), "4b Xs");
        check_cuda(cudaMemset(d_Xd, 0, n_max * (size_t) (sh.K / 256) * sizeof(float)), "4b Xd set");
        check_cuda(cudaMemset(d_Xs, 0, n_max * (size_t) (sh.K / 256) * sizeof(float)), "4b Xs set");
        check_cuda(cudaMalloc(&d_Y, n_max * (size_t) sh.M * sizeof(float)), "4b Y");
        check_cuda(cudaMalloc(&d_D, d_bytes), "4b D");
        for (int64_t n : { 64LL, 128LL, 256LL, 512LL, 2048LL }) {
            const int iters = n >= 2048 ? 10 : n >= 256 ? 30 : 60;
            const double imma_ms = bench_raw_mode_ms(d_W, d_Xq, d_Xd, d_Xs, d_Y, sh.M, n, sh.K, 0, 5, iters);
            const double ig_ms = time_ms([&] {
                ggml_cuda_ait5v_igemm_raw(d_W, d_D, d_bytes, d_Xq, d_Xd, d_Xs, d_Y, sh.M, sh.M, n, sh.K, nullptr);
            }, 5, iters);
            const double fl = 2.0 * (double) sh.M * (double) sh.K * (double) n;
            printf("  %5lldx%-5lld N=%-4lld | prefill_imma %.3f ms (%.1f TF/s) | igemm %.3f ms (%.1f TF/s) | igemm %+.1f%% %s\n",
                   (long long) sh.M, (long long) sh.K, (long long) n, imma_ms, fl / (imma_ms * 1e9), ig_ms, fl / (ig_ms * 1e9),
                   100.0 * (imma_ms - ig_ms) / imma_ms, ig_ms < imma_ms ? "<- igemm wins" : "");
        }
        cudaFree(d_W); cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs); cudaFree(d_Y); cudaFree(d_D);
    }

    // -------------------------------------------------------------------------
    // [4c] Activation prep (H256 WHT + INT8) vs the reference kernel, N = 2048
    // -------------------------------------------------------------------------
    printf("\n[4c] prep_q8 (N=2048), kernel only:\n");
    for (int64_t K : { 4096LL, 6656LL, 19968LL }) {
        const int64_t N = 2048, nd = N * (K / 256);
        float * d_X = nullptr, * d_Xd = nullptr, * d_Xs = nullptr;
        int8_t * d_Xq = nullptr;
        check_cuda(cudaMalloc(&d_X, (size_t) (N * K) * sizeof(float)), "4c X");
        check_cuda(cudaMemset(d_X, 0, (size_t) (N * K) * sizeof(float)), "4c X set");
        check_cuda(cudaMalloc(&d_Xq, (size_t) (N * K)), "4c Xq");
        check_cuda(cudaMalloc(&d_Xd, (size_t) nd * sizeof(float)), "4c Xd");
        check_cuda(cudaMalloc(&d_Xs, (size_t) nd * sizeof(float)), "4c Xs");
        const double ref_ms = time_ms([&] { prep_q8_ref(d_X, N, K, d_Xq, d_Xd, d_Xs); }, 5, 50);
        const double new_ms = time_ms([&] { ggml_cuda_ait5v_prep_q8(d_X, N, K, d_Xq, d_Xd, d_Xs, nullptr); }, 5, 50);
        const double bytes = (double) (N * K) * 5.0 + (double) nd * 8.0;
        printf("  K=%-5lld | reference %.3f ms (%.0f GB/s) | new %.3f ms (%.0f GB/s) %+.1f%%\n",
               (long long) K, ref_ms, bytes / (ref_ms * 1e6), new_ms, bytes / (new_ms * 1e6), 100.0 * (ref_ms - new_ms) / ref_ms);
        cudaFree(d_X); cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs);
    }

    // -------------------------------------------------------------------------
    // [5] Fused gate/up/GLU and grouped q/k/v vs separate launches (kernel only, shared prep)
    // -------------------------------------------------------------------------
    printf("\n[5] Fused dense GLU (19968x6656 gate+up) and grouped q/k/v (4096/256/256 x 6656):\n");
    {
        const int64_t K = 6656, MF = 19968;
        const size_t wf_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, MF, K);
        uint8_t * d_Wg = nullptr, * d_Wu = nullptr, * d_Wq = nullptr, * d_Wk = nullptr, * d_Wv = nullptr;
        int8_t * d_Xq = nullptr;
        float * d_Xd = nullptr, * d_Xs = nullptr, * d_Y0 = nullptr, * d_Y1 = nullptr, * d_Y2 = nullptr;
        const int64_t Mq[3] = { 4096, 256, 256 };
        check_cuda(cudaMalloc(&d_Wg, wf_b), "g5 Wg");
        check_cuda(cudaMalloc(&d_Wu, wf_b), "g5 Wu");
        check_cuda(cudaMemset(d_Wg, 0x3C, wf_b), "g5 Wg set");
        check_cuda(cudaMemset(d_Wu, 0x3C, wf_b), "g5 Wu set");
        uint8_t ** wq[3] = { &d_Wq, &d_Wk, &d_Wv };
        size_t wq_b[3];
        for (int i = 0; i < 3; ++i) {
            wq_b[i] = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, Mq[i], K);
            check_cuda(cudaMalloc(wq[i], wq_b[i]), "g5 Wqkv");
            check_cuda(cudaMemset(*wq[i], 0x3C, wq_b[i]), "g5 Wqkv set");
        }
        check_cuda(cudaMalloc(&d_Xq, 16 * (size_t) K), "g5 Xq");
        check_cuda(cudaMemset(d_Xq, 0x11, 16 * (size_t) K), "g5 Xq set");
        check_cuda(cudaMalloc(&d_Xd, 16 * (size_t) (K / 256) * sizeof(float)), "g5 Xd");
        check_cuda(cudaMalloc(&d_Xs, 16 * (size_t) (K / 256) * sizeof(float)), "g5 Xs");
        check_cuda(cudaMemset(d_Xd, 0, 16 * (size_t) (K / 256) * sizeof(float)), "g5 Xd set");
        check_cuda(cudaMemset(d_Xs, 0, 16 * (size_t) (K / 256) * sizeof(float)), "g5 Xs set");
        check_cuda(cudaMalloc(&d_Y0, 16 * (size_t) MF * sizeof(float)), "g5 Y0");
        check_cuda(cudaMalloc(&d_Y1, 16 * (size_t) MF * sizeof(float)), "g5 Y1");
        check_cuda(cudaMalloc(&d_Y2, 16 * (size_t) MF * sizeof(float)), "g5 Y2");
        for (int64_t n : { 1LL, 2LL, 4LL, 8LL, 16LL }) {
            const int iters = 80;
            const double sep = time_ms([&] {
                ggml_cuda_ait5v_mul_mat_raw(d_Wg, d_Xq, d_Xd, d_Xs, d_Y0, MF, n, K, MF, 0, nullptr);
                ggml_cuda_ait5v_mul_mat_raw(d_Wu, d_Xq, d_Xd, d_Xs, d_Y1, MF, n, K, MF, 0, nullptr);
            }, 10, iters);
            const double fus = time_ms([&] {
                ggml_cuda_ait5v_glu_small(d_Wg, d_Wu, d_Y2, MF, MF, n, K, d_Xq, d_Xd, d_Xs, 0, 1.702f, 7.0f, nullptr);
            }, 10, iters);
            const double gb = 2.0 * (double) wf_b / (fus * 1e6);
            printf("  GLU   N=%-2lld | separate gate+up %.3f ms | fused %.3f ms (%.0f GB/s) %+.1f%%\n",
                   (long long) n, sep, fus, gb, 100.0 * (sep - fus) / sep);

            const uint8_t * Wl[3] = { d_Wq, d_Wk, d_Wv };
            float * Yl[3] = { d_Y0, d_Y1, d_Y2 };
            const double qsep = time_ms([&] {
                for (int i = 0; i < 3; ++i) {
                    ggml_cuda_ait5v_mul_mat_raw(Wl[i], d_Xq, d_Xd, d_Xs, Yl[i], Mq[i], n, K, Mq[i], 0, nullptr);
                }
            }, 10, iters);
            const double qgrp = time_ms([&] {
                ggml_cuda_ait5v_mm_small(Wl, Yl, Mq, Mq, 3, n, K, d_Xq, d_Xd, d_Xs, nullptr);
            }, 10, iters);
            const double qgb = (double) (wq_b[0] + wq_b[1] + wq_b[2]) / (qgrp * 1e6);
            printf("  QKV   N=%-2lld | separate q,k,v   %.3f ms | grouped %.3f ms (%.0f GB/s) %+.1f%%\n",
                   (long long) n, qsep, qgrp, qgb, 100.0 * (qsep - qgrp) / qsep);
        }
        cudaFree(d_Wg); cudaFree(d_Wu); cudaFree(d_Wq); cudaFree(d_Wk); cudaFree(d_Wv);
        cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs); cudaFree(d_Y0); cudaFree(d_Y1); cudaFree(d_Y2);
    }

    ggml_backend_free(backend);
    printf("\nALL bench-ait5v CHECKS PASSED!\n");
    return 0;
}
