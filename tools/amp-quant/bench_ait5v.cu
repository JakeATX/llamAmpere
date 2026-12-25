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
    if (std::fseek(fp, (long) data_off, SEEK_SET) != 0) { std::fclose(fp); return; }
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
    // [4] Real RTX 3090 Kernel Throughput Benchmark
    // -------------------------------------------------------------------------
    printf("\n[4] Kernel Throughput Benchmark (mode=0 u8xs8 vs mode=1 s8xs8+XOR vs AIT5_U vs AIT4_U2_512):\n");
    struct Shape { int64_t M, K; };
    const Shape shapes[] = { { 4096, 4096 }, { 12288, 4096 }, { 4096, 14336 } };
    const int64_t bench_ns[] = { 1, 8, 256 };

    for (const Shape & sh : shapes) {
        const size_t w5v_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, sh.M, sh.K);
        const size_t w5u_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5_U, sh.M, sh.K);
        const size_t w4u_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4_U2_512, sh.M, sh.K);

        uint8_t * d_W = nullptr;
        int8_t * d_Xq = nullptr;
        float * d_Xd = nullptr, * d_Xs = nullptr, * d_Y = nullptr;
        check_cuda(cudaMalloc(&d_W, w5v_b), "b malloc W");
        check_cuda(cudaMemset(d_W, 0x3C, w5v_b), "b memset W");
        check_cuda(cudaMalloc(&d_Xq, 256 * (size_t) sh.K), "b malloc Xq");
        check_cuda(cudaMemset(d_Xq, 0x11, 256 * (size_t) sh.K), "b memset Xq");
        check_cuda(cudaMalloc(&d_Xd, 256 * (size_t) (sh.K / 256) * sizeof(float)), "b malloc Xd");
        check_cuda(cudaMalloc(&d_Xs, 256 * (size_t) (sh.K / 256) * sizeof(float)), "b malloc Xs");
        check_cuda(cudaMalloc(&d_Y,  256 * (size_t) sh.M * sizeof(float)), "b malloc Y");

        for (int64_t n : bench_ns) {
            const int iters = (n == 256) ? 30 : 80;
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
        }
        cudaFree(d_W); cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs); cudaFree(d_Y);
    }

    ggml_backend_free(backend);
    printf("\nALL bench-ait5v CHECKS PASSED!\n");
    return 0;
}
