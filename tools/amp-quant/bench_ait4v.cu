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
extern void ggml_cuda_ait4v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream);

// Direct predecoded 128x128 IGEMM entry point exported from ggml/src/ggml-cuda/aitv-igemm.cu
extern bool ggml_cuda_aitv_igemm_raw(
        ggml_type w_type,
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        void * scratch, size_t scratch_bytes, cudaStream_t stream);

typedef void (*raw_mul_mat_fn)(
        const uint8_t *, const int8_t *, const float *, const float *,
        float *, int64_t, int64_t, int64_t, int64_t, int, cudaStream_t);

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

static int encode_aitv_cuda(ggml_type type, const float * W, int64_t M, int64_t K,
                            const ai4_v3_hess_plan * plan, const ai4_v3_encode_opts & opts,
                            uint8_t * dst, size_t nb, float * ms, int keep, int starts) {
    if (type == GGML_TYPE_AIT4V_U2_512) {
        return ait4v_cuda_encode_tensor_ex(W, M, K, plan, nullptr, opts, dst, nb, ms, keep, starts);
    }
    return ait5v_cuda_encode_tensor_ex(W, M, K, plan, nullptr, opts, dst, nb, ms, keep, starts);
}

static void dequant_all(ggml_type type, const uint8_t * enc, int64_t M, int64_t K, float * out) {
    for (int64_t g = 0; g < M / 16; ++g) {
        if (!ggml_ai4_dequantize_slab(type, enc, K, g, out + (size_t) g * 16u * (size_t) K)) {
            fprintf(stderr, "FAIL: dequant slab %lld for %s\n", (long long) g, ggml_type_name(type));
            std::exit(2);
        }
    }
}

static double print_codec_stats(
        const char * label,
        ggml_type type,
        const float * W_ref,
        const uint8_t * enc,
        size_t enc_nbytes,
        int64_t M, int64_t K,
        double payload_bpw, double actual_bpw,
        float enc_ms) {
    std::vector<float> W_deq((size_t) M * (size_t) K, 0.0f);
    dequant_all(type, enc, M, K, W_deq.data());

    double mse_num = 0.0, ref_pow = 0.0, dot = 0.0, deq_pow = 0.0;
    for (size_t i = 0; i < W_deq.size(); ++i) {
        const double a = W_ref[i];
        const double b = W_deq[i];
        mse_num += (a - b) * (a - b);
        ref_pow += a * a;
        deq_pow += b * b;
        dot     += a * b;
    }
    const double rel_mse = mse_num / std::max(ref_pow, 1e-30);
    const double abs_mse = mse_num / (double) W_deq.size();
    const double cos_sim = dot / std::sqrt(std::max(ref_pow * deq_pow, 1e-30));
    const double pay_eff = 100.0 * shannon_floor_mse(payload_bpw) / std::max(rel_mse, 1e-30);
    const double act_eff = 100.0 * shannon_floor_mse(actual_bpw)  / std::max(rel_mse, 1e-30);
    const double sqnr_db = -10.0 * std::log10(std::max(rel_mse, 1e-30));
    const double mws = (enc_ms > 0.0f) ? ((double) M * (double) K / ((double) enc_ms * 1e3)) : 0.0;

    printf("  %-26s | rel_MSE=%.7f (%.2f dB) abs_MSE=%.7f | pay_eff(%.2f)=%.2f%% act_eff(%.5f)=%.2f%% | cos=%.6f | enc=%.1f ms (%.2f Mwt/s) | bytes=%zu\n",
           label, rel_mse, sqnr_db, abs_mse, payload_bpw, pay_eff, actual_bpw, act_eff, cos_sim, enc_ms, mws, enc_nbytes);
    return rel_mse;
}

// Rotated-domain residual split by lane (c & 3) and ring phase ((c >> 2) & 3); returns false when either
// max deviation from the mean exceeds tol_pct.
static bool check_rot_symmetry(
        const char * label, ggml_type type, const float * W_ref, const uint8_t * enc,
        int64_t M, int64_t K, double tol_pct) {
    std::vector<float> W_deq((size_t) M * (size_t) K, 0.0f);
    dequant_all(type, enc, M, K, W_deq.data());
    std::vector<float> R_ref((size_t) M * (size_t) K);
    std::vector<float> R_deq((size_t) M * (size_t) K);
    ai4_v3_rotate_matrix_cpu(W_ref, R_ref.data(), M, K, 256, nullptr);
    ai4_v3_rotate_matrix_cpu(W_deq.data(), R_deq.data(), M, K, 256, nullptr);

    double lane_err[4] = {}, phase_err[4] = {}, ref_pow = 0.0;
    int64_t lane_cnt[4] = {}, phase_cnt[4] = {};
    for (int64_t r = 0; r < M; ++r) {
        for (int64_t c = 0; c < K; ++c) {
            const size_t idx = (size_t) r * (size_t) K + (size_t) c;
            const double d = (double) R_ref[idx] - (double) R_deq[idx];
            ref_pow += (double) R_ref[idx] * (double) R_ref[idx];
            lane_err[c & 3]         += d * d;
            lane_cnt[c & 3]         += 1;
            phase_err[(c >> 2) & 3] += d * d;
            phase_cnt[(c >> 2) & 3] += 1;
        }
    }
    const double var_r = ref_pow / (double) ((size_t) M * (size_t) K);
    double lane[4], phase[4], lane_mean = 0.0, phase_mean = 0.0;
    for (int i = 0; i < 4; ++i) {
        lane[i]  = lane_err[i]  / ((double) lane_cnt[i]  * var_r);
        phase[i] = phase_err[i] / ((double) phase_cnt[i] * var_r);
        lane_mean  += 0.25 * lane[i];
        phase_mean += 0.25 * phase[i];
    }
    double lane_dev = 0.0, phase_dev = 0.0;
    for (int i = 0; i < 4; ++i) {
        lane_dev  = std::max(lane_dev,  100.0 * std::fabs(lane[i]  - lane_mean)  / std::max(lane_mean,  1e-30));
        phase_dev = std::max(phase_dev, 100.0 * std::fabs(phase[i] - phase_mean) / std::max(phase_mean, 1e-30));
    }
    const bool ok = std::isfinite(lane_dev) && std::isfinite(phase_dev) && lane_dev <= tol_pct && phase_dev <= tol_pct;
    printf("    %-24s rot_lane_rel_MSE = [%.6f, %.6f, %.6f, %.6f] max_dev=%.2f%% | rot_phase_rel_MSE = [%.6f, %.6f, %.6f, %.6f] max_dev=%.2f%% (limit %.1f%%) %s\n",
           label, lane[0], lane[1], lane[2], lane[3], lane_dev,
           phase[0], phase[1], phase[2], phase[3], phase_dev, tol_pct, ok ? "PASS" : "FAIL");
    return ok;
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
        if (!(d <= max_abs)) max_abs = d;
        err2 += d * d;
        ref2 += (double) Y_ref[i] * (double) Y_ref[i];
    }
    max_abs_out = max_abs;
    rel_l2_out  = std::sqrt(err2 / std::max(ref2, 1e-30));
    return std::isfinite(rel_l2_out);
}

static bool run_ggml_mul_mat_id_parity(
        ggml_backend_t backend,
        ggml_type wtype,
        int64_t M, int64_t K, int64_t E, int64_t n_used, int64_t N_tok,
        double & rel_l2_out) {
    std::mt19937 rng(4242u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const size_t slice_b = ai4_v3_tensor_nbytes(wtype, M, K);
    std::vector<uint8_t> W_enc((size_t) E * slice_b);
    std::vector<float>   W_deq((size_t) E * (size_t) M * (size_t) K);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;

    for (int64_t e = 0; e < E; ++e) {
        std::vector<float> We((size_t) M * (size_t) K);
        for (float & v : We) v = nd(rng) * (0.5f + 0.25f * (float) e);
        if (encode_aitv_cuda(wtype, We.data(), M, K, nullptr, opts,
                             W_enc.data() + (size_t) e * slice_b, slice_b, nullptr, 512, 1) != 0) {
            return false;
        }
        dequant_all(wtype, W_enc.data() + (size_t) e * slice_b, M, K, W_deq.data() + (size_t) e * (size_t) M * (size_t) K);
    }

    std::vector<float> X((size_t) N_tok * (size_t) K);
    for (float & v : X) v = nd(rng);

    // one routed slot is -1 to exercise the skipped-expert guard
    std::vector<int32_t> ids((size_t) N_tok * (size_t) n_used);
    for (int64_t t = 0; t < N_tok; ++t) {
        for (int64_t u = 0; u < n_used; ++u) {
            ids[(size_t) t * (size_t) n_used + (size_t) u] = (t == 1 && u == 1) ? -1 : (int32_t) ((t + u) % E);
        }
    }

    struct ggml_init_params ip = { 32 * 1024 * 1024, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);
    ggml_tensor * tW  = ggml_new_tensor_3d(ctx, wtype, K, M, E);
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
            if (eid < 0) continue;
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
        raw_mul_mat_fn fn,
        const uint8_t * d_W, const int8_t * d_Xq, const float * d_Xd, const float * d_Xs, float * d_Y,
        int64_t M, int64_t N, int64_t K, int mode, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        fn(d_W, d_Xq, d_Xd, d_Xs, d_Y, M, N, K, M, mode, nullptr);
    }
    check_cuda(cudaDeviceSynchronize(), "raw warmup");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        fn(d_W, d_Xq, d_Xd, d_Xs, d_Y, M, N, K, M, mode, nullptr);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms / (double) iters;
}

static double bench_igemm_raw_ms(
        ggml_type type,
        const uint8_t * d_W, const int8_t * d_Xq, const float * d_Xd, const float * d_Xs, float * d_Y,
        int64_t M, int64_t N, int64_t K, void * d_scr, size_t scr_b, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) {
        if (!ggml_cuda_aitv_igemm_raw(type, d_W, d_Xq, d_Xd, d_Xs, d_Y, M, N, K, M, d_scr, scr_b, nullptr)) {
            fprintf(stderr, "FAIL: ggml_cuda_aitv_igemm_raw rejected %lldx%lld N=%lld\n", (long long) M, (long long) K, (long long) N);
            std::exit(1);
        }
    }
    check_cuda(cudaDeviceSynchronize(), "igemm warmup");
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) {
        ggml_cuda_aitv_igemm_raw(type, d_W, d_Xq, d_Xd, d_Xs, d_Y, M, N, K, M, d_scr, scr_b, nullptr);
    }
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (double) ms / (double) iters;
}

static bool tensor_ok_for_slice(const struct ggml_tensor * t) {
    return (t->type == GGML_TYPE_BF16 || t->type == GGML_TYPE_F16 || t->type == GGML_TYPE_F32) &&
           t->ne[0] >= 1024 && (t->ne[0] % 512) == 0 && t->ne[1] >= 256 && t->ne[2] == 1 && t->ne[3] == 1;
}

static void run_glimmer_real_weights(const char * gguf_path) {
    struct ggml_context * meta_ctx = nullptr;
    struct gguf_init_params gp = { /*no_alloc=*/true, &meta_ctx };
    struct gguf_context * gf = gguf_init_from_file(gguf_path, gp);
    if (!gf || !meta_ctx) {
        printf("\n[2] Real Glimmer BF16 weights: skipped (file not readable: %s)\n", gguf_path);
        if (gf) gguf_free(gf);
        return;
    }

    struct ggml_tensor * chosen = ggml_get_tensor(meta_ctx, "blk.0.ffn_down.weight");
    if (chosen && !tensor_ok_for_slice(chosen)) chosen = nullptr;
    if (!chosen) {
        const char * prefixes[] = { "blk.0.", "blk.10.", "blk.20." };
        const char * kinds[]    = { "ffn_down", "ffn_gate", "attn_q" };
        for (const char * pre : prefixes) {
            for (struct ggml_tensor * t = ggml_get_first_tensor(meta_ctx); t && !chosen; t = ggml_get_next_tensor(meta_ctx, t)) {
                if (!tensor_ok_for_slice(t) || std::strncmp(t->name, pre, std::strlen(pre)) != 0) continue;
                for (const char * k : kinds) {
                    if (std::strstr(t->name, k)) { chosen = t; break; }
                }
            }
            if (chosen) break;
        }
    }
    if (!chosen) {
        printf("\n[2] Real Glimmer BF16 weights: no matching 2D tensor with K %% 512 == 0 in %s\n", gguf_path);
        gguf_free(gf);
        ggml_free(meta_ctx);
        return;
    }

    const std::string picked_name = chosen->name;
    const int64_t pK = chosen->ne[0];
    const int64_t pM = std::min<int64_t>(256, (chosen->ne[1] / 16) * 16);
    const int64_t tid = gguf_find_tensor(gf, picked_name.c_str());
    const size_t data_off = gguf_get_data_offset(gf) + gguf_get_tensor_offset(gf, tid);
    const ggml_type src_type = chosen->type;
    gguf_free(gf);
    ggml_free(meta_ctx);

    FILE * fp = std::fopen(gguf_path, "rb");
    if (!fp) return;
#ifdef _WIN32
    if (_fseeki64(fp, (long long) data_off, SEEK_SET) != 0) { std::fclose(fp); return; }
#else
    if (fseeko(fp, (off_t) data_off, SEEK_SET) != 0) { std::fclose(fp); return; }
#endif
    std::vector<float> W((size_t) pM * (size_t) pK);
    if (src_type == GGML_TYPE_BF16 || src_type == GGML_TYPE_F16) {
        std::vector<uint16_t> raw((size_t) pM * (size_t) pK);
        if (std::fread(raw.data(), 2, raw.size(), fp) != raw.size()) { std::fclose(fp); return; }
        for (size_t i = 0; i < raw.size(); ++i) {
            W[i] = (src_type == GGML_TYPE_BF16) ? bf16_to_f32(raw[i]) : ggml_fp16_to_fp32(raw[i]);
        }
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
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4V_U2_512, pM, pK);
        std::vector<uint8_t> enc(nb);
        if (ait4v_cuda_encode_tensor_ex(W.data(), pM, pK, nullptr, nullptr, opts, enc.data(), nb, &ms, 1024, 1) == 0) {
            print_codec_stats("AIT4V_U2_512 (s1, k1024)", GGML_TYPE_AIT4V_U2_512, W.data(), enc.data(), nb, pM, pK, 4.0, 4.03125, ms);
        } else {
            printf("  AIT4V_U2_512 encode FAILED\n");
        }
    }
    {
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4V_U2_512, pM, pK);
        std::vector<uint8_t> enc(nb);
        if (ait4v_cuda_encode_tensor_ex(W.data(), pM, pK, nullptr, nullptr, opts, enc.data(), nb, &ms, 384, 1) == 0) {
            print_codec_stats("AIT4V_U2_512 (s1, k384)", GGML_TYPE_AIT4V_U2_512, W.data(), enc.data(), nb, pM, pK, 4.0, 4.03125, ms);
        } else {
            printf("  AIT4V_U2_512 (k384) encode FAILED\n");
        }
    }
    {
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4_U2_512, pM, pK);
        std::vector<uint8_t> enc(nb);
        if (ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIT4_U2_512, W.data(), pM, pK, nullptr, nullptr, opts, enc.data(), nb, &ms) == 0) {
            print_codec_stats("AIT4_U2_512 (/512)", GGML_TYPE_AIT4_U2_512, W.data(), enc.data(), nb, pM, pK, 4.0, 4.03125, ms);
        } else {
            printf("  AIT4_U2_512 encode FAILED\n");
        }
    }
    {
        const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, pM, pK);
        std::vector<uint8_t> enc(nb);
        if (ait5v_cuda_encode_tensor_ex(W.data(), pM, pK, nullptr, nullptr, opts, enc.data(), nb, &ms, 1024, 1) == 0) {
            print_codec_stats("AIT5V_U2_512 (s1, k1024)", GGML_TYPE_AIT5V_U2_512, W.data(), enc.data(), nb, pM, pK, 5.0, 5.03125, ms);
        } else {
            printf("  AIT5V_U2_512 encode FAILED\n");
        }
    }
}

// GPU full-H inter-512 LDLQ on a strongly correlated Hessian: H-weighted error must drop by > 30%
static bool run_gpu_ldlq_check(std::mt19937 & rng) {
    const int64_t LM = 64, LK = 1024, R = 64;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> WL((size_t) LM * (size_t) LK);
    for (float & v : WL) v = nd(rng);
    std::vector<double> B((size_t) R * (size_t) LK);
    for (double & v : B) v = (double) nd(rng);
    std::vector<double> H((size_t) LK * (size_t) LK, 0.0);
    for (int64_t k = 0; k < R; ++k) {
        const double * bk = B.data() + (size_t) k * (size_t) LK;
        for (int64_t i = 0; i < LK; ++i) {
            double * hi = H.data() + (size_t) i * (size_t) LK;
            for (int64_t j = 0; j < LK; ++j) hi[j] += bk[i] * bk[j];
        }
    }
    for (int64_t i = 0; i < LK; ++i) H[(size_t) i * (size_t) LK + (size_t) i] += 0.05;

    ai4_v3_hess_plan hplan;
    if (!ai4_v3_build_hess_plan_fp64(H.data(), LK, 256, GGML_TYPE_AIT4V_U2_512, 0.05, nullptr, hplan)) {
        fprintf(stderr, "FAIL: ai4_v3_build_hess_plan_fp64 for AIT4V\n");
        return false;
    }

    const size_t nb = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4V_U2_512, LM, LK);
    std::vector<uint8_t> enc_u(nb, 0u), enc_h(nb, 0u);
    ai4_v3_encode_opts o_u, o_h;
    o_u.use_ldlq = false; o_u.refine_passes = 1;
    o_h.use_ldlq = true;  o_h.refine_passes = 1;
    if (ait4v_cuda_encode_tensor_ex(WL.data(), LM, LK, nullptr, nullptr, o_u, enc_u.data(), nb, nullptr, 512, 1) != 0 ||
        ait4v_cuda_encode_tensor_ex(WL.data(), LM, LK, &hplan,  nullptr, o_h, enc_h.data(), nb, nullptr, 512, 1) != 0) {
        fprintf(stderr, "FAIL: ait4v_cuda_encode_tensor_ex (LDLQ check)\n");
        return false;
    }
    if (!ggml_validate_row_data(GGML_TYPE_AIT4V_U2_512, enc_h.data(), nb)) {
        fprintf(stderr, "FAIL: ggml_validate_row_data on full-H AIT4V encode\n");
        return false;
    }

    std::vector<float> dq_u((size_t) LM * (size_t) LK), dq_h((size_t) LM * (size_t) LK);
    dequant_all(GGML_TYPE_AIT4V_U2_512, enc_u.data(), LM, LK, dq_u.data());
    dequant_all(GGML_TYPE_AIT4V_U2_512, enc_h.data(), LM, LK, dq_h.data());

    auto quad_err = [&](const std::vector<float> & dq) {
        double tot = 0.0;
        std::vector<double> e((size_t) LK);
        for (int64_t r = 0; r < LM; ++r) {
            for (int64_t c = 0; c < LK; ++c) {
                e[(size_t) c] = (double) WL[(size_t) r * (size_t) LK + (size_t) c] - (double) dq[(size_t) r * (size_t) LK + (size_t) c];
            }
            for (int64_t i = 0; i < LK; ++i) {
                double he = 0.0;
                const double * hi = H.data() + (size_t) i * (size_t) LK;
                for (int64_t j = 0; j < LK; ++j) he += hi[j] * e[(size_t) j];
                tot += e[(size_t) i] * he;
            }
        }
        return tot;
    };
    const double qe_u = quad_err(dq_u);
    const double qe_h = quad_err(dq_h);
    const double red  = 100.0 * (1.0 - qe_h / std::max(1e-30, qe_u));
    const bool ok = std::isfinite(qe_h) && qe_h < qe_u * 0.70;
    printf("  GPU full-H LDLQ (64x1024)  | quad_err unwt=%.6g -> fullH=%.6g (%.1f%% reduction) %s\n",
           qe_u, qe_h, red, ok ? "PASS" : "FAIL");
    return ok;
}

int main(int argc, char ** argv) {
    const char * glimmer_path = (argc > 1) ? argv[1] : "/mnt/data/glim10v3/Muse-Glimmer-1.5-30B-BF16.gguf";

    // Force the AITV IGEMM on for N >= 512 (still SM 8.0+ only) unless the caller chose a mode
#ifdef _WIN32
    if (!std::getenv("GGML_CUDA_AITV_IGEMM")) { _putenv_s("GGML_CUDA_AITV_IGEMM", "1"); }
#else
    setenv("GGML_CUDA_AITV_IGEMM", "1", 0);
#endif

    cudaDeviceProp prop;
    check_cuda(cudaGetDeviceProperties(&prop, 0), "cudaGetDeviceProperties");
    printf("=== bench-ait4v on %s (SM %d.%d), GGML_CUDA_AITV_IGEMM=%s ===\n", prop.name, prop.major, prop.minor,
           std::getenv("GGML_CUDA_AITV_IGEMM"));

    // [1] N(0,1) Gaussian, 256 x 512
    const int64_t GM = 256, GK = 512;
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W_gauss((size_t) GM * (size_t) GK);
    for (float & v : W_gauss) v = nd(rng);

    printf("\n[1] 131,072 N(0,1) Gaussian Benchmark (%lldx%lld):\n", (long long) GM, (long long) GK);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;
    float ms = 0.0f;

    // Lane / phase symmetry: 4 x 32,768 samples per bin, so sample noise alone is ~1-2%; hard limit 3.5%
    const double sym_tol_pct = 3.5;
    bool sym_ok = true;
    struct EncCfg { int starts, keep; };
    for (const EncCfg cfg : { EncCfg{ 1, 1024 }, EncCfg{ 1, 384 }, EncCfg{ 2, 1024 } }) {
        std::vector<uint8_t> enc(ai4_v3_tensor_nbytes(GGML_TYPE_AIT4V_U2_512, GM, GK));
        if (ait4v_cuda_encode_tensor_ex(W_gauss.data(), GM, GK, nullptr, nullptr, opts, enc.data(), enc.size(), &ms, cfg.keep, cfg.starts) != 0) {
            fprintf(stderr, "FAIL: ait4v_cuda_encode_tensor_ex s%d k%d\n", cfg.starts, cfg.keep);
            return 1;
        }
        if (!ggml_validate_row_data(GGML_TYPE_AIT4V_U2_512, enc.data(), enc.size())) {
            fprintf(stderr, "FAIL: ggml_validate_row_data AIT4V s%d k%d\n", cfg.starts, cfg.keep);
            return 1;
        }
        char label[64];
        snprintf(label, sizeof(label), "AIT4V_U2_512 (s%d, k%d)", cfg.starts, cfg.keep);
        print_codec_stats(label, GGML_TYPE_AIT4V_U2_512, W_gauss.data(), enc.data(), enc.size(), GM, GK, 4.0, 4.03125, ms);
        if (!check_rot_symmetry(label, GGML_TYPE_AIT4V_U2_512, W_gauss.data(), enc.data(), GM, GK, sym_tol_pct)) {
            sym_ok = false;
        }
    }
    if (!sym_ok) {
        fprintf(stderr, "FAIL: AIT4V_U2_512 rotated lane/phase MSE spread exceeds %.1f%%\n", sym_tol_pct);
        return 1;
    }

    std::vector<uint8_t> enc_4u(ai4_v3_tensor_nbytes(GGML_TYPE_AIT4_U2_512, GM, GK));
    if (ai4_v3_cuda_encode_tensor_ex(GGML_TYPE_AIT4_U2_512, W_gauss.data(), GM, GK, nullptr, nullptr, opts, enc_4u.data(), enc_4u.size(), &ms) != 0) {
        fprintf(stderr, "FAIL: AIT4_U2_512 cuda encode\n");
        return 1;
    }
    print_codec_stats("AIT4_U2_512 (/512)", GGML_TYPE_AIT4_U2_512, W_gauss.data(), enc_4u.data(), enc_4u.size(), GM, GK, 4.0, 4.03125, ms);

    std::vector<uint8_t> enc_5v(ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, GM, GK));
    if (ait5v_cuda_encode_tensor_ex(W_gauss.data(), GM, GK, nullptr, nullptr, opts, enc_5v.data(), enc_5v.size(), &ms, 1024, 1) != 0) {
        fprintf(stderr, "FAIL: ait5v_cuda_encode_tensor_ex s1\n");
        return 1;
    }
    print_codec_stats("AIT5V_U2_512 (s1, k1024)", GGML_TYPE_AIT5V_U2_512, W_gauss.data(), enc_5v.data(), enc_5v.size(), GM, GK, 5.0, 5.03125, ms);

    // [2] Real Glimmer 1.5 BF16 weights
    run_glimmer_real_weights(glimmer_path);

    // [3] FP32 reference parity, adversarial centre cancellation, u8 vs s8, MUL_MAT_ID, GPU LDLQ
    printf("\n[3] CUDA Kernel Parity & Adversarial Centre-Cancellation (256x1024):\n");
    const int64_t PM = 256, PK = 1024;
    std::vector<float> W_par((size_t) PM * (size_t) PK);
    for (float & v : W_par) v = nd(rng);
    std::vector<uint8_t> W_par_enc(ai4_v3_tensor_nbytes(GGML_TYPE_AIT4V_U2_512, PM, PK));
    if (ait4v_cuda_encode_tensor_ex(W_par.data(), PM, PK, nullptr, nullptr, opts, W_par_enc.data(), W_par_enc.size(), nullptr, 512, 1) != 0) {
        fprintf(stderr, "FAIL: ait4v_cuda_encode_tensor_ex (parity)\n");
        return 1;
    }
    std::vector<float> W_par_deq((size_t) PM * (size_t) PK);
    dequant_all(GGML_TYPE_AIT4V_U2_512, W_par_enc.data(), PM, PK, W_par_deq.data());

    ggml_backend_t backend = ggml_backend_cuda_init(0);
    if (!backend) {
        fprintf(stderr, "FAIL: ggml_backend_cuda_init(0)\n");
        return 1;
    }

    const int64_t ns[] = { 1, 2, 4, 8, 16, 32, 64, 256, 512 };
    for (int64_t n : ns) {
        double max_abs = 0.0, rel_l2 = 0.0;
        if (!run_ggml_mul_mat_parity(backend, GGML_TYPE_AIT4V_U2_512, W_par_enc.data(), W_par_enc.size(), W_par_deq.data(), PM, PK, n, false, max_abs, rel_l2)) {
            fprintf(stderr, "FAIL: parity N=%lld\n", (long long) n);
            return 1;
        }
        printf("  MUL_MAT N=%-3lld (normal)      | rel_L2=%.6f max_abs=%.5f %s\n",
               (long long) n, rel_l2, max_abs, (rel_l2 < 0.012) ? "PASS" : "FAIL");
        if (!(rel_l2 < 0.012)) return 1;
    }
    for (int64_t n : { 1LL, 8LL, 64LL, 512LL }) {
        double max_abs = 0.0, rel_l2 = 0.0;
        if (!run_ggml_mul_mat_parity(backend, GGML_TYPE_AIT4V_U2_512, W_par_enc.data(), W_par_enc.size(), W_par_deq.data(), PM, PK, n, true, max_abs, rel_l2)) {
            fprintf(stderr, "FAIL: adversarial parity N=%lld\n", (long long) n);
            return 1;
        }
        printf("  MUL_MAT N=%-3lld (adversarial) | rel_L2=%.6f max_abs=%.5f %s\n",
               (long long) n, rel_l2, max_abs, (rel_l2 < 0.015) ? "PASS" : "FAIL");
        if (!(rel_l2 < 0.015)) return 1;
    }

    // mode 0 (u8 x s8) and mode 1 (s8 x s8 with ^0x80808080) must agree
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

        bool ab_ok = true;
        for (int64_t n : { 1LL, 8LL, 64LL }) {
            ggml_cuda_ait4v_mul_mat_raw(d_W, d_Xq, d_Xd, d_Xs, d_Y0, PM, n, PK, PM, 0, nullptr);
            ggml_cuda_ait4v_mul_mat_raw(d_W, d_Xq, d_Xd, d_Xs, d_Y1, PM, n, PK, PM, 1, nullptr);
            check_cuda(cudaDeviceSynchronize(), "raw u8/s8");
            std::vector<float> h0((size_t) n * (size_t) PM), h1((size_t) n * (size_t) PM);
            check_cuda(cudaMemcpy(h0.data(), d_Y0, h0.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy Y0");
            check_cuda(cudaMemcpy(h1.data(), d_Y1, h1.size() * sizeof(float), cudaMemcpyDeviceToHost), "cpy Y1");
            double max_diff = 0.0;
            for (size_t i = 0; i < h0.size(); ++i) {
                const double d = std::fabs((double) h0[i] - (double) h1[i]);
                if (!(d <= max_diff)) max_diff = d;
            }
            printf("  u8xs8 vs s8xs8+XOR N=%-3lld   | max_abs_diff=%.6g %s\n",
                   (long long) n, max_diff, (max_diff < 1e-3) ? "PASS" : "FAIL");
            if (!(max_diff < 1e-3)) ab_ok = false;
        }
        cudaFree(d_W); cudaFree(d_X); cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs); cudaFree(d_Y0); cudaFree(d_Y1);
        if (!ab_ok) return 1;
    }

    // Direct predecoded IGEMM vs prefill_imma (mode 0) on identical prep_q8 activations. The IGEMM sums int32 per
    // 128-K chunk and charges the centre per H256 half, prefill_imma sums per H256 half: FP32 rounding-level diffs only.
    // Scratch of one 128-row tile forces 2 M-strips at M=256; N=600 covers a partial last N tile.
    {
        std::vector<uint8_t> W_par_enc5(ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, PM, PK));
        if (ait5v_cuda_encode_tensor_ex(W_par.data(), PM, PK, nullptr, nullptr, opts, W_par_enc5.data(), W_par_enc5.size(), nullptr, 512, 1) != 0) {
            fprintf(stderr, "FAIL: ait5v_cuda_encode_tensor_ex (igemm parity)\n");
            return 1;
        }
        const int64_t N_ig = 600;
        std::vector<float> X_ig((size_t) N_ig * (size_t) PK);
        for (float & v : X_ig) v = 0.75f + nd(rng);

        uint8_t * d_W4 = nullptr, * d_W5 = nullptr;
        float * d_X = nullptr, * d_Xd = nullptr, * d_Xs = nullptr, * d_Yr = nullptr, * d_Yi = nullptr;
        int8_t * d_Xq = nullptr;
        void * d_scr = nullptr;
        const size_t scr_full = (size_t) PM * (size_t) PK;
        check_cuda(cudaMalloc(&d_W4, W_par_enc.size()), "ig malloc W4");
        check_cuda(cudaMalloc(&d_W5, W_par_enc5.size()), "ig malloc W5");
        check_cuda(cudaMalloc(&d_X, X_ig.size() * sizeof(float)), "ig malloc X");
        check_cuda(cudaMalloc(&d_Xq, (size_t) N_ig * (size_t) PK), "ig malloc Xq");
        check_cuda(cudaMalloc(&d_Xd, (size_t) N_ig * (size_t) (PK / 256) * sizeof(float)), "ig malloc Xd");
        check_cuda(cudaMalloc(&d_Xs, (size_t) N_ig * (size_t) (PK / 256) * sizeof(float)), "ig malloc Xs");
        check_cuda(cudaMalloc(&d_Yr, (size_t) N_ig * (size_t) PM * sizeof(float)), "ig malloc Yr");
        check_cuda(cudaMalloc(&d_Yi, (size_t) N_ig * (size_t) PM * sizeof(float)), "ig malloc Yi");
        check_cuda(cudaMalloc(&d_scr, scr_full), "ig malloc scratch");
        check_cuda(cudaMemcpy(d_W4, W_par_enc.data(), W_par_enc.size(), cudaMemcpyHostToDevice), "ig cpy W4");
        check_cuda(cudaMemcpy(d_W5, W_par_enc5.data(), W_par_enc5.size(), cudaMemcpyHostToDevice), "ig cpy W5");
        check_cuda(cudaMemcpy(d_X, X_ig.data(), X_ig.size() * sizeof(float), cudaMemcpyHostToDevice), "ig cpy X");
        ggml_cuda_ait5v_prep_q8(d_X, N_ig, PK, d_Xq, d_Xd, d_Xs, nullptr);

        struct IgCase { ggml_type type; const char * name; raw_mul_mat_fn ref; const uint8_t * W; };
        const IgCase cases[] = {
            { GGML_TYPE_AIT4V_U2_512, "AIT4V", ggml_cuda_ait4v_mul_mat_raw, d_W4 },
            { GGML_TYPE_AIT5V_U2_512, "AIT5V", ggml_cuda_ait5v_mul_mat_raw, d_W5 },
        };
        bool ig_ok = true;
        for (const IgCase & cs : cases) {
            for (int64_t n : { 512LL, 600LL }) {
                for (size_t scr : { scr_full, (size_t) 128 * (size_t) PK }) {
                    check_cuda(cudaMemset(d_Yi, 0xFF, (size_t) n * (size_t) PM * sizeof(float)), "ig memset Yi");
                    cs.ref(cs.W, d_Xq, d_Xd, d_Xs, d_Yr, PM, n, PK, PM, 0, nullptr);
                    if (!ggml_cuda_aitv_igemm_raw(cs.type, cs.W, d_Xq, d_Xd, d_Xs, d_Yi, PM, n, PK, PM, d_scr, scr, nullptr)) {
                        fprintf(stderr, "FAIL: ggml_cuda_aitv_igemm_raw rejected %s N=%lld\n", cs.name, (long long) n);
                        ig_ok = false;
                        continue;
                    }
                    check_cuda(cudaDeviceSynchronize(), "ig run");
                    std::vector<float> hr((size_t) n * (size_t) PM), hi((size_t) n * (size_t) PM);
                    check_cuda(cudaMemcpy(hr.data(), d_Yr, hr.size() * sizeof(float), cudaMemcpyDeviceToHost), "ig cpy Yr");
                    check_cuda(cudaMemcpy(hi.data(), d_Yi, hi.size() * sizeof(float), cudaMemcpyDeviceToHost), "ig cpy Yi");
                    double max_diff = 0.0, max_ref = 0.0;
                    for (size_t i = 0; i < hr.size(); ++i) {
                        const double d = std::fabs((double) hr[i] - (double) hi[i]);
                        if (!(d <= max_diff)) max_diff = d;
                        max_ref = std::max(max_ref, std::fabs((double) hr[i]));
                    }
                    const bool ok = max_diff < 1e-3;
                    printf("  aitv-igemm vs prefill_imma %s N=%-3lld strips=%d | max_abs_diff=%.6g (max|y|=%.3f) %s\n",
                           cs.name, (long long) n, scr == scr_full ? 1 : 2, max_diff, max_ref, ok ? "PASS" : "FAIL");
                    if (!ok) ig_ok = false;
                }
            }
        }
        cudaFree(d_W4); cudaFree(d_W5); cudaFree(d_X); cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs);
        cudaFree(d_Yr); cudaFree(d_Yi); cudaFree(d_scr);
        if (!ig_ok) return 1;
    }

    {
        double id_rel = 0.0;
        if (!run_ggml_mul_mat_id_parity(backend, GGML_TYPE_AIT4V_U2_512, 128, 512, 4, 2, 4, id_rel)) {
            fprintf(stderr, "FAIL: MUL_MAT_ID parity\n");
            return 1;
        }
        printf("  MUL_MAT_ID (E=4,u=2,T=4,neg)| rel_L2=%.6f %s\n", id_rel, (id_rel < 0.012) ? "PASS" : "FAIL");
        if (!(id_rel < 0.012)) return 1;
    }

    if (!run_gpu_ldlq_check(rng)) return 1;

    // [4] Kernel throughput: AIT4V raw u8 vs s8, end-to-end AIT4V vs AIT4_U2_512 vs AIT5V_U2_512
    printf("\n[4] Kernel Throughput Benchmark (AIT4V mode=0 u8xs8 vs mode=1 s8xs8+XOR; e2e AIT4V vs AIT4_U2_512 vs AIT5V_U2_512; N=512 raw aitv-igemm vs prefill_imma):\n");
    struct Shape { int64_t M, K; };
    const Shape shapes[] = { { 4096, 4096 }, { 12288, 4096 }, { 4096, 14336 } };
    const int64_t bench_ns[] = { 1, 8, 256, 512 };
    constexpr int64_t NB = 512;
    const size_t ig_scr_b = (size_t) 48 << 20;
    void * d_ig_scr = nullptr;
    check_cuda(cudaMalloc(&d_ig_scr, ig_scr_b), "b malloc igemm scratch");

    for (const Shape & sh : shapes) {
        const size_t w4v_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4V_U2_512, sh.M, sh.K);
        const size_t w4u_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT4_U2_512,  sh.M, sh.K);
        const size_t w5v_b = ai4_v3_tensor_nbytes(GGML_TYPE_AIT5V_U2_512, sh.M, sh.K);

        uint8_t * d_W = nullptr;
        int8_t * d_Xq = nullptr;
        float * d_Xd = nullptr, * d_Xs = nullptr, * d_Y = nullptr;
        const size_t w_raw_b = std::max(w4v_b, w5v_b);
        check_cuda(cudaMalloc(&d_W, w_raw_b), "b malloc W");
        check_cuda(cudaMemset(d_W, 0x3C, w_raw_b), "b memset W");
        check_cuda(cudaMalloc(&d_Xq, NB * (size_t) sh.K), "b malloc Xq");
        check_cuda(cudaMemset(d_Xq, 0x11, NB * (size_t) sh.K), "b memset Xq");
        check_cuda(cudaMalloc(&d_Xd, NB * (size_t) (sh.K / 256) * sizeof(float)), "b malloc Xd");
        check_cuda(cudaMemset(d_Xd, 0, NB * (size_t) (sh.K / 256) * sizeof(float)), "b memset Xd");
        check_cuda(cudaMalloc(&d_Xs, NB * (size_t) (sh.K / 256) * sizeof(float)), "b malloc Xs");
        check_cuda(cudaMemset(d_Xs, 0, NB * (size_t) (sh.K / 256) * sizeof(float)), "b memset Xs");
        check_cuda(cudaMalloc(&d_Y,  NB * (size_t) sh.M * sizeof(float)), "b malloc Y");

        for (int64_t n : bench_ns) {
            const int iters = (n >= 512) ? 20 : (n == 256) ? 30 : 80;
            const double raw0_ms = bench_raw_mode_ms(ggml_cuda_ait4v_mul_mat_raw, d_W, d_Xq, d_Xd, d_Xs, d_Y, sh.M, n, sh.K, 0, 10, iters);
            const double raw1_ms = bench_raw_mode_ms(ggml_cuda_ait4v_mul_mat_raw, d_W, d_Xq, d_Xd, d_Xs, d_Y, sh.M, n, sh.K, 1, 10, iters);
            const double e2e_4v  = bench_ggml_mul_mat_ms(backend, GGML_TYPE_AIT4V_U2_512, sh.M, sh.K, n, 10, iters);
            const double e2e_4u  = bench_ggml_mul_mat_ms(backend, GGML_TYPE_AIT4_U2_512,  sh.M, sh.K, n, 10, iters);
            const double e2e_5v  = bench_ggml_mul_mat_ms(backend, GGML_TYPE_AIT5V_U2_512, sh.M, sh.K, n, 10, iters);

            const double gb_4v = (double) w4v_b / (e2e_4v * 1e6);
            const double gb_4u = (double) w4u_b / (e2e_4u * 1e6);
            const double gb_5v = (double) w5v_b / (e2e_5v * 1e6);
            const double tf_4v = (2.0 * (double) sh.M * (double) sh.K * (double) n) / (e2e_4v * 1e9);
            const double u8_speedup = 100.0 * (raw1_ms - raw0_ms) / raw1_ms;

            printf("  %5lldx%-5lld N=%-3lld | raw u8=%.3f ms vs s8+XOR=%.3f ms (%+.2f%%) | e2e AIT4V=%.3f ms (%.0f GB/s, %.1f TF/s) | AIT4_512=%.3f ms (%.0f GB/s, %.2fx) | AIT5V=%.3f ms (%.0f GB/s, %.2fx)\n",
                   (long long) sh.M, (long long) sh.K, (long long) n,
                   raw0_ms, raw1_ms, u8_speedup,
                   e2e_4v, gb_4v, tf_4v,
                   e2e_4u, gb_4u, e2e_4u / e2e_4v,
                   e2e_5v, gb_5v, e2e_5v / e2e_4v);
            if (n >= 512) {
                const double ig4_ms = bench_igemm_raw_ms(GGML_TYPE_AIT4V_U2_512, d_W, d_Xq, d_Xd, d_Xs, d_Y, sh.M, n, sh.K, d_ig_scr, ig_scr_b, 5, iters);
                const double ig5_ms = bench_igemm_raw_ms(GGML_TYPE_AIT5V_U2_512, d_W, d_Xq, d_Xd, d_Xs, d_Y, sh.M, n, sh.K, d_ig_scr, ig_scr_b, 5, iters);
                const double pf5_ms = bench_raw_mode_ms(ggml_cuda_ait5v_mul_mat_raw, d_W, d_Xq, d_Xd, d_Xs, d_Y, sh.M, n, sh.K, 0, 5, iters);
                const double flop   = 2.0 * (double) sh.M * (double) sh.K * (double) n;
                printf("  %5lldx%-5lld N=%-3lld | raw aitv-igemm AIT4V=%.3f ms (%.1f TF/s, %.2fx vs prefill_imma %.3f ms) | AIT5V=%.3f ms (%.1f TF/s, %.2fx vs prefill_imma %.3f ms)\n",
                       (long long) sh.M, (long long) sh.K, (long long) n,
                       ig4_ms, flop / (ig4_ms * 1e9), raw0_ms / ig4_ms, raw0_ms,
                       ig5_ms, flop / (ig5_ms * 1e9), pf5_ms / ig5_ms, pf5_ms);
            }
        }
        cudaFree(d_W); cudaFree(d_Xq); cudaFree(d_Xd); cudaFree(d_Xs); cudaFree(d_Y);
    }

    cudaFree(d_ig_scr);
    ggml_backend_free(backend);
    printf("\nALL bench-ait4v CHECKS PASSED\n");
    return 0;
}
