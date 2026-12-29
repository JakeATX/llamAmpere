// Poisoned-tail CPU + CUDA parity, fused MUL_MAT_ID, CUDA graph capture & encoder roundtrip verifier
// for AIT175V / AIT2V / AIT25V / AIT3V / AIT35V.
#include "ai4_v3_encode.h"
#include "aitvl_encode.h"
#include "ggml-aitvl.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "../../ggml/src/ggml-cuda/aitvl.cuh"
#include "../../ggml/src/ggml-cuda/aitvl-igemm.cuh"
#include "../../ggml/src/ggml-ai4.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

static void ck(cudaError_t e, const char * m) {
    if (e != cudaSuccess) { fprintf(stderr, "CUDA ERR %s: %s\n", m, cudaGetErrorString(e)); std::exit(1); }
}

static void rot256_f(const float * src, float * dst) {
    const float nrm = 1.0f / 16.0f;
    for (int i = 0; i < 256; ++i) dst[i] = src[i] * (ai4_sign_neg(i) ? -nrm : nrm);
    ai4_fwht256(dst);
}

// Reference Q8_H256 matmul matching the exact GPU prep kernel.
static void cpu_ref_h256_mm(
        enum ggml_type type, const uint8_t * W, int M, int K, int N,
        const float * X, std::vector<float> & Y_ref) {
    std::vector<float> W_rot((size_t) M * K);
    for (int g = 0; g < M / 16; ++g) {
        ggml_aitvl_dequantize_slab_rotated(type, W, K, g, W_rot.data() + (size_t) g * 16 * K);
    }
    const int n_h256 = K / 256;
    std::vector<float> Xq_deq((size_t) N * K);
    for (int n = 0; n < N; ++n) {
        for (int hb = 0; hb < n_h256; ++hb) {
            float r[256];
            rot256_f(X + (size_t) n * K + hb * 256, r);
            float am = 0.0f;
            for (int i = 0; i < 256; ++i) am = std::max(am, std::fabs(r[i]));
            const float d = am / 127.0f, inv = am > 0.0f ? (127.0f / am) : 0.0f;
            for (int i = 0; i < 256; ++i) {
                int q = std::max(-127, std::min(127, (int) std::lrintf(r[i] * inv)));
                Xq_deq[(size_t) n * K + hb * 256 + i] = (float) q * d;
            }
        }
    }
    Y_ref.assign((size_t) N * M, 0.0f);
    for (int n = 0; n < N; ++n) {
        for (int r = 0; r < M; ++r) {
            double acc = 0.0;
            for (int c = 0; c < K; ++c) acc += (double) W_rot[(size_t) r * K + c] * (double) Xq_deq[(size_t) n * K + c];
            Y_ref[(size_t) n * M + r] = (float) acc;
        }
    }
}

static bool check_err(const char * tag, const std::vector<float> & got, const std::vector<float> & ref) {
    double ma = 0.0, num = 0.0, den = 0.0; int nf = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) { ++nf; continue; }
        double d = std::fabs((double) got[i] - (double) ref[i]);
        ma = std::max(ma, d); num += d * d; den += (double) ref[i] * (double) ref[i];
    }
    double rel = den > 0.0 ? std::sqrt(num / den) : 0.0;
    bool ok = (nf == 0 && ma < 5e-4 && rel < 1e-4);
    printf("  [%s] %-36s max_abs=%.3e rel_L2=%.3e nf=%d\n", ok ? "PASS" : "FAIL", tag, ma, rel, nf);
    return ok;
}

static bool test_format(enum ggml_type type, const char * name, int K, bool check_enc_roundtrip) {
    const int M = 64;
    const int Ns[] = { 1, 4, 6, 8, 16, 19, 33, 64, 128, 256, 512 };
    const int N_MAX = 512;
    constexpr size_t GUARD = 4096;
    const size_t wb = (size_t) (M / 16) * ggml_aitvl_slab_nbytes(type, K);

    std::mt19937 rng(20261228u + (uint32_t) type * 131u + (uint32_t) K);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::vector<float> W((size_t) M * K), X((size_t) N_MAX * K);
    for (auto & v : W) v = nd(rng);
    for (auto & v : X) v = nd(rng) * 25.0f;

    std::vector<uint8_t> hW(wb);
    if (check_enc_roundtrip) {
        ai4_v3_encode_opts opts;
        float ms = 0.0f;
        int rc = aitvl_cuda_encode_tensor_ex(type, W.data(), M, K, nullptr, nullptr, opts, hW.data(), hW.size(), &ms);
        if (rc != 0) {
            printf("  [FAIL] %s K=%d CUDA encode rc=%d\n", name, K, rc);
            return false;
        }
        if (!ggml_aitvl_validate_data(type, hW.data(), hW.size(), K)) {
            printf("  [FAIL] %s K=%d validate failed\n", name, K);
            return false;
        }
        // Check cosine similarity of dequantized encoded weights vs W.
        std::vector<float> dq((size_t) M * K);
        for (int g = 0; g < M / 16; ++g) ggml_aitvl_dequantize_slab(type, hW.data(), K, g, dq.data() + (size_t) g * 16 * K);
        double dot = 0.0, nw = 0.0, ndq = 0.0;
        for (size_t i = 0; i < W.size(); ++i) { dot += (double) W[i] * dq[i]; nw += (double) W[i] * W[i]; ndq += (double) dq[i] * dq[i]; }
        const double cos_s = dot / std::sqrt(nw * ndq);
        const double bpw = (double) wb * 8.0 / ((double) M * K);
        printf("  [ENC ] %-7s K=%-5d R=%d bpw=%.4f cos=%.5f time=%.2fms\n", name, K, ggml_aitvl_ring_k(K), bpw, cos_s, ms);
        if (cos_s < 0.90) { printf("  [FAIL] %s K=%d low cosine %.5f\n", name, K, cos_s); return false; }
    } else {
        for (auto & v : hW) v = (uint8_t) rng();
    }

    uint8_t *dWg = nullptr, *dXg = nullptr, *dYg = nullptr;
    ck(cudaMalloc(&dWg, wb + 2 * GUARD), "mw");
    ck(cudaMemset(dWg, 0xFF, wb + 2 * GUARD), "fw");
    ck(cudaMemcpy(dWg + GUARD, hW.data(), wb, cudaMemcpyHostToDevice), "cw");

    ck(cudaMalloc(&dXg, X.size() * 4 + 2 * GUARD), "mx");
    ck(cudaMemset(dXg, 0xFF, X.size() * 4 + 2 * GUARD), "fx");
    ck(cudaMemcpy(dXg + GUARD, X.data(), X.size() * 4, cudaMemcpyHostToDevice), "cx");

    ck(cudaMalloc(&dYg, (size_t) N_MAX * M * 4 + 2 * GUARD), "my");

    bool all_ok = true;
    for (int N : Ns) {
        const size_t sb = ggml_cuda_aitvl_mm_scratch_bytes(type, M, N, K);
        void * d_scr = nullptr;
        ck(cudaMalloc(&d_scr, sb), "ms");
        ck(cudaMemset(dYg, 0xFF, (size_t) N_MAX * M * 4 + 2 * GUARD), "fy");

        const uint8_t * Wd = dWg + GUARD;
        const float   * Xd = reinterpret_cast<const float *>(dXg + GUARD);
        float         * Yd = reinterpret_cast<float *>(dYg + GUARD);

        if (N >= 97) {
            const bool launched = ggml_cuda_aitvl_igemm_mul_mat_f32(
                type, Wd, Xd, Yd, M, N, K, M, d_scr, sb, /*respect_env=*/false, nullptr);
            if (!launched) { printf("  [FAIL] IGEMM did not launch on %s K=%d N=%d\n", name, K, N); all_ok = false; }
        } else {
            ggml_cuda_aitvl_mul_mat_f32(type, Wd, Xd, Yd, M, N, K, M, d_scr, sb, nullptr);
        }
        ck(cudaGetLastError(), "launch");
        ck(cudaDeviceSynchronize(), "sync");

        std::vector<float> hY((size_t) N * M), hRef;
        ck(cudaMemcpy(hY.data(), Yd, hY.size() * 4, cudaMemcpyDeviceToHost), "cy");

        // Verify trailing & leading guard bands untouched (0xFF).
        std::vector<uint8_t> gchk(GUARD);
        ck(cudaMemcpy(gchk.data(), dYg, GUARD, cudaMemcpyDeviceToHost), "g0");
        bool g_ok = true;
        for (auto b : gchk) if (b != 0xFFu) g_ok = false;
        ck(cudaMemcpy(gchk.data(), dYg + GUARD + (size_t) N * M * 4, GUARD, cudaMemcpyDeviceToHost), "g1");
        for (auto b : gchk) if (b != 0xFFu) g_ok = false;
        if (!g_ok) { printf("  [FAIL] GUARD BAND CORRUPTED on %s K=%d N=%d\n", name, K, N); all_ok = false; }

        cpu_ref_h256_mm(type, hW.data(), M, K, N, X.data(), hRef);
        char tag[64];
        snprintf(tag, sizeof(tag), "%s K=%d R=%d N=%d%s", name, K, ggml_aitvl_ring_k(K), N, N >= 97 ? " (IGEMM)" : "");
        if (!check_err(tag, hY, hRef)) all_ok = false;
        cudaFree(d_scr);
    }
    cudaFree(dWg); cudaFree(dXg); cudaFree(dYg);
    return all_ok;
}

static bool test_mmid_format(enum ggml_type type, const char * name, int K) {
    const int M = 64, n_expert = 4, n_used = 3, n_tok = 4, ne11 = 1;
    constexpr size_t GUARD = 4096;
    const size_t exp_b = (size_t) (M / 16) * ggml_aitvl_slab_nbytes(type, K);
    const size_t wb = exp_b * (size_t) n_expert;

    std::mt19937 rng(20261229u + (uint32_t) type * 197u + (uint32_t) K);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::vector<uint8_t> hW(wb);
    for (auto & v : hW) v = (uint8_t) rng();
    // Ensure all FP16/FP32 scales are finite small numbers.
    for (int ex = 0; ex < n_expert; ++ex) {
        uint8_t * eptr = hW.data() + (size_t) ex * exp_b;
        for (int g = 0; g < M / 16; ++g) {
            uint8_t * sl = eptr + (size_t) g * ggml_aitvl_slab_nbytes(type, K);
            if (type == GGML_TYPE_AIT175V || type == GGML_TYPE_AIT2V) {
                const size_t pay = (type == GGML_TYPE_AIT175V) ? (size_t) (K / 256) * AIT175V_BLOCK_BYTES : (size_t) 16 * (K / 4);
                uint16_t * dh = reinterpret_cast<uint16_t *>(sl + pay + 64u);
                for (int r = 0; r < 16; ++r) dh[r] = 0x2800u; // ~0.03125
            } else if (type == GGML_TYPE_AIT25V) {
                const int R = ggml_aitvl_ring_k(K), n_seg = ggml_ait25v_n_seg(K);
                const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
                uint16_t * dh = reinterpret_cast<uint16_t *>(sl + pay);
                for (int i = 0; i < 16 * n_seg; ++i) dh[i] = 0x2800u;
            } else if (type == GGML_TYPE_AIT3V) {
                const int R = ggml_aitvl_ring_k(K);
                const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1536);
                uint16_t * dh = reinterpret_cast<uint16_t *>(sl + pay);
                for (int r = 0; r < 16; ++r) dh[r] = 0x2800u;
            } else if (type == GGML_TYPE_AIT35V) {
                const int R = ggml_aitvl_ring_k(K);
                const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1792);
                float * df = reinterpret_cast<float *>(sl + pay);
                for (int r = 0; r < 16; ++r) df[r] = 0.03125f;
            }
        }
    }

    std::vector<float> X((size_t) n_tok * ne11 * K);
    for (auto & v : X) v = nd(rng) * 25.0f;
    // Include masked (-1), out-of-range (99), duplicate (2,2), and valid indices across tokens.
    const int32_t h_ids[n_tok * n_used] = {
        0, -1, 2,
        2,  2, 1,
        3, 99, 0,
       -1,  1, 3,
    };
    const int64_t ids_nb0 = (int64_t) sizeof(int32_t);
    const int64_t ids_nb1 = (int64_t) n_used * ids_nb0;
    const int64_t y_nb1_f = M;
    const int64_t y_nb2_f = (int64_t) n_used * M;
    const size_t y_elems  = (size_t) n_tok * n_used * M;

    uint8_t *dWg = nullptr, *dXg = nullptr, *dYg = nullptr, *dIds = nullptr;
    ck(cudaMalloc(&dWg, wb + 2 * GUARD), "mw");
    ck(cudaMemset(dWg, 0xFF, wb + 2 * GUARD), "fw");
    ck(cudaMemcpy(dWg + GUARD, hW.data(), wb, cudaMemcpyHostToDevice), "cw");
    ck(cudaMalloc(&dXg, X.size() * 4 + 2 * GUARD), "mx");
    ck(cudaMemset(dXg, 0xFF, X.size() * 4 + 2 * GUARD), "fx");
    ck(cudaMemcpy(dXg + GUARD, X.data(), X.size() * 4, cudaMemcpyHostToDevice), "cx");
    ck(cudaMalloc(&dIds, sizeof(h_ids)), "mi");
    ck(cudaMemcpy(dIds, h_ids, sizeof(h_ids), cudaMemcpyHostToDevice), "ci");
    ck(cudaMalloc(&dYg, y_elems * 4 + 2 * GUARD), "my");
    ck(cudaMemset(dYg, 0xFF, y_elems * 4 + 2 * GUARD), "fy");

    const size_t sb = ggml_cuda_aitvl_scratch_bytes(type, n_tok * ne11, K);
    void * d_scr = nullptr;
    ck(cudaMalloc(&d_scr, sb), "ms");

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "cs");
    // Capture & replay inside a real CUDA graph to prove 0 D2H syncs / 100% graph-safety!
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "cap_beg");
    ggml_cuda_aitvl_mul_mat_id_f32(
        type, dWg + GUARD, reinterpret_cast<const float *>(dXg + GUARD), dIds,
        reinterpret_cast<float *>(dYg + GUARD),
        M, K, n_expert, exp_b, ne11, n_tok, n_used,
        ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr, sb, stream);
    ck(cudaStreamEndCapture(stream, &graph), "cap_end");
    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "ginst");
    ck(cudaGraphLaunch(exec, stream), "glaunch");
    ck(cudaStreamSynchronize(stream), "gsync");

    std::vector<float> hY(y_elems), hRef(y_elems, 0.0f);
    ck(cudaMemcpy(hY.data(), dYg + GUARD, y_elems * 4, cudaMemcpyDeviceToHost), "cy");

    std::vector<uint8_t> gchk(GUARD);
    bool g_ok = true;
    ck(cudaMemcpy(gchk.data(), dYg, GUARD, cudaMemcpyDeviceToHost), "g0");
    for (auto b : gchk) if (b != 0xFFu) g_ok = false;
    ck(cudaMemcpy(gchk.data(), dYg + GUARD + y_elems * 4, GUARD, cudaMemcpyDeviceToHost), "g1");
    for (auto b : gchk) if (b != 0xFFu) g_ok = false;

    for (int tok = 0; tok < n_tok; ++tok) {
        for (int s = 0; s < n_used; ++s) {
            const int32_t ex = h_ids[tok * n_used + s];
            float * out = hRef.data() + tok * y_nb2_f + s * y_nb1_f;
            if (ex < 0 || ex >= n_expert) {
                std::fill(out, out + M, 0.0f);
                continue;
            }
            std::vector<float> ref_slot;
            cpu_ref_h256_mm(type, hW.data() + (size_t) ex * exp_b, M, K, 1, X.data() + (size_t) tok * K, ref_slot);
            std::copy(ref_slot.begin(), ref_slot.end(), out);
        }
    }

    char tag[80];
    snprintf(tag, sizeof(tag), "MMID+GRAPH %s K=%d R=%d", name, K, ggml_aitvl_ring_k(K));
    bool ok = g_ok && check_err(tag, hY, hRef);
    if (!g_ok) printf("  [FAIL] GUARD BAND CORRUPTED on %s\n", tag);

    cudaGraphExecDestroy(exec); cudaGraphDestroy(graph); cudaStreamDestroy(stream);
    cudaFree(d_scr); cudaFree(dWg); cudaFree(dXg); cudaFree(dYg); cudaFree(dIds);
    return ok;
}

static void eval_h_metrics(
        const std::vector<float> & W, const std::vector<float> & Q,
        const std::vector<double> & H_orig, int M, int K,
        double & min_wcos, double & mean_wcos, double & total_hmse) {
    min_wcos = 1.0; mean_wcos = 0.0; total_hmse = 0.0;
    std::vector<double> hw((size_t) K), hq((size_t) K), he((size_t) K);
    for (int r = 0; r < M; ++r) {
        const float * wr = W.data() + (size_t) r * K;
        const float * qr = Q.data() + (size_t) r * K;
        double wHw = 0.0, qHq = 0.0, wHq = 0.0, eHe = 0.0;
        for (int i = 0; i < K; ++i) {
            double sw = 0.0, sq = 0.0, se = 0.0;
            const double * Hi = H_orig.data() + (size_t) i * K;
            for (int j = 0; j < K; ++j) {
                const double hij = Hi[j];
                sw += hij * wr[j];
                sq += hij * qr[j];
                se += hij * ((double) wr[j] - (double) qr[j]);
            }
            wHw += (double) wr[i] * sw;
            qHq += (double) qr[i] * sq;
            wHq += (double) wr[i] * sq;
            eHe += ((double) wr[i] - (double) qr[i]) * se;
        }
        const double wcos = (wHw > 0.0 && qHq > 0.0) ? (wHq / std::sqrt(wHw * qHq)) : 0.0;
        min_wcos = std::min(min_wcos, wcos);
        mean_wcos += wcos;
        total_hmse += eHe;
    }
    mean_wcos /= (double) M;
    total_hmse /= (double) M;
}

static bool test_spike_ldlq(enum ggml_type type, const char * name, int K, bool cross_block, bool diag_only) {
    const int M = 16;
    const size_t wb = (size_t) (M / 16) * ggml_aitvl_slab_nbytes(type, K);
    std::mt19937 rng(20261299u + (uint32_t) type * 31u + (uint32_t) K + (cross_block ? 7u : 0u) + (diag_only ? 19u : 0u));
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::vector<float> W((size_t) M * K);
    for (auto & v : W) v = nd(rng);

    // Anisotropic spike-outlier Hessian: post-H256 diag(H_rot) is nearly flat, energy sits in off-diagonals!
    std::vector<double> H_orig((size_t) K * K, 0.0);
    for (int i = 0; i < K; ++i) H_orig[(size_t) i * K + i] = 1.0;
    const double alpha = 10000.0;
    if (cross_block && K >= 512) {
        H_orig[0 * K + 0] += alpha;
        H_orig[0 * K + 300] += alpha;
        H_orig[300 * K + 0] += alpha;
        H_orig[300 * K + 300] += alpha;
    } else {
        H_orig[0] += alpha;
    }

    ai4_v3_hess_plan plan;
    bool pok = false;
    if (diag_only) {
        std::vector<double> h_diag((size_t) K);
        for (int i = 0; i < K; ++i) h_diag[i] = H_orig[(size_t) i * K + i];
        pok = ai4_v3_build_hess_plan_diag_fp64(h_diag.data(), K, 256, type, 0.01, nullptr, plan);
    } else {
        pok = ai4_v3_build_hess_plan_fp64(H_orig.data(), K, 256, type, 0.01, nullptr, plan);
    }
    if (!pok) { printf("  [FAIL] plan build failed for %s K=%d\n", name, K); return false; }

    ai4_v3_encode_opts opts;
    opts.use_ldlq = true;
    std::vector<uint8_t> h_bef(wb), h_aft(wb);
    std::vector<float> q_bef((size_t) M * K), q_aft((size_t) M * K);
    float ms_b = 0.0f, ms_a = 0.0f;

    setenv("AMP_AITVL_NO_HREFINE", "1", 1);
    int rcb = aitvl_cuda_encode_tensor_ex(type, W.data(), M, K, &plan, nullptr, opts, h_bef.data(), h_bef.size(), &ms_b);
    unsetenv("AMP_AITVL_NO_HREFINE");
    int rca = aitvl_cuda_encode_tensor_ex(type, W.data(), M, K, &plan, nullptr, opts, h_aft.data(), h_aft.size(), &ms_a);
    if (rcb != 0 || rca != 0) {
        printf("  [FAIL] spike enc rc before=%d after=%d on %s K=%d\n", rcb, rca, name, K);
        return false;
    }
    ggml_aitvl_dequantize_slab(type, h_bef.data(), K, 0, q_bef.data());
    ggml_aitvl_dequantize_slab(type, h_aft.data(), K, 0, q_aft.data());

    double min_b, mean_b, mse_b, min_a, mean_a, mse_a;
    eval_h_metrics(W, q_bef, H_orig, M, K, min_b, mean_b, mse_b);
    eval_h_metrics(W, q_aft, H_orig, M, K, min_a, mean_a, mse_a);
    const double err_red = mse_b > 0.0 ? (100.0 * (mse_b - mse_a) / mse_b) : 0.0;
    const char * kind = diag_only ? "diag+G01" : (cross_block ? "xblk" : "1blk");
    const bool ok = cross_block ? (mean_a >= 0.95 && min_a >= 0.70 && mse_a < mse_b)
                                : (mean_a >= 0.98 && min_a >= 0.94 && mse_a < mse_b);
    printf("  [%s] SPIKE-%-8s %-7s K=%-4d R=%d  wcos: %.4f(min %.4f) -> %.4f(min %.4f)  H-MSE: %.3f->%.3f (-%.1f%%)  t=%.1fms\n",
           ok ? "PASS" : "FAIL", kind, name, K, ggml_aitvl_ring_k(K),
           mean_b, min_b, mean_a, min_a, mse_b, mse_a, err_red, ms_a);
    return ok;
}

static void bench_prefill(enum ggml_type type, const char * name, int M, int K) {
    const int Ns[] = { 64, 128, 256, 512 };
    const size_t wb = (size_t) (M / 16) * ggml_aitvl_slab_nbytes(type, K);
    std::vector<uint8_t> hW(wb, 0x33u);
    for (int g = 0; g < M / 16; ++g) {
        uint8_t * sl = hW.data() + (size_t) g * ggml_aitvl_slab_nbytes(type, K);
        if (type == GGML_TYPE_AIT175V || type == GGML_TYPE_AIT2V) {
            const size_t pay = (type == GGML_TYPE_AIT175V) ? (size_t) (K / 256) * AIT175V_BLOCK_BYTES : (size_t) 16 * (K / 4);
            for (int r = 0; r < 16; ++r) reinterpret_cast<uint16_t *>(sl + pay + 64u)[r] = 0x2800u;
        } else if (type == GGML_TYPE_AIT25V) {
            const int R = ggml_aitvl_ring_k(K), n_seg = ggml_ait25v_n_seg(K);
            const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
            for (int i = 0; i < 16 * n_seg; ++i) reinterpret_cast<uint16_t *>(sl + pay)[i] = 0x2800u;
        } else if (type == GGML_TYPE_AIT3V) {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1536);
            for (int r = 0; r < 16; ++r) reinterpret_cast<uint16_t *>(sl + pay)[r] = 0x2800u;
        } else {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1792);
            for (int r = 0; r < 16; ++r) reinterpret_cast<float *>(sl + pay)[r] = 0.03125f;
        }
    }
    uint8_t * dW = nullptr; float * dX = nullptr, * dY = nullptr;
    ck(cudaMalloc(&dW, wb), "bw");
    ck(cudaMemcpy(dW, hW.data(), wb, cudaMemcpyHostToDevice), "bcw");
    ck(cudaMalloc(&dX, (size_t) 512 * K * 4), "bx");
    ck(cudaMemset(dX, 0x3C, (size_t) 512 * K * 4), "bfx");
    ck(cudaMalloc(&dY, (size_t) 512 * M * 4), "by");
    const size_t sb_old = ggml_cuda_aitvl_scratch_bytes(type, 512, K);
    const size_t sb_new = std::max(sb_old, ggml_cuda_aitvl_igemm_scratch_bytes(M, 512, K));
    void * d_scr = nullptr;
    ck(cudaMalloc(&d_scr, sb_new), "bs");

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "e0"); ck(cudaEventCreate(&e1), "e1");
    for (int N : Ns) {
        auto time_fn = [&](bool use_igemm) -> float {
            // warmup
            for (int w = 0; w < 3; ++w) {
                if (use_igemm) ggml_cuda_aitvl_igemm_mul_mat_f32(type, dW, dX, dY, M, N, K, M, d_scr, sb_new, false, nullptr);
                else {
                    switch (type) {
                        case GGML_TYPE_AIT175V: ggml_cuda_ait175v_mul_mat_f32(dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT2V:   ggml_cuda_ait2v_mul_mat_f32  (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT25V:  ggml_cuda_ait25v_mul_mat_f32 (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT3V:   ggml_cuda_ait3v_mul_mat_f32  (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT35V:  ggml_cuda_ait35v_mul_mat_f32 (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        default: break;
                    }
                }
            }
            ck(cudaDeviceSynchronize(), "ws");
            constexpr int REPS = 20;
            ck(cudaEventRecord(e0), "r0");
            for (int r = 0; r < REPS; ++r) {
                if (use_igemm) ggml_cuda_aitvl_igemm_mul_mat_f32(type, dW, dX, dY, M, N, K, M, d_scr, sb_new, false, nullptr);
                else {
                    switch (type) {
                        case GGML_TYPE_AIT175V: ggml_cuda_ait175v_mul_mat_f32(dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT2V:   ggml_cuda_ait2v_mul_mat_f32  (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT25V:  ggml_cuda_ait25v_mul_mat_f32 (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT3V:   ggml_cuda_ait3v_mul_mat_f32  (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT35V:  ggml_cuda_ait35v_mul_mat_f32 (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        default: break;
                    }
                }
            }
            ck(cudaEventRecord(e1), "r1");
            ck(cudaEventSynchronize(e1), "rs");
            float ms = 0.0f; ck(cudaEventElapsedTime(&ms, e0, e1), "et");
            return ms / REPS;
        };
        const float ms_old = time_fn(false);
        const float ms_new = time_fn(true);
        const double tflops_new = (2.0 * M * N * K) / (ms_new * 1e9);
        printf("  [PERF] %-7s M=%d K=%-5d N=%-3d  old=%.3fms  igemm=%.3fms  speedup=%.2fx  (%.1f TOPS)\n",
               name, M, K, N, ms_old, ms_new, ms_old / ms_new, tflops_new);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_scr); cudaFree(dW); cudaFree(dX); cudaFree(dY);
}

int main(int argc, char ** argv) {
    const bool only_spike = (argc > 1 && std::strcmp(argv[1], "--spike") == 0);
    const bool only_perf  = (argc > 1 && std::strcmp(argv[1], "--perf") == 0);
    cudaDeviceProp prop;
    ck(cudaGetDeviceProperties(&prop, 0), "prop");
    printf("=== bench-aitvl parity on %s (SM %d.%d) ===\n", prop.name, prop.major, prop.minor);

    struct Fmt { ggml_type t; const char * n; };
    const Fmt fmts[] = {
        { GGML_TYPE_AIT175V, "AIT175V" },
        { GGML_TYPE_AIT2V,   "AIT2V"   },
        { GGML_TYPE_AIT25V,  "AIT25V"  },
        { GGML_TYPE_AIT3V,   "AIT3V"   },
        { GGML_TYPE_AIT35V,  "AIT35V"  },
    };
    bool ok = true;
    if (!only_spike && !only_perf) {
        for (const auto & f : fmts) {
            ok &= test_format(f.t, f.n, 768,  true); // R=256 (Nano up-proj width!)
            ok &= test_format(f.t, f.n, 1536, true); // R=512
            if (f.t == GGML_TYPE_AIT25V) ok &= test_format(f.t, f.n, 2304, true); // n_seg=2 boundary!
            ok &= test_mmid_format(f.t, f.n, 768);   // Fused MoE MUL_MAT_ID + CUDA graph, K=768 (R=256)
            ok &= test_mmid_format(f.t, f.n, 4096);  // Fused MoE MUL_MAT_ID + CUDA graph, K=4096 (R=512)
        }
    }
    if (!only_perf) {
        printf("\n=== Anisotropic Spike-Outlier Hessian LDLQ Tests ===\n");
        for (const auto & f : fmts) {
            ok &= test_spike_ldlq(f.t, f.n, 768,  false, false); // R=256, 1-block spike
            ok &= test_spike_ldlq(f.t, f.n, 768,  true,  false); // R=256, cross-block spike
            ok &= test_spike_ldlq(f.t, f.n, 512,  false, false); // R=512, 1-block spike
            ok &= test_spike_ldlq(f.t, f.n, 768,  false, true);  // diag_only + G01_diag
        }
    }
    if (!only_spike) {
        printf("\n=== Prefill Speedup Benchmark (chunked N=16 vs IGEMM) ===\n");
        for (const auto & f : fmts) {
            bench_prefill(f.t, f.n, 2048, 2048);
            bench_prefill(f.t, f.n, 2048, 10496);
        }
    }
    printf("\nRESULT: %s\n", ok ? "ALL PASS" : "FAILURES PRESENT");
    return ok ? 0 : 1;
}
