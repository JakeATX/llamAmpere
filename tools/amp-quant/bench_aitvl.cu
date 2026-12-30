// Poisoned-tail CPU + CUDA parity, fused MUL_MAT_ID, CUDA graph capture & encoder roundtrip verifier
// for AIT175V / AIT2V / AIT25V / AIT3V / AIT35V.
#include "ai4_v3_encode.h"
#include "aitvl_encode.h"
#include "ggml-aitvl.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "../../ggml/src/ggml-cuda/aitvl.cuh"
#include "../../ggml/src/ggml-cuda/aitvl-igemm.cuh"
#include "../../ggml/src/ggml-cuda/aitvl-mmid-igemm.cuh"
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

// An input value next to a rounding boundary of the 8-bit input (within 0.0002 steps): the card may round it the other way.
struct ref_tie {
    int n;                  // input column
    std::vector<float> dy;  // change of the M results when the value rounds the other way
};

// Reference Q8_H256 matmul matching the exact GPU prep kernel.
static void cpu_ref_h256_mm(
        enum ggml_type type, const uint8_t * W, int M, int K, int N,
        const float * X, std::vector<float> & Y_ref, std::vector<ref_tie> * ties = nullptr) {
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
                const float off = r[i] * inv - (float) q;
                if (ties && std::fabs(off) > 0.4998f && std::abs(q + (off > 0.0f ? 1 : -1)) <= 127) {
                    ref_tie t = { n, std::vector<float>((size_t) M) };
                    for (int m = 0; m < M; ++m) {
                        t.dy[(size_t) m] = W_rot[(size_t) m * K + hb * 256 + i] * (off > 0.0f ? d : -d);
                    }
                    ties->push_back(std::move(t));
                }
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

// Takes the other rounding of a tie into the reference where that explains the card's results of the column: the squared
// error of the column has to fall by more than half. Returns how many ties were turned.
static int settle_ties(const std::vector<float> & got, std::vector<float> & ref, int M, const std::vector<ref_tie> & ties) {
    int turned = 0;
    for (const auto & t : ties) {
        double before = 0.0, after = 0.0;
        for (int m = 0; m < M; ++m) {
            const double e = (double) got[(size_t) t.n * M + m] - (double) ref[(size_t) t.n * M + m];
            before += e * e;
            after  += (e - t.dy[(size_t) m]) * (e - t.dy[(size_t) m]);
        }
        if (after < 0.5 * before) {
            for (int m = 0; m < M; ++m) ref[(size_t) t.n * M + m] += t.dy[(size_t) m];
            ++turned;
        }
    }
    return turned;
}

static bool check_err(const char * tag, const std::vector<float> & got, const std::vector<float> & ref, int turned = 0) {
    double ma = 0.0, num = 0.0, den = 0.0; int nf = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++nf; continue; }
        double d = std::fabs((double) got[i] - (double) ref[i]);
        ma = std::max(ma, d); num += d * d; den += (double) ref[i] * (double) ref[i];
    }
    double rel = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? INFINITY : 0.0);
    const char * rel_env = std::getenv("BENCH_AITVL_REL_ONLY");
    const bool strict_ma = !(rel_env && rel_env[0] != '\0' && std::atoi(rel_env) != 0);
    const double rms = got.empty() ? 0.0 : std::sqrt(den / (double) got.size());
    bool ok = (nf == 0 && rel < 1e-4 && ((!strict_ma && den > 0.0) || ma < 5e-4));
    printf("  [%s] %-46s max_abs=%.3e rel_L2=%.3e rms=%.3e nf=%d", ok ? "PASS" : "FAIL", tag, ma, rel, rms, nf);
    if (turned > 0) printf(" rounded the other way: %d", turned);
    printf("\n");
    return ok;
}

static uint16_t f32_to_f16_exact_pow2(float v) {
    // Converts finite positive exact binary float in [2^-7, 1) to IEEE FP16 bits.
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    const int exp = (int) ((bits >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (bits >> 13) & 0x3FFu;
    return (uint16_t) (((uint32_t) exp << 10) | mant);
}

static void init_synth_scales(enum ggml_type type, std::vector<uint8_t> & hW, int M, int K) {
    auto synth_s = [](int g, int r, int seg) -> float {
        return (float) (8 + ((g * 7 + r * 3 + seg * 5) & 15)) * (1.0f / 512.0f); // exact in FP16 & FP32: [0.015625, 0.044921875]
    };
    for (int g = 0; g < M / 16; ++g) {
        uint8_t * sl = hW.data() + (size_t) g * ggml_aitvl_slab_nbytes(type, K);
        if (type == GGML_TYPE_AIT175V || type == GGML_TYPE_AIT2V) {
            const size_t pay = (type == GGML_TYPE_AIT175V) ? (size_t) (K / 256) * AIT175V_BLOCK_BYTES : (size_t) 16 * (K / 4);
            for (int r = 0; r < 16; ++r) reinterpret_cast<uint16_t *>(sl + pay + 64u)[r] = f32_to_f16_exact_pow2(synth_s(g, r, 0));
        } else if (type == GGML_TYPE_AIT25V) {
            const int R = ggml_aitvl_ring_k(K), n_seg = ggml_ait25v_n_seg(K);
            const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
            for (int r = 0; r < 16; ++r) {
                for (int seg = 0; seg < n_seg; ++seg) {
                    reinterpret_cast<uint16_t *>(sl + pay)[r * n_seg + seg] = f32_to_f16_exact_pow2(synth_s(g, r, seg));
                }
            }
        } else if (type == GGML_TYPE_AIT25V2) {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
            for (int r = 0; r < 16; ++r) reinterpret_cast<float *>(sl + pay)[r] = synth_s(g, r, 0);
        } else if (type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT3V2) {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1536);
            for (int r = 0; r < 16; ++r) reinterpret_cast<uint16_t *>(sl + pay)[r] = f32_to_f16_exact_pow2(synth_s(g, r, 0));
        } else {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1792);
            for (int r = 0; r < 16; ++r) reinterpret_cast<float *>(sl + pay)[r] = synth_s(g, r, 0);
        }
    }
}

static bool test_igemm_edge(enum ggml_type type, const char * name, int M, int K, int N, int ldy_pad = 0) {
    constexpr size_t GUARD = 4096;
    const int ldy = M + ldy_pad;
    const size_t y_elems = (size_t) N * (size_t) ldy;
    const size_t wb = (size_t) (M / 16) * ggml_aitvl_slab_nbytes(type, K);
    std::mt19937 rng(20261231u + (uint32_t) type * 173u + (uint32_t) M * 19u + (uint32_t) K + (uint32_t) N + (uint32_t) ldy_pad);
    std::normal_distribution<float> nd(0.0f, 0.04f);
    std::vector<uint8_t> hW(wb);
    for (auto & v : hW) v = (uint8_t) rng();
    init_synth_scales(type, hW, M, K);
    std::vector<float> X((size_t) N * K);
    for (auto & v : X) v = nd(rng) * 25.0f;

    uint8_t *dWg = nullptr, *dXg = nullptr, *dYg = nullptr;
    ck(cudaMalloc(&dWg, wb + 2 * GUARD), "emw");
    ck(cudaMemset(dWg, 0xFF, wb + 2 * GUARD), "efw");
    ck(cudaMemcpy(dWg + GUARD, hW.data(), wb, cudaMemcpyHostToDevice), "ecw");
    ck(cudaMalloc(&dXg, X.size() * 4 + 2 * GUARD), "emx");
    ck(cudaMemset(dXg, 0xFF, X.size() * 4 + 2 * GUARD), "efx");
    ck(cudaMemcpy(dXg + GUARD, X.data(), X.size() * 4, cudaMemcpyHostToDevice), "ecx");
    ck(cudaMalloc(&dYg, y_elems * 4 + 2 * GUARD), "emy");
    ck(cudaMemset(dYg, 0xFF, y_elems * 4 + 2 * GUARD), "efy");

    // Allocate strictly igemm_scratch_bytes (no extra 48 MiB margin in on-the-fly mode).
    const size_t sb = ggml_cuda_aitvl_igemm_scratch_bytes(M, N, K);
    void * d_scr = nullptr;
    ck(cudaMalloc(&d_scr, sb), "ems");

    // Verify 1-byte-short minimum scratch is rejected without launching.
    // Note: in legacy strip mode, sb may cover multiple 128-row strips while the minimum accepted is prep + 128*K.
    const size_t min_sb = ggml_cuda_aitvl_igemm_onthefly_for(N, K)
        ? sb : ggml_cuda_aitvl_igemm_scratch_bytes(128, N, K);
    const bool short_rej = !ggml_cuda_aitvl_igemm_mul_mat_f32(
        type, dWg + GUARD, reinterpret_cast<const float *>(dXg + GUARD),
        reinterpret_cast<float *>(dYg + GUARD), M, N, K, ldy, d_scr, min_sb > 0 ? min_sb - 1 : 0, false, nullptr);

    const bool launched = ggml_cuda_aitvl_igemm_mul_mat_f32(
        type, dWg + GUARD, reinterpret_cast<const float *>(dXg + GUARD),
        reinterpret_cast<float *>(dYg + GUARD), M, N, K, ldy, d_scr, sb, false, nullptr);
    ck(cudaGetLastError(), "elaunch");
    ck(cudaDeviceSynchronize(), "esync");

    bool ok = launched && short_rej;
    if (!short_rej) printf("  [FAIL] 1-byte-short scratch was NOT rejected: %s M=%d K=%d N=%d\n", name, M, K, N);
    if (!launched)  printf("  [FAIL] IGEMM edge did not launch: %s M=%d K=%d N=%d sb=%.2fMiB\n", name, M, K, N, sb / (1024.0 * 1024.0));

    std::vector<float> hY_raw(y_elems), hY((size_t) N * M), hRef;
    ck(cudaMemcpy(hY_raw.data(), dYg + GUARD, y_elems * 4, cudaMemcpyDeviceToHost), "ecy");
    std::vector<uint8_t> gchk(GUARD);
    bool g_ok = true;
    ck(cudaMemcpy(gchk.data(), dYg, GUARD, cudaMemcpyDeviceToHost), "eg0");
    for (auto b : gchk) if (b != 0xFFu) g_ok = false;
    ck(cudaMemcpy(gchk.data(), dYg + GUARD + y_elems * 4, GUARD, cudaMemcpyDeviceToHost), "eg1");
    for (auto b : gchk) if (b != 0xFFu) g_ok = false;
    for (int n = 0; n < N; ++n) {
        std::copy(hY_raw.begin() + (size_t) n * ldy, hY_raw.begin() + (size_t) n * ldy + M, hY.begin() + (size_t) n * M);
        for (int r = M; r < ldy; ++r) {
            uint32_t bits = 0; std::memcpy(&bits, &hY_raw[(size_t) n * ldy + r], sizeof(bits));
            if (bits != 0xFFFFFFFFu) g_ok = false;
        }
    }
    if (!g_ok) { printf("  [FAIL] GUARD/PAD BAND CORRUPTED on EDGE %s M=%d K=%d N=%d ldy=%d\n", name, M, K, N, ldy); ok = false; }

    std::vector<ref_tie> ties;
    cpu_ref_h256_mm(type, hW.data(), M, K, N, X.data(), hRef, &ties);
    const int turned = settle_ties(hY, hRef, M, ties);
    char tag[96];
    snprintf(tag, sizeof(tag), "EDGE %s M=%d K=%d N=%d ldy=%d sb=%.2fMiB", name, M, K, N, ldy, sb / (1024.0 * 1024.0));
    ok &= check_err(tag, hY, hRef, turned);

    cudaFree(d_scr); cudaFree(dWg); cudaFree(dXg); cudaFree(dYg);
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
        const size_t sb = (N >= 97)
            ? std::max(ggml_cuda_aitvl_mm_scratch_bytes(type, M, N, K), ggml_cuda_aitvl_igemm_scratch_bytes(M, N, K))
            : ggml_cuda_aitvl_mm_scratch_bytes(type, M, N, K);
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

        std::vector<ref_tie> ties;
        cpu_ref_h256_mm(type, hW.data(), M, K, N, X.data(), hRef, &ties);
        const int turned = settle_ties(hY, hRef, M, ties);
        char tag[64];
        snprintf(tag, sizeof(tag), "%s K=%d R=%d N=%d%s", name, K, ggml_aitvl_ring_k(K), N, N >= 97 ? " (IGEMM)" : "");
        if (!check_err(tag, hY, hRef, turned)) all_ok = false;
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
            } else if (type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT3V2) {
                const int R = ggml_aitvl_ring_k(K);
                const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1536);
                uint16_t * dh = reinterpret_cast<uint16_t *>(sl + pay);
                for (int r = 0; r < 16; ++r) dh[r] = 0x2800u;
            } else if (type == GGML_TYPE_AIT35V || type == GGML_TYPE_AIT35V2) {
                const int R = ggml_aitvl_ring_k(K);
                const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1792);
                float * df = reinterpret_cast<float *>(sl + pay);
                for (int r = 0; r < 16; ++r) df[r] = 0.03125f;
            } else if (type == GGML_TYPE_AIT25V2) {
                const int R = ggml_aitvl_ring_k(K);
                const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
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
        } else if (type == GGML_TYPE_AIT25V2) {
            const int R = ggml_aitvl_ring_k(K);
            const size_t pay = (size_t) (K / R) * (size_t) ((R / 256) * 1280);
            for (int r = 0; r < 16; ++r) reinterpret_cast<float *>(sl + pay)[r] = 0.03125f;
        } else if (type == GGML_TYPE_AIT3V || type == GGML_TYPE_AIT3V2) {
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
                        case GGML_TYPE_AIT3V2:  ggml_cuda_ait3v2_mul_mat_f32 (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT35V2: ggml_cuda_ait35v2_mul_mat_f32(dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT25V2: ggml_cuda_ait25v2_mul_mat_f32(dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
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
                        case GGML_TYPE_AIT3V2:  ggml_cuda_ait3v2_mul_mat_f32 (dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT35V2: ggml_cuda_ait35v2_mul_mat_f32(dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
                        case GGML_TYPE_AIT25V2: ggml_cuda_ait25v2_mul_mat_f32(dW, dX, dY, M, N, K, M, d_scr, sb_old, nullptr); break;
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

static void bench_prefill_shapes(enum ggml_type type, const char * name, int M, int K, int reps, int n_bufs) {
    const int Ns[] = { 128, 256, 512 };
    const size_t wb = (size_t) (M / 16) * ggml_aitvl_slab_nbytes(type, K);
    std::vector<uint8_t> hW(wb, 0x33u);
    init_synth_scales(type, hW, M, K);

    std::vector<uint8_t *> dWs(n_bufs, nullptr);
    for (int b = 0; b < n_bufs; ++b) {
        ck(cudaMalloc(&dWs[b], wb), "pmw");
        ck(cudaMemcpy(dWs[b], hW.data(), wb, cudaMemcpyHostToDevice), "pcw");
    }
    float * dX = nullptr, * dY = nullptr;
    ck(cudaMalloc(&dX, (size_t) 512 * K * 4), "pmx");
    ck(cudaMemset(dX, 0x3C, (size_t) 512 * K * 4), "pfx");
    ck(cudaMalloc(&dY, (size_t) 512 * M * 4), "pmy");

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "pe0"); ck(cudaEventCreate(&e1), "pe1");

    // Uses rotating weight allocations (bufs=4 >> 6 MiB L2 for cold-weight measurement; bufs=1 for hot-weight reuse).
    for (int N : Ns) {
        const bool otf_on = ggml_cuda_aitvl_igemm_onthefly_for(N, K);
        const size_t sb = ggml_cuda_aitvl_igemm_scratch_bytes(M, N, K);
        void * d_scr = nullptr;
        ck(cudaMalloc(&d_scr, sb), "pms");

        for (int w = 0; w < 5; ++w) {
            const bool ok = ggml_cuda_aitvl_igemm_mul_mat_f32(type, dWs[w % n_bufs], dX, dY, M, N, K, M, d_scr, sb, false, nullptr);
            if (!ok) { fprintf(stderr, "IGEMM launch failed %s %dx%d N=%d\n", name, M, K, N); std::exit(1); }
        }
        ck(cudaDeviceSynchronize(), "pws");

        std::vector<float> times(reps);
        for (int r = 0; r < reps; ++r) {
            ck(cudaEventRecord(e0), "pr0");
            ggml_cuda_aitvl_igemm_mul_mat_f32(type, dWs[r % n_bufs], dX, dY, M, N, K, M, d_scr, sb, false, nullptr);
            ck(cudaEventRecord(e1), "pr1");
            ck(cudaEventSynchronize(e1), "prs");
            ck(cudaEventElapsedTime(&times[r], e0, e1), "pet");
        }
        std::sort(times.begin(), times.end());
        const float med_ms = (reps & 1) ? times[reps / 2] : 0.5f * (times[reps / 2 - 1] + times[reps / 2]);
        double sum = 0.0; for (float t : times) sum += t;
        const double mean_ms = sum / reps;
        const double tops = (2.0 * M * N * K) / (med_ms * 1e9);
        const double w_gbs = (double) wb / (med_ms * 1e6);
        const double x_mib = ((double) N * K * 4.0) / (1024.0 * 1024.0);
        printf("  [PREF-AB] otf=%d %-7s M=%d K=%-5d N=%-3d bufs=%d sb=%.2fMiB x=%.1fMiB med=%.4fms mean=%.4fms min=%.4fms max=%.4fms (%.1f TOPS, %.1f GB/s W)\n",
               otf_on ? 1 : 0, name, M, K, N, n_bufs, sb / (1024.0 * 1024.0), x_mib,
               med_ms, mean_ms, times.front(), times.back(), tops, w_gbs);
        cudaFree(d_scr);
    }
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    for (auto * p : dWs) cudaFree(p);
    cudaFree(dX); cudaFree(dY);
}

static bool test_mmid_igemm_case(
        enum ggml_type type, const char * name, const char * tag,
        int M, int K, int E, int n_tok, int n_used, int ne11,
        bool transposed_ids, bool pad_y, bool include_skipped, bool duplicate_ids,
        bool skewed_hot_expert, bool test_graph) {
    constexpr size_t GUARD = 4096;
    const size_t exp_bytes = (size_t) (M / 16) * ggml_aitvl_slab_nbytes(type, K);
    const size_t W_bytes   = (size_t) E * exp_bytes;
    std::vector<uint8_t> hW(W_bytes);
    std::mt19937 rng(0x5A17u ^ (uint32_t) (M * 31 + K * 7 + E * 13 + n_tok + (int) type));
    for (size_t i = 0; i < W_bytes; ++i) hW[i] = (uint8_t) (rng() & 0xFFu);
    for (int e = 0; e < E; ++e) {
        std::vector<uint8_t> tmp(hW.begin() + (size_t) e * exp_bytes, hW.begin() + (size_t) (e + 1) * exp_bytes);
        init_synth_scales(type, tmp, M, K);
        std::memcpy(hW.data() + (size_t) e * exp_bytes, tmp.data(), exp_bytes);
    }

    const int64_t n_x = (int64_t) ne11 * n_tok;
    std::vector<float> hX((size_t) n_x * K);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float & v : hX) v = nd(rng);

    auto fill_ids = [&](std::vector<int32_t> & ids_buf, int seed_off) {
        std::mt19937 ir(0x1D5u + (uint32_t) seed_off + (uint32_t) n_tok * 17u);
        for (int tok = 0; tok < n_tok; ++tok) {
            for (int s = 0; s < n_used; ++s) {
                int32_t ex = (int32_t) (ir() % (uint32_t) E);
                if (skewed_hot_expert && s == 0 && (tok % 2 == 0)) ex = 0; // force >128 tokens onto expert 0
                if (duplicate_ids && s == 1 && n_used >= 2 && (tok % 3 == 0)) ex = E > 1 ? 1 : 0;
                if (duplicate_ids && s == 0 && n_used >= 2 && (tok % 3 == 0)) ex = E > 1 ? 1 : 0;
                if (include_skipped && ((tok * n_used + s) % 19 == 0)) ex = -1;
                if (include_skipped && ((tok * n_used + s) % 23 == 0)) ex = E + 2;
                const int64_t idx = transposed_ids ? ((int64_t) s * n_tok + tok) : ((int64_t) tok * n_used + s);
                ids_buf[(size_t) idx] = ex;
            }
        }
    };
    std::vector<int32_t> hIds((size_t) n_tok * n_used);
    fill_ids(hIds, 0);
    const int64_t ids_nb0 = transposed_ids ? ((int64_t) n_tok * 4) : 4;
    const int64_t ids_nb1 = transposed_ids ? 4 : ((int64_t) n_used * 4);

    const int64_t y_nb1_f = pad_y ? (int64_t) (M + 16) : (int64_t) M;
    const int64_t y_nb2_f = y_nb1_f * (int64_t) n_used + (pad_y ? 32 : 0);
    const size_t  y_elems = (size_t) n_tok * (size_t) y_nb2_f;

    uint8_t * dW = nullptr; float * dX = nullptr; int32_t * dIds = nullptr;
    float * dY_ref = nullptr; float * dY_got = nullptr;
    void * d_scr_ref = nullptr; void * d_scr_got = nullptr;
    const size_t sb_ref = ggml_cuda_aitvl_scratch_bytes(type, n_x, K);
    const size_t sb_got = ggml_cuda_aitvl_mmid_scratch_bytes(type, E, ne11, n_tok, n_used, K);
    ck(cudaMalloc(&dW, W_bytes), "mw");
    ck(cudaMalloc(&dX, hX.size() * 4), "mx");
    ck(cudaMalloc(&dIds, hIds.size() * 4), "mi");
    ck(cudaMalloc(&dY_ref, y_elems * 4), "myr");
    ck(cudaMalloc(&dY_got, y_elems * 4 + 2 * GUARD), "myg");
    ck(cudaMalloc(&d_scr_ref, sb_ref), "msr");
    ck(cudaMalloc(&d_scr_got, sb_got), "msg");
    ck(cudaMemcpy(dW, hW.data(), W_bytes, cudaMemcpyHostToDevice), "cw");
    ck(cudaMemcpy(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice), "cx");
    ck(cudaMemcpy(dIds, hIds.data(), hIds.size() * 4, cudaMemcpyHostToDevice), "ci");
    ck(cudaMemset(dY_ref, 0xFF, y_elems * 4), "fr");
    ck(cudaMemset(dY_got, 0xFF, y_elems * 4 + 2 * GUARD), "fg");

    auto run_ref = [&](cudaStream_t st) {
        switch (type) {
            case GGML_TYPE_AIT175V: ggml_cuda_ait175v_mul_mat_id_f32(dW, dX, (const uint8_t *) dIds, dY_ref, M, K, E, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_ref, sb_ref, st); break;
            case GGML_TYPE_AIT2V:   ggml_cuda_ait2v_mul_mat_id_f32  (dW, dX, (const uint8_t *) dIds, dY_ref, M, K, E, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_ref, sb_ref, st); break;
            case GGML_TYPE_AIT25V:  ggml_cuda_ait25v_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY_ref, M, K, E, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_ref, sb_ref, st); break;
            case GGML_TYPE_AIT3V:   ggml_cuda_ait3v_mul_mat_id_f32  (dW, dX, (const uint8_t *) dIds, dY_ref, M, K, E, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_ref, sb_ref, st); break;
            case GGML_TYPE_AIT35V:  ggml_cuda_ait35v_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY_ref, M, K, E, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_ref, sb_ref, st); break;
            case GGML_TYPE_AIT3V2: ggml_cuda_ait3v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY_ref, M, K, E, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_ref, sb_ref, st); break;
            case GGML_TYPE_AIT35V2: ggml_cuda_ait35v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY_ref, M, K, E, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_ref, sb_ref, st); break;
            case GGML_TYPE_AIT25V2: ggml_cuda_ait25v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY_ref, M, K, E, exp_bytes, ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_ref, sb_ref, st); break;
            default: break;
        }
    };
    float * dY_got_inner = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(dY_got) + GUARD);
    bool launched = ggml_cuda_aitvl_mmid_igemm_mul_mat_id_f32(
        type, dW, dX, (const uint8_t *) dIds, dY_got_inner, M, K, E, exp_bytes,
        ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_got, sb_got, nullptr, nullptr);
    run_ref(nullptr);
    ck(cudaDeviceSynchronize(), "sync");

    std::vector<float> hRef(y_elems), hGot(y_elems);
    std::vector<uint8_t> g_pre(GUARD), g_post(GUARD);
    ck(cudaMemcpy(hRef.data(), dY_ref, y_elems * 4, cudaMemcpyDeviceToHost), "dr");
    ck(cudaMemcpy(hGot.data(), dY_got_inner, y_elems * 4, cudaMemcpyDeviceToHost), "dg");
    ck(cudaMemcpy(g_pre.data(), dY_got, GUARD, cudaMemcpyDeviceToHost), "gp");
    ck(cudaMemcpy(g_post.data(), reinterpret_cast<uint8_t *>(dY_got_inner) + y_elems * 4, GUARD, cudaMemcpyDeviceToHost), "gq");

    bool guard_ok = true;
    for (uint8_t b : g_pre)  if (b != 0xFFu) { guard_ok = false; break; }
    for (uint8_t b : g_post) if (b != 0xFFu) { guard_ok = false; break; }

    std::vector<float> cmp_ref, cmp_got;
    cmp_ref.reserve((size_t) n_tok * n_used * M);
    cmp_got.reserve((size_t) n_tok * n_used * M);
    bool skip_zero_ok = true;
    for (int tok = 0; tok < n_tok; ++tok) {
        for (int s = 0; s < n_used; ++s) {
            const int64_t idx = transposed_ids ? ((int64_t) s * n_tok + tok) : ((int64_t) tok * n_used + s);
            const int32_t ex = hIds[(size_t) idx];
            const size_t off = (size_t) tok * (size_t) y_nb2_f + (size_t) s * (size_t) y_nb1_f;
            for (int r = 0; r < M; ++r) {
                cmp_ref.push_back(hRef[off + r]);
                cmp_got.push_back(hGot[off + r]);
                if ((ex < 0 || ex >= E) && hGot[off + r] != 0.0f) skip_zero_ok = false;
            }
        }
    }
    char label[128];
    std::snprintf(label, sizeof(label), "%s %s", name, tag);
    bool ok = launched && guard_ok && skip_zero_ok && check_err(label, cmp_got, cmp_ref);
    if (!launched)     printf("    ERROR: mmid-igemm declined launch for %s\n", label);
    if (!guard_ok)     printf("    ERROR: guard bytes corrupted for %s\n", label);
    if (!skip_zero_ok) printf("    ERROR: skipped route not exact 0.0f for %s\n", label);

    if (ok && test_graph) {
        cudaStream_t st = nullptr;
        ck(cudaStreamCreate(&st), "sc");
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t gx = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal), "bc");
        const bool gl = ggml_cuda_aitvl_mmid_igemm_mul_mat_id_f32(
            type, dW, dX, (const uint8_t *) dIds, dY_got_inner, M, K, E, exp_bytes,
            ne11, n_tok, n_used, ids_nb0, ids_nb1, y_nb1_f, y_nb2_f, d_scr_got, sb_got, nullptr, st);
        ck(cudaStreamEndCapture(st, &gr), "ec");
        ck(cudaGraphInstantiate(&gx, gr, nullptr, nullptr, 0), "gi");
        fill_ids(hIds, 777);
        for (float & v : hX) v = nd(rng);
        ck(cudaMemcpyAsync(dIds, hIds.data(), hIds.size() * 4, cudaMemcpyHostToDevice, st), "ci2");
        ck(cudaMemcpyAsync(dX, hX.data(), hX.size() * 4, cudaMemcpyHostToDevice, st), "cx2");
        ck(cudaMemsetAsync(dY_got_inner, 0xFF, y_elems * 4, st), "fg2");
        ck(cudaMemsetAsync(dY_ref, 0xFF, y_elems * 4, st), "fr2");
        ck(cudaGraphLaunch(gx, st), "gl");
        run_ref(st);
        ck(cudaStreamSynchronize(st), "ss");
        ck(cudaMemcpy(hRef.data(), dY_ref, y_elems * 4, cudaMemcpyDeviceToHost), "dr2");
        ck(cudaMemcpy(hGot.data(), dY_got_inner, y_elems * 4, cudaMemcpyDeviceToHost), "dg2");
        cmp_ref.clear(); cmp_got.clear();
        for (int tok = 0; tok < n_tok; ++tok) {
            for (int s = 0; s < n_used; ++s) {
                const size_t off = (size_t) tok * (size_t) y_nb2_f + (size_t) s * (size_t) y_nb1_f;
                for (int r = 0; r < M; ++r) { cmp_ref.push_back(hRef[off + r]); cmp_got.push_back(hGot[off + r]); }
            }
        }
        char glabel[128];
        std::snprintf(glabel, sizeof(glabel), "%s %s [CUDA graph]", name, tag);
        ok &= gl && check_err(glabel, cmp_got, cmp_ref);
        cudaGraphExecDestroy(gx); cudaGraphDestroy(gr); cudaStreamDestroy(st);
    }

    cudaFree(d_scr_ref); cudaFree(d_scr_got);
    cudaFree(dY_ref); cudaFree(dY_got);
    cudaFree(dIds); cudaFree(dX); cudaFree(dW);
    return ok;
}

static void bench_mmid_igemm_shape(enum ggml_type type, const char * name, int M, int K, int E, int n_tok, int n_used, int ne11) {
    const size_t exp_bytes = (size_t) (M / 16) * ggml_aitvl_slab_nbytes(type, K);
    const size_t W_bytes   = (size_t) E * exp_bytes;
    std::vector<uint8_t> hW(W_bytes, 0x33u);
    for (int e = 0; e < E; ++e) {
        std::vector<uint8_t> tmp(exp_bytes, 0x33u);
        init_synth_scales(type, tmp, M, K);
        std::memcpy(hW.data() + (size_t) e * exp_bytes, tmp.data(), exp_bytes);
    }
    const int64_t n_x = (int64_t) ne11 * n_tok;
    std::vector<int32_t> hIds((size_t) n_tok * n_used);
    std::mt19937 rng(0xB3E7u);
    for (int32_t & id : hIds) id = (int32_t) (rng() % (uint32_t) E);

    uint8_t * dW = nullptr; float * dX = nullptr; int32_t * dIds = nullptr; float * dY = nullptr;
    const size_t sb_ref = ggml_cuda_aitvl_scratch_bytes(type, n_x, K);
    const size_t sb_new = ggml_cuda_aitvl_mmid_scratch_bytes(type, E, ne11, n_tok, n_used, K);
    void * d_scr = nullptr;
    ck(cudaMalloc(&dW, W_bytes), "bmw");
    ck(cudaMalloc(&dX, (size_t) n_x * K * 4), "bmx");
    ck(cudaMalloc(&dIds, hIds.size() * 4), "bmi");
    ck(cudaMalloc(&dY, (size_t) n_tok * n_used * M * 4), "bmy");
    ck(cudaMalloc(&d_scr, std::max(sb_ref, sb_new)), "bms");
    ck(cudaMemcpy(dW, hW.data(), W_bytes, cudaMemcpyHostToDevice), "bcw");
    ck(cudaMemset(dX, 0x3C, (size_t) n_x * K * 4), "bfx");
    ck(cudaMemcpy(dIds, hIds.data(), hIds.size() * 4, cudaMemcpyHostToDevice), "bci");

    cudaEvent_t e0, e1; ck(cudaEventCreate(&e0), "be0"); ck(cudaEventCreate(&e1), "be1");
    auto time_fn = [&](bool use_new) -> float {
        constexpr int REPS = 20;
        for (int w = 0; w < 5; ++w) {
            if (use_new) {
                ggml_cuda_aitvl_mmid_igemm_mul_mat_id_f32(
                    type, dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes,
                    ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_new, nullptr, nullptr);
            } else {
                switch (type) {
                    case GGML_TYPE_AIT175V: ggml_cuda_ait175v_mul_mat_id_f32(dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT2V:   ggml_cuda_ait2v_mul_mat_id_f32  (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT25V:  ggml_cuda_ait25v_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT3V:   ggml_cuda_ait3v_mul_mat_id_f32  (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT35V:  ggml_cuda_ait35v_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT3V2: ggml_cuda_ait3v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT35V2: ggml_cuda_ait35v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT25V2: ggml_cuda_ait25v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    default: break;
                }
            }
        }
        ck(cudaDeviceSynchronize(), "bws");
        ck(cudaEventRecord(e0), "br0");
        for (int r = 0; r < REPS; ++r) {
            if (use_new) {
                ggml_cuda_aitvl_mmid_igemm_mul_mat_id_f32(
                    type, dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes,
                    ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_new, nullptr, nullptr);
            } else {
                switch (type) {
                    case GGML_TYPE_AIT175V: ggml_cuda_ait175v_mul_mat_id_f32(dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT2V:   ggml_cuda_ait2v_mul_mat_id_f32  (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT25V:  ggml_cuda_ait25v_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT3V:   ggml_cuda_ait3v_mul_mat_id_f32  (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT35V:  ggml_cuda_ait35v_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT3V2: ggml_cuda_ait3v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT35V2: ggml_cuda_ait35v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    case GGML_TYPE_AIT25V2: ggml_cuda_ait25v2_mul_mat_id_f32 (dW, dX, (const uint8_t *) dIds, dY, M, K, E, exp_bytes, ne11, n_tok, n_used, 4, (int64_t) n_used * 4, M, (int64_t) n_used * M, d_scr, sb_ref, nullptr); break;
                    default: break;
                }
            }
        }
        ck(cudaEventRecord(e1), "br1");
        ck(cudaEventSynchronize(e1), "brs");
        float ms = 0.0f; ck(cudaEventElapsedTime(&ms, e0, e1), "bet");
        return ms / REPS;
    };
    const float ms_old = time_fn(false);
    const float ms_new = time_fn(true);
    const double tops_new = (2.0 * (double) n_tok * n_used * M * K) / (ms_new * 1e9);
    printf("  [MMID-PERF] %-7s M=%d K=%-4d E=%-3d T=%-3d U=%d ne11=%d old=%.3fms new=%.3fms speedup=%.2fx (%.1f TOPS)\n",
           name, M, K, E, n_tok, n_used, ne11, ms_old, ms_new, ms_old / ms_new, tops_new);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_scr); cudaFree(dY); cudaFree(dIds); cudaFree(dX); cudaFree(dW);
}

int main(int argc, char ** argv) {
    const bool only_spike   = (argc > 1 && std::strcmp(argv[1], "--spike") == 0);
    const bool only_perf    = (argc > 1 && std::strcmp(argv[1], "--perf") == 0);
    const bool only_pab     = (argc > 1 && std::strcmp(argv[1], "--prefill-ab") == 0);
    const bool only_par     = (argc > 1 && std::strcmp(argv[1], "--parity-igemm") == 0);
    const bool only_mmid_ig = (argc > 1 && std::strcmp(argv[1], "--mmid-igemm") == 0);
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
        { GGML_TYPE_AIT3V2,  "AIT3V2"  },
        { GGML_TYPE_AIT35V2, "AIT35V2" },
        { GGML_TYPE_AIT25V2, "AIT25V2" },
    };
    bool ok = true;
    if (only_mmid_ig) {
        printf("=== MoE MUL_MAT_ID IGEMM Parity & Perf (enabled=%d min_avg=%d) ===\n",
               ggml_cuda_aitvl_mmid_igemm_enabled() ? 1 : 0, ggml_cuda_aitvl_mmid_igemm_min_avg());
        for (const auto & f : fmts) {
            ok &= test_mmid_igemm_case(f.t, f.n, "E32-gu-K256",   64,  256, 32,  64,  4, 1, false, false, false, false, false, false);
            ok &= test_mmid_igemm_case(f.t, f.n, "E32-gu-skip",  144,  768, 32, 128,  4, 1, true,  true,  true,  true,  true,  true);
            ok &= test_mmid_igemm_case(f.t, f.n, "E32-dn-K1792", 128, 1792, 32, 512,  4, 4, false, false, true,  false, false, false);
            ok &= test_mmid_igemm_case(f.t, f.n, "E32-gu-K2304",  64, 2304, 32, 512,  4, 1, false, false, false, false, false, true);
            ok &= test_mmid_igemm_case(f.t, f.n, "E64-multiCTA",  64,  512, 64, 512, 10, 1, false, false, true,  false, false, false);
            ok &= test_mmid_igemm_case(f.t, f.n, "E128-BN64",     64,  512,128, 512,  8, 1, false, false, false, false, false, false);
        }
        printf("\n=== LFM2.5-8B-A1B & Qwen3-30B-A3B shaped MoE pp512 benchmark ===\n");
        for (const auto & f : fmts) {
            bench_mmid_igemm_shape(f.t, f.n, 1792, 2048,  32, 512, 4, 1);
            bench_mmid_igemm_shape(f.t, f.n, 2048, 1792,  32, 512, 4, 4);
            bench_mmid_igemm_shape(f.t, f.n,  768, 2048, 128, 512, 8, 1);
        }
        printf("\nRESULT: %s\n", ok ? "ALL PASS" : "FAILURES PRESENT");
        return ok ? 0 : 1;
    }
    if (only_pab) {
        int reps = 20;
        if (argc > 2) reps = std::max(3, std::atoi(argv[2]));
        int bufs = 4;
        if (argc > 3) bufs = std::max(1, std::atoi(argv[3]));
        printf("=== Prefill A/B (onthefly_enabled=%d, min_n=%d, reps=%d, bufs=%d) ===\n",
               ggml_cuda_aitvl_igemm_onthefly_enabled() ? 1 : 0, ggml_cuda_aitvl_igemm_min_n(), reps, bufs);
        for (const auto & f : fmts) {
            bench_prefill_shapes(f.t, f.n, 6656, 19968, reps, bufs);
            bench_prefill_shapes(f.t, f.n, 4096, 14336, reps, bufs);
        }
        return 0;
    }
    if (only_par) {
        printf("=== IGEMM On-the-Fly Parity & Edge Suite (onthefly_enabled=%d) ===\n",
               ggml_cuda_aitvl_igemm_onthefly_enabled() ? 1 : 0);
        for (const auto & f : fmts) {
            ok &= test_igemm_edge(f.t, f.n,  16,   256,   1);     // raw launcher N=1, partial M-tile, min K (nk=2)
            ok &= test_igemm_edge(f.t, f.n,  64,   256, 128, 32); // min K (nk=2), partial M-tile, padded ldy
            ok &= test_igemm_edge(f.t, f.n, 144,   768, 129, 16); // multi M-tile partial tail, R=256, partial N-tile (>BN)
            ok &= test_igemm_edge(f.t, f.n, 128,  1536, 256);     // R=512, 2 N-tiles (evict_normal)
            ok &= test_igemm_edge(f.t, f.n,  64,  2304, 130);     // n_seg=2 boundary, R=256, partial N-tile
            ok &= test_igemm_edge(f.t, f.n,  16, 12288, 255);     // X = 11.95 MiB (below 12 MiB threshold)
            ok &= test_igemm_edge(f.t, f.n,  16, 12288, 256);     // X = 12.00 MiB (at 12 MiB threshold -> ld.global.cs)
            ok &= test_igemm_edge(f.t, f.n,  16, 12288, 257);     // X = 12.05 MiB (above 12 MiB threshold -> ld.global.cs)
            ok &= test_igemm_edge(f.t, f.n,  16, 19968, 128);     // production K=19968, 10 distinct AIT25V segments
            ok &= test_format(f.t, f.n, 768,  true);
            ok &= test_format(f.t, f.n, 1536, true);
            if (f.t == GGML_TYPE_AIT25V) ok &= test_format(f.t, f.n, 2304, true);
        }
        printf("\nRESULT: %s\n", ok ? "ALL PASS" : "FAILURES PRESENT");
        return ok ? 0 : 1;
    }
    if (!only_spike && !only_perf) {
        for (const auto & f : fmts) {
            ok &= test_format(f.t, f.n, 768,  true); // R=256 (Nano up-proj width!)
            ok &= test_format(f.t, f.n, 1536, true); // R=512
            if (f.t == GGML_TYPE_AIT25V) ok &= test_format(f.t, f.n, 2304, true); // n_seg=2 boundary!
            ok &= test_igemm_edge(f.t, f.n,  64,   256, 128); // min K (nk=2), partial M-tile, single N-tile
            ok &= test_igemm_edge(f.t, f.n, 144,   768, 129); // multi M-tile partial tail, R=256, partial N-tile
            ok &= test_igemm_edge(f.t, f.n,  16, 12288, 256); // X = 12.0 MiB (ld.global.cs EVICT_X=true!)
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
