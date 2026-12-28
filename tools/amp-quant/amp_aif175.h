#pragma once
// AIF175_U2 (1.78125 bpw) trellis matrix encoder: Ampere CUDA fast path with pure-CPU reference fallback.
#include "ggml.h"
#include "ggml-ai4-decode.h"
#include "../../ggml/src/ggml-aif175.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

namespace amp {

struct Aif175Stats {
    double  min_cos     = 1.0; // over slabs 0, mid, last (matches ai4_v3_verify_dequant_cpu sample)
    double  min_cos_all = 1.0; // over every slab
    int64_t nans        = 0;
    double  elapsed_ms  = 0.0;
    bool    used_cuda   = false;
};

// Verify encoded AIF175_U2 matrix via reference CPU slab dequantizer (multi-threaded).
inline bool aif175_verify_matrix_cpu(const float * w, int64_t M, int64_t K, const uint8_t * encoded, size_t nbytes,
                                     Aif175Stats * stats) {
    if (!w || !encoded || M <= 0 || K <= 0 || M % 16 != 0 || K % 512 != 0) return false;
    const int64_t n_slabs = M / 16;
    const size_t  sb      = (size_t) (K / 512) * AIF175_BLOCK_BYTES;
    if (nbytes != (size_t) n_slabs * sb) return false;
    std::vector<double>  cos((size_t) n_slabs, 1.0);
    std::atomic<int64_t> next{0}, nans{0};
    auto work = [&]() {
        std::vector<float> rec((size_t) (16 * K));
        for (int64_t s = next++; s < n_slabs; s = next++) {
            const float *   src = w + (size_t) s * 16 * (size_t) K;
            const uint8_t * dst = encoded + (size_t) s * sb;
            aif175_dequantize_slab(dst, rec.data(), K);
            double ab = 0.0, aa = 0.0, bb = 0.0;
            for (size_t i = 0; i < rec.size(); ++i) {
                if (!std::isfinite(rec[i])) { nans++; continue; }
                ab += (double) src[i] * rec[i];
                aa += (double) src[i] * src[i];
                bb += (double) rec[i] * rec[i];
            }
            if (aa > 0.0) cos[(size_t) s] = bb > 0.0 ? ab / std::sqrt(aa * bb) : 0.0;
        }
    };
    const char * env = std::getenv("OMP_NUM_THREADS");
    int n_threads = env ? std::atoi(env) : (int) std::thread::hardware_concurrency();
    n_threads = (int) std::max<int64_t>(1, std::min<int64_t>(n_threads, n_slabs));
    std::vector<std::thread> pool;
    for (int i = 1; i < n_threads; ++i) pool.emplace_back(work);
    work();
    for (auto & t : pool) t.join();
    if (stats) {
        stats->nans        = nans.load();
        stats->min_cos     = std::min({ cos[0], cos[(size_t) (n_slabs / 2)], cos[(size_t) (n_slabs - 1)] });
        stats->min_cos_all = *std::min_element(cos.begin(), cos.end());
    }
    return nans.load() == 0;
}

// Reference pure-CPU AIF175_U2 matrix encoder (one 16-row slab per thread) with optional cosine verification.
// w: M x K row-major; out: exactly (M/16)*(K/512)*AIF175_BLOCK_BYTES bytes.
inline bool aif175_encode_matrix_cpu(const float * w, int64_t M, int64_t K, uint8_t * out, size_t nbytes,
                                     Aif175Stats * stats = nullptr) {
    if (!w || !out || M <= 0 || K <= 0 || M % 16 != 0 || K % 512 != 0) return false;
    const int64_t n_slabs = M / 16;
    const size_t  sb      = (size_t) (K / 512) * AIF175_BLOCK_BYTES;
    if (nbytes != (size_t) n_slabs * sb) return false;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<uint8_t> tmp(nbytes);
    std::atomic<int64_t> next{0};
    std::atomic<bool>    ok{true};
    auto work = [&]() {
        for (int64_t s = next++; s < n_slabs; s = next++) {
            const float * src = w + (size_t) s * 16 * (size_t) K;
            uint8_t *     dst = tmp.data() + (size_t) s * sb;
            if (!ggml_aif175_quantize_slab(src, K, dst, sb)) {
                ok = false;
            }
        }
    };
    const char * env = std::getenv("OMP_NUM_THREADS");
    int n_threads = env ? std::atoi(env) : (int) std::thread::hardware_concurrency();
    n_threads = (int) std::max<int64_t>(1, std::min<int64_t>(n_threads, n_slabs));
    std::vector<std::thread> pool;
    for (int i = 1; i < n_threads; ++i) pool.emplace_back(work);
    work();
    for (auto & t : pool) t.join();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (!ok.load()) return false;
    Aif175Stats st;
    if (!aif175_verify_matrix_cpu(w, M, K, tmp.data(), nbytes, &st)) return false;
    std::memcpy(out, tmp.data(), nbytes);
    if (stats) {
        *stats            = st;
        stats->elapsed_ms = ms;
        stats->used_cuda  = false;
    }
    return true;
}

#ifdef GGML_USE_CUDA
// Fast Ampere (sm_86) CUDA AIF175_U2 trellis encoder (defined in amp_aif175_cuda.cu).
// Returns false if input is invalid, non-finite, or no CUDA device / error occurred (leaving `out` untouched).
bool aif175_encode_matrix_cuda(const float * w, int64_t M, int64_t K, uint8_t * out, size_t nbytes,
                               Aif175Stats * stats = nullptr);
bool aif175_cuda_available();
#endif

// Default entry point: uses CUDA when built with GGML_USE_CUDA and a GPU is available (override with AMP_AIF175_CPU=1).
inline bool aif175_encode_matrix(const float * w, int64_t M, int64_t K, uint8_t * out, size_t nbytes,
                                 Aif175Stats * stats = nullptr) {
#ifdef GGML_USE_CUDA
    const char * force_cpu = std::getenv("AMP_AIF175_CPU");
    const bool use_gpu = !(force_cpu && std::strcmp(force_cpu, "1") == 0) && aif175_cuda_available();
    if (use_gpu) {
        return aif175_encode_matrix_cuda(w, M, K, out, nbytes, stats);
    }
#endif
    return aif175_encode_matrix_cpu(w, M, K, out, nbytes, stats);
}

} // namespace amp
