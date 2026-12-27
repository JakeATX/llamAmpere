// bench-ampint-hilo: parity and throughput for the AmpInt HiLo v1 Ampere kernels (ggml/src/ggml-cuda/ampint-hilo.cu).
//
//   bench-ampint-hilo [--parity-only | --bench-only]
//
// Parity encodes real weight pools with the repo GPU encoders and checks every case against an FP32 reference built
// from the CPU original-basis dequant, and against separate single-tier runs. Throughput times the fused kernel
// against single-format runs, the naive 2-pass split and the byte-weighted theory t_prep + f_hi * t_hi + f_lo * t_lo.
// Exit code is non-zero on any parity failure.

#include "ai4_v3_encode.h"
#include "ait5v_encode.h"
#include "ggml-ai4-decode.h"
#include "ggml.h"
#include "ggml-cuda/ampint-hilo.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

extern void ggml_cuda_ait5v_mul_mat_raw(
        const uint8_t * W, const int8_t * Xq, const float * Xd, const float * Xs,
        float * Y, int64_t M, int64_t N, int64_t K, int64_t ldy,
        int mode, cudaStream_t stream);

#define CK(x) check_cuda((x), #x, __LINE__)

static void check_cuda(cudaError_t err, const char * expr, int line) {
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error at line %d: %s: %s\n", line, expr, cudaGetErrorString(err));
        std::exit(3);
    }
}

static const ggml_type k_types[5] = {
    GGML_TYPE_AI65NL, GGML_TYPE_AIT5V_U2_512, GGML_TYPE_AIT4_U2_512, GGML_TYPE_AIT3_U2_512, GGML_TYPE_AIT2_U2_512,
};
static const char * k_names[5] = { "AI65NL", "AIT5V", "AIT4", "AIT3", "AIT2" };
static const int64_t k_blk[5] = { 6784, 5152, 4128, 3104, 2080 };
static const double k_bpw[5] = { 6.625, 5.03125, 4.03125, 3.03125, 2.03125 };

enum { F_AI65NL = 0, F_AIT5V = 1, F_AIT4 = 2, F_AIT3 = 3, F_AIT2 = 4 };

static int64_t slab_bytes(int f, int64_t K) {
    return (K / 512) * k_blk[f];
}

static int g_fail = 0;
static int g_cases = 0;

#if defined(__GNUC__) || defined(__clang__)
static void verdict(bool ok, const char * fmt, ...) __attribute__((format(printf, 2, 3)));
#endif
static void verdict(bool ok, const char * fmt, ...) {
    ++g_cases;
    if (!ok) {
        ++g_fail;
    }
    char buf[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", buf);
}

// ---------------------------------------------------------------------------------------------------------------------
// device helpers
// ---------------------------------------------------------------------------------------------------------------------

// FP32 reference: Y[n * ldy + r] = sum_k W[r, k] * X[n, k] (double accumulation), one warp per (r, n)
static __global__ void k_ref_gemm(const float * W, const float * X, float * Y, int64_t ldy, int M, int N, int K) {
    const int64_t w = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (w >= (int64_t) M * N) {
        return;
    }
    const int r = (int) (w % M);
    const int n = (int) (w / M);
    double acc = 0.0;
    for (int k = lane; k < K; k += 32) {
        acc += (double) W[(int64_t) r * K + k] * (double) X[(int64_t) n * K + k];
    }
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, o);
    }
    if (lane == 0) {
        Y[(int64_t) n * ldy + r] = (float) acc;
    }
}

static __global__ void k_scatter(const float * Yh, int M_hi, const float * Yl, int M_lo, const int32_t * perm,
        float * Y, int64_t ldy, int N) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int M = M_hi + M_lo;
    if (i >= (int64_t) M * N) {
        return;
    }
    const int p = (int) (i % M);
    const int n = (int) (i / M);
    const int r = perm[p];
    if (r >= 0) {
        Y[(int64_t) n * ldy + r] = p < M_hi ? Yh[(int64_t) n * M_hi + p] : Yl[(int64_t) n * M_lo + (p - M_hi)];
    }
}

static __global__ void k_fill_rand(uint32_t * p, int64_t n, uint32_t seed) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x) {
        uint32_t x = (uint32_t) i * 0x9E3779B1u ^ seed;
        x ^= x >> 16; x *= 0x7FEB352Du; x ^= x >> 15; x *= 0x846CA68Bu; x ^= x >> 16;
        p[i] = x;
    }
}

// valid FP16 row scales (0.0078125) for every block of a random-byte weight buffer
static __global__ void k_set_scales(uint8_t * W, int64_t n_blocks, int64_t blk_bytes, int is_ai65) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) {
        return;
    }
    uint8_t * bp = W + b * blk_bytes;
    if (is_ai65) {
        for (int u = 0; u < 4; ++u) {
            uint16_t * d = reinterpret_cast<uint16_t *>(bp + u * 1696 + ((u & 1) ? 0 : 1664));
            for (int r = 0; r < 16; ++r) d[r] = 0x2000;
        }
    } else {
        uint16_t * d = reinterpret_cast<uint16_t *>(bp);
        for (int r = 0; r < 16; ++r) d[r] = 0x2000;
    }
}

template <typename T>
static T * dalloc(size_t n) {
    T * p = nullptr;
    CK(cudaMalloc(&p, std::max<size_t>(n, 1) * sizeof(T)));
    return p;
}

template <typename T>
static T * dupload(const std::vector<T> & v) {
    T * p = dalloc<T>(v.size());
    CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

template <typename T>
static std::vector<T> ddownload(const T * p, size_t n) {
    std::vector<T> v(n);
    CK(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
}

struct act_buf {
    int8_t * xq = nullptr;
    float  * xd = nullptr;
    float  * xs = nullptr;
    int64_t  n  = 0;
    int64_t  K  = 0;
    void alloc(int64_t n_, int64_t K_) {
        n = n_; K = K_;
        xq = dalloc<int8_t>((size_t) (n * K));
        xd = dalloc<float>((size_t) (n * (K / 256)));
        xs = dalloc<float>((size_t) (n * (K / 256)));
    }
    void release() {
        cudaFree(xq); cudaFree(xd); cudaFree(xs);
        xq = nullptr; xd = nullptr; xs = nullptr;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// parity
// ---------------------------------------------------------------------------------------------------------------------

constexpr int64_t PK    = 1024;
constexpr int64_t PROWS = 2048;
constexpr float   SENT  = 777.25f;

struct pool {
    int f;
    std::vector<uint8_t> enc;
    std::vector<float>   deq;   // [PROWS, PK] original basis
    uint8_t * d_enc = nullptr;
};

static pool g_pool[5];

static bool build_pools() {
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    ai4_v3_encode_opts opts;
    opts.use_ldlq = false;
    for (int f = 0; f < 5; ++f) {
        std::vector<float> W((size_t) (PROWS * PK));
        for (int64_t r = 0; r < PROWS; ++r) {
            const float rs = 0.03f * (0.5f + (float) ((r * 37) % 23) / 22.0f);
            for (int64_t k = 0; k < PK; ++k) W[(size_t) (r * PK + k)] = rs * nd(rng);
        }
        pool & P = g_pool[f];
        P.f = f;
        const size_t nb = ai4_v3_tensor_nbytes(k_types[f], PROWS, PK);
        if (nb != (size_t) (PROWS / 16 * slab_bytes(f, PK))) {
            fprintf(stderr, "FAIL: %s tensor bytes %zu != layout %lld\n", k_names[f], nb, (long long) (PROWS / 16 * slab_bytes(f, PK)));
            return false;
        }
        P.enc.assign(nb, 0);
        float ms = 0.0f;
        int rc;
        if (f == F_AIT5V) {
            rc = ait5v_cuda_encode_tensor_ex(W.data(), PROWS, PK, nullptr, nullptr, opts, P.enc.data(), nb, &ms, 512, 1);
        } else {
            rc = ai4_v3_cuda_encode_tensor_ex(k_types[f], W.data(), PROWS, PK, nullptr, nullptr, opts, P.enc.data(), nb, &ms);
        }
        if (rc != 0) {
            fprintf(stderr, "FAIL: encode %s rc=%d\n", k_names[f], rc);
            return false;
        }
        P.deq.assign((size_t) (PROWS * PK), 0.0f);
        double num = 0.0, den = 0.0;
        for (int64_t g = 0; g < PROWS / 16; ++g) {
            if (!ggml_ai4_dequantize_slab(k_types[f], P.enc.data(), PK, g, P.deq.data() + (size_t) (g * 16 * PK))) {
                fprintf(stderr, "FAIL: dequant %s slab %lld\n", k_names[f], (long long) g);
                return false;
            }
        }
        for (size_t i = 0; i < W.size(); ++i) {
            const double d = (double) W[i] - (double) P.deq[i];
            num += d * d;
            den += (double) W[i] * W[i];
        }
        P.d_enc = dupload(P.enc);
        printf("  pool %-6s %lldx%lld encoded in %.1f ms, codec rel_mse %.5f\n", k_names[f], (long long) PROWS, (long long) PK, ms, num / den);
    }
    return true;
}

static std::vector<float> make_x(int64_t n, int64_t K, bool positive, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) (n * K));
    for (float & v : x) v = positive ? 2.5f + 0.02f * nd(rng) : nd(rng);
    return x;
}

enum perm_mode { PERM_SHUFFLED, PERM_SORTED, PERM_PADDED };

// packed -> logical map: hi rows [0, M_hi), lo rows [M_hi, M_packed), n_pad trailing -1 sentinels at the end of lo
static std::vector<int32_t> make_perm(int64_t M_hi, int64_t M_lo, int64_t n_pad, bool sorted, uint32_t seed) {
    const int64_t Mp = M_hi + M_lo, Ml = Mp - n_pad;
    std::vector<int32_t> ids((size_t) Ml);
    std::iota(ids.begin(), ids.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(ids.begin(), ids.end(), rng);
    std::vector<int32_t> perm((size_t) Mp, -1);
    for (int64_t p = 0; p < Ml; ++p) perm[(size_t) p] = ids[(size_t) p];
    if (sorted) {
        std::sort(perm.begin(), perm.begin() + M_hi);
        std::sort(perm.begin() + M_hi, perm.begin() + Ml);
    }
    return perm;
}

static void rel_l2_and_maxdiff(const std::vector<float> & a, const std::vector<float> & b, int64_t N, int64_t ldy,
        int64_t M, double & rel, double & maxd) {
    double num = 0.0, den = 0.0;
    maxd = 0.0;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t r = 0; r < M; ++r) {
            const double x = a[(size_t) (n * ldy + r)], y = b[(size_t) (n * ldy + r)];
            num += (x - y) * (x - y);
            den += y * y;
            maxd = std::max(maxd, std::fabs(x - y));
        }
    }
    rel = std::sqrt(num / std::max(den, 1e-30));
}

// dense case: hi rows from pool fh (rows [0, M_hi)), lo rows from pool fl (rows [0, M_lo)), K = PK
static void dense_case(const char * tag, int fh, int fl, int64_t M_hi, int64_t M_lo, const std::vector<int32_t> & perm,
        int64_t M_logical, int64_t N, bool positive) {
    const int64_t K = PK, Mp = M_hi + M_lo, ldy = M_logical + 7;
    const std::vector<float> x = make_x(N, K, positive, (uint32_t) (N * 131 + fh * 7 + fl));

    // logical-order FP32 weights
    std::vector<float> Wlog((size_t) (M_logical * K), 0.0f);
    for (int64_t p = 0; p < Mp; ++p) {
        const int32_t r = perm[(size_t) p];
        if (r < 0) continue;
        const float * src = p < M_hi ? g_pool[fh].deq.data() + (size_t) (p * K) : g_pool[fl].deq.data() + (size_t) ((p - M_hi) * K);
        std::memcpy(Wlog.data() + (size_t) (r * K), src, (size_t) K * sizeof(float));
    }

    float * d_x = dupload(x);
    float * d_W = dupload(Wlog);
    int32_t * d_perm = dupload(perm);
    float * d_Yref = dalloc<float>((size_t) (N * ldy));
    float * d_Y = dalloc<float>((size_t) (N * ldy));
    float * d_Yh = dalloc<float>((size_t) (N * std::max<int64_t>(M_hi, 1)));
    float * d_Yl = dalloc<float>((size_t) (N * std::max<int64_t>(M_lo, 1)));
    act_buf a;
    a.alloc(N, K);

    const int64_t warps = M_logical * N;
    k_ref_gemm<<<(unsigned) ((warps * 32 + 255) / 256), 256>>>(d_W, d_x, d_Yref, ldy, (int) M_logical, (int) N, (int) K);
    CK(cudaGetLastError());

    std::vector<float> sent((size_t) (N * ldy), SENT);
    CK(cudaMemcpy(d_Y, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice));
    ggml_cuda_ampint_hilo_prep_q8(d_x, N, K, a.xq, a.xd, a.xs, nullptr);
    ggml_cuda_ampint_hilo_mul_mat_raw(k_types[fh], g_pool[fh].d_enc, M_hi, k_types[fl], g_pool[fl].d_enc, M_lo, d_perm,
                                      a.xq, a.xd, a.xs, d_Y, N, K, ldy, nullptr);
    // separate single-tier runs, identity output
    ggml_cuda_ampint_hilo_mul_mat_raw(k_types[fh], g_pool[fh].d_enc, M_hi, k_types[fh], nullptr, 0, nullptr,
                                      a.xq, a.xd, a.xs, d_Yh, N, K, M_hi, nullptr);
    ggml_cuda_ampint_hilo_mul_mat_raw(k_types[fl], g_pool[fl].d_enc, M_lo, k_types[fl], nullptr, 0, nullptr,
                                      a.xq, a.xd, a.xs, d_Yl, N, K, M_lo, nullptr);
    CK(cudaDeviceSynchronize());

    const std::vector<float> Y    = ddownload(d_Y, (size_t) (N * ldy));
    const std::vector<float> Yref = ddownload(d_Yref, (size_t) (N * ldy));
    const std::vector<float> Yh   = ddownload(d_Yh, (size_t) (N * M_hi));
    const std::vector<float> Yl   = ddownload(d_Yl, (size_t) (N * M_lo));

    std::vector<float> Ysep((size_t) (N * ldy), 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t p = 0; p < Mp; ++p) {
            const int32_t r = perm[(size_t) p];
            if (r >= 0) Ysep[(size_t) (n * ldy + r)] = p < M_hi ? Yh[(size_t) (n * M_hi + p)] : Yl[(size_t) (n * M_lo + p - M_hi)];
        }
    }

    int64_t guard_bad = 0, unwritten = 0, nonfinite = 0;
    for (int64_t n = 0; n < N; ++n) {
        for (int64_t r = 0; r < ldy; ++r) {
            const float v = Y[(size_t) (n * ldy + r)];
            if (r >= M_logical) {
                guard_bad += v != SENT;
            } else {
                unwritten += v == SENT;
                nonfinite += !std::isfinite(v);
            }
        }
    }
    double rel = 0.0, maxd_ref = 0.0, rel_sep = 0.0, maxd_sep = 0.0;
    rel_l2_and_maxdiff(Y, Yref, N, ldy, M_logical, rel, maxd_ref);
    rel_l2_and_maxdiff(Y, Ysep, N, ldy, M_logical, rel_sep, maxd_sep);
    const bool ok = guard_bad == 0 && unwritten == 0 && nonfinite == 0 && rel <= 0.015 && maxd_sep <= 1e-4;
    verdict(ok, "dense %-14s hi=%-6s lo=%-6s M=%lld+%lld log=%lld N=%-3lld rel_L2=%.5f sep_maxdiff=%.2e guard_bad=%lld unwritten=%lld nonfinite=%lld",
            tag, k_names[fh], k_names[fl], (long long) M_hi, (long long) M_lo, (long long) M_logical, (long long) N, rel, maxd_sep,
            (long long) guard_bad, (long long) unwritten, (long long) nonfinite);

    a.release();
    cudaFree(d_x); cudaFree(d_W); cudaFree(d_perm); cudaFree(d_Yref); cudaFree(d_Y); cudaFree(d_Yh); cudaFree(d_Yl);
}

static void moe_case(int fh, int fl, int64_t T, bool ne11_full, bool per_expert) {
    const int64_t E = 6, n_used = 2, K = PK, M_hi = 128, M_lo = 128, Mp = M_hi + M_lo, n_pad = 3, Ml = Mp - n_pad;
    const int64_t ne11 = ne11_full ? n_used : 1, n_in = ne11 * T;
    const int64_t ldy1 = Ml + 7, ldy2 = ldy1 * n_used;

    std::mt19937 rng((uint32_t) (T * 1000 + fh * 10 + fl + (ne11_full ? 7 : 0) + (per_expert ? 99 : 0)));
    std::vector<int32_t> ids((size_t) (n_used * T));
    for (int64_t t = 0; t < T; ++t) {
        const int32_t e0 = (int32_t) (rng() % E);
        int32_t e1 = (int32_t) (rng() % (E - 1));
        e1 += e1 >= e0;
        ids[(size_t) (t * n_used + 0)] = (t % 4 == 2) ? -1 : e0;
        ids[(size_t) (t * n_used + 1)] = (t % 3 == 1 || T == 1) ? -1 : e1;
    }
    const int64_t n_perm = per_expert ? E : 1;
    std::vector<int32_t> perm;
    for (int64_t e = 0; e < n_perm; ++e) {
        const std::vector<int32_t> pe = make_perm(M_hi, M_lo, n_pad, false, (uint32_t) (55 + e * 3 + T));
        perm.insert(perm.end(), pe.begin(), pe.end());
    }
    const std::vector<float> x = make_x(n_in, K, false, (uint32_t) (T * 17 + ne11));

    // expert e uses pool rows [e * M_t, (e + 1) * M_t) of each tier
    const int64_t nb02_hi = (M_hi / 16) * slab_bytes(fh, K);
    const int64_t nb02_lo = (M_lo / 16) * slab_bytes(fl, K);

    float * d_x = dupload(x);
    int32_t * d_ids = dupload(ids);
    int32_t * d_perm = dupload(perm);
    float * d_Y = dalloc<float>((size_t) (ldy2 * T));
    std::vector<float> sent((size_t) (ldy2 * T), SENT);
    CK(cudaMemcpy(d_Y, sent.data(), sent.size() * sizeof(float), cudaMemcpyHostToDevice));
    act_buf a;
    a.alloc(n_in, K);
    const size_t scr_b = ggml_cuda_ampint_hilo_id_scratch_bytes(E, n_used, T);
    uint8_t * d_scr = scr_b ? dalloc<uint8_t>(scr_b) : nullptr;

    ggml_cuda_ampint_hilo_prep_q8(d_x, n_in, K, a.xq, a.xd, a.xs, nullptr);
    ggml_cuda_ampint_hilo_mul_mat_id_raw(k_types[fh], g_pool[fh].d_enc, M_hi, nb02_hi, k_types[fl], g_pool[fl].d_enc, M_lo, nb02_lo,
                                         d_perm, per_expert ? Mp : 0, Ml, d_ids, 4, 4 * n_used, E, n_used, T, ne11,
                                         a.xq, a.xd, a.xs, d_Y, ldy1, ldy2, K, d_scr, nullptr);
    CK(cudaDeviceSynchronize());
    const std::vector<float> Y = ddownload(d_Y, (size_t) (ldy2 * T));

    double num = 0.0, den = 0.0;
    int64_t skip_bad = 0, guard_bad = 0, unwritten = 0, n_skip = 0;
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t s = 0; s < n_used; ++s) {
            const int32_t e = ids[(size_t) (t * n_used + s)];
            const float * y = Y.data() + (size_t) (s * ldy1 + t * ldy2);
            for (int64_t r = Ml; r < ldy1; ++r) guard_bad += y[r] != SENT;
            if (e < 0) {
                ++n_skip;
                for (int64_t r = 0; r < Ml; ++r) skip_bad += !(y[r] == 0.0f && !std::signbit(y[r]));
                continue;
            }
            const float * xr = x.data() + (size_t) ((ne11 == 1 ? t : t * ne11 + s) * K);
            const int32_t * pe = perm.data() + (size_t) (per_expert ? e * Mp : 0);
            for (int64_t p = 0; p < Mp; ++p) {
                const int32_t r = pe[p];
                if (r < 0) continue;
                const float * w = p < M_hi ? g_pool[fh].deq.data() + (size_t) ((e * M_hi + p) * K)
                                           : g_pool[fl].deq.data() + (size_t) ((e * M_lo + p - M_hi) * K);
                double acc = 0.0;
                for (int64_t k = 0; k < K; ++k) acc += (double) w[k] * xr[k];
                const double d = (double) y[r] - acc;
                num += d * d;
                den += acc * acc;
                unwritten += y[r] == SENT;
            }
        }
    }
    const double rel = std::sqrt(num / std::max(den, 1e-30));
    const bool ok = skip_bad == 0 && guard_bad == 0 && unwritten == 0 && rel <= 0.015 && n_skip > 0;
    verdict(ok, "moe   hi=%-6s lo=%-6s E=%lld n_used=%lld T=%lld ne11=%lld perm=%-10s rel_L2=%.5f skipped=%lld skip_bad=%lld guard_bad=%lld unwritten=%lld",
            k_names[fh], k_names[fl], (long long) E, (long long) n_used, (long long) T, (long long) ne11, per_expert ? "per-expert" : "shared",
            rel, (long long) n_skip, (long long) skip_bad, (long long) guard_bad, (long long) unwritten);

    a.release();
    cudaFree(d_x); cudaFree(d_ids); cudaFree(d_perm); cudaFree(d_Y);
    if (d_scr) cudaFree(d_scr);
}

static void run_parity() {
    printf("\n== parity: encoding pools ==\n");
    if (!build_pools()) {
        ++g_fail;
        return;
    }

    const int pairs[7][2] = {
        { F_AI65NL, F_AIT5V }, { F_AIT5V, F_AI65NL }, { F_AIT5V, F_AIT4 }, { F_AIT4, F_AIT3 },
        { F_AIT3, F_AIT2 }, { F_AIT4, F_AIT2 }, { F_AI65NL, F_AIT2 },
    };
    const int64_t Ns[6] = { 1, 2, 8, 16, 64, 256 };
    const int64_t M_hi = 256, M_lo = 512, n_pad = 5;

    printf("\n== parity: dense ==\n");
    for (const auto & pr : pairs) {
        for (int64_t N : Ns) {
            const std::vector<int32_t> p_shuf = make_perm(M_hi, M_lo, 0, false, (uint32_t) (N + 1));
            const std::vector<int32_t> p_sort = make_perm(M_hi, M_lo, 0, true, (uint32_t) (N + 2));
            const std::vector<int32_t> p_pad  = make_perm(M_hi, M_lo, n_pad, false, (uint32_t) (N + 3));
            dense_case("shuffled", pr[0], pr[1], M_hi, M_lo, p_shuf, M_hi + M_lo, N, false);
            dense_case("sorted-tiers", pr[0], pr[1], M_hi, M_lo, p_sort, M_hi + M_lo, N, false);
            dense_case("padded-5", pr[0], pr[1], M_hi, M_lo, p_pad, M_hi + M_lo - n_pad, N, false);
            dense_case("positive-x", pr[0], pr[1], M_hi, M_lo, p_shuf, M_hi + M_lo, N, true);
        }
    }

    printf("\n== parity: MoE (MUL_MAT_ID) ==\n");
    for (const auto & pr : pairs) {
        for (int64_t T : { 1, 4, 8, 64 }) {   // T = 64: 128 routes > 16 per expert, grouped 64 x 128 tile path
            for (bool ne11_full : { false, true }) {
                for (bool per_expert : { false, true }) {
                    moe_case(pr[0], pr[1], T, ne11_full, per_expert);
                }
            }
        }
    }

    printf("\n== parity: lm_head (AI65NL hot 512 + AIT2 cold 1552, M_logical 2051, frequency-ordered perm) ==\n");
    {
        const int64_t H = 512, L = 1552, Ml = 2051;
        std::vector<int32_t> by_freq((size_t) Ml);
        std::iota(by_freq.begin(), by_freq.end(), 0);
        std::mt19937 rng(7u);
        std::shuffle(by_freq.begin(), by_freq.end(), rng);   // token ids in descending frequency
        std::vector<int32_t> perm((size_t) (H + L), -1);
        for (int64_t p = 0; p < Ml; ++p) perm[(size_t) p] = by_freq[(size_t) p];
        for (int64_t N : { 1, 8, 64 }) {
            dense_case("lm_head", F_AI65NL, F_AIT2, H, L, perm, Ml, N, false);
        }

        std::vector<int32_t> inv((size_t) Ml);
        bool ok = amp_hilo_invert_perm(perm.data(), H + L, Ml, inv.data());
        int64_t bad = 0;
        for (int64_t r = 0; r < Ml; ++r) bad += !(inv[(size_t) r] >= 0 && perm[(size_t) inv[(size_t) r]] == r);
        std::vector<int32_t> dup = perm;
        dup[1] = dup[0];
        const bool rej_dup = !amp_hilo_invert_perm(dup.data(), H + L, Ml, inv.data());
        std::vector<int32_t> extra = perm;
        extra[0] = -1;
        const bool rej_sent = !amp_hilo_invert_perm(extra.data(), H + L, Ml, inv.data());
        verdict(ok && bad == 0 && rej_dup && rej_sent, "invert_perm round trip M_packed=%lld M_logical=%lld bad=%lld rejects_dup=%d rejects_bad_sentinels=%d",
                (long long) (H + L), (long long) Ml, (long long) bad, (int) rej_dup, (int) rej_sent);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// throughput
// ---------------------------------------------------------------------------------------------------------------------

constexpr int WARMUP = 3;
constexpr int ITERS  = 20;

template <typename F>
static double time_us(F && fn) {
    for (int i = 0; i < WARMUP; ++i) fn();
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0));
    for (int i = 0; i < ITERS; ++i) fn();
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    CK(cudaGetLastError());
    return 1000.0 * ms / ITERS;
}

static uint8_t * rand_weights(int f, int64_t M, int64_t K, int64_t E, uint32_t seed) {
    const int64_t bytes = E * (M / 16) * slab_bytes(f, K);
    uint8_t * d = dalloc<uint8_t>((size_t) bytes);
    k_fill_rand<<<1024, 256>>>(reinterpret_cast<uint32_t *>(d), bytes / 4, seed);
    const int64_t n_blocks = bytes / k_blk[f];
    k_set_scales<<<(unsigned) ((n_blocks + 255) / 256), 256>>>(d, n_blocks, k_blk[f], f == F_AI65NL);
    CK(cudaGetLastError());
    return d;
}

static void print_row(const char * shape, int64_t N, const char * label, double us, double wbytes) {
    printf("  %-14s N=%-4lld %-40s %9.1f us  %7.1f GB/s\n", shape, (long long) N, label, us, wbytes / (us * 1e3));
}

// split of M rows: hi tier fh takes frac_hi of the rows (16-aligned), lo tier fl the rest
static void bench_split(const char * shape, const char * name, int fh, int fl, int64_t M_hi, int64_t M, int64_t K, int64_t N,
        uint8_t * d_wh, uint8_t * d_wl, double t_prep, double t_hi_full, double t_lo_full, const act_buf & a, const float * d_x,
        float * d_Y, float * d_Yh, float * d_Yl, int32_t * d_perm, act_buf & a2) {
    const int64_t M_lo = M - M_hi;
    const double f_hi = (double) M_hi / (double) M, f_lo = 1.0 - f_hi;
    const double wbytes = (double) M_hi * K * k_bpw[fh] / 8.0 + (double) M_lo * K * k_bpw[fl] / 8.0;
    const double bpw = (f_hi * k_bpw[fh] + f_lo * k_bpw[fl]);

    const double t_kern = time_us([&] {
        ggml_cuda_ampint_hilo_mul_mat_raw(k_types[fh], d_wh, M_hi, k_types[fl], d_wl, M_lo, d_perm, a.xq, a.xd, a.xs, d_Y, N, K, M, nullptr);
    });
    const double t_fused = time_us([&] {
        ggml_cuda_ampint_hilo_prep_q8(d_x, N, K, a.xq, a.xd, a.xs, nullptr);
        ggml_cuda_ampint_hilo_mul_mat_raw(k_types[fh], d_wh, M_hi, k_types[fl], d_wl, M_lo, d_perm, a.xq, a.xd, a.xs, d_Y, N, K, M, nullptr);
    });
    const double t_naive = time_us([&] {
        ggml_cuda_ampint_hilo_prep_q8(d_x, N, K, a.xq, a.xd, a.xs, nullptr);
        ggml_cuda_ampint_hilo_mul_mat_raw(k_types[fh], d_wh, M_hi, k_types[fh], nullptr, 0, nullptr, a.xq, a.xd, a.xs, d_Yh, N, K, M_hi, nullptr);
        ggml_cuda_ampint_hilo_prep_q8(d_x, N, K, a2.xq, a2.xd, a2.xs, nullptr);
        ggml_cuda_ampint_hilo_mul_mat_raw(k_types[fl], d_wl, M_lo, k_types[fl], nullptr, 0, nullptr, a2.xq, a2.xd, a2.xs, d_Yl, N, K, M_lo, nullptr);
        k_scatter<<<(unsigned) ((M * N + 255) / 256), 256>>>(d_Yh, (int) M_hi, d_Yl, (int) M_lo, d_perm, d_Y, M, (int) N);
    });
    const double t_theory_k = f_hi * t_hi_full + f_lo * t_lo_full;
    const double t_theory   = t_prep + t_theory_k;

    char label[96];
    snprintf(label, sizeof(label), "%s %.2f bpw fused (prep+kern)", name, bpw);
    print_row(shape, N, label, t_fused, wbytes);
    snprintf(label, sizeof(label), "%s fused kernel only", name);
    print_row(shape, N, label, t_kern, wbytes);
    snprintf(label, sizeof(label), "%s naive 2-pass", name);
    print_row(shape, N, label, t_naive, wbytes);
    snprintf(label, sizeof(label), "%s theory", name);
    print_row(shape, N, label, t_theory, wbytes);
    printf("  %-14s N=%-4lld %-40s eff_pct=%.1f  bw_eff_pct=%.1f  vs_naive=%.2fx\n", shape, (long long) N, name,
           100.0 * t_theory / t_fused, 100.0 * t_theory_k / t_kern, t_naive / t_fused);
}

static std::vector<int32_t> sorted_tier_perm(int64_t M_hi, int64_t M, uint32_t seed) {
    return make_perm(M_hi, M - M_hi, 0, true, seed);
}

static void bench_dense_shape(int64_t M, int64_t K) {
    char shape[32];
    snprintf(shape, sizeof(shape), "%lldx%lld", (long long) M, (long long) K);
    printf("\n-- %s --\n", shape);

    uint8_t * d_w[5] = {};
    for (int f : { F_AI65NL, F_AIT5V, F_AIT4 }) d_w[f] = rand_weights(f, M, K, 1, 11u + f);

    const int64_t M_hi55 = ((M * 3 / 10) + 8) / 16 * 16;
    const int64_t M_hi45 = ((M / 2) + 8) / 16 * 16;
    const std::vector<int32_t> perm55 = sorted_tier_perm(M_hi55, M, 5u);
    const std::vector<int32_t> perm45 = sorted_tier_perm(M_hi45, M, 6u);
    int32_t * d_perm55 = dupload(perm55);
    int32_t * d_perm45 = dupload(perm45);

    for (int64_t N : { 1, 8, 256 }) {
        const std::vector<float> x = make_x(N, K, false, (uint32_t) N);
        float * d_x = dupload(x);
        float * d_Y = dalloc<float>((size_t) (N * M));
        float * d_Yh = dalloc<float>((size_t) (N * M));
        float * d_Yl = dalloc<float>((size_t) (N * M));
        act_buf a, a2;
        a.alloc(N, K);
        a2.alloc(N, K);

        const double t_prep = time_us([&] { ggml_cuda_ampint_hilo_prep_q8(d_x, N, K, a.xq, a.xd, a.xs, nullptr); });
        print_row(shape, N, "prep_q8", t_prep, (double) N * K * 4.0);

        double t_full[5] = {};
        for (int f : { F_AIT5V, F_AI65NL, F_AIT4 }) {
            t_full[f] = time_us([&] {
                ggml_cuda_ampint_hilo_mul_mat_raw(k_types[f], d_w[f], M, k_types[f], nullptr, 0, nullptr, a.xq, a.xd, a.xs, d_Y, N, K, M, nullptr);
            });
            char label[64];
            snprintf(label, sizeof(label), "pure %s hilo single-tier kernel", k_names[f]);
            print_row(shape, N, label, t_full[f], (double) M * K * k_bpw[f] / 8.0);
        }
        const double t_base = time_us([&] {
            ggml_cuda_ait5v_mul_mat_raw(d_w[F_AIT5V], a.xq, a.xd, a.xs, d_Y, M, N, K, M, 0, nullptr);
        });
        print_row(shape, N, "pure AIT5V ait5v.cu baseline kernel", t_base, (double) M * K * k_bpw[F_AIT5V] / 8.0);
        printf("  %-14s N=%-4lld %-40s hilo/baseline time ratio=%.3f\n", shape, (long long) N, "AIT5V", t_full[F_AIT5V] / t_base);

        bench_split(shape, "5.5 (30% AI65NL + 70% AIT5V)", F_AI65NL, F_AIT5V, M_hi55, M, K, N, d_w[F_AI65NL], d_w[F_AIT5V],
                    t_prep, t_full[F_AI65NL], t_full[F_AIT5V], a, d_x, d_Y, d_Yh, d_Yl, d_perm55, a2);
        bench_split(shape, "4.5 (50% AIT5V + 50% AIT4)", F_AIT5V, F_AIT4, M_hi45, M, K, N, d_w[F_AIT5V], d_w[F_AIT4],
                    t_prep, t_full[F_AIT5V], t_full[F_AIT4], a, d_x, d_Y, d_Yh, d_Yl, d_perm45, a2);

        a.release();
        a2.release();
        cudaFree(d_x); cudaFree(d_Y); cudaFree(d_Yh); cudaFree(d_Yl);
    }
    cudaFree(d_perm55);
    cudaFree(d_perm45);
    for (uint8_t * p : d_w) if (p) cudaFree(p);
}

static void bench_head() {
    const int64_t M = 202048, K = 6656, M_hi = 65536;
    const char * shape = "head202048x6656";
    printf("\n-- %s (65536 AIT5V hot + 136512 AIT2 cold) --\n", shape);
    uint8_t * d_w5 = rand_weights(F_AIT5V, M, K, 1, 21u);
    uint8_t * d_w2 = rand_weights(F_AIT2, M, K, 1, 22u);
    // canonical contract layout (sorted within tiers) and the raw frequency order (unsorted, scattered stores)
    const std::vector<int32_t> perm_sorted = make_perm(M_hi, M - M_hi, 0, true, 9u);
    const std::vector<int32_t> perm_freq   = make_perm(M_hi, M - M_hi, 0, false, 9u);
    int32_t * d_perm_sorted = dupload(perm_sorted);
    int32_t * d_perm_freq   = dupload(perm_freq);
    for (int64_t N : { 1, 8 }) {
        const std::vector<float> x = make_x(N, K, false, (uint32_t) (N + 50));
        float * d_x = dupload(x);
        float * d_Y = dalloc<float>((size_t) (N * M));
        float * d_Yh = dalloc<float>((size_t) (N * M));
        float * d_Yl = dalloc<float>((size_t) (N * M));
        act_buf a, a2;
        a.alloc(N, K);
        a2.alloc(N, K);
        const double t_prep = time_us([&] { ggml_cuda_ampint_hilo_prep_q8(d_x, N, K, a.xq, a.xd, a.xs, nullptr); });
        const double t5 = time_us([&] {
            ggml_cuda_ampint_hilo_mul_mat_raw(k_types[F_AIT5V], d_w5, M, k_types[F_AIT5V], nullptr, 0, nullptr, a.xq, a.xd, a.xs, d_Y, N, K, M, nullptr);
        });
        const double t2 = time_us([&] {
            ggml_cuda_ampint_hilo_mul_mat_raw(k_types[F_AIT2], d_w2, M, k_types[F_AIT2], nullptr, 0, nullptr, a.xq, a.xd, a.xs, d_Y, N, K, M, nullptr);
        });
        print_row(shape, N, "pure AIT5V hilo single-tier kernel", t5, (double) M * K * k_bpw[F_AIT5V] / 8.0);
        print_row(shape, N, "pure AIT2 hilo single-tier kernel", t2, (double) M * K * k_bpw[F_AIT2] / 8.0);
        bench_split(shape, "head sorted-tiers perm", F_AIT5V, F_AIT2, M_hi, M, K, N, d_w5, d_w2, t_prep, t5, t2,
                    a, d_x, d_Y, d_Yh, d_Yl, d_perm_sorted, a2);
        bench_split(shape, "head frequency-order perm", F_AIT5V, F_AIT2, M_hi, M, K, N, d_w5, d_w2, t_prep, t5, t2,
                    a, d_x, d_Y, d_Yh, d_Yl, d_perm_freq, a2);
        a.release();
        a2.release();
        cudaFree(d_x); cudaFree(d_Y); cudaFree(d_Yh); cudaFree(d_Yl);
    }
    cudaFree(d_perm_sorted);
    cudaFree(d_perm_freq);
    cudaFree(d_w5);
    cudaFree(d_w2);
}

static void bench_moe() {
    const int64_t E = 32, n_used = 8, M = 4096, K = 4096, M_hi = 2048, M_lo = M - M_hi;
    const char * shape = "moeE32x4096";
    printf("\n-- MoE E=32 n_used=8 %lldx%lld (50%% AIT5V + 50%% AIT4), T=256 is the grouped tile path --\n", (long long) M, (long long) K);
    uint8_t * d_w5 = rand_weights(F_AIT5V, M, K, E, 31u);
    uint8_t * d_w4 = rand_weights(F_AIT4, M, K, E, 32u);
    const int64_t nb5 = (M / 16) * slab_bytes(F_AIT5V, K);
    const int64_t nb4 = (M / 16) * slab_bytes(F_AIT4, K);
    const std::vector<int32_t> perm = sorted_tier_perm(M_hi, M, 12u);
    int32_t * d_perm = dupload(perm);

    for (int64_t T : { 1, 8, 256 }) {
        std::mt19937 rng((uint32_t) T);
        std::vector<int32_t> ids((size_t) (n_used * T));
        for (int64_t t = 0; t < T; ++t) {
            std::vector<int32_t> ex((size_t) E);
            std::iota(ex.begin(), ex.end(), 0);
            std::shuffle(ex.begin(), ex.end(), rng);
            for (int64_t s = 0; s < n_used; ++s) ids[(size_t) (t * n_used + s)] = ex[(size_t) s];
        }
        const std::vector<float> x = make_x(T, K, false, (uint32_t) (T + 70));
        float * d_x = dupload(x);
        int32_t * d_ids = dupload(ids);
        float * d_Y = dalloc<float>((size_t) (M * n_used * T));
        act_buf a;
        a.alloc(T, K);
        const size_t scr_b = ggml_cuda_ampint_hilo_id_scratch_bytes(E, n_used, T);
        uint8_t * d_scr = scr_b ? dalloc<uint8_t>(scr_b) : nullptr;

        const double t_prep = time_us([&] { ggml_cuda_ampint_hilo_prep_q8(d_x, T, K, a.xq, a.xd, a.xs, nullptr); });
        auto run_id = [&](int fh, const uint8_t * wh, int64_t mh, int64_t nbh, int fl, const uint8_t * wl, int64_t ml, int64_t nbl,
                          const int32_t * pm) {
            ggml_cuda_ampint_hilo_mul_mat_id_raw(k_types[fh], wh, mh, nbh, k_types[fl], wl, ml, nbl, pm, 0, M,
                                                 d_ids, 4, 4 * n_used, E, n_used, T, 1, a.xq, a.xd, a.xs, d_Y, M, M * n_used, K, d_scr, nullptr);
        };
        const double t5 = time_us([&] { run_id(F_AIT5V, d_w5, M, nb5, F_AIT5V, nullptr, 0, 0, nullptr); });
        const double t4 = time_us([&] { run_id(F_AIT4, d_w4, M, nb4, F_AIT4, nullptr, 0, 0, nullptr); });
        const double tk = time_us([&] { run_id(F_AIT5V, d_w5, M_hi, nb5, F_AIT4, d_w4, M_lo, nb4, d_perm); });
        const double tf = time_us([&] {
            ggml_cuda_ampint_hilo_prep_q8(d_x, T, K, a.xq, a.xd, a.xs, nullptr);
            run_id(F_AIT5V, d_w5, M_hi, nb5, F_AIT4, d_w4, M_lo, nb4, d_perm);
        });
        const int64_t routes = n_used * T;
        const double wb5 = (double) routes * M * K * k_bpw[F_AIT5V] / 8.0;
        const double wb4 = (double) routes * M * K * k_bpw[F_AIT4] / 8.0;
        const double wbs = 0.5 * (wb5 + wb4);
        print_row(shape, T, "pure AIT5V id kernel", t5, wb5);
        print_row(shape, T, "pure AIT4 id kernel", t4, wb4);
        print_row(shape, T, "4.5 split id fused (prep+kern)", tf, wbs);
        print_row(shape, T, "4.5 split id kernel only", tk, wbs);
        const double tth_k = 0.5 * t5 + 0.5 * t4;
        print_row(shape, T, "4.5 split id theory", t_prep + tth_k, wbs);
        printf("  %-14s N=%-4lld %-40s eff_pct=%.1f  bw_eff_pct=%.1f\n", shape, (long long) T, "4.5 split id",
               100.0 * (t_prep + tth_k) / tf, 100.0 * tth_k / tk);

        a.release();
        cudaFree(d_x); cudaFree(d_ids); cudaFree(d_Y);
        if (d_scr) cudaFree(d_scr);
    }
    cudaFree(d_perm);
    cudaFree(d_w5);
    cudaFree(d_w4);
}

// registers / static shared memory / resident CTAs per SM of the kernels the throughput section runs
static void print_occupancy() {
    static const char * kinds[5] = { "t1 N=1", "vf N=2..8", "vf N=9..16/MoE", "pf N>16", "pf MoE tiles" };
    const int pairs[8][2] = {
        { F_AI65NL, F_AI65NL }, { F_AIT5V, F_AIT5V }, { F_AIT4, F_AIT4 }, { F_AIT2, F_AIT2 },
        { F_AI65NL, F_AIT5V }, { F_AIT5V, F_AIT4 }, { F_AIT5V, F_AIT2 }, { F_AI65NL, F_AIT2 },
    };
    printf("\n== kernel occupancy (max shared carveout) ==\n");
    for (const auto & pr : pairs) {
        for (int kind = 0; kind < 5; ++kind) {
            int regs = 0, smem = 0, ctas = 0;
            if (!ggml_cuda_ampint_hilo_kernel_info(k_types[pr[0]], k_types[pr[1]], kind, &regs, &smem, &ctas)) {
                continue;
            }
            printf("  %-6s + %-6s %-15s regs=%3d smem=%6d B  ctas/SM=%d\n", k_names[pr[0]], k_names[pr[1]], kinds[kind], regs, smem, ctas);
        }
    }
}

static void run_bench() {
    print_occupancy();
    printf("\n== throughput (random-byte weights with valid FP16 scales, perms sorted within tiers unless noted, %d iters) ==\n", ITERS);
    const int64_t shapes[4][2] = { { 4096, 4096 }, { 12288, 4096 }, { 4096, 14336 }, { 6656, 19968 } };
    for (const auto & s : shapes) {
        bench_dense_shape(s[0], s[1]);
    }
    bench_head();
    bench_moe();
}

int main(int argc, char ** argv) {
    bool parity = true, bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--parity-only") == 0) {
            bench = false;
        } else if (std::strcmp(argv[i], "--bench-only") == 0) {
            parity = false;
        } else {
            fprintf(stderr, "usage: %s [--parity-only | --bench-only]\n", argv[0]);
            return 2;
        }
    }
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("bench-ampint-hilo on %s (sm_%d%d)\n", prop.name, prop.major, prop.minor);

    if (parity) {
        run_parity();
        printf("\nparity: %d/%d cases passed\n", g_cases - g_fail, g_cases);
    }
    if (bench) {
        run_bench();
    }
    if (g_fail != 0) {
        printf("FAILED: %d parity case(s)\n", g_fail);
        return 1;
    }
    printf("OK\n");
    return 0;
}
