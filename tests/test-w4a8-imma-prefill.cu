// Standalone test and microbenchmark of the W4A8 IMMA prefill / wide-verify kernels (ggml/src/ggml-cuda/w4a8-imma-prefill.cu).
//
// nvcc -O3 -std=c++17 -arch=sm_86 -Xptxas=-v -Iggml/src/ggml-cuda -DGGML_CUDA_W4A8_STANDALONE \
//     tests/test-w4a8-imma-prefill.cu ggml/src/ggml-cuda/w4a8-imma-prefill.cu -o test-w4a8-imma-prefill
//
// ./test-w4a8-imma-prefill [--no-bench]

#include "w4a8-imma-prefill.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); exit(2); } } while (0)

static int g_fail = 0;

static void verdict(bool ok, const char * what) {
    printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) {
        g_fail++;
    }
}

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t u32() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return (uint32_t) (s >> 16);
    }
    float uni() { return (u32() & 0xFFFFFF) * (1.0f / 16777216.0f); }
    float gauss() {
        const float a = std::max(uni(), 1e-7f), b = uni();
        return sqrtf(-2.0f * logf(a)) * cosf(6.2831853f * b);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// host Q4_K blocks (144 B: half d, half dmin, scales[12], qs[128])

static void put_half(uint8_t * p, float v) { const __half h = __float2half_rn(v); memcpy(p, &h, 2); }
static float get_half(const uint8_t * p) { __half h; memcpy(&h, p, 2); return __half2float(h); }

static void encode_block(uint8_t * b, float d, float dmin, int s0, int m0, const uint8_t * q) {
    memset(b, 0, 144);
    put_half(b, d);
    put_half(b + 2, dmin);
    uint8_t * sc = b + 4;
    for (int j = 0; j < 4; ++j) {
        sc[j]     = (uint8_t) ((s0 & 63) | ((s0 >> 4) << 6));
        sc[j + 4] = (uint8_t) ((m0 & 63) | ((m0 >> 4) << 6));
        sc[j + 8] = (uint8_t) ((s0 & 15) | ((m0 & 15) << 4));
    }
    uint8_t * qs = b + 16;
    for (int k = 0; k < 256; ++k) {
        qs[(k >> 6) * 32 + (k & 31)] |= (uint8_t) ((k & 32) ? (q[k] << 4) : q[k]);
    }
}

// ggml's get_scale_min_k4, written out independently
static void block_scale_min(const uint8_t * b, int j, int & s, int & m) {
    const uint8_t * q = b + 4;
    if (j < 4) {
        s = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        s = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

static int block_q(const uint8_t * b, int k) {
    const uint8_t v = b[16 + (k >> 6) * 32 + (k & 31)];
    return (k & 32) ? (v >> 4) : (v & 15);
}

struct q4k_matrix {
    int M = 0, K = 0, G = 0;
    std::vector<uint8_t> raw;
    const uint8_t * blk(int r, int g) const { return raw.data() + ((size_t) r * G + g) * 144; }
    double d_eff(int r, int g) const { int s, m; block_scale_min(blk(r, g), 0, s, m); return (double) get_half(blk(r, g)) * s; }
    double m_eff(int r, int g) const { int s, m; block_scale_min(blk(r, g), 0, s, m); return (double) get_half(blk(r, g) + 2) * m; }
    int q(int r, int k) const { return block_q(blk(r, k >> 8), k & 255); }
    double w(int r, int k) const { return d_eff(r, k >> 8) * q(r, k) - m_eff(r, k >> 8); }
};

// q4u_compatible: s0 a power of two (or 0), so that half(d * s0) == d * s0 and the compact layout holds the same values
static q4k_matrix make_matrix(int M, int K, uint64_t seed, bool q4u_compatible, bool edge_rows) {
    q4k_matrix A;
    A.M = M; A.K = K; A.G = K / 256;
    A.raw.resize((size_t) M * A.G * 144);
    rng R(seed);
    uint8_t q[256];
    for (int r = 0; r < M; ++r) {
        for (int g = 0; g < A.G; ++g) {
            // q from a rounded Gaussian around a per-group centre, as a fitted 4-bit grid gives
            const float c = 6.0f + 3.0f * R.uni();
            for (int k = 0; k < 256; ++k) {
                q[k] = (uint8_t) std::min(15, std::max(0, (int) lrintf(c + 2.5f * R.gauss())));
            }
            float d    = 0.0006f + 0.0012f * R.uni();
            float dmin = 0.0008f + 0.0010f * R.uni();
            int   s0   = q4u_compatible ? (1 << (R.u32() % 6)) : 1 + (int) (R.u32() % 63);
            int   m0   = (int) (R.u32() % 64);
            if (edge_rows) {
                if (r == 0) { d = 0.0f; dmin = 0.0f; }                          // zero row
                if (r == 1) { s0 = 0; m0 = 40; }                                // d_eff == 0, m_eff != 0
                if (r == 2) { d = 3.0f * 5.9604645e-8f; m0 = 63; }              // subnormal-half d, large min
                if (r == 3) { m0 = 0; }                                         // no min
                if (r == 9) { for (int k = 0; k < 256; ++k) q[k] = 8; }         // constant codes (high row of tile 0 has g=1)
                if (r == 10) { for (int k = 0; k < 256; ++k) q[k] = (k == 7) ? 9 : 0; m0 = 0; } // one nonzero code per group
                if (r == 31) { for (int k = 0; k < 256; ++k) q[k] = (k & 1) ? 15 : 0; s0 = q4u_compatible ? 32 : 63; m0 = 63; } // extremes
            }
            encode_block(A.raw.data() + ((size_t) r * A.G + g) * 144, d, dmin, s0, m0, q);
        }
    }
    return A;
}

// compact Q4U tiles from the g15-q4u-s4 layout: tile (rt, g) = 2128 B; lane 4 g' + t of chunk kc holds
// {row g' cols 8t.., row g'+8 cols 8t.., row g' cols 32+8t.., row g'+8 cols 32+8t..} as (q ^ 8) nibbles; then
// half2 (d * s0, dmin) per row at 2048 and m0 per row at 2112
static std::vector<uint8_t> make_q4u(const q4k_matrix & A) {
    std::vector<uint8_t> out((size_t) (A.M / 16) * A.G * 2128, 0);
    auto pack8 = [&](int row, int k0) {
        uint32_t v = 0;
        for (int i = 0; i < 8; ++i) v |= (uint32_t) ((A.q(row, k0 + i) ^ 8) & 15) << (4 * i);
        return v;
    };
    for (int rt = 0; rt < A.M / 16; ++rt) {
        for (int g = 0; g < A.G; ++g) {
            uint8_t * tile = out.data() + ((size_t) rt * A.G + g) * 2128;
            for (int kc = 0; kc < 4; ++kc) {
                for (int lane = 0; lane < 32; ++lane) {
                    const int gg = lane >> 2, t = lane & 3, k0 = g * 256 + kc * 64;
                    const uint32_t w[4] = {
                        pack8(rt * 16 + gg, k0 + 8 * t), pack8(rt * 16 + gg + 8, k0 + 8 * t),
                        pack8(rt * 16 + gg, k0 + 32 + 8 * t), pack8(rt * 16 + gg + 8, k0 + 32 + 8 * t) };
                    memcpy(tile + kc * 512 + lane * 16, w, 16);
                }
            }
            for (int r = 0; r < 16; ++r) {
                const uint8_t * b = A.blk(rt * 16 + r, g);
                int s0, m0;
                block_scale_min(b, 0, s0, m0);
                put_half(tile + 2048 + r * 4, get_half(b) * (float) s0);
                memcpy(tile + 2048 + r * 4 + 2, b + 2, 2);
                tile[2112 + r] = (uint8_t) m0;
            }
        }
    }
    return out;
}

static std::vector<float> make_acts(int T, int K, uint64_t seed) {
    std::vector<float> x((size_t) T * K);
    rng R(seed);
    std::vector<float> chan(K);
    for (int k = 0; k < K; ++k) chan[k] = (R.u32() % 97 == 0) ? 8.0f : 1.0f; // a few outlier channels
    for (int t = 0; t < T; ++t) {
        const float tok_scale = 0.2f + 2.0f * R.uni();
        for (int k = 0; k < K; ++k) x[(size_t) t * K + k] = tok_scale * chan[k] * R.gauss();
    }
    return x;
}

// hidden states of an LLM: a spread of channel scales and the same few massive channels in every token
static std::vector<float> make_hidden(int T, int K, uint64_t seed) {
    std::vector<float> x((size_t) T * K);
    rng R(seed);
    std::vector<float> chan(K);
    for (int k = 0; k < K; ++k) chan[k] = expf(0.4f * R.gauss());
    const int   out_k[3] = { K / 64 + 5, (K * 5) / 12 + 3, (K * 3) / 4 + 11 };
    const float out_v[3] = { 90.0f, -120.0f, 70.0f };
    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < K; ++k) x[(size_t) t * K + k] = chan[k] * R.gauss();
        for (int o = 0; o < 3; ++o) x[(size_t) t * K + out_k[o]] = out_v[o] * (1.0f + 0.2f * R.gauss());
    }
    return x;
}

// ---------------------------------------------------------------------------------------------------------------------
// device helpers

static int g_nsm = 0;

static const char * kind_name(int kind) { return kind == ampw4a8::SRC_Q4U ? "Q4U" : "Q4_K"; }

template <typename T>
static T * upload(const std::vector<T> & h) {
    T * d;
    CK(cudaMalloc(&d, h.size() * sizeof(T)));
    CK(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
    return d;
}

template <typename T>
static std::vector<T> download(const T * d, size_t n) {
    std::vector<T> h(n);
    CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
    return h;
}

static bool uniform_dev(const q4k_matrix & A) {
    uint8_t * s_d = upload(A.raw);
    int * bad_d = upload(std::vector<int>(1, 0));
    const int rc = ampw4a8::check_q4k(s_d, A.M, A.K, bad_d, 0);
    CK(cudaDeviceSynchronize());
    const int bad = download(bad_d, 1)[0];
    CK(cudaFree(s_d));
    CK(cudaFree(bad_d));
    return rc == 0 && bad == 0;
}

struct act_host {
    int sub = 64;            // columns per scale
    std::vector<int8_t> q;   // [T][K], column order
    std::vector<float>  sx;  // [T][K / sub], amax / 127
    std::vector<float>  xs;  // [T][K / 256]
};

// quantize x (T x K, row stride x_ld floats) and multiply; y has row stride y_ld
static void run(const void * w_d, int kind, int grp, const float * x_d, int x_ld, int M, int K, int T, float * y_d, int y_ld, int nsm,
                act_host * act_out = nullptr) {
    void * act_d; void * ws_d;
    CK(cudaMalloc(&act_d, ampw4a8::act_bytes(K, T, grp)));
    CK(cudaMalloc(&ws_d, ampw4a8::gemm_ws_bytes(M, K, T, nsm)));
    if (ampw4a8::quant_act(x_d, x_ld, K, T, kind, grp, act_d, 0) != 0) { fprintf(stderr, "quant_act failed\n"); exit(2); }
    if (ampw4a8::gemm(w_d, kind, act_d, grp, y_d, M, K, T, y_ld, nsm, ws_d, 0) != 0) { fprintf(stderr, "gemm failed\n"); exit(2); }
    CK(cudaDeviceSynchronize());
    if (act_out) {
        uint8_t * xq; float * sx; float * xs; int ldt;
        ampw4a8::act_views(act_d, K, T, grp, &xq, &sx, &xs, &ldt);
        const int sub = grp == 32 ? 32 : 64, n_sub = K / sub, G = K / 256;
        const std::vector<uint8_t> hq = download(xq, (size_t) T * K);
        const std::vector<float> hsx = download(sx, (size_t) n_sub * ldt), hxs = download(xs, (size_t) G * ldt);
        act_out->sub = sub;
        act_out->q.resize((size_t) T * K);
        act_out->sx.resize((size_t) T * n_sub);
        act_out->xs.resize((size_t) T * G);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k)     act_out->q[(size_t) t * K + k] = (int8_t) hq[(size_t) t * K + ampw4a8::act_pos(kind, k)];
            for (int i = 0; i < n_sub; ++i) act_out->sx[(size_t) t * n_sub + i] = 16.0f * hsx[(size_t) i * ldt + t];
            for (int g = 0; g < G; ++g)     act_out->xs[(size_t) t * G + g] = hxs[(size_t) g * ldt + t];
        }
    }
    CK(cudaFree(act_d));
    CK(cudaFree(ws_d));
}

static std::vector<float> run_host(const void * w_d, int kind, int grp, const float * x_d, int M, int K, int T, int nsm, act_host * act_out = nullptr) {
    float * y_d;
    CK(cudaMalloc(&y_d, (size_t) T * M * sizeof(float)));
    run(w_d, kind, grp, x_d, K, M, K, T, y_d, M, nsm, act_out);
    std::vector<float> y = download(y_d, (size_t) T * M);
    CK(cudaFree(y_d));
    return y;
}

static bool same_bits(const std::vector<float> & a, const std::vector<float> & b, size_t n) {
    return memcmp(a.data(), b.data(), n * sizeof(float)) == 0;
}

// ---------------------------------------------------------------------------------------------------------------------
// tests

static void test_reject() {
    printf("raw Q4_K: rejects groups that a single (d, m) cannot represent\n");
    const q4k_matrix A = make_matrix(32, 512, 21, false, false);
    verdict(uniform_dev(A), "uniform matrix accepted");

    q4k_matrix B = A;
    B.raw[((size_t) 17 * B.G + 1) * 144 + 4 + 9] ^= 0x01; // sub-block 5 scale differs
    verdict(!uniform_dev(B), "non-uniform sub-block scale rejected");

    B = A;
    uint8_t & sc1 = B.raw[((size_t) 30 * B.G + 0) * 144 + 4 + 1]; // sub-block 1 scale differs
    sc1 = (uint8_t) ((sc1 & 0xC0) | ((sc1 + 1) & 63));
    verdict(!uniform_dev(B), "non-uniform sub-block (j < 4) scale rejected");

    B = A;
    B.raw[((size_t) 31 * B.G + 1) * 144 + 4 + 11] ^= 0x10; // sub-block 7 min differs, last block
    verdict(!uniform_dev(B), "non-uniform sub-block min rejected");

    B = A;
    put_half(B.raw.data() + ((size_t) 3 * B.G + 1) * 144, INFINITY);
    verdict(!uniform_dev(B), "non-finite d rejected");
}

// activations: int8 in [-127, 127], scale = largest magnitude of the group (or token) / 127, half a step from x, exact sums
static bool check_acts(const std::vector<float> & x, const act_host & ah, int K, int T, int grp) {
    bool ok = true;
    for (int t = 0; t < T; ++t) {
        float tmax = 0;
        for (int k = 0; k < K; ++k) tmax = std::max(tmax, fabsf(x[(size_t) t * K + k]));
        for (int g = 0; g < K / 256; ++g) {
            double s256 = 0, a256 = 0;
            for (int k0 = g * 256; k0 < (g + 1) * 256; k0 += ah.sub) {
                float amax = 0;
                for (int k = k0; k < k0 + ah.sub; ++k) amax = std::max(amax, fabsf(x[(size_t) t * K + k]));
                if (grp == 0) amax = tmax;
                const double sx = ah.sx[(size_t) t * (K / ah.sub) + k0 / ah.sub];
                ok &= amax == 0 ? sx == 0 : fabs(sx - amax / 127.0) <= 1e-6 * sx;
                long s = 0;
                int qmax = 0;
                for (int k = k0; k < k0 + ah.sub; ++k) {
                    const int q = ah.q[(size_t) t * K + k];
                    s += q;
                    qmax = std::max(qmax, abs(q));
                    ok &= fabs(q * sx - x[(size_t) t * K + k]) <= 0.5001 * sx;
                }
                ok &= amax == 0 ? qmax == 0 : grp == 0 ? qmax <= 127 : qmax == 127;
                s256 += s * sx;
                a256 += fabs(s * sx);
            }
            ok &= fabs(ah.xs[(size_t) t * (K / 256) + g] - s256) <= 1e-6 * a256;
        }
    }
    return ok;
}

struct errs { double ratio = 0, rel_terms = 0, rel = 0, rel_ideal = 0, cosine = 0; bool zeros = true; };

// against FP64 over the kernel's own INT8 activations (ratio = error / FP32 accumulation bound) and against FP32 activations
static errs measure(const q4k_matrix & A, const std::vector<float> & x, const act_host & ah, const std::vector<float> & y, int T, bool edge_tokens) {
    const int M = A.M, K = A.K, G = A.G, n_sub = K / ah.sub, per = 256 / ah.sub;
    errs E;
    double e2 = 0, i2 = 0, r2 = 0, g2 = 0, dot = 0;
    std::vector<int> qr(K);
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < K; ++k) qr[k] = A.q(r, k) - 8;
        for (int t = 0; t < T; ++t) {
            const int8_t * xq = &ah.q[(size_t) t * K];
            const float  * xf = &x[(size_t) t * K];
            const float  * sx = &ah.sx[(size_t) t * n_sub];
            double ideal = 0, ref = 0, terms = 0, smax = 0;
            for (int g = 0; g < G; ++g) {
                const double d = A.d_eff(r, g), z = 8.0 * d - A.m_eff(r, g);
                double xsum = 0, axsum = 0;
                for (int i = g * per; i < (g + 1) * per; ++i) {
                    long p = 0, s = 0;
                    double pf = 0, sf = 0;
                    for (int k = i * ah.sub; k < (i + 1) * ah.sub; ++k) {
                        p += (long) qr[k] * xq[k]; s += xq[k];
                        pf += (double) qr[k] * xf[k]; sf += xf[k];
                    }
                    ideal += d * p * sx[i];
                    terms += fabs(d * p * sx[i]);
                    xsum  += (double) s * sx[i];
                    axsum += fabs((double) s * sx[i]);
                    ref   += d * pf + z * sf;
                    smax   = std::max(smax, (double) sx[i]);
                }
                ideal += z * xsum;
                terms += fabs(z) * axsum;
            }
            const double got = y[(size_t) t * M + r];
            const double err = fabs(got - ideal);
            // every partial sum is below `terms`; one rounding per accumulation (at most (per + 1) G, plus 32 pieces) and up to 6 inside a term
            const double bound = ((per + 1) * G + 32 + 6) * 5.97e-8 * terms + 1e-37;
            E.ratio     = std::max(E.ratio, err / bound);
            if (terms > 0) E.rel_terms = std::max(E.rel_terms, err / terms);
            if (terms == 0) E.zeros &= got == 0.0;
            if (smax == 0)  E.zeros &= got == 0.0;
            if (edge_tokens && (t == 3 || t == 5 || t == 6)) continue;
            e2 += (got - ref) * (got - ref); i2 += (ideal - ref) * (ideal - ref);
            r2 += ref * ref; g2 += got * got; dot += got * ref;
        }
    }
    E.rel = sqrt(e2 / r2); E.rel_ideal = sqrt(i2 / r2); E.cosine = dot / sqrt(r2 * g2);
    return E;
}

static void test_exact(const q4k_matrix & A, int kind, int grp, int T, const std::vector<int> & Ns) {
    const int M = A.M, K = A.K;
    printf("exact: %s, grp=%d, M=%d K=%d T=%d\n", kind_name(kind), grp, M, K, T);
    const std::vector<uint8_t> src = kind == ampw4a8::SRC_Q4U ? make_q4u(A) : A.raw;
    uint8_t * w_d = upload(src);

    std::vector<float> x = make_acts(T, K, 1234 + T);
    for (int k = 0; k < K; ++k) x[(size_t) 3 * K + k] = 0.0f;                   // zero token
    for (int k = 0; k < K; ++k) x[(size_t) 5 * K + k] *= 1e-3f;
    x[(size_t) 5 * K + 77] = 3.0e4f;                                            // one huge outlier
    for (int k = 0; k < K; ++k) x[(size_t) 6 * K + k] = (k & 1) ? 1.0f : -1.0f; // constant magnitude
    for (int k = 256; k < 320; ++k) x[(size_t) 7 * K + k] = 0.0f;               // zero activation group in a live token
    float * x_d = upload(x);

    // nsm = 1 never splits a unit along K
    act_host ah;
    const std::vector<float> y = run_host(w_d, kind, grp, x_d, M, K, T, 1, &ah);
    verdict(check_acts(x, ah, K, T, grp), "INT8 activations, scales and group sums");

    const int Tc = std::min(T, 160);
    const errs E = measure(A, x, ah, y, Tc, true);
    printf("    first %d tokens: max err / FP32 bound %.3f, max err / sum |terms| %.2e; vs FP32 activations rel L2 %.3e (INT8 activations alone %.3e), cosine %.7f\n",
           Tc, E.ratio, E.rel_terms, E.rel, E.rel_ideal, E.cosine);
    verdict(E.ratio <= 1.0, "every output within the FP32 accumulation bound of the FP64 product");
    verdict(E.zeros, "zero weight row and zero token give exact zeros");
    verdict(E.rel <= E.rel_ideal * 1.001 + 1e-6, "kernel adds no error beyond INT8 activation rounding");

    bool ok = true;
    for (int n : Ns) {
        const bool same = same_bits(run_host(w_d, kind, grp, x_d, M, K, n, 1), y, (size_t) n * M);
        if (!same) printf("    N=%d differs\n", n);
        ok &= same;
    }
    verdict(ok, "token rows bit-identical across N without a K split");

    // K split into up to 32 pieces: deterministic, and only FP32 rounding away from the unsplit sum
    ok = true;
    bool det = true;
    double worst = 0;
    std::vector<double> tmax(T, 0.0);
    for (int t = 0; t < T; ++t) for (int r = 0; r < M; ++r) tmax[t] = std::max(tmax[t], (double) fabsf(y[(size_t) t * M + r]));
    for (int nsm : {3, 7, 13, 41, g_nsm}) {
        for (int n : {std::min(T, 33), std::min(T, 300), T}) {
            const std::vector<float> h = run_host(w_d, kind, grp, x_d, M, K, n, nsm);
            for (int rep = 0; rep < 3; ++rep) det &= same_bits(run_host(w_d, kind, grp, x_d, M, K, n, nsm), h, h.size());
            for (int t = 0; t < n; ++t) {
                for (int r = 0; r < M; ++r) {
                    const double e = fabs((double) h[(size_t) t * M + r] - y[(size_t) t * M + r]);
                    if (tmax[t] == 0) ok &= e == 0;
                    else worst = std::max(worst, e / tmax[t]);
                    ok &= e == e;
                }
            }
        }
    }
    printf("    K split: max difference from the unsplit sum %.2e of the token's largest output\n", worst);
    verdict(ok && worst < 1e-5, "K split within 1e-5");
    verdict(det, "K split repeats bit for bit");

    ok = true;
    for (int pad_x : {3, 64}) {
        const int n = std::min(T, 65), x_ld = K + pad_x, y_ld = M + 5;
        std::vector<float> xp((size_t) n * x_ld, 1.0e9f); // padding must not be read into a scale
        for (int t = 0; t < n; ++t) memcpy(&xp[(size_t) t * x_ld], &x[(size_t) t * K], K * sizeof(float));
        float * xp_d = upload(xp);
        float * y2;
        CK(cudaMalloc(&y2, (size_t) n * y_ld * sizeof(float)));
        CK(cudaMemset(y2, 0xFF, (size_t) n * y_ld * sizeof(float)));
        run(w_d, kind, grp, xp_d, x_ld, M, K, n, y2, y_ld, 1);
        const std::vector<float> h = download(y2, (size_t) n * y_ld);
        for (int t = 0; t < n; ++t) {
            ok &= memcmp(&h[(size_t) t * y_ld], &y[(size_t) t * M], M * sizeof(float)) == 0;
            for (int p = M; p < y_ld; ++p) {
                uint32_t u; memcpy(&u, &h[(size_t) t * y_ld + p], 4);
                ok &= u == 0xFFFFFFFFu; // nothing written past row M
            }
        }
        CK(cudaFree(xp_d));
        CK(cudaFree(y2));
    }
    verdict(ok, "x_ld = K+3 (scalar loads), K+64 and y_ld = M+5 give the same bits, no writes past M");

    verdict(download(w_d, src.size()) == src, "source weights unchanged");
    CK(cudaFree(w_d));
    CK(cudaFree(x_d));
}

// the reason for group scales: a few massive channels must not cost the other channels their resolution
static void test_outliers() {
    const int M = 64, K = 6656, T = 48;
    printf("outliers: LLM-like hidden states with 3 massive channels, M=%d K=%d T=%d\n", M, K, T);
    const q4k_matrix A = make_matrix(M, K, 99, true, false);
    const std::vector<float> x = make_hidden(T, K, 5);
    float * x_d = upload(x);
    for (int kind : { ampw4a8::SRC_Q4U, ampw4a8::SRC_Q4K }) {
        uint8_t * w_d = upload(kind == ampw4a8::SRC_Q4U ? make_q4u(A) : A.raw);
        double rel[3];
        const int grps[3] = { 0, 64, 32 };
        for (int i = 0; i < 3; ++i) {
            act_host ah;
            const std::vector<float> y = run_host(w_d, kind, grps[i], x_d, M, K, T, g_nsm, &ah);
            const errs E = measure(A, x, ah, y, T, false);
            rel[i] = E.rel;
            printf("    %-4s grp=%-2d rel L2 %.3e (INT8 activations alone %.3e), cosine %.8f\n", kind_name(kind), grps[i], E.rel, E.rel_ideal, E.cosine);
            verdict(E.rel <= E.rel_ideal * 1.001 + 1e-6, "kernel adds no error beyond INT8 activation rounding");
        }
        printf("    per token / grp 64 = %.2fx, grp 64 / grp 32 = %.2fx\n", rel[0] / rel[1], rel[1] / rel[2]);
        verdict(rel[0] > 3.0 * rel[1], "group 64 at least 3x below per-token scaling");
        verdict(rel[2] < 0.9 * rel[1], "group 32 below group 64");
        CK(cudaFree(w_d));
    }
    CK(cudaFree(x_d));
}

// ---------------------------------------------------------------------------------------------------------------------
// microbenchmark on Muse Glimmer shapes

static void bench(int M, int K) {
    q4k_matrix A;
    A.M = M; A.K = K; A.G = K / 256;
    A.raw.resize((size_t) M * A.G * 144);
    rng R(M * 31 + K);
    uint8_t q[256];
    for (size_t b = 0; b < (size_t) M * A.G; ++b) {
        for (int k = 0; k < 256; k += 4) { const uint32_t v = R.u32(); q[k] = v & 15; q[k + 1] = (v >> 4) & 15; q[k + 2] = (v >> 8) & 15; q[k + 3] = (v >> 12) & 15; }
        encode_block(A.raw.data() + b * 144, 0.001f, 0.001f, 1 + R.u32() % 63, R.u32() % 64, q);
    }
    const int Nmax = 2048;
    std::vector<float> x((size_t) Nmax * K);
    for (auto & v : x) v = R.gauss();
    float * x_d = upload(x);
    float * y_d;
    CK(cudaMalloc(&y_d, (size_t) Nmax * M * sizeof(float)));
    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));

    for (int kind : { ampw4a8::SRC_Q4U, ampw4a8::SRC_Q4K }) {
        const std::vector<uint8_t> src = kind == ampw4a8::SRC_Q4U ? make_q4u(A) : A.raw;
        uint8_t * w_d = upload(src);
        for (int N : { Nmax, 32 }) {
            for (int grp : { 64, 32, 0 }) {
                void * act_d; void * ws_d;
                CK(cudaMalloc(&act_d, ampw4a8::act_bytes(K, N, grp)));
                CK(cudaMalloc(&ws_d, ampw4a8::gemm_ws_bytes(M, K, N, g_nsm)));
                const int warm = 5, iters = N > 64 ? 30 : 300;
                int rc = 0;
                for (int i = 0; i < warm; ++i) {
                    rc |= ampw4a8::quant_act(x_d, K, K, N, kind, grp, act_d, 0);
                    rc |= ampw4a8::gemm(w_d, kind, act_d, grp, y_d, M, K, N, M, g_nsm, ws_d, 0);
                }
                CK(cudaDeviceSynchronize());
                CK(cudaEventRecord(e0));
                for (int i = 0; i < iters; ++i) rc |= ampw4a8::quant_act(x_d, K, K, N, kind, grp, act_d, 0);
                CK(cudaEventRecord(e1));
                for (int i = 0; i < iters; ++i) rc |= ampw4a8::gemm(w_d, kind, act_d, grp, y_d, M, K, N, M, g_nsm, ws_d, 0);
                CK(cudaEventRecord(e2));
                CK(cudaEventSynchronize(e2));
                if (rc != 0) verdict(false, "bench launch");
                float tq = 0, tg = 0;
                CK(cudaEventElapsedTime(&tq, e0, e1));
                CK(cudaEventElapsedTime(&tg, e1, e2));
                tq /= iters; tg /= iters;
                const double ops = 2.0 * M * (double) N * K;
                printf("  %-4s M=%-6d K=%-5d N=%-5d grp=%-2d  gemm %8.4f ms %7.1f TOPS   act quant %.4f ms   both %7.1f TOPS   weights %.1f MB\n",
                       kind_name(kind), M, K, N, grp, tg, ops / (tg * 1e9), tq, ops / ((tg + tq) * 1e9), src.size() / 1e6);
                CK(cudaFree(act_d));
                CK(cudaFree(ws_d));
            }
        }
        CK(cudaFree(w_d));
    }
    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaEventDestroy(e2));
    CK(cudaFree(x_d));
    CK(cudaFree(y_d));
}

int main(int argc, char ** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (!strcmp(argv[i], "--no-bench")) do_bench = false;
    }
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    g_nsm = prop.multiProcessorCount;
    printf("device %d: %s, cc %d.%d, %d SMs, %zu B opt-in smem/block (kernels need %d)\n",
           dev, prop.name, prop.major, prop.minor, g_nsm, (size_t) prop.sharedMemPerBlockOptin, ampw4a8::smem_bytes_max());
    if (prop.major * 10 + prop.minor < 80 || prop.major >= 9 || (int) prop.sharedMemPerBlockOptin < ampw4a8::smem_bytes_max()) {
        printf("SKIP: needs sm_80..sm_89 with %d B shared memory per block\n", ampw4a8::smem_bytes_max());
        return 0;
    }

    test_reject();
    {
        const q4k_matrix A = make_matrix(208, 2304, 7, true, true);
        const q4k_matrix B = make_matrix(160, 4096, 8, false, true); // any s0: raw Q4_K only
        for (int grp : { 64, 32, 0 }) {
            test_exact(A, ampw4a8::SRC_Q4U, grp, 2048, {17, 19, 31, 32, 33, 64, 65, 127, 128, 129, 512, 2047});
            test_exact(B, ampw4a8::SRC_Q4K, grp, 300, {17, 19, 31, 33, 65, 127, 299});
        }
    }
    test_outliers();

    if (do_bench) {
        printf("bench (Muse Glimmer shapes, %d SMs):\n", g_nsm);
        bench(19968, 6656);
        bench(6656, 4096);
    }

    printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
