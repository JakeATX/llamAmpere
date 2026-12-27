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

// ---------------------------------------------------------------------------------------------------------------------
// device helpers

static int g_nsm = 0;

static void * repack_dev(const std::vector<uint8_t> & src, int kind, int M, int K, int * bad_out) {
    void * s_d; void * w_d; int * bad_d;
    CK(cudaMalloc(&s_d, src.size()));
    CK(cudaMemcpy(s_d, src.data(), src.size(), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&w_d, ampw4a8::weight_bytes(M, K)));
    CK(cudaMemset(w_d, 0, ampw4a8::weight_bytes(M, K)));
    CK(cudaMalloc(&bad_d, sizeof(int)));
    CK(cudaMemset(bad_d, 0, sizeof(int)));
    const int rc = ampw4a8::repack(s_d, kind, M, K, w_d, bad_d, 22, 0);
    CK(cudaDeviceSynchronize());
    int bad = 1;
    CK(cudaMemcpy(&bad, bad_d, sizeof(int), cudaMemcpyDeviceToHost));
    *bad_out = (rc != 0) || bad;
    CK(cudaFree(s_d));
    CK(cudaFree(bad_d));
    return w_d;
}

struct act_host {
    std::vector<int8_t> q; // [T][K], column order
    std::vector<float>  xs; // [G][ldt]
    std::vector<float>  sx; // [T]
    int ldt = 0;
};

// quantize x (T x K, row stride x_ld floats) and multiply; y has row stride y_ld
static void run(const void * w_d, const float * x_d, int x_ld, int M, int K, int T, float * y_d, int y_ld, int nsm,
                act_host * act_out = nullptr) {
    void * act_d; void * ws_d;
    const size_t ab = ampw4a8::act_bytes(K, T), wb = ampw4a8::gemm_ws_bytes(M, K, T, nsm);
    CK(cudaMalloc(&act_d, ab));
    CK(cudaMalloc(&ws_d, std::max<size_t>(wb, 256)));
    if (ampw4a8::quant_act(x_d, x_ld, K, T, act_d, 0) != 0) { fprintf(stderr, "quant_act failed\n"); exit(2); }
    if (ampw4a8::gemm(w_d, act_d, y_d, M, K, T, y_ld, nsm, ws_d, 0) != 0) { fprintf(stderr, "gemm failed\n"); exit(2); }
    CK(cudaDeviceSynchronize());
    if (act_out) {
        uint8_t * xq; float * xs; float * sx; int ldt;
        ampw4a8::act_views(act_d, K, T, &xq, &xs, &sx, &ldt);
        std::vector<uint8_t> raw((size_t) T * K);
        act_out->ldt = ldt;
        act_out->xs.resize((size_t) (K / 256) * ldt);
        act_out->sx.resize(T);
        CK(cudaMemcpy(raw.data(), xq, raw.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(act_out->xs.data(), xs, act_out->xs.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(act_out->sx.data(), sx, T * sizeof(float), cudaMemcpyDeviceToHost));
        act_out->q.resize((size_t) T * K);
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < K; ++k) {
                const int pos = (k & ~63) | (((k >> 2) & 3) << 4) | (((k >> 4) & 3) << 2) | (k & 3);
                act_out->q[(size_t) t * K + k] = (int8_t) raw[(size_t) t * K + pos];
            }
        }
    }
    CK(cudaFree(act_d));
    CK(cudaFree(ws_d));
}

static std::vector<float> download(const float * y_d, size_t n) {
    std::vector<float> y(n);
    CK(cudaMemcpy(y.data(), y_d, n * sizeof(float), cudaMemcpyDeviceToHost));
    return y;
}

static std::vector<float> grid_of(void * w_d, int M, int K) {
    void * tiles; void * factors; float * grid;
    ampw4a8::weight_views(w_d, M, K, &tiles, &factors, &grid);
    return download(grid, M);
}

// ---------------------------------------------------------------------------------------------------------------------
// tests

static void test_repack_paths() {
    printf("repack: raw Q4_K and compact Q4U give the same tiles, factors and grids\n");
    const int M = 208, K = 2304;
    const q4k_matrix A = make_matrix(M, K, 11, true, true);
    const std::vector<uint8_t> U = make_q4u(A);
    int bad_k = 1, bad_u = 1;
    void * wk = repack_dev(A.raw, ampw4a8::SRC_Q4K, M, K, &bad_k);
    void * wu = repack_dev(U, ampw4a8::SRC_Q4U, M, K, &bad_u);
    verdict(!bad_k && !bad_u, "both sources accepted");
    const size_t nb = ampw4a8::weight_bytes(M, K);
    std::vector<uint8_t> hk(nb), hu(nb);
    CK(cudaMemcpy(hk.data(), wk, nb, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hu.data(), wu, nb, cudaMemcpyDeviceToHost));
    verdict(memcmp(hk.data(), hu.data(), nb) == 0, "byte-identical repack");

    // tile layout spot check against the spec: lane 4g+t, word j, byte e = column 16j + 4t + e;
    // low nibble row g, high nibble (q ^ 8) of row g + 8
    bool lay = true;
    rng R(5);
    for (int it = 0; it < 4000; ++it) {
        const int rt = R.u32() % (M / 16), g = R.u32() % (K / 256), c = R.u32() % 4, lane = R.u32() % 32, j = R.u32() % 4, e = R.u32() % 4;
        const size_t off = ((((size_t) rt * (K / 256) + g) * 4 + c) * 32 + lane) * 16 + j * 4 + e;
        const int k = g * 256 + c * 64 + 16 * j + 4 * (lane & 3) + e;
        const int lo = hk[off] & 15, hi = hk[off] >> 4;
        lay &= lo == A.q(rt * 16 + (lane >> 2), k) && hi == (A.q(rt * 16 + (lane >> 2) + 8, k) ^ 8);
    }
    verdict(lay, "tile nibbles follow the documented layout");
    CK(cudaFree(wk));
    CK(cudaFree(wu));
}

static void test_reject() {
    printf("repack: rejects groups that a single (d, m) cannot represent\n");
    const int M = 32, K = 512;
    q4k_matrix A = make_matrix(M, K, 21, false, false);
    int bad = 0;
    void * w = repack_dev(A.raw, ampw4a8::SRC_Q4K, M, K, &bad);
    verdict(!bad, "uniform matrix accepted");
    CK(cudaFree(w));

    q4k_matrix B = A;
    uint8_t * b = B.raw.data() + ((size_t) 17 * B.G + 1) * 144;
    b[4 + 9] ^= 0x01; // sub-block 5 scale differs
    w = repack_dev(B.raw, ampw4a8::SRC_Q4K, M, K, &bad);
    verdict(bad, "non-uniform sub-block scale rejected");
    CK(cudaFree(w));

    q4k_matrix C = A;
    b = C.raw.data() + ((size_t) 30 * C.G + 0) * 144;
    b[4 + 1] = (uint8_t) ((b[4 + 1] & 0xC0) | ((b[4 + 1] + 1) & 63)); // sub-block 1 scale differs
    w = repack_dev(C.raw, ampw4a8::SRC_Q4K, M, K, &bad);
    verdict(bad, "non-uniform sub-block (j < 4) scale rejected");
    CK(cudaFree(w));

    q4k_matrix D = A;
    put_half(D.raw.data() + ((size_t) 3 * D.G + 1) * 144, INFINITY);
    w = repack_dev(D.raw, ampw4a8::SRC_Q4K, M, K, &bad);
    verdict(bad, "non-finite d rejected");
    CK(cudaFree(w));
}

// exact check against an FP64 reference that uses the kernel's own INT8 activations, plus row-count invariance
static void test_exact(const char * name, const q4k_matrix & A, int kind, const std::vector<uint8_t> & src, int T,
                       const std::vector<int> & Ns, bool edge_tokens) {
    const int M = A.M, K = A.K, G = A.G;
    printf("exact: %s, M=%d K=%d T=%d\n", name, M, K, T);
    int bad = 1;
    void * w_d = repack_dev(src, kind, M, K, &bad);
    verdict(!bad, "weights accepted");
    const std::vector<float> grid = grid_of(w_d, M, K);

    // grid: a power of two with 127 * sum |w| of every group below 2^22 grid units
    {
        bool ok = true;
        double min_units = 1e30;
        for (int r = 0; r < M; ++r) {
            double top = 0;
            for (int g = 0; g < G; ++g) {
                double s = 0;
                for (int k = 0; k < 256; ++k) s += fabs(A.w(r, g * 256 + k));
                top = std::max(top, 127.0 * s);
            }
            int e;
            ok &= frexpf(grid[r], &e) == 0.5f;
            if (top > 0) {
                ok &= top / grid[r] < 4194304.0;
                min_units = std::min(min_units, top / grid[r]);
            } else {
                ok &= grid[r] == 1.0f;
            }
        }
        printf("    smallest row range: %.0f grid units (2^21 = 2097152)\n", min_units);
        verdict(ok && min_units > 2097152.0 / 1.01, "per-row grids are powers of two that bound every group term");
    }

    std::vector<float> x = make_acts(T, K, 1234 + T);
    if (edge_tokens) {
        for (int k = 0; k < K; ++k) x[(size_t) 3 * K + k] = 0.0f;              // zero token
        for (int k = 0; k < K; ++k) x[(size_t) 5 * K + k] = 1e-3f * x[(size_t) 5 * K + k];
        x[(size_t) 5 * K + 77] = 3.0e4f;                                         // one huge outlier
        for (int k = 0; k < K; ++k) x[(size_t) 6 * K + k] = (k & 1) ? 1.0f : -1.0f; // constant magnitude
    }
    float * x_d; float * y_d;
    CK(cudaMalloc(&x_d, x.size() * sizeof(float)));
    CK(cudaMemcpy(x_d, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&y_d, (size_t) T * M * sizeof(float)));

    act_host ah;
    run(w_d, x_d, K, M, K, T, y_d, M, g_nsm, &ah);
    const std::vector<float> y = download(y_d, (size_t) T * M);

    // activations: int8 in [-127, 127], within half a step of x, exact group sums
    {
        bool ok = true;
        for (int t = 0; t < T; ++t) {
            float amax = 0;
            for (int k = 0; k < K; ++k) amax = std::max(amax, fabsf(x[(size_t) t * K + k]));
            const float sx = ah.sx[t];
            ok &= amax == 0 ? sx == 0 : fabs(sx - amax / 127.0) <= 1e-6 * sx;
            int qmax = 0;
            for (int g = 0; g < G; ++g) {
                long s = 0;
                for (int k = g * 256; k < (g + 1) * 256; ++k) {
                    const int q = ah.q[(size_t) t * K + k];
                    s += q;
                    qmax = std::max(qmax, abs(q));
                    ok &= q >= -127 && q <= 127;
                    ok &= fabs((double) q * sx - x[(size_t) t * K + k]) <= 0.5001 * sx + 1e-30;
                }
                ok &= ah.xs[(size_t) g * ah.ldt + t] == (float) s;
            }
            ok &= amax == 0 ? qmax == 0 : qmax == 127;
        }
        verdict(ok, "INT8 activations, scales and group sums");
    }

    // FP64 reference over the same INT8 activations, with the analytic error bound of the integer group terms
    double max_abs = 0, max_ratio = 0, max_units = 0, max_rel = 0, ref_max = 0;
    bool zeros_ok = true;
    {
        std::vector<double> sq(G), sxs(G);
        for (int r = 0; r < M; ++r) {
            std::vector<double> dg(G), mg(G);
            for (int g = 0; g < G; ++g) { dg[g] = A.d_eff(r, g); mg[g] = A.m_eff(r, g); }
            std::vector<int> qr(K);
            for (int k = 0; k < K; ++k) qr[k] = A.q(r, k);
            for (int t = 0; t < T; ++t) {
                const int8_t * xq = &ah.q[(size_t) t * K];
                double acc = 0, bound_units = 0;
                for (int g = 0; g < G; ++g) {
                    long p = 0, s = 0;
                    for (int k = g * 256; k < (g + 1) * 256; ++k) { p += (long) qr[k] * xq[k]; s += xq[k]; }
                    const double a = dg[g] * p, b = mg[g] * s;
                    acc += a - b;
                    bound_units += 0.5 + (fabs(a) + fabs(b)) / grid[r] * 1.2e-7 + 1e-3;
                }
                const double ref = acc * ah.sx[t];
                const double got = y[(size_t) t * M + r];
                const double err = fabs(got - ref);
                const double bound = bound_units * grid[r] * ah.sx[t] + 2.5e-7 * fabs(ref) + 1e-37;
                max_abs   = std::max(max_abs, err);
                max_ratio = std::max(max_ratio, err / bound);
                if (ah.sx[t] > 0) max_units = std::max(max_units, err / (grid[r] * ah.sx[t]));
                ref_max   = std::max(ref_max, fabs(ref));
                if (r == 0 || ah.sx[t] == 0) zeros_ok &= got == 0.0;
            }
        }
        // relative error vs the largest output of the same row, the usable measure near zero crossings
        for (int r = 0; r < M; ++r) {
            double rmax = 0;
            for (int t = 0; t < T; ++t) rmax = std::max(rmax, (double) fabs(y[(size_t) t * M + r]));
            if (rmax == 0) continue;
            for (int t = 0; t < std::min(T, 64); ++t) {
                double acc = 0;
                const int8_t * xq = &ah.q[(size_t) t * K];
                for (int g = 0; g < G; ++g) {
                    long p = 0, s = 0;
                    for (int k = g * 256; k < (g + 1) * 256; ++k) { p += (long) A.q(r, k) * xq[k]; s += xq[k]; }
                    acc += A.d_eff(r, g) * p - A.m_eff(r, g) * s;
                }
                max_rel = std::max(max_rel, fabs(y[(size_t) t * M + r] - acc * ah.sx[t]) / rmax);
            }
        }
    }
    printf("    max abs err %.3e (largest |y| %.3e), max err %.2f grid units, max err / bound %.3f, max rel err (vs row max) %.3e\n",
           max_abs, ref_max, max_units, max_ratio, max_rel);
    verdict(max_ratio <= 1.0, "every output within the integer-term error bound");
    verdict(zeros_ok, "zero weight row and zero token give exact zeros");

    // row-count, plan and stride invariance: the same token gives the same bits
    {
        bool ok = true;
        for (int n : Ns) {
            if (n > T) continue;
            float * y2;
            CK(cudaMalloc(&y2, (size_t) n * M * sizeof(float)));
            run(w_d, x_d, K, M, K, n, y2, M, g_nsm);
            const std::vector<float> h = download(y2, (size_t) n * M);
            const bool same = memcmp(h.data(), y.data(), h.size() * sizeof(float)) == 0;
            printf("    N=%-5d bit-identical: %s\n", n, same ? "yes" : "NO");
            ok &= same;
            CK(cudaFree(y2));
        }
        verdict(ok, "token rows bit-identical across N");

        ok = true;
        for (int nsm : {1, 3, 7, 13, 41, g_nsm}) {
            for (int n : {std::min(T, 33), std::min(T, 300), T}) {
                float * y2;
                CK(cudaMalloc(&y2, (size_t) n * M * sizeof(float)));
                run(w_d, x_d, K, M, K, n, y2, M, nsm);
                const std::vector<float> h = download(y2, (size_t) n * M);
                ok &= memcmp(h.data(), y.data(), h.size() * sizeof(float)) == 0;
                CK(cudaFree(y2));
            }
        }
        verdict(ok, "bit-identical across grid sizes (K split into 1..32 pieces)");

        ok = true;
        for (int pad_x : {3, 64}) {
            const int n = std::min(T, 65), x_ld = K + pad_x, y_ld = M + 5;
            std::vector<float> xs((size_t) n * x_ld, 0.0f);
            for (int t = 0; t < n; ++t) memcpy(&xs[(size_t) t * x_ld], &x[(size_t) t * K], K * sizeof(float));
            float * xs_d; float * y2;
            CK(cudaMalloc(&xs_d, xs.size() * sizeof(float)));
            CK(cudaMemcpy(xs_d, xs.data(), xs.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&y2, (size_t) n * y_ld * sizeof(float)));
            CK(cudaMemset(y2, 0xFF, (size_t) n * y_ld * sizeof(float)));
            run(w_d, xs_d, x_ld, M, K, n, y2, y_ld, g_nsm);
            const std::vector<float> h = download(y2, (size_t) n * y_ld);
            for (int t = 0; t < n; ++t) {
                ok &= memcmp(&h[(size_t) t * y_ld], &y[(size_t) t * M], M * sizeof(float)) == 0;
                for (int p = M; p < y_ld; ++p) {
                    uint32_t u; memcpy(&u, &h[(size_t) t * y_ld + p], 4);
                    ok &= u == 0xFFFFFFFFu; // nothing written past row M
                }
            }
            CK(cudaFree(xs_d));
            CK(cudaFree(y2));
        }
        verdict(ok, "x_ld = K+3 (scalar loads), K+64 and y_ld = M+5 give the same bits, no writes past M");
    }

    // against FP32 activations and dequantized FP64 weights. Per-token INT8 rounding dominates this error and depends on
    // the data, so the check is that the kernel adds nothing beyond an FP64 product over the same INT8 activations.
    {
        double e2 = 0, i2 = 0, r2 = 0, dot = 0, g2 = 0, mabs = 0;
        const int Tc = std::min(T, 256);
        for (int r = 0; r < M; ++r) {
            std::vector<double> wr(K);
            for (int k = 0; k < K; ++k) wr[k] = A.w(r, k);
            for (int t = 0; t < Tc; ++t) {
                if (edge_tokens && (t == 3 || t == 5 || t == 6)) continue;
                double ref = 0, ideal = 0;
                for (int k = 0; k < K; ++k) {
                    ref   += wr[k] * x[(size_t) t * K + k];
                    ideal += wr[k] * ((double) ah.q[(size_t) t * K + k] * ah.sx[t]);
                }
                const double got = y[(size_t) t * M + r];
                e2 += (got - ref) * (got - ref); i2 += (ideal - ref) * (ideal - ref);
                r2 += ref * ref; dot += got * ref; g2 += got * got;
                mabs = std::max(mabs, fabs(got - ref));
            }
        }
        const double rel = sqrt(e2 / std::max(r2, 1e-300)), rel_i = sqrt(i2 / std::max(r2, 1e-300));
        const double cosv = dot / sqrt(std::max(r2 * g2, 1e-300));
        printf("    vs FP32 activations x dequantized weights (first %d tokens): max abs err %.3e, rel L2 %.3e "
               "(INT8 activations alone: %.3e), cosine %.7f\n", Tc, mabs, rel, rel_i, cosv);
        verdict(rel <= rel_i * 1.001 + 1e-6, "kernel adds no error beyond INT8 activation rounding");
    }

    CK(cudaFree(x_d));
    CK(cudaFree(y_d));
    CK(cudaFree(w_d));
}

// ---------------------------------------------------------------------------------------------------------------------
// microbenchmark on Muse Glimmer shapes

static void bench(int M, int K, int N) {
    q4k_matrix A;
    A.M = M; A.K = K; A.G = K / 256;
    A.raw.resize((size_t) M * A.G * 144);
    rng R(M * 31 + K);
    uint8_t q[256];
    for (size_t b = 0; b < (size_t) M * A.G; ++b) {
        for (int k = 0; k < 256; k += 4) { const uint32_t v = R.u32(); q[k] = v & 15; q[k + 1] = (v >> 4) & 15; q[k + 2] = (v >> 8) & 15; q[k + 3] = (v >> 12) & 15; }
        encode_block(A.raw.data() + b * 144, 0.001f, 0.001f, 1 + R.u32() % 63, R.u32() % 64, q);
    }
    int bad = 1;
    void * w_d = repack_dev(A.raw, ampw4a8::SRC_Q4K, M, K, &bad);
    if (bad) { printf("bench: repack rejected\n"); g_fail++; return; }
    A.raw.clear();
    A.raw.shrink_to_fit();

    std::vector<float> x((size_t) N * K);
    for (auto & v : x) v = R.gauss();
    float * x_d; float * y_d; void * act_d; void * ws_d;
    CK(cudaMalloc(&x_d, x.size() * sizeof(float)));
    CK(cudaMemcpy(x_d, x.data(), x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&y_d, (size_t) N * M * sizeof(float)));
    const size_t ab = ampw4a8::act_bytes(K, N), wsb = std::max<size_t>(ampw4a8::gemm_ws_bytes(M, K, N, g_nsm), 256);
    CK(cudaMalloc(&act_d, ab));
    CK(cudaMalloc(&ws_d, wsb));

    cudaEvent_t e0, e1, e2;
    CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); CK(cudaEventCreate(&e2));
    const int warm = 5, iters = 30;
    for (int i = 0; i < warm; ++i) {
        ampw4a8::quant_act(x_d, K, K, N, act_d, 0);
        ampw4a8::gemm(w_d, act_d, y_d, M, K, N, M, g_nsm, ws_d, 0);
    }
    CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    for (int i = 0; i < iters; ++i) ampw4a8::quant_act(x_d, K, K, N, act_d, 0);
    CK(cudaEventRecord(e1));
    for (int i = 0; i < iters; ++i) ampw4a8::gemm(w_d, act_d, y_d, M, K, N, M, g_nsm, ws_d, 0);
    CK(cudaEventRecord(e2));
    CK(cudaEventSynchronize(e2));
    CK(cudaGetLastError());
    float tq = 0, tg = 0;
    CK(cudaEventElapsedTime(&tq, e0, e1));
    CK(cudaEventElapsedTime(&tg, e1, e2));
    tq /= iters; tg /= iters;
    const double tops = 2.0 * M * (double) N * K / (tg * 1e9);
    const double wbytes = (double) ampw4a8::weight_bytes(M, K);
    const double bytes = wbytes + (double) N * K + (double) N * M * 4;
    printf("  M=%-6d K=%-5d N=%-5d  gemm %8.4f ms  %7.1f TOPS  %7.1f GB/s (weights %.1f MB + int8 act + fp32 out)   act quant %.4f ms\n",
           M, K, N, tg, tops, bytes / (tg * 1e6), wbytes / 1e6, tq);

    CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaEventDestroy(e2));
    CK(cudaFree(x_d)); CK(cudaFree(y_d)); CK(cudaFree(act_d)); CK(cudaFree(ws_d)); CK(cudaFree(w_d));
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

    test_repack_paths();
    test_reject();
    {
        const q4k_matrix A = make_matrix(208, 2304, 7, true, true);
        test_exact("compact Q4U source, edge rows/tokens", A, ampw4a8::SRC_Q4U, make_q4u(A), 2048,
                   {17, 19, 31, 32, 33, 64, 65, 127, 128, 129, 512, 2047}, true);
    }
    {
        const q4k_matrix A = make_matrix(160, 4096, 8, false, true);
        test_exact("raw Q4_K source (any s0)", A, ampw4a8::SRC_Q4K, A.raw, 300, {17, 19, 31, 33, 65, 127, 299}, true);
    }

    if (do_bench) {
        printf("bench (Muse Glimmer shapes, %d SMs; gemm excludes the activation quant):\n", g_nsm);
        bench(19968, 6656, 2048);
        bench(19968, 6656, 32);
        bench(6656, 4096, 2048);
        bench(6656, 4096, 32);
    }

    printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
