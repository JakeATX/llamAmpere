// [M5-MOE] Host emulation of the REAL fused kernel body (ggml-cuda/m5-moe-kern.cuh): no GPU, no nvcc. One OS thread per CUDA
// thread, pthread barriers for __syncthreads and per-warp barriers for the warp intrinsics, the atomics are the compiler's.
// Build + run (as tests/gdp-net-host-emu.cpp):
//   nice g++ -O1 -std=c++17 -pthread -Iggml/src/ggml-cuda tests/test-m5-moe-host-emu.cpp -o /tmp/m5-emu && nice taskset -c 0,1 /tmp/m5-emu
// What it proves: the real index math, the follower scan (ANY number of routes on one expert: 20, 24 and 40 here), tile
// and row coverage, the cross-block completion counter (release add / acquire load) with fewer resident blocks than the grid
// (the blocks that are not resident run later, in waves), both bucket-map and plain id forms, per-route scales, the split
// mode (two launches), against a double-precision reference that dequantises the weights and applies the same Q8_1
// activation rounding. y is pre-filled with NaN: any route the kernel fails to write fails the test.
// What it cannot prove: CUDA memory-model behaviour (x86 TSO is stronger), warp scheduling, performance. The stock
// vec_dot_mxfp4_q8_1 / vec_dot_nvfp4_q8_1 are re-implemented here from their source (tests/m5_moe_ref.py checks that mapping).
#if defined(_MSC_VER) || defined(_WIN32) || defined(__APPLE__) || !defined(__FLT16_MAX__)
// needs pthread barriers (absent on macOS / Windows) and a compiler with _Float16
#include <cstdio>
int main() { std::puts("test-m5-moe-host-emu: skipped (POSIX barriers and _Float16 required)"); return 0; }
#else
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <pthread.h>

// ---------------------------------------------------------------------------------------------- CUDA name shims
struct dim3_ { unsigned x = 0, y = 0, z = 0; };
static thread_local dim3_ threadIdx;
struct EmuBlock { pthread_barrier_t bar, wbar[4]; float fx[128]; unsigned bal[128]; };
static thread_local EmuBlock * g_blk;
#define M5_MOE_HOST_EMU 1
#define __device__
#define __global__
#define __host__
#define __forceinline__ inline
#define __launch_bounds__(...)
static void __syncthreads() { pthread_barrier_wait(&g_blk->bar); }
static float __shfl_xor_sync(unsigned, float v, int off) {
    const int tid = threadIdx.x, wp = tid / 32;
    g_blk->fx[tid] = v; pthread_barrier_wait(&g_blk->wbar[wp]);
    const float r = g_blk->fx[wp * 32 + ((tid & 31) ^ off)]; pthread_barrier_wait(&g_blk->wbar[wp]); return r;
}
static unsigned __ballot_sync(unsigned, bool p) {
    const int tid = threadIdx.x, wp = tid / 32;
    g_blk->bal[tid] = p ? 1u : 0u; pthread_barrier_wait(&g_blk->wbar[wp]);
    unsigned m = 0; for (int l = 0; l < 32; ++l) { m |= g_blk->bal[wp * 32 + l] << l; }
    pthread_barrier_wait(&g_blk->wbar[wp]); return m;
}
static int __ffs(int x) { return __builtin_ffs(x); }
static void __threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
static int atomicAdd(int * p, int v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
static int __ldcg(const int * p) { return *p; }

#define QK8_1 32
struct half2_ { _Float16 x, y; };
typedef half2_ half2;
struct block_q8_1 { half2 ds; int8_t qs[QK8_1]; };
static half2 __floats2half2_rn(float a, float b) { return { (_Float16) a, (_Float16) b }; }
#define QK_MXFP4 32
#define QI_MXFP4 4
#define VDR_MXFP4_Q8_1_MMVQ 2
#define QK_NVFP4 64
#define QI_NVFP4 8
#define VDR_NVFP4_Q8_1_MMVQ 4
static const int KV[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
static double e8m0_half(int e) { return std::ldexp(1.0, e - 128); }
static double ue4m3(int x) { const int u = x == 0x7F ? 0 : (x & 0x7F); return u < 8 ? u * std::ldexp(1.0, -10) : (1 + (u & 7) / 8.0) * std::ldexp(1.0, (u >> 3) - 8); }

// stock vec_dot_mxfp4_q8_1 / vec_dot_nvfp4_q8_1 (vecdotq.cuh), line for line
static float vec_dot_mxfp4_q8_1(const void * vbq, const block_q8_1 * y, const int & kbx, const int & iqs) {
    const uint8_t * b = (const uint8_t *) vbq + (size_t) kbx * 17; const uint8_t * qs = b + 1; int sumi = 0;
    for (int l = 0; l < VDR_MXFP4_Q8_1_MMVQ; ++l) for (int i = 0; i < 4; ++i) {
        const int byte = qs[4 * (iqs + l) + i];
        sumi += KV[byte & 15] * y->qs[4 * (iqs + l) + i] + KV[byte >> 4] * y->qs[4 * (iqs + l + 4) + i];
    }
    return (float) (e8m0_half(b[0]) * (double) (float) y->ds.x * sumi);
}
static float vec_dot_nvfp4_q8_1(const void * vbq, const block_q8_1 * y, const int32_t & kbx, const int32_t & iqs) {
    const uint8_t * b = (const uint8_t *) vbq + (size_t) kbx * 36; const uint8_t * d = b; const uint8_t * qs = b + 4; double sum = 0;
    for (int i = 0; i < VDR_NVFP4_Q8_1_MMVQ / 2; ++i) {
        const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
        const block_q8_1 * q8 = y + (is >> 1); const int i8 = (is & 1) << 2; int sumi = 0;
        for (int j = 0; j < 4; ++j) {
            const int v0 = qs[4 * iqs0 + j], v1 = qs[4 * iqs1 + j];
            sumi += KV[v0 & 15] * q8->qs[4 * (i8 + 0) + j] + KV[v0 >> 4] * q8->qs[4 * (i8 + 2) + j];
            sumi += KV[v1 & 15] * q8->qs[4 * (i8 + 1) + j] + KV[v1 >> 4] * q8->qs[4 * (i8 + 3) + j];
        }
        sum += ue4m3(d[(iqs >> 1) + i]) * (double) (float) q8->ds.x * sumi;
    }
    return (float) sum;
}
#include <thread>
// the kernel source keeps its #pragma unroll lines (nvcc); a host compiler ignores them (-Wunknown-pragmas, an error
// under LLAMA_FATAL_WARNINGS)
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunknown-pragmas"
#endif
#include "m5-moe-kern.cuh"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

// ---------------------------------------------------------------------------------------------- launch
static void launch(const m5_params & P, int phase, int grid, int resident) {
    for (int b0 = 0; b0 < grid; b0 += resident) {
        const int nb = std::min(resident, grid - b0);
        std::vector<EmuBlock *> blk(nb); std::vector<m5_smem *> sm(nb); std::vector<std::thread> th;
        for (int b = 0; b < nb; ++b) {
            blk[b] = new EmuBlock(); sm[b] = new m5_smem();
            pthread_barrier_init(&blk[b]->bar, nullptr, M5_NTHR);
            for (int w = 0; w < 4; ++w) { pthread_barrier_init(&blk[b]->wbar[w], nullptr, 32); }
            for (int t = 0; t < M5_NTHR; ++t) {
                th.emplace_back([&, b, t] { g_blk = blk[b]; threadIdx = { (unsigned) t, 0, 0 }; m5_block_body(P, phase, *sm[b]); });
            }
        }
        for (auto & t : th) { t.join(); }
        for (int b = 0; b < nb; ++b) { pthread_barrier_destroy(&blk[b]->bar); for (int w = 0; w < 4; ++w) pthread_barrier_destroy(&blk[b]->wbar[w]); delete blk[b]; delete sm[b]; }
    }
}

// ---------------------------------------------------------------------------------------------- reference
struct Weights { int fmt; int64_t K, M; int E; std::vector<uint8_t> bytes; size_t row_bytes; };
static Weights make_weights(int fmt, int64_t K, int64_t M, int E, std::mt19937 & rng) {
    Weights w{ fmt, K, M, E, {}, 0 };
    w.row_bytes = fmt == M5_FMT_MXFP4 ? (size_t) (K / 32) * 17 : (size_t) (K / 64) * 36;
    w.bytes.resize(w.row_bytes * M * E);
    for (auto & b : w.bytes) { b = (uint8_t) rng(); }
    const size_t bs = fmt == M5_FMT_MXFP4 ? 17 : 36;   // sane scales, no NaN code
    for (size_t o = 0; o < w.bytes.size(); o += bs) {
        if (fmt == M5_FMT_MXFP4) { w.bytes[o] = (uint8_t) (120 + rng() % 4); }
        else { for (int s = 0; s < 4; ++s) { w.bytes[o + s] = (uint8_t) (0x20 + rng() % 16); } }
    }
    return w;
}
static std::vector<double> dequant_row(const Weights & w, int e, int64_t r) {
    std::vector<double> y(w.K); const uint8_t * row = w.bytes.data() + ((size_t) e * w.M + r) * w.row_bytes;
    if (w.fmt == M5_FMT_MXFP4) {
        for (int b = 0; b < w.K / 32; ++b) { const uint8_t * bl = row + b * 17; const double s = e8m0_half(bl[0]);
            for (int j = 0; j < 16; ++j) { y[b * 32 + j] = KV[bl[1 + j] & 15] * s; y[b * 32 + j + 16] = KV[bl[1 + j] >> 4] * s; } }
    } else {
        for (int b = 0; b < w.K / 64; ++b) { const uint8_t * bl = row + b * 36;
            for (int s = 0; s < 4; ++s) { const double sc = ue4m3(bl[s]);
                for (int j = 0; j < 8; ++j) { const int q = bl[4 + s * 8 + j]; y[b * 64 + s * 16 + j] = KV[q & 15] * sc; y[b * 64 + s * 16 + j + 8] = KV[q >> 4] * sc; } } }
    }
    return y;
}
static std::vector<double> q8_round(const std::vector<double> & v) {   // independent of the kernel: quantise like quantize_q8_1, dequantise
    std::vector<double> o(v.size());
    for (size_t b = 0; b < v.size(); b += 32) {
        float amax = 0; for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs((float) v[b + i]));
        const float d = amax / 127.0f; const double dh = (double) (float) (_Float16) d;
        for (int i = 0; i < 32; ++i) { const int q = amax == 0.0f ? 0 : (int) std::round((float) v[b + i] / d); o[b + i] = dh * q; }
    }
    return o;
}
static double act_d(double z, double c) { const double v = std::tanh(z / c) * c; return v > 0 ? v * v : 0.0; }

struct Case {
    const char * name; int fmt0, fmt1; int T, R; int E0, E1; bool maps, scaled; int resident, grid, phase_mode; // phase_mode 0 single launch, 1 split
    std::vector<int> force_expert;   // if non-empty: every route uses this logical expert (one list entry per token, repeated)
};

static bool run_case(const Case & c, std::mt19937 & rng) {
    const int K1 = 128, F = 256, Q = c.T * c.R, ng = c.E1 > 0 ? 2 : 1, E_all = c.E0 + c.E1;
    Weights up[2] = { make_weights(c.fmt0, K1, F, c.E0, rng), make_weights(c.fmt1, K1, F, std::max(c.E1, 1), rng) };
    Weights dn[2] = { make_weights(c.fmt0, F, K1, c.E0, rng), make_weights(c.fmt1, F, K1, std::max(c.E1, 1), rng) };
    std::vector<float> x((size_t) c.T * K1); { std::normal_distribution<float> nd(0, 1.5f); for (auto & v : x) v = nd(rng); }
    std::vector<int32_t> logical((size_t) Q), ids[2] = { std::vector<int32_t>((size_t) Q, -1), std::vector<int32_t>((size_t) Q, -1) };
    for (int t = 0; t < c.T; ++t) for (int r = 0; r < c.R; ++r) {
        int e = c.force_expert.empty() ? (int) (rng() % E_all) : c.force_expert[0];
        if (c.force_expert.empty() && r == c.R - 1 && t % 3 == 1 && E_all > 3) e = -1;          // a route no group owns
        const size_t q = (size_t) t * c.R + r; logical[q] = e;
        if (e >= 0) { if (e < c.E0) ids[0][q] = e; else ids[1][q] = e - c.E0; }
    }
    std::vector<float> maps[2];
    for (int g = 0; g < 2; ++g) { maps[g].assign(E_all + 1, -1.0f); for (int e = 0; e < E_all; ++e) if ((e < c.E0) == (g == 0)) maps[g][e] = (float) (g == 0 ? e : e - c.E0); }
    std::vector<float> rs[2]; if (c.scaled) for (int g = 0; g < 2; ++g) { rs[g].resize(2 * Q); for (auto & v : rs[g]) v = 0.5f + (rng() % 8) * 0.25f; }

    m5_params P = {}; P.ng = ng;
    for (int g = 0; g < ng; ++g) {
        m5_grp & G = P.g[g];
        G.up = (const char *) up[g].bytes.data(); G.up_nb1 = (int64_t) up[g].row_bytes; G.up_nb2 = (int64_t) (up[g].row_bytes * F);
        G.dn = (const char *) dn[g].bytes.data(); G.dn_nb1 = (int64_t) dn[g].row_bytes; G.dn_nb2 = (int64_t) (dn[g].row_bytes * K1);
        G.ids = c.maps ? logical.data() : ids[g].data(); G.ids_nb0 = 4; G.ids_nb1 = (int64_t) c.R * 4;
        G.rs = c.scaled ? rs[g].data() : nullptr; G.map = c.maps ? maps[g].data() : nullptr; G.map_n = c.maps ? E_all + 1 : 0;
        G.up_fmt = g == 0 ? c.fmt0 : c.fmt1; G.dn_fmt = G.up_fmt; G.n_e = up[g].E;
    }
    std::vector<float> y((size_t) Q * K1, std::nanf(""));                     // NaN: an unwritten route fails
    std::vector<block_q8_1> hq((size_t) Q * (F / 32)); std::vector<int> ctr((size_t) Q + 2, 0);
    P.x = x.data(); P.y = y.data(); P.hq = hq.data(); P.ticket = ctr.data(); P.done = ctr.data() + 2;
    P.K1 = K1; P.F = F; P.R = c.R; P.T = c.T; P.Q = Q; P.nU = F / M5_UT; P.nD = K1 / M5_DT; P.limit = 16.0f; P.inv_limit = 1.0f / 16.0f;
    if (c.phase_mode == 0) { launch(P, 0, c.grid, c.resident); }
    else { launch(P, 1, c.grid, c.resident); launch(P, 2, c.grid, c.resident); }

    // reference
    double worst = 0, ymax = 0; int bad = 0;
    for (size_t q = 0; q < (size_t) Q; ++q) {
        const int t = (int) (q / c.R); int g = -1, e = -1;
        for (int gi = 0; gi < ng && g < 0; ++gi) { const int id = c.maps ? (logical[q] >= 0 ? (int) maps[gi][logical[q]] : -1) : ids[gi][q]; if (id >= 0 && id < up[gi].E) { g = gi; e = id; } }
        std::vector<double> yy(K1, 0.0);
        if (g >= 0) {
            std::vector<double> xv(x.begin() + (size_t) t * K1, x.begin() + (size_t) (t + 1) * K1), xd = q8_round(xv), h(F);
            for (int f = 0; f < F; ++f) { double z = 0; const auto row = dequant_row(up[g], e, f); for (int k = 0; k < K1; ++k) z += row[k] * xd[k];
                h[f] = act_d(z * (c.scaled ? rs[g][q] : 1.0), 16.0); }
            const auto hd = q8_round(h);
            for (int d = 0; d < K1; ++d) { double z = 0; const auto row = dequant_row(dn[g], e, d); for (int k = 0; k < F; ++k) z += row[k] * hd[k]; yy[d] = z * (c.scaled ? rs[g][Q + q] : 1.0); }
        }
        for (int d = 0; d < K1; ++d) { const float got = y[q * K1 + d]; if (!std::isfinite(got)) { ++bad; continue; } ymax = std::max(ymax, std::fabs(yy[d])); worst = std::max(worst, std::fabs(got - yy[d])); }
    }
    const double rel = worst / std::max(ymax, 1e-30);
    const bool ok = bad == 0 && rel < 5e-3;
    printf("%s %-58s routes=%3d grid=%d resident=%d %s unwritten=%d rel=%.2e\n", ok ? "PASS" : "FAIL", c.name, Q, c.grid, c.resident, c.phase_mode ? "split" : "single", bad, rel);
    return ok;
}

int main() {
    std::mt19937 rng(20261217); bool ok = true;
    const int MX = M5_FMT_MXFP4, NV = M5_FMT_NVFP4;
    const std::vector<Case> cases = {
        { "20 routes on ONE expert (T=2, R=10, the review's input)", MX, MX, 2, 10, 3, 0, false, false, 2, 5, 0, { 0 } },
        { "24 tokens on one expert (R=1)",                         MX, MX, 24, 1, 3, 0, false, false, 2, 5, 0, { 1 } },
        { "40 tokens on one expert, scaled",                       MX, MX, 40, 1, 2, 0, false, true,  2, 5, 0, { 1 } },
        { "random, MXFP4 + NVFP4 groups, skipped routes",          MX, NV, 7, 3, 3, 3, false, false, 2, 6, 0, {} },
        { "bucket maps, scaled",                                   MX, NV, 7, 3, 3, 3, true,  true,  2, 6, 0, {} },
        { "grid 9 blocks, ONE resident at a time (waves)",         MX, MX, 6, 3, 4, 0, false, false, 1, 9, 0, {} },
        { "grid 6 blocks, three resident",                         NV, MX, 6, 3, 2, 2, false, false, 3, 6, 0, {} },
        { "split mode (two launches)",                             MX, NV, 6, 3, 3, 3, false, false, 2, 6, 1, {} },
        { "split mode, 20 routes on one expert",                   MX, MX, 2, 10, 3, 0, false, false, 2, 5, 1, { 2 } },
    };
    for (const Case & c : cases) { ok &= run_case(c, rng); }
    printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
#endif
