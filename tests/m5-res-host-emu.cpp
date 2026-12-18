// [M5-RES] Host emulation of the m5_res_kernel body (no GPU, no nvcc). Build + run:
//   nice g++ -O1 -std=c++17 -pthread -ffp-contract=off tests/m5-res-host-emu.cpp -o /tmp/m5-res-emu && nice taskset -c 0,1 /tmp/m5-res-emu
// One OS thread per CUDA thread, pthread barriers for __syncthreads and per-warp barriers for __shfl_xor_sync. The REAL kernel
// source (ggml/src/ggml-cuda/m5-res.cu) is included, so its index math, strides and maths are what is checked, against
//   (a) the NemoChonk residual maths written straight from the reference graph (refs/pr/35028 src/models/nemochonk.cpp
//       lines 216-225), in double, on the reference's stream-innermost [3, n_embd*n_tokens] layout, and
//   (b) the same operations in float in the order of the unfused graph: the new streams must match BIT FOR BIT, the
//       normalized reads to 1e-6 relative (only the sum of squares is reduced in a different order), NaN pattern included.
#if defined(_MSC_VER) || defined(_WIN32)
#include <cstdio>
int main() { std::puts("m5-res-host-emu: skipped (POSIX threads required)"); return 0; }
#else
#include <cstdint>
#include <cmath>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <thread>
#include <random>
#include <algorithm>
#include <pthread.h>
struct dim3_ { unsigned x = 0, y = 0, z = 0; };
static thread_local dim3_ blockIdx, threadIdx;
static pthread_barrier_t g_bar; static pthread_barrier_t g_wbar[32]; static float g_x[1024];
static void __syncthreads() { pthread_barrier_wait(&g_bar); }
static float __shfl_xor_sync(unsigned, float v, int off, int = 32) {
    const int tid = threadIdx.x, wp = tid / 32, lane = tid % 32;
    g_x[tid] = v; pthread_barrier_wait(&g_wbar[wp]);
    float r = g_x[wp * 32 + (lane ^ off)]; pthread_barrier_wait(&g_wbar[wp]); return r;
}
// -use_fast_math (ggml-cuda/CMakeLists.txt) flushes subnormal operands and results to zero: emulate it, so a scale that is subnormal fails here too
static float m5_ftz(float x) { return std::fabs(x) < FLT_MIN ? std::copysign(0.0f, x) : x; }
static float __fmul_rn(float a, float b) { volatile float r = m5_ftz(m5_ftz(a) * m5_ftz(b)); return r; }
static float __fadd_rn(float a, float b) { volatile float r = m5_ftz(m5_ftz(a) + m5_ftz(b)); return r; }
static float __fmaf_rn(float a, float b, float c) { return m5_ftz(std::fmaf(m5_ftz(a), m5_ftz(b), m5_ftz(c))); }
static int   __float_as_int(float x) { int r; std::memcpy(&r, &x, 4); return r; }
static float __int_as_float(int x) { float r; std::memcpy(&r, &x, 4); return r; }
static float m5_emu_rsqrtf(float x) { return m5_ftz(1.0f / sqrtf(m5_ftz(x))); }
#define rsqrtf m5_emu_rsqrtf
#define __global__
#define __forceinline__ inline
#define __device__
#define __launch_bounds__(...)
#define __restrict__
#define __shared__ static
using std::isinf;
#define M5_RES_HOST_EMU 1
#include "../ggml/src/ggml-cuda/m5-res.cu"

template <int NT, int K>
static void launch(const float * S, const float * U, const float * mix, const float * ws, const float * rd0, const float * g0,
                   const float * rd1, const float * g1, float * dst, int E, int64_t T, int64_t sS0, int64_t sS1, int64_t sS2,
                   int64_t sU1, float eps, int has_up, int n_read, int fma) {
    for (int64_t t = 0; t < T; ++t) {
        pthread_barrier_init(&g_bar, nullptr, NT);
        for (int w = 0; w < NT / 32; ++w) pthread_barrier_init(&g_wbar[w], nullptr, 32);
        std::vector<std::thread> th;
        for (int i = 0; i < NT; ++i) th.emplace_back([&, i, t] {
            blockIdx = { (unsigned) t, 0, 0 }; threadIdx = { (unsigned) i, 0, 0 };
            m5_res_kernel<NT, K>(S, U, mix, ws, rd0, g0, rd1, g1, dst, E, sS0, sS1, sS2, sU1, eps, has_up, n_read, fma);
        });
        for (auto & x : th) x.join();
        pthread_barrier_destroy(&g_bar); for (int w = 0; w < NT / 32; ++w) pthread_barrier_destroy(&g_wbar[w]);
    }
}

// big: 1 = stream 0 of the last token is 1e18 (the sum of squares overflows FP32, the rms is finite) and read 1 stays normal; 2 = all
// three streams 3e18; 3 = stream 0 is 3e38 (finite, near FLT_MAX); 4 = the reviewed case: stream 0 = 3e38 everywhere, the other
// streams zero, read weights 0.5 / 0.25 / 0.25 (1/1.5e38 is subnormal)
struct Case { int E; int64_t T; bool has_up; int n_read; bool pr_layout; bool full_mix; int nt; int fma; int nan_mode; int big = 0; };

static int run(const Case & c, std::mt19937 & rng) {
    const int E = c.E; const int64_t T = c.T; const float eps = 1e-5f;
    std::uniform_real_distribution<float> d(-1.5f, 1.5f), dg(0.5f, 1.5f), dr(0.05f, 0.95f);
    // streams, one logical array S[t][s][c] stored per layout
    std::vector<float> Sl((size_t) E * 3 * T), U((size_t) E * T);
    auto idx = [&](int64_t t, int s, int col) -> size_t { return c.pr_layout ? (size_t) (col + (size_t) E * t) * 3 + s : (size_t) col + (size_t) E * s + (size_t) 3 * E * t; };
    for (int64_t t = 0; t < T; ++t) for (int s = 0; s < 3; ++s) for (int col = 0; col < E; ++col) Sl[idx(t, s, col)] = d(rng);
    for (auto & x : U) x = d(rng);
    float mix[9] = {0}, ws[3], rd0[3], rd1[3];
    for (int o = 0; o < 3; ++o) { ws[o] = 2.0f * dr(rng); rd0[o] = dr(rng); rd1[o] = dr(rng); mix[o * 3 + o] = 1.0f - 0.1f * dr(rng); }
    if (c.full_mix) for (int i = 0; i < 9; ++i) if (i % 4) mix[i] = 0.1f * d(rng);
    std::vector<float> g0(E), g1(E); for (auto & x : g0) x = dg(rng); for (auto & x : g1) x = dg(rng);
    if (c.big == 1 || c.big == 3) { for (int col = 0; col < E; ++col) Sl[idx(T - 1, 0, col)] = c.big == 3 ? 3e38f : 1e18f; }
    if (c.big == 2) { for (int s = 0; s < 3; ++s) for (int col = 0; col < E; ++col) Sl[idx(T - 1, s, col)] = 3e18f; }
    if (c.big == 4) { for (int col = 0; col < E; ++col) { Sl[idx(T - 1, 0, col)] = 3e38f; Sl[idx(T - 1, 1, col)] = 0.0f; Sl[idx(T - 1, 2, col)] = 0.0f; } rd0[0] = 0.5f; rd0[1] = rd0[2] = 0.25f; }
    if (c.big == 1) { rd1[0] = 0.0f; rd1[1] = 0.4f; rd1[2] = 0.6f; }
    if (c.nan_mode == 1) Sl[idx(T - 1, 1, E / 2)] = NAN;                       // NaN in the last token only
    if (c.nan_mode == 2) { Sl[idx(0, 2, 3)] = INFINITY; mix[1 * 3 + 2] = 0.0f; mix[0 * 3 + 2] = 0.0f; } // inf x zero coefficient = NaN, as unfused

    const int nslot = (c.has_up ? 3 : 0) + c.n_read;
    std::vector<float> dst((size_t) E * nslot * T, -777.0f);
    const int64_t sS0 = c.pr_layout ? 3 : 1, sS1 = c.pr_layout ? 1 : E, sS2 = c.pr_layout ? 3 * (int64_t) E : 3 * (int64_t) E;
    const int64_t sU1 = E; const int fma = c.fma;
    #define ARGS Sl.data(), c.has_up ? U.data() : nullptr, c.has_up ? mix : nullptr, c.has_up ? ws : nullptr, rd0, g0.data(), \
        c.n_read > 1 ? rd1 : nullptr, c.n_read > 1 ? g1.data() : nullptr, dst.data(), E, T, sS0, sS1, sS2, sU1, eps, c.has_up, c.n_read, fma
    if (c.nt == 256 && E <= 4096) launch<256, 16>(ARGS);
    else if (c.nt == 256) launch<256, 32>(ARGS);
    else if (E <= 4096) launch<1024, 4>(ARGS);
    else launch<1024, 8>(ARGS);

    // references
    int bad = 0; double worst_x = 0, worst_d = 0;
    for (int64_t t = 0; t < T; ++t) {
        std::vector<float> nf[3]; std::vector<double> nd[3];
        for (int s = 0; s < 3; ++s) { nf[s].resize(E); nd[s].resize(E); }
        for (int col = 0; col < E; ++col) {
            float a[3]; double ad[3];
            for (int s = 0; s < 3; ++s) { a[s] = Sl[idx(t, s, col)]; ad[s] = a[s]; }
            for (int o = 0; o < 3; ++o) {
                if (c.has_up) {
                    float acc = mix[o * 3] * a[0]; acc += mix[o * 3 + 1] * a[1]; acc += mix[o * 3 + 2] * a[2];
                    float wu = ws[o] * U[(size_t) col + (size_t) E * t];
                    nf[o][col] = c.fma ? std::fmaf(ws[o], U[(size_t) col + (size_t) E * t], c.fma ? std::fmaf(mix[o*3+2], a[2], std::fmaf(mix[o*3+1], a[1], mix[o*3]*a[0])) : acc) : acc + wu;
                    nd[o][col] = (double) mix[o * 3] * ad[0] + (double) mix[o * 3 + 1] * ad[1] + (double) mix[o * 3 + 2] * ad[2] + (double) ws[o] * U[(size_t) col + (size_t) E * t];
                    const float got = dst[(size_t) t * nslot * E + (size_t) o * E + col];
                    const bool nan_ok = std::isnan(got) == std::isnan(nf[o][col]);
                    if (!nan_ok || (!std::isnan(got) && !c.fma && got != nf[o][col])) { if (bad < 5) printf("  S' mismatch t=%lld o=%d col=%d got=%a want=%a\n", (long long) t, o, col, got, nf[o][col]); ++bad; }
                    if (!std::isnan(got) && std::isfinite(nd[o][col])) worst_d = std::max(worst_d, fabs((double) got - nd[o][col]) / (1.0 + fabs(nd[o][col])));
                } else { nf[o][col] = a[o]; nd[o][col] = ad[o]; }
            }
        }
        for (int j = 0; j < c.n_read; ++j) {
            const float * r = j ? rd1 : rd0; const std::vector<float> & g = j ? g1 : g0;
            std::vector<float> v(E); std::vector<double> vd(E); double ss = 0, ssd = 0;
            for (int col = 0; col < E; ++col) {
                float x = r[0] * nf[0][col]; x += r[1] * nf[1][col]; x += r[2] * nf[2][col];
                if (c.fma) x = std::fmaf(r[2], nf[2][col], std::fmaf(r[1], nf[1][col], r[0] * nf[0][col]));
                v[col] = x; ss += (double) x * x;
                vd[col] = (double) r[0] * nd[0][col] + (double) r[1] * nd[1][col] + (double) r[2] * nd[2][col]; ssd += vd[col] * vd[col];
            }
            const bool chain_ok = std::isfinite((float) (ss / E)); const float sc = 1.0f / sqrtf((float) (ss / E) + eps); const double scd = 1.0 / sqrt(ssd / E + (double) eps);
            for (int col = 0; col < E; ++col) {
                const float want = (sc * v[col]) * g[col]; const double wd = scd * vd[col] * g[col];
                const float got = dst[(size_t) t * nslot * E + (size_t) ((c.has_up ? 3 : 0) + j) * E + col];
                if (std::isnan(want) || std::isnan(got)) { if (std::isnan(want) != std::isnan(got)) { if (bad < 5) printf("  nan pattern read%d t=%lld col=%d got=%g want=%g\n", j, (long long) t, col, got, want); ++bad; } continue; }
                const double rel = chain_ok ? fabs((double) got - (double) want) / (1e-3 + fabs((double) want)) : 0.0;
                worst_x = std::max(worst_x, rel);
                if (rel > 2e-6) { if (bad < 5) printf("  read%d mismatch t=%lld col=%d got=%g want=%g\n", j, (long long) t, col, got, want); ++bad; }
                worst_d = std::max(worst_d, fabs((double) got - wd) / (1.0 + fabs(wd)));
                if (std::isinf(got) || got == 0.0f && std::fabs(wd) > 1e-3) { if (bad < 5) printf("  read%d wrong zero/inf t=%lld col=%d got=%g want(double)=%g\n", j, (long long) t, col, got, wd); ++bad; }
            }
        }
    }
    const bool ok = bad == 0 && worst_d < 2e-6;
    printf("%s E=%d T=%lld up=%d reads=%d %s %s nt=%d fma=%d nan=%d: vs-float-chain worst %.2e, vs-double worst %.2e, bad=%d\n", ok ? "PASS" : "FAIL",
           E, (long long) T, (int) c.has_up, c.n_read, c.pr_layout ? "stream-innermost" : "embd-innermost", c.full_mix ? "full-mix" : "diag-mix", c.nt, fma, c.nan_mode, worst_x, worst_d, bad);
    return ok ? 0 : 1;
}

int main() {
    std::mt19937 rng(12345); int fails = 0;
    // Nano shape: n_embd 3072; tokens 1..8 (decode, draft verification) and a larger batch
    for (int T : { 1, 2, 3, 8 }) for (bool pr : { false, true }) fails += run({ 3072, T, true, 2, pr, false, 1024, 0, 0 }, rng);
    fails += run({ 3072, 5, true, 1, false, true, 1024, 0, 0 }, rng);    // full (non-diagonal) mix
    fails += run({ 3072, 3, false, 2, false, false, 1024, 0, 0 }, rng);  // read only (the first read of the model)
    fails += run({ 3072, 3, false, 1, true, false, 1024, 0, 0 }, rng);   // read only, one read, reference layout
    fails += run({ 3072, 70, true, 1, false, false, 256, 0, 0 }, rng);   // prefill block shape, many tokens
    fails += run({ 3072, 3, true, 2, false, true, 1024, 1, 0 }, rng);    // the FMA rounding switch
    fails += run({ 3072, 4, true, 2, false, true, 1024, 0, 1 }, rng);    // NaN in the last token only
    fails += run({ 3072, 2, true, 2, true,  true, 1024, 0, 2 }, rng);    // inf x zero coefficient must give NaN like the unfused chain
    // odd widths and the wide-row instantiations
    fails += run({ 4096, 2, true, 2, false, false, 1024, 0, 0 }, rng);
    fails += run({ 3000, 2, true, 2, true, false, 256, 0, 0 }, rng);
    fails += run({ 5000, 2, true, 2, false, false, 1024, 0, 0 }, rng);
    fails += run({ 7000, 2, true, 2, false, false, 256, 0, 0 }, rng);
    fails += run({ 31, 3, true, 2, false, false, 256, 0, 0 }, rng);
    // finite inputs whose squares overflow FP32 (the reviewed 1e18 case, both block shapes, one read overflowing and the other not)
    fails += run({ 3072, 1, false, 2, false, false, 1024, 0, 0, 1 }, rng);   // read-only, 1e18
    fails += run({ 3072, 2, true,  2, false, false, 1024, 0, 0, 1 }, rng);
    fails += run({ 3072, 70, true, 2, true,  false, 256, 0, 0, 2 }, rng);
    fails += run({ 3072, 2, true,  1, false, false, 1024, 0, 0, 3 }, rng);   // 3e38, near FLT_MAX
    fails += run({ 5000, 2, true,  2, false, false, 1024, 0, 0, 2 }, rng);
    fails += run({ 3072, 1, false, 1, false, false, 1024, 0, 0, 4 }, rng);   // the reviewed -use_fast_math case
    fails += run({ 3072, 3, false, 1, true,  false, 256, 0, 0, 4 }, rng);
    fails += run({ 3072, 2, false, 2, false, false, 1024, 0, 0, 4 }, rng);   // second read normal
    printf("m5-res-host-emu: %s (%d failing cases)\n", fails ? "FAIL" : "OK", fails);
    return fails ? 1 : 0;
}
#endif
