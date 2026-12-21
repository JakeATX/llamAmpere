// [M5-GDP] Host emulation of the gdp_net_cuda kernel body (no GPU, no nvcc). Build + run:
//   nice g++ -O1 -std=c++17 -pthread tests/gdp-net-host-emu.cpp -o /tmp/gdp-emu && nice taskset -c 0,1 /tmp/gdp-emu   (~25 s)
// Host emulation of the gdp_net_cuda kernel body: one OS thread per CUDA thread, pthread barriers for
// __syncthreads and per-warp barriers for __shfl_xor_sync. Checks the real kernel source's index math and maths.
#if defined(_MSC_VER) || defined(_WIN32)
// needs POSIX pthread barriers: skipped on native Windows / MSVC builds
#include <cstdio>
int main() { std::puts("gdp-net-host-emu: skipped (POSIX threads required)"); return 0; }
#else
#include <cstdint>
#include <cmath>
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
static dim3_ blockDim;
static pthread_barrier_t g_bar; static pthread_barrier_t g_wbar[16]; static float g_x[1024];
static void __syncthreads() { pthread_barrier_wait(&g_bar); }
static float __shfl_xor_sync(unsigned, float v, int off, int = 32) {
    const int tid = threadIdx.y * 32 + threadIdx.x, wp = threadIdx.y;
    g_x[tid] = v; pthread_barrier_wait(&g_wbar[wp]);
    float r = g_x[wp * 32 + (threadIdx.x ^ off)]; pthread_barrier_wait(&g_wbar[wp]); return r;
}
#define __global__
#define __forceinline__ inline
#define __device__
#define __launch_bounds__(...)
#define __shared__ static
using std::min; using std::max;
#define GDP_NET_HOST_EMU 1
#include "../ggml/src/ggml-cuda/gdp-net.cu"

template <int NW, int NC, int TILE, bool RANK3>
static void launch(const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & v, const std::vector<float> & beta,
                   const std::vector<float> & decay, const std::vector<float> & st, const std::vector<int32_t> * lens, std::vector<float> & dst,
                   int64_t H, int64_t N, int64_t T, int64_t S, int n_snap) {
    const int D = 128, DV = 64, R = 3;
    const dim3_ grid = { (unsigned) H, (unsigned) S, (unsigned) (DV / (NW * NC)) };
    blockDim = { 32, NW, 1 };
    for (unsigned bz = 0; bz < grid.z; ++bz) for (unsigned by = 0; by < grid.y; ++by) for (unsigned bx = 0; bx < grid.x; ++bx) {
        pthread_barrier_init(&g_bar, nullptr, 32 * NW);
        for (int w = 0; w < NW; ++w) pthread_barrier_init(&g_wbar[w], nullptr, 32);
        std::vector<std::thread> th;
        for (int w = 0; w < NW; ++w) for (int l = 0; l < 32; ++l) th.emplace_back([&, w, l, bx, by, bz] {
            blockIdx = { bx, by, bz }; threadIdx = { (unsigned) l, (unsigned) w, 0 };
            gdp_net_cuda<NW, NC, TILE, RANK3>(q.data(), k.data(), v.data(), beta.data(), decay.data(), st.data(),
                lens ? lens->data() : nullptr, dst.data(), H, N, T, S, n_snap,
                D, D * H, D, D * H, (int64_t) D * H * R, DV, DV * H, (int64_t) DV * H * R, 1.0f / sqrtf((float) D));
        });
        for (auto & t : th) t.join();
        pthread_barrier_destroy(&g_bar); for (int w = 0; w < NW; ++w) pthread_barrier_destroy(&g_wbar[w]);
    }
}

static double ref_and_compare(const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & v, const std::vector<float> & beta,
        const std::vector<float> & decay, const std::vector<float> & st, const std::vector<int32_t> * lens, const std::vector<float> & dst,
        int64_t H, int64_t N, int64_t T, int64_t S, int n_snap, int & bad) {
    const int D = 128, DV = 64, R = 3; double worst = 0; bad = 0;
    const float SENT = 12345.0f; const float * snaps = dst.data() + DV * H * N; const int64_t ss = (int64_t) D * DV * H * S;
    auto chk = [&](float got, float want, double & num, double & den) {
        if (!std::isfinite(got) || !std::isfinite(want)) { ++bad; return; }      // NaN / Inf anywhere written fails the case
        num += (double) (got - want) * (got - want); den += (double) want * want; };
    double num = 0, den = 0, snum = 0, sden = 0;
    for (int64_t seq = 0; seq < S; ++seq) for (int64_t h = 0; h < H; ++h) {
        const int64_t len = lens ? (*lens)[seq] : T; const int64_t head = seq * H + h;
        std::vector<double> s(st.begin() + head * D * DV, st.begin() + (head + 1) * D * DV);   // s[j*D+i]
        for (int64_t t = 0; t < len; ++t) {
            const int64_t n = seq * T + t;
            const double e = exp((double) decay[n * H + h]); for (auto & x : s) x *= e;
            for (int a = 0; a < R; ++a) {
                const float * ka = &k[((n * R + a) * H + h) * D]; const float * va = &v[((n * R + a) * H + h) * DV]; const double b = beta[(n * R + a) * H + h];
                std::vector<double> dl(DV);
                for (int j = 0; j < DV; ++j) { double sum = 0; for (int i = 0; i < D; ++i) sum += s[j * D + i] * ka[i]; dl[j] = (va[j] - sum) * b; }
                for (int j = 0; j < DV; ++j) for (int i = 0; i < D; ++i) s[j * D + i] += ka[i] * dl[j];
            }
            const float * qn = &q[(n * H + h) * D];
            for (int j = 0; j < DV; ++j) { double sum = 0; for (int i = 0; i < D; ++i) sum += s[j * D + i] * qn[i];
                chk(dst[(n * H + h) * DV + j], (float) (sum / sqrt((double) D)), num, den); }
            const int64_t slot = len - 1 - t;
            if (slot < n_snap) for (int x = 0; x < D * DV; ++x) chk(snaps[slot * ss + head * D * DV + x], (float) s[x], snum, sden);
        }
        if (len == 0) for (int x = 0; x < D * DV; ++x) chk(snaps[head * D * DV + x], (float) s[x], snum, sden);
        for (int64_t t = len; t < T; ++t) for (int j = 0; j < DV; ++j) if (dst[((seq * T + t) * H + h) * DV + j] != 0.0f) ++bad;     // padded rows zero
        for (int64_t slot = std::max<int64_t>(len, 1); slot < n_snap; ++slot)                                                      // untouched slots keep the sentinel
            for (int x = 0; x < D * DV; ++x) if (snaps[slot * ss + head * D * DV + x] != SENT) { ++bad; break; }
    }
    return std::max(num / std::max(den, 1e-30), snum / std::max(sden, 1e-30));
}

// Literal F32 transcription of ggml-cuda/gated_delta_net.cu (non-TC exact path: gated_delta_net_cuda / ilp / r16 / khshare)
// with the same 4-rows-per-lane accumulation order and 16,8,4,2,1 xor-butterfly reduction. Sequential gdp_net_cuda
// (RANK3=false) must match every single output and snapshot bit (0 differing uint32 words).
static int compare_bit_exact_vs_gdn(const std::vector<float> & q, const std::vector<float> & k, const std::vector<float> & v,
        const std::vector<float> & beta, const std::vector<float> & decay, const std::vector<float> & st,
        const std::vector<int32_t> * lens, const std::vector<float> & dst,
        int64_t H, int64_t N, int64_t T, int64_t S, int n_snap) {
    const int D = 128, DV = 64, R = 3, RPL = D / 32;
    const float scale = 1.0f / sqrtf((float) D);
    const float * snaps = dst.data() + DV * H * N;
    const int64_t ss = (int64_t) D * DV * H * S;
    int diffs = 0;
    auto eq_bits = [&](float a, float b) {
        uint32_t ua, ub;
        memcpy(&ua, &a, sizeof(ua));
        memcpy(&ub, &b, sizeof(ub));
        if (ua != ub) { ++diffs; }
    };
    auto butterfly = [](float lane_vals[32]) {
        for (int off = 16; off > 0; off >>= 1) {
            float tmp[32];
            for (int l = 0; l < 32; ++l) {
                tmp[l] = lane_vals[l] + lane_vals[l ^ off];
            }
            for (int l = 0; l < 32; ++l) {
                lane_vals[l] = tmp[l];
            }
        }
    };
    for (int64_t seq = 0; seq < S; ++seq) for (int64_t h = 0; h < H; ++h) {
        const int64_t len = lens ? (*lens)[seq] : T;
        const int64_t head = seq * H + h;
        std::vector<float> s(st.begin() + head * D * DV, st.begin() + (head + 1) * D * DV);
        for (int64_t t = 0; t < len; ++t) {
            const int64_t n = seq * T + t;
            const float * qn = &q[(n * H + h) * D];
            const float dg = expf(decay[n * H + h]);
            float attn_out[DV];
            for (int j = 0; j < DV; ++j) {
                float * col = &s[j * D];
                for (int a = 0; a < R; ++a) {
                    const float * ka = &k[((n * R + a) * H + h) * D];
                    const float va = v[((n * R + a) * H + h) * DV + j];
                    const float ba = beta[(n * R + a) * H + h];
                    const float g_val = (a == 0) ? dg : expf(0.0f);
                    float kv[32];
                    for (int l = 0; l < 32; ++l) {
                        float acc = 0.0f;
                        for (int r = 0; r < RPL; ++r) {
                            acc += col[r * 32 + l] * ka[r * 32 + l];
                        }
                        kv[l] = acc;
                    }
                    butterfly(kv);
                    const float delta = (va - g_val * kv[0]) * ba;
                    for (int l = 0; l < 32; ++l) {
                        for (int r = 0; r < RPL; ++r) {
                            const int idx = r * 32 + l;
                            col[idx] = g_val * col[idx] + ka[idx] * delta;
                        }
                    }
                }
                float ap[32];
                for (int l = 0; l < 32; ++l) {
                    float acc = 0.0f;
                    for (int r = 0; r < RPL; ++r) {
                        acc += col[r * 32 + l] * qn[r * 32 + l];
                    }
                    ap[l] = acc;
                }
                butterfly(ap);
                attn_out[j] = ap[0] * scale;
            }
            for (int j = 0; j < DV; ++j) {
                eq_bits(dst[(n * H + h) * DV + j], attn_out[j]);
            }
            const int64_t slot = len - 1 - t;
            if (slot < n_snap) {
                for (int x = 0; x < D * DV; ++x) {
                    eq_bits(snaps[slot * ss + head * D * DV + x], s[x]);
                }
            }
        }
        if (len == 0) {
            for (int x = 0; x < D * DV; ++x) {
                eq_bits(snaps[head * D * DV + x], s[x]);
            }
        }
    }
    return diffs;
}

template <int NW, int NC, int TILE, bool RANK3>
static bool run(const char * name, int64_t T, int64_t S, int64_t H, int n_snap, std::vector<int32_t> lens_v, std::mt19937 & rng) {
    const int D = 128, DV = 64, R = 3; const int64_t N = T * S;
    std::normal_distribution<float> nd(0, 1); std::uniform_real_distribution<float> ud(0.05f, 0.98f);
    auto unit = [&](std::vector<float> & x, int64_t rows) { for (int64_t r = 0; r < rows; ++r) { double ss = 0; for (int i = 0; i < D; ++i) { x[r * D + i] = nd(rng); ss += x[r * D + i] * x[r * D + i]; }
        for (int i = 0; i < D; ++i) x[r * D + i] /= sqrt(ss); } };
    std::vector<float> q(D * H * N), k(D * H * R * N), v(DV * H * R * N), beta(H * R * N), decay(H * N), st((int64_t) D * DV * H * S);
    unit(q, H * N); unit(k, H * R * N); for (auto & x : v) x = nd(rng); for (auto & x : beta) x = ud(rng);
    for (auto & x : decay) x = -std::fabs(nd(rng)) * 0.7f; for (auto & x : st) x = 0.3f * nd(rng);
    std::vector<float> dst(DV * H * N + (int64_t) n_snap * D * DV * H * S, 12345.0f);
    // attention rows are always written; sentinel only matters for the snapshot slots
    for (int64_t i = 0; i < DV * H * N; ++i) dst[i] = 777.0f;
    const std::vector<int32_t> * lens = lens_v.empty() ? nullptr : &lens_v;
    launch<NW, NC, TILE, RANK3>(q, k, v, beta, decay, st, lens, dst, H, N, T, S, n_snap);
    int bad = 0; const double e = ref_and_compare(q, k, v, beta, decay, st, lens, dst, H, N, T, S, n_snap, bad);
    const int bit_diffs = RANK3 ? 0 : compare_bit_exact_vs_gdn(q, k, v, beta, decay, st, lens, dst, H, N, T, S, n_snap);
    const bool ok = std::isfinite(e) && e < 1e-9 && bad == 0 && bit_diffs == 0;   // float vs double reference: nmse ~ 1e-13; sequential must be bit-exact vs GDN
    printf("%s %-26s T=%2ld S=%ld H=%ld snap=%d lens=%s nmse=%.2e bad=%d bit_diffs=%d\n", ok ? "PASS" : "FAIL", name, (long) T, (long) S, (long) H, n_snap, lens ? "yes" : "no", e, bad, bit_diffs);
    return ok;
}

int main() {
    std::mt19937 rng(20261217); bool ok = true;
    for (bool dummy : {false}) { (void) dummy; }
#define ALL(R3) \
    ok &= run<2, 2, 1, R3>("decode  rank3=" #R3, 1, 3, 2, 1, {}, rng); \
    ok &= run<2, 2, 1, R3>("decode  lens {1,0,1}", 1, 3, 2, 2, {1, 0, 1}, rng); \
    ok &= run<4, 4, 8, R3>("draft   T=5 snap=6", 5, 2, 2, 6, {}, rng); \
    ok &= run<4, 4, 8, R3>("draft   T=8 snap=4 lens", 8, 3, 2, 4, {8, 3, 5}, rng); \
    ok &= run<4, 4, 8, R3>("draft   T=2 snap=1", 2, 2, 2, 1, {}, rng); \
    ok &= run<4, 4, 16, R3>("prefill T=37 snap=3", 37, 2, 2, 3, {}, rng); \
    ok &= run<4, 4, 16, R3>("prefill T=33 lens", 33, 3, 1, 5, {33, 17, 0}, rng); \
    ok &= run<4, 4, 16, R3>("prefill T=16 exact tile", 16, 1, 3, 2, {}, rng);
    ALL(false) ALL(true)
    printf(ok ? "ALL PASS\n" : "FAILED\n"); return ok ? 0 : 1;
}

#endif // _MSC_VER || _WIN32
